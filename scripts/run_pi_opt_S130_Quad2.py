"""
Tune the pi_ge pulse (gain and sigma) for single-shot fidelity on S130 Quad2 10x10.

Meant to follow run_readout_opt_S130_Quad2.py: once the readout gain/length/frequency
are set, the remaining e-state error on some qubits is shots that never left g, i.e.
the pi pulse. Every score here is the readout fidelity itself (HistogramExperiment with
the pi pulse overridden in memory), so it calibrates exactly what the readout sees.

For each qubit whose config fidelity is below FID_TARGET (or each qubit given on the
command line):
  1. Baseline histogram with the config pi pulse.
  2. Gain sweep at the config sigma (+-15 %); a parabola through the fidelities gives
     the best gain.
  3. Fidelity at other sigmas, gain scaled to keep the pulse area (gain * sigma); a
     sigma that beats the config sigma by more than one standard error gets its own
     gain sweep.
  4. Drive-frequency sweep (+-1.5 MHz) at the chosen pulse, as a diagnostic only:
     f_ge is never written, but an optimum away from it is reported.
  5. Confirmation histogram, same shot count as the baseline. pi_ge sigma/gain are
     written only if it beats the baseline by more than the combined standard error,
     followed by HistogramExperiment.update() (threshold, phase, fidelity, g/e means).

Usage:
    python -u scripts/run_pi_opt_S130_Quad2.py              # qubits below FID_TARGET
    python -u scripts/run_pi_opt_S130_Quad2.py 1 4          # these qubits regardless
    python -u scripts/run_pi_opt_S130_Quad2.py --only-below-target 0   # Q0 only if below target
    python -u scripts/run_pi_opt_S130_Quad2.py --dry-run 1  # no config writes

Output: the usual single_shot_qubit* files, plus images/readout_opt/pi_opt_q<qi>_<stamp>.png
and pi_opt_<stamp>.csv.
"""
import csv
import datetime
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")   # display() calls plt.show(); keep it non-blocking
import matplotlib.pyplot as plt

import numpy as np
from qick import QickConfig

from slab_qick_calib.exp_handling.instrumentmanager import InstrumentManager
import slab_qick_calib.experiments as meas
from slab_qick_calib.helpers import config, rfboard

# ---------------------------------------------------------------- settings
CFG_FILE = "coherence_qubit_S130_Quad2_10x10_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad2_10x10"
NS_PORT = 9090

DEFAULT_ORDER = [1, 2, 3, 4, 5, 0]
FID_TARGET = 0.90

SWEEP_SHOTS = 5000      # per state per point
CHECK_SHOTS = 10000     # baseline and confirmation
GAIN_SWEEP = (0.85, 1.15, 7)        # x the starting pi gain
SIGMA_FACTORS = [0.7, 1.5, 2.5]     # x the config sigma, compared against it
FREQ_SWEEP = (-1.5, 1.5, 7)         # MHz around f_ge, diagnostic
PI_GAIN_MAX = 0.95
SIGMA_MIN = 0.006       # us; below ~3 DAC fabric cycles per sigma the gaussian is too coarse
MIN_CONTRAST = 0.3      # baseline fidelity below this means no working pi pulse: skip the qubit

# ---------------------------------------------------------------- arguments
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY_RUN = "--dry-run" in sys.argv

# ---------------------------------------------------------------- connect
cfg_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "samples", "configs", CFG_FILE)
)
auto_cfg = config.load(cfg_path)
fids = auto_cfg["device"]["readout"]["fidelity"]
QUBIT_LIST = [int(a) for a in args] if args else DEFAULT_ORDER
if not args or "--only-below-target" in sys.argv:
    QUBIT_LIST = [q for q in QUBIT_LIST if fids[q] < FID_TARGET]

im = InstrumentManager(ns_address=auto_cfg["aliases"]["ip"], port=NS_PORT)
soc = im[auto_cfg["aliases"]["soc"]]
soccfg = QickConfig(soc.get_cfg())
cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": cfg_path, "im": im}

stamp = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
summary_dir = os.path.join(EXPT_PATH, "images", "readout_opt")
os.makedirs(summary_dir, exist_ok=True)
csv_path = os.path.join(summary_dir, f"pi_opt_{stamp}.csv")

print(f"Connected to {auto_cfg['aliases']['soc']} at {auto_cfg['aliases']['ip']}:{NS_PORT}")
print(f"Config: {cfg_path}{'  (DRY RUN, no writes)' if DRY_RUN else ''}")
print(f"Config fidelities: {[round(f, 3) for f in auto_cfg['device']['readout']['fidelity']]}")
print(f"Qubits: {QUBIT_LIST}\n")


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def fid_sigma(fid, shots):
    """Binomial standard error of F = 1 - P(e|g) - P(g|e), errors split evenly."""
    p = np.clip((1 - fid) / 2, 1e-4, 0.5)
    return np.sqrt(2 * p * (1 - p) / shots)


def histogram(qi, shots, sigma=None, gain=None, f_drive=None, display=False):
    """Single-shot fidelity with the pi_ge pulse (and its drive frequency) overridden in memory."""
    shot = meas.HistogramExperiment(cfg_dict, qi=qi, go=False, progress=False,
                                    params={"shots": shots})
    pi = shot.cfg.device.qubit.pulses.pi_ge
    if sigma is not None:
        pi.sigma[qi] = float(sigma)
    if gain is not None:
        pi.gain[qi] = float(gain)
    if f_drive is not None:
        shot.cfg.device.qubit.f_ge[qi] = float(f_drive)
    shot.go(analyze=True, display=display, progress=False, save=True)
    plt.close("all")
    return shot, float(shot.data["fids"][0])


def peak(x, y):
    """Vertex of a downward parabola through (x, y) if it lies inside the sweep, else the argmax."""
    a, b, c = np.polyfit(x, y, 2)
    if a < 0 and x.min() <= -b / (2 * a) <= x.max():
        xc = -b / (2 * a)
        return float(xc), float(np.polyval([a, b, c], xc))
    i = int(np.argmax(y))
    return float(x[i]), float(y[i])


def gain_sweep(qi, sigma, g_center):
    gains = np.clip(g_center * np.linspace(*GAIN_SWEEP), 1e-3, PI_GAIN_MAX)
    fids = np.array([histogram(qi, SWEEP_SHOTS, sigma=sigma, gain=g)[1] for g in gains])
    g_best, f_fit = peak(gains, fids)
    log(f"Q{qi}:   sigma {1e3 * sigma:.1f} ns gain sweep {gains[0]:.3f}-{gains[-1]:.3f}: "
        f"max {fids.max():.4f} at {gains[np.argmax(fids)]:.4f}, parabola peak {g_best:.4f} ({f_fit:.4f})")
    return gains, fids, g_best, f_fit


def optimize_pi(qi):
    t0 = time.time()
    cfg = config.load(cfg_path)
    pi = cfg["device"]["qubit"]["pulses"]["pi_ge"]
    s0, g0 = pi["sigma"][qi], pi["gain"][qi]
    f_ge = cfg["device"]["qubit"]["f_ge"][qi]
    row = dict(qubit=qi, old_sigma=s0, old_gain=g0, f_ge=f_ge,
               cfg_fid=cfg["device"]["readout"]["fidelity"][qi])

    rfboard.activate_qubit_rf(qi, soc, cfg, cfg_file=cfg_path)
    log(f"Q{qi}: start  pi_ge sigma {1e3 * s0:.1f} ns  gain {g0:.4f}  f_ge {f_ge:.4f} MHz  "
        f"(config fidelity {row['cfg_fid']:.3f})")
    base, f_base = histogram(qi, CHECK_SHOTS, display=True)
    row["base_fid"] = f_base
    log(f"Q{qi}: baseline fidelity {f_base:.4f}")
    if f_base < MIN_CONTRAST:
        log(f"Q{qi}: no g/e contrast, the pi pulse isn't reaching the qubit (f_ge or drive chain); "
            f"skipping, config untouched\n")
        return row

    # ---- amplitude at the config sigma
    sweeps = {s0: gain_sweep(qi, s0, g0)}
    g_s0 = sweeps[s0][2]
    best = (sweeps[s0][3], s0, g_s0)        # (fidelity, sigma, gain)

    # ---- other sigmas at constant pulse area
    tol = fid_sigma(best[0], SWEEP_SHOTS)
    sigma_pts = [(s0, best[0])]
    for k in SIGMA_FACTORS:
        s, g = s0 * k, g_s0 / k
        if s < SIGMA_MIN or g > PI_GAIN_MAX:
            log(f"Q{qi}:   sigma {1e3 * s:.1f} ns skipped (needs gain {g:.3f})")
            continue
        f = histogram(qi, SWEEP_SHOTS, sigma=s, gain=g)[1]
        sigma_pts.append((s, f))
        log(f"Q{qi}:   sigma {1e3 * s:.1f} ns, gain {g:.4f}: fidelity {f:.4f}")
        if f > best[0] + tol:
            best = (f, s, g)
    if best[1] != s0:
        sweeps[best[1]] = gain_sweep(qi, best[1], best[2])
        best = (sweeps[best[1]][3], best[1], sweeps[best[1]][2])
    _, s_new, g_new = best
    log(f"Q{qi}: pick sigma {1e3 * s_new:.1f} ns, gain {g_new:.4f}")

    # ---- drive frequency, diagnostic
    fd = f_ge + np.linspace(*FREQ_SWEEP)
    ffid = np.array([histogram(qi, SWEEP_SHOTS, sigma=s_new, gain=g_new, f_drive=f)[1] for f in fd])
    f_peak, _ = peak(fd, ffid)
    i0 = int(np.argmin(np.abs(fd - f_ge)))
    off = (abs(f_peak - f_ge) > fd[1] - fd[0]
           and ffid.max() - ffid[i0] > 2 * fid_sigma(ffid.max(), SWEEP_SHOTS))
    row["fdrive_peak"] = f_peak
    log(f"Q{qi}: drive-frequency sweep peak {f_peak:.4f} MHz ({f_peak - f_ge:+.3f} from f_ge)"
        f"{'  <-- f_ge looks off, recenter with Ramsey' if off else ''}")

    # ---- confirm
    conf, f_conf = histogram(qi, CHECK_SHOTS, sigma=s_new, gain=g_new, display=True)
    s_diff = np.hypot(fid_sigma(f_base, CHECK_SHOTS), fid_sigma(f_conf, CHECK_SHOTS))
    accept = f_conf > f_base + s_diff
    row.update(new_sigma=s_new, new_gain=g_new, conf_fid=f_conf, accepted=accept,
               minutes=(time.time() - t0) / 60)
    log(f"Q{qi}: confirmation {f_conf:.4f} vs baseline {f_base:.4f} (+-{s_diff:.4f}) -> "
        f"{'ACCEPT' if accept else 'keep old pi pulse'}")

    if not DRY_RUN:
        if accept:
            config.update_qubit(cfg_path, ("pulses", "pi_ge", "sigma"), s_new, qi)
            config.update_qubit(cfg_path, ("pulses", "pi_ge", "gain"), g_new, qi)
        try:
            (conf if accept else base).update()
        except KeyError as e:   # sigma/tm missing when the Gaussian fit failed
            log(f"Q{qi}: histogram fit incomplete ({e}), fast update only")
            (conf if accept else base).update(fast=True)

    summary_figure(qi, sweeps, sigma_pts, (s_new, g_new), fd, ffid, f_ge, row)
    log(f"Q{qi}: done in {row['minutes']:.1f} min\n")
    return row


def summary_figure(qi, sweeps, sigma_pts, pick, fd, ffid, f_ge, row):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for s, (gains, fids, g_best, _) in sweeps.items():
        ax[0].plot(gains, 100 * fids, "o-", label=f"$\\sigma$ = {1e3 * s:.1f} ns")
    ax[0].axvline(pick[1], color="r", ls="--")
    ax[0].set_xlabel(r"$\pi_{ge}$ gain")
    ax[0].set_ylabel("Fidelity (%)")
    ax[0].legend()
    s, f = zip(*sorted(sigma_pts))
    ax[1].plot(1e3 * np.array(s), 100 * np.array(f), "o-")
    ax[1].axvline(1e3 * pick[0], color="r", ls="--")
    ax[1].set_xlabel(r"$\pi_{ge}$ $\sigma$ (ns), constant area")
    ax[1].set_ylabel("Fidelity (%)")
    ax[2].plot(fd - f_ge, 100 * ffid, "o-")
    ax[2].set_xlabel(f"Drive freq. - f_ge {f_ge:.4f} (MHz)")
    ax[2].set_ylabel("Fidelity (%)")
    ax[2].text(0.02, 0.02, f"Q{qi}  base {100 * row['base_fid']:.1f}%  new {100 * row['conf_fid']:.1f}%"
               f"  {'accepted' if row['accepted'] else 'kept old'}",
               transform=ax[2].transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(summary_dir, f"pi_opt_q{qi}_{stamp}.png"), dpi=120)
    plt.close(fig)


rows = []
fields = ["qubit", "old_sigma", "old_gain", "f_ge", "cfg_fid", "base_fid", "new_sigma", "new_gain",
          "fdrive_peak", "conf_fid", "accepted", "minutes"]
for qi in QUBIT_LIST:
    try:
        rows.append(optimize_pi(qi))
    except Exception as e:
        log(f"Q{qi}: FAILED: {type(e).__name__}: {e}")
        rows.append({"qubit": qi})
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

print("\n=== Summary ===")
for r in rows:
    if "conf_fid" not in r:
        print(f"Q{r['qubit']}: failed")
        continue
    print(f"Q{r['qubit']}: {100 * r['base_fid']:5.1f}% -> {100 * r['conf_fid']:5.1f}%  "
          f"sigma {1e3 * r['old_sigma']:.1f}->{1e3 * r['new_sigma']:.1f} ns  "
          f"gain {r['old_gain']:.4f}->{r['new_gain']:.4f}  "
          f"drive peak {r['fdrive_peak'] - r['f_ge']:+.3f} MHz  "
          f"{'ACCEPTED' if r['accepted'] else 'kept old'}{' (dry run)' if DRY_RUN else ''}")
print(f"CSV: {csv_path}")
print("Done!")
