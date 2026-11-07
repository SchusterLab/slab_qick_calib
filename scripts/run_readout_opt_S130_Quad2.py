"""
Optimize single-shot readout (gain, length, frequency) on the S130 Quad2 10x10 qubits.

For each qubit:
  1. Baseline histogram at the current config readout settings.
  2. Gain x length grid at the current readout frequency (SingleShotOptExperiment,
     expts_f=1). If the best point sits on an edge of the grid, a second grid is
     run past that edge.
  3. Frequency sweep (+-0.4 kappa_r) at the chosen gain and length.
  4. Confirmation histogram at the new settings, with the same shot count as the
     baseline.

Choosing a point: every grid point within one binomial standard error of the best
fidelity is a candidate, and the one with the lowest gain and length (summed in
units of the grid span) wins, the same preference as SingleShotOptExperiment's
low_gain option but with a statistical tolerance instead of 95 % of the maximum.
In the frequency sweep the candidate closest to the old frequency wins.

The config is written only if the confirmation beats the baseline by more than the
combined standard error: gain, readout_length and frequency, followed by
HistogramExperiment.update() (phase, threshold, fidelity, g/e means, sigma, tm).
Otherwise the old settings are kept and only the baseline's phase/threshold/means
are refreshed. --dry-run writes nothing to the config.

Runtime is set by device.readout.final_delay (2-4.4 ms per shot on this chip):
roughly 10-25 min per qubit for the first grid, plus up to as much again if a
second grid is needed.

--recal replaces steps 2-3 with a drift recalibration: an 11-point frequency sweep
(+-0.25 MHz) around RECAL_FREQ_REF, then a 3x3 gain x length check (+-15 %) at the
new frequency that keeps the current settings unless something is clearly better.

A qubit whose baseline P(e|g) exceeds HOT_PEG (a hot episode) is retried once after
the others, then measured as it is.

Usage:
    python -u scripts/run_readout_opt_S130_Quad2.py                # Q1-Q5, then Q0
    python -u scripts/run_readout_opt_S130_Quad2.py 2 3            # only Q2 and Q3
    python -u scripts/run_readout_opt_S130_Quad2.py --dry-run 5    # no config writes
    python -u scripts/run_readout_opt_S130_Quad2.py --recal        # drift recalibration, all qubits

Output: data/images in EXPT_PATH as usual (single_shot_opt_qubit_*, single_shot_qubit*),
plus images/readout_opt/readout_opt_q<qi>_<timestamp>.png (fidelity map, frequency
sweep) and readout_opt_<timestamp>.csv with the before/after numbers.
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
import slab_qick_calib.experiments.single_qubit.single_shot_opt as single_shot_opt
from slab_qick_calib.helpers import config, rfboard

# tqdm_notebook prints widget reprs in a terminal; the script logs its own progress
single_shot_opt.tqdm = lambda it, **kwargs: it

# ---------------------------------------------------------------- settings
CFG_FILE = "coherence_qubit_S130_Quad2_10x10_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad2_10x10"
NS_PORT = 9090          # the soc registers on 9090, not the default

# Q0 last: its frequency hops and the user was still working on it
DEFAULT_QUBITS = [1, 2, 3, 4, 5, 0]

GRID_SHOTS = 5000       # per state per grid point; sigma_F ~ 0.7 % at F = 0.75
CHECK_SHOTS = 10000     # baseline and confirmation histograms
EXPTS_GAIN = 6
EXPTS_LEN = 5
EXPTS_FREQ = 7
FREQ_SPAN_KAPPA = 0.8   # frequency sweep span in units of device.readout.kappa

# Grid ranges as multiples of the current config gain / readout length.
GAIN_RANGE = {"default": (0.6, 2.4),
              0: (0.5, 1.4),    # third IQ blob (readout-induced transition) at 0.17 = 1.3x
              1: (0.8, 2.4)}    # SNR already ~5: trade length for gain
LEN_RANGE = {"default": (0.75, 2.0),
             1: (0.4, 1.2)}     # error is T1 decay during the 25 us readout
GAIN_MAX = 0.95
LEN_MIN, LEN_MAX = 3.0, 80.0   # us; 80 us = 48k cycles of the readout gen, ADC well inside
MIN_CONTRAST = 0.3      # baseline fidelity below this means no working pi pulse: skip the qubit
HOT_PEG = 0.10          # baseline P(e|g) above this = the qubit is in a hot episode (readout-induced
                        # transitions); it is retried once at the end of the run

# --recal: drift recalibration around known-good settings instead of a full search.
# Frequency first (what drifts most), then a 3x3 gain x length check at the new frequency.
# The sweep is centred on the confirmed optima of 2026-10-16/17, not on a fresh resonator
# fit: on this chip res-spec fits hop by about chi with the qubit's excited population.
RECAL_FREQ_REF = {0: 6580.0804, 1: 6674.7801, 2: 6777.1744, 3: 6848.4203, 4: 6942.8161, 5: 7036.2756}
RECAL_FREQ_HALFSPAN = 0.25   # MHz
RECAL_EXPTS_FREQ = 11
RECAL_RANGE = (0.85, 1.15)   # gain and length, x the config value
RECAL_EXPTS = 3

# ---------------------------------------------------------------- arguments
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY_RUN = "--dry-run" in sys.argv
RECAL = "--recal" in sys.argv
QUBIT_LIST = [int(a) for a in args] if args else DEFAULT_QUBITS

# ---------------------------------------------------------------- connect
cfg_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "samples", "configs", CFG_FILE)
)
auto_cfg = config.load(cfg_path)

im = InstrumentManager(ns_address=auto_cfg["aliases"]["ip"], port=NS_PORT)
soc = im[auto_cfg["aliases"]["soc"]]
soccfg = QickConfig(soc.get_cfg())
cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": cfg_path, "im": im}

stamp = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
summary_dir = os.path.join(EXPT_PATH, "images", "readout_opt")
os.makedirs(summary_dir, exist_ok=True)
csv_path = os.path.join(summary_dir, f"readout_opt_{stamp}.csv")

print(f"Connected to {auto_cfg['aliases']['soc']} at {auto_cfg['aliases']['ip']}:{NS_PORT}")
print(f"Config: {cfg_path}{'  (DRY RUN, no writes)' if DRY_RUN else ''}")
print(f"Data:   {EXPT_PATH}")
print(f"Qubits: {QUBIT_LIST}\n")


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def fid_sigma(fid, shots):
    """Binomial standard error of F = 1 - P(e|g) - P(g|e), errors split evenly."""
    p = np.clip((1 - fid) / 2, 1e-4, 0.5)
    return np.sqrt(2 * p * (1 - p) / shots)


def histogram(qi, shots, **overrides):
    shot = meas.HistogramExperiment(cfg_dict, qi=qi, progress=False, display=True,
                                    params={"shots": shots, **overrides})
    plt.close("all")
    return shot


def run_grid(qi, gain_lim, ngain, len_lim, nlen, freq):
    """Linear gain x length grid between the given limits (clipped to the hardware-safe range)."""
    g_lo, g_hi = np.clip(gain_lim, 1e-3, GAIN_MAX)
    l_lo, l_hi = np.clip(len_lim, LEN_MIN, LEN_MAX)
    params = dict(expts_f=1, start_f=freq,
                  expts_gain=ngain, start_gain=g_lo, span_gain=g_hi - g_lo,
                  expts_len=nlen, start_len=l_lo, span_len=l_hi - l_lo,
                  shots=GRID_SHOTS, save_data=True)
    return run_opt(qi, params)


def run_opt(qi, params):
    opt = meas.SingleShotOptExperiment(cfg_dict, qi=qi, go=False, progress=False,
                                       params=params)
    opt.acquire(progress=False)
    opt.save_data()
    try:
        opt.display()
    except Exception as e:      # plotting must not cost the data
        log(f"  display failed: {e}")
    plt.close("all")
    return opt


def choose(points, scale, prefer=None):
    """points: list of (fid, x, y). Among the points within 1 sigma of the max, the lowest
    x/scale[0] + y/scale[1], or with `prefer` = (x, y) the one closest to it (a recalibration
    shouldn't walk the settings on noise)."""
    fids = np.array([p[0] for p in points])
    fmax = fids.max()
    tol = fid_sigma(fmax, GRID_SHOTS)
    cands = [p for p in points if p[0] >= fmax - tol]
    if prefer is None:
        key = lambda p: p[1] / scale[0] + p[2] / scale[1]
    else:
        key = lambda p: np.hypot((p[1] - prefer[0]) / scale[0], (p[2] - prefer[1]) / scale[1])
    return min(cands, key=key), fmax, tol


def edge(i, vals, vmax):
    """Which edge of a swept axis index i sits on; a top edge at the hardware cap doesn't count."""
    if len(vals) < 2:
        return None
    if i == len(vals) - 1 and vals[i] < 0.99 * vmax:
        return "top"
    if i == 0:
        return "bottom"
    return None


# second-pass range around the first pass's best point, by which edge it was on
EXTEND = {"top": (0.9, 1.8, 5), "bottom": (0.5, 1.1, 5), None: (0.85, 1.15, 3)}


def grid_search(qi, g0, l0, freq, grid_args, prefer_current=False, extend=True):
    """Gain x length grid at freq, extended once past an edge (unless extend=False);
    returns the pick and the grids."""
    points, grids = [], []
    for npass in (1, 2):
        opt = run_grid(qi, *grid_args, freq)
        gains, lens = opt.data["gainpts"], opt.data["lenpts"]   # what was actually played
        fid = opt.data["fid"][0]            # [gain, len]
        grids.append((gains, lens, fid))
        points += [(fid[i, j], gains[i], lens[j])
                   for i in range(len(gains)) for j in range(len(lens))]
        i, j = np.unravel_index(np.argmax(fid), fid.shape)
        log(f"Q{qi}: grid {npass}  gain {gains[0]:.3f}-{gains[-1]:.3f}  "
            f"len {lens[0]:.1f}-{lens[-1]:.1f} us: max {fid.max():.4f} "
            f"at gain {gains[i]:.3f}, len {lens[j]:.1f}")
        ge, le = edge(i, gains, GAIN_MAX), edge(j, lens, LEN_MAX)
        if npass == 2 or (ge is None and le is None):
            break
        where = " and ".join(f"{n} {e}" for n, e in (("gain", ge), ("length", le)) if e)
        if not extend:
            log(f"Q{qi}: max on the {where} edge; not extending in a recalibration "
                f"(a full optimization would look further)")
            break
        log(f"Q{qi}: max on the {where} edge, running a second grid")
        (ga, gb, ng), (la, lb, nl) = EXTEND[ge], EXTEND[le]
        grid_args = ((gains[i] * ga, gains[i] * gb), ng, (lens[j] * la, lens[j] * lb), nl)

    all_g = np.concatenate([g[0] for g in grids])
    all_l = np.concatenate([g[1] for g in grids])
    (f_pick, g_new, l_new), fmax, tol = choose(points, (np.ptp(all_g) or 1, np.ptp(all_l) or 1),
                                               prefer=(g0, l0) if prefer_current else None)
    log(f"Q{qi}: pick gain {g_new:.4f}, len {l_new:.2f} us (fid {f_pick:.4f}; max {fmax:.4f}, tol {tol:.4f})")
    return g_new, l_new, grids, fmax


def freq_sweep(qi, center, span_f, nf, gain, length, prefer):
    """Fidelity vs readout frequency; among points within 1 sigma of the best, the one
    closest to `prefer` wins (don't move without a reason)."""
    fopt = run_opt(qi, dict(expts_f=nf, start_f=center - span_f / 2, span_f=span_f,
                            expts_gain=1, start_gain=gain, expts_len=1, start_len=length,
                            shots=GRID_SHOTS, save_data=True))
    fpts, ffid = fopt.data["fpts"], fopt.data["fid"][:, 0, 0]
    tol_f = fid_sigma(ffid.max(), GRID_SHOTS)
    cands = np.where(ffid >= ffid.max() - tol_f)[0]
    f_new = float(fpts[cands[np.argmin(np.abs(fpts[cands] - prefer))]])
    log(f"Q{qi}: freq sweep {fpts[0]:.4f}-{fpts[-1]:.4f}: max {ffid.max():.4f} at "
        f"{fpts[np.argmax(ffid)]:.4f}; pick {f_new:.4f} MHz")
    return f_new, fpts, ffid, ffid.max()


def optimize_qubit(qi, allow_hot=False):
    t0 = time.time()
    cfg = config.load(cfg_path)
    ro = cfg["device"]["readout"]
    g0, l0, f0 = ro["gain"][qi], ro["readout_length"][qi], ro["frequency"][qi]
    kappa = abs(ro["kappa"][qi])
    row = dict(qubit=qi, old_gain=g0, old_len=l0, old_freq=f0, old_cfg_fid=ro["fidelity"][qi])

    rfboard.activate_qubit_rf(qi, soc, cfg, cfg_file=cfg_path)
    log(f"Q{qi}: start  gain {g0:.4f}  len {l0:.2f} us  freq {f0:.4f} MHz  "
        f"(config fidelity {ro['fidelity'][qi]:.3f}, final_delay {ro['final_delay'][qi]:.0f} us)")

    base = histogram(qi, CHECK_SHOTS)
    f_base = float(base.data["fids"][0])
    row.update(base_fid=f_base, base_peg=float(base.data["err_g"]), base_pge=float(base.data["err_e"]))
    log(f"Q{qi}: baseline fidelity {f_base:.4f}  P(e|g) {row['base_peg']:.3f}  P(g|e) {row['base_pge']:.3f}")
    # In --recal the readout frequency itself may have drifted, so a weak baseline is no
    # reason to stop; contrast is checked after the frequency sweep instead.
    if f_base < MIN_CONTRAST and not RECAL:
        log(f"Q{qi}: no g/e contrast, the pi pulse isn't reaching the qubit (f_ge or drive chain); "
            f"skipping, config untouched\n")
        return row
    # Hot = g-prepared shots excited well beyond the e-prepared error; a misplaced readout
    # frequency raises both errors about equally instead.
    hot = row["base_peg"] > HOT_PEG and row["base_peg"] > 1.5 * row["base_pge"]
    if hot and not allow_hot:
        log(f"Q{qi}: hot episode (P(e|g) {row['base_peg']:.3f}), retrying at the end\n")
        row["deferred"] = True
        return row

    if RECAL:
        # ---- frequency around the known-good optimum, then a 3x3 check of gain/length
        f_ref = RECAL_FREQ_REF.get(qi, f0)
        f_new, fpts, ffid, fbest = freq_sweep(qi, f_ref, 2 * RECAL_FREQ_HALFSPAN, RECAL_EXPTS_FREQ,
                                              g0, l0, prefer=f_ref)
        f_plot = f_ref
        if fbest < MIN_CONTRAST:
            log(f"Q{qi}: no g/e contrast anywhere in the frequency sweep (best {fbest:.3f}); "
                f"check f_ge / the drive chain; config untouched\n")
            return row
        rr = RECAL_RANGE
        grid_args = ((g0 * rr[0], g0 * rr[1]), RECAL_EXPTS, (l0 * rr[0], l0 * rr[1]), RECAL_EXPTS)
        g_new, l_new, grids, fmax = grid_search(qi, g0, l0, f_new, grid_args, prefer_current=True,
                                                extend=False)
    else:
        # ---- gain x length grid(s), then frequency at the chosen gain/length
        gr = GAIN_RANGE.get(qi, GAIN_RANGE["default"])
        lr = LEN_RANGE.get(qi, LEN_RANGE["default"])
        grid_args = ((g0 * gr[0], g0 * gr[1]), EXPTS_GAIN, (l0 * lr[0], l0 * lr[1]), EXPTS_LEN)
        g_new, l_new, grids, fmax = grid_search(qi, g0, l0, f0, grid_args)
        f_new, fpts, ffid, _ = freq_sweep(qi, f0, FREQ_SPAN_KAPPA * kappa, EXPTS_FREQ,
                                          g_new, l_new, prefer=f0)
        f_plot = f0

    # ---- confirm against the baseline
    conf = histogram(qi, CHECK_SHOTS, gain=g_new, readout_length=l_new, frequency=f_new)
    f_conf = float(conf.data["fids"][0])
    s_diff = np.hypot(fid_sigma(f_base, CHECK_SHOTS), fid_sigma(f_conf, CHECK_SHOTS))
    accept = f_conf > f_base + s_diff
    row.update(new_gain=g_new, new_len=l_new, new_freq=f_new, grid_max=fmax,
               conf_fid=f_conf, accepted=accept, minutes=(time.time() - t0) / 60)
    log(f"Q{qi}: confirmation {f_conf:.4f} vs baseline {f_base:.4f} (+-{s_diff:.4f}) -> "
        f"{'ACCEPT' if accept else 'keep old settings'}")

    if not DRY_RUN:
        if accept:
            config.update_readout(cfg_path, "gain", g_new, qi)
            config.update_readout(cfg_path, "readout_length", l_new, qi)
            config.update_readout(cfg_path, "frequency", f_new, qi)
        try:
            (conf if accept else base).update()
        except KeyError as e:   # sigma/tm missing when the Gaussian fit failed
            log(f"Q{qi}: histogram fit incomplete ({e}), fast update only")
            (conf if accept else base).update(fast=True)

    summary_figure(qi, grids, (g_new, l_new), fpts, ffid, f_plot, f_new, row)
    log(f"Q{qi}: done in {row['minutes']:.1f} min\n")
    return row


def summary_figure(qi, grids, pick, fpts, ffid, f0, f_new, row):
    fig, ax = plt.subplots(1, len(grids) + 1, figsize=(5 * (len(grids) + 1), 4))
    for k, (gains, lens, fid) in enumerate(grids):
        a = ax[k]
        m = a.pcolormesh(lens, gains, 100 * fid, shading="nearest", cmap="viridis")
        fig.colorbar(m, ax=a, label="Fidelity (%)")
        lims = a.get_xlim(), a.get_ylim()
        a.plot(pick[1], pick[0], "r*", ms=12)
        a.plot(row["old_len"], row["old_gain"], "wx", ms=9, mew=2)
        a.set_xlim(lims[0])
        a.set_ylim(lims[1])
        a.set_xlabel(r"Readout length ($\mu$s)")
        a.set_ylabel("Readout gain")
    a = ax[-1]
    a.plot(fpts - f0, 100 * ffid, "o-")
    a.axvline(f_new - f0, color="r", ls="--")
    a.set_xlabel(f"Readout freq. - {f0:.4f} (MHz)")
    a.set_ylabel("Fidelity (%)")
    a.text(0.02, 0.02, f"Q{qi}  base {100 * row['base_fid']:.1f}%  new {100 * row['conf_fid']:.1f}%"
           f"  {'accepted' if row['accepted'] else 'kept old'}",
           transform=a.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(summary_dir, f"readout_opt_q{qi}_{stamp}.png"), dpi=120)
    plt.close(fig)


rows = []
fields = ["qubit", "old_gain", "old_len", "old_freq", "old_cfg_fid", "base_fid", "base_peg", "base_pge", "deferred",
          "new_gain", "new_len", "new_freq", "grid_max", "conf_fid", "accepted", "minutes"]
queue = [(qi, False) for qi in QUBIT_LIST]
while queue:
    qi, last_try = queue.pop(0)
    try:
        row = optimize_qubit(qi, allow_hot=last_try)
    except Exception as e:
        log(f"Q{qi}: FAILED: {type(e).__name__}: {e}")
        row = {"qubit": qi}
    if row.get("deferred"):
        queue.append((qi, True))      # one more go after the other qubits; then measured as is
    rows = [r for r in rows if r["qubit"] != qi] + [row]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

print("\n=== Summary ===")
for r in rows:
    if "conf_fid" not in r:
        why = ("no contrast, skipped" if r.get("base_fid", 1) < MIN_CONTRAST
               else "failed" if "base_fid" not in r else "not measured")
        print(f"Q{r['qubit']}: {why}")
        continue
    print(f"Q{r['qubit']}: {100 * r['base_fid']:5.1f}% -> {100 * r['conf_fid']:5.1f}%  "
          f"gain {r['old_gain']:.3f}->{r['new_gain']:.3f}  len {r['old_len']:.1f}->{r['new_len']:.1f} us  "
          f"freq {r['old_freq']:.4f}->{r['new_freq']:.4f}  "
          f"{'ACCEPTED' if r['accepted'] else 'kept old'}{' (dry run)' if DRY_RUN else ''}")
print(f"CSV: {csv_path}")
print("Done!")
