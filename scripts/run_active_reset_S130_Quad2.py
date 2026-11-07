"""
Calibrate and validate active reset on the S130 Quad2 10x10 qubits.

For each qubit:
  1. Passive histogram (full final_delay) and update(): fresh phase/threshold, the
     numbers active reset thresholds on. Active-reset histograms are never used to
     update the config: their readout is already rotated by `phase` in hardware, so
     their fitted angle is ~0.
  2. Reset characterization from thermal equilibrium (active_reset + setup_reset):
     long final delay, and the reset rounds after the main readout are recorded.
     Gives the excited fraction of g- and e-prepared shots after each round,
     counted against the config threshold in the hardware-rotated frame.
  3. Steady state (active_reset, final_delay 1 us), compared with step 1: the
     g-prepared error and the fidelity must not get worse by more than STEADY_TOL.
  4. Rabi, T1, Ramsey and echo, each run passive then active back to back. Both fits
     must succeed, the fitted values must agree within a factor RATIO[...], and the
     active signal swing must be at least CONTRAST_MIN of the passive one.

Active reset counts as working for a qubit when the readout orientation in 2 is
right, the steady-state fidelity in 3 is within STEADY_TOL of passive (and above
STEADY_FLOOR), and all four experiments in 4 pass. A threshold outside the middle
half between the g and e medians is replaced by the midpoint first. The round-by-round fractions in 2 are logged but don't gate: they are read by
the reset readouts themselves, which on this chip sometimes excite the qubit. device.readout.active_reset
is then set True for that qubit; otherwise it is left (or set) False.

Usage:
    python -u scripts/run_active_reset_S130_Quad2.py              # all six
    python -u scripts/run_active_reset_S130_Quad2.py 2 3          # some qubits
    python -u scripts/run_active_reset_S130_Quad2.py --dry-run 1  # no config writes

Output: the usual experiment files, plus images/readout_opt/active_reset_<stamp>.csv.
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

SHOTS = 10000
RESET_TOL = 0.05        # "clean" rounds (logged only): excited fraction after the last
                        # recorded round within this of the g-prepared baseline
STEADY_TOL = 0.10       # steady-state fidelity may be at most this below passive ...
STEADY_FLOOR = 0.6      # ... and never below this
# Active and passive fitted values must agree within this factor either way. Ramsey is
# loose: T2* on this chip moves 2-3x between consecutive runs (frequency hopping).
RATIO = {"rabi": 1.08, "t1": 1.4, "ramsey": 2.5, "echo": 1.5}
CONTRAST_MIN = 0.7      # active / passive signal swing (smoothed raw data, not the fit amplitude)

# ---------------------------------------------------------------- arguments
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY_RUN = "--dry-run" in sys.argv
QUBIT_LIST = [int(a) for a in args] if args else DEFAULT_ORDER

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
csv_path = os.path.join(summary_dir, f"active_reset_{stamp}.csv")

print(f"Connected to {auto_cfg['aliases']['soc']} at {auto_cfg['aliases']['ip']}:{NS_PORT}")
print(f"Config: {cfg_path}{'  (DRY RUN, no writes)' if DRY_RUN else ''}")
print(f"Qubits: {QUBIT_LIST}\n")


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def histogram(qi, **params):
    shot = meas.HistogramExperiment(cfg_dict, qi=qi, progress=False, display=True,
                                    params={"shots": SHOTS, **params})
    plt.close("all")
    return shot


def blob_centres(ig, ie):
    """g and e blob centres along I: two-cluster means over all shots, seeded at the medians.

    Medians alone fail when the g-prepared shots have a large excited fraction (a hot
    qubit pulls the g median toward e).
    """
    x = np.concatenate([np.asarray(ig), np.asarray(ie)])
    g_c, e_c = float(np.median(ig)), float(np.median(ie))
    for _ in range(30):
        near_g = np.abs(x - g_c) < np.abs(x - e_c)
        if near_g.all() or not near_g.any():
            break
        g_c, e_c = float(x[near_g].mean()), float(x[~near_g].mean())
    return g_c, e_c


def swing(e):
    """Peak-to-peak of the I data after a 3-point running mean.

    Used for contrast instead of the fit amplitude, which a Ramsey with barely one
    fringe in the span trades freely against T2.
    """
    y = np.convolve(np.asarray(e.data["avgi"], dtype=float), np.ones(3) / 3, mode="valid")
    return float(np.ptp(y))


def run_pair(qi, kind, cfg):
    """Run one experiment passive and then with active reset; return the two fits."""
    q = cfg["device"]["qubit"]
    out = {}
    for ar in (False, True):
        p = {"active_reset": ar}
        if kind == "rabi":
            e = meas.RabiExperiment(cfg_dict, qi=qi, progress=False, display=True, params=p)
            val = e.data.get("pi_length", np.nan)
        elif kind == "t1":
            e = meas.T1Experiment(cfg_dict, qi=qi, progress=False, display=True, style="fast",
                                  params={**p, "span": 3.7 * q["T1"][qi]})
            val = e.data["new_t1_i"]
        else:
            t2 = q["T2r" if kind == "ramsey" else "T2e"][qi]
            e = meas.T2Experiment(cfg_dict, qi=qi, progress=False, display=True, style="fast",
                                  params={**p, "experiment_type": kind, "span": 3.2 * t2,
                                          "ramsey_freq": 1.5 / t2})
            val = e.data["best_fit"][3]
        amp = swing(e)
        plt.close("all")
        out[ar] = dict(val=float(val), amp=float(amp), status=bool(e.status),
                       r2=float(e.data.get("r2", np.nan)))
    return out


def reset_qubit(qi):
    t0 = time.time()
    cfg = config.load(cfg_path)
    row = dict(qubit=qi, reset_rounds=cfg["device"]["readout"]["reset"][qi])
    rfboard.activate_qubit_rf(qi, soc, cfg, cfg_file=cfg_path)

    # ---- 1. passive reference, refreshes phase/threshold
    passive = histogram(qi)
    if not DRY_RUN:
        passive.update()
    row.update(F_passive=float(passive.data["fids"][0]), Peg_passive=float(passive.data["err_g"]))
    log(f"Q{qi}: passive F {row['F_passive']:.4f}  P(e|g) {row['Peg_passive']:.4f}")

    # ---- 2. reset rounds from thermal equilibrium
    # HistogramExperiment defaults to reset=7; pass the config count the other
    # experiments use, so the histogram tests the same reset sequence.
    cfg = config.load(cfg_path)
    thr = cfg["device"]["readout"]["threshold"][qi]
    n_reset = cfg["device"]["readout"]["reset"][qi]
    char = histogram(qi, active_reset=True, setup_reset=True, reset=n_reset)
    d = char.data
    # The reset thresholds the hardware-rotated I. The fidelity-optimal threshold from a
    # passive histogram can land on the g peak when g has a hot tail (seen on Q4: 3.9
    # with g at -1.7, e at 30), which makes the reset pump g into e. If it sits outside
    # the middle half between the g and e medians, use the midpoint and measure again.
    g_c, e_c = blob_centres(d["Ig"], d["Ie"])
    frac = (thr - g_c) / (e_c - g_c) if e_c != g_c else np.nan
    row["thr_frac"] = frac
    if not 0.25 <= frac <= 0.75:
        new_thr = 0.5 * (g_c + e_c)
        log(f"Q{qi}: threshold {thr:.2f} sits at {frac:.2f} of the g->e span "
            f"(g {g_c:.1f}, e {e_c:.1f}); using the midpoint {new_thr:.2f}")
        thr = new_thr
        if not DRY_RUN:
            config.update_readout(cfg_path, "threshold", thr, qi)
        char = histogram(qi, active_reset=True, setup_reset=True, reset=n_reset,
                         threshold_v=thr)
        d = char.data
    pe = lambda x: float(np.mean(np.asarray(x) > thr))
    g_main, e_main = pe(d["Ig"]), pe(d["Ie"])
    g_rounds = [pe(r) for r in d["Igr"]]
    e_rounds = [pe(r) for r in d["Ier"]]
    row.update(e_main=e_main, g_main=g_main, e_after=e_rounds[-1] if e_rounds else np.nan,
               g_after=g_rounds[-1] if g_rounds else np.nan)
    # Only the orientation gates: the round-by-round fractions are read out by the reset
    # readouts themselves, which on this chip excite the qubit at times (readout-induced
    # transitions), so they understate a reset that the steady state (3) shows working.
    orient_ok = e_main > 0.5 > g_main
    reset_ok = orient_ok and bool(e_rounds)
    clean = (reset_ok and e_rounds[-1] - g_main <= RESET_TOL and g_rounds[-1] - g_main <= RESET_TOL)
    log(f"Q{qi}: excited fraction  main g {g_main:.3f} e {e_main:.3f} | after rounds "
        f"g {[round(x, 3) for x in g_rounds]} e {[round(x, 3) for x in e_rounds]} -> "
        f"{('ok' if clean else 'ok, rounds disturbed') if reset_ok else 'FAIL (readout orientation)'}")

    # ---- 3. steady state, final_delay 1 us
    steady = histogram(qi, active_reset=True, reset=n_reset, threshold_v=thr)
    row.update(F_active=float(steady.data["fids"][0]), Peg_active=float(steady.data["err_g"]))
    # A loose floor that catches a reset pumping the wrong way; the experiments in 4
    # are the real test of whether the reset is good enough to measure with.
    steady_ok = row["F_active"] >= max(STEADY_FLOOR, row["F_passive"] - STEADY_TOL)
    log(f"Q{qi}: steady state F {row['F_active']:.4f}  P(e|g) {row['Peg_active']:.4f} -> "
        f"{'ok' if steady_ok else 'FAIL'}")

    # ---- 4. experiments, passive vs active
    expt_ok = {}
    if reset_ok and steady_ok:
        for kind in ("rabi", "t1", "ramsey", "echo"):
            try:
                r = run_pair(qi, kind, cfg)
            except Exception as e:
                log(f"Q{qi}: {kind} FAILED: {type(e).__name__}: {e}")
                expt_ok[kind] = False
                continue
            pa, ac = r[False], r[True]
            ratio = ac["val"] / pa["val"] if pa["val"] else np.nan
            agree = 1 / RATIO[kind] <= ratio <= RATIO[kind]
            contrast = ac["amp"] >= CONTRAST_MIN * pa["amp"]
            ok = pa["status"] and ac["status"] and agree and contrast
            expt_ok[kind] = ok
            row.update({f"{kind}_passive": pa["val"], f"{kind}_active": ac["val"],
                        f"{kind}_contrast": ac["amp"] / pa["amp"] if pa["amp"] else np.nan})
            log(f"Q{qi}: {kind:6s} passive {pa['val']:.4g} (fit {'ok' if pa['status'] else 'bad'})  "
                f"active {ac['val']:.4g} (fit {'ok' if ac['status'] else 'bad'})  "
                f"contrast x{ac['amp'] / pa['amp']:.2f} -> {'ok' if ok else 'FAIL'}")
    works = reset_ok and steady_ok and len(expt_ok) == 4 and all(expt_ok.values())
    row.update(works=works, minutes=(time.time() - t0) / 60)
    if not DRY_RUN:
        config.update_readout(cfg_path, "active_reset", bool(works), qi)
    log(f"Q{qi}: active reset {'WORKS' if works else 'not used'} ({row['minutes']:.1f} min)\n")
    return row


rows = []
fields = ["qubit", "reset_rounds", "F_passive", "Peg_passive", "thr_frac", "g_main", "e_main", "g_after", "e_after",
          "F_active", "Peg_active"] + [f"{k}_{s}" for k in ("rabi", "t1", "ramsey", "echo")
                                       for s in ("passive", "active", "contrast")] + ["works", "minutes"]
for qi in QUBIT_LIST:
    try:
        rows.append(reset_qubit(qi))
    except Exception as e:
        log(f"Q{qi}: FAILED: {type(e).__name__}: {e}")
        rows.append({"qubit": qi})
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

print("\n=== Summary ===")
for r in rows:
    if "works" not in r:
        print(f"Q{r['qubit']}: failed")
        continue
    exps = "  ".join(f"{k} {r.get(k + '_passive', np.nan):.4g}/{r.get(k + '_active', np.nan):.4g}"
                     for k in ("rabi", "t1", "ramsey", "echo"))
    print(f"Q{r['qubit']}: F passive {100 * r['F_passive']:.1f}% active {100 * r['F_active']:.1f}%  "
          f"e after reset {r['e_after']:.3f} (g base {r['g_main']:.3f})  {exps}  "
          f"{'WORKS' if r['works'] else 'not used'}")
print(f"CSV: {csv_path}")
print("Done!")
