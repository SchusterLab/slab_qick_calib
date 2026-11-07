"""
Optimize the readout for active reset on the S130 Quad2 10x10 qubits.

Active reset reads the qubit after every shot and plays a conditional pi pulse,
device.readout.reset times, then waits device.readout.reset_delay before the next
shot. Whether that works on this chip is decided mostly by the readout: false
positives pump g into e, and readout-induced transitions to a third state (which a
g-e pi pulse cannot undo) pile up when the loop runs with a short final delay.

The score everywhere is the steady-state fidelity with active reset: a
HistogramExperiment with active_reset on, where every shot starts right after the
previous shot's reset. It covers both how well the reset prepares g and how well the
readout discriminates.

For each qubit:
  0. Passive baseline at the config readout (a hot episode defers the qubit once).
  1. Readout frequency: the config value against FREQ_CANDIDATES (the 2026-10-21
     fidelity optimum), both 10k-shot passive; move only on a > 2 sigma win.
  2. For each readout gain in GAIN_FACTORS x the config gain:
       a. passive histogram -> the phase and threshold the reset needs at that gain (the
          blobs move with gain). Hot or fit-less levels are re-measured once, then
          skipped; a threshold outside the middle half of the g-e cluster span is
          replaced by the midpoint (a passive cut on the g peak pumps g into e).
       b. steady-state active-reset histograms for every reset count in RESET_COUNTS and
          final delay in RESET_DELAYS, then a threshold scan (THR_OFFSETS x the blob width,
          extended once past an edge) at that gain's best count and delay.
  3. Pick: within BAND_SIGMA of the best, fewest rounds, then the LONGER delay (robust to
     the third-state build-up), then the lower gain, then the smaller threshold offset.
  4. Confirmation: CONFIRM_REPEATS interleaved pairs, passive at the best passive readout
     vs active reset at the pick. Win = every pair favours active reset and the median
     difference beats both the shot noise and half the pair-to-pair spread.
  5. Winners are confirmed again at least RECONFIRM_AFTER_MIN later (episodes come and go).
     A second win writes everything that was validated in one config save (frequency,
     gain, the level passive's phase/threshold/means/sigma/tm/fidelity, reset_thr_offset,
     reset, reset_delay, active_reset True), then runs active reset once through the
     config path; if that falls short the qubit's old values are restored.
Qubits that stay passive get no config writes (the user's rule).

The reset's ring-down wait (extra_delay = 0.2 + 1.55/kappa) comes from device.readout.kappa
as in every experiment; a kappa outside KAPPA_SANE falls back to KAPPA_REF here, and is
written along with the rest for a winner.

Usage:
    python -u scripts/run_ar_readout_opt_S130_Quad2.py              # Q1-Q5
    python -u scripts/run_ar_readout_opt_S130_Quad2.py 3 4          # some qubits
    python -u scripts/run_ar_readout_opt_S130_Quad2.py --dry-run 2  # no config writes at all

Output: the usual single_shot* files, images/readout_opt/ar_opt_q<qi>_<stamp>.png,
ar_opt_<stamp>.csv (every point) and ar_opt_summary_<stamp>.csv.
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
DEFAULT_QUBITS = [1, 2, 3, 4, 5]   # Q0's readout (~40-50 %) is too weak to steer a reset

LEVEL_SHOTS = 5000         # per state: gain-level passives, grid points, threshold scans
CHECK_SHOTS = 10000        # baseline, frequency candidate, confirmation pairs, final check
# fidelity optimum from the 2026-10-21 recalibration (readout_opt_2026_10_21_11_42_57.csv)
FREQ_CANDIDATES = {0: 6580.0498, 1: 6674.8801, 2: 6776.9744, 3: 6848.3897, 4: 6942.8161, 5: 7036.2350}
SAME_FREQ_TOL = 0.03       # MHz; candidates closer than this to the config are not re-measured
GAIN_FACTORS = [1.0, 0.85, 0.7]
RESET_COUNTS = [1, 2, 3, 4, 5]
RESET_DELAYS = [1.0, 100.0]          # us after the last reset round
THR_OFFSETS = [-0.6, -0.3, 0.0, 0.3, 0.6]   # x the passive blob width (sigma)
THR_EXTEND = [0.9, 1.2]              # added on a side whose edge holds the scan maximum
BAND_SIGMA = 2.0           # tie band, in binomial standard errors of one point
CONFIRM_REPEATS = 3
RECONFIRM_AFTER_MIN = 15.0
HOT_PEG = 0.10             # passive P(e|g) above this, and > 1.5 P(g|e): hot episode
MIN_CONTRAST = 0.3
KAPPA_SANE = (0.15, 1.0)   # MHz; outside this the config kappa is a bad fit
KAPPA_REF = {0: 0.4972, 1: 0.4363, 2: 0.4162, 3: 0.3131, 4: 0.314, 5: 0.511}  # 2026-10-16
FIELD_DEFAULTS = {"reset_delay": 1.0, "reset_thr_offset": 0.0}   # new per-qubit fields
BUSY_SECONDS = 120         # newer data/images files than this = a notebook is measuring

# ---------------------------------------------------------------- arguments
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY_RUN = "--dry-run" in sys.argv
QUBIT_LIST = list(dict.fromkeys(int(a) for a in args)) or DEFAULT_QUBITS

# ---------------------------------------------------------------- board-busy guard
def _newest_mtime(folder):
    try:   # scandir reads mtimes from the directory listing: fast on the H: network drive
        with os.scandir(folder) as it:
            return max((e.stat().st_mtime for e in it if e.is_file()), default=0)
    except OSError:
        return 0


_newest = max(_newest_mtime(os.path.join(EXPT_PATH, d)) for d in ("data", "images"))
if time.time() - _newest < BUSY_SECONDS:
    sys.exit(f"Aborting: a file in {EXPT_PATH} was written {time.time() - _newest:.0f} s ago; "
             f"a notebook may be measuring on the board.")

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
grid_csv = os.path.join(summary_dir, f"ar_opt_{stamp}.csv")
summary_csv = os.path.join(summary_dir, f"ar_opt_summary_{stamp}.csv")

print(f"Connected to {auto_cfg['aliases']['soc']} at {auto_cfg['aliases']['ip']}:{NS_PORT}")
print(f"Config: {cfg_path}{'  (DRY RUN, no config writes at all)' if DRY_RUN else ''}")
print(f"Qubits: {QUBIT_LIST}\n")


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def fid_sigma(fid, shots):
    """Binomial standard error of F = 1 - P(e|g) - P(g|e), errors split evenly."""
    p = np.clip((1 - fid) / 2, 1e-4, 0.5)
    return np.sqrt(2 * p * (1 - p) / shots)


def scores(shot):
    d = shot.data
    return float(d["fids"][0]), float(d["err_g"]), float(d["err_e"])


def is_hot(peg, pge):
    return peg > HOT_PEG and peg > 1.5 * pge


FIT_KEYS = ("g_mean", "e_mean", "sigma", "tm")


def passive(qi, shots, freq=None, gain=None, display=False):
    params = {"shots": shots}
    if freq is not None:
        params["frequency"] = freq
    if gain is not None:
        params["gain"] = gain
    shot = meas.HistogramExperiment(cfg_dict, qi=qi, progress=False, display=display, params=params)
    plt.close("all")
    return shot


def active(qi, shots, freq, gain, n_reset, delay, thr, phase, extra_delay):
    """Steady-state active-reset histogram with the reset settings given (all in memory)."""
    shot = meas.HistogramExperiment(
        cfg_dict, qi=qi, go=False, progress=False, display=False,
        params={"shots": shots, "frequency": freq, "gain": gain, "active_reset": True,
                "reset": int(n_reset), "threshold_v": float(thr), "extra_delay": float(extra_delay)})
    ro = shot.cfg.device.readout
    ro.phase[qi] = float(phase)                      # the hardware rotation the threshold lives in
    ro["reset_delay"] = [float(delay)] * len(ro.gain)  # read by _get_final_delay in acquire
    shot.go(analyze=True, display=False, progress=False, save=True)
    plt.close("all")
    return shot


def blob_centres(xg, xe):
    """g and e centres along the rotated I: two-cluster means over all shots, seeded at the
    medians (medians alone are biased by a hot g population)."""
    x = np.concatenate([np.asarray(xg), np.asarray(xe)])
    g_c, e_c = float(np.median(xg)), float(np.median(xe))
    for _ in range(30):
        near_g = np.abs(x - g_c) < np.abs(x - e_c)
        if near_g.all() or not near_g.any():
            break
        g_c, e_c = float(x[near_g].mean()), float(x[~near_g].mean())
    return g_c, e_c


def sane_threshold(shot):
    """The passive threshold, or the g-e midpoint if it sits outside the middle half of the
    cluster span. Uses the analysis' own rotation (angle in degrees, I cos - Q sin)."""
    d = shot.data
    th = np.radians(float(d["angle"]))
    xg = np.asarray(d["Ig"]) * np.cos(th) - np.asarray(d["Qg"]) * np.sin(th)
    xe = np.asarray(d["Ie"]) * np.cos(th) - np.asarray(d["Qe"]) * np.sin(th)
    g_c, e_c = blob_centres(xg, xe)
    thr = float(d["thresholds"][0])
    frac = (thr - g_c) / (e_c - g_c) if e_c != g_c else np.nan
    if 0.25 <= frac <= 0.75:
        return thr, frac, False, g_c, e_c
    return 0.5 * (g_c + e_c), frac, True, g_c, e_c


def paired_win(Fp, Fa):
    """Every pair must favour active reset, and the median difference must beat both the
    shot noise of one pair and half the pair-to-pair spread."""
    d = np.asarray(Fa) - np.asarray(Fp)
    s = np.hypot(fid_sigma(np.median(Fp), CHECK_SHOTS), fid_sigma(np.median(Fa), CHECK_SHOTS))
    margin = max(s, (d.max() - d.min()) / 2)
    return bool(np.all(d > 0) and np.median(d) > margin), float(np.median(d)), float(margin)


def confirm(qi, f_pas, g_pas, pick, tag):
    Fp, Fa = [], []
    for rep in range(CONFIRM_REPEATS):
        Fp.append(scores(passive(qi, CHECK_SHOTS, freq=f_pas, gain=g_pas))[0])
        Fa.append(scores(active(qi, CHECK_SHOTS, pick["freq"], pick["gain"], pick["n"], pick["delay"],
                                pick["thr"], pick["phase"], pick["extra_delay"]))[0])
        log(f"Q{qi}:   {tag} {rep + 1}/{CONFIRM_REPEATS}: passive {Fp[-1]:.4f}  active reset {Fa[-1]:.4f}")
    win, dmed, margin = paired_win(Fp, Fa)
    log(f"Q{qi}: {tag}: median passive {np.median(Fp):.4f}, active reset {np.median(Fa):.4f}, "
        f"paired difference {dmed:+.4f} (needs > {margin:.4f}, all pairs > 0) -> "
        f"{'active reset wins' if win else 'passive stays'}")
    return win, Fp, Fa


def write_fields(qi, fields):
    """Set device.readout[field][qi] for every field in ONE load-modify-save. Missing per-qubit
    fields are created with FIELD_DEFAULTS for all qubits. Returns the previous values."""
    c = config.load(cfg_path)
    ro = c["device"]["readout"]
    n = len(ro["gain"])
    old = {}
    for k, v in fields.items():
        if k not in ro or not isinstance(ro[k], list):
            ro[k] = [FIELD_DEFAULTS.get(k, float("nan"))] * n
        old[k] = ro[k][qi]
        ro[k][qi] = v if isinstance(v, (bool, int, np.bool_)) else config.format_value(float(v))
        print(f"*Set cfg device.readout {qi} {k} to {ro[k][qi]} from {old[k]}*")
    config.save(c, cfg_path)
    return old


grid_rows, summary_rows = [], []
grid_fields = ["qubit", "stage", "freq", "gain", "reset", "delay", "thr_offset", "thr", "phase",
               "F", "P_e_given_g", "P_g_given_e"]
summary_fields = ["qubit", "ar_already_on", "base_F", "base_Peg", "freq_cfg", "freq_new", "gain_cfg",
                  "gain_new", "reset_cfg", "reset_new", "delay_new", "thr_offset_sigma", "F_passive_med",
                  "F_ar_med", "win1", "win2", "verify_F", "written", "restored", "deferred", "minutes",
                  "note"]


def write_csv(path, fields, rows):
    try:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    except OSError as e:      # an H: drive drop must not end the run
        log(f"(could not write {os.path.basename(path)}: {e})")


def add_note(row, text):
    row["note"] = (row.get("note") + "; " if row.get("note") else "") + text


def optimize_ar(qi, row, allow_hot=False):
    """Fills `row` as it goes (so a failure keeps what is known). Returns the pick to
    re-confirm, or None."""
    t0 = time.time()
    cfg = config.load(cfg_path)
    ro = cfg["device"]["readout"]
    f0, g0, l0 = ro["frequency"][qi], ro["gain"][qi], ro["readout_length"][qi]
    kappa = abs(ro["kappa"][qi])
    row.update(qubit=qi, ar_already_on=bool(ro["active_reset"][qi]), freq_cfg=f0, gain_cfg=g0,
               reset_cfg=int(ro["reset"][qi]))
    kappa_fallback = not KAPPA_SANE[0] <= kappa <= KAPPA_SANE[1]
    if kappa_fallback:
        add_note(row, f"config kappa {kappa:.3g} MHz looks like a bad fit; used {KAPPA_REF[qi]} MHz")
        kappa = KAPPA_REF[qi]
    extra_delay = 0.2 + 1.55 / kappa
    if row["ar_already_on"]:
        add_note(row, "active reset was already on: compared as usual, never switched off here")
    rfboard.activate_qubit_rf(qi, soc, cfg, cfg_file=None if DRY_RUN else cfg_path)
    log(f"Q{qi}: start  freq {f0:.4f}  gain {g0:.4f}  len {l0:.2f} us  ring-down wait {extra_delay:.2f} us"
        f"{'  (' + row['note'] + ')' if row.get('note') else ''}")

    # ---- 0. passive baseline
    base = passive(qi, CHECK_SHOTS, display=True)
    F_b, peg_b, pge_b = scores(base)
    row.update(base_F=F_b, base_Peg=peg_b)
    log(f"Q{qi}: passive baseline F {F_b:.4f}  P(e|g) {peg_b:.3f}  P(g|e) {pge_b:.3f}")
    if is_hot(peg_b, pge_b) and not allow_hot:
        log(f"Q{qi}: hot episode, retrying at the end\n")
        row["deferred"] = True
        return None
    if F_b < MIN_CONTRAST:
        add_note(row, "no contrast at the config readout")
        log(f"Q{qi}: no contrast; skipping\n")
        return None

    # ---- 1. readout frequency: config value against the fidelity optimum of 10-21
    f_best, best_shot = f0, base
    f_alt = FREQ_CANDIDATES.get(qi)
    if f_alt is not None and abs(f_alt - f0) > SAME_FREQ_TOL:
        alt = passive(qi, CHECK_SHOTS, freq=f_alt)
        F_a, peg_a, pge_a = scores(alt)
        s = np.hypot(fid_sigma(F_b, CHECK_SHOTS), fid_sigma(F_a, CHECK_SHOTS))
        moved = F_a > F_b + 2 * s and not is_hot(peg_a, pge_a)
        log(f"Q{qi}: frequency {f_alt:.4f}: passive F {F_a:.4f} vs {F_b:.4f} at {f0:.4f} -> "
            f"{'use ' + format(f_alt, '.4f') if moved else 'keep ' + format(f0, '.4f')}")
        grid_rows.append(dict(qubit=qi, stage="freq", freq=f_alt, gain=g0, F=F_a, P_e_given_g=peg_a,
                              P_g_given_e=pge_a))
        if moved:
            f_best, best_shot = f_alt, alt
    grid_rows.append(dict(qubit=qi, stage="freq", freq=f0, gain=g0, F=F_b, P_e_given_g=peg_b,
                          P_g_given_e=pge_b))
    row["freq_new"] = f_best

    # ---- 2. per gain level: passive -> phase/threshold, then reset grid and threshold scan
    levels, points = [], []
    for k in GAIN_FACTORS:
        g = float(np.clip(g0 * k, 1e-3, 0.95))
        p = best_shot if k == 1.0 else None
        for attempt in (1, 2):
            if p is None:
                p = passive(qi, LEVEL_SHOTS, freq=f_best, gain=g)
            Fp, pegp, pgep = scores(p)
            bad = [key for key in FIT_KEYS if key not in p.data]
            if not bad and not is_hot(pegp, pgep):
                break
            log(f"Q{qi}:   gain {g:.4f}: {'hot' if is_hot(pegp, pgep) else 'fit failed'} "
                f"(P(e|g) {pegp:.3f}){', re-measuring' if attempt == 1 else ', skipping this gain'}")
            p = None
        if p is None:
            continue
        thr, frac, clamped, g_c, e_c = sane_threshold(p)
        phase, sig = float(p.data["angle"]), float(p.data["sigma"])
        lev = dict(index=len(levels), gain=g, shot=p, F=Fp, thr=thr, phase=phase, sigma=sig)
        levels.append(lev)
        grid_rows.append(dict(qubit=qi, stage="passive", freq=f_best, gain=g, thr=thr, phase=phase,
                              F=Fp, P_e_given_g=pegp, P_g_given_e=pgep))
        log(f"Q{qi}:   gain {g:.4f}: passive F {Fp:.4f}, threshold {thr:.2f} at {frac:.2f} of the g-e span"
            f"{' (clamped to the midpoint)' if clamped else ''}, phase {phase:.1f}")

        level_pts = []
        for n in RESET_COUNTS:
            for dly in RESET_DELAYS:
                a = active(qi, LEVEL_SHOTS, f_best, g, n, dly, thr, phase, extra_delay)
                Fa, pega, pgea = scores(a)
                pt = dict(F=Fa, peg=pega, pge=pgea, gain=g, n=n, delay=dly, off=0.0, level=lev["index"])
                level_pts.append(pt)
                grid_rows.append(dict(qubit=qi, stage="ar", freq=f_best, gain=g, reset=n, delay=dly,
                                      thr_offset=0.0, thr=thr, phase=phase, F=Fa, P_e_given_g=pega,
                                      P_g_given_e=pgea))
        lb = max(level_pts, key=lambda pt: (pt["F"], -pt["n"], pt["delay"]))
        offs, scan = list(THR_OFFSETS), {}
        for attempt in range(2):
            for off in offs:
                if off in scan:
                    continue
                a = active(qi, LEVEL_SHOTS, f_best, g, lb["n"], lb["delay"], thr + off * sig, phase,
                           extra_delay)
                Fa, pega, pgea = scores(a)
                scan[off] = dict(F=Fa, peg=pega, pge=pgea, gain=g, n=lb["n"], delay=lb["delay"], off=off,
                                 level=lev["index"])
                grid_rows.append(dict(qubit=qi, stage="threshold", freq=f_best, gain=g, reset=lb["n"],
                                      delay=lb["delay"], thr_offset=off, thr=thr + off * sig, phase=phase,
                                      F=Fa, P_e_given_g=pega, P_g_given_e=pgea))
            top = max(scan, key=lambda o: scan[o]["F"])
            if attempt == 1:
                if top in (max(scan), min(scan)):
                    add_note(row, f"gain {g:.3f}: threshold optimum at the {top:+.1f} sigma scan edge")
                break
            if top == max(scan):
                offs = list(THR_EXTEND)
            elif top == min(scan):
                offs = [-o for o in THR_EXTEND]
            else:
                break
            log(f"Q{qi}:   gain {g:.4f}: threshold-scan maximum at the {top:+.1f} sigma edge, extending")
        lev["scan"] = scan
        level_pts += [v for o, v in scan.items() if o != 0.0]
        points += level_pts
        best_here = max(level_pts, key=lambda pt: pt["F"])
        log(f"Q{qi}:   gain {g:.4f}: best with reset {best_here['F']:.4f} at {best_here['n']} rounds, "
            f"{best_here['delay']:.0f} us, threshold {best_here['off']:+.1f} sigma")
        write_csv(grid_csv, grid_fields, grid_rows)
    if not points:
        add_note(row, "no usable gain level")
        return None

    # ---- 3. pick: fewest rounds, longer delay, lower gain, smaller offset within the band
    Fmax = max(pt["F"] for pt in points)
    band = BAND_SIGMA * fid_sigma(Fmax, LEVEL_SHOTS)
    best = min((pt for pt in points if pt["F"] >= Fmax - band),
               key=lambda pt: (pt["n"], -pt["delay"], pt["gain"], abs(pt["off"])))
    lev = levels[best["level"]]
    pick = dict(freq=f_best, gain=best["gain"], n=best["n"], delay=best["delay"], off=best["off"],
                thr=lev["thr"] + best["off"] * lev["sigma"], phase=lev["phase"], extra_delay=extra_delay,
                level=lev, kappa=kappa if kappa_fallback else None)
    row.update(gain_new=pick["gain"], reset_new=pick["n"], delay_new=pick["delay"],
               thr_offset_sigma=pick["off"])
    log(f"Q{qi}: best {Fmax:.4f}; pick gain {pick['gain']:.4f}, {pick['n']} rounds, {pick['delay']:.0f} us, "
        f"threshold {pick['thr']:.2f} ({pick['off']:+.1f} sigma), point F {best['F']:.4f}")

    # ---- 4. first confirmation against the best passive readout
    win1, Fp, Fa = confirm(qi, f_best, g0, pick, "confirm")
    row.update(win1=win1, F_passive_med=float(np.median(Fp)), F_ar_med=float(np.median(Fa)),
               minutes=(time.time() - t0) / 60)
    safe_figure(qi, levels, points, pick, row)
    log(f"Q{qi}: done in {row['minutes']:.1f} min{' (re-confirming later)' if win1 else ''}\n")
    if win1:
        pick.update(t_confirm=time.time(), f_pas=f_best, g_pas=g0)
        return pick
    return None


def reconfirm_and_write(qi, row, pick):
    cfg = config.load(cfg_path)
    rfboard.activate_qubit_rf(qi, soc, cfg, cfg_file=None if DRY_RUN else cfg_path)
    log(f"Q{qi}: second confirmation ({(time.time() - pick['t_confirm']) / 60:.0f} min after the first)")
    win2, Fp, Fa = confirm(qi, pick["f_pas"], pick["g_pas"], pick, "re-confirm")
    row["win2"] = win2
    if not win2 or DRY_RUN:
        if win2:
            add_note(row, "would be enabled (dry run)")
        return
    lev = pick["level"]
    pd = lev["shot"].data
    fields = {"frequency": pick["freq"], "gain": pick["gain"], "phase": lev["phase"],
              "threshold": lev["thr"], "reset_thr_offset": pick["off"] * lev["sigma"],
              "fidelity": float(pd["fids"][0]), "g_mean": float(pd["g_mean"]),
              "e_mean": float(pd["e_mean"]), "sigma": float(pd["sigma"]), "tm": float(pd["tm"]),
              "reset": int(pick["n"]), "reset_delay": float(pick["delay"]), "active_reset": True}
    if pick.get("kappa"):
        fields["kappa"] = pick["kappa"]
    old = write_fields(qi, fields)
    row["written"] = True
    # one run through the config path, exactly as experiments will use it
    try:
        v = meas.HistogramExperiment(cfg_dict, qi=qi, progress=False, display=True,
                                     params={"shots": CHECK_SHOTS, "active_reset": True, "reset": int(pick["n"])})
        plt.close("all")
        Fv = scores(v)[0]
    except Exception as e:
        Fv = float("nan")
        log(f"Q{qi}: check through the config failed: {type(e).__name__}: {e}")
    row["verify_F"] = Fv
    need = np.median(Fa) - BAND_SIGMA * fid_sigma(np.median(Fa), CHECK_SHOTS)
    if np.isfinite(Fv) and Fv >= need and Fv > np.median(Fp):
        log(f"Q{qi}: active reset from the config reads {Fv:.4f} (needs >= {need:.4f} and > passive "
            f"{np.median(Fp):.4f}) -> ENABLED\n")
        return
    write_fields(qi, {k: v for k, v in old.items()})
    row.update(written=False, restored=True)
    add_note(row, f"config check {Fv:.4f} fell short; old values restored")
    log(f"Q{qi}: active reset from the config reads {Fv:.4f}, short of {need:.4f} / passive "
        f"{np.median(Fp):.4f}: old values restored, active reset stays off\n")


def safe_figure(qi, levels, points, pick, row):
    try:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        colors = ["#2a78d6", "#eb6834", "#1baf7a"]
        for lev in levels:
            c = colors[lev["index"] % 3]
            for dly, ls in zip(RESET_DELAYS, ("-", "--")):
                pts = sorted((p for p in points if p["level"] == lev["index"] and p["delay"] == dly
                              and p["off"] == 0.0), key=lambda p: p["n"])
                ax[0].plot([p["n"] for p in pts], [100 * p["F"] for p in pts], "o" + ls, color=c,
                           label=f"gain {lev['gain']:.3f}, {dly:.0f} µs delay")
                ax[1].plot([p["n"] for p in pts], [100 * p["peg"] for p in pts], "o" + ls, color=c)
            ax[0].axhline(100 * lev["F"], color=c, ls=":", lw=1)
            sc = sorted(lev["scan"].items())
            ax[2].plot([o for o, _ in sc], [100 * v["F"] for _, v in sc], "o-", color=c,
                       label=f"gain {lev['gain']:.3f}")
        ax[0].set_xlabel("Reset rounds")
        ax[0].set_ylabel("Fidelity with active reset (%)")
        ax[0].legend(fontsize=7)
        ax[1].set_xlabel("Reset rounds")
        ax[1].set_ylabel("P(e|g) with active reset (%)")
        ax[2].set_xlabel("Reset threshold offset (blob widths)")
        ax[2].set_ylabel("Fidelity with active reset (%)")
        ax[2].legend(fontsize=7)
        ax[2].text(0.02, 0.03, f"Q{qi}  passive {100 * row['F_passive_med']:.1f}%  active reset "
                   f"{100 * row['F_ar_med']:.1f}%  pick: {pick['n']} rounds, {pick['delay']:.0f} µs, "
                   f"gain {pick['gain']:.3f}", transform=ax[2].transAxes, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(summary_dir, f"ar_opt_q{qi}_{stamp}.png"), dpi=110)
    except Exception as e:
        log(f"(summary figure for Q{qi} failed: {e})")
    finally:
        plt.close("all")


rows, pending = {}, []
queue = [(qi, False) for qi in QUBIT_LIST]
while queue:
    qi, last_try = queue.pop(0)
    row = rows.setdefault(qi, {"qubit": qi})
    row.pop("deferred", None)
    try:
        pick = optimize_ar(qi, row, allow_hot=last_try)
        if pick is not None:
            pending.append((qi, pick))
    except Exception as e:
        log(f"Q{qi}: FAILED: {type(e).__name__}: {e}")
        add_note(row, f"failed: {e}")
    if row.get("deferred"):
        queue.append((qi, True))
    write_csv(summary_csv, summary_fields, list(rows.values()))
    write_csv(grid_csv, grid_fields, grid_rows)

for qi, pick in pending:
    wait = RECONFIRM_AFTER_MIN * 60 - (time.time() - pick["t_confirm"])
    if wait > 0:
        log(f"Q{qi}: waiting {wait / 60:.1f} min before the second confirmation")
        time.sleep(wait)
    try:
        reconfirm_and_write(qi, rows[qi], pick)
    except Exception as e:
        log(f"Q{qi}: FAILED in the second confirmation: {type(e).__name__}: {e}")
        add_note(rows[qi], f"second confirmation failed: {e}")
    write_csv(summary_csv, summary_fields, list(rows.values()))

print("\n=== Summary ===")
for qi in QUBIT_LIST:
    r = rows.get(qi, {})
    if "F_ar_med" not in r:
        print(f"Q{qi}: {r.get('note') or ('deferred, not measured' if r.get('deferred') else 'not measured')}")
        continue
    state = ("ENABLED" if r.get("written") else "restored, stays off" if r.get("restored")
             else "won twice (dry run)" if r.get("win2") else "won once, lost the re-confirmation"
             if r.get("win1") else "passive stays")
    print(f"Q{qi}: passive {100 * r['F_passive_med']:.1f}%  active reset {100 * r['F_ar_med']:.1f}%  "
          f"(freq {r['freq_new']:.4f}, gain {r['gain_new']:.3f}, {r['reset_new']} rounds, "
          f"{r['delay_new']:.0f} us, threshold {r['thr_offset_sigma']:+.1f} sigma)  {state}"
          f"{'  [' + r['note'] + ']' if r.get('note') else ''}")
print(f"CSV: {summary_csv}")
print("Done!")
