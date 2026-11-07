"""
CPMG on all six qubits of S130 Quad2 (10x10 chip), for CPMG noise spectroscopy.

For each qubit: switch the RF board to it, optionally retune the pi pulse
(--retune), take a T1, run T2Experiment with experiment_type='cpmg' at every N
in NUM_PI (with another T1 after N = T1_MID_AFTER), take a last T1, then turn
the runs into the frequency-noise spectrum with analysis.noise_spectroscopy,
using the mean of the good fresh T1s (the config T1 if none is good).

Retune (--retune), written to the config only when the fit passes:
    1. Ramsey at COARSE_RAMSEY_FREQ detuning: unambiguous for drifts below it
    2. Ramsey at 1.5/T2r detuning (the notebook default), only if 1 passed
    3. amplitude Rabi (max_gain 1, as in the notebook) for the pi_ge gain
Without --retune nothing is written to the config.

Sweep recipe (CLAUDE.md, CPMG section):
    start = START_GAP * t_pi * N, so the gap between pulses at the first point
            is START_GAP pulse lengths
    span  = SPAN_MULT * T2e from the config, the same for every N (not chained
            from the previous fit)
    expts = at least EXPTS_SMALL_N points for N <= 200 and EXPTS_LARGE_N above,
            adjusted so the swept half-segment tau = wait/(2N) steps by a whole
            number of tProc cycles (qick rounds the step otherwise, and at large
            N that changes the span); never fewer than EXPTS_MIN, which at
            large N stretches the span (one cycle of tau is 2N cycles of wait)
    ramsey_freq = 1.5/T2e, lowered where the wait step is coarse so a fringe
            period spans at least PTS_PER_FRINGE points
    reps  = the T2Experiment default, times REPS_MULT_LARGE_N for N >= LARGE_N
            (the pulse train alone takes 3*t_pi*N, so the signal there is small)

Each run is refitted with a free-amplitude decaying sine (fitdecaysin bounds the
amplitude to >= 0.6*(max-min), which outlier points turn into a wrong fringe);
the refit replaces the stored fit for the spectrum only when its R^2 is higher.
The data files are not changed.

Usage:
    python -u scripts/run_cpmg_S130_Quad2.py --dry-run            # plan, time estimate, offline compile
    python -u scripts/run_cpmg_S130_Quad2.py --retune             # all qubits
    python -u scripts/run_cpmg_S130_Quad2.py --retune 2 3         # only Q2 and Q3

To stop cleanly between sweeps (killing a client mid-acquisition has left
bf1_soc's readout broken before), create the stop file printed at startup.

Output:
    <EXPT_PATH>/data/cpmg_qubit<qi>_*.h5, Ramsey/Rabi/T1 files as usual
    <EXPT_PATH>/images/             one PNG per sweep
    <EXPT_PATH>/cpmg/<run_id>.json  manifest: retune, files, sweep settings, T2 per N, T1s
    <EXPT_PATH>/cpmg/<run_id>_q<qi>_spectrum.png and _summary.png
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")   # no blocking plt.show()
import matplotlib.pyplot as plt

import numpy as np
from qick import QickConfig
from qick.asm_v2 import QickSweep1D
from scipy.optimize import curve_fit

from slab_qick_calib.exp_handling.instrumentmanager import InstrumentManager
import slab_qick_calib.experiments as meas
from slab_qick_calib.experiments.single_qubit.t2 import T2Program, T2ProgramASM
from slab_qick_calib.analysis.fitting import decaysin
from slab_qick_calib.helpers import config, rfboard
from slab_qick_calib.analysis.noise_spectroscopy import (
    cpmg_noise_spectrum, load_cpmg_run, plot_cpmg_summary)

# ---------------------------------------------------------------- settings
CFG_FILE = "coherence_qubit_S130_Quad2_10x10_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad2_10x10"
LABEL = "S130 Quad2"
NS_PORT = 9090          # the soc registers on 9090, not the default

QUBIT_LIST = [0, 1, 2, 3, 4, 5]
NUM_PI = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000, 2500, 3000, 3500]
START_GAP = 2.0         # gap between pulses at the first point, in pulse lengths
SPAN_MULT = 3.0         # span = SPAN_MULT * config T2e for every N
EXPTS_SMALL_N = 80      # target points for N <= 200
EXPTS_LARGE_N = 40      # target points for N > 200
EXPTS_MIN = 25
PTS_PER_FRINGE = 6      # lower the fringe detuning so a period spans at least this many points
LARGE_N = 1500          # N >= this gets REPS_MULT_LARGE_N times the default reps
REPS_MULT_LARGE_N = 3
T1_SPAN_MULT = 3.7      # T1 sweep span in config T1s (as in time tracking)
T1_MIN_R2 = 0.8         # a fresh T1 below this is not used for the spectrum
T1_MID_AFTER = 1000     # extra T1 after this N; T1 wanders on ~10 min scales on this chip
UNRESOLVED_MULT = 5     # a fitted T2 above this many swept windows is a lower bound only
SAVE_IMAGES = True
NOTEBOOK_IDLE_S = 120   # abort if the notebook saved a file more recently than this
STOP_FILE = os.path.join(tempfile.gettempdir(), "STOP_CPMG_S130_Quad2")

# --retune
COARSE_RAMSEY_FREQ = 0.5    # MHz; the coarse pass resolves drifts smaller than this
COARSE_RAMSEY_SPAN = 40.0   # us, upper limit (3*T2r if shorter)
COARSE_RAMSEY_EXPTS = 161   # 0.25 us step at 40 us
RAMSEY_MIN_R2 = 0.5
RAMSEY_MAX_REL_ERR = 0.1    # relative error of the fitted fringe frequency
MAX_FREQ_STEP = 1.0         # MHz; a single Ramsey pass never moves f_ge further than this
LOCATE_SPEC_SPAN = 10.0     # MHz, spectroscopy span when the coarse Ramsey fails
LOCATE_FRINGE = 0.5         # MHz, fringe of the locate Ramseys
LOCATE_TOL = 0.15           # MHz; a confirming Ramsey must return the fringe this closely
LOCATE_MIN_R2 = 0.8
LOCATE_MAX_STEP = 4.0       # MHz; locate never moves f_ge further than this
RABI_MIN_R2 = 0.7
RABI_MAX_GAIN = 1.0
RABI_MIN_CONTRAST = 0.3     # Rabi amplitude must reach this fraction of |e_mean - g_mean|/2


def pi_length(cfg, qi):
    pg = cfg["device"]["qubit"]["pulses"]["pi_ge"]
    return float(pg["sigma"][qi] * pg["sigma_inc"][qi])


def sweep_plan(N, t_pi, T2e, cyc, reps0):
    """Settings for one CPMG run; tau steps by k whole cycles."""
    start = START_GAP * t_pi * N
    span0 = SPAN_MULT * T2e
    e0 = EXPTS_SMALL_N if N <= 200 else EXPTS_LARGE_N
    unit = 2 * N * cyc  # total-wait step for one cycle of tau
    k = max(1, int(np.floor(span0 / (unit * (e0 - 1)))))  # floor: at least e0 points
    expts = max(EXPTS_MIN, int(round(span0 / (unit * k))) + 1)
    span = unit * k * (expts - 1)
    ramsey_freq = min(1.5 / T2e, 1 / (PTS_PER_FRINGE * span / (expts - 1)))
    reps = reps0 * (REPS_MULT_LARGE_N if N >= LARGE_N else 1)
    return {"N": N, "start": start, "span": span, "expts": expts,
            "ramsey_freq": ramsey_freq, "reps": reps}


def cpmg_params(p):
    return {"experiment_type": "cpmg", "num_pi": p["N"], "start": p["start"],
            "span": p["span"], "expts": p["expts"], "ramsey_freq": p["ramsey_freq"],
            "reps": p["reps"]}


def shot_time_us(cfg, qi, start, span, N, t_pi):
    ro = cfg["device"]["readout"]
    return (ro["final_delay"][qi] + start + span / 2 + N * t_pi
            + ro["readout_length"][qi] + 2.0)


def retune_time_s(cfg, qi, reps0):
    ro, q = cfg["device"]["readout"], cfg["device"]["qubit"]
    fd = ro["final_delay"][qi] + ro["readout_length"][qi]
    T2r = q["T2r"][qi]
    coarse = 2 * reps0 * COARSE_RAMSEY_EXPTS * (fd + min(3 * T2r, COARSE_RAMSEY_SPAN) / 2)
    fine = 2 * reps0 * 100 * (fd + 1.5 * T2r)
    rabi = reps0 * 60 * fd
    return (coarse + fine + rabi) / 1e6


def newest_file_age(path):
    newest = 0.0
    for sub in ("data", "images"):
        d = os.path.join(path, sub)
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_file():
                        newest = max(newest, e.stat().st_mtime)
        except OSError:
            pass
    return time.time() - newest if newest else np.inf


def compile_check(cfg_dict, qi, params):
    """Build the program offline and return the swept wait it would run (us)."""
    t2 = meas.T2Experiment(cfg_dict, qi=qi, go=False, progress=False, params=params)
    t2.param = {"label": "wait", "param": "t", "param_type": "time"}
    N = t2.cfg.expt.num_pi
    t2.check_dac_timing(num_segments=2 * N)
    t2.cfg.expt.wait_time = QickSweep1D(
        "wait_loop", t2.cfg.expt.start, t2.cfg.expt.start + t2.cfg.expt.span)
    asm = t2.cfg.expt.experiment_type == "cpmg" and N > 10
    prog = (T2ProgramASM if asm else T2Program)(
        soccfg=t2.soccfg, final_delay=t2._get_final_delay(), cfg=t2.cfg)
    x = np.asarray(t2.get_params(prog), dtype=float) * (N if asm else 2 * N)
    return x


def write_manifest(path, manifest):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(manifest, f, indent=1, default=float)
    except OSError as e:
        print(f"Warning: could not write the manifest ({e})")


def measure_t1(cfg_dict, qi, T1_cfg, label):
    t1 = meas.T1Experiment(cfg_dict, qi=qi, display=SAVE_IMAGES, progress=False,
                           style="fast", params={"span": T1_SPAN_MULT * T1_cfg})
    plt.close("all")
    d = t1.data
    err = float(np.sqrt(d["fit_err_avgi"][2][2]))
    out = {"T1": float(d["new_t1_i"]), "T1_err": err, "r2": float(np.ravel(d["r2"])[0]),
           "file": t1.fname, "time": time.time(), "when": label}
    print(f"Q{qi}: T1 ({label}) {out['T1']:.1f} +- {err:.1f} us (r2 {out['r2']:.2f})")
    return out


# ---------------------------------------------------------------- retune
def ramsey_pass(cfg_dict, cfg_path, qi, rf, span, expts, label, f_start):
    """One Ramsey; writes f_ge when the fit passes. Returns (passed, record)."""
    t2 = meas.T2Experiment(cfg_dict, qi=qi, display=SAVE_IMAGES, progress=False,
                           min_r2=RAMSEY_MIN_R2,
                           params={"ramsey_freq": rf, "span": span, "expts": expts})
    plt.close("all")
    d = t2.data
    f0 = float(t2.cfg.expt.freq)
    f_fit = float(d["best_fit"][1])
    adj = sorted((rf - f_fit, rf + f_fit), key=abs)[0]  # as T2Experiment.analyze
    rel = abs(float(d["fit_err_par"][1]))
    r2 = float(np.ravel(d["r2"])[0])
    f_new = f0 + adj
    reasons = []
    if r2 < RAMSEY_MIN_R2:
        reasons.append(f"r2 {r2:.2f} < {RAMSEY_MIN_R2}")
    if rel > RAMSEY_MAX_REL_ERR:
        reasons.append(f"fringe frequency error {100*rel:.0f} %")
    if abs(adj) > 0.8 * rf:
        reasons.append(f"detuning {1e3*adj:.1f} kHz too close to the {1e3*rf:.1f} kHz fringe")
    if abs(f_new - f_start) > MAX_FREQ_STEP:
        reasons.append(f"moves f_ge by {f_new - f_start:+.3f} MHz in total")
    passed = not reasons
    rec = {"pass": label, "ramsey_freq": rf, "f_before": f0, "fringe_MHz": f_fit, "detuning_MHz": adj,
           "f_after": f_new if passed else f0, "r2": r2, "T2r": float(d["best_fit"][3]),
           "file": t2.fname, "ok": passed, "reasons": reasons}
    if passed:
        config.update_qubit(cfg_path, "f_ge", f_new, qi, verbose=False)
        print(f"Q{qi}: Ramsey {label} ({1e3*rf:.1f} kHz fringe): detuning {1e3*adj:+.1f} kHz, "
              f"r2 {r2:.2f} -> f_ge {f0:.4f} -> {f_new:.4f} MHz (written)")
    else:
        print(f"Q{qi}: Ramsey {label} ({1e3*rf:.1f} kHz fringe): detuning {1e3*adj:+.1f} kHz, "
              f"r2 {r2:.2f} -> NOT written ({'; '.join(reasons)})")
    return passed, rec


def locate_ramsey(cfg_dict, qi, freq):
    """Ramsey driven at `freq`, LOCATE_FRINGE detuning, 0.1 us step (no aliasing below 5 MHz)."""
    t2 = meas.T2Experiment(cfg_dict, qi=qi, progress=False, display=SAVE_IMAGES,
                           params={"freq": freq, "ramsey_freq": LOCATE_FRINGE, "span": 16, "expts": 161})
    plt.close("all")
    return float(t2.data["best_fit"][1]), float(np.ravel(t2.data["r2"])[0]), t2.fname


def locate(cfg_dict, cfg_path, qi):
    """
    Find a qubit that the coarse Ramsey could not: spectroscopy over
    LOCATE_SPEC_SPAN, a finely sampled Ramsey at the fitted peak (two candidate
    frequencies, rf -/+ the fringe), then a confirming Ramsey at each candidate
    in turn (nearest the peak first). A candidate is accepted when its
    confirming Ramsey returns the programmed fringe within LOCATE_TOL with
    R^2 > LOCATE_MIN_R2; only then is f_ge written. The spectroscopy fit itself
    is only a starting point: on this chip the line can be lopsided (Q3 on
    2026-10-25: sharp edge at the qubit, 2 MHz tail above it).
    """
    f0 = float(config.load(cfg_path)["device"]["qubit"]["f_ge"][qi])
    spec = meas.QubitSpec(cfg_dict, qi=qi, style="fine", progress=False, display=SAVE_IMAGES,
                          params={"span": LOCATE_SPEC_SPAN, "expts": int(round(LOCATE_SPEC_SPAN / 0.05)) + 1,
                                  "reps": 1000})
    plt.close("all")
    f_spec = float(spec.data["new_freq"])
    r2s = float(np.ravel(spec.data["r2"])[0])
    rec = {"f_before": f0, "f_spec": f_spec, "spec_r2": r2s, "spec_file": spec.fname,
           "checks": [], "ok": False, "f_new": f0}
    if not abs(f_spec - f0) < LOCATE_SPEC_SPAN / 2:
        print(f"Q{qi}: locate: spectroscopy fit {f_spec:.4f} MHz is outside the scan; giving up")
        return False, rec
    f_fit, r2r, fname = locate_ramsey(cfg_dict, qi, f_spec)
    cands = sorted([f_spec + LOCATE_FRINGE - f_fit, f_spec + LOCATE_FRINGE + f_fit],
                   key=lambda c: abs(c - f_spec))
    rec.update(ramsey_r2=r2r, ramsey_file=fname, candidates=cands)
    print(f"Q{qi}: locate: spectroscopy {f_spec:.4f} MHz (r2 {r2s:.2f}); Ramsey there "
          f"(fringe {f_fit:.4f} MHz, r2 {r2r:.2f}) gives {cands[0]:.4f} or {cands[1]:.4f} MHz")
    if r2r < RAMSEY_MIN_R2:
        print(f"Q{qi}: locate: no clean Ramsey at the spectroscopy peak; giving up")
        return False, rec
    for c in cands:
        if abs(c - f0) > LOCATE_MAX_STEP:
            continue
        f_c, r2c, fname = locate_ramsey(cfg_dict, qi, c)
        adj = sorted((LOCATE_FRINGE - f_c, LOCATE_FRINGE + f_c), key=abs)[0]
        good = r2c > LOCATE_MIN_R2 and abs(f_c - LOCATE_FRINGE) < LOCATE_TOL
        rec["checks"].append({"freq": c, "fringe_MHz": f_c, "r2": r2c, "file": fname, "ok": good})
        print(f"Q{qi}: locate: Ramsey at {c:.4f}: fringe {f_c:.4f} MHz (r2 {r2c:.2f}) -> "
              + ("confirmed" if good else "rejected"))
        if good:
            rec.update(ok=True, f_new=c + adj)
            config.update_qubit(cfg_path, "f_ge", c + adj, qi, verbose=False)
            print(f"Q{qi}: locate: f_ge {f0:.4f} -> {c + adj:.4f} MHz ({c + adj - f0:+.4f}) (written)")
            return True, rec
    print(f"Q{qi}: locate: no candidate confirmed; f_ge stays {f0:.4f} MHz")
    return False, rec


def retune(cfg_dict, cfg_path, qi):
    cfg = config.load(cfg_path)
    q = cfg["device"]["qubit"]
    f_start, T2r = float(q["f_ge"][qi]), float(q["T2r"][qi])
    g_start = float(q["pulses"]["pi_ge"]["gain"][qi])
    out = {"f_start": f_start, "gain_start": g_start, "ramsey": []}

    ok, rec = ramsey_pass(cfg_dict, cfg_path, qi, COARSE_RAMSEY_FREQ,
                          min(3 * T2r, COARSE_RAMSEY_SPAN), COARSE_RAMSEY_EXPTS, "coarse", f_start)
    out["ramsey"].append(rec)
    f_ref = f_start  # reference for the MAX_FREQ_STEP check of the later passes
    if not ok:
        # no fringe, or an ambiguous one: the qubit moved by ~the fringe or more
        ok, out["locate"] = locate(cfg_dict, cfg_path, qi)
        if ok:  # coarse pass again at the new frequency, also sizes the fine pass
            f_ref = out["locate"]["f_new"]
            ok, rec = ramsey_pass(cfg_dict, cfg_path, qi, COARSE_RAMSEY_FREQ,
                                  min(3 * T2r, COARSE_RAMSEY_SPAN), COARSE_RAMSEY_EXPTS,
                                  "coarse (after locate)", f_ref)
            out["ramsey"].append(rec)
    if ok:
        # size the fine pass from the measured T2*, not the config T2r (which can be stale)
        T2s = rec["T2r"] if 2 < rec["T2r"] < 10 * T2r else T2r
        _, rec = ramsey_pass(cfg_dict, cfg_path, qi, 1.5 / T2s, 3 * T2s, 100, "fine", f_ref)
        out["ramsey"].append(rec)
    out["freq_ok"] = ok
    if not ok:
        f_now = float(config.load(cfg_path)["device"]["qubit"]["f_ge"][qi])
        print(f"Q{qi}: frequency not established; f_ge stays {f_now:.4f} MHz, pi gain not retuned")
        out.update(f_end=f_now, gain_end=g_start, rabi_ok=False)
        return out

    r = meas.RabiExperiment(cfg_dict, qi=qi, display=SAVE_IMAGES, progress=False,
                            min_r2=RABI_MIN_R2, params={"max_gain": RABI_MAX_GAIN})
    plt.close("all")
    g = float(r.data["pi_length"])
    r2 = float(np.ravel(r.data["r2"])[0])
    amp = abs(float(r.data["best_fit"][0]))
    ro = cfg["device"]["readout"]
    amp_expected = abs(ro["e_mean"][qi] - ro["g_mean"][qi]) / 2
    reasons = []
    if not r.status:
        reasons.append(f"fit status failed (r2 {r2:.2f})")
    if not 0.5 * g_start < g < min(1.5 * g_start, RABI_MAX_GAIN):
        reasons.append(f"pi gain {g:.4f} outside 0.5-1.5x of {g_start:.4f}")
    if amp < RABI_MIN_CONTRAST * amp_expected:
        # an off-resonant or unread drive also oscillates, with a small amplitude and the wrong period
        reasons.append(f"oscillation amplitude {amp:.1f} < {RABI_MIN_CONTRAST:.0%} of the "
                       f"readout's g-e half-separation {amp_expected:.1f}")
    rabi_ok = not reasons
    if rabi_ok:
        config.update_qubit(cfg_path, ("pulses", "pi_ge", "gain"), g, qi, verbose=False)
        print(f"Q{qi}: Rabi pi gain {g_start:.4f} -> {g:.4f} (r2 {r2:.2f}, "
              f"oscillation amplitude {amp:.1f} ADC units) (written)")
    else:
        print(f"Q{qi}: Rabi pi gain {g:.4f} (r2 {r2:.2f}, amplitude {amp:.1f}) -> NOT written "
              f"({'; '.join(reasons)}); gain stays {g_start:.4f}")
    cfg = config.load(cfg_path)
    out.update({"rabi_gain_fit": g, "rabi_r2": r2, "rabi_amp": amp, "rabi_ok": rabi_ok,
                "rabi_file": r.fname, "f_end": float(cfg["device"]["qubit"]["f_ge"][qi]),
                "gain_end": float(cfg["device"]["qubit"]["pulses"]["pi_ge"]["gain"][qi])})
    return out


# ---------------------------------------------------------------- refit
def refit(r):
    """Free-amplitude decaying sine, multi-start; None if nothing converges."""
    x, y = r["x_wait"], r["y"]
    rf = r["ramsey_freq"]
    span = x[-1] - x[0]
    yc = y - y.mean()
    fx = np.fft.rfftfreq(len(x), d=np.mean(np.diff(x)))
    f_fft = fx[1:][np.argmax(np.abs(np.fft.rfft(yc))[1:])]
    sst = np.sum(yc**2)
    lo = [0, 0.3 * rf, -720, 1, y.min()]
    hi = [20 * np.ptp(y) * np.exp(min(x[0], 20)), 3 * rf, 720, 1e5, y.max()]
    best = None
    for f0 in {rf, f_fft}:
        for T0 in (span / 3, span, 3 * span):
            for ph in (0, 90, 180, 270):
                p0 = [np.sqrt(2) * np.std(yc) * np.exp(min(x[0] / T0, 20)), f0, ph, T0, y.mean()]
                p0 = list(np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9))
                try:
                    p, cov = curve_fit(decaysin, x, y, p0=p0, bounds=(lo, hi), maxfev=20000)
                except (RuntimeError, ValueError):
                    continue
                sse = np.sum((y - decaysin(x, *p)) ** 2)
                if best is None or sse < best[0]:
                    best = (sse, p, cov)
    if best is None:
        return None
    sse, p, cov = best
    return {"best_fit": p, "T2": float(p[3]), "T2_err": float(np.sqrt(cov[3, 3])),
            "r2": float(1 - sse / sst)}


def spectrum(mq, qi, out_dir, run_id):
    runs = []
    for rec in mq["runs"]:
        r = load_cpmg_run(rec["file"])
        new = refit(r)
        r["refit"] = new is not None and new["r2"] > r["r2"] + 0.02
        if r["refit"]:
            r.update(best_fit=new["best_fit"], T2=new["T2"], T2_err=new["T2_err"], r2=new["r2"])
        # a T2 far beyond the swept window (or with an error larger than itself) is a lower
        # bound, not a measurement: keep it out of the spectrum
        window = r["x_wait"][-1] - r["x_wait"][0]
        unresolved = not np.isfinite(r["T2_err"]) or r["T2_err"] > r["T2"] or r["T2"] > UNRESOLVED_MULT * window
        rec.update(T2_used=r["T2"], T2_err_used=r["T2_err"], r2_used=r["r2"], refit=r["refit"],
                   unresolved=bool(unresolved))
        if not unresolved:
            runs.append(r)
    skipped = [rec["N"] for rec in mq["runs"] if rec["unresolved"]]
    if skipped:
        print(f"Q{qi}: T2 unresolved (lower bound only) at N = {skipped}; left out of the spectrum")
    if len(runs) < 2:
        print(f"Q{qi}: fewer than 2 resolved runs, no spectrum")
        return
    good = [t["T1"] for t in mq["t1"]
            if t["r2"] >= T1_MIN_R2 and np.isfinite(t["T1"]) and 0 < t["T1"] < 5000]
    T1 = float(np.mean(good)) if good else mq["T1_cfg"]
    mq["T1_used"] = T1
    t1_src = (f"mean of {len(good)} fresh measurement{'s' if len(good) > 1 else ''}"
              if good else "configuration value")
    print(f"Q{qi}: T1 for the spectrum {T1:.0f} us ({t1_src}); "
          f"{sum(r['refit'] for r in runs)} of {len(runs)} runs refitted")
    res = cpmg_noise_spectrum(runs, T1=T1, method="both",
                              save_path=os.path.join(out_dir, f"{run_id}_q{qi}_spectrum.png"))
    r0 = runs[0]
    caption = (f"{LABEL}, Q{qi}. CPMG with {1e3*r0['t_pi']:.0f} ns Gaussian π pulses, π/2 along X, π along Y; "
               f"{r0['reps']} repetitions per point ({REPS_MULT_LARGE_N}x for N ≥ {LARGE_N}); virtual detuning "
               f"on the final π/2 of {1e3*r0['ramsey_freq']:.0f} kHz, lowered at large N to keep {PTS_PER_FRINGE} points per fringe; "
               f"$T_1$ ({t1_src}) = {T1:.0f} µs.\n"
               f"Fit: decaying sine ({sum(r['refit'] for r in runs)} of {len(runs)} refitted with a free amplitude"
               + (f"; N = {', '.join(map(str, skipped))} left out, T2 beyond the window" if skipped else "")
               + "). "
               f"Time axis is the full sequence time including the N·$t_\\pi$ pulse time; error bars are 1σ from the fit. "
               f"{run_id[:10].replace('_', '-')}.")
    plot_cpmg_summary(res["runs"], caption=caption,
                      save_path=os.path.join(out_dir, f"{run_id}_q{qi}_summary.png"))
    mq["alpha"] = res["alpha"]
    mq["alpha_err"] = res["alpha_err"]
    mq["spectrum"] = [{"N": int(r["N"]), "f0_MHz": float(f), "S_f": float(s), "S_f_err": float(e)}
                      for r, f, s, e in zip(res["runs"], res["f0_MHz"], res["S_f"], res["S_f_err"])]
    plt.close("all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qubits", nargs="*", type=int, default=QUBIT_LIST)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retune", action="store_true",
                    help="Ramsey + amplitude Rabi before each qubit's CPMG; writes f_ge and pi gain")
    ap.add_argument("--force", action="store_true", help="skip the notebook-activity guard")
    args = ap.parse_args()

    cfg_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "samples", "configs", CFG_FILE))
    auto_cfg = config.load(cfg_path)
    im = InstrumentManager(ns_address=auto_cfg["aliases"]["ip"], port=NS_PORT)
    soc = im[auto_cfg["aliases"]["soc"]]
    soccfg = QickConfig(soc.get_cfg())
    cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": cfg_path, "im": im}

    print(f"Config: {cfg_path}\nData:   {EXPT_PATH}")
    print(f"Qubits {args.qubits}, N = {NUM_PI}, retune {'ON' if args.retune else 'off'}")
    print(f"Stop file (create it to stop between sweeps): {STOP_FILE}\n")

    # ---------------------------------------------------------------- plan
    q = auto_cfg["device"]["qubit"]
    reps_base = auto_cfg["device"]["readout"]["reps_base"]
    plan, total_s = {}, 0.0
    for qi in args.qubits:
        qubit_ch = auto_cfg["hw"]["soc"]["dacs"]["qubit"]["ch"][qi]
        cyc = max(soccfg.cycles2us(1), soccfg.cycles2us(1, gen_ch=qubit_ch))
        t_pi, T2e, T1 = pi_length(auto_cfg, qi), q["T2e"][qi], q["T1"][qi]
        reps1 = int(auto_cfg["device"]["readout"]["reps"][qi] * reps_base)
        reps0 = 2 * reps1   # T2Experiment default
        plan[qi] = []
        q_s = 3 * int(1.5 * reps1) * 30 * (auto_cfg["device"]["readout"]["final_delay"][qi]
                                           + T1_SPAN_MULT * T1 / 2) / 1e6   # three T1s
        if args.retune:
            q_s += retune_time_s(auto_cfg, qi, reps1)
        print(f"Q{qi}: t_pi {1e3*t_pi:.0f} ns, T2e {T2e:.1f} us, T1 {T1:.0f} us, "
              f"final delay {auto_cfg['device']['readout']['final_delay'][qi]:.0f} us, reps {reps0}")
        for N in NUM_PI:
            p = sweep_plan(N, t_pi, T2e, cyc, reps0)
            s = p["reps"] * p["expts"] * shot_time_us(auto_cfg, qi, p["start"], p["span"], N, t_pi) / 1e6
            q_s += s
            plan[qi].append(p)
            print(f"   N {N:5d}: start {p['start']:8.2f}  span {p['span']:7.1f}  expts {p['expts']:3d}  "
                  f"fringe {1e3*p['ramsey_freq']:5.1f} kHz  reps {p['reps']:4d}  "
                  f"first point {3*t_pi*N:7.1f} us into the train  ~{s/60:4.1f} min")
        total_s += q_s
        print(f"   Q{qi} total ~{q_s/60:.0f} min")
    print(f"\nEstimated total: {total_s/3600:.2f} h\n")

    if args.dry_run:
        print("Offline compile check (program built from soccfg, nothing run):")
        for qi in args.qubits:
            for p in plan[qi]:
                try:
                    x = compile_check(cfg_dict, qi, cpmg_params(p))
                    print(f"   Q{qi} N {p['N']:5d}: wait {x[0]:8.2f} .. {x[-1]:8.2f} us "
                          f"({len(x)} pts, span {x[-1]-x[0]:7.1f} vs planned {p['span']:7.1f})")
                except Exception as e:
                    print(f"   Q{qi} N {p['N']:5d}: FAILED: {type(e).__name__}: {e}")
            plt.close("all")
        return

    # ---------------------------------------------------------------- guard
    age = newest_file_age(EXPT_PATH)
    print(f"Newest file in data/ or images/ is {age:.0f} s old")
    if age < NOTEBOOK_IDLE_S and not args.force:
        sys.exit("A notebook seems to be measuring (file saved < 2 min ago); not starting. "
                 "Use --force to override.")
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)

    run_id = time.strftime("%Y_%m_%d_%H_%M_%S")
    out_dir = os.path.join(EXPT_PATH, "cpmg")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, f"{run_id}.json")
    manifest = {"run_id": run_id, "config": cfg_path, "num_pi": NUM_PI, "retune": args.retune,
                "start_gap": START_GAP, "span_mult": SPAN_MULT, "qubits": {}}
    if args.retune:
        backup = os.path.join(out_dir, f"{run_id}_config_before.yml")
        shutil.copy2(cfg_path, backup)
        manifest["config_backup"] = backup
        print(f"Config backed up to {backup}")
    print(f"Run {run_id}, manifest {manifest_path}\n")

    stopped = False
    for qi in args.qubits:
        if stopped:
            break
        t_q = time.time()
        auto_cfg = config.load(cfg_path)
        auto_cfg = rfboard.activate_qubit_rf(qi, soc, auto_cfg, cfg_file=cfg_path)
        T1_cfg = float(auto_cfg["device"]["qubit"]["T1"][qi])
        mq = manifest["qubits"][str(qi)] = {"t_pi": pi_length(auto_cfg, qi),
                                            "T2e_cfg": float(auto_cfg["device"]["qubit"]["T2e"][qi]),
                                            "T1_cfg": T1_cfg, "t1": [], "runs": []}
        print(f"=== Q{qi} ({time.strftime('%H:%M:%S')}) ===")
        if args.retune:
            try:
                mq["retune"] = retune(cfg_dict, cfg_path, qi)
            except Exception as e:
                print(f"Q{qi}: retune failed: {type(e).__name__}: {e}")
            write_manifest(manifest_path, manifest)
            if os.path.exists(STOP_FILE):
                print("Stop file found; stopping.")
                break
            if not mq.get("retune", {}).get("freq_ok", False):
                print(f"Q{qi}: skipping CPMG, the drive frequency could not be confirmed\n")
                continue
        try:
            mq["t1"].append(measure_t1(cfg_dict, qi, T1_cfg, "before"))
        except Exception as e:
            print(f"Q{qi}: T1 before failed: {type(e).__name__}: {e}")
        write_manifest(manifest_path, manifest)

        for p in plan[qi]:
            if os.path.exists(STOP_FILE):
                print("Stop file found; stopping.")
                stopped = True
                break
            t0 = time.time()
            try:
                t2 = meas.T2Experiment(cfg_dict, qi=qi, display=SAVE_IMAGES, progress=False,
                                       params=cpmg_params(p))
                plt.close("all")
                r = load_cpmg_run(t2.fname)
                rec = {**p, "file": t2.fname, "T2": r["T2"], "T2_err": r["T2_err"],
                       "r2": r["r2"], "x0": float(r["x_wait"][0]), "x1": float(r["x_wait"][-1]),
                       "time": time.time()}
                mq["runs"].append(rec)
                print(f"Q{qi} N {p['N']:5d}: T2 {r['T2']:7.1f} +- {r['T2_err']:5.1f} us  "
                      f"r2 {r['r2']:.2f}  wait {rec['x0']:.1f}..{rec['x1']:.1f} us  "
                      f"({(time.time()-t0)/60:.1f} min)")
            except Exception as e:
                plt.close("all")
                print(f"Q{qi} N {p['N']}: FAILED after {(time.time()-t0)/60:.1f} min: "
                      f"{type(e).__name__}: {e}")
            if p["N"] == T1_MID_AFTER:
                try:
                    mq["t1"].append(measure_t1(cfg_dict, qi, T1_cfg, f"after N={p['N']}"))
                except Exception as e:
                    print(f"Q{qi}: mid T1 failed: {type(e).__name__}: {e}")
            write_manifest(manifest_path, manifest)

        if not stopped:
            try:
                mq["t1"].append(measure_t1(cfg_dict, qi, T1_cfg, "after"))
            except Exception as e:
                print(f"Q{qi}: T1 after failed: {type(e).__name__}: {e}")
        print(f"Q{qi}: took {(time.time()-t_q)/60:.0f} min")

        # ------------------------------------------------------------ spectrum
        if len(mq["runs"]) >= 2:
            try:
                spectrum(mq, qi, out_dir, run_id)
            except Exception as e:
                print(f"Q{qi}: spectrum failed: {type(e).__name__}: {e}")
            plt.close("all")
        write_manifest(manifest_path, manifest)
        print()

    # ---------------------------------------------------------------- summary
    print(f"=== Summary {run_id} ===")
    for qi, mq in manifest["qubits"].items():
        rt = mq.get("retune")
        if rt:
            print(f"Q{qi}: retune f_ge {rt['f_start']:.4f} -> {rt['f_end']:.4f} MHz, "
                  f"pi gain {rt['gain_start']:.4f} -> {rt['gain_end']:.4f}")
        t2s = ", ".join(f"{r['N']}:{r.get('T2_used', r['T2']):.0f}" for r in mq["runs"])
        a = mq.get("alpha")
        print(f"Q{qi}: T1 {mq.get('T1_used', np.nan):.0f} us | T2 by N {t2s}"
              + (f" | S_f ~ f^-{a:.2f}" if a is not None else ""))
    print(f"Manifest: {manifest_path}")
    print("Done!")


if __name__ == "__main__":
    main()
