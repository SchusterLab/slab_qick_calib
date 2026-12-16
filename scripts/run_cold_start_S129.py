"""
First cold measurements on S129 p00 (Dolan transmons, Q0-Q5) on metlab_qick: time of flight,
a coarse resonator search and a fine fit of each resonator.

Starting values come from S130 Quad2 (10x10 chip, same resonator design): readout frequencies
6580.05 / 6674.88 / 6776.97 / 6848.39 / 6942.82 / 7036.24 MHz, kappa 0.31-0.51 MHz
(scripts/run_ar_readout_opt_S130_Quad2.py). Readout power follows the 2026-08 metlab cooldown
(readout DAC attn2 30 dB, ADC 31.75 dB with a 6.3-7.3 GHz bandpass). No flux line this cooldown.

Stages (default: all three, in order):
    tof     ToF at TOF_FREQ (off resonance). The QICK box leaks DAC 0 into ADC 4 internally: with
            ADC 4 unplugged a step arrives at ~0.43 us (2026-12-15, warm). The 2026-08 cooldown used
            trig_offset 0.4785 us, so the fridge arrival sits only ~30-50 ns after the leak.
    coarse  ResSpec from COARSE_START over COARSE_SPAN MHz, dips matched to the S130 frequencies.
    fine    ResSpec of FINE_SPAN MHz around each matched dip (or the config frequency), hanger fit.
    apply   Write the passing fits of the newest fine run (frequency, kappa, Qi, Qe). Needs --write.
    power   ResSpecPower per qubit (gain 0.01-1, log). Readout point: the low-power dip frequency and a gain
            RO_BACKOFF below where the dip starts to move. --write saves readout frequency and gain.
    qspec   QubitSpec 2.5-4.5 GHz (1 MHz steps, 10 us const pulse, gain 0.24, then 0.8 if nothing), line found
            from the IQ distance (robust SNR >= 6), then a 50 MHz zoom with a fit. --write saves f_ge.
    tuneup  For qubits with a line in the newest qspec run: amplitude Rabi 0.003-1 -> Ramsey recentring
            (calib.qubit_tuning.recenter) -> Rabi around the new pi gain -> T2 Ramsey, T1, T2 echo
            (qubit_tuning.get_coherence); final_delay = 6 T1. Writes as it goes, so it needs --write.

Default stages: tof coarse fine. Config writes only with --write (or --trig-offset).

Usage (from the jsun worktree, with the shared venv):
    python -u scripts/run_cold_start_S129.py                 # tof coarse fine, no config writes
    python -u scripts/run_cold_start_S129.py coarse fine     # skip ToF
    python -u scripts/run_cold_start_S129.py --trig-offset 0.47 apply power qspec --write

Output: <EXPT_PATH>/data (h5 per experiment), <EXPT_PATH>/images/cold_start/*.png,
        <EXPT_PATH>/cold_start/coarse_match.json (used by the fine stage).
        EXPT_PATH is mirrored (robocopy /E /XO, never deletes) to MIRROR_DIR on the lab Google Drive after each stage,
        after each qubit's tune-up, and at exit.
"""
import matplotlib
matplotlib.use("Agg")

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

# ---- make `slab_qick_calib` this worktree, not the venv's editable install (the original checkout) ----
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location(
    "slab_qick_calib", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO])
_pkg = importlib.util.module_from_spec(_spec)
sys.modules["slab_qick_calib"] = _pkg
_spec.loader.exec_module(_pkg)

# ---- stand-ins for board-only modules, so errors the board sends back (ADCInterruptError) can be unpickled ----
import importlib.abc
import importlib.machinery
import types


class _Dummy:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, n):
        return _Dummy


class _StubModule(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return _Dummy


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    ROOTS = ("pynq", "xrfdc", "xrfclk", "fcntl", "smbus", "smbus2", "periphery", "gpiod", "termios")

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


sys.meta_path.append(_StubFinder())

from qick import QickConfig
from slab_qick_calib.exp_handling.instrumentmanager import InstrumentManager
from slab_qick_calib.helpers import config, rfboard
import slab_qick_calib.experiments as meas

# ---- settings ----
CFG_FILE = os.path.join(REPO, "configs", "S129_p00.yml")
EXPT_PATH = r"C:\Users\metlab\Documents\data\20261215_S129_p00"
NQ = 6

S130_FREQ = [6580.0498, 6674.8801, 6776.9744, 6848.3897, 6942.8161, 7036.2350]  # MHz
LEAK_ARRIVAL = 0.43   # us, internal DAC0->ADC4 leak (ADC unplugged, 2026-12-15)
OLD_TRIG_OFFSET = 0.4785  # us, 2026-08 metlab cooldown

TOF_FREQ = 6500.0     # MHz, below all resonators, inside the ADC bandpass
TOF_READOUT_LENGTH = 2.0
TOF_ROUNDS = 1000

COARSE_START = 6400.0
COARSE_SPAN = 800.0
COARSE_STEP = 0.1     # MHz; kappa 0.3-0.5 MHz -> 3-5 points per linewidth
COARSE_GAIN = 0.3
COARSE_PROM = 0.1     # find_resonator prominence (normalised dip depth)
MATCH_WINDOW = 60.0   # MHz; a dip further than this from the S130 frequency is not assigned

FINE_SPAN = 5.0       # MHz (~10-15 linewidths)
FINE_EXPTS = 251
FINE_GAIN = 0.3
FINE_MIN_R2 = 0.9
KAPPA_OK = (0.05, 3.0)  # MHz

POWER_PARAMS = {"rng": 100, "max_gain": 1.0, "expts_gain": 20, "span": 15, "expts": 300,
                "freq_offset": -4, "log": True}   # ResSpecPower defaults, written out
RO_BACKOFF = 2.0      # readout gain = (highest gain still at the low-power frequency) / RO_BACKOFF

QSPEC_START = 2500.0  # MHz; qubit DAC (gen 1, 9093 Msps) 1st Nyquist ends at 4546 MHz
QSPEC_SPAN = 2000.0
QSPEC_STEP = 1.0
QSPEC_GAIN = 0.24     # QubitSpec 'huge' default (80 x low_gain 0.003)
QSPEC_GAIN_RETRY = 0.8  # second wide pass if nothing above QSPEC_MIN_SNR
QSPEC_LENGTH = 10.0   # us, const pulse
QSPEC_MIN_SNR = 6.0
QSPEC_ZOOM_SPAN = 50.0
QSPEC_ZOOM_EXPTS = 201
QSPEC_ZOOM_GAIN_FACTOR = 0.25  # zoom gain = wide gain x this (less power broadening)

TUNE_RABI_EXPTS = 100  # wide Rabi 0.003-1: 0.01 steps

MIRROR_DIR = r"G:\Shared drives\DMQIS Met Lab\Qubit_data\20261215_S129_p00"  # lab Google Drive

IMG_DIR = os.path.join(EXPT_PATH, "images", "cold_start")
RUN_DIR = os.path.join(EXPT_PATH, "cold_start")
MATCH_FILE = os.path.join(RUN_DIR, "coarse_match.json")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mirror(what=""):
    """Copy new or changed files from EXPT_PATH to the lab Google Drive (never deletes there). Non-fatal."""
    import shutil
    import subprocess
    try:  # keep the calibrated values with the data
        os.makedirs(os.path.join(EXPT_PATH, "config"), exist_ok=True)
        shutil.copy2(CFG_FILE, os.path.join(EXPT_PATH, "config", os.path.basename(CFG_FILE)))
    except Exception as e:
        log(f"config copy failed: {e}")
    if not os.path.isdir(os.path.dirname(MIRROR_DIR)):
        log(f"mirror skipped: {os.path.dirname(MIRROR_DIR)} not reachable")
        return
    try:
        r = subprocess.run(["robocopy", EXPT_PATH, MIRROR_DIR, "/E", "/XO", "/R:2", "/W:5", "/NP", "/NFL", "/NDL",
                            "/NJH", "/NJS"], capture_output=True, text=True, timeout=600)
        if r.returncode >= 8:  # robocopy: 0-7 success (1 = copied), >= 8 failures
            log(f"mirror {what}: robocopy failed ({r.returncode}): {r.stdout.strip()[-300:]}")
        else:
            log(f"mirror {what}: data copied to {MIRROR_DIR}")
    except Exception as e:
        log(f"mirror {what}: {type(e).__name__}: {e}")


def run_board(fn, what):
    """Run fn(); if the board refuses because of ADC alarms left over from earlier but now cleared, run once more."""
    for attempt in (1, 2):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            if type(e).__name__ != "ADCInterruptError":
                raise
            if "persisted" in msg:
                sys.exit(f"{what}: ADC over-range persists on the readout input (board refuses to run).\n{msg}")
            if attempt == 2:
                raise
            log(f"{what}: stale ADC alarms were cleared by the board; running again")


def connect():
    cfg = config.load(CFG_FILE)
    im = InstrumentManager(ns_address=cfg["aliases"]["ip"], port=8888)
    if cfg["aliases"]["soc"] not in im:
        sys.exit(f"{cfg['aliases']['soc']} not on the nameserver at {cfg['aliases']['ip']}:8888 "
                 f"(found {list(im.keys())}); start the nameserver and QICK server on the board")
    soc = im[cfg["aliases"]["soc"]]
    soccfg = QickConfig(soc.get_cfg())
    cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": CFG_FILE, "im": im}
    return soc, cfg_dict


def activate(soc, qi):
    rfboard.activate_qubit_rf(qi, soc, config.load(CFG_FILE), cfg_file=CFG_FILE,
                              channels=("adc", "dac_readout", "dac_qubit"), verbose=False)


# ---------------------------------------------------------------------------------------------------
def stage_tof(soc, cfg_dict, write):
    activate(soc, 0)
    tof = meas.ToFCalibrationExperiment(cfg_dict, qi=0, go=False, params={
        "frequency": TOF_FREQ, "readout_length": TOF_READOUT_LENGTH, "rounds": TOF_ROUNDS})
    data = run_board(lambda: tof.acquire(progress=False), "ToF")
    data = tof.analyze(data=data, fit=False)
    tof.save_data(data=data)

    t, amps = data["xpts"], data["amps"]
    base = amps[t < 0.3]
    thr = base.mean() + 5 * base.std()
    above = np.nonzero(amps > thr)[0]
    first = t[above[0]] if above.size else np.nan
    log(f"ToF at {TOF_FREQ} MHz: baseline {base.mean():.2f} +- {base.std():.2f}, max {amps.max():.2f}, "
        f"first point above 5 sigma at {first:.4f} us, half-max + 20 ns -> {data['trig_offset']:.4f} us")
    log(f"  for reference: internal leak ~{LEAK_ARRIVAL} us, 2026-08 trig_offset {OLD_TRIG_OFFSET} us")
    if abs(data["trig_offset"] - LEAK_ARRIVAL - 0.02) < 0.015:
        log("  WARNING: the half-max sits on the internal leak; check the plot for a later fridge step before using it")

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t, data["i"], lw=0.8, label="I")
    ax.plot(t, data["q"], lw=0.8, label="Q")
    ax.plot(t, amps, c="k", label="Amplitude")
    ax.axvline(LEAK_ARRIVAL, c="0.5", ls=":", label=f"internal leak ~{LEAK_ARRIVAL} µs")
    ax.axvline(data["trig_offset"], c="r", ls="--", label=f"half-max + 20 ns: {data['trig_offset']:.4f} µs")
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("ADC units")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "tof.png"), dpi=150)
    plt.close(fig)

    if write:
        for qi in range(NQ):
            config.update_readout(CFG_FILE, "trig_offset", float(data["trig_offset"]), qi, verbose=False)
        log(f"  wrote trig_offset {data['trig_offset']:.4f} us for all qubits")


# ---------------------------------------------------------------------------------------------------
def stage_coarse(soc, cfg_dict):
    activate(soc, 0)
    expts = int(round(COARSE_SPAN / COARSE_STEP)) + 1
    rspec = meas.ResSpec(cfg_dict, qi=0, style="coarse", go=False, params={
        "start": COARSE_START, "span": COARSE_SPAN, "expts": expts, "gain": COARSE_GAIN})
    log(f"coarse: {COARSE_START:.0f}-{COARSE_START + COARSE_SPAN:.0f} MHz, {expts} points, gain {COARSE_GAIN}")
    data = run_board(lambda: rspec.acquire(progress=False), "coarse ResSpec")
    data = rspec.analyze(data=data, fit=False, peaks=True, prom=COARSE_PROM)
    rspec.save_data(data=data)

    peaks = np.sort(np.asarray(data.get("coarse_peaks", []), dtype=float))
    log(f"coarse: {len(peaks)} dips: {', '.join(f'{p:.2f}' for p in peaks)}")

    # Assign each qubit the nearest unused dip within MATCH_WINDOW of its S130 frequency
    match, used = {}, set()
    for qi in sorted(range(NQ), key=lambda q: np.min(np.abs(peaks - S130_FREQ[q])) if peaks.size else 0):
        if not peaks.size:
            break
        order = np.argsort(np.abs(peaks - S130_FREQ[qi]))
        for j in order:
            if j not in used and abs(peaks[j] - S130_FREQ[qi]) <= MATCH_WINDOW:
                match[qi] = float(peaks[j])
                used.add(j)
                break
    for qi in range(NQ):
        if qi in match:
            log(f"  Q{qi}: S130 {S130_FREQ[qi]:.2f} -> dip {match[qi]:.2f} MHz ({match[qi] - S130_FREQ[qi]:+.2f})")
        else:
            log(f"  Q{qi}: S130 {S130_FREQ[qi]:.2f} -> no dip within {MATCH_WINDOW:.0f} MHz")
    extra = [p for j, p in enumerate(peaks) if j not in used]
    if extra:
        log(f"  unassigned dips: {', '.join(f'{p:.2f}' for p in extra)}")

    with open(MATCH_FILE, "w") as f:
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "peaks": peaks.tolist(),
                   "match": {str(k): v for k, v in match.items()}, "s130": S130_FREQ}, f, indent=1)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(data["freq"], data["amps"], lw=0.6, c="k")
    for qi, f0 in enumerate(S130_FREQ):
        ax.axvline(f0, c="C0", ls=":", lw=0.8)
        ax.text(f0, 1.0, f"Q{qi}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, c="C0")
    for p in peaks:
        ax.axvline(p, c="C3", ls="--", lw=0.6)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Amplitude (ADC units)")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "coarse.png"), dpi=150)
    plt.close(fig)
    return match


# ---------------------------------------------------------------------------------------------------
def stage_fine(soc, cfg_dict, qubits, write):
    match = {}
    if os.path.exists(MATCH_FILE):
        with open(MATCH_FILE) as f:
            match = {int(k): v for k, v in json.load(f)["match"].items()}
    summary = []
    for qi in qubits:
        cfg = config.load(CFG_FILE)
        center = match.get(qi, cfg["device"]["readout"]["frequency"][qi])
        src = "coarse dip" if qi in match else "config"
        activate(soc, qi)
        rspec = meas.ResSpec(cfg_dict, qi=qi, style="fine", go=False, params={
            "center": center, "span": FINE_SPAN, "expts": FINE_EXPTS, "gain": FINE_GAIN})
        data = run_board(lambda: rspec.acquire(progress=False), f"Q{qi} fine ResSpec")
        try:
            data = rspec.analyze(data=data, fit=True)
        except Exception as e:  # a failed fit should not stop the other qubits
            log(f"Q{qi}: fit failed ({e})")
            rspec.status = False
            data.setdefault("phase_fix", np.zeros(len(data["freq"]) - 2))
        rspec.save_data(data=data)

        status_builtin = bool(getattr(rspec, "status", False))
        f_min = data.get("freq_min", np.nan)
        kappa = data.get("kappa", np.nan)
        r2 = data.get("r2", np.nan)
        fit = data.get("fit")
        f_fit = fit[0] if isinstance(fit, (list, np.ndarray)) else np.nan
        # Own pass rule: the built-in status averages relative errors over all six hanger parameters, so a
        # phase offset or slope near zero fails a fit whose f0 and kappa are fine.
        ok = bool(r2 > FINE_MIN_R2 and KAPPA_OK[0] < kappa < KAPPA_OK[1]
                  and abs(f_fit - f_min) < max(kappa, 0.1))
        rspec.status = ok  # update() writes kappa/Qi/Qe only when status is True
        log(f"Q{qi}: centre {center:.3f} ({src}) -> min {f_min:.4f}, fit f0 {f_fit:.4f} MHz, "
            f"kappa {kappa:.3f} MHz, r2 {r2:.3f}, {'PASS' if ok else 'fail'}"
            f" (built-in status {'pass' if status_builtin else 'fail'})")
        qi_fit = float(fit[1]) if isinstance(fit, (list, np.ndarray)) else np.nan
        qe_fit = float(fit[2]) if isinstance(fit, (list, np.ndarray)) else np.nan
        summary.append({"qi": qi, "center": center, "freq_min": float(f_min), "f0": float(f_fit),
                        "kappa": float(kappa), "r2": float(r2), "Qi": qi_fit, "Qe": qe_fit,
                        "pass": ok, "status_builtin": status_builtin})

        fig, ax = plt.subplots(1, 2, figsize=(10, 3))
        ax[0].plot(data["freq"], data["amps"], ".", ms=3, c="k")
        ax[0].axvline(f_min, c="C3", ls="--", lw=0.8)
        ax[0].set_xlabel("Frequency (MHz)")
        ax[0].set_ylabel("Amplitude (ADC units)")
        ax[1].plot(data["freq"][1:-1], data["phase_fix"], ".", ms=3, c="k")
        ax[1].set_xlabel("Frequency (MHz)")
        ax[1].set_ylabel("Phase, slope removed (rad)")
        fig.tight_layout()
        fig.savefig(os.path.join(IMG_DIR, f"fine_q{qi}.png"), dpi=150)
        plt.close(fig)

        if write and ok:
            rspec.update(verbose=False)
            log(f"  Q{qi}: wrote frequency {f_min:.4f} MHz, kappa {kappa:.3f} MHz, Qi, Qe")

    with open(os.path.join(RUN_DIR, f"fine_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w") as f:
        json.dump(summary, f, indent=1)


# ---------------------------------------------------------------------------------------------------
def newest(prefix):
    files = sorted(f for f in os.listdir(RUN_DIR) if f.startswith(prefix) and f.endswith(".json"))
    return os.path.join(RUN_DIR, files[-1]) if files else None


def stage_apply(qubits, write):
    """Write the passing fits of the newest fine run (frequency = dip minimum, kappa, Qi, Qe)."""
    path = newest("fine_")
    if path is None:
        sys.exit("apply: no fine_*.json yet; run the fine stage first")
    rows = {r["qi"]: r for r in json.load(open(path))}
    log(f"apply: {os.path.basename(path)}")
    for qi in qubits:
        r = rows.get(qi)
        if r is None or not r["pass"]:
            log(f"  Q{qi}: no passing fine fit, config unchanged")
            continue
        if write:
            config.update_readout(CFG_FILE, "frequency", r["freq_min"], qi, verbose=False)
            config.update_readout(CFG_FILE, "kappa", r["kappa"], qi, verbose=False)
            if np.isfinite(r.get("Qi", np.nan)):
                config.update_readout(CFG_FILE, "qi", r["Qi"], qi, verbose=False)
                config.update_readout(CFG_FILE, "qe", r["Qe"], qi, verbose=False)
        log(f"  Q{qi}: frequency {r['freq_min']:.4f} MHz, kappa {r['kappa']:.3f} MHz"
            f"{' (written)' if write else ' (not written, no --write)'}")


def pick_readout_point(data, kappa):
    """Low-power resonator frequency and a readout gain RO_BACKOFF below where the dip starts to move."""
    from scipy.ndimage import gaussian_filter1d
    x = np.asarray(data["xpts"], dtype=float)
    amps = np.asarray(data["amps"], dtype=float)
    gains = np.asarray(data["gain_pts"], dtype=float)
    df = x[1] - x[0]
    sig = max(1.0, kappa / df / 4)
    norm = amps / np.median(amps, axis=1, keepdims=True)
    fmin = np.array([x[np.argmin(gaussian_filter1d(row, sig))] for row in norm])
    order = np.argsort(gains)                     # low -> high gain
    f_lo = float(np.median(fmin[order[:3]]))      # the three lowest powers
    tol = max(0.5 * kappa, 2 * df)
    g_edge = gains[order[0]]
    for k in order:
        if abs(fmin[k] - f_lo) < tol:
            g_edge = gains[k]
        else:
            break
    g_ro = max(g_edge / RO_BACKOFF, gains.min())
    k_hi = order[-1]
    return {"f_lo": f_lo, "f_hi": float(fmin[k_hi]), "shift": float(fmin[k_hi] - f_lo),
            "g_edge": float(g_edge), "g_ro": float(g_ro), "fmin": fmin.tolist(), "gains": gains.tolist()}


def stage_power(soc, cfg_dict, qubits, write):
    summary = []
    for qi in qubits:
        cfg = config.load(CFG_FILE)
        kappa = cfg["device"]["readout"]["kappa"][qi]
        activate(soc, qi)
        ps = meas.ResSpecPower(cfg_dict, qi=qi, go=False, params=dict(POWER_PARAMS))
        log(f"Q{qi}: power sweep around {cfg['device']['readout']['frequency'][qi]:.3f} MHz, "
            f"gain {POWER_PARAMS['max_gain'] / POWER_PARAMS['rng']:.3g}-{POWER_PARAMS['max_gain']}")
        data = run_board(lambda: ps.acquire(progress=False), f"Q{qi} power sweep")
        try:
            data = ps.analyze(data=data, fit=True)
        except Exception as e:
            log(f"Q{qi}: power-sweep hanger fits failed ({e}); using dip positions only")
        ps.save_data(data=data)
        pt = pick_readout_point(data, kappa)
        punched = abs(pt["shift"]) > max(kappa, 0.2)
        log(f"Q{qi}: low-power f {pt['f_lo']:.4f}, high-power f {pt['f_hi']:.4f} MHz (shift {pt['shift']:+.3f}, "
            f"{'punch-out seen' if punched else 'NO clear punch-out'}), dip moves above gain {pt['g_edge']:.3g} "
            f"-> readout gain {pt['g_ro']:.3g}")
        summary.append({"qi": qi, **pt, "punched": bool(punched)})

        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.asarray(data["xpts"]); g = np.asarray(data["gain_pts"])
        a = np.asarray(data["amps"]); a = a / np.median(a, axis=1, keepdims=True)
        o = np.argsort(g)
        ax.pcolormesh(x, g[o], a[o], shading="nearest", cmap="viridis")
        ax.plot(np.asarray(pt["fmin"])[o], g[o], "w.", ms=3)
        ax.axvline(pt["f_lo"], c="w", ls="--", lw=0.8)
        ax.axhline(pt["g_ro"], c="r", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("Frequency (MHz)")
        ax.set_ylabel("Readout gain")
        fig.tight_layout()
        fig.savefig(os.path.join(IMG_DIR, f"power_q{qi}.png"), dpi=150)
        plt.close(fig)

        if write:
            config.update_readout(CFG_FILE, "frequency", pt["f_lo"], qi, verbose=False)
            config.update_readout(CFG_FILE, "gain", pt["g_ro"], qi, verbose=False)
            log(f"  Q{qi}: wrote readout frequency {pt['f_lo']:.4f} MHz, gain {pt['g_ro']:.3g}")
    with open(os.path.join(RUN_DIR, f"power_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w") as f:
        json.dump(summary, f, indent=1)


def spec_signal(data):
    """Distance in the IQ plane from the median point, smoothed; with a robust SNR per point."""
    from scipy.ndimage import gaussian_filter1d
    z = np.asarray(data["avgi"], dtype=float) + 1j * np.asarray(data["avgq"], dtype=float)
    s = gaussian_filter1d(np.abs(z - np.median(z)), 1.5)
    base = np.median(s)
    noise = 1.4826 * np.median(np.abs(s - base)) or 1e-12
    return s, (s - base) / noise


def find_spec_peaks(x, snr, n=3, min_sep=20.0):
    cands = []
    for k in np.argsort(snr)[::-1]:
        if all(abs(x[k] - c[0]) > min_sep for c in cands):
            cands.append((float(x[k]), float(snr[k])))
        if len(cands) == n:
            break
    return cands


def stage_qspec(soc, cfg_dict, qubits, write):
    summary = []
    expts = int(round(QSPEC_SPAN / QSPEC_STEP)) + 1
    for qi in qubits:
        activate(soc, qi)
        rec = {"qi": qi}
        best = None
        for gain in (QSPEC_GAIN, QSPEC_GAIN_RETRY):
            qs = meas.QubitSpec(cfg_dict, qi=qi, style="huge", go=False, params={
                "start": QSPEC_START, "span": QSPEC_SPAN, "expts": expts, "gain": gain, "length": QSPEC_LENGTH})
            log(f"Q{qi}: qubit spec {QSPEC_START:.0f}-{QSPEC_START + QSPEC_SPAN:.0f} MHz, {expts} points, gain {gain}")
            data = run_board(lambda: qs.acquire(progress=False), f"Q{qi} qubit spec")
            qs.save_data(data=data)
            x = np.asarray(data["xpts"], dtype=float)
            s, snr = spec_signal(data)
            cands = find_spec_peaks(x, snr)
            log(f"  candidates (MHz, SNR): {', '.join(f'{f:.1f} ({r:.1f})' for f, r in cands)}")
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(x, snr, lw=0.6, c="k")
            ax.axhline(QSPEC_MIN_SNR, c="0.5", ls=":")
            for f0, _ in cands:
                ax.axvline(f0, c="C3", ls="--", lw=0.6)
            ax.set_xlabel("Qubit drive frequency (MHz)")
            ax.set_ylabel("IQ distance (robust SNR)")
            fig.tight_layout()
            fig.savefig(os.path.join(IMG_DIR, f"qspec_wide_q{qi}_g{gain}.png"), dpi=150)
            plt.close(fig)
            rec[f"wide_g{gain}"] = cands
            if cands and cands[0][1] >= QSPEC_MIN_SNR:
                best = (cands[0][0], gain)
                break
        if best is None:
            log(f"Q{qi}: no qubit line above SNR {QSPEC_MIN_SNR} in {QSPEC_START:.0f}-{QSPEC_START + QSPEC_SPAN:.0f} MHz")
            rec["f_ge"] = None
            summary.append(rec)
            continue

        f_c, gain = best
        zg = gain * QSPEC_ZOOM_GAIN_FACTOR
        qz = meas.QubitSpec(cfg_dict, qi=qi, style="medium", go=False, params={
            "start": f_c - QSPEC_ZOOM_SPAN / 2, "span": QSPEC_ZOOM_SPAN, "expts": QSPEC_ZOOM_EXPTS,
            "gain": zg, "length": QSPEC_LENGTH})
        data = run_board(lambda: qz.acquire(progress=False), f"Q{qi} qubit spec zoom")
        f_new, r2 = np.nan, np.nan
        try:
            data = qz.analyze(data=data, fit=True)
            f_new, r2 = float(data["new_freq"]), float(data.get("r2", np.nan))
        except Exception as e:
            log(f"  Q{qi}: zoom fit failed ({e})")
        qz.save_data(data=data)
        xz = np.asarray(data["xpts"], dtype=float)
        _, snr_z = spec_signal(data)
        f_peak = float(xz[np.argmax(snr_z)])
        ok = bool(np.isfinite(f_new) and abs(f_new - f_peak) < 5 and snr_z.max() >= QSPEC_MIN_SNR)
        f_ge = f_new if ok else f_peak
        log(f"Q{qi}: zoom at gain {zg:.3g}: fit {f_new:.3f} MHz (r2 {r2:.2f}), peak {f_peak:.3f} MHz, "
            f"SNR {snr_z.max():.1f} -> f_ge {f_ge:.3f} MHz {'(fit)' if ok else '(peak; fit not trusted)'}")
        rec.update({"f_ge": f_ge, "zoom_fit": f_new, "zoom_peak": f_peak, "zoom_r2": r2,
                    "zoom_snr": float(snr_z.max()), "fit_ok": ok, "gain_wide": gain, "gain_zoom": zg})
        summary.append(rec)

        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(xz, snr_z, ".-", ms=3, lw=0.6, c="k")
        ax.axvline(f_ge, c="C3", ls="--", lw=0.8)
        ax.set_xlabel("Qubit drive frequency (MHz)")
        ax.set_ylabel("IQ distance (robust SNR)")
        fig.tight_layout()
        fig.savefig(os.path.join(IMG_DIR, f"qspec_zoom_q{qi}.png"), dpi=150)
        plt.close(fig)

        if write and snr_z.max() >= QSPEC_MIN_SNR:
            config.update_qubit(CFG_FILE, "f_ge", f_ge, qi, verbose=False)
            log(f"  Q{qi}: wrote f_ge {f_ge:.3f} MHz")
    with open(os.path.join(RUN_DIR, f"qspec_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w") as f:
        json.dump(summary, f, indent=1)


# ---------------------------------------------------------------------------------------------------
def _rabi(cfg_dict, qi, params, label, rec):
    """Amplitude Rabi; writes the pi gain when the fit passes and lands inside the swept range."""
    cfg_file = cfg_dict["cfg_file"]
    rabi = run_board(lambda: meas.RabiExperiment(cfg_dict, qi=qi, params=params), f"Q{qi} {label}")
    e = rabi.cfg.expt
    pi = float(rabi.data.get("pi_length", np.nan))
    ok = bool(rabi.status and np.isfinite(pi) and e.start < pi <= min(e.max_gain, 1.0))
    if ok:
        config.update_qubit(cfg_file, ("pulses", "pi_ge", "gain"), pi, qi, verbose=False)
    log(f"Q{qi}: {label} ({e.start:.3g}-{e.max_gain:.3g}): pi gain {pi:.4f}, r2 {rabi.data.get('r2', np.nan):.2f} "
        f"-> {'written' if ok else 'NOT written'}")
    rec[label] = {"pi_gain": pi, "ok": ok, "r2": float(rabi.data.get("r2", np.nan))}
    return ok


def stage_tuneup(soc, cfg_dict, qubits):
    """Rabi (wide) -> Ramsey recentre -> Rabi (around the new pi gain) -> T2 Ramsey -> T1 -> T2 echo, using
    calib.qubit_tuning.recenter / get_coherence, which write f_ge, T2r, T1, T2e themselves."""
    from slab_qick_calib.calib import qubit_tuning as qt
    cfg_file = cfg_dict["cfg_file"]
    qpath = newest("qspec_")
    found = {}
    if qpath:
        found = {r["qi"]: r.get("f_ge") for r in json.load(open(qpath))}
    summary = []
    for qi in qubits:
        if found.get(qi) is None:
            log(f"Q{qi}: tune-up skipped, no qubit line in {os.path.basename(qpath) if qpath else 'any qspec run'}")
            summary.append({"qi": qi, "skipped": "no qubit line"})
            continue
        activate(soc, qi)
        c0 = config.load(cfg_file)
        rec = {"qi": qi, "f_ge_start": float(c0.device.qubit.f_ge[qi])}
        log(f"Q{qi}: tune-up from f_ge {rec['f_ge_start']:.3f} MHz")
        try:
            # 1. Wide amplitude Rabi: the drive strength on this line is unknown
            if not _rabi(cfg_dict, qi, {"start": 0.003, "max_gain": 1.0, "expts": TUNE_RABI_EXPTS}, "rabi_wide", rec):
                log(f"Q{qi}: no usable Rabi; stopping this qubit's tune-up")
                summary.append(rec)
                continue
            # 2. Ramsey recentring (writes f_ge, T2r)
            rec["recentered"] = bool(qt.recenter(qi, cfg_dict, style="coarse"))
            # 3. Rabi again around the new pi gain (default range: 2.5 oscillations at the config gain)
            _rabi(cfg_dict, qi, {"start": 0.003}, "rabi", rec)
            # 4. Coherence: T2 Ramsey, T1 (sets final_delay = 6 T1), T2 echo
            t2r = run_board(lambda: qt.get_coherence(meas.T2Experiment, qi, cfg_dict, par="T2r"), f"Q{qi} T2r")
            t1 = run_board(lambda: qt.get_coherence(meas.T1Experiment, qi, cfg_dict, par="T1"), f"Q{qi} T1")
            if t1.status:
                config.update_readout(cfg_file, "final_delay", 6 * t1.data["new_t1"], qi, verbose=False,
                                      sig=2, rng_vals=[10, 5 * qt.MAX_T1])
            t2e = run_board(lambda: qt.get_coherence(meas.T2Experiment, qi, cfg_dict, par="T2e"), f"Q{qi} T2e")
            rec.update({"T2r_ok": bool(t2r.status), "T1_ok": bool(t1.status), "T2e_ok": bool(t2e.status)})
        except SystemExit:
            raise
        except Exception as e:  # keep going with the next qubit
            log(f"Q{qi}: tune-up error: {type(e).__name__}: {e}")
            rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            plt.close("all")
            mirror(f"after Q{qi} tune-up")
        c = config.load(cfg_file)
        q = c.device.qubit
        rec.update({"f_ge": float(q.f_ge[qi]), "pi_gain": float(q.pulses.pi_ge.gain[qi]),
                    "T1": float(q.T1[qi]), "T2r": float(q.T2r[qi]), "T2e": float(q.T2e[qi]),
                    "final_delay": float(c.device.readout.final_delay[qi])})
        log(f"Q{qi}: f_ge {rec['f_ge']:.4f} MHz ({rec['f_ge'] - rec['f_ge_start']:+.3f}), pi gain {rec['pi_gain']:.4f}, "
            f"T1 {rec['T1']:.1f} us{'' if rec.get('T1_ok') else ' (fit failed)'}, "
            f"T2r {rec['T2r']:.1f} us{'' if rec.get('T2r_ok') else ' (fit failed)'}, "
            f"T2e {rec['T2e']:.1f} us{'' if rec.get('T2e_ok') else ' (fit failed)'}")
        summary.append(rec)
    with open(os.path.join(RUN_DIR, f"tuneup_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w") as f:
        json.dump(summary, f, indent=1)


# ---------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    all_stages = ("tof", "coarse", "fine", "apply", "power", "qspec", "tuneup")
    ap.add_argument("stages", nargs="*", choices=all_stages, default=["tof", "coarse", "fine"])
    ap.add_argument("--qubits", type=int, nargs="+", default=list(range(NQ)))
    ap.add_argument("--write", action="store_true", help="write results to the config")
    ap.add_argument("--trig-offset", type=float, default=None,
                    help="write this trig_offset (us) for all qubits before the stages (chosen from tof.png)")
    args = ap.parse_args()
    stages = [s for s in all_stages if s in args.stages]
    if "tuneup" in stages and not args.write:
        sys.exit("tuneup writes pi gain, f_ge, T1, T2r, T2e and final_delay as it goes; add --write")

    for d in (IMG_DIR, RUN_DIR, os.path.join(EXPT_PATH, "images", "summary")):
        os.makedirs(d, exist_ok=True)
    log(f"config {CFG_FILE}{'' if args.write else '  (no config writes)'}")
    log(f"data   {EXPT_PATH}")
    log(f"stages {stages}, qubits {args.qubits}")

    if args.trig_offset is not None:
        for qi in range(NQ):
            config.update_readout(CFG_FILE, "trig_offset", args.trig_offset, qi, verbose=False)
        log(f"wrote trig_offset {args.trig_offset} us for all qubits")
    if stages == ["apply"]:
        stage_apply(args.qubits, args.write)
        log("done")
        return

    soc, cfg_dict = connect()
    try:
        if "tof" in stages:
            stage_tof(soc, cfg_dict, args.write)
            mirror("after tof")
        if "coarse" in stages:
            stage_coarse(soc, cfg_dict)
            mirror("after coarse")
        if "fine" in stages:
            stage_fine(soc, cfg_dict, args.qubits, args.write)
            mirror("after fine")
        if "apply" in stages:
            stage_apply(args.qubits, args.write)
        if "power" in stages:
            stage_power(soc, cfg_dict, args.qubits, args.write)
            mirror("after power")
        if "qspec" in stages:
            stage_qspec(soc, cfg_dict, args.qubits, args.write)
            mirror("after qspec")
        if "tuneup" in stages:
            stage_tuneup(soc, cfg_dict, args.qubits)
    finally:  # also on errors and sys.exit, so partial data reaches the drive
        mirror("at exit")
    log("done")


if __name__ == "__main__":
    main()
