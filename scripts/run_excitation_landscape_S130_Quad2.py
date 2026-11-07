"""
Drive-induced multi-excitation landscape (ExcitationLandscape, experimental Fig. 2 of
arXiv:2501.09161) on the S130 Quad2 10x10 chip.

Modes:
    python -u scripts/run_excitation_landscape_S130_Quad2.py check [qubits...]
        Passive 10k-shot histograms on the qubits (default all six), a summary figure,
        then a Ramsey and an amplitude Rabi on the qubit with the best readout. A qubit in a
        hot episode (P(e|g) > HOT_PEG and > 1.5 P(g|e)) is not picked; between qubits whose
        fidelities agree within TIE the lower f_ge wins (more drive range below the
        generator's Nyquist edge). Writes images/excitation_landscape/check_<stamp>.json.
    python -u scripts/run_excitation_landscape_S130_Quad2.py survey QI
        Default ExcitationLandscape sweep (0.3 f_ge to the Nyquist edge, Stark calibration
        at every point).
    python -u scripts/run_excitation_landscape_S130_Quad2.py zoom QI F_START F_STOP STEP [CAL_STEP]
        Drive frequencies F_START..F_STOP (MHz) in STEP; Stark calibration every CAL_STEP MHz
        (default 25) and interpolated in between.
    python -u scripts/run_excitation_landscape_S130_Quad2.py combine QI TAG
        Re-draw the combined map of the chunks of run TAG.
    python -u scripts/run_excitation_landscape_S130_Quad2.py tune QI
        Ramsey and amplitude Rabi with the overrides below (checks a corrected f_ge / pi gain).

Options (any mode): --fge=MHz and --pigain=G replace the qubit's f_ge and pi_ge gain in
memory for every experiment of this process (the config file keeps its values; the h5
configs record what was used); --cal_length, --length, --shots, --expts_gain, --max_gain,
--cal_gain, --stark_max and --cal_reps set those ExcitationLandscape params, and
--prep=g,e,e_swap the prepared states; --cal_from=TAG[,TAG] pools the Stark calibrations of
those runs (their combined h5) into the combined analysis.

Every sweep is split into chunks of about CHUNK_MIN minutes; each chunk is its own
ExcitationLandscape run with its own h5 and images, and the chunks of one run are combined
into one map at the end (h5 and images named excitation_landscape_qubit<QI>_<TAG>_combined).
Touch STOP_FILE to stop cleanly between chunks; never kill the process mid-acquisition
(killed clients have left bf1_soc's readout hung before). Nothing is written to the
config except activate_qubit_rf's rfboard_active record.
"""
import datetime
import glob
import json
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
from slab_qick_calib.experiments.single_qubit import excitation_landscape as el
from slab_qick_calib.helpers import config, rfboard

# ---------------------------------------------------------------- settings
CFG_FILE = "coherence_qubit_S130_Quad2_10x10_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad2_10x10"
NS_PORT = 9090
STOP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "landscape_STOP")

CHECK_QUBITS = [1, 2, 3, 4, 5, 0]
CHECK_SHOTS = 10000
HOT_PEG = 0.10
TIE = 0.01             # fidelities closer than this count as equal readout
CHUNK_MIN = 20         # minutes per chunk
LANDSCAPE = {}         # ExcitationLandscape params shared by every run (defaults otherwise)

opts = {a[2:].split("=")[0]: a.split("=")[1] for a in sys.argv[1:] if a.startswith("--")}
if "prep" in opts:
    LANDSCAPE["prep"] = opts.pop("prep").split(",")
CAL_FROM = opts.pop("cal_from").split(",") if "cal_from" in opts else []
opts = {k: float(v) for k, v in opts.items()}
for key in ("cal_length", "length", "shots", "expts_gain", "max_gain", "cal_gain", "stark_max", "cal_reps"):
    if key in opts:
        LANDSCAPE[key] = int(opts[key]) if key in ("shots", "expts_gain", "cal_reps") else opts[key]

# ---------------------------------------------------------------- connect
cfg_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "samples", "configs", CFG_FILE))
auto_cfg = config.load(cfg_path)
im = InstrumentManager(ns_address=auto_cfg["aliases"]["ip"], port=NS_PORT)
soc = im[auto_cfg["aliases"]["soc"]]
soccfg = QickConfig(soc.get_cfg())
cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": cfg_path, "im": im}
summary_dir = os.path.join(EXPT_PATH, "images", "excitation_landscape")
os.makedirs(summary_dir, exist_ok=True)
stamp = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def activate(qi):
    rfboard.activate_qubit_rf(qi, soc, config.load(cfg_path), cfg_file=cfg_path)


def f_ge_of(qi):
    return opts.get("fge", auto_cfg["device"]["qubit"]["f_ge"][qi])


def pulse_params(qi):
    """freq/gain params for T2Experiment and RabiExperiment from the overrides."""
    p = {"freq": opts["fge"]} if "fge" in opts else {}
    if "pigain" in opts:
        p["gain"] = opts["pigain"]
    return p


def apply_overrides(exp, qi):
    """In-memory f_ge / pi gain for an experiment built with go=False."""
    if "fge" in opts:
        exp.cfg.device.qubit.f_ge[qi] = opts["fge"]
    if "pigain" in opts:
        exp.cfg.device.qubit.pulses.pi_ge.gain[qi] = opts["pigain"]


def tune(qi):
    activate(qi)
    t2 = meas.T2Experiment(cfg_dict, qi=qi, progress=False, display=True,
                           params={"active_reset": False, **pulse_params(qi)})
    plt.close("all")
    rabi = meas.RabiExperiment(cfg_dict, qi=qi, progress=False, display=True,
                               params={"active_reset": False, **{k: v for k, v in pulse_params(qi).items()
                                                                 if k == "freq"}})
    plt.close("all")
    fit = np.ravel(t2.data.get("best_fit", [np.nan] * 4))
    log(f"Ramsey at {t2.cfg.expt.freq:.4f} MHz (detuning {t2.cfg.expt.ramsey_freq:.4f}): fringe {fit[1]:.4f} MHz, "
        f"T2 {fit[3]:.1f} us, new_freq {float(t2.data.get('new_freq', np.nan)):.4f}; "
        f"Rabi pi gain {float(rabi.data.get('pi_length', np.nan)):.4f}  ({t2.fname}, {rabi.fname})")


# ---------------------------------------------------------------- check
def check(qubits):
    rows = []
    for qi in qubits:
        activate(qi)
        shot = meas.HistogramExperiment(cfg_dict, qi=qi, progress=False, display=True,
                                        params={"shots": CHECK_SHOTS, "active_reset": False})
        plt.close("all")
        row = dict(qubit=qi, fid=float(shot.data["fids"][0]), peg=float(shot.data["err_g"]),
                   pge=float(shot.data["err_e"]), f_ge=float(auto_cfg["device"]["qubit"]["f_ge"][qi]),
                   file=shot.fname)
        row["hot"] = bool(row["peg"] > HOT_PEG and row["peg"] > 1.5 * row["pge"])
        rows.append(row)
        log(f"Q{qi}: fidelity {row['fid']:.3f}  P(e|g) {row['peg']:.3f}  P(g|e) {row['pge']:.3f}"
            f"{'  HOT' if row['hot'] else ''}")

    ok = [r for r in rows if not r["hot"]] or rows
    best = max(r["fid"] for r in ok)
    pick = min((r for r in ok if r["fid"] >= best - TIE), key=lambda r: r["f_ge"])
    log(f"picked Q{pick['qubit']} (fidelity {pick['fid']:.3f}, f_ge {pick['f_ge']:.1f} MHz)")

    # Summary figure: fidelity and the two errors per qubit
    fig, ax = plt.subplots(figsize=(6, 3.6))
    q = np.array([r["qubit"] for r in rows])
    w = 0.27
    ax.bar(q - w, [r["fid"] for r in rows], w, color="#4053d3", label="Fidelity")
    ax.bar(q, [r["peg"] for r in rows], w, color="#b51d14", label="P(e | prepared g)")
    ax.bar(q + w, [r["pge"] for r in rows], w, color="0.5", label="P(g | prepared e)")
    ax.annotate("Picked", (pick["qubit"] - w, pick["fid"]), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8)
    ax.set_xticks(q)
    ax.set_xlabel("Qubit")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(summary_dir, f"readout_check_{stamp}.png"), dpi=120)
    plt.close(fig)

    qi = pick["qubit"]
    activate(qi)
    t2 = meas.T2Experiment(cfg_dict, qi=qi, progress=False, display=True, params={"active_reset": False})
    plt.close("all")
    rabi = meas.RabiExperiment(cfg_dict, qi=qi, progress=False, display=True, params={"active_reset": False})
    plt.close("all")
    out = dict(rows=rows, picked=qi, ramsey_file=t2.fname, rabi_file=rabi.fname,
               ramsey_new_freq=float(t2.data.get("new_freq", np.nan)),
               ramsey_t2=float(np.ravel(t2.data.get("best_fit", [np.nan] * 4))[3]),
               rabi_pi_gain=float(rabi.data.get("pi_length", np.nan)),
               config_pi_gain=float(auto_cfg["device"]["qubit"]["pulses"]["pi_ge"]["gain"][qi]))
    with open(os.path.join(summary_dir, f"check_{stamp}.json"), "w") as f:
        json.dump(out, f, indent=1)
    log(f"Ramsey: new_freq {out['ramsey_new_freq']:.4f} (config {pick['f_ge']:.4f}) MHz, "
        f"T2 {out['ramsey_t2']:.1f} us; Rabi pi gain {out['rabi_pi_gain']:.4f} (config {out['config_pi_gain']:.4f})")
    return qi


# ---------------------------------------------------------------- landscape
def point_times(qi):
    """Seconds for the leakage runs of one drive frequency, and for one Stark calibration."""
    ro = auto_cfg["device"]["readout"]
    e = {"shots": 300, "expts_gain": 16, "expts_cal": 6, "expts_phase": 6,
         "cal_reps": 2 * int(ro["reps"][qi] * ro["reps_base"]), "prep": ["g", "e"], **LANDSCAPE}
    t_shot = (ro["final_delay"][qi] + 8) * 1e-6
    leak = len(e["prep"]) * e["shots"] * e["expts_gain"] * t_shot + 1
    cal = (e["expts_cal"] + 1) * (e["expts_phase"] * e["cal_reps"] * t_shot + 0.5)
    return leak, cal


def run_landscape(qi, freqs, cal_step=None, tag=None):
    """Chunks of ExcitationLandscape over freqs (MHz); returns the run tag."""
    tag = tag or datetime.datetime.now().strftime("%m%d_%H%M")
    f_ge = f_ge_of(qi)
    freqs = np.asarray(freqs, dtype=float)
    freqs = freqs[np.abs(freqs - f_ge) >= LANDSCAPE.get("skip_width", 50.0)]
    t_leak, t_cal = point_times(qi)
    # calibrated fraction of the points: all, or about one per cal_step MHz
    cal_frac = 1.0 if cal_step is None else min(1.0, (np.ptp(freqs) / cal_step + 1) / len(freqs))
    per_freq = t_leak + cal_frac * t_cal
    n_chunk = max(2, int(CHUNK_MIN * 60 / per_freq))
    chunks = [freqs[i:i + n_chunk] for i in range(0, len(freqs), n_chunk)]
    log(f"run {tag}: Q{qi}, {len(freqs)} drive frequencies {freqs.min():.1f}-{freqs.max():.1f} MHz in "
        f"{len(chunks)} chunks, about {len(freqs) * per_freq / 3600:.1f} h")
    activate(qi)
    files = []
    for n, fr in enumerate(chunks):
        if os.path.exists(STOP_FILE):
            log(f"STOP file found, stopping before chunk {n + 1}")
            break
        params = {**LANDSCAPE, "freqs": [float(f) for f in fr]}
        if cal_step is not None:
            params["cal_points"] = max(2, int(np.ceil(np.ptp(fr) / cal_step)) + 1)
        log(f"chunk {n + 1}/{len(chunks)}: {fr.min():.1f}-{fr.max():.1f} MHz, {len(fr)} points")
        exp = el.ExcitationLandscape(cfg_dict, qi=qi, go=False, progress=False,
                                     prefix=f"excitation_landscape_qubit{qi}_{tag}", params=params)
        apply_overrides(exp, qi)
        try:
            exp.go(analyze=True, display=True, progress=False, save=True)
        except Exception as err:   # keep the night going; the chunk's data may be partial
            log(f"chunk {n + 1} failed: {err!r}")
            try:
                exp.save_data(exp.data)
            except Exception:
                pass
        plt.close("all")
        files.append(exp.fname)
        log(f"chunk {n + 1} saved {exp.fname}")
    combine(qi, tag)
    return tag


def combine(qi, tag):
    """One analysis and map over every chunk of run tag."""
    files = sorted(f for f in glob.glob(os.path.join(EXPT_PATH, "data", f"excitation_landscape_qubit{qi}_{tag}_*.h5"))
                   if "combined" not in f)
    if not files:
        log(f"no chunks for {tag}")
        return None
    parts = [el.ExcitationLandscape.from_h5file(f) for f in files]
    parts = [p for p in parts if "I" in p.data and len(p.data["drive_freqs"])]
    exp = parts[0]
    keys0 = ["drive_freqs", "xpts", "gain_pts", "I", "Q"]
    keys1 = ["cal_freqs", "cal_I", "cal_Q"]
    data = {k: np.concatenate([p.data[k] for p in parts], axis=0) for k in keys0 + keys1}
    data["cal_gains"], data["cal_phases"] = exp.data["cal_gains"], exp.data["cal_phases"]
    exp.fname = os.path.join(EXPT_PATH, "data", f"excitation_landscape_qubit{qi}_{tag}_combined.h5")
    exp.path = EXPT_PATH   # from_h5file points path at data/; images belong in EXPT_PATH/images
    cal_from = [os.path.join(EXPT_PATH, "data", f"excitation_landscape_qubit{qi}_{t}_combined.h5")
                for t in CAL_FROM]
    exp.data = exp.analyze(data=data, cal_from=cal_from or None)
    exp.save_data(exp.data)
    exp.display(data=exp.data)
    plt.close("all")
    log(f"combined {len(parts)} chunks ({len(data['drive_freqs'])} frequencies) -> {exp.fname}")
    return exp


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    mode = sys.argv[1]
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    log(f"{' '.join(sys.argv[1:])}  (config {cfg_path}, data {EXPT_PATH})")
    if mode == "check":
        check([int(a) for a in args] or CHECK_QUBITS)
    elif mode == "tune":
        tune(int(args[0]))
    elif mode == "survey":
        qi = int(args[0])
        f_ge = f_ge_of(qi)
        ch = auto_cfg["hw"]["soc"]["dacs"]["qubit"]["ch"][qi]
        f_top = soccfg["gens"][ch]["fs"] / 2 * auto_cfg["hw"]["soc"]["dacs"]["qubit"]["nyquist"][qi]
        run_landscape(qi, f_ge * np.linspace(0.3, min(2.0, 0.98 * f_top / f_ge), 61))
    elif mode == "zoom":
        qi, f0, f1, step = int(args[0]), float(args[1]), float(args[2]), float(args[3])
        cal_step = float(args[4]) if len(args) > 4 else 25.0
        run_landscape(qi, np.arange(f0, f1 + step / 2, step), cal_step=cal_step)
    elif mode == "combine":
        combine(int(args[0]), args[1])
    log("done")
