"""
Time-track T1, T2 Ramsey, echo and f_ge on S130 Quad2 (10x10 chip) with active reset.

Run it right after calibrating the readout: it uses the config's phase, threshold
(+ reset_thr_offset), reset count and reset_delay as they are, and writes nothing
to the config.

Same recipe as run_time_tracking_S130_Quad2.py (fast mode: 30-point T1, 50-point
Ramsey with span 3.2*T2 and detuning 1.5/T2, an echo with ECHO_POINTS, spans
following each qubit's last good fit), plus a recorded check on active reset:

  start       a passive single-shot histogram per active-reset qubit, the reference.
  checks      on round 0 and every AR_CHECK['every'] rounds (default 20), before
              that qubit's sweeps, a steady-state active-reset histogram (every shot
              right after the previous shot's reset). It passes when its fidelity is
              >= max(floor, reference - tol) and the reset threshold sits between the
              g and e blobs. The qubit runs with active reset either way; set
              AR_SETTINGS = {"gate": True} to run it passive after a failing check.

Qubits outside the active-reset set run passive whatever the config flag says.
The CSVs get columns ar (1 = that round used active reset), ar_ok (1 = its check
passed), ar_fid, ar_peg, ar_pge, ar_thr_frac.

Usage:
    python -u scripts/run_time_tracking_ar_S130_Quad2.py 0.01          # 1-round test
    python -u scripts/run_time_tracking_ar_S130_Quad2.py 12 2          # shakedown, 2 rounds
    python -u scripts/run_time_tracking_ar_S130_Quad2.py 12            # the real run
    python -u scripts/run_time_tracking_ar_S130_Quad2.py 12 --ar=1,2   # pick the reset qubits
    python -u scripts/run_time_tracking_ar_S130_Quad2.py 12 --qubits=1,2,3,4,5 --ar=1,2,3,4,5

The optional second argument caps the number of rounds. --ar=... overrides
AR_QUBITS and --qubits=... overrides QUBIT_LIST for this run. To end a run
early, create an empty file named STOP in its <run_id>/ folder: it finishes
the current round, writes the CSVs and exits (no kill mid-acquisition).

Output (all under <EXPT_PATH>/Tracking/):
    <run_id>/            per-sweep h5 files, including the active-reset checks
    <run_id>/images/     one PNG (and the config that produced it) per sweep
    csv/<run_id>_qubit_<qi>_tracking.csv    rewritten after every round
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")   # no blocking plt.show() in a 12-hour script

import numpy as np
import Pyro4
from qick import QickConfig

from slab_qick_calib.exp_handling.instrumentmanager import InstrumentManager
from slab_qick_calib.helpers import config
from slab_qick_calib.calib.time_tracking import AR_CHECK, time_tracking

# ---------------------------------------------------------------- settings
CFG_FILE = "coherence_qubit_S130_Quad2_10x10_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad2_10x10"

QUBIT_LIST = [0, 1, 2, 3, 4, 5]
NS_PORT = 9090          # the soc registers on 9090, not the default
# Used when the nameserver doesn't list the board (the board's daemon serves without it); changes
# whenever the board server restarts
BOARD_URI = "PYRO:obj_969403b48a9d4230be182ff207904f68@10.108.30.74:39397"

# Qubits measured with active reset: "config" takes those with
# device.readout.active_reset True when the run starts; or a list, e.g. [1, 2].
AR_QUBITS = "config"
# Overrides for the per-round check (module defaults in AR_CHECK): shots per state,
# tol (allowed drop below the passive reference), floor (minimum fidelity), frac
# (allowed threshold position along the g -> e span), gate (True: a failing check
# runs the qubit passive; default False: always active reset, the check is only
# recorded), every (check on round 0 and every this many rounds; None never).
AR_SETTINGS = {}

T1_MAX = 3000           # us; ceilings on the recorded T1/T2 (see the passive script). Active reset
                        # stretches the fitted T1 (Q4 1306 us on 11-05), and Q1's echo passed 500 us
T2_MAX = 3000           # applies to T2* and T2e; 2 x T1_MAX, the physical limit
ECHO_POINTS = 50        # None runs T1 and Ramsey only
SAVE_IMAGES = True
BF_CLIENT = None        # set to a fridge client for mxc_temp / pulsetube_on

# ---------------------------------------------------------------- arguments
args = [a for a in sys.argv[1:] if not a.startswith("--")]
TOTAL_TIME = float(args[0]) if len(args) > 0 else 12.0
MAX_ROUNDS = int(args[1]) if len(args) > 1 else None
for a in sys.argv[1:]:
    if a.startswith("--ar="):
        AR_QUBITS = [int(x) for x in a[len("--ar="):].split(",") if x.strip()]
    elif a.startswith("--qubits="):
        QUBIT_LIST = [int(x) for x in a[len("--qubits="):].split(",") if x.strip()]

# ---------------------------------------------------------------- connect
cfg_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "samples", "configs", CFG_FILE)
)
auto_cfg = config.load(cfg_path)

im = InstrumentManager(ns_address=auto_cfg["aliases"]["ip"], port=NS_PORT)
if auto_cfg["aliases"]["soc"] not in im:
    print(f"Board not found through the nameserver; connecting to {BOARD_URI} directly")
    im[auto_cfg["aliases"]["soc"]] = Pyro4.Proxy(BOARD_URI)
soc = im[auto_cfg["aliases"]["soc"]]
soccfg = QickConfig(soc.get_cfg())
cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": cfg_path,
            "im": im}

ro = auto_cfg["device"]["readout"]
q = auto_cfg["device"]["qubit"]
ar_list = ([qi for qi in QUBIT_LIST if ro["active_reset"][qi]] if AR_QUBITS == "config"
           else [qi for qi in QUBIT_LIST if qi in AR_QUBITS])

print(f"Connected to {auto_cfg['aliases']['soc']} at {auto_cfg['aliases']['ip']}:{NS_PORT}")
print(f"Config: {cfg_path}")
print(f"Data:   {EXPT_PATH}")
rounds_note = "" if MAX_ROUNDS is None else f", max {MAX_ROUNDS} rounds"
print(f"Tracking qubits {QUBIT_LIST} for {TOTAL_TIME} hr{rounds_note} (save_images={SAVE_IMAGES})")
print(f"Ceilings: T1_MAX={T1_MAX} us, T2_MAX={T2_MAX} us; "
      f"echo: {f'{ECHO_POINTS} points' if ECHO_POINTS else 'off'}")
print(f"Active reset on {ar_list} (AR_QUBITS={AR_QUBITS!r}), check {({**AR_CHECK, **AR_SETTINGS})}\n")
print("Seed values from config:")
for qi in QUBIT_LIST:
    line = (f"  Q{qi}: f_ge {q['f_ge'][qi]:9.4f} MHz  T1 {q['T1'][qi]:7.2f} us  "
            f"T2r {q['T2r'][qi]:7.2f} us  T2e {q['T2e'][qi]:7.2f} us  F {ro['fidelity'][qi]:.3f}")
    if qi in ar_list:
        delay = ro["reset_delay"][qi] if "reset_delay" in ro else 1.0
        offset = ro["reset_thr_offset"][qi] if "reset_thr_offset" in ro else 0.0
        line += (f"  | reset {ro['reset'][qi]} rounds, delay {delay:g} us, threshold "
                 f"{ro['threshold'][qi]:.2f}{offset:+.2f} (g {ro['g_mean'][qi]:.1f}, "
                 f"e {ro['e_mean'][qi]:.1f}), phase {ro['phase'][qi]:.1f}")
    print(line)
print()

# ---------------------------------------------------------------- the track
tt, tracking_path, tt_stats, tracking_id = time_tracking(
    QUBIT_LIST, cfg_dict,
    total_time=TOTAL_TIME,
    display=SAVE_IMAGES,
    fast=True,
    soc=soc,
    bf_client=BF_CLIENT,
    t1_max=T1_MAX,
    t2_max=T2_MAX,
    max_rounds=MAX_ROUNDS,
    sweeps={"echo": ECHO_POINTS} if ECHO_POINTS else None,
    active_reset=AR_QUBITS,
    ar_check=AR_SETTINGS,
)

# ---------------------------------------------------------------- summary
print(f"\n=== Summary: {tracking_id} ===")
print(f"Data:  {tracking_path}")
if SAVE_IMAGES:
    print(f"Plots: {os.path.join(str(tracking_path), 'images')}")
print(f"CSVs:  {os.path.join(EXPT_PATH, 'Tracking', 'csv')}")
for j, qi in enumerate(QUBIT_LIST):
    if j >= len(tt) or len(tt[j]["t1"]) == 0:
        print(f"Q{qi}: no successful measurements")
        continue
    d = tt[j]
    n = len(d["t1"])
    line = f"Q{qi}: {n} points"
    if qi in ar_list:
        line += f" ({int(np.nansum(d['ar']))} with active reset)"
    for key, label, unit in (("t1", "T1", "us"), ("t2", "T2*", "us"),
                             ("t2e", "T2e", "us"), ("tphi", "Tphi", "us")):
        if key not in d:
            continue
        v = np.asarray(d[key], dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            line += f" | {label} {np.mean(v):.1f}+-{np.std(v):.1f} {unit}"
    f = np.asarray(d["f_ge"], dtype=float)
    f = f[np.isfinite(f)]
    if f.size:
        line += (f" | f_ge {np.mean(f):.4f} MHz, std {1e3*np.std(f):.1f} kHz, "
                 f"drift {1e3*np.ptp(f):.1f} kHz")
    print(line)
print("Done!")
