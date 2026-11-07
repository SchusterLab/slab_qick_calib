"""
Time-track T1, T2 Ramsey, T2 echo and f_ge on the S130 Quad3 SQUID qubits.

Same recipe as run_time_tracking_S130_Quad2.py: calib.time_tracking.time_tracking
in fast mode. Each round switches the RF board to a qubit and runs a 30-point T1
sweep, a 50-point Ramsey sweep (span 3.2*T2, detuning 1.5/T2) and, with ECHO_POINTS
set, an echo sweep (span 3.2*T2e), then moves to the next qubit. Rounds run back to
back, so the sampling interval is set by how long a round takes and is not uniform.

Sweep spans self-tune: a qubit's next T1/Ramsey span follows its own last good
fit, seeded from the config on the first round. The drive frequency is never
written back; the Ramsey-corrected f_ge is only recorded.

Operating point: zero bias. activate_qubit_rf sets each enabled DC line to its
config dc_val (0 V for Q2 on ch 3 and Q3 on ch 0), so every flux line stays at 0 V.

Qubits: Q0, Q2, Q3, Q4, Q5. Q1 is left out: its resonator shows no qubit (no line
in 1.0-4.7 GHz, no punch-out over 40 dB, 2026-10-17).
Read the recorded f_ge with care where a single-frequency Ramsey does not apply:
Q0 is a ~190 kHz charge-parity doublet, Q3 a 5-9 MHz doublet driven at its
midpoint (its fast-mode Ramsey aliases), and Q2 wanders by +-0.5 MHz at 0 V.
Echo and T1 are unaffected.

Final delays are 0.8-4.1 ms per shot, so a round over the five qubits takes
roughly 8 min: about 90 rounds in 12 hours.

Usage:
    python scripts/run_time_tracking_S130_Quad3.py 0.01    # short test, 1 round
    python scripts/run_time_tracking_S130_Quad3.py 12 2    # shakedown, 2 rounds
    python scripts/run_time_tracking_S130_Quad3.py 12      # the real run

The optional second argument caps the number of rounds; the run ends at
whichever of the two limits is reached first.

Output (all under <EXPT_PATH>/Tracking/):
    <run_id>/            per-sweep h5 files
    <run_id>/images/     one PNG (and the config that produced it) per sweep
    csv/<run_id>_qubit_<qi>_tracking.csv    rewritten after every round
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")   # no blocking plt.show() in a 12-hour script

import numpy as np
from qick import QickConfig

from slab_qick_calib.exp_handling.instrumentmanager import InstrumentManager
from slab_qick_calib.helpers import config
from slab_qick_calib.calib.time_tracking import time_tracking

# ---------------------------------------------------------------- settings
CFG_FILE = "coherence_qubit_S130_Quad3_SQUID_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad3_SQUID"

QUBIT_LIST = [0, 2, 3, 4, 5]   # Q1 has no qubit
NS_PORT = 9090          # the soc registers on 9090, not the default

# fast=True measures only T1 and T2 Ramsey per qubit per round.
FAST = True
# Ceilings on the recorded T1/T2, overriding time_tracking.MAX_T1 / MAX_T2.
# A runaway fit would otherwise become the next round's sweep span and stall
# the run. Set either to None to leave that quantity unclamped. The config T1s
# reach 690 us here (Q0) and have read up to 910 us on this wafer, so the module
# default of 1100 us is too close to a real value; T2e is at most ~125 us.
T1_MAX = 1500
T2_MAX = 300
# Points in the echo sweep added to every round (span 3.2*T2e, seeded from the config
# T2e); None runs T1 and Ramsey only. Active reset needs no setting here: each
# experiment follows device.readout.active_reset[qi] in the config.
ECHO_POINTS = 50
# Write a PNG of every individual T1/Ramsey sweep with its fit overlaid, into
# <run_id>/images/, alongside the config that produced it. Figures are closed
# as they are written, so this does not accumulate memory over a long run.
SAVE_IMAGES = True
BF_CLIENT = None        # set to a fridge client for mxc_temp / pulsetube_on

TOTAL_TIME = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
MAX_ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else None

# ---------------------------------------------------------------- connect
cfg_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "samples", "configs", CFG_FILE)
)
auto_cfg = config.load(cfg_path)

im = InstrumentManager(ns_address=auto_cfg["aliases"]["ip"], port=NS_PORT)
soc = im[auto_cfg["aliases"]["soc"]]
soccfg = QickConfig(soc.get_cfg())
cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": cfg_path,
            "im": im}

print(f"Connected to {auto_cfg['aliases']['soc']} at {auto_cfg['aliases']['ip']}:{NS_PORT}")
print(f"Config: {cfg_path}")
print(f"Data:   {EXPT_PATH}")
rounds_note = "" if MAX_ROUNDS is None else f", max {MAX_ROUNDS} rounds"
print(f"Tracking qubits {QUBIT_LIST} for {TOTAL_TIME} hr{rounds_note} "
      f"(fast={FAST}, save_images={SAVE_IMAGES})")
print(f"Ceilings: T1_MAX={T1_MAX} us, T2_MAX={T2_MAX} us")
print(f"Echo: {f'{ECHO_POINTS} points' if ECHO_POINTS else 'off'}; active reset per qubit: "
      f"{[bool(x) for x in auto_cfg['device']['readout']['active_reset']]}\n")
print("Seed values from config:")
for qi in QUBIT_LIST:
    print(f"  Q{qi}: f_ge {auto_cfg['device']['qubit']['f_ge'][qi]:9.4f} MHz  "
          f"T1 {auto_cfg['device']['qubit']['T1'][qi]:7.2f} us  "
          f"T2r {auto_cfg['device']['qubit']['T2r'][qi]:7.2f} us")
print()

# ---------------------------------------------------------------- the track
tt, tracking_path, tt_stats, tracking_id = time_tracking(
    QUBIT_LIST, cfg_dict,
    total_time=TOTAL_TIME,
    display=SAVE_IMAGES,
    fast=FAST,
    soc=soc,
    bf_client=BF_CLIENT,
    t1_max=T1_MAX,
    t2_max=T2_MAX,
    max_rounds=MAX_ROUNDS,
    sweeps={"echo": ECHO_POINTS} if ECHO_POINTS else None,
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
    for key, label, unit in (("t1", "T1", "us"), ("t2", "T2*", "us"),
                             ("tphi", "Tphi", "us")):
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
