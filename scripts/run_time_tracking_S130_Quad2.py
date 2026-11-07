"""
Time-track T1, T2 Ramsey and f_ge on all 6 qubits of S130 Quad2 (10x10 chip).

Same recipe as run_time_tracking_S127_Quad4.py: calib.time_tracking.time_tracking
in fast mode. Each round switches the RF board to a qubit and runs a 30-point T1
sweep, a 50-point Ramsey sweep (span 3.2*T2, detuning 1.5/T2) and, with ECHO_POINTS
set, an echo sweep (span 3.2*T2e), then moves to the next qubit. Rounds run back to
back, so the sampling interval is set by how long a round takes and is not uniform.
Qubits with device.readout.active_reset set use it (final delay 1 us instead of
~5 T1), which makes their sweeps far shorter.

Sweep spans self-tune: a qubit's next T1/Ramsey span follows its own last good
fit, seeded from the config on the first round. The drive frequency is never
written back; the Ramsey-corrected f_ge is only recorded.

This chip has long T1s (380-910 us in the config) and therefore long final
delays (2.3-5.5 ms per shot), so a round over the six qubits takes roughly
10 min: about 70 rounds in 12 hours.

Usage:
    python scripts/run_time_tracking_S130_Quad2.py 0.01    # short test, 1 round
    python scripts/run_time_tracking_S130_Quad2.py 12 2    # shakedown, 2 rounds
    python scripts/run_time_tracking_S130_Quad2.py 12      # the real run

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
CFG_FILE = "coherence_qubit_S130_Quad2_10x10_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad2_10x10"

QUBIT_LIST = [0, 1, 2, 3, 4, 5]
NS_PORT = 9090          # the soc registers on 9090, not the default

# fast=True measures only T1 and T2 Ramsey per qubit per round.
FAST = True
# Ceilings on the recorded T1/T2, overriding time_tracking.MAX_T1 / MAX_T2.
# A runaway fit would otherwise become the next round's sweep span and stall
# the run. Set either to None to leave that quantity unclamped. The config T1s
# reach 910 us here, so the module default of 1100 us is too close to a real
# value; T2 Ramsey is at most 120 us in the config.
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
