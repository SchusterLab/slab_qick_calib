"""
Time-track T1, T2 Ramsey and f_ge on all 6 qubits of L004 Quad1.

Based on run_time_tracking_S127_Quad4.py. Wraps calib.time_tracking.time_tracking
in fast mode: each round switches the RF board to a qubit and runs a T1 sweep, a
Ramsey sweep and an echo sweep (100 points each, see SWEEPS), then moves to the
next qubit. Rounds run back to back, so the sampling interval is set by how long
a round takes and is not uniform.

Sweep spans self-tune: a qubit's next T1/Ramsey span follows its own last good
fit, seeded from the config on the first round.

The drive frequency is never written back: every round drives each qubit at
its config f_ge, and the Ramsey-corrected f_ge is only recorded. On this chip
that matters -- Q0, Q1 and Q3 jump by ~100 kHz between rounds, and feeding the
Ramsey correction back (freq_tracking) walked Q1's and Q3's drive away from the
qubit by ~150 kHz per round.

Usage:
    python scripts/run_time_tracking_L004_Quad1.py 0.01    # short test, 1 round
    python scripts/run_time_tracking_L004_Quad1.py 12 2    # shakedown, 2 rounds
    python scripts/run_time_tracking_L004_Quad1.py 12      # the real run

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
CFG_FILE = "coherence_qubit_L004_Quad1_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_L004_Quad1"

QUBIT_LIST = [0, 1, 2, 3, 4, 5]
NS_PORT = 9090          # the soc registers on 9090, not the default

# fast=True measures only T1 and T2 Ramsey per qubit per round.
FAST = True
# Ceilings on the recorded T1/T2, overriding time_tracking.MAX_T1 / MAX_T2.
# A runaway fit would otherwise become the next round's sweep span and stall
# the run. Set either to None to leave that quantity unclamped.
T1_MAX = 1100
T2_MAX = 250
# Write a PNG of every individual T1/Ramsey sweep with its fit overlaid, into
# <run_id>/images/, alongside the config that produced it. Figures are closed
# as they are written, so this does not accumulate memory over a long run.
SAVE_IMAGES = True
BF_CLIENT = None        # set to a fridge client for mxc_temp / pulsetube_on

# Points per sweep, and whether to add an echo sweep to each round. Fast mode's
# defaults are 30 T1 and 50 Ramsey points with no echo; the notebook measures
# all three with 100. An "echo" entry turns the echo on (span 3.2*T2e,
# ramsey_freq 1.5/T2e, seeded from the config T2e). None = fast defaults.
SWEEPS = {"t1": 100, "ramsey": 100, "echo": 100}

# Ramsey overrides (T2Experiment kwargs; see time_tracking.measure_fast). The
# 2026-10-10 test with the notebook's fixed 10 kHz detuning showed why the
# adaptive 1.5/T2 is kept: Q4 and Q5 sit within ~6 kHz of their drive, so a
# fixed 10 kHz gives under one fringe and the T2* fit is unconstrained (Q4
# 46 +- 36 us), while Q0-Q3 are hundreds of kHz off and fold. max_err=10 as in
# the notebook cell; span 3*T2 as in the notebook's default.
RAMSEY_PARAMS = {"max_err": 10, "span_mult": 3}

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
print(f"Sweeps: {'fast defaults' if SWEEPS is None else SWEEPS}")
print(f"Ramsey: {'fast defaults' if RAMSEY_PARAMS is None else RAMSEY_PARAMS}\n")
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
    ramsey_params=RAMSEY_PARAMS,
    sweeps=SWEEPS,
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
                             ("t2e", "T2E", "us"), ("tphi", "Tphi", "us")):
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
