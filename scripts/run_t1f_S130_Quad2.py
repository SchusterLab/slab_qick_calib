"""
T1 of |f> on all six qubits of S130 Quad2 (10x10 chip), passive, with T1fExperiment.

For each qubit (Q1-Q5 first, Q0 last: it is the slowest and has the weakest readout):
    1. switch the RF board to it
    2. a fresh passive T1 of e (fast, 30 points); when the fit passes it sets the span
       (SPAN_MULT x T1) and the final delay (at least FINAL_DELAY_T1 x T1; the config's 6 x T1
       is from older T1s and Q5 now reads 1.5x longer)
    3. e-f calibration (--no-ef-cal skips), written to the config only when the fit passes:
       - EF_FULL qubits (Q0: f_ef and pi_ef are from the last cooldown, sigma 20 ns on the old
         drive line): e-f spectroscopy over EF_COARSE_SPAN around f_ge + alpha (EF_WIDE_SPAN if
         that fails), then EF_FINE_SPAN, then an e-f amplitude Rabi at EF_SIGMA -> f_ef, pi_ef
       - the others (recalibrated 2026-11-03): e-f amplitude Rabi only -> pi_ef gain, written
         when within EF_GAIN_TOL of the config
    4. T1fExperiment: g, e, f prepared x rotations ROTATIONS, SHOTS x ROUNDS shots per wait,
       EXPTS waits (see experiments/single_qubit/t1_f.py)
Nothing else is written to the config. Everything runs with active_reset False.

Usage:
    python -u scripts/run_t1f_S130_Quad2.py --dry-run           # plan, time estimate, offline compile
    python -u scripts/run_t1f_S130_Quad2.py                     # all qubits
    python -u scripts/run_t1f_S130_Quad2.py 3 4                 # only Q3 and Q4
    python -u scripts/run_t1f_S130_Quad2.py --after-pid 38360   # start once that process has exited

With --after-pid it waits for the process to exit and then for the notebook to be idle (no file in
data/ or images/ for NOTEBOOK_IDLE_S); without it, a busy notebook aborts the start.
To stop cleanly between experiments, create the stop file printed at startup.

Output:
    <EXPT_PATH>/data/t1_f_qubit<qi>_*.h5 (+ _populations / _iq PNGs in images/), T1/spectroscopy/Rabi files as usual
    <EXPT_PATH>/t1_f/<run_id>.json      manifest: calibration, settings, results per qubit
    <EXPT_PATH>/t1_f/<run_id>_summary.png
"""
import argparse
import ctypes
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
import Pyro4
from qick import QickConfig

from slab_qick_calib.exp_handling.instrumentmanager import InstrumentManager
import slab_qick_calib.experiments as meas
from slab_qick_calib.experiments.single_qubit.t1_f import PREP, T1fExperiment
from slab_qick_calib.helpers import config, rfboard

# ---------------------------------------------------------------- settings
CFG_FILE = "coherence_qubit_S130_Quad2_10x10_rfboard.yml"
EXPT_PATH = r"H:\Other computers\New BF1 Measurement\_Data\coherence_qubit_S130_Quad2_10x10"
LABEL = "S130 Quad2"
NS_PORT = 9090          # the soc registers on 9090, not the default
# Used when the nameserver PC is down (the board's daemon serves without it); changes whenever the
# board server restarts, so --uri overrides it
BOARD_URI = "PYRO:obj_969403b48a9d4230be182ff207904f68@10.108.30.74:39397"
QUBIT_LIST = [1, 2, 3, 4, 5, 0]
SHOTS = 250             # per wait, preparation, rotation and round
ROUNDS = 4              # programs alternate every round, so drift is shared by all of them
EXPTS = 41
ROTATIONS = ["none", "ge"]
SPAN_MULT = 2.5         # wait span in T1s of e (T1 of f expected near T1 / 2)
FINAL_DELAY_T1 = 6.0    # final delay at least this many fresh T1s
T1_SPAN_MULT = 3.7      # fresh T1 sweep span in config T1s (as in time tracking)
T1_MIN_R2 = 0.8
T1_RANGE = (50.0, 3000.0)
NOTEBOOK_IDLE_S = 120   # a file in data/ or images/ newer than this = the notebook is measuring
WAIT_POLL_S = 60
WAIT_MAX_H = 6.0        # --after-pid gives up after this long
STOP_FILE = os.path.join(tempfile.gettempdir(), "STOP_T1F_S130_Quad2")

# e-f calibration
EF_FULL = [0]
ALPHA_GUESS = {0: -234.0}   # MHz; last cooldown -237, config f_ef gives -230
EF_COARSE_SPAN, EF_WIDE_SPAN, EF_FINE_SPAN = 20.0, 40.0, 2.0
EF_SIGMA = 0.040        # us, as pi_ge
EF_GAIN_TOL = 0.3       # a Rabi gain more than this fraction from the config is not written


def pid_alive(pid):
    """True while the Windows process pid runs (os.kill(pid, 0) would terminate it on Windows)."""
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == 259          # STILL_ACTIVE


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


def wait_for_board(pid):
    """
    Block until pid has exited (no time limit) and then until the notebook has been idle
    NOTEBOOK_IDLE_S (at most WAIT_MAX_H); False on timeout or the stop file.
    """
    if pid is not None and pid_alive(pid):
        print(f"Waiting for process {pid} to exit ({time.strftime('%H:%M:%S')})", flush=True)
        while pid_alive(pid):
            if os.path.exists(STOP_FILE):
                return False
            time.sleep(WAIT_POLL_S)
        print(f"Process {pid} exited at {time.strftime('%H:%M:%S')}", flush=True)
        time.sleep(NOTEBOOK_IDLE_S)
    t0 = time.time()
    while newest_file_age(EXPT_PATH) < NOTEBOOK_IDLE_S:
        if time.time() - t0 > WAIT_MAX_H * 3600 or os.path.exists(STOP_FILE):
            return False
        print(f"Notebook busy (file {newest_file_age(EXPT_PATH):.0f} s old); waiting", flush=True)
        time.sleep(WAIT_POLL_S)
    return True


def write_manifest(path, manifest):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(manifest, f, indent=1, default=float)
    except OSError as e:
        print(f"Warning: could not write the manifest ({e})")


def cfgv(cfg_path, *keys, qi):
    c = config.load(cfg_path)
    for k in keys:
        c = c[k]
    return c[qi]


# ---------------------------------------------------------------- steps
def fresh_t1(cfg_dict, qi, T1_cfg):
    t1 = meas.T1Experiment(cfg_dict, qi=qi, display=True, progress=False, style="fast",
                           params={"span": T1_SPAN_MULT * T1_cfg, "active_reset": False})
    plt.close("all")
    d = t1.data
    T1, err, r2 = float(d["new_t1_i"]), float(np.sqrt(d["fit_err_avgi"][2][2])), float(np.ravel(d["r2"])[0])
    ok = r2 >= T1_MIN_R2 and T1_RANGE[0] < T1 < T1_RANGE[1] and err < 0.3 * T1
    print(f"Q{qi}: fresh T1 {T1:.0f} +- {err:.0f} us (r2 {r2:.2f}) -> {'used' if ok else 'config value used'}",
          flush=True)
    return {"T1": T1, "T1_err": err, "r2": r2, "ok": ok, "file": t1.fname}


def ef_spec(cfg_dict, cfg_path, qi, center, span, expts, length, gain, reps):
    fd = 3 * float(cfgv(cfg_path, "device", "qubit", "T1", qi=qi))
    q = meas.QubitSpec(cfg_dict, qi=qi, go=False, style="medium", params={
        "checkEF": True, "start": center - span / 2, "span": span, "expts": expts, "length": length, "gain": gain,
        "reps": reps, "final_delay": fd, "active_reset": False})
    q.run(progress=False, analyze=True, display=True, save=True, min_r2=0.2, max_err=1)
    plt.close("all")
    f, w = float(q.data["best_fit"][2]), abs(float(q.data["best_fit"][3]))
    ok = bool(q.status) and abs(f - center) < 0.45 * span and w < span / 3
    print(f"   e-f spectroscopy {span:g} MHz around {center:.2f}: centre {f:.3f}, width {w:.3f}, "
          f"R2 {float(np.ravel(q.data['r2'])[0]):.2f} -> {'ok' if ok else 'rejected'}", flush=True)
    return {"ok": ok, "f": f, "width": w, "file": q.fname}


def ef_rabi(cfg_dict, qi, sigma):
    r = meas.RabiExperiment(cfg_dict, qi=qi, progress=False, params={
        "checkEF": True, "max_gain": 1.0, "expts": 60, "sigma": sigma, "active_reset": False})
    plt.close("all")
    g = float(r.data["pi_length"])
    ok = bool(r.status) and 0.01 < g < 1.0
    return {"ok": ok, "pi_gain": g, "r2": float(np.ravel(r.data["r2"])[0]), "file": r.fname}


def ef_calibrate(cfg_dict, cfg_path, qi):
    rec = {}
    g_cfg = float(cfgv(cfg_path, "device", "qubit", "pulses", "pi_ef", "gain", qi=qi))
    if qi in EF_FULL:
        guess = float(cfgv(cfg_path, "device", "qubit", "f_ge", qi=qi)) + ALPHA_GUESS[qi]
        s = ef_spec(cfg_dict, cfg_path, qi, guess, EF_COARSE_SPAN, 201, 5.0, 0.02, 200)
        rec["coarse"] = s
        if not s["ok"]:
            s = ef_spec(cfg_dict, cfg_path, qi, guess, EF_WIDE_SPAN, 301, 5.0, 0.04, 200)
            rec["wide"] = s
        if not s["ok"]:
            rec["ok"] = False
            print(f"Q{qi}: no e-f line found; f_ef and pi_ef left as they are", flush=True)
            return rec
        fine = ef_spec(cfg_dict, cfg_path, qi, s["f"], EF_FINE_SPAN, 81, 10.0, 0.005, 300)
        rec["fine"] = fine
        f_ef = fine["f"] if fine["ok"] else s["f"]
        config.update_qubit(cfg_path, "f_ef", f_ef, qi)
        rec["f_ef"] = f_ef
        r = ef_rabi(cfg_dict, qi, EF_SIGMA)
        rec["rabi"] = r
        if r["ok"]:
            config.update_qubit(cfg_path, ("pulses", "pi_ef", "gain"), r["pi_gain"], qi)
            config.update_qubit(cfg_path, ("pulses", "pi_ef", "sigma"), EF_SIGMA, qi)
        rec["ok"] = r["ok"]
        print(f"Q{qi}: f_ef {f_ef:.4f} MHz (alpha {f_ef - float(cfgv(cfg_path, 'device', 'qubit', 'f_ge', qi=qi)):.2f}); "
              f"e-f pi gain {r['pi_gain']:.4f} at sigma {1e3 * EF_SIGMA:.0f} ns (R2 {r['r2']:.2f}) -> "
              f"{'written' if r['ok'] else 'rejected, config kept'}", flush=True)
    else:
        sigma = float(cfgv(cfg_path, "device", "qubit", "pulses", "pi_ef", "sigma", qi=qi))
        r = ef_rabi(cfg_dict, qi, sigma)
        rec["rabi"] = r
        rec["ok"] = r["ok"] and abs(r["pi_gain"] / g_cfg - 1) < EF_GAIN_TOL
        if rec["ok"]:
            config.update_qubit(cfg_path, ("pulses", "pi_ef", "gain"), r["pi_gain"], qi)
        print(f"Q{qi}: e-f pi gain {r['pi_gain']:.4f} (config {g_cfg:.4f}, R2 {r['r2']:.2f}) -> "
              f"{'written' if rec['ok'] else 'config kept'}", flush=True)
    return rec


def t1f_params(T1, final_delay):
    return {"shots": SHOTS, "rounds": ROUNDS, "expts": EXPTS, "rotations": ROTATIONS,
            "span": SPAN_MULT * T1, "final_delay": final_delay}


def result_of(x):
    d = x.data
    keys = ["t1_e", "t1_e_err", "t1_f", "t1_f_err", "branch_fe", "branch_fe_err", "gamma_fe", "gamma_fg",
            "gamma_eg", "cond", "ef_contrast", "other_max", "g_excited", "sigma"]
    out = {k: float(d[k]) for k in keys if k in d}
    sep = d["separation"]
    out["separation"] = {"ge": float(sep[0, 1]), "gf": float(sep[0, 2]), "ef": float(sep[1, 2])}
    out["file"] = x.fname
    return out


def summary_figure(manifest, path):
    qs = [int(q) for q, m in manifest["qubits"].items() if "t1_e" in m.get("result", {})]
    if not qs:
        return
    res = {q: manifest["qubits"][str(q)]["result"] for q in qs}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(qs))
    for k, (name, col, dx) in enumerate((("e", "#b51d14", -0.1), ("f", "#2ca02c", 0.1))):
        y = [res[q].get(f"t1_{name}", np.nan) for q in qs]
        e = [res[q].get(f"t1_{name}_err", np.nan) for q in qs]
        axs[0].errorbar(x + dx, y, yerr=e, fmt="o", color=col, label=name)
    axs[0].set_ylabel("T1 (µs)")
    axs[0].legend(title="State", fontsize=8, title_fontsize=8)
    ratio = [res[q]["gamma_fe"] / res[q]["gamma_eg"] if "gamma_fe" in res[q] else np.nan for q in qs]
    axs[1].plot(x, ratio, "o", color="k")
    axs[1].axhline(2, color="0.5", ls="--", lw=0.8)
    axs[1].set_ylabel("Decay rate f to e over e to g")
    for ax in axs:
        ax.set_xticks(x, [f"Q{q}" for q in qs])
        ax.set_xlabel("Qubit")
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qubits", nargs="*", type=int, default=QUBIT_LIST)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-ef-cal", action="store_true", help="use f_ef and pi_ef from the config as they are")
    ap.add_argument("--after-pid", type=int, default=None, help="wait for this process to exit first")
    ap.add_argument("--force", action="store_true", help="skip the notebook-activity guard")
    ap.add_argument("--uri", default=BOARD_URI, help="board Pyro URI, used when the nameserver is unreachable")
    args = ap.parse_args()

    cfg_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "samples", "configs", CFG_FILE))
    print(f"Config: {cfg_path}\nData:   {EXPT_PATH}")
    print(f"Qubits {args.qubits}; {SHOTS} x {ROUNDS} shots, {EXPTS} waits over {SPAN_MULT} T1, rotations "
          f"{ROTATIONS}; e-f calibration {'off' if args.no_ef_cal else 'on'}")
    print(f"Stop file (create it to stop between experiments): {STOP_FILE}\n")
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)

    if not args.dry_run and args.after_pid is not None:
        if not wait_for_board(args.after_pid):
            sys.exit("Gave up waiting for the board (timeout or stop file).")

    auto_cfg = config.load(cfg_path)
    im = InstrumentManager(ns_address=auto_cfg["aliases"]["ip"], port=NS_PORT)
    if auto_cfg["aliases"]["soc"] not in im:
        print(f"Board not found through the nameserver; connecting to {args.uri} directly")
        im[auto_cfg["aliases"]["soc"]] = Pyro4.Proxy(args.uri)
    soc = im[auto_cfg["aliases"]["soc"]]
    soccfg = QickConfig(soc.get_cfg())
    cfg_dict = {"soc": soccfg, "expt_path": EXPT_PATH, "cfg_file": cfg_path, "im": im}

    # ---------------------------------------------------------------- plan
    total = 0.0
    for qi in args.qubits:
        T1 = float(auto_cfg["device"]["qubit"]["T1"][qi])
        fd = float(auto_cfg["device"]["readout"]["final_delay"][qi])
        x = T1fExperiment(cfg_dict, qi=qi, go=False, progress=False, params=t1f_params(T1, max(fd, FINAL_DELAY_T1 * T1)))
        s = x.duration() + 120 + (600 if (qi in EF_FULL and not args.no_ef_cal) else 60)
        total += s
        print(f"Q{qi}: T1 {T1:.0f} us, final delay {x.cfg.expt.final_delay:.0f} us, span {x.cfg.expt.span:.0f} us "
              f"-> ~{s / 60:.0f} min (T1 of f experiment {x.duration() / 60:.0f} min)")
    print(f"Estimated total: {total / 3600:.1f} h\n")

    if args.dry_run:
        print("Offline compile check (programs built from soccfg, nothing run):")
        for qi in args.qubits:
            T1 = float(auto_cfg["device"]["qubit"]["T1"][qi])
            x = T1fExperiment(cfg_dict, qi=qi, go=False, progress=False, params=t1f_params(T1, 1000.0))
            x.param = {"label": "wait", "param": "t", "param_type": "time"}
            for p in PREP:
                for rot in ROTATIONS:
                    try:
                        w = np.asarray(x.get_params(x.make_program(p, rot)), dtype=float)
                        print(f"   Q{qi} prep {p} rotation {rot:4s}: wait {w[0]:.3f} .. {w[-1]:.1f} us ({len(w)} pts)")
                    except Exception as e:
                        print(f"   Q{qi} prep {p} rotation {rot}: FAILED: {type(e).__name__}: {e}")
        return

    # ---------------------------------------------------------------- guard
    age = newest_file_age(EXPT_PATH)
    print(f"Newest file in data/ or images/ is {age:.0f} s old")
    if age < NOTEBOOK_IDLE_S and not args.force:
        sys.exit("A notebook seems to be measuring (file saved < 2 min ago); not starting. Use --force to override.")

    run_id = time.strftime("%Y_%m_%d_%H_%M_%S")
    out_dir = os.path.join(EXPT_PATH, "t1_f")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, f"{run_id}.json")
    manifest = {"run_id": run_id, "config": cfg_path, "shots": SHOTS, "rounds": ROUNDS, "expts": EXPTS,
                "rotations": ROTATIONS, "span_mult": SPAN_MULT, "qubits": {}}
    if not args.no_ef_cal:
        backup = os.path.join(out_dir, f"{run_id}_config_before.yml")
        shutil.copy2(cfg_path, backup)
        manifest["config_backup"] = backup
        print(f"Config backed up to {backup}")
    print(f"Run {run_id}, manifest {manifest_path}\n")

    for qi in args.qubits:
        if os.path.exists(STOP_FILE):
            print("Stop file found; stopping.")
            break
        t_q = time.time()
        auto_cfg = rfboard.activate_qubit_rf(qi, soc, config.load(cfg_path), cfg_file=cfg_path)
        T1_cfg = float(auto_cfg["device"]["qubit"]["T1"][qi])
        fd_cfg = float(auto_cfg["device"]["readout"]["final_delay"][qi])
        mq = manifest["qubits"][str(qi)] = {"T1_cfg": T1_cfg, "final_delay_cfg": fd_cfg, "start": time.time()}
        print(f"=== Q{qi} ({time.strftime('%H:%M:%S')}) ===", flush=True)
        try:
            mq["t1"] = fresh_t1(cfg_dict, qi, T1_cfg)
        except Exception as e:
            print(f"Q{qi}: fresh T1 failed: {type(e).__name__}: {e}")
            mq["t1"] = {"ok": False}
        T1 = mq["t1"]["T1"] if mq["t1"]["ok"] else T1_cfg
        if not args.no_ef_cal:
            try:
                mq["ef_cal"] = ef_calibrate(cfg_dict, cfg_path, qi)
            except Exception as e:
                print(f"Q{qi}: e-f calibration failed: {type(e).__name__}: {e}")
                mq["ef_cal"] = {"ok": False, "error": str(e)}
            write_manifest(manifest_path, manifest)
            if qi in EF_FULL and not mq["ef_cal"].get("ok"):
                print(f"Q{qi}: skipping, its e-f pulse is not calibrated\n")
                continue
        if os.path.exists(STOP_FILE):
            print("Stop file found; stopping.")
            break
        params = t1f_params(T1, max(fd_cfg, FINAL_DELAY_T1 * T1))
        mq["params"] = params
        try:
            x = T1fExperiment(cfg_dict, qi=qi, go=False, progress=False, params=params)
            print(f"Q{qi}: T1 of f, span {params['span']:.0f} us, final delay {params['final_delay']:.0f} us, "
                  f"~{x.duration() / 60:.0f} min", flush=True)
            x.go(analyze=True, display=True, progress=False, save=True)
            plt.close("all")
            mq["result"] = result_of(x)
        except Exception as e:
            plt.close("all")
            print(f"Q{qi}: T1 of f failed: {type(e).__name__}: {e}")
            mq["error"] = str(e)
        mq["minutes"] = (time.time() - t_q) / 60
        write_manifest(manifest_path, manifest)
        summary_figure(manifest, os.path.join(out_dir, f"{run_id}_summary.png"))
        print(f"Q{qi}: took {mq['minutes']:.0f} min\n", flush=True)

    print("Summary:")
    for qi, mq in manifest["qubits"].items():
        r = mq.get("result", {})
        if "t1_f" in r:
            line = (f"Q{qi}: T1 e {r['t1_e']:.0f} +- {r['t1_e_err']:.0f}, f {r['t1_f']:.0f} +- {r['t1_f_err']:.0f} us")
            if "branch_fe" in r:
                line += (f"; f -> e {r['branch_fe']:.2f} +- {r['branch_fe_err']:.2f}; "
                         f"Gamma_fe / Gamma_eg {r['gamma_fe'] / r['gamma_eg']:.2f}")
            print(line)
        else:
            print(f"Q{qi}: no result")
    print(f"Done {time.strftime('%H:%M:%S')}; {manifest_path}")


if __name__ == "__main__":
    main()
