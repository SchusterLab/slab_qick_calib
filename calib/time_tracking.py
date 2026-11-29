import time
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from ..helpers import config, rfboard
import slab_qick_calib.experiments as meas
from . import qubit_tuning

# Configure matplotlib
plt.rcParams["legend.handlelength"] = 0.5

# Default parameters
MAX_T1 = 1100  # Maximum T1 time in microseconds
MAX_T2 = 500  # Maximum T2 time in microseconds
# Fallbacks for when a config seed is unusable (NaN or non-positive).
SEED_T1 = 50.0  # microseconds
SEED_T2 = 20.0  # microseconds
DEFAULT_MIN_T1 = 1.0  # Default minimum T1 time in microseconds
DEFAULT_MIN_T2 = 1.0  # Default minimum T2 time in microseconds
MAX_ERR = 1  # Maximum acceptable error in fits
MIN_R2 = 0.35  # Minimum acceptable R² value for fits
MAX_REL_ERR = 0.5  # A fit steers the next round's span only if its error is below this fraction of the value
SPAN_MIN_R2 = 0.5  # ... and its R² is above this
MAX_SPAN_STEP = 2.0  # ... and the span moves by at most this factor per round (either way)
STOP_FILE = "STOP"  # Create this file in the run folder to end the run after the current round
TOL = 0.3  # Tolerance for parameter convergence
# Active-reset check run before each guarded qubit's sweeps (time_tracking(active_reset=...))
AR_CHECK = {
    "shots": 5000,  # per state, for the passive reference and for every check
    "tol": 0.10,  # active-reset fidelity may sit at most this far below the passive reference ...
    "floor": 0.6,  # ... and never below this
    "frac": (0.2, 0.8),  # allowed reset-threshold position along the g -> e blob span
    # False: the qubit always runs with active reset and the check is only recorded
    # (ar_ok); True: a round whose check fails runs passive
    "gate": False,
    # check on round 0 and every this many rounds after; None never checks
    "every": 20,
}
# Columns an active-reset run adds to every row (NaN where no check ran)
AR_COLUMNS = ("ar", "ar_ok", "ar_fid", "ar_peg", "ar_pge", "ar_thr_frac")


def get_min_t1(cfg, qi):
    """Get per-qubit minimum T1 from config, falling back to DEFAULT_MIN_T1."""
    try:
        return cfg.device.qubit.min_T1[qi]
    except (AttributeError, KeyError, IndexError):
        return DEFAULT_MIN_T1


def get_min_t2(cfg, qi):
    """Get per-qubit minimum T2 from config, falling back to DEFAULT_MIN_T2."""
    try:
        return cfg.device.qubit.min_T2[qi]
    except (AttributeError, KeyError, IndexError):
        return DEFAULT_MIN_T2


def measure_params(
    qi,
    cfg_dict,
    update=True,
    readout=True,
    fast=False,
    check_fid=True,
    display=False,
    max_t1=MAX_T1,
    max_t2=MAX_T2,
):
    """
    Measure and return key parameters for a qubit.

    This function performs a series of measurements to characterize a qubit's properties,
    including coherence times, frequencies, and readout fidelity.

    Parameters
    ----------
    qi : int
        Qubit index
    cfg_dict : dict
        Configuration dictionary containing experiment settings
    update : bool, optional
        Whether to update the configuration file with new parameters
    readout : bool, optional
        Whether to update readout frequency
    display : bool, optional
        Whether to display plots during measurements
    max_t1 : float, optional
        Maximum T1 time in microseconds. Fits above this are rejected by the
        config update rather than written to the config file.
    max_t2 : float, optional
        Maximum T2 time in microseconds, applied the same way to T2r and T2e.

    Returns
    -------
    dict
        Dictionary containing measured qubit parameters
    """
    cfg_path = cfg_dict["cfg_file"]
    auto_cfg = config.load(cfg_path)
    min_t1 = get_min_t1(auto_cfg, qi)
    min_t2 = get_min_t2(auto_cfg, qi)
    err_dict = {}

    if not fast:
        # Step 1: Resonator spectroscopy
        rspec = meas.ResSpec(
            cfg_dict, qi=qi, params={"span": "kappa"}, display=display, progress=False
        )
        if update:
            rspec.update(freq=readout, fast=True, verbose=False)

        if not rspec.status:
            # Handle failed resonator spectroscopy
            rspec.data["kappa"] = np.nan
            rspec.data["fit"] = [np.nan, np.nan, np.nan]
            rspec.display(debug=True)
            print("Resonator spectroscopy failed")
    if not fast or check_fid:
        # Step 2: Single shot measurement
        shot = meas.HistogramExperiment(
            cfg_dict, qi=qi, params={"shots": 10000}, display=display, progress=False
        )
        if update:
            shot.update(fast=True, verbose=False)
    if not fast:
        # Step 3: Amplitude Rabi
        amp_rabi = meas.RabiExperiment(
            cfg_dict,
            qi=qi,
            params={"start": 0.003},
            display=display,
            progress=False,
            style="fast",
        )
        if update and amp_rabi.status:
            config.update_qubit(
                cfg_path,
                ("pulses", "pi_ge", "gain"),
                amp_rabi.data["pi_length"],
                qi,
                verbose=False,
            )

        if not amp_rabi.status:
            amp_rabi.data["pi_length"] = np.nan
            print("Amp Rabi failed")

        err_dict["rabi_err"] = np.sqrt(amp_rabi.data["fit_err_avgi"][1][1])

    # Step 4: T2 Ramsey
    t2r = meas.T2Experiment(
        cfg_dict, qi=qi, display=display, progress=False, style="fast"
    )
    if t2r.status and update:
        # Update qubit frequency and T2r time
        config.update_qubit(cfg_path, "f_ge", t2r.data["new_freq"], qi, verbose=False)
        config.update_qubit(
            cfg_path,
            "T2r",
            t2r.data["best_fit"][3],
            qi,
            rng_vals=[min_t2, max_t2],
            sig=2,
            verbose=False,
        )

    if not t2r.status:
        recenter(qi, cfg_dict, t2r, update=update, display=display, max_t2=max_t2)

    err_dict["t2r_err"] = np.sqrt(t2r.data["fit_err_avgi"][3][3])
    err_dict["fge_err"] = np.sqrt(t2r.data["fit_err_avgi"][1][1])

    # Step 5: T1 measurement
    # t1 = meas.T1Experiment(cfg_dict, qi=qi, display=display, progress=False, style='fast')
    t1 = meas.T1Experiment(
        cfg_dict, qi=qi, display=display, progress=False, params={"span": 300}
    )
    if update:
        t1.update(rng_vals=[min_t1, max_t1], verbose=False)

    if not t1.status:
        t1.data["new_t1_i"] = np.nan
        t1.display(debug=True)
        print("T1 failed")

    err_dict["t1_err"] = np.sqrt(t1.data["fit_err_avgi"][2][2])

    if not fast:
        # Step 6: T2 Echo measurement
        t2e = meas.T2Experiment(
            cfg_dict,
            qi=qi,
            display=display,
            progress=False,
            params={"experiment_type": "echo"},
            style="fast",
        )
        if update and t2e.status:
            config.update_qubit(
                cfg_path,
                "T2e",
                t2e.data["best_fit"][3],
                qi,
                rng_vals=[min_t2, max_t2],
                sig=2,
                verbose=False,
            )

        if not t2e.status:
            # Try to recover from failed T2E measurement
            print("Refitting")
            t2e.analyze(refit=True, verbose=True)
            if not t2e.status:
                t2e.data["best_fit"] = [np.nan, np.nan, np.nan, np.nan]
                t2e.display(debug=True)
                print("T2 Echo failed")

        err_dict["t2e_err"] = np.sqrt(t2e.data["fit_err_avgi"][3][3])

    if not fast:
        # Compile all measured parameters into a dictionary
        qubit_dict = {
            "t1": t1.data["new_t1_i"],
            "t2r": t2r.data["best_fit"][3],
            "t2e": t2e.data["best_fit"][3],
            "f_ge": t2r.data["new_freq"],
            "fidelity": shot.data["fids"][0],
            "phase": shot.data["angle"],
            "kappa": rspec.data["kappa"],
            "frequency": rspec.data["freq_min"],
            "pi_length": amp_rabi.data["pi_length"],
        }

        # Add error values
        qubit_dict.update(err_dict)

        # Add R² values for fit quality assessment
        r2_dict = {
            "t1_r2": t1.data["r2"],
            "t2r_r2": t2r.data["r2"],
            "t2e_r2": t2e.data["r2"],
            "rspec_r2": rspec.data["r2"],
            "amp_rabi_r2": amp_rabi.data["r2"],
        }
        qubit_dict.update(r2_dict)
    else:
        # Compile all measured parameters into a dictionary
        qubit_dict = {
            "t1": t1.data["new_t1_i"],
            "t2r": t2r.data["best_fit"][3],
            "f_ge": t2r.data["new_freq"],
        }
        if check_fid:
            qubit_dict["fidelity"] = shot.data["fids"][0]
            qubit_dict["phase"] = shot.data["angle"]

        # Add error values
        qubit_dict.update(err_dict)

        # Add R² values for fit quality assessment
        r2_dict = {
            "t1_r2": t1.data["r2"],
            "t2r_r2": t2r.data["r2"],
        }
        qubit_dict.update(r2_dict)

    # Round all values to 7 significant figures
    for key in qubit_dict:
        if isinstance(qubit_dict[key], (int, float)) and not np.isnan(qubit_dict[key]):
            qubit_dict[key] = round(qubit_dict[key], 7)

    return qubit_dict


def measure_cohere(qi, cfg_dict, update=True, display=False, max_t1=MAX_T1, max_t2=MAX_T2):
    """
    Measure and return key parameters for a qubit.

    This function performs a series of measurements to characterize a qubit's properties,
    including coherence times, frequencies, and readout fidelity.

    Parameters
    ----------
    qi : int
        Qubit index
    cfg_dict : dict
        Configuration dictionary containing experiment settings
    update : bool, optional
        Whether to update the configuration file with new parameters
    display : bool, optional
        Whether to display plots during measurements
    max_t1 : float, optional
        Maximum T1 time in microseconds. Fits above this are rejected by the
        config update rather than written to the config file.
    max_t2 : float, optional
        Maximum T2 time in microseconds, applied the same way to T2r.

    Returns
    -------
    dict
        Dictionary containing measured qubit parameters
    """
    cfg_path = cfg_dict["cfg_file"]
    auto_cfg = config.load(cfg_path)
    min_t1 = get_min_t1(auto_cfg, qi)
    min_t2 = get_min_t2(auto_cfg, qi)

    # Step 1: T2 Ramsey
    t2r = meas.T2Experiment(
        cfg_dict, qi=qi, display=display, progress=False, style="fast"
    )
    if t2r.status and update:
        # Update qubit frequency and T2r time
        config.update_qubit(cfg_path, "f_ge", t2r.data["new_freq"], qi, verbose=False)
        config.update_qubit(
            cfg_path,
            "T2r",
            t2r.data["best_fit"][3],
            qi,
            rng_vals=[min_t2, max_t2],
            sig=2,
            verbose=False,
        )

    if not t2r.status:
        recenter(qi, cfg_dict, t2r, update=update, display=display, max_t2=max_t2)

    # Step 2: T1 measurement
    t1 = meas.T1Experiment(
        cfg_dict, qi=qi, display=display, progress=False, style="fast"
    )
    # t1 = meas.T1Experiment(cfg_dict, qi=qi, display=display, progress=False, params={'span':300})
    if update:
        t1.update(rng_vals=[min_t1, max_t1], verbose=False)

    if not t1.status:
        t1.data["new_t1_i"] = np.nan
        t1.display(debug=True)
        print("T1 failed")

    if t1 is None or t2r is None:        
        qubit_dict = {}
    else:
        qubit_dict = set_up_dict(t1, t2r)

    return qubit_dict


def set_up_dict(t1, t2, t2e=None):
    err_dict = {
        "t2_err": np.sqrt(t2.data["fit_err_avgi"][3][3]),
        "fge_err": np.sqrt(t2.data["fit_err_avgi"][1][1]),
        "t1_err": np.sqrt(t1.data["fit_err_avgi"][2][2]),
    }
    # Compile all measured parameters into a dictionary
    qubit_dict = {
        "t1": t1.data["new_t1_i"],
        "t1_off": t1.data["best_fit"][0],
        "t1_amp": t1.data["best_fit"][1],
        "t2_off": t2.data["best_fit"][4],
        "t2_amp": t2.data["best_fit"][0],
        "t2": t2.data["best_fit"][3],
        "f_ge": t2.data["new_freq"],
    }
    # Add R² values for fit quality assessment
    r2_dict = {
        "t1_r2": t1.data["r2"],
        "t2_r2": t2.data["r2"],
    }
    # Echo is optional; its columns follow the same pattern as "t2"
    if t2e is not None:
        qubit_dict.update({
            "t2e": t2e.data["best_fit"][3],
            "t2e_off": t2e.data["best_fit"][4],
            "t2e_amp": t2e.data["best_fit"][0],
        })
        err_dict["t2e_err"] = np.sqrt(t2e.data["fit_err_avgi"][3][3])
        r2_dict["t2e_r2"] = t2e.data["r2"]

    # Add error values
    qubit_dict.update(err_dict)
    qubit_dict.update(r2_dict)

    # Round all values to 7 significant figures
    for key in qubit_dict:
        if isinstance(qubit_dict[key], (int, float)) and not np.isnan(qubit_dict[key]):
            qubit_dict[key] = round(qubit_dict[key], 7)

    return qubit_dict


def measure_setup(qi, cfg_dict):
    cfg_dict["cfg_file"] = None
    t1, t2r = measure_fast(qi, cfg_dict, i, t1, t2r)


def _blob_centres(xg, xe):
    """g and e blob centres along I: two-cluster means over all shots, seeded at
    the medians (medians alone are pulled toward e by a hot g population)."""
    x = np.concatenate([np.asarray(xg), np.asarray(xe)])
    g_c, e_c = float(np.median(xg)), float(np.median(xe))
    for _ in range(30):
        near_g = np.abs(x - g_c) < np.abs(x - e_c)
        if near_g.all() or not near_g.any():
            break
        g_c, e_c = float(x[near_g].mean()), float(x[~near_g].mean())
    return g_c, e_c


def _histogram(qi, cfg_dict, shots, active, display, prefix):
    params = {"shots": shots}
    if active:
        # HistogramExperiment defaults to reset=7; use the count the sweeps use
        ro = config.load(cfg_dict["cfg_file"])["device"]["readout"]
        params.update(active_reset=True, reset=int(ro["reset"][qi]))
    shot = meas.HistogramExperiment(
        cfg_dict, qi=qi, prefix=prefix, params=params, display=display, progress=False
    )
    if display:
        plt.close("all")
    return shot


def passive_reference(qi, cfg_dict, shots=AR_CHECK["shots"], display=False):
    """Passive single-shot fidelity that check_active_reset compares against."""
    shot = _histogram(qi, cfg_dict, shots, False, display, f"ar_ref_qubit{qi}")
    return float(shot.data["fids"][0])


def check_active_reset(qi, cfg_dict, ref_fid, settings=None, display=False, prefix=None):
    """Steady-state active-reset histogram: does the reset work right now?

    Every shot starts right after the previous shot's reset, with the reset
    count, threshold (+ reset_thr_offset) and reset_delay from the config, the
    same sequence the T1/Ramsey/echo sweeps run. The check passes when

    - the fidelity is at least ``max(floor, ref_fid - tol)``. A threshold that
      pumps g into e, or a readout episode that the short reset loop keeps
      alive, pulls it down;
    - the e blob sits at higher I than the g blob (the reset plays its pi pulse
      when I >= threshold) and the reset threshold lies within ``frac`` of the
      g -> e span.

    ``settings`` overrides entries of ``AR_CHECK``. Returns ``(passed, columns)``,
    where columns holds ar_fid, ar_peg (P(e|g)), ar_pge (P(g|e)) and ar_thr_frac.
    A low steady-state fidelity does not by itself mean the reset spoils the
    sweeps, so time_tracking only acts on ``passed`` when ``gate`` is True.
    """
    s = {**AR_CHECK, **(settings or {})}
    shot = _histogram(qi, cfg_dict, s["shots"], True, display, prefix or f"ar_check_qubit{qi}")
    d = shot.data
    # The active-reset readout is rotated by the config phase in hardware, so
    # Ig/Ie are in the frame the reset threshold is applied in.
    g_c, e_c = _blob_centres(d["Ig"], d["Ie"])
    thr = float(shot.cfg.expt.threshold_v)
    frac = (thr - g_c) / (e_c - g_c) if e_c != g_c else np.nan
    fid = float(d["fids"][0])
    need = max(s["floor"], ref_fid - s["tol"]) if np.isfinite(ref_fid) else s["floor"]
    lo, hi = s["frac"]
    passed = bool(fid >= need and e_c > g_c and lo <= frac <= hi)
    columns = {"ar_fid": fid, "ar_peg": float(d["err_g"]), "ar_pge": float(d["err_e"]),
               "ar_thr_frac": frac}
    return passed, columns


def measure_fast(qi, cfg_dict, i, tdir, t1_val, t2_val, display=False, t2_type='T2r',
                 ramsey_params=None, sweeps=None, t2e_val=None, expt_params=None):
    """Run one T1 and one T2 sweep (optionally an echo too) on a qubit and
    return the fitted values.

    ``display=True`` makes each experiment write its own plot (and the config
    that produced it) to ``<expt_path>/images/``. Every figure is closed once
    it is on disk -- over a long tracking run the open figures would otherwise
    accumulate to thousands and exhaust memory.

    ``ramsey_params`` replaces the T2 sweep's defaults (style='fast', span
    3.2*t2_val, ramsey_freq 1.5/t2_val). It is a dict of T2Experiment
    constructor kwargs; a ``params`` entry is merged over the defaults, and the
    special key ``span_mult`` scales ``t2_val`` for the span. For example, the
    measurement notebook's Ramsey cell is
    ``{'style': '', 'max_err': 10, 'span_mult': 3, 'params': {'ramsey_freq': 0.01}}``:
    100 points over 3*T2 at a fixed 10 kHz detuning.

    ``sweeps`` sets the point count per sweep, e.g. ``{'t1': 100, 'ramsey': 100,
    'echo': 100}``. A key that is absent keeps that sweep's style default (fast
    mode: 30 T1 points, 50 Ramsey points), and an ``echo`` entry turns the echo
    sweep on -- without it no echo runs, as before. The echo spans
    ``3.2*t2e_val`` with ``ramsey_freq = 1.5/t2e_val``, the same rule as the
    Ramsey; ``t2e_val`` is required when echo is on.

    ``expt_params`` is merged last into the params of every sweep, e.g.
    ``{'active_reset': False}`` to run this qubit passive whatever the config says.
    """
    sweeps = sweeps or {}
    expt_params = expt_params or {}
    fname = str(Path(tdir) / f"t1_qubit{qi}_{i:05d}")

    t1_params = {"span": 3.7 * t1_val}
    if "t1" in sweeps:
        t1_params["expts"] = sweeps["t1"]
    t1_params.update(expt_params)
    t1 = meas.T1Experiment(
        cfg_dict,
        qi=qi,
        fname=fname,
        display=display,
        progress=False,
        style="fast",
        params=t1_params,
    )
    if display:
        plt.close("all")

    fname = str(Path(tdir) / f"{t2_type}_qubit{qi}_{i:05d}")
    overrides = dict(ramsey_params or {})
    span_mult = overrides.pop("span_mult", 3.2)
    params = {
        "span": span_mult * t2_val,
        "experiment_type": "ramsey" if t2_type == "T2r" else "echo",
        "ramsey_freq": 1.5 / t2_val,
    }
    params.update(overrides.pop("params", {}))
    if "ramsey" in sweeps:
        params["expts"] = sweeps["ramsey"]
    params.update(expt_params)
    kwargs = {"style": "fast", **overrides}

    t2 = meas.T2Experiment(
        cfg_dict,
        qi=qi,
        fname=fname,
        display=display,
        progress=False,
        params=params,
        **kwargs,
    )
    if display:
        plt.close("all")

    t2e = None
    if "echo" in sweeps:
        if t2e_val is None:
            raise ValueError("sweeps['echo'] is set but t2e_val was not given")
        fname = str(Path(tdir) / f"T2e_qubit{qi}_{i:05d}")
        t2e = meas.T2Experiment(
            cfg_dict,
            qi=qi,
            fname=fname,
            display=display,
            progress=False,
            style="fast",
            params={"span": 3.2 * t2e_val, "experiment_type": "echo",
                    "ramsey_freq": 1.5 / t2e_val, "expts": sweeps["echo"], **expt_params},
        )
        if display:
            plt.close("all")

    qubit_dict = set_up_dict(t1, t2, t2e)
    return qubit_dict


def measure_fast2(qi, cfg_dict, i, t2e=None, t1=None, t1_val=30, t2_val=30):
    if t1 is None:
        t1 = meas.T1Experiment(
            cfg_dict, qi=qi, display=False, progress=False, style="fast"
        )
    else:
        t1.fname = str(Path(t1.fname).parent / f"t1_qubit{qi}_{i:%5d}")
        t1.span = 3.7 * t1_val

    if t2e is None:
        t2e = meas.T2Experiment(
            cfg_dict, qi=qi, display=False, progress=False, style="fast", params={'experiment_type':'echo'}
        )
        t2e.fname = str(Path(t2e.fname).parent / f"t2_qubit{qi}_{i:%5d}")
    t2e.span = 3 * t2_val

    return t1, t2e


def time_tracking(qubit_list, cfg_dict, total_time=12, display=False, fast=True, bf_client=None, soc=None, t1_max=MAX_T1, t2_max=MAX_T2, csv_subdir=None, max_rounds=None, ramsey_params=None, sweeps=None, active_reset=None, ar_check=None):
    """
    Track qubit parameters over time.

    This function repeatedly measures qubit parameters over a specified time period
    and saves the results for tracking parameter drift.

    Parameters
    ----------
    qubit_list : list
        List of qubit indices to track
    cfg_dict : dict
        Configuration dictionary containing experiment settings
    total_time : float, optional
        Total tracking time in hours
    display : bool, optional
        Whether to display plots during measurements
    soc : object, optional
        QICK SoC object. If provided, calls rfboard.activate_qubit_rf()
        before each qubit's measurements to switch RF filters/attenuators.
    t1_max : float, optional
        Maximum allowed T1 value (µs), defaulting to the module constant
        ``MAX_T1``. Measured values exceeding this are clamped, which also caps
        the sweep span the next round is seeded with. In the ``fast=False``
        path it is additionally the ceiling above which a T1 fit is rejected
        instead of written to the config file. Pass ``None`` for no limit.
    t2_max : float, optional
        Maximum allowed T2 value (µs), defaulting to ``MAX_T2``. Applied to T2r
        and T2e exactly as ``t1_max`` is applied to T1. Pass ``None`` for no
        limit.
    csv_subdir : str, optional
        Subdirectory within Tracking/csv/ to save CSVs into (e.g. for grouping
        a temperature sweep). If None, saves directly in Tracking/csv/.
    max_rounds : int, optional
        Stop after this many rounds even if ``total_time`` has not elapsed.
        Useful for a short shakedown run: ``max_rounds=2`` measures every qubit
        twice and exits. If None, only ``total_time`` ends the run.
    ramsey_params : dict, optional
        Overrides for the fast-mode Ramsey sweep, passed to ``measure_fast``
        (see there). None keeps the fast defaults.
    sweeps : dict, optional
        Points per fast-mode sweep, passed to ``measure_fast`` (see there).
        An ``echo`` entry adds an echo sweep to every round; its span is seeded
        from the config ``T2e`` (clamped to ``t2_max``) and then follows the
        last good echo fit, like T1 and Ramsey. Adds ``t2e``, ``t2e_off``,
        ``t2e_amp``, ``t2e_err`` and ``t2e_r2`` columns.
    active_reset : "config" or list of int, optional
        Qubits to measure with active reset. A passive single-shot reference is
        measured for each at the start; then on round 0 and every
        ``ar_check['every']`` rounds after, before that qubit's sweeps,
        ``check_active_reset`` runs a steady-state active-reset histogram and
        compares it with the reference. By default the result is only recorded
        and the qubit always uses active reset; with ``ar_check={'gate': True}``
        a failing check runs the qubit passive until its next check passes.
        Rounds without a check leave the check columns NaN. "config" takes the qubits whose
        device.readout.active_reset is True at the start. All other qubits run
        passive whatever the config says. Nothing is written to the config. Adds
        the ``AR_COLUMNS`` columns to every row (``ar`` is 1 when that round used
        active reset, ``ar_ok`` 1 when its check passed). Fast mode only. None
        (the default) skips all of this, and every experiment follows
        device.readout.active_reset in the config file.
    ar_check : dict, optional
        Overrides for ``AR_CHECK`` (shots, tol, floor, frac, gate, every).

    Returns
    -------
    tuple
        (tracking_data, tracking_path) where tracking_data is a list of dictionaries
        containing the measured parameters for each qubit, and tracking_path is the
        path where the data is saved
    """
    # Create directory for tracking data
    base_path = Path(cfg_dict["expt_path"]) / "Tracking"
    tracking_id = f'{datetime.now().strftime("%Y_%m_%d_%H_%M")}_{total_time:.1f}hrs'
    tracking_path = base_path / tracking_id
    tracking_path.mkdir(parents=True, exist_ok=True)
    (base_path / "images").mkdir(exist_ok=True)
    (tracking_path / "data").mkdir()
    # Shallow copy: only expt_path changes, and deep-copying cfg_dict["im"] contacts every
    # Pyro instrument on the nameserver (one that is down hangs, then raises)
    cfg_dict = dict(cfg_dict)
    cfg_dict["expt_path"] = str(tracking_path)

    # Initialize timing variables
    start_time = time.time()
    elapsed = 0
    i = 0
    tracking_data = None

    # Seed each qubit's sweep spans from the config. After a successful round a
    # qubit's spans follow its own last good fit; the seed is the fallback when
    # a fit fails or comes back NaN, so one bad round cannot take the run down.
    #
    # Seeds are sanitized because they feed round 0's sweep span directly, well
    # before the measured-value clamp below can apply. A config left holding a
    # runaway fit from an earlier run (T2r of 7.5e5 us has been seen) would
    # otherwise ask for a multi-second sweep and stall the run indefinitely.
    seed_cfg = config.load(cfg_dict["cfg_file"])
    with_echo = bool(sweeps and "echo" in sweeps)
    seed_keys = [("T1", t1_max, SEED_T1), ("T2r", t2_max, SEED_T2)]
    if with_echo:
        seed_keys.append(("T2e", t2_max, SEED_T2))
    span_vals = []
    for qi in qubit_list:
        seeds = []
        for key, ceiling, fallback in seed_keys:
            raw = float(seed_cfg["device"]["qubit"][key][qi])
            if not np.isfinite(raw) or raw <= 0:
                print(f"Q{qi}: config {key} seed is {raw}, using {fallback} us")
                seeds.append(fallback)
            elif ceiling is not None and raw > ceiling:
                print(f"Q{qi}: config {key} seed {raw:.6g} us exceeds max "
                      f"{ceiling} us, clamping")
                seeds.append(ceiling)
            else:
                seeds.append(raw)
        span_vals.append(tuple(seeds))

    # Active reset: the guarded qubits, and the passive fidelity each one's
    # check is compared with, measured once here
    ar_qubits, ar_ref, ar_last = None, {}, {}
    if active_reset is not None:
        if not fast:
            raise ValueError("active_reset is only supported with fast=True")
        if isinstance(active_reset, str):
            if active_reset != "config":
                raise ValueError(f"active_reset must be 'config' or a list of qubits, not {active_reset!r}")
            flags = seed_cfg["device"]["readout"]["active_reset"]
            ar_qubits = [qi for qi in qubit_list if flags[qi]]
        else:
            ar_qubits = [qi for qi in qubit_list if qi in active_reset]
        ar_settings = {**AR_CHECK, **(ar_check or {})}
        print(f"Active reset on {ar_qubits}, passive on the others")
        for qi in ar_qubits:
            if soc is not None:
                auto_cfg = config.load(cfg_dict["cfg_file"])
                rfboard.activate_qubit_rf(qi, soc, auto_cfg, cfg_file=cfg_dict["cfg_file"])
            try:
                ar_ref[qi] = passive_reference(qi, cfg_dict, ar_settings["shots"], display=display)
                print(f"Q{qi}: passive reference fidelity {ar_ref[qi]:.4f}")
            except Exception as e:
                ar_ref[qi] = float(seed_cfg["device"]["readout"]["fidelity"][qi])
                print(f"Q{qi}: passive reference failed ({e}); using the config "
                      f"fidelity {ar_ref[qi]:.4f}")

    # Run measurements until total_time is reached, or max_rounds if it is set
    while elapsed < total_time and (max_rounds is None or i < max_rounds):
        # Read MXC temperature and pulsetube status at start of each iteration
        mxc_temp = np.nan
        pulsetube_on = np.nan
        if bf_client is not None:
            try:
                mxc_temp = bf_client.get_mxc_temperature()
            except Exception as e:
                print(f"Warning: failed to read MXC temperature: {e}")
            try:
                pulsetube_on = float(bf_client.is_pulsetube_on())
            except Exception as e:
                print(f"Warning: failed to read pulsetube status: {e}")

        # Track which qubits succeeded this iteration (for CSV update)
        iter_success = [True] * len(qubit_list)

        for j, qi in enumerate(qubit_list):
            # Measure current time
            tm = time.time()
            elapsed = (tm - start_time) / 3600
            print(f"Starting run {i}, for qubit {qi}. Time elapsed {elapsed:.2f} hrs")

            # Switch RF board to this qubit's settings
            if soc is not None:
                auto_cfg = config.load(cfg_dict["cfg_file"])
                auto_cfg = rfboard.activate_qubit_rf(qi, soc, auto_cfg, cfg_file=cfg_dict["cfg_file"])

            # Decide this round's reset mode. The mode is always passed explicitly,
            # so a config flag flipped mid-run changes nothing.
            expt_params, ar_cols = {}, {}
            if ar_qubits is not None:
                ar_cols = dict.fromkeys(AR_COLUMNS, np.nan)
                use_ar = False
                if qi in ar_qubits:
                    gate, every = ar_settings["gate"], ar_settings["every"]
                    if every and i % every == 0:
                        try:
                            passed, cols = check_active_reset(
                                qi, cfg_dict, ar_ref[qi], ar_settings, display=display,
                                prefix=f"ar_check_qubit{qi}_{i:05d}")
                            ar_cols.update(cols)
                            ar_cols["ar_ok"] = float(passed)
                            use_ar = passed or not gate
                            print(f"Q{qi}: active-reset check F {cols['ar_fid']:.4f} (passive ref "
                                  f"{ar_ref[qi]:.4f}), P(e|g) {cols['ar_peg']:.3f}, threshold at "
                                  f"{cols['ar_thr_frac']:.2f} of g->e, "
                                  f"{'passed' if passed else 'below the criteria'} -> "
                                  f"{'active reset' if use_ar else 'PASSIVE until the next check'}")
                        except Exception as e:
                            use_ar = not gate
                            print(f"Q{qi}: active-reset check failed ({e}) -> "
                                  f"{'active reset' if use_ar else 'passive until the next check'}")
                        ar_last[qi] = use_ar
                    else:
                        # between checks the last decision stands
                        use_ar = ar_last.get(qi, True) if gate else True
                ar_cols["ar"] = float(use_ar)
                expt_params = {"active_reset": use_ar}

            # Measure qubit parameters
            if fast:
                t2 = 'T2r'
                t1_val, t2_val = span_vals[j][:2]
                t2e_val = span_vals[j][2] if with_echo else None

                try:
                    d = measure_fast(qi, cfg_dict, i, tracking_path, t1_val, t2_val, display=display, t2_type=t2,
                                     ramsey_params=ramsey_params, sweeps=sweeps, t2e_val=t2e_val,
                                     expt_params=expt_params)
                    if not d:
                        raise RuntimeError("Measurement returned empty result")
                except Exception as e:
                    print(f"Measurement failed for qubit {qi} on run {i}: {e}")
                    print("Using previous t1/t2 values for next iteration")
                    iter_success[j] = False
                    continue
            else:
                try:
                    d = measure_params(
                        qi, cfg_dict, display=display, fast=False, check_fid=False,
                        max_t1=MAX_T1 if t1_max is None else t1_max,
                        max_t2=MAX_T2 if t2_max is None else t2_max,
                    )
                except Exception as e:
                    print(f"Measurement failed for qubit {qi} on run {i}: {e}")
                    iter_success[j] = False
                    continue

            # Clamp t1/t2 to max values if specified. The fast path reports a
            # single "t2"; the slow path reports "t2r" and "t2e" separately.
            for key, ceiling in (("t1", t1_max), ("t2", t2_max),
                                 ("t2r", t2_max), ("t2e", t2_max)):
                if ceiling is not None and key in d and d[key] > ceiling:
                    d[key] = ceiling

            # Next round's spans track this fit, but only if it is usable. A
            # NaN or non-positive value would make the sweep span invalid, and
            # a low-R2 fit is actively harmful: feeding one back shrinks the
            # next span, which degrades the next fit, which shrinks it again.
            # A rejected fit leaves that span at its last good value instead.
            # T1 and T2 are gated separately so one bad fit does not strand
            # the other. The error gate matters for Ramsey: an undersampled
            # fringe can still pass R2 with a long, loose T2 (Q1 on S130 Quad2:
            # 247 +- 142 us at r2 0.57), and feeding it back stretches the
            # next span until the fringe aliases every round. Even gated, a few
            # passing-but-wrong Ramsey fits in a row ran the span away (S130
            # Quad2 11-05: Q1 to 9.6 ms, Q3 to 580 us, decay inside the first
            # points), so a fit also needs R2 > SPAN_MIN_R2 and moves the span
            # by at most MAX_SPAN_STEP per round.
            if fast:
                keys = [("t1", "T1"), ("t2", "T2")]
                if with_echo:
                    keys.append(("t2e", "T2e"))
                new_spans = []
                for (key, label), span in zip(keys, span_vals[j]):
                    err = d.get(f"{key}_err", 0.0)
                    if (np.isfinite(d[key]) and d[key] > 0 and d[f"{key}_r2"] > max(MIN_R2, SPAN_MIN_R2)
                            and np.isfinite(err) and err < MAX_REL_ERR * d[key]):
                        new = float(np.clip(d[key], span / MAX_SPAN_STEP, span * MAX_SPAN_STEP))
                        if new != d[key]:
                            print(f"Q{qi}: {label} {d[key]:.3g} us moves the span by more than "
                                  f"{MAX_SPAN_STEP:g}x; span {span:.3g} -> {new:.3g} us")
                        span = new
                    else:
                        print(f"Q{qi}: {label} fit rejected for span feedback "
                              f"({key}={d[key]:.3g} +- {err:.2g} us, r2={d[f'{key}_r2']:.2f}); "
                              f"keeping span {span:.3g} us")
                    new_spans.append(span)
                span_vals[j] = tuple(new_spans)

            d.update(ar_cols)
            d["time"] = tm
            d["elapsed"] = elapsed
            if bf_client is not None:
                d["mxc_temp"] = mxc_temp
                d["pulsetube_on"] = pulsetube_on

            # Store data for this iteration. Keyed off the first result that
            # actually arrives, not (i, j) == (0, 0) -- qubit 0 failing on the
            # first round must not leave the storage uninitialized.
            if tracking_data is None:
                tracking_data = [
                    {key: [] for key in d.keys()} for _ in range(len(qubit_list))
                ]

            # Append values for each parameter
            for key, val in d.items():
                tracking_data[j][key].append(val)

        i += 1

        # Save tracking data to CSV files (only for qubits that succeeded)
        for j, qi in enumerate(qubit_list):
            if not iter_success[j]:
                continue
            if tracking_data is None or not tracking_data[j]["t1"]:
                continue

            csv_dir = base_path / "csv"
            if csv_subdir is not None:
                csv_dir = csv_dir / csv_subdir
            csv_path = str(csv_dir / f"{tracking_id}_qubit_{qi}_tracking.csv")

            # Convert tracking data dict to numpy arrays for saving
            data_arrays = {}
            for key in tracking_data[j].keys():
                data_arrays[key] = np.array(tracking_data[j][key])

            # Create header and data rows
            header = ",".join(data_arrays.keys())
            rows = np.vstack(list(data_arrays.values())).T
            # Future change to only add a new row
            # Save to CSV. The file is rewritten in full every round, so a
            # failed write costs nothing: the next round writes it all again.
            # A failed measurement is already survived above; a data drive that
            # drops out (a Google Drive mount did, 8 h into a run) must not end
            # the run at this point either.
            try:
                csv_dir.mkdir(parents=True, exist_ok=True)
                np.savetxt(csv_path, rows, delimiter=",", header=header, comments="", fmt="%.5f")
            except OSError as e:
                print(f"CSV write failed for qubit {qi} after run {i - 1}: {e}; retrying next round")

        # A detached run can't take a KeyboardInterrupt, and killing it mid-acquisition
        # can leave a stale job on the board; this ends it between rounds instead
        if (tracking_path / STOP_FILE).exists():
            print(f"{STOP_FILE} file found in {tracking_path}; ending after run {i - 1}")
            break

    if tracking_data is None:
        print("No successful measurements -- nothing to summarize")
        return [], tracking_path, {}, tracking_id

    tt_stats = calc_stats(tracking_data)

    return tracking_data, tracking_path, tt_stats, tracking_id


def load_tracking(csv_dir, tracking_id=None, qubit_list=None):
    """
    Load tracking data from CSV files saved by time_tracking.

    Parameters
    ----------
    csv_dir : str or Path
        Path to the csv directory containing tracking CSV files
    tracking_id : str, optional
        Identifier for a specific run (e.g. "2026_02_09_14_30_12.0hrs").
        If None, uses the most recent run.
    qubit_list : list, optional
        List of qubit indices to load. If None, inferred from filenames.

    Returns
    -------
    tuple
        (tracking_data, csv_dir, tt_stats) matching the time_tracking return format
    """
    import re

    csv_dir = Path(csv_dir)
    csv_files = sorted(csv_dir.glob("*_qubit_*_tracking.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No tracking CSV files found in {csv_dir}")

    # Group files by tracking_id (everything before '_qubit_')
    runs = {}
    for f in csv_files:
        match = re.match(r"(.+)_qubit_(\d+)_tracking\.csv", f.name)
        if match:
            tid, qi = match.group(1), int(match.group(2))
            runs.setdefault(tid, []).append((qi, f))

    if tracking_id is None:
        tracking_id = sorted(runs.keys())[-1]
    if tracking_id not in runs:
        available = ", ".join(sorted(runs.keys()))
        raise ValueError(
            f"tracking_id '{tracking_id}' not found. Available: {available}"
        )

    files = sorted(runs[tracking_id], key=lambda x: x[0])

    if qubit_list is not None:
        files = [(qi, f) for qi, f in files if qi in qubit_list]
    else:
        qubit_list = [qi for qi, _ in files]

    tracking_data = []
    for qi, fpath in files:
        # atleast_1d: a single-round CSV would otherwise load as a 0-d record
        data = np.atleast_1d(np.genfromtxt(fpath, delimiter=",", names=True))
        qubit_dict = {name: data[name] for name in data.dtype.names}
        tracking_data.append(qubit_dict)

    tt_stats = calc_stats(tracking_data)

    # Ensure images directory exists in Tracking folder
    tracking_base = csv_dir.parent  # csv_dir is Tracking/csv, so parent is Tracking
    (tracking_base / "images").mkdir(exist_ok=True)

    # Report when CSVs were last updated
    most_recent = max(fpath.stat().st_mtime for _, fpath in files)
    last_modified = datetime.fromtimestamp(most_recent)
    elapsed = datetime.now() - last_modified
    hours, remainder = divmod(int(elapsed.total_seconds()), 3600)
    minutes = remainder // 60
    print(
        f"Loaded tracking_id='{tracking_id}', qubits={qubit_list}\n"
        f"  CSV last updated: {last_modified.strftime('%Y-%m-%d %H:%M:%S')} "
        f"({hours}h {minutes}m ago)"
    )
    return tracking_data, str(csv_dir), tt_stats, tracking_id


def calc_stats(tracking_data):

    for qubit in tracking_data:
        if len(qubit['t1']) == 0:
            continue
        t1_arr = np.array(qubit['t1'])
        t2_arr = np.array(qubit['t2'])
        f_ge_arr = np.array(qubit['f_ge'])
        q1_val = np.pi * 2 * t1_arr * f_ge_arr/1e6
        q2_val = np.pi * 2 * t2_arr * f_ge_arr/1e6
        tphi = 1 / (1 / t2_arr - 1 / (2 * t1_arr))
        qubit['tphi'] = tphi
        qubit['q1'] = q1_val
        qubit['q2'] = q2_val

    tt_stats = {}

    for idx, qubit_data in enumerate(tracking_data):
        stats = {}
        for key, values in qubit_data.items():
            arr = np.array(values, dtype=float)
            if arr.size == 0:
                stats[key] = {'mean': np.nan, 'max': np.nan, 'std': np.nan}
                continue
            stats[key] = {
                'mean': np.nanmean(arr),
                'max': np.nanmax(arr),
                'std': np.nanstd(arr)
            }
        tt_stats[idx] = stats

    return tt_stats


def recenter(qi, cfg_dict, t2r, update=True, display=False, max_t2=MAX_T2):
    """Re-find the qubit frequency after a failed T2 Ramsey and retry the fit.

    Only T2r is written back here, so ``max_t2`` is the sole ceiling needed.
    """
    # Try to recover from failed T2 measurement
    t2r.display(debug=True, refit=True)
    print(t2r.data["r2"])
    print(t2r.data["fit_err_par"])
    if not t2r.status:
        # Try to find qubit frequency with spectroscopy
        qubit_tuning.find_spec(qi, cfg_dict, start="fine")
        t2r = meas.T2Experiment(cfg_dict, qi=qi, display=display, progress=False)
        if t2r.status and update:
            auto_cfg = config.load(cfg_dict["cfg_file"])
            min_t2 = get_min_t2(auto_cfg, qi)
            config.update_qubit(
                cfg_dict["cfg_file"], "f_ge", t2r.data["new_freq"], qi, verbose=False
            )
            config.update_qubit(
                cfg_dict["cfg_file"],
                "T2r",
                t2r.data["best_fit"][3],
                qi,
                rng_vals=[min_t2, max_t2],
                sig=2,
                verbose=False,
            )
            print("Recentered qubit frequency")

        if not t2r.status:
            # Handle persistently failed T2 measurement
            t2r.display(debug=True)
            t2r.data["best_fit"] = [np.nan, np.nan, np.nan, np.nan]
            t2r.data["new_freq"] = np.nan
            print("T2 Ramsey failed")
