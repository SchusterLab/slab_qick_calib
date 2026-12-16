"""Analysis of finished ResonatorPowerSweep runs, per chip: the QICK port of resonators_complete's analysis notebook
(fitting/analyze_resonator_chip.ipynb) and the functions behind it (fitting/resonator_helpers.load_resonator_csv_solo,
fitting/qi_fit.fit_qi2_lmfit, fitting/res_pars_plots.plot_res_pars, fitting/combine_all_resonator_data.plot_all_data).

The sweep (experiments/single_qubit/_resonator_power_sweep_dev.py) writes one folder per resonator and run,
<expt_path>/power_sweep/<YYYYmmdd_HHMMSS>_<f>MHz/, with fit_results_freq_<f>MHz.csv (one row per power point) and
summary.json. Here:

    runs = find_runs(expt_path)                       # newest finished run per resonator
    df = load_runs(runs)                              # one table, resonators_complete's column names
    plot_raw(df)
    params = fit_qi(df, model="auto", ...)            # Qi(n) TLS fits per resonator, + diagnostic figures
    plot_res_pars([params], ["chip"])                 # chip summary against frequency
    save_params(params, path)

Models (as fitting/tls_models.py), t = tanh(h f / 2 k_B T):
    single:   1/Qi = 1/Q_TLS(n; Q_TLS,0, n_c, beta) + 1/Q_other,  Q_TLS = (Q_TLS,0 / t) sqrt(1 + (n/n_c)^beta t)
    two_bath: 1/Qi = 1/Q_TLS(n; Q_TLS,0_1, n_c1, beta1) + 1/Q_TLS(n; Q_TLS,0_2, n_c2, beta2) + 1/Q_other
    auto:     both, the lower reduced chi^2 per resonator (ties to single); bath 1 = the smaller n_c; the two-bath
              Q_TLS,0 is the parallel sum of the baths, with the covariance in its error. One change from
              resonators_complete: two baths are kept only when both are resolved (each Q_TLS,0 to < 50 %, no bath
              parameter at a bound). On the S130 observers (2026-11-30) the two-bath fits always won on chi^2 by
              putting a second bath below the lowest measured photon number, with Q_TLS,0 at +-250-450 %.
Weighted fits (1/sigma_Qi, errors scaled by the reduced chi^2 as lmfit does), with scipy (no lmfit in this env).
Points are only the locked scans (phases A, B, C); the Phase A wide scan and dropped up-probe points stay out."""
import glob, json, math, os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import ellipk

from . import tls_power_sweep as tps

# ---------------------------------------------------------------------------------------------- CPW geometry
# resonators_complete's conventions (dbs/constants.py, fitting/res_database.py, dbs/qc_models.py): the centre
# conductor is the gap times the 50 Ohm ratio of the substrate, except the 3 and 30 um gaps, which are square
# (centre width = gap); substrate-metal participation from the closed form with a 3 nm interface at eps_c = 10.
EPS_SUB = {"Silicon": 11.45, "Sapphire": 10.258}
PIN_RATIO = {"Silicon": 1.77, "Sapphire": 2.39}
EPS_C, DELTA_UM = 10.0, 0.003


def _K(k):
    return ellipk(k ** 2)


def _Kp(k):
    return ellipk(1 - k ** 2)


def gap_to_pin(gap_um, substrate="Silicon"):
    """Centre-conductor width (um) for a CPW gap (um): the substrate's 50 Ohm ratio, or the gap for 3 and 30 um."""
    return float(gap_um) if gap_um in (3, 30) else float(gap_um) * PIN_RATIO[substrate]


def cpw_impedance(pin_um, gap_um, substrate="Silicon", t_nm=0.0):
    """Characteristic impedance (Ohm), infinite substrate: 30 pi / sqrt(eps_eff) K'(k)/K(k), k = a/b, with eps_eff of
    gaps trenched t_nm deep (eps_eff_trenched; dbs.qc_models.cpw_impedance)."""
    eps_eff = eps_eff_trenched(pin_um, gap_um, t_nm, substrate)
    k = (pin_um / 2) / (pin_um / 2 + gap_um)
    return float(30 * np.pi / np.sqrt(eps_eff) * _Kp(k) / _K(k))


# ---------------------------------------------------------------------------------------------- trench depth
# resonators_complete's two trench estimates from the resonance frequencies (fitting/res_database.predict_trench_depth,
# autorun/design_check.fit_trench). A trench in the CPW gaps takes substrate out of the field: eps_eff falls (Murray
# 2020 gap-trenched conformal map, eqs. 2-3, zero metal thickness, semi-infinite substrate:
# dbs.qc_models.eps_eff_trenched_murray) and each line moves up by sqrt(eps_eff,0 / eps_eff(t)), the narrow gaps most.
# Not in the model: finite metal thickness (reads as extra trench), a sloped sidewall and kinetic inductance on the
# narrow pins (both read as less trench).
def eps_eff_trenched(pin_um, gap_um, t_nm, substrate="Silicon"):
    """Effective permittivity of a CPW with its gaps trenched t_nm deep ((eps + 1) / 2 without a trench)."""
    eps = EPS_SUB[substrate]
    if t_nm <= 0:
        return (eps + 1) / 2
    a, b, t = pin_um / 2, pin_um / 2 + gap_um, t_nm * 1e-3   # um
    k = a / b
    lt = 1 + np.log(4 * np.pi) + np.log((1 - k) / (1 + k))
    u1, u2 = a - t / np.pi * (lt - np.log(t / a)), b + t / np.pi * (lt - np.log(t / b))   # mapped metal edges
    ke = u1 / u2
    return float((1 + eps * (_K(ke) / _Kp(ke)) * (_Kp(k) / _K(k))) / 2)


def trench_shift(gap_um, t_nm, substrate="Silicon"):
    """f(trenched) / f(untrenched) of the line with this drawn gap (centre width from gap_to_pin)."""
    pin = gap_to_pin(gap_um, substrate)
    return float(np.sqrt((EPS_SUB[substrate] + 1) / 2 / eps_eff_trenched(pin, gap_um, t_nm, substrate)))


def predict_trench_depth(f_meas, f_design, gap_um, substrate="Silicon"):
    """The trench depth (nm) that alone moves one line from its design frequency to the measured one: 0 at or below
    the design frequency, the gap width when even a trench that deep falls short."""
    from scipy.optimize import brentq
    if not f_design > 0 or f_meas <= f_design:
        return 0.0
    r, g_nm = f_meas / f_design, 1e3 * float(gap_um)
    res = lambda t: trench_shift(gap_um, t, substrate) - r
    try:
        return g_nm if res(g_nm) < 0 else float(brentq(res, 0.0, g_nm, xtol=1e-3))
    except ValueError:
        return 0.0


def fit_trench(ratio, gaps, substrate="Silicon", t_fixed=None, sigma=0.003, t_max_nm=3000.0, s0_range=(0.8, 1.2),
               robust=True):
    """One trench and one common scale for a chip: f_meas / f_design = s0 * trench_shift(gap, t), in log space with a
    soft-L1 loss of scale sigma, so one misidentified line does not drag t. s0 takes what moves every line alike
    (kinetic inductance at fixed geometry, a permittivity or length error of the design), t the gap-dependent part.
    t_fixed holds t and fits only s0 (median). Returns dict(s0, s0_err, t_nm, t_err_nm, resid = log(f_meas / f_pred)
    per line, rms, at_bound)."""
    from scipy.optimize import least_squares
    lr, gaps = np.log(np.asarray(ratio, float)), np.asarray(gaps, float)
    n = len(lr)
    t_hi = float(min(t_max_nm, 1000.0 * gaps.min())) if n else t_max_nm
    shifts = lambda t: np.log([trench_shift(g, t, substrate) for g in gaps])
    if t_fixed is not None:
        ls = lr - shifts(float(t_fixed))
        l0 = float(np.median(ls) if robust else np.mean(ls))
        r = ls - l0
        return {"s0": float(np.exp(l0)), "s0_err": float(np.sqrt(np.sum(r ** 2) / max(n - 1, 1) / max(n, 1))),
                "t_nm": float(t_fixed), "t_err_nm": 0.0, "resid": r, "rms": float(np.sqrt(np.mean(r ** 2))),
                "at_bound": False}
    fun = lambda p: np.log(p[0]) + shifts(p[1]) - lr
    best = None
    for t0 in (0.0, 0.1 * t_hi, 0.3 * t_hi):   # the trench term is flat near 0
        sol = least_squares(fun, [float(np.clip(np.exp(np.median(lr)), *s0_range)), t0],
                            bounds=([s0_range[0], 0.0], [s0_range[1], t_hi]), loss="soft_l1" if robust else "linear",
                            f_scale=sigma, x_scale=[0.01, max(t_hi / 10, 1.0)])
        if best is None or sol.cost < best.cost:
            best = sol
    r = -fun(best.x)
    var = max(float(np.sum(r ** 2)) / max(n - 2, 1), sigma ** 2 / 4)
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * var
        s0e, te = float(np.sqrt(max(cov[0, 0], 0))), float(np.sqrt(max(cov[1, 1], 0)))
    except np.linalg.LinAlgError:
        s0e, te = np.nan, np.nan
    return {"s0": float(best.x[0]), "s0_err": s0e, "t_nm": float(best.x[1]), "t_err_nm": te, "resid": r,
            "rms": float(np.sqrt(np.mean(r ** 2))), "at_bound": bool(best.x[1] >= 0.999 * t_hi)}


def p_sm_trenched(pin_um, gap_um, t_nm, substrate="Silicon", rc_repo=None):
    """Substrate-metal participation with the gaps trenched t_nm deep: resonators_complete's psm2_trenched (Murray
    2020 integrals, the same 3 nm interface at eps 10 as p_sm), imported from its checkout (rc_repo, default RC_REPO;
    NaN without it). t_nm <= 0 gives p_sm."""
    if t_nm <= 0:
        return p_sm(pin_um, gap_um, substrate)
    import sys
    parent = os.path.dirname(rc_repo or RC_REPO)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        from resonators_complete.fitting.res_database import psm2_trenched
    except ImportError:
        return np.nan
    return float(psm2_trenched(pin_um, gap_um, EPS_SUB[substrate], t_nm))


def _through_zero(ps, loss, losse):
    """Weighted line through zero, loss = tan_delta * ps: (tan_delta, error scaled by the reduced chi^2, chi^2)."""
    w = 1 / losse ** 2
    s0 = float(np.sum(w * ps * loss) / np.sum(w * ps ** 2))
    chi = float(np.sum(w * (loss - s0 * ps) ** 2) / max(1, len(ps) - 1))
    return s0, float(1 / np.sqrt(np.sum(w * ps ** 2))) * max(1.0, math.sqrt(chi)), chi


def trench_analysis(params, f_design_mhz, substrate="Silicon", t_recorded_nm=None, min_plateau=0.83):
    """resonators_complete's trench estimates for one chip (params from fit_qi after add_geometry, f_design_mhz the
    design frequency of each line in params' order). Per line: the single-line depth (predict_trench_depth; their
    median is the chip estimate of fitting/res_database.chip_trench_Zr and the analysis notebook), the chip fit's
    prediction and residual, Zr at the fitted depth and p_SM at the median depth. Per chip (fits): t_median_nm,
    fit_trench with the trench free ('fit'), without a trench ('untrenched') and at t_recorded_nm ('recorded', if
    given), and tan_delta_sm = {'untrenched', 'median'}: (tan delta_SM, error) through zero as plot_participation
    (lines on the TLS plateau, Q_TLS,0 constrained), with p_SM untrenched and at the median depth."""
    f = np.asarray(params["freqs"], float) / 1e6
    fd = np.asarray(f_design_mhz, float)
    g = np.asarray(params["pitch"], float)
    pins = [gap_to_pin(x, substrate) for x in g]
    t1 = np.array([predict_trench_depth(a, b, c, substrate) for a, b, c in zip(f, fd, g)])
    fit = fit_trench(f / fd, g, substrate)
    fits = {"t_median_nm": float(np.median(t1)), "fit": fit, "untrenched": fit_trench(f / fd, g, substrate, t_fixed=0.0)}
    if t_recorded_nm is not None:
        fits["recorded"] = fit_trench(f / fd, g, substrate, t_fixed=t_recorded_nm)
    ps_med = np.array([p_sm_trenched(p, x, fits["t_median_nm"], substrate) for p, x in zip(pins, g)])
    q, qe = np.asarray(params["qtls0"], float), np.asarray(params["qtls0_err"], float)
    on = ((np.asarray(params.get("plateau", np.ones(len(q))), float) >= min_plateau) & np.isfinite(q)
          & _constrained(params))
    fits["tan_delta_sm"] = {}
    for key, ps in (("untrenched", np.asarray(params["p_sm"], float)), ("median", ps_med)):
        ok = on & np.isfinite(ps)
        fits["tan_delta_sm"][key] = (_through_zero(ps[ok], 1 / q[ok], qe[ok] / q[ok] ** 2)[:2] if ok.sum() >= 2
                                     else (np.nan, np.nan))
    model = np.array([fit["s0"] * trench_shift(x, fit["t_nm"], substrate) for x in g])
    tab = pd.DataFrame({"Frequency (MHz)": f, "Gap (um)": g, "Design frequency (MHz)": fd,
                        "Offset from design (%)": 100 * (f / fd - 1), "Single-line trench (nm)": t1,
                        "Fit offset (%)": 100 * (model - 1), "Fit residual (%)": 100 * np.asarray(fit["resid"]),
                        "Zr at the fitted trench (Ohm)": [cpw_impedance(p, x, substrate, fit["t_nm"])
                                                          for p, x in zip(pins, g)],
                        "p_SM untrenched": np.asarray(params["p_sm"], float), "p_SM at the median depth": ps_med})
    return tab, fits


def trench_gap_ratios(offsets, substrate="Silicon"):
    """Per Notion chip (offsets from notion_trench_reference) and gap, the single-line depth over the recorded depth,
    with their median over the chips in the last row: which lines gauge a trench."""
    rows = []
    for name, (gaps, off, t_rec) in offsets.items():
        rows.append({"Chip": name, "Recorded trench (nm)": t_rec,
                     **{f"{x:g} um": predict_trench_depth(1 + o / 100, 1.0, x, substrate) / t_rec
                        for x, o in zip(gaps, off)}})
    tab = pd.DataFrame(rows).sort_values(["Recorded trench (nm)", "Chip"]).reset_index(drop=True)
    cols = sorted([c for c in tab if c.endswith(" um")], key=lambda c: float(c.split()[0]))
    tab = tab[["Chip", "Recorded trench (nm)"] + cols]
    med = {"Chip": "Median", "Recorded trench (nm)": np.nan, **tab[cols].median().to_dict()}
    return pd.concat([tab, pd.DataFrame([med])], ignore_index=True)


def notion_trench_reference(res_db, chips_db, design_mhz, pattern="TX_center_adj_new_freq", substrate="Silicon",
                            min_lines=5):
    """The trench estimates on the Notion chips of one design that have a recorded depth (Trench (nm)), to calibrate
    them: per chip its lines (Freq (GHz), Gap (um)) against design_mhz = {gap um: design frequency MHz}, taken from
    the design rather than the database's Target Freq. (3 and 30 um are exchanged there on some chips). Chips with
    fewer than min_lines lines of the design's gaps are left out. Returns (table, offsets), offsets[chip] = (gaps,
    offset from design in %, recorded depth in nm)."""
    chips = chips_db.drop_duplicates("PageID").set_index("PageID")
    rows, offsets = [], {}
    for cid, g in res_db[res_db["Pattern"] == pattern].groupby("Resonator Chips"):
        if cid not in chips.index:
            continue
        c = chips.loc[cid]
        t_rec = float(pd.to_numeric(c.get("Trench (nm)"), errors="coerce"))
        g = g[g["Gap (um)"].isin(list(design_mhz))].drop_duplicates("Gap (um)")
        if len(g) < min_lines or not np.isfinite(t_rec):
            continue
        gaps = g["Gap (um)"].to_numpy(float)
        f = 1e3 * g["Freq (GHz)"].to_numpy(float)
        fd = np.array([design_mhz[x] for x in gaps], float)
        fit = fit_trench(f / fd, gaps, substrate)
        rows.append({"Chip": c["Name"], "Metal": c.get("Metal"), "Thickness (nm)": c.get("Thickness (nm)"),
                     "Lines": len(g), "Recorded trench (nm)": t_rec, "Chip fit (nm)": fit["t_nm"],
                     "Chip fit error (nm)": fit["t_err_nm"], "Scale": fit["s0"], "Fit rms (%)": 100 * fit["rms"],
                     "Median single-line (nm)": float(np.median([predict_trench_depth(a, b, x, substrate)
                                                                 for a, b, x in zip(f, fd, gaps)])),
                     "Narrowest gap offset (%)": float(100 * (f / fd - 1)[np.argmin(gaps)])})
        offsets[c["Name"]] = (gaps, 100 * (f / fd - 1), t_rec)
    tab = pd.DataFrame(rows)
    return (tab.sort_values(["Recorded trench (nm)", "Chip"]).reset_index(drop=True) if len(tab) else tab), offsets


def plot_trench(results, labels, reference=None, ref_max_nm=200.0):
    """The resonance frequencies against the trench model, per chip (results: trench_analysis outputs): the offset from
    the design frequency against gap width, with the chip fit (one trench and one scale) as a line through its
    predictions, over the Notion chips of the design in grey, darker for a deeper recorded trench (reference:
    notion_trench_reference's offsets; the axis is scaled to the chips' data and the references up to ref_max_nm, so
    deeper ones run off the top); and the single-line depths with their median (dotted) and the chip fit (dashed)."""
    from matplotlib import colors as mcolors
    nm = lambda v: f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}"
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    fig.subplots_adjust(wspace=0.38)
    allg, ys = [], [0.0]
    if reference:
        greys = mcolors.LinearSegmentedColormap.from_list("greys", plt.get_cmap("Greys")(np.linspace(0.3, 0.9, 256)))
        depths = [v[2] for v in reference.values()]
        norm = mcolors.LogNorm(vmin=min(depths), vmax=max(depths))
        for gaps, off, t_rec in reference.values():
            o = np.argsort(gaps)
            axs[0].plot(gaps[o], off[o], "-", color=greys(norm(t_rec)), lw=0.9, zorder=1)
            allg += list(gaps)
            if t_rec <= ref_max_nm:
                ys += list(off)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=greys), ax=axs[0], pad=0.02,
                          label="Recorded trench, Notion chips (nm)")
        ticks = [t for t in (30, 50, 100, 200, 500, 1000) if min(depths) <= t <= max(depths)]
        cb.set_ticks(ticks); cb.set_ticklabels([f"{t:g}" for t in ticks]); cb.ax.minorticks_off()
    for j, ((tab, fits), lab) in enumerate(zip(results, labels)):
        g = tab["Gap (um)"].to_numpy(float)
        o = np.argsort(g)
        allg += list(g)
        fit = fits["fit"]
        ys += list(tab["Offset from design (%)"]) + list(tab["Fit offset (%)"])
        axs[0].plot(g[o], tab["Offset from design (%)"].to_numpy(float)[o], "o", ms=7, color=f"C{j}", zorder=3,
                    label=lab)
        axs[0].plot(g[o], tab["Fit offset (%)"].to_numpy(float)[o], "-", color=f"C{j}", lw=1.3, zorder=2,
                    label=f"{lab}, chip fit: trench {nm(fit['t_nm'])} ± {nm(fit['t_err_nm'])} nm, "
                          f"scale {fit['s0']:.4f}")
        axs[1].plot(g[o], tab["Single-line trench (nm)"].to_numpy(float)[o], "o", ms=7, color=f"C{j}")
        axs[1].axhline(fits["t_median_nm"], ls=":", color=f"C{j}", lw=1.3,
                       label=f"{lab}, median of the lines: {nm(fits['t_median_nm'])} nm")
        axs[1].axhline(fit["t_nm"], ls="--", color=f"C{j}", lw=1.3, label=f"{lab}, chip fit: {nm(fit['t_nm'])} nm")
    for ax in axs:
        _gap_axis(ax, allg)
        ax.set_xlabel("Gap width (µm)")
    ys = np.asarray(ys, float)[np.isfinite(ys)]
    span = max(ys.max() - ys.min(), 1.0)
    axs[0].set_ylim(ys.min() - 0.08 * span, ys.max() + 0.08 * span)
    axs[0].axhline(0, color="0.5", lw=0.6)
    axs[0].set_ylabel("Offset from the design frequency (%)")
    axs[1].set_ylabel("Single-line trench depth (nm)")
    axs[1].set_ylim(bottom=0)
    h0, l0 = axs[0].get_legend_handles_labels()
    h1, l1 = axs[1].get_legend_handles_labels()
    axs[1].legend(h0 + h1, l0 + l1, loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    return fig


def p_sm(pin_um, gap_um, substrate="Silicon"):
    """Substrate-metal surface participation of an untrenched CPW (res_database.psm2)."""
    eps = EPS_SUB[substrate]
    a = pin_um / 2
    k = a / (a + gap_um)
    return float(eps ** 2 / EPS_C / (eps + 1) / (2 * (1 - k) * _Kp(k) * _K(k)) * DELTA_UM / a
                 * (np.log(4 * (1 - k) / (1 + k)) - k * np.log(k) / (1 + k) + 1 - np.log(DELTA_UM / a)))


def add_geometry(df, gaps, substrate="Silicon", tol_mhz=30.0, zr_correct=True, zr_assumed=50.0):
    """Gap (resonators_complete's 'pitch', um), centre width, Zr and p_SM per resonator, from gaps = {f MHz: gap um}
    (nearest frequency within tol_mhz). With zr_correct the photon numbers are rescaled by zr_assumed / Zr (the sweep
    computes n for a 50 Ohm resonator; n scales as 1/Zr) and the sweep's values kept as photon_number_50ohm."""
    df = df.copy()
    f0 = df.groupby("resonator_id")["frequency_MHz"].transform("median")
    keys = np.array(list(gaps.keys()), float)

    def pick(f):
        i = int(np.argmin(np.abs(keys - f)))
        return gaps[list(gaps.keys())[i]] if abs(keys[i] - f) < tol_mhz else np.nan

    df["pitch"] = f0.map(pick).astype(float)
    df["pin_um"] = [gap_to_pin(g, substrate) if np.isfinite(g) else np.nan for g in df["pitch"]]
    df["Zr"] = [cpw_impedance(p, g, substrate) if np.isfinite(g) else np.nan for p, g in zip(df["pin_um"], df["pitch"])]
    df["p_sm"] = [p_sm(p, g, substrate) if np.isfinite(g) else np.nan for p, g in zip(df["pin_um"], df["pitch"])]
    df["substrate"] = substrate
    if zr_correct:
        if "photon_number_50ohm" not in df:
            df["photon_number_50ohm"] = df["photon_number"]
        fac = np.where(np.isfinite(df["Zr"]), zr_assumed / df["Zr"], 1.0)
        df["photon_number"] = df["photon_number_50ohm"] * fac
    return df

SINGLE = ("Qtls0", "Qother", "nc", "beta")
TWO = ("Qtls0_1", "Qtls0_2", "Qother", "nc1", "nc2", "beta1", "beta2")
BOUNDS_SINGLE = {"Qtls0": (1e2, 1e10), "Qother": (1e2, 1e11), "nc": (1e-4, 1e6), "beta": (0.05, 5.0)}
BOUNDS_TWO = {"Qtls0_1": (1e4, 2e7), "Qtls0_2": (1e4, 2e8), "Qother": (1e4, 1e11), "nc1": (1e-3, 1e5),
              "nc2": (2.0, 1e8), "beta1": (0.1, 1.4), "beta2": (0.2, 3.0)}   # resonators_complete's, Q_other to 1e11
_RUN = re.compile(r"(\d{8}_\d{6})_([0-9.]+)MHz$")


# ---------------------------------------------------------------------------------------------- finding and loading
def find_runs(expt_path, freqs=None, tol_mhz=0.3, complete_only=True, latest=True):
    """Power-sweep run folders of one chip, as dicts (dir, freq_mhz, stamp, stop_reason, n_points), sorted by frequency.

    latest=True keeps the newest run per resonator (runs within tol_mhz are one resonator); freqs keeps only the
    resonators nearest to those frequencies (MHz). complete_only drops runs that stopped on an error or never wrote
    a stop reason (interrupted)."""
    runs = []
    for d in sorted(glob.glob(os.path.join(expt_path, "power_sweep", "*MHz"))):
        m = _RUN.search(os.path.basename(d.rstrip("/\\")))
        if not m:
            continue
        s = {}
        if os.path.exists(os.path.join(d, "summary.json")):
            with open(os.path.join(d, "summary.json")) as f:
                s = json.load(f)
        stop = s.get("stop_reason")
        if complete_only and (stop is None or str(stop).startswith("error")):
            continue
        runs.append({"dir": d, "freq_mhz": float(m.group(2)), "stamp": m.group(1), "stop_reason": stop,
                     "n_points": s.get("n_points")})
    if latest:
        keep = {}
        for r in sorted(runs, key=lambda r: r["stamp"]):
            key = next((k for k in keep if abs(k - r["freq_mhz"]) < tol_mhz), r["freq_mhz"])
            keep[key] = r
        runs = list(keep.values())
    if freqs is not None:
        runs = [min(runs, key=lambda r: abs(r["freq_mhz"] - f)) for f in freqs
                if runs and min(abs(r["freq_mhz"] - f) for r in runs) < tol_mhz]
    return sorted(runs, key=lambda r: r["freq_mhz"])


def load_runs(runs, temp=0.04, phases=("A", "B", "C")):
    """One DataFrame for the given runs (dicts from find_runs or folder paths), with resonators_complete's columns:
    photon_number, frequency_Hz, q_internal, q_internal_err, q_coupling, target_freq (GHz, from the folder name),
    resonator_id, temp (K), plus the sweep's own columns (phase, averages, dwell_us, noise, resid_near, ...)."""
    frames = []
    for i, r in enumerate(runs):
        d = r["dir"] if isinstance(r, dict) else str(r)
        m = _RUN.search(os.path.basename(d.rstrip("/\\")))
        csvs = glob.glob(os.path.join(d, "fit_results_freq_*.csv"))
        if not csvs:
            continue
        df = pd.read_csv(csvs[0])
        df = df[df["phase"].isin(phases)].copy()
        df["frequency_Hz"] = df["frequency_MHz"] * 1e6
        df["target_freq"] = float(m.group(2)) / 1e3 if m else df["frequency_MHz"].median() / 1e3
        df["resonator_id"] = i
        df["temp"] = temp
        df["run_dir"] = d
        df["run_stamp"] = m.group(1) if m else ""
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["target_freq", "photon_number"]).reset_index(drop=True)


def _vna_run_info(folder, tol_hz=5e6):
    """Per-resonator settings of a resonators_complete run folder, looked up by frequency (Hz): (Z0, Zr) its photon
    numbers were computed with (measurement_config.json; helpers.n has n ~ Z0/Zr) and its stop reason (summary.json).
    A folder without them (e.g. a 'combo' folder of copied CSVs) gives 50 Ohm and no stop reason. Returns (info, the
    run's analysis temperature in K or None)."""
    cfg, summ = {}, {}
    for fn, dst in (("measurement_config.json", cfg), ("summary.json", summ)):
        p = os.path.join(folder, fn)
        if os.path.exists(p):
            with open(p) as fh:
                dst.update(json.load(fh))
    f_cfg = np.atleast_1d(np.asarray(cfg.get("freqs", []), float))
    zr = np.broadcast_to(np.asarray(cfg.get("Zr", 50.0), float), f_cfg.shape)
    f_sum = np.atleast_1d(np.asarray(summ.get("frequency_GHz", []), float)) * 1e9
    stops = list(summ.get("stop_reason") or [])

    def info(f_hz):
        z0, z, stop = float(cfg.get("Z0", 50.0)), 50.0, None
        if f_cfg.size:
            i = int(np.argmin(np.abs(f_cfg - f_hz)))
            if abs(f_cfg[i] - f_hz) > tol_hz:
                raise ValueError(f"{folder}: no resonator near {f_hz / 1e6:.3f} MHz in measurement_config.json")
            z = float(zr[i])
        if f_sum.size and len(stops) == f_sum.size:
            i = int(np.argmin(np.abs(f_sum - f_hz)))
            stop = stops[i] if abs(f_sum[i] - f_hz) < tol_hz else None
        return z0, z, stop
    return info, cfg.get("analysis_temperature_k")


def load_vna_csvs(folder, temp=None, pattern="fit_results_freq_*.csv"):
    """resonators_complete VNA power-sweep CSVs (one per resonator: a run folder, or e.g. a 'combo' folder) in
    load_runs' layout: frequency_MHz, photon_number, q_internal, q_internal_err, q_coupling, phi (the VNA files call the
    DCM angle 'phase'), power_at_device_dBm, resonator_id, temp, run_dir, stop_reason (from a run folder's
    summary.json), source = 'VNA', phase = 'C'. The gap in the file names is ignored (pass gaps to add_geometry).
    temp (K, for the TLS model): None takes the run's analysis_temperature_k (measurement_config.json), else 0.04.

    Photon numbers are put in the QICK sweep's 50 Ohm convention: a run that set Zr per resonator (its
    measurement_config.json) computed n with Z0/Zr, so n is multiplied by Zr/Z0 here; the run's own values are kept as
    photon_number_vna. add_geometry then rescales both kinds of data to each line's Zr alike."""
    frames = []
    info, t_run = _vna_run_info(folder)
    if temp is None:
        temp = float(t_run) if t_run else 0.04
    for i, f in enumerate(sorted(glob.glob(os.path.join(folder, pattern)))):
        d = pd.read_csv(f)
        d = d.rename(columns={"phase": "phi"})
        d["phase"] = "C"
        d["frequency_MHz"] = d["frequency_Hz"] / 1e6
        z0, zr, stop = info(float(d["frequency_Hz"].median()))
        d["photon_number_vna"] = d["photon_number"]
        d["photon_number"] = d["photon_number"] * zr / z0
        nums = re.findall(r"(\d+\.?\d*)MHz", os.path.basename(f))
        d["target_freq"] = float(nums[-1]) / 1e3 if len(nums) > 1 else d["frequency_MHz"].median() / 1e3
        d["resonator_id"] = i
        d["temp"] = temp
        d["run_dir"] = f
        d["run_stamp"] = str(d["timestamp"].iloc[0]) if "timestamp" in d else ""
        d["stop_reason"] = stop
        d["source"] = "VNA"
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["frequency_MHz", "photon_number"]).reset_index(drop=True)


def vna_run_analysis(folder):
    """The run's own TLS fits (resonators_complete autorun, <run>/analysis/analysis.json), one row per resonator and
    temperature: Frequency (MHz), Temperature (K), Gap in the chip file (um), Model, Q_TLS,0, Q_TLS,0 error (%), Q_other,
    Plateau, Dropped ({reason: power_dBm of the points its fit left out}). Empty if the run has no analysis."""
    path = os.path.join(folder, "analysis", "analysis.json")
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as fh:
        a = json.load(fh)
    rows = []
    for r in a.get("resonators", {}).values():
        for t, pt in (r.get("per_temp") or {}).items():
            pp = pt.get("params") or {}
            q, qe = pp.get("qtls0"), pp.get("qtls0_err")
            drop = (pt.get("window") or {}).get("drop") or {}
            rows.append({"Frequency (MHz)": (pt.get("freq_hz") or r["freq_hz"]) / 1e6, "Temperature (K)": float(t),
                         "Gap in the chip file (um)": r.get("gap_um"), "Model": pt.get("model"), "Q_TLS,0": q,
                         "Q_TLS,0 error (%)": 100 * qe / q if q and qe is not None else np.nan,
                         "Q_other": pp.get("qother"), "Plateau": pt.get("plateau"),
                         "Dropped": {why: [x["power_dBm"] for x in pts] for why, pts in drop.items()}})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Frequency (MHz)").reset_index(drop=True)


def vna_dropped(folder, df):
    """fit_qi's exclude for a run's data (df from load_vna_csvs of the same folder): per resonator of df, in its order,
    the power_idx of the points the run's own analysis left out of its fit (vna_run_analysis 'Dropped', at the
    temperature nearest df's), or None."""
    ra = vna_run_analysis(folder)
    out = []
    for rid in dict.fromkeys(df["resonator_id"]):
        g = df[df["resonator_id"] == rid]
        idx = []
        near = ra[(ra["Frequency (MHz)"] - g["frequency_MHz"].median()).abs() < 1.0] if len(ra) else ra
        if len(near):
            row = near.iloc[int(np.argmin(np.abs(near["Temperature (K)"].to_numpy() - g["temp"].iloc[0])))]
            for pw in (x for v in row["Dropped"].values() for x in v):
                idx += g.loc[np.isclose(g["power_dBm"], pw), "power_idx"].astype(int).tolist()
        out.append(sorted(set(idx)) or None)
    return out


def align_curves(df_ref, df, n_range=(0.3, 1e5)):
    """Offset of df's Qi(n) from df_ref's, per resonator (matched by frequency within 1 MHz): log Qi(n) =
    log Qi_ref(n * 10^(dn_db/10)) + log(1 + dq), fitted over n_range where Qi changes with n. dn_db is the photon-number
    calibration difference (dB; > 0: df's photon numbers are too low by dn_db relative to df_ref), dq the fractional Qi
    difference at equal photon number (TLS loss or calibration)."""
    from scipy.optimize import least_squares
    out = []
    for rid in dict.fromkeys(df["resonator_id"]):
        g = df[df["resonator_id"] == rid]
        f = float(np.median(g["frequency_MHz"]))
        ref_ids = [r for r in dict.fromkeys(df_ref["resonator_id"])
                   if abs(np.median(df_ref.loc[df_ref["resonator_id"] == r, "frequency_MHz"]) - f) < 1.0]
        if not ref_ids:
            continue
        h = df_ref[df_ref["resonator_id"] == ref_ids[0]].sort_values("photon_number")
        x_ref, y_ref = np.log10(h["photon_number"].to_numpy()), np.log10(h["q_internal"].to_numpy())
        m = (g["photon_number"] > n_range[0]) & (g["photon_number"] < n_range[1])
        x, y = np.log10(g["photon_number"][m].to_numpy()), np.log10(g["q_internal"][m].to_numpy())
        s = (g["q_internal_err"][m] / g["q_internal"][m]).to_numpy() / np.log(10)
        if len(x) < 3:
            continue
        res = lambda p: (y - (np.interp(x + p[0], x_ref, y_ref) + p[1])) / s
        sol = least_squares(res, [0.0, 0.0])
        J = sol.jac
        chi = float(np.sum(sol.fun ** 2) / max(1, len(x) - 2))
        try:
            cov = np.linalg.inv(J.T @ J) * max(1.0, chi)
            e = np.sqrt(np.diag(cov))
        except np.linalg.LinAlgError:
            e = [np.nan, np.nan]
        out.append({"Frequency (MHz)": f, "Gap (um)": float(g["pitch"].iloc[0]) if "pitch" in g else np.nan,
                    "Photon-number offset (dB)": 10 * sol.x[0], "Offset error (dB)": 10 * e[0],
                    "Qi ratio at equal n": 10 ** sol.x[1], "Qi ratio error": 10 ** sol.x[1] * np.log(10) * e[1],
                    "Reduced chi2": chi, "Points": int(len(x))})
    return pd.DataFrame(out)


def plot_compare(dfs, labels, params_list=None, ncols=None, markers=("o", "s", "^", "D")):
    """Qi against photon number of the same resonators from several data sets (e.g. QICK and VNA), one panel per
    resonator (matched by frequency within 1 MHz), with each set's TLS fit if params_list is given."""
    base = dfs[0]
    ids = list(dict.fromkeys(base["resonator_id"]))
    fig, axs = _grid(len(ids), ncols)
    for ax, rid in zip(axs, ids):
        f0 = float(np.median(base.loc[base["resonator_id"] == rid, "frequency_MHz"]))
        note = f"{f0:.1f} MHz"
        for j, (df, lab) in enumerate(zip(dfs, labels)):
            fr_all = df.groupby("resonator_id")["frequency_MHz"].median()
            near = fr_all[(fr_all - f0).abs() < 1.0]
            if not len(near):
                continue
            g = df[df["resonator_id"] == near.index[0]]
            if j == 0 and "pitch" in g and np.isfinite(g["pitch"].iloc[0]):
                note = f"Gap {g['pitch'].iloc[0]:g} µm\n{f0:.1f} MHz"
            ax.errorbar(g["photon_number"], g["q_internal"], yerr=g["q_internal_err"], fmt=markers[j % len(markers)],
                        ms=4.5, color=f"C{j}", mfc="none" if j else f"C{j}", label=lab)
            if params_list is not None and params_list[j] is not None:
                p = params_list[j]
                k = int(np.argmin(np.abs(np.asarray(p["freqs"], float) / 1e6 - f0)))
                if abs(p["freqs"][k] / 1e6 - f0) < 1.0 and p["fit_success"][k] and p["selected_model_type"][k]:
                    func, names = _model(p["selected_model_type"][k])
                    pp = [p[n.lower()][k] for n in names]
                    nn = np.logspace(np.log10(g["photon_number"].min() / 3), np.log10(g["photon_number"].max() * 3), 300)
                    ax.plot(nn, func(nn, f0, float(g["temp"].iloc[0]), *pp), "-", color=f"C{j}", lw=1.2,
                            label=f"{lab}, TLS fit")
        _note(ax, note)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Photon number"); ax.set_ylabel("Internal quality factor")
    handles, labs = [], []
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labs:
                handles.append(h); labs.append(l)
    axs[-1].legend(handles, labs, loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    return fig


# ---------------------------------------------------------------------------------------------- models
def qi_single(n, fr_mhz, temp, Qtls0, Qother, nc, beta):
    return tps.qi_model(n, fr_mhz, temp, Qtls0, Qother, nc, beta)


def qi_two_bath(n, fr_mhz, temp, Qtls0_1, Qtls0_2, Qother, nc1, nc2, beta1, beta2):
    return 1 / (1 / tps.qtls(n, fr_mhz, temp, Qtls0_1, nc1, beta1) + 1 / tps.qtls(n, fr_mhz, temp, Qtls0_2, nc2, beta2)
                + 1 / Qother)


def _model(kind):
    return (qi_single, SINGLE) if kind == "single" else (qi_two_bath, TWO)


def _fit_model(kind, n, qi, qerr, fr, temp, use_gamma, bounds, q_other_max=None):
    """Best of a few seeds of one model; dict with the values, errors, covariance, chi2 and reduced chi2."""
    func, names = _model(kind)
    lo = np.array([bounds[k][0] for k in names], float)
    hi = np.array([bounds[k][1] for k in names], float)
    if q_other_max is not None and np.isfinite(q_other_max):
        hi[names.index("Qother")] = q_other_max
    if kind == "single":
        seeds = [[qi.min(), qi.max() * 1.2, nc0, b0] for nc0 in (3.0, float(np.median(n)), float(n.min()))
                 for b0 in (0.4, 1.0)]
    else:
        seeds = [[qi.min(), 4 * qi.min(), qi.max() * 1.2, nc1, nc2, 0.35, 0.8]
                 for nc1, nc2 in ((1.0, 1e4), (0.1, 1e3), (1.0, 1e5))]
    if use_gamma:
        f = lambda nn, *p: 1 / func(nn, fr, temp, *p)
        y, s = 1 / qi, qerr / qi ** 2
    else:
        f = lambda nn, *p: func(nn, fr, temp, *p)
        y, s = qi, qerr
    best = None
    for p0 in seeds:
        p0 = np.clip(p0, lo * 1.0001, hi * 0.9999)
        try:
            p, cov = curve_fit(f, n, y, p0=p0, sigma=s, absolute_sigma=False, bounds=(lo, hi), maxfev=40000)
        except Exception:
            continue
        chi2 = float(np.sum(((y - f(n, *p)) / s) ** 2))
        if best is None or chi2 < best["chi2"]:
            best = {"p": p, "cov": cov, "chi2": chi2}
    dof = len(n) - len(names)
    if best is None or dof <= 0:
        return {"success": False, "kind": kind, "names": names, "redchi": np.inf}
    p, cov = best["p"], best["cov"]
    if kind == "two_bath" and p[3] > p[4]:  # bath 1 holds the smaller n_c
        perm = [1, 0, 2, 4, 3, 6, 5]
        p, cov, lo, hi = p[perm], cov[np.ix_(perm, perm)], lo[perm], hi[perm]
    near = lambda a, b: abs(math.log(a / b)) < 1e-3 if a > 0 and b > 0 else abs(a - b) < 1e-9
    at_bound = [k for k, v, a, b in zip(names, p, lo, hi) if near(v, a) or near(v, b)]
    return {"success": True, "kind": kind, "names": names, "p": p, "cov": cov, "err": np.sqrt(np.abs(np.diag(cov))),
            "chi2": best["chi2"], "redchi": best["chi2"] / dof, "at_bound": at_bound}


def _two_bath_constrained(fit):
    """Both baths resolved: Q_TLS,0 of each to better than 50 %, no bath parameter at a bound (Q_other may be)."""
    rel = fit["err"][:2] / fit["p"][:2]
    return bool(np.all(rel < 0.5) and not [k for k in fit["at_bound"] if k != "Qother"])


def _constrained(params):
    """Per resonator: Q_TLS,0 known to better than 100 %. An unconstrained fit (e.g. n_c at its bound, because Qi was
    still falling steeply at the lowest power) stays out of the summaries, participation fits and comparisons; its
    curve is still drawn with the data."""
    n = len(params["freqs"])
    q = np.asarray(params["qtls0"], float) if "qtls0" in params else np.full(n, np.nan)
    e = np.asarray(params["qtls0_err"], float) if "qtls0_err" in params else np.full(n, np.nan)
    return np.isfinite(q) & np.isfinite(e) & (q > 0) & (e <= q)


def _derived(fit, fr, temp, n):
    """Q_TLS,0 (two-bath: parallel sum with propagated error), Qi(n -> 0), plateau, advice."""
    p, e, cov = fit["p"], fit["err"], fit["cov"]
    func, names = _model(fit["kind"])
    out = {k.lower(): float(v) for k, v in zip(names, p)}          # qtls0 / qother / nc / beta, or qtls0_1 ... beta2
    out.update({k.lower() + "_err": float(v) for k, v in zip(names, e)})
    if fit["kind"] == "single":
        q0, q0e = p[0], e[0]
    else:
        q0 = 1 / (1 / p[0] + 1 / p[1])
        a, b = (q0 / p[0]) ** 2, (q0 / p[1]) ** 2
        q0e = math.sqrt(max(0.0, a ** 2 * cov[0, 0] + b ** 2 * cov[1, 1] + 2 * a * b * cov[0, 1]))
    qoth = p[names.index("Qother")]
    loss = lambda nn: 1 / func(nn, fr, temp, *p) - 1 / qoth
    out.update({"qtls0": float(q0), "qtls0_err": float(q0e), "qother": float(qoth),
                "qother_err": float(e[names.index("Qother")]), "qi0": float(func(1e-6, fr, temp, *p)),
                "plateau": float(loss(n.min()) / loss(1e-6))})
    adv = []
    if not (np.isfinite(q0e) and q0 > 0 and q0e <= q0):
        adv.append("Q_TLS,0 not constrained (error above 100 %): Qi is still falling at the lowest power")
    if n.min() > 10 or out["plateau"] < 0.83:
        adv.append("lowest point not on the TLS plateau: Q_TLS,0 is an extrapolation")
    if out["qother_err"] > 0.5 * out["qother"] or out["qother"] > 0.9 * BOUNDS_SINGLE["Qother"][1]:
        adv.append("Q_other is only a lower limit")
    out["advice"] = adv
    return out


# ---------------------------------------------------------------------------------------------- per-resonator fits
def _per_res(v, i, default=None):
    if v is None:
        return default
    if isinstance(v, (list, tuple, np.ndarray)):
        return v[i] if i < len(v) else default
    return v


def fit_qi(df, model="auto", min_photon=None, max_photon=None, exclude=None, include=None, q_other_max=None,
           use_gamma=False, bounds_single=None, bounds_two=None, plot=True, show_all=True, wide=True, plot_freq=True,
           plot_errors=True, save_dir=None, name=None, ncols=None):
    """TLS fit of Qi(n) for every resonator in df (fit_qi2_lmfit's options). Per-resonator options are a scalar (all
    resonators) or a list in resonator order: min_photon / max_photon (fit window), exclude (per resonator, None or
    the power_idx values to drop: the CSV's first column, 0 = highest power), include (False skips the resonator),
    q_other_max (upper bound on Q_other). model: 'single', 'two_bath' or 'auto'.

    Returns a dict of arrays, one entry per resonator: freqs (Hz), target_freq (GHz), qtls0, qtls0_err, qother,
    qother_err, nc, nc_err, beta, beta_err (two-bath: also qtls0_1/_2, nc1/nc2, beta1/beta2 with _err), qi0, qi_hi
    (highest Qi in the window), qc, nn_min, nn_max, plateau, reduced_chi_square, selected_model_type, fit_success,
    advice, run_dir. Figures: Qi fits; with plot_freq the frequency shift; with plot_errors the achieved and
    predicted Qi errors and the residual near resonance relative to off resonance (line distortion)."""
    bs, bt = dict(bounds_single or BOUNDS_SINGLE), dict(bounds_two or BOUNDS_TWO)
    ids = list(dict.fromkeys(df["resonator_id"]))
    res, panels = [], []
    for i, rid in enumerate(ids):
        g = df[df["resonator_id"] == rid].sort_values("photon_number", ascending=False).reset_index(drop=True)
        n_all, qi_all, qe_all = (g[c].to_numpy(float) for c in ("photon_number", "q_internal", "q_internal_err"))
        fr = float(np.median(g["frequency_MHz"]))
        temp = float(g["temp"].iloc[0])
        mask = np.isfinite(n_all) & np.isfinite(qi_all) & np.isfinite(qe_all) & (qe_all > 0) & (n_all > 0)
        lo, hi = _per_res(min_photon, i), _per_res(max_photon, i)
        if lo is not None:
            mask &= n_all >= lo
        if hi is not None:
            mask &= n_all <= hi
        ex = _per_res(exclude, i)
        if ex is not None:
            mask &= ~g["power_idx"].isin(np.atleast_1d(ex)).to_numpy()
        geo = {k: float(g[k].iloc[0]) for k in ("pitch", "pin_um", "Zr", "p_sm") if k in g}
        rec = {**geo, "freqs": fr * 1e6, "target_freq": float(g["target_freq"].iloc[0]), "run_dir": g["run_dir"].iloc[0],
               "qc": float(np.nanmedian(g["q_coupling"])), "nn_min": float(n_all[mask].min()) if mask.any() else np.nan,
               "nn_max": float(n_all[mask].max()) if mask.any() else np.nan,
               "qi_hi": float(qi_all[mask].max()) if mask.any() else np.nan, "fit_success": False,
               "selected_model_type": None, "reduced_chi_square": np.nan, "advice": []}
        if _per_res(include, i, True) is False or mask.sum() < 4:
            if mask.sum() < 4:
                rec["advice"] = ["fewer than 4 points in the fit window"]
            res.append(rec)
            continue
        n, qi, qe = n_all[mask], qi_all[mask], qe_all[mask]
        qmax = _per_res(q_other_max, i)
        fits = []
        if model in ("single", "auto"):
            fits.append(_fit_model("single", n, qi, qe, fr, temp, use_gamma, bs, qmax))
        if model in ("two_bath", "auto"):
            fits.append(_fit_model("two_bath", n, qi, qe, fr, temp, use_gamma, bt, qmax))
        ok = [f for f in fits if f["success"]]
        if ok:
            best = min(ok, key=lambda f: (f["redchi"], f["kind"] != "single"))
            note = None
            if model == "auto" and best["kind"] == "two_bath" and not _two_bath_constrained(best):
                single = next((f for f in ok if f["kind"] == "single"), None)
                if single is not None:
                    best, note = single, "two baths fit better but are not resolved: one bath kept"
            rec.update(_derived(best, fr, temp, n))
            if note:
                rec["advice"] = rec["advice"] + [note]
            if "resid_near" in g and "resid_far" in g:  # distorted line shape (Kerr) at high power
                ratio = (g["resid_near"] / g["resid_far"]).to_numpy(float)
                bad = mask & np.isfinite(ratio) & (ratio > 2) & (n_all > 1e3)
                if bad.any():
                    rec["advice"] = rec["advice"] + [
                        f"line shape distorted above {n_all[bad].min():.1g} photons: try max_photon below it"]
            if np.isfinite(rec.get("p_sm", np.nan)) and rec["qtls0_err"] <= rec["qtls0"]:  # TLS loss tangent if the
                # substrate-metal interface dominates (none for an unconstrained Q_TLS,0)
                rec["tan_delta_sm"] = 1 / (rec["p_sm"] * rec["qtls0"])
                rec["tan_delta_sm_err"] = rec["tan_delta_sm"] * rec["qtls0_err"] / rec["qtls0"]
            rec.update({"fit_success": True, "selected_model_type": best["kind"], "reduced_chi_square": best["redchi"],
                        "redchi_single": next((f["redchi"] for f in fits if f["kind"] == "single"), np.nan),
                        "redchi_two_bath": next((f["redchi"] for f in fits if f["kind"] == "two_bath"), np.nan)})
            rec["_fit"] = best
        res.append(rec)
        panels.append((rec, g, mask, fr, temp))
    params = _assemble(res)
    if plot and panels:
        figs = {"qi_fit": _fig_qi(panels, use_gamma, show_all, wide, ncols)}
        if plot_freq:
            figs["freq_shift"] = _fig_grid(panels, ncols, _panel_freq, "Frequency shift (kHz)")
        if plot_errors:
            figs["qi_error"] = _fig_grid(panels, ncols, _panel_err, "Relative Qi error")
            figs["residual"] = _fig_grid(panels, ncols, _panel_resid, "Residual near / off resonance")
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            for k, fig in figs.items():
                fig.savefig(os.path.join(save_dir, f"{name or 'power_sweep'}_{k}.png"), dpi=150, bbox_inches="tight")
        params["_figures"] = figs
    return params


def _assemble(res):
    keys = sorted({k for r in res for k in r if not k.startswith("_")})
    out = {}
    for k in keys:
        vals = [r.get(k, np.nan) for r in res]
        if k in ("selected_model_type", "advice", "run_dir"):
            arr = np.empty(len(vals), dtype=object)  # element-wise: equal-length lists must stay lists
            for i, v in enumerate(vals):
                arr[i] = v
            out[k] = arr
        else:
            out[k] = np.array(vals, dtype=float)
    return out


def summary_table(params):
    """The fit results as a table (one row per resonator)."""
    rows = []
    for i in range(len(params["freqs"])):
        g = lambda k: params[k][i] if k in params else np.nan
        geo = {}
        if "pitch" in params:
            geo = {"Gap (um)": g("pitch"), "Centre width (um)": g("pin_um"), "Zr (Ohm)": g("Zr"), "p_SM": g("p_sm"),
                   "tan delta_SM": g("tan_delta_sm")}
        rows.append({"Frequency (MHz)": g("freqs") / 1e6, **geo, "Q_TLS,0": g("qtls0"),
                     "Q_TLS,0 error (%)": 100 * g("qtls0_err") / g("qtls0") if g("qtls0") else np.nan,
                     "n_c": g("nc") if "nc" in params else np.nan, "beta": g("beta") if "beta" in params else np.nan,
                     "Q_hi": g("qi_hi"), "Q_other": g("qother"), "|Qc|": g("qc"), "Lowest photon number": g("nn_min"),
                     "Plateau": g("plateau"), "Model": g("selected_model_type"),
                     "Reduced chi2": g("reduced_chi_square"), "Reduced chi2, one bath": g("redchi_single"),
                     "Reduced chi2, two baths": g("redchi_two_bath"),
                     "Flags": "; ".join(g("advice")) if isinstance(g("advice"), list) else ""})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- figures
def _grid(n, ncols=None):
    ncols = ncols or (2 if n in (2, 4) else min(3, n))
    nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), squeeze=False)
    fig.subplots_adjust(wspace=0.35, hspace=0.42)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    return fig, axs.ravel()[:n]


def _short(advice):
    """In-panel form of an advice line."""
    if "not constrained" in advice:
        return None  # already in the panel's Q_TLS,0 line
    for key, short in (("plateau", "Not on the TLS plateau"), ("Q_other", "$Q_{other}$: lower limit"),
                       ("two baths", "Two baths not resolved"), ("distorted", "Distorted above {}")):
        if key in advice:
            if "{}" in short:
                return short.format(advice.split("above ")[1].split(" ")[0] + " photons")
            return short
    return advice


def _note(ax, text):
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.85))


def _fig_qi(panels, use_gamma, show_all, wide, ncols):
    fig, axs = _grid(len(panels), ncols)
    for ax, (rec, g, mask, fr, temp) in zip(axs, panels):
        n, qi, qe = (g[c].to_numpy(float) for c in ("photon_number", "q_internal", "q_internal_err"))
        y, ye = (1 / qi, qe / qi ** 2) if use_gamma else (qi, qe)
        ax.errorbar(n[mask], y[mask], yerr=ye[mask], fmt="o", ms=5, color="C0", label="Fitted points")
        if show_all and (~mask).any():
            ax.plot(n[~mask], y[~mask], "o", ms=5, mfc="none", color="0.5", label="Excluded points")
        txt = f"{fr:.1f} MHz"
        if rec["fit_success"]:
            func, names = _model(rec["selected_model_type"])
            p = [rec[k.lower()] for k in names]
            lo, hi = (n[mask].min() / 10, n[mask].max() * 10) if wide else (n[mask].min(), n[mask].max())
            nn = np.logspace(np.log10(lo), np.log10(hi), 300)
            m = func(nn, fr, temp, *p)
            ax.plot(nn, 1 / m if use_gamma else m, "-", color="C1", lw=1.8, label="TLS model")
            kind = "One bath" if rec["selected_model_type"] == "single" else "Two baths"
            if rec["qtls0_err"] <= rec["qtls0"]:
                txt += f"\n{kind}: $Q_{{TLS,0}}$ {rec['qtls0']:.2g} ± {100 * rec['qtls0_err'] / rec['qtls0']:.0f} %"
            else:
                txt += f"\n{kind}: $Q_{{TLS,0}}$ not constrained"
            if rec["selected_model_type"] == "single":
                txt += f"\n$n_c$ {rec['nc']:.2g}, β {rec['beta']:.2f}"
            else:
                txt += f"\n$n_c$ {rec['nc1']:.2g} and {rec['nc2']:.2g}"
            notes = [s for s in (_short(a) for a in rec["advice"]) if s]
            if notes:
                txt += "\n" + "\n".join(notes)
        else:
            txt += "\nNo fit"
        _note(ax, txt)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Photon number")
        ax.set_ylabel("Internal loss, 1/Qi" if use_gamma else "Internal quality factor")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    return fig


def _fig_grid(panels, ncols, panel, ylabel):
    fig, axs = _grid(len(panels), ncols)
    for ax, (rec, g, mask, fr, temp) in zip(axs, panels):
        panel(ax, g, mask)
        _note(ax, f"{fr:.1f} MHz")
        ax.set_xscale("log")
        ax.set_xlabel("Photon number"); ax.set_ylabel(ylabel)
    handles, labels = [], []
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    if handles:
        axs[-1].legend(handles, labels, loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    return fig


def _panel_freq(ax, g, mask):
    n, f = g["photon_number"].to_numpy(float), g["frequency_MHz"].to_numpy(float)
    ref = f[mask][np.argmin(n[mask])] if mask.any() else f[np.argmin(n)]
    ax.plot(n[mask], 1e3 * (f[mask] - ref), "o-", ms=4, color="C0", label="Fitted points")
    if (~mask).any():
        ax.plot(n[~mask], 1e3 * (f[~mask] - ref), "o", ms=4, mfc="none", color="0.5", label="Excluded points")


def _panel_err(ax, g, mask):
    n = g["photon_number"].to_numpy(float)
    rel = (g["q_internal_err"] / g["q_internal"]).to_numpy(float)
    ax.plot(n, rel, "o-", ms=4, color="C0", label="Achieved")
    if "qi_rel_err_predicted" in g:
        pr = g["qi_rel_err_predicted"].to_numpy(float)
        ok = np.isfinite(pr)
        ax.plot(n[ok], pr[ok], "s--", ms=3, color="C1", label="Predicted (averaging plan)")
    for e in (0.02, 0.024, 0.03):
        ax.axhline(e, color="0.6", ls=":", lw=1)
    ax.plot([], [], ":", color="0.6", label="Error targets 2, 2.4, 3 %")
    ax.set_yscale("log")


def _panel_resid(ax, g, mask):
    n = g["photon_number"].to_numpy(float)
    if "resid_near" in g and "resid_far" in g:
        r = (g["resid_near"] / g["resid_far"]).to_numpy(float)
        ax.plot(n, r, "o-", ms=4, color="C0", label="Locked fits")
    ax.axhline(1, color="0.6", ls=":", lw=1)
    ax.axhline(2, color="C3", ls="--", lw=1, label="Up-probe distortion limit")


def plot_raw(df, ncols=None):
    """Qi against photon number for every resonator in df, no fits (resonator_helpers.plot_raw)."""
    ids = list(dict.fromkeys(df["resonator_id"]))
    fig, axs = _grid(len(ids), ncols)
    for ax, rid in zip(axs, ids):
        g = df[df["resonator_id"] == rid]
        for ph, mk in (("A", "s"), ("B", "^"), ("C", "o")):
            h = g[g["phase"] == ph]
            if len(h):
                ax.errorbar(h["photon_number"], h["q_internal"], yerr=h["q_internal_err"], fmt=mk, ms=5,
                            label={"A": "Phase A (lock)", "B": "Up-probe", "C": "Down-sweep"}[ph])
        _note(ax, f"{np.median(g['frequency_MHz']):.1f} MHz")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Photon number"); ax.set_ylabel("Internal quality factor")
    handles, labels = [], []
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    axs[-1].legend(handles, labels, loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    return fig


def plot_all_runs(expt_path, tol_mhz=0.3, complete_only=False, ncols=None):
    """Every run of every resonator of a chip overlaid, one panel per resonator (combine_all_resonator_data.plot_all_data):
    compares repeated sweeps of one line."""
    runs = find_runs(expt_path, tol_mhz=tol_mhz, complete_only=complete_only, latest=False)
    groups = []
    for r in runs:
        for gr in groups:
            if abs(gr[0]["freq_mhz"] - r["freq_mhz"]) < tol_mhz:
                gr.append(r); break
        else:
            groups.append([r])
    fig, axs = _grid(len(groups), ncols)
    for ax, gr in zip(axs, groups):
        for r in sorted(gr, key=lambda r: r["stamp"]):
            d = load_runs([r])
            if not len(d):
                continue
            t = f"{r['stamp'][4:6]}-{r['stamp'][6:8]} {r['stamp'][9:11]}:{r['stamp'][11:13]}"
            ax.errorbar(d["photon_number"], d["q_internal"], yerr=d["q_internal_err"], fmt="o-", ms=4, lw=0.8,
                        label=f"Run {t}, stop: {str(r['stop_reason']).replace('_', ' ')}")
        _note(ax, f"{gr[0]['freq_mhz']:.1f} MHz")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Photon number"); ax.set_ylabel("Internal quality factor")
        ax.legend(loc="lower right", fontsize=7)  # Qi rises with n: the lower right is free of data
    return fig


def plot_res_pars(params_list, labels, use_qhi=True, throw_out_outliers=False, save_dir=None, name=None, xval="freq"):
    """Chip summary (res_pars_plots.plot_res_pars): |Qc|, Q_TLS,0, Q_hi (or Q_other), n_c, beta and the lowest photon
    number reached, one series per params dict, against frequency (xval='freq') or gap width (xval='pitch', needs
    add_geometry). Hollow markers: the lowest point is not on the TLS plateau, so Q_TLS,0 is an extrapolation."""
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    fig.subplots_adjust(wspace=0.35, hspace=0.35)
    axs = axs.ravel()
    panels = [("qc", None, r"Coupling quality factor $|Q_c|$", True),
              ("qtls0", "qtls0_err", r"$Q_{TLS,0}$", True),
              (("qi_hi", None, r"Highest fitted $Q_i$", True) if use_qhi
               else ("qother", "qother_err", r"$Q_{other}$", True)),
              ("nc", "nc_err", "Critical photon number", True),
              ("beta", "beta_err", "Saturation exponent β", False),
              ("nn_min", None, "Lowest photon number", True)]
    for j, (p, lab) in enumerate(zip(params_list, labels)):
        x = np.asarray(p["pitch"], float) if xval == "pitch" else np.asarray(p["freqs"], float) / 1e9
        on = np.asarray(p.get("plateau", np.ones(len(x))), float) >= 0.83
        con = _constrained(p)
        for ax, (k, ek, ylab, logy) in zip(axs, panels):
            if k not in p:
                continue
            y = np.asarray(p[k], float)
            e = np.asarray(p[ek], float) if ek and ek in p else None
            keep = np.isfinite(y) & (con if k in ("qtls0", "nc", "beta") else True)
            if throw_out_outliers and keep.any():
                keep &= np.abs(y) < 10 * np.nanmedian(np.abs(y))
            for sel, filled in ((keep & on, True), (keep & ~on, False)):
                if sel.any():
                    ax.errorbar(x[sel], y[sel], yerr=None if e is None else e[sel], fmt="o", ms=7, color=f"C{j}",
                                mfc=f"C{j}" if filled else "none", label=lab if filled or not (keep & on).any() else None)
            ax.set_ylabel(ylab)
            if logy:
                ax.set_yscale("log")
    gaps_all = np.concatenate([np.asarray(p["pitch"], float) for p in params_list if "pitch" in p] or [np.array([])])
    for ax in axs:
        if xval == "pitch":
            _gap_axis(ax, gaps_all); ax.set_xlabel("Gap width (µm)")
        else:
            ax.set_xlabel("Frequency (GHz)")
    handles, labs = axs[1].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="none", color="0.4"))
    labs.append("Lowest point not on the plateau")
    axs[2].legend(handles, labs, loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{name or 'power_sweep'}_summary.png"), dpi=150, bbox_inches="tight")
    return fig


def _sci(v, e):
    """(4.6 +- 0.2) x 10^-4 in mathtext."""
    if not (np.isfinite(v) and np.isfinite(e)) or v == 0:
        return f"{v:.2g}"
    ex = int(np.floor(np.log10(abs(v))))
    return rf"$({v / 10 ** ex:.2f} \pm {e / 10 ** ex:.2f})\times10^{{{ex}}}$"


def _gap_axis(ax, gaps, min_sep_dex=0.1):
    """Log gap axis labelled at the gaps themselves. A label within min_sep_dex decades of the last label on the first
    row goes on a second row (25 and 30 um would run together)."""
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    g = sorted({float(x) for x in gaps if np.isfinite(x)})
    labels, last = [], None
    for x in g:
        low = last is not None and np.log10(x / last) < min_sep_dex
        labels.append(("\n" if low else "") + f"{x:g}")
        last = last if low else x
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(g))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if g:
        ax.set_xlim(g[0] / 1.3, g[-1] * 1.3)


def plot_participation(params_list, labels, save_dir=None, name=None, min_plateau=0.83):
    """TLS loss against geometry (needs add_geometry before fit_qi): Q_TLS,0 against gap width; 1/Q_TLS,0 against the
    substrate-metal participation p_SM, with weighted line fits through zero (slope = tan delta_SM if that interface
    dominates) and with an intercept (loss that does not scale with p_SM); and tan delta_SM = 1/(p_SM Q_TLS,0) per
    resonator. Lines whose lowest point is not on the TLS plateau (plateau < min_plateau) are hollow and left out of
    the fits. Returns (fig, fits) with fits[label] = dict(tan_delta, tan_delta_err, slope, intercept, ...)."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    fig.subplots_adjust(wspace=0.35)
    fits = {}
    for j, (p, lab) in enumerate(zip(params_list, labels)):
        if "p_sm" not in p:
            continue
        gap, ps = np.asarray(p["pitch"], float), np.asarray(p["p_sm"], float)
        q, qe = np.asarray(p["qtls0"], float), np.asarray(p["qtls0_err"], float)
        td, tde = np.asarray(p["tan_delta_sm"], float), np.asarray(p["tan_delta_sm_err"], float)
        con = _constrained(p)
        on = ((np.asarray(p.get("plateau", np.ones(len(q))), float) >= min_plateau) & np.isfinite(q) & np.isfinite(ps)
              & con)
        loss, losse = 1 / q, qe / q ** 2
        for sel, filled in ((on, True), (~on & np.isfinite(q) & con, False)):
            if not sel.any():
                continue
            kw = dict(fmt="o", ms=7, color=f"C{j}", mfc=f"C{j}" if filled else "none")
            lab_j = lab if filled else None
            axs[0].errorbar(gap[sel], q[sel], yerr=qe[sel], label=lab_j, **kw)
            axs[1].errorbar(ps[sel], loss[sel], yerr=losse[sel], **kw)
            axs[2].errorbar(gap[sel], td[sel], yerr=tde[sel], **kw)
        if on.sum() >= 2:
            w = 1 / losse[on] ** 2
            s0, s0e, chi = _through_zero(ps[on], loss[on], losse[on])
            fit = {"tan_delta": s0, "tan_delta_err": s0e, "n_lines": int(on.sum()), "redchi_through_zero": chi}
            xx = np.linspace(0, ps[np.isfinite(ps)].max() * 1.1, 50)
            axs[1].plot(xx, s0 * xx, "--", color=f"C{j}", lw=1.2,
                        label=f"{lab}, fit through zero: tan δ$_{{SM}}$ {_sci(s0, s0e)}")
            if on.sum() >= 3:
                A = np.vstack([ps[on], np.ones(on.sum())]).T
                cov = np.linalg.inv(A.T @ (A * w[:, None]))
                sl, ic = cov @ (A.T @ (w * loss[on]))
                chi2 = float(np.sum(w * (loss[on] - A @ np.array([sl, ic])) ** 2) / max(1, on.sum() - 2))
                e = np.sqrt(np.diag(cov) * max(1.0, chi2))
                fit.update({"slope": float(sl), "slope_err": float(e[0]), "intercept": float(ic),
                            "intercept_err": float(e[1])})
                axs[1].plot(xx, sl * xx + ic, ":", color=f"C{j}", lw=1.2,
                            label=f"{lab}, fit with offset: offset {_sci(ic, e[1])}")
            fits[lab] = fit
    all_gaps = np.concatenate([np.asarray(p["pitch"], float) for p in params_list if "pitch" in p] or [np.array([])])
    axs[0].set_yscale("log"); _gap_axis(axs[0], all_gaps)
    axs[0].set_xlabel("Gap width (µm)"); axs[0].set_ylabel(r"$Q_{TLS,0}$")
    axs[1].set_xlabel("Substrate-metal participation"); axs[1].set_ylabel(r"TLS loss, 1/$Q_{TLS,0}$")
    axs[1].set_xlim(left=0); axs[1].set_ylim(bottom=0)
    axs[2].set_yscale("log"); _gap_axis(axs[2], all_gaps)
    axs[2].set_xlabel("Gap width (µm)"); axs[2].set_ylabel(r"Loss tangent, tan δ$_{SM}$")
    h0, l0 = axs[0].get_legend_handles_labels()
    h1, l1 = axs[1].get_legend_handles_labels()
    h = h0 + h1 + [plt.Line2D([], [], marker="o", ls="", mfc="none", color="0.4")]
    l = l0 + l1 + ["Lowest point not on the plateau (not fitted)"]
    axs[2].legend(h, l, loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{name or 'power_sweep'}_participation.png"), dpi=150, bbox_inches="tight")
    return fig, fits


def plot_qi_overlay(df, params=None):
    """Every resonator of a chip on one axes, Qi against photon number, coloured by gap (or frequency), with the TLS
    fits from params if given."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ids = list(dict.fromkeys(df["resonator_id"]))
    order = sorted(ids, key=lambda r: df.loc[df["resonator_id"] == r, "pitch"].iloc[0] if "pitch" in df else r)
    for j, rid in enumerate(order):
        g = df[df["resonator_id"] == rid]
        f = float(np.median(g["frequency_MHz"]))
        lab = (f"Gap {g['pitch'].iloc[0]:g} µm ({f:.1f} MHz)" if "pitch" in g and np.isfinite(g["pitch"].iloc[0])
               else f"{f:.1f} MHz")
        ax.errorbar(g["photon_number"], g["q_internal"], yerr=g["q_internal_err"], fmt="o", ms=5, color=f"C{j}",
                    label=lab)
        if params is not None:
            k = int(np.argmin(np.abs(np.asarray(params["freqs"], float) / 1e6 - f)))
            if params["fit_success"][k] and params["selected_model_type"][k]:
                func, names = _model(params["selected_model_type"][k])
                pp = [params[n.lower()][k] for n in names]
                nn = np.logspace(np.log10(g["photon_number"].min() / 10), np.log10(g["photon_number"].max() * 10), 300)
                ax.plot(nn, func(nn, f, float(g["temp"].iloc[0]), *pp), "-", color=f"C{j}", lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Photon number"); ax.set_ylabel("Internal quality factor")
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    return fig


def _res_label(g):
    f = float(np.median(g["frequency_MHz"]))
    if "pitch" in g and np.isfinite(g["pitch"].iloc[0]):
        return f"{f:.1f} MHz, gap {g['pitch'].iloc[0]:g} µm"
    return f"{f:.1f} MHz"


def _fit_curve(params, f0, g):
    """(n, Qi) of params' TLS fit for the resonator at f0 MHz, or None."""
    if params is None:
        return None
    k = int(np.argmin(np.abs(np.asarray(params["freqs"], float) / 1e6 - f0)))
    if abs(params["freqs"][k] / 1e6 - f0) > 1.0 or not params["fit_success"][k] or not params["selected_model_type"][k]:
        return None
    func, names = _model(params["selected_model_type"][k])
    pp = [params[n.lower()][k] for n in names]
    nn = np.logspace(np.log10(g["photon_number"].min() / 3), np.log10(g["photon_number"].max() * 3), 300)
    return nn, func(nn, f0, float(g["temp"].iloc[0]), *pp)


def plot_qi_all(dfs, labels, params_list=None, per_chip=False, save_dir=None, name=None,
                markers=("o", "s", "^", "D", "v", "P", "X", "<")):
    """The power sweeps of every resonator of several chips together, Qi against photon number. per_chip=False: one
    axes, colour = chip, marker = resonator, each chip's TLS fits in its colour. per_chip=True: one panel per chip
    with its resonators overlaid (colour = resonator). params_list (one fit per chip, from fit_qi) adds the fits."""
    params_list = params_list or [None] * len(dfs)
    if per_chip:
        fig, axs = _grid(len(dfs))
    else:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        axs = [ax] * len(dfs)
    for j, (df, lab, p, ax) in enumerate(zip(dfs, labels, params_list, axs)):
        ids = sorted(dict.fromkeys(df["resonator_id"]),
                     key=lambda r: float(np.median(df.loc[df["resonator_id"] == r, "frequency_MHz"])))
        for k, rid in enumerate(ids):
            g = df[df["resonator_id"] == rid]
            f0 = float(np.median(g["frequency_MHz"]))
            color = f"C{k}" if per_chip else f"C{j}"
            ax.errorbar(g["photon_number"], g["q_internal"], yerr=g["q_internal_err"], fmt=markers[k % len(markers)],
                        ms=5, color=color, mfc=color if per_chip or k % 2 == 0 else "none",
                        label=_res_label(g) if per_chip else f"{lab}, {_res_label(g)}")
            c = _fit_curve(p, f0, g)
            if c is not None:
                ax.plot(*c, "-", color=color, lw=1.0, alpha=0.8)
        if per_chip:
            _note(ax, lab)
    for ax in (axs if per_chip else axs[:1]):
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Photon number"); ax.set_ylabel("Internal quality factor")
        if per_chip:
            ax.legend(loc="lower right", fontsize=7)  # Qi rises with n: the lower right is free of data
    if not per_chip:
        h, l = axs[0].get_legend_handles_labels()
        if any(p is not None for p in params_list):
            h.append(plt.Line2D([], [], color="0.3", lw=1.0)); l.append("TLS fits (chip colour)")
        axs[0].legend(h, l, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{name or 'power_sweep'}_qi_all{'_per_chip' if per_chip else ''}.png"),
                    dpi=150, bbox_inches="tight")
    return fig


def plot_qi_by_gap(dfs, labels, params_list=None, assumed_labels=(), save_dir=None, name=None,
                   markers=("o", "s", "^", "D", "v", "P")):
    """One panel per gap width (needs add_geometry on every data set): the power sweeps of the resonators with that
    gap from all chips side by side, colour = chip (as plot_qi_all), with their TLS fits. Chips in assumed_labels
    have gaps taken from the design order, not measured: their legend entries say so."""
    params_list = params_list or [None] * len(dfs)
    allg = sorted({float(x) for df in dfs if "pitch" in df for x in df["pitch"].dropna().unique()})
    if not allg:
        raise ValueError("no gaps: run add_geometry on the data sets first")
    fig, axs = _grid(len(allg))
    n_entries = 1
    for ax, gap in zip(axs, allg):
        for j, (df, lab, p) in enumerate(zip(dfs, labels, params_list)):
            if "pitch" not in df:
                continue
            sel = df[np.isclose(df["pitch"], gap)]
            for k, rid in enumerate(dict.fromkeys(sel["resonator_id"])):
                g = sel[sel["resonator_id"] == rid]
                f0 = float(np.median(g["frequency_MHz"]))
                tag = " (gap assumed)" if lab in assumed_labels else ""
                ax.errorbar(g["photon_number"], g["q_internal"], yerr=g["q_internal_err"], fmt=markers[j % len(markers)],
                            ms=5, color=f"C{j}", label=f"{lab}, {f0:.1f} MHz{tag}")
                c = _fit_curve(p, f0, g)
                if c is not None:
                    ax.plot(*c, "-", color=f"C{j}", lw=1.0, alpha=0.8)
        _note(ax, f"Gap {gap:g} µm")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Photon number"); ax.set_ylabel("Internal quality factor")
        h, l = ax.get_legend_handles_labels()
        n_entries = max(n_entries, len(l))
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=7, frameon=False)  # below the panel, off the data
    fig.subplots_adjust(hspace=0.5 + 0.09 * n_entries)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{name or 'power_sweep'}_qi_by_gap.png"), dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------------------------- Notion database
# Port of the "Compare this chip against everything on Notion" cell of resonators_complete's
# fitting/analyze_resonator_chip_S130.ipynb (branch jsun-Bf1) and the helpers it uses (dbs/resonator_plotting.py:
# filter_chips, fit_loss_tangent, add_gap_lines). The databases are read with resonators_complete's own
# dbs/notion_utils.py, run in its environment (notion2pandas is not installed here), and cached as JSON.
RC_REPO = r"C:\Users\Jiayi\Documents\Github\resonators_complete"
RC_PYTHON = r"C:\Users\Jiayi\miniconda3\envs\resonator\python.exe"


def _flat(v):
    """Notion multi-select / relation values come back as lists: one element -> the element, more -> joined."""
    if isinstance(v, list):
        return v[0] if len(v) == 1 else (", ".join(map(str, v)) if v else None)
    return v


def load_notion_db(cache_dir, refresh=False, max_age_h=24.0, recompute_pms=True, rc_repo=RC_REPO, rc_python=RC_PYTHON):
    """(resonators, chips): the resonators_complete Notion databases, read only (never written). Fetched with its
    notion_utils (get_notion_db, get_chips_db, clean_up_df) in its own environment when the cache in cache_dir is
    missing, older than max_age_h or refresh=True. recompute_pms recomputes every row's P_ms from its centre width and
    gap with the current constants (p_sm): the stored values were made with eps_Si = 11.7 and sit 2.4 % above the
    current 11.45, which resonators_complete's own gap lines already use."""
    import subprocess, time
    cache_dir = str(cache_dir)
    rp, cp = os.path.join(cache_dir, "notion_resonators.json"), os.path.join(cache_dir, "notion_chips.json")
    have = os.path.exists(rp) and os.path.exists(cp)
    if refresh or not have or (time.time() - os.path.getmtime(rp)) / 3600 > max_age_h:
        os.makedirs(cache_dir, exist_ok=True)
        code = ("import sys; sys.path.insert(0, r'%s'); "
                "from notion_utils import get_notion_db, get_chips_db, clean_up_df; "
                "clean_up_df(get_notion_db()).to_json(r'%s', orient='records', default_handler=str); "
                "clean_up_df(get_chips_db()).to_json(r'%s', orient='records', default_handler=str)"
                % (os.path.join(rc_repo, "dbs"), rp, cp))
        r = subprocess.run([rc_python, "-c", code], capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            if not have:
                raise RuntimeError("Notion fetch failed: " + r.stderr[-1500:])
            print("Notion fetch failed, using the cache from", time.ctime(os.path.getmtime(rp)))
    res = pd.read_json(rp, orient="records").map(_flat)
    chips = pd.read_json(cp, orient="records").map(_flat)
    chips["Date_Extracted"] = pd.to_datetime(
        chips["Date"].map(lambda d: d.get("start") if isinstance(d, dict) else None), errors="coerce")
    if recompute_pms:
        sub = res["Resonator Chips"].map(dict(zip(chips["PageID"], chips["Substrate"])))
        res["P_ms_stored"] = res["P_ms"]
        res["P_ms"] = [p_sm(float(pn), float(gp), "Sapphire" if s == "Sapphire" else "Silicon")
                       if np.isfinite(pn) and np.isfinite(gp) and gp > 0 and pn > 0 else np.nan
                       for pn, gp, s in zip(pd.to_numeric(res["Pin (um)"], errors="coerce"),
                                            pd.to_numeric(res["Gap (um)"], errors="coerce"), sub)]
    return res, chips


def notion_rows_from_params(params, name, page_id=None):
    """Resonator rows in the Notion database's columns (as res_database.make_chip_df) from a fit_qi result made after
    add_geometry: Gap (um), Pin (um), P_ms, QTLS0 (1e6), QTLS0 err (1e6), Q_Hi, Qother (1e6), Qc (1e6), Freq (GHz), with
    the plateau kept so lines that did not reach it can be left out of the tan delta fit."""
    n = len(params["freqs"])
    g = lambda k: np.asarray(params[k], float) if k in params else np.full(n, np.nan)
    con = _constrained(params)  # an unconstrained Q_TLS,0 is not drawn
    return pd.DataFrame({"Freq (GHz)": g("freqs") / 1e9, "Gap (um)": g("pitch"), "Pin (um)": g("pin_um"),
                         "P_ms": g("p_sm"), "QTLS0 (1e6)": np.where(con, g("qtls0"), np.nan) / 1e6,
                         "QTLS0 err (1e6)": np.where(con, g("qtls0_err"), np.nan) / 1e6,
                         "Q_Hi": g("qi_hi") / 1e6, "Qother (1e6)": g("qother") / 1e6, "Qc (1e6)": g("qc") / 1e6,
                         "Plateau": g("plateau"), "Resonator Chips": page_id or f"local::{name}", "Name": name})


def fit_tan_delta(q, q_err, pms):
    """resonators_complete's fit_loss_tangent: weighted fit of log10 Q = -log10 P_ms + b (slope fixed at -1,
    absolute errors), tan delta = 10^-b. Returns (tan delta, its error, number of lines)."""
    q, q_err, pms = (np.asarray(v, float) for v in (q, q_err, pms))
    ok = np.isfinite(q) & np.isfinite(q_err) & np.isfinite(pms) & (q > 0) & (q_err > 0) & (pms > 0)
    if ok.sum() < 2:
        return np.nan, np.nan, int(ok.sum())
    y, s = np.log10(q[ok]) + np.log10(pms[ok]), q_err[ok] / q[ok] / np.log(10)
    w = 1 / s ** 2
    b, be = float(np.sum(w * y) / np.sum(w)), float(1 / np.sqrt(np.sum(w)))
    td = 10 ** (-b)
    return td, td * np.log(10) * be, int(ok.sum())


def plot_notion_compare(res_db, chips_db, local=None, highlight=(), substrate=None, metal=None, device_type=None,
                        tand_ref=(5e-4, 1e-3, 2e-3), fit_tand=True, gap_lines=True,
                        gap_sizes=(2, 5, 10, 20, 50, 65, 100), gap_substrate="Silicon", q_at_gap=65, min_plateau=0.83,
                        legend_pieces=("Substrate", "Metal", "Deposition", "Surface Prep", "Post clean"),
                        save_dir=None, name=None):
    """Every chip of the Notion resonator database against substrate-metal participation P_ms: Q_TLS,0 (top) and the
    highest fitted Qi (bottom), grey, with the highlighted chips in colour. local = {label: rows from
    notion_rows_from_params} adds chips that are not (yet) on Notion, always highlighted; a local label equal to a
    Notion chip Name replaces that chip's rows. Per highlighted chip: the fitted tan delta line (fit_tan_delta; lines
    of local chips with plateau < min_plateau are drawn hollow and left out) and the Q_TLS,0 it predicts at q_at_gap,
    the gap (um) of a 50 Ohm CPW on gap_substrate standing in for the qubit. Dashed grey: constant-tan delta lines
    (tand_ref); blue: P_ms of 50 Ohm CPW gaps (gap_sizes). Returns (fig, table)."""
    local = dict(local or {})
    res = res_db.copy()
    chips = chips_db.copy()
    for lab, rows in local.items():
        rows = rows.copy()
        hit = chips[chips["Name"] == lab]
        pid = hit["PageID"].iloc[0] if len(hit) else f"local::{lab}"
        res = res[res["Resonator Chips"] != pid]
        rows["Resonator Chips"] = pid
        res = pd.concat([res, rows], ignore_index=True)
        if not len(hit):
            chips = pd.concat([chips, pd.DataFrame([{"Name": lab, "PageID": pid, "Substrate": "", "Metal": ""}])],
                              ignore_index=True)
    sel = chips.copy()
    for col, v in (("Substrate", substrate), ("Metal", metal), ("Device Type", device_type)):
        if v is not None:
            sel = sel[sel[col].isin([v] if isinstance(v, str) else list(v))
                      | sel["PageID"].astype(str).str.startswith("local::")]
    hl = list(dict.fromkeys(list(local) + list(highlight)))
    missing = [h for h in hl if h not in set(sel["Name"])]
    if missing:
        print("not in the chip database (after filters):", missing)
    fig, axs = plt.subplots(2, 1, figsize=(8.5, 8.5), sharex=True)
    fig.subplots_adjust(hspace=0.08)
    colors = {h: f"C{k}" for k, h in enumerate(hl)}
    rows_out = []
    for _, chip in sel.iterrows():
        d = res[res["Resonator Chips"] == chip["PageID"]].copy()
        d = d[np.isfinite(pd.to_numeric(d["P_ms"], errors="coerce"))].sort_values("P_ms")
        if d.empty:
            continue
        x = d["P_ms"].to_numpy(float)
        q, qe, qh = (pd.to_numeric(d[c], errors="coerce").to_numpy(float) * 1e6
                     for c in ("QTLS0 (1e6)", "QTLS0 err (1e6)", "Q_Hi"))
        nm = chip["Name"]
        if nm not in colors:
            axs[0].plot(x, q, "o-", color="0.78", lw=0.8, ms=2.5, zorder=1)
            axs[1].plot(x, qh, "o-", color="0.78", lw=0.8, ms=2.5, zorder=1)
            continue
        col = colors[nm]
        meta = ", ".join(str(chip[p]) for p in legend_pieces if p in chip and isinstance(chip[p], str) and chip[p])
        lab = f"{nm}: {meta}" if meta else nm
        lab = lab if len(lab) <= 95 else lab[:92] + "..."
        pl = pd.to_numeric(d["Plateau"], errors="coerce").to_numpy(float) if "Plateau" in d else np.full(len(d), np.nan)
        on = np.isnan(pl) | (pl >= min_plateau)  # Notion rows carry no plateau: all fitted
        axs[0].plot(x, q, "-", color=col, lw=1.6, zorder=5)
        axs[0].errorbar(x[on], q[on], yerr=qe[on], fmt="o", ms=5, color=col, zorder=6, label=lab)
        if (~on).any():
            axs[0].errorbar(x[~on], q[~on], yerr=qe[~on], fmt="o", ms=5, color=col, mfc="none", zorder=6)
        axs[1].plot(x, qh, "o-", color=col, lw=1.6, ms=5, zorder=5)
        row = {"Chip": nm, "Lines": int(len(d)), "Lines fitted": int(on.sum())}
        if fit_tand:
            td, tde, nfit = fit_tan_delta(q[on], qe[on], x[on])
            row.update({"tan delta_SM": td, "tan delta_SM error": tde, "Lines fitted": nfit})
            if np.isfinite(td):
                xx = np.logspace(-4.4, -2.2, 60)
                axs[0].plot(xx, 1 / (td * xx), "-", color=col, lw=1.0, alpha=0.9, zorder=4)
                if q_at_gap is not None:
                    pg = p_sm(gap_to_pin(q_at_gap, gap_substrate), q_at_gap, gap_substrate)
                    qg = 1 / (td * pg)
                    row.update({f"P_ms at {q_at_gap:g} um": pg, f"Q_TLS,0 at {q_at_gap:g} um": qg,
                                f"Q_TLS,0 at {q_at_gap:g} um error": qg * tde / td})
                    axs[0].plot(pg, qg, "*", ms=12, color=col, mec="k", mew=0.6, zorder=8)
        rows_out.append(row)
    xlo, xhi = 7e-5, 5e-3
    for td in tand_ref:  # constant loss tangent: Q = 1 / (P_ms tan delta)
        xx = np.logspace(np.log10(xlo), np.log10(xhi), 50)
        axs[0].plot(xx, 1 / (td * xx), "--", color="0.45", lw=1.0, zorder=2)
        axs[0].text(xlo * 1.15, 1 / (td * xlo * 1.15) * 0.75, f"tan δ {td:.1e}", color="0.35", fontsize=7, zorder=3)
    if gap_lines:
        for gp in gap_sizes:
            pg = p_sm(gap_to_pin(gp, gap_substrate), gp, gap_substrate)
            for ax in axs:
                ax.axvline(pg, color="#3778bf", ls="--", lw=0.6, zorder=0)
            axs[1].text(pg * 1.04, 0.03, f"{gp:g} µm", rotation=90, color="#3778bf", fontsize=7,
                        transform=axs[1].get_xaxis_transform(), va="bottom")
    for ax in axs:
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(xlo, xhi)
        ax.tick_params(labelbottom=True)
    axs[0].set_ylabel(r"$Q_{TLS,0}$")
    axs[1].set_ylabel(r"Highest fitted $Q_i$")
    axs[1].set_xlabel(f"Substrate-metal participation (gap labels: 50 Ω CPW on {gap_substrate.lower()})")
    h, l = axs[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="0.78", marker="o", ms=2.5, lw=0.8),
          plt.Line2D([], [], ls="", marker="*", ms=10, color="0.4", mec="k")]
    l += ["Other chips on Notion", f"$Q_{{TLS,0}}$ on the fitted line at a {q_at_gap:g} µm gap"]
    if any(not r.get("Lines fitted", 0) == r.get("Lines", 0) for r in rows_out):
        h.append(plt.Line2D([], [], ls="", marker="o", mfc="none", color="0.4")); l.append("Not on the TLS plateau (not fitted)")
    axs[0].legend(h, l, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7)
    table = pd.DataFrame(rows_out)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{name or 'notion'}_all_chips.png"), dpi=150, bbox_inches="tight")
    return fig, table


# ---------------------------------------------------------------------------------------------- saving
def save_params(params, path):
    """Fit results to JSON (figures dropped)."""
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in params.items() if not k.startswith("_")}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def load_params(path):
    with open(path) as f:
        p = json.load(f)
    return {k: (np.array(v, dtype=object if k in ("selected_model_type", "advice", "run_dir") else float)
                if isinstance(v, list) else v) for k, v in p.items()}
