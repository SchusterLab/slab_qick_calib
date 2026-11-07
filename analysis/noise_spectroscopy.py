"""
CPMG noise spectroscopy: turn CPMG T2(N) data into the qubit frequency-noise spectrum.

A CPMG sequence with N pi pulses over total time T is a bandpass filter on the qubit
frequency noise, centred on f0 = N/(2T) (first harmonic of the pulse train). Each
measured decay therefore yields the noise power at one frequency, and a sweep of N maps
the spectrum (Bylander et al., Nat. Phys. 7, 565 (2011); Alvarez & Suter, PRL 107,
230501 (2011)).

Usage
-----
    from slab_qick_calib.analysis.noise_spectroscopy import cpmg_noise_spectrum, find_cpmg_files

    files = find_cpmg_files(expt_path, qi=5, n_last=12)          # or an explicit list of .h5 paths
    res = cpmg_noise_spectrum(files, method="both", save_path="cpmg_spectrum.png")
    res["f0_MHz"], res["S_f"], res["S_f_err"]                    # one point per N (delta-filter estimate)
    res["alpha"]                                                 # S_f ~ f^-alpha power-law exponent
    res["envelope"]                                              # per-N S_f(f) curves from stretched fits
    plot_cpmg_summary(res["runs"], label="L004 Quad1, Q5", save_path="cpmg_summary.png")   # all decays + T2 vs N

Conventions (all times in us, frequencies in MHz, spectra in Hz^2/Hz)
---------------------------------------------------------------------
delta_omega(t) = 2 pi delta_f(t) is the qubit angular-frequency fluctuation. S_w(w) is its
two-sided PSD in rad^2/s and S_f(f) the one-sided PSD of delta_f in Hz^2/Hz, so
S_w = 2 pi^2 S_f. For a sequence with switching function y(t) in [-1, 1] on [0, T] (sign
flips at each pi pulse), y~(w) = int_0^T y(t) e^{iwt} dt and the fringe amplitude decays as
exp(-chi(T) - T/(2 T1)) with

    chi(T) = int_0^inf dw/(2 pi) S_w(w) |y~(w)|^2 = 2 pi^2 int_0^inf df S_f(f) |y~(2 pi f)|^2.

Check: Ramsey with white noise gives Gamma_phi = S_w(0)/2 = pi^2 S_f.

Delta-filter approximation (N >~ 10): |y~|^2 is a comb of peaks at f_k = (2k+1) N/(2T) with
weights 1/(2k+1)^2, so chi(T) ~ (4T/pi^2) sum_k S_w(w_k)/(2k+1)^2. Keeping the first
harmonic only,

    S_f(N/2T) = chi(T) / (8 T)      ->  with an exponential fit:  S_f = (1/T2 - 1/(2 T1)) / 8.

For S_f ~ f^-alpha the higher harmonics contribute a factor c(alpha) = sum_k (2k+1)^-(2+alpha)
(pi^2/8 = 1.23 for white noise, 1.05 for 1/f); `harmonic_correction=True` divides it out.

Finite pulse width: during a pulse of length t_pi the switching function is modelled as a
linear ramp between +1 and -1 (`pulse_model="linear"`), or as an instantaneous flip
(`"ideal"`). The total time T includes the pulses (T = wait + N t_pi), which is also how
`T2Experiment` reports the x axis after adding the pulse time.
"""

import glob
import json
import os
import time

import h5py
import numpy as np
from scipy.optimize import curve_fit

BLUE = "#4053d3"


# ----------------------------------------------------------------------------- loading


def find_cpmg_files(expt_path, qi, n_last=None, since=None, prefix="cpmg"):
    """
    Locate saved CPMG data files for a qubit, sorted by modification time.

    Args:
        expt_path: experiment data root (the folder that contains ``data/``), or the
            ``data`` folder itself
        qi: qubit index
        n_last: keep only the n most recent files
        since: keep only files modified after this time (``time.struct_time``, epoch
            seconds, or a ``"YYYY-MM-DD HH:MM"`` string)
        prefix: file prefix used by T2Experiment for this protocol

    Returns:
        list of absolute paths
    """
    data_dir = expt_path if os.path.basename(os.path.normpath(expt_path)) == "data" else os.path.join(expt_path, "data")
    files = glob.glob(os.path.join(data_dir, f"{prefix}_qubit{qi}_*.h5"))
    files.sort(key=os.path.getmtime)
    if since is not None:
        if isinstance(since, str):
            since = time.mktime(time.strptime(since, "%Y-%m-%d %H:%M"))
        elif isinstance(since, time.struct_time):
            since = time.mktime(since)
        files = [f for f in files if os.path.getmtime(f) > since]
    if n_last is not None:
        files = files[-n_last:]
    return files


def load_cpmg_run(path, qi=None):
    """
    Read one CPMG (or echo) data file written by T2Experiment.

    Returns a dict with the fitted trace, the fit results and the sequence parameters:
    ``N``, ``x_wait`` (swept wait, us), ``x_total`` (wait + N*t_pi, us), ``y`` (fitted
    quadrature), ``best_fit``, ``T2``, ``T2_err``, ``r2``, ``T1_cfg``, ``t_pi``,
    ``ramsey_freq``, ``reps``, ``path``, ``mtime``.
    """
    with h5py.File(path, "r") as f:
        cfg = None
        for v in f.attrs.values():
            if isinstance(v, (str, bytes)):
                try:
                    cfg = json.loads(v)
                    break
                except (ValueError, TypeError):
                    continue
        if cfg is None:
            raise ValueError(f"{path}: no config found in the file attributes")
        data = {k: f[k][()] for k in f.keys()}

    expt = cfg["expt"]
    q = expt["qubit"][0] if qi is None else qi
    pg = cfg["device"]["qubit"]["pulses"]["pi_ge"]
    t_pi = float(pg["sigma"][q] * pg["sigma_inc"][q])
    N = int(expt.get("num_pi", 0))

    i_best = data.get("i_best", b"avgi")
    i_best = i_best.decode() if isinstance(i_best, bytes) else str(i_best)
    best_fit = np.asarray(data["best_fit"], dtype=float)
    cov = np.asarray(data.get("fit_err_" + i_best, np.full((len(best_fit),) * 2, np.nan)), dtype=float)

    x_wait = np.asarray(data["xpts"], dtype=float)
    return dict(
        N=N,
        x_wait=x_wait,
        x_total=x_wait + N * t_pi,
        y=np.asarray(data[i_best], dtype=float),
        i_best=i_best,
        best_fit=best_fit,
        T2=float(best_fit[3]),
        T2_err=float(np.sqrt(cov[3, 3])) if cov.shape == (len(best_fit), len(best_fit)) else np.nan,
        r2=float(np.ravel(data.get("r2", np.nan))[0]),
        T1_cfg=float(cfg["device"]["qubit"]["T1"][q]),
        t_pi=t_pi,
        ramsey_freq=float(expt.get("ramsey_freq", np.nan)),
        reps=int(expt.get("reps", 0)),
        path=path,
        mtime=os.path.getmtime(path),
    )


def load_cpmg_runs(paths, qi=None):
    """Load several files (see `load_cpmg_run`) and sort them by pulse number."""
    runs = [load_cpmg_run(p, qi=qi) for p in paths]
    runs.sort(key=lambda r: (r["N"], r["mtime"]))
    return runs


# ------------------------------------------------------------------ filter functions


def harmonic_factor(alpha, kmax=20000):
    """
    c(alpha) = sum_{k>=0} (2k+1)^-(2+alpha): weight of all odd harmonics of the CPMG
    filter relative to the first one, for a spectrum S_f ~ f^-alpha. c(0) = pi^2/8.
    """
    alpha = max(float(alpha), 0.0)
    k = np.arange(kmax)
    return float(np.sum((2 * k + 1.0) ** (-(2.0 + alpha))))


def switching_function(N, T, t_pi=0.0, pulse_model="linear"):
    """
    Piecewise-linear switching function y(t) of a CPMG sequence as breakpoints.

    Pulses are centred at t_k = (k + 1/2) T/N, k = 0..N-1, so the sequence is
    tau - pi - 2tau - ... - pi - tau with 2tau = T/N - t_pi between pulse edges, matching
    `T2ProgramASM`. N = 0 is a Ramsey sequence (y = 1).

    Returns:
        (t, y): arrays of breakpoint times (us) and values; y is linear between them.
    """
    if N == 0:
        return np.array([0.0, T]), np.array([1.0, 1.0])
    P = T / N
    centers = (np.arange(N) + 0.5) * P
    tp = t_pi if pulse_model == "linear" else 0.0
    if tp >= P:
        raise ValueError(f"pulse length {tp} us exceeds the pulse period {P} us")
    t = [0.0]
    y = [1.0]
    sign = 1.0
    for c in centers:
        if tp > 0:
            t += [c - tp / 2, c + tp / 2]
            y += [sign, -sign]
        else:
            t += [c, c]
            y += [sign, -sign]
        sign = -sign
    t.append(T)
    y.append(sign)
    return np.asarray(t), np.asarray(y)


def filter_function(f, N, T, t_pi=0.0, pulse_model="linear", chunk=256):
    """
    |y~(2 pi f)|^2 of the CPMG switching function, in us^2.

    Args:
        f: frequencies (MHz), array
        N: number of pi pulses (0 = Ramsey, 1 = Hahn echo)
        T: total sequence time (us), including the pulses
        t_pi: pi-pulse length (us), used when pulse_model == "linear"
        pulse_model: "linear" (y ramps through the pulse) or "ideal" (instantaneous flip)

    For a check: N = 0 gives 4 sin^2(wT/2)/w^2 and N = 1 (ideal) gives 16 sin^4(wT/4)/w^2.
    """
    f = np.atleast_1d(np.asarray(f, dtype=float))
    t, y = switching_function(N, T, t_pi, pulse_model)
    t0, t1 = t[:-1], t[1:]
    L = t1 - t0
    keep = L > 0
    t0, L, y0, y1 = t0[keep], L[keep], y[:-1][keep], y[1:][keep]
    slope = (y1 - y0) / L

    out = np.empty(f.shape, dtype=float)
    for i0 in range(0, f.size, chunk):
        w = 2 * np.pi * f[i0:i0 + chunk, None]  # (nf, 1)
        w = np.where(w == 0, 1e-12, w)
        e = np.exp(1j * w * L[None, :])
        # int_0^L (y0 + s tau) e^{iw tau} dtau
        seg = y0[None, :] * (e - 1) / (1j * w) + slope[None, :] * (L[None, :] * e / (1j * w) - (e - 1) / (1j * w) ** 2)
        ytilde = np.sum(seg * np.exp(1j * w * t0[None, :]), axis=1)
        out[i0:i0 + chunk] = np.abs(ytilde) ** 2
    return out


def _integration_grid(N, T, kmax=25, f_max=None):
    """Frequency grid (MHz) dense around the odd harmonics of the CPMG comb."""
    n_eff = max(N, 1)
    f0 = n_eff / (2 * T)
    width = 8.0 / T
    grid = [np.logspace(np.log10(1e-3 / T), np.log10((2 * kmax + 3) * f0), 400)]
    for k in range(kmax + 1):
        fk = (2 * k + 1) * f0
        grid.append(np.linspace(max(fk - width, 1e-6 / T), fk + width, 321))
    f = np.unique(np.concatenate(grid))
    if f_max is not None:
        f = f[f <= f_max]
    return f


def chi_from_spectrum(S_f, N, T, t_pi=0.0, pulse_model="linear", kmax=25):
    """
    Decoherence function chi(T) = 2 pi^2 int df S_f(f) |y~(2 pi f)|^2 for a given spectrum.

    Args:
        S_f: callable, f (MHz, array) -> one-sided PSD in Hz^2/Hz
        N, T, t_pi, pulse_model: sequence parameters (T in us, including pulses)
        kmax: number of odd harmonics sampled densely in the integral

    Returns:
        chi (dimensionless); the fringe amplitude is exp(-chi - T/(2 T1)).
    """
    f = _integration_grid(N, T, kmax)
    F = filter_function(f, N, T, t_pi, pulse_model)  # us^2
    S = np.asarray(S_f(f), dtype=float)  # Hz^2/Hz
    # df in MHz -> 1e6 Hz, |y~|^2 in us^2 -> 1e-12 s^2
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy >= 2 renamed trapz
    return 2 * np.pi**2 * 1e-6 * trapezoid(S * F, f)


def predict_decay(S_f, N, T, T1, t_pi=0.0, pulse_model="linear", kmax=25):
    """Normalised fringe amplitude exp(-chi(T) - T/(2 T1)) for each T (us) in the array."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    chi = np.array([chi_from_spectrum(S_f, N, t, t_pi, pulse_model, kmax) for t in T])
    return np.exp(-chi - T / (2 * T1))


# ----------------------------------------------------------------------- estimates


def delta_approx_spectrum(runs, T1=None, alpha=None, t_range=(0.5, 2.0)):
    """
    One spectrum point per run from the fitted exponential T2 (delta-filter approximation).

    S_f(f0) = (1/T2 - 1/(2 T1)) / 8 / c(alpha), evaluated at f0 = N/(2 T2). The frequency
    band each point represents is f in [N/(2 T2 t_range[1]), N/(2 T2 t_range[0])], i.e. the
    filter centre as the sweep time runs over t_range * T2.

    Args:
        runs: list from `load_cpmg_runs`
        T1: T1 in us used to remove 1/(2 T1); default is the median config T1 of the runs
        alpha: power-law exponent for the harmonic correction c(alpha); None applies none

    Returns:
        dict of arrays: N, T2, T2_err, f0_MHz, f_lo_MHz, f_hi_MHz, S_f, S_f_err,
        gamma_phi (1/us), T1, c_alpha
    """
    if T1 is None:
        T1 = float(np.median([r["T1_cfg"] for r in runs]))
    c = harmonic_factor(alpha) if alpha is not None else 1.0
    N = np.array([r["N"] for r in runs], dtype=float)
    T2 = np.array([r["T2"] for r in runs])
    dT2 = np.array([r["T2_err"] for r in runs])
    gamma = 1.0 / T2 - 1.0 / (2 * T1)  # 1/us
    dgamma = dT2 / T2**2
    scale = 1e6 / 8.0 / c  # 1/us -> Hz^2/Hz
    return dict(
        N=N, T2=T2, T2_err=dT2,
        f0_MHz=N / (2 * T2),
        f_lo_MHz=N / (2 * T2 * t_range[1]),
        f_hi_MHz=N / (2 * T2 * t_range[0]),
        S_f=gamma * scale, S_f_err=dgamma * scale,
        gamma_phi=gamma, T1=T1, c_alpha=c,
    )


def _stretched_decaysin(x, yscale, freq, phase_deg, T2, y0, p):
    return yscale * np.sin(2 * np.pi * freq * x + phase_deg * np.pi / 180) * np.exp(-((x / T2) ** p)) + y0


def fit_stretched(run, p_bounds=(0.3, 4.0)):
    """
    Refit one run as a decaying sine with a stretched-exponential envelope exp(-(T/T2)^p),
    against the total sequence time (wait + N t_pi). p = 1 is the usual exponential;
    p > 1 indicates noise that is not white across the filter band.

    Returns dict: popt, pcov, T2, p, T2_err, p_err.
    """
    x, y = run["x_total"], run["y"]
    bf = run["best_fit"]
    off = run["N"] * run["t_pi"]
    # best_fit was obtained against x_wait = x_total - off: shift the phase accordingly
    p0 = [bf[0], bf[1], bf[2] - 360 * bf[1] * off, bf[3], bf[4], 1.0]
    lo = [-np.inf, 0, -np.inf, 1e-3, -np.inf, p_bounds[0]]
    hi = [np.inf, np.inf, np.inf, np.inf, np.inf, p_bounds[1]]
    popt, pcov = curve_fit(_stretched_decaysin, x, y, p0=p0, bounds=(lo, hi), maxfev=20000)
    err = np.sqrt(np.diag(pcov))
    return dict(popt=popt, pcov=pcov, T2=popt[3], p=popt[5], T2_err=err[3], p_err=err[5])


def envelope_spectrum(runs, T1=None, alpha=None, t_range=(0.5, 2.0), npts=25, min_N=10, p_bounds=(0.3, 4.0), max_p_err=0.25):
    """
    S_f(f) curves from the stretched-exponential envelope of each run.

    With chi(T) = (T/T2)^p - T/(2 T1), S_f(N/2T) = chi(T) / (8 T c(alpha)) for T across
    t_range * T2 (clipped to the measured range). For p = 1 this reduces to the
    delta-approx point; p != 1 tilts the curve and reveals the local slope of S_f.

    A curve is flagged ``reliable=False`` when the stretch exponent is at a bound or its
    error exceeds ``max_p_err`` (typically runs whose decay is not resolved within the sweep).

    Returns:
        list of dicts (one per run with N >= min_N): N, p, p_err, T2, T2_err, f_MHz, S_f, reliable
    """
    if T1 is None:
        T1 = float(np.median([r["T1_cfg"] for r in runs]))
    c = harmonic_factor(alpha) if alpha is not None else 1.0
    out = []
    for r in runs:
        if r["N"] < min_N:
            continue
        try:
            fs = fit_stretched(r, p_bounds=p_bounds)
        except RuntimeError:
            continue
        T2, p = fs["T2"], fs["p"]
        reliable = bool(fs["p_err"] < max_p_err and p_bounds[0] + 1e-3 < p < p_bounds[1] - 1e-3)
        T = np.linspace(max(t_range[0] * T2, r["x_total"][0]), min(t_range[1] * T2, r["x_total"][-1]), npts)
        chi = (T / T2) ** p - T / (2 * T1)
        S = chi / (8 * T) * 1e6 / c
        out.append(dict(N=r["N"], p=p, p_err=fs["p_err"], T2=T2, T2_err=fs["T2_err"], f_MHz=r["N"] / (2 * T), S_f=S, reliable=reliable))
    return out


def fit_power_law(f, S, S_err=None, mask=None):
    """
    Weighted least-squares fit of log S = log A - alpha log f.

    Returns dict: alpha, alpha_err, A (value of S at f = 1 MHz), A_err, mask.
    """
    f, S = np.asarray(f, float), np.asarray(S, float)
    if mask is None:
        mask = np.ones(f.shape, bool)
    mask = mask & np.isfinite(S) & (S > 0)
    if S_err is None:
        w = None
    else:
        S_err = np.asarray(S_err, float)
        w = S[mask] / np.where(S_err[mask] > 0, S_err[mask], np.nan)  # 1/sigma in log space
        w = np.where(np.isfinite(w), w, np.nanmedian(w))
    coef, cov = np.polyfit(np.log(f[mask]), np.log(S[mask]), 1, w=w, cov="unscaled" if w is not None else True)
    err = np.sqrt(np.diag(cov))
    return dict(alpha=-coef[0], alpha_err=err[0], A=float(np.exp(coef[1])), A_err=float(np.exp(coef[1]) * err[1]), mask=mask)


# -------------------------------------------------------------------------- plotting


def _plain_log_ticks(ax):
    """Plain-number tick labels on log axes: 1-2-5 per decade, or decades only when the span is > 3 decades."""
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        dec = np.arange(np.floor(np.log10(lim[0])), np.ceil(np.log10(lim[1])) + 1)
        mant = np.array([1.0]) if (np.log10(lim[1]) - np.log10(lim[0])) > 3 else np.array([1.0, 2.0, 5.0])
        ticks = (mant * 10.0 ** dec[:, None]).ravel()
        axis.set_ticks(ticks[(ticks >= lim[0]) & (ticks <= lim[1])])
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())


def plot_spectrum(res, ax=None, label_points=True, show_fit=True, show_envelope=True, show_unreliable=False, caption=None):
    """
    Log-log plot of S_f against frequency from a `cpmg_noise_spectrum` result.

    Filled markers: runs used in the power-law fit; hollow: small-N runs where the
    delta-filter approximation is poor. Horizontal bars: band each point represents.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 4.8), facecolor="white")
    else:
        fig = ax.figure
    d = res["delta"]
    m = res["fit_mask"]
    xerr = [(d["f0_MHz"] - d["f_lo_MHz"]) * 1e3, (d["f_hi_MHz"] - d["f0_MHz"]) * 1e3]
    kw = dict(color=BLUE, ms=6, capsize=2, lw=1.2)
    ax.errorbar(d["f0_MHz"][m] * 1e3, d["S_f"][m], yerr=d["S_f_err"][m], xerr=[xerr[0][m], xerr[1][m]], fmt="o", mew=0, label="CPMG", **kw)
    if np.any(~m):
        ax.errorbar(d["f0_MHz"][~m] * 1e3, d["S_f"][~m], yerr=d["S_f_err"][~m], xerr=[xerr[0][~m], xerr[1][~m]], fmt="o", mfc="white", label="small N or unresolved fit", **kw)
    if show_envelope and res.get("envelope"):
        drawn = False
        for e in res["envelope"]:
            if not e["reliable"] and not show_unreliable:
                continue
            ax.plot(e["f_MHz"] * 1e3, e["S_f"], "-" if e["reliable"] else ":", color=BLUE, lw=1.0, alpha=0.45)
            drawn = True
        if drawn:
            ax.plot([], [], "-", color=BLUE, lw=1.0, alpha=0.45, label="stretched-envelope curves")
    if show_fit and res.get("alpha") is not None:
        ff = np.logspace(np.log10(d["f0_MHz"][m].min()), np.log10(d["f0_MHz"][m].max()), 50)
        ax.plot(ff * 1e3, res["A"] * ff ** (-res["alpha"]), "--", color="#555555", lw=1.3,
                label=rf"$S_f \propto f^{{{-res['alpha']:.2f}}}$")
    if label_points:
        for i, (n_, f_, s_) in enumerate(zip(d["N"], d["f0_MHz"], d["S_f"])):
            if np.isfinite(s_) and s_ > 0:
                dy = 8 if i % 2 == 0 else -13  # alternate above/below so neighbouring labels don't collide
                ax.annotate(f"N={int(n_)}", (f_ * 1e3, s_), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.5, color="#444444")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _plain_log_ticks(ax)
    ax.set_xlabel("frequency (kHz)")
    ax.set_ylabel(r"$S_f$ (Hz$^2$/Hz), one-sided")
    ax.grid(True, which="both", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    if caption:
        fig.text(0.01, 0.01, caption, fontsize=7.5, color="#444444")
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        fig.tight_layout()
    return fig, ax


# ------------------------------------------------------------- summary figure


def _decaysin(x, yscale, freq, phase_deg, decay, y0, slope=None):
    env = np.sin(2 * np.pi * freq * x + phase_deg * np.pi / 180)
    if slope is not None:
        env = env + slope
    return yscale * env * np.exp(-x / decay) + y0


def plot_cpmg_summary(runs, label="", caption=None, save_path=None, min_r2=0.8, drop_r2=0.5, powerlaw_N_min=200, ncols=4):
    """
    One figure with every CPMG decay (data + stored fit, total time on the x axis) and a
    T2-vs-N panel with 1-sigma error bars, a Hahn-echo reference line and a power-law
    guide fitted to N >= powerlaw_N_min. Runs with r2 < min_r2 are drawn hollow in the
    summary panel; runs with r2 < drop_r2 (unresolved decays) are left out entirely.

    Args:
        runs: list from `load_cpmg_runs` (one per N; duplicates are all drawn)
        label: sample/qubit text for the auto-generated caption, e.g. "L004 Quad1, Q5"
        caption: full caption text; overrides the auto-generated one
        save_path: write the figure here (dpi 170) when given

    Returns:
        (fig, axes_dict) with keys "traces" (list) and "summary"
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    runs = sorted([r for r in runs if r["r2"] >= drop_r2], key=lambda r: (r["N"], r["mtime"]))
    n = len(runs)
    nrows = int(np.ceil(n / ncols))
    fitc, grid = "#333333", "#e6e6e6"
    with plt.rc_context({"font.size": 9, "axes.edgecolor": "#999999", "axes.linewidth": 0.8,
                         "xtick.color": "#444444", "ytick.color": "#444444"}):
        fig = plt.figure(figsize=(16, 2.7 * nrows + 0.6), facecolor="white")
        outer = GridSpec(1, 2, figure=fig, width_ratios=[4.0, 2.4], left=0.045, right=0.985, top=0.965, bottom=0.10 + 0.03 / nrows, wspace=0.14)
        gl = GridSpecFromSubplotSpec(nrows, ncols, subplot_spec=outer[0], wspace=0.34, hspace=0.36)
        trace_axes = []
        for i, r in enumerate(runs):
            ax = fig.add_subplot(gl[i // ncols, i % ncols])
            off = r["N"] * r["t_pi"]
            xf = np.linspace(r["x_wait"][0], r["x_wait"][-1], 600)
            ax.plot(r["x_total"], r["y"], "o", color=BLUE, ms=2.6, mew=0, alpha=0.9)
            ax.plot(xf + off, _decaysin(xf, *r["best_fit"]), "-", color=fitc, lw=1.1)
            txt = f"N = {r['N']}\n" + rf"$T_2$ = {r['T2']:.0f} ± {r['T2_err']:.0f} µs"
            if r["r2"] < min_r2:
                txt += f"\nR² = {r['r2']:.2f}"
            ax.text(0.04, 0.95, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color="#222222",
                    linespacing=1.3, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
            ax.grid(True, color=grid, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=7.5, length=2.5)
            y0, y1 = ax.get_ylim()
            ax.set_ylim(y0, y1 + 0.4 * (y1 - y0))
            if i // ncols == nrows - 1 or i + ncols >= n:
                ax.set_xlabel("total time (µs)", fontsize=8.5)
            if i % ncols == 0:
                ax.set_ylabel("I (a.u.)", fontsize=8.5)
            trace_axes.append(ax)

        ax = fig.add_subplot(outer[1])
        N = np.array([r["N"] for r in runs], float)
        T2 = np.array([r["T2"] for r in runs])
        dT2 = np.array([r["T2_err"] for r in runs])
        good = np.array([r["r2"] >= min_r2 for r in runs])
        kw = dict(color=BLUE, ms=7, capsize=3, lw=1.4, zorder=3)
        ax.errorbar(N[good], T2[good], yerr=dT2[good], fmt="o", mew=0, **kw)
        if np.any(~good):
            ax.errorbar(N[~good], T2[~good], yerr=dT2[~good], fmt="o", mfc="white", label=f"fit R² < {min_r2}", **kw)
        sel = good & (N >= powerlaw_N_min)
        if sel.sum() >= 2:
            gamma, logA = np.polyfit(np.log(N[sel]), np.log(T2[sel]), 1)
            nn = np.logspace(np.log10(0.75 * N[sel].min()), np.log10(1.3 * N.max()), 50)
            ax.plot(nn, np.exp(logA) * nn**gamma, "--", color="#555555", lw=1.4, label=rf"$T_2 \propto N^{{{gamma:.2f}}}$ for N ≥ {powerlaw_N_min}")
        echo = [r for r in runs if r["N"] == 1]
        if echo:
            ax.axhline(echo[0]["T2"], color="#999999", ls=":", lw=1.2, label=rf"Hahn echo, N = 1: {echo[0]['T2']:.0f} µs")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.7, 1.6 * N.max())
        lo, hi = 0.8 * np.nanmin(T2 - dT2), 1.25 * np.nanmax(T2 + dT2)
        ax.set_ylim(lo, hi)
        _plain_log_ticks(ax)
        ax.set_xlabel("number of π pulses N", fontsize=10)
        ax.set_ylabel(r"$T_2$ (µs)", fontsize=10)
        ax.grid(True, which="both", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9, loc="upper left")

        if caption is None:
            r0 = runs[0]
            day = time.strftime("%Y-%m-%d", time.localtime(r0["mtime"]))
            caption = (f"{label + '. ' if label else ''}CPMG with {1e3*r0['t_pi']:.0f} ns Gaussian π pulses, π/2 along X, π along Y, "
                       f"{r0['reps']} repetitions per point, virtual detuning {1e3*r0['ramsey_freq']:.0f} kHz on the final π/2; $T_1$ (configuration value) = {r0['T1_cfg']:.0f} µs.\n"
                       f"Fit: decaying sine. Time axis is the full sequence time including the N·$t_\\pi$ pulse time; error bars are 1σ from the fit. {day}.")
        fig.text(0.045, 0.02, caption, fontsize=8.5, color="#444444", va="bottom")
        if save_path:
            fig.savefig(save_path, dpi=170, facecolor="white")
    return fig, {"traces": trace_axes, "summary": ax}


# ------------------------------------------------------------------------ entry point


def cpmg_noise_spectrum(paths_or_runs, T1=None, method="delta", harmonic_correction=True, alpha=None,
                        min_N_fit=10, min_r2=0.8, drop_r2=0.5, t_range=(0.5, 2.0), plot=True, save_path=None, caption=None, verbose=True):
    """
    Convert a set of CPMG runs into the qubit frequency-noise spectrum.

    Args:
        paths_or_runs: list of .h5 paths (see `find_cpmg_files`) or of dicts from `load_cpmg_runs`
        T1: T1 (us) to remove as 1/(2 T1); default is the median config T1 stored in the runs.
            The high-N points are sensitive to this value, since 1/T2 approaches 1/(2 T1).
        method: "delta" (one point per run from the exponential T2), "envelope" (stretched
            fits, S_f curves per run) or "both"
        harmonic_correction: divide by c(alpha) for the higher odd harmonics of the filter
        alpha: exponent to use for c(alpha); None estimates it from the data (two passes)
        min_N_fit: runs with N below this are plotted hollow and excluded from the power-law fit
        min_r2: runs whose stored fit has r2 below this are treated the same way (unresolved decays)
        drop_r2: runs with r2 below this are left out entirely (listed when verbose)
        t_range: sweep-time range (in units of T2) each point is taken to represent
        plot, save_path, caption: make / save the summary figure
        verbose: print a table

    Returns:
        dict with keys: runs, T1, delta (arrays, see `delta_approx_spectrum`), f0_MHz, S_f,
        S_f_err (aliases into delta), alpha, alpha_err, A, fit_mask, c_alpha, envelope, fig
    """
    runs = paths_or_runs if isinstance(paths_or_runs[0], dict) else load_cpmg_runs(paths_or_runs)
    dropped = [r for r in runs if r["r2"] < drop_r2]
    runs = [r for r in runs if r["r2"] >= drop_r2]
    if verbose and dropped:
        print("dropped (r2 < %.2f): " % drop_r2 + ", ".join(f"N={r['N']} (r2={r['r2']:.2f})" for r in dropped))
    if T1 is None:
        T1 = float(np.median([r["T1_cfg"] for r in runs]))

    d = delta_approx_spectrum(runs, T1=T1, alpha=None, t_range=t_range)
    r2 = np.array([r["r2"] for r in runs])
    fit_mask = (d["N"] >= min_N_fit) & (r2 >= min_r2)
    pl = fit_power_law(d["f0_MHz"], d["S_f"], d["S_f_err"], fit_mask) if fit_mask.sum() >= 2 else None

    c_alpha = 1.0
    if harmonic_correction:
        a = alpha if alpha is not None else (pl["alpha"] if pl else 0.0)
        d = delta_approx_spectrum(runs, T1=T1, alpha=a, t_range=t_range)
        c_alpha = d["c_alpha"]
        pl = fit_power_law(d["f0_MHz"], d["S_f"], d["S_f_err"], fit_mask) if fit_mask.sum() >= 2 else None

    env = None
    if method in ("envelope", "both"):
        env = envelope_spectrum([r for r in runs if r["r2"] >= min_r2], T1=T1,
                                alpha=(pl["alpha"] if (harmonic_correction and pl) else None),
                                t_range=t_range, min_N=min_N_fit)

    res = dict(runs=runs, T1=T1, delta=d, f0_MHz=d["f0_MHz"], S_f=d["S_f"], S_f_err=d["S_f_err"],
               alpha=pl["alpha"] if pl else None, alpha_err=pl["alpha_err"] if pl else None,
               A=pl["A"] if pl else None, fit_mask=fit_mask, c_alpha=c_alpha, envelope=env, fig=None)

    if verbose:
        print(f"T1 = {T1:.0f} us, harmonic factor c = {c_alpha:.3f}" + (f", S_f ~ f^-{pl['alpha']:.2f} +- {pl['alpha_err']:.2f} (N >= {min_N_fit})" if pl else ""))
        print("    N    T2 (us)      f0 (kHz)   S_f (Hz^2/Hz)   sqrt(S_f) (Hz/rtHz)   (* = excluded from fit: small N or r2 < min_r2)")
        for i in range(len(runs)):
            s = d["S_f"][i]
            print(f"{int(d['N'][i]):5d} {d['T2'][i]:7.0f} +- {d['T2_err'][i]:3.0f} {1e3*d['f0_MHz'][i]:10.1f}   {s:8.1f} +- {d['S_f_err'][i]:5.1f}      {np.sqrt(max(s, 0)):6.1f}{'' if fit_mask[i] else '   *'}")
        if env:
            print("stretched envelopes (* = unresolved, not drawn): " + ", ".join(
                f"N={e['N']}: p={e['p']:.2f}+-{e['p_err']:.2f}{'' if e['reliable'] else '*'}" for e in env))

    if plot:
        fig, _ = plot_spectrum(res, caption=caption)
        res["fig"] = fig
        if save_path:
            fig.savefig(save_path, dpi=170, facecolor="white")
    return res
