"""Complex-S21 resonator fits (diameter correction method, DCM), the Cramer-Rao error of Qi and the averaging it implies.

Ported for QICK data from the VNA power-sweep package resonators_complete (S. Harvey; docs/averaging.md,
docs/power-sweep.md, measurement/helpers.py). The method:

* Fit complex S21, not |S21|. With the cable delay tau removed,

      S21(f) = a e^{i alpha} [1 - (Ql/|Qc|) e^{i phi} / (1 + 2 i Ql (f - fr)/fr)],   1/Qi = 1/Ql - cos(phi)/|Qc|.

* Fit all six parameters once at a high-SNR power ("Phase A"), then hold |Qc| and phi (and tau) for every lower
  power. Qc is set by the geometry and phi by the line; holding them lowers the Qi variance of an undercoupled
  resonator about 4x.
* Choose the number of averages from the Cramer-Rao bound of the fitted Qi for a target fractional error eps:
  M = var / (2 SNR1^2 eps^2), with var the Qi variance per unit noise of the scan (layout, coupling ratio
  r = Qi/|Qc|, free parameters) and SNR1 = |a| / sqrt(var I + var Q) for one average at the scan's power. For QICK
  one average is one rep (one readout of `length` us per frequency point).
* Prefer the homophase layout (points equally spaced in the resonance phase): about 2.7x less time than a linear
  layout for a full fit at critical coupling (`homophase_freqs`).

Photon number: n = 2 Ql^2 P_in Z0 / (|Qc| hbar w_r^2 Zr), P_in in W at the device input (Eq. 20 of
arXiv:2006.04718, `photon_number`).

Functions take frequencies in MHz (as QICK does) and return Q values as plain numbers (not 1e4 units)."""
import numpy as np
from scipy.optimize import least_squares

HBAR = 1.054571817e-34
NAMES = ("fr", "Ql", "Qc", "phi", "a", "alpha")
FREE_FULL = ("fr", "Ql", "Qc", "phi", "a", "alpha")
FREE_LOCKED = ("fr", "Ql", "a", "alpha")


def dcm(f, fr, Ql, Qc, phi, a=1.0, alpha=0.0):
    """Complex S21 of a hanger resonator (DCM form) with the delay removed; f, fr in the same unit."""
    return a * np.exp(1j * alpha) * (1 - (Ql / Qc) * np.exp(1j * phi) / (1 + 2j * Ql * (f - fr) / fr))


def qi_of(Ql, Qc, phi):
    inv = 1 / Ql - np.cos(phi) / Qc
    return 1 / inv if inv > 0 else np.inf


def remove_delay(f, z, tau_us, f_ref=None):
    """z with the cable delay removed (f in MHz, tau in us): z exp(+2 pi i (f - f_ref) tau)."""
    f_ref = float(np.mean(f)) if f_ref is None else f_ref
    return z * np.exp(2j * np.pi * (f - f_ref) * tau_us)


def residual_split(f, z, fit, tau=None, near=1.5, far=3.0):
    """RMS fit residual (relative to |a|, per quadrature) within `near` linewidths of fr and beyond `far`.

    z is the raw scan; the delay removed before the fit is fit["tau"] (a fit with the delay free) or `tau` (a locked
    fit). White noise gives a ratio near 1; a line that the DCM shape no longer describes (Kerr distortion at high
    photon number, frequency jitter) raises the residual near resonance."""
    f = np.asarray(f, float); z = np.asarray(z, complex)
    if "tau" in fit:
        zc = remove_delay(f, z, fit["tau"], fit.get("f_ref"))
    else:
        zc = remove_delay(f, z, 0.0 if tau is None else tau)
    r = (zc - dcm(f, fit["fr"], fit["Ql"], fit["Qc"], fit["phi"], fit["a"], fit["alpha"])) / abs(fit["a"])
    kap = fit["fr"] / fit["Ql"]
    d = np.abs(f - fit["fr"])
    rms = lambda s: float(np.sqrt(np.mean(np.r_[s.real, s.imag] ** 2))) if len(s) > 2 else np.nan
    return rms(r[d < near * kap]), rms(r[d > far * kap])


def fit_delay(f, z, exclude=None):
    """Delay (us) from the phase step between neighbouring points, optionally leaving out the window exclude = (f1, f2).

    On an evenly spaced sweep the delay is only defined modulo 1/df (a delay tau and tau + k/df give the same phase at
    every point), and QICK sweeps show large apparent delays, so the phase step per point can sit anywhere in
    (-pi, pi]. Unwrapping fails near +-pi; the circular mean of the steps, angle(sum z[k+1] conj z[k]), does not.
    Returns the representative in (-1/(2 df), 1/(2 df)]. Uneven spacing falls back to the unwrapped-phase slope."""
    f = np.asarray(f, float); z = np.asarray(z, complex)
    m = np.ones(len(f), bool) if exclude is None else ~((f > exclude[0]) & (f < exclude[1]))
    df = np.diff(f)
    if len(f) > 3 and np.allclose(df, df[0], rtol=1e-3):
        pair = m[:-1] & m[1:]
        if pair.sum() >= 2:
            step = np.angle(np.sum((z[1:] * np.conj(z[:-1]))[pair]))  # rad per point
            return float(-step / (2 * np.pi * df[0]))
    ph = np.unwrap(np.angle(z))
    slope = np.polyfit(f[m], ph[m], 1)[0]  # rad / MHz
    return float(-slope / (2 * np.pi))


def _circle(z):
    """Algebraic circle fit -> centre (complex), radius."""
    x, y = z.real, z.imag
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    (xc, yc, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return complex(xc, yc), float(np.sqrt(max(c + xc ** 2 + yc ** 2, 0)))


def seed_dcm(f, z):
    """Initial DCM parameters from a delay-free trace: off-resonance point from the edges, fr from the minimum of
    |S21|, Ql from the half-depth width, |Qc| and phi from the circle."""
    n_e = max(3, len(f) // 10)
    z_off = np.mean(np.r_[z[:n_e], z[-n_e:]])
    zn = z / z_off
    mag = np.abs(zn)
    k = np.convolve(mag, np.ones(3) / 3, mode="same"); k[0], k[-1] = mag[0], mag[-1]
    i0 = int(np.argmin(k)); fr = float(f[i0]); depth = float(np.clip(1 - k[i0], 0.02, 0.98))
    half = 1 - depth / 2
    lo, hi = i0, i0
    while lo > 0 and k[lo] < half:
        lo -= 1
    while hi < len(f) - 1 and k[hi] < half:
        hi += 1
    fwhm = max(float(f[hi] - f[lo]), 2 * float(np.median(np.diff(np.sort(f)))))
    Ql = fr / fwhm
    try:
        c, r = _circle(zn)
        d = 2 * abs(1 - c); phi = float(np.angle(1 - c))
        if not (0.02 < d < 1.98) or abs(phi) > 1.2:
            d, phi = depth, 0.0
    except Exception:
        d, phi = depth, 0.0
    Qc = Ql / d
    return {"fr": fr, "Ql": Ql, "Qc": Qc, "phi": phi, "a": float(abs(z_off)), "alpha": float(np.angle(z_off))}


def fit_dcm(f, z, fixed=None, seed=None, fit_tau=False, tau0=0.0):
    """Least-squares fit of complex S21. f in MHz, z complex.

    fixed: dict of parameters to hold, e.g. {"Qc": 1.3e6, "phi": 0.1} (the "locked" fit).
    seed: dict of starting values (default from `seed_dcm` on the trace with tau0 removed).
    fit_tau: also fit the delay tau (us), as exp(-2 pi i (f - mean f) tau), starting from tau0. Otherwise z must
    already have its delay removed (`remove_delay`). QICK frequency sweeps show an apparent delay of ~100-400 us
    (a property of the sweep, stable to < 0.1 us between scans), so the edge estimate (`fit_delay`) is only a seed.
    Returns a dict: the parameters, *_err for the free ones (covariance scaled by the residual variance), Qi,
    Qi_err, noise (rms residual per quadrature relative to |a|), chi2_red, r2 (complex), success, free."""
    f = np.asarray(f, float); z = np.asarray(z, complex)
    fixed = dict(fixed or {})
    f_ref = float(np.mean(f))
    if fit_tau:
        zs = remove_delay(f, z, tau0, f_ref)
    else:
        zs = z
    p0 = seed_dcm(f, zs) if seed is None else dict(seed)
    for k, v in fixed.items():
        p0[k] = v
    free = [k for k in NAMES if k not in fixed]
    if fit_tau:
        p0["tau"] = tau0
        free = free + ["tau"]
    fr0, ql0 = p0["fr"], max(p0["Ql"], 10.0)
    kap0 = fr0 / ql0

    # scaled variables: fr in linewidths, log Q, log a
    def unpack(x):
        p = dict(p0)
        for k, v in zip(free, x):
            if k == "fr":
                p[k] = fr0 + v * kap0
            elif k in ("Ql", "Qc", "a"):
                p[k] = np.exp(v)
            else:
                p[k] = v
        return p

    def pack(p):
        out = []
        for k in free:
            if k == "fr":
                out.append((p[k] - fr0) / kap0)
            elif k in ("Ql", "Qc", "a"):
                out.append(np.log(max(p[k], 1e-12)))
            else:
                out.append(p[k])
        return np.array(out, float)

    def resid(x):
        p = unpack(x)
        m = dcm(f, p["fr"], p["Ql"], p["Qc"], p["phi"], p["a"], p["alpha"])
        if fit_tau:
            m = m * np.exp(-2j * np.pi * (f - f_ref) * p["tau"])
        d = (m - z)
        return np.r_[d.real, d.imag]

    lb = [-50 if k == "fr" else (-np.pi if k in ("phi", "alpha") else -np.inf) for k in free]
    ub = [50 if k == "fr" else (np.pi if k in ("phi", "alpha") else np.inf) for k in free]
    if fit_tau:  # alpha absorbs the phase at f_ref; let it wrap freely
        lb[free.index("alpha")], ub[free.index("alpha")] = -4 * np.pi, 4 * np.pi
    lb = [(-np.pi / 2 + 1e-6) if k == "phi" else v for k, v in zip(free, lb)]
    ub = [(np.pi / 2 - 1e-6) if k == "phi" else v for k, v in zip(free, ub)]
    best = None
    starts = [pack(p0)]
    if "Ql" in free:  # a couple of linewidth guesses: the seed width is coarse at low SNR
        for m in (0.6, 1.6):
            q = dict(p0); q["Ql"] = p0["Ql"] * m
            starts.append(pack(q))
    for x0 in starts:
        x0 = np.clip(x0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
        try:
            sol = least_squares(resid, x0, bounds=(lb, ub), x_scale="jac", max_nfev=4000)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return {"success": False, "free": free}
    p = unpack(best.x)
    n_res, n_par = 2 * len(f), len(free)
    s2 = 2 * best.cost / max(1, n_res - n_par)
    out = {**{k: float(p[k]) for k in NAMES}, "free": free, "success": bool(best.success)}
    if fit_tau:
        out["tau"] = float(p["tau"]); out["f_ref"] = f_ref
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * s2
    except np.linalg.LinAlgError:
        cov = np.full((n_par, n_par), np.nan)
    # back to natural units
    scale = []
    for k in free:
        scale.append(kap0 if k == "fr" else (p[k] if k in ("Ql", "Qc", "a") else 1.0))
    scale = np.array(scale)
    cov_nat = cov * np.outer(scale, scale)
    for i, k in enumerate(free):
        out[k + "_err"] = float(np.sqrt(abs(cov_nat[i, i])))
    Qi = qi_of(p["Ql"], p["Qc"], p["phi"])
    g = _qi_grad(p, free)
    out["Qi"] = float(Qi)
    out["Qi_err"] = float(np.sqrt(abs(g @ cov_nat @ g))) if np.isfinite(Qi) else np.nan
    out["noise"] = float(np.sqrt(s2) / p["a"])
    zz = z - np.mean(z)
    out["r2"] = float(1 - 2 * best.cost / np.sum(np.abs(zz) ** 2)) if np.sum(np.abs(zz) ** 2) > 0 else np.nan
    out["chi2_red"] = float(s2)
    out["kappa"] = float(p["fr"] / p["Ql"])
    return out


def _qi_grad(p, free):
    """d Qi / d(free parameters) in natural units."""
    Ql, Qc, phi = p["Ql"], p["Qc"], p["phi"]
    Qi = qi_of(Ql, Qc, phi)
    g = []
    for k in free:
        if k == "Ql":
            g.append(Qi ** 2 / Ql ** 2)
        elif k == "Qc":
            g.append(-Qi ** 2 * np.cos(phi) / Qc ** 2)
        elif k == "phi":
            g.append(-Qi ** 2 * np.sin(phi) / Qc)
        else:
            g.append(0.0)
    return np.array(g, float)


def qi_variance(f, p, free=FREE_LOCKED):
    """Cramer-Rao variance of Qi/Qi per unit noise: (sigma_Qi/Qi)^2 = qi_variance * sigma^2, with sigma the noise per
    quadrature of S21 normalised to |a| (complex white noise). f in MHz; p a dict of the DCM parameters."""
    f = np.asarray(f, float)
    q = {k: float(p[k]) for k in ("fr", "Ql", "Qc", "phi")}
    q["a"], q["alpha"] = 1.0, 0.0
    steps = {"fr": q["fr"] / q["Ql"] * 1e-3, "Ql": q["Ql"] * 1e-4, "Qc": q["Qc"] * 1e-4, "phi": 1e-4, "a": 1e-4,
             "alpha": 1e-4}
    cols = []
    for k in free:
        hp, hm = dict(q), dict(q)
        hp[k] += steps[k]; hm[k] -= steps[k]
        d = (dcm(f, **hp) - dcm(f, **hm)) / (2 * steps[k])
        cols.append(np.r_[d.real, d.imag])
    J = np.array(cols).T
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return np.inf
    g = _qi_grad(q, list(free))
    Qi = qi_of(q["Ql"], q["Qc"], q["phi"])
    return float(g @ cov @ g / Qi ** 2)


def averages_for(var_unit, snr1, eps):
    """Averages M for a fractional Qi error eps: M = var / (2 SNR1^2 eps^2) (SNR1 = |a|/sqrt(var I + var Q), one average)."""
    return float(var_unit / (2 * snr1 ** 2 * eps ** 2))


def homophase_freqs(fr, kappa, npoints=28, span_kappa=10.0, edge_points=2):
    """Frequencies equally spaced in the resonance phase theta = 2 arctan(2 (f - fr)/kappa) out to +-span/2
    (span = span_kappa * kappa), plus edge_points further points beyond each edge at three times the mean spacing,
    as resonators_complete's homophase layout ("single")."""
    n_in = npoints - 2 * edge_points
    th_max = 2 * np.arctan(span_kappa)
    th = np.linspace(-th_max, th_max, n_in)
    f = fr + kappa / 2 * np.tan(th / 2)
    span = span_kappa * kappa
    step = 3 * span / n_in
    lo = fr - span / 2 - step * np.arange(edge_points, 0, -1)
    hi = fr + span / 2 + step * np.arange(1, edge_points + 1)
    return np.r_[lo, f, hi]


def linear_freqs(fr, kappa, npoints=101, span_kappa=6.0):
    return np.linspace(fr - span_kappa * kappa / 2, fr + span_kappa * kappa / 2, npoints)


def photon_number(p_in_w, fr_mhz, Ql, Qc, Z0=50.0, Zr=50.0):
    """Mean photon number of a hanger resonator: n = 2 Ql^2 P_in Z0 / (|Qc| hbar w^2 Zr), P_in in W at the device."""
    w = 2 * np.pi * fr_mhz * 1e6
    return 2 * Ql ** 2 * p_in_w * Z0 / (Qc * HBAR * w ** 2 * Zr)
