"""TLS model, fit and stop rule for resonator power sweeps (port of resonators_complete: fitting/tls_models.py,
measurement/sweep_tls.py, measurement/tls_information.py, autorun/sweep_analysis.py).

Model (one TLS bath plus power-independent loss), t = tanh(h f / 2 k_B T):
    Q_TLS(n) = (Q_TLS,0 / t) sqrt(1 + (n / n_c)^beta t),    1/Qi = 1/Q_TLS(n) + 1/Q_other.
Fitted to Qi with weights 1/sigma_Qi; free Q_TLS,0, Q_other, n_c, beta (seeds min Qi, max Qi, 3, 0.4).

Stop rule (only at points below 2 photons, after at least two refits): the lowest point must sit on the TLS plateau,
Q_TLS,0 (1/Qi(n_min) - 1/Q_other) > 0.95 from the model. Then
  "converged"       sigma(Q_TLS,0)/Q_TLS,0 <= 0.10, Q_TLS,0 moved < 6 % since the last refit, and either sigma <= 0.03
                    or the next scan's information gain per second, d(1/sigma^2)/t_next, is below half the average
                    rate so far, (1/sigma^2)/t_elapsed;
  "tls_unresolved"  sigma > 0.10 and still > 0.10 after the rest of the planned schedule (Cramer-Rao projection):
                    only a lower bound Q_TLS,0 / (1 + 2 sigma) is recorded.
The projection (tls_information.py) uses the Fisher matrix J^T W J of the fit, J = dQi/d ln p, W = 1/sigma_Qi^2,
with planned points stepping n by 10^(step/10), each at the fractional Qi error of the two lowest points and a scan
time growing as 1/n."""
import math
import numpy as np
from scipy.optimize import curve_fit

H, KB = 6.62607015e-34, 1.380649e-23
NAMES = ("Qtls0", "Qother", "nc", "beta")
BOUNDS = ([1e2, 1e2, 1e-4, 0.05], [1e10, 1e11, 1e6, 5.0])


def _t(fr_mhz, temp):
    return math.tanh(H * fr_mhz * 1e6 / (2 * KB * temp)) if temp > 0 else 1.0


def qtls(n, fr_mhz, temp, Qtls0, nc, beta):
    t = _t(fr_mhz, temp)
    return Qtls0 / t * np.sqrt(1 + (np.asarray(n, float) / nc) ** beta * t)


def qi_model(n, fr_mhz, temp, Qtls0, Qother, nc, beta):
    return 1 / (1 / qtls(n, fr_mhz, temp, Qtls0, nc, beta) + 1 / Qother)


def _fit_once(n, qi, qerr, fr, temp, p0):
    f = lambda nn, a, b, c, d: qi_model(nn, fr, temp, a, b, c, d)
    p0 = np.clip(p0, np.array(BOUNDS[0]) * 1.0001, np.array(BOUNDS[1]) * 0.9999)
    p, cov = curve_fit(f, n, qi, p0=p0, sigma=qerr, absolute_sigma=False, bounds=BOUNDS, maxfev=20000)
    chi2 = float(np.sum(((qi - f(n, *p)) / qerr) ** 2))
    return p, cov, chi2


def fit_tls(n, qi, qerr, fr_mhz, temp=0.04):
    """Weighted fit of the one-bath model. Returns Qtls0, Qother, nc, beta with *_err, chi2_red, Qi0 (n -> 0),
    plateau = Q_TLS,0 (1/Qi(n_min) - 1/Q_other), success, and advice (as sweep_analysis.py)."""
    n, qi, qerr = (np.asarray(v, float) for v in (n, qi, qerr))
    out = {"success": False, "n_points": int(len(n))}
    if len(n) < 4:
        return out
    best = None
    for nc0 in (3.0, float(np.median(n)), float(n.min())):
        for b0 in (0.4, 1.0):
            try:
                p, cov, chi2 = _fit_once(n, qi, qerr, fr_mhz, temp, [qi.min(), qi.max() * 1.2, nc0, b0])
            except Exception:
                continue
            if best is None or chi2 < best[2]:
                best = (p, cov, chi2)
    if best is None:
        return out
    p, cov, chi2 = best
    e = np.sqrt(np.abs(np.diag(cov)))
    out.update({k: float(v) for k, v in zip(NAMES, p)})
    out.update({k + "_err": float(v) for k, v in zip(NAMES, e)})
    out["chi2_red"] = chi2 / max(1, len(n) - 4)
    out["Qi0"] = float(qi_model(1e-6, fr_mhz, temp, *p))
    n_min = float(n.min())
    qt_min = qtls(n_min, fr_mhz, temp, p[0], p[2], p[3])
    out["plateau"] = float(p[0] / qt_min)          # = Q_TLS,0 (1/Qi(n_min) - 1/Q_other)
    out["n_min"], out["n_max"] = n_min, float(n.max())
    out["success"] = True
    adv = []
    if qi.max() / qi.min() < 1.3:
        adv.append("Qi varies less than 1.3x: the TLS knee is not in the data")
    if n_min > 10 or qt_min / p[0] > 1.2:
        adv.append("re-measure to n < n_c: the lowest point is not on the TLS plateau")
    if e[1] / p[1] > 0.5:
        adv.append("Q_other is only a lower limit (relative error > 0.5)")
    out["advice"] = adv
    return out


def _jac_lnp(n, fr, temp, p):
    """dQi/d ln p for p = (Qtls0, Qother, nc, beta)."""
    cols = []
    for i in range(4):
        hp, hm = list(p), list(p)
        d = 1e-4
        hp[i] = p[i] * math.exp(d); hm[i] = p[i] * math.exp(-d)
        cols.append((qi_model(n, fr, temp, *hp) - qi_model(n, fr, temp, *hm)) / (2 * d))
    return np.array(cols).T


def qtls0_sigma(n, qerr, fr, temp, p):
    """Cramer-Rao fractional error of Q_TLS,0 for points at n with absolute Qi errors qerr."""
    J = _jac_lnp(np.asarray(n, float), fr, temp, p)
    W = 1 / np.asarray(qerr, float) ** 2
    F = J.T @ (J * W[:, None])
    try:
        return float(math.sqrt(abs(np.linalg.inv(F)[0, 0])))
    except np.linalg.LinAlgError:
        return np.inf


def stop_check(tls_input, e, history, t_elapsed_min, t_next_min, n_next, schedule_left):
    """The resonators_complete TLS stop. tls_input = (n, Qi, Qi_err, fr) of the points so far; e = the experiment
    config (conv_* thresholds, temp); history = earlier checks (for the stability test); t_* in minutes; n_next = the
    next planned photon number; schedule_left = (n, minutes) of the planned points after it. Returns a dict with
    stop, reason, sigma, Qtls0, plateau, lower_bound."""
    n, qi, qerr, fr = tls_input
    fit = fit_tls(n, qi, qerr, fr, temp=e.temp)
    out = {"stop": False, "reason": None, "fit": fit}
    if not fit.get("success"):
        return out
    p = [fit[k] for k in NAMES]
    sigma = fit["Qtls0_err"] / fit["Qtls0"] if fit["Qtls0"] > 0 else np.inf
    out.update({"sigma": sigma, "Qtls0": fit["Qtls0"], "plateau": fit["plateau"]})
    prev = [h for h in history if h.get("fit", {}).get("success")]
    if len(prev) < 1 or fit["plateau"] <= e.conv_plateau:
        return out
    stable = abs(fit["Qtls0"] / prev[-1]["Qtls0"] - 1) < e.conv_qtls0_rel
    # information projection: the next point at the error of the two lowest points
    lo = np.argsort(n)[:2]
    eps_lo = float(np.median(qerr[lo] / qi[lo]))
    sig_now = qtls0_sigma(n, qerr, fr, e.temp, p)
    q_next = float(qi_model(n_next, fr, e.temp, *p))
    sig_next = qtls0_sigma(np.r_[n, n_next], np.r_[qerr, eps_lo * q_next], fr, e.temp, p)
    scale = sigma / sig_now if np.isfinite(sig_now) and sig_now > 0 else 1.0  # scale the bound to the fit's sigma
    s_now, s_next = sigma, sig_next * scale
    gain_rate = (1 / s_next ** 2 - 1 / s_now ** 2) / max(t_next_min, 1e-3)
    avg_rate = (1 / s_now ** 2) / max(t_elapsed_min, 1e-3)
    out.update({"sigma_next": s_next, "gain_ratio": gain_rate / avg_rate if avg_rate > 0 else np.nan})
    if sigma <= e.conv_qtls0_err and stable and (sigma <= 0.03 or gain_rate < 0.5 * avg_rate):
        out.update({"stop": True, "reason": "converged"})
        return out
    if sigma > e.conv_qtls0_err:
        n_plan = np.r_[n, n_next, [s[0] for s in schedule_left]]
        q_plan = np.r_[qerr, eps_lo * q_next, [eps_lo * float(qi_model(s[0], fr, e.temp, *p)) for s in schedule_left]]
        s_end = qtls0_sigma(n_plan, q_plan, fr, e.temp, p) * scale
        out["sigma_end"] = s_end
        if s_end > e.conv_qtls0_err:
            out.update({"stop": True, "reason": "tls_unresolved", "lower_bound": fit["Qtls0"] / (1 + 2 * sigma)})
    return out
