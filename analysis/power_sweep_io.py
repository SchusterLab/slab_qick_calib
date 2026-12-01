"""Files of a resonator power sweep, laid out as resonators_complete's power_sweep_v2 does (docs/data-and-notion.md):

    <expt_path>/power_sweep/<YYYYmmdd_HHMMSS>_<freq>MHz/
        data/res_<freq>MHz_<idx>_<P>dBm.npz    raw complex S21 of every scan (+ its settings, fit, ResSpec file)
        fits/res_<freq>MHz_<idx>_<P>dBm.png    3-panel fit figure per scan: |S21|, phase, IQ circle, each with the fit
        fit_results_freq_<freq>MHz.csv         one row per power point, highest power first (rewritten every scan)
        summary.json                           lock, stop reason, TLS fit, QA (rewritten every scan)
        config.json                            the sweep's parameters
        measurement_log.txt                    the sweep's progress lines
        Qi_vs_photon_<freq>MHz.png              internal Q against photon number, with the TLS fit
        Data_<freq>MHz.png                      every scan overlaid: |S21|, phase and IQ, normalised

Everything is rewritten or appended as the sweep runs, so an interrupted sweep still leaves coherent files."""
import csv, json, os, time
import numpy as np
import matplotlib; import matplotlib.pyplot as plt

from . import resonator_dcm as rd

CSV_COLS = ["power_idx", "phase", "gain", "extra_attenuation_dB", "power_rel_dB", "power_at_device_dBm", "photon_number",
            "averages", "reps", "n_windows", "minutes", "timestamp", "dwell_us", "length_us", "delay_us", "frequency_MHz",
            "q_total", "q_internal", "q_internal_err", "q_coupling", "phi", "kappa_kHz", "noise", "resid_near",
            "resid_far", "r2", "qi_rel_err_predicted", "resspec_file"]


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


class SweepFiles:
    def __init__(self, expt_path, freq_mhz, stamp=None):
        stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
        self.tag = f"{freq_mhz:.3f}MHz"
        self.dir = os.path.join(expt_path, "power_sweep", f"{stamp}_{self.tag}")
        for sub in ("", "data", "fits"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        self.log_path = os.path.join(self.dir, "measurement_log.txt")
        self.rows = []

    # -------------------------------------------------------------- text
    def log(self, line):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")

    def save_config(self, params, extra=None):
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump({"expt": dict(params), **(extra or {})}, f, indent=1, default=_json_default)

    def save_summary(self, summary):
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=_json_default)

    # -------------------------------------------------------------- one scan
    def scan_name(self, idx, p_dev_dbm):
        p = f"{p_dev_dbm:+.1f}dBm" if np.isfinite(p_dev_dbm) else "rel"
        return f"res_{self.tag}_{idx:02d}_{p}"

    def save_scan(self, idx, rec, x, z, fit, tau, lock):
        """Raw data, fit figure and CSV row of scan idx. x in MHz, z raw complex (delay not removed), fit the DCM
        dict of that scan, tau the delay (us) that was removed before a locked fit (None if fit_dcm fitted it)."""
        name = self.scan_name(idx, rec.get("power_at_device_dBm", np.nan))
        np.savez(os.path.join(self.dir, "data", name + ".npz"), freq_MHz=x, I=z.real, Q=z.imag,
                 record=json.dumps(rec, default=_json_default), fit=json.dumps(fit, default=_json_default),
                 delay_us=np.nan if tau is None else tau)
        try:
            plot_fit(x, z, fit, tau, os.path.join(self.dir, "fits", name + ".png"), rec)
        except Exception as e:  # a figure must never stop a sweep
            self.log(f"fit figure for {name} failed: {type(e).__name__}: {e}")
        self.rows.append({**rec, "power_idx": idx, "_name": name})
        self.write_csv()

    def write_csv(self):
        rows = sorted(self.rows, key=lambda r: -float(r.get("power_rel_dB", np.nan)))
        with open(os.path.join(self.dir, f"fit_results_freq_{self.tag}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(CSV_COLS)
            for i, r in enumerate(rows):
                out = []
                for c in CSV_COLS:
                    v = i if c == "power_idx" else r.get(c, "")
                    out.append(f"{v:.9g}" if isinstance(v, (float, np.floating)) else v)
                w.writerow(out)

    # -------------------------------------------------------------- whole sweep
    def save_plots(self, records, tls, temp, calibrated):
        try:
            plot_qi_vs_photon(records, tls, temp, calibrated, os.path.join(self.dir, f"Qi_vs_photon_{self.tag}.png"))
        except Exception as e:
            self.log(f"Qi figure failed: {type(e).__name__}: {e}")
        try:
            plot_all_scans(self.dir, os.path.join(self.dir, f"Data_{self.tag}.png"))
        except Exception as e:
            self.log(f"overlay figure failed: {type(e).__name__}: {e}")


def _normalised(x, z, fit, tau):
    """Delay removed and divided by the fitted background a e^{i alpha}."""
    t = fit.get("tau", tau if tau is not None else 0.0)
    f_ref = fit.get("f_ref", float(np.mean(x)))
    return z * np.exp(2j * np.pi * (x - f_ref) * t) / (fit["a"] * np.exp(1j * fit["alpha"]))


def plot_fit(x, z, fit, tau, path, rec=None):
    """3-panel figure of one scan: |S21| (dB) and phase against frequency offset, and the IQ circle, with the fit."""
    ok = fit.get("success") and np.isfinite(fit.get("Ql", np.nan))
    fig = plt.figure(figsize=(11, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.12, wspace=0.3)
    ax_a = fig.add_subplot(gs[0, 0]); ax_p = fig.add_subplot(gs[1, 0], sharex=ax_a); ax_c = fig.add_subplot(gs[:, 1])
    fr = fit["fr"] if ok else float(np.mean(x))
    off = 1e3 * (x - fr)
    if ok:
        zn = _normalised(x, z, fit, tau)
        kap = fit["fr"] / fit["Ql"]
        ff = np.linspace(x.min(), x.max(), 600)
        zf = rd.dcm(ff, fit["fr"], fit["Ql"], fit["Qc"], fit["phi"])
        zc = rd.dcm(np.linspace(fit["fr"] - 50 * kap, fit["fr"] + 50 * kap, 3000), fit["fr"], fit["Ql"], fit["Qc"], fit["phi"])
    else:
        zn = z / np.median(np.abs(np.r_[z[:8], z[-8:]]))
    ax_a.plot(off, 20 * np.log10(np.abs(zn)), ".", ms=4, label="Data")
    ax_p.plot(off, np.unwrap(np.angle(zn)), ".", ms=4)
    ax_c.plot(zn.real, zn.imag, ".", ms=4)
    if ok:
        lab = (f"DCM fit: Qi {fit['Qi']:.3g} ± {100 * fit.get('Qi_err', np.nan) / fit['Qi']:.1f} %, |Qc| {fit['Qc']:.3g}, "
               f"φ {fit['phi']:+.3f}")
        ax_a.plot(1e3 * (ff - fr), 20 * np.log10(np.abs(zf)), "-", color="C3", lw=1.5, label=lab)
        ax_p.plot(1e3 * (ff - fr), np.unwrap(np.angle(zf)), "-", color="C3", lw=1.5)
        ax_c.plot(zc.real, zc.imag, "-", color="C3", lw=1.5)
        ax_c.plot([1], [0], "P", color="k", ms=8)
    ax_a.set_ylabel("|S21| (dB, normalized)"); ax_p.set_ylabel("Phase of S21 (rad)")
    ax_p.set_xlabel("Frequency offset (kHz)")
    ax_c.set_xlabel("Re S21 (normalized)"); ax_c.set_ylabel("Im S21 (normalized)")
    ax_c.set_aspect("equal", adjustable="datalim")
    plt.setp(ax_a.get_xticklabels(), visible=False)
    info = ""
    if rec:
        info = (f"{rec.get('phase', '')} scan, P at device {rec.get('power_at_device_dBm', np.nan):.1f} dBm, "
                f"n {rec.get('photon_number', np.nan):.3g}, {rec.get('averages', '')} averages "
                f"({rec.get('reps', '')} shots x {rec.get('n_windows', 1)} windows of {rec.get('length_us', np.nan):g} us), "
                f"dwell {rec.get('dwell_us', 0):.0f} us")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0, -1.45), fontsize=8, title=info, title_fontsize=8)
    fig.savefig(path, dpi=100, bbox_inches="tight"); plt.close(fig)


def plot_qi_vs_photon(records, tls, temp, calibrated, path):
    from . import tls_power_sweep as tps
    ok = [r for r in records if np.isfinite(r.get("q_internal", np.nan)) and np.isfinite(r.get("photon_number", np.nan))
          and r.get("q_internal_err", np.inf) < 0.5 * r.get("q_internal", 0) and r.get("phase") in ("A", "B", "C")]
    if not ok:
        return
    n = np.array([r["photon_number"] for r in ok]); qi = np.array([r["q_internal"] for r in ok])
    e = np.array([r["q_internal_err"] for r in ok])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(n, qi, yerr=e, fmt="o", ms=5, label="Locked DCM fits")
    if tls and tls.get("success"):
        nn = np.logspace(np.log10(max(n.min() / 3, 1e-4)), np.log10(n.max() * 3), 200)
        fr = float(np.median([r["frequency_MHz"] for r in ok]))
        ax.plot(nn, tps.qi_model(nn, fr, temp, tls["Qtls0"], tls["Qother"], tls["nc"], tls["beta"]), "-", label="TLS model")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Photon number" if calibrated else "Relative photon number"); ax.set_ylabel("Internal quality factor")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def plot_all_scans(run_dir, path):
    """Every scan of the sweep overlaid, normalised by its own fit (from data/*.npz)."""
    files = sorted(f for f in os.listdir(os.path.join(run_dir, "data")) if f.endswith(".npz"))
    scans = []
    for fn in files:
        d = np.load(os.path.join(run_dir, "data", fn), allow_pickle=False)
        rec, fit = json.loads(str(d["record"])), json.loads(str(d["fit"]))
        if fit.get("success") and rec.get("phase") in ("A", "B", "C"):
            scans.append((float(rec.get("power_at_device_dBm", rec.get("power_rel_dB", np.nan))), d["freq_MHz"],
                          d["I"] + 1j * d["Q"], fit, float(d["delay_us"])))
    if not scans:
        return
    scans.sort(key=lambda s: -s[0])
    fig = plt.figure(figsize=(12, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.12, wspace=0.3)
    ax_a = fig.add_subplot(gs[0, 0]); ax_p = fig.add_subplot(gs[1, 0], sharex=ax_a); ax_c = fig.add_subplot(gs[:, 1])
    cmap = plt.get_cmap("viridis")
    p_all = np.array([s[0] for s in scans]); norm = plt.Normalize(np.nanmin(p_all), np.nanmax(p_all))
    for p, x, z, fit, tau in scans:
        zn = _normalised(x, z, fit, None if np.isnan(tau) else tau)
        c = cmap(norm(p)); off = 1e3 * (x - fit["fr"])
        ax_a.plot(off, 20 * np.log10(np.abs(zn)), "-", color=c, lw=0.8)
        ax_p.plot(off, np.unwrap(np.angle(zn)), "-", color=c, lw=0.8)
        ax_c.plot(zn.real, zn.imag, "-", color=c, lw=0.8)
    ax_a.set_ylabel("|S21| (dB, normalized)"); ax_p.set_ylabel("Phase of S21 (rad)")
    ax_p.set_xlabel("Frequency offset (kHz)")
    ax_c.set_xlabel("Re S21 (normalized)"); ax_c.set_ylabel("Im S21 (normalized)"); ax_c.set_aspect("equal", adjustable="datalim")
    plt.setp(ax_a.get_xticklabels(), visible=False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax_c, fraction=0.046, pad=0.04); cb.set_label("Power at the device (dBm)")
    fig.savefig(path, dpi=100, bbox_inches="tight"); plt.close(fig)
