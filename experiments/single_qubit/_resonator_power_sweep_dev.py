"""Adaptive resonator power sweep for TLS loss, on QICK.

Port of the VNA power sweep `power_sweep_v2` of resonators_complete (S. Harvey; docs/power-sweep.md,
docs/averaging.md, docs/tls-analysis.md, docs/data-and-notion.md) to an RFSoC with the RF board:

1. Phase A (locate, lock): a wide scan (span_kappa_a linewidths) at the start power, fitted with the complex DCM
   model with the delay free -> fr, Ql, |Qc|, phi. A narrow scan (span_kappa linewidths, the layout of every later
   point) at the same power then fixes the delay of that layout: on an evenly spaced QICK sweep the delay only counts
   modulo 1/df, so it is fitted once per layout and stable between scans (bf1_soc, 2026-11-29).
2. Phase B (up-probe): power steps of -power_step_db up to the largest power (gain_max at the config attenuation);
   stops, and drops the point, once Qi falls below up_qi_discard x its running maximum (nonlinearity or heating).
3. Phase C (down-sweep): steps of power_step_db from Phase A. Each scan is fitted with |Qc|, phi and the delay held
   (fr, Ql and the complex background a e^{i alpha} free, which absorbs a step attenuator's phase change). The
   averages per scan come from the Cramer-Rao bound of Qi for the target error (M = var / (2 SNR1^2 eps^2), SNR1
   from the previous scan scaled to this power); the target steps 2 % -> 2.4 % -> 3 % once a scan would take 8 / 23
   min.
4. Stop: TLS fit resolved Q_TLS,0 on its plateau ("converged") or cannot ("tls_unresolved", analysis/
   tls_power_sweep.py), photon number below min_photons, resonator time above max_res_min, or a scan that would
   need more than max_scan_min for a usable error ("cost_ceiling").

QICK specifics:
- Settling dwell: QICK restarts the drive phase with every pulse, so each shot starts from a field that has to
  ring up to the new steady state, and a window that opens with the pulse averages that ring-up. That capped every
  80 us observer fit near Qi 8e5; with a dwell of >= 5 ring times, Ql/(pi f) each, the same lines read 3-4e7
  (bf1_soc, 2026-11-30). Every scan plays the tone (continuous, ResSpec long_pulse) for `dwell` us before the first
  ADC window, the analogue of the VNA dwell, and then reads n_windows back-to-back windows on the same tone (ResSpec
  n_windows), so the dwell is paid once per shot. "Averages" below count windows.
- Power from the DAC gain (at most gain_max: the output is not linear at full scale) and the two RF-board step
  attenuators of the line's DAC chain (63.5 dB in all).
- The RF-board ADC filter as a bandpass on the resonator (its bypass path loses ~20 dB of signal on bf1_soc).
- Linear tProc frequency sweeps (for a locked fit a 3-linewidth linear span is as efficient as the homophase layout).

Photon number n = 2 Ql^2 P_in / (|Qc| hbar w^2) needs the power at the device for gain 1 at the config attenuation
(p_in_g1_dbm, or device.observer.p_in_g1_dbm for an observer resonator); without it the photon numbers are relative
(P_in for gain 1 taken as 1 mW) and the TLS stop is off.

Files (analysis/power_sweep_io.py, as resonators_complete lays them out): <expt_path>/power_sweep/<stamp>_<f>MHz/
with data/ (every scan's raw S21), fits/ (a fit figure per scan), fit_results_freq_<f>MHz.csv (one row per power
point), summary.json, config.json, measurement_log.txt and the Qi-vs-photon and all-scans figures."""
import json, math, time
import numpy as np
import matplotlib.pyplot as plt

from ..general.qick_experiment import QickExperiment
from .resonator_spectroscopy import ResSpec
from ...analysis import resonator_dcm as rd
from ...analysis import tls_power_sweep as tps
from ...analysis import power_sweep_io as pio
from ...helpers import config, rfboard


class ResonatorPowerSweep(QickExperiment):
    """Adaptive power sweep of one resonator on line qi (its readout DAC and ADC). See the module docstring.

    After acquire(): self.records (one dict per scan: phase A-wide / A / B / C, power relative to gain 0.5 at the
    config attenuation and at the device, photon number, averages, dwell, fr, Ql, Qi, Qi_err, Qc, noise, minutes,
    ...), self.lock (Qc, phi, delay), self.stop_reason, self.stop_checks and self.files (the run folder); self.data
    holds the main columns as arrays. After analyze(): self.tls (TLS fit) and self.qa (checks and advice)."""

    def __init__(self, cfg_dict, qi=0, go=True, params={}, prefix=None, progress=True, display=True, check_params=True):
        prefix = prefix or f"resonator_power_sweep_qubit{qi}"
        super().__init__(cfg_dict=cfg_dict, qi=qi, prefix=prefix, progress=progress, check_params=check_params)
        self.cfg_dict = cfg_dict
        ro = self.cfg.device.readout
        params_def = {
            "center": float(ro.frequency[qi]),   # MHz, resonance guess
            "kappa": float(ro.kappa[qi]),        # MHz, linewidth guess
            "span_kappa": 3.0,                   # span of the locked scans, in linewidths
            "span_kappa_a": 8.0,                 # span of the Phase A wide scan
            "expts": 101,
            "length": 200.0,                     # us per ADC window (<= 213 us on the dyn/PFB readouts)
            "final_delay": 5.0,
            # settling dwell (us of continuous tone before the first window); None = dwell_rings ring times,
            # Ql/(pi f) each, of the last good fit's Ql, clipped to [dwell_min, dwell_max]. The Phase A wide scan
            # starts at dwell_a and is repeated with a longer dwell if its own Ql asks for one.
            "dwell": None,
            "dwell_a": 1000.0,
            "dwell_rings": 6.0,
            "dwell_min": 300.0,
            "dwell_max": 2500.0,
            # ADC windows per shot after the dwell (None = enough to keep the dwell near 1/3 of the shot)
            "n_windows": None,
            "n_windows_max": 10,
            "gain_max": 0.5,
            "n_start": 1e4,                      # photons at Phase A (with a power calibration)
            "p_start_rel_db": -10.0,             # Phase A power without one (relative to gain 0.5, config attenuation)
            "power_step_db": -4.0,
            "up_probe": True,
            "up_qi_discard": 0.95,
            # up-probe also stops (point dropped) once Qi_err > up_err_excess x the predicted error with the residual
            # within 1.5 linewidths > up_resid_ratio x the one beyond 3: a Kerr-distorted line (4 kHz lines on S130
            # Quad2, 11-30: from ~3e5 photons, where the fitted Qi ran up 3.8e7 -> 6.6e7)
            "up_err_excess": 2.5,
            "up_resid_ratio": 2.0,
            "max_up_steps": 15,
            "min_photons": 0.01,
            "qi_errors": [0.02, 0.024, 0.03],    # target fractional Qi error per scan, relaxed one way ...
            "qi_error_after_min": [8.0, 23.0],   # ... once a scan at the current target would take this long
            "qi_error_a": 0.01,                  # Phase A narrow scan (sets the delay)
            "reps_a": 300,                       # window averages of the Phase A wide scan
            "reps_min": 50,                      # fewest window averages of a scan
            "reps_round": 41933,                 # largest ADC triggers per frequency point and acquisition round
            "max_scan_min": 45.0,
            "max_res_min": 120.0,
            "adc_filter_bw": 0.5,                # GHz, bandpass on the resonator (0 = keep the config filter)
            "p_in_g1_dbm": None,                 # power at the device for gain 1 at the config attenuation
            "temp": 0.04,                        # K, for the TLS model
            "tls_stop": True,
            "conv_qtls0_err": 0.10,              # TLS stop thresholds (resonators_complete defaults)
            "conv_qtls0_rel": 0.06,
            "conv_plateau": 0.95,
            "qubit": [qi],
        }
        params = {**params_def, **params}
        self.cfg.expt = params
        self.check_params(params_def)
        if go:
            self.acquire(progress=progress)
            self.analyze()
            if display:
                self.display()
            self.save_data()

    # ---------------------------------------------------------------- hardware helpers
    def _line(self):
        qi = self.cfg.expt.qubit[0]
        hw = self.cfg.hw.soc
        dac_ch, adc_ch = int(hw.dacs.readout.ch[qi]), int(hw.adcs.readout.ch[qi])
        shared = "qubit" in hw.dacs and int(hw.dacs.qubit.ch[qi]) == dac_ch
        chain = hw.dacs.qubit if shared else hw.dacs.readout
        a1, a2 = float(chain.attn1[qi]), float(chain.attn2[qi])
        loop = bool("type" in hw.adcs.readout and hw.adcs.readout.type[qi] == "std")
        return dac_ch, adc_ch, a1, a2, loop

    def _iq_mirrored(self, f_mhz):
        """True when the readout returns the complex conjugate of S21 at f_mhz: a PFB readout with f in an even
        Nyquist zone of its ADC (f mod fs > fs/2), where the sampled spectrum is mirrored and the PFB path does not
        undo it (the dyn readouts do). Seen on bf1_soc ro 2 (axis_pfb_readout_v4, ADC 21, fs 2457.6 MHz) above
        6144 MHz: the circle runs backwards and the DCM fit lands on a broad dip outside the scan."""
        try:
            r = self.cfg_dict["soc"]["readouts"][self._line()[1]]
            if "pfb" not in str(r["ro_type"]):
                return False
            fs = float(r["fs"])
        except (KeyError, IndexError, TypeError):
            return False
        return bool((f_mhz % fs) > fs / 2)

    @staticmethod
    def _sane(fit, x):
        """A full fit that found the line: converged, Qi > 0, fr inside the scanned window, kappa not far above it."""
        return bool(fit.get("success") and np.isfinite(fit.get("Qi", np.nan)) and fit["Qi"] > 0
                    and x.min() <= fit["fr"] <= x.max() and fit["kappa"] < 3 * (x.max() - x.min()))

    def _p_in_g1_w(self):
        """Power at the device (W) for gain 1 at the config attenuation, and whether it is calibrated."""
        e = self.cfg.expt
        p = e.p_in_g1_dbm
        if p is None and "observer" in self.cfg.device and "p_in_g1_dbm" in self.cfg.device.observer:
            obs = self.cfg.device.observer
            d = [abs(f - e.center) for f in obs.frequency]
            i = int(np.argmin(d))
            if d[i] < 0.3 and obs.p_in_g1_dbm[i] is not None:
                p = float(obs.p_in_g1_dbm[i])
        if p is None:
            return 1e-3, False
        return 10 ** (p / 10) * 1e-3, True

    def _gain_extra(self, p_rel_db, extra_max):
        """DAC gain, extra attenuation and the power actually set, for p_rel_db relative to gain 0.5 at the config
        attenuation: attenuation first (0.25 dB steps), then a lower gain."""
        p_top = 20 * math.log10(self.cfg.expt.gain_max / 0.5)
        p_rel_db = min(p_rel_db, p_top)
        extra = min(extra_max, max(0.0, math.ceil((p_top - p_rel_db) * 4 - 1e-6) / 4))
        g = 0.5 * 10 ** ((p_rel_db + extra) / 20)
        g = float(min(g, self.cfg.expt.gain_max))
        return g, float(extra), float(20 * math.log10(g / 0.5) - extra)

    def _n_win(self, dwell):
        e = self.cfg.expt
        if e.n_windows is not None:
            return int(e.n_windows)
        return int(max(1, min(e.n_windows_max, math.ceil(2 * dwell / e.length))))

    def _split(self, averages, dwell):
        """(reps, rounds, windows per shot) for `averages` window averages per point."""
        e = self.cfg.expt
        n = self._n_win(dwell)
        shots = max(1, math.ceil(averages / n))
        rounds = max(1, math.ceil(shots / max(1, e.reps_round // n)))
        return int(math.ceil(shots / rounds)), int(rounds), n

    def _scan(self, soc, center, span, gain, extra, averages, dwell):
        """One linear frequency scan; returns (f MHz, complex S21, ResSpec file, window averages done). S21 is
        conjugated back when the readout mirrors it (self.iq_conj, see _iq_mirrored); the ResSpec file keeps the raw IQ."""
        dac_ch, adc_ch, a1_0, a2_0, loop = self._line()
        tot = a1_0 + a2_0 + extra
        a1 = min(31.75, tot); a2 = min(31.75, tot - a1)
        soc.rfb_set_gen_rf(dac_ch, round(a1 * 4) / 4, round(a2 * 4) / 4)
        qi = self.cfg.expt.qubit[0]
        e = self.cfg.expt
        reps, rounds, n = self._split(averages, dwell)
        rs = ResSpec(self.cfg_dict, qi=qi, style="fine", display=False, progress=False, params={
            "center": float(center), "span": float(span), "expts": int(e.expts), "gain": float(gain), "length": float(e.length),
            "final_delay": float(e.final_delay), "reps": reps, "rounds": rounds, "loop": loop,
            "dwell": float(dwell), "n_windows": n})
        x = np.asarray(rs.data["xpts"], float).ravel()[1:-1]
        z = (np.asarray(rs.data["avgi"], float) + 1j * np.asarray(rs.data["avgq"], float)).ravel()[1:-1]
        if getattr(self, "iq_conj", False):
            z = np.conj(z)
        return x, z, rs.fname, reps * rounds * n

    def _dwell_for(self, ql, fr_mhz):
        """Settling dwell (us): the fixed value if given, else dwell_rings ring times Ql/(pi f), clipped."""
        e = self.cfg.expt
        if e.dwell is not None:
            return float(e.dwell)
        ring = ql / (np.pi * fr_mhz)  # us (f in MHz)
        return float(np.clip(e.dwell_rings * ring, e.dwell_min, e.dwell_max))

    def _t_avg_min(self, dwell):
        """Minutes per window average over the whole scan (dwell shared by the windows of a shot)."""
        e = self.cfg.expt
        n = self._n_win(dwell)
        return e.expts * (dwell + n * (e.length + 1.0) + e.final_delay) / n * 1e-6 / 60

    LOOP_OVERHEAD_S = 0.075  # per frequency point and round in loop mode (PFB readout), bf1_soc

    def _shots(self, var_unit, snr1, eps, dwell):
        """(window averages, minutes, capped) for a fractional Qi error eps, within max_scan_min (loop mode pays
        LOOP_OVERHEAD_S per point and round)."""
        e = self.cfg.expt
        loop = self._line()[4]
        t_avg = self._t_avg_min(dwell)
        ovh = e.expts * self.LOOP_OVERHEAD_S / 60 if loop else 0.0  # minutes per round
        m = rd.averages_for(var_unit, snr1, eps) if snr1 and np.isfinite(var_unit) else e.reps_a
        m_cap = max(e.reps_min, (e.max_scan_min - self._split(m, dwell)[1] * ovh) / t_avg)
        capped = m > m_cap
        m = int(max(e.reps_min, min(m, m_cap)))
        return m, m * t_avg + self._split(m, dwell)[1] * ovh, capped

    # ---------------------------------------------------------------- acquisition
    def acquire(self, progress=True):
        e = self.cfg.expt
        qi = e.qubit[0]
        soc = self.im[self.cfg.aliases.soc]
        dac_ch, adc_ch, a1_0, a2_0, loop = self._line()
        extra_max = math.floor((63.5 - a1_0 - a2_0) * 4) / 4
        p1_w, calibrated = self._p_in_g1_w()
        self.p1_w, self.calibrated = p1_w, calibrated
        t_start = time.time()
        rec, stop, self.lock, self.stop_checks = [], None, {}, []
        self.records, self.stop_reason = rec, None
        self.files = pio.SweepFiles(self.path, e.center)
        self.files.save_config(e, {"line": {"dac_ch": dac_ch, "adc_ch": adc_ch, "attn_config_dB": [a1_0, a2_0],
                                            "loop": loop, "p_in_g1_dbm": 10 * math.log10(p1_w / 1e-3),
                                            "calibrated": calibrated}, "config_file": self.config_file})

        def say(msg):
            if progress:
                print(msg, flush=True)
            self.files.log(msg)

        def keep(phase, fn, fit, g, extra, p_rel, avg, t0, dwell, x, z, tau, eps_pred=np.nan):
            r = self._record(phase, fn, fit, g, extra, p_rel, avg, p1_w, t0, dwell, tau, eps_pred)
            try:
                r["resid_near"], r["resid_far"] = rd.residual_split(x, z, fit, tau)
            except Exception:
                r["resid_near"], r["resid_far"] = np.nan, np.nan
            rec.append(r)
            self.files.save_scan(len(rec) - 1, r, x, z, fit, tau if phase[0] in ("B", "C") else None, self.lock)
            self.files.save_summary(self._summary(rec, stop))
            return r

        say(f"ResonatorPowerSweep {e.center:.4f} MHz on DAC {dac_ch} / ADC {adc_ch}, run folder {self.files.dir}")
        self.iq_conj = self._iq_mirrored(e.center)
        if self.iq_conj:
            say("  PFB readout in an even Nyquist zone of its ADC: S21 comes back conjugated, so every scan is "
                "conjugated back before fitting")
        try:
            rfboard.activate_qubit_rf(qi, soc, config.load(self.config_file), cfg_file=self.config_file)
            if e.adc_filter_bw:
                soc.rfb_set_ro_filter(adc_ch, fc=e.center / 1000, ftype="bandpass", bw=float(e.adc_filter_bw))
            # ---- Phase A: power for n_start (guessing Ql from kappa and Qc = 2 Ql), wide full fit with the delay free
            if calibrated:
                ql_g = e.center / e.kappa
                w = 2 * np.pi * e.center * 1e6
                p_need = e.n_start * (2 * ql_g) * rd.HBAR * w ** 2 / (2 * ql_g ** 2)
                p_rel = 10 * math.log10(p_need / (p1_w / 4))
            else:
                p_rel = e.p_start_rel_db
            g, extra, p_a = self._gain_extra(p_rel, extra_max)
            dwell = float(e.dwell) if e.dwell is not None else float(e.dwell_a)
            center, kappa = e.center, e.kappa
            # repeat while the fitted Ql asks for a longer dwell than was used, or the fitted linewidth is far from
            # the guess (a guess from capped fits is 2-4x too wide: few points across the line, a loose |Qc| lock)
            for attempt in range(3):
                t0 = time.time()
                x, z, fn, avg = self._scan(soc, center, e.span_kappa_a * kappa, g, extra, e.reps_a, dwell)
                ex = (center - 1.5 * kappa, center + 1.5 * kappa)
                fa = rd.fit_dcm(x, z, fit_tau=True, tau0=rd.fit_delay(x, z, exclude=ex))
                # the other orientation too: a mirrored readout makes the circle run backwards, which no DCM fits
                fc = rd.fit_dcm(x, np.conj(z), fit_tau=True, tau0=rd.fit_delay(x, np.conj(z), exclude=ex))
                if self._sane(fc, x) and (not self._sane(fa, x) or fc["chi2_red"] < 0.1 * fa["chi2_red"]):
                    self.iq_conj = not self.iq_conj
                    say(f"  S21 fits {fa.get('chi2_red', np.nan) / fc['chi2_red']:.3g}x better conjugated: "
                        f"{'conjugating' if self.iq_conj else 'no longer conjugating'} every scan")
                    z, fa = np.conj(z), fc
                if not self._sane(fa, x):
                    raise RuntimeError(f"Phase A fit failed at {center:.4f} MHz")
                need = self._dwell_for(fa["Ql"], fa["fr"])
                self.lock = {"Qc": fa["Qc"], "phi": fa["phi"], "kappa_a": fa["kappa"], "tau_wide": fa["tau"],
                             "Qi_a_wide": fa["Qi"], "iq_conj": bool(self.iq_conj)}
                keep("A-wide", fn, fa, g, extra, p_a, avg, t0, dwell, x, z, None)
                say(f"Phase A wide at P {p_a:+.1f} dB, dwell {dwell:.0f} us: fr {fa['fr']:.5f} MHz, Ql {fa['Ql']:.3g}, "
                    f"Qi {fa['Qi']:.3g}, |Qc| {fa['Qc']:.3g}, kappa {1e3 * fa['kappa']:.2f} kHz (dwell needed {need:.0f} us)")
                if abs(fa["fr"] - center) < 2 * kappa:
                    center = fa["fr"]
                longer = need > 1.05 * dwell and e.dwell is None and dwell < e.dwell_max
                rescale = not 0.6 < fa["kappa"] / kappa < 1.7
                if attempt == 2 or not (longer or rescale):
                    break
                dwell, kappa = max(dwell, need) if longer else dwell, fa["kappa"]
                say(f"  repeating the wide scan: dwell {dwell:.0f} us, span {e.span_kappa_a:g} x {1e3 * kappa:.2f} kHz")
            kappa, center = fa["kappa"], fa["fr"]
            span = e.span_kappa * kappa
            self.lock["span"] = span
            # narrow scan at the same power: the delay of the locked layout (Qc, phi held)
            ql_last = fa["Ql"]
            dwell = self._dwell_for(ql_last, center)
            snr1 = 1 / (math.sqrt(2) * fa["noise"] * math.sqrt(avg))
            var = rd.qi_variance(rd.linear_freqs(center, kappa, int(e.expts) - 2, e.span_kappa), fa, rd.FREE_LOCKED)
            m, tmin, _ = self._shots(var, snr1, e.qi_error_a, dwell)
            t0 = time.time()
            x, z, fn, avg = self._scan(soc, center, span, g, extra, m, dwell)
            # delay seed from the phase slope; on a wide layout (>= 5 linewidths) leave out the resonance's own phase
            ex = (center - 1.5 * kappa, center + 1.5 * kappa) if e.span_kappa >= 5 else None
            fl = rd.fit_dcm(x, z, fixed={"Qc": fa["Qc"], "phi": fa["phi"]}, fit_tau=True, tau0=rd.fit_delay(x, z, exclude=ex))
            if not fl.get("success"):
                raise RuntimeError("Phase A narrow fit failed")
            self.lock.update({"tau": fl["tau"], "Qi_a_narrow": fl["Qi"]})
            ra = keep("A", fn, fl, g, extra, p_a, avg, t0, dwell, x, z, None)
            say(f"Phase A at P {p_a:+.1f} dB: fr {center:.5f} MHz, Qi {fa['Qi']:.3g} (wide, all free) / {fl['Qi']:.3g} "
                f"(narrow, locked), |Qc| {fa['Qc']:.3g}, phi {fa['phi']:+.3f}, delay {fl['tau']:.3f} us, "
                f"dwell {dwell:.0f} us x {self._n_win(dwell)} windows, n {ra['n']:.3g}")
            ql_last = fl["Ql"]
            ref_fit, ref_avg, ref_p, ref_ql = fl, avg, p_a, ql_last

            def predict(p_set, last, last_avg, last_p):
                """Single-window SNR at p_set (from the last scan's residual noise, SNR^2 ~ power) and the unit-noise
                Qi variance of the locked layout at the last fit."""
                snr1 = 1 / (math.sqrt(2) * last["noise"] * math.sqrt(last_avg)) * 10 ** ((p_set - last_p) / 20)
                var = rd.qi_variance(rd.linear_freqs(center, last["kappa"], int(e.expts) - 2, span / last["kappa"]),
                                     {**last, "Qc": self.lock["Qc"], "phi": self.lock["phi"]}, rd.FREE_LOCKED)
                return snr1, var

            # ---- Phase B: up-probe
            if e.up_probe:
                last, last_avg, last_p, qi_up = fl, avg, p_a, [fl["Qi"]]
                for _ in range(int(e.max_up_steps)):
                    g, extra, p_up = self._gain_extra(last_p - e.power_step_db, extra_max)
                    if p_up <= last_p + 0.01:
                        break
                    dwell = self._dwell_for(ql_last, center)
                    snr1, var = predict(p_up, last, last_avg, last_p)
                    m, tmin, _ = self._shots(var, snr1, e.qi_errors[0], dwell)
                    eps_pred = math.sqrt(var / (2 * snr1 ** 2 * m))
                    t0 = time.time()
                    fit, fn, x, z, avg = self._locked_fit(soc, center, span, g, extra, m, dwell)
                    why = None
                    if not self._good(fit):
                        why = "fit failed"
                    elif fit["Qi"] < e.up_qi_discard * max(qi_up):
                        why = f"Qi {fit['Qi']:.3g} below {e.up_qi_discard:g} x max {max(qi_up):.3g}"
                    else:  # the line no longer has the DCM shape (Kerr distortion): error well above the prediction
                        s_near, s_far = rd.residual_split(x, z, fit, self.lock["tau"])
                        err = fit["Qi_err"] / fit["Qi"]
                        if err > e.up_err_excess * eps_pred and s_near > e.up_resid_ratio * s_far:
                            why = (f"distorted line: Qi error {100 * err:.1f} % vs {100 * eps_pred:.1f} % predicted, "
                                   f"residual near resonance {s_near / s_far:.1f}x the off-resonance one")
                    if why:
                        if self._good(fit):  # kept on file, out of the fits
                            keep("B-drop", fn, fit, g, extra, p_up, avg, t0, dwell, x, z, self.lock["tau"], eps_pred)
                        say(f"  up-probe stops at P {p_up:+.1f} dB ({why}); point dropped")
                        break
                    r = keep("B", fn, fit, g, extra, p_up, avg, t0, dwell, x, z, self.lock["tau"], eps_pred)
                    qi_up.append(fit["Qi"]); last, last_avg, last_p = fit, avg, p_up
                    ql_last = fit["Ql"]
                    say(f"  up P {p_up:+6.1f} dB: n {r['n']:.3g}, Qi {fit['Qi']:.3g} +- {100 * fit['Qi_err'] / fit['Qi']:.1f} %, "
                        f"dwell {dwell:.0f} us, {r['minutes']:.1f} min")
            # ---- Phase C: down-sweep from Phase A
            last, last_avg, last_p, ql_last = ref_fit, ref_avg, ref_p, ref_ql
            level = 0
            n_last = ra["n"]
            while True:
                g, extra, p_next = self._gain_extra(last_p + e.power_step_db, extra_max)
                if p_next >= last_p - 0.01 or g < 1e-3:  # below ~1e-3 the 14-bit DAC tone is a few LSB
                    stop = "power_floor"; break
                dwell = self._dwell_for(ql_last, center)
                snr1, var = predict(p_next, last, last_avg, last_p)
                while True:  # one-way relaxation of the target error
                    m, tmin, capped = self._shots(var, snr1, e.qi_errors[level], dwell)
                    if level < len(e.qi_errors) - 1 and tmin >= e.qi_error_after_min[level]:
                        level += 1; continue
                    break
                eps_pred = math.sqrt(var / (2 * snr1 ** 2 * m))
                elapsed = (time.time() - t_start) / 60
                n_next = n_last * 10 ** ((p_next - last_p) / 10)
                if e.tls_stop and calibrated and n_last < 2:
                    plan, nn, tt = [], n_next, tmin
                    while True:  # the rest of the schedule: n down by the step, time up by its inverse
                        nn *= 10 ** (e.power_step_db / 10); tt *= 10 ** (-e.power_step_db / 10)
                        if nn < e.min_photons or elapsed + tmin + sum(t for _, t in plan) + tt > e.max_res_min:
                            break
                        plan.append((nn, tt))
                    chk = tps.stop_check(self._tls_input(rec), e, self.stop_checks, elapsed, tmin, n_next, plan)
                    self.stop_checks.append(chk)
                    if chk.get("stop"):
                        stop = chk["reason"]; break
                if elapsed + tmin > e.max_res_min:
                    stop = "max_time"; break
                if capped and eps_pred > 3 * e.qi_errors[-1]:
                    stop = "cost_ceiling"; break
                t0 = time.time()
                fit, fn, x, z, avg = self._locked_fit(soc, center, span, g, extra, m, dwell)
                r = keep("C", fn, fit, g, extra, p_next, avg, t0, dwell, x, z, self.lock["tau"], eps_pred)
                say(f"  P {p_next:+6.1f} dB (gain {g:.3g}, +{extra:g} dB), {avg} averages, dwell {dwell:.0f} us x "
                    f"{self._n_win(dwell)} windows, {r['minutes']:.1f} min: n {r['n']:.3g}, Qi {r['Qi']:.3g} +- "
                    f"{100 * r['Qi_err'] / r['Qi']:.1f} % (predicted {100 * eps_pred:.1f} %)")
                last_p = p_next
                if self._good(fit):
                    last, last_avg = fit, avg
                    n_last = r["n"]
                    ql_last = fit["Ql"]
                    if abs(fit["fr"] - center) < span / 3:
                        center = fit["fr"]
                else:
                    n_last = n_next
                if np.isfinite(r["n"]) and r["n"] < e.min_photons:
                    stop = "min_photon_number"; break
        except Exception as ex:
            stop = f"error: {type(ex).__name__}: {ex}"
            say(stop)
        finally:
            try:  # the periodic readout tone keeps playing after the program ends: stop every generator
                soc.reset_gens()
            except Exception as ex:
                say(f"reset_gens failed: {type(ex).__name__}: {ex}")
            rfboard.activate_qubit_rf(qi, soc, config.load(self.config_file), cfg_file=self.config_file)
        self.stop_reason = stop
        say(f"stop: {stop}")
        self.files.save_summary(self._summary(rec, stop))
        keys = ("p_rel_db", "gain", "extra_db", "averages", "fr", "Ql", "Qi", "Qi_err", "n", "noise", "minutes",
                "eps_pred", "dwell_us", "n_windows", "power_at_device_dBm")
        self.data = {k: np.array([r.get(k, np.nan) for r in rec], float) for k in keys}
        self.data["phase_code"] = np.array([{"A-wide": 0, "A": 1, "B": 2, "C": 3, "B-drop": 4}[r["phase"]] for r in rec],
                                           float)
        self.data["calibrated"] = float(calibrated)
        for k, v in self.lock.items():
            self.data["lock_" + k] = float(v)
        return self.data

    def _locked_fit(self, soc, center, span, g, extra, averages, dwell):
        x, z, fn, avg = self._scan(soc, center, span, g, extra, averages, dwell)
        zc = rd.remove_delay(x, z, self.lock["tau"])
        fit = rd.fit_dcm(x, zc, fixed={"Qc": self.lock["Qc"], "phi": self.lock["phi"]})
        return fit, fn, x, z, avg

    @staticmethod
    def _good(fit):
        return bool(fit.get("success") and np.isfinite(fit.get("Qi", np.nan)) and fit["Qi"] > 0
                    and fit["Qi_err"] < 0.5 * fit["Qi"])

    def _record(self, phase, fn, fit, g, extra, p_rel, avg, p1_w, t0, dwell, tau, eps_pred=np.nan):
        p_in = p1_w * g ** 2 * 10 ** (-extra / 10)
        ql, qc = fit.get("Ql", np.nan), self.lock.get("Qc", fit.get("Qc", np.nan))
        n = rd.photon_number(p_in, fit.get("fr", np.nan), ql, qc) if np.isfinite(ql) else np.nan
        delay = fit.get("tau", tau if tau is not None else np.nan)
        nw = self._n_win(dwell)
        r = {"phase": phase, "fname": fn, "gain": g, "extra_db": extra, "p_rel_db": p_rel, "averages": int(avg),
             "reps": int(avg // nw), "n_windows": nw, "fr": fit.get("fr", np.nan), "Ql": ql, "Qi": fit.get("Qi", np.nan),
             "Qi_err": fit.get("Qi_err", np.nan), "Qc": fit.get("Qc", np.nan), "phi": fit.get("phi", np.nan),
             "tau": delay, "kappa": fit.get("kappa", np.nan), "n": float(n), "noise": fit.get("noise", np.nan),
             "r2": fit.get("r2", np.nan), "minutes": (time.time() - t0) / 60, "eps_pred": eps_pred, "dwell_us": dwell}
        # the same values under resonators_complete's CSV names (analysis/power_sweep_io.py)
        r.update({"extra_attenuation_dB": extra, "power_rel_dB": p_rel,
                  "power_at_device_dBm": 10 * math.log10(p_in / 1e-3) if p_in > 0 else np.nan, "photon_number": float(n),
                  "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "length_us": float(self.cfg.expt.length),
                  "delay_us": delay, "frequency_MHz": r["fr"], "q_total": ql, "q_internal": r["Qi"],
                  "q_internal_err": r["Qi_err"], "q_coupling": r["Qc"], "kappa_kHz": 1e3 * r["kappa"],
                  "qi_rel_err_predicted": eps_pred, "resspec_file": fn})
        return r

    def _summary(self, rec, stop):
        good = [r for r in rec if r["phase"] in ("A", "B", "C") and self._good_rec(r)]
        best = max(good, key=lambda r: r["Qi"]) if good else {}
        return {"frequency_MHz": self.cfg.expt.center, "lock": self.lock, "stop_reason": stop,
                "max_qi": best.get("Qi"), "power_at_max_qi_dBm": best.get("power_at_device_dBm"),
                "n_points": len(rec), "stop_checks": [{k: v for k, v in c.items() if k != "fit"} for c in self.stop_checks],
                "tls": getattr(self, "tls", {}), "qa": getattr(self, "qa", {})}

    @staticmethod
    def _good_rec(r):
        return bool(np.isfinite(r["Qi"]) and r["Qi"] > 0 and np.isfinite(r["Qi_err"]) and r["Qi_err"] < 0.5 * r["Qi"]
                    and np.isfinite(r["n"]) and r["n"] > 0)

    def _tls_input(self, rec):
        ok = [r for r in rec if r["phase"] in ("A", "B", "C") and self._good_rec(r)]
        return (np.array([r["n"] for r in ok]), np.array([r["Qi"] for r in ok]), np.array([r["Qi_err"] for r in ok]),
                float(np.median([r["fr"] for r in ok])) if ok else np.nan)

    # ---------------------------------------------------------------- analysis and display
    def analyze(self, data=None, **kwargs):
        if not hasattr(self, "records"):
            return self.data
        n, qi, qerr, fr = self._tls_input(self.records)
        self.tls = tps.fit_tls(n, qi, qerr, fr_mhz=fr, temp=self.cfg.expt.temp) if len(n) >= 4 else {"success": False}
        for k, v in self.tls.items():
            if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
                self.data["tls_" + k] = float(v)
        # QA as resonators_complete's autorun/qa.py (flags only)
        frs = np.array([r["fr"] for r in self.records if self._good_rec(r)])
        kap = self.lock.get("kappa_a", np.nan)
        rel = qerr / qi if len(qi) else np.array([])
        self.qa = {"points": int(len(n)), "decades": float(np.log10(n.max() / n.min())) if len(n) > 1 else 0.0,
                   "n_min": float(n.min()) if len(n) else np.nan,
                   "median_rel_err": float(np.median(rel)) if len(rel) else np.nan,
                   "fr_spread_kappa": float(np.ptp(frs) / kap) if len(frs) > 1 and np.isfinite(kap) else np.nan}
        flags = []
        if self.qa["points"] < 6: flags.append("fewer than 6 points")
        if self.qa["decades"] < 2: flags.append("less than 2 decades of photon number")
        if not self.qa["n_min"] <= 10: flags.append("lowest photon number above 10")
        if not self.qa["median_rel_err"] <= 0.10: flags.append("median Qi error above 10 %")
        if self.qa["fr_spread_kappa"] > 1: flags.append("resonance moved by more than one linewidth")
        self.qa["flags"] = flags + list(self.tls.get("advice", []))
        if hasattr(self, "files"):
            self.files.save_summary(self._summary(self.records, self.stop_reason))
            self.files.save_plots(self.records, self.tls, self.cfg.expt.temp, self.calibrated)
        return self.data

    def display(self, ax=None, **kwargs):
        if not hasattr(self, "records"):
            return
        n, qi, qerr, fr = self._tls_input(self.records)
        own = ax is None
        if own:
            fig, ax = plt.subplots(figsize=(6, 4))
        if not len(n):  # e.g. a run that stopped in Phase A: nothing to put on log axes
            ax.text(0.5, 0.5, "No usable scans", ha="center", va="center", transform=ax.transAxes)
            if own:
                plt.show()
            return
        ax.errorbar(n, qi, yerr=qerr, fmt="o", ms=5, label="Locked DCM fits")
        if getattr(self, "tls", {}).get("success"):
            nn = np.logspace(np.log10(max(n.min() / 3, 1e-4)), np.log10(n.max() * 3), 200)
            ax.plot(nn, tps.qi_model(nn, fr, self.cfg.expt.temp, self.tls["Qtls0"], self.tls["Qother"], self.tls["nc"],
                                     self.tls["beta"]), "-", label="TLS model")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Photon number" if self.data.get("calibrated") else "Relative photon number")
        ax.set_ylabel("Internal quality factor")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        if own:
            plt.show()

    def save_data(self, data=None, verbose=False):
        fname = super().save_data(data=data, verbose=verbose)
        side = {"records": getattr(self, "records", []), "lock": getattr(self, "lock", {}),
                "stop_reason": getattr(self, "stop_reason", None),
                "stop_checks": [{k: v for k, v in c.items() if k != "fit"} for c in getattr(self, "stop_checks", [])],
                "tls": getattr(self, "tls", {}), "qa": getattr(self, "qa", {}),
                "run_folder": getattr(getattr(self, "files", None), "dir", None),
                "expt": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in dict(self.cfg.expt).items()}}
        with open(str(fname)[:-3] + ".json", "w") as f:
            json.dump(side, f, indent=1, default=pio._json_default)
        return fname
