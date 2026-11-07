"""
Photon-shot-noise dephasing from the readout resonator.

A weak coherent tone near the readout frequency populates the readout resonator
during a Ramsey (or echo) free evolution. With the qubit-state-dependent resonator
frequencies f_r(g) and f_r(e) = f_r(g) + chi (``device.readout.chi`` is the full
dispersive shift measured by ``measure_func.check_chi``, in MHz, and f_r(g) is the
``f_rg`` param, by default ``device.readout.frequency``, the g-state minimum written
by ResSpec; set it when the readout sits elsewhere, e.g. at a fidelity-optimised
frequency), the steady-state fields for the two qubit states are
alpha_j = eps / (kappa/2 + i (omega_j - omega_d)), and (Gambetta et al., PRA 74, 042318)

    Stark shift of the qubit   delta f = chi * Re(alpha_e alpha_g*) / |alpha_g|^2 * n_g
    dephasing rate             Gamma   = (kappa/2) |alpha_g - alpha_e|^2 / |alpha_g|^2 * n_g

where n_g = |alpha_g|^2 is the photon number with the qubit in |g>. Both are
proportional to the tone power, so each tone gain gives one point of the shift and
of the added dephasing.

Two-step procedure, because on resonance with chi ~ kappa (chi the full shift, i.e.
Gambetta's 2chi) a photon dephases the qubit about as fast as it shifts it and the
shift cannot be resolved:

1. Calibration: a Ramsey run with the tone detuned by ``tone_df`` (a few kappa away
   from both f_r(g) and f_r(e), e.g. +1 MHz). Shift >> dephasing there; the fit of
   the fringe frequency against gain^2 gives ``nbar_per_gain2``, the photons per
   gain^2 the same tone gain puts in the resonator ON resonance (Lorentzian-converted).
2. Dephasing: a run with ``tone_df = 0`` and small gains, with ``nbar_cal`` set to
   the calibration's ``nbar_per_gain2``. The slope of 1/T2 against n_g is the
   per-photon dephasing, compared with the dispersive theory above. An echo run can
   only be used in this step: the echo refocuses the Stark shift, so it carries no
   photon calibration of its own.

Thermal photons, which sit at the resonator's own frequency for each qubit state,
dephase at Gamma_th = n_th kappa chi^2 / (kappa^2 + chi^2) per photon (chi the full
shift; the small-n limit of Clerk and Utami). The
echo-limited dephasing 1/T2E - 1/(2 T1) divided by that rate bounds the residual
photon number (and effective temperature) of the resonator -- the quantity this
experiment is for; the measured coherent slope checks that the dispersive model
(kappa, chi) it rests on is right.

The tone is a periodic const pulse on the readout generator, started ``tone_lead``
before the first pi/2 so the resonator reaches steady state, and ended by the
readout pulse itself: a new pulse on a generator stops a periodic one (the same
mechanism as the periodic flux pulse in pulse_probe_spectroscopy.py and qick's
"dummypulse"). If an acquisition is interrupted, ``acquire`` resets the generators
so the tone cannot keep running into the readout line.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from typing import Any, Dict, Optional

from qick import *
from qick.asm_v2 import QickSweep1D
from ...exp_handling.datamanagement import AttrDict

from ..general.qick_experiment import QickExperiment, QickExperiment2DSimple
from ..general.qick_program import QickProgram
from ...analysis import fitting as fitter

XLABEL = "Wait Time ($\\mu$s)"
H_OVER_K_PER_MHZ = 4.799243e-5  # h f / k_B in kelvin for f in MHz


def dispersive_factors(kappa, chi, tone_df=0.0):
    """
    Steady-state dispersive quantities for a coherent tone at f_r(g) + tone_df.

    kappa, chi (full shift f_r(e) - f_r(g), signed) and tone_df in MHz. Returns, per
    photon with the qubit in |g>: the Stark shift (MHz), the dephasing rate (1/us),
    the |e>/|g> photon-number ratio, the factor converting this tone's n_g to the n_g
    the same gain gives on resonance, and the thermal per-photon dephasing (1/us).
    """
    k2 = np.pi * kappa                       # kappa/2 in rad/us
    dg = -2 * np.pi * tone_df                # omega_g - omega_d
    de = 2 * np.pi * (chi - tone_df)         # omega_e - omega_d
    ug = 1 / (k2 + 1j * dg)
    ue = 1 / (k2 + 1j * de)
    kappa_w, chi_w = 2 * np.pi * kappa, 2 * np.pi * chi
    return {
        "shift_per_ng": chi * (ue * np.conj(ug)).real / abs(ug) ** 2,
        "gamma_per_ng": k2 * abs(ug - ue) ** 2 / abs(ug) ** 2,
        "ne_over_ng": abs(ue) ** 2 / abs(ug) ** 2,
        "lorentz_to_res": (k2**2 + dg**2) / k2**2,
        "gamma_th_per_photon": kappa_w * chi_w**2 / (kappa_w**2 + chi_w**2),
    }


def fit_decaysin_rows(xpts, rows):
    """
    Decaying-sine fit of every row of a 2D sweep: [yscale, freq, phase_deg, decay, y0]
    and the covariance per row, NaN where a row has bad points or the fit fails.

    The amplitude is seeded at half the peak-to-peak swing. fitdecaysin seeds and
    bounds it at the full swing, which excludes the true amplitude of a well-sampled
    fringe and biases the decay time low.
    """
    x = np.asarray(xpts, dtype=float)
    fits, covs = [], []
    for y in rows:
        y = np.asarray(y, dtype=float)
        try:
            if not np.all(np.isfinite(y)):
                raise ValueError("row has non-finite points")
            p, cov, _ = fitter.fitdecaysin(x, y, fitparams=[0.5 * (y.max() - y.min()), None, None, None, None])
            p, cov = np.asarray(p, dtype=float), np.asarray(cov, dtype=float)
        except Exception:
            p, cov = np.full(5, np.nan), np.full((5, 5), np.nan)
        fits.append(p)
        covs.append(cov)
    return np.array(fits), np.array(covs)


def _wline(x, y, yerr, min_points=3):
    """Weighted least-squares line y = b + s*x. Returns (s, s_err, b, b_err), NaN if too few points."""
    x, y, yerr = (np.asarray(a, dtype=float) for a in (x, y, yerr))
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr) & (yerr > 0)
    if m.sum() < min_points or np.ptp(x[m]) == 0:
        return np.nan, np.nan, np.nan, np.nan
    p, cov = np.polyfit(x[m], y[m], 1, w=1 / yerr[m], cov="unscaled")
    return p[0], np.sqrt(cov[0, 0]), p[1], np.sqrt(cov[1, 1])


class PhotonDephasingProgram(QickProgram):
    """
    Ramsey or echo sequence with a photon tone in the readout resonator.

    Sequence: tone on - tone_lead - pi/2 - wait (optionally with pi pulses) -
    pi/2 - tone_tail - readout. The tone is periodic and runs until the readout
    pulse replaces it on the readout generator.
    """

    def __init__(self, soccfg, final_delay, cfg):
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg)

    def _initialize(self, cfg):
        cfg = AttrDict(self.cfg)
        self.add_loop("wait_loop", cfg.expt.expts)
        super()._initialize(cfg, readout="standard")

        # pi/2 pulses at half the pi gain, as in T2Program
        pulse = {
            "sigma": cfg.expt.sigma,
            "sigma_inc": cfg.expt.sigma_inc,
            "freq": cfg.expt.freq,
            "gain": cfg.expt.gain / 2,
            "phase": 0,
            "type": cfg.expt.type,
        }
        super().make_pulse(pulse, "pi2_prep")
        pulse["phase"] = cfg.expt.wait_time * 360 * cfg.expt.ramsey_freq
        super().make_pulse(pulse, "pi2_read")

        # pi pulse for the echo, and for active reset (measure() plays it)
        if cfg.expt.num_pi > 0 or cfg.expt.active_reset:
            super().make_cfg_pulse(cfg.expt.qubit[0], cfg.device.qubit.f_ge, "pi_ge")

        # The photon tone: same generator, DDS and frequency rounding as the readout
        # pulse (ro_ch). The period is the shortest legal const pulse, so the readout
        # pulse takes over within a few ns of its scheduled time. Played at every gain,
        # including 0, so the timing of every row of the sweep is identical.
        self.add_pulse(
            ch=self.res_ch,
            name="photon_tone",
            style="const",
            ro_ch=self.adc_ch,
            freq=cfg.expt.f_rg + cfg.expt.tone_df,
            phase=self.phase,
            gain=cfg.expt.tone_gain,
            length=cfg.expt.tone_period,
            mode="periodic",
        )

    def _body(self, cfg):
        cfg = AttrDict(self.cfg)
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)

        # Tone on, then let the resonator ring up before the superposition is made
        self.pulse(ch=self.res_ch, name="photon_tone", t=0)
        self.delay(t=cfg.expt.tone_lead, tag="lead")

        self.pulse(ch=self.qubit_ch, name="pi2_prep", t=0.0)

        if cfg.expt.num_pi > 0:
            # Echo/CPMG: tau - pi - 2tau - ... - pi - tau, tagged as in T2Program so
            # the "wait" tag reads back tau
            tau = cfg.expt.wait_time / cfg.expt.num_pi / 2
            self.delay_auto(t=0, tag="pulse_time")
            self.delay(t=tau, tag="wait")
            for i in range(cfg.expt.num_pi):
                self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
                if i < cfg.expt.num_pi - 1:
                    self.delay_auto(t=2 * tau, tag=f"wait{i}")
            self.delay_auto(t=tau + 0.01, tag=f"wait{i+1}")
        else:
            self.delay_auto(t=cfg.expt.wait_time, tag="wait")

        self.pulse(ch=self.qubit_ch, name="pi2_read", t=0)
        self.delay_auto(t=cfg.expt.tone_tail, tag="wait rd")

        # The readout pulse replaces the periodic tone on the readout generator
        super().measure(cfg)


class PhotonRamseyExperiment(QickExperiment):
    """
    Ramsey (or echo) with a photon tone of one fixed gain in the readout resonator.

    Parameters:
        tone_gain (float): gain of the tone on the readout generator (0 = reference)
        tone_df (float): tone detuning from f_r(g) in MHz
        f_rg (float): f_r(g) in MHz, the resonator frequency with the qubit in |g>;
            default device.readout.frequency. The readout pulse stays at
            device.readout.frequency either way
        tone_lead (float): tone-on time before the first pi/2 in us; default five
            field time constants, 5/(pi kappa)
        tone_tail (float): delay between the last pi/2 and the readout in us
        tone_period (float): period of the repeated const segment in us; default the
            shortest legal const pulse (3 generator clocks)
        nbar_cal (float): on-resonance photons per gain^2 from a calibration run
            (used by PhotonDephasingExperiment.analyze; 0 = none)
        experiment_type (str): 'ramsey' or 'echo'
        span, start, ramsey_freq, reps, rounds: as in T2Experiment
        expts: number of wait points; the default is raised so the fringe is sampled
            at least five times per period (Nyquist for the Stark-shifted fringe)
    """

    def __init__(
        self,
        cfg_dict: Dict[str, Any],
        qi: int = 0,
        go: bool = True,
        params: Dict[str, Any] = None,
        prefix: Optional[str] = None,
        progress: Optional[Any] = None,
        display: bool = True,
        analyze: bool = True,
        print: bool = False,
        disp_kwargs: Optional[Dict[str, Any]] = None,
        style: str = "",
        min_r2: Optional[float] = None,
        max_err: Optional[float] = None,
        check_params: bool = True,
    ) -> None:
        if params is None:
            params = {}
        if prefix is None:
            prefix = f"photon_ramsey_qubit{qi}"

        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi)

        exp_type = params.get("experiment_type", "ramsey")
        par = "T2e" if exp_type == "echo" else "T2r"
        kappa = self.cfg.device.readout.kappa[qi]
        res_ch = self.cfg.hw.soc.dacs.readout.ch[qi]

        params_def = {
            "reps": 2 * self.reps,
            "rounds": self.rounds,
            "expts": 150,
            "start": 0.01,
            "span": 3 * self.cfg.device.qubit[par][qi],
            # Large enough that photon-induced shifts stay below it, so the fringe
            # frequency maps to a shift without a sign ambiguity
            "ramsey_freq": 0.25,
            "tone_gain": 0.0,
            "tone_df": 0.0,
            "f_rg": self.cfg.device.readout.frequency[qi],
            "tone_lead": 5 / (np.pi * kappa) if kappa > 0 else 5.0,
            "tone_tail": 0.01,
            "tone_period": self.soccfg.cycles2us(3, gen_ch=res_ch),
            "nbar_cal": 0.0,
            "experiment_type": exp_type,
            "num_pi": 1 if exp_type == "echo" else 0,
            "active_reset": self.cfg.device.readout.active_reset[qi],
            "qubit": [qi],
            "qubit_chan": self.cfg.hw.soc.adcs.readout.ch[qi],
            "freq": self.cfg.device.qubit.f_ge[qi],
        }
        # The pi pulse definition the pi/2 pulses are derived from
        cfg_qub = self.cfg.device.qubit.pulses.pi_ge
        for key in cfg_qub:
            params_def[key] = cfg_qub[key][qi]

        if style == "fine":
            params_def["rounds"] = params_def["rounds"] * 2
        elif style == "fast":
            params_def["expts"] = 60

        merged = {**params_def, **params}
        if "expts" not in params:
            # at least five samples per fringe period over the whole span
            merged["expts"] = max(merged["expts"], int(np.ceil(5 * merged["ramsey_freq"] * merged["span"])) + 1)
        self.cfg.expt = merged
        if check_params:
            super().check_params(params_def)

        super().qubit_run(
            qi=qi,
            go=go,
            display=display,
            progress=progress,
            analyze=analyze,
            min_r2=min_r2,
            max_err=max_err,
            print=print,
            disp_kwargs=disp_kwargs,
        )

    def acquire(self, progress: bool = False) -> Dict[str, Any]:
        self.param = {"label": "wait", "param": "t", "param_type": "time"}
        num_pi = self.cfg.expt.num_pi
        self.check_dac_timing(num_segments=2 * num_pi if num_pi > 0 else 1)
        self.cfg.expt.wait_time = QickSweep1D(
            "wait_loop", self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span
        )
        try:
            data = super().acquire(PhotonDephasingProgram, progress=progress)
        except BaseException:
            # A program stopped mid-shot leaves the periodic tone running on the
            # readout line until something else writes to that generator
            try:
                self.im[self.cfg.aliases.soc].reset_gens()
            except Exception:
                pass
            raise
        if num_pi > 0:
            # the tagged delay is the half-segment tau; report the total free evolution
            data["xpts"] = 2 * num_pi * data["xpts"]
        return data

    def analyze(self, data: Optional[Dict[str, Any]] = None, fit: bool = True, **kwargs):
        if data is None:
            data = self.data
        self.fitfunc = fitter.decaysin
        # amplitude seeded at half the swing, see fit_decaysin_rows
        self.fitterfunc = lambda x, y, fitparams=None: fitter.fitdecaysin(
            x, y, fitparams=fitparams or [0.5 * (np.max(y) - np.min(y)), None, None, None, None])
        if fit:
            super().analyze(data=data, **kwargs)
        return self.data

    def display(self, data=None, fit=True, plot_all=False, ax=None, show_hist=False, **kwargs):
        caption_params = [
            {"index": 3, "format": "$T_2$: {val:.4} $\\pm$ {err:.2g} $\\mu$s"},
            {"index": 1, "format": "Frequency: {val:.4} $\\pm$ {err:.1g} MHz"},
        ]
        super().display(
            data=data,
            ax=ax,
            plot_all=plot_all,
            xlabel=XLABEL,
            fit=fit,
            show_hist=show_hist,
            fitfunc=fitter.decaysin,
            caption_params=caption_params,
            **kwargs,
        )
        return data


class PhotonDephasingExperiment(QickExperiment2DSimple):
    """
    Ramsey (or echo) versus the gain of a tone in the readout resonator.

    Each gain gives a trace; the fringe frequency against gain^2 (Ramsey only) gives
    the photon number through the config chi (``nbar_per_gain2``, converted to
    on-resonance photons per gain^2), and 1/T2 against the photon number gives the
    per-photon dephasing, compared with the dispersive theory. With ``nbar_cal`` from
    a detuned calibration run the photon numbers come from there instead. The echo
    dephasing in the config bounds the residual photon number. See the module
    docstring for the two-step procedure.

    Parameters (besides those of PhotonRamseyExperiment):
        start_gain, end_gain, expts_gain: tone gain sweep; start_gain should be 0
        gain_pts: explicit list of tone gains instead of the linear sweep (include 0)
    """

    def __init__(
        self,
        cfg_dict: Dict[str, Any],
        qi: int = 0,
        go: bool = True,
        params: Dict[str, Any] = None,
        prefix: str = "",
        progress: bool = True,
        style: str = "",
        min_r2: Optional[float] = None,
        max_err: Optional[float] = None,
        live_plot: bool = False,
    ) -> None:
        if params is None:
            params = {}
        if prefix == "":
            prefix = f"photon_dephasing_qubit{qi}"

        super().__init__(cfg_dict=cfg_dict, qi=qi, prefix=prefix, progress=progress, live_plot=live_plot)

        params_def = {
            "start_gain": 0.0,
            "end_gain": 0.04,
            "expts_gain": 6,
            "gain_pts": None,       # explicit list of tone gains; overrides the linear sweep
            "qubit": [qi],
        }
        self.expt = PhotonRamseyExperiment(cfg_dict, qi=qi, go=False, params=params, check_params=False)
        params = {**params_def, **params}
        self.cfg.expt = {**self.expt.cfg.expt, **params}
        if self.cfg.expt.start_gain != 0:
            print("start_gain is not 0: the dephasing fit has no tone-free reference row")
        if self.cfg.device.readout.chi[qi] == 0:
            print(f"readout.chi is 0 for Q{qi}: the analysis needs it, run measure_func.check_chi first")

        if go:
            super().run(min_r2=min_r2, max_err=max_err, progress=progress)

    def acquire(self, progress: bool = False) -> Dict[str, Any]:
        if self.cfg.expt["gain_pts"] is not None:
            gainpts = np.asarray(self.cfg.expt["gain_pts"], dtype=float)
        else:
            gainpts = np.linspace(
                self.cfg.expt["start_gain"], self.cfg.expt["end_gain"], self.cfg.expt["expts_gain"]
            )
        y_sweep = [{"var": "tone_gain", "pts": gainpts}]
        self.xlabel = XLABEL
        self.ylabel = "Tone gain (DAC units)"
        self.fitterfunc = fitter.fitdecaysin
        self.fitfunc = fitter.decaysin
        super().acquire(y_sweep=y_sweep, progress=progress)
        return self.data

    def analyze(self, data: Optional[Dict[str, Any]] = None, fit: bool = True, verbose: bool = True, **kwargs):
        if data is None:
            data = self.data
        if not fit:
            return data

        qi = self.cfg.expt.qubit[0]
        chi = self.cfg.device.readout.chi[qi]          # f_r(e) - f_r(g), MHz
        kappa = self.cfg.device.readout.kappa[qi]      # MHz
        tone_df = self.cfg.expt.tone_df
        is_echo = self.cfg.expt.num_pi > 0
        th = dispersive_factors(kappa, chi, tone_df)
        f_rg = self.cfg.expt.f_rg
        ro_df = self.cfg.device.readout.frequency[qi] - f_rg   # readout pulse detuning from f_r(g)
        th_ro = dispersive_factors(kappa, chi, ro_df)

        gains = np.asarray(data["tone_gain_pts"], dtype=float)
        xpts = np.asarray(data["xpts"], dtype=float)
        fits, covs = fit_decaysin_rows(xpts, data["avgi"])
        data["fit_avgi"], data["fit_err_avgi"] = list(fits), list(covs)
        freq = np.abs(fits[:, 1])
        t2 = fits[:, 3]
        with np.errstate(invalid="ignore"):
            freq_err = np.sqrt(np.abs(covs[:, 1, 1]))
            t2_err = np.sqrt(np.abs(covs[:, 3, 3]))
        step = float(np.median(np.diff(xpts)))
        nyquist = 0.5 / step
        r2 = np.full(len(gains), np.nan)
        for i in range(len(gains)):
            if np.all(np.isfinite(fits[i])):
                y = np.asarray(data["avgi"][i], dtype=float)
                ss_res = np.sum((y - fitter.decaysin(xpts, *fits[i])) ** 2)
                ss_tot = np.sum((y - y.mean()) ** 2)
                r2[i] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        # A row is usable only if its decay is resolved by the wait grid, the fit
        # describes the data, and the fringe is safely below Nyquist. A row that
        # dephased within a step still gets a "fit" (a T2 of a few steps with a wild
        # frequency) but carries no information.
        valid = (np.isfinite(freq) & np.isfinite(t2) & np.isfinite(freq_err) & np.isfinite(t2_err)
                 & (t2 > 3 * step) & (t2_err < t2) & (r2 > 0.3)
                 & (freq_err < 0.5 * self.cfg.expt.ramsey_freq) & (freq < 0.8 * nyquist))
        ref = int(np.argmin(gains))
        if verbose:
            near_nyq = np.isfinite(freq) & (freq >= 0.8 * nyquist)
            if np.any(near_nyq):
                print(f"{int(near_nyq.sum())} row(s) have fringes above 80% of Nyquist ({nyquist:.3f} MHz) "
                      "and are excluded; sample the wait more finely or lower ramsey_freq")
            if not valid[ref]:
                print("the zero-gain reference row did not fit")
        gamma = 1.0 / t2                                           # 1/us
        gamma_err = t2_err / t2**2

        # Photon calibration from this run's Stark shift: fringe = f0 + c*gain^2.
        # Only a Ramsey sees the shift; an echo refocuses it.
        stark = dict(c=np.nan, c_err=np.nan, f0=np.nan, f0_err=np.nan)
        nbar_per_gain2, nbar_per_gain2_err = np.nan, np.nan
        if is_echo:
            if verbose:
                print("echo run: the Stark shift is refocused, so photon numbers must come from nbar_cal")
        elif chi == 0:
            if verbose:
                print("readout.chi is 0 in the config: run measure_func.check_chi first")
        else:
            c, c_err, f0, f0_err = _wline(gains[valid] ** 2, freq[valid], freq_err[valid])
            stark = dict(c=c, c_err=c_err, f0=f0, f0_err=f0_err)
            if np.isfinite(c) and abs(c) > 2 * c_err:
                nbar_per_gain2 = abs(c) / abs(th["shift_per_ng"]) * th["lorentz_to_res"]
                nbar_per_gain2_err = c_err / abs(th["shift_per_ng"]) * th["lorentz_to_res"]
            elif verbose:
                print("Stark shift not resolved against gain^2 in this run")
        f_ref = stark["f0"] if np.isfinite(stark["f0"]) else freq[ref]
        shift = freq - f_ref
        ng_shift = (np.abs(shift) / abs(th["shift_per_ng"]) if (chi != 0 and not is_echo)
                    else np.full_like(shift, np.nan))

        # Photon numbers for the dephasing slope: the calibration run if given, else
        # this run's Stark fit
        nbar_cal = self.cfg.expt.nbar_cal
        if nbar_cal > 0:
            cal, ng_source = nbar_cal, "nbar_cal"
        elif np.isfinite(nbar_per_gain2):
            cal, ng_source = nbar_per_gain2, "this run's Stark fit"
        else:
            cal, ng_source = np.nan, "none"
            if verbose:
                print("no photon calibration: pass nbar_cal from a detuned Ramsey run to get the dephasing per photon")
        ng_model = cal * gains**2 / th["lorentz_to_res"]
        slope, slope_err, gamma0, gamma0_err = _wline(ng_model[valid], gamma[valid], gamma_err[valid])
        dgamma = gamma - (gamma0 if np.isfinite(gamma0) else gamma[ref])
        # with chi = 0 the model rates are exactly 0; keep a chi-less run analysable
        ratio = slope / th["gamma_per_ng"] if th["gamma_per_ng"] > 0 else np.nan

        # Residual-photon bound from the echo-limited dephasing in the config and the
        # thermal per-photon rate of the dispersive model
        t1 = self.cfg.device.qubit.T1[qi]
        t2e = self.cfg.device.qubit.T2e[qi]
        gamma_phi_echo = 1 / t2e - 1 / (2 * t1)
        nbar_th_max = (gamma_phi_echo / th["gamma_th_per_photon"] if th["gamma_th_per_photon"] > 0 else np.nan)
        temp_max = (H_OVER_K_PER_MHZ * f_rg / np.log(1 + 1 / nbar_th_max)
                    if np.isfinite(nbar_th_max) and nbar_th_max > 0 else np.nan)
        # Photons per gain^2 at the readout frequency, and during the readout pulse
        # (a linear extrapolation in power)
        nbar_per_gain2_ro = cal / th_ro["lorentz_to_res"]
        nbar_readout_g = nbar_per_gain2_ro * self.cfg.device.readout.gain[qi] ** 2
        nbar_readout_e = nbar_readout_g * th_ro["ne_over_ng"]

        data.update({
            "freq": freq, "freq_err": freq_err, "t2": t2, "t2_err": t2_err, "r2_rows": r2,
            "valid": valid, "nyquist": nyquist, "shift": shift, "ng_shift": ng_shift, "ng_model": ng_model,
            "gamma": gamma, "gamma_err": gamma_err, "dgamma": dgamma,
            "gamma0": gamma0, "gamma0_err": gamma0_err,
            "stark_c": stark["c"], "stark_c_err": stark["c_err"], "stark_f0": stark["f0"],
            "nbar_per_gain2": nbar_per_gain2, "nbar_per_gain2_err": nbar_per_gain2_err,
            "nbar_per_gain2_ro": nbar_per_gain2_ro, "f_rg": f_rg, "readout_df": ro_df,
            "dephasing_per_photon": slope, "dephasing_per_photon_err": slope_err,
            "theory_per_photon": th["gamma_per_ng"], "measured_over_theory": ratio,
            "shift_per_photon": th["shift_per_ng"], "ne_over_ng": th["ne_over_ng"],
            "lorentz_to_res": th["lorentz_to_res"], "gamma_th_per_photon": th["gamma_th_per_photon"],
            "gamma_phi_echo": gamma_phi_echo, "nbar_th_max": nbar_th_max,
            "temp_th_max_mK": 1e3 * temp_max,
            "nbar_readout_g": nbar_readout_g, "nbar_readout_e": nbar_readout_e,
            "chi": chi, "kappa": kappa, "tone_df": tone_df, "is_echo": is_echo,
        })
        self._ng_source = ng_source
        if verbose:
            self.summary(data)
        return data

    def summary(self, data=None):
        if data is None:
            data = self.data
        qi = self.cfg.expt.qubit[0]
        print(f"Q{qi}: chi(full) = {data['chi']:.4f} MHz, kappa = {data['kappa']:.4f} MHz, tone at f_r(g) "
              f"{data['tone_df']:+.3f} MHz; per photon in |g>: Stark shift {1e3*data['shift_per_photon']:+.2f} kHz, "
              f"dephasing {1e3*data['theory_per_photon']:.1f} 1/ms (theory); n_e/n_g = {data['ne_over_ng']:.3f}; "
              f"x{data['lorentz_to_res']:.2f} to on-resonance photons; Nyquist {data['nyquist']:.3f} MHz")
        print(f"{'gain':>8} {'fringe MHz':>11} {'shift kHz':>10} {'n_g shift':>10} {'n_g model':>10} {'T2 us':>8} {'1/T2 1/ms':>10} {'r2':>5}  ok")
        for i, g in enumerate(data["tone_gain_pts"]):
            print(f"{g:>8.4f} {data['freq'][i]:>11.4f} {1e3*data['shift'][i]:>+10.2f} {data['ng_shift'][i]:>10.4f} "
                  f"{data['ng_model'][i]:>10.4f} {data['t2'][i]:>8.1f} {1e3*data['gamma'][i]:>10.2f} {data['r2_rows'][i]:>5.2f}  "
                  f"{'yes' if data['valid'][i] else 'no'}")
        print(f"Stark fit: fringe = {data['stark_f0']:.4f} + ({1e3*data['stark_c']:.3g} +- {1e3*data['stark_c_err']:.2g}) kHz x gain^2 "
              f"-> {data['nbar_per_gain2']:.4g} +- {data['nbar_per_gain2_err']:.2g} on-resonance photons per gain^2")
        print(f"dephasing per |g> photon (photon numbers from {self._ng_source}): measured "
              f"{1e3*data['dephasing_per_photon']:.4g} +- {1e3*data['dephasing_per_photon_err']:.2g} 1/ms vs theory "
              f"{1e3*data['theory_per_photon']:.4g} 1/ms (ratio {data['measured_over_theory']:.2f}); "
              f"tone-free 1/T2 = {1e3*data['gamma0']:.3g} 1/ms")
        print(f"readout at f_r(g) = {data['f_rg']:.4f} {data['readout_df']:+.4f} MHz: {data['nbar_per_gain2_ro']:.4g} photons "
              f"per gain^2; the readout pulse (gain {self.cfg.device.readout.gain[qi]}) holds ~{data['nbar_readout_g']:.1f} "
              f"photons with the qubit in |g>, ~{data['nbar_readout_e']:.1f} in |e> (linear extrapolation in power)")
        print(f"thermal photons dephase at {1e3*data['gamma_th_per_photon']:.1f} 1/ms each; echo dephasing "
              f"1/T2E - 1/2T1 = {1e3*data['gamma_phi_echo']:.3g} 1/ms -> residual nbar <= {data['nbar_th_max']:.4f}, "
              f"resonator T <= {data['temp_th_max_mK']:.0f} mK (if all echo dephasing is photons)")

    def display(self, data: Optional[Dict[str, Any]] = None, fit: bool = True, **kwargs):
        if data is None:
            data = self.data

        super().display(plot_both=False, xlabel=self.xlabel, ylabel=self.ylabel, **kwargs)

        if fit and "valid" in data:
            gains = np.asarray(data["tone_gain_pts"])
            v = data["valid"]
            fig, ax = plt.subplots(1, 3, figsize=(15, 4))

            # Fringe frequency vs gain^2: linear for a coherent tone (Ramsey only)
            g2 = gains**2
            ax[0].errorbar(g2[v], data["freq"][v], yerr=data["freq_err"][v], fmt="o")
            if np.isfinite(data["stark_c"]):
                gg = np.linspace(0, g2.max(), 50)
                ax[0].plot(gg, data["stark_f0"] + data["stark_c"] * gg, "--",
                           label=f"Fit: {data['nbar_per_gain2']:.3g} photons per gain$^2$ on resonance")
                ax[0].legend(fontsize=8)
            ax[0].set_xlabel("Tone gain$^2$ (DAC units$^2$)")
            ax[0].set_ylabel("Fringe frequency (MHz)")

            # Dephasing rate vs photon number, measured line and theory
            ax[1].errorbar(data["ng_model"][v], 1e3 * data["gamma"][v], yerr=1e3 * data["gamma_err"][v], fmt="o")
            if np.any(v & np.isfinite(data["ng_model"])):
                nn = np.linspace(0, np.nanmax(data["ng_model"][v]), 50)
                g0 = data["gamma0"] if np.isfinite(data["gamma0"]) else np.nanmin(data["gamma"][v])
                if np.isfinite(data["dephasing_per_photon"]):
                    ax[1].plot(nn, 1e3 * (g0 + data["dephasing_per_photon"] * nn), "-",
                               label=f"Measured: {1e3*data['dephasing_per_photon']:.3g} ms$^{{-1}}$ per photon")
                ax[1].plot(nn, 1e3 * (g0 + data["theory_per_photon"] * nn), "--",
                           label=f"Dispersive theory: {1e3*data['theory_per_photon']:.3g} ms$^{{-1}}$ per photon")
                ax[1].legend(fontsize=8)
            ax[1].set_xlabel("Photons in resonator (qubit in g)")
            ax[1].set_ylabel(r"$1/T_2$ (ms$^{-1}$)")

            # The decay times themselves
            ax[2].errorbar(gains[v], data["t2"][v], yerr=data["t2_err"][v], fmt="o-")
            if np.any(~v):
                ax[2].plot(gains[~v], np.zeros(np.sum(~v)), "x", color="0.5", label="Not resolved")
                ax[2].legend(fontsize=8)
            ax[2].set_xlabel("Tone gain (DAC units)")
            ax[2].set_ylabel("$T_2$ ($\\mu$s)")
            fig.tight_layout()
            super().save_fig(fig, "_photon_dephasing")

            # Raw traces with their fits, offset for clarity
            fig3, ax3 = plt.subplots(1, 1, figsize=(7, 1.2 * len(gains) + 2))
            offset = 0.0
            for i, gain in enumerate(gains):
                y = np.asarray(data["avgi"][i], dtype=float)
                ax3.plot(data["xpts"], y + offset, ".", ms=3, label=f"Gain {gain:.4f}")
                if v[i]:
                    ax3.plot(data["xpts"], fitter.decaysin(data["xpts"], *data["fit_avgi"][i]) + offset, "k-", lw=0.8)
                amp = data["fit_avgi"][i][0]
                offset += 2.2 * (abs(amp) if np.isfinite(amp) else np.nanstd(y))
            ax3.set_xlabel(self.xlabel)
            ax3.set_ylabel("I (ADC units), offset per trace")
            ax3.legend(fontsize=7)
            fig3.tight_layout()
            super().save_fig(fig3, "_raw_traces")
        plt.show()
