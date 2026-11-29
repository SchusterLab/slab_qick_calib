import numpy as np
from qick import *
from qick.asm_v2 import QickSweep1D
from scipy.special import erf

from ...analysis import fitting as fitter
from ...exp_handling.datamanagement import AttrDict
from ..general.qick_experiment import QickExperiment
from ..general.qick_program import QickProgram
from .t2 import _pi2_pulse

FIT_FUNC = fitter.expfunc
FITTER_FUNC = fitter.fitexp
XLABEL = r"Lock time ($\mu$s)"
"""
Spin-locking (T1rho) noise spectroscopy.

pi/2 about X puts the qubit on the equator along -Y; a drive along Y at the qubit frequency (the lock) then holds it
there, because in the drive frame the state is an eigenstate of the drive; a second pi/2 about X maps the locked axis
back to the poles for readout. While locked, the two dressed states are split by the Rabi frequency Omega, so only
frequency noise near Omega flips the locked spin:

    Gamma_1rho = Gamma_1 / 2 + Gamma_nu,   Gamma_nu = pi^2 S_f(Omega / 2 pi)

with S_f the one-sided frequency-noise spectrum in Hz^2/Hz (Yan et al., Nat. Commun. 4, 2337 (2013)). One lock gain
gives one spectrum point; sweeping the gain sweeps the frequency. The filter is a single sinusoid, unlike the square
wave of CPMG, and reaches the drive's full Rabi frequency (several MHz).

- SpinLockProgram: pi/2 (prep_phase) - lock (phase prep_phase + 90, length swept) - pi/2 (prep_phase) - readout
- SpinLockExperiment: sweeps the lock length at one lock gain; fits T1rho and converts it to S_f at the Rabi frequency

The lock is a periodic const pulse of the shortest legal length (3 generator clocks) that keeps playing until the
second pi/2 replaces it on the qubit generator, as the photon tone in photon_dephasing.py: a single const segment is
capped at 2**16 fabric cycles (~107 us on bf1_soc's full-speed generators), far below the ~2 T1 a T1rho sweep needs.
Its edges are therefore sharp; the locked state is an eigenstate of the drive, so switching it on and off does not
rotate it, but at high lock gains check e->f leakage.
"""


def _envelope_area(pulse):
    """Area of a pi_ge-style pulse at unit gain (us): Gaussian sigma x sigma_inc, flat-top (flat part + ramps) or const."""
    if pulse["type"] == "gauss":
        return pulse["sigma"] * np.sqrt(2 * np.pi) * erf(pulse["sigma_inc"] / (2 * np.sqrt(2)))
    if pulse["type"] == "flat_top":
        rs, ri = pulse["ramp_sigma"], pulse["ramp_sigma_inc"]
        return pulse["length"] + rs * np.sqrt(2 * np.pi) * erf(ri / (2 * np.sqrt(2)))
    return pulse["length"]


def rabi_freq_estimate(pi_pulse, gain):
    """Rabi frequency (MHz) of a constant drive at `gain`, from the calibrated pi pulse (area x gain = 1/2 cycle)."""
    return gain / (2 * pi_pulse["gain"] * _envelope_area(pi_pulse))


class SpinLockProgram(QickProgram):
    """
    pi/2 about X - lock along Y for the swept time - pi/2 about X - readout.

    The lock (periodic const at f_ge + lock_detuning) starts when the first pi/2 ends and runs until the second pi/2,
    scheduled lock_time later, takes over the generator. With prep_cycle an innermost two-point loop flips the first
    pi/2 by 180 degrees, as in T2Program; the lock axis stays the same (the state is then locked anti-parallel).
    """

    def __init__(self, soccfg, final_delay, cfg):
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg)

    def _initialize(self, cfg):
        cfg = AttrDict(self.cfg)
        self.add_loop("lock_loop", cfg.expt.expts)
        super()._initialize(cfg, readout="standard")

        pulse = _pi2_pulse(cfg)
        if cfg.expt.prep_cycle:
            self.add_loop("prep_loop", 2)
            pulse["phase"] = QickSweep1D("prep_loop", cfg.expt.prep_phase, cfg.expt.prep_phase + 180)
        else:
            pulse["phase"] = cfg.expt.prep_phase
        super().make_pulse(pulse, "pi2_prep")
        pulse["phase"] = cfg.expt.prep_phase
        super().make_pulse(pulse, "pi2_read")

        self.add_pulse(
            ch=self.qubit_ch,
            name="lock_pulse",
            style="const",
            freq=cfg.expt.freq + cfg.expt.lock_detuning,
            phase=cfg.expt.prep_phase + 90,
            gain=cfg.expt.lock_gain,
            length=cfg.expt.lock_period,
            mode="periodic",
        )

    def _body(self, cfg):
        cfg = AttrDict(self.cfg)
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)
        self.pulse(ch=self.qubit_ch, name="pi2_prep", t=0)
        self.delay_auto(t=0, tag="prep_end")
        # lock on from the end of the first pi/2; the second pi/2 replaces it lock_time later
        self.pulse(ch=self.qubit_ch, name="lock_pulse", t=0)
        self.delay(t=cfg.expt.lock_time, tag="lock")
        self.pulse(ch=self.qubit_ch, name="pi2_read", t=0)
        self.delay_auto(t=0.01, tag="wait rd")
        super().measure(cfg)


class SpinLockExperiment(QickExperiment):
    """
    Spin-locking T1rho at one lock gain.

    Default `params` values:
    - 'reps': 2 x default reps; 'rounds': default rounds
    - 'expts': 60 lock times
    - 'start': shortest lock time (us), 0.01
    - 'span': lock times swept (us), 2 x config T1 (T1rho <= 2 T1)
    - 'lock_gain': lock amplitude (DAC units), 0.1
    - 'lock_detuning': lock frequency minus f_ge (MHz), 0 (to compensate a drive-induced shift)
    - 'lock_period': length of the repeated const segment (us), 3 clocks of the qubit generator
    - 'prep_phase': phase of the pi/2 pulses (deg), 0; 'prep_cycle': flip the first pi/2 shot by shot, False
    - 'active_reset': from the config
    The pi/2 pulses are the config pi_ge at half gain; 'lock_rabi_est' (MHz) is the lock's Rabi frequency estimated
    from the pi pulse area (DAC assumed linear; check it with a length Rabi at the lock gain for high gains).
    """

    def __init__(
        self,
        cfg_dict,
        qi=0,
        go=True,
        params={},
        prefix=None,
        fname=None,
        progress=True,
        style="",
        disp_kwargs=None,
        min_r2=None,
        max_err=None,
        display=True,
        print=False,
        check_params=True,
    ):
        if prefix is None:
            prefix = f"spin_lock_qubit{qi}"
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, fname=fname, progress=progress, qi=qi,
                         check_params=check_params)

        params_def = {
            "reps": 2 * self.reps,
            "rounds": self.rounds,
            "expts": 60,
            "start": 0.01,
            "span": 2 * self.cfg.device.qubit.T1[qi],
            "lock_gain": 0.1,
            "lock_detuning": 0.0,
            "lock_period": self.soccfg.cycles2us(3, gen_ch=self.cfg.hw.soc.dacs.qubit.ch[qi]),
            "prep_phase": 0,
            "prep_cycle": False,
            "active_reset": self.cfg.device.readout.active_reset[qi],
            "qubit": [qi],
            "qubit_chan": self.cfg.hw.soc.adcs.readout.ch[qi],
            "freq": self.cfg.device.qubit.f_ge[qi],
        }
        pi = self.cfg.device.qubit.pulses.pi_ge
        for key in pi:
            params_def[key] = pi[key][qi]
        if style == "fine":
            params_def["rounds"] *= 2
        elif style == "fast":
            params_def["expts"] = 30
        params = {**params_def, **params}
        params["lock_rabi_est"] = rabi_freq_estimate({k: params[k] for k in pi}, params["lock_gain"])
        params_def["lock_rabi_est"] = params["lock_rabi_est"]
        self.cfg.expt = params
        super().check_params(params_def)

        if go:
            super().qubit_run(qi=qi, display=display, progress=progress, min_r2=min_r2, max_err=max_err,
                              print=print, disp_kwargs=disp_kwargs)

    def acquire(self, progress=False, **kwargs):
        self.param = {"label": "lock", "param": "t", "param_type": "time"}
        self.check_dac_timing(num_segments=1)
        self.cfg.expt.lock_time = QickSweep1D("lock_loop", self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span)
        super().acquire(SpinLockProgram, progress=progress, **kwargs)
        if self.cfg.expt.prep_cycle:
            # innermost prep_loop: [..., 0] run A (prep_phase), [..., 1] run B (prep_phase + 180), one shot apart
            for k in ("avgi", "avgq"):
                a, b = self.data[k][..., 0], self.data[k][..., 1]
                self.data[k + "_a"], self.data[k + "_b"] = a, b
                self.data[k + "_common"] = (a + b) / 2
                self.data[k] = (a - b) / 2
            z = self.data["avgi"] + 1j * self.data["avgq"]
            self.data["amps"], self.data["phases"] = np.abs(z), np.angle(z)
        return self.data

    def analyze(self, data=None, **kwargs):
        if data is None:
            data = self.data
        self.fitfunc = FIT_FUNC
        self.fitterfunc = FITTER_FUNC
        super().analyze(data, **kwargs)
        qi = self.cfg.expt.qubit[0]
        T1 = self.cfg.device.qubit.T1[qi]
        data["t1rho"] = data["best_fit"][2]
        gamma_nu = 1 / data["t1rho"] - 1 / (2 * T1)   # 1/us
        data["gamma_nu"] = gamma_nu
        data["S_f"] = gamma_nu * 1e6 / np.pi ** 2      # Hz^2/Hz, one-sided, at f = lock_rabi_est
        data["f_MHz"] = self.cfg.expt.lock_rabi_est
        return data

    def display(self, data=None, fit=True, plot_all=False, ax=None, show_hist=False, rescale=False, **kwargs):
        caption_params = [{"index": 2, "format": r"$T_{1\rho}$ fit: {val:.3g} $\pm$ {err:.2g} $\mu$s"}]
        super().display(data=data, ax=ax, plot_all=plot_all, title="", xlabel=XLABEL, fit=fit,
                        show_hist=show_hist, fitfunc=self.fitfunc, caption_params=caption_params, rescale=rescale,
                        **kwargs)
