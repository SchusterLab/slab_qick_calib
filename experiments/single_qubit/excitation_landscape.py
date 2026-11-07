"""
Landscape of drive-induced multi-excitation resonances (experimental Fig. 2 of
Kurilovich et al., arXiv:2501.09161).

The paper simulates a charge-driven transmon, H = 4EC(N - ng)^2 - EJ cos(phi) + zeta N cos(w t),
and maps where the computational state |1> hybridizes with non-computational states
(their Theta) against the drive frequency w/w_q and the drive power, which it expresses
as the AC Stark shift of the qubit, dw/w_q = zeta^2 w^2 / (8 (w^2 - w_q^2)^2) (their Eq. S37).
A tone on the qubit drive line is that Hamiltonian, so this experiment measures the same
map directly:

    prep (g; e = pi_ge; f = pi_ge + pi_ef) - drive (flat top, f_d, gain swept) - post_delay - readout

The drive frequency is an outer Python loop; the gain is a hardware loop inside the shot
loop, as in MISTExperiment, and every shot is kept and classified with its blobs.

Power axis. Before the leakage runs, a Ramsey phase measurement at each calibration
frequency gives the Stark shift per gain^2:

    pi/2 - drive (f_d, cal gain, cal_length) - pi/2 (phase swept) - readout

The fringe phase relative to gain 0 is 2 pi * coef * gain^2 * area, with area the integral
of the squared drive envelope (flat part plus ramps). The calibration gains, 0 included, are
a hardware loop inside the averaging loop, interleaved with the phase loop: the qubit
frequency drifts by tens of kHz between programs on this kind of chip, which over a few us
of Ramsey is a random phase of order 1 rad, so a reference taken in a separate program is
useless. The gains are linear, so the first step carries 1/expts_cal^2 of the largest
phase and the phases are unwrapped point by point from it (a first step beyond pi cannot be
told from a smaller one with integer gain^2 ratios, and is flagged); points that lose more
than half the gain-0 contrast (the drive is driving a transition) are left out. The
map's y axis is coef * gain^2 / f_ge: the small-power shift extrapolated as gain^2, which
is the paper's convention (Eq. S37 is perturbative), not the shift at the top of the
sweep. With cal_points the calibration runs on a coarser grid and the drive amplitude per
gain, zeta (Eq. S37 inverted), is interpolated in between; zeta follows the smooth
transfer function of the drive line while the shift per gain^2 diverges at f_ge. S37
assumes |f_d - f_ge| >> EC, so zeta is only indicative near f_ge and f_ef. The sign of the
fitted shift follows QICK's phase convention and is not checked here; the axes use |shift|.

Colour. The change in the probability of leaving the prepared state from gain 0 (readout
error and decay during the pulse cancel). Where the readout cannot tell f from e (chi_f close
to chi_e), leakage out of e is invisible, and shelving in f even hides e -> g decay during
the readout; prep "e_swap" adds a g-e pi pulse after the drive so that staying in e reads as g. With the drive switched on fast compared with
the resonance (ramps of tens of ns) and on resonance with a non-computational state at
mixing angle theta, the leakage oscillates as sin^2(theta) sin^2(Omega t / 2); averaged
over t (or over the dephasing of the charge-sensitive upper levels) that is 2 Theta (1 - Theta)
with the paper's Theta = (1 - cos theta) / 2, i.e. 1/2 on an isolated resonance, as Theta is.

Reach. The qubit line is weak compared with the paper's readout resonator (about 90 photons
at g = 0.5 GHz): with pi pulses near gain 0.3, expect shifts / f_ge of order 1e-5 to 1e-3
rather than the paper's 0.01 to 0.14. In that regime the resonances are close to their
zero-power positions, (E_j - E_i)/k for k drive photons, and narrow (a width of order the
multi-photon Rabi rate, 1/length, or the decay of the upper level), so a coarse survey
needs follow-up windows with sub-MHz steps (``freqs``), as in panels b-d of the paper.
The drive and the pi pulses share the qubit generator, so every drive frequency must lie
in its Nyquist zone, and the RF-board drive filter must pass it (warned, not changed).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from qick.asm_v2 import QickSweep1D
from scipy.special import erf
from tqdm import tqdm

from ...exp_handling.datamanagement import AttrDict
from ..general.qick_experiment import QickExperiment
from ..general.qick_program import QickProgram
from .mist import STATE_COLORS, assign_states, blob_fit

XLABEL = "Drive frequency / qubit frequency"
PREP_LABELS = {"g": "Prepared g", "e": "Prepared e", "f": "Prepared f",
               "e_swap": "Prepared e, g-e pi pulse before readout"}


def drive_area(length, ramp_sigma, ramp_sigma_inc):
    """Integral of the squared flat-top envelope (peak 1) in us: flat part plus both Gaussian ramps."""
    return length + ramp_sigma * np.sqrt(np.pi) * erf(ramp_sigma_inc / 2)


def zeta_from_coef(coef, f_d, f_ge):
    """Drive amplitude per gain (MHz) from the Stark shift per gain^2 (MHz), Eq. S37 inverted."""
    return np.sqrt(8 * np.abs(coef) / f_ge * (f_d**2 - f_ge**2) ** 2 / f_d**2)


def coef_from_zeta(zeta, f_d, f_ge):
    """Stark shift per gain^2 (MHz) from the drive amplitude per gain (MHz), Eq. S37."""
    return f_ge * zeta**2 * f_d**2 / (8 * (f_d**2 - f_ge**2) ** 2)


def fit_stark_phase(gains, phases_deg, I, Q, area, min_contrast=0.5, max_chi2=50.0):
    """
    Stark shift per gain^2 from Ramsey phase sweeps at several drive gains.

    gains: (n,) drive gains, gains[0] = 0 is the reference; phases_deg: (m,) phase of the
    second pi/2; I, Q: (n, m) averaged signal; area: drive_area() in us.
    Returns coef and coef_err (MHz per gain^2, signed in QICK's phase convention), the
    unwrapped phase change per gain (rad, NaN where unused), contrast relative to gain 0,
    the mask of points used, reduced chi^2 of the line through the origin, ambiguous (the
    first step is within a quarter turn of pi, so it may have wrapped) and resolved (two or
    more points, not ambiguous, |coef| > 3 errors, chi^2 below max_chi2: a phase that is not
    proportional to gain^2, e.g. growing as gain^4 where a drive harmonic or a two-photon
    process sits near f_ge, is not the shift Eq. S37 describes).
    """
    gains = np.asarray(gains, dtype=float)
    n, m = len(gains), len(phases_deg)
    z = np.asarray(I, dtype=float) + 1j * np.asarray(Q, dtype=float)
    zc = z - z.mean()
    # Project on the principal axis of all points: the line between the g and e blobs
    _, _, vt = np.linalg.svd(np.column_stack([zc.real.ravel(), zc.imag.ravel()]), full_matrices=False)
    y = (zc * (vt[0, 0] - 1j * vt[0, 1])).real

    ph = np.deg2rad(np.asarray(phases_deg, dtype=float))
    A = np.column_stack([np.ones(m), np.cos(ph), np.sin(ph)])
    p = np.linalg.lstsq(A, y.T, rcond=None)[0]                     # (3, n)
    amp = np.hypot(p[1], p[2])
    theta = np.arctan2(p[2], p[1])
    dof = m - 3
    s = np.sqrt(((y.T - A @ p) ** 2).sum(axis=0) / dof) if dof > 0 else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta_err = s / (amp * np.sqrt(m / 2))
        contrast = amp / amp[0]

    out = {"coef": np.nan, "coef_err": np.nan, "dphase": np.full(n, np.nan), "contrast": contrast,
           "used": np.zeros(n, dtype=bool), "chi2": np.nan, "ambiguous": False, "resolved": False}
    # The gain-0 fringe is the reference: it must stand well above the noise (amp error = s sqrt(2/m))
    if not (np.isfinite(theta_err[0]) and amp[0] > 5 * s[0] * np.sqrt(2 / m)):
        return out

    used = (contrast > min_contrast) & np.isfinite(theta_err) & (gains > 0)
    idx = np.flatnonzero(used)[np.argsort(gains[used])]
    if len(idx) == 0:
        return out
    dth = np.angle(np.exp(1j * (theta - theta[0])))
    g2 = gains**2
    w = np.zeros(n)
    w[idx] = 1 / (theta_err[idx] ** 2 + theta_err[0] ** 2)

    # Smallest gain on the principal branch, then each next one on the branch closest to the
    # line through the points before it
    dph = np.full(n, np.nan)
    num = den = 0.0
    for i in idx:
        pred = num / den * g2[i] if den > 0 else 0.0
        dph[i] = dth[i] + 2 * np.pi * np.round((pred - dth[i]) / (2 * np.pi))
        num += w[i] * g2[i] * dph[i]
        den += w[i] * g2[i] ** 2
    k, k_err = num / den, 1 / np.sqrt(den)
    nu = len(idx)
    ambiguous = bool(abs(dph[idx[0]]) > 0.75 * np.pi)
    chi2 = (w[idx] * (dph[idx] - k * g2[idx]) ** 2).sum() / (nu - 1) if nu > 1 else np.nan
    out.update(coef=k / (2 * np.pi * area), coef_err=k_err / (2 * np.pi * area), dphase=dph, used=used,
               chi2=chi2, ambiguous=ambiguous,
               resolved=bool(nu >= 2 and not ambiguous and abs(k) > 3 * k_err and chi2 < max_chi2))
    return out


class LandscapeProgram(QickProgram):
    """
    Shared setup: the flat-top drive on the qubit generator, at drive_freq and drive_gain.
    """

    def __init__(self, soccfg, final_delay, cfg):
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg)

    def add_drive(self, cfg, length):
        self.add_gauss(ch=self.qubit_ch, name="drive_ramp", sigma=cfg.expt.ramp_sigma,
                       length=cfg.expt.ramp_sigma * cfg.expt.ramp_sigma_inc, even_length=True)
        self.add_pulse(ch=self.qubit_ch, name="drive", style="flat_top", envelope="drive_ramp",
                       freq=cfg.expt.drive_freq, phase=0, gain=cfg.expt.drive_gain, length=length)


class LandscapeStarkProgram(LandscapeProgram):
    """
    pi/2 - drive - pi/2 - readout, with the drive gain and the phase of the second pi/2 swept
    in hardware inside the averaging loop (every rep visits every gain, 0 included).
    """

    def _initialize(self, cfg):
        cfg = AttrDict(self.cfg)
        q = cfg.expt.qubit[0]
        self.add_loop("gain_loop", cfg.expt.expts_cal + 1)
        self.add_loop("phase_loop", cfg.expt.expts_phase)
        super()._initialize(cfg, readout="standard")

        # pi/2 pulses at half the pi gain, as in T2Program
        pulse = {key: value[q] for key, value in cfg.device.qubit.pulses.pi_ge.items()}
        pulse.update(freq=cfg.device.qubit.f_ge[q], gain=pulse["gain"] / 2, phase=0)
        super().make_pulse(pulse, "pi2_prep")
        pulse["phase"] = cfg.expt.read_phase
        super().make_pulse(pulse, "pi2_read")
        self.add_drive(cfg, cfg.expt.cal_length)

    def _body(self, cfg):
        cfg = AttrDict(self.cfg)
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)
        self.pulse(ch=self.qubit_ch, name="pi2_prep", t=0)
        self.delay_auto(t=0.01, tag="prep")
        self.pulse(ch=self.qubit_ch, name="drive", t=0)
        self.delay_auto(t=0.01, tag="drive")
        self.pulse(ch=self.qubit_ch, name="pi2_read", t=0)
        self.delay_auto(t=0.01, tag="read")
        super().measure(cfg)


class LandscapeLeakProgram(LandscapeProgram):
    """
    prep - drive - post_delay - readout, with the drive gain swept inside the shot loop.
    """

    def _initialize(self, cfg):
        cfg = AttrDict(self.cfg)
        q = cfg.expt.qubit[0]
        # Shots outside, gains inside: each shot steps through every gain
        self.add_loop("shotloop", cfg.expt.shots)
        self.add_loop("gain_loop", cfg.expt.expts_gain)
        super()._initialize(cfg, readout="standard")

        if cfg.expt.pulse_e or cfg.expt.pulse_swap:
            super().make_cfg_pulse(q, cfg.device.qubit.f_ge, "pi_ge")
        if cfg.expt.pulse_f:
            super().make_cfg_pulse(q, cfg.device.qubit.f_ef, "pi_ef")
        self.add_drive(cfg, cfg.expt.length)

    def _body(self, cfg):
        cfg = AttrDict(self.cfg)
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)
        if cfg.expt.pulse_e:
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
            self.delay_auto(t=0.01, tag="prep_e")
        if cfg.expt.pulse_f:
            self.pulse(ch=self.qubit_ch, name="pi_ef", t=0)
            self.delay_auto(t=0.01, tag="prep_f")
        self.pulse(ch=self.qubit_ch, name="drive", t=0)
        self.delay_auto(t=cfg.expt.post_delay, tag="post")
        if cfg.expt.pulse_swap:
            # e -> g, so population that left e for f or above reads differently from e
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
            self.delay_auto(t=0.01, tag="swap")
        super().measure(cfg)


class ExcitationLandscape(QickExperiment):
    """
    Transitions out of the prepared state versus the frequency and Stark-shift power of a
    tone on the qubit drive line (experimental Fig. 2 of arXiv:2501.09161).

    Parameters:
        x_start, x_stop, expts_x: drive frequencies as multiples of f_ge (linear); x_stop
            defaults to 2 or the edge of the qubit generator's Nyquist zone
        freqs (list): explicit drive frequencies in MHz instead (zoom windows)
        skip_width (float): drive frequencies within this many MHz of f_ge are skipped
        prep (list): prepared states, from "g", "e", "f", "e_swap"; must include "g" (blob
            reference). "e_swap" is e with a g-e pi pulse after the drive: e reads as g, so
            leakage to f or above shows even when the readout cannot tell f from e; it needs
            "e" in the list for the e blob
        shots (int): shots per gain, per prepared state, per frequency
        max_gain (float): largest drive gain
        expts_gain (int): drive gains, linear from 0 (the blob and leakage reference)
        stark_max (float): if set, each frequency's gains end where the calibrated shift / f_ge
            reaches stark_max (capped at max_gain), so every column spans the same y range
        length (float): flat part of the drive in us
        ramp_sigma, ramp_sigma_inc: Gaussian ramps of the drive (sigma in us, ramp envelope
            length in sigmas, split between the rising and falling edge)
        post_delay (float): wait between the drive and the readout in us
        calibrate (bool): run the Stark calibration (without it the map is versus gain only)
        cal_points (int): calibration frequencies spread evenly over the sweep, the rest
            interpolated through zeta; None = every drive frequency
        cal_gain (float): largest calibration gain
        expts_cal (int): non-zero calibration gains, linear up to cal_gain
        cal_length (float): flat part of the calibration drive in us; default
            min(5, T2r / 10)
        expts_phase (int): phases of the second pi/2 (at least 4)
        cal_reps (int): averages per calibration point
        cal_min_contrast (float): fraction of the gain-0 fringe contrast a calibration point
            must keep to be used
        final_delay (float): passive reset time in us; default readout.final_delay
        reps: keep 1, every leakage shot is stored

    Time: n_freq * (len(prep) * shots * expts_gain + calibrated fraction * (expts_cal + 1)
    * expts_phase * cal_reps) * (final_delay + sequence); acquire() prints the estimate.
    """

    def __init__(
        self,
        cfg_dict: Dict[str, Any],
        qi: int = 0,
        go: bool = True,
        params: Optional[Dict[str, Any]] = None,
        prefix: Optional[str] = None,
        progress: bool = True,
        display: bool = True,
        print: bool = False,
    ) -> None:
        if params is None:
            params = {}
        if prefix is None:
            prefix = f"excitation_landscape_qubit{qi}"
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi)

        qubit = self.cfg.device.qubit
        params_def = {
            "x_start": 0.3,
            "x_stop": min(2.0, 0.98 * self._zone(qi)[1] / qubit.f_ge[qi]),
            "expts_x": 61,
            "freqs": None,
            "skip_width": 50.0,
            "prep": ["g", "e"],
            "shots": 300,
            "max_gain": qubit.max_gain,
            "expts_gain": 16,
            "stark_max": None,
            "length": 2.0,
            "ramp_sigma": 0.02,
            "ramp_sigma_inc": 5,
            "post_delay": 0.05,
            "calibrate": True,
            "cal_points": None,
            "cal_gain": qubit.max_gain,
            "expts_cal": 6,
            "cal_length": min(5.0, qubit.T2r[qi] / 10),
            "expts_phase": 6,
            "cal_reps": 2 * self.reps,
            "cal_min_contrast": 0.5,
            "final_delay": self.cfg.device.readout.final_delay[qi],
            "active_reset": False,
            "reps": 1,
            "qubit": [qi],
            "qubit_chan": self.cfg.hw.soc.adcs.readout.ch[qi],
        }
        self.cfg.expt = {**params_def, **params}
        super().check_params(params_def)

        prep = list(self.cfg.expt.prep)
        if "g" not in prep or len(set(prep)) != len(prep) or not set(prep) <= {"g", "e", "f", "e_swap"}:
            raise ValueError(f"prep must be distinct states from g, e, f, e_swap and include g; got {prep}")
        if "e_swap" in prep and "e" not in prep:
            raise ValueError("e_swap needs e in prep: its shots are classified with the e blob")
        if self.cfg.expt.active_reset:
            raise ValueError("active reset cannot return a leaked qubit; use the passive final_delay")
        if self.cfg.expt.reps != 1:
            raise ValueError("reps must be 1: every shot is stored, use shots for statistics")
        if self.cfg.expt.expts_phase < 4:
            raise ValueError("expts_phase must be at least 4 to fit the fringe phase with an error")
        self.drive_freqs(verbose=True)

        if print:
            super().print()
            go = False
        if go:
            self.go(analyze=True, display=display, progress=progress, save=True)

    def _zone(self, qi):
        """Frequency range (MHz) of the qubit generator's Nyquist zone."""
        ch = self.cfg.hw.soc.dacs.qubit.ch[qi]
        fs = self.soccfg["gens"][ch]["fs"]
        nqz = self.cfg.hw.soc.dacs.qubit.nyquist[qi]
        return (nqz - 1) * fs / 2, nqz * fs / 2

    def drive_freqs(self, verbose=False):
        """Drive frequencies in MHz, without those within skip_width of f_ge; checks zone and filter."""
        e = self.cfg.expt
        qi = e.qubit[0]
        f_ge = self.cfg.device.qubit.f_ge[qi]
        if e.freqs is not None:
            freqs = np.asarray(e.freqs, dtype=float)
        else:
            freqs = f_ge * np.linspace(e.x_start, e.x_stop, e.expts_x)
        near = np.abs(freqs - f_ge) < e.skip_width
        freqs = freqs[~near]
        if verbose and near.any():
            print(f"skipping {near.sum()} drive frequencies within {e.skip_width:g} MHz of f_ge")

        lo, hi = self._zone(qi)
        bad = (freqs <= lo) | (freqs >= hi)
        if bad.any():
            raise ValueError(f"drive frequencies {freqs[bad]} MHz are outside the qubit generator's Nyquist "
                             f"zone ({lo:.0f} to {hi:.0f} MHz), which the pi pulses fix")

        dq = self.cfg.hw.soc.dacs.qubit
        ftype, fc, bw = dq.filter_type[qi], dq.filter_fc[qi], dq.filter_bw[qi]
        blocked = {"bandpass": np.abs(freqs - fc) > bw / 2, "lowpass": freqs > fc,
                   "highpass": freqs < fc}.get(ftype, np.zeros(len(freqs), dtype=bool))
        if verbose and blocked.any():
            print(f"warning: {blocked.sum()} drive frequencies are outside the qubit drive {ftype} filter "
                  f"(fc {fc:g}, bw {bw:g} MHz); set it to pass the sweep (rfboard.setup_qubit_drive_chain)")
        return freqs

    def cal_gains(self):
        """Calibration gains: linear from 0 to cal_gain (the hardware gain loop)."""
        e = self.cfg.expt
        return np.linspace(0, e.cal_gain, e.expts_cal + 1)

    def cal_phases(self):
        n = self.cfg.expt.expts_phase
        return 360 * np.arange(n) / n

    def coef_at(self, freqs, cal_freqs, cal_coef, resolved):
        """|Stark shift per gain^2| at freqs, interpolating log zeta between resolved calibrations."""
        f_ge = self.cfg.device.qubit.f_ge[self.cfg.expt.qubit[0]]
        ok = np.asarray(resolved, dtype=bool)
        if not ok.any():
            return np.full(len(freqs), np.nan)
        cf = np.asarray(cal_freqs)[ok]
        lz = np.log(zeta_from_coef(np.asarray(cal_coef)[ok], cf, f_ge))
        order = np.argsort(cf)
        zeta = np.exp(np.interp(freqs, cf[order], lz[order]))
        return coef_from_zeta(zeta, np.asarray(freqs), f_ge)

    @staticmethod
    def _acquire_once_more(prog, soc):
        """First readout of prog.acquire, retried once: bf1_soc's streamer occasionally returns
        a few points too many ("got too much data") and the next acquisition is fine."""
        try:
            return np.asarray(prog.acquire(soc, threshold=None, progress=False)[0][0])
        except Exception as err:
            print(f"acquire failed ({err!r}), retrying once")
            return np.asarray(prog.acquire(soc, threshold=None, progress=False)[0][0])

    def acquire(self, progress: bool = False) -> Dict[str, Any]:
        e = self.cfg.expt
        qi = e.qubit[0]
        f_ge = self.cfg.device.qubit.f_ge[qi]
        soc = self.im[self.cfg.aliases.soc]
        prep = list(e.prep)
        freqs = self.drive_freqs()
        nf = len(freqs)
        if e.calibrate:
            cal_idx = (np.arange(nf) if e.cal_points is None or e.cal_points >= nf
                       else np.unique(np.linspace(0, nf - 1, e.cal_points).round().astype(int)))
        else:
            cal_idx = np.zeros(0, dtype=int)
        cal_freqs = freqs[cal_idx]
        cg, cph = self.cal_gains(), self.cal_phases()
        area = drive_area(e.cal_length, e.ramp_sigma, e.ramp_sigma_inc)

        ramp = e.ramp_sigma * e.ramp_sigma_inc
        t_cal = len(cal_freqs) * len(cg) * e.expts_phase * e.cal_reps * (e.final_delay + e.cal_length + ramp + 1)
        t_leak = nf * len(prep) * e.shots * e.expts_gain * (e.final_delay + e.length + ramp + 1)
        print(f"{nf} drive frequencies ({len(cal_freqs)} calibrated): about {(t_cal + t_leak) / 6e7:.0f} min")

        # Stark calibration: Ramsey phase versus drive gain at each calibration frequency, all
        # gains in one program so the reference shares the qubit's drift
        cal_I = np.full((len(cal_freqs), len(cg), len(cph)), np.nan)
        cal_Q = np.full_like(cal_I, np.nan)
        coef = np.full(len(cal_freqs), np.nan)
        resolved = np.zeros(len(cal_freqs), dtype=bool)
        n_cal = 0
        try:
            for i, f in enumerate(tqdm(cal_freqs, disable=not progress, desc="Stark calibration")):
                cfg = AttrDict(copy.deepcopy(dict(self.cfg)))
                cfg.expt.update(drive_freq=float(f), reps=e.cal_reps,
                                drive_gain=QickSweep1D("gain_loop", 0, float(cg[-1])),
                                read_phase=QickSweep1D("phase_loop", 0, cph[-1]))
                prog = LandscapeStarkProgram(soccfg=self.soccfg, final_delay=e.final_delay, cfg=cfg)
                iq = self._acquire_once_more(prog, soc)                          # (gains, phases, 2)
                cal_I[i], cal_Q[i] = iq[..., 0], iq[..., 1]
                fit = fit_stark_phase(cg, cph, cal_I[i], cal_Q[i], area, e.cal_min_contrast)
                coef[i], resolved[i] = fit["coef"], fit["resolved"]
                n_cal = i + 1
        except (KeyboardInterrupt, Exception) as err:
            print(f"calibration stopped after {n_cal} of {len(cal_freqs)} frequencies ({err!r})")
        cal_freqs, cal_I, cal_Q = cal_freqs[:n_cal], cal_I[:n_cal], cal_Q[:n_cal]
        coef_used = self.coef_at(freqs, cal_freqs, coef[:n_cal], resolved[:n_cal])

        end_gain = np.full(nf, float(e.max_gain))
        if e.stark_max is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                g_top = np.sqrt(e.stark_max * f_ge / coef_used)
            end_gain = np.where(np.isfinite(g_top), np.minimum(g_top, e.max_gain), e.max_gain)
        gain_pts = end_gain[:, None] * np.linspace(0, 1, e.expts_gain)[None]

        # Leakage: shots at every gain, for each prepared state, frequency by frequency
        I = np.full((nf, len(prep), e.shots, e.expts_gain), np.nan, dtype=np.float32)
        Q = np.full_like(I, np.nan)
        n_done = 0
        try:
            for i, f in enumerate(tqdm(freqs, disable=not progress, desc="Leakage")):
                for k, p in enumerate(prep):
                    cfg = AttrDict(copy.deepcopy(dict(self.cfg)))
                    cfg.expt.update(drive_freq=float(f), pulse_e=p in ("e", "f", "e_swap"), pulse_f=p == "f",
                                    pulse_swap=p == "e_swap",
                                    drive_gain=QickSweep1D("gain_loop", 0, float(end_gain[i])))
                    prog = LandscapeLeakProgram(soccfg=self.soccfg, final_delay=e.final_delay, cfg=cfg)
                    shots = self._acquire_once_more(prog, soc)                   # (shots, gains, 2)
                    I[i, k], Q[i, k] = shots[..., 0], shots[..., 1]
                n_done = i + 1
        except (KeyboardInterrupt, Exception) as err:
            # keep what was measured: a failed program late in a long run should not cost the run
            print(f"stopped after {n_done} of {nf} drive frequencies; keeping those ({err!r})")

        self.data = {
            "drive_freqs": freqs[:n_done],
            "xpts": freqs[:n_done] / f_ge,
            "gain_pts": gain_pts[:n_done],
            "I": I[:n_done],              # (freq, prep, shots, gain)
            "Q": Q[:n_done],
            "cal_freqs": cal_freqs,
            "cal_gains": cg,
            "cal_phases": cph,
            "cal_I": cal_I,               # (cal freq, cal gain, phase)
            "cal_Q": cal_Q,
        }
        return self.data

    def analyze(self, data=None, out_sigma=4.0, max_chi2=50.0, cal_from=None, ref_window=1, verbose=True,
                **kwargs):
        """
        Fit the Stark calibration, classify every shot and count populations.

        out_sigma: distance from every blob, in blob widths, beyond which a shot is "other"
        max_chi2: calibrations whose phase is not proportional to gain^2 (reduced chi^2 above
            this) are not used; their columns take zeta from the neighbours
        cal_from: h5 file(s) of other ExcitationLandscape runs on the same qubit and drive line
            whose resolved calibrations are pooled with this run's for the power axis (zeta is
            a property of the line); for windows where this run's own calibration fails
        ref_window: number of neighbouring columns (in acquisition order) whose gain-0 points
            are pooled (median) into each column's zero-drive reference; 1 = the column's own,
            which shares any baseline change of its few minutes (on S130 the baseline moves by
            2-4 sigma between columns, and pooling turned that into stripes). A column whose own
            gain-0 point is more than 4 sigma off the pooled median keeps its own reference
        """
        if data is None:
            data = self.data
        e = self.cfg.expt
        qi = e.qubit[0]
        f_ge = self.cfg.device.qubit.f_ge[qi]
        prep = list(e.prep)
        freqs = np.asarray(data["drive_freqs"], dtype=float)
        gains = np.asarray(data["gain_pts"], dtype=float)
        nf = len(freqs)

        cal_freqs = np.asarray(data["cal_freqs"], dtype=float)
        area = drive_area(e.cal_length, e.ramp_sigma, e.ramp_sigma_inc)
        fits = [fit_stark_phase(data["cal_gains"], data["cal_phases"], data["cal_I"][i], data["cal_Q"][i],
                                area, e.cal_min_contrast, max_chi2) for i in range(len(cal_freqs))]
        coef = np.array([f["coef"] for f in fits])
        coef_err = np.array([f["coef_err"] for f in fits])
        resolved = np.array([f["resolved"] for f in fits], dtype=bool)
        ambiguous = np.array([f["ambiguous"] for f in fits], dtype=bool)

        ext_freqs, ext_coef = [], []
        for path in ([] if cal_from is None else np.atleast_1d(cal_from)):
            other = ExcitationLandscape.from_h5file(str(path))
            oe, od = other.cfg.expt, other.data
            if list(oe.qubit) != list(e.qubit):
                raise ValueError(f"{path} is qubit {oe.qubit}, this run is qubit {e.qubit}")
            oarea = drive_area(oe.cal_length, oe.ramp_sigma, oe.ramp_sigma_inc)
            for i, fr in enumerate(np.asarray(od["cal_freqs"], dtype=float)):
                fit = fit_stark_phase(od["cal_gains"], od["cal_phases"], od["cal_I"][i], od["cal_Q"][i],
                                      oarea, oe.cal_min_contrast, max_chi2)
                if fit["resolved"]:
                    ext_freqs.append(fr)
                    ext_coef.append(fit["coef"])
        ext_freqs, ext_coef = np.array(ext_freqs), np.array(ext_coef)
        coef_used = self.coef_at(freqs, np.concatenate([cal_freqs, ext_freqs]), np.concatenate([coef, ext_coef]),
                                 np.concatenate([resolved, np.ones(len(ext_freqs), dtype=bool)]))
        stark = coef_used[:, None] * gains**2 / f_ge          # shift / f_ge, (freq, gain)

        I = np.asarray(data["I"], dtype=float)
        Q = np.asarray(data["Q"], dtype=float)
        # Blobs from the plainly prepared states; e_swap shots are classified with them and
        # stay in their state when they read g
        states = [p for p in prep if p != "e_swap"]
        ref = [prep.index(s) for s in states]
        stay = [states.index("g") if p == "e_swap" else states.index(p) for p in prep]
        n_cls = len(states) + 1
        pops = np.full((nf, len(prep), n_cls, gains.shape[1]), np.nan)
        centers = np.full((nf, len(states), 2), np.nan)
        sigma = np.full(nf, np.nan)
        for i in range(nf):
            # gain 0 is the same no-drive reference at every frequency: fit the blobs there
            init = np.array([[np.median(I[i, k, :, 0]), np.median(Q[i, k, :, 0])] for k in ref])
            pts = np.column_stack([I[i, ref, :, 0].ravel(), Q[i, ref, :, 0].ravel()])
            centers[i], sigma[i], _ = blob_fit(pts, init)
            labels = assign_states(I[i], Q[i], centers[i], sigma[i], out_sigma)
            pops[i] = np.stack([(labels == c).mean(axis=1) for c in range(n_cls)], axis=1)

        leave = 1 - np.stack([pops[:, k, stay[k]] for k in range(len(prep))], axis=1)   # (freq, prep, gain)
        half = max(0, int(ref_window) // 2)
        win = [slice(max(0, i - half), i + half + 1) for i in range(nf)]
        pooled = np.array([np.nanmedian(leave[w, :, 0], axis=0) for w in win]).reshape(nf, len(prep), 1)
        n_ref = np.array([len(range(nf)[w]) for w in win])[:, None, None]
        # binomial errors, floored at one count (median: pi/2 x the mean's variance)
        var = np.maximum(leave * (1 - leave), 1 / I.shape[2]) / I.shape[2]
        var_pooled = var[..., :1] * np.pi / 2 / n_ref
        # A column whose own gain-0 point is off the neighbourhood by > 4 sigma was taken in a
        # readout episode (the baseline jumps for minutes on this kind of chip): it keeps its own
        own = leave[..., :1]
        episode = np.abs(own - pooled) > 4 * np.sqrt(var[..., :1] + var_pooled)
        ref0 = np.where(episode, own, pooled)
        dleave_err = np.sqrt(var + np.where(episode, var[..., :1], var_pooled))
        data.update({
            "cal_coef": coef, "cal_coef_err": coef_err, "cal_resolved": resolved, "cal_ambiguous": ambiguous,
            "cal_zeta": zeta_from_coef(coef, cal_freqs, f_ge),
            "cal_dphase": np.array([f["dphase"] for f in fits]).reshape(len(cal_freqs), len(data["cal_gains"])),
            "cal_contrast": np.array([f["contrast"] for f in fits]).reshape(len(cal_freqs), len(data["cal_gains"])),
            "cal_chi2": np.array([f["chi2"] for f in fits]),
            "cal_ext_freqs": ext_freqs, "cal_ext_coef": ext_coef,
            "stark_coef": coef_used, "stark": stark,
            "pops": pops, "centers": centers, "sigma": sigma, "out_sigma": out_sigma,
            "leave": leave, "leave_ref": ref0[..., 0], "dleave": leave - ref0, "dleave_err": dleave_err,
            "other": pops[:, :, -1], "ref_window": ref_window, "ref_episode": episode[..., 0],
        })
        if verbose:
            self.summary(data)
        return data

    def summary(self, data=None):
        if data is None:
            data = self.data
        e = self.cfg.expt
        f_ge = self.cfg.device.qubit.f_ge[e.qubit[0]]
        res = np.asarray(data["cal_resolved"], dtype=bool)
        if len(res):
            rng = ""
            if res.any():
                c, z = np.abs(data["cal_coef"][res]), data["cal_zeta"][res]
                rng = (f"; shift per gain^2 {c.min():.3g} to {c.max():.3g} MHz, drive amplitude per gain "
                       f"{z.min():.3g} to {z.max():.3g} MHz (Eq. S37)")
            amb = int(np.sum(data["cal_ambiguous"]))
            amb = f" ({amb} with an ambiguous 2 pi branch, lower cal_gain there)" if amb else ""
            print(f"Stark calibration: {res.sum()} of {len(res)} frequencies resolved{amb}{rng}")
        top = data["stark"][:, -1]
        if np.isfinite(top).any():
            print(f"top of the gain sweep: shift / f_ge {np.nanmin(top):.2g} to {np.nanmax(top):.2g}")
        x = np.asarray(data["xpts"])
        for k, p in enumerate(e.prep):
            d = data["dleave"][:, k]
            i, j = np.unravel_index(np.nanargmax(d), d.shape)
            y = data["stark"][i, j]
            at = f", shift / f_ge {y:.2g}" if np.isfinite(y) else ""
            print(f"prep {p}: largest added transition probability {d[i, j]:.3f} at drive {x[i]:.4f} f_ge "
                  f"({x[i] * f_ge:.1f} MHz), gain {data['gain_pts'][i, j]:.3g}{at}")

    def _guides(self, ax, xlim):
        """Dashed lines at the e-f transition and the g-f two-photon transition."""
        qubit = self.cfg.device.qubit
        qi = self.cfg.expt.qubit[0]
        f_ge, f_ef = qubit.f_ge[qi], qubit.f_ef[qi]
        handles = []
        for x, style, label in [(f_ef / f_ge, "--", "e-f Transition"),
                                ((f_ge + f_ef) / 2 / f_ge, ":", "g-f Two-Photon Transition")]:
            if xlim[0] < x < xlim[1]:
                ax.axvline(x, color="0.3", ls=style, lw=0.8)
                handles.append(Line2D([], [], color="0.3", ls=style, lw=0.8, label=label))
        return handles

    def _map(self, data, yvals, ylabel, logy, vmax, suffix, cmap="Reds"):
        e = self.cfg.expt
        prep = list(e.prep)
        x = np.asarray(data["xpts"], dtype=float)
        dleave = np.asarray(data["dleave"], dtype=float)
        order = np.argsort(x)
        # Column edges: midpoints, but no wider than the median step (zoom windows leave gaps)
        xs = x[order]
        step = np.median(np.diff(xs)) if len(xs) > 1 else 0.01
        mid = (xs[1:] + xs[:-1]) / 2
        left = np.maximum(np.concatenate([[xs[0] - step / 2], mid]), xs - step / 2)
        right = np.minimum(np.concatenate([mid, [xs[-1] + step / 2]]), xs + step / 2)
        if vmax is None:
            # at least 5 binomial errors, so shot noise stays pale
            vmax = max(0.05, 5 * np.nanmedian(data["dleave_err"]), np.nanpercentile(dleave, 99.5))
        norm = Normalize(vmin=0, vmax=vmax)

        fig, axs = plt.subplots(len(prep), 2, figsize=(9.5, 3.2 * len(prep)), squeeze=False,
                                gridspec_kw={"width_ratios": [40, 1]})
        # One colourbar axis spanning the rows (tight_layout cannot place fig.colorbar(ax=list))
        gs = axs[0, 1].get_gridspec()
        for a in axs[:, 1]:
            a.remove()
        cax = fig.add_subplot(gs[:, 1])
        mappable = None
        for k, p in enumerate(prep):
            ax = axs[k, 0]
            for n, i in enumerate(order):
                y, c = np.asarray(yvals[i], dtype=float), dleave[i, k]
                keep = np.isfinite(y) & ((y > 0) if logy else True)
                y, c = y[keep], c[keep]
                if len(y) < 2:
                    continue
                if logy:
                    ly = np.log(y)
                    edges = np.exp(np.concatenate([[1.5 * ly[0] - 0.5 * ly[1]], (ly[1:] + ly[:-1]) / 2,
                                                   [1.5 * ly[-1] - 0.5 * ly[-2]]]))
                else:
                    edges = np.concatenate([[max(0, 1.5 * y[0] - 0.5 * y[1])], (y[1:] + y[:-1]) / 2,
                                            [1.5 * y[-1] - 0.5 * y[-2]]])
                mappable = ax.pcolormesh([left[n], right[n]], edges, c[:, None], cmap=cmap, norm=norm,
                                         shading="flat")
            if logy:
                ax.set_yscale("log")
            xlim = (left[0], right[-1])
            ax.set_xlim(*xlim)
            handles = self._guides(ax, xlim)
            ax.text(0.01, 0.97, PREP_LABELS[p], transform=ax.transAxes, ha="left", va="top", fontsize=9,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
            ax.set_ylabel(ylabel)
            ax.tick_params(labelbottom=True)
        for ax in axs[1:, 0]:
            ax.sharex(axs[0, 0])
        axs[-1, 0].set_xlabel(XLABEL)
        f_ge = self.cfg.device.qubit.f_ge[e.qubit[0]]
        top = axs[0, 0].secondary_xaxis("top", functions=(lambda v: v * f_ge, lambda f: f / f_ge))
        top.set_xlabel("Drive frequency (MHz)")
        if mappable is not None:
            fig.colorbar(mappable, cax=cax, label="Transition probability (above zero drive)")
        if handles:
            axs[-1, 0].legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.28), ncol=2,
                              frameon=False)
        self.save_fig(fig, suffix)
        return fig

    def display(self, data=None, logy=None, vmax=None, **kwargs):
        """
        Maps of the added transition probability versus drive frequency and Stark shift (the
        Fig. 2 analogue; log y when the column tops span more than a decade and a half) and
        versus drive gain, and the Stark calibration.

        logy: force the Stark-axis scale; vmax: top of the colour scale (default the 99.5th
        percentile, but at least 5 median binomial errors)
        """
        if data is None:
            data = self.data
        f_ge = self.cfg.device.qubit.f_ge[self.cfg.expt.qubit[0]]
        stark = np.asarray(data["stark"], dtype=float)
        if np.isfinite(stark).any():
            top = stark[:, -1][np.isfinite(stark[:, -1]) & (stark[:, -1] > 0)]
            if logy is None:
                logy = len(top) > 1 and top.max() / top.min() > 30
            self._map(data, stark, "Stark shift / qubit frequency", logy, vmax, "_map")
        self._map(data, data["gain_pts"], "Drive gain (DAC units)", False, vmax, "_gain_map")

        cal_x = np.asarray(data["cal_freqs"], dtype=float) / f_ge
        x = np.asarray(data["xpts"], dtype=float)
        # borrowed calibrations (cal_from) near this run's window
        ext_x = np.asarray(data.get("cal_ext_freqs", []), dtype=float) / f_ge
        ext_c = np.asarray(data.get("cal_ext_coef", []), dtype=float)
        near = (ext_x > x.min() - 0.05) & (ext_x < x.max() + 0.05) if len(x) else np.zeros(0, dtype=bool)
        ext_x, ext_c = ext_x[near], ext_c[near]
        if len(cal_x) or len(ext_x):
            res = np.asarray(data["cal_resolved"], dtype=bool)
            fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
            o = np.argsort(x)
            series = [(np.abs(data["cal_coef"]), data["cal_coef_err"], np.asarray(data["stark_coef"]),
                       "Stark shift per gain$^2$ (MHz)"),
                      (data["cal_zeta"], data["cal_zeta"] * data["cal_coef_err"] / (2 * np.abs(data["cal_coef"])),
                       zeta_from_coef(np.asarray(data["stark_coef"]), x * f_ge, f_ge),
                       "Drive amplitude per gain (MHz)")]
            ext = [np.abs(ext_c), zeta_from_coef(ext_c, ext_x * f_ge, f_ge)]
            for ax, logscale, ev, (val, err, interp, ylabel) in zip(axs, [True, False], ext, series):
                ax.plot(x[o], interp[o], "-", color="0.6", lw=1, label="Used for the map")
                if len(ext_x):
                    ax.plot(ext_x, ev, "s", ms=4, mfc="none", color="0.4", label="Calibrated in another run")
                ax.errorbar(cal_x[res], val[res], yerr=err[res], fmt="o", ms=4, color=STATE_COLORS["g"],
                            label="Calibrated")
                if (~res).any():
                    v = np.where(np.isfinite(val[~res]) & (val[~res] > 0), val[~res], np.nan)
                    ax.plot(cal_x[~res], v, "o", ms=4, mfc="none", color=STATE_COLORS["e"], label="Not resolved")
                if logscale:
                    ax.set_yscale("log")
                ax.set_xlabel(XLABEL)
                ax.set_ylabel(ylabel)
                self._guides(ax, ax.get_xlim())
            axs[-1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
            self.save_fig(fig, "_stark")
        return data
