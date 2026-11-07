"""
Measurement-induced state transitions (MIST).

A strong tone on the readout resonator can drive the transmon out of the state it was
prepared in, at photon numbers well below the dispersive n_crit: multi-photon
resonances between dressed transmon levels carry population from |g> or |e> to higher
levels, up to states above the cosine well (Sank et al. 2016, Khezri et al. 2023,
Dumas et al. 2024). The onset photon number depends on the drive frequency and, through
the charge dispersion of the high levels, on the offset charge, so it can wander in time.

Sequence, for each prepared state (g; e = pi_ge; f = pi_ge + pi_ef):

    prep - MIST pulse (const on the readout generator, gain swept) - ring-down - readout

The gain is a hardware loop inside the shot loop, so every shot steps through all gains
and all gains are measured within the same minutes. The prepared states run as separate
programs, alternated ``rounds`` times. Every shot is kept.

Analysis: the readout blobs come from the shots at the smallest gain (start_gain = 0
means no MIST pulse), one isotropic Gaussian per prepared state with a shared width
(a small EM fit, so the decayed shots of the e preparation go to g). Every shot is
assigned to the nearest blob, or to "other" if it lies more than ``out_sigma`` widths
from all of them: a level the calibration did not prepare. Populations are raw
assignment fractions; at gain 0 they include readout errors and the decay during the
pulse, so read the change with gain.

Photon axis: n = readout.nstark * gain^2 (photons per gain^2 at readout.frequency with
the qubit in |g>, e.g. from the readout Stark calibration), with the Lorentzian factor
when the tone is detuned by ``df``. It is a linear extrapolation of a sub-photon
calibration. Without nstark the axis is the gain.

No heralding readout, since on chips where the readout itself drives transitions it would
prepare the state it is meant to exclude, and no active reset, since a ge pi pulse cannot
return a leaked qubit: ``final_delay`` must let the highest level reached decay.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from qick.asm_v2 import QickSweep1D

from ...exp_handling.datamanagement import AttrDict
from ..general.qick_experiment import QickExperiment
from ..general.qick_program import QickProgram

STATE_COLORS = {"g": "#4053d3", "e": "#b51d14", "f": "#2ca02c", "other": "0.45"}
STATE_LABELS = {"g": "g", "e": "e", "f": "f", "other": "Other (not prepared)"}


def blob_fit(points, centers, n_iter=100):
    """
    Isotropic Gaussian mixture with one shared width, for readout blobs.

    points: (N, 2) I/Q of the calibration shots; centers: (K, 2) starting centres.
    Returns (centers, sigma, weights).
    """
    x = np.asarray(points, dtype=float)
    mu = np.array(centers, dtype=float)
    d2 = ((x[:, None, :] - mu[None]) ** 2).sum(-1)
    # |x - mu|^2 of a 2D Gaussian is 2 sigma^2 times an exponential variable
    sigma2 = np.median(d2.min(axis=1)) / (2 * np.log(2))
    w = np.full(len(mu), 1 / len(mu))
    for _ in range(n_iter):
        logp = np.log(np.maximum(w, 1e-12))[None] - d2 / (2 * sigma2)
        logp -= logp.max(axis=1, keepdims=True)
        r = np.exp(logp)
        r /= r.sum(axis=1, keepdims=True)
        nk = np.maximum(r.sum(axis=0), 1e-9)
        mu = (r.T @ x) / nk[:, None]
        d2 = ((x[:, None, :] - mu[None]) ** 2).sum(-1)
        sigma2 = (r * d2).sum() / (2 * len(x))
        w = nk / len(x)
    return mu, np.sqrt(sigma2), w


def assign_states(I, Q, centers, sigma, out_sigma):
    """Index of the nearest blob for every shot; len(centers) ("other") beyond out_sigma."""
    d2 = (I[..., None] - centers[:, 0]) ** 2 + (Q[..., None] - centers[:, 1]) ** 2
    labels = d2.argmin(axis=-1)
    labels[np.sqrt(d2.min(axis=-1)) > out_sigma * sigma] = len(centers)
    return labels


class MISTProgram(QickProgram):
    """
    prep - MIST pulse - ring-down - readout, with the MIST gain swept inside the shot loop.
    """

    def __init__(self, soccfg, final_delay, cfg):
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg)

    def _initialize(self, cfg):
        cfg = AttrDict(self.cfg)
        q = cfg.expt.qubit[0]
        # Shots outside, gains inside: each shot steps through every gain
        self.add_loop("shotloop", cfg.expt.shots)
        self.add_loop("gain_loop", cfg.expt.expts_gain)
        super()._initialize(cfg, readout="standard")

        if cfg.expt.pulse_e:
            super().make_cfg_pulse(q, cfg.device.qubit.f_ge, "pi_ge")
        if cfg.expt.pulse_f:
            super().make_cfg_pulse(q, cfg.device.qubit.f_ef, "pi_ef")

        # Same generator and frequency rounding as the readout pulse
        self.add_pulse(
            ch=self.res_ch,
            name="mist_pulse",
            style="const",
            ro_ch=self.adc_ch,
            freq=self.frequency + cfg.expt.df,
            phase=0,
            gain=cfg.expt.gain,
            length=cfg.expt.length,
        )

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

        self.pulse(ch=self.res_ch, name="mist_pulse", t=0)
        # Empty the resonator before the readout
        self.delay_auto(t=cfg.expt.ring_down, tag="ring_down")

        super().measure(cfg)


class MISTExperiment(QickExperiment):
    """
    Populations after a readout-resonator tone, versus its gain, for each prepared state.

    Parameters:
        shots (int): shots per gain, per prepared state, per round
        rounds (int): alternations of the prepared-state programs (all shots are kept)
        prep (list): prepared states, from "g", "e", "f" (f = pi_ge + pi_ef); must include "g"
        start_gain, end_gain, expts_gain: MIST gain sweep (linear in gain); keep start_gain 0,
            the smallest gain calibrates the readout blobs
        df (float): MIST tone detuning from readout.frequency in MHz
        length (float): MIST pulse length in us (const pulse, <= 100 us); default the readout length
        ring_down (float): wait between the MIST pulse and the readout in us; default 15
            photon lifetimes, 15/(2 pi kappa)
        f_rg (float): f_r(g) in MHz, only used for the photon axis when df != 0; default
            readout.frequency
        final_delay (float): passive reset time in us; default readout.final_delay
        reps: keep 1, every shot is stored

    Time: len(prep) * rounds * shots * expts_gain * (final_delay + length + ring_down + readout).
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
            prefix = f"mist_qubit{qi}"
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi)

        ro = self.cfg.device.readout
        kappa = ro.kappa[qi]
        params_def = {
            "shots": 1000,
            "reps": 1,
            "rounds": 1,
            "prep": ["g", "e"],
            "start_gain": 0.0,
            "end_gain": min(1.0, 3 * ro.gain[qi]),
            "expts_gain": 31,
            "df": 0.0,
            "length": ro.readout_length[qi],
            "ring_down": 15 / (2 * np.pi * kappa) if kappa > 0 else 10.0,
            "f_rg": ro.frequency[qi],
            "final_delay": ro.final_delay[qi],
            "active_reset": False,
            "qubit": [qi],
        }
        self.cfg.expt = {**params_def, **params}
        super().check_params(params_def)

        prep = list(self.cfg.expt.prep)
        if "g" not in prep or len(set(prep)) != len(prep) or not set(prep) <= {"g", "e", "f"}:
            raise ValueError(f"prep must be distinct states from g, e, f and include g; got {prep}")
        if self.cfg.expt.active_reset:
            raise ValueError("active reset cannot return a leaked qubit; MIST uses the passive final_delay")
        if self.cfg.expt.reps != 1:
            raise ValueError("reps must be 1: every shot is stored, use shots and rounds for statistics")

        if print:
            super().print()
            go = False
        if go:
            self.go(analyze=True, display=display, progress=progress, save=True)

    def acquire(self, progress: bool = False) -> Dict[str, Any]:
        e = self.cfg.expt
        gains = np.linspace(e.start_gain, e.end_gain, e.expts_gain)
        soc = self.im[self.cfg.aliases.soc]
        I = {p: [] for p in e.prep}
        Q = {p: [] for p in e.prep}
        for _ in range(e.rounds):
            for p in e.prep:
                cfg = AttrDict(copy.deepcopy(dict(self.cfg)))
                cfg.expt.pulse_e = p in ("e", "f")
                cfg.expt.pulse_f = p == "f"
                cfg.expt.gain = QickSweep1D("gain_loop", e.start_gain, e.end_gain)
                prog = MISTProgram(soccfg=self.soccfg, final_delay=e.final_delay, cfg=cfg)
                iq = prog.acquire(soc, threshold=None, progress=progress)
                shots = np.asarray(iq[0][0])            # first readout: (shots, gains, 2)
                I[p].append(shots[..., 0])
                Q[p].append(shots[..., 1])

        self.data = {
            "gain_pts": gains,
            "xpts": gains,
            "I": np.stack([np.concatenate(I[p], axis=0) for p in e.prep]),   # (prep, shots, gains)
            "Q": np.stack([np.concatenate(Q[p], axis=0) for p in e.prep]),
        }
        nbar = self.photon_axis(gains)
        if nbar is not None:
            self.data["nbar"] = nbar
        return self.data

    def photon_axis(self, gains):
        """Photons with the qubit in |g> at the MIST frequency, from readout.nstark; None without it."""
        qi = self.cfg.expt.qubit[0]
        ro = self.cfg.device.readout
        nstark = ro.nstark[qi]
        if nstark is None or not nstark > 0:
            return None
        lorentz = lambda d: 1 + (2 * d / ro.kappa[qi]) ** 2
        d_ro = ro.frequency[qi] - self.cfg.expt.f_rg
        return nstark * lorentz(d_ro) / lorentz(d_ro + self.cfg.expt.df) * np.asarray(gains) ** 2

    def analyze(self, data=None, out_sigma=4.0, onset_dp=0.05, verbose=True, **kwargs):
        """
        Classify every shot and count populations per gain.

        out_sigma: distance from every blob, in blob widths, beyond which a shot is "other"
        onset_dp: rise of 1 - P(prepared state) above its gain-0 value that marks the onset
        """
        if data is None:
            data = self.data
        prep = list(self.cfg.expt.prep)
        I = np.asarray(data["I"], dtype=float)
        Q = np.asarray(data["Q"], dtype=float)
        gains = np.asarray(data["gain_pts"], dtype=float)
        ref = int(np.argmin(gains))
        if gains[ref] != 0 and verbose:
            print(f"smallest gain is {gains[ref]:.4g}, not 0: the blob calibration includes a MIST pulse")

        init = np.array([[np.median(I[k, :, ref]), np.median(Q[k, :, ref])] for k in range(len(prep))])
        pts = np.column_stack([I[:, :, ref].ravel(), Q[:, :, ref].ravel()])
        centers, sigma, _ = blob_fit(pts, init)
        labels = assign_states(I, Q, centers, sigma, out_sigma)

        n_shots = labels.shape[1]
        n_cls = len(prep) + 1
        pops = np.stack([(labels == c).mean(axis=1) for c in range(n_cls)], axis=1)   # (prep, class, gains)
        # binomial error, floored at one count so empty classes still carry an error bar
        pops_err = np.sqrt(np.maximum(pops * (1 - pops), 1 / n_shots) / n_shots)

        # Onset: first gain where leaving the prepared state rises by onset_dp over gain 0
        onset_gain = np.full(len(prep), np.nan)
        for k in range(len(prep)):
            leave = 1 - pops[k, k]
            above = np.flatnonzero(leave - leave[ref] > onset_dp)
            if len(above):
                onset_gain[k] = gains[above[0]]
        dist = np.sqrt(((centers[:, None] - centers[None]) ** 2).sum(-1)) / sigma

        data.update({"centers": centers, "sigma": sigma, "separation": dist, "pops": pops,
                     "pops_err": pops_err, "onset_gain": onset_gain, "out_sigma": out_sigma,
                     "onset_dp": onset_dp})
        if "nbar" in data:
            data["onset_nbar"] = self.photon_axis(onset_gain)

        if verbose:
            self.summary(data)
        return data

    def summary(self, data=None):
        if data is None:
            data = self.data
        prep = list(self.cfg.expt.prep)
        classes = prep + ["other"]
        gains = np.asarray(data["gain_pts"])
        sep = ", ".join(f"{prep[i]}-{prep[j]} {data['separation'][i, j]:.1f}"
                        for i in range(len(prep)) for j in range(i + 1, len(prep)))
        print(f"blob width {data['sigma']:.3g} ADC units; separations (widths): {sep}; "
              f"'other' beyond {data['out_sigma']:g} widths of every blob")
        for k, p in enumerate(prep):
            row = ", ".join(f"P({c}) {data['pops'][k, i, 0]:.3f} -> {data['pops'][k, i, -1]:.3f}"
                            for i, c in enumerate(classes))
            onset = data["onset_gain"][k]
            on = "none in range" if not np.isfinite(onset) else (
                f"gain {onset:.4g}" + (f", n = {data['onset_nbar'][k]:.0f}" if "onset_nbar" in data else ""))
            print(f"prep {p}: gain {gains[0]:.3g} -> {gains[-1]:.3g}: {row}; onset (+{data['onset_dp']:g}): {on}")

    def display(self, data=None, n_iq=4, logy=False, **kwargs):
        if data is None:
            data = self.data
        prep = list(self.cfg.expt.prep)
        classes = prep + ["other"]
        gains = np.asarray(data["gain_pts"])
        if "nbar" in data:
            x = np.asarray(data["nbar"])
            xlabel = "Photons in resonator (qubit in g)"
        else:
            x, xlabel = gains, "MIST tone gain (DAC units)"

        fig, axs = plt.subplots(1, len(prep), figsize=(5 * len(prep), 4), sharey=True, squeeze=False)
        for k, p in enumerate(prep):
            ax = axs[0, k]
            for c, name in enumerate(classes):
                ax.errorbar(x, data["pops"][k, c], yerr=data["pops_err"][k, c], fmt="o-", ms=3,
                            color=STATE_COLORS[name], label=STATE_LABELS[name])
            onset = data["onset_gain"][k]
            if np.isfinite(onset):
                ax.axvline(x[np.argmin(np.abs(gains - onset))], color="k", ls="--", lw=0.8, label="Onset")
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(f"Population (prepared {p})")
            ax.tick_params(labelleft=True)
        # One legend, outside the data
        axs[0, -1].legend(title="Measured state", fontsize=8, title_fontsize=8,
                          loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        self.save_fig(fig, "_populations")

        # Raw I/Q at a few gains: new blobs show up here before they are named
        I, Q = np.asarray(data["I"]), np.asarray(data["Q"])
        idx = np.unique(np.linspace(0, len(gains) - 1, n_iq).round().astype(int))
        lims = []
        for v in (I, Q):
            lo, hi = np.percentile(v, [0.2, 99.8])
            lims.append([lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)])
        fig2, axs2 = plt.subplots(len(prep), len(idx), figsize=(3.2 * len(idx), 3 * len(prep)),
                                  sharex=True, sharey=True, squeeze=False)
        t = np.linspace(0, 2 * np.pi, 100)
        for k, p in enumerate(prep):
            for j, gi in enumerate(idx):
                ax = axs2[k, j]
                ax.hist2d(I[k, :, gi], Q[k, :, gi], bins=60, range=lims, cmap="viridis", norm=LogNorm(), cmin=1)
                for c, name in enumerate(prep):
                    cx, cy = data["centers"][c]
                    r = data["out_sigma"] * data["sigma"]
                    ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), "--", color=STATE_COLORS[name], lw=0.8)
                    ax.plot(cx, cy, "+", color=STATE_COLORS[name], ms=8)
                note = f"Prepared {p}\nGain {gains[gi]:.3g}"
                if "nbar" in data:
                    note += f"\nPhotons {data['nbar'][gi]:.0f}"
                ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
                ax.tick_params(labelleft=True, labelbottom=True)
                if k == len(prep) - 1:
                    ax.set_xlabel("I (ADC units)")
                if j == 0:
                    ax.set_ylabel("Q (ADC units)")
        fig2.tight_layout()
        self.save_fig(fig2, "_iq")
        return data
