"""
Decay of the second excited state |f>, with interleaved g and e references.

Sequence, for each prepared state (g; e = pi_ge; f = pi_ge + pi_ef) and each post-rotation
(none; pi_ge; optionally pi_ef):

    prep - wait (swept) - rotation - readout

On a transmon |f> decays mostly to |e> (Gamma_fe, about 2 Gamma_eg for the harmonic matrix
element ratio) and only weakly straight to |g> (Gamma_fg), so a prepared f relaxes in the
cascade f -> e -> g. The populations P_g, P_e, P_f at every wait come from single shots:

- Every shot is assigned to the nearest of three readout blobs (g, e, f), fitted to the
  shortest-wait shots of the three preparations without rotation (mist.blob_fit), or to
  "other" beyond ``out_sigma`` widths of all of them.
- The assignment fractions after rotation R are q_R(t) = M_R P(t). Column k of M_R is
  measured: the fractions of preparation k at the shortest wait after rotation R. Readout
  errors, transitions the readout itself drives and the rotation's own errors are folded in,
  as long as they don't change during the run. The populations at the shortest wait are pure
  g, e, f by this construction, so decay during the preparation is not seen.
- P(t) is the generalized least-squares solution (sum fixed to 1) of all rotations stacked.
  The pi_ge rotation swaps g and e and leaves f, so f is told from e even where their
  readout blobs overlap: only g has to stand out.

Fits: T1 of e from P_e of the e preparation; T1 of f from P_f of the f preparation; with both
fixed, P_e of the f preparation (rise and fall) gives the branching fraction
b = Gamma_fe / (Gamma_fe + Gamma_fg). Error bars on P are the shot noise of the measured point
only (the calibration columns carry their own, which shifts every point the same way).

No active reset: a ge pi pulse cannot return f. Everything runs passively with ``final_delay``.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from qick.asm_v2 import QickSweep1D
from scipy.optimize import curve_fit
from tqdm import tqdm

from ...analysis import fitting as fitter
from ...exp_handling.datamanagement import AttrDict
from ..general.qick_experiment import QickExperiment
from ..general.qick_program import QickProgram
from .mist import STATE_COLORS, assign_states, blob_fit

PREP = ["g", "e", "f"]
ROTATIONS = ("none", "ge", "ef")


class T1fProgram(QickProgram):
    """
    prep - wait - rotation - readout, with the wait swept inside the shot loop.
    """

    def __init__(self, soccfg, final_delay, cfg):
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg)

    def _initialize(self, cfg):
        cfg = AttrDict(self.cfg)
        q = cfg.expt.qubit[0]
        # Shots outside, waits inside: each shot steps through every wait
        self.add_loop("shotloop", cfg.expt.shots)
        self.add_loop("wait_loop", cfg.expt.expts)
        super()._initialize(cfg, readout="standard")
        super().make_cfg_pulse(q, cfg.device.qubit.f_ge, "pi_ge")
        super().make_cfg_pulse(q, cfg.device.qubit.f_ef, "pi_ef")

    def _body(self, cfg):
        cfg = AttrDict(self.cfg)
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)

        if cfg.expt.prep_state in ("e", "f"):
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
            self.delay_auto(t=0.01, tag="prep_e")
        if cfg.expt.prep_state == "f":
            self.pulse(ch=self.qubit_ch, name="pi_ef", t=0)
            self.delay_auto(t=0.01, tag="prep_f")
        # A pure delay for every preparation, so the swept wait reads the same in all programs
        self.delay_auto(t=cfg.expt.wait_time + 0.01, tag="wait")

        if cfg.expt.rotation != "none":
            self.pulse(ch=self.qubit_ch, name=f"pi_{cfg.expt.rotation}", t=0)
            self.delay_auto(t=0.01, tag="rotation")

        super().measure(cfg)


def class_fractions(labels, n_cls=4):
    """Labels (..., shots, waits) -> assignment fractions (..., n_cls, waits)."""
    return np.stack([(labels == c).mean(axis=-2) for c in range(n_cls)], axis=-2)


def invert_populations(q, n_shots, ref=0):
    """
    Populations from the assignment fractions of all rotations.

    q: (rotation, prep, class, wait) fractions, classes g, e, f, other; preps g, e, f.
    Column k of M_r is q[r, k, :3, ref]. With P_g = 1 - P_e - P_f the model is linear in
    (P_e, P_f), solved per point by generalized least squares with the multinomial covariance
    of the g, e, f fractions of each rotation ("other" is the dependent remainder).

    Returns P (prep, state, wait), P_err (prep, state, wait), cond (condition number of the
    stacked design matrix; large means the rotations don't separate e from f).
    """
    n_rot, n_prep, _, n_t = q.shape
    M = np.transpose(q[:, :, :3, ref], (0, 2, 1))            # (rotation, class, state)
    A = np.concatenate([M[r][:, 1:] - M[r][:, [0]] for r in range(n_rot)])
    P = np.zeros((n_prep, 3, n_t))
    P_err = np.zeros_like(P)
    for p in range(n_prep):
        for t in range(n_t):
            y = np.concatenate([q[r, p, :3, t] - M[r][:, 0] for r in range(n_rot)])
            cov = np.zeros((3 * n_rot, 3 * n_rot))
            for r in range(n_rot):
                qq = q[r, p, :3, t]
                cov[3 * r:3 * r + 3, 3 * r:3 * r + 3] = (np.diag(qq) - np.outer(qq, qq)) / n_shots
            # floor of one count, so empty classes still carry weight
            W = np.linalg.inv(cov + np.eye(3 * n_rot) / n_shots ** 2)
            C = np.linalg.inv(A.T @ W @ A)
            pe, pf = C @ A.T @ W @ y
            P[p, :, t] = [1 - pe - pf, pe, pf]
            P_err[p, :, t] = np.sqrt([C[0, 0] + C[1, 1] + 2 * C[0, 1], C[0, 0], C[1, 1]])
    return P, P_err, float(np.linalg.cond(A))


def fit_decay(t, y, err):
    """y = y0 + A exp(-t/T); returns ([y0, A, T], errors)."""
    y0, a = y[-1], y[0] - y[-1]
    below = np.flatnonzero(np.abs(y - y0) < abs(a) / np.e)
    T0 = t[below[0]] - t[0] if len(below) and below[0] > 0 else (t[-1] - t[0]) / 4
    p, pcov = curve_fit(fitter.expfunc, t, y, p0=[y0, a, T0], sigma=np.maximum(err, 1e-4),
                        absolute_sigma=True, maxfev=20000)
    return p, np.sqrt(np.diag(pcov))


def cascade_basis(t, T_e, T_f):
    """Columns of P_e(t) for a prepared f: offset, exp(-t/T_e), exp(-t/T_f) - exp(-t/T_e)."""
    return np.column_stack([np.ones_like(t), np.exp(-t / T_e), np.exp(-t / T_f) - np.exp(-t / T_e)])


class T1fExperiment(QickExperiment):
    """
    T1 of |f> (with g and e references) from single shots; see the module docstring.

    Parameters:
        shots (int): shots per wait, per preparation and rotation, per round
        rounds (int): alternations of the preparation/rotation programs (all shots are kept)
        rotations (list): post-rotations from "none", "ge", "ef"; must include "none" and "ge"
        start (float): shortest wait in us; it also calibrates the readout
        span (float): wait span in us; default 2.5 T1 (T1 of f is expected near T1 / 2)
        expts (int): wait points
        final_delay (float): passive reset time in us; default readout.final_delay
        reps: keep 1, every shot is stored

    Time: 3 * len(rotations) * rounds * shots * expts * (final_delay + start + span / 2 + readout).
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
            prefix = f"t1_f_qubit{qi}"
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi)

        params_def = {
            "shots": 500,
            "reps": 1,
            "rounds": 2,
            "rotations": ["none", "ge"],
            "start": 0.0,
            "span": 2.5 * self.cfg.device.qubit.T1[qi],
            "expts": 41,
            "final_delay": self.cfg.device.readout.final_delay[qi],
            "active_reset": False,
            "qubit": [qi],
        }
        self.cfg.expt = {**params_def, **params}
        super().check_params(params_def)

        rots = list(self.cfg.expt.rotations)
        if not {"none", "ge"} <= set(rots) <= set(ROTATIONS) or len(set(rots)) != len(rots):
            raise ValueError(f"rotations must be distinct, from {ROTATIONS}, and include 'none' and 'ge'; got {rots}")
        if self.cfg.expt.active_reset:
            raise ValueError("active reset cannot return f; T1fExperiment uses the passive final_delay")
        if self.cfg.expt.reps != 1:
            raise ValueError("reps must be 1: every shot is stored, use shots and rounds for statistics")

        if print:
            super().print()
            go = False
        if go:
            self.go(analyze=True, display=display, progress=progress, save=True)

    def duration(self):
        """Estimated acquisition time in s."""
        e = self.cfg.expt
        ro_len = self.cfg.device.readout.readout_length[e.qubit[0]]
        shot_us = e.final_delay + e.start + e.span / 2 + ro_len + 1
        return len(PREP) * len(e.rotations) * e.rounds * e.shots * e.expts * shot_us / 1e6

    def make_program(self, prep, rotation):
        cfg = AttrDict(copy.deepcopy(dict(self.cfg)))
        cfg.expt.prep_state = prep
        cfg.expt.rotation = rotation
        cfg.expt.wait_time = QickSweep1D("wait_loop", cfg.expt.start, cfg.expt.start + cfg.expt.span)
        return T1fProgram(soccfg=self.soccfg, final_delay=cfg.expt.final_delay, cfg=cfg)

    def acquire(self, progress: bool = False) -> Dict[str, Any]:
        e = self.cfg.expt
        self.param = {"label": "wait", "param": "t", "param_type": "time"}
        self.check_dac_timing(num_segments=1)
        soc = self.im[self.cfg.aliases.soc]
        rots = list(e.rotations)
        I = np.zeros((len(rots), len(PREP), e.rounds * e.shots, e.expts))
        Q = np.zeros_like(I)
        # Rounds outermost, so readout drift is shared evenly by every preparation and rotation
        jobs = [(n, r, p) for n in range(e.rounds) for r in range(len(rots)) for p in range(len(PREP))]
        for n, r, p in tqdm(jobs, disable=not progress):
            prog = self.make_program(PREP[p], rots[r])
            iq = prog.acquire(soc, threshold=None, progress=False)
            shots = np.asarray(iq[0][0])            # first readout: (shots, waits, 2)
            I[r, p, n * e.shots:(n + 1) * e.shots] = shots[..., 0]
            Q[r, p, n * e.shots:(n + 1) * e.shots] = shots[..., 1]

        self.data = {"xpts": np.asarray(self.get_params(prog), dtype=float), "I": I, "Q": Q}
        return self.data

    def analyze(self, data=None, out_sigma=4.0, verbose=True, **kwargs):
        """
        Classify every shot, invert to populations and fit the decays.

        out_sigma: distance from every blob, in blob widths, beyond which a shot is "other"
        """
        if data is None:
            data = self.data
        rots = list(self.cfg.expt.rotations)
        t = np.asarray(data["xpts"], dtype=float)
        I = np.asarray(data["I"], dtype=float)
        Q = np.asarray(data["Q"], dtype=float)
        n_shots = I.shape[2]
        r0 = rots.index("none")

        init = np.array([[np.median(I[r0, k, :, 0]), np.median(Q[r0, k, :, 0])] for k in range(len(PREP))])
        pts = np.column_stack([I[r0, :, :, 0].ravel(), Q[r0, :, :, 0].ravel()])
        centers, sigma, _ = blob_fit(pts, init)
        labels = assign_states(I, Q, centers, sigma, out_sigma)
        q = class_fractions(labels)                    # (rotation, prep, class, wait)
        P, P_err, cond = invert_populations(q, n_shots)
        dist = np.sqrt(((centers[:, None] - centers[None]) ** 2).sum(-1)) / sigma
        rg = rots.index("ge")
        data.update({"centers": centers, "sigma": sigma, "separation": dist, "out_sigma": out_sigma,
                     "fractions": q, "cal": q[:, :, :, 0], "pops": P, "pops_err": P_err, "cond": cond,
                     # the ge rotation returns e to g but leaves f: ~ the readout contrast if pi_ef works
                     "ef_contrast": q[rg, 1, 0, 0] - q[rg, 2, 0, 0],
                     "other_max": q[:, :, 3].max(),
                     "g_excited": float(np.mean(1 - P[0, 0, 1:]))})

        fits = {}
        for name, k, s in (("t1_e", 1, 1), ("t1_f", 2, 2)):
            try:
                p, perr = fit_decay(t, P[k, s], P_err[k, s])
                fits[name] = (p, perr)
            except (RuntimeError, ValueError) as err:
                if verbose:
                    print(f"{name} fit failed: {err}")
        for name, (p, perr) in fits.items():
            data[f"{name}_fit"] = p
            data[f"{name}_fit_err"] = perr
            data[name], data[f"{name}_err"] = p[2], perr[2]

        if "t1_e" in fits and "t1_f" in fits:
            T_e, T_f, A_f = data["t1_e"], data["t1_f"], data["t1_f_fit"][1]
            X = cascade_basis(t, T_e, T_f)
            w = 1 / np.maximum(P_err[2, 1], 1e-4)
            coef, *_ = np.linalg.lstsq(X * w[:, None], P[2, 1] * w, rcond=None)
            cov = np.linalg.inv((X * w[:, None]).T @ (X * w[:, None]))
            G_e, G_f = 1 / T_e, 1 / T_f
            b = coef[2] * (G_e - G_f) / (A_f * G_f)
            b_err = abs(b) * np.hypot(np.sqrt(cov[2, 2]) / abs(coef[2]),
                                      data["t1_f_fit_err"][1] / abs(A_f))
            data.update({"cascade_fit": coef, "branch_fe": b, "branch_fe_err": b_err,
                         "gamma_fe": b * G_f, "gamma_fg": (1 - b) * G_f, "gamma_eg": G_e})

        if verbose:
            self.summary(data)
        return data

    def summary(self, data=None):
        if data is None:
            data = self.data
        sep = data["separation"]
        print(f"blob width {data['sigma']:.3g} ADC units; separations (widths): g-e {sep[0, 1]:.1f}, "
              f"g-f {sep[0, 2]:.1f}, e-f {sep[1, 2]:.1f}; condition number {data['cond']:.1f}; "
              f"ge-rotation contrast e vs f {data['ef_contrast']:.3f}; largest 'other' fraction "
              f"{data['other_max']:.3f}; g preparation off g {data['g_excited']:+.3f}")
        if "t1_e" in data:
            print(f"T1 of e {data['t1_e']:.1f} +- {data['t1_e_err']:.1f} us")
        if "t1_f" in data:
            print(f"T1 of f {data['t1_f']:.1f} +- {data['t1_f_err']:.1f} us")
        if "branch_fe" in data:
            print(f"T1(e) / T1(f) {data['t1_e'] / data['t1_f']:.2f}; f -> e fraction {data['branch_fe']:.3f} "
                  f"+- {data['branch_fe_err']:.3f}; Gamma_fe / Gamma_eg {data['gamma_fe'] / data['gamma_eg']:.2f}; "
                  f"1/Gamma_fg {1 / data['gamma_fg'] if data['gamma_fg'] > 0 else np.inf:.0f} us")

    def display(self, data=None, logy=False, **kwargs):
        if data is None:
            data = self.data
        t = np.asarray(data["xpts"])
        tt = np.linspace(t[0], t[-1], 400)
        P, P_err = data["pops"], data["pops_err"]

        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, k in zip(axs, (1, 2)):
            for s, name in enumerate(PREP):
                ax.errorbar(t, P[k, s], yerr=P_err[k, s], fmt="o", ms=3, color=STATE_COLORS[name], label=name)
            notes = []
            if k == 1 and "t1_e" in data:
                ax.plot(tt, fitter.expfunc(tt, *data["t1_e_fit"]), color=STATE_COLORS["e"], lw=1)
                notes.append(f"T1 of e: {data['t1_e']:.0f} ± {data['t1_e_err']:.0f} µs")
            if k == 2 and "t1_f" in data:
                ax.plot(tt, fitter.expfunc(tt, *data["t1_f_fit"]), color=STATE_COLORS["f"], lw=1)
                notes.append(f"T1 of f: {data['t1_f']:.0f} ± {data['t1_f_err']:.0f} µs")
            if k == 2 and "cascade_fit" in data:
                ax.plot(tt, cascade_basis(tt, data["t1_e"], data["t1_f"]) @ data["cascade_fit"],
                        color=STATE_COLORS["e"], lw=1)
                notes.append(f"Fraction of f decays to e: {data['branch_fe']:.2f} ± {data['branch_fe_err']:.2f}")
            if notes:
                ax.text(0.97, 0.97, "\n".join(notes), transform=ax.transAxes, ha="right", va="top", fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel("Wait time (µs)")
            ax.set_ylabel(f"Population (prepared {PREP[k]})")
            ax.tick_params(labelleft=True)
        axs[-1].legend(title="State", fontsize=8, title_fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        self.save_fig(fig, "_populations")

        # Shortest-wait I/Q of each preparation without rotation, with the blobs used
        rots = list(self.cfg.expt.rotations)
        I = np.asarray(data["I"])[rots.index("none"), :, :, 0]
        Q = np.asarray(data["Q"])[rots.index("none"), :, :, 0]
        lims = []
        for v in (I, Q):
            lo, hi = np.percentile(v, [0.2, 99.8])
            lims.append([lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)])
        fig2, axs2 = plt.subplots(1, len(PREP), figsize=(3.4 * len(PREP), 3.2), sharex=True, sharey=True)
        th = np.linspace(0, 2 * np.pi, 100)
        for k, p in enumerate(PREP):
            ax = axs2[k]
            ax.hist2d(I[k], Q[k], bins=60, range=lims, cmap="viridis", norm=LogNorm(), cmin=1)
            for c, name in enumerate(PREP):
                cx, cy = data["centers"][c]
                r = data["out_sigma"] * data["sigma"]
                ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), "--", color=STATE_COLORS[name], lw=0.8)
                ax.plot(cx, cy, "+", color=STATE_COLORS[name], ms=8)
            ax.text(0.03, 0.97, f"Prepared {p}", transform=ax.transAxes, ha="left", va="top", fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
            ax.set_xlabel("I (ADC units)")
            ax.tick_params(labelleft=True, labelbottom=True)
        axs2[0].set_ylabel("Q (ADC units)")
        fig2.tight_layout()
        self.save_fig(fig2, "_iq")
        return data
