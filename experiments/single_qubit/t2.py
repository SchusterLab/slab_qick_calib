"""
T2 Measurement Module

This module implements T2 (dephasing time) measurements for superconducting qubits.
T2 is a measure of how long a qubit maintains phase coherence in the x-y plane of the Bloch sphere.

The module supports three main measurement protocols:
1. Ramsey: Uses two π/2 pulses separated by a variable delay time
2. Echo: Uses two π/2 pulses with one or more π pulses in between to refocus dephasing
3. CPMG: Uses a sequence of π pulses to dynamically decouple the qubit from the environment

Additional features include:
- AC Stark shift measurements during Ramsey experiments
- EF transition measurements (first excited to second excited state)
- Automatic frequency error detection and correction
"""

import numpy as np
import time
from qick import *
from qick.asm_v2 import QickSweep1D, Waveform
from tqdm import tqdm

from ...analysis import fitting as fitter
from ...helpers import rfboard
from ..general.qick_experiment import QickExperiment, QickExperiment2DSimple
from ..general.qick_flux_experiment import QickFluxSweep
from ..general.qick_program import QickProgram

from ...exp_handling.datamanagement import AttrDict

# Wait-sweep points per period of ramsey_freq a Ramsey needs. analyze() resolves the sign of the
# detuning assuming |detuning| < ramsey_freq, so the fringe |ramsey_freq - detuning| can reach
# 2*ramsey_freq, which stays below Nyquist only with at least 4 points per period. Below it a
# Ramsey's fit status is failed; echo/CPMG (fringe at ramsey_freq, aliased only below 2) just warn.
MIN_PTS_PER_FRINGE = 4

# tProc core cycles T2ProgramASM budgets per iteration of its pi-pulse loop (single-waveform pulse;
# one more per extra waveform, e.g. flat_top). The loop takes ~13 core cycles (60 ns on bf1_soc,
# pinned by where active-reset CPMG on S130 Quad2 Q3 started failing on 2026-10-26); one is margin.
CPMG_LOOP_CORE_CYCLES = 14
# Fraction of fifo_lead the core may fall behind over the whole pulse train
CPMG_MAX_LAG_FRAC = 0.8


def _pi2_pulse(cfg):
    """
    The pi/2 pulses: the pi pulse's shape at half its gain. A flat-top pi carries its flat length
    and Gaussian ramps along (without them make_pulse would build the default flat-top).
    """
    pulse = {
        "sigma": cfg.expt.sigma,
        "sigma_inc": cfg.expt.sigma_inc,
        "freq": cfg.expt.freq,
        "gain": cfg.expt.gain / 2,
        "type": cfg.expt.type,
    }
    if cfg.expt.type == "flat_top":
        pulse.update(length=cfg.expt.length, ramp_sigma=cfg.expt.ramp_sigma,
                     ramp_sigma_inc=cfg.expt.ramp_sigma_inc)
    return pulse


def _prep_phase(prog, cfg):
    """
    Phase (deg) of the first pi/2. With prep_cycle the program gets an innermost two-point loop
    "prep_loop" and the phase steps prep_phase -> prep_phase + 180 in it, so each wait point is
    measured twice, shot after shot, with the prepared state flipped (call after
    QickProgram._initialize so the loop stays innermost).
    """
    if not cfg.expt.prep_cycle:
        return cfg.expt.prep_phase
    prog.add_loop("prep_loop", 2)
    return QickSweep1D("prep_loop", cfg.expt.prep_phase, cfg.expt.prep_phase + 180)


class T2Program(QickProgram):
    """
    Quantum program for T2 measurements (Ramsey, Echo, and CPMG protocols).

    This class defines the pulse sequences for T2 measurements:
    - Ramsey: π/2 - wait - π/2 sequence to measure phase coherence
    - Echo: π/2 - wait - π - wait - π/2 sequence to refocus dephasing
    - CPMG: π/2 - (wait - π)^n - wait - π/2 sequence for dynamical decoupling

    Additional options include AC Stark shift during wait time and EF transition measurements.
    """

    def __init__(self, soccfg, final_delay, cfg, final_wait=0):
        """
        Initialize the T2 program.

        Args:
            soccfg: SOC configuration
            final_delay: Delay after measurement before next experiment
            cfg: Configuration dictionary containing experiment parameters
        """
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg, final_wait=0)

    def _initialize(self, cfg):
        """
        Initialize the program by setting up the pulse sequence.

        Creates the necessary pulses for T2 measurements:
        - Two π/2 pulses (prep and read)
        - Optional π pulse(s) for Echo and CPMG
        - Optional AC Stark pulse for Ramsey with AC Stark shift

        Args:
            cfg: Configuration dictionary
        """
        cfg = AttrDict(self.cfg)

        # Create loop for sweeping wait time
        self.add_loop("wait_loop", cfg.expt.expts)

        # Initialize standard readout
        super()._initialize(cfg, readout="standard")

        # Create π/2 pulses for Ramsey/Echo sequence (the pi pulse's shape at half gain)
        # First π/2 pulse has phase=0, second has phase based on wait time and Ramsey frequency
        pulse = _pi2_pulse(cfg)
        pulse["phase"] = _prep_phase(self, cfg)  # 0 by default; 180 flips the prepared state (phase cycling)

        # Create first π/2 pulse (preparation)
        super().make_pulse(pulse, "pi2_prep")

        # Create second π/2 pulse (readout) with phase that depends on wait time
        # Phase advances at rate of ramsey_freq (MHz) * wait_time (μs) * 360 (deg/cycle)
        pulse["phase"] = cfg.expt.wait_time * 360 * cfg.expt.ramsey_freq
        super().make_pulse(pulse, "pi2_read")

        

        # For AC Stark shift in Ramsey experiments
        if hasattr(cfg.expt, "acStark") and cfg.expt.acStark:
            # Create pulse to apply during wait time
            pulse = {
                "sigma": cfg.expt.wait_time,  # Duration matches wait time
                "sigma_inc": 0,
                "freq": cfg.expt.stark_freq,
                "gain": cfg.expt.stark_gain,
                "phase": 0,
                "type": "flat_top",  # Constant amplitude pulse
            }
            super().make_pulse(pulse, "stark_pulse")
        elif cfg.expt.flux:
            self.declare_gen(cfg.expt.flux_chan, nqz=1, mixer_freq=0)
            if cfg.expt.num_pi > 0:
                # Echo: separate flux pulses for half-segments and full segments
                flux_half = {
                    "chan": cfg.expt.flux_chan,
                    "freq": 0,
                    "phase": 0,
                    "gain": cfg.expt.flux_gain,
                    "length": cfg.expt.wait_time / cfg.expt.num_pi / 2,
                    "type": "const",
                }
                super().make_pulse(flux_half, "flux_half")
                flux_full = {
                    "chan": cfg.expt.flux_chan,
                    "freq": 0,
                    "phase": 0,
                    "gain": cfg.expt.flux_gain,
                    "length": cfg.expt.wait_time / cfg.expt.num_pi,
                    "type": "const",
                }
                super().make_pulse(flux_full, "flux_full")
            else:
                # Ramsey: single flux pulse for full wait time
                flux_pulse = {
                    "chan": cfg.expt.flux_chan,
                    "freq": 0,
                    "phase": 0,
                    "gain": cfg.expt.flux_gain,
                    "length": cfg.expt.wait_time,
                    "type": "const",
                }
                super().make_pulse(flux_pulse, "flux_pulse")

        # Create π pulse for Echo or EF check
        if cfg.expt.experiment_type == "cpmg":
            cfg.device.qubit.pulses.pi_ge.phase = 90 * np.ones(
                len(cfg.device.qubit.f_ge)
            )
            super().make_cfg_pulse(cfg.expt.qubit[0], cfg.device.qubit.f_ge, "pi_ge")
        elif (
            cfg.expt.checkEF
            or cfg.expt.experiment_type == "echo"
            or cfg.expt.active_reset
        ):
            super().make_cfg_pulse(cfg.expt.qubit[0], cfg.device.qubit.f_ge, "pi_ge")

        if cfg.expt.checkEF and cfg.expt.experiment_type == "echo":
            # Create π pulse for EF transition check
            super().make_cfg_pulse(cfg.expt.qubit[0], cfg.device.qubit.f_ef, "pi_ef")

        # for i in range(1000):
        #     self.nop()

    def _body(self, cfg):
        """
        Define the main body of the pulse sequence.

        Implements the actual T2 measurement sequence:
        - Ramsey: π/2 - wait - π/2
        - Echo: π/2 - wait/2 - π - wait/2 - π/2
        - With options for AC Stark and EF measurements

        Args:
            cfg: Configuration dictionary
        """
        cfg = AttrDict(self.cfg)
        # Configure readout
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)

        # For EF transition check in Ramsey: Apply π pulse to excite |g⟩ to |e⟩ first
        if hasattr(cfg.expt, "checkEF") and cfg.expt.checkEF:
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
            self.delay_auto(t=0.01, tag="wait ef")  # Small buffer delay

        # First π/2 pulse (preparation)
        self.pulse(ch=self.qubit_ch, name="pi2_prep", t=0.0)

        # Handle different experiment types
        if (
            hasattr(cfg.expt, "acStark") and cfg.expt.acStark
        ):  # Ramsey with AC Stark shift
            # Note: AC Stark shift is not compatible with Echo protocol
            self.delay_auto(t=0.01, tag="wait st")  # Small buffer delay
            self.pulse(
                ch=self.qubit_ch, name="stark_pulse", t=0
            )  # Apply AC Stark pulse
            self.delay_auto(t=0.025, tag="waiting")  # Additional wait time
        elif cfg.expt.flux:
            # Flux pulse applied only during wait segments (not during pi pulses)
            if cfg.expt.num_pi > 0:
                # Echo with flux: flux on during each wait segment
                self.pulse(ch=cfg.expt.flux_chan, name="flux_half", t=0)
                self.delay_auto(t=0.01, tag="wait")

                for i in range(cfg.expt.num_pi):
                    self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
                    self.delay_auto(t=0.01, tag=f"wait_pi{i}")
                    if i < cfg.expt.num_pi - 1:
                        self.pulse(ch=cfg.expt.flux_chan, name="flux_full", t=0)
                        self.delay_auto(t=0.01, tag=f"wait{i}")

                self.pulse(ch=cfg.expt.flux_chan, name="flux_half", t=0)
                self.delay_auto(t=0.01, tag=f"wait{cfg.expt.num_pi}")
            else:
                # Ramsey with flux
                self.pulse(ch=cfg.expt.flux_chan, name="flux_pulse", t=0)
                self.delay_auto(t=0.05, tag="wait")
        else:
            # Standard Ramsey or Echo sequence
            # For Echo/CPMG the wait is split into 2*num_pi half-segments:
            # tau - pi - 2tau - pi - ... - pi - tau
            if cfg.expt.num_pi > 0:
                tau = cfg.expt.wait_time / cfg.expt.num_pi / 2

                # Leading half-segment. delay_auto stores (end of last pulse + t)
                # as its time parameter, so a tagged delay_auto would put a pulse
                # length into xpts. Advance past the pulse first, then delay by
                # tau alone, so the "wait" tag reads back exactly tau.
                self.delay_auto(t=0, tag="pulse_time")
                self.delay(t=tau, tag="wait")

                # Apply π pulses for Echo/CPMG, separated by full segments
                for i in range(cfg.expt.num_pi):
                    self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)  # π pulse
                    if i < cfg.expt.num_pi - 1:
                        self.delay_auto(t=2 * tau, tag=f"wait{i}")

                # Trailing half-segment
                self.delay_auto(t=tau + 0.01, tag=f"wait{i+1}")
            else:
                self.delay_auto(t=cfg.expt.wait_time, tag="wait")

        # Second π/2 pulse (readout)
        self.pulse(ch=self.qubit_ch, name="pi2_read", t=0)
        self.delay_auto(t=0.01, tag="wait rd")  # Small buffer delay

        # For EF transition check in Ramsey: Apply π pulse to return to |g⟩ for readout
        if hasattr(cfg.expt, "checkEF") and cfg.expt.checkEF:
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
            self.delay_auto(t=0.01, tag="wait ef 2")  # Small buffer delay

        # Measure the qubit state
        super().measure(cfg)


class T2ProgramASM(QickProgram):
    """
    CPMG program using hardware ASM loops for large num_pi (e.g. 1000).

    Instead of unrolling pi pulses with a Python for-loop (which generates one
    tProc instruction per pulse and overflows instruction memory), this uses
    open_loop/close_loop to repeat the pi-pulse + delay block in hardware.

    Wave-FIFO throttling
    --------------------
    The tProc core issues a pulse every ~23 ns while the generator plays one
    per inter-pulse period, so in a bare hardware loop the core runs ahead and
    fills the 512-entry wave FIFO of the qubit port after ~520-950 pulses
    (depending on the period). Pulses pushed after that, including the final
    pi/2, are lost and the readout sees the qubit on the equator: no fringe at
    any wait, from the first point of the sweep. Setting TPROC_CFG[11]
    (helpers/tproc.py) did not prevent this on bf1_soc.

    To bound the queue, every qubit pulse is scheduled ``fifo_lead`` us after
    the reference time and the core executes ``wait(0)`` after each pi pulse,
    i.e. it stalls until real time reaches the reference. The core therefore
    never runs more than ``fifo_lead`` ahead of the generator and the FIFO
    holds at most fifo_lead/period (+1) entries, independent of num_pi. The
    reference is advanced by the rounded pulse length explicitly (not with
    delay_auto, which would also add the lead), so the inter-pulse gap stays
    exactly 2*tau and the "wait" tag still reads back one full segment.

    Only supports the standard CPMG path (no flux, acStark, or EF).
    """

    def __init__(self, soccfg, final_delay, cfg, final_wait=0):
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg, final_wait=0)

    def _initialize(self, cfg):
        cfg = AttrDict(self.cfg)

        self.add_loop("wait_loop", cfg.expt.expts)
        super()._initialize(cfg, readout="standard")

        # pi/2 prep pulse (phase prep_phase, 0 by default; with prep_cycle also prep_phase + 180)
        pulse = _pi2_pulse(cfg)
        pulse["phase"] = _prep_phase(self, cfg)
        super().make_pulse(pulse, "pi2_prep")

        # pi/2 read pulse (phase advances with Ramsey freq)
        pulse["phase"] = cfg.expt.wait_time * 360 * cfg.expt.ramsey_freq
        super().make_pulse(pulse, "pi2_read")

        # CPMG pi pulse (phase=90 relative to pi/2 pulses)
        cfg.device.qubit.pulses.pi_ge.phase = 90 * np.ones(
            len(cfg.device.qubit.f_ge)
        )
        super().make_cfg_pulse(cfg.expt.qubit[0], cfg.device.qubit.f_ge, "pi_ge")

    def _pulse_length_cycles_up(self, name):
        """
        Length of a defined pulse in us, rounded UP to a whole tProc cycle.

        Used to advance the reference time past a pulse explicitly. Rounding up
        guarantees the reference never advances less than the generator is busy,
        so consecutive pulses can't pile up in the generator and drift late
        relative to the (reference-timed) readout over a long train.

        Summed from the pulse's waveforms rather than with get_length(): a const
        or flat-top pulse keeps its length as a raw parameter that get_length()
        can only convert once the sweep steps exist, after _body(). A fixed raw
        length is its start value; int() raises if the length is swept.
        """
        pulse = self.pulses[name]
        n_clk = 0
        for w in pulse.waveforms:
            wave = w if isinstance(w, Waveform) else self._get_wave(w)
            n_clk += int(wave.length)
        length = n_clk / pulse.ch_mgr.f_clk  # us, generator-rounded
        cyc = self.soccfg.cycles2us(1)  # tProc timing clock period
        return self.soccfg.cycles2us(int(np.ceil(length / cyc - 1e-9)))

    def _body(self, cfg):
        cfg = AttrDict(self.cfg)
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)

        tau = cfg.expt.wait_time / cfg.expt.num_pi / 2
        lead = cfg.expt.fifo_lead  # us the pulses are scheduled ahead of the reference
        t_pi2 = self._pulse_length_cycles_up("pi2_prep")
        t_pi = self._pulse_length_cycles_up("pi_ge")

        # The core needs ~13 core cycles per iteration of the loop below. With a
        # shorter inter-pulse period it falls behind by the deficit every pulse;
        # nothing is late until the lag exceeds `lead`, but past that the readout
        # goes out late. With active reset the late readout is still integrating
        # when the first reset readout fires, that trigger is dropped, and every
        # later value of the acquisition lands in the wrong slot: no fringe at any
        # wait (S130 Quad2 Q3, 2026-10-26). Passive runs just get mistimed first
        # points. Refuse rather than return either. The first-point gap is the
        # compiled one: qick rounds the swept 2*tau start to whole cycles.
        cyc = self.soccfg.cycles2us(1)
        gap = self.soccfg.cycles2us(int(np.round(cfg.expt.start / cfg.expt.num_pi / cyc)))
        min_period = t_pi + gap
        n_waves = len(self.pulses["pi_ge"].waveforms)
        t_loop = (CPMG_LOOP_CORE_CYCLES + n_waves - 1) / self.soccfg["tprocs"][0]["f_core"]
        allowed = CPMG_MAX_LAG_FRAC * lead
        lag = (cfg.expt.num_pi - 1) * max(0.0, t_loop - min_period)
        if lag > allowed:
            gap_cyc = np.ceil((t_loop - t_pi - allowed / (cfg.expt.num_pi - 1)) / cyc - 1e-9)
            raise ValueError(
                f"CPMG first-point period {1e3*min_period:.1f} ns (pi {1e3*t_pi:.1f} ns + gap) is "
                f"shorter than the ~{1e3*t_loop:.0f} ns the tProc needs per pulse; over "
                f"{cfg.expt.num_pi} pulses the core would fall {lag:.2f} us behind (limit "
                f"{allowed:.2f} us = {CPMG_MAX_LAG_FRAC:g} x fifo_lead). Use start >= "
                f"{cfg.expt.num_pi * gap_cyc * cyc:.3f} us, a longer pulse, or a larger fifo_lead."
            )

        # pi/2 preparation, played `lead` after the reference. Advance the
        # reference by the pulse length, then the first half-segment.
        self.pulse(ch=self.qubit_ch, name="pi2_prep", t=lead)
        self.delay(t=t_pi2)
        self.delay(t=tau, tag="wait_first_half")

        if cfg.expt.num_pi > 1:
            # N-1 pi pulses in a hardware loop: pulse at ref+lead, stall until
            # real time reaches ref, then move ref past the pulse and the gap.
            self.open_loop(cfg.expt.num_pi - 1, "cpmg_loop")
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=lead)
            self.wait(t=0)
            self.delay(t=t_pi)
            self.delay(t=2 * tau, tag="wait")
            self.close_loop()

        # Last pi pulse + final half-wait
        self.pulse(ch=self.qubit_ch, name="pi_ge", t=lead)
        self.wait(t=0)
        self.delay(t=t_pi)
        self.delay(t=tau + 0.01, tag="wait_last_half")

        # pi/2 readout, then return to the normal frame (reference = end of the
        # pi/2 + 0.01) so measure() places the readout and trigger as usual.
        self.pulse(ch=self.qubit_ch, name="pi2_read", t=lead)
        self.delay_auto(t=0.01, tag="wait_rd")

        super().measure(cfg)


class T2Experiment(QickExperiment):
    """
    T2 Experiment - Supports Ramsey, Echo, and CPMG protocols

    Experimental Config for Ramsey:
    expt = dict(
        experiment_type: "ramsey", "echo", or "cpmg"
        start: total wait time b/w the two pi/2 pulses start sweep [us]
        span: total increment of wait time across experiments [us]
        expts: number experiments stepping from start
        ramsey_freq: frequency by which to advance phase [MHz]
        reps: number averages per experiment
        rounds: number rounds to repeat experiment sweep
        acStark: True/False (Ramsey only)
        checkEF: True/False (Ramsey only)
    )

    Additional config for Echo:
    expt = dict(
        num_pi: number of pi pulses
    )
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
        """
        Initialize the T2 experiment.

        This experiment measures T2 using Ramsey, Echo, or CPMG protocols.
        Default `params` values:
        - 'reps': Number of repetitions, doubled from default (default: `2 * self.reps`)
        - 'rounds': Number of software averages, from `self.rounds`
        - 'expts': Number of wait time points (default: 100)
        - 'span': Total span of wait times in µs, set to ~3xT2 (default: `3 * self.cfg.device.qubit[par][qi]`)
        - 'start': Start time for wait sweep in µs (default: 0.01)
        - 'ramsey_freq': Ramsey frequency for phase advancement, 'smart' sets it to 1.5/T2 (default: 'smart')
        - 'active_reset': If True, uses active reset (default: from `cfg.device.readout.active_reset[qi]`)
        - 'experiment_type': 'ramsey', 'echo', or 'cpmg' (default: 'ramsey')
        - 'acStark': If True, applies an AC Stark pulse during the wait time (Ramsey only) (default: False)
        - 'checkEF': If True, measures the |e>-|f> transition (default: False)
        - 'num_pi': Number of π pulses for Echo/CPMG (default: 1 for 'echo', 0 for 'ramsey')
        - 'fifo_lead': For CPMG with num_pi > 10 (hardware loop), how far ahead of real time the
          tProc may queue pulses, in µs; bounds the wave-FIFO occupancy (default: 1.0)
        - 'prep_phase': Phase of the first π/2 in degrees; pair runs at 0 and 180 and take
          (y_180 - y_0)/2 to drop signal that does not come from the prepared coherence (default: 0)
        - 'prep_cycle': If True, phase-cycle inside one acquisition: every wait point is taken with
          the first π/2 at prep_phase and, the very next shot, at prep_phase + 180. avgi/avgq then
          hold the half-difference (A - B)/2 (prepared coherence only), avgi_a/avgq_a and
          avgi_b/avgq_b the two runs, avgi_common/avgq_common (A + B)/2 (default: False)

        Args:
            cfg_dict (dict): Configuration dictionary.
            qi (int): Qubit index to measure.
            go (bool): Whether to immediately run the experiment.
            params (dict): Additional parameters to override defaults.
            prefix (str): Filename prefix for saved data.
            fname (str): Full filename for saved data.
            progress (bool): Whether to show a progress bar.
            style (str): Measurement style ('fine' for more averages, 'fast' for fewer points).
            disp_kwargs (dict): Display options.
            min_r2 (float): Minimum R² value for acceptable fit.
            max_err (float): Maximum error for acceptable fit.
            display (bool): Whether to display results.
            print (bool): If True, prints the experiment config and exits.
        """
        # Determine experiment type and parameter name based on protocol.
        # Echo and CPMG are both dynamically decoupled, so their span and
        # ramsey_freq defaults scale off T2e, not the much shorter T2r.
        exp_type = params.get("experiment_type", "ramsey")
        if exp_type in ("echo", "cpmg"):
            par = "T2e"  # Echo/CPMG use T2e parameter
            name = exp_type
        else:
            par = "T2r"  # Ramsey uses T2r parameter
            name = "ramsey"

        # Set appropriate filename prefix
        if prefix is None:
            ef = "ef_" if "checkEF" in params and params["checkEF"] else ""
            prefix = f"{name}_{ef}qubit{qi}"

        # Initialize parent class
        super().__init__(
            cfg_dict=cfg_dict, prefix=prefix, fname=fname, progress=progress, qi=qi, check_params=check_params
        )

        # Define default parameters
        params_def = {
            "reps": 2 * self.reps,  # Number of repetitions (inner loop)
            "rounds": self.rounds,  # Number of averages (outer loop)
            "expts": 100,  # Number of wait time points
            "span": 3
            * self.cfg.device.qubit[par][
                qi
            ],  # Total span of wait times (μs), set to ~3*T2
            "start": 0.01,  # Start time for wait sweep (μs)
            "ramsey_freq": "smart",  # Ramsey frequency for phase advancement
            "active_reset": self.cfg.device.readout.active_reset[
                qi
            ],  # Use active qubit reset
            "qubit": [qi],  # Qubit index as a list
            "experiment_type": "ramsey",  # Default to Ramsey protocol
            "acStark": False,  # No AC Stark shift by default
            "checkEF": False,  # No EF transition check by default
            "qubit_chan": self.cfg.hw.soc.adcs.readout.ch[qi],  # Readout channel
            "flux": False,  # Whether to apply flux pulse during wait time
            "fifo_lead": 1.0,  # CPMG hardware loop: how far (us) pulses are queued ahead of real time
            "prep_phase": 0,  # Phase (deg) of the first pi/2. A run at 180 minus one at 0 keeps only the prepared
            # coherence: signal the pulses regenerate from relaxed population does not change sign
            "prep_cycle": False,  # Alternate prep_phase / prep_phase + 180 shot by shot in one acquisition
        }
        if params.get("flux", False):
            flux_params = {
                "flux_chan": rfboard.fast_flux_ch(self.cfg, qi),
                "flux_gain": 0.1,
            }
            params_def = {**params_def, **flux_params}

        # Adjust parameters based on measurement style
        if style == "fine":
            params_def["rounds"] = (
                params_def["rounds"] * 2
            )  # Double averages for fine measurements
        elif style == "fast":
            params_def["expts"] = 50  # Fewer points for fast measurements

        # Merge user parameters with defaults
        params = {**params_def, **params}

        # Set Ramsey frequency intelligently if "smart" is specified
        if params["ramsey_freq"] == "smart":
            # Set Ramsey frequency to 1.5/T2 for optimal oscillation visibility
            params["ramsey_freq"] = 1.5 / self.cfg.device.qubit[par][qi]

        # Set number of π pulses based on experiment type
        if params["experiment_type"] == "cpmg":
            params_def["num_pi"] = 1  # CPMG requires at least 1 π pulse
        elif params["experiment_type"] == "echo":
            params_def["num_pi"] = 1  # Standard echo has 1 π pulse
        else:
            params_def["num_pi"] = 0  # Ramsey has 0 π pulses

        # Set pulse parameters based on transition type (g-e or e-f)
        if "checkEF" in params and params["checkEF"]:
            # For e-f transition measurements
            cfg_qub = self.cfg.device.qubit.pulses.pi_ef
            params_def["freq"] = self.cfg.device.qubit.f_ef[qi]
        else:
            # For g-e transition measurements (standard)
            cfg_qub = self.cfg.device.qubit.pulses.pi_ge
            params_def["freq"] = self.cfg.device.qubit.f_ge[qi]

        # Copy pulse parameters from configuration
        for key in cfg_qub:
            params_def[key] = cfg_qub[key][qi]

        # Final parameter merge and assignment
        self.cfg.expt = {**params_def, **params}

        # Check for unexpected parameters
        super().check_params(params_def)

        super().qubit_run(
            qi=qi,
            go=go,
            display=display,
            progress=progress,
            min_r2=min_r2,
            max_err=max_err,
            print=print,
            disp_kwargs=disp_kwargs,
        )

    def acquire(self, progress=False):
        """
        Acquire T2 measurement data.

        This method:
        1. Sets up the wait time sweep parameters
        2. Runs the T2Program to collect data for each wait time
        3. Adjusts x-axis values to account for echo protocol

        Args:
            progress: Whether to show progress bar

        Returns:
            Measurement data dictionary
        """
        # Define parameter metadata for plotting
        self.param = {"label": "wait", "param": "t", "param_type": "time"}

        # Ensure sweep step size is above DAC minimum resolution. The finest
        # swept delay is the half-segment tau = wait_time/(2*num_pi), so the
        # span has to clear one DAC tick per step at that granularity, not at
        # num_pi+1 segments -- otherwise qick raises "requested sweep step is
        # smaller than the available resolution" for large num_pi.
        self.check_dac_timing(num_segments=self._wait_segments())
        # After check_dac_timing, which can stretch the span and so coarsen the sampling
        pts_per_fringe = self.check_fringe_sampling()

        # Create a 1D sweep for the wait time from start to start+span
        self.cfg.expt.wait_time = QickSweep1D(
            "wait_loop", self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span
        )

        # Use ASM hardware loop for CPMG with many pi pulses
        if self.cfg.expt.experiment_type == "cpmg" and self.cfg.expt.num_pi > 10:
            prog_cls = T2ProgramASM
        else:
            prog_cls = T2Program

        super().acquire(prog_cls, progress=progress)

        # Rescale the x-axis to the total wait time. The tagged "wait" delay holds
        # one segment of the sequence, so the multiplier depends on which segment
        # each program tags: T2ProgramASM tags a full inter-pulse segment
        # (wait_time/num_pi), T2Program tags a leading half-segment
        # (wait_time/2/num_pi).
        if self.cfg.expt.num_pi == 0:
            coef = 1
        elif prog_cls is T2ProgramASM:
            coef = self.cfg.expt.num_pi
        else:
            coef = 2 * self.cfg.expt.num_pi
        self.data["xpts"] = coef * self.data["xpts"]
        self.data["fringe_pts_per_period"] = pts_per_fringe

        if self.cfg.expt.prep_cycle:
            # Innermost prep_loop: [..., 0] is run A (first pi/2 at prep_phase), [..., 1] run B
            # (prep_phase + 180), one shot apart. Keep both; the fitted quadratures become the
            # half-difference, which holds only the prepared coherence and decays to 0.
            for k in ("avgi", "avgq"):
                a, b = self.data[k][..., 0], self.data[k][..., 1]
                self.data[k + "_a"], self.data[k + "_b"] = a, b
                self.data[k + "_common"] = (a + b) / 2
                self.data[k] = (a - b) / 2
            z = self.data["avgi"] + 1j * self.data["avgq"]
            self.data["amps"], self.data["phases"] = np.abs(z), np.angle(z)

        return self.data

    def _wait_segments(self):
        """Pieces the swept wait is split into: 2*num_pi half-segments for echo/CPMG, else 1."""
        return 2 * self.cfg.expt.num_pi if self.cfg.expt.num_pi > 0 else 1

    def _fringe_pts(self):
        """
        Wait points per period of ramsey_freq: inf for ramsey_freq = 0, a single point, or a flux
        Ramsey. Needs only cfg.expt, so it also works on data loaded with from_h5file (no
        soccfg); files saved before the flux option have no 'flux' key and count as no flux.
        """
        e = self.cfg.expt
        rf = abs(e.ramsey_freq)
        if rf == 0 or e.expts < 2 or (e.experiment_type == "ramsey" and "flux" in e and e.flux):
            return np.inf
        return (e.expts - 1) / (rf * e.span)

    def check_fringe_sampling(self):
        """
        Check that the wait sweep samples the virtual-detuning fringe densely enough.

        The second pi/2 pulse advances in phase by 360 * ramsey_freq per us of total wait, so
        the fringe is sampled every span/(expts-1) us. In a Ramsey it sits at
        |ramsey_freq - detuning| and can reach 2*ramsey_freq (see MIN_PTS_PER_FRINGE); past
        Nyquist it folds back while the fit stays good, and analyze() reports a wrong new_freq
        (2026-10-25, S130 Quad2 Q3: a 1.5 MHz fringe sampled every 2.9 us read as 0.09 MHz and
        moved f_ge by 1.4 MHz), so analyze() fails a Ramsey's status below MIN_PTS_PER_FRINGE.
        An echo or CPMG refocuses the detuning: its fringe is at ramsey_freq, aliases only below
        2 points per period, and T2 survives that. A flux Ramsey is not checked: there the
        fringe is set by the flux shift.

        Returns:
            Points per period of ramsey_freq, from _fringe_pts().
        """
        pts = self._fringe_pts()
        if pts >= MIN_PTS_PER_FRINGE:
            return pts
        rf = abs(self.cfg.expt.ramsey_freq)
        expts, span = self.cfg.expt.expts, self.cfg.expt.span
        ramsey = self.cfg.expt.experiment_type == "ramsey"
        step = span / (expts - 1)  # us of total wait per point

        def down(x):  # 4 significant figures, rounded down so the suggestion clears the limit
            return f"{x * (1 - 5e-4):.4g}"

        nyquist = 1 / (2 * step)
        rf_max = down(1 / (MIN_PTS_PER_FRINGE * step))
        step_min = self._min_time_step() * self._wait_segments()  # check_dac_timing's floor
        if MIN_PTS_PER_FRINGE * rf * step_min > 1:
            # A shorter span is stretched back to (expts-1)*step_min and more expts stretch it
            # in proportion, so the step can't get finer
            fix = (f"The wait step can't go below {step_min:.4g} us with num_pi = "
                   f"{self.cfg.expt.num_pi}: use ramsey_freq <= {rf_max} MHz (or fewer pi pulses).")
        else:
            fix = (f"Use span <= {down((expts - 1) / (MIN_PTS_PER_FRINGE * rf))} us, "
                   f"expts >= {int(np.ceil(MIN_PTS_PER_FRINGE * rf * span)) + 1}, "
                   f"or ramsey_freq <= {rf_max} MHz.")
        where = f"the wait sweep ({step:.4g} us per point)"
        if ramsey and pts < 2:
            print(f"Warning: the {rf:.4g} MHz Ramsey fringe is above the {nyquist:.4g} MHz Nyquist "
                  f"frequency of {where}: the fit sees an alias and the frequency correction is "
                  f"wrong, so the fit status is failed. {fix}")
        elif ramsey:
            print(f"Warning: only {pts:.1f} points per period of the {rf:.4g} MHz Ramsey fringe in "
                  f"{where}: a detuning of more than {nyquist - rf:.4g} MHz aliases with a good-looking "
                  f"fit, so the fit status is failed. {fix}")
        elif pts < 2:
            print(f"Warning: the {rf:.4g} MHz fringe of this {self.cfg.expt.experiment_type} is above "
                  f"the {nyquist:.4g} MHz Nyquist frequency of {where}: the fitted fringe frequency is "
                  f"an alias (T2 is unaffected). {fix}")
        else:
            print(f"Warning: only {pts:.1f} points per period of the {rf:.4g} MHz fringe of this "
                  f"{self.cfg.expt.experiment_type} in {where}: the decaying-sine fit is fragile. {fix}")
        return pts

    def analyze(
        self,
        data=None,
        fit=True,
        fit_twofreq=False,
        refit=False,
        verbose=False,
        **kwargs,
    ):
        """
        Analyze T2 measurement data by fitting to a decaying sinusoid.

        This method:
        1. Fits the data to a decaying sinusoid (with or without slope)
        2. Calculates frequency errors from the fit
        3. Determines the corrected qubit frequency

        Args:
            data: Data dictionary to analyze (uses self.data if None)
            fit: Whether to perform fitting
            fit_twofreq: Fit two frequencies instead of one, for traces whose FFT
                shows a doublet (coupled TLS, charge-parity splitting, a second
                nearby transition). True selects the sum-of-two-decaying-sines
                model; "product" selects the older amplitude-modulation model.
            refit: Whether to refit without slope
            verbose: Whether to print detailed information
            **kwargs: Additional arguments passed to the analyzer

        Returns:
            Data dictionary with added fit results
        """
        if data is None:
            data = self.data

        # Define indices for fit parameters
        inds = [0, 1, 2, 3, 4]  # yscale, freq, phase_deg, decay, y0

        if fit:
            # Select appropriate fitting function based on parameters
            if fit_twofreq == "product":
                # Amplitude-modulated single tone
                self.fitterfunc = fitter.fittwofreq_decaysin
                self.fitfunc = fitter.twofreq_decaysin
            elif fit_twofreq:
                # Two independent tones under a shared decay envelope
                self.fitterfunc = fitter.fittwofreq_sum_decaysin
                self.fitfunc = fitter.twofreq_sum_decaysin
            elif refit:
                # Simple decaying sine without slope
                self.fitfunc = fitter.decaysin
                self.fitterfunc = fitter.fitdecaysin
            else:
                # Decaying sine with slope (default)
                self.fitfunc = fitter.decayslopesin
                self.fitterfunc = fitter.fitdecayslopesin
                # Parameters: yscale, freq, phase_deg, decay, y0, slope

            # Perform the fit
            super().analyze(
                data=data,
                inds=inds,
                **kwargs,
            )

            # If the fit fails, try again without slope. This fallback always uses
            # the strict default thresholds, independent of the user's max_err.
            # It is skipped for two-frequency fits, which the single-tone model
            # would silently undo.
            self.get_status(max_err=1, min_r2=0.1)
            if not self.status and not refit and not fit_twofreq:
                self.fitfunc = fitter.decaysin
                self.fitterfunc = fitter.fitdecaysin
                super().analyze(
                    data=data,
                    inds=inds,
                    **kwargs,
                )

            # Calculate average fit error
            inds = np.arange(5)
            data["fit_err"] = np.mean(np.abs(data["fit_err_par"][inds]))

            # Calculate frequency adjustments for each data type (amps, avgi, avgq)
            ydata_lab = ["amps", "avgi", "avgq"]
            for i, ydata in enumerate(ydata_lab):
                if isinstance(data["fit_" + ydata], (list, np.ndarray)):
                    # Calculate possible frequency errors
                    # The fitted frequency can be either ramsey_freq + fit_freq or ramsey_freq - fit_freq
                    data["f_adjust_ramsey_" + ydata] = sorted(
                        (
                            self.cfg.expt.ramsey_freq - data["fit_" + ydata][1],
                            self.cfg.expt.ramsey_freq + data["fit_" + ydata][1],
                        ),
                        key=abs,  # Sort by absolute value to get the smallest error first
                    )

                    # For two-frequency models, do the same for the second tone.
                    # The two models put freq1 in different slots: index 6 for the
                    # sum model, index 7 for the product model.
                    if fit_twofreq and self.cfg.expt.experiment_type == "ramsey":
                        i_f2 = 7 if fit_twofreq == "product" else 6
                        f2 = data["fit_" + ydata][i_f2]
                        data["f_adjust_ramsey_" + ydata + "2"] = sorted(
                            (
                                self.cfg.expt.ramsey_freq - f2,
                                self.cfg.expt.ramsey_freq + f2,
                            ),
                            key=abs,
                        )
                        data["f_split_" + ydata] = abs(f2 - data["fit_" + ydata][1])

                        # Which tone comes out dominant varies between quadratures,
                        # so the centre of the doublet is the order-independent
                        # detuning -- and the one to correct to when the splitting
                        # is symmetric (TLS avoided crossing, charge parity).
                        f_c = (f2 + data["fit_" + ydata][1]) / 2
                        data["f_adjust_ramsey_" + ydata + "_center"] = sorted(
                            (
                                self.cfg.expt.ramsey_freq - f_c,
                                self.cfg.expt.ramsey_freq + f_c,
                            ),
                            key=abs,
                        )

            # Get the best frequency adjustment
            if not self.cfg.device.qubit.tuned_up[self.cfg.expt.qubit[0]]:
                # For untuned qubits, use a more sophisticated method to find the best fit
                fit_pars, fit_err, t2r_adjust, i_best = fitter.get_best_fit(
                    self.data, get_best_data_params=["f_adjust_ramsey"]
                )
            else:
                # For tuned qubits, use the I quadrature adjustment
                t2r_adjust = data["f_adjust_ramsey_avgi"]

            # Store the frequency adjustment
            data["t2r_adjust"] = t2r_adjust

            # Get the reference frequency based on transition type
            if self.cfg.expt.checkEF:
                f_pi_test = self.cfg.device.qubit.f_ef[self.cfg.expt.qubit[0]]
            else:
                f_pi_test = self.cfg.device.qubit.f_ge[self.cfg.expt.qubit[0]]

            # Carry the splitting of the best quadrature up to the top level
            if fit_twofreq:
                best = data["i_best"]
                if isinstance(best, bytes):
                    best = best.decode()
                data["f_split"] = data["f_split_" + best]
                data["t2r_adjust2"] = data["f_adjust_ramsey_" + best + "2"]
                data["t2r_adjust_center"] = data[
                    "f_adjust_ramsey_" + best + "_center"
                ]
                data["new_freq_center"] = f_pi_test + data["t2r_adjust_center"][0]

            # Print possible frequency errors if verbose
            if self.cfg.expt.experiment_type == "ramsey" and verbose:
                print(
                    f"Possible errors are {t2r_adjust[0]:.3f} and {t2r_adjust[1]:.3f} MHz "
                    f"for Ramsey frequency {self.cfg.expt.ramsey_freq:.3f} MHz"
                )
                if fit_twofreq:
                    print(
                        f"Second tone splits off by {data['f_split']:.3f} MHz; its "
                        f"errors are {data['t2r_adjust2'][0]:.3f} and "
                        f"{data['t2r_adjust2'][1]:.3f} MHz"
                    )
                    print(
                        f"Doublet centre gives {data['t2r_adjust_center'][0]:.3f} MHz "
                        f"-> {data['new_freq_center']:.4f} MHz"
                    )

            # Store the frequency error and corrected frequency
            data["f_err"] = t2r_adjust[0]  # Use the smallest error
            data["new_freq"] = (
                f_pi_test + t2r_adjust[0]
            )  # Calculate corrected frequency

            # Final status against the thresholds the caller asked for, using the
            # fit_err recomputed above
            self.get_status()
            # A Ramsey fringe sampled too coarsely can alias and still fit well, with a wrong
            # new_freq (see MIN_PTS_PER_FRINGE). Data saved before acquire() recorded the
            # sampling gets it recomputed from the saved config.
            ramsey = self.cfg.expt.experiment_type == "ramsey"
            pts = data.get("fringe_pts_per_period")
            if pts is None:
                pts = self._fringe_pts()
                if ramsey and pts < MIN_PTS_PER_FRINGE:
                    print(f"Warning: only {pts:.2f} wait points per period of the "
                          f"{abs(self.cfg.expt.ramsey_freq):.4g} MHz Ramsey fringe: it may have "
                          f"aliased, so the fit status is failed.")
            if ramsey and float(np.ravel(pts)[0]) < MIN_PTS_PER_FRINGE:
                self.status = False

        return data

    def display(
        self,
        data=None,
        fit=True,
        fit_twofreq=False,
        debug=False,
        plot_all=False,
        ax=None,
        savefig=True,
        refit=False,
        show_hist=False,
        rescale=False,
        **kwargs,
    ):
        """
        Display T2 measurement results.

        Creates a plot showing the qubit state vs wait time and the exponentially decaying sinusoidal fit.

        Args:
            data: Data dictionary to display (uses self.data if None)
            fit: Whether to show the fit curve
            fit_twofreq: Whether to use two-frequency model for display
            debug: Whether to show debug information
            plot_all: Whether to make plots for I/Q/Amps or just I
            ax: Matplotlib axis to plot on (creates one if None)
            savefig: Whether to save the figure to disk
            refit: Whether to use refit data for display
            show_hist: Whether to show histogram of the data
            **kwargs: Additional arguments passed to the display function
        """
        if data is None:
            data = self.data

        # Get qubit index for plot title
        q = self.cfg.expt.qubit[0]

        # Set experiment name based on type
        name = {"echo": "Echo ", "cpmg": "CPMG "}.get(
            self.cfg.expt.experiment_type, ""
        )
        if self.cfg.expt.num_pi > 1:
            name += f"{self.cfg.expt.num_pi} π pulses "

        # Set x-axis label
        xlabel = r"Wait Time ($\mu$s)"

        # Add EF prefix if checking EF transition
        ef = "EF " if self.cfg.expt.checkEF else ""

        # Create plot title
        title = f"{ef}Ramsey {name}Q{q} (detuning {self.cfg.expt.ramsey_freq:.4g} MHz)"

        # Set up caption parameters to display T2 and frequency values
        if self.cfg.expt.experiment_type == "echo":
            caption_params = [
                {"index": 3, "format": r"$T_2$: {val:.4g} $\pm$ {err:.2g} $\mu$s"},
                {"index": 1, "format": r"Frequency: {val:.3g} $\pm$ {err:.1g} MHz"},
            ]
        else:  # ramsey
            caption_params = [
                {
                    "index": 3,
                    "format": r"$T_2$: {val:.4g} $\pm$ {err:.2g} $\mu$s",
                },
                {"index": 1, "format": r"Frequency: {val:.3g} $\pm$ {err:.1g} MHz"},
            ]

        # Two-frequency fits carry a second tone; the product model puts its
        # frequency at index 7, the sum model at index 6
        if fit_twofreq:
            i_f2 = 7 if fit_twofreq == "product" else 6
            caption_params.append(
                {"index": i_f2, "format": r"Frequency 2: {val:.3g} $\pm$ {err:.1g} MHz"}
            )

        # Call parent class display method
        super().display(
            data=data,
            ax=ax,
            plot_all=plot_all,
            title=title,
            xlabel=xlabel,
            fit=fit,
            debug=debug,
            show_hist=show_hist,
            fitfunc=self.fitfunc,
            caption_params=caption_params,
            savefig=savefig,
            rescale=rescale,
            **kwargs,
        )


class T2FastFlux(QickFluxSweep):
    """
    T2FastFlux: Sweep T2 across flux gain values.

    Runs a T2Experiment at each flux gain point, collecting T2 vs flux gain (and
    optionally vs frequency). Saves a single HDF5 file with save_interim after
    each gain point. Performs adaptive span adjustment between scans.

    Automatically reads flux model parameters from config (saved by QubitSpecFastFlux).
    Supports both transmon SQUID model (transmon_*) and quadratic (quad_a/b/c) parameters,
    preferring the transmon model when available. The gain sweep starts at sweet_spot_ac
    by default.

    Sweep parameters (passed via params dict):
        gain_start: Starting flux gain value (default: sweet_spot_ac)
        gain_stop: Ending flux gain value (default: sweet_spot_ac + 0.4)
        direction: 'pos' or 'neg' — sweep direction from sweet spot (default: 'pos').
            Sets gain_stop relative to sweet spot if gain_stop not explicitly given.
        freq_span: Frequency span in MHz. When provided with a flux model, converts
            to a gain range. Overrides gain_stop.
        expts_gain: Number of gain points in the sweep
        flux_converter: Optional FluxConverter instance. If not provided, loads from config.
        lin_freq: If True and flux model available, space points linearly in
            frequency instead of linearly in gain.
        experiment_type: 'ramsey' or 'echo' (default: 'ramsey')
    """

    def __init__(
        self,
        cfg_dict,
        qi=0,
        go=True,
        params={},
        prefix=None,
        progress=False,
        display=True,
    ):
        if prefix is None:
            prefix = f"t2_fastflux_qubit{qi}"

        super().__init__(cfg_dict=cfg_dict, prefix=prefix, qi=qi)

        sweet_spot, gain_stop = self._init_flux_sweep(qi, params)
        direction = params.get("direction", "pos")
        freq_span = params.get("freq_span", None)

        # start_t2: assumed T2 for the first gain point, sets initial span
        start_t2 = params.pop("start_t2", None)

        params_def = {
            "gain_start": sweet_spot,
            "gain_stop": gain_stop,
            "start": 0.05,
            "expts": 25,
            "expts_gain": 50,
            "freq_span": freq_span,
            "direction": direction,
            "lin_freq": True,
            "t2_max": float("inf"),
        }

        if start_t2 is not None:
            params_def["span"] = 4.1 * start_t2
        params = {**params_def, **params}

        self.expt = T2Experiment(cfg_dict, qi, go=False, params=params, check_params=False)
        params = {**self.expt.cfg.expt, **params, "flux": True}
        self.cfg.expt = {**params_def, **params}

        self._qi = qi
        self._cfg_dict = cfg_dict

        self._build_gain_freq_pts()

        if go:
            self.acquire(progress=progress, display=display)
            self.display()

    def acquire(self, progress=False, display=True):
        data = {"time": []}
        t2_list = []
        offset_list = []
        amp_list = []
        q_offset_list = []
        q_amp_list = []

        for i, g in enumerate(tqdm(self.gain_pts, disable=not progress)):
            # Update inner experiment config for this gain point
            self.expt.cfg.expt["flux_gain"] = float(g)

            # Run inner T2 scan and analyze
            data_new = self.expt.acquire(progress=False)
            self.expt.analyze(data=data_new)
            if display:
                self.expt.display(data=data_new)

            # Accumulate raw 2D data
            for key in ("avgi", "avgq", "amps", "phases", "xpts"):
                if key in data_new:
                    if i == 0:
                        data[key] = []
                    data[key].append(data_new[key])
            data["time"].append(time.time())

            # T2 fit: [yscale, freq, phase_deg, decay, y0] — T2 is at index 3
            best_fit = data_new.get("best_fit", [np.nan, np.nan, np.nan, np.nan, np.nan])
            t2_val = best_fit[3]
            t2_list.append(t2_val)
            offset_list.append(best_fit[4])
            amp_list.append(best_fit[0])
            fit_q = data_new.get("fit_avgq", [np.nan, np.nan, np.nan, np.nan, np.nan])
            q_offset_list.append(fit_q[4] if len(fit_q) > 4 else np.nan)
            q_amp_list.append(fit_q[0] if len(fit_q) > 0 else np.nan)

            # Adjust span for next scan based on extracted T2
            if np.isfinite(t2_val) and t2_val > 0:
                self.expt.cfg.expt["span"] = 4.1 * min(
                    t2_val, self.cfg.expt.t2_max
                )

            # Store analysis summaries in data for interim save
            data["gain_pts"] = self.gain_pts
            if self.freq_pts is not None:
                data["freq_pts"] = self.freq_pts
            data["t2_list"] = np.array(t2_list)
            data["offset_list"] = np.array(offset_list)
            data["amp_list"] = np.array(amp_list)
            data["q_offset_list"] = np.array(q_offset_list)
            data["q_amp_list"] = np.array(q_amp_list)

            if self.save_interim:
                self.save_data(data=data)

        # Convert lists to arrays
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data

    def display(self, data=None, **kwargs):
        import matplotlib.pyplot as plt

        if data is None:
            data = self.data

        gain_pts = data["gain_pts"]
        t2_list = data["t2_list"]

        fig, ax = plt.subplots()
        ax.plot(gain_pts, t2_list, ".-")
        ax.set_xlabel("Flux Gain")
        ax.set_ylabel(r"$T_2$ ($\mu$s)")
        self.save_fig(fig, suffix="_t2_vs_gain")

        if "freq_pts" in data:
            freq_pts = data["freq_pts"]

            fig, ax = plt.subplots()
            ax.plot(freq_pts, t2_list, ".-")
            ax.set_xlabel("Frequency (MHz)")
            ax.set_ylabel(r"$T_2$ ($\mu$s)")
            self.save_fig(fig, suffix="_t2_vs_freq")

            fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
            panels = [
                (axes[0, 0], data["amp_list"], "Amplitude"),
                (axes[0, 1], data["offset_list"], "Offset"),
                (axes[1, 0], data["q_amp_list"], "Q Amplitude"),
                (axes[1, 1], data["q_offset_list"], "Q Offset"),
            ]
            for ax, vals, label in panels:
                vals = np.array(vals, dtype=float)
                mask = np.isfinite(vals)
                if mask.sum() > 2:
                    q1, q3 = np.percentile(vals[mask], [25, 75])
                    iqr = q3 - q1
                    inlier = mask & (vals >= q1 - 1.5 * iqr) & (vals <= q3 + 1.5 * iqr)
                    ax.plot(freq_pts[inlier], vals[inlier], ".-")
                    ax.plot(freq_pts[~inlier & mask], vals[~inlier & mask], "rx", ms=6)
                else:
                    ax.plot(freq_pts, vals, ".-")
                ax.set_ylabel(label)
            axes[1, 0].set_xlabel("Frequency (MHz)")
            axes[1, 1].set_xlabel("Frequency (MHz)")
            self.save_fig(fig, suffix="_fit_params")
