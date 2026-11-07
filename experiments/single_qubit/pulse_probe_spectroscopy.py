"""
Pulse Probe Spectroscopy Experiment

This module implements pulse probe spectroscopy experiments for qubit characterization.
Pulse probe spectroscopy measures the qubit frequency by applying a probe pulse with
variable frequency and measuring the resulting qubit state. This allows determination
of the qubit transition frequencies (f_ge and f_ef).

The module includes:
- QubitSpecProgram: Defines the pulse sequence for the spectroscopy experiment
- QubitSpec: Main experiment class for frequency spectroscopy
- QubitSpecPower: 2D version that sweeps both frequency and power
- QubitSpecTime: 2D version that stacks repeated sweeps against lab time

This experiment is particularly useful for finding qubit frequencies and characterizing
the qubit spectrum as a function of probe power.
"""

import copy
import time

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm_notebook as tqdm
from qick import *
from qick.asm_v2 import QickSweep1D

from ...exp_handling.datamanagement import AttrDict
from ..general.qick_experiment import (
    QickExperiment,
    QickExperiment2DSimple,
    LivePlotter,
)
from ..general.qick_program import QickProgram

from ...analysis import fitting as fitter
from ...helpers import rfboard
FIT_FUNC = fitter.lorfunc
FITTER_FUNC = fitter.fitlor
XLABEL = "Qubit Frequency (MHz)"
YLABEL = "Qubit Gain (DAC units)"
DCYLABEL = "DC Bias (V)"

class QubitSpecProgram(QickProgram):
    """
    Defines the pulse sequence for a pulse probe spectroscopy experiment.

    The sequence consists of:
    1. Optional π pulse on |g>-|e> transition (if checking EF transition)
    2. Variable frequency probe pulse
    3. Optional second π pulse on |g>-|e> transition (if checking EF transition)
    4. Measurement
    """

    def __init__(self, soccfg, final_delay, cfg):
        """
        Initialize the spectroscopy program.

        Args:
            soccfg: SOC configuration
            final_delay: Delay time after measurement
            cfg: Configuration dictionary
        """
        super().__init__(soccfg, final_delay=final_delay, cfg=cfg)

    def _initialize(self, cfg):
        """
        Initialize the program with the necessary pulses and loops.

        Args:
            cfg: Configuration dictionary containing experiment parameters
        """
        cfg = AttrDict(self.cfg) 

        # Get readout parameters from config
        q = cfg.expt.qubit[0]
        self.frequency = cfg.device.readout.frequency[q]
        self.gain = cfg.device.readout.gain[q]
        self.readout_length = cfg.expt.readout_length
        self.phase = cfg.device.readout.phase[q]

        # Initialize with standard readout
        super()._initialize(cfg, readout="standard")

        # Define the probe pulse with variable frequency
        if cfg.expt.flux:
            self.declare_gen(cfg.expt.flux_chan, nqz=1, mixer_freq=0)
            total_flux_time = (cfg.expt.length
                               + cfg.expt.flux_lead_time
                               + cfg.expt.flux_trail_time)

            if total_flux_time > 100:
                self.flux_periodic = True
                self.add_pulse(
                    ch=cfg.expt.flux_chan,
                    name="flux_pulse",
                    style="const",
                    freq=0, phase=0,
                    gain=cfg.expt.flux_gain,
                    length=min(cfg.expt.flux_lead_time, 100),
                    mode="periodic",
                )
                self.add_pulse(
                    ch=cfg.expt.flux_chan,
                    name="flux_stop",
                    style="const",
                    freq=0, phase=0,
                    gain=0,
                    length=0.01,
                )
            else:
                self.flux_periodic = False
                pulse = {
                    "chan": cfg.expt.flux_chan,
                    "freq": 0,
                    "phase": 0,
                    "gain": cfg.expt.flux_gain,
                    "length": total_flux_time,
                    "type": 'const',
                }
                super().make_pulse(pulse, "flux_pulse")

            if cfg.expt.flux_negative_reset:
                neg_length = min(cfg.expt.flux_lead_time, 100) if total_flux_time > 100 else total_flux_time
                pulse_neg = {
                    "chan": cfg.expt.flux_chan,
                    "freq": 0,
                    "phase": 0,
                    "gain": -cfg.expt.flux_gain,
                    "length": neg_length,
                    "type": 'const',
                }
                super().make_pulse(pulse_neg, "flux_pulse_neg")

        if cfg.expt.flux2:
            self.declare_gen(cfg.expt.flux_chan, nqz=1, mixer_freq=0)
            pulse = {
            "chan": cfg.expt.flux_chan,
            "freq": 0,  # Pulse frequency
            "phase": 0,  # Pulse phase
            "gain": cfg.expt.flux2_gain,  # Pulse amplitude
            "length": cfg.expt.flux2_length,  # Pulse duration same as qubit pulse
            "type": 'const'            
            }
            super().make_pulse(pulse, "flux_pulse2")
        
        pulse = {
            "freq": cfg.expt.frequency,
            "gain": cfg.expt.gain,
            "type": cfg.expt.pulse_type,
            "sigma": cfg.expt.length,
            "sigma_inc":4,
            "phase": 0,
        }
        super().make_pulse(pulse, "qubit_pulse")

        # Add frequency sweep loop
        self.add_loop("freq_loop", cfg.expt.expts)

        # If checking EF transition, create a pi pulse for |g>-|e> transition
        if cfg.expt.checkEF:
            super().make_cfg_pulse(cfg.expt.qubit[0], cfg.device.qubit.f_ge, "pi_ge")

    def _body(self, cfg):
        """
        Define the main body of the experiment sequence.

        Args:
            cfg: Configuration dictionary containing experiment parameters
        """
        cfg = AttrDict(self.cfg)

        # Configure readout
        if self.adc_type == "dyn":
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)

        # If checking EF transition, apply first pi pulse to excite |g> to |e>
        if cfg.expt.checkEF:
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
            self.delay_auto(t=0.01, tag="wait 1")
        
        if cfg.expt.flux:
            self.pulse(ch=cfg.expt.flux_chan, name="flux_pulse", t=0)
            self.delay(t=cfg.expt.flux_lead_time, tag="wait flux")
            self.pulse(ch=self.qubit_ch, name="qubit_pulse", t=0)
            if self.flux_periodic:
                self.delay_auto(t=cfg.expt.flux_trail_time, tag="wait flux trail")
                self.pulse(ch=cfg.expt.flux_chan, name="flux_stop", t=0)
                self.delay_auto(t=cfg.expt.flux_readout_wait, tag="wait flux_2")
            else:
                self.delay_auto(t=cfg.expt.flux_readout_wait, tag="wait flux_2")
        else:
            # Apply the probe pulse with variable frequency
            self.pulse(ch=self.qubit_ch, name="qubit_pulse", t=0)
        

            # Add delay if separate readout is enabled
            if cfg.expt.sep_readout:
                self.delay_auto(t=0.01, tag="wait")

        # If checking EF transition, apply second pi pulse to return to |g> for readout
        if cfg.expt.checkEF:
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)
            self.delay_auto(t=0.01, tag="wait 2")

        # Perform measurement
        super().measure(cfg)

        if cfg.expt.flux and cfg.expt.flux_negative_reset:
            self.pulse(ch=cfg.expt.flux_chan, name="flux_pulse_neg", t=0)

        if cfg.expt.flux2:
            self.pulse(ch=cfg.expt.flux_chan, name="flux_pulse2", t=0)


class QubitSpec(QickExperiment):
    """
    Main experiment class for pulse probe spectroscopy.

    This class implements pulse probe spectroscopy by sweeping the frequency of a probe pulse
    and measuring the resulting qubit state. This allows determination of the qubit transition
    frequencies (f_ge or f_ef).

    Parameters:
    - 'start': Start frequency for the probe sweep (MHz)
    - 'span': Frequency span for the probe sweep (MHz)
    - 'expts': Number of frequency points
    - 'reps': Number of repetitions for each experiment
    - 'rounds': Number of software averages
    - 'length': Probe pulse length (μs)
    - 'gain': Probe pulse gain (DAC units)
    - 'pulse_type': Type of pulse ('const' or 'gauss')
    - 'checkEF': Whether to check the |e>-|f> transition
    - 'sep_readout': Whether to separate the probe pulse and readout
    - 'readout_length': Length of the readout pulse
    - 'final_delay': Delay time between repetitions
    - 'active_reset': Whether to use active reset

    The style parameter can be:
    - 'huge': Very wide frequency span with high power
    - 'coarse': Wide frequency span with medium power
    - 'medium': Medium frequency span with low power
    - 'fine': Narrow frequency span with very low power

    Default parameters are defined in the `__init__` method.
    The `style` parameter sets default values for 'gain', 'span', 'expts', and 'reps'.
    Other default parameters include:
    - 'rounds': self.rounds
    - 'final_delay': 10
    - 'length': 10
    - 'readout_length': from config
    - 'pulse_type': 'const'
    - 'checkEF': False
    - 'qubit': [qi]
    - 'qubit_chan': from config
    - 'sep_readout': True
    - 'active_reset': False
    The 'start' frequency is calculated from the qubit frequency in the config and the span.
    The 'length' can be set to 't1' to be calculated from the T1 time in the config.
    If 'checkEF' is True, 'gain' and 'reps' are increased.
    """

    def __init__(
        self,
        cfg_dict,
        qi=0,
        go=True,
        params={},
        prefix="",
        progress=True,
        display=True,
        style="medium",
        min_r2=None,
        max_err=None,
        print=False,
        check_params=True,
    ):
        """
        Initialize the pulse probe spectroscopy experiment.

        Args:
            cfg_dict: Configuration dictionary
            qi: Qubit index
            go: Whether to immediately run the experiment
            params: Additional parameters to override defaults
            prefix: Prefix for data files
            progress: Whether to show progress bar
            display: Whether to display results
            style: Style of experiment ('huge', 'coarse', 'medium', or 'fine')
            min_r2: Minimum R² value for fit quality
            max_err: Maximum error for fit quality
        """
        # Currently no control of readout time; may want to change for simultaneious readout
        user_params = params  # Save original user-provided params before merging defaults

        # Set prefix based on whether we're checking EF transition
        ef = "ef_" if "checkEF" in params and params["checkEF"] else ""
        prefix = f"qubit_spectroscopy_{ef}{style}_qubit{qi}"
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, check_params=check_params, qi=qi)

        # Define default parameters
        max_length = 100  # Based on qick error messages, but not investigated
        spec_gain = self.cfg.device.qubit.spec_gain[qi]
        low_gain = self.cfg.device.qubit.low_gain

        # Set style-specific parameters
        if style == "huge":
            # Very wide frequency span with high power
            params_def = {
                "gain": 80 * low_gain * spec_gain,
                "span": 1500,
                "expts": 1000,
                "reps": self.reps,
            }
        elif style == "coarse":
            # Wide frequency span with medium power
            params_def = {
                "gain": 20 * low_gain * spec_gain,
                "span": 500,
                "expts": 500,
                "reps": self.reps,
            }
        elif style == "medium":
            # Medium frequency span with low power
            params_def = {
                "gain": 5 * low_gain * spec_gain,
                "span": 50,
                "expts": 200,
                "reps": self.reps,
            }
        elif style == "fine":
            # Narrow frequency span with very low power
            params_def = {
                "gain": low_gain * spec_gain,
                "span": 5,
                "expts": 100,
                "reps": 2 * self.reps,
            }

        # Adjust parameters for EF transition
        if "checkEF" in params and params["checkEF"]:
            params_def["gain"] = (
                3 * params_def["gain"]
            )  # Higher power for EF transition
            params_def["reps"] = (
                5 * params_def["reps"]
            )  # More repetitions for better SNR

        # Additional default parameters
        params_def2 = {
            "rounds": self.rounds,
            "final_delay": 10,
            "length": 10,
            "readout_length": self.cfg.device.readout.readout_length[qi],
            "pulse_type": "const",
            "checkEF": False,
            "qubit": [qi],
            "qubit_chan": self.cfg.hw.soc.adcs.readout.ch[qi],
            "sep_readout": True,
            "active_reset": False,
            "flux": False, # Whether to apply flux while pulse
            "flux2": False, # Whether to apply second flux pulse after readout

        }
        params_def = {**params_def2, **params_def}


        if params.get("flux", False):
            flux_params = {"flux_chan": rfboard.fast_flux_ch(self.cfg, qi), # DAC channel for flux pulse
            "flux_gain": self.cfg.device.qubit.sweet_spot_ac[qi], # Gain for flux pulse
            "flux_lead_time": 0.045, # Time to apply flux pulse before qubit pulse (μs)
            "flux_trail_time": 0.025, # Time to keep flux pulse on after qubit pulse (μs)
            "flux_readout_wait": 0.1, # Time to wait after flux pulse before readout (μs)
            "flux_negative_reset": True, # Play equal-and-opposite flux pulse after readout
            }
            params_def = {**params_def, **flux_params}

        if params.get("flux2", False):
            flux2_params = {
            "flux2_gain": params_def['flux_gain'], # Gain for second flux pulse
            "flux2_length": 10, # Length of second flux pulse (μs)
            }
            params_def = {**params_def, **flux2_params}

        # Merge default and user-provided parameters
        params = {**params_def, **params}

        # Set start frequency based on transition type
        if params["checkEF"]:
            params_def["start"] = self.cfg.device.qubit.f_ef[qi] - params["span"] / 2
        else:
            center_freq = self.cfg.device.qubit.f_ge[qi]
            if params.get("flux", False):
                sweet_spot = self.cfg.device.qubit.sweet_spot_ac[qi]
                flux_gain = params.get("flux_gain", sweet_spot)
                direction = "neg" if flux_gain < sweet_spot else "pos"
                converter = fitter.flux_converter_from_config(
                    self.cfg.hw.soc.dacs.flux, self.cfg.device.qubit, qi, direction
                )
                if converter is not None:
                    freq_from_converter = float(converter.gain_to_freq(flux_gain))
                    if not np.isnan(freq_from_converter):
                        center_freq = freq_from_converter
            params_def["start"] = center_freq - params["span"] / 2
        params = {**params_def, **params}

        # Adjust pulse length based on transition type
        if params["length"] == "t1":
            if not params["checkEF"]:
                params["length"] = (
                    3 * self.cfg.device.qubit.T1[qi]
                )  # Longer pulse for GE
            else:
                params["length"] = (
                    self.cfg.device.qubit.T1[qi] / 4
                )  # Shorter pulse for EF

        # Limit pulse length to maximum allowed
        if params["length"] > max_length:
            params["length"] = max_length

        # Set readout length equal to pulse length if not separate
        if not params["sep_readout"]:
            params["readout_length"] = params["length"]

        # Set experiment configuration
        self.cfg.expt = params

        # Check for unexpected parameters
        super().check_params(params_def)

        if print:
            super().print()
            go = False
        # Run the experiment if requested
        if go:
            super().run(
                min_r2=min_r2, max_err=max_err, display=display, progress=progress
            )

    def acquire(self, progress=False):
        """
        Acquire data for the pulse probe spectroscopy experiment.

        Args:
            progress: Whether to show progress bar

        Returns:
            Acquired data
        """
        # Get qubit index and set final delay
        q = self.cfg.expt.qubit[0]
        final_delay = self.cfg.expt.final_delay
        if self.cfg.expt.flux and self.cfg.expt.flux_negative_reset:
            flux_pulse_length = (self.cfg.expt.length
                                 + self.cfg.expt.flux_lead_time
                                 + self.cfg.expt.flux_trail_time)
            final_delay = max(0, final_delay - flux_pulse_length)
        self.cfg.device.readout.final_delay[q] = final_delay

        # Set parameter to sweep
        self.param = {"label": "qubit_pulse", "param": "freq", "param_type": "pulse"}

        # Configure frequency sweep
        self.cfg.expt.frequency = QickSweep1D(
            "freq_loop", self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span
        )

        # Acquire data using the QubitSpecProgram
        super().acquire(QubitSpecProgram, progress=progress)

        return self.data

    def analyze(self, data=None, fit=True, **kwargs):
        """
        Analyze the acquired data to extract qubit parameters.

        Args:
            data: Data to analyze (if None, use self.data)
            fit: Whether to fit the data to a Lorentzian model
            **kwargs: Additional arguments for the fit

        Returns:
            Analyzed data with fit parameters
        """
        if data is None:
            data = self.data

        if fit:
            # Fit the data to a Lorentzian model
            self.fitterfunc = FITTER_FUNC
            self.fitfunc = FIT_FUNC
            super().analyze(use_i=False, **kwargs)

            # Store the fitted qubit frequency
            data["new_freq"] = data["best_fit"][2]

        return self.data

    def display(self, fit=True, ax=None, plot_all=True, **kwargs):
        """
        Display the results of the pulse probe spectroscopy experiment.

        Args:
            fit: Whether to show the fit curve
            ax: Matplotlib axis to plot on
            plot_all: Whether to plot all data types
            **kwargs: Additional arguments for the display
        """
        # Set up fit function and labels
        fitfunc = self.fitfunc 
        xlabel = "Qubit Frequency (MHz)"

        # Set up plot title
        title = f"Spectroscopy Q{self.cfg.expt.qubit[0]} (Gain {self.cfg.expt.gain:.4g})"
        if self.cfg.expt.flux:
            title += f" (Flux Gain {self.cfg.expt.flux_gain:.4g})"
        if self.cfg.expt.checkEF:
            title = "EF " + title

        # Define which fit parameters to display in caption
        # Index 2 is frequency, index 3 is kappa
        caption_params = [
            {"index": 2, "format": "$f$: {val:.6} MHz"},
            {"index": 3, "format": r"$\kappa$: {val:.3} MHz"},
        ]

        # Display the results
        super().display(
            ax=ax,
            plot_all=plot_all,
            title=title,
            xlabel=xlabel,
            fit=fit,
            show_hist=False,
            fitfunc=fitfunc,
            caption_params=caption_params,  # Pass the new structured parameter list
            **kwargs,
        )


class QubitSpecPower(QickExperiment2DSimple):
    """
    2D pulse probe spectroscopy experiment that sweeps both frequency and power.

    This experiment performs a 2D sweep of both probe frequency and power (gain)
    to map out how the qubit spectrum changes with power. This allows visualization
    of power-dependent effects like AC Stark shifts and multi-photon transitions.

    Parameters:
    - 'span': Frequency span for the probe sweep (MHz)
    - 'expts': Number of frequency points
    - 'reps': Number of repetitions for each experiment
    - 'rng': Range for logarithmic gain sweep
    - 'max_gain': Maximum gain for the sweep
    - 'expts_gain': Number of gain points
    - 'log': Whether to use logarithmic gain spacing
    - 'checkEF': Whether to check the |e>-|f> transition

    The style parameter can be:
    - 'coarse': Wide frequency span with many points
    - 'fine': Narrow frequency span with fewer points

    Default parameters are defined in the `__init__` method.
    The `style` parameter sets default values for 'span' and 'expts'.
    Other default parameters include:
    - 'reps': 2 * self.reps
    - 'rng': 50
    - 'max_gain': from config
    - 'expts_gain': 10
    - 'log': True
    This experiment uses the `QubitSpec` experiment, so its parameters are also relevant.
    """

    def __init__(
        self,
        cfg_dict,
        prefix="",
        progress=True,
        qi=0,
        go=True,
        params={},
        style="",
        display=True,
        min_r2=None,
        max_err=None,
        live_plot=False,
    ):
        """
        Initialize the 2D pulse probe spectroscopy experiment.

        Args:
            cfg_dict: Configuration dictionary
            prefix: Prefix for data files
            progress: Whether to show progress bar
            qi: Qubit index
            go: Whether to immediately run the experiment
            params: Additional parameters to override defaults
            style: Style of experiment ('coarse' or 'fine')
            display: Whether to display results
            min_r2: Minimum R² value for fit quality
            max_err: Maximum error for fit quality
        """
        # Set prefix based on whether we're checking EF transition
        ef = "ef_" if "checkEF" in params and params["checkEF"] else ""
        prefix = f"qubit_spectroscopy_power_{ef}{style}_qubit{qi}"
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, live_plot=live_plot)

        # Set style-specific parameters
        if style == "coarse":
            # Wide frequency span with many points
            params_def = {"span": 800, "expts": 500}
        elif style == "fine":
            # Narrow frequency span with fewer points
            params_def = {"span": 40, "expts": 100}
        else:
            # Default parameters
            params_def = {"span": 120, "expts": 200}

        # Additional default parameters
        params_def2 = {
            "reps": 2 * self.reps,
            "rng": 50,  # Range for logarithmic gain sweep
            "max_gain": self.cfg.device.qubit.max_gain,  # Maximum gain value
            "expts_gain": 10,  # Number of gain points
            "log": True,  # Use logarithmic gain spacing
        }

        # Merge default parameters
        params_def = {**params_def, **params_def2}

        # Merge with user-provided parameters
        params = {**params_def, **params}

        # Create a QubitSpec experiment but don't run it
        exp_name = QubitSpec
        self.expt = exp_name(cfg_dict, qi=qi, go=False, params=params, check_params=False)

        # Get parameters from the QubitSpec experiment
        params = {**self.expt.cfg.expt, **params}

        # Set experiment configuration
        self.cfg.expt = params

        # Run the experiment if requested
        if go:
            self.run(progress=progress, display=display)

    def acquire(self, progress=False):
        """
        Acquire data for the 2D pulse probe spectroscopy experiment.

        Args:
            progress: Whether to show progress bar

        Returns:
            Acquired data
        """
        # Generate gain points for the sweep
        if "log" in self.cfg.expt and self.cfg.expt.log == True:
            # Use logarithmic gain spacing for better dynamic range
            rng = self.cfg.expt.rng
            rat = rng ** (-1 / (self.cfg.expt["expts_gain"] - 1))

            max_gain = self.cfg.expt["max_gain"]
            gainpts = max_gain * rat ** (np.arange(self.cfg.expt["expts_gain"]))
        else:
            # Use linear gain spacing
            gainpts = self.cfg.expt["start_gain"] + self.cfg.expt[
                "step_gain"
            ] * np.arange(self.cfg.expt["expts_gain"])

        # Set up the y-sweep (gain sweep)
        ysweep = [{"pts": gainpts, "var": "gain"}]

        # Configure experiment parameters
        self.qubit = self.cfg.expt.qubit[0]
        self.cfg.device.readout.final_delay[self.qubit] = self.cfg.expt.final_delay
        self.param = {"label": "qubit_pulse", "param": "freq", "param_type": "pulse"}

        # Set up frequency sweep
        # self.cfg.expt.frequency = QickSweep1D(
        #     "freq_loop", self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span
        # )

        # Acquire data
        self.xlabel = XLABEL
        self.ylabel = YLABEL
        super().acquire(ysweep, progress=progress)

        return self.data

    def analyze(self, data=None, fit=True, **kwargs):
        """
        Analyze the acquired data.

        Fits each frequency slice to a Lorentzian model to extract
        qubit parameters as a function of probe power.

        Args:
            fit: Whether to fit the data
            **kwargs: Additional arguments for the fit

        Returns:
            Analyzed data with fit parameters
        """
        if fit:
            # Fit each frequency slice to a Lorentzian model
            super().analyze(fitterfunc=FITTER_FUNC, fitfunc=FIT_FUNC)

        return self.data

    def display(self, data=None, fit=True, plot_amps=True, ax=None, normalize=False, **kwargs):
        """
        Display the results of the 2D pulse probe spectroscopy experiment.

        Creates a 2D color plot showing the qubit response as a function
        of both frequency and power.

        Args:
            data: Data to display (if None, use self.data)
            fit: Whether to show the fit
            plot_amps: Whether to plot amplitude data (vs. phase)
            ax: Matplotlib axis to plot on
            normalize: If True, normalize each gain row so its max is 1
            **kwargs: Additional arguments for the display
        """
        if data is None:
            data = self.data

        # Normalize amps per row so each gain slice peaks at 1
        if normalize and "amps" in data:
            data = {**data}  # shallow copy to avoid mutating original
            amps = np.array(data["amps"], dtype=float)
            global_max = np.max(amps)
            if global_max != 0:
                amps = amps / global_max
            data["amps"] = amps

        # Set up plot title
        title = f"Spectroscopy Power Sweep Q{self.cfg.expt.qubit[0]}"
        if self.cfg.expt.checkEF:
            title = f"EF " + title

        # Display the 2D plot
        super().display(
            data=data,
            ax=ax,
            plot_amps=plot_amps,
            title=title,
            xlabel=XLABEL,
            ylabel=YLABEL,
            fit=fit,
            normalized=normalize,
            **kwargs,
        )


class QubitSpecTime(QickExperiment2DSimple):
    """
    Qubit spectroscopy monitored against lab time.

    Repeatedly runs a 1D QubitSpec frequency sweep and stacks the traces against
    wall-clock time, producing a map of

        x = elapsed lab time,  y = qubit drive frequency,  z = |S21| (ADC units).

    Each row is fit to a Lorentzian so the qubit frequency, linewidth and drift
    can be tracked over minutes to hours.

    Parameters
    ----------
    - 'expts_count': maximum number of frequency sweeps to take
    - 'row_delay': wall-clock seconds to idle between sweeps (0 = back to back)
    - 'max_time': stop once this many hours have elapsed (None = take all rows)
    Plus every QubitSpec parameter ('span', 'expts', 'gain', 'length', 'reps',
    'checkEF', ...).

    The frequency window is fixed for the whole run, so pick a 'span' comfortably
    wider than the drift you expect; rows where the peak has wandered outside the
    window (or vanished) are flagged via 'fit_ok'.

    Acquisition stops cleanly on KeyboardInterrupt, keeping the rows taken so far,
    so a long monitor can be ended early without losing data.
    """

    def __init__(
        self,
        cfg_dict,
        prefix="",
        progress=True,
        qi=0,
        go=True,
        live_plot=False,
        save=True,
        display=True,
        analyze=True,
        params={},
        style="medium",
        check_params=True,
    ):
        """
        Initialize the qubit-spectroscopy-vs-time experiment.

        Args:
            cfg_dict: Configuration dictionary
            prefix: Prefix for data files
            progress: Whether to show progress bar
            qi: Qubit index
            go: Whether to run the experiment immediately
            live_plot: Whether to update the heatmap during acquisition
            params: Additional parameters to override defaults
            style: Inner sweep style ('huge', 'coarse', 'medium' or 'fine')
        """
        if not prefix:
            ef = "ef_" if params.get("checkEF", False) else ""
            prefix = f"qubit_spectroscopy_time_{ef}{style}_qubit{qi}"

        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi,
                         live_plot=live_plot)

        # Outer (time) sweep defaults; inner frequency sweep defaults come from QubitSpec
        params_def = {
            "expts_count": 100,   # Maximum number of frequency sweeps
            "row_delay": 0.0,     # Seconds to idle between sweeps
            "max_time": None,     # Hours; None means run all expts_count rows
            "count": 0,           # Row index, set per row during acquisition
        }
        params = {**params_def, **params}

        # Build the inner 1D experiment but don't run it. Only hand it the keys it
        # knows about so its own check_params still catches typos in the spec params.
        inner_params = {k: v for k, v in params.items() if k not in params_def}
        self.expt = QubitSpec(cfg_dict, qi=qi, go=False, style=style,
                              params=inner_params, check_params=check_params)
        self.cfg.expt = {**self.expt.cfg.expt, **params}

        self.xlabel = "Lab Time (hr)"
        self.ylabel = XLABEL

        if go:
            self.run(progress=progress, save=save, display=display, analyze=analyze)

    @classmethod
    def from_h5file(cls, fname):
        """Load from h5 and restore axis labels."""
        self = super().from_h5file(fname)
        if self.data["xpts"].ndim == 2:
            self.data["xpts"] = self.data["xpts"][0]
        self.xlabel = "Lab Time (hr)"
        self.ylabel = XLABEL
        return self

    @staticmethod
    def _time_axis(t_abs):
        """Convert absolute timestamps to elapsed time in the most readable unit."""
        t = np.asarray(t_abs, dtype=float)
        t = t - t[0]
        span = t[-1] if len(t) > 1 else 0.0
        if span < 120:
            return t, "Lab Time (s)"
        if span < 3 * 3600:
            return t / 60, "Lab Time (min)"
        return t / 3600, "Lab Time (hr)"

    def acquire(self, progress=True):
        """
        Repeatedly acquire the inner frequency sweep, stacking rows against lab time.

        Args:
            progress: Whether to show progress bar

        Returns:
            Acquired data with 'xpts' (MHz), 'ypts' (elapsed hours) and 2D 'amps'
        """
        pts = np.arange(self.cfg.expt.expts_count)
        y_sweep = [{"var": "count", "pts": pts}]

        # Create live plotter now that config/labels are fully populated.
        # LivePlotter draws frequency on x and the outer sweep on y, i.e. the
        # transpose of display(), so it gets its own labels.
        if self.live_plot and self.live_plotter is None:
            self.live_plotter = LivePlotter(
                display_mode=self._display,
                xlabel=XLABEL,
                ylabel="Lab Time (min)",
                logy=False,
            )
            if not self.live_plotter._active:
                self.live_plot = False

        data = {}
        data["time"] = []
        self._store_sweep_parameters(data, y_sweep)

        n_done = 0
        try:
            for i in tqdm(pts, disable=not progress):
                # Record the row index in the inner config so it lands in the h5
                self.expt.cfg.expt["count"] = int(i)

                row = self.expt.acquire(progress=False)
                for key in row:
                    if n_done == 0:
                        data[key] = []
                    data[key].append(row[key])
                data["time"].append(time.time())
                n_done += 1

                if self.live_plot and n_done > 1:
                    # Feed elapsed minutes as the y axis rather than the row index
                    elapsed_min = (np.array(data["time"]) - data["time"][0]) / 60
                    self.live_plotter.update(
                        data, [{"var": "count", "pts": elapsed_min}],
                        step=n_done, total=len(pts),
                    )
                if self.save_interim:
                    self.save_data(data=data)

                # Stop early if the requested monitoring window has elapsed
                elapsed_hr = (data["time"][-1] - data["time"][0]) / 3600
                if self.cfg.expt.max_time is not None and elapsed_hr >= self.cfg.expt.max_time:
                    print(f"Reached max_time ({self.cfg.expt.max_time} hr) after {n_done} sweeps.")
                    break

                if self.cfg.expt.row_delay > 0 and i < len(pts) - 1:
                    time.sleep(self.cfg.expt.row_delay)
        except KeyboardInterrupt:
            print(f"Interrupted after {n_done} sweeps; keeping data collected so far.")

        if n_done == 0:
            raise RuntimeError("No frequency sweeps completed; nothing to store.")

        # Trim the row-index record to what was actually taken
        data["count_pts"] = pts[:n_done]

        # x-axis is the frequency axis of the first row; y-axis is elapsed hours
        data["xpts"] = data["xpts"][0]
        data["ypts"] = (np.array(data["time"]) - np.min(data["time"])) / 3600

        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data

        if self.live_plot and self.live_plotter is not None:
            self.live_plotter.close()

        return data

    def analyze(self, data=None, fit=True, signal="amps", min_r2=0.1, verbose=False,
                **kwargs):
        """
        Fit each time slice to a Lorentzian to track the qubit frequency vs time.

        Args:
            data: Data to analyze (if None, use self.data)
            fit: Whether to fit each row (False just records the peak location)
            signal: Which quadrature to fit ('amps', 'avgi', 'avgq' or 'phases')
            min_r2: Rows fitting worse than this are flagged as failed. Guards
                against curve_fit returning garbage once the peak has drifted out
                of the window or washed out.
            verbose: Whether to print per-row fit failures and the drift summary

        Returns:
            Analyzed data with 'f0', 'kappa', 'r2', 'fit_ok' and 'fpeak' vs time
        """
        if data is None:
            data = self.data

        x = np.asarray(data["xpts"], dtype=float)
        Y = np.asarray(data[signal], dtype=float)
        N = Y.shape[0]

        f0 = np.full(N, np.nan)
        kappa = np.full(N, np.nan)
        r2 = np.full(N, np.nan)
        fpeak = np.full(N, np.nan)
        ok = np.zeros(N, dtype=bool)

        for j in range(N):
            ys = Y[j]
            # Largest excursion from the baseline, so peaks and dips both work
            fpeak[j] = x[np.argmax(np.abs(ys - np.median(ys)))]

            if not fit:
                continue

            try:
                p, pcov, pinit = FITTER_FUNC(x, ys)
                f0[j] = p[2]
                kappa[j] = abs(p[3])
                r2[j] = fitter.get_r2(x, ys, FIT_FUNC, p)
                ok[j] = r2[j] > min_r2 and x.min() <= f0[j] <= x.max()
            except Exception as e:
                if verbose:
                    print(f"[fit row {j}] failed: {e}")

        data["f0"] = f0
        data["kappa"] = kappa
        data["r2"] = r2
        data["fit_ok"] = ok
        data["fpeak"] = fpeak

        # Drift summary over the run
        track = np.where(ok, f0, np.nan) if np.any(ok) else fpeak
        good = np.isfinite(track)
        if np.any(good):
            data["drift"] = np.nanmax(track[good]) - np.nanmin(track[good])
            data["f0_mean"] = np.nanmean(track[good])
            data["f0_std"] = np.nanstd(track[good])
            if verbose:
                print(f"Mean f0: {data['f0_mean']:.4f} MHz")
                print(f"Std f0:  {1e3*data['f0_std']:.1f} kHz")
                print(f"Drift:   {1e3*data['drift']:.1f} kHz peak-to-peak")
                print(f"Good fits: {np.sum(ok)}/{N}")

        self.data = data
        return data

    def display(self, data=None, fit=True, normalize=False, track="fit", signal="amps",
                ax=None, **kwargs):
        """
        Show the spectroscopy map with lab time on x and qubit frequency on y.

        Args:
            data: Data to display (if None, use self.data)
            fit: Whether to overlay the tracked qubit frequency
            normalize: Whether to divide each time slice by its median
            track: Which trace to overlay, 'fit' (fitted f0) or 'peak' (largest excursion)
            signal: Which quadrature to show ('amps', 'avgi', 'avgq' or 'phases')
            ax: Matplotlib axis to plot on
        """
        data = self.data if data is None else data

        t, tlabel = self._time_axis(data["time"])
        f = data["xpts"]

        z = copy.deepcopy(np.asarray(data[signal], dtype=float))
        if normalize:
            for i in range(len(z)):
                z[i, :] = z[i, :] / np.median(z[i, :])
        signal_name = {"amps": "Amplitude", "avgi": "I", "avgq": "Q", "phases": "Phase"}.get(signal, signal)
        signal_unit = "radians" if signal == "phases" else "ADC units"
        clabel = f"Normalized {signal_name}" if normalize else f"{signal_name} ({signal_unit})"

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(1, 1, figsize=(10, 7))

        # z is (n_time, n_freq); transpose so frequency runs up the y axis
        pcm = ax.pcolormesh(t, f, z.T, shading="auto", cmap="viridis", rasterized=True)
        plt.colorbar(pcm, ax=ax, label=clabel)
        ax.set_xlabel(tlabel)
        ax.set_ylabel(XLABEL)

        if fit:
            trace = data.get("f0") if track == "fit" else data.get("fpeak")
            if trace is not None:
                mask = np.isfinite(trace)
                if track == "fit":
                    mask &= np.asarray(data.get("fit_ok", np.isfinite(trace)))
                if np.any(mask):
                    ax.plot(t[mask], trace[mask], "r.-", lw=1, ms=3, zorder=5,
                            label="Fitted $f_{ge}$" if track == "fit" else "Peak")
                    ax.legend()

        ax.tick_params(top=True, bottom=True, right=True)

        if created_fig:
            plt.tight_layout()
            plt.show()
            super().save_fig(fig)
            super().save_config()

