"""
Resonator Spectroscopy Experiment

This module implements resonator spectroscopy experiments for characterizing readout resonators.
It measures the resonant frequency of the readout resonator by sweeping the readout pulse 
frequency and looking for the frequency with the maximum measured amplitude.

The resonator frequency is stored in the parameter cfg.device.readout.frequency.

The module includes:
- ResSpecProgram: Defines the pulse sequence for the resonator spectroscopy experiment
- ResSpec: Main experiment class for resonator spectroscopy
- ResSpecPower: 2D version that sweeps both frequency and power
- ResSpec2D: 2D version for repeated measurements
- ResSpecTime: 2D version that stacks repeated sweeps against lab time

Note that harmonics of the clock frequency (6144 MHz) will show up as "infinitely" narrow peaks!
"""

import numpy as np
import matplotlib.pyplot as plt
import copy
import time
from datetime import datetime
from tqdm import tqdm_notebook as tqdm

from qick import *
from qick.asm_v2 import QickSweep1D
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d


XLABEL = "Readout Frequency (MHz)"
from ...exp_handling.datamanagement import AttrDict
from ..general.qick_experiment import (
    QickExperiment,
    QickExperiment2DSimple,
    LivePlotter,
)
from ..general.qick_program import QickProgram

from ...analysis import fitting as fitter
from ...helpers import config, rfboard


def generate_filename(experiment_type, qubit_idx, style=None, state=None, extra=None):
    """
    Generate a standardized filename for resonator spectroscopy experiments.
    
    Args:
        experiment_type (str): Type of experiment ('spec', 'power', '2d')
        qubit_idx (int): Qubit index
        style (str, optional): Experiment style ('coarse', 'fine')
        state (str, optional): Qubit state ('g', 'e', 'f')
        extra (str, optional): Additional identifier
        
    Returns:
        str: Standardized filename
    """
    # Base filename
    filename = f"resonator_spectroscopy"
    
    # Add experiment type
    if experiment_type == 'power':
        filename += "_power_sweep"
    elif experiment_type == '2d':
        filename += "_2d"
    
    # Add qubit state if provided
    if state:
        if state == 'e':
            filename += "_chi"
        elif state == 'f':
            filename += "_f"
    
    # Add style if provided
    if style:
        filename += f"_{style}"
    
    # Add extra identifier if provided
    if extra:
        filename += f"_{extra}"
    
    # Add qubit index
    filename += f"_qubit{qubit_idx}"
    
    return filename


class ResSpecProgram(QickProgram):
    """
    Defines the pulse sequence for a resonator spectroscopy experiment.
    
    The sequence consists of:
    1. Optional π pulse on |g>-|e> transition (if pulse_e is True)
    2. Optional π pulse on |e>-|f> transition (if pulse_f is True)
    3. Readout pulse with variable frequency
    """
    def __init__(self, soccfg, final_delay, cfg):
        """
        Initialize the resonator spectroscopy program.
        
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
        q = cfg.expt.qubit[0]
        
        # Store experiment parameters
        self.frequency = cfg.expt.frequency
        self.gain = cfg.expt.gain
        self.readout_length = cfg.expt.length
        self.phase = cfg.device.readout.phase[q]
        
        # Choose readout type based on pulse length
        readout = 'long' if cfg.expt.long_pulse else 'custom'
            
        # Initialize with appropriate readout type
        super()._initialize(cfg, readout=readout)

        # Settling dwell: the (continuous, long_pulse) tone plays for `dwell` us before the ADC window opens, so the
        # window integrates the resonator's steady state. Without it each shot starts from zero cavity field (QICK
        # restarts the drive phase with every pulse), and for high-Q lines the window averages a ring-up: an 80 us
        # window caps the fitted Qi of ~10 kHz lines near 8e5 (bf1_soc, 2026-11-30). The window length is unchanged.
        # Several ADC windows per shot on the same (continuous) tone: the dwell is paid once per shot, not per
        # window. They follow each other with 0.5 us gaps; ResSpec averages them (mean_reads).
        win = self.readout_length + (self.trig_offset - 0.1 if self.adc_type == "dyn" else 0.0)
        self.window_period = win + 0.5
        self.trig_offset = self.trig_offset + cfg.expt.dwell

        # Add frequency sweep loop
        self.add_loop("freq_loop", cfg.expt.expts)

        # Create pi pulse if needed for excited state measurement
        # Use f_ge_max when flux is enabled (qubit freq shifts at sweet spot)
        if cfg.expt.pulse_e:
            f_ge = cfg.device.qubit.f_ge_max if cfg.expt.flux else cfg.device.qubit.f_ge
            super().make_cfg_pulse(q, f_ge, "pi_ge")

        if cfg.expt.pulse_f:
            super().make_cfg_pulse(q, cfg.device.qubit.f_ef, "pi_ef")

        # Set up flux pulse if enabled
        if cfg.expt.flux:
            self.flux_ch = cfg.expt.flux_chan
            self.declare_gen(self.flux_ch, nqz=1, mixer_freq=0)

            # Estimate pi pulse duration if pulsing to e/f
            pi_dur = 0
            if cfg.expt.pulse_e:
                pi_cfg = cfg.device.qubit.pulses.pi_ge
                if pi_cfg.type[q] == "gauss":
                    pi_dur += pi_cfg.sigma[q] * pi_cfg.sigma_inc[q]
                else:
                    pi_dur += pi_cfg.get("length", pi_cfg.sigma)[q]
            if cfg.expt.pulse_f:
                pi_ef_cfg = cfg.device.qubit.pulses.pi_ef
                if pi_ef_cfg.type[q] == "gauss":
                    pi_dur += pi_ef_cfg.sigma[q] * pi_ef_cfg.sigma_inc[q]
                else:
                    pi_dur += pi_ef_cfg.get("length", pi_ef_cfg.sigma)[q]

            # Flux length covers: settle + pi pulses + wait + readout
            flux_length = (cfg.expt.flux_settle + pi_dur + 0.1
                           + cfg.expt.length + 0.1)

            flux_pulse = {
                "chan": self.flux_ch,
                "freq": 0,
                "phase": 0,
                "gain": cfg.expt.flux_gain,
                "length": flux_length,
                "type": "const",
            }
            super().make_pulse(flux_pulse, "flux_pulse")

    def _body(self, cfg):
        """
        Define the main body of the experiment sequence.
        
        Args:
            cfg: Configuration dictionary containing experiment parameters
        """
        cfg = AttrDict(self.cfg)
        
        # Configure readout
        if self.adc_type == 'dyn':
            self.send_readoutconfig(ch=self.adc_ch, name="readout", t=0)
        
        # Start flux pulse if enabled (stays on through pi pulses and readout)
        if cfg.expt.flux:
            self.pulse(ch=self.flux_ch, name="flux_pulse", t=0)
            self.delay(t=cfg.expt.flux_settle, tag="wait_flux_on")

        # Apply pi pulses if measuring in excited state
        if cfg.expt.pulse_e:
            # Apply pi pulse to go from |g> to |e>
            self.pulse(ch=self.qubit_ch, name="pi_ge", t=0)

            # Apply additional pi pulse to go from |e> to |f> if requested
            if cfg.expt.pulse_f:
                self.pulse(ch=self.qubit_ch, name="pi_ef", t=0)

            # Wait for qubit to settle
            self.delay_auto(t=0.02, tag="waiting")

        # Perform measurement
        super().measure(cfg)
        for k in range(1, cfg.expt.n_windows):
            self.trigger(ros=[self.adc_ch], pins=[0], t=self.trig_offset + k * self.window_period)


class ResSpec(QickExperiment):
    """
    Main experiment class for resonator spectroscopy.
    
    This class implements resonator spectroscopy by sweeping the frequency of the readout pulse
    and measuring the response. It can be used to characterize the resonator in different qubit
    states by optionally applying pi pulses before measurement.
    
    Parameters:
    - 'start': Start frequency (MHz)
    - 'span': Frequency span (MHz)
    - 'center': Center frequency (MHz) - alternative to start
    - 'expts': Number of frequency points
    - 'gain': Gain of the readout resonator
    - 'length': Length of the readout pulse
    - 'final_delay': Delay time between repetitions in μs
    - 'pulse_e': Boolean to add e pulse prior to measurement (excite qubit)
    - 'pulse_f': Boolean to add f pulse prior to measurement (excite to 2nd level)
    - 'reps': Number of repetitions
    - 'soft_avgs': Number of software averages
    - 'long_pulse': Whether to use a long readout pulse
    - 'dwell': Continuous tone (us) before the ADC window opens, for high-Q resonators (forces long_pulse)
    - 'n_windows': ADC windows per shot on the same tone, averaged (forces long_pulse)
    - 'loop': Whether to use loop mode for acquisition
    - 'phase_const': Whether to use constant phase spacing
    - 'active_reset': Whether to use active reset
    - 'kappa': Resonator linewidth
    
    The style parameter can be:
    - 'coarse': Wide frequency span for initial search
    - 'fine': Narrow span for precise measurement
    """

    def __init__(
        self,
        cfg_dict,
        prefix="",
        progress=True,
        display=True,
        save=True,
        analyze=True,
        qi=0,
        go=True,
        params={},
        style="fine", 
        disp_kwargs=None,
        print=False,
        check_params=True,
    ):
        """
        Initialize the resonator spectroscopy experiment.
        
        Args:
            cfg_dict: Configuration dictionary
            prefix: Prefix for data files
            progress: Whether to show progress bar
            display: Whether to display results
            save: Whether to save data
            analyze: Whether to analyze data
            qi: Qubit index
            go: Whether to run the experiment immediately
            params: Additional parameters to override defaults
            style: Style of experiment ('coarse' or 'fine')
        """
        # Determine qubit state for filename
        state = None
        if 'pulse_e' in params and params['pulse_e']:
            state = 'e'
        elif 'pulse_f' in params and params['pulse_f']:
            state = 'f'
            
        # Generate standardized filename
        if not prefix:
            prefix = generate_filename('spec', qi, style=style, state=state)
        
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi, check_params=check_params)

        # Default parameters
        ro_adc = self.cfg.hw.soc.adcs.readout
        params_def = {
            "gain": self.cfg.device.readout.gain[qi],
            "reps": self.reps,
            "rounds": self.rounds,
            "length": self.cfg.device.readout.readout_length[qi],
            "final_delay": 5,
            "pulse_e": False,
            "pulse_f": False,
            "qubit": [qi],
            "qubit_chan": self.cfg.hw.soc.adcs.readout.ch[qi],
            'long_pulse': False,
            # a PFB ('std') readout can't take a tProc-swept frequency (QickParam in roundfreq): one program per point
            'loop': bool("type" in ro_adc and ro_adc.type[qi] == "std"),
            'phase_const': False,
            "active_reset": False,
            'kappa': self.cfg.device.readout.kappa[qi],
            "flux": False,
            # us of continuous tone before the ADC window opens (0 = window from the start of the pulse). For
            # high-Q lines use >= 5 ring times, 5 Ql/(pi f): 0.5-1 ms for Ql 1-2e6 at 6 GHz. Forces long_pulse.
            "dwell": 0,
            # ADC windows (each `length` long) per shot on one continuous tone, averaged; > 1 forces long_pulse
            "n_windows": 1,

        }
        if params.get("flux", False):
            flux_params = {
            "flux_chan": rfboard.fast_flux_ch(self.cfg, qi),
            "flux_gain": self.cfg.device.qubit.sweet_spot_ac[qi],
            "flux_settle": 0.05}
            params_def = {**params_def, **flux_params}
        # Set style-specific parameters
        if style == "coarse":
            # Coarse scan uses wide frequency range
            params_def["start"] = 6000
            params_def["expts"] = 5000
            params_def["span"] = 1000
        else:
            # Fine scan centers around current resonator frequency
            params_def["center"] = self.cfg.device.readout.frequency[qi]
            params_def["expts"] = 220
            params_def["span"] = 5

        # Merge default and user-provided parameters
        params = {**params_def, **params}
        
        # Set long_pulse flag based on pulse length
        if params["length"] > 100:  # Can't be set directly to be greater than 100 on dynamic generator; may need to adapt for other generators.
            params['long_pulse'] = True
        # a dwell needs the tone to keep playing past the window start: the periodic (long_pulse) readout tone
        if params["dwell"] > 0 or params["n_windows"] > 1:
            params['long_pulse'] = True
        self.mean_reads = params["n_windows"] > 1

        # Handle special case for span, using 7 linewidths as span (once have good value of kappa)
        if params["span"] == "kappa":
            params["span"] = float(7 * self.cfg.device.readout.kappa[qi])
        
        # Calculate start frequency from center if provided
        if "center" in params:
            params["start"] = params["center"] - params["span"] / 2
            
        # Set experiment configuration
        self.cfg.expt = params

        if print: 
            super().print()
            go=False
        # Run the experiment if requested
        if go:
            if style == "coarse":
                # For coarse scans, run without fitting first, then analyze with peak finding
                self.go(analyze=False, display=False, progress=True, save=True)
                self.analyze(fit=False, peaks=True)
                self.display(fit=False, peaks=True)
            else:
                # For fine scans, run with standard analysis
                super().run(display=display, progress=progress, save=save, analyze=analyze, disp_kwargs=disp_kwargs)

    def acquire(self, progress=False):
        """
        Acquire data for the resonator spectroscopy experiment.
        
        Args:
            progress: Whether to show progress bar
            
        Returns:
            Acquired data
        """
        # Get qubit index and set final delay
        q = self.cfg.expt.qubit[0]
        self.cfg.device.readout.final_delay[q] = self.cfg.expt.final_delay
        
        # Set parameter to sweep
        self.param = {"label": "readout_pulse", "param": "freq", "param_type": "pulse"}
        
        # Choose acquisition method based on loop flag
        if not self.cfg.expt.loop:
            # Standard acquisition with frequency sweep
            self.cfg.expt.frequency = QickSweep1D(
                "freq_loop", self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span
            )
            super().acquire(ResSpecProgram, progress=progress)
        else:
            # Loop acquisition with custom frequency points            
            # Generate frequency points
            if self.cfg.expt.phase_const:
                # Use homophase frequency points for constant phase spacing
                freq_pts = get_homophase(self.cfg.expt)
            else:
                # Use linear frequency spacing
                df = 2.231597954960307e-05  # Frequency step size
                self.cfg.expt.span = np.round(self.cfg.expt.span/df/(self.cfg.expt.expts-1))*df*(self.cfg.expt.expts-1)
                freq_pts = np.linspace(self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span, self.cfg.expt.expts)
                
            x_sweep = [{"pts": freq_pts, "var": 'frequency'}]
            
            self.data = super().run_loop(ResSpecProgram, x_sweep, progress=progress)
            

        return self.data

    def analyze(
        self,
        data=None,
        fit=True,
        peaks=False,
        verbose=False,
        hanger=True,
        prom=20,
        debug=False,
        **kwargs,
    ):
        """
        Analyze the acquired data to extract resonator parameters.
        
        Args:
            data: Data to analyze (if None, use self.data)
            fit: Whether to fit the data to a hanger or Lorentzian model
            peaks: Whether to find peaks in the data
            verbose: Whether to print detailed information
            hanger: Whether to use hanger model (True) or Lorentzian model (False)
            prom: Prominence parameter for peak finding
            debug: Whether to show debug plots
            **kwargs: Additional arguments for the fit
            
        Returns:
            Analyzed data with fit parameters
        """
        # Get frequency, correcting for LO
        super().get_freq(fit)
        
        if data is None:
            data = self.data
        
        if fit:
            # Extract amplitude data for fitting
            ydata = data["amps"][1:-1]
            xdata = data["freq"][1:-1]
            
            if hanger:
                self.fitfunc = fitter.hangerS21func_sloped
                self.fitterfunc = fitter.fithanger
                # Fit to hanger model (for transmission resonators)
                data["fit"], data["fit_err"], data["init"] = fitter.fithanger(
                    xdata, ydata
                )
                
                # Calculate goodness of fit
                r2 = fitter.get_r2(
                    xdata, ydata, fitter.hangerS21func_sloped, data["fit"]
                )
                data["r2"] = r2
                data["fit_err"] = np.mean(
                    np.sqrt(np.diag(data["fit_err"])) / np.abs(data["fit"])
                )
                
                # Extract fit parameters
                if isinstance(data["fit"], (list, np.ndarray)):
                    f0, Qi, Qe, phi, scale, slope = data["fit"]
               
                # Calculate resonator linewidth (kappa)
                data["kappa"] = f0 * (1 / Qi + 1 / Qe) * 1e-4
                    
                # Store fit results
                data["freq_fit"] = copy.deepcopy(data["fit"])
                data["freq_init"] = copy.deepcopy(data["init"])
                data["fit"][0] = data["fit"][0] - data["freq_offset"]
                data["init"][0] = data["init"][0] - data["freq_offset"]
                data['freq_min'] = xdata[np.argmin(ydata)] - data["freq_offset"]
            else:
                self.fitfunc = fitter.lorfunc
                self.fitterfunc = fitter.fitlor
                # Fit to Lorentzian model
                fitparams = [
                    max(ydata),
                    -(max(ydata) - min(ydata)),
                    xdata[np.argmin(ydata)],
                    0.1,
                ]
                data['freq_init'] = copy.deepcopy(fitparams)
                data["fit"] = fitter.fitlor(xdata, ydata, fitparams=fitparams)
                
            # Update experiment status
            self.get_status()

        # Process phase data - remove linear phase slope
        phs_data = np.unwrap(data["phases"][1:-1])
        slope, intercept = np.polyfit(data["xpts"][1:-1], phs_data, 1)
        phs_fix = phs_data - slope * data["xpts"][1:-1] - intercept
        data["phase_fix"] = np.unwrap(phs_fix)
        
        if peaks:
            data=self.find_resonator(data, prom=prom, debug=debug)
            
        return data


    def find_resonator(self, data, prom=0.1, debug=False): 
        # Find peaks in the data (useful for coarse scans)
            xdata = data["xpts"][1:-1]
            ydata = data["amps"][1:-1]
            
            # Peak finding parameters
            min_dist = 15  # minimum distance between peaks, may need to be edited if things are really close
            max_width = 12  # maximum width of peaks in MHz, may need to be edited if peaks are off
            freq_sigma = 2  # sigma for gaussian filter
            
            # Convert parameters to indices
            df = xdata[1] - xdata[0]
            min_dist_inds = int(min_dist / df)
            max_width_inds = int(max_width / df)
            filt_sigma = int(np.ceil(freq_sigma / df))
            
            # Apply Gaussian filter to smooth data
            ydata_smooth = gaussian_filter1d(ydata, sigma=filt_sigma)
            ydata = ydata / ydata_smooth
            
            # Show debug plots if requested
            if debug:
                fig, ax = plt.subplots(2, 1, figsize=(8, 7))
                ax[0].plot(data['freq'][1:-1], data["amps"][1:-1])
                ax[0].plot(data['freq'][1:-1], ydata_smooth)
                ax[1].plot(data['freq'][1:-1], ydata)
                
            # Find peaks in the data
            coarse_peaks, props = find_peaks(
                -ydata,
                distance=min_dist_inds,
                prominence=prom,
                width=[0, max_width_inds],
            )

            # Store peak information
            data["coarse_peaks_index"] = coarse_peaks
            data["coarse_peaks"] = xdata[coarse_peaks]
            data["coarse_props"] = props

            if debug:  # ax only exists for the debug plots
                for peak in coarse_peaks:
                    ax[0].axvline(data["freq"][peak], linestyle="--", color="0.2", linewidth=0.5)
                    ax[1].axvline(data["freq"][peak], linestyle="--", color="0.2", linewidth=0.5)

            return data


    def display(
        self,
        data=None,
        fit=True,
        peaks=False,
        hanger=True,
        debug=False,
        ax=None,
        plot_res=True,
        **kwargs,
    ):
        """
        Display the results of the resonator spectroscopy experiment.
        
        Args:
            data: Data to display (if None, use self.data)
            fit: Whether to show the fit curve
            peaks: Whether to show identified peaks
            hanger: Whether to use hanger model (True) or Lorentzian model (False)
            debug: Whether to show debug information
            ax: Matplotlib axes to plot on
            plot_res: Whether to plot the current resonator frequency
            **kwargs: Additional arguments for the display
        """
        if data is None:
            data = self.data

        # Determine whether to save the figure
        savefig = ax is None

        # Set up plot title
        qubit = self.cfg.expt.qubit[0]
        title = f"Resonator Spectroscopy Q{qubit}, Gain {self.cfg.expt.gain:.4g}"

        # Create figure if needed
        if ax is None:
            fig, ax = plt.subplots(2, 1, figsize=(8, 7))
            fig.suptitle(title)
        else:
            ax[0].set_title(title)

        # Plot amplitude data
        ax[0].set_ylabel("Amplitude (ADC units)")
        ax[0].plot(data["freq"][1:-1], data["amps"][1:-1], ".-")
        ax[0].set_xlim(data["freq"][1], data["freq"][-1])
        
        # Plot fit if requested
        if fit:
            if hanger:
                # Create label with fit parameters
                label = rf"$\kappa$: {data['kappa']:.2f} MHz"
                label += f" \n$f$: {data['fit'][0]:.2f} MHz"
                    
            # Plot fit curve
            ax[0].plot(
                data["freq"],
                self.fitfunc(data["freq"], *data["freq_fit"]),
                label=label,
            )
            
            # Show initial fit for debugging
            if debug:
                ax[0].plot(
                    data["freq"],
                    self.fitfunc(data["freq"], *data["freq_init"]),
                    label="Initial fit",
                )
                
            ax[0].legend()
            
            # Show current resonator frequency
            if plot_res: 
                ax[0].axvline(
                    self.cfg.device.readout.frequency[qubit] + self.data['freq_offset'], 
                    color='k', 
                    linewidth=1
                )

        # Show peaks if requested
        if peaks:
            num_peaks = len(data["coarse_peaks_index"])
            print("Number of peaks:", num_peaks)
            peak_indices = data["coarse_peaks_index"]
            for i in range(num_peaks):
                peak = peak_indices[i]
                ax[0].axvline(data["freq"][peak], linestyle="--", color="0.2", linewidth=1)
                ax[1].axvline(data["freq"][peak], linestyle="--", color="0.2", linewidth=1)

        # Complete the figure and save if needed
        if savefig:
            # Plot phase data
            ax[1].set_xlabel(XLABEL)
            ax[1].set_ylabel("Phase (radians)")
            ax[1].plot(data["freq"][1:-1], data["phase_fix"], ".-")
            
            # Finalize and save
            fig.tight_layout()
            plt.show()
            super().save_fig(fig)
            super().save_config()
        
    def update(self, freq=True, fast=False, verbose=True):
        """
        Update the configuration file with the measured resonator parameters.
        
        Args:
            cfg_file: Configuration file to update
            freq: Whether to update the resonator frequency
            fast: Whether to do a fast update (skip Q factors)
            verbose: Whether to print update information
        """
        qi = self.cfg.expt.qubit[0]
        cfg_file=self.config_file
        if freq: 
            config.update_readout(cfg_file, 'frequency', self.data['freq_min'], qi, verbose=verbose)
                
        # Only update if experiment was successful
        if self.status: 
            # Update resonator frequency if requested
            
            # Update resonator linewidth if valid
            if self.data['kappa'] > 0:
                config.update_readout(cfg_file, 'kappa', self.data['kappa'], qi, verbose=verbose)
                
            # Update Q factors if not in fast mode
            if not fast:
                config.update_readout(cfg_file, 'qi', self.data['fit'][1], qi, verbose=verbose)
                config.update_readout(cfg_file, 'qe', self.data['fit'][2], qi, verbose=verbose)



class ResSpecPower(QickExperiment2DSimple):
    """
    2D resonator spectroscopy experiment that sweeps both frequency and power.
    
    This experiment performs a 2D sweep of both readout frequency and power (gain)
    to map out how the resonator response changes with power. This allows measurement
    of the Lamb shift and other power-dependent effects.
    If using logarithmic gain spacing, the start_gain and step_gain parameters are ignored.
    For log spacing, reps are increased to maintain SNR, with min_reps the minimum number used.

    
    Parameters:
    - 'rng' (int): Range for the gain sweep, going from max_gain to max_gain/rng
    - 'max_gain' (int): Maximum gain value.
    - 'expts_gain' (int): Number of gain points in the sweep.
    - 'start_gain' (int): Starting gain value.
    - 'step_gain' (int): Step size for the gain sweep.
    - 'freq_offset' (float): Frequency offset from resonant frequency in MHz (negative shifts window down)
    - 'min_reps' (int): Minimum number of repetitions.
    - 'log' (bool): Whether to use logarithmic scaling for the gain sweep; in this case, ignore start_gain/step_gain, using max_gain and rng
    """

    def __init__(
        self,
        cfg_dict,
        prefix="",
        progress=None,
        qi=0,
        go=True,
        live_plot=False,
        params={},
        disp_kwargs=None,
    ):
        """
        Initialize the power sweep resonator spectroscopy experiment.

        Args:
            cfg_dict: Configuration dictionary
            prefix: Prefix for data files
            progress: Whether to show progress bar
            qi: Qubit index
            go: Whether to run the experiment immediately
            params: Additional parameters to override defaults
            disp_kwargs: Display options dictionary (e.g., plot_phase=True)
        """
        # Determine qubit state for filename
        state = 'e' if "pulse_e" in params and params['pulse_e'] else None
        
        # Generate standardized filename
        if not prefix:
            prefix = generate_filename('power', qi, state=state)
        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi, live_plot=live_plot)

        # Default parameters
        params_def = {
            "reps": self.reps / 3000,  # Reduce repetitions for efficiency
            "rng": 100,                # Dynamic range for logarithmic gain sweep
            "max_gain": self.cfg.device.qubit.max_gain, # Maximum gain used in log sweep
            "span": 15,                # Frequency span in MHz
            "expts": 300,              # Number of frequency points
            "start_gain": 0.3,       # Minimum gain value for linear sweep
            "step_gain": 0.05,         # Gain step for linear sweep
            "expts_gain": 20,          # Number of gain points
            "freq_offset": -4,         # Frequency offset from resonator frequency
            "min_reps": 100,           # Minimum repetitions for any gain value
            "pulse_e": False,        # Whether to apply pi pulse on |g>-|e> transition
            "log": True,               # Use logarithmic gain spacing
        }
        
        # Merge default and user-provided parameters
        params = {**params_def, **params}
        
        # Calculate start frequency
        params["start"] = (
            self.cfg.device.readout.frequency[qi]
            - params["span"] / 2
            + params["freq_offset"]
        )

        # Create a ResSpec experiment but don't run it
        exp_name = ResSpec 
        self.expt = exp_name(cfg_dict, qi=qi, go=False, style='coarse', params=params, check_params=False)
        params = {**self.expt.cfg.expt, **params}
        self.cfg.expt = params

        # Run the experiment if requested
        if go:
            self.run(analyze=False, display=False, progress=progress, save=True)
            self.analyze(fit=True, lowgain=None, highgain=None)
            self.display(fit=True, **(disp_kwargs or {}))
        


    @classmethod
    def from_h5file(cls, fname):
        """Load from h5 and reconstruct gain_pts if missing."""
        self = super().from_h5file(fname)
        data = self.data

        # Collapse xpts to 1D if saved as 2D from interim saves
        if data["xpts"].ndim == 2:
            data["xpts"] = data["xpts"][0]

        # Number of rows actually acquired (may be less than config if interrupted)
        n_acquired = data["amps"].shape[0]

        # Reconstruct gain_pts from config if missing
        if "gain_pts" not in data:
            cfg = self.cfg.expt
            if cfg.get('log', False):
                rng = cfg.rng
                rat = rng ** (-1 / (cfg.expts_gain - 1))
                data["gain_pts"] = cfg.max_gain * rat ** np.arange(cfg.expts_gain)
            else:
                data["gain_pts"] = cfg.start_gain + cfg.step_gain * np.arange(cfg.expts_gain)

        # Trim gain_pts to match actual data if experiment was interrupted
        if len(data["gain_pts"]) > n_acquired:
            data["gain_pts"] = data["gain_pts"][:n_acquired]

        if "ypts" not in data or len(data.get("ypts", [])) != n_acquired:
            data["ypts"] = data["gain_pts"]

        self.xlabel = XLABEL
        self.ylabel = "Resonator Gain (DAC units)"
        return self

    def acquire(self, progress=False):
        """
        Acquire data for the power sweep experiment.

        Args:
            progress: Whether to show progress bar

        Returns:
            Acquired data
        """
        # Generate gain points and repetition counts
        if self.cfg.expt.log:
            # Use logarithmic gain spacing for better dynamic range
            rng = self.cfg.expt.rng
            rat = rng ** (-1 / (self.cfg.expt.expts_gain - 1))

            # Calculate gain points with logarithmic spacing
            gain_pts = self.cfg.expt.max_gain * rat ** np.arange(self.cfg.expt.expts_gain)

            # Scale repetitions inversely with gain squared for constant SNR
            rep_list = np.round(self.cfg.expt.reps * (1 / rat ** np.arange(self.cfg.expt.expts_gain)) ** 2)
            rep_list = np.maximum(rep_list, self.cfg.expt.min_reps)
            rep_list = [int(r) for r in rep_list]  # Ensure integer repetitions
        else:
            # Use linear gain spacing
            gain_pts = self.cfg.expt.start_gain + self.cfg.expt.step_gain * np.arange(self.cfg.expt.expts_gain)
            rep_list = self.cfg.expt.reps * np.ones(self.cfg.expt.expts_gain, dtype=int)
            
        # Set up the y-sweep (gain sweep)
        y_sweep = [{"var": "gain", "pts": gain_pts}, {"var": "reps", "pts": rep_list}]

        # Configure experiment parameters
        self.qubit = self.cfg.expt.qubit[0]
        self.cfg.device.readout.final_delay[self.qubit] = self.cfg.expt.final_delay
        self.param = {"label": "readout_pulse", "param": "freq", "param_type": "pulse"}
        
        # Set up frequency sweep
        self.cfg.expt.frequency = QickSweep1D(
            "freq_loop", self.cfg.expt.start, self.cfg.expt.start + self.cfg.expt.span
        )

        # Acquire data
        self.xlabel= XLABEL
        self.ylabel = "Resonator Gain (DAC units)"
        super().acquire(y_sweep, progress=progress)

        return self.data

    def analyze(self, data=None, fit=True, highgain=None, lowgain=None, **kwargs):
        """
        Analyze the acquired data to extract power-dependent resonator parameters.
        
        Args:
            data: Data to analyze (if None, use self.data)
            fit: Whether to fit the data
            highgain: High gain value to use for fitting (if None, use maximum)
            lowgain: Low gain value to use for fitting (if None, use minimum)
            **kwargs: Additional arguments for the fit
            
        Returns:
            Analyzed data with fit parameters and Lamb shift
        """
        if data is None:
            data = self.data

        # Fit the data at high and low gain to measure Lamb shift
        if fit:
            # Use maximum and minimum gain if not specified
            if highgain == None:
                highgain = np.max(data["gain_pts"])
            if lowgain == None:
                lowgain = np.min(data["gain_pts"])
                
            # Find indices of closest gain values
            i_highgain = np.argmin(np.abs(data["gain_pts"] - highgain))
            i_lowgain = np.argmin(np.abs(data["gain_pts"] - lowgain))
            
            
            # Fit to hanger model (for transmission resonators)
            fit_highpow, fit_err, init = fitter.fithanger(data["xpts"], data["amps"][i_highgain])
            fhi, Qi, Qe, phi, scale, slope = fit_highpow
            kappa_hi = fhi * (1 / Qi + 1 / Qe) * 1e-4

            fit_lowpow, fit_err, init = fitter.fithanger(data["xpts"], data["amps"][i_lowgain])
            flo, Qi, Qe, phi, scale, slope = fit_lowpow
            kappa_lo = flo * (1 / Qi + 1 / Qe) * 1e-4
            
               
            # Fit high and low gain data to Lorentzian model
            # fit_highpow, err, pinit = fitter.fitlor(
            #
            # )
            # fit_lowpow, err, pinitlow = fitter.fitlor(
            #     data["xpts"], data["amps"][i_lowgain]
            # )
            
            # Store fit results
            data["fit"] = [fit_highpow, fit_lowpow]
            data["fit_gains"] = [highgain, lowgain]
            
            # Calculate Lamb shift (difference in resonator frequency)
            data["lamb_shift"] = fhi-flo
            data['freq']= [fhi, flo]
            data['kappa']= [kappa_hi, kappa_lo]

        # Phase correction: remove linear phase slope
        phases_2d = data['phases']
        freqs = data['xpts']

        first_line_phase = phases_2d[-1, :]
        unwrapped_first = np.unwrap(first_line_phase)
        npts = min(25, len(freqs))
        coeffs = np.polyfit(freqs[:npts], unwrapped_first[:npts], 1)
        linear_fit = coeffs[0] * freqs + coeffs[1]

        phases_corrected = np.zeros_like(phases_2d)
        for i in range(phases_2d.shape[0]):
            unwrapped_phase = np.unwrap(phases_2d[i, :])
            phases_corrected[i, :] = np.unwrap(unwrapped_phase - linear_fit)

        data['phases_corrected'] = phases_corrected

        return data

    def display(self, data=None, fit=True, plot_phase=False, **kwargs):
        """
        Display the results of the power sweep experiment.

        Args:
            data: Data to display (if None, use self.data)
            fit: Whether to show the fit results
            plot_phase: Whether to show phase heatmap and phase line plots
            **kwargs: Additional arguments for the display
        """
        data = self.data if data is None else data
        qubit = self.cfg.expt.qubit[0]
        
        # Get sweep parameters
        x_sweep = data["xpts"]      # Frequency sweep
        y_sweep = data["gain_pts"]  # Gain sweep

        # Normalize amplitude data by median for each gain
        amps = copy.deepcopy(data["amps"])
        for i in range(len(amps)):
            amps[i, :] = amps[i, :] / np.median(amps[i, :])

        # Create figure and plot 2D data
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        plt.pcolormesh(x_sweep, y_sweep, amps, cmap="viridis", shading="auto", rasterized=True)
        
        # Use logarithmic y-axis if requested
        if self.cfg.expt.log:
            plt.yscale("log")
            
        # Show fit results if requested
        if fit and "fit" in data:
            fhi, flo = data["freq"]
            highgain, lowgain = data["fit_gains"]
            
            # Show vertical lines at fitted resonator frequencies
            plt.axvline(fhi, linewidth=1, color="0.2")
            plt.axvline(flo, linewidth=1, color="0.2")
            
            # Show horizontal lines at high and low gain values
            plt.plot(x_sweep, [highgain] * len(x_sweep), linewidth=1, color="0.2")
            plt.plot(x_sweep, [lowgain] * len(x_sweep), linewidth=1, color="0.2")
            
            # Print fit results
            print(f"High power peak [MHz]: {fhi:.4f}")
            print(f"Low power peak [MHz]: {flo:.4f}")
            print(f'Lamb shift [MHz]: {data["lamb_shift"]:.4f}')

        # Set plot labels and title
        plt.title(f"Resonator Spectroscopy Power Sweep Q{qubit}")
        plt.xlabel(self.xlabel)
        plt.ylabel(self.ylabel)
        plt.colorbar(label="Normalized Amplitude")
        
        # Configure tick parameters and show plot
        ax.tick_params(top=True, bottom=True, right=True)
        plt.tight_layout()
        plt.show()
        
        # Save figure
        super().save_fig(fig)

        # Phase plots
        if plot_phase and 'phases_corrected' in data:
            freqs = x_sweep
            gains = y_sweep
            phases_corrected = data['phases_corrected']

            # 2D corrected phase heatmap
            fig2, ax2 = plt.subplots(1, 1, figsize=(10, 8))
            plt.pcolormesh(freqs, gains, phases_corrected, shading="auto", rasterized=True)
            plt.xlabel(self.xlabel)
            plt.ylabel(self.ylabel)
            plt.colorbar(label='Phase (radians)')
            if self.cfg.expt.log:
                plt.yscale('log')
            plt.title(f"Resonator Phase vs Power Q{qubit}")
            ax2.tick_params(top=True, bottom=True, right=True)
            plt.tight_layout()
            plt.show()
            super().save_fig(fig2, suffix='_phase')

            # Individual phase lines with color gradient
            fig3, ax3 = plt.subplots(1, 1, figsize=(10, 8))
            colors = plt.cm.viridis(np.linspace(1, 0, phases_corrected.shape[0]))
            for i in range(phases_corrected.shape[0] - 1, -1, -1):
                plt.plot(freqs, phases_corrected[i, :], label=f'Gain: {gains[i]:.4f}',
                         color=colors[i], alpha=0.7)
            plt.xlabel(self.xlabel)
            plt.ylabel('Phase (radians)')
            plt.grid(True, alpha=0.3)
            if phases_corrected.shape[0] <= 20:
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
            else:
                if self.cfg.expt.log:
                    from matplotlib.colors import LogNorm
                    norm = LogNorm(vmin=gains.min(), vmax=gains.max())
                else:
                    norm = plt.Normalize(vmin=gains.min(), vmax=gains.max())
                sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=norm)
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax3)
                cbar.set_label(self.ylabel)
            plt.title(f"Phase Lines Q{qubit}")
            ax3.tick_params(top=True, bottom=True, right=True)
            plt.tight_layout()
            plt.show()
            super().save_fig(fig3, suffix='_phase_lines')

class ResSpec2D(QickExperiment2DSimple):
    """
    2D resonator spectroscopy experiment for repeated measurements.
    
    This experiment performs multiple resonator spectroscopy measurements and
    averages the results to improve signal-to-noise ratio. It's useful for
    characterizing resonators with low signal levels or high noise.
    """

    def __init__(
        self,
        cfg_dict,
        qi=0,
        go=True,
        save=True,
        display=True,
        analyze=True,
        params={},
        prefix="",
        progress=False,
        style="",
    ):
        """
        Initialize the 2D resonator spectroscopy experiment.
        
        Args:
            cfg_dict: Configuration dictionary
            qi: Qubit index
            go: Whether to run the experiment immediately
            save: Whether to save data
            display: Whether to display results
            analyze: Whether to analyze data
            params: Additional parameters to override defaults
            prefix: Prefix for data files
            progress: Whether to show progress bar
            style: Style of experiment
        """
        # Generate standardized filename if not provided
        if not prefix:
            prefix = generate_filename('2d', qi, style=style)

        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress)

        # Default parameters
        params_def = {
            "expts_count": 50,  # Number of repetitions
        }
        params = {**params_def, **params}
        
        # Create a ResSpec experiment but don't run it
        self.expt = ResSpec(cfg_dict, prefix=prefix, qi=qi, go=False, params=params)
        
        # Set experiment configuration
        self.cfg.expt = {**self.expt.cfg.expt, **params}

        # Run the experiment if requested
        if go:
            super().run(progress=progress, save=save, display=display, analyze=analyze)

    def acquire(self, progress=False):
        """
        Acquire data for the 2D resonator spectroscopy experiment.
        
        Args:
            progress: Whether to show progress bar
            
        Returns:
            Acquired data
        """
        # Create points for the y-sweep (repetition count)
        pts = np.arange(self.cfg.expt.expts_count)
        y_sweep = [{"var": "npts", "pts": pts}]
        
        # Acquire data
        self.xlabel = XLABEL
        self.ylabel = "Repetition"
        super().acquire(y_sweep=y_sweep, progress=progress)

        # Store full data before averaging
        self.data['avgi_full'] = self.data['avgi']
        self.data['avgq_full'] = self.data['avgq']
        self.data['amps_full'] = self.data['amps']
        self.data['phases_full'] = self.data['phases']

        # Average data across repetitions
        self.data['avgi'] = np.mean(self.data['avgi'], axis=0)
        self.data['avgq'] = np.mean(self.data['avgq'], axis=0)
        self.data['amps'] = np.mean(self.data['amps'], axis=0)
        
        # Process phase data
        self.data['phase_raw']=self.data['phases']
        phs = self.data['phases'] - self.cfg.device.readout.phase_inc*self.data['xpts']
        phs = np.unwrap(phs)
        phs = np.mean(phs, axis=0)
        phs = phs - np.mean(phs)
        self.data['phases'] = phs

        # Remove linear phase slope
        phs_data = np.unwrap(self.data["phases"][1:-1])
        slope, intercept = np.polyfit(self.data["xpts"][1:-1], phs_data, 1)
        phs_fix = phs_data - slope * self.data["xpts"][1:-1] - intercept
        self.data["phase_fix"] = np.unwrap(phs_fix)

        return self.data
        
    def analyze(self, data=None, fit=True, **kwargs):
        """
        Analyze the acquired data.
        
        Args:
            data: Data to analyze (if None, use self.data)
            fit: Whether to fit the data
            **kwargs: Additional arguments for the fit
        """
        # No specific analysis for ResSpec2D
        pass
        
    def display(self, data=None, fit=True, plot_both=True, **kwargs):
        """
        Display the results of the 2D resonator spectroscopy experiment.
        
        Args:
            data: Data to display (if None, use self.data)
            fit: Whether to show the fit
            plot_both: Whether to plot both amplitude and phase
            **kwargs: Additional arguments for the display
        """
        data = self.data if data is None else data
        qubit = self.cfg.expt.qubit[0]
        
        # Create figure with subplots (amplitude and optionally phase)
        if plot_both:
            fig, ax = plt.subplots(2, 1, figsize=(10, 8))
            axes = ax
        else:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            axes = [ax]
        
        # Set title and labels
        fig.suptitle(f"Resonator Spectroscopy 2D Q{qubit}")
        axes[0].set_xlabel(self.xlabel)
        axes[0].set_ylabel("Amplitude (ADC units)")
        
        # Plot amplitude data
        axes[0].plot(data["xpts"], data["amps"], ".-", label="Averaged Data")
        axes[0].legend()
        
        # Plot phase data if requested
        if plot_both:
            axes[1].set_xlabel(self.xlabel)
            axes[1].set_ylabel("Phase (radians)")
            axes[1].plot(data["xpts"][1:-1], data["phases"][1:-1], ".-")
        
        # Finalize and show plot
        plt.tight_layout()
        plt.show()
        
        # Save figure
        self.save_fig(fig)


class ResSpecTime(QickExperiment2DSimple):
    """
    Resonator spectroscopy monitored against lab time.

    Repeatedly runs a 1D ResSpec frequency sweep at the configured readout gain
    and stacks the traces against wall-clock time, producing a map of

        x = elapsed lab time,  y = readout frequency,  z = |S21| (ADC units).

    Useful for watching the resonator drift, jump, or respond to something
    changing in the fridge over minutes to hours.

    Parameters
    ----------
    - 'expts_count': maximum number of frequency sweeps to take
    - 'row_delay': wall-clock seconds to idle between sweeps (0 = back to back)
    - 'max_time': stop once this many hours have elapsed (None = take all rows)
    Plus every ResSpec parameter ('span', 'expts', 'gain', 'length', 'reps', ...).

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
        style="fine",
        check_params=True,
    ):
        """
        Initialize the resonator-vs-time experiment.

        Args:
            cfg_dict: Configuration dictionary
            prefix: Prefix for data files
            progress: Whether to show progress bar
            qi: Qubit index
            go: Whether to run the experiment immediately
            live_plot: Whether to update the heatmap during acquisition
            params: Additional parameters to override defaults
            style: Inner sweep style ('coarse' or 'fine')
        """
        if not prefix:
            prefix = generate_filename('2d', qi, style=style, extra='time')

        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi, live_plot=live_plot)

        # Outer (time) sweep defaults; inner frequency sweep defaults come from ResSpec
        params_def = {
            "expts_count": 100,   # Maximum number of frequency sweeps
            "row_delay": 0.0,     # Seconds to idle between sweeps
            "max_time": None,     # Hours; None means run all expts_count rows
            "count": 0,           # Row index, set per row during acquisition
        }
        params = {**params_def, **params}

        # Build the inner 1D experiment but don't run it
        self.expt = ResSpec(cfg_dict, qi=qi, go=False, style=style, params=params,
                            check_params=check_params)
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

    def analyze(self, data=None, fit=True, hanger=True, verbose=False, **kwargs):
        """
        Fit each time slice to track the resonator frequency and linewidth vs time.

        Args:
            data: Data to analyze (if None, use self.data)
            fit: Whether to fit each row (False just records the amplitude minimum)
            hanger: Whether to use the hanger model (True) or Lorentzian (False)
            verbose: Whether to print per-row fit failures

        Returns:
            Analyzed data with 'f0', 'kappa', 'r2', 'fit_ok' and 'fmin' vs time
        """
        if data is None:
            data = self.data

        # LO-corrected frequency axis
        super().get_freq(fit=False)
        data["freq"] = self.data["freq"]
        data["freq_offset"] = self.data["freq_offset"]

        x = data["freq"][1:-1]
        Y = data["amps"]
        N = Y.shape[0]

        f0 = np.full(N, np.nan)
        kappa = np.full(N, np.nan)
        r2 = np.full(N, np.nan)
        fmin = np.full(N, np.nan)
        ok = np.zeros(N, dtype=bool)

        fitfunc = fitter.hangerS21func_sloped if hanger else fitter.lorfunc
        do_fit = fitter.fithanger if hanger else fitter.fitlor

        for j in range(N):
            ys = Y[j][1:-1]
            fmin[j] = x[np.argmin(ys)]

            if not fit:
                continue

            try:
                p, pcov, pinit = do_fit(x, ys)
                if hanger:
                    f0[j], Qi, Qe, phi, scale, slope = p
                    kappa[j] = f0[j] * (1.0 / Qi + 1.0 / Qe) * 1e-4
                else:
                    A0, A1, f0[j], kappa[j] = p
                r2[j] = fitter.get_r2(x, ys, fitfunc, p)
                ok[j] = True
            except Exception as e:
                if verbose:
                    print(f"[fit row {j}] failed: {e}")

        data["f0"] = f0
        data["kappa"] = kappa
        data["r2"] = r2
        data["fit_ok"] = ok
        data["fmin"] = fmin

        # Drift summary over the run
        track = f0 if np.any(ok) else fmin
        good = np.isfinite(track)
        if np.any(good):
            data["drift"] = np.nanmax(track[good]) - np.nanmin(track[good])
            data["f0_mean"] = np.nanmean(track[good])
            data["f0_std"] = np.nanstd(track[good])
            if verbose:
                print(f"Mean f0: {data['f0_mean']:.4f} MHz")
                print(f"Std f0:  {1e3*data['f0_std']:.1f} kHz")
                print(f"Drift:   {1e3*data['drift']:.1f} kHz peak-to-peak")

        self.data = data
        return data

    def display(self, data=None, fit=True, normalize=False, track="fit", ax=None, **kwargs):
        """
        Show the amplitude map with lab time on x and readout frequency on y.

        Args:
            data: Data to display (if None, use self.data)
            fit: Whether to overlay the tracked resonator frequency
            normalize: Whether to divide each time slice by its median amplitude
            track: Which trace to overlay, 'fit' (fitted f0) or 'min' (amplitude minimum)
            ax: Matplotlib axis to plot on
        """
        data = self.data if data is None else data

        t, tlabel = self._time_axis(data["time"])
        f = data["freq"] if "freq" in data else data["xpts"]

        amps = copy.deepcopy(data["amps"])
        if normalize:
            for i in range(len(amps)):
                amps[i, :] = amps[i, :] / np.median(amps[i, :])
        clabel = "Normalized |S21|" if normalize else "|S21| (ADC units)"

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(1, 1, figsize=(10, 7))

        # amps is (n_time, n_freq); transpose so frequency runs up the y axis
        pcm = ax.pcolormesh(t, f, amps.T, shading="auto", cmap="viridis", rasterized=True)
        plt.colorbar(pcm, ax=ax, label=clabel)
        ax.set_xlabel(tlabel)
        ax.set_ylabel(XLABEL)

        if fit:
            trace = data.get("f0") if track == "fit" else data.get("fmin")
            if trace is not None:
                mask = np.isfinite(trace)
                if track == "fit":
                    mask &= np.asarray(data.get("fit_ok", np.isfinite(trace)))
                if np.any(mask):
                    ax.plot(t[mask], trace[mask], "r.-", lw=1, ms=3, zorder=5,
                            label="Fitted $f_0$" if track == "fit" else "Amplitude minimum")
                    ax.legend()

        ax.tick_params(top=True, bottom=True, right=True)

        if created_fig:
            plt.tight_layout()
            plt.show()
            super().save_fig(fig)
            super().save_config()


def get_homophase(params):
    """
    Calculate a list of frequencies that gives equal phase spacing around a resonance.
    
    This function generates a non-linear frequency spacing that results in equal phase
    steps when measuring a resonator. This is useful for phase-sensitive measurements
    where you want uniform phase coverage.
    
    Parameters:
        params (dict): A dictionary containing the following keys:
            - "expts" (int): Number of points in the frequency list.
            - "span" (float): Frequency span in MHz.
            - "kappa" (float): Resonator linewidth in MHz.
            - "center" (float): Center frequency in MHz.
            
    Returns:
        numpy.ndarray: An array containing the calculated frequency list with equal phase spacing.
    """
    nlin = 3
    kappa_inc = 1.1

    N = params["expts"] - nlin * 2
    df = params["span"]
    w = df / params["kappa"] * kappa_inc
    at = np.arctan(2 * w / (1 - w**2)) + np.pi
    R = w / np.tan(at / 2)
    fr = params["center"]
    n = np.arange(N) - N / 2 + 1 / 2
    flist = fr + R * df / (2 * w) * np.tan(n / (N - 1) * at)
    flist_lin = (
        -np.arange(nlin, 0, -1) * df / N * 3
        + params["center"]
        - params["span"] / 2
    )
    flist_linp = (
        np.arange(1, nlin + 1) * df / N * 3 + params["center"] + params["span"] / 2
    )
    flist = np.concatenate([flist_lin, flist, flist_linp])
    return flist

class ResSpecFlux(QickExperiment2DSimple):
    """
    2D resonator spectroscopy: readout frequency (X) × DC bias (Y).

    For each DC bias setpoint, run a 1D resonator spectroscopic sweep (ResSpec)
    and stack the rows into a 2D map.

    The bias comes from the RF-board DC output by default. Pass ``bias_source`` to
    use another source, e.g. ``helpers.yoko.YokoBias(yoko)`` for a Yokogawa current
    source; dc_start/dc_stop are then in that source's unit (mA for the Yoko). A
    bias source has ``get()``, ``set(value)`` (each sweep point), ``ramp(value)``
    (before the sweep), and ``unit``, ``label``, ``name`` attributes.

    Params (merge with ResSpec defaults):
      # Inner 1D (ResSpec) keys: span, expts, reps, gain, length, etc.
      # Outer DC sweep:
      - 'dc_start': start of DC sweep (V on the RF board, the source's unit otherwise)
      - 'dc_stop': end of DC sweep
      - 'expts_dc' (# rows)
      - 'bias_chan' (int): RF-board DC channel (default: hw.soc.dacs.flux.dc_ch[qi]);
        not used with bias_source
      - 'dc_settle' (s): time.sleep after setting bias (optional)
      - 'dc_verify_print' (bool): print set/readback line per row (optional)
      - 'ramp_step' (V), 'ramp_delay' (s): RF board only; before the sweep, the bias is
        ramped from its current value to dc_start in steps of at most ramp_step, waiting
        ramp_delay after each (a bias_source ramps with its own settings)
      - 'auto_analyze' (bool): fit each row (hanger) and overlay f0(bias) on the map
    """

    def __init__(
        self,
        cfg_dict,
        prefix="",
        progress=None,
        qi=0,
        go=True,
        live_plot=False,
        params={},
        style="fine",
        display=True,
        check_params=True,
        bias_source=None,
    ):
        # File prefix
        if not prefix:
            prefix = generate_filename('spec', qi, style=style, extra='flux')

        super().__init__(cfg_dict=cfg_dict, prefix=prefix, progress=progress, qi=qi, live_plot=live_plot)

        # ---- defaults for inner 1D (ResSpec) and outer DC sweep ----
        inner_defaults = {
            "qubit": [qi],
            "length": self.cfg.device.readout.readout_length[qi],
            "gain": self.cfg.device.readout.gain[qi],
            "reps": self.reps,            # inherit your experiment's default
            "final_delay": 5,
            "pulse_e": False,
            "pulse_f": False,
        }
        # pick a reasonable freq window around current resonator freq
        if style == "coarse":
            inner_defaults.update({"center": self.cfg.device.readout.frequency[qi], "span": 50, "expts": 1000})
        elif style == "fine":
            inner_defaults.update({"center": self.cfg.device.readout.frequency[qi], "span": 5, "expts": 220})
        else:
            inner_defaults.update({"center": self.cfg.device.readout.frequency[qi], "span": 15, "expts": 300})

        dc_defaults = {
            "dc_start": 0.0,
            "dc_stop":  0.40,
            "expts_dc":  41,
            "dc_settle": 0.0,
            "dc_verify_print": False,
            "ramp_step": 0.01,     # V: largest step when ramping to dc_start before the sweep
            "ramp_delay": 0.05,    # s: wait after each ramp step
            "auto_analyze": True,
        }
        # RF-board DC channel comes from the config unless given; raises if the qubit has
        # no DC line. Not needed when another bias source is used.
        if bias_source is None and "bias_chan" not in params:
            dc_defaults["bias_chan"] = rfboard.dc_flux_ch(self.cfg, qi)

        # Merge user params
        p = {**inner_defaults, **dc_defaults, **params}

        # calculate 'start' from 'center' for inner sweep
        if "center" in p:
            p["start"] = p["center"] - p["span"] / 2.0

        # Build inner 1D experiment but don't run yet
        self.expt = ResSpec(cfg_dict, qi=qi, go=False, style=style, params=p, check_params=check_params)

        # keep outer config synced with inner
        self.cfg.expt = {**self.expt.cfg.expt, **p}

        # Record which source sets the bias, and its unit, with the data
        self.bias_source = bias_source
        if bias_source is not None:
            self.cfg.expt["bias_source"] = bias_source.name
            self.cfg.expt["bias_unit"] = bias_source.unit
            self.cfg.expt["bias_label"] = bias_source.label
        else:
            self.cfg.expt["bias_source"] = f"rfboard ch {self.cfg.expt.bias_chan}"
            self.cfg.expt["bias_unit"] = rfboard.RFBoardBias.unit
            self.cfg.expt["bias_label"] = rfboard.RFBoardBias.label

        # axis labels
        self.xlabel = XLABEL
        self.ylabel = self.cfg.expt.bias_label

        if go:
            self.run(progress=progress, analyze=self.cfg.expt.auto_analyze, display=display, save=True)

    def acquire(self, progress=False):
        import time
        try:
            from tqdm import tqdm
        except Exception:
            tqdm = lambda x, disable=False: x  # fallback no-op

        # Build DC vector
        dcpts = np.linspace(self.cfg.expt.dc_start, self.cfg.expt.dc_stop, int(self.cfg.expt.expts_dc))

        # Containers: we’ll append rows from the inner ResSpec.acquire()
        data = {}
        data["time"] = []
        yvals = np.arange(len(dcpts))

        # Bias source: the one passed in, else the RF-board DC output
        if self.bias_source is not None:
            bias = self.bias_source
        else:
            bias = rfboard.RFBoardBias(self.im[self.cfg.aliases.soc], int(self.cfg.expt["bias_chan"]),
                                       step=self.cfg.expt.ramp_step, delay=self.cfg.expt.ramp_delay)

        # Ramp gradually from wherever the bias is to the first point
        bias.ramp(float(dcpts[0]))

        for i in tqdm(yvals, disable=not progress):
            dc_val = float(dcpts[i])

            # 1) set DC bias
            bias.set(dc_val)
            if self.cfg.expt.dc_settle > 0:
                time.sleep(self.cfg.expt.dc_settle)
            if self.cfg.expt.dc_verify_print:
                print(f"[{bias.name}] set {dc_val:.6f} {bias.unit}, read {bias.get():.6f} {bias.unit}")

            # 2) update inner expt’s cfg (record the dc in metadata)
            self.expt.cfg.expt["dc"] = dc_val

            # 3) run the inner 1D ResSpec and append rows
            row = self.expt.acquire(progress=False)
            for k, v in row.items():
                if i == 0:
                    data[k] = []
                data[k].append(v)
            data["time"].append(time.time())

            # optional autosave from base if enabled elsewhere
            if getattr(self, "save_interim", False):
                super().save_data(data=data)

        # y-axis bookkeeping: use physical DC values
        data["ypts"] = dcpts
        data["dc_pts"] = dcpts

        # x-axis: take the first row’s frequency axis
        data["xpts"] = data["xpts"][0]  # ResSpec writes 'xpts' already
        if "freq" in data:                     
            data["freq"] = data["freq"][0]     

        # convert lists to numpy arrays
        for k in list(data.keys()):
            data[k] = np.array(data[k])
        # stack 2D arrays properly for standard fields
        # (most fields already come as arrays per-row from ResSpec)
        self.data = data
        return data

    def analyze(self, data=None, fit=True, hanger=True, prom=20, verbose=False, **kwargs):
        """
        Row-by-row fit of each frequency sweep vs DC bias.
        Stores f0, Qi, Qe, kappa, r2, success flags, and a simple argmin fmin.
        """
        if data is None:
            data = self.data

        # frequency axis for the inner sweep (already MHz)
        x = data["xpts"]
        # use I/Q amplitude by default
        Y = data["amps"]  # shape: (N_bias, N_freq)

        # containers
        N = len(data["ypts"])
        f0     = np.full(N, np.nan)
        Qi     = np.full(N, np.nan)
        Qe     = np.full(N, np.nan)
        kappa  = np.full(N, np.nan)
        r2     = np.full(N, np.nan)
        ok     = np.zeros(N, dtype=bool)
        fmin   = np.full(N, np.nan)

        # 1D helpers
        fitfunc   = fitter.hangerS21func_sloped if hanger else fitter.lorfunc
        do_fit    = fitter.fithanger            if hanger else fitter.fitlor

        # fit each bias row
        for j in range(N):
            y = Y[j]
            # avoid the first/last guard points if you used them
            xs = x[1:-1]
            ys = y[1:-1]

            # simple estimate from minimum
            try:
                fmin[j] = xs[np.argmin(ys)]
            except Exception:
                fmin[j] = np.nan

            if not fit:
                continue

            try:
                if hanger:
                    p, pcov, pinit = do_fit(xs, ys)
                    f0[j], Qi[j], Qe[j], phi, scale, slope = p
                    # linewidth (MHz)
                    kappa[j] = f0[j] * (1.0/Qi[j] + 1.0/Qe[j]) * 1e-4
                    r2[j] = fitter.get_r2(xs, ys, fitfunc, p)
                    ok[j] = True
                else:
                    # Lorentzian: [A0, A1, f0, gamma]
                    p = do_fit(xs, ys, fitparams=None)
                    A0, A1, f0j, gam = p
                    f0[j] = f0j
                    # approximate kappa from width parameter if desired
                    kappa[j] = gam
                    r2[j] = fitter.get_r2(xs, ys, fitfunc, p)
                    ok[j] = True
            except Exception as e:
                if verbose:
                    print(f"[fit row {j}] failed: {e}")
                ok[j] = False

        # store results back into data
        data["f0"]     = f0
        data["Qi"]     = Qi
        data["Qe"]     = Qe
        data["kappa"]  = kappa
        data["r2"]     = r2
        data["fit_ok"] = ok
        data["fmin"]   = fmin

        self.data = data
        return data


    def display(self, data=None, fit=True, plot_both=False, ax=None, **kwargs):
        """
        Show 2D amplitude map (freq vs DC bias) and overlay fitted f0(bias) if available.
        """

        d = self.data if data is None else data

        # Basic sanity for shapes
        x = np.asarray(d["xpts"])           # freq axis, shape (Nx,)
        y = np.asarray(d["ypts"])           # bias axis, shape (Ny,)
        A = np.asarray(d["amps"])           # shape (Ny, Nx)

        # Build figure/axes
        created_fig = False
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 7))
            created_fig = True
        ax.set_title(f"Resonator Spectroscopy vs DC Bias  (Q{self.cfg.expt.qubit[0]})")

        # 2D colormap
        pcm = ax.pcolormesh(x, y, A, shading="auto", cmap="viridis", rasterized=True)
        cb = plt.colorbar(pcm, ax=ax, label="Amplitude (ADC units)")
        ax.set_xlabel("Readout Frequency (MHz)")
        ax.set_ylabel(self.cfg.expt.bias_label)

        # ---- Overlay fitted f0(bias) if present ----
        if fit and ("f0" in d):
            f0 = np.asarray(d["f0"])  # expected shape (Ny,)
            # Optional boolean mask from analyze(); otherwise treat all as good
            fit_ok = np.asarray(d.get("fit_ok", np.isfinite(f0)))
            mask = np.isfinite(f0) & fit_ok

            if np.any(mask):
                ax.plot(f0[mask], y[mask], "r.-", lw=2, ms=5, zorder=5, label="Fitted $f_0$")
                ax.legend()
            else:
                # Nothing valid to draw
                pass

        if created_fig:
            plt.tight_layout()
            plt.show()
            try:
                super().save_fig(fig)
            except Exception:
                pass
