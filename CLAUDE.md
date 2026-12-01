# CLAUDE.md

## Running experiments from scripts

### Connecting to hardware
The RFSoC is accessed via Pyro4 proxies through a nameserver. The nameserver must
be running on this PC first (run `start_nameserver.bat` or `python nameserver.py`).

```python
from qick import QickConfig
from slab_qick_calib.exp_handling.instrumentmanager import InstrumentManager
from slab_qick_calib.helpers import config, rfboard

cfg_path = 'configs/sample_50_rfboard.yml'   # relative to repo root
auto_cfg = config.load(cfg_path)

# Port 8888 is required — the nameserver listens there, not the default 9090
im = InstrumentManager(ns_address=auto_cfg['aliases']['ip'], port=8888)
soc = im[auto_cfg['aliases']['soc']]
soccfg = QickConfig(soc.get_cfg())

cfg_dict = {'soc': soccfg, 'expt_path': r'C:\_Data\sample_50_new',
            'cfg_file': cfg_path, 'im': im}
```

### Activating a qubit
Before running experiments, activate the qubit's RF settings (attenuators, filters, DC bias):
```python
qi = 2
auto_cfg = rfboard.activate_qubit_rf(qi, soc, auto_cfg, cfg_file=cfg_path)
# Set DC flux bias if needed
soc.rfb_set_bias(auto_cfg['hw']['soc']['dacs']['flux']['dc_ch'][qi], 0.0)
```
`rfb_set_bias` steps the voltage instantly, and DC sweeps (`QubitSpecFlux`, `ResSpecFlux`) leave the last
value applied. To bring a line back gradually from wherever it is: `rfboard.ramp_qubit_dc_bias(qi, soc, auto_cfg,
target=0.0, step=0.01, delay=0.05)` (by qubit), or `rfboard.ramp_dc_bias(soc, ch, ...)` (by channel).

### Flux bias from a Yokogawa GS200
The RF-board DC outputs can't supply enough current for some flux lines; `helpers/yoko.py` drives a GS200
(SCPI over TCP port 7655) in current mode (mA) or voltage mode (V). `ResSpecFlux` and `QubitSpecFlux` take it
as `bias_source`, and then `dc_start`/`dc_stop` (and the fitted sweet spot / `dc_quad_*`, with the unit recorded
in `hw.soc.dacs.flux.dc_bias_unit`) are in that unit. Every Yoko move is ramped at the given speed:
```python
from slab_qick_calib.helpers.yoko import connect_yoko, ramp_current_mA, YokoBias
dcflux = connect_yoko(address='10.108.30.37'); dcflux.set_output(True)
rflux = meas.ResSpecFlux(cfg_dict, qi=qi, bias_source=YokoBias(dcflux, ramp_speed_mA_per_s=0.01),
                         params={'dc_start': -1, 'dc_stop': 1, 'expts_dc': 41})
qflux = meas.QubitSpecFlux(cfg_dict, qi=qi, bias_source=YokoBias(dcflux, ramp_speed_mA_per_s=0.01),
                           params={'dc_start': -1, 'dc_stop': 1, 'expts_dc': 41, 'recenter_res': True})
ramp_current_mA(dcflux, 0.0, ramp_speed_mA_per_s=0.01)
```
Voltage mode: `connect_yoko(..., mode='voltage', current_limit_mA=...)` (or `dcflux.set_mode('voltage')` with the
output off), `YokoVoltageBias(dcflux, ramp_speed_V_per_s=...)`, and `ramp_voltage_V(dcflux, 0.0)`.

### Running an experiment
All experiment classes take `cfg_dict` and follow the same pattern:
```python
import slab_qick_calib.experiments as meas

# go=True runs acquire+analyze+display immediately
expt = meas.QubitSpec(cfg_dict, qi=2, style="medium", params={...})

# Or go=False for manual control:
expt = meas.QubitSpec(cfg_dict, qi=2, style="medium", go=False, params={...})
data = expt.acquire(progress=True)
data = expt.analyze(data=data)
expt.display()
expt.save_data(data=data)
```

### Non-interactive scripts (no Jupyter)
- Use `matplotlib.use('Agg')` before any imports to prevent `plt.show()` from blocking
- Use `go=False` and call `acquire`/`analyze` manually, skip `display()`
- Save plots with `fig.savefig()` instead of showing them
- The `display()` method on experiments calls `plt.show()` internally and will hang

### Key config values (sample_50_rfboard.yml)
- `aliases.ip`: nameserver IP (10.108.30.23)
- `aliases.soc`: Pyro name of the board (bf1_soc)
- `hw.soc.dacs.flux.ch[qi]`: fast flux DAC channel per qubit
- `hw.soc.dacs.flux.dc_ch[qi]`: DC bias channel per qubit
- `hw.soc.dacs.flux.fast_enabled[qi]` / `dc_enabled[qi]`: whether the qubit has a fast-flux / DC bias line
  (a missing flag counts as present). Get channels with `rfboard.fast_flux_ch(cfg, qi)` /
  `rfboard.dc_flux_ch(cfg, qi)`, which raise if the line is disabled; `activate_qubit_rf` only sets DC bias when `dc_enabled`.
- `hw.soc.dacs.flux.quad_a/b/c[qi]`: qubit freq vs fast-flux gain, f = a·g² + b·g + c (from `QubitSpecFastFlux.update()`)
- `hw.soc.dacs.flux.dc_quad_a/b/c[qi]`: qubit freq vs DC bias, f = a·V² + b·V + c, plus `device.qubit.sweet_spot_dc`
  (from `QubitSpecFlux.update()`; `fit_model='transmon'` also writes `dc_transmon_*` with period/offset in V)
- `hw.soc.dacs.flux.type[qi]`: generator type ('int' = interpolated, 'full' = full-speed)
- Qubit drive on an int4 generator (bf1_soc gens 5-15, 6.88 GS/s, Nyquist 3.44 GHz): `drive_mixer_kwargs` in
  `qick_program.py` puts the digital mixer at `hw.soc.dacs.qubit.mixer_freq[qi]` if set, else at `f_ge`; pulses must
  stay within ±860 MHz of it (qick raises otherwise). Qubits above 3.44 GHz need `dacs.qubit.nyquist: 2` and a filter
  for the image at 6881 − f. Readouts at 6.6–7.0 GHz must stay on the 9.58 GS/s gens 0-3.
- `device.qubit.f_ge[qi]`, `device.qubit.sweet_spot_ac[qi]`: qubit params

### Generator info at runtime
```python
gen_cfg = soccfg['gens'][ch]
gen_cfg['type']           # e.g. 'axis_sg_int4_v2'
gen_cfg['f_fabric']       # envelope sample rate in MHz (430.08 for int gens)
gen_cfg['samps_per_clk']  # 1 for int, 16 for full-speed
gen_cfg['maxlen']          # max envelope samples (8192 or 16384)
soccfg.get_maxv(ch)       # max int16 value with safety margin
```

## Experiment code style
- All experiment parameter defaults must be declared in `params_def` in the Experiment `__init__`, not buried as `.get()` fallbacks elsewhere.
- Program classes and `acquire`/`analyze`/`display` methods should use direct attribute access on `cfg.expt` (e.g. `cfg.expt.length`), never `cfg.expt.get("key", default)`. By the time the Program runs, every key it needs must already exist.
- `.get()` on `params` dict (before merge into `cfg.expt`) is fine for pre-init logic. `.get()` on `data` dicts (checking optional analysis results) is also fine.
- Envelope names must be unique per shape within a program. qick fixes a pulse's envelope address when the pulse
  is added but loads only the envelopes still in its table, so re-adding a name leaves earlier pulses playing
  stale memory. `QickProgram.make_pulse` uses `gauss_envelope()` (one name per sigma/length, added once).

## Notebooks
- All notebooks should have autoreload at the top:
```python
%load_ext autoreload
%autoreload 2
```

## Plotting
- Do not add titles to plots. Existing titles in user code should be left as-is.

## Predistorted flux pulses

Flux lines have exponential distortions (reflections, bias-tee droop) characterized by
a step response: `s(t) = α₀ + Σ αᵢ·exp(-t/τᵢ)`. The compensation pipeline is:

### 1. Characterize the step response
Run `QubitSpecFluxSweep` sweeping `flux_lead_time` to measure qubit frequency vs settling time.
Fit with `fit_step_response_flux()` from `analysis/fitting.py` to extract `alpha0`, `alphas`, `taus`.
See `notebooks_analysis/analyze_flux_step_response.ipynb` for a worked example.

### 2. Generate predistorted envelopes (`analysis/flux_filter.py`)
Three functions produce int16 `idata` arrays ready for `prog.add_envelope()`:

- `make_full_predistorted_step(alphas, taus, alpha0, duration_us, fs_mhz)` — all corrections in one envelope
- `make_slow_ramp(alphas, taus, alpha0, duration_us, fs_mhz, tau_threshold_us=0.5)` — only τ > threshold (smooth ramp, good first test)
- `make_fast_correction(alphas, taus, alpha0, fs_mhz, duration_ns=200)` — only τ ≤ threshold (short transient)

Each returns a dict with `idata`, `gain_scale`, `waveform`, `time_us`, `n_samples`.
The `gain_scale` factor is the peak of the predistorted waveform — multiply your nominal flux gain by it to get the QICK pulse gain.

### 3. Use in a QICK program
The int generator (`axis_sg_int4_v2`, `samps_per_clk=1`) plays arb envelopes at `f_fabric` rate
with 4× hardware interpolation, giving ~19 µs max at 8192 samples or ~38 µs at 16384.

```python
fs_mhz = self.soccfg['gens'][flux_ch]['f_fabric']
maxv = self.soccfg.get_maxv(flux_ch)

env = make_slow_ramp(alphas, taus, alpha0, duration_us=total_us, fs_mhz=fs_mhz, maxv=maxv)
self.add_envelope(flux_ch, name="flux_predist", idata=env["idata"])
self.add_pulse(ch=flux_ch, name="flux_pulse", style="arb", envelope="flux_predist",
               freq=0, phase=0, gain=nominal_gain * env["gain_scale"],
               outsel="product")
```

### 4. Ready-made experiment
`experiments/flux/qubit_spec_predistorted.py` provides `QubitSpecPredist`, a drop-in
replacement for `QubitSpec` with predistorted flux. Required params:

```python
QubitSpecPredist(cfg_dict, qi=2, style="medium", params={
    "flux_alphas": [0.0484, -0.131, -1.999],
    "flux_taus": [0.018, 9.077, 12534.6],   # µs
    "flux_alpha0": 1.0969,
    "flux_gain": -0.35,
    "flux_slow_only": True,    # True = only τ > 0.5 µs terms
})
```

### Hardware constraints (ZCU216)
- Int gen ch 9 (qubit 2 flux): `f_fabric=430.08 MHz`, `maxlen=8192` (19 µs max envelope)
- Envelope length must fit in memory: `duration_us * f_fabric < maxlen`
- For longer pulses, use `mode="periodic"` on a const segment or chain multiple pulses
- `maxv_scale=0.9` (prevents interpolation overshoot) — already handled by `soccfg.get_maxv()`

## T1 of the f state

`T1fExperiment` (`experiments/single_qubit/t1_f.py`, passive only) prepares g, e and f, waits, applies a post-rotation
(none / π_ge, optionally π_ef) and keeps every shot. Shots are assigned to g/e/f readout blobs; the shortest-wait points
of each preparation calibrate the assignment matrix per rotation, and the stacked rotations are inverted to P_g, P_e, P_f.
The π_ge rotation separates f from e even where their blobs overlap. Fits give `t1_e`, `t1_f` and the f→e branching
fraction `branch_fe` (from the e population of the f preparation). `scripts/run_t1f_S130_Quad2.py` runs it per qubit
with a fresh T1, an e–f recalibration and `--after-pid` / `--dry-run` options.

## Resonator power sweeps (TLS loss)

- `ResonatorPowerSweep` (`experiments/single_qubit/_resonator_power_sweep_dev.py`, not auto-imported yet: import the
  module by path) ports resonators_complete's VNA `power_sweep_v2`. Phase A is a wide scan (13 linewidths, delay
  free) that locks |Qc|, φ and the delay. Then come an up-probe and −4 dB steps, locked complex DCM fits
  (`analysis/resonator_dcm.py`), averaging from the Cramér–Rao bound for 2 → 2.4 → 3 % Qi errors, and the TLS stop
  rule (`analysis/tls_power_sweep.py`). Params: `center`, `kappa`, `p_in_g1_dbm` (power at the chip for gain 1, from
  a Stark calibration), `span_kappa` (10 = 10 linewidths).
- Ring-up cap: QICK restarts the drive phase with every pulse, so every shot rings the cavity up again. A window
  that opens with the pulse averages the ring-up: 80 µs shots read Qi ≈ 8e5 for 3–4 kHz lines whose true high-power
  Qi is 3–4e7 (bf1_soc, 2026-11-30). Use ResSpec `dwell` (µs of continuous tone before the first window, forces
  `long_pulse`) ≥ 5–6 ring times Ql/(πf). Add `n_windows` (back-to-back windows on the same tone, averaged through
  `QickExperiment.mean_reads`) so the dwell is paid once per shot. The sweep sets both from the last fit.
- The periodic `long_pulse` tone keeps playing after the program ends; `soc.reset_gens()` stops every generator.
- 2–4 kHz lines distort (Kerr) above ~1e5 photons: the fitted Qi runs up and the residual near resonance grows. The
  up-probe drops such points (`up_err_excess`, `up_resid_ratio`). Lines with Qi/|Qc| of 15–25 make the high-power Qi
  sensitive to the locked |Qc| (1 % in |Qc| ≈ 20 % in Qi).
- Put the RF-board ADC filter as a 0.5 GHz bandpass on the line (`adc_filter_bw`): the bypass path loses ~20 dB.
- A PFB readout (bf1_soc ro 2-9, ADC 21, fs 2457.6 MHz) returns S21 complex-conjugated in even Nyquist zones
  (f mod fs > fs/2, e.g. 6144–7372.8 MHz); the dyn readouts don't. The circle then runs backwards and a DCM fit
  lands on a broad dip outside the scan. The sweep conjugates such scans back (`_iq_mirrored`, plus a check of both
  orientations in Phase A) and records `iq_conj` in its lock; the ResSpec files keep the raw IQ.
- Files: `<expt_path>/power_sweep/<stamp>_<f>MHz/` with data/ (S21 per scan as fitted, npz), fits/ (|S21|, phase and IQ
  circle per scan), `fit_results_freq_<f>MHz.csv`, summary.json, config.json, measurement_log.txt and the
  Qi-vs-photon and overlay figures (`analysis/power_sweep_io.py`).
- Analysis per chip: `analysis/power_sweep_analysis.py` driven by
  `samples/notebooks_analysis/analyze_resonator_power_sweep.ipynb` (port of resonators_complete's
  `analyze_resonator_chip.ipynb`). It provides `find_runs`, `load_runs`, `fit_qi` (one or two TLS baths, fit
  window, exclusions), `plot_res_pars` and `plot_all_runs`. `model="auto"` keeps two baths only when both are
  resolved: on the S130 observers they always won on χ² with an unconstrained bath below the lowest photon number.
  A Q_TLS,0 error above 100 % counts as unconstrained (Qi still falling at the lowest power): its curve is drawn,
  but it stays out of the summaries, participation fits and Notion comparison.
  `add_geometry` (gap → centre width, Zr, p_SM, photon numbers × 50/Zr, as resonators_complete), `plot_participation`
  (tan δ_SM), `load_vna_csvs`/`plot_compare` (VNA sweeps) and `load_notion_db`/`plot_notion_compare` (every chip of the
  Notion database, read via the user's resonators_complete checkout in the `resonator` env, cached in
  `samples/notebooks_analysis/notion_cache/`, with Q_TLS,0 extrapolated to the qubit gap, 65 µm by default).

## CPMG and noise spectroscopy

- `T2Experiment(..., params={'experiment_type': 'cpmg', 'num_pi': N, ...})`; N > 10 uses the hardware-loop
  program `T2ProgramASM`. The tProc wave FIFO holds 512 pulses per port and the core outruns the generator, so
  the loop queues every pulse `fifo_lead` µs (default 1.0) ahead and waits for real time after each π pulse.
  Without that throttle anything past ~500 pulses silently loses the final π/2 (readout at the g/e midpoint,
  no fringe at any wait); the `TPROC_CFG[11]` pause bit in `helpers/tproc.py` did not prevent it on bf1_soc.
- The swept delay must step by ≥ 1 tProc cycle (2.33 ns), so `span ≥ 2.33 ns × (expts−1) × 2N`; use fewer
  points (30–40) at large N. The x axis is the wait only; the sequence also contains `N × t_π` of pulses.
  Once that floor sets the step, keep `ramsey_freq ≤ 1/(4 × 2.33 ns × 2N)` (15 kHz at N = 3500): `T2Experiment`
  warns below 4 wait points per fringe period (and for a Ramsey fails the fit status, since the fringe can alias).
- At large N the limit is the time into the sequence, not the pulse count: the first point sits
  `N × (t_π + start/N)` in, and once that is ≳ 2 T1 the fringe is gone. With 160–200 ns π pulses and a 2 t_π gap,
  S130 Quad2 lost the signal past N ≈ 500–2000. Same-area Gaussians at gain ≈ 0.85 (σ 24–35 ns × 4) with
  `start` = 0.25 t_π × N kept a fringe at N = 3500 on every qubit with T1 ≥ 200 µs. Keep `span` fixed (e.g. 3×T2e,
  at least 0.5 T1) rather than chaining it from the previous fit. With π pulses shorter than ~25 ns the first-point
  period also has to clear the loop limit below.
- Past ~2 T1 into the train, π-pulse errors turn relaxed population back into coherence, and the read π/2's phase
  ramp makes that a fringe that never decays (T2 of several ms). Phase-cycle: run `prep_phase` 0 and 180 back to
  back and fit (y_0 − y_180)/2, which keeps only the prepared coherence. `prep_cycle: True` does the pair inside one
  acquisition (innermost two-point `prep_loop`, run B one shot after run A, so minute-scale readout/frequency drift
  cancels): `avgi`/`avgq` hold (A − B)/2, the runs are in `avgi_a`/`avgi_b` (and `_common` = (A + B)/2). Checked
  on bf1_soc 2026-11-10 (Q4, N 100): same amplitude and T2 as separate A/B runs, 25 % less residual scatter.
- Spin locking (`SpinLockExperiment`, `experiments/single_qubit/spin_lock.py`): π/2 – lock along the prepared axis
  (phase +90°, swept length) – π/2 – readout; Γ1ρ = Γ1/2 + π² S_f(f_R) with f_R the lock Rabi frequency
  (`lock_rabi_est`, from the π-pulse area: ~8.6 MHz at gain 1 on S130 Quad2). The lock is a periodic const pulse
  replaced by the second π/2 (one const segment is capped at 2¹⁶ fabric cycles ≈ 107 µs). First run 2026-11-10 on
  S130 Quad2 Q4, f_R 0.02–8 MHz: works; S reads 2.5–3× below CPMG at every frequency (unexplained). Above ~κ the
  result is the small difference 1/T1ρ − 1/2T1, so T1 drift during the sweep (20–40 % on Q4) dominates the error.
- Flat-top π pulses (`pi_ge` type `flat_top` with `length` = flat part, `ramp_sigma`, `ramp_sigma_inc`) work in
  T2/CPMG (the π/2s get the same shape at half gain). On S130 Quad2 (ramps σ 8 ns × 4, 77–92 ns π) they matched the
  Gaussians on Q2–Q4 but halved CPMG T2 on Q5 at N 50–2000 (interleaved check), cause unknown.
- The loop needs ~13 tProc core cycles (60 ns on bf1_soc) per π pulse; with a shorter first-point period
  `t_π + start/N` the core falls behind by the deficit every pulse. Once the lag passes `fifo_lead` the readout goes
  out late, and with active reset (≥ 2 rounds) the first reset readout's trigger is then dropped, which shifts every
  later value of the acquisition by one slot (no fringe at any wait, nothing reported). `T2ProgramASM` budgets 14
  core cycles (65 ns) per pulse and raises if `(N−1)·(65 ns − period)` would exceed 0.8 × `fifo_lead`, naming the
  start to use.
- Prefer passive reset for CPMG noise spectroscopy. With active reset (1 µs final delay) population the g–e reset
  can't remove (|f⟩, from pulse and readout leakage) carries over between shots: lower contrast, a relaxing
  baseline, and a longer-looking T1 (Q3 on S130 Quad2: ~730 µs active vs ~550 µs passive, interleaved).
- `analysis/noise_spectroscopy.py` turns CPMG runs into the frequency-noise spectrum:
  ```python
  from slab_qick_calib.analysis.noise_spectroscopy import cpmg_noise_spectrum, find_cpmg_files
  files = find_cpmg_files(expt_path, qi=5, n_last=12)
  res = cpmg_noise_spectrum(files, method="both", save_path=f"{expt_path}/images/cpmg_spectrum_q5.png")
  ```
  One point per N from the exponential T2: `S_f(N/2T2) = (1/T2 − 1/2T1)/8 / c(α)` in Hz²/Hz (one-sided), with
  the harmonic factor `c(α)` and T1 from the stored config (override with `T1=`; the high-N points are sensitive
  to it). `method="both"` adds stretched-envelope curves per N; `chi_from_spectrum` / `predict_decay` give the
  exact finite-pulse-width filter for forward modelling. Runs with N < 10 are shown hollow (broad filter).
