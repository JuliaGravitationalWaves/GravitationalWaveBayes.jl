# How an analysis works

An analysis has five parts. A run config (TOML) sets each one, and `scripts/run_from_config.jl` connects them:

| step | config section | what happens | library entry points |
|---|---|---|---|
| 1. data | `[event]`, `[[detectors]]` | strain around the trigger is windowed, Fourier transformed and paired with a PSD; or a simulated detector is built from a noise curve | [`build_gwdata`](@ref), [`build_gwdata_multi`](@ref), [`synthetic_gwdata`](@ref) |
| 2. signal (optional) | `[injection]` | a model signal plus Gaussian noise replaces the strain | [`simulate_injection`](@ref), [`optimal_snr`](@ref) |
| 3. model and likelihood | `[model]`, `[likelihood]`, `[calibration]` | the Whittle likelihood of the waveform model, with optional marginalizations | [`PEConfig`](@ref), [`batched_log_likelihood_kernel!`](@ref) |
| 4. prior | `[prior]` | bounds, distance, mass and spin priors | [`GWPrior`](@ref), [`sample_prior`](@ref) |
| 5. sampler | `[sampler]`, `[output]` | SMC, NUTS or parallel tempering over thousands of walkers at once; results written to `[output] dir` | [`smc_sample`](@ref), [`nuts_sample!`](@ref) |

Every likelihood is **batched**: one call evaluates all walkers (or SMC particles), and gradients come from Enzyme
through the same kernels. That is why the samplers move whole populations together, and why a GPU helps most when
there are thousands of walkers.

## The likelihood

For each detector, with data ``d(f)``, one-sided PSD ``S_n(f)`` and template ``h(f;\theta)`` on the grid
``f_k = k/T`` inside ``[f_\mathrm{min}, f_\mathrm{max}]``,

```math
\ln \mathcal{L}(\theta) = -\frac{1}{2}\langle d-h, d-h\rangle ,\qquad
\langle a,b\rangle = 4\,\Delta f\,\mathrm{Re}\sum_k \frac{a^*(f_k)\,b(f_k)}{S_n(f_k)} ,
```

summed over detectors. With `marginalize_phase` the reference phase is integrated out analytically
(``\ln I_0(|\langle d,h\rangle|)``). With `marginalize_distance` the luminosity distance is integrated out by quadrature.
In both cases the marginalized rows are redrawn from their conditional posterior before the chain is written, so the
output is still a joint posterior sample. The [configuration reference](configs.md) lists every option.

## Sampled parameters

All samplers work on the same parameter vector. Aligned-spin models have 11 rows and precessing models
(IMRPhenomXP, IMRPhenomXPHM, SEOBNRv5PHM) have 15. A run that samples the calibration model adds one row per
spline node.

| row | name | units | meaning | default prior range |
|---|---|---|---|---|
| 1 | `mc` | ``M_\odot`` | **detector-frame** chirp mass | 10 – 80 |
| 2 | `q` | – | mass ratio ``m_2/m_1 \le 1`` | 0.125 – 1 |
| 3, 4 | `chi1`, `chi2` | – | spin components along the orbital angular momentum | −1 – 1 |
| 5 | `dL` | **Gpc** | luminosity distance | 0.05 – 4 |
| 6 | `t_c` | s | arrival time relative to `[event] trigger_time` (see below) | −0.1 – 0.1 |
| 7 | `phase` | rad | reference phase | 0 – 2π, periodic |
| 8 | `ra` | rad | right ascension | 0 – 2π, periodic |
| 9 | `sin_dec` | – | sine of the declination | −1 – 1 |
| 10 | `cos_theta_jn` | – | cosine of the inclination | −1 – 1 |
| 11 | `psi` | rad | polarization angle | 0 – π, periodic |
| 12–15 | `chi1x`, `chi1y`, `chi2x`, `chi2y` | – | in-plane spin components (precessing models) | each spin inside the unit ball |
| 16+ | `cal_z1`, … | – | standard-normal calibration node variables (`[calibration] mode = "sample"`) | – |

The default ranges apply when a config has no `[prior]` section. The `[prior]` table overrides `mc`, `q`, `chi1`,
`chi2`, `dL` and `t_c`.

Four of these rows are easy to misread when you analyse the output:

- **Time.** For one detector, `t_c` is the arrival time at that detector. For several, it is the geocentre time by
  default, or the arrival time at the detector named by `[likelihood] time_reference`. With
  `time_ref_frequency = f`, row 6 is no longer the coalescence time: it is the time at which the signal passes
  frequency `f`, plus `time_ref_offset`.
- **Distance** is in Gpc, not Mpc.
- **Masses** are detector-frame. The source-frame posterior needs a cosmology (see the
  [source-frame tutorial](../generated/06_source_frame_cosmology.md)).
- **Spins with `[prior] spins = "isotropic"`.** The spin rows hold an auxiliary coordinate `y` in the unit ball, not
  the spins themselves. Map them with `isotropic_spins!(chi, y, spin_max)` (see
  [Working with results](../generated/03_working_with_results.md)).

## Two ways to run

**Config files.** Use these for real analyses and studies. The driver handles data conditioning, marginalized-row
reconstruction, checkpoints, diagnostics and output files:

```
julia -t 8 --project=. scripts/run_from_config.jl my_run.toml
```

or from a Julia session or notebook:

```julia
include(joinpath(pkgdir(GravitationalWaveBayes), "scripts", "run_from_config.jl"))
main("my_run.toml")
```

**The library.** Use this to evaluate likelihoods and gradients, build custom samplers or embed GravitationalWaveBayes
in other code. [The likelihood and its gradient](../generated/02_likelihood_and_gradients.md) tutorial starts here.
