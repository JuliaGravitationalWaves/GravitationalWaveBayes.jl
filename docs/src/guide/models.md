# Waveform models

The waveforms come from [GravitationalWaveforms.jl](https://github.com/JuliaGravitationalWaves/GravitationalWaveforms.jl),
whose documentation describes their physics and conventions. In a config, choose the model with `[model] name`.

| `[model] name` | family | rows | content | CUDA path |
|---|---|---|---|---|
| `IMRPhenomD` | phenomenological | 11 | (2,2), aligned spins | – |
| `IMRPhenomXAS` | phenomenological | 11 | (2,2), aligned spins | yes |
| `IMRPhenomXHM` | phenomenological | 11 | higher modes, aligned spins | yes |
| `IMRPhenomXP` | phenomenological | 15 | (2,2) twisted up, precessing | yes |
| `IMRPhenomXPHM` | phenomenological | 15 | higher modes, precessing (`prec_version = 223` MSA, the LAL default, or `102` NNLO) | yes |
| `SEOBNRv5HM` | effective one body | 11 | higher modes, aligned spins | yes |
| `SEOBNRv5PHM` | effective one body | 15 | higher modes, precessing | yes |
| `SEOBNRv5AlignedSpinF2` | EOB post-adiabatic + SPA | 11 | (2,2) inspiral only (table ends at r = 10 M) | yes |
| `SEOBNRv5IMRAlignedSpinF2` | EOB post-adiabatic + SPA | 11 | (2,2) inspiral, plunge and SEOBNRv5 merger-ringdown | yes |
| `AlignedSpinPNHamF2` | post-Newtonian | 11 | (2,2) inspiral | – |

All models also run on the CPU.

## Which options go with which model

| feature | models |
|---|---|
| `marginalize_phase` | dominant-mode, non-precessing models (not the higher-mode or precessing ones) |
| `marginalize_distance`, `time_reference`, `time_ref_frequency` | all models except `AlignedSpinPNHamF2` |
| `phase_ref_frequency` | SEOBNRv5PHM, SEOBNRv5HM, and IMRPhenomXHM on the CUDA path |
| `fmax_taper` | `SEOBNRv5AlignedSpinF2`, `SEOBNRv5IMRAlignedSpinF2` |
| `[calibration]`, `mode = "sample"` or `"marginalize"` | IMRPhenomXPHM, SEOBNRv5PHM, with SMC on CUDA |
| `[injection]` in a config | `SEOBNRv5AlignedSpinF2`, `SEOBNRv5IMRAlignedSpinF2`, SEOBNRv5PHM |
| P-P tests (`scripts/pp_test.jl`) | the two PA-F2 models, IMRPhenomXP, IMRPhenomXPHM, SEOBNRv5PHM |
| relative binning (`sampler.relative_binning`) | IMRPhenomXAS (CPU and CUDA), IMRPhenomXHM (CPU); NUTS only |

If a combination is not supported, the run stops with an `ArgumentError` naming the option. It does not silently
ignore it.

## Choosing a model

- **Getting started, tests, large injection campaigns:** `IMRPhenomXAS`. It is cheap on CPU and GPU and supports
  every likelihood option.
- **Aligned spins with higher modes:** `IMRPhenomXHM`, or `SEOBNRv5HM` when you want an EOB model.
- **Full precessing analyses of real events:** `IMRPhenomXPHM` or `SEOBNRv5PHM` on a GPU. On a CPU these are
  slow; run them at small size only, to test a config.
- **EOB injections:** `SEOBNRv5IMRAlignedSpinF2`. It is a fast frequency-domain EOB model, and `[injection]`
  supports it.
