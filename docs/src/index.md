```@meta
CurrentModule = GravitationalWaveBayes
```

# GravitationalWaveBayes.jl

```@raw html
<img src="assets/logo.svg" alt="GravitationalWaveBayes.jl logo" width="140" align="right" style="margin-left: 1em">
```

GravitationalWaveBayes.jl estimates the parameters of compact-binary gravitational-wave signals. It runs on GPUs and
is differentiable end to end:

- **Batched likelihoods.** The waveform and the likelihood are fused into KernelAbstractions kernels, so one call
  evaluates thousands of walkers on the CPU or an NVIDIA GPU.
- **Gradients from Enzyme.** Automatic differentiation goes through the same kernels, for gradient-based samplers.
- **Population samplers.** Adaptive tempered SMC (which also returns the evidence), batched NUTS and parallel
  tempering, with normalizing-flow and KDE proposals, exact mode-jump moves and analytic phase and distance
  marginalization.
- **Waveform models:** IMRPhenomD, IMRPhenomXAS, IMRPhenomXHM, IMRPhenomXP, IMRPhenomXPHM, SEOBNRv5HM, SEOBNRv5PHM
  and frequency-domain SEOBNRv5 post-adiabatic models, from
  [GravitationalWaveforms.jl](https://github.com/JuliaGravitationalWaves/GravitationalWaveforms.jl). Detector data
  and I/O come from [GravitationalWaveData.jl](https://github.com/JuliaGravitationalWaves/GravitationalWaveData.jl).
- **The full LVK-style likelihood:** multiple detectors, PE-release PSDs, calibration uncertainty (sampled or
  marginalized), LVK priors (isotropic spins, component-mass cuts, source-frame distance), time references, relative
  binning.

## Quick start

```julia
using Pkg
Pkg.add(["GravitationalWaveBayes", "GravitationalWaveData", "GravitationalWaveforms"])
```

Write a run config (a TOML file; [Your first analysis](generated/01_first_analysis.md) has a complete one), then run it:

```julia
using GravitationalWaveBayes
include(joinpath(pkgdir(GravitationalWaveBayes), "scripts", "run_from_config.jl"))
main("my_run.toml")      # writes chain.jls, smc_summary.txt, ... to [output] dir
```

[Your first analysis](generated/01_first_analysis.md) goes through this step by step and plots the posterior.

## Where to go next

| I want to… | read |
|---|---|
| run my first analysis in a few minutes on a laptop | [Your first analysis](generated/01_first_analysis.md) |
| understand the parameters, units and conventions | [How an analysis works](guide/overview.md) |
| evaluate the likelihood and its gradient myself | [The likelihood and its gradient](generated/02_likelihood_and_gradients.md) |
| load, check and plot results (corner plots, diagnostics, comparisons) | [Working with results](generated/03_working_with_results.md) |
| run injection campaigns and P-P tests | [Injection studies](generated/04_injection_studies.md), [Large studies](guide/studies.md) |
| analyse a real event | [GW150914 on real data](generated/05_gw150914.md) |
| get source-frame masses and redshifts | [Source frame and cosmology](generated/06_source_frame_cosmology.md) |
| run production analyses on a GPU | [Production runs on a GPU](generated/07_gpu_production.md), [Running on GPUs](guide/gpu.md) |
| look up a config option | [Configuration reference](guide/configs.md) |
| pick a sampler and size it | [Choosing a sampler](guide/samplers.md) |

Every tutorial is also a Jupyter notebook, and there are interactive Pluto notebooks for exploring the likelihood
and posteriors: see [Notebooks](notebooks.md).

## Citing

If you use GravitationalWaveBayes.jl in published work, please cite it using
[`CITATION.cff`](https://github.com/JuliaGravitationalWaves/GravitationalWaveBayes.jl/blob/main/CITATION.cff), and
cite the papers behind the waveform models you used.
