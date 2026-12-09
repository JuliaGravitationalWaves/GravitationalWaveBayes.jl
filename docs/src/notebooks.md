# Notebooks

The repository's [`notebooks/`](https://github.com/JuliaGravitationalWaves/GravitationalWaveBayes.jl/tree/main/notebooks)
directory has three kinds of notebook.

## Jupyter notebooks: the tutorials

`notebooks/*.ipynb` are the tutorials of this site as Jupyter notebooks: the same code and text, generated from the
same source. Each one starts with a few settings, such as particle count, device and model, so one notebook serves
both a two-minute laptop test and a production GPU run.

| notebook | runs in | what it does |
|---|---|---|
| `01_first_analysis.ipynb` | minutes, CPU | injection into simulated O4 detectors, SMC, corner plot against the truth |
| `02_likelihood_and_gradients.ipynb` | a minute, CPU | builds data, evaluates batched likelihoods and Enzyme gradients by hand |
| `03_working_with_results.ipynb` | seconds | loads any run directory: physical parameters, corner plots, diagnostics, comparing runs |
| `04_injection_studies.ipynb` | minutes (CPU) to hours (GPU) | injection campaign, P-P plot, recovery summary |
| `05_gw150914.ipynb` | minutes, CPU | real GWOSC data: data spectra and PSDs, posterior, evidence, comparison with GWTC-2.1 |
| `06_source_frame_cosmology.ipynb` | seconds | redshift, source-frame masses, cosmological distance prior |
| `07_gpu_production.ipynb` | hours, GPU | production GW150914 analyses with the precessing higher-mode models |

To run them, install an IJulia kernel in your global environment with `using Pkg; Pkg.add("IJulia")`, then open
the notebooks with Jupyter. The first cell activates `notebooks/Project.toml` and installs what it needs. Run
directories are written under `notebooks/runs/`.

The notebooks are generated with `julia --project=docs notebooks/generate.jl`. Do not edit them by hand; edit the
source in `docs/literate/` instead.

## Pluto notebooks: interactive explorers

`notebooks/pluto/` holds reactive [Pluto.jl](https://plutojl.org/) notebooks with sliders:

- **`likelihood_explorer.jl`**: an injected signal in simulated detector noise. Move the masses, spins, distance and
  time, and watch the whitened template, the residual and the log-likelihood respond. It shows what the sampler
  sees.
- **`posterior_explorer.jl`**: point it at any run directory. Choose parameters, derived quantities and a second run
  to overlay, and the corner plot, credible intervals and SMC diagnostics update.

Run them with

```julia
using Pkg; Pkg.activate("notebooks"); Pkg.instantiate()
using Pluto; Pluto.run()
```

and open the file from the Pluto start page. Each notebook activates `notebooks/Project.toml` itself.
