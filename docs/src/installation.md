# Installation

GravitationalWaveBayes.jl needs **Julia 1.13**. Install Julia with
[juliaup](https://github.com/JuliaLang/juliaup) (`juliaup add 1.13`), then add the package from the General registry:

```julia
using Pkg
Pkg.add("GravitationalWaveBayes")
```

This also installs [GravitationalWaveforms.jl](https://github.com/JuliaGravitationalWaves/GravitationalWaveforms.jl)
(the waveform models) and [GravitationalWaveData.jl](https://github.com/JuliaGravitationalWaves/GravitationalWaveData.jl)
(strain I/O, PSDs, detectors). Add those two explicitly if you call them directly, as the tutorials do:

```julia
Pkg.add(["GravitationalWaveData", "GravitationalWaveforms"])
```

## The run scripts

Analyses are usually run with the driver script `scripts/run_from_config.jl`. It ships with the package, so an
installed copy is enough:

```julia
using GravitationalWaveBayes
script = joinpath(pkgdir(GravitationalWaveBayes), "scripts", "run_from_config.jl")
```

For development, or to run the scripts from a shell, clone the repository and instantiate it:

```
git clone https://github.com/JuliaGravitationalWaves/GravitationalWaveBayes.jl
cd GravitationalWaveBayes.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/run_from_config.jl scripts/configs/gw150914_h1_only.toml
```

The scripts are command-line tools, not part of the package API: their options are documented in their headers and in
the [configuration reference](guide/configs.md).

## GPUs (CUDA)

Every model runs on the CPU. The large analyses are meant for NVIDIA GPUs, through the `CUDA.jl` package extension.
Add CUDA.jl to the environment you run from and load it before the run starts:

```julia
Pkg.add("CUDA")
using CUDA
CUDA.functional()   # must be true
```

Then set `device = "cuda"` in the `[sampler]` section of a config. NVIDIA GPUs are the only tested and supported GPUs.
The extension targets CUDA.jl 6.4. See [Running on GPUs](guide/gpu.md) for which models have device paths, memory
and compile times, and the on-disk kernel cache.

## Threads

The CPU paths are multithreaded. Start Julia with threads, e.g. `julia -t auto` or `julia -t 8`. In Jupyter, install
a kernel with threads (`IJulia.installkernel("Julia 8 threads", env=Dict("JULIA_NUM_THREADS" => "8"))`).

## Data

Real-data analyses read GWOSC strain files (HDF5). Download them with
[GravitationalWaveData.jl](https://github.com/JuliaGravitationalWaves/GravitationalWaveData.jl):

```julia
using GravitationalWaveData
h1 = fetch_open_data("H1", 1126256640, 1126260736)   # path of the cached 4096 s GW150914 file
```

Files are cached under `~/.cache/gravitationalwavedata`. The repository's `data/` directory holds the GWTC-2.1
GW150914 PSDs, calibration envelopes and priors, and the O4 design noise curve used for simulated detectors.

## Notebooks

Each tutorial is also a Jupyter notebook in
[`notebooks/`](https://github.com/JuliaGravitationalWaves/GravitationalWaveBayes.jl/tree/main/notebooks), and
`notebooks/pluto/` holds interactive [Pluto](https://plutojl.org/) notebooks. Each notebook has its own environment;
see [Notebooks](notebooks.md).
