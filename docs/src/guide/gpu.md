# Running on GPUs

Large analyses are meant to run on NVIDIA GPUs. With thousands of walkers, a GPU evaluates the batched likelihood
and its gradient with one thread per (walker, frequency bin), and the device builds the SEOBNR tables itself.

## Setup

1. Use an environment that has GravitationalWaveBayes **and** CUDA.jl (`Pkg.add("CUDA")`), and check that
   `CUDA.functional()` is `true`.
2. Load CUDA before the run. `scripts/run_from_config.jl` loads it when it is installed. From a notebook,
   run `using CUDA` before `include`-ing the script.
3. Set `device = "cuda"` in `[sampler]`.

```
julia -t 8 --project=<env with CUDA> scripts/run_from_config.jl scripts/configs/gw150914_h1l1_xas_smc4096_cuda.toml
```

Models with a CUDA path: IMRPhenomXAS, IMRPhenomXHM, IMRPhenomXP, IMRPhenomXPHM, SEOBNRv5HM, SEOBNRv5PHM,
SEOBNRv5AlignedSpinF2 and SEOBNRv5IMRAlignedSpinF2. The config files in `scripts/configs/` whose names end in
`_cuda.toml` are complete GPU runs of GW150914, one per model.

## Compile time and the kernel cache

A fresh Julia process compiles the CUDA kernels before the first likelihood call. The Enzyme gradient kernels take
minutes, the SEOBNR ones the longest. Set an on-disk cache to reuse compiled kernels across processes:

```
export GRAVITATIONALWAVEBAYES_KERNEL_CACHE=1        # cache in ~/.cache/gravitationalwavebayes/kernels
# or GRAVITATIONALWAVEBAYES_KERNEL_CACHE=/path/to/dir
```

Entries are keyed per kernel on its code, the dependencies it reaches, the GPU and the toolchain. Editing one function
recompiles only the kernels that reach it. `GRAVITATIONALWAVEBAYES_KERNEL_CACHE_LOG=1` logs hits and misses. The
[README](https://github.com/JuliaGravitationalWaves/GravitationalWaveBayes.jl#gpu-kernel-cache) describes the keys,
the verify mode and `GRAVITATIONALWAVEBAYES_FAST_COMPILE` (shorter cold compiles for development, slightly slower
kernels).

For a study with many runs, such as an injection campaign or a P-P test, run them all in **one** Julia process.
`scripts/pp_test.jl` does this, so the kernels compile once.

## Several GPUs

Each Julia process uses one GPU. Select it with `CUDA_VISIBLE_DEVICES`. For a study, give each GPU its own process
and a disjoint slice of the work. For example, `scripts/pp_test.jl` takes a first-injection index, and processes can
share one output directory:

```
CUDA_VISIBLE_DEVICES=0 julia -t 4 --project=env scripts/pp_test.jl base.toml 50 runs/pp 1 &
CUDA_VISIBLE_DEVICES=1 julia -t 4 --project=env scripts/pp_test.jl base.toml 50 runs/pp 51 &
```

## Precision and memory

The likelihoods run in `Float64`, so GPUs with full-rate double precision (V100, A100, H100) are much faster than
consumer cards. Device memory grows with `nwalkers × frequency bins × detectors`. If a run does not fit, reduce
`nwalkers` or the analysis band (`f_max`, `duration`).
