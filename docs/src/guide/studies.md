# Large studies

A study is many runs: injections across a population, a P-P (simulation-based calibration) test, every event of a
catalogue, or one event under several models or seeds. The same configs and scripts serve a laptop test and a
multi-GPU campaign. Only the sizes change.

## Plan by size

| scale | example | where | settings |
|---|---|---|---|
| smoke test | 2–4 injections, toy sampler | laptop CPU, minutes | `nwalkers = 128`, short mutations, `f_max = 512` |
| pilot | 20–50 injections or a few events | one GPU, hours | production sampler, fewer particles |
| production | 100+ injections, a catalogue | one or more GPUs, a day or more | production configs from `scripts/configs/*_cuda.toml` |

Test the exact config at smoke-test size on a CPU first: change `nwalkers`, `smc_max_mutate` and `device`. A wrong
prior, time frame or detector list costs minutes to find there, and hours on a GPU.

## Injection campaigns and P-P tests

`scripts/pp_test.jl` draws `N` truths from a base config's `[prior]`, simulates each in Gaussian noise (real-data
PSDs or `asd_file` noise curves), runs the config's sampler and appends the truth's posterior percentile for every
parameter to a CSV:

```
julia -t 8 --project=. scripts/pp_test.jl scripts/configs/pp_smoke_xphm_cpu.toml 4 runs/pp_smoke
julia scripts/pp_summary.jl runs/pp_smoke/pp_results*.csv       # KS p-value per parameter + combined
```

- The run is **restartable**: rerunning the same command skips injections that are already done.
- **Parallel:** processes with different `first_index` values can share an output directory, each writing
  `pp_results_<first_index>.csv`. `pp_summary.jl` pools them.
- `keep_chains = 1` (fifth argument) keeps each injection's full run directory, for corner plots of single injections.
- The CSV also records derived `chi_eff`/`chi_p` percentiles, prior-tail masses and a TARP coverage value. A plain
  1-D P-P test can miss a posterior that under-weights a small correlated region, and these columns catch that.

[Injection studies](../generated/04_injection_studies.md) runs a small campaign end to end and draws the P-P plot.
`scripts/configs/pp_o4_xphm.toml` and `pp_o4_seobnrv5phm.toml` are the production P-P configs at O4 sensitivity.

## Many events

Write one config per event: copy one and change `[event] trigger_time`, the `[[detectors]]` strain files, the
`[prior]` bounds and `[output] dir`. Then loop in a single Julia process, so the kernels compile only once:

```julia
include(joinpath(pkgdir(GravitationalWaveBayes), "scripts", "run_from_config.jl"))
for cfg in readdir("configs/catalogue"; join=true)
    endswith(cfg, ".toml") || continue
    isfile(joinpath(TOML.parsefile(cfg)["output"]["dir"], "chain.jls")) && continue   # done already
    main(cfg)
end
```

Checking for `chain.jls` makes the loop restartable. Do not run two runs with the same `[output] dir`.

## Seeds, models and reproducibility

- `config_used.toml` is copied into every run directory. Keep the run directories and you can reproduce every
  number.
- Fix `[sampler] seed` and `[injection] seed` for repeatable runs. To estimate the run-to-run scatter of `logZ` and
  of the marginals, repeat a run with several seeds.
- Bayes factors between models come from the SMC `logZ` values in `smc_summary.txt`. Compare runs on identical data,
  priors and likelihood options.

## Long runs

- NUTS runs checkpoint every draw. Rerun with `sampler.resume = true` to continue.
- Launch GPU jobs detached (`nohup`, `tmux`) and write logs next to the run directory. The driver prints one line per
  SMC stage, with β and `logZ`.
- Budget from a pilot run: SMC wall time is roughly proportional to `nwalkers` once the GPU is saturated, and the
  number of stages grows slowly with SNR.
