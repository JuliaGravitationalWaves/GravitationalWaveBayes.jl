# Choosing a sampler

The package has three samplers. All of them move a whole population of walkers with one batched likelihood (and
gradient) call per step, on the CPU or a GPU. You choose one with the `[sampler]` section of a config.

| sampler | config | output | evidence | use it for |
|---|---|---|---|---|
| **adaptive tempered SMC** | `type = "nuts"`, `method = "smc"` | `nwalkers × smc_nfinal` posterior draws | yes, `logZ` | production analyses, injections, P-P tests, model comparison |
| **NUTS** (independent walkers) | `type = "nuts"` | `nwalkers` chains of `nsteps` draws, with warmup | no | short local runs from a good start, gradient checks |
| **parallel tempering** | `type = "pt"`, or `type = "nuts"` with `pt_ntemps > 1` | the β = 1 chain | no | comparisons, multimodal toy problems |

**Start with SMC.** It starts from the prior, so it needs no initial guess. It anneals through
``\pi_\beta \propto \text{prior}\times\mathcal{L}^\beta`` with a β ladder it chooses itself, and it returns the
evidence as a by-product. Each of the `nwalkers` particles is then a chain started in equilibrium, so every recorded
draw is kept and there is no burn-in to remove.

## SMC in practice

The SMC keys are `sampler.smc_<name>`, forwarded as keyword `<name>` to [`smc_sample`](@ref), whose docstring
documents every one. Most runs only need these:

| key | typical | effect |
|---|---|---|
| `nwalkers` | 256 (CPU test) – 4096 (GPU) | number of particles. More particles resolve minor modes better and give a less noisy `logZ` |
| `smc_nfinal` | 4 – 10 | recorded draws per particle at β = 1. Posterior samples = `nwalkers × smc_nfinal` (correlated within a particle) |
| `smc_target_cess` | 0.5 (default) | fraction of conditional ESS kept per tempering step. Higher means more, smaller steps |
| `smc_moves` | `"nuts"` (default) or `"rw"` | mutation kernel. Random walk needs only likelihoods, which is cheaper for the precessing and EOB models |
| `smc_nuts_beta` | e.g. `0.05` | with `smc_moves = "rw"`: switch to NUTS from this β on (a hybrid) |
| `smc_max_mutate` | 20 – 400 | cap on mutation draws per stage |
| `smc_online_kde` / `smc_online_flow` | `true` | global independence proposals fitted to the current particles. The flow trains on the CPU unless `smc_flow_device = true` puts it on the GPU. They help particles jump between modes |
| `max_treedepth` | 5 – 7 | NUTS tree-depth cap |
| `seed` | any integer | reproducibility |

`smc_summary.txt` in the run directory records `logZ`, the β schedule, acceptance rates, wall time and
`ancestors_unique`: the number of distinct initial prior draws that survive to the end. If that number is small, the
population collapsed onto a few lineages, so use more particles or more mutations.

### Sizing a run

Cost scales roughly with `nwalkers × (stages × mutations per stage + smc_nfinal)` likelihood or gradient evaluations.
For IMRPhenomXAS on two detectors:

- **CPU, a few minutes:** `nwalkers = 256`, `smc_moves = "rw"`, `smc_online_kde = true`, `smc_nfinal = 4`. Good
  for tests and tutorials. On a CPU an Enzyme gradient costs far more than a likelihood: NUTS mutations are
  per-walker reverse passes, plus minutes of compilation per model. Random-walk SMC therefore runs much faster
  there.
- **GPU, production:** `nwalkers = 4096`, `smc_nfinal = 5`–`10`. See `scripts/configs/*_cuda.toml` for the settings
  used in the GW150914 analyses with every model.

The precessing higher-mode models (IMRPhenomXPHM, SEOBNRv5PHM) cost far more per evaluation, so use them
on a GPU with the random-walk/NUTS hybrid and the flow proposal, as in
`scripts/configs/gw150914_h1l1_xphm223_r2_matched_calmarg_s44_cuda.toml`.

### Precessing models: the phase coordinate

With SEOBNRv5PHM the sampled phase is strongly correlated with time, masses and sky position, and a random walk crosses
that ridge slowly. A chain can then look converged by its effective sample size while the spins still drift. Two options
move the correlation out of the sampled phase without changing the posterior:

- `smc_phase_shear`, `smc_phase_shear_mc`, `smc_phase_shear_lnq`: remove a term linear in time, chirp mass and ``\ln q``;
- `smc_phase_sky = "H1"` (with `smc_sky_phase = -1`): remove the phase of the detector's (2,2) response.

`likelihood.phase_ref_frequency` sets the frequency at which phase, spins and inclination are defined. Sampling at 50 to
80 Hz instead of 20 Hz shortens the ridge further; the spins in the output are then the ones at that frequency.
Judge convergence by comparing the first and last third of the recorded states and two or more seeds, not by the
effective sample size alone.

## NUTS

`type = "nuts"` with the default `method` runs `nwalkers` independent No-U-Turn chains. They adapt the step size by
dual averaging for `nwarmup` draws, then record `nsteps − nwarmup` draws. Walkers start from `init`: `"gw150914"`, a
fixed GW150914-scale point; `"injection"`, around the injected truth; or `"prior"`, from prior draws. NUTS does not
move between separated modes. Use it when you already know where the posterior is, or add the exact jump moves
(`jumps`, `de_jumps`) and tempering (`pt_ntemps`).

On correlated GW posteriors, adapt a dense metric: `adapt_mass = true`, `dense_mass = true`, and optionally
`hessian_init = true`. The run writes `diagnostics.txt` with split-``\hat R`` and ESS per parameter.

## Parallel tempering

`type = "pt"` runs one chain per temperature rung (`ntemps`, geometric ladder down to `beta_min`) and writes the
β = 1 chain to `cold_chain.csv`, with swap acceptance rates in `pt_swap_acceptance.csv`. For an ensemble per rung with
an adaptive ladder, use `type = "nuts"` with `pt_ntemps` (or `pt_ntemps = "auto"`) instead.

## Checking convergence

- SMC: compare `logZ` and the 1-D marginals across two or three seeds (`seed`). Check `ancestors_unique`.
- NUTS and PT: split-``\hat R < 1.01`` and bulk ESS in `diagnostics.txt`, or [`chain_diagnostics`](@ref) on the
  loaded chain.
- Injections: the truth should fall inside the credible intervals at the expected rate across many injections. That
  is the P-P test, described in [Large studies](studies.md).

[Working with results](../generated/03_working_with_results.md) shows each of these checks on real output.
