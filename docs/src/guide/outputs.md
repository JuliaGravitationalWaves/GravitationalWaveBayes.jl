# Run outputs

Every run writes to `[output] dir`, which is created if it is missing.

| file | written by | contents |
|---|---|---|
| `config_used.toml` | all | copy of the config, for reproducibility |
| `final_positions.csv`, `final_logp.csv` | all | last state of every walker (header row of parameter names) |
| `chain.jls` | NUTS and SMC, `record_chain = true` | the recorded chain: `(; names, chain)` with `chain` of size `(nparams, nwalkers, ndraws)` |
| `diagnostics.txt` | NUTS and SMC | split-``\hat R`` and ESS per parameter |
| `smc_summary.txt` | SMC | `logZ`, stages, β schedule, acceptance, evaluations, wall time, `ancestors_unique` |
| `adapted_metric.jls` | NUTS and SMC | the adapted mass matrix and step sizes |
| `injection.txt`, `injection_sampled_truth.csv` | `[injection]` | network SNRs; the truth in the sampled coordinates and time frame |
| `prior_weights.jls` | `[prior] distance = "source_frame"` | per-draw importance weights to the UniformSourceFrame distance prior |
| `calibration_draws.jls` | calibration marginalization | the calibration response curve drawn for each posterior sample |
| `cold_chain.csv`, `pt_swap_acceptance.csv` | `type = "pt"` | β = 1 chain; swap acceptance per adjacent pair |
| `checkpoint_*.csv`, `checkpoint_meta.txt` | NUTS | latest state, for `sampler.resume = true` |

## Loading a chain

```julia
using Serialization
c = deserialize(joinpath(dir, "chain.jls"))
c.names                     # ["mc", "q", "chi1", ...]
size(c.chain)               # (nparams, nwalkers, ndraws)
X = reshape(c.chain, size(c.chain, 1), :)   # (nparams, nsamples): all draws pooled
```

For SMC every draw is a posterior sample. For NUTS, drop the warmup draws first: `c.chain[:, :, nwarmup+1:end]`.

!!! warning "Read the sampled coordinates correctly"
    `chain.jls` holds the **sampled** coordinates of [How an analysis works](overview.md#Sampled-parameters):
    detector-frame `mc` in solar masses, `dL` in Gpc, `sin_dec` and `cos_theta_jn` rather than the angles. With
    `[prior] spins = "isotropic"`, the spin rows hold the unit-ball variable `y`. Map it with
    `isotropic_spins!(similar(X), X, spin_max)`, where `spin_max` is `[prior] spin_max` (default 0.99) from
    `config_used.toml`. With `time_ref_frequency`, row 6 is the reference-frequency arrival time, not `t_c`.

[Working with results](../generated/03_working_with_results.md) builds a loader that applies these conversions and
draws corner plots, run diagnostics and comparisons between runs. The repository also has command-line summaries:

```
julia --project=. scripts/analyze_run.jl runs/<dir>                       # means, sds, z-scores against an injection
julia --project=. scripts/compare_posteriors.jl runs/a runs/b             # several runs side by side (KS distances)
julia --project=. scripts/compare_lvk.jl <GWTC release .h5> runs/<dir>    # against an LVK PE release (15-row runs)
julia --project=. scripts/reweight_cosmology.jl runs/<dir>                # d_L^2 prior -> LVK cosmological prior (writes posterior_cosmo.csv)
julia --project=. scripts/reweight_posterior.jl <target.toml> runs/<dir>  # importance-reweight a run to another model's likelihood
julia --project=. scripts/injection_recovery.jl runs/<dir>                # truth vs posterior for a SEOBNRv5PHM [injection] run
```
