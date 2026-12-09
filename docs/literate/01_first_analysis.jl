# # Your first analysis
#
# This tutorial runs a complete parameter-estimation analysis on a laptop in a few minutes. It simulates a binary
# black hole signal in two LIGO detectors at O4 design sensitivity, then recovers the source parameters with
# adaptive tempered SMC and compares the posterior with the injected values.
#
# You will:
#
# 1. write a run config,
# 2. run it with the package's driver script,
# 3. read the outputs and plot the posterior.
#
# Every later tutorial builds on these steps. Nothing is downloaded: the O4 noise curve ships with the package.

#nb # Activate the notebooks/ environment (installs the packages on first use).
#nb import Pkg; Pkg.activate(@__DIR__); Pkg.instantiate()

using GravitationalWaveBayes
using DelimitedFiles, Printf, Serialization, Statistics
using CairoMakie, PairPlots

# ## Settings
#
# These are the only numbers you need to change to scale the run up. The values here take a few minutes on a
# CPU. For a production-quality posterior, use `NPARTICLES = 4096` and `DEVICE = "cuda"` on a GPU (see
# [Running on GPUs](../guide/gpu.md)). The precise production settings for each model are in
# `scripts/configs/*_cuda.toml`.

NPARTICLES = 256          # SMC particles
NFINAL = 4                # recorded posterior draws per particle at the end
DEVICE = "cpu"            # "cpu" or "cuda"
SEED = 1

PKG = pkgdir(GravitationalWaveBayes)
O4_ASD = joinpath(PKG, "data", "noise_curves", "aligo_O4high.txt")   # LIGO O4 design sensitivity (ASD)
outdir = joinpath(pwd(), "runs", "first_analysis")
mkpath(outdir)

# ## The run config
#
# A run is described by a TOML file. Each section sets one part of the analysis (see
# [How an analysis works](../guide/overview.md); every key is listed in the
# [configuration reference](../guide/configs.md)):
#
# - `[event]`: the trigger time (here it only fixes the detector orientation in the sky) and the analysis band,
#   20–512 Hz over a 4 s segment;
# - `[[detectors]]`: one table per interferometer. With an `asd_file` and no `strain_path`, the detector is
#   simulated with that noise curve;
# - `[model]`: the waveform model. `SEOBNRv5IMRAlignedSpinF2` is a fast frequency-domain effective-one-body model;
# - `[prior]`: bounds on the chirp mass (detector frame, ``M_\odot``), mass ratio, aligned spins, distance (Gpc)
#   and time (s). The distance prior is uniform in volume;
# - `[likelihood]`: integrate out the phase and the distance analytically. The sampler then explores 9 dimensions
#   instead of 11, and both parameters are redrawn from their exact conditional posteriors afterwards;
# - `[injection]`: the signal to add to Gaussian noise drawn from the detectors' noise curve;
# - `[sampler]`: SMC with random-walk mutations (`smc_moves = "rw"`), which is the fast choice on a CPU, plus
#   global KDE proposals;
# - `[output]`: where results go.
#
# TOML literal strings (`'...'`) keep Windows paths intact.

config = """
[event]
trigger_time = 1126259462.4
duration = 4.0
f_min = 20.0
f_max = 512.0

[[detectors]]
name = "H1"
asd_file = '$O4_ASD'

[[detectors]]
name = "L1"
asd_file = '$O4_ASD'

[model]
name = "SEOBNRv5IMRAlignedSpinF2"

[prior]
mc = [25.0, 35.0]
q = [0.3, 1.0]
chi1 = [-0.8, 0.8]
chi2 = [-0.8, 0.8]
dL = [0.2, 2.0]
t_c = [-0.05, 0.05]
distance = "volume"

[likelihood]
marginalize_phase = true
marginalize_distance = true

[injection]
mc = 30.0
q = 0.8
chi1 = 0.3
chi2 = 0.1
dL = 1.6
t_c = 0.0
phase = 1.0
ra = 1.2
dec = -0.5
theta_jn = 0.5
psi = 0.7
seed = 3

[sampler]
type = "nuts"
method = "smc"
device = "$DEVICE"
nwalkers = $NPARTICLES
seed = $SEED
init = "prior"
smc_nfinal = $NFINAL
smc_moves = "rw"
smc_max_mutate = 30
smc_online_kde = true
smc_independence_tries = 2

[output]
dir = '$outdir'
"""
cfgpath = joinpath(outdir, "config.toml")
write(cfgpath, config);

# ## Run it
#
# `scripts/run_from_config.jl` is the driver. Including it defines `main(config_path)`, which builds the data,
# makes the injection, runs the sampler and writes the results. From a shell the same run is
# `julia -t 8 --project=. scripts/run_from_config.jl config.toml`.
#
# The log shows the injection's signal-to-noise ratio, then one line per SMC stage. Each stage raises the inverse
# temperature β from 0 (prior) towards 1 (posterior) by as much as the particles allow, and the running
# log-evidence `logZ` is updated as it goes. (The `Sampler: NUTS ... nsteps=200` line echoes the `[sampler]` table;
# with `method = "smc"` the NUTS step counts are not used.)

include(joinpath(PKG, "scripts", "run_from_config.jl"))
t_run = @elapsed main(cfgpath)
@printf("wall time %.0f s\n", t_run)

# ## What was written
#
# The run directory holds the chain, a summary and the injected truth (see [Run outputs](../guide/outputs.md)):

readdir(outdir)

# `smc_summary.txt` records the evidence, the β ladder and the cost:

print(read(joinpath(outdir, "smc_summary.txt"), String))

# ## The posterior
#
# `chain.jls` holds `(; names, chain)`, where `chain` is `(nparams, nparticles, ndraws)`. For SMC every recorded
# draw is a posterior sample, so we pool all of them:

c = deserialize(joinpath(outdir, "chain.jls"))
X = reshape(c.chain, size(c.chain, 1), :)
row(name) = X[findfirst(==(name), c.names), :]
size(X)

# The injected values, in the same coordinates as the chain:

truth_table = readdlm(joinpath(outdir, "injection_sampled_truth.csv"), ',')
truth = Dict(String(n) => Float64(v) for (n, v) in zip(truth_table[1, :], truth_table[2, :]))

# A corner plot of the main parameters, with the truth marked:

posterior = (; mc=row("mc"), q=row("q"), chi1=row("chi1"), chi2=row("chi2"), dL=row("dL"),
             cos_theta_jn=row("cos_theta_jn"))
labels = Dict(:mc => "𝓜 [M⊙]", :q => "q", :chi1 => "χ₁", :chi2 => "χ₂", :dL => "d_L [Gpc]",
              :cos_theta_jn => "cos θ_JN")
truths = NamedTuple{keys(posterior)}(Tuple(truth[String(k)] for k in keys(posterior)))
pairplot(PairPlots.Series(posterior; label="posterior"), PairPlots.Truth(truths; label="injected"); labels)

# Medians and 90% credible intervals against the truth:

for k in keys(posterior)
    x = posterior[k]
    @printf("%-13s %8.3f  [%7.3f, %7.3f]   truth %7.3f\n", k, median(x), quantile(x, 0.05), quantile(x, 0.95),
            truth[String(k)])
end

# The chirp mass is measured to a few per cent. The mass ratio and the individual spins are much less certain: the
# leading-order phase depends on a combination of the masses and spins, which is why their posterior is a long,
# curved ridge. The distance is degenerate with the inclination (`cos θ_JN`). Both effects are features of real
# signals, not of the sampler.
#
# ## Next steps
#
# - [Working with results](03_working_with_results.md) loads this run again: physical masses, effective spin,
#   sky maps, diagnostics and comparisons between runs.
# - [The likelihood and its gradient](02_likelihood_and_gradients.md) opens up the likelihood this run sampled.
# - [Injection studies](04_injection_studies.md) repeats this for many injections and checks calibration.
# - [GW150914 on real data](05_gw150914.md) does the same analysis on a real event.
