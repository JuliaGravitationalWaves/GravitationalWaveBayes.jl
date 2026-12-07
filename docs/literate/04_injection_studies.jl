# # Injection studies and P-P tests
#
# One injection tells you a run worked once. An injection **study** tells you whether the whole pipeline
# (likelihood, prior and sampler) gives calibrated posteriors. The standard test is the probability–probability
# (P-P) test, also called simulation-based calibration:
#
# 1. draw the true parameters from the prior,
# 2. simulate data and analyse it with the same prior,
# 3. record the posterior percentile of each truth.
#
# If everything is right, each parameter's percentiles are uniform on [0, 1]. Equivalently, the true value falls
# inside the X% credible interval in X% of injections.
#
# This tutorial runs a small study end to end with `scripts/pp_test.jl` on a CPU and plots the results. The same
# notebook scales to a production study on GPUs by changing the settings below; see
# [Large studies](../guide/studies.md).

#nb import Pkg; Pkg.activate(@__DIR__); Pkg.instantiate()

using GravitationalWaveBayes
using DelimitedFiles, Printf, Serialization, Statistics, TOML
using CairoMakie

# ## Settings
#
# A meaningful P-P test needs on the order of 100 injections; detecting small biases needs several hundred.
# Here we run 8 tiny injections so the notebook finishes in minutes: enough to show every step, but far too few
# to test calibration. For a real study, set `NINJ = 200`, `NPARTICLES = 1024`, `DEVICE = "cuda"`, and use
# several processes (see the end of this page).

NINJ = 8
NPARTICLES = 128
DEVICE = "cpu"
outdir = joinpath(pwd(), "runs", "pp_study")

# ## The base config
#
# The P-P driver takes an ordinary run config. Truths are drawn from its `[prior]`, any `[injection]` section is
# ignored, and the detectors' PSDs (or noise curves) set the noise. This one injects and recovers
# `SEOBNRv5IMRAlignedSpinF2` in two O4 detectors with the distance prior uniform in volume, as in a real
# population. Most injections are therefore distant and quiet. That is intended: calibration must hold at every
# SNR.

PKG = pkgdir(GravitationalWaveBayes)
O4_ASD = joinpath(PKG, "data", "noise_curves", "aligo_O4high.txt")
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

[sampler]
type = "nuts"
method = "smc"
device = "$DEVICE"
nwalkers = $NPARTICLES
init = "prior"
smc_nfinal = 4
smc_moves = "rw"
smc_max_mutate = 20
smc_online_kde = true
smc_independence_tries = 2
"""
mkpath(outdir)
base = joinpath(outdir, "base.toml")
write(base, config);

# ## Run the study
#
# `pp_main(config, N, outdir, first_index; keep_chains)` is what `scripts/pp_test.jl` runs from the command
# line:
#
# ```
# julia -t 8 --project=. scripts/pp_test.jl base.toml 8 runs/pp_study 1 1
# ```
#
# It loops over injections in one process, so everything compiles once. After every injection it appends a row to
# `pp_results.csv`, so a killed study resumes where it stopped. `keep_chains = true` also keeps every injection's
# run directory (`inj_<i>/`) for closer inspection.

include(joinpath(PKG, "scripts", "pp_test.jl"))
#md t_study = @elapsed open(joinpath(outdir, "pp_log.txt"), "w") do io  # the website keeps the 8 run logs out of the page
#md     redirect_stdout(() -> pp_main(base, NINJ, outdir, 1; keep_chains=true), io)
#md end
#nb t_study = @elapsed pp_main(base, NINJ, outdir, 1; keep_chains=true)
@printf("%d injections in %.0f s\n", NINJ, t_study)

#md # (On this page the runs' logs went to `pp_log.txt` in the output directory; the notebook prints them live.)

# ## The results table
#
# One row per injection: SNRs, wall time, the truth and its posterior percentile for every parameter (`pct_*`),
# plus derived and joint-coverage columns:

raw, header = readdlm(joinpath(outdir, "pp_results.csv"), ','; header=true)
col(name) = Float64.(raw[:, findfirst(==(name), vec(header))])
@printf("network SNR: %s\n", join((@sprintf("%.1f", x) for x in col("net_snr")), ", "))
@printf("seconds per injection: median %.0f\n", median(col("seconds")))
filter(startswith("pct_"), vec(header))

# ## The P-P plot
#
# For each parameter, plot the fraction of injections whose truth lies inside the credible interval of a given
# width, against that width. A calibrated pipeline follows the diagonal, within the binomial scatter shown by the
# grey bands (68%, 95%, 99.7% for this many injections). A curve below the diagonal at high credible levels
# means overconfident (too narrow) posteriors; one above it means underconfident posteriors.

function pp_plot(pcts::Dict; title="")
    n = length(first(values(pcts)))
    x = range(0, 1; length=201)
    fig = Figure(size=(520, 480))
    ax = Axis(fig[1, 1]; xlabel="credible interval", ylabel="fraction of injections in interval", title,
              limits=((0, 1), (0, 1)), aspect=1)
    for (z, a) in ((1.0, 0.25), (2.0, 0.15), (3.0, 0.08))             # normal approximation to the binomial
        s = z .* sqrt.(x .* (1 .- x) ./ n)
        band!(ax, x, clamp.(x .- s, 0, 1), clamp.(x .+ s, 0, 1); color=(:gray, a))
    end
    for (name, p) in sort(collect(pcts))
        cov = [count(v -> abs(2v - 1) < c, p) / n for c in x]    # central interval of width c holds the truth iff |2 pct - 1| < c
        lines!(ax, x, cov; label=name)
    end
    lines!(ax, [0, 1], [0, 1]; color=:black, linestyle=:dash)
    axislegend(ax; position=:lt, framevisible=false, labelsize=10)
    return fig
end
pcts = Dict(n => col("pct_" * n) for n in ("mc", "q", "chi1", "chi2", "dL", "cos_theta_jn", "chi_eff"))
pp_plot(pcts; title="P-P plot, $(size(raw, 1)) injections")

# With 8 injections the bands are wide and every curve sits inside them: that says nothing yet. Production
# P-P tests use 100 or more.
#
# `scripts/pp_summary.jl` prints the formal tests: one Kolmogorov–Smirnov p-value per parameter, Fisher's combined
# p-value, prior-tail masses (does the posterior fill the prior's tails as often as it should?) and TARP joint
# coverage. It has no package dependencies, so we run it as a separate process. With 8 injections, ignore the
# numbers: the tail-mass z-scores in particular need at least 20 injections before their standard errors mean
# anything (the script only flags them from 20 on).

run(`$(Base.julia_cmd()) $(joinpath(PKG, "scripts", "pp_summary.jl")) $(joinpath(outdir, "pp_results.csv"))`);

# ## Recovery plots
#
# Percentiles hide the posterior widths. With `keep_chains = true` each injection's chain is on disk, so you can
# plot recovered against injected values with 90% intervals. The marker colour shows the SNR: quiet signals have
# wide intervals.

function recovery(param)
    r = findfirst(==(param), GravitationalWaveBayes.Priors.ROW_NAMES)
    med, lo, hi = Float64[], Float64[], Float64[]
    for i in Int.(col("index"))
        X = deserialize(joinpath(outdir, "inj_$i", "chain.jls")).chain
        x = vec(X[r, :, :])
        push!(med, median(x)); push!(lo, quantile(x, 0.05)); push!(hi, quantile(x, 0.95))
    end
    return col("truth_" * param), med, lo, hi
end
fig = Figure(size=(800, 360))
for (k, (param, lab)) in enumerate((("mc", "chirp mass 𝓜 [M⊙]"), ("dL", "distance d_L [Gpc]")))
    truth, med, lo, hi = recovery(param)
    ax = Axis(fig[1, k]; xlabel="injected $lab", ylabel="recovered")
    rangebars!(ax, truth, lo, hi; color=(:gray, 0.6))
    sc = scatter!(ax, truth, med; color=col("net_snr"), colormap=:viridis, markersize=10)
    ablines!(ax, 0, 1; color=:black, linestyle=:dash)
    k == 2 && Colorbar(fig[1, 3], sc; label="network SNR")
end
fig

# ## Scaling up
#
# The study above and a production study differ only in size:
#
# | setting | here | production |
# |---|---|---|
# | injections | 8 | 100–500 |
# | `nwalkers` | 128 | 1024–4096 |
# | `smc_max_mutate` | 20 | 100–400 |
# | device | CPU | one GPU per process |
#
# Split the injections across processes and GPUs with `first_index`. Every process writes its own
# `pp_results_<first_index>.csv` in the shared output directory, and the summary pools them:
#
# ```
# CUDA_VISIBLE_DEVICES=0 julia -t 4 --project=env scripts/pp_test.jl pp.toml 100 runs/pp   1 &
# CUDA_VISIBLE_DEVICES=1 julia -t 4 --project=env scripts/pp_test.jl pp.toml 100 runs/pp 101 &
# julia scripts/pp_summary.jl runs/pp/pp_results*.csv
# ```
#
# Then rerun this notebook's plotting cells on the pooled CSVs. `scripts/configs/pp_o4_xphm.toml` and
# `pp_o4_seobnrv5phm.toml` are complete production P-P configs for the precessing higher-mode models, and the
# `pp_smoke_*_cpu.toml` configs are their CPU smoke tests.
