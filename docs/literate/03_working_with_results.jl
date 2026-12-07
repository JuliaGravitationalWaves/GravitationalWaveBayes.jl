# # Working with results
#
# Every analysis leaves a run directory. This tutorial turns one into results:
#
# - a loader that converts the sampled coordinates to physical parameters, which works for any run,
# - corner plots, 1-D marginals and credible intervals,
# - the checks that tell you whether to trust a run: the SMC diagnostics and a second seed,
# - comparing posteriors (two runs, or posterior against prior) and exporting samples.
#
# It uses the run directory from [Your first analysis](01_first_analysis.md) and recreates it if it is missing.
# Point `RUN` at your own run directory to analyse that instead.

#nb import Pkg; Pkg.activate(@__DIR__); Pkg.instantiate()

using GravitationalWaveBayes
using DelimitedFiles, Printf, Random, Serialization, Statistics, TOML
using CairoMakie, PairPlots

RUN = joinpath(pwd(), "runs", "first_analysis")
PKG = pkgdir(GravitationalWaveBayes)
include(joinpath(PKG, "scripts", "run_from_config.jl"))   # defines `main`
if !isfile(joinpath(RUN, "chain.jls"))
    @info "no run at $RUN: rerunning the config of tutorial 01 (a few minutes)"
    isfile(joinpath(RUN, "config.toml")) || error("run docs/literate/01_first_analysis.jl first")
    main(joinpath(RUN, "config.toml"))
end

# ## A loader for any run
#
# `chain.jls` stores the **sampled** coordinates (see [Run outputs](../guide/outputs.md)). The function below
# reads a run directory and its `config_used.toml` and returns physical parameters:
#
# - drops NUTS warmup draws (SMC has none),
# - maps the spin rows through the isotropic spin prior when the config used it,
# - converts `mc`, `q` to component masses, `dL` to Mpc and `sin_dec`, `cos_theta_jn` to angles,
# - adds the effective spin ``\chi_\mathrm{eff}`` and, for precessing runs, ``\chi_p``.
#
# Copy it into your own analysis scripts.

function load_run(dir)
    c = deserialize(joinpath(dir, "chain.jls"))
    cfg = TOML.parsefile(joinpath(dir, "config_used.toml"))
    sampler = get(cfg, "sampler", Dict())
    smc = get(sampler, "method", "nuts") == "smc"
    nwarm = smc ? 0 : get(sampler, "nwarmup", get(sampler, "nsteps", 200) ÷ 2)
    chain = c.chain[:, :, (nwarm + 1):end]
    X = reshape(chain, size(chain, 1), :)
    prior = get(cfg, "prior", Dict())
    if get(prior, "spins", "ball") == "isotropic"          # rows hold y in the unit ball: map to spins
        a = get(prior, "spin_max", 0.99)
        X = isotropic_spins!(similar(X), X, a isa AbstractVector ? Tuple(Float64.(a)) : Float64(a))
    end
    row(n) = X[findfirst(==(n), c.names), :]
    mc, q = row("mc"), row("q")
    M = mc ./ (q ./ (1 .+ q) .^ 2) .^ (3 / 5)
    m1, m2 = M ./ (1 .+ q), M .* q ./ (1 .+ q)
    chi1, chi2 = row("chi1"), row("chi2")
    post = (; mc, q, m1, m2, chi1, chi2, chi_eff=(chi1 .* m1 .+ chi2 .* m2) ./ M, dL=1000 .* row("dL"),
            ra=row("ra"), dec=asin.(clamp.(row("sin_dec"), -1, 1)),
            theta_jn=acos.(clamp.(row("cos_theta_jn"), -1, 1)), psi=row("psi"), phase=row("phase"),
            time=row("t_c"))
    if "chi1x" in c.names                                  # precessing runs
        a1p = hypot.(row("chi1x"), row("chi1y"))
        a2p = hypot.(row("chi2x"), row("chi2y"))
        post = (; post..., chi_p=max.(a1p, (4 .* q .+ 3) ./ (4 .+ 3 .* q) .* q .* a2p))
    end
    return (; post, chain, names=c.names, config=cfg, dir)
end

run1 = load_run(RUN)
p = run1.post
length(p.mc)

# ## Credible intervals
#
# Medians with 90% symmetric credible intervals, the usual summary in GW papers:

function summarize(post; level=0.9, keys=keys(post))
    lo, hi = (1 - level) / 2, (1 + level) / 2
    for k in keys
        x = post[k]
        m, a, b = median(x), quantile(x, lo), quantile(x, hi)
        @printf("%-9s %10.3f  +%.3f −%.3f\n", k, m, b - m, m - a)
    end
end
summarize(p; keys=(:mc, :q, :m1, :m2, :chi_eff, :dL, :theta_jn))

# ## Corner plots
#
# `PairPlots.Series` takes any table of columns (a `NamedTuple` of vectors works), `PairPlots.Truth` marks
# values, and `labels` sets the axis titles. Derived parameters plot like any other:

labels = Dict(:mc => "𝓜 [M⊙]", :q => "q", :m1 => "m₁ [M⊙]", :m2 => "m₂ [M⊙]", :chi_eff => "χ_eff",
              :dL => "d_L [Mpc]", :theta_jn => "θ_JN")
truth_m1, truth_m2 = let M = 30.0 / (0.8 / 1.8^2)^(3 / 5); (M / 1.8, 0.8M / 1.8) end
truths = (; m1=truth_m1, m2=truth_m2, chi_eff=(0.3 * truth_m1 + 0.1 * truth_m2) / (truth_m1 + truth_m2),
          dL=1600.0, theta_jn=0.5)
pairplot(PairPlots.Series((; p.m1, p.m2, p.chi_eff, p.dL, p.theta_jn); label="posterior"),
         PairPlots.Truth(truths; label="injected"); labels)

# The effective spin ``\chi_\mathrm{eff}`` is far better measured than either spin, because it is the
# combination the inspiral phase depends on. The component masses inherit the mass-ratio uncertainty.
#
# ## Sky position
#
# A scatter of the sky samples. With two detectors the sky localization is a broad ring, set mainly by the
# arrival-time difference:

fig = Figure(size=(700, 380))
ax = Axis(fig[1, 1]; xlabel="right ascension [rad]", ylabel="declination [rad]", limits=((0, 2π), (-π / 2, π / 2)))
scatter!(ax, p.ra, p.dec; markersize=3, color=(:steelblue, 0.4))
scatter!(ax, [1.2], [-0.5]; color=:crimson, marker=:star5, markersize=16)
fig

# ## Is the run trustworthy?
#
# ### SMC diagnostics
#
# `smc_summary.txt` is a list of `key = value` lines:

function read_summary(dir)
    d = Dict{String,String}()
    for line in eachline(joinpath(dir, "smc_summary.txt"))
        k, v = split(line, " = "; limit=2)
        d[strip(k)] = strip(v)
    end
    return d
end
s = read_summary(RUN)
betas = eval(Meta.parse(s["beta_schedule"]))
@printf("logZ = %.2f, %s stages, %s of %d initial particles survive as ancestors\n", parse(Float64, s["logZ"]),
        s["nstages"], s["ancestors_unique"], size(run1.chain, 2))

fig = Figure(size=(500, 300))
ax = Axis(fig[1, 1]; xlabel="stage", ylabel="β", yscale=log10, title="tempering ladder chosen by SMC")
scatterlines!(ax, 1:length(betas), betas)
fig

# The ladder is roughly geometric: each stage multiplies β by about the same factor, because it keeps the same
# fraction of effective sample size. `ancestors_unique` counts the initial prior draws whose descendants survive to
# the end. A few dozen out of 256 is typical for a small run. If only a handful survive, the population has
# collapsed and the posterior's tails are undersampled: add particles.
#
# !!! note "R̂ for SMC runs"
#     The driver also writes split-``\hat R`` and ESS (`diagnostics.txt`). For NUTS, ``\hat R < 1.01`` is the usual
#     convergence check. In an SMC run every particle starts in equilibrium and only has `smc_nfinal` draws, so
#     ``\hat R`` there measures how far each particle moves in those few draws, not convergence. Use seeds instead.
#
# ### A second seed
#
# The most direct test: run the same config with another seed and compare. Here the second run has half the
# particles, to keep this tutorial fast:

cfg2 = TOML.parsefile(joinpath(RUN, "config_used.toml"))
cfg2["sampler"]["seed"] = 2
cfg2["sampler"]["nwalkers"] = 128
RUN2 = joinpath(pwd(), "runs", "first_analysis_seed2")
cfg2["output"]["dir"] = RUN2
mkpath(RUN2)
open(io -> TOML.print(io, cfg2), joinpath(RUN2, "config.toml"), "w")
isfile(joinpath(RUN2, "chain.jls")) || main(joinpath(RUN2, "config.toml"))
run2 = load_run(RUN2);

# Overlaid marginals, plus the two-sample Kolmogorov–Smirnov distance (0 = identical distributions; with a few
# hundred effective samples, values below ~0.1 are consistent with noise):

function ks_distance(a, b)
    xs = sort(vcat(a, b))
    Fa(x) = count(<=(x), a) / length(a)
    Fb(x) = count(<=(x), b) / length(b)
    return maximum(abs(Fa(x) - Fb(x)) for x in xs)
end
ks = [(k, ks_distance(run1.post[k], run2.post[k])) for k in (:mc, :q, :chi_eff, :dL, :theta_jn)]
for (k, d) in ks
    @printf("%-9s KS %.3f\n", k, d)
end
pairplot(PairPlots.Series((; run1.post.mc, run1.post.chi_eff, run1.post.dL); label="seed 1, 256 particles"),
         PairPlots.Series((; run2.post.mc, run2.post.chi_eff, run2.post.dL); label="seed 2, 128 particles");
         labels)

# The SMC log-evidences agree to within their Monte Carlo error. At these small particle counts that is about a nat;
# it shrinks roughly as one over the square root of the number of particles. For Bayes factors, use production-size
# runs and quote the scatter over seeds:

@printf("logZ: %.2f vs %.2f\n", parse(Float64, read_summary(RUN)["logZ"]), parse(Float64, read_summary(RUN2)["logZ"]))

# ## Posterior against prior
#
# What did the data teach us? Overlay prior draws from the same [`GWPrior`](@ref) the run used. The driver's
# `_parse_prior` builds it from the config:

prior = _parse_prior(run1.config)
Xp = sample_prior(Xoshiro(0), prior, 20_000)
prior_q, prior_chi1 = Xp[2, :], Xp[3, :]
fig = Figure(size=(750, 300))
for (i, (k, xp, lab)) in enumerate(((:q, prior_q, "mass ratio q"), (:chi1, prior_chi1, "χ₁")))
    ax = Axis(fig[1, i]; xlabel=lab, yticksvisible=false, yticklabelsvisible=false)
    hist!(ax, xp; bins=40, normalization=:pdf, color=(:gray, 0.4), label="prior")
    hist!(ax, p[k]; bins=40, normalization=:pdf, color=(:steelblue, 0.6), label="posterior")
    i == 1 && axislegend(ax; position=:lt)
end
fig

# The mass ratio is somewhat constrained; the primary spin hardly at all. A posterior that looks like its prior
# means the data are uninformative about that parameter, and its "measurement" is only the prior.
#
# ## Exporting samples
#
# Write the physical samples as a CSV for other tools (pandas, PESummary, bilby's result readers):

csv = joinpath(RUN, "posterior_samples.csv")
cols = collect(keys(p))
open(csv, "w") do io
    writedlm(io, permutedims(string.(cols)), ',')
    writedlm(io, hcat((p[k] for k in cols)...), ',')
end
println(readline(csv))

# ## Next steps
#
# - For a whole population of runs, see [Injection studies](04_injection_studies.md).
# - For source-frame masses and redshift, see [Source frame and cosmology](06_source_frame_cosmology.md).
# - The interactive `notebooks/pluto/posterior_explorer.jl` wraps this loader with menus and sliders.
