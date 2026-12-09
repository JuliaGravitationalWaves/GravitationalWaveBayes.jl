# # Source frame and cosmology
#
# Gravitational waves measure **redshifted** masses: a binary of source-frame mass ``m`` at redshift ``z`` looks
# like one of mass ``(1+z)\,m`` in the detector. They also measure the luminosity distance ``d_L``, not ``z``. To
# quote source-frame masses you need a cosmology to turn ``d_L`` into ``z``. To quote them under the LVK's
# conventions, you also need their cosmological distance prior.
#
# `GravitationalWaveBayes.Cosmology` provides both: distance–redshift conversion in flat ΛCDM (Planck15 as in
# LAL, by default) and importance weights from the sampling prior ``p(d_L)\propto d_L^2`` to the prior uniform in
# comoving volume and source-frame time.
#
# This tutorial uses the GW150914 run of [GW150914 on real data](05_gw150914.md).

#nb import Pkg; Pkg.activate(@__DIR__); Pkg.instantiate()

using GravitationalWaveBayes
using Printf, Random, Serialization, Statistics
using CairoMakie, PairPlots

RUN = joinpath(pwd(), "runs", "gw150914_xas")
isfile(joinpath(RUN, "chain.jls")) || error("run docs/literate/05_gw150914.jl (05_gw150914.ipynb) first")
c = deserialize(joinpath(RUN, "chain.jls"))
X = reshape(c.chain, size(c.chain, 1), :)
row(n) = X[findfirst(==(n), c.names), :]
mc, q, dL = row("mc"), row("q"), 1000 .* row("dL")      # chirp mass (detector frame), mass ratio, d_L in Mpc
M = mc ./ (q ./ (1 .+ q) .^ 2) .^ (3 / 5)
m1, m2 = M ./ (1 .+ q), M .* q ./ (1 .+ q);

# ## Distance and redshift
#
# [`luminosity_distance`](@ref) and its inverse [`redshift_at_luminosity_distance`](@ref) use
# [`PLANCK15_LAL`](@ref) unless you pass `cosmology`. [`FlatLambdaCDM`](@ref) takes the Hubble constant in SI
# units (1/s) and the matter density:

H0(km_s_Mpc) = km_s_Mpc * 1e3 / 3.0856775814913673e22     # km/s/Mpc -> 1/s
shoes = FlatLambdaCDM(H0(73.0), 0.3)

zs = range(0, 1; length=200)
fig = Figure(size=(560, 340))
ax = Axis(fig[1, 1]; xlabel="redshift z", ylabel="luminosity distance [Mpc]")
lines!(ax, zs, luminosity_distance.(zs); label="Planck15 (LAL)")
lines!(ax, zs, luminosity_distance.(zs; cosmology=shoes); label="H₀ = 73, Ωm = 0.3")
axislegend(ax; position=:lt)
fig

# At GW150914's distance the choice of ``H_0`` changes the redshift by about 7%. That is small next to the
# distance uncertainty:

for d in (300.0, 440.0, 600.0)
    @printf("d_L = %3.0f Mpc:  z = %.4f (Planck15)   %.4f (H0 = 73)\n", d, redshift_at_luminosity_distance(d),
            redshift_at_luminosity_distance(d; cosmology=shoes))
end

# ## Source-frame masses
#
# Convert every posterior sample with its own redshift:

z = redshift_at_luminosity_distance.(dL)
m1_src, m2_src, mc_src = m1 ./ (1 .+ z), m2 ./ (1 .+ z), mc ./ (1 .+ z)
for (name, x) in (("z", z), ("m1 source", m1_src), ("m2 source", m2_src), ("chirp mass source", mc_src))
    @printf("%-18s %7.3f  [%7.3f, %7.3f]\n", name, median(x), quantile(x, 0.05), quantile(x, 0.95))
end

# ## The cosmological distance prior
#
# The run sampled with ``p(d_L)\propto d_L^2``, uniform in Euclidean volume. The LVK catalogues instead quote
# results under a prior uniform in comoving volume and in source-frame time (bilby's `UniformSourceFrame`): fewer
# sources at large distance, because the volume grows more slowly and time dilation reduces the rate. Changing the
# prior after the run is importance reweighting, with weights ``w = p_\mathrm{cosmo}(d_L)/p_{d_L^2}(d_L)``:

w = source_frame_prior_weights(dL)
ess = sum(w)^2 / sum(abs2, w)
@printf("weights in [%.2f, 1]; effective sample size %.0f of %d\n", minimum(w), ess, length(w))

# The weights barely vary at GW150914's low redshift, so almost nothing is lost. For distant events they matter
# more. [`reweight_to_source_frame`](@ref) turns them into an unweighted sample by rejection:

keep = reweight_to_source_frame(Xoshiro(1), dL)
fig = Figure(size=(760, 300))
for (i, (x, lab)) in enumerate(((dL, "d_L [Mpc]"), (m1_src, "m₁ source frame [M⊙]")))
    ax = Axis(fig[1, i]; xlabel=lab, yticksvisible=false, yticklabelsvisible=false)
    hist!(ax, x; bins=40, normalization=:pdf, color=(:gray, 0.5), label="d_L² prior")
    stephist!(ax, x[keep]; bins=40, normalization=:pdf, color=:crimson, linewidth=2, label="cosmological prior")
    i == 1 && axislegend(ax; position=:rt, labelsize=11)
end
fig

# The evidence changes too. [`source_frame_log_weights`](@ref) gives normalized log-weights on the prior's
# distance range, and their mean shifts ``\log Z``:

lo, hi = 50.0, 1500.0       # the run's [prior] dL bounds, in Mpc
logw = source_frame_log_weights(dL, lo, hi)
shift = log(mean(exp.(logw)))
@printf("logZ(cosmological prior) = logZ(d_L² prior) %+.3f\n", shift)

# ## In a config
#
# `[prior] distance = "source_frame"` does all of this automatically. The run samples under ``d_L^2`` and writes
# per-sample log-weights to `prior_weights.jls` and `logZ_source_frame` to `smc_summary.txt`. To reweight an
# existing run directory from the command line:
#
# ```
# julia --project=. scripts/reweight_cosmology.jl runs/gw150914_xas     # writes posterior_cosmo.csv
# ```
