# # The likelihood and its gradient
#
# The config driver of [Your first analysis](01_first_analysis.md) hides the pieces a sampler is built from. This
# tutorial takes them apart with the library API:
#
# 1. detector data with a simulated signal,
# 2. the batched likelihood: many parameter points in one call,
# 3. the gradient from Enzyme, checked against finite differences.
#
# This is the starting point if you want to write your own sampler, embed the likelihood in another code, or
# check what the samplers see.

#nb import Pkg; Pkg.activate(@__DIR__); Pkg.instantiate()

using GravitationalWaveBayes, GravitationalWaveforms, GravitationalWaveData
using GravitationalWaveBayes.BatchedNUTS: gw_logp_and_grad
using Random, Printf, Statistics
using CairoMakie

# ## Detector data
#
# A [`LikelihoodData`](@ref) holds one detector's frequency grid, strain, one-sided PSD, the detector and the
# event GPS time. For real data, [`build_gwdata`](@ref) makes it from a GWOSC file (see
# [GW150914 on real data](05_gw150914.md)). Here [`synthetic_gwdata`](@ref) makes a detector with zero strain and
# the O4 design noise curve, on the grid ``f_k = k / T`` with ``T = 4`` s:

PKG = pkgdir(GravitationalWaveBayes)
O4_ASD = joinpath(PKG, "data", "noise_curves", "aligo_O4high.txt")
trigger_time = 1126259462.4
templates = [synthetic_gwdata(; detector=det, trigger_time, duration=4.0, f_min=20.0, f_max=512.0, asd_file=O4_ASD)
             for det in (H1, L1)]
freqs = templates[1].freqs
(length(freqs), first(freqs), last(freqs))

# [`simulate_injection`](@ref) adds a signal and Gaussian noise. It takes the **physical** parameters
# `(m1, m2, chi1, chi2, dL, t_c, phase, ra, dec, theta_jn, psi)`: detector-frame masses in ``M_\odot``, distance
# in Gpc, time in s from the trigger (geocentre for several detectors) and angles in radians. It returns the new
# data and the signal-to-noise ratios.

function component_masses(mc, q)
    M = mc / (q / (1 + q)^2)^(3 / 5)
    return M / (1 + q), M * q / (1 + q)
end
m1, m2 = component_masses(30.0, 0.8)
truth = [m1, m2, 0.3, 0.1, 1.6, 0.0, 1.0, 1.2, -0.5, 0.5, 0.7]
model = SEOBNRv5IMRAlignedSpinF2()
data, info = simulate_injection(model, truth, templates; rng=Xoshiro(3))
info

# The data, the noise and the signal, as ``2\sqrt{f}\,|\tilde d(f)|`` against the ASD (the conventional way to
# compare a signal with noise on one plot: the area between the curves is the SNR):

h_H1 = detector_strain(model, templates[1], truth)
fig = Figure(size=(700, 400))
ax = Axis(fig[1, 1]; xscale=log10, yscale=log10, xlabel="frequency [Hz]", ylabel="strain [1/√Hz]", title="H1")
lines!(ax, freqs, 2 .* sqrt.(freqs) .* abs.(data[1].strain); color=(:gray, 0.5), label="data")
lines!(ax, freqs, sqrt.(templates[1].psd); color=:black, label="ASD (O4)")
lines!(ax, freqs, 2 .* sqrt.(freqs) .* abs.(h_H1); color=:crimson, linewidth=2, label="injected signal")
axislegend(ax; position=:lb)
fig

# ## The batched likelihood
#
# [`batched_log_likelihood_kernel!`](@ref) evaluates
# ``\ln\mathcal{L} = -\frac12\sum_\mathrm{det}\langle d-h, d-h\rangle`` for every column of a
# `(11, nwalkers)` matrix of physical parameters. On a GPU this is a single kernel launch. A
# [`PEConfig`](@ref) carries the grid length, the batch size and the likelihood options (marginalizations, time
# references). Everything is off by default.
#
# One call evaluates a whole slice through the chirp mass:

nw = 101
cfg = PEConfig{Float64}(length(freqs), nw, 1e-3, 1)
mcs = range(29.0, 31.0; length=nw)
P = repeat(truth, 1, nw)
for (j, mc) in enumerate(mcs)
    P[1, j], P[2, j] = component_masses(mc, 0.8)
end
ll = zeros(nw)
batched_log_likelihood_kernel!(ll, P, cfg, data; model)   # first call compiles
t = @elapsed batched_log_likelihood_kernel!(ll, P, cfg, data; model)
@printf("%d likelihoods in %.1f ms\n", nw, 1000t)

# The absolute value of ``\ln\mathcal L`` contains ``-\frac12\langle d,d\rangle``, which depends only on the data
# (about −1 per frequency bin and detector). Subtracting it gives the log-likelihood ratio against the
# noise-only hypothesis, about SNR²/2 at the peak:

dd = sum(4 * (d.freqs[2] - d.freqs[1]) * sum(abs2.(d.strain) ./ d.psd) for d in data)
lnL_noise = -dd / 2
@printf("ln L(noise only) = %.1f,  max ln L - ln L(noise) = %.1f,  SNR²/2 = %.1f\n", lnL_noise,
        maximum(ll) - lnL_noise, info.network_matched_filter_snr^2 / 2)

# The same trick over a 2-D grid: 4096 points in the chirp mass–mass ratio plane, one call:

nmc, nq = 64, 64
mcs2 = range(29.0, 31.5; length=nmc)
qs = range(0.4, 1.0; length=nq)
P2 = repeat(truth, 1, nmc * nq)
for (i, mc) in enumerate(mcs2), (j, q) in enumerate(qs)
    P2[1, (j - 1) * nmc + i], P2[2, (j - 1) * nmc + i] = component_masses(mc, q)
end
cfg2 = PEConfig{Float64}(length(freqs), nmc * nq, 1e-3, 1)
ll2 = zeros(nmc * nq)
t = @elapsed batched_log_likelihood_kernel!(ll2, P2, cfg2, data; model)
@printf("%d likelihoods in %.2f s\n", nmc * nq, t)

fig = Figure(size=(800, 340))
ax1 = Axis(fig[1, 1]; xlabel="chirp mass 𝓜 [M⊙]", ylabel="ln L − ln L(noise)", title="1-D slice (other parameters at the truth)")
lines!(ax1, mcs, ll .- lnL_noise)
vlines!(ax1, [30.0]; color=:crimson, linestyle=:dash)
ax2 = Axis(fig[1, 2]; xlabel="chirp mass 𝓜 [M⊙]", ylabel="mass ratio q", title="ln L − max, over (𝓜, q)")
hm = heatmap!(ax2, mcs2, qs, reshape(ll2, nmc, nq) .- maximum(ll2); colorrange=(-30, 0))
scatter!(ax2, [30.0], [0.8]; color=:crimson, marker=:star5, markersize=14)
Colorbar(fig[1, 3], hm)
fig

# The likelihood surface is a thin, curved ridge, not a round peak, even before the spins come in. That is why
# the samplers estimate a dense metric from the population, and why they work in the chirp mass rather than the
# component masses.
#
# ## Gradients
#
# The samplers use the **sampled** coordinates `(mc, q, chi1, chi2, dL, t_c, phase, ra, sin_dec, cos_theta_jn,
# psi)` (see [How an analysis works](../guide/overview.md#Sampled-parameters)). `gw_logp_and_grad` builds the
# closure they call. It fills the log-posterior (log-likelihood plus log-prior) and its gradient for every walker,
# with Enzyme differentiating through the same kernels. The prior is a [`GWPrior`](@ref):

prior = GWPrior{Float64}(; bounds=Dict("mc" => (25.0, 35.0), "q" => (0.3, 1.0), "dL" => (0.2, 2.0),
                                       "t_c" => (-0.05, 0.05)), distance=:volume)

# We use IMRPhenomXAS here: its CPU gradient compiles in about a minute. The EOB models' CPU reverse passes take
# several minutes to compile; on a GPU every model has a fast device gradient. The closure's signature is
# `(grad, logp, positions, active_mask)`:

nw = 8
cfg8 = PEConfig{Float64}(length(freqs), nw, 1e-3, 1)
logp_and_grad! = gw_logp_and_grad(data, cfg8, freqs; model=IMRPhenomXAS(), prior)
positions = sample_prior(Xoshiro(1), prior, nw)                  # (11, nw) prior draws
positions[:, 1] = [30.0, 0.8, 0.3, 0.1, 1.6, 0.0, 1.0, 1.2, sin(-0.5), cos(0.5), 0.7]
grad = zeros(11, nw); logp = zeros(nw)
t_compile = @elapsed logp_and_grad!(grad, logp, positions, trues(nw))
t = @elapsed logp_and_grad!(grad, logp, positions, trues(nw))
@printf("first call (compiles) %.0f s, then %.1f ms for %d walkers\n", t_compile, 1000t, nw)

# Check the gradient of the first walker against central finite differences:

names = ["mc", "q", "chi1", "chi2", "dL", "t_c", "phase", "ra", "sin_dec", "cos_theta_jn", "psi"]
h = 1e-6
for r in 1:11
    up, dn = copy(positions), copy(positions)
    up[r, :] .+= h; dn[r, :] .-= h
    lp_up, lp_dn, scratch = zeros(nw), zeros(nw), zeros(11, nw)
    logp_and_grad!(scratch, lp_up, up, trues(nw))
    logp_and_grad!(scratch, lp_dn, dn, trues(nw))
    fd = (lp_up[1] - lp_dn[1]) / 2h
    @printf("%-13s Enzyme %13.5f   finite difference %13.5f\n", names[r], grad[r, 1], fd)
end

# The two agree to the accuracy of the finite differences. The gradient's components span three orders of
# magnitude: the time and the spins are far more tightly constrained than the distance or the polarization. The
# samplers' metric adaptation exists to absorb that spread.
#
# ## Writing your own sampler
#
# Any sampler that can call `logp_and_grad!` on a batch of points can use these closures. The package's own are
# [`nuts_sample!`](@ref) (batched NUTS) and [`smc_sample`](@ref) (tempered SMC). Their docstrings describe their
# interfaces, and `scripts/run_from_config.jl` shows how the driver wires the closures, priors and marginalizations
# together. For likelihood options, pass keywords to `PEConfig`, e.g.
# `PEConfig{Float64}(n, nw, 1e-3, 1; marginalize_distance=true, distance_lo=0.2, distance_hi=2.0, distance_power=2)`.
