# # GW150914 on real data
#
# The first gravitational-wave detection, analysed from the public strain data:
#
# 1. download the LIGO Hanford and Livingston data from GWOSC,
# 2. look at the noise and the signal,
# 3. run the analysis (IMRPhenomXAS, aligned spins) on a CPU in a few minutes,
# 4. read off the masses, spins and distance, and the evidence for a signal,
# 5. compare with the LVK's published GWTC-2.1 posterior.
#
# The CPU settings here give a quick, slightly noisy posterior. For production, see
# [Production runs on a GPU](07_gpu_production.md), which runs the precessing higher-mode models.

#nb import Pkg; Pkg.activate(@__DIR__); Pkg.instantiate()

using GravitationalWaveBayes, GravitationalWaveData
using Printf, Random, Serialization, Statistics, TOML
using CairoMakie, PairPlots

NPARTICLES = 256
DEVICE = "cpu"
#md COMPARE_LVK = false   # the documentation build skips the 300 MB GWTC-2.1 download
#nb COMPARE_LVK = true    # download the GWTC-2.1 release (~300 MB, cached) and overlay it
PKG = pkgdir(GravitationalWaveBayes)
outdir = joinpath(pwd(), "runs", "gw150914_xas")
mkpath(outdir)

# ## The data
#
# [GravitationalWaveData.jl](https://github.com/JuliaGravitationalWaves/GravitationalWaveData.jl) downloads the
# GWOSC file covering a GPS range (here the 4096 s, 4 kHz files around the event, about 125 MB each, cached under
# `~/.cache/gravitationalwavedata`):

trigger_time = 1126259462.4
h1_path = fetch_open_data("H1", 1126256640, 1126260736)
l1_path = fetch_open_data("L1", 1126256640, 1126260736)
basename.((h1_path, l1_path))

# [`build_gwdata_multi`](@ref) conditions the data as the run will. It takes a 4 s Tukey-windowed segment ending
# 2 s after the trigger and Fourier transforms it, and estimates each detector's PSD from 1024 s of nearby data
# (median Welch):

data = build_gwdata_multi([h1_path, l1_path], [H1, L1]; trigger_time, duration=4.0, post_trigger=2.0,
                          psd_segment=1024.0, f_min=20.0, f_max=512.0)
freqs = data[1].freqs

fig = Figure(size=(700, 400))
ax = Axis(fig[1, 1]; xscale=log10, yscale=log10, xlabel="frequency [Hz]", ylabel="strain [1/√Hz]",
          title="GW150914: data and noise")
for (d, name, c) in zip(data, ("H1", "L1"), Makie.wong_colors())
    lines!(ax, freqs, 2 .* sqrt.(freqs) .* abs.(d.strain); color=(c, 0.35))
    lines!(ax, freqs, sqrt.(d.psd); color=c, linewidth=2, label="$name ASD")
end
axislegend(ax; position=:rt)
fig

# The thin lines are the data, ``2\sqrt f|\tilde d(f)|``; the thick ones the noise amplitude spectral density.
# The narrow spikes are instrumental lines (calibration lines, the 60 Hz mains and harmonics, suspension
# resonances). The likelihood weights every bin by ``1/S_n(f)``, so the lines are down-weighted automatically.
#
# ## The run config
#
# The prior covers the event comfortably: detector-frame chirp mass 20–40 ``M_\odot``, aligned spins up to 0.9,
# distance uniform in volume out to 1.5 Gpc, and a ±50 ms window. The likelihood options:
#
# - phase and distance marginalization, as in [Your first analysis](01_first_analysis.md);
# - `time_reference = "H1"`: the sampled time is the arrival time at Hanford, not at the geocentre. That
#   decouples it from the sky position;
# - `time_ref_frequency = 35`: the sampled time is when the signal passes 35 Hz, not the coalescence time, which
#   is an extrapolation and is strongly correlated with the masses. `time_ref_offset` recentres the window.
#   These three settings make the posterior much rounder for the sampler. Note the consequence: the time row
#   of the output is not ``t_c``.

config = """
[event]
trigger_time = $trigger_time
duration = 4.0
post_trigger = 2.0
psd_segment = 1024.0
f_min = 20.0
f_max = 512.0

[[detectors]]
name = "H1"
strain_path = '$h1_path'

[[detectors]]
name = "L1"
strain_path = '$l1_path'

[model]
name = "IMRPhenomXAS"

[prior]
mc = [20.0, 40.0]
q = [0.25, 1.0]
chi1 = [-0.9, 0.9]
chi2 = [-0.9, 0.9]
dL = [0.05, 1.5]
t_c = [-0.05, 0.05]
distance = "volume"
masses = "components"

[likelihood]
marginalize_phase = true
marginalize_distance = true
time_reference = "H1"
time_ref_frequency = 35.0
time_ref_offset = 0.12283266110168832

[sampler]
type = "nuts"
method = "smc"
device = "$DEVICE"
nwalkers = $NPARTICLES
seed = 42
init = "prior"
smc_nfinal = 4
smc_moves = "rw"
smc_max_mutate = 30
smc_online_kde = true
smc_independence_tries = 2

[output]
dir = '$outdir'
"""
cfgpath = joinpath(outdir, "config.toml")
write(cfgpath, config);

# `masses = "components"` makes the prior uniform in the detector-frame component masses, as in the LVK analyses,
# while the sampler still works in chirp mass and mass ratio.
#
# ## Run

include(joinpath(PKG, "scripts", "run_from_config.jl"))
isfile(joinpath(outdir, "chain.jls")) || main(cfgpath);

# ## The posterior

c = deserialize(joinpath(outdir, "chain.jls"))
X = reshape(c.chain, size(c.chain, 1), :)
row(n) = X[findfirst(==(n), c.names), :]
mc, q = row("mc"), row("q")
M = mc ./ (q ./ (1 .+ q) .^ 2) .^ (3 / 5)
m1, m2 = M ./ (1 .+ q), M .* q ./ (1 .+ q)
ours = (; mc, q, m1, m2, chi_eff=(row("chi1") .* m1 .+ row("chi2") .* m2) ./ M, dL=1000 .* row("dL"),
        cos_theta_jn=row("cos_theta_jn"))
labels = Dict(:mc => "𝓜 [M⊙]", :q => "q", :m1 => "m₁ [M⊙]", :m2 => "m₂ [M⊙]", :chi_eff => "χ_eff",
              :dL => "d_L [Mpc]", :cos_theta_jn => "cos θ_JN")
pairplot(PairPlots.Series((; ours.m1, ours.m2, ours.chi_eff, ours.dL, ours.cos_theta_jn);
                          label="IMRPhenomXAS, $NPARTICLES particles"); labels)

# Medians and 90% intervals. All masses are in the detector frame; [Source frame and
# cosmology](06_source_frame_cosmology.md) converts them.

for k in keys(ours)
    x = ours[k]
    @printf("%-13s %9.3f  [%9.3f, %9.3f]\n", k, median(x), quantile(x, 0.05), quantile(x, 0.95))
end

# The inclination posterior prefers face-off (``\cos\theta_{JN} \approx -1``), with a small secondary lobe near
# face-on. Two detectors of nearly the same orientation cannot tell the two apart well, and each lobe has its own
# correlation with the distance.
#
# ## Evidence for a signal
#
# `smc_summary.txt` gives the log-evidence `logZ` of the signal model. The noise-only hypothesis has no
# parameters, so its log-evidence is just ``-\frac12\langle d, d\rangle``. Their difference is the log Bayes
# factor for a signal:

logZ = parse(Float64, split(first(filter(startswith("logZ ="), readlines(joinpath(outdir, "smc_summary.txt")))), "=")[2])
lnZ_noise = -sum(2 * (d.freqs[2] - d.freqs[1]) * sum(abs2.(d.strain) ./ d.psd) for d in data)
@printf("logZ(signal) = %.1f, logZ(noise) = %.1f, ln BF = %.1f\n", logZ, lnZ_noise, logZ - lnZ_noise)

# A log Bayes factor in the hundreds: overwhelming evidence. (Its size is set by the SNR, roughly SNR²/2 minus an
# Occam penalty for the prior volume.)
#
# ## Comparison with GWTC-2.1
#
# The LVK publishes its posterior samples. `fetch_posterior_samples` downloads the preferred GWTC-2.1 release
# (cached after the first time). That file uses the cosmological distance prior (uniform in comoving volume and
# source-frame time), whereas our run used ``p(d_L)\propto d_L^2``. To compare like with like, reweight our
# samples to the cosmological prior with [`reweight_to_source_frame`](@ref). This is exactly how the release's
# `_cosmo` samples are made from its `_nocosmo` ones. The release analysed precessing models (IMRPhenomXPHM,
# SEOBNRv4PHM), so expect close but not identical spins and inclination.

if COMPARE_LVK
    release = fetch_posterior_samples("GW150914")
    lvk = load_posterior_samples(release, "C01:IMRPhenomXPHM")
    keep = reweight_to_source_frame(Xoshiro(1), ours.dL)
    ours_cosmo = map(x -> x[keep], ours)
    theirs = (; mc=lvk["chirp_mass"], q=lvk["mass_ratio"], chi_eff=lvk["chi_eff"], dL=lvk["luminosity_distance"])
    cols = (:mc, :q, :chi_eff, :dL)
    fig = pairplot(PairPlots.Series(NamedTuple{cols}(map(k -> ours_cosmo[k], cols)); label="this run (reweighted)"),
                   PairPlots.Series(theirs; label="GWTC-2.1 IMRPhenomXPHM"); labels)
    display(fig)
    for k in cols
        a, b = ours_cosmo[k], theirs[k]
        @printf("%-8s ours %8.3f [%8.3f, %8.3f]   GWTC-2.1 %8.3f [%8.3f, %8.3f]\n", k, median(a), quantile(a, 0.05),
                quantile(a, 0.95), median(b), quantile(b, 0.05), quantile(b, 0.95))
    end
end

#md # The documentation build skips this comparison to avoid the download; run the notebook
#md # `05_gw150914.ipynb` to see it.
#
# ## Next steps
#
# - [Working with results](03_working_with_results.md): diagnostics, seeds and comparisons for this run.
# - [Source frame and cosmology](06_source_frame_cosmology.md): the source-frame masses and redshift of GW150914.
# - [Production runs on a GPU](07_gpu_production.md): IMRPhenomXPHM and SEOBNRv5PHM with the LVK's PSDs, priors
#   and calibration model.
