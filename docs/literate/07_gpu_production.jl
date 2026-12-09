# # Production runs on a GPU
#
# This tutorial runs the full GW150914 analyses: precessing higher-mode models on real data, matched to the
# GWTC-2.1 release (PE-release PSDs, LVK priors, calibration marginalized). It then compares the result with the
# published LVK posterior. It needs an NVIDIA GPU and takes from tens of minutes to a few hours per run, so the
# documentation build does not execute it. The code is the same as in the notebook `07_gpu_production.ipynb`.
#
# Before a GPU run, test its config at small size on the CPU (see [Large studies](../guide/studies.md)).

#nb import Pkg; Pkg.activate(@__DIR__); Pkg.instantiate()

using CUDA                      # load before the driver so the CUDA extension activates
CUDA.functional() || error("no usable CUDA GPU")
using GravitationalWaveBayes, GravitationalWaveData
using Printf, Random, Serialization, Statistics, TOML
using CairoMakie, PairPlots

const PKG = pkgdir(GravitationalWaveBayes)
include(joinpath(PKG, "scripts", "run_from_config.jl"))

# Cache the compiled kernels on disk, so a second session (or the next run in a study) skips the multi-minute
# compile. Set this before the first kernel compiles.
ENV["GRAVITATIONALWAVEBAYES_KERNEL_CACHE"] = "1"

# ## Settings
#
# `MODEL` picks one of the repository's GW150914 production configs. The XPHM config reproduces the
# GWTC-2.1 `C01:IMRPhenomXPHM` analysis. `NPARTICLES` overrides the particle count: 1024 is the production value
# for the precessing models; 256 is a quick look.

MODEL = "xphm"           # "xphm", "seobnrv5phm", "xhm", "xas"
NPARTICLES = 1024
SEED = 44
configs = Dict(
    "xphm" => "gw150914_h1l1_xphm223_r2_matched_calmarg_s44_cuda.toml",
    "seobnrv5phm" => "gw150914_h1l1_seobnrv5phm_r3_matched_calmarg_s44_cuda.toml",
    "xhm" => "gw150914_h1l1_xhm_speed_jaxprior_best_s44_cuda.toml",
    "xas" => "gw150914_h1l1_xas_smc4096_cuda.toml",
)

# ## Data
#
# The matched configs read the GWOSC 16 kHz event strain resampled to 2048 Hz (`data/*_lal2048.hdf5`), and the
# release PSDs and calibration envelopes in `data/gwtc21_gw150914/`. `data/README.md` describes how those strain
# files are made. The 4 kHz GWOSC files work with every config after you change `strain_path`. They give
# slightly different PSDs and so a slightly different posterior. Here we point the config at the 4 kHz files,
# downloaded by GravitationalWaveData:

h1 = fetch_open_data("H1", 1126256640, 1126260736)
l1 = fetch_open_data("L1", 1126256640, 1126260736)

cfg = TOML.parsefile(joinpath(PKG, "scripts", "configs", configs[MODEL]))
for d in cfg["detectors"]
    d["strain_path"] = d["name"] == "H1" ? h1 : l1
    haskey(d, "psd_file") && (d["psd_file"] = joinpath(PKG, d["psd_file"]))
end
haskey(cfg, "calibration") && (cfg["calibration"]["priors"] = joinpath(PKG, cfg["calibration"]["priors"]))
cfg["sampler"]["nwalkers"] = NPARTICLES
cfg["sampler"]["seed"] = SEED
outdir = joinpath(pwd(), "runs", "gw150914_$(MODEL)_$(NPARTICLES)_s$(SEED)")
cfg["output"]["dir"] = outdir
mkpath(outdir)
cfgpath = joinpath(outdir, "config.toml")
open(io -> TOML.print(io, cfg), cfgpath, "w")
print(read(cfgpath, String))

# ## Run
#
# The driver prints one line per SMC stage (β, log-evidence, acceptance). A finished run directory is reused, so
# rerunning the notebook only reloads it.

isfile(joinpath(outdir, "chain.jls")) || @time main(cfgpath)
print(read(joinpath(outdir, "smc_summary.txt"), String))

# ## Posterior in physical parameters
#
# These configs use the LVK isotropic spin prior, so the spin rows hold the unit-ball coordinate `y`. Map them to
# spins with `isotropic_spins!` before computing anything spin-related (see
# [Working with results](03_working_with_results.md)).

c = deserialize(joinpath(outdir, "chain.jls"))
X = reshape(c.chain, size(c.chain, 1), :)
amax = get(cfg["prior"], "spin_max", 0.99)
get(cfg["prior"], "spins", "ball") == "isotropic" && (X = isotropic_spins!(similar(X), X, amax))
row(n) = X[findfirst(==(n), c.names), :]
mc, q = row("mc"), row("q")
m1 = mc .* (1 .+ q) .^ (1 / 5) ./ q .^ (3 / 5); m2 = q .* m1
chi_eff = (row("chi1") .* m1 .+ row("chi2") .* m2) ./ (m1 .+ m2)
ours = (; mc, q, chi_eff, dL=1000 .* row("dL"), cos_theta_jn=row("cos_theta_jn"))

# ## Compare with GWTC-2.1
#
# GravitationalWaveData downloads and caches the LVK's preferred GWTC-2.1 PE release (about 300 MB). Its samples use
# the cosmological distance prior, while these configs sample with ``p(d_L) \propto d_L^2``, so reweight ours first
# with [`reweight_to_source_frame`](@ref) (see [Source frame and cosmology](06_source_frame_cosmology.md)). The
# release's `chirp_mass` is the detector-frame one, like ours.

keep = reweight_to_source_frame(Xoshiro(1), ours.dL)
ours = map(x -> x[keep], ours)
release = fetch_posterior_samples("GW150914")
lvk = load_posterior_samples(release, "C01:IMRPhenomXPHM")
theirs = (; mc=lvk["chirp_mass"], q=lvk["mass_ratio"], chi_eff=lvk["chi_eff"], dL=lvk["luminosity_distance"],
          cos_theta_jn=cos.(lvk["theta_jn"]))

pairplot(PairPlots.Series(ours; label="GravitationalWaveBayes $(MODEL)", color=Makie.wong_colors()[1]),
         PairPlots.Series(theirs; label="GWTC-2.1 C01:IMRPhenomXPHM", color=Makie.wong_colors()[2]))

# Medians and 90% intervals side by side:

for k in keys(ours)
    a, b = ours[k], theirs[k]
    @printf("%-14s %8.3f [%8.3f, %8.3f]   %8.3f [%8.3f, %8.3f]\n", k, median(a), quantile(a, 0.05),
            quantile(a, 0.95), median(b), quantile(b, 0.05), quantile(b, 0.95))
end

# The repository's `scripts/compare_lvk.jl` prints the same comparison for several run directories at once.
#
# ## Next steps
#
# - Repeat with two or three `SEED`s and compare `logZ` and the marginals: the run-to-run scatter is your Monte
#   Carlo error.
# - Run SEOBNRv5PHM and XPHM on the same data and compare their `logZ` for a Bayes factor between waveform models.
# - For many events or injections in one GPU session, see [Large studies](../guide/studies.md) and
#   [Injection studies](04_injection_studies.md).
