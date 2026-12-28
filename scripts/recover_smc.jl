# Outputs for an SMC run that sampled but died before writing them (`smc_dump_stages`): the population of the last stage at beta = 1 as one draw
# per walker, with (curve, d_L) reconstructed as the run would have. These are the end-of-ladder particles, without the recorded draws of the
# final phase, so a recovered run has fewer samples than a finished one and says so in recovered_from_stage.txt.
#   julia -t 8 --project=<run env> scripts/recover_smc.jl <run dir> [stage]    (from the paper directory, the config's paths are relative to it)
# With draws_before_reconstruction.jls (a run that died in the (curve, d_L) reconstruction, after the recorded phase) nothing is
# lost: the recorded draws are reconstructed (thinned by `smc_recon_samples`), with the run's own random stream, and the same files are written as by a finished
# run (prior weights included):
#   ... scripts/recover_smc.jl <run dir> draws <config>
using CUDA, Random, Printf, TOML, Serialization
const RSC = Module(:RSRecover)
Base.include(RSC, joinpath(@__DIR__, "run_from_config.jl"))
const GBR = RSC.GravitationalWaveBayes

dir = ARGS[1]
sdir = joinpath(dir, "stages")
from_draws = length(ARGS) >= 2 && ARGS[2] == "draws"
stage = from_draws ? 0 : length(ARGS) >= 2 ? parse(Int, ARGS[2]) : maximum(parse(Int, match(r"stage_(\d+)", f)[1]) for f in readdir(sdir))
st = from_draws ? deserialize(joinpath(dir, "draws_before_reconstruction.jls")) : deserialize(joinpath(sdir, "stage_$stage.jls"))
from_draws || st.beta == 1 || error("stage $stage has beta = $(st.beta), not 1")
cfgp = length(ARGS) >= 3 ? ARGS[3] : joinpath(dir, "config_requested.toml")
cfg = TOML.parsefile(cfgp)
data = RSC._build_detector_data(cfg)
model = RSC._lookup(RSC._MODELS, cfg["model"]["name"], "model")
haskey(cfg["model"], "prec_version") && (model = RSC.IMRPhenomXPHM(cfg["model"]["prec_version"]))
cc = cfg["calibration"]
calp = RSC.calibration_prior(cc["priors"], [d.detector.prefix for d in data], data[1].freqs)
calmarg = (; RSC.calibration_curves(calp, Int(get(cc, "ncurves", 1000)); rng = Random.Xoshiro(Int(get(cc, "curve_seed", 1))))..., prior = calp)
prior = RSC._parse_prior(cfg; ncal = 0)
lik = RSC._parse_likelihood_opts(cfg, data, prior; model, ref_intrinsic = nothing)
freqs = RSC._representative_freqs(data)
pos = Matrix{Float64}(st.positions)
# (a stage dump holds the sampler's rows: as `_run_smc` does for its outputs, back to the physical phase.)
# (`smc_phase_sky`: row 7 back to phase', and the shear the dump was taken in)
if !from_draws && get(st, :phase_sky, nothing) !== nothing
    RSC._phase_from_sky!(pos, RSC._phase_sky_from_tuple(st.phase_sky, prior))
end
fsh = !from_draws && get(st, :phase_sky, nothing) !== nothing ? RSC._shear_from_tuple(st.shear) : RSC._phase_shear_spec(cfg["sampler"], prior)
(RSC._shear_on(fsh) && !from_draws) && RSC._phase_unshear!(pos, fsh, prior)       # (the recorded draws are already physical)
nw = size(pos, 2)
pe = RSC._pe_config(Float64, freqs, nw, 1.0e-3, 1, lik)
dg = length(data) == 1 ? data[1] : data
seed = Int(cfg["sampler"]["seed"])
curve_ll = RSC._recon_curve_loglik(model, true, dg, pe, nw, calmarg.C; prior, spin_amax = RSC._spin_amax(cfg))
if from_draws
    (; chain, keep) = RSC._thin_recorded(Array{Float64,3}(st.chain), Int(get(cfg["sampler"], "smc_recon_samples", 40000)))
    rng = Random.Xoshiro(hash((seed, "marginalized")))
    GBR.BatchedNUTS.reconstruct_marginalized!(pos, dg, pe, model; rng, curve_loglik = curve_ll)
    kchain = zeros(Int, size(chain, 2), size(chain, 3))
    GBR.BatchedNUTS.reconstruct_marginalized!(chain, dg, pe, model; rng, curve_loglik = curve_ll, curves = kchain)
    RSC._write_calmarg_draws(dir, kchain, calmarg)
    RSC._write_outputs(dir, cfgp, size(pos, 1); positions = pos, logp = Vector{Float64}(st.logp), chain, nwarmup = 0)
    rm(joinpath(dir, "prior_weights.jls"); force = true)
    RSC._source_frame_weights(dir, cfg, prior, (; chain))
    open(joinpath(dir, "recovered_from_draws.txt"), "w") do io
        println(io, "draws = ", size(chain, 2) * size(chain, 3))
        println(io, "reconstructed_states = ", collect(keep))
        println(io, "note = recorded draws (", length(keep), " of ", size(st.chain, 3), " states); only the reconstruction was rerun")
    end
    println("RECOVERED ", dir, ", ", size(chain, 2) * size(chain, 3), " recorded draws")
    exit(0)
end
kidx = zeros(Int, nw, 1)
GBR.BatchedNUTS.reconstruct_marginalized!(pos, dg, pe, model; rng = Random.Xoshiro(hash((seed, "marginalized"))), curve_loglik = curve_ll, curves = view(kidx, :, 1))
RSC._write_calmarg_draws(dir, kidx, calmarg)
RSC._write_outputs(dir, cfgp, size(pos, 1); positions = pos, logp = Vector{Float64}(st.ll), chain = reshape(copy(pos), size(pos, 1), nw, 1), nwarmup = 0)
open(joinpath(dir, "recovered_from_stage.txt"), "w") do io
    println(io, "stage = ", stage); println(io, "beta = ", st.beta); println(io, "particles = ", nw)
    println(io, "note = end-of-ladder population, no recorded final-phase draws; the run died in post-processing")
end
println("RECOVERED ", dir, " stage ", stage, ", ", nw, " particles")
