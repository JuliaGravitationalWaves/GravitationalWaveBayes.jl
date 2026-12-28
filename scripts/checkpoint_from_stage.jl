# An `smc_checkpoint.jls` made from the stage dumps of another run (`sampler.smc_dump_stages`), so that a run with other sampler
# settings can start at that stage (`sampler.smc_resume = true`) instead of at the prior: cheap A/Bs of the later stages.
#   julia --project=. scripts/checkpoint_from_stage.jl <old run dir> <stage k> <new config.toml> <step> [logZ=0]
# <old run dir>: holds stages/stage_1.jls .. stage_k.jls and, unless `old_config=<toml>` is given, config_used.toml (its phase shear is undone and
# the new config's applied). <step>: the old run's random-walk scale at stage k ("step=" of its log line). Writes
# <output.dir of the new config>/smc_checkpoint.jls; run from the directory the new config's paths are relative to.
# The old stages' mixing is not in the dumps either: the new run's convergence verdict covers the stages it runs itself, and says so ("warn").
# Kept: population, log-likelihoods, beta, the proposal's training pool, the mode-jump vectors (learned again from the dumps, in the new
# coordinates). Not kept: ancestors (1:n), counters, the warm-start flow (the first stage fits from scratch), the random stream. Give both
# arms of an A/B such a start. Random-walk runs from the prior, without relative binning, chi_eff coordinate or sampled calibration.
# Phase coordinate (`smc_phase_sky`): a dump holds its `phase_sky` frame (`nothing` = phase'); row 7 is mapped to the new
# config's (`_phase_sky_from_cfg`).
isdefined(@__MODULE__, :_run_smc) || include(joinpath(@__DIR__, "run_from_config.jl"))

# The new run's shear at the restart: its configured one; with `smc_phase_shear_fit` the fit the run itself would have made after
# the last dumped stage (`_shear_fit_hook`, same per-stage RNG), started from the configured shear. `phase_sky`: the new run's
# `PhaseSky`; its fit is that of v (order 2), so row 7 goes to the new run's coordinate whatever the dump's was.
function _ckpt_start_shear(d, so, sampler, pr; phase_sky=nothing)
    sn = _phase_shear_spec(sampler, pr)
    o = _shear_fit_opts((; phase_shear_fit=Bool(get(sampler, "smc_phase_shear_fit", false)),
                         phase_shear_fit_min_r=Float64(get(sampler, "smc_phase_shear_fit_min_r", 0.15)),
                         phase_shear_fit_gain=Float64(get(sampler, "smc_phase_shear_fit_gain", 0.05)),
                         phase_shear_fit_width=Float64(get(sampler, "smc_phase_shear_fit_width", 24.0))))
    o === nothing && return sn
    sd = haskey(d, :shear) ? _shear_from_tuple(d.shear) : so
    Y = Matrix{Float64}(d.positions)
    pold = _phase_sky_from_tuple(get(d, :phase_sky, nothing), pr)
    pold === nothing || _phase_from_sky!(Y, pold)
    X = _phase_shear!(_phase_unshear!(Y, sd, pr), sn, pr)
    phase_sky === nothing || _phase_to_sky!(X, phase_sky)
    new, info = _shear_fit(X, sn, pr, o; rng=Random.Xoshiro(hash(("checkpoint_from_stage", "phase shear fit"))),
                           order=phase_sky === nothing ? 1 : 2)
    println("checkpoint_from_stage: phase-shear fit on the last stage: held-out R ", round(info.r0; digits=3), " -> ", round(info.r; digits=3), ", ",
            info.reason, new === nothing ? "" : "; start " * _shear_str(new))
    return new === nothing ? sn : new
end

function checkpoint_from_stages(dumps, old_sampler, sampler, pr; step, logZ=0.0, seed=0, phase_sky=nothing)
    for s in (old_sampler, sampler)
        (Bool(get(s, "smc_chi_eff_reparam", false)) || haskey(s, "smc_reference") || Bool(get(s, "relative_binning", false)) || get(s, "smc_moves", "nuts") != "rw") &&
            throw(ArgumentError("checkpoint_from_stage: random-walk runs from the prior without relative binning or smc_chi_eff_reparam only"))
    end
    # `phase_sky`: the new run's `PhaseSky` (`_phase_sky_from_cfg`), `nothing` for phase'
    haskey(sampler, "smc_phase_sky") == (phase_sky !== nothing) ||
        throw(ArgumentError("checkpoint_from_stage: smc_phase_sky $(haskey(sampler, "smc_phase_sky") ? "set" : "unset") in the new config, phase frame $(phase_sky === nothing ? "not " : "")given"))
    for e in dumps
        (get(e, :phase_sky, nothing) === nothing && haskey(old_sampler, "smc_phase_sky")) &&
            throw(ArgumentError("checkpoint_from_stage: the old run has smc_phase_sky but its stage dumps carry no phase frame"))
    end
    so = _phase_shear_spec(old_sampler, pr); sn = _ckpt_start_shear(dumps[end], so, sampler, pr; phase_sky)
    # (a dump of a run with `smc_phase_shear_fit` carries the shear it was taken in)
    function conv(e, X)
        Y = Matrix{Float64}(X)
        pold = _phase_sky_from_tuple(get(e, :phase_sky, nothing), pr)
        pold === nothing || _phase_from_sky!(Y, pold)
        _phase_shear!(_phase_unshear!(Y, haskey(e, :shear) ? _shear_from_tuple(e.shear) : so, pr), sn, pr)
        phase_sky === nothing || _phase_to_sky!(Y, phase_sky)
        return Y
    end
    d = dumps[end]; X = conv(d, d.positions); np, n = size(X)
    deltas = Vector{Vector{Float64}}()
    if Bool(get(sampler, "smc_mode_jumps", false))
        get(sampler, "smc_mode_jump_learn", "kmeans") == "tails" || throw(ArgumentError("checkpoint_from_stage: smc_mode_jump_learn = \"tails\" only"))
        rn = np >= 15 ? _PARAM_NAMES_15 : _PARAM_NAMES_11
        rows = [findfirst(==(r), rn) for r in get(sampler, "smc_mode_jump_rows", filter(in(rn), _MODE_JUMP_ROWS))]
        amax = get(sampler, "_spin_amax", nothing)
        tq = Any[_mode_jump_tail_quantity(String(q), rn, amax) for q in sampler["smc_mode_jump_tails"]]
        for e in dumps
            e.beta >= get(sampler, "smc_mode_jump_learn_beta", 0.06) || continue
            NUTSCore._mode_jump_tails!(deltas, conv(e, e.positions), rows, _sampled_space_bounds(pr), tq,
                                       Float64.(get(sampler, "smc_mode_jump_tail_frac", [0.02, 0.05])), Int(get(sampler, "smc_mode_jump_tail_min", 8)),
                                       Int(get(sampler, "smc_mode_jump_tail_pcs", 0)))
        end
    end
    P = d.pool === nothing ? nothing : conv(d, d.pool.positions)
    smc = (; nparams=np, stage=length(dumps), beta=Float64(d.beta), positions=X, ll=Vector{Float64}(d.ll), ancestor=collect(1:n), logZ=Float64(logZ),
           schedule=vcat(0.0, [Float64(e.beta) for e in dumps]), metric=NUTSCore.DenseMetric(Matrix{Float64}(LinearAlgebra.I, np, np)),
           eps_=Float64(step), nuts_eps=0.5, nuts_started=false, lat_eps=0.5, x_set=false, stage_latent=false, hsteps=(NaN, NaN),
           total_ll=0, total_leap=0, block_evals=0, last_k=1, accept_hist=Float64[], last_move=(NaN, 0),
           pool=P === nothing ? zeros(np, 0) : P, pool_ll=P === nothing ? Float64[] : Vector{Float64}(d.pool.ll),
           pool_beta=P === nothing ? 0.0 : Float64(d.pool.beta), counters=ntuple(_ -> 0, 9), mj_deltas=deltas, mj_tries=Int(get(sampler, "smc_mode_jump_tries", 12)),
           cross=(0, 0), da_st=NUTSCore._da_nt(NUTSCore._DAStats()), rng=Random.Xoshiro(hash((seed, "stage checkpoint"))), mix_f=1.0,
           stage_mix=@NamedTuple{beta::Float64, draws::Int, cap::Int, move::Float64, row::Int}[], it_tries=Int(get(sampler, "smc_independence_tries", 1)),
           stage_tries=NUTSCore._TriesRec[], seconds=0.0, has_proposal=false, mid=nothing)
    return (; smc, flow_prev=nothing, shear=_shear_tuple(sn), phase_sky=_phase_sky_tuple(phase_sky))
end

function _ckpt_main(args)
    kv = Dict(split(a, "=")[1] => split(a, "="; limit=2)[2] for a in args[5:end])
    dir, k, newf, step = args[1], parse(Int, args[2]), args[3], parse(Float64, args[4])
    old = TOML.parsefile(get(kv, "old_config", joinpath(dir, "config_used.toml"))); new = TOML.parsefile(newf)
    old["prior"] == new["prior"] || error("the two configs have different priors")
    get(new["sampler"], "smc_resume", false) || error("the new config needs sampler.smc_resume = true")
    dumps = [Serialization.deserialize(joinpath(dir, "stages", "stage_$j.jls")) for j in 1:k]
    pr = _parse_prior(new; ncal=0)
    ck = checkpoint_from_stages(dumps, old["sampler"], merge(new["sampler"], Dict{String,Any}("_spin_amax" => _spin_amax(new))), pr; step,
                                logZ=parse(Float64, get(kv, "logZ", "0")), seed=Int(new["sampler"]["seed"]),
                                phase_sky=_phase_sky_from_cfg(new, pr))
    out = joinpath(new["output"]["dir"], "smc_checkpoint.jls")
    isfile(out) && error("$out exists")
    mkpath(dirname(out)); Serialization.serialize(out, ck)
    println("wrote ", out, ": stage ", k, ", beta ", round(ck.smc.beta; sigdigits=5), ", ", size(ck.smc.positions, 2), " particles, pool ",
            length(ck.smc.pool), ", ", length(ck.smc.mj_deltas), " mode-jump vectors, shear (f, k, mc0) = ", ck.shear,
            ck.phase_sky === nothing ? "" : ", phase row as phase' - s arg R_$(ck.phase_sky.det) / 2 (s = $(ck.phase_sky.s))")
end
abspath(PROGRAM_FILE) == @__FILE__() && _ckpt_main(ARGS)
