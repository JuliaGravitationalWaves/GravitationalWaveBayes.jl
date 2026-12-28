using Test, Random, Serialization, Statistics, LinearAlgebra
using GravitationalWaveBayes
using GravitationalWaveBayes: smc_sample, NUTSConfig, NUTSBounds
const _SNC = GravitationalWaveBayes.NUTSCore
using GravitationalWaveBayes.NUTSCore: smc_convergence

# `smc_sample`'s `control`: a run saved at any draw of a tempering stage or of the recorded phase, and continued by another process from
# the serialized state alone, gives exactly the uninterrupted run; `:finish` ends the recorded phase with what it has.
const _SD = 3
const _SLO, _SHI = [-10.0, -10.0, 0.0], [10.0, 10.0, 2pi]
const _SCFG = NUTSConfig{Float64}(; max_treedepth=5, nwarmup=0, bounds=NUTSBounds(_SLO, _SHI; periodic=[false, false, true]))
# two modes in x1, correlated with x2; x3 periodic
_sll1(x) = let a = -0.5 * ((x[1] - 3) / 0.3)^2, b = log(0.3) - 0.5 * ((x[1] + 3) / 0.3)^2
    max(a, b) + log1p(exp(-abs(a - b))) - 0.5 * ((x[2] - 0.5 * x[1]) / 0.2)^2 + 2 * cos(x[3] - 1)
end
_sllk(l, X) = (for w in axes(X, 2); l[w] = _sll1(view(X, :, w)); end; l)
_sprior(l, X) = (for w in axes(X, 2); l[w] = all(_SLO .<= view(X, :, w) .<= _SHI) ? 0.0 : -Inf; end; l)
# an online proposal with state of its own (a fitted Gaussian): the caller saves the fit and rebuilds the closure from it
function _sprop(F)
    m, L = F
    sample(r, n) = (X = m .+ L * randn(r, _SD, n); X[3, :] .= mod.(X[3, :], 2pi); X)
    logq!(lq, g, X) = (Z = L \ (X .- m); for w in eachindex(lq); lq[w] = -0.5 * sum(abs2, view(Z, :, w)) - logdet(L); end; fill!(g, 0.0); nothing)
    return (; sample, logq_and_grad! = logq!)
end
function _sfit(fit)
    return function (P, W)
        m = vec(P * W); D = P .- m
        fit[] = (m, cholesky(Symmetric(1.5 .* (D .* W') * D' + 1e-6I)).L)
        return _sprop(fit[])
    end
end
const _SBASE = (; moves=:rw, logprior! = _sprior, min_mutate=3, max_mutate=12, nfinal=12, rw_thin=3, target_cess=0.7, independence_tries=3,
                online_pool_max=400, mode_jumps=true, mode_jump_rows=[1, 2], mode_jump_tries=4, mode_jump_learn=:tails, mode_jump_tail_min=4,
                mode_jump_learn_beta=0.0, mode_jump_tail_frac=[0.1, 0.2], mode_jump_tail_pcs=0)
_spos0(seed) = _SLO .+ (_SHI .- _SLO) .* rand(Xoshiro(seed), _SD, 96)
_srun(seed, fit; kw...) = smc_sample(_spos0(seed), _sllk, nothing, zeros(96); cfg=_SCFG, rng=Xoshiro(seed), online_proposal=_sfit(fit), _SBASE..., kw...)
_disk(x) = (io = IOBuffer(); serialize(io, x); seekstart(io); deserialize(io))
# stop when `at(info)`; returns the state as another process would read it
function _interrupt(at, run)
    saved = Ref{Any}(nothing); fit = Ref{Any}(nothing)
    err = try
        run(fit; checkpoint=st -> (saved[] = _disk((; smc=st, fit=fit[]))), control=i -> at(i) ? :stop : :go)
        nothing
    catch e
        e
    end
    return saved[], err
end
_resume(ck, run; kw...) = (f = Ref{Any}(ck.fit); run(f; resume=ck.smc, resume_proposal=() -> _sprop(f[]), kw...))
function _same(a, b)
    @test a.positions == b.positions && a.ll == b.ll && a.logp == b.logp
    @test a.chain == b.chain && a.logZ == b.logZ && a.beta_schedule == b.beta_schedule
    @test a.n_loglik == b.n_loglik && a.step_size == b.step_size && a.accept == b.accept && a.nstages == b.nstages
    @test a.stage_mix == b.stage_mix && a.ancestors_unique == b.ancestors_unique && isequal(a.final_ess_trace, b.final_ess_trace)
    @test isequal(a.final_state_accept, b.final_state_accept) && a.mode_jump_evals == b.mode_jump_evals
    @test a.independence_accept == b.independence_accept && a.mode_jump_accept == b.mode_jump_accept
    key(t) = (t.beta, t.recorded, t.draws, t.jump_tries, t.ind_tries, t.next_jump_tries, t.next_ind_tries, t.rw.acc, t.rw.tries, t.rw.esjd,
              t.jump.acc, t.jump.tries, t.jump.esjd, t.ind.acc, t.ind.tries, t.ind.esjd)
    @test isequal(map(key, a.stage_tries), map(key, b.stage_tries))
    @test length(a.final_state_seconds) == length(b.final_state_seconds) && issorted(a.final_state_seconds)
end

const _SVARIANTS = (
    ("plain", (;)),
    ("adaptive tries + jump frequency, ESS stop", (; adapt_tries=true, adapt_tries_cost=:evals, mode_jump_adapt=(1, 0.05), final_ess_target=250.0,
                                                   final_ess_check=2)),
    ("delayed acceptance", (; da_llk=(l, X) -> (_sllk(l, X); l .*= 0.9; l), da_full_llk=_sllk)),
    ("batched independence tries", (; ind_llk=_sllk)))
@testset "stop and resume at every kind of point = the uninterrupted run ($name)" for (name, extra) in _SVARIANTS
    run(seed) = (fit; kw...) -> _srun(seed, fit; extra..., kw...)
    infos = Any[]
    full = run(5)(Ref{Any}(nothing))
    asked = run(5)(Ref{Any}(nothing); checkpoint=st -> nothing, control=i -> (push!(infos, i); iseven(i.draw) ? :save : :go))
    _same(asked, full)                                                # asking and saving change nothing
    st = filter(i -> i.phase === :stage, infos); fi = filter(i -> i.phase === :final, infos)
    last_stage = maximum(i.stage for i in infos)
    @test last_stage >= 4 && length(fi) >= 4
    @test any(i -> i.phase === :stage && i.beta == 1, infos)
    pts = Any[first(st), st[findfirst(i -> i.stage == 2 && i.draw == 2, st)], st[findlast(i -> i.stage == last_stage, st)],
              infos[findfirst(i -> i.phase === :boundary && i.stage == 2, infos)], first(fi), fi[4], fi[end]]
    for p in pts
        hit(i) = i.phase === p.phase && i.stage == p.stage && i.draw == p.draw
        ck, err = _interrupt(hit, run(5))
        @test err isa _SNC.SMCStopped && err.stage == p.stage && err.draw == p.draw
        @test (ck.smc.mid === nothing) == (p.phase === :boundary)
        _same(_resume(ck, run(99)), full)                             # another seed and start: only the state counts
    end
    # interrupted twice, in a stage and in the recorded phase
    ck, _ = _interrupt(i -> i.phase === :stage && i.stage == 3, run(5))
    saved = Ref{Any}(nothing); f = Ref{Any}(ck.fit)
    @test_throws _SNC.SMCStopped run(99)(f; resume=ck.smc, resume_proposal=() -> _sprop(f[]), checkpoint=s -> (saved[] = _disk((; smc=s, fit=f[]))),
                                         control=i -> i.phase === :final && i.draw == 4 ? :stop : :go)
    _same(_resume(saved[], run(98)), full)
end

@testset "finish now" begin
    full = _srun(5, Ref{Any}(nothing)); fit = Ref{Any}(nothing); saved = Ref{Any}(nothing)
    r = _srun(5, fit; checkpoint=s -> (saved[] = _disk((; smc=s, fit=fit[]))), control=i -> :finish)      # asked from the first stage on
    @test r.finished_early && !full.finished_early
    @test size(r.chain, 3) == 4 && r.chain == full.chain[:, :, 1:4]                                       # not before 4 recorded states
    @test r.beta_schedule == full.beta_schedule && r.logZ == full.logZ
    v, why = smc_convergence(r.stage_mix; finished_early=true)
    @test v != "ok" && any(occursin("ended early", w) for w in why)
    _same(_resume(saved[], (f; kw...) -> _srun(99, f; kw...)), full)                                      # and it can still be continued
end

@testset "argument checks" begin
    @test_throws ArgumentError _srun(5, Ref{Any}(nothing); control=i -> :go)
    ck, _ = _interrupt(i -> i.phase === :final && i.draw == 7, (f; kw...) -> _srun(5, f; kw...))
    @test_throws ArgumentError _srun(5, Ref{Any}(nothing); resume=ck.smc)                                 # no proposal to go on with
    @test_throws ArgumentError _resume(ck, (f; kw...) -> _srun(5, f; kw..., rw_thin=2))
    @test_throws ArgumentError _resume(ck, (f; kw...) -> _srun(5, f; kw..., nfinal=2))
end

# ---- the config runner (scripts/run_from_config.jl): request files, the checkpoint on disk with the flow's fit, death between two saves
const RSV = Module(:RSmcSave)
Base.include(RSV, joinpath(@__DIR__, "..", "scripts", "run_from_config.jl"))
const _SFS = collect(20.0:1.0:128.0)
function _sdata()
    g = RSV.GravitationalWaveData.gmst(1126259462.4); S = 1.0e-46 .* (1 .+ (40 ./ _SFS) .^ 4 .+ (_SFS ./ 150) .^ 2); r = MersenneTwister(5)
    hp, hc = RSV.GravitationalWaveforms.hphc(RSV.IMRPhenomXHM(), _SFS, 30.0, 22.0, 0.1, -0.1, 1.0, 1.2, 1.1; f_ref=_SFS[1])
    return map([RSV.GravitationalWaveData.H1, RSV.GravitationalWaveData.L1]) do det
        Fp, Fc = RSV.GravitationalWaveData.antenna_response_gmst(RSV.GravitationalWaveData.geometry(det), 1.2, 0.2, 0.6, g)
        nse = sqrt.(S ./ 4) .* complex.(randn(r, length(_SFS)), randn(r, length(_SFS))) ./ sqrt(2)
        RSV.LikelihoodData(_SFS, nse .+ (Fp .* hp .+ Fc .* hc) .* cis.(-2pi .* _SFS .* 0.002), S, det, 1126259462.4)
    end
end
const _SDATA = _sdata()
const _SPR = RSV.GWPrior{Float64}(; nrows=11, bounds=Dict("mc" => (20.0, 26.0), "q" => (0.4, 1.0), "chi1" => (-0.5, 0.5), "chi2" => (-0.5, 0.5),
                                                          "dL" => (0.2, 3.0), "t_c" => (-0.03, 0.03)))
function _cfgrun(dir; seed=21, opts=(;), kw...)
    smc_opts = (; moves="rw", max_mutate=10, min_mutate=9, nfinal=7, rw_thin=2, target_cess=0.5, dense=false, phase_shear=100.0, phase_shear_mc=3.0,
                sky_ring=true, independence_tries=2, opts..., kw...)
    return RSV._run_smc(_SDATA, RSV.IMRPhenomXHM(); nwalkers=32, step_size=1e-3, max_treedepth=4, rng=Xoshiro(seed), enforce_bounds=true, outdir=dir,
                        lik_opts=(; time_reference=1), prior=_SPR, device="cpu", smc_opts)[1]
end
_caught(f) = try f(); nothing catch e; e end
_eqrun(a, b) = a.positions == b.positions && a.chain == b.chain && a.logp == b.logp && a.logZ == b.logZ
const _SFLOW = (; online_flow=true, online_pool_max=1000, flow_steps=15, flow_layers=2, flow_hidden=8, flow_warm=true)

@testset "runner: request files and crashes ($name)" for (name, opts) in (("flow proposal", _SFLOW), ("KDE proposal", (; online_kde=true, online_pool_max=300)))
    full = _cfgrun(mktempdir(); opts)
    @test !full.finished_early && size(full.chain, 3) == 7
    d = mktempdir(); touch(joinpath(d, "REQUEST_STOP"))
    e = _caught(() -> _cfgrun(d; opts))
    @test e isa RSV.NUTSCore.SMCStopped && e.stage == 1 && e.draw == 1
    @test !isfile(joinpath(d, "REQUEST_STOP")) && !isfile(joinpath(d, "smc_running.txt")) && !isfile(joinpath(d, "smc_checkpoint.jls.tmp"))
    # dies right after a periodic save, in stage 2 and later in the recorded phase; every time a new process resumes
    e = _caught(() -> _cfgrun(d; opts, seed=1, resume=true, checkpoint_minutes=0, _stop_after=(2, 4)))
    @test e isa ErrorException && deserialize(joinpath(d, "smc_checkpoint.jls")).smc.mid.k == 4
    touch(joinpath(d, "REQUEST_STOP"))                     # left over from the job that was killed: ignored
    touch(joinpath(d, "REQUEST_FINISH"))                   # waits for 4 recorded states, then the outputs are written
    r = _cfgrun(d; opts, seed=2, resume=true)
    @test r.finished_early && size(r.chain, 3) == 4 && r.chain == full.chain[:, :, 1:4] && r.logZ == full.logZ
    @test !isfile(joinpath(d, "REQUEST_FINISH"))
    s = read(joinpath(d, "smc_summary.txt"), String)
    @test occursin("finished_early = true", s) && occursin("ended early", s)
    @test _eqrun(_cfgrun(d; opts, seed=3, resume=true), full)      # continued after all
end

@testset "runner: save on request, no checkpoint wanted, request script" begin
    d = mktempdir(); touch(joinpath(d, "REQUEST_SAVE"))
    r = _cfgrun(d)
    @test !isfile(joinpath(d, "REQUEST_SAVE")) && isfile(joinpath(d, "smc_checkpoint.jls"))
    d2 = mktempdir(); @test _eqrun(_cfgrun(d2; checkpoint=false), r) && !isfile(joinpath(d2, "smc_checkpoint.jls"))
    if Sys.which("bash") !== nothing && !Sys.iswindows()
        sh = joinpath(@__DIR__, "..", "scripts", "smc_request.sh")
        p = run(`sleep 30`; wait=false); write(joinpath(d2, "smc_running.txt"), "$(getpid(p))\n")
        @test success(`bash $sh stop $d2`) && isfile(joinpath(d2, "REQUEST_STOP"))
        @test !success(`bash $sh stop $d2 3`)
        kill(p); wait(p)
        @test success(`bash $sh stop $d2 3`)
    end
end
