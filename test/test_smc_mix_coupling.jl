using Test
using GravitationalWaveBayes
using GravitationalWaveBayes: smc_sample, NUTSConfig, NUTSBounds
using GravitationalWaveBayes.NUTSCore: smc_convergence
using Random
using Statistics

# `smc_sample(...; mix_coupling = true)`: the beta schedule listens to the mutations (a stage that used its draw cap short of
# `disp_target` makes the next increment smaller), and `smc_convergence`, the run verdict written to smc_summary.txt.
# (GW151226 with IMRPhenomXPHM entered beta = 1 unmixed after a few large steps at max_mutate 100.)

_st(beta, draws, cap, move; row = 1) = (; beta = Float64(beta), draws, cap, move = Float64(move), row)

@testset "smc_convergence: verdicts on run shapes" begin
    # converged GW150914 XPHM: one capped stage early (beta 0.057, t_c), then mixed to beta = 1
    good = [_st(0.018, 100, 100, 0.92), _st(0.057, 100, 100, 0.35), _st(0.08, 100, 100, 0.89), _st(0.53, 46, 100, 1.0),
            _st(1.0, 19, 100, 1.01)]
    @test smc_convergence(good; final_ess_target = 1.0e4, final_ess_stop = 1.05e4, rhat = 1.2) == ("ok", String[])
    # GW151226 XPHM (cap 100): the last three stages capped, beta = 1 at 0.23 of disp_target, Rhat 1.59
    bad = [_st(0.46, 100, 100, 0.88), _st(0.56, 18, 100, 1.0), _st(0.62, 100, 100, 0.34), _st(0.70, 100, 100, 0.35),
           _st(1.0, 100, 100, 0.23; row = 10)]
    v, why = smc_convergence(bad; final_ess_target = 1.0e4, final_ess_stop = NaN, rhat = 1.59)
    @test v == "fail"
    @test any(occursin("beta = 1 stage", r) for r in why)
    @test any(occursin("Rhat", r) for r in why)
    @test any(occursin("ESS target", r) for r in why)
    @test count(occursin("stage at beta", r) for r in why) == 2           # the capped late stages (beta 0.62, 0.70)
    # GW190425 seed 45 (converged at Rhat 1.27, beta = 1 stage capped at 0.68): a warning, not a failure
    marg = [_st(0.43, 74, 100, 1.0), _st(0.86, 100, 100, 0.27), _st(1.0, 100, 100, 0.68)]
    v, why = smc_convergence(marg; final_ess_target = 1.0e4, final_ess_stop = 1.1e4, rhat = 1.27)
    @test v == "warn"
    @test length(why) == 2
    # Rhat alone; no ESS target set; an uncapped short last stage is fine whatever its move
    @test smc_convergence(good; rhat = 1.35)[1] == "warn"
    @test smc_convergence(good; rhat = 1.6)[1] == "fail"
    # sampled only noise: mixed, ESS reached, low Rhat, but far below the fiducial (GW200115 XPHM)
    v, why = smc_convergence(good; final_ess_target = 1.0e4, final_ess_stop = 1.2e4, rhat = 1.07, peak_gap = 56.2)
    @test v == "fail" && length(why) == 1 && occursin("missed the peak", why[1])
    @test smc_convergence(good; rhat = 1.2, peak_gap = 8.0)[1] == "ok"
    @test smc_convergence([_st(1.0, 30, 100, 0.2)])[1] == "ok"
    @test smc_convergence(typeof(_st(1, 1, 1, 1))[])[1] == "ok"
end

# A twisted ("banana") Gaussian: x2 -> x2 + b (x1^2 - s1^2) has unit Jacobian, so log Z is the Gaussian's. With a tight draw
# cap the random walk cannot follow the curve within a stage: the uncoupled schedule takes the weights' steps regardless.
@testset "SMC: mix_coupling adds stages where the mutations fall short, log Z stays exact" begin
    d, box, n = 4, 12.0, 512
    s = [1.0, 0.1, 0.5, 0.5]; b = 1.5
    function lg(x)
        y2 = x[2] + b * (x[1]^2 - s[1]^2)
        return -0.5 * ((x[1] / s[1])^2 + (y2 / s[2])^2 + (x[3] / s[3])^2 + (x[4] / s[4])^2)
    end
    loglik(ll, pos) = (for w in axes(pos, 2); ll[w] = lg(view(pos, :, w)); end; ll)
    logprior(lp, pos) = (for w in axes(pos, 2); lp[w] = all(abs.(view(pos, :, w)) .<= box) ? 0.0 : -Inf; end; lp)
    exact = 0.5 * d * log(2pi) + sum(log, s) - d * log(2box)
    cfg = NUTSConfig{Float64}(; max_treedepth = 4, nwarmup = 0, bounds = NUTSBounds(fill(-box, d), fill(box, d)))
    run(seed; kw...) = (rng = Random.Xoshiro(seed);
                        smc_sample(box .* (2 .* rand(rng, d, n) .- 1), loglik, nothing, zeros(n); cfg, rng, moves = :rw,
                                   logprior! = logprior, nfinal = 10, max_mutate = 6, rw_de = 0.0, kw...))
    off = [run(80 + k) for k in 1:4]
    on = [run(80 + k; mix_coupling = true) for k in 1:4]
    zoff = mean(r.logZ for r in off); zon = mean(r.logZ for r in on)
    capped(r) = count(m -> m.draws >= m.cap && m.move < 1, r.stage_mix)
    println("  banana d=4, max_mutate 6 (mean of 4 seeds): logZ exact ", round(exact; digits = 3), ", uncoupled ", round(zoff; digits = 3),
            " (", mean(r.nstages for r in off), " stages, ", mean(capped.(off)), " capped unmixed), coupled ", round(zon; digits = 3),
            " (", mean(r.nstages for r in on), " stages, ", mean(capped.(on)), " capped unmixed)")
    for r in vcat(off, on)
        @test r.beta_schedule[end] == 1.0
        @test length(r.stage_mix) == r.nstages
        @test all(m -> m.draws <= m.cap == 6, r.stage_mix)
        @test r.stage_mix[end].beta == 1.0
    end
    @test all(capped(r) >= 1 for r in off)                         # the toy does produce unmixed stages
    @test mean(r.nstages for r in on) > mean(r.nstages for r in off)  # ... and coupling responds with more stages
    @test abs(zon - exact) < 0.3
    # coupling off = the schedule of the weights alone: the same seed reproduces itself
    @test run(81).beta_schedule == off[1].beta_schedule
end

# The online proposal's training pool reaches the stage callback (smc_dump_stages saves a subsample of it), and the recorded
# phase logs its acceptance per stored state: [random walk, independence, mode jumps].
@testset "SMC: training pool in the stage callback, per-state acceptance of the recorded phase" begin
    d, box, n = 3, 5.0, 256
    m = [0.5, -1.0, 2.0]; sd = [0.3, 0.2, 0.4]
    lg(x) = -0.5 * sum(abs2, (x .- m) ./ sd)
    loglik(ll, pos) = (for w in axes(pos, 2); ll[w] = lg(view(pos, :, w)); end; ll)
    logprior(lp, pos) = (for w in axes(pos, 2); lp[w] = all(abs.(view(pos, :, w)) .<= box) ? 0.0 : -Inf; end; lp)
    # weighted Gaussian fit (diagonal, sds inflated 1.5x) + 10% uniform box
    function build(pool, W)
        mu = pool * W; sg = 1.5 .* sqrt.(max.((pool .- mu) .^ 2 * W, 1e-8))
        a, lbox = 0.1, -d * log(2box)
        lqg(x) = -0.5 * sum(abs2, (x .- mu) ./ sg) - sum(log, sg) - 0.5d * log(2pi)
        logq! = (lq, g, pos) -> (for w in axes(pos, 2)
                                     A, B = log(a) + lbox, log1p(-a) + lqg(view(pos, :, w)); mm = max(A, B)
                                     lq[w] = mm + log(exp(A - mm) + exp(B - mm))
                                 end; fill!(g, 0.0); nothing)
        sample(r, k) = reduce(hcat, [rand(r) < a ? box .* (2 .* rand(r, d) .- 1) : mu .+ sg .* randn(r, d) for _ in 1:k])
        return (; sample, logq_and_grad! = logq!)
    end
    cfg = NUTSConfig{Float64}(; max_treedepth = 4, nwarmup = 0, bounds = NUTSBounds(fill(-box, d), fill(box, d)))
    seen = Any[]
    cb = (stage, info) -> push!(seen, (; np = length(info.pool), nll = length(info.pool_ll), pb = info.pool_beta, beta = info.beta,
                                        ok = all(length(p) == d for p in info.pool)))
    run(; kw...) = (rng = Random.Xoshiro(5);
                    smc_sample(box .* (2 .* rand(rng, d, n) .- 1), loglik, nothing, zeros(n); cfg, rng, moves = :rw,
                               logprior! = logprior, nfinal = 8, online_proposal = build, online_pool_max = 1000, kw...))
    r1 = run(; callback = cb)
    @test length(seen) == r1.nstages
    @test all(s -> s.np > 0 && s.np == s.nll && s.pb == s.beta && s.ok, seen)
    fa = r1.final_state_accept
    @test length(fa) == size(r1.chain, 3) == 8
    @test all(t -> 0 < t[1] < 1, fa)                          # random walk
    @test all(t -> isfinite(t[2]) && 0 <= t[2] <= 1, fa)      # independence moves were tried every state
    @test mean(t[2] for t in fa) > 0.2                        # (a good proposal on a Gaussian: high acceptance)
    @test all(t -> isnan(t[3]), fa)                           # no mode jumps configured
    # reading the pool in the callback does not touch the sampler's stream
    r2 = run()
    @test r2.beta_schedule == r1.beta_schedule && r2.logZ == r1.logZ
end
