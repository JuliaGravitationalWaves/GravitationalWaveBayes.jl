using Test
using GravitationalWaveBayes
using GravitationalWaveBayes: smc_sample, NUTSConfig, NUTSBounds
using Random
using Statistics
using Serialization

# `smc_sample(...; adapt_tries = true)`: the mode-jump / independence tries per draw set between RW stages from each move
# type's movement per cost (`stage_tries`: ESJD = sum of squared standardized displacements of accepted moves) against the
# random-walk step's. (Global tries with ~1% acceptance can otherwise take most of the wall time.)

const _AT = GravitationalWaveBayes.NUTSCore

@testset "adapt_tries: the try-count rule" begin
    @test _AT._adapt_try_count(8, 1, 10, 0.5, 1.0, 1.0) == 4          # below the RW's: halve
    @test _AT._adapt_try_count(1, 1, 10, 0.0, 1.0, 1.0) == 1          # ... never below the floor
    @test _AT._adapt_try_count(3, 2, 10, 0.1, 1.0, 1.0) == 2
    @test _AT._adapt_try_count(4, 1, 10, 2.5, 1.0, 1.0) == 8          # above 2x the RW's: double
    @test _AT._adapt_try_count(8, 1, 10, 2.5, 1.0, 1.0) == 10         # ... up to the configured tries
    @test _AT._adapt_try_count(4, 1, 10, 1.5, 1.0, 1.0) == 4          # in between: keep
    @test _AT._adapt_try_count(4, 1, 10, 1.5, 1.0, 2.0) == 2          # factor 2: below 2x the RW's halves
    @test _AT._adapt_try_count(4, 1, 10, NaN, 1.0, 1.0) == 4          # no measurement (no tries): keep
    @test _AT._adapt_try_count(4, 1, 10, 0.0, 0.0, 1.0) == 4
    # displacement: standardized, periodic rows by the shortest wrapped difference
    ds = _AT._DispScale([1.0, 0.5], (; periodic = [false, true], lo = [0.0, 0.0], hi = [1.0, 2pi]))
    @test _AT._disp2(ds, reshape([0.0, 0.1], 2, 1), 1, [2.0, 2pi - 0.1]) ≈ 4 + (0.5 * 0.2)^2
end


# A costly likelihood (as a waveform model's): busy work per column, so wall time follows the likelihood columns.
_busy(x) = (a = 0.0; for i in 1:400; a += sin(i * x[1]); end; 1e-300 * a)

# A Gaussian in a box (log Z known) with an online proposal fitted to the pool: `infl` x the weighted sds, centred
# `shift` sds off the weighted mean, plus a 10% uniform-box component.
const _GD = 3; const _GBOX = 5.0
const _GM = [0.5, -1.0, 2.0]; const _GSD = [0.3, 0.2, 0.4]
const _GEXACT = 0.5 * _GD * log(2pi) + sum(log, _GSD) - _GD * log(2 * _GBOX)
_glg(x) = -0.5 * sum(abs2, (x .- _GM) ./ _GSD)
_gllk(ll, pos) = (for w in axes(pos, 2); ll[w] = _glg(view(pos, :, w)) + _busy(view(pos, :, w)); end; ll)
_gbox(lp, pos) = (for w in axes(pos, 2); lp[w] = all(abs.(view(pos, :, w)) .<= _GBOX) ? 0.0 : -Inf; end; lp)
function _gfit(infl, shift)
    return function (pool, W)
        sg0 = sqrt.(max.((pool .- pool * W) .^ 2 * W, 1e-8))
        mu = pool * W .+ shift .* sg0; sg = infl .* sg0
        a, lbox = 0.1, -_GD * log(2 * _GBOX)
        lqg(x) = -0.5 * sum(abs2, (x .- mu) ./ sg) - sum(log, sg) - 0.5 * _GD * log(2pi)
        logq! = (lq, g, pos) -> (for w in axes(pos, 2)
                                     A, B = log(a) + lbox, log1p(-a) + lqg(view(pos, :, w)); mm = max(A, B)
                                     lq[w] = mm + log(exp(A - mm) + exp(B - mm))
                                 end; fill!(g, 0.0); nothing)
        sample(r, k) = reduce(hcat, [rand(r) < a ? _GBOX .* (2 .* rand(r, _GD) .- 1) : mu .+ sg .* randn(r, _GD) for _ in 1:k])
        return (; sample, logq_and_grad! = logq!)
    end
end
const _GCFG = NUTSConfig{Float64}(; max_treedepth = 4, nwarmup = 0, bounds = NUTSBounds(fill(-_GBOX, _GD), fill(_GBOX, _GD)))
_grun(seed, prop; n = 256, kw...) = (rng = Random.Xoshiro(seed);
                                     smc_sample(_GBOX .* (2 .* rand(rng, _GD, n) .- 1), _gllk, nothing, zeros(n); cfg = _GCFG, rng,
                                                moves = :rw, logprior! = _gbox, nfinal = 8, online_proposal = prop,
                                                online_pool_max = 1000, independence_tries = 8, kw...))
_trace(r) = [(round(t.beta; sigdigits = 3), t.ind_tries, t.next_ind_tries, round(t.ind.acc / max(t.ind.tries, 1); digits = 4),
              round(t.ind.eff / t.rw.eff; sigdigits = 3)) for t in r.stage_tries]

@testset "adapt_tries: a poor online proposal loses its tries, log Z stays exact" begin
    poor = _gfit(5.0, 3.0)                       # 5x too wide and 3 sds off: rarely accepted, little movement per cost
    n = 256
    for cost in (:evals, :time)
        rs = [_grun(40 + k, poor; adapt_tries = true, adapt_tries_cost = cost) for k in 1:3]
        println("  Gaussian, poor proposal, cost :$cost: logZ ", round.([x.logZ for x in rs]; digits = 3), " (exact ",
                round(_GEXACT; digits = 3), "); seed 41 [beta, ind tries -> next, ind acc, eff ind / eff rw]: ", _trace(rs[1]))
        for x in rs
            @test length(x.stage_tries) == x.nstages + 1 && x.stage_tries[end].recorded
            @test all(t -> 1 <= t.ind_tries <= 8 && 1 <= t.next_ind_tries <= 8, x.stage_tries)
            @test x.stage_tries[end].ind_tries == x.stage_tries[end-1].next_ind_tries   # the recorded phase: last stage's
            @test x.independence_tries == x.stage_tries[end].ind_tries <= 2             # the tries went down
            # the records' tries match tries per draw x particles x draws (once a proposal exists)
            @test all(t -> t.ind.tries == 0 || t.ind.tries == t.ind_tries * n * t.draws, x.stage_tries)
        end
        @test abs(mean(x.logZ for x in rs) - _GEXACT) < 0.15
    end
    # the same through the batched path (`ind_llk`: tries x N columns per call)
    widths = Int[]
    rb = _grun(41, poor; adapt_tries = true, adapt_tries_cost = :evals, ind_llk = (ll, X) -> (push!(widths, size(X, 2)); _gllk(ll, X)))
    @test rb.independence_tries <= 2 && all(w -> w % n == 0 && w <= 8n, widths) && minimum(widths) < 8n
    @test abs(rb.logZ - _GEXACT) < 0.3
    # tries pinned at their maximum (min = max): the adaptation is a no-op and the run is bit-identical to adapt_tries off
    off = _grun(41, poor)
    pinned = _grun(41, poor; adapt_tries = true, adapt_tries_min = 8)
    @test pinned.beta_schedule == off.beta_schedule && pinned.logZ == off.logZ && pinned.chain == off.chain
    @test all(t -> t.ind_tries == 8, pinned.stage_tries) && all(t -> t.ind_tries == 8, off.stage_tries)
    @test _grun(41, poor; adapt_tries = false).logZ == off.logZ
end

@testset "adapt_tries: good proposals keep their tries (low acceptance is not uselessness)" begin
    # a well-fitted proposal on the Gaussian: independence draws decorrelate a particle at once
    for cost in (:evals, :time)
        rs = [_grun(60 + k, _gfit(1.5, 0.0); adapt_tries = true, adapt_tries_cost = cost) for k in 1:3]
        println("  Gaussian, fitted proposal, cost :$cost: logZ ", round.([x.logZ for x in rs]; digits = 3), " (exact ",
                round(_GEXACT; digits = 3), "); seed 61 [beta, ind tries -> next, ind acc, eff ind / eff rw]: ", _trace(rs[1]))
        for x in rs
            @test all(t -> t.ind_tries == 8 && t.next_ind_tries == 8, x.stage_tries)
            @test all(t -> isnan(t.ind.eff) || t.ind.eff > t.rw.eff, x.stage_tries)
        end
        @test abs(mean(x.logZ for x in rs) - _GEXACT) < 0.15
    end
    # The twisted Gaussian of test_smc_mix_coupling.jl with a diagonal Gaussian fitted to the pool: it cannot follow the
    # banana and is accepted only ~4% of the time at beta = 1, but the random walk crawls along the curve (its ESJD per
    # column is ~14x lower), so the independence tries are worth keeping.
    d, n, box = 4, 256, 12.0
    s = [1.0, 0.1, 0.5, 0.5]; b = 1.5
    lg(x) = (y2 = x[2] + b * (x[1]^2 - s[1]^2); -0.5 * ((x[1] / s[1])^2 + (y2 / s[2])^2 + (x[3] / s[3])^2 + (x[4] / s[4])^2))
    llk(ll, pos) = (for w in axes(pos, 2); ll[w] = lg(view(pos, :, w)); end; ll)
    lp(l, pos) = (for w in axes(pos, 2); l[w] = all(abs.(view(pos, :, w)) .<= box) ? 0.0 : -Inf; end; l)
    function diag_gauss(pool, W)
        mu = pool * W; sg = sqrt.(max.((pool .- mu) .^ 2 * W, 1e-8))
        logq! = (lq, g, pos) -> (for w in axes(pos, 2); lq[w] = -0.5 * sum(abs2, (view(pos, :, w) .- mu) ./ sg) - sum(log, sg); end;
                                 fill!(g, 0.0); nothing)
        return (; sample = (r, k) -> mu .+ sg .* randn(r, length(mu), k), logq_and_grad! = logq!)
    end
    cfg = NUTSConfig{Float64}(; max_treedepth = 4, nwarmup = 0, bounds = NUTSBounds(fill(-box, d), fill(box, d)))
    rng = Random.Xoshiro(42)
    r = smc_sample(box .* (2 .* rand(rng, d, n) .- 1), llk, nothing, zeros(n); cfg, rng, moves = :rw, logprior! = lp, nfinal = 10,
                   rw_de = 0.0, online_proposal = diag_gauss, online_pool_max = 2000, independence_tries = 8, adapt_tries = true,
                   adapt_tries_cost = :evals)
    println("  banana, diagonal-Gaussian proposal: [beta, ind tries -> next, ind acc, eff ind / eff rw]: ", _trace(r))
    fin = r.stage_tries[end]
    @test fin.ind.acc / fin.ind.tries < 0.1 && fin.ind.eff > 2 * fin.rw.eff
    @test all(t -> t.ind_tries == 8 && t.next_ind_tries == 8, r.stage_tries)
end

@testset "adapt_tries: checkpoint / resume reproduces an uninterrupted run; argument checks" begin
    # deterministic cost (`:evals`): the adapted tries and the records are part of the state
    run(seed; kw...) = _grun(seed, _gfit(5.0, 3.0); adapt_tries = true, adapt_tries_cost = :evals, kw...)
    states = NamedTuple[]
    full = run(7; checkpoint = st -> push!(states, st))
    k = findfirst(st -> st.it_tries < 8, states)
    @test k !== nothing && k < length(states)       # resumed from a stage whose tries had already moved
    io = IOBuffer(); serialize(io, states[k]); seekstart(io)
    res = run(99; resume = deserialize(io))
    @test res.positions == full.positions && res.chain == full.chain && res.logZ == full.logZ
    @test res.beta_schedule == full.beta_schedule && res.independence_tries == full.independence_tries
    key(t) = (t.beta, t.recorded, t.draws, t.ind_tries, t.next_ind_tries, t.ind.acc, t.ind.esjd, t.rw.acc, t.rw.eff, t.ind.eff)
    @test isequal(map(key, res.stage_tries), map(key, full.stage_tries))     # (isequal: NaN efficiency before a proposal exists)
    n = 256
    lpg = (g, l, pos, msk) -> nothing
    @test_throws ArgumentError smc_sample(rand(_GD, n), _gllk, lpg, zeros(n); cfg = _GCFG, logprior! = _gbox, adapt_tries = true)
    @test_throws ArgumentError smc_sample(rand(_GD, n), _gllk, lpg, zeros(n); cfg = _GCFG, moves = :rw, logprior! = _gbox,
                                          nuts_beta = 0.5, adapt_tries = true)
    @test_throws ArgumentError run(1; adapt_tries_min = 0)
    @test_throws ArgumentError run(1; adapt_tries_cost = :walltime)
    @test_throws ArgumentError run(1; adapt_tries_factor = 0.0)
end

# Delayed acceptance with jumps and independence tries (the bimodal toy of test_smc_delayed_acceptance.jl): both kinds
# are measured from the one `_da_tries!` call (time split by columns), adapted within bounds, and the minor mode keeps its
# weight.
@testset "adapt_tries with delayed acceptance: jumps and independence tries, minor-mode weight" begin
    w2 = 0.25; m1 = [-2.0, 0.0, 0.5]; m2 = [2.0, 1.0, -0.5]; s1 = [0.2, 0.3, 0.25]; s2 = [0.15, 0.1, 0.2]
    lse(a, b) = (mm = max(a, b); mm + log(exp(a - mm) + exp(b - mm)))
    lg(x) = lse(log(1 - w2) - 0.5 * sum(abs2, (x .- m1) ./ s1) - sum(log, s1), log(w2) - 0.5 * sum(abs2, (x .- m2) ./ s2) - sum(log, s2))
    box(lp, X) = (for w in axes(X, 2); lp[w] = all(x -> abs(x) <= 6, view(X, :, w)) ? 0.0 : -Inf; end; lp)
    llk(ll, X) = (for w in axes(X, 2); ll[w] = all(x -> abs(x) <= 6, view(X, :, w)) ? lg(view(X, :, w)) + _busy(view(X, :, w)) : -Inf; end; ll)
    sur(s, X) = (for w in axes(X, 2); s[w] = all(x -> abs(x) <= 6, view(X, :, w)) ? 1.3 * lg(view(X, :, w) .- [0.15, -0.1, 0.1]) : -Inf; end; s)
    qm = [0.0, 0.3, 0.0]; qs = [2.2, 0.8, 0.8]
    q = (; sample = (r, k) -> qm .+ qs .* randn(r, 3, k),
           logq_and_grad! = (lq, g, X) -> (for w in axes(X, 2); lq[w] = -0.5 * sum(abs2, (view(X, :, w) .- qm) ./ qs); end; nothing))
    n = 1024
    cfg = NUTSConfig{Float64}(; max_treedepth = 4, nwarmup = 0, bounds = NUTSBounds(fill(-6.0, 3), fill(6.0, 3)))
    fr = Float64[]
    for seed in 1:2, cost in (:evals, :time)
        rng = Random.Xoshiro(30 + seed)
        res = smc_sample(12 .* rand(rng, 3, n) .- 6, llk, nothing, zeros(n); cfg, rng, moves = :rw, logprior! = box,
                         nfinal = 10, mode_jumps = true, mode_jump_tries = 8, online_proposal = (P, W) -> q,
                         independence_tries = 8, da_llk = sur, da_full_llk = llk, adapt_tries = true, adapt_tries_min = 2,
                         adapt_tries_cost = cost, adapt_tries_cheap_cost = 0.3)
        seed == 1 && println("  bimodal + DA, cost :$cost: [beta, jump tries -> next, ind tries -> next, eff jump / rw, eff ind / rw]: ",
                             [(round(t.beta; sigdigits = 3), t.jump_tries, t.next_jump_tries, t.ind_tries, t.next_ind_tries,
                               round(t.jump.eff / t.rw.eff; sigdigits = 3), round(t.ind.eff / t.rw.eff; sigdigits = 3))
                              for t in res.stage_tries])
        @test all(t -> 2 <= t.jump_tries <= 8 && 2 <= t.ind_tries <= 8, res.stage_tries)
        @test res.da.cheap_cols_j + res.da.cheap_cols_i <= res.da.cheap_cols
        @test res.da.full_cols_j + res.da.full_cols_i <= res.da.full_cols
        @test any(t -> t.jump.tries > 0 && t.jump.sec > 0 && t.ind.sec > 0 && t.jump.cols > 0, res.stage_tries)
        push!(fr, mean(res.chain[1, :, :] .> 0))
    end
    # a poor independence proposal (3x wider, off-centre) under DA: its tries go down, the jumps' are set separately
    qp = (; sample = (r, k) -> (qm .+ [0.0, 0.0, 3.0]) .+ 3 .* qs .* randn(r, 3, k),
            logq_and_grad! = (lq, g, X) -> (for w in axes(X, 2)
                                                lq[w] = -0.5 * sum(abs2, (view(X, :, w) .- qm .- [0.0, 0.0, 3.0]) ./ (3 .* qs))
                                            end; nothing))
    rng = Random.Xoshiro(33)
    res = smc_sample(12 .* rand(rng, 3, n) .- 6, llk, nothing, zeros(n); cfg, rng, moves = :rw, logprior! = box, nfinal = 10,
                     mode_jumps = true, mode_jump_tries = 8, online_proposal = (P, W) -> qp, independence_tries = 8, da_llk = sur,
                     da_full_llk = llk, adapt_tries = true, adapt_tries_cost = :evals, adapt_tries_cheap_cost = 0.3)
    println("  bimodal + DA, poor proposal: [beta, jump tries -> next, ind tries -> next, ind acc, eff jump / rw, eff ind / rw]: ",
            [(round(t.beta; sigdigits = 3), t.jump_tries, t.next_jump_tries, t.ind_tries, t.next_ind_tries,
              round(t.ind.acc / max(t.ind.tries, 1); digits = 4), round(t.jump.eff / t.rw.eff; sigdigits = 3),
              round(t.ind.eff / t.rw.eff; sigdigits = 3)) for t in res.stage_tries])
    @test res.independence_tries <= 2 && all(t -> 1 <= t.ind_tries <= 8 && 1 <= t.jump_tries <= 8, res.stage_tries)
    push!(fr, mean(res.chain[1, :, :] .> 0))
    println("  bimodal + DA minor-mode weight (exact ", w2, "): ", round.(fr; digits = 4))
    @test all(abs.(fr .- w2) .< 0.07) && abs(mean(fr) - w2) < 0.04
end
