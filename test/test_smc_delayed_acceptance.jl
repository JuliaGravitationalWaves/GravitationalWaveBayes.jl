using Test
using GravitationalWaveBayes
using GravitationalWaveBayes: smc_sample, NUTSConfig, NUTSBounds
using Random
using Statistics
using LinearAlgebra
using Serialization

# Delayed acceptance (`smc_sample`'s `da_llk`, `SMCCore._da_tries!`), the adaptive jump frequency (`mode_jump_adapt`),
# the recorded phase's ESS stop (`final_ess_target`) and `da_width_router`.

const _DA = GravitationalWaveBayes.NUTSCore
const _DW = 0.25
const _DM1 = [-2.0, 0.0, 0.5]; const _DM2 = [2.0, 1.0, -0.5]
const _DS1 = [0.2, 0.3, 0.25]; const _DS2 = [0.15, 0.1, 0.2]
_dlse(a, b) = (m = max(a, b); m + log(exp(a - m) + exp(b - m)))
_dll(x) = _dlse(log(1 - _DW) - 0.5 * sum(abs2, (x .- _DM1) ./ _DS1) - sum(log, _DS1),
                log(_DW) - 0.5 * sum(abs2, (x .- _DM2) ./ _DS2) - sum(log, _DS2))
_dbox(lp, X) = (for w in axes(X, 2); lp[w] = all(x -> abs(x) <= 6, view(X, :, w)) ? 0.0 : -Inf; end; lp)
_dllk(ll, X) = (for w in axes(X, 2); ll[w] = all(x -> abs(x) <= 6, view(X, :, w)) ? _dll(view(X, :, w)) : -Inf; end; ll)
_dexact(rng, n) = reduce(hcat, (rand(rng) < _DW ? _DM2 .+ _DS2 .* randn(rng, 3) : _DM1 .+ _DS1 .* randn(rng, 3) for _ in 1:n))
# a poor surrogate: shifted, mis-scaled, and undefined (NaN) on a slab of the support
_dsur(x) = x[3] > 0.9 ? NaN : 1.3 * _dll(x .- [0.15, -0.1, 0.1])
_dsurk(s, X) = (for w in axes(X, 2); s[w] = all(x -> abs(x) <= 6, view(X, :, w)) ? _dsur(view(X, :, w)) : -Inf; end; s)
# independence proposal: one broad Gaussian over both modes (fixed)
const _DQM = [0.0, 0.3, 0.0]; const _DQS = [2.2, 0.8, 0.8]
_dq = (; sample = (r, n) -> _DQM .+ _DQS .* randn(r, 3, n),
         logq_and_grad! = (lq, g, X) -> (for w in axes(X, 2); lq[w] = -0.5 * sum(abs2, (view(X, :, w) .- _DQM) ./ _DQS); end; nothing))

@testset "delayed acceptance: the DA jump + independence kernel keeps exact draws exact (beta = 1)" begin
    rng = Xoshiro(11); n = 20000
    X0 = _dexact(rng, n)
    f0 = mean(X0[1, :] .> 0); m0 = vec(mean(X0; dims=2))
    deltas = [_DM2 .- _DM1, [0.3, -0.2, 0.1]]
    calls = Dict{Int,Int}()
    for batch in (n, 1)
        X = copy(X0); ll = _dllk(zeros(n), X); lb = zeros(n)
        sc = _dsurk(zeros(n), X); sc[.!isfinite.(sc)] .= ll[.!isfinite.(sc)]
        lqc = zeros(n)
        st = _DA._DAStats(); buf = _DA._da_buffers(Float64, 3, n)
        fcalls = Ref(0)
        full! = (l, Y) -> (fcalls[] += 1; @test size(Y, 2) <= n; _dllk(l, Y))
        for _ in 1:15
            _DA._da_tries!(X, ll, lb, sc, lqc, 1.0, 4, 4, deltas, 1:3, nothing, 0.5, 1.2, _dq, _dbox, _dsurk, full!, batch,
                           buf, st, rng)
        end
        @test st.tries_j == 15 * 4 * n && st.tries_i == 15 * 4 * n
        println("  DA kernel, batch $batch: jump accept ", round(st.acc_j / st.tries_j; digits=4), " (stage 1 ",
                round(st.pass_j / st.tries_j; digits=4), "), independence accept ", round(st.acc_i / st.tries_i; digits=4),
                " (stage 1 ", round(st.pass_i / st.tries_i; digits=4), "), full columns ", st.full_cols, " in ",
                st.full_calls, " calls")
        @test 0.003 < st.acc_j / st.tries_j < 0.5 && 0.003 < st.acc_i / st.tries_i < 0.5
        f = mean(X[1, :] .> 0)
        @test abs(f - f0) < 4 * sqrt(f0 * (1 - f0) / n) + 0.004
        @test all(abs.(vec(mean(X; dims=2)) .- m0) .< 0.03)
        @test ll ≈ _dllk(zeros(n), X)                          # tracked log-likelihoods are the states'
        s2 = _dsurk(zeros(n), X); ok = isfinite.(s2)
        @test sc[ok] ≈ s2[ok] && sc[.!ok] ≈ ll[.!ok]            # tracked surrogate: s, or the full value where s fails
        # full columns only for stage-1 survivors (plus the surrogate-undefined proposals, decided after their full call)
        @test st.full_cols >= st.pass_j + st.pass_i - 0 && st.full_cols < 0.6 * (st.tries_j + st.tries_i)
        @test st.full_calls == fcalls[]
        calls[batch] = st.full_calls
    end
    # batch 1 = synchronous rounds (one survivor call per try round: 15 x 8); batch n waits for every particle
    @test calls[1] == 15 * 8 && calls[n] < calls[1]
end

@testset "delayed acceptance: exact with a surrogate that favours the minor mode 20x; uncorrected screening is not" begin
    rng = Xoshiro(12); n = 20000
    X0 = _dexact(rng, n); f0 = mean(X0[1, :] .> 0)
    sur2(s, X) = (_dllk(s, X); for w in axes(X, 2); X[1, w] > 0 && (s[w] += 3.0); end; s)
    fr = Dict{Bool,Float64}()
    for corrected in (true, false)
        X = copy(X0)
        sc = sur2(zeros(n), X)
        ll = corrected ? _dllk(zeros(n), X) : copy(sc)      # uncorrected: the surrogate IS the target (no stage 2 effect)
        st = _DA._DAStats(); buf = _DA._da_buffers(Float64, 3, n)
        full! = corrected ? _dllk : sur2
        for _ in 1:15
            _DA._da_tries!(X, ll, zeros(n), sc, zeros(n), 1.0, 4, 4, [_DM2 .- _DM1], 1:3, nothing, 0.5, 1.2, _dq, _dbox,
                           sur2, full!, 1, buf, st, rng)
        end
        fr[corrected] = mean(X[1, :] .> 0)
    end
    println("  minor-mode weight, exact ", round(f0; digits=4), ": DA corrected ", round(fr[true]; digits=4),
            ", uncorrected ", round(fr[false]; digits=4))
    @test abs(fr[true] - f0) < 4 * sqrt(f0 * (1 - f0) / n) + 0.004
    @test fr[false] - f0 > 0.05
end

@testset "da_width_router: padding and chunking" begin
    seen = Int[]
    f(W) = (l, X) -> (@test size(X, 2) == W; push!(seen, W); l .= vec(sum(X; dims=1)); l)
    r, stats = _DA.da_width_router([(8, f(8)), (32, f(32))])
    for k in (1, 5, 8, 9, 32, 33, 70)
        X = randn(2, k); l = zeros(k)
        r(l, X)
        @test l ≈ vec(sum(X; dims=1))
    end
    @test stats[8] == 5 && stats[32] == 5      # 1, 5, 8 -> 8; 9, 32 -> 32; 33 = 32 + 1 (8); 70 = 32 + 32 + 6 (8)
end

@testset "smc_sample: delayed acceptance, adaptive jumps, ESS stop (bimodal, exact answers)" begin
    n = 512
    lo, hi = fill(-6.0, 3), fill(6.0, 3)
    cfg = NUTSConfig{Float64}(; max_treedepth=5, nwarmup=0, bounds=NUTSBounds(lo, hi))
    online = function (pool, W)
        w = W ./ sum(W); mu = pool * w
        L = cholesky(Symmetric((pool .- mu) * Diagonal(w) * (pool .- mu)' .* 1.44 + 1e-10I)).L
        return (; sample = (r, k) -> mu .+ L * randn(r, 3, k),
                  logq_and_grad! = (lq, g, X) -> (for j in axes(X, 2); lq[j] = -0.5 * sum(abs2, L \ (view(X, :, j) .- mu)); end; nothing))
    end
    base = (; moves=:rw, logprior! = _dbox, nfinal=10, rw_thin=5, max_mutate=60, online_proposal=online,
            online_pool_max=4n, independence_tries=6, mode_jumps=true, mode_jump_learn=:tails, mode_jump_tries=8,
            mode_jump_tails=[X -> X[1, :]], mode_jump_learn_beta=0.05)
    cnt = Ref(0); cntc = Ref(0)
    llk = (l, X) -> (cnt[] += size(X, 2); _dllk(l, X))
    sur = (s, X) -> (cntc[] += size(X, 2); _dsurk(s, X))
    exact = _dexact(Xoshiro(1), 40000); f0 = mean(exact[1, :] .> 0)
    fr = Dict{Symbol,Vector{Float64}}(); cols = Dict{Symbol,Vector{Int}}()
    for seed in 1:3, v in (:base, :da, :darw)
        rng = Xoshiro(70 + seed); cnt[] = 0
        # (CPU: survivors evaluated at their own width; `da_rw` also screens the RW step)
        dk = v === :base ? (;) : (; da_llk=sur, da_full_llk=llk, da_rw=v === :darw)
        res = smc_sample(lo .+ (hi .- lo) .* rand(rng, 3, n), llk, nothing, zeros(n); cfg, rng, base..., dk...)
        push!(get!(fr, v, Float64[]), mean(res.chain[1, :, :] .> 0))
        push!(get!(cols, v, Int[]), cnt[])
        if v !== :base
            @test res.da.full_cols < 0.5 * (res.da.tries_j + res.da.tries_i)
            @test res.da.cheap_cols > 0
            @test (v === :darw) == (res.da.tries_m > 0)
        end
    end
    println("  bimodal SMC minor-mode weight (exact ", round(f0; digits=4), "): ",
            Dict(k => round.(v; digits=4) for (k, v) in fr), "; full columns ", Dict(k => mean(v) for (k, v) in cols))
    for v in (:da, :darw)
        @test all(abs.(fr[v] .- f0) .< 0.06) && abs(mean(fr[v]) - f0) < 0.035
        @test mean(cols[v]) < 0.6 * mean(cols[:base])
    end
    @test mean(cols[:darw]) < mean(cols[:da])
    # adaptive jump frequency: tries set between stages within [tmin, mode_jump_tries]
    tries = Int[]
    res = smc_sample(lo .+ (hi .- lo) .* rand(Xoshiro(5), 3, n), _dllk, nothing, zeros(n); cfg, rng=Xoshiro(5), base...,
                     mode_jump_adapt=(2, 0.05), callback=(s, info) -> push!(tries, info.mode_jump_tries))
    @test all(t -> 2 <= t <= 8, tries) && 2 <= res.mode_jump_tries <= 8
    @test res.jump_cross > 0 && res.ind_cross > 0
    @test abs(mean(res.chain[1, :, :] .> 0) - f0) < 0.06
    @test_throws ArgumentError smc_sample(rand(3, n), _dllk, nothing, zeros(n); cfg, base..., mode_jump_adapt=(9, 0.05))
    @test_throws ArgumentError smc_sample(rand(3, n), _dllk, nothing, zeros(n); cfg, base..., da_llk=sur, mode_jump_batch=2)
    # DA is not wired for the NUTS stages of a hybrid: refused, not half-applied
    @test_throws ArgumentError smc_sample(rand(3, n), _dllk, (g, lp, pos, m) -> nothing, zeros(n); cfg, base..., da_llk=sur,
                                          nuts_beta=0.5)
    # ESS stop: a low target stops the recorded phase early (chain truncated), an unreachable one runs to nfinal
    r1 = smc_sample(lo .+ (hi .- lo) .* rand(Xoshiro(6), 3, n), _dllk, nothing, zeros(n); cfg, rng=Xoshiro(6), base...,
                    nfinal=20, final_ess_target=200.0, final_ess_check=2)
    @test size(r1.chain, 3) < 20 && r1.final_ess_stop >= 200
    r2 = smc_sample(lo .+ (hi .- lo) .* rand(Xoshiro(6), 3, n), _dllk, nothing, zeros(n); cfg, rng=Xoshiro(6), base...,
                    nfinal=6, final_ess_target=1e9, final_ess_check=2)
    @test size(r2.chain, 3) == 6 && isnan(r2.final_ess_stop)
    @test length(r2.final_state_seconds) == 6 && issorted(r2.final_state_seconds) && r2.final_state_seconds[1] > 0
    @test all(t -> isnan(t[3]), r2.final_ess_trace) && length(r2.final_ess_trace) == 2
    # within-mode ESS stop: the same kernel and seed, so the within-mode run's chain is a prefix of the
    # plain one's; mode split by the sign of row 1 (the two components sit at x1 = -2 and +2)
    r3 = smc_sample(lo .+ (hi .- lo) .* rand(Xoshiro(6), 3, n), _dllk, nothing, zeros(n); cfg, rng=Xoshiro(6), base...,
                    nfinal=20, final_ess_target=200.0, final_ess_check=2, final_ess_mode_row=1)
    m3 = size(r3.chain, 3)
    @test m3 <= size(r1.chain, 3) && r3.final_ess_stop >= 200
    @test r3.chain == r1.chain[:, :, 1:m3]
    @test all(t -> t[3] >= t[2] - 1e-6 || t[2] > 1e6, r3.final_ess_trace)   # centring per mode never lowers it here
    # checkpoint + resume with DA and adaptive jumps on: the adapted tries, crossing and DA
    # counters are part of the state, so a resumed run reproduces the uninterrupted one exactly
    ck = (; da_llk=_dsurk, da_full_llk=_dllk, mode_jump_adapt=(2, 0.05), final_ess_target=300.0, final_ess_check=2)
    states = NamedTuple[]
    full = smc_sample(lo .+ (hi .- lo) .* rand(Xoshiro(8), 3, n), _dllk, nothing, zeros(n); cfg, rng=Xoshiro(8), base...,
                      ck..., checkpoint=st -> push!(states, st))
    @test length(states) >= 3
    io = IOBuffer(); serialize(io, states[2]); seekstart(io)
    res = smc_sample(lo .+ (hi .- lo) .* rand(Xoshiro(99), 3, n), _dllk, nothing, zeros(n); cfg, rng=Xoshiro(99), base...,
                     ck..., resume=deserialize(io))
    @test res.positions == full.positions && res.chain == full.chain && res.logZ == full.logZ
    @test res.mode_jump_tries == full.mode_jump_tries && res.da == full.da
    @test res.jump_cross == full.jump_cross && res.ind_cross == full.ind_cross
end

@testset "within-mode ESS: particles stuck in a minority mode count as one draw each only for the plain ESS" begin
    rng = Xoshiro(3); nd, m = 20, 2000
    # every chain stays in its mode (2% at +2, the rest at -2), i.i.d. draws inside it
    side0 = rand(rng, m) .< 0.02
    D = [(side0[j] ? 2.0 : -2.0) + 0.3 * randn(rng) for _ in 1:nd, j in 1:m]
    S = repeat(permutedims(side0), nd, 1)
    plain = _DA._smc_ess_pooled(D); wm = _DA._smc_ess_within_mode(D, S)
    @test plain < 0.3 * nd * m          # the stuck mode labels dominate the variance
    @test wm > 0.8 * nd * m             # within the modes the draws are independent
    @test _DA._smc_ess_within_mode(D, falses(nd, m)) ≈ plain   # one mode: unchanged
    @test_throws DimensionMismatch _DA._smc_ess_within_mode(D, falses(nd, m + 1))
end
