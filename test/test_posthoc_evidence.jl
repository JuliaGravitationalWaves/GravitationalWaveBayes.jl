using Test
using GravitationalWaveBayes
using GravitationalWaveBayes: smc_sample, NUTSConfig, NUTSBounds, posthoc_logz, split_population
using Random
using Statistics
using LinearAlgebra

# Post-hoc evidence (`PosthocEvidence.posthoc_logz`): IS + bridge sampling with a defensive Gaussian-mixture proposal,
# against targets with an exact log Z (uniform box prior, normalized by its volume).

_box_lp(lo, hi) = (lp, X) -> (for j in axes(X, 2); lp[j] = all(lo .<= view(X, :, j) .<= hi) ? 0.0 : -Inf; end; lp)
# a fixed-width closure, as the device likelihoods are: it insists on `W` columns
_fixed_width(f, W) = (ll, X) -> (size(X, 2) == W || error("width $(size(X, 2)) != $W"); for j in axes(X, 2); ll[j] = f(view(X, :, j)); end; ll)
# standard normal CDF, 1/2 + (1/sqrt(2pi)) int_0^z exp(-t^2/2) dt (= (1 + erf(z/sqrt 2)) / 2) by composite Simpson
# (error < 1e-12 at 2000 intervals for |z| < 40; no SpecialFunctions in the test environment)
function _ncdf(z)
    z = clamp(z, -40.0, 40.0); n = 2000; h = z / n
    s = 1.0 + exp(-z^2 / 2)
    for i in 1:n-1
        s += (isodd(i) ? 4 : 2) * exp(-(i * h)^2 / 2)
    end
    return 0.5 + s * h / 3 / sqrt(2pi)
end
_lmvn(x, m, L) = (z = L \ (x .- m); -0.5 * sum(abs2, z) - sum(log, diag(L)) - length(x) / 2 * log(2pi))

# exact draws of N(m, diag s^2) truncated to the box
function _trunc_gauss(rng, m, s, lo, hi, n)
    X = zeros(length(m), n)
    for j in 1:n, r in eachindex(m)
        while true
            x = m[r] + s[r] * randn(rng)
            lo[r] <= x <= hi[r] && (X[r, j] = x; break)
        end
    end
    return X
end

@testset "posthoc_logz: Gaussian likelihood x box prior (edge-truncated, closed form)" begin
    d = 4
    lo, hi = fill(-1.0, d), [1.0, 1.0, 2.0, 0.5]
    m = [0.95, -0.2, 0.3, 0.45]                    # rows 1 and 4 cut by the box edge
    s = [0.1, 0.2, 0.15, 0.05]
    lpn = sum(log, hi .- lo)
    exact = sum(log(_ncdf((hi[r] - m[r]) / s[r]) - _ncdf((lo[r] - m[r]) / s[r])) for r in 1:d) - lpn
    f(x) = sum(-0.5 * ((x[r] - m[r]) / s[r])^2 - log(sqrt(2pi) * s[r]) for r in 1:d)
    W = 256
    zi = Float64[]; zb = Float64[]
    for seed in 1:3
        rng = Xoshiro(100 + seed)
        P = _trunc_gauss(rng, m, s, lo, hi, 2W)
        r = posthoc_logz(_fixed_width(f, W), _box_lp(lo, hi), lpn, P[:, 1:W], P[:, W+1:end]; width=W, n_proposal=20W,
                         rng=rng)
        @test r.n_failed == 0 && r.n_bridge_failed == 0
        @test r.n_calls == 1 + cld(r.n_in_support, W)   # bridge set: one call; only in-support draws evaluated
        @test 0 < r.n_in_support < r.n_proposal      # some draws fall outside the box (not evaluated)
        @test abs(r.logZ_is - exact) < 4 * r.is_se + 0.02
        @test abs(r.logZ_bridge - exact) < 4 * r.bridge_se + 0.02
        @test 0.001 < r.is_se < 0.1 && 0.001 < r.bridge_se < 0.1
        push!(zi, r.logZ_is - exact); push!(zb, r.logZ_bridge - exact)
        println("  box-cut Gaussian seed $seed: IS ", round(r.logZ_is - exact; digits=4), " +- ", round(r.is_se; digits=4),
                " (ESS ", round(r.is_ess; digits=0), "), bridge ", round(r.logZ_bridge - exact; digits=4), " +- ",
                round(r.bridge_se; digits=4), ", K ", r.K)
    end
    @test abs(mean(zi)) < 0.03 && abs(mean(zb)) < 0.03
end

@testset "posthoc_logz: bimodal Gaussian-mixture likelihood" begin
    d = 3
    lo, hi = fill(-5.0, d), fill(5.0, d)
    lpn = d * log(10.0)
    a, b = [-2.0, 0.0, 1.0], [2.0, 1.0, -1.0]
    La = cholesky([0.04 0.01 0.0; 0.01 0.09 0.02; 0.0 0.02 0.0625]).L
    Lb = Matrix(Diagonal([0.15, 0.1, 0.2]))
    ca, cb = 0.3, 1.4                                  # unnormalized mixture: Z = (ca + cb) / V
    f(x) = log(ca * exp(_lmvn(x, a, La)) + cb * exp(_lmvn(x, b, Lb)))
    exact = log(ca + cb) - lpn
    W = 200
    rng = Xoshiro(7)
    draw(n) = reduce(hcat, (rand(rng) < ca / (ca + cb) ? a .+ La * randn(rng, d) : b .+ Lb * randn(rng, d) for _ in 1:n))
    P = draw(4W)
    r = posthoc_logz(_fixed_width(f, W), _box_lp(lo, hi), lpn, P; width=W, n_proposal=20W, rng=rng)   # one population, split
    println("  bimodal: IS ", round(r.logZ_is - exact; digits=4), " +- ", round(r.is_se; digits=4), ", bridge ",
            round(r.logZ_bridge - exact; digits=4), " +- ", round(r.bridge_se; digits=4), ", K ", r.K, ", fit ", r.n_fit,
            ", bridge ", r.n_bridge)
    @test r.n_fit + r.n_bridge == 4W
    @test abs(r.logZ_is - exact) < 4 * r.is_se + 0.02
    @test abs(r.logZ_bridge - exact) < 4 * r.bridge_se + 0.02
    @test r.is_se < 0.05 && r.bridge_se < 0.05
end

@testset "posthoc_logz: correlated 10-D Gaussian" begin
    d = 10
    lo, hi = fill(-20.0, d), fill(20.0, d)
    lpn = d * log(40.0)
    A = [0.8^abs(i - j) for i in 1:d, j in 1:d]
    sd = range(0.05, 1.0; length=d)
    S = sd .* A .* sd'
    L = cholesky(Symmetric(S)).L
    m = collect(range(-1.0, 1.0; length=d))
    c = -3.7                                           # log of an unnormalized scale
    f(x) = c + _lmvn(x, m, L)
    exact = c - lpn
    W = 512
    rng = Xoshiro(21)
    P = m .+ L * randn(rng, d, 4W)
    r = posthoc_logz(_fixed_width(f, W), _box_lp(lo, hi), lpn, P[:, 1:2W], P[:, 2W+1:end]; width=W, n_proposal=40W,
                     rng=rng)
    println("  10-D correlated: IS ", round(r.logZ_is - exact; digits=4), " +- ", round(r.is_se; digits=4), " (ESS ",
            round(r.is_ess; digits=0), " of ", r.n_proposal, "), bridge ", round(r.logZ_bridge - exact; digits=4), " +- ",
            round(r.bridge_se; digits=4), ", K ", r.K)
    @test r.K <= 2W ÷ (d * (d + 3) ÷ 2)
    @test abs(r.logZ_is - exact) < 4 * r.is_se + 0.02
    @test abs(r.logZ_bridge - exact) < 4 * r.bridge_se + 0.02
    @test r.is_se < 0.05 && r.bridge_se < 0.05
end

@testset "posthoc_logz: too-narrow fitted proposal (defensive component), failures counted" begin
    d = 4
    lo, hi = fill(-10.0, d), fill(10.0, d)
    lpn = d * log(20.0)
    s = [0.3, 0.2, 0.5, 0.1]
    f(x) = sum(-0.5 * (x[r] / s[r])^2 - log(sqrt(2pi) * s[r]) for r in 1:d)
    exact = -lpn
    W = 256
    zs = Dict(0.1 => Float64[], 0.0 => Float64[]); shares = Dict(0.1 => Float64[], 0.0 => Float64[])
    zb = Float64[]
    for seed in 1:4, a in (0.1, 0.0)
        rng = Xoshiro(300 + seed)
        # the fit set is drawn at HALF the posterior scale: the fitted components are too narrow (sd x 0.5 sqrt(1.3)),
        # their doubled-scale copies are not (sd x 1.14)
        Pf = 0.5 .* s .* randn(rng, d, 2W)
        Pb = s .* randn(rng, d, 2W)
        r = posthoc_logz(_fixed_width(f, W), _box_lp(lo, hi), lpn, Pf, Pb; width=W, n_proposal=40W, defensive=a, rng=rng)
        push!(zs[a], r.logZ_is - exact); push!(shares[a], r.max_weight_share)
        if a > 0
            push!(zb, r.logZ_bridge - exact)
            @test isfinite(r.logZ_is) && abs(r.logZ_is - exact) < 4 * r.is_se + 0.03
            @test abs(r.logZ_bridge - exact) < 4 * r.bridge_se + 0.03
        end
    end
    println("  narrow proposal: IS error with defensive 0.1 ", round.(zs[0.1]; digits=3), " (max weight share ",
            round(maximum(shares[0.1]); digits=4), "), without ", round.(zs[0.0]; digits=3), " (max weight share ",
            round(maximum(shares[0.0]); digits=4), "); bridge ", round.(zb; digits=3))
    @test maximum(abs, zs[0.1]) < 0.1 && mean(abs, zs[0.1]) < mean(abs, zs[0.0]) / 3
    @test maximum(shares[0.1]) < maximum(shares[0.0])
    @test maximum(abs, zb) < 0.05
    # a likelihood that fails (NaN, or throws) in part of the support: counted, weight 0
    bad(x) = x[1] > 0.6 ? NaN : f(x)
    rng = Xoshiro(9)
    P = s .* randn(rng, d, 2W)
    r = posthoc_logz(_fixed_width(bad, W), _box_lp(lo, hi), lpn, P[:, 1:W], P[:, W+1:end]; width=W, n_proposal=10W,
                     rng=rng)
    @test r.n_failed > 0 && r.n_bridge_failed > 0
    thrower = (ll, X) -> (any(view(X, 1, :) .> 0.6) && error("waveform failed"); _fixed_width(f, W)(ll, X))
    r2 = posthoc_logz(thrower, _box_lp(lo, hi), lpn, P[:, 1:W], P[:, W+1:end]; width=W, n_proposal=4W, rng=Xoshiro(9))
    @test r2.failed_batches > 0 && r2.n_failed > 0 && r2.n_bridge_failed > 0
    @test isfinite(r2.logZ_is) && isfinite(r2.logZ_bridge)
end

@testset "split_population: groups duplicates, disjoint, multiplicities kept" begin
    rng = Xoshiro(3)
    U = randn(rng, 3, 50)
    P = U[:, rand(rng, 1:50, 200)]                     # a resampled population with duplicates
    fit, br = split_population(P, Xoshiro(1))
    @test size(fit, 2) == size(unique(fit; dims=2), 2)
    @test size(fit, 2) + size(unique(br; dims=2), 2) == size(unique(P; dims=2), 2)
    @test isempty(intersect(Set(eachcol(fit)), Set(eachcol(br))))
    nb = Dict(c => count(==(c), eachcol(P)) for c in eachcol(br))
    @test all(c -> count(==(c), eachcol(br)) == nb[c], eachcol(br))     # every copy of a bridge point is kept
end

# A small real SMC run on a toy target, then the post-hoc estimate from its final beta = 1 population.
@testset "posthoc_logz after smc_sample (toy, RW and NUTS SMC)" begin
    d, box = 6, 10.0
    m = [1.0, -2.0, 0.5, 3.0, -1.0, 0.0]
    A = [0.9^abs(i - j) for i in 1:d, j in 1:d]
    sd = [0.2, 0.1, 0.05, 0.02, 0.1, 0.15]
    S = sd .* A .* sd'; Si = inv(S); L = cholesky(Symmetric(S)).L
    lg(x) = (-0.5 * dot(x .- m, Si * (x .- m)), -(Si * (x .- m)))
    exact = 0.5 * logdet(2pi * S) - d * log(2box)
    lpn = d * log(2box)
    lo, hi = fill(-box, d), fill(box, d)
    n = 512
    cfg = NUTSConfig{Float64}(; max_treedepth=8, nwarmup=0, bounds=NUTSBounds(lo, hi))
    ll1(x) = lg(x)[1]
    for mv in (:rw, :nuts)
        rng = Xoshiro(500)
        betas = zeros(n)
        tempered = (grad, logp, pos, mask) -> (for w in axes(pos, 2); l, g = lg(view(pos, :, w)); logp[w] = betas[w] * l;
                                                    grad[:, w] .= betas[w] .* g; end; nothing)
        res = smc_sample(box .* (2 .* rand(rng, d, n) .- 1), _fixed_width(ll1, n), mv === :nuts ? tempered : nothing, betas;
                         cfg, rng, nfinal=10, moves=mv, logprior! = _box_lp(lo, hi))
        r = posthoc_logz(_fixed_width(ll1, n), _box_lp(lo, hi), lpn, res.positions; width=n, n_proposal=50n, rng=rng)
        println("  toy SMC ($mv, $n particles): SMC logZ ", round(res.logZ - exact; digits=3), " from exact; post-hoc IS ",
                round(r.logZ_is - exact; digits=4), " +- ", round(r.is_se; digits=4), ", bridge ",
                round(r.logZ_bridge - exact; digits=4), " +- ", round(r.bridge_se; digits=4), " (", r.n_calls, " calls)")
        @test abs(r.logZ_is - exact) < 4 * r.is_se + 0.02
        @test abs(r.logZ_bridge - exact) < 4 * r.bridge_se + 0.02
        @test r.is_se < 0.05
    end
    # Informational (printed, not asserted): SMC's own log Z vs exact against the post-hoc one, at a few particle counts
    # and mutation budgets (RW). Starved mutation (3 draws per stage) leaves the SMC estimate off by up to a few nats with
    # a seed scatter of the same size, while the post-hoc estimate from the same final population stays within its SE
    # (sweeps, 8-16 seeds: gauss6 3 draws -1.7 +- 0.4 at 512, -0.6 +- 0.5 at 2048).
    for (nn, mm) in ((256, 1000), (256, 3), (1024, 1000), (1024, 3))
        rng = Xoshiro(600 + nn + mm)
        res = smc_sample(box .* (2 .* rand(rng, d, nn) .- 1), _fixed_width(ll1, nn), nothing, zeros(nn); cfg, rng, nfinal=4,
                         moves=:rw, max_mutate=mm, min_mutate=min(2, mm), logprior! = _box_lp(lo, hi))
        r = posthoc_logz(_fixed_width(ll1, nn), _box_lp(lo, hi), lpn, res.positions; width=nn, n_proposal=50nn, rng=rng)
        println("  toy RW SMC, $nn particles, max_mutate $mm: SMC logZ - exact ", round(res.logZ - exact; digits=3),
                ", post-hoc bridge - exact ", round(r.logZ_bridge - exact; digits=4), " +- ", round(r.bridge_se; digits=4))
    end
end
