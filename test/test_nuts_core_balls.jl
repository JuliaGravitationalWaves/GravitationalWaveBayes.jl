using Test
import GravitationalWaveBayes
using GravitationalWaveBayes: NUTSConfig, NUTSBounds, DenseMetric, smc_sample, NUTSCore
using GravitationalWaveBayes.NUTSCore: nuts_draw!, frozen_metric
using Random, Statistics
import LinearAlgebra

# Spherical NUTS walls (`NUTSBounds.balls`, the spin balls |y_i| <= 1 of the precessing priors) and SMC
# `prior_rows` (rows refreshed from their prior instead of moved by NUTS, e.g. d_L with the distance marginalized).

# Two-sample Kolmogorov-Smirnov statistic.
function _ks2(a, b)
    a = sort(a); b = sort(b); na, nb = length(a), length(b)
    i = j = 1; d = 0.0
    while i <= na && j <= nb
        x = min(a[i], b[j])
        while i <= na && a[i] <= x; i += 1; end
        while j <= nb && b[j] <= x; j += 1; end
        d = max(d, abs((i - 1) / na - (j - 1) / nb))
    end
    return d
end
# KS critical value at significance alpha for two samples of sizes n, m
_ks_crit(n, m; alpha=1e-3) = sqrt(-log(alpha / 2) / 2) * sqrt((n + m) / (n * m))

@testset "NUTSCore spherical walls (billiard)" begin
    d = 5
    ball = (1, 2, 3, 1.0)
    b = NUTSBounds(fill(-2.0, d), fill(2.0, d); balls=[ball])
    A = [1.0 0.5 0.2 0.1 0.0; 0.5 2.0 0.3 0.0 0.1; 0.2 0.3 0.7 0.2 0.0; 0.1 0.0 0.2 1.5 0.4; 0.0 0.1 0.0 0.4 1.0]
    dm = DenseMetric(A)
    K(r, im) = 0.5 * LinearAlgebra.dot(r, im isa DenseMetric ? im.Minv * r : im .* r)

    @testset "one drift: inside, K conserved, reversible, volume-preserving ($(typeof(im)))" for im in (dm, [0.5, 1.0, 2.0, 1.0, 0.3])
        rng = Random.Xoshiro(1)
        nhit = 0
        for t in 1:200
            th = randn(rng, d) .* 0.3; th[1:3] .*= 0.9 / max(LinearAlgebra.norm(th[1:3]), 0.9)
            r = randn(rng, d) .* 2
            th1 = copy(th); r1 = copy(r)
            NUTSCore._drift_and_bound!(th1, r1, 0.7, im, b)
            nhit += r1 != r
            @test LinearAlgebra.norm(th1[1:3]) <= 1.0
            @test isapprox(K(r1, im), K(r, im); rtol=1e-10)
            th2 = copy(th1); r2 = -r1
            NUTSCore._drift_and_bound!(th2, r2, 0.7, im, b)
            @test isapprox(th2, th; atol=1e-9) && isapprox(-r2, r; atol=1e-9)
            if t <= 20       # |det J| = 1 by central differences
                z = vcat(th, r); J = zeros(2d, 2d); h = 1e-6
                f(z) = (a = z[1:d]; p = z[d+1:end]; NUTSCore._drift_and_bound!(a, p, 0.7, im, b); vcat(a, p))
                for k in 1:2d
                    e = zeros(2d); e[k] = h
                    J[:, k] = (f(z .+ e) .- f(z .- e)) ./ (2h)
                end
                @test isapprox(abs(LinearAlgebra.det(J)), 1.0; atol=1e-4)
            end
        end
        @test nhit > 50           # the test actually exercises the walls
    end

    @testset "invariance: Gaussian restricted to the ball, KS against exact draws" begin
        # mass piled against the wall (mean 0.7 along x), correlated; dense metric = the unrestricted covariance
        mu = [0.7, 0.2, 0.0, 0.0, 0.5]
        S = [0.16 0.05 0.02 0.03 0.0; 0.05 0.25 0.04 0.0 0.02; 0.02 0.04 0.09 0.0 0.0; 0.03 0.0 0.0 0.5 0.1; 0.0 0.02 0.0 0.1 0.3]
        P = inv(S)
        inball(x) = x[1]^2 + x[2]^2 + x[3]^2 <= 1.0 && all(abs.(x) .<= 2.0)
        lpg! = function (g, lp, pos, mask)
            for w in axes(pos, 2)
                x = view(pos, :, w)
                if inball(x)
                    dx = x .- mu
                    lp[w] = -0.5 * LinearAlgebra.dot(dx, P * dx)
                    g[:, w] .= -(P * dx)
                else
                    lp[w] = -Inf; g[:, w] .= 0
                end
            end
        end
        Lc = LinearAlgebra.cholesky(S).L
        function exact(rng, n)
            X = zeros(d, n); k = 0
            while k < n
                x = mu .+ Lc * randn(rng, d)
                inball(x) && (k += 1; X[:, k] .= x)
            end
            X
        end
        rng = Random.Xoshiro(7)
        n = 4000
        for (label, bnd) in (("reflect", b), ("box only", NUTSBounds(fill(-2.0, d), fill(2.0, d))))
            X = exact(rng, n)
            lp = zeros(n)
            cfg = NUTSConfig{Float64}(; max_treedepth=6, nwarmup=0, bounds=bnd)
            ndiv = 0
            for _ in 1:15
                st = nuts_draw!(X, lp, fill(0.5, n), lpg!, cfg, rng, DenseMetric(S))
                ndiv += count(st.diverged)
            end
            Y = exact(rng, n)
            if label == "reflect"
                @test ndiv == 0
                for k in 1:d
                    @test _ks2(X[k, :], Y[k, :]) < _ks_crit(n, n)
                end
                rX = [LinearAlgebra.norm(X[1:3, w]) for w in 1:n]; rY = [LinearAlgebra.norm(Y[1:3, w]) for w in 1:n]
                @test _ks2(rX, rY) < _ks_crit(n, n)
                @test all(rX .<= 1.0)
            else
                @test ndiv > 0.05 * 15 * n     # the -Inf wall alone diverges a lot at this step (the problem fixed)
            end
        end
    end
end

@testset "frozen_metric" begin
    A = [2.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 0.5]
    fm = frozen_metric(DenseMetric(A), [2])
    @test fm.Minv[2, :] == zeros(3) && fm.Minv[:, 2] == zeros(3)
    @test fm.Minv[[1, 3], [1, 3]] == A[[1, 3], [1, 3]]
    L = fm.L[[1, 3], [1, 3]]
    @test isapprox(L * L', A[[1, 3], [1, 3]])
end

@testset "SMC prior_rows: a prior-only row refreshed from its prior" begin
    # rows 1, 2: Gaussian likelihood in a box; row 3: p(x3) ∝ x3^2 on [0.5, 2] (like d_L under a volume prior), not read
    # by the likelihood. NUTS moves rows 1, 2 only; row 3 is redrawn from its prior after each draw.
    box, sig = 3.0, 0.3
    lo3, hi3 = 0.5, 2.0
    lg(x) = (-0.5 * (x[1]^2 + (x[2] - 0.5)^2) / sig^2, [-x[1] / sig^2, -(x[2] - 0.5) / sig^2, 0.0])
    inbox(x) = abs(x[1]) <= box && abs(x[2]) <= box && lo3 <= x[3] <= hi3
    lprior! = (lp, pos) -> (for w in axes(pos, 2); lp[w] = inbox(view(pos, :, w)) ? 2log(pos[3, w]) : -Inf; end; lp)
    function tempered(betas)
        return function (g, lp, pos, mask)
            for w in axes(pos, 2)
                x = view(pos, :, w)
                if !inbox(x)
                    lp[w] = -Inf; g[:, w] .= 0; continue
                end
                l, gl = lg(x)
                lp[w] = betas[w] * l + 2log(x[3])
                g[:, w] .= betas[w] .* gl; g[3, w] += 2 / x[3]
            end
        end
    end
    draw3(rng, n) = cbrt.(lo3^3 .+ rand(rng, n) .* (hi3^3 - lo3^3))
    rows_draw! = (X, rows, rng) -> (@assert rows == [3]; X[3, :] .= draw3(rng, size(X, 2)); X)
    n = 1000
    rng = Random.Xoshiro(5)
    pos0 = vcat(box .* (2 .* rand(rng, 2, n) .- 1), draw3(rng, n)')
    betas = zeros(n)
    cfg = NUTSConfig{Float64}(; max_treedepth=6, nwarmup=0,
                              bounds=NUTSBounds([-box, -box, lo3], [box, box, hi3]))
    llk! = (ll, pos) -> (for w in axes(pos, 2); ll[w] = lg(view(pos, :, w))[1]; end; ll)
    res = smc_sample(pos0, llk!, tempered(betas), betas; cfg=cfg, rng=rng, nfinal=10, logprior! = lprior!,
                     prior_rows=[3], prior_rows_draw! = rows_draw!)
    exact = log(2pi * sig^2) - log((2box)^2)
    @test abs(res.logZ - exact) < 0.2
    X = reshape(res.chain, 3, :)
    @test abs(mean(X[1, :])) < 0.02 && abs(mean(X[2, :]) - 0.5) < 0.02
    @test abs(std(X[1, :]) / sig - 1) < 0.1 && abs(std(X[2, :]) / sig - 1) < 0.1
    fin = res.positions[3, :]
    @test _ks2(fin, draw3(rng, 20000)) < _ks_crit(n, 20000)
    # the logp the sampler carries stays consistent with a fresh evaluation after the refresh
    lp = zeros(n); tempered(ones(n))(zeros(3, n), lp, res.positions, trues(n))
    @test isapprox(lp, res.logp; rtol=1e-8, atol=1e-8)
    @test_throws ArgumentError smc_sample(pos0, llk!, tempered(betas), betas; cfg=cfg, rng=rng, prior_rows=[3])
    # pure RW moves never run the refresh: refused
    @test_throws ArgumentError smc_sample(pos0, llk!, nothing, betas; cfg=cfg, rng=rng, moves=:rw, logprior! = lprior!,
                                          prior_rows=[3], prior_rows_draw! = rows_draw!)
end

@testset "GWPrior: sample_prior_rows! and spin-ball NUTS walls" begin
    pr = GravitationalWaveBayes.GWPrior{Float64}(; bounds=Dict("dL" => (0.01, 10.0)), distance=:volume, nrows=15, ncal=4)
    rng = Random.Xoshiro(2)
    X = GravitationalWaveBayes.sample_prior(rng, pr, 3000)
    Y = copy(X)
    GravitationalWaveBayes.sample_prior_rows!(Y, pr, [5, 16], rng)
    @test Y[setdiff(1:19, [5, 16]), :] == X[setdiff(1:19, [5, 16]), :]
    @test _ks2(Y[5, :], X[5, :]) < _ks_crit(3000, 3000)
    @test _ks2(Y[16, :], X[16, :]) < _ks_crit(3000, 3000)
    @test_throws ArgumentError GravitationalWaveBayes.sample_prior_rows!(Y, pr, [1], rng)
    @test_throws ArgumentError GravitationalWaveBayes.sample_prior_rows!(Y, pr, [12], rng)
    b = GravitationalWaveBayes.BatchedNUTS._sampled_space_bounds(pr; spin_balls=true)
    @test b.balls == [(12, 13, 3, pr.spin_max[1]), (14, 15, 4, pr.spin_max[2])]
    @test isempty(GravitationalWaveBayes.BatchedNUTS._sampled_space_bounds(pr).balls)
end

@testset "SMC spin_latent: smooth spin-ball map for the NUTS kernel" begin
    T = Float64
    m = NUTSCore._spin_latent_map([(1, 2, 3, 0.9)], T)
    rng = Random.Xoshiro(4)
    X = randn(rng, 4, 50) .* 0.4
    for w in 1:50
        nrm = LinearAlgebra.norm(X[1:3, w]); nrm > 0.85 && (X[1:3, w] .*= 0.85 / nrm)
    end
    X[1:3, 1] .= 0.0
    U = m.to_latent(X)
    X2, ld, pull = m.from_latent(U)
    @test isapprox(X2, X; atol=1e-12)
    @test all(LinearAlgebra.norm(m.from_latent(10 .* randn(rng, 4, 20))[1][1:3, w]) <= 0.9 for w in 1:20)
    # log |det dx/du| and the pullback of f(x(u)) + ldj against central differences (f linear: df/dx = c)
    c = [0.3, -1.1, 0.7, 2.0]
    F(u) = begin
        x, l, _ = m.from_latent(reshape(u, 4, 1))
        LinearAlgebra.dot(c, x[:, 1]) + l[1]
    end
    G = pull(repeat(c, 1, 50))
    for w in 2:10
        h = 1e-6; u = U[:, w]
        J = zeros(4, 4)
        for k in 1:4
            e = zeros(4); e[k] = h
            J[:, k] = (m.from_latent(reshape(u .+ e, 4, 1))[1][:, 1] .- m.from_latent(reshape(u .- e, 4, 1))[1][:, 1]) ./ 2h
        end
        @test isapprox(log(abs(LinearAlgebra.det(J))), ld[w]; atol=1e-6)
        gfd = [(F(u .+ h .* (1:4 .== k)) - F(u .- h .* (1:4 .== k))) / 2h for k in 1:4]
        @test isapprox(G[:, w], gfd; atol=1e-5)
    end
    # exactness: SMC with the latent NUTS kernel on a Gaussian restricted to the unit ball (mass against the wall)
    mu = [0.7, 0.2, 0.0, 0.5]
    S = [0.16 0.05 0.02 0.0; 0.05 0.25 0.04 0.02; 0.02 0.04 0.09 0.0; 0.0 0.02 0.0 0.3]
    Pm = inv(S); Lc = LinearAlgebra.cholesky(S).L
    inball(x) = x[1]^2 + x[2]^2 + x[3]^2 <= 1.0 && abs(x[4]) <= 3
    function tempered(betas)
        return function (g, lp, pos, mask)
            for w in axes(pos, 2)
                x = view(pos, :, w)
                if !inball(x); lp[w] = -Inf; g[:, w] .= 0; continue; end
                dx = x .- mu
                lp[w] = -0.5 * betas[w] * LinearAlgebra.dot(dx, Pm * dx); g[:, w] .= -betas[w] .* (Pm * dx)
            end
        end
    end
    llk! = (ll, pos) -> (for w in axes(pos, 2); dx = pos[:, w] .- mu; ll[w] = -0.5 * LinearAlgebra.dot(dx, Pm * dx); end; ll)
    lprior! = (lp, pos) -> (for w in axes(pos, 2); lp[w] = inball(view(pos, :, w)) ? 0.0 : -Inf; end; lp)
    n = 2000
    pos0 = zeros(4, n)
    for w in 1:n
        while true; y = 2 .* rand(rng, 3) .- 1; LinearAlgebra.norm(y) <= 1 && (pos0[1:3, w] .= y; break); end
        pos0[4, w] = 6 * rand(rng) - 3
    end
    betas = zeros(n)
    cfg = NUTSConfig{Float64}(; max_treedepth=6, nwarmup=0, bounds=NUTSBounds([-1.0, -1, -1, -3], [1.0, 1, 1, 3]))
    res = smc_sample(pos0, llk!, tempered(betas), betas; cfg=cfg, rng=rng, nfinal=3, logprior! = lprior!,
                     spin_latent=[(1, 2, 3, 1.0)])
    Y = zeros(4, 20000); k = 0
    while k < 20000; x = mu .+ Lc * randn(rng, 4); inball(x) && (k += 1; Y[:, k] .= x); end
    for r in 1:4
        @test _ks2(res.positions[r, :], Y[r, :]) < _ks_crit(n, 20000)
    end
    @test all(LinearAlgebra.norm(res.positions[1:3, w]) <= 1 for w in 1:n)
    @test_throws ArgumentError smc_sample(pos0, llk!, tempered(betas), betas; cfg=NUTSConfig{Float64}(; nwarmup=0,
        bounds=NUTSBounds([-1.0, -1, -1, -3], [1.0, 1, 1, 3]; balls=[(1, 2, 3, 1.0)])), rng=rng, logprior! = lprior!,
        spin_latent=[(1, 2, 3, 1.0)])
end
