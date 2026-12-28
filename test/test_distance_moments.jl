# The distance quadrature against its scale-independent definition: the node exponent's scale m only guards against overflow, and D^k without a log is
# the same number. Wide inputs, as early SMC stages reach: quiet and very loud templates, negative matched filter, the window against the distance bounds.
using Test, Random
using GravitationalWaveBayes
const KF = GravitationalWaveBayes.BatchedNUTS.KernelFused

function reference_moments(ll_plain, hh, zr, dL, lik)
    # big-float arithmetic and no scale: exp(k log D - hh u^2 / 2 + zr u) on the same window and nodes
    minus_dd_half = ll_plain + hh / 2 - zr
    hhs = max(hh, 1e-30)
    ustar = zr / hhs; sig = 1 / sqrt(hhs)
    umin = dL / lik.dhi; umax = dL / lik.dlo
    a0 = clamp(ustar - 12 * sig, umin, umax); b0 = clamp(ustar + 12 * sig, umin, umax)
    ua = min(a0, max(umin, b0 - 24 * sig)); ub = max(b0, min(umax, a0 + 24 * sig))
    Da = dL / ub; Db = dL / ua
    half = (Db - Da) / 2; mid = (Db + Da) / 2
    k = lik.dpow
    acc = big(0.0); au = big(0.0); au2 = big(0.0); ad = big(0.0)
    for i in 1:KF._NDIST
        D = big(mid + half * KF._GL_X[i]); u = dL / D
        w = KF._GL_W[i] * exp(k * log(D) - hhs * u * u / 2 + zr * u)
        acc += w; au += w * u; au2 += w * u * u; ad += w * (zr - hhs * u) * u
    end
    lognorm = log((lik.dhi^(k + 1) - lik.dlo^(k + 1)) / (k + 1))
    return Float64.((minus_dd_half + log(acc * half) - lognorm, au / acc, au2 / acc, ad / (acc * dL)))
end

# the direct formula (log at the nodes, m including k log D): the round-off the new one is compared with
function old_moments(ll_plain, hh, zr, dL, lik)
    minus_dd_half = ll_plain + hh / 2 - zr
    hhs = max(hh, 1e-30)
    ustar = zr / hhs; sig = 1 / sqrt(hhs)
    umin = dL / lik.dhi; umax = dL / lik.dlo
    a0 = clamp(ustar - 12 * sig, umin, umax); b0 = clamp(ustar + 12 * sig, umin, umax)
    ua = min(a0, max(umin, b0 - 24 * sig)); ub = max(b0, min(umax, a0 + 24 * sig))
    Da = dL / ub; Db = dL / ua
    half = (Db - Da) / 2; mid = (Db + Da) / 2
    k = lik.dpow
    m = -Inf
    for i in 1:KF._NDIST
        D = mid + half * KF._GL_X[i]; u = dL / D
        m = max(m, k * log(D) - hhs * u * u / 2 + zr * u)
    end
    acc = 0.0; au = 0.0; au2 = 0.0; ad = 0.0
    for i in 1:KF._NDIST
        D = mid + half * KF._GL_X[i]; u = dL / D
        w = KF._GL_W[i] * exp(k * log(D) - hhs * u * u / 2 + zr * u - m)
        acc += w; au += w * u; au2 += w * u * u; ad += w * (zr - hhs * u) * u
    end
    lognorm = log((lik.dhi^(k + 1) - lik.dlo^(k + 1)) / (k + 1))
    return minus_dd_half + m + log(acc * half) - lognorm, au / acc, au2 / acc, ad / (acc * dL)
end

@testset "distance moments: no log at the nodes" begin
    rng = Xoshiro(11)
    new = zeros(4); old = zeros(4); n = 0
    for _ in 1:4000, k in (2.0, 0.0, 1.5)
        lik = (; dlo = 10.0^(-3 + rand(rng)), dhi = 10.0^(-1 + 2.5 * rand(rng)), dpow = k)
        dL = lik.dlo + (lik.dhi - lik.dlo) * rand(rng)
        hh = 10.0^(-4 + 12 * rand(rng))
        zr = rand(rng) < 0.5 ? randn(rng) * sqrt(hh) : hh * rand(rng) * 3 * (rand(rng) < 0.2 ? -1 : 1)
        v = KF._distance_marg_moments(-100.0, hh, zr, dL, lik)
        r = reference_moments(-100.0, hh, zr, dL, lik)
        o = old_moments(-100.0, hh, zr, dL, lik)
        @test all(isfinite, v) == all(isfinite, r)
        if all(isfinite, r)
            n += 1
            # d/dL is a difference of two near-equal terms: against their size, hh <u^2> + |zr| <u>, over dL
            sc = (max(1.0, abs(r[1])), abs(r[2]), abs(r[3]), (abs(hh) * abs(r[3]) + abs(zr) * abs(r[2])) / dL)
            for j in 1:4
                new[j] = max(new[j], abs(v[j] - r[j]) / sc[j])
                old[j] = max(old[j], abs(o[j] - r[j]) / sc[j])
            end
        end
    end
    println("distance moments, ", n, " finite cases, worst scaled differences from the exact sum (value, u, u^2, d/dL)")
    println("  new: ", new)
    println("  old: ", old)
    @test maximum(new) < 1e-9
    @test all(new .< 100 .* max.(old, 1e-13))
end
