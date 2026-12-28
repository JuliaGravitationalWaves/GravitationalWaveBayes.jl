using Test, Random, Statistics, LinearAlgebra, Serialization
using GravitationalWaveBayes
using GravitationalWaveBayes: smc_sample, NUTSConfig
import GravitationalWaveforms, GravitationalWaveData
using GravitationalWaveforms: IMRPhenomXP
using GravitationalWaveData: H1, L1, gmst, geometry, antenna_response_gmst

# chi_eff sampler coordinate (`sampler.smc_chi_eff_reparam`): row 3 = chi_eff = (chi1z + q chi2z) / (1 + q) on top of the
# LVK isotropic spin map (chi_i = amax_i |y_i|^2 y_i), `chi_eff_coords!` / `chi_eff_coords_inverse!` /
# `chi_eff_coords_logjac!` and the run_from_config wiring (`_chi_eff_reparam`, `_chi_eff_logprior`, `_run_smc`).
const RCE = Module(:RSmcChiEff)
Base.include(RCE, joinpath(@__DIR__, "..", "scripts", "run_from_config.jl"))

_ce_prior(; qlo=0.1) = GWPrior{Float64}(; nrows=15, bounds=Dict("q" => (qlo, 1.0), "chi1" => (-1.0, 1.0), "chi2" => (-1.0, 1.0)))
_ce_phys(Y, amax) = (C = isotropic_spins!(similar(Y), Y, amax); [(C[3, w] + Y[2, w] * C[4, w]) / (1 + Y[2, w]) for w in axes(Y, 2)])
_logmeanexp(v) = (m = maximum(v); m + log(mean(exp.(v .- m))))

# edge cases appended to prior draws: tiny rho1, y1z = 0, q at 0.1 and 1, |y1| near 1, body 2 at rest / at its cap
function _ce_edge_cases(Y)
    cols = Vector{Vector{Float64}}()
    base = Y[:, 1]
    for (q, y1, y2) in ((0.1, (1e-9, -1e-9, 0.7), (0.3, 0.2, -0.9)), (1.0, (0.0, 0.0, -0.95), (0.0, 0.0, 0.99)),
                        (0.1, (0.5, 0.0, 0.0), (0.0, 0.0, 0.0)), (1.0, (0.3, -0.4, 0.0), (0.1, 0.1, 0.1)),
                        (0.55, (0.0, 0.0, 0.999999), (0.0, 0.0, -0.999999)), (0.1, (0.0, 0.0, -0.999999), (0.6, 0.0, 0.79)),
                        (1.0, (1e-12, 0.0, 1e-3), (0.0, 0.0, 0.0)), (0.3, (0.2, 0.2, -0.3), (0.0, 0.0, 1.0)))
        x = copy(base)
        x[2] = q; x[12], x[13], x[3] = y1; x[14], x[15], x[4] = y2
        push!(cols, x)
    end
    return hcat(Y, reduce(hcat, cols))
end

@testset "chi_eff coordinates: forward / inverse round trip" begin
    rng = Xoshiro(1)
    pr = _ce_prior()
    for amax in (0.99, (0.99, 0.5), (0.4, 0.99))
        Y = _ce_edge_cases(sample_prior(rng, pr, 20000))
        U = chi_eff_coords!(similar(Y), Y, amax)
        @test U[3, :] ≈ _ce_phys(Y, amax) atol = 1e-15            # row 3 is the physical chi_eff
        @test U[[1:2; 4:15], :] == Y[[1:2; 4:15], :]               # every other row untouched
        Y2 = chi_eff_coords_inverse!(similar(U), U, amax)
        err = maximum(abs, Y2 .- Y)
        @info "chi_eff round trip y -> u -> y" amax err
        @test err < 1e-12
        # u -> y -> u, and in place (aliasing)
        @test maximum(abs, chi_eff_coords!(similar(Y2), Y2, amax) .- U) < 1e-14
        Z = copy(Y); chi_eff_coords!(Z, Z, amax); @test Z == U
        chi_eff_coords_inverse!(Z, Z, amax); @test Z == Y2
    end
    # a body-1 spin at the origin of its ball: the map's slope vanishes there, so y1z is ill-conditioned in u, but
    # the physical spin (what the likelihood sees) round-trips to machine precision
    Y = _ce_prior() |> p -> sample_prior(Xoshiro(2), p, 4)
    Y[12, :] .= 0; Y[13, :] .= 0; Y[3, :] .= [1e-6, -1e-5, 0.0, 3e-7]
    Y2 = chi_eff_coords_inverse!(similar(Y), chi_eff_coords!(similar(Y), Y, 0.99), 0.99)
    C, C2 = isotropic_spins!(similar(Y), Y, 0.99), isotropic_spins!(similar(Y), Y2, 0.99)
    @test maximum(abs, C2[3, :] .- C[3, :]) < 1e-15
    # the cubic root: y^3 + r y = s
    for (r, s) in ((0.0, 1e-30), (0.0, -0.7), (0.81, 1e-12), (1e-20, 0.5), (0.3, -0.2), (2.0, 3.0))
        y = GravitationalWaveBayes.Priors._monotone_cubic_root(r, s)
        @test abs(y^3 + r * y - s) <= 4 * eps() * max(abs(s), abs(y)^3 + r * abs(y))
    end
    @test GravitationalWaveBayes.Priors._monotone_cubic_root(0.4, 0.0) == 0.0
end

@testset "chi_eff coordinates: Jacobian vs finite differences" begin
    rng = Xoshiro(3)
    pr = _ce_prior()
    for amax in (0.99, (0.7, 0.99))
        Y = sample_prior(rng, pr, 400)
        Y = Y[:, [sum(abs2, Y[[3, 12, 13], w]) > 0.05^2 for w in axes(Y, 2)]]   # away from the integrable singularity
        U = chi_eff_coords!(similar(Y), Y, amax)
        lj = chi_eff_coords_logjac!(zeros(size(Y, 2)), Y, amax)
        h = 1e-6
        Up = copy(U); Up[3, :] .+= h; Um = copy(U); Um[3, :] .-= h
        fd = (chi_eff_coords_inverse!(similar(Up), Up, amax)[3, :] .- chi_eff_coords_inverse!(similar(Um), Um, amax)[3, :]) ./ (2h)
        @test all(fd .> 0)
        @test maximum(abs, log.(fd) .- lj) < 1e-6
        # the full 15 x 15 Jacobian of the inverse map (u -> y) by central differences: log|det| = lj
        for w in 1:5
            J = zeros(15, 15)
            for k in 1:15
                e = zeros(15); e[k] = h
                yp = chi_eff_coords_inverse!(zeros(15, 1), reshape(U[:, w] .+ e, :, 1), amax)
                ym = chi_eff_coords_inverse!(zeros(15, 1), reshape(U[:, w] .- e, :, 1), amax)
                J[:, k] .= (vec(yp) .- vec(ym)) ./ (2h)
            end
            @test abs(logabsdet(J)[1] - lj[w]) < 1e-6
        end
    end
    # the singular point stays finite (floored), q <= -1 is -Inf
    Y = sample_prior(rng, pr, 2); Y[[3, 12, 13], 1] .= 0; Y[2, 2] = -1.0
    lj = chi_eff_coords_logjac!(zeros(2), Y, 0.99)
    @test isfinite(lj[1]) && lj[1] > 700
    @test lj[2] == -Inf
end

@testset "chi_eff coordinates: the prior in u is the y prior pushed forward" begin
    rng = Xoshiro(4)
    pr = _ce_prior()
    amax = (0.99, 0.6)
    lpn = prior_log_normalizer(pr)
    lpu! = RCE._chi_eff_logprior(pr, amax)
    # (a) log p_u = log p_y + log|dy1z/du| pointwise; -Inf outside the ball
    Y = sample_prior(rng, pr, 1000); U = chi_eff_coords!(similar(Y), Y, amax)
    lu = lpu!(zeros(1000), U); ly = prior_logpdf!(zeros(1000), pr, Y)
    @test lu ≈ ly .+ chi_eff_coords_logjac!(zeros(1000), Y, amax)
    Uo = copy(U[:, 1:3]); Uo[3, :] .= [1.5, -1.5, 0.999]; Uo[12, 3] = 0.99; Uo[13, 3] = 0.0
    @test all(==(-Inf), lpu!(zeros(3), Uo))          # |chi_eff| beyond the caps / |y1| > 1
    # (b) normalization: Monte Carlo over the u box (row 3 in [-1, 1]) of exp(log p_u - lpn) = 1; the y density as a control
    n = 2_000_000
    lo, hi, _ = prior_bounds(pr)
    X = lo .+ (hi .- lo) .* rand(rng, 15, n)
    vol = prod(hi .- lo)
    wu = exp.(lpu!(zeros(n), X) .- lpn) .* vol
    wy = exp.(prior_logpdf!(zeros(n), pr, X) .- lpn) .* vol
    Iu, su = mean(wu), std(wu) / sqrt(n)
    Iy, sy = mean(wy), std(wy) / sqrt(n)
    @info "prior normalization by uniform-box Monte Carlo" Iu su Iy sy
    @test abs(Iu - 1) < 4su
    @test abs(Iy - 1) < 4sy
    # (c) the same box draws, self-normalized IS with the u density, reproduce moments of y-prior draws mapped to u
    Yp = sample_prior(rng, pr, 400_000); Up = chi_eff_coords!(similar(Yp), Yp, amax)
    for f in (X -> X[3, :], X -> X[3, :] .^ 2, X -> X[2, :] .* X[3, :], X -> abs.(X[3, :]) .< 0.1)
        m_is = sum(wu .* f(X)) / sum(wu)
        v = f(Up); m_ex = mean(v)
        se = sqrt(var(v) / length(v) + sum(abs2, wu .* (f(X) .- m_is)) / sum(wu)^2)
        @test abs(m_is - m_ex) < 4se
    end
end

# A curved q / chi_eff band (the GW151226 degeneracy, exaggerated) on the 15-row precessing prior with the LVK spin map
function _ce_toy_ll(amax)
    return function (ll, Y)
        ce = _ce_phys(Y, amax)
        for w in axes(Y, 2)
            q = Y[2, w]
            ll[w] = -0.5 * ((ce[w] - (0.15 + 0.8 * (0.55 - q)^2 - 0.3 * (q - 0.55))) / 0.012)^2 - 0.5 * ((q - 0.5) / 0.25)^2
        end
        return ll
    end
end

@testset "chi_eff coordinates: SMC on a toy band, on vs off vs brute force" begin
    pr = _ce_prior()
    amax = (0.99, 0.8)
    llk_y = RCE._support_guard(_ce_toy_ll(amax), nothing, pr)[1]
    # truth by brute force from the prior
    rng = Xoshiro(5)
    Yt = sample_prior(rng, pr, 2_000_000)
    lt = _ce_toy_ll(amax)(zeros(size(Yt, 2)), Yt)
    Zt = _logmeanexp(lt)
    wt = exp.(lt .- maximum(lt)); wt ./= sum(wt)
    phys(Y) = (C = isotropic_spins!(similar(Y), Y, amax);
               (; ce=_ce_phys(Y, amax), q=Y[2, :], c1z=C[3, :], a1=vec(sqrt.(sum(abs2, C[[3, 12, 13], :]; dims=1)))))
    Pt = phys(Yt)
    truth = Dict(k => (sum(wt .* getfield(Pt, k)), sqrt(sum(wt .* (getfield(Pt, k) .- sum(wt .* getfield(Pt, k))) .^ 2))) for k in (:ce, :q, :c1z, :a1))
    cfg = NUTSConfig{Float64}(; max_treedepth=4, nwarmup=0, bounds=RCE._sampled_space_bounds(pr))
    function run(on, seed)
        r = Xoshiro(seed)
        P0 = sample_prior(r, pr, 1024)
        on && chi_eff_coords!(P0, P0, amax)
        llk = on ? RCE._chi_eff_reparam(llk_y, nothing, amax)[1] : llk_y
        lpr = on ? RCE._chi_eff_logprior(pr, amax) : ((lp, pos) -> prior_logpdf!(lp, pr, pos))
        res = smc_sample(P0, llk, nothing, zeros(1024); cfg=cfg, rng=r, moves=:rw, logprior! = lpr, nfinal=20, rw_thin=5)
        ch = reshape(res.chain, 15, :)
        on && chi_eff_coords_inverse!(ch, ch, amax)
        return res.logZ, phys(ch), res.nstages
    end
    zs = Dict(true => Float64[], false => Float64[])
    for on in (false, true), seed in 1:2
        z, P, ns = run(on, 100 + seed)
        push!(zs[on], z)
        d = Dict(k => (mean(getfield(P, k)) - truth[k][1]) / truth[k][2] for k in keys(truth))
        println("  toy band SMC: chi_eff_reparam ", on, ", seed ", seed, ": logZ ", round(z; digits=3), " (brute force ",
                round(Zt; digits=3), "), ", ns, " stages, standardized mean errors ", [k => round(v; digits=3) for (k, v) in d],
                ", sd ratio chi_eff ", round(std(P.ce) / truth[:ce][2]; digits=3))
        @test abs(z - Zt) < 0.25
        @test all(abs(v) < 0.15 for v in values(d))
        @test abs(std(P.ce) / truth[:ce][2] - 1) < 0.1
    end
    @test abs(mean(zs[true]) - mean(zs[false])) < 0.25
end

@testset "chi_eff coordinates: online flow's prior component and mode-jump tail quantity" begin
    pr = _ce_prior(); amax = (0.99, 0.5)
    lpn = prior_log_normalizer(pr)
    # alpha = 1: the flow proposal is its prior component alone -> exact u-prior draws and the u density
    (; build) = RCE._online_flow_proposal(pr, (; online_alpha=1.0 - 1e-12, flow_steps=5, flow_layers=2, flow_hidden=8), Xoshiro(6);
                                      chi_eff=amax)
    Yp = sample_prior(Xoshiro(7), pr, 300)
    prop = build(chi_eff_coords!(similar(Yp), Yp, amax), ones(300))
    @test prop !== nothing
    D = prop.sample(Xoshiro(8), 4000)
    @test all(isfinite, RCE._chi_eff_logprior(pr, amax)(zeros(4000), D))
    Yr = sample_prior(Xoshiro(9), pr, 4000)
    @test abs(mean(D[3, :]) - mean(_ce_phys(Yr, amax))) < 4 * std(D[3, :]) / sqrt(2000)
    lq = zeros(50); prop.logq_and_grad!(lq, zeros(15, 50), D[:, 1:50])
    @test lq ≈ RCE._chi_eff_logprior(pr, amax)(zeros(50), D[:, 1:50]) .- lpn atol = 1e-8
    # "chi_eff" as a tail quantity: row 3 itself in the chi_eff coordinates, the same physical numbers as from y
    U = chi_eff_coords!(similar(Yp), Yp, amax)
    q_on = RCE._mode_jump_tail_quantity("chi_eff", RCE._PARAM_NAMES_15, amax; chi_eff_row=true)
    q_off = RCE._mode_jump_tail_quantity("chi_eff", RCE._PARAM_NAMES_15, amax)
    @test q_on(U) ≈ q_off(Yp)
end

@testset "chi_eff coordinates: option checks" begin
    base = (; moves="rw", spin_isotropic_max=0.99, chi_eff_reparam=true)
    @test RCE._chi_eff_check(base, 15, true) == 0.99
    @test_throws ArgumentError RCE._chi_eff_check(base, 15, false)                                  # NUTS moves
    @test_throws ArgumentError RCE._chi_eff_check(merge(base, (; nuts_beta=0.1)), 15, true)         # hybrid
    @test_throws ArgumentError RCE._chi_eff_check(Base.structdiff(base, (; spin_isotropic_max=0)), 15, true)
    @test_throws ArgumentError RCE._chi_eff_check(base, 11, true)                                   # aligned spins
    @test_throws ArgumentError RCE._chi_eff_check(merge(base, (; online_kde=true)), 15, true)
    @test_throws ArgumentError RCE._chi_eff_check(merge(base, (; reference="x")), 15, true)
    @test_throws ArgumentError RCE._chi_eff_check(merge(base, (; hessian_metric=2)), 15, true)
end

# `_run_smc` end to end on the CPU: an SNR-8 IMRPhenomXPHM injection in two detectors analysed with IMRPhenomXP, LVK spin map,
# random-walk moves, post-hoc evidence and stage dumps, with and without `chi_eff_reparam`. A plumbing / coordinates test:
# at 128 particles this 15-row posterior is far from converged (the statistical equivalence is the toy above), so log Z is
# only required to agree within a few nats; the outputs must be exactly consistent with the y-coordinate likelihood.
const _CE_FS = collect(20.0:0.5:256.0)
_ce_psd(f) = 1.0e-46 * (1 + (40 / f)^4 + (f / 150)^2)
function _ce_data(; snr=8.0)
    hp1, hc1 = GravitationalWaveforms.hphc(GravitationalWaveforms.IMRPhenomXPHM(), _CE_FS, 24.0, 12.0, 0.3, 0.1, 0.4, 0.0, 0.2, -0.1,
                                           _CE_FS[1], 0.8, 1.0, 1.0)
    resp = map((H1, L1)) do det
        Fp, Fc = antenna_response_gmst(geometry(det), 1.2, 0.2, 0.6, gmst(1126259462.4))
        (Fp .* hp1 .+ Fc .* hc1) .* cis.(-2pi .* _CE_FS .* 0.002)
    end
    snr1 = sqrt(sum(4 * 0.5 * sum(abs2.(h) ./ _ce_psd.(_CE_FS)) for h in resp))
    rng = MersenneTwister(12)
    return [LikelihoodData(_CE_FS, sqrt.(_ce_psd.(_CE_FS) ./ (4 * 0.5)) .* complex.(randn(rng, length(_CE_FS)), randn(rng, length(_CE_FS))) ./ sqrt(2) .+
                           h .* (snr / snr1), _ce_psd.(_CE_FS), det, 1126259462.4) for (h, det) in zip(resp, (H1, L1))]
end

@testset "chi_eff coordinates: _run_smc end to end (IMRPhenomXP, CPU)" begin
    data = _ce_data()
    pr = GWPrior{Float64}(; nrows=15, bounds=Dict("mc" => (13.0, 16.5), "q" => (0.2, 1.0), "chi1" => (-1.0, 1.0), "chi2" => (-1.0, 1.0),
                                                  "dL" => (0.05, 3.0), "t_c" => (-0.02, 0.02)))
    amax = 0.99
    out = Dict{Bool,Any}()
    for on in (false, true)
        d = mktempdir()
        r, nr = RCE._run_smc(data, IMRPhenomXP(); nwalkers=128, step_size=1e-3, max_treedepth=4, rng=Xoshiro(1), enforce_bounds=true,
                             outdir=d, lik_opts=(; time_reference=1), prior=pr, device="cpu",
                             smc_opts=(; moves="rw", spin_isotropic_max=amax, chi_eff_reparam=on, max_mutate=30, nfinal=3, rw_thin=2,
                                       posthoc_logz=true, posthoc_n=2560, dump_stages=true, mode_jumps=true, mode_jump_learn="tails",
                                       mode_jump_tails=["chi_eff", "mc"], mode_jump_tries=2))
        @test nr == 15
        # the y-coordinate likelihood (raw closure, spin map, support guard), as downstream analysis sees the rows
        freqs = RCE._representative_freqs(data)
        raw = (ll, pos) -> GravitationalWaveBayes.BatchedNUTS._raw_loglikelihood!(ll, pos, freqs, r.pe_cfg, r.data_for_grad, IMRPhenomXP(), nothing)
        lly = RCE._support_guard(RCE._spin_isotropic(raw, nothing, amax)[1], nothing, pr)[1]
        ly(X) = lly(zeros(size(X, 2)), Matrix(X))
        # outputs in y: logp = log p_y + logL(y) at the returned positions; every chain state inside the y prior
        lp = prior_logpdf!(zeros(128), pr, r.positions)
        @test all(isfinite, lp)
        @test maximum(abs, r.logp .- (lp .+ ly(r.positions))) < 1e-6
        @test all(isfinite, prior_logpdf!(zeros(128 * size(r.chain, 3)), pr, reshape(r.chain, 15, :)))
        @test r.chain[:, :, end] == r.positions
        # stage dumps in y: the dumped log-likelihoods are those of the dumped positions
        st = Serialization.deserialize(joinpath(d, "stages", "stage_2.jls"))
        ok = isfinite.(st.ll)
        @test maximum(abs, st.ll[ok] .- ly(st.positions)[ok]) < 1e-6
        s = read(joinpath(d, "smc_summary.txt"), String)
        zb = parse(Float64, match(r"posthoc_logZ_bridge = (\S+)", s).captures[1])
        out[on] = (; logZ=r.logZ, bridge=zb, ce=mean(_ce_phys(r.positions, amax)))
        println("  XP end to end: chi_eff_reparam ", on, ": SMC logZ ", round(r.logZ; digits=2), ", post-hoc bridge ", round(zb; digits=2),
                ", mean chi_eff ", round(out[on].ce; digits=3))
    end
    @test abs(out[true].logZ - out[false].logZ) < 5
    @test abs(out[true].bridge - out[false].bridge) < 3
end
