using Test, Random, Statistics, LinearAlgebra, Serialization
using GravitationalWaveBayes
import GravitationalWaveforms, GravitationalWaveData
using GravitationalWaveforms: IMRPhenomXHM
using GravitationalWaveData: H1, L1, V1, gmst, geometry, antenna_response_gmst

# Phase-sky coordinate (`sampler.smc_phase_sky = "<detector>"`): row 7 sampled as v = phase' - s arg R_d(sky, psi, cos_jn) / 2 --
# `PhaseSky`, `_phase_to_sky!` / `_phase_from_sky!`, the likelihood wrapper `_phase_sky`, the sky moves in that coordinate, the
# `_run_smc` wiring, scripts/checkpoint_from_stage.jl, and everything together with the PN-phase
# chart and the stage fit of the shear (harmonic order 2).
const RPS = Module(:RSmcPhaseSky)
Base.include(RPS, joinpath(@__DIR__, "..", "scripts", "run_from_config.jl"))
Base.include(RPS, joinpath(@__DIR__, "..", "scripts", "checkpoint_from_stage.jl"))

wrapdiff(a, b) = abs.(rem2pi.(a .- b, RoundNearest))
const GPS = 1126259462.4
const FG = collect(20.0:1.0:128.0)
_psdg(f) = 1.0e-46 * (1 + (40 / f)^4 + (f / 150)^2)
function _data(dets)
    hp, hc = GravitationalWaveforms.hphc(IMRPhenomXHM(), FG, 30.0, 22.0, 0.1, -0.1, 1.0, 1.2, 1.1; f_ref=FG[1])
    return collect(map(dets) do det
        Fp, Fc = antenna_response_gmst(geometry(det), 1.2, 0.2, 0.6, gmst(GPS))
        LikelihoodData(FG, (Fp .* hp .+ Fc .* hc) .* cis.(-2pi .* FG .* 0.002), _psdg.(FG), det, GPS)
    end)
end
const PR11 = GWPrior{Float64}(; nrows=11, bounds=Dict("mc" => (20.0, 26.0), "q" => (0.4, 1.0), "chi1" => (-0.5, 0.5), "chi2" => (-0.5, 0.5),
                                                     "dL" => (0.2, 3.0), "t_c" => (-0.03, 0.03)))
const PR15 = GWPrior{Float64}(; nrows=15, bounds=Dict("mc" => (10.0, 19.0), "q" => (0.1, 1.0)))
loc(d) = collect(geometry(d).location)
argR(det, X, w, g) = RPS._resp22_arg(det, X[8, w], X[9, w], X[11, w], X[10, w], g)

@testset "frame, round trip, the invariant" begin
    g = gmst(GPS)
    p = RPS.PhaseSky("H1", -1, g, PR15)
    @test p.det === H1 && p.s == -1 && p.g == mod2pi(g) && p.plo == 0 && p.PP == 2pi
    @test RPS._phase_sky_from_tuple(RPS._phase_sky_tuple(p), PR15) == p
    @test RPS._phase_sky_same(RPS._phase_sky_tuple(p), RPS._phase_sky_tuple(RPS.PhaseSky("H1", -1, g + 1e-13, PR15)))
    @test !RPS._phase_sky_same(RPS._phase_sky_tuple(p), RPS._phase_sky_tuple(RPS.PhaseSky("H1", 1, g, PR15)))
    @test !RPS._phase_sky_same(RPS._phase_sky_tuple(p), nothing) && RPS._phase_sky_same(nothing, nothing)
    @test_throws ArgumentError RPS.PhaseSky("H1", 0, g, PR15)                          # the sign is required
    @test_throws ArgumentError RPS.PhaseSky("K1", -1, g, PR15)                         # unknown detector
    X = sample_prior(Xoshiro(1), PR15, 50_000)
    for s in (-1, 1)
        q = RPS.PhaseSky("L1", s, g, PR15)
        V = RPS._phase_to_sky!(copy(X), q)
        @test V[[1:6; 8:15], :] == X[[1:6; 8:15], :]                                 # row 7 only
        @test all(0 .<= V[7, :] .< 2pi)
        # v = phase - s arg R / 2
        @test maximum(w -> wrapdiff(V[7, w], X[7, w] - s * argR(L1, X, w, q.g) / 2), axes(X, 2)) < 1e-12
        B = RPS._phase_from_sky!(copy(V), q)
        @test maximum(wrapdiff(B[7, :], X[7, :])) < 1e-12 && B[[1:6; 8:15], :] == X[[1:6; 8:15], :]
    end
    # the (2,2) signal phase at d, 2 phase + arg R_d, is a function of v alone (s = -1): mod 2 pi
    V = RPS._phase_to_sky!(copy(X), p)
    @test maximum(w -> wrapdiff(2 * X[7, w] + argR(H1, X, w, p.g), 2 * V[7, w]), axes(X, 2)) < 1e-11
end

@testset "uniform phase -> uniform v, unit Jacobian, prior unchanged" begin
    p = RPS.PhaseSky("H1", -1, gmst(GPS), PR11)
    n = 400_000
    X = sample_prior(Xoshiro(4), PR11, n)
    V = RPS._phase_to_sky!(copy(X), p)
    nb = 20
    c = [count(x -> (k - 1) * 2pi / nb <= x < k * 2pi / nb, V[7, :]) for k in 1:nb]
    chi2 = sum(abs2, c .- n / nb) / (n / nb)
    @info "uniform phase: chi^2 (19 dof) of v" chi2
    @test chi2 < 45
    # v independent of the rows it is shifted by (a uniform circle shifted by any function of other rows stays uniform)
    for r in (8, 9, 10, 11)
        @test abs(cor(cos.(V[7, :]), X[r, :])) < 0.01 && abs(cor(sin.(V[7, :]), X[r, :])) < 0.01
    end
    @test prior_logpdf!(zeros(n), PR11, V) == prior_logpdf!(zeros(n), PR11, X)
    for w in 1:20                                                                       # |det d(phase, rest) / d(v, rest)| = 1
        x = V[:, w]; h = 1e-6
        f(y) = RPS._phase_from_sky!(reshape(copy(y), :, 1), p)[:, 1]
        J = zeros(11, 11)
        for k in 1:11
            e = zeros(11); e[k] = h
            J[:, k] = (f(x .+ e) .- f(x .- e)) ./ 2h
        end
        J[7, :] .= rem2pi.(J[7, :] .* 2h, RoundNearest) ./ 2h
        @test abs(det(J)) ≈ 1 atol = 1e-5
    end
end

@testset "likelihood through the wrapper (XHM, CPU), with shear and the guard" begin
    data = _data((H1, L1)); W = 12
    cfg = RPS._pe_config(Float64, FG, W, 1e-3, 1, (; time_reference=1))
    ll! = (l, X) -> RPS._raw_loglikelihood!(l, X, FG, cfg, data, IMRPhenomXHM(), nothing)
    p = RPS.PhaseSky("H1", -1, gmst(GPS), PR11)
    X = sample_prior(Xoshiro(5), PR11, W)
    a = ll!(zeros(W), X)
    b = RPS._phase_sky(ll!, nothing, p)[1](zeros(W), RPS._phase_to_sky!(copy(X), p))
    @test maximum(abs, b .- a) < 1e-8 * maximum(abs, a)
    # `_run_smc`'s order: shear (inner), phase sky, guard (outer); sampler coordinates built in the reverse order
    s = RPS._phase_shear_spec((; phase_shear=100.0, phase_shear_mc=9.0), PR11)
    l3 = RPS._support_guard(RPS._phase_sky(RPS._phase_shear(ll!, nothing, s, PR11)[1], nothing, p)[1], nothing, PR11)[1]
    Y = RPS._phase_to_sky!(RPS._phase_shear!(copy(X), s, PR11), p)
    c3 = l3(zeros(W), Y)
    @test maximum(abs, c3 .- a) < 1e-8 * maximum(abs, a)
    lpg = RPS._phase_sky(ll!, (g, lp, x, m) -> nothing, p)[2]
    @test_throws ArgumentError lpg(zeros(11, W), zeros(W), Y, trues(W))
end

@testset "sky moves keep v: the same moves as the phase-compensated physical ones" begin
    g = gmst(GPS)
    X = sample_prior(Xoshiro(6), PR15, 400)
    for s in (-1, 1)
        p = RPS.PhaseSky("L1", s, g, PR15)
        tosamp(Z) = RPS._phase_to_sky!(copy(Z), p)
        tophys(Y) = RPS._phase_from_sky!(copy(Y), p)
        Y = tosamp(X)
        # ring: physical, compensated at L1 with sign s  ==  in v, uncompensated
        for step in (:mixed, :adaptive)
            phys = RPS._sky_ring_move(loc(H1), loc(L1), g, PR15; phase_det=L1, phase_sign=s, step)
            vmv = RPS._sky_ring_move(loc(H1), loc(L1), g, PR15; phase_det=L1, phase_sign=0, step)
            xp = similar(X); yp = similar(Y)
            phys(xp, X, Xoshiro(9)); vmv(yp, Y, Xoshiro(9))
            @test yp[7, :] == Y[7, :]                                                  # v kept bit for bit
            Z = tophys(yp)
            @test maximum(wrapdiff(Z[7, :], xp[7, :])) < 1e-9
            @test maximum(wrapdiff(Z[8, :], xp[8, :])) < 1e-9 && maximum(abs, Z[9, :] .- xp[9, :]) < 1e-10
        end
        # inclination flip: physical, compensated  ==  in v, uncompensated
        phys = RPS._incl_flip_move(L1, g, PR15; phase_sign=s)
        vflip = RPS._incl_flip_move(L1, g, PR15; phase_sign=0)
        xp = similar(X); yp = similar(Y)
        phys(xp, X, Xoshiro(9)); vflip(yp, Y, Xoshiro(9))
        @test yp[7, :] == Y[7, :]
        Z = tophys(yp)
        @test maximum(wrapdiff(Z[7, :], xp[7, :])) < 1e-9 && maximum(abs, Z[10, :] .- xp[10, :]) < 1e-15
    end
    # `_sky_moves(; phase_coord=true)` builds exactly those (the ring and flip without compensation)
    dets = _data((H1, L1))
    mv = RPS._sky_moves(dets, 1, PR15; phase_sign=-1, incl_flip="neg", phase_coord=true)
    Y = sample_prior(Xoshiro(7), PR15, 64)
    for m in mv
        yp = similar(Y); m(yp, Y, Xoshiro(3))
        @test yp[7, :] == Y[7, :]
    end
end

const RUNKW = (; moves="rw", max_mutate=4, min_mutate=2, nfinal=2, rw_thin=1, target_cess=0.5, dense=false, sky_ring=true, sky_phase=-1,
               incl_flip="neg", dump_stages=true, phase_shear=100.0, phase_shear_mc=9.0, mode_jumps=true, mode_jump_learn="tails",
               mode_jump_tails=["mc"], mode_jump_learn_beta=0.0, mode_jump_tail_min=1, online_kde=true, online_pool_max=100, checkpoint=true)
_run(data, dir; nw=16, kw...) = RPS._run_smc(data, IMRPhenomXHM(); nwalkers=nw, step_size=1e-3, max_treedepth=4, rng=Xoshiro(21),
                                             enforce_bounds=true, outdir=dir, lik_opts=(; time_reference=1), prior=PR11, device="cpu",
                                             smc_opts=merge(RUNKW, (; kw...)))[1]

@testset "end to end (`_run_smc`, XHM, CPU): outputs physical, dumps, checkpoint guard, resume, refusals" begin
    data = _data((H1, L1))
    s = RPS._phase_shear_spec((; phase_shear=100.0, phase_shear_mc=9.0), PR11)
    p = RPS.PhaseSky("H1", -1, gmst(GPS), PR11)
    cfg = RPS._pe_config(Float64, FG, 16, 1e-3, 1, (; time_reference=1))
    phys(X) = RPS._raw_loglikelihood!(zeros(size(X, 2)), X, FG, cfg, data, IMRPhenomXHM(), nothing)
    d = mktempdir()
    r = _run(data, d; phase_sky="H1")
    @test all(isfinite, r.logp) && isfinite(r.logZ)
    @test maximum(abs, r.logp .- prior_logpdf!(zeros(16), PR11, r.positions) .- phys(r.positions)) < 1e-6 * maximum(abs, r.logp)
    C = reshape(copy(r.chain), 11, :)
    @test all(0 .<= C[7, :] .<= 2pi) && all(0 .<= C[8, :] .<= 2pi) && all(-1 .<= C[9, :] .<= 1)
    for k in sort(filter(startswith("stage_"), readdir(joinpath(d, "stages"))))    # dumps: the sampler's v
        st = deserialize(joinpath(d, "stages", k))
        @test st.phase_sky == RPS._phase_sky_tuple(p)
        Z = copy(st.positions)
        @test phys(RPS._phase_unshear!(RPS._phase_from_sky!(Z, p), s, PR11)) ≈ st.ll rtol = 1e-8
    end
    @test deserialize(joinpath(d, "smc_checkpoint.jls")).phase_sky == RPS._phase_sky_tuple(p)
    @test_throws ArgumentError _run(data, d; resume=true)                   # phase' run on a v checkpoint
    @test_throws ArgumentError _run(data, d; phase_sky="L1", resume=true)       # another detector
    @test_throws ArgumentError _run(data, d; phase_sky="H1", sky_phase=1, resume=true)   # another sign
    # stop after stage 2, resume: the same run
    d2 = mktempdir()
    try _run(data, d2; phase_sky="H1", _stop_after=2) catch end
    @test isfile(joinpath(d2, "smc_checkpoint.jls"))
    r2 = _run(data, d2; phase_sky="H1", resume=true)
    @test r2.positions == r.positions && r2.logZ == r.logZ
    # the online flow instead of the KDE, and the phase-shear fit (it refits the v row)
    r = _run(data, mktempdir(); phase_sky="H1", online_kde=false, online_flow=true, flow_steps=5, flow_layers=2,
             flow_hidden=8, phase_shear_fit=true)
    @test all(isfinite, r.logp) && maximum(abs, r.logp .- prior_logpdf!(zeros(16), PR11, r.positions) .- phys(r.positions)) < 1e-6 * maximum(abs, r.logp)
    # refused combinations
    for kw in ((; moves="nuts"), (; nuts_beta=0.5), (; hessian_metric=2), (; reference="nonexistent_run"), (; extrinsic_sweeps=1),
               (; latent_nuts=true), (; relative_binning=(; epsilon=0.1)), (; sky_phase=0), (; phase_sky="V1"), (; phase_sky=true))
        @test_throws ArgumentError _run(data, mktempdir(); merge((; phase_sky="H1"), kw)...)
    end
end

@testset "checkpoint from a stage dump: phase' <-> v" begin
    data = _data((H1, L1))
    s = RPS._phase_shear_spec((; phase_shear=100.0, phase_shear_mc=9.0), PR11)
    p = RPS.PhaseSky("H1", -1, gmst(GPS), PR11)
    cfg = RPS._pe_config(Float64, FG, 32, 1e-3, 1, (; time_reference=1))
    phys(X) = RPS._raw_loglikelihood!(zeros(size(X, 2)), X, FG, cfg, data, IMRPhenomXHM(), nothing)
    sampler(ps) = (sd = Dict{String,Any}("smc_moves" => "rw", "smc_phase_shear" => 100.0, "smc_phase_shear_mc" => 9.0, "smc_sky_phase" => -1);
                        ps && (sd["smc_phase_sky"] = "H1"); sd)
    ccfg = Dict{String,Any}("sampler" => sampler(true), "event" => Dict{String,Any}("trigger_time" => GPS),
                            "detectors" => [Dict{String,Any}("name" => "H1"), Dict{String,Any}("name" => "L1")])
    pc = RPS._phase_sky_from_cfg(ccfg, PR11)
    @test RPS._phase_sky_tuple(pc) == RPS._phase_sky_tuple(p)
    @test RPS._phase_sky_from_cfg(Dict{String,Any}("sampler" => Dict{String,Any}()), PR11) === nothing
    # an old phase' run's stage 1 -> a v checkpoint
    d = mktempdir(); _run(data, d; nw=32, mode_jumps=false)
    dumps = [deserialize(joinpath(d, "stages", "stage_1.jls"))]
    @test get(dumps[1], :phase_sky, nothing) === nothing
    ck = RPS.checkpoint_from_stages(dumps, sampler(false), sampler(true), PR11; step=0.5, seed=1, phase_sky=pc)
    @test ck.phase_sky == RPS._phase_sky_tuple(p)
    full = deserialize(joinpath(d, "smc_checkpoint.jls"))
    @test keys(ck) == keys(full)
    back = RPS._phase_unshear!(RPS._phase_from_sky!(copy(ck.smc.positions), p), s, PR11)
    @test phys(back) ≈ dumps[1].ll rtol = 1e-8
    e = mktempdir(); serialize(joinpath(e, "smc_checkpoint.jls"), ck)
    re = _run(data, e; nw=32, mode_jumps=false, phase_sky="H1", resume=true)
    @test isfinite(re.logZ) && all(isfinite, re.logp)
    @test_throws ArgumentError _run(data, e; nw=32, mode_jumps=false, resume=true)     # not into a phase' run
    @test_throws ArgumentError RPS.checkpoint_from_stages(dumps, sampler(false), sampler(true), PR11; step=0.5)   # frame missing
    # and back: a v run's dump -> a phase' checkpoint
    h = mktempdir(); _run(data, h; nw=32, mode_jumps=false, phase_sky="H1")
    bd = [deserialize(joinpath(h, "stages", "stage_1.jls"))]
    ck2 = RPS.checkpoint_from_stages(bd, sampler(true), sampler(false), PR11; step=0.5)
    @test ck2.phase_sky === nothing
    @test phys(RPS._phase_unshear!(copy(ck2.smc.positions), s, PR11)) ≈ bd[1].ll rtol = 1e-8
    @test_throws ArgumentError RPS.checkpoint_from_stages([merge(bd[1], (; phase_sky=nothing))], sampler(true), sampler(false), PR11; step=0.5)
end

# ---- with the shear fit on: precessing 15-row prior, LVK spin map -------------------
const AM = 0.99
const PRT = GWPrior{Float64}(; nrows=15, bounds=Dict("mc" => (13.0, 16.5), "q" => (0.2, 1.0), "chi1" => (-1.0, 1.0), "chi2" => (-1.0, 1.0),
                                                    "dL" => (0.05, 3.0), "t_c" => (-0.02, 0.02)))
const TF, TK, TKAPPA = 400.0, 10.0, 8.0
# toy log-likelihood on the raw (physical) rows: Gaussians in mc, q, chi1z, t_c, ra, and the (2,2) phase at H1 wound around (t, mc):
# kappa (cos 2 (phase + arg R_H1 / 2 - pi TF t - TK (mc - 14.5) - 0.4) - 1)
_toy_ll(x, kappa) = -0.5 * (((x[1] - 14.5) / 0.3)^2 + ((x[2] - 0.6) / 0.15)^2 + ((x[3] - 0.2) / 0.3)^2 + ((x[6] - 0.002) / 0.004)^2 +
                            (rem2pi(x[8] - 1.0, RoundNearest) / 0.8)^2) +
                    kappa * (cos(2 * (x[7] + RPS._resp22_arg(H1, x[8], x[9], x[11], x[10], mod2pi(gmst(GPS))) / 2 - pi * TF * x[6] - TK * (x[1] - 14.5) - 0.4)) - 1)
_toy!(ll, pos) = (for w in axes(pos, 2); ll[w] = _toy_ll(view(pos, :, w), TKAPPA); end; ll)
const TFS = collect(20.0:4.0:128.0)
_tdata() = [LikelihoodData(TFS, zeros(ComplexF64, length(TFS)), fill(1e-46, length(TFS)), det, GPS) for det in (H1, L1)]
_tsampler(on) = (d = Dict{String,Any}("smc_moves" => "rw", "smc_phase_shear" => 60.0, "smc_phase_shear_fit" => true, "smc_sky_phase" => -1, "_spin_amax" => AM);
                 on && (d["smc_phase_sky"] = "H1"); d)
_tcfg(on) = Dict{String,Any}("sampler" => _tsampler(on), "event" => Dict{String,Any}("trigger_time" => GPS),
                             "detectors" => [Dict{String,Any}("name" => "H1"), Dict{String,Any}("name" => "L1")])
const TKW = (; moves="rw", spin_isotropic_max=AM, sky_ring=true, sky_phase=-1, incl_flip="neg", max_mutate=40, min_mutate=5,
             nfinal=4, rw_thin=2, target_cess=0.7, dense=true, dump_stages=true, phase_shear=60.0, phase_shear_fit=true, mode_jumps=true,
             mode_jump_learn="tails", mode_jump_tails=["chi_eff", "mc", "q"], mode_jump_tries=2, online_flow=true, flow_steps=100, flow_layers=2,
             flow_hidden=16, flow_batch=128, online_pool_max=1000, checkpoint=true, _loglik=_toy!)
_trun(dir, on; nw=256, seed=5, kw...) = RPS._run_smc(_tdata(), GravitationalWaveforms.IMRPhenomXP(); nwalkers=nw, step_size=1e-3, max_treedepth=4,
    rng=Xoshiro(seed), enforce_bounds=true, outdir=dir, lik_opts=(; time_reference=1), prior=PRT, device="cpu",
    smc_opts=merge(TKW, on ? (; phase_sky="H1") : (;), (; kw...)))[1]
_tdumps(d) = [deserialize(joinpath(d, "stages", "stage_$k.jls")) for k in 1:length(filter(startswith("stage_"), readdir(joinpath(d, "stages"))))]
const LYT = RPS._support_guard(RPS._spin_isotropic(_toy!, nothing, AM)[1], nothing, PRT)[1]     # y spins, everything else physical
_lyt(Y) = LYT(zeros(size(Y, 2)), Matrix(Y))
# rows as a dump / a checkpoint holds them -> (y spins, physical phase)
function _tphys(X, e)
    Y = Matrix{Float64}(X)
    p = RPS._phase_sky_from_tuple(e.phase_sky, PRT); p === nothing || RPS._phase_from_sky!(Y, p)
    return RPS._phase_unshear!(Y, RPS._shear_from_tuple(e.shear), PRT)
end

@testset "shear fit of v: harmonic order 2 (pi ambiguity)" begin
    o = RPS._shear_fit_opts((; phase_shear_fit=true))
    n = 4096; rng = Xoshiro(31); p = RPS.PhaseSky("H1", -1, gmst(GPS), PR15)
    X = sample_prior(rng, PR15, n)
    X[1, :] .= 14.5 .+ 0.05 .* randn(rng, n); X[2, :] .= clamp.(0.25 .+ 0.05 .* randn(rng, n), 0.11, 0.99); X[6, :] .= 1e-3 .* randn(rng, n)
    # physical v = phase - s arg R / 2 on a wound ridge, one constant per inclination mode, each point in one of two modes pi apart
    X[7, :] .= mod.(ifelse.(X[10, :] .>= 0, 1.0, 3.0) .+ pi * 300 .* X[6, :] .+ 80 .* (X[1, :] .- 14.5) .+ 10 .* log.(X[2, :]) .+
                    pi .* rand(rng, Bool, n) .+ 0.2 .* randn(rng, n), 2pi)
    RPS._phase_from_sky!(X, p)
    s0 = RPS._phase_shear_spec((; phase_shear=140.0, phase_shear_mc=14.0), PR15)
    V = RPS._phase_to_sky!(RPS._phase_shear!(copy(X), s0, PR15), p)
    t = @elapsed ((new, info) = RPS._shear_fit(V, s0, PR15, o; rng=Xoshiro(1), order=2))
    @info "order-2 fit" new info.r0 info.r seconds = t
    @test new !== nothing && info.r0 < 0.2 && info.r > 0.8
    @test abs(new.f - 300) < 15 && abs(new.k - 80) < 5 && abs(new.b - 10) < 1.5 && new.mc0 == s0.mc0
    @test RPS._shear_fit(V, s0, PR15, o; rng=Xoshiro(1))[1] === nothing                         # order 1 sees no ridge in v
    @test RPS._shear_fit(RPS._phase_shear!(copy(X), s0, PR15), s0, PR15, o; rng=Xoshiro(1), order=2)[1] === nothing   # nor order 2 in phase'
    V2 = RPS._reshear!(copy(V), s0, new, PR15)
    @test RPS._shear_fit(V2, new, PR15, o; rng=Xoshiro(2), order=2)[1] === nothing              # refitting changes nothing
    @test maximum(wrapdiff(RPS._phase_unshear!(RPS._phase_from_sky!(copy(V2), p), new, PR15)[7, :], X[7, :])) < 1e-9   # the same physical points
    # the phasor grid is the direct one
    ph = V[7, 1:500]; Uz = randn(Xoshiro(8), 500, 3); gr = [V[10, 1:500] .>= 0, V[10, 1:500] .< 0]; ax = -2.0:0.5:2.0; w0 = [0.3, -1.0, 2.0]
    pts = vec([w0 .+ [a, b, c] for a in ax, b in ax, c in ax]); rd = [RPS._shear_coherence(ph, Uz, gr, 1:2:500, q, 2) for q in pts]
    wg, rg = RPS._shear_grid(ph, Uz, gr, 1:2:500, w0, 2.0, 0.5, 2)
    @test rg ≈ maximum(rd) rtol = 1e-12
    @test wg == pts[argmax(rd)]
    # no ridge: kept
    Xn = copy(V); Xn[7, :] .= 2pi .* rand(Xoshiro(3), n)
    @test RPS._shear_fit(Xn, s0, PR15, o; rng=Xoshiro(4), order=2)[1] === nothing
    # the stage hook: it fits, and maps v so that the physical points stay
    U = copy(V); fshr = Ref(s0)
    out = RPS._shear_fit_hook(o, fshr, PR15; order=2)(1, U, zeros(n), 0.5)
    @test out !== nothing && abs(fshr[].f - 300) < 15 && abs(fshr[].k - 80) < 5 && abs(fshr[].b - 10) < 1.5
    W = copy(U); out.positions!(W)
    @test W[[1:6; 8:15], :] == U[[1:6; 8:15], :]
    Z = RPS._phase_unshear!(RPS._phase_from_sky!(copy(W), p), fshr[], PR15)
    @test maximum(wrapdiff(Z[7, :], X[7, :])) < 1e-5
    # the start shear of a checkpoint from a dump: the order-2 fit of v, from a v dump and from a phase' dump
    cs = Dict{String,Any}("smc_phase_shear" => 140.0, "smc_phase_shear_mc" => 14.0, "smc_phase_shear_fit" => true)
    dv = (; positions=copy(V), ll=zeros(n), beta=0.5, pool=nothing, shear=RPS._shear_tuple(s0),  phase_sky=RPS._phase_sky_tuple(p))
    dp = (; positions=RPS._phase_shear!(copy(X), s0, PR15), ll=zeros(n), beta=0.5, pool=nothing, shear=RPS._shear_tuple(s0))
    for d in (dv, dp)
        st = RPS._ckpt_start_shear(d, s0, cs, PR15; phase_sky=p)
        @test abs(st.f - 300) < 15 && abs(st.k - 80) < 5 && abs(st.b - 10) < 1.5
        @test RPS._ckpt_start_shear(d, s0, cs, PR15) == s0                                      # a phase' run: order 1, nothing to fit
    end
end

@testset "shear fit + phase sky, end to end (`_run_smc`, toy likelihood with a wound v ridge)" begin
    d = mktempdir(); r = _trun(d, true; posthoc_logz=true, posthoc_K=4, posthoc_n=5120)
    lp = prior_logpdf!(zeros(256), PRT, r.positions)
    @test all(isfinite, r.logp) && maximum(abs, r.logp .- lp .- _lyt(r.positions)) < 1e-5       # outputs physical
    @test r.chain[:, :, end] == r.positions
    D = _tdumps(d); ck = deserialize(joinpath(d, "smc_checkpoint.jls"))
    for e in D
        @test e.phase_sky == (; det="H1", s=-1, g=mod2pi(gmst(GPS)))
        @test maximum(abs, _lyt(_tphys(e.positions, e)) .- e.ll) < 1e-5
        e.pool === nothing || @test maximum(abs, _lyt(_tphys(e.pool.positions, e)) .- e.pool.ll) < 1e-5
    end
    @test length(unique(e.shear for e in D)) >= 2                                               # the fit moved the shear on the way
    sh = RPS._shear_from_tuple(ck.shear)
    @info "all on: shear found" sh truth = (TF, TK)
    @test abs(sh.f - TF) < 40 && abs(sh.k - TK) < 2
    # log Z: E_prior[Gaussians] x I0(kappa) exp(-kappa) (the phase is uniform whatever the other rows)
    n = 2_000_000; Yp = sample_prior(Xoshiro(77), PRT, n); C = isotropic_spins!(similar(Yp), Yp, AM)
    z0 = log(mean(exp(_toy_ll(view(C, :, w), 0.0)) for w in 1:n)); i0 = mean(exp(TKAPPA * (cos(t) - 1)) for t in range(0, 2pi; length=1001)[1:1000])
    zb = parse(Float64, match(r"posthoc_logZ_bridge = (\S+)", read(joinpath(d, "smc_summary.txt"), String)).captures[1])
    @info "all on: log Z" smc = r.logZ bridge = zb exact = z0 + log(i0)
    @test abs(r.logZ - z0 - log(i0)) < 0.6
    @test abs(zb - z0 - log(i0)) < 0.6
    # stop after stage 2 and resume: the same run; other phase coordinates are refused
    d2 = mktempdir()
    try _trun(d2, true; _stop_after=2) catch end
    r2 = _trun(d2, true; resume=true)
    @test r2.positions == _trun(mktempdir(), true).positions
    @test_throws ArgumentError _trun(d, true; resume=true, phase_sky="L1")
    @test_throws ArgumentError _trun(d, true; resume=true, sky_phase=1)
    @test_throws ArgumentError _trun(d, false; resume=true)      # phase' run on a v checkpoint
    # checkpoints from stage dumps, phase' <-> v
    a = mktempdir(); _trun(a, false); A = _tdumps(a)
    @test A[end].phase_sky === nothing
    frames(on) = (; phase_sky=RPS._phase_sky_from_cfg(_tcfg(on), PRT))
    up = RPS.checkpoint_from_stages(A, _tsampler(false), _tsampler(true), PRT; step=0.3, seed=1, frames(true)...)
    @test up.phase_sky == D[1].phase_sky && up.smc.ll == A[end].ll
    @test maximum(abs, _lyt(_tphys(up.smc.positions, up)) .- A[end].ll) < 1e-5
    @test maximum(abs, _lyt(_tphys(up.smc.pool, up)) .- A[end].pool.ll) < 1e-5
    down = RPS.checkpoint_from_stages(D, _tsampler(true), _tsampler(false), PRT; step=0.3, seed=1)
    @test down.phase_sky === nothing && maximum(abs, _lyt(_tphys(down.smc.positions, down)) .- D[end].ll) < 1e-5
    c = mktempdir(); serialize(joinpath(c, "smc_checkpoint.jls"), up)
    rc = _trun(c, true; resume=true)
    @test all(isfinite, rc.logp) && maximum(abs, rc.logp .- prior_logpdf!(zeros(256), PRT, rc.positions) .- _lyt(rc.positions)) < 1e-5
end
