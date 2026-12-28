using Test, Random, Statistics, LinearAlgebra, Serialization
using GravitationalWaveBayes
using GravitationalWaveBayes: smc_sample, NUTSConfig
import GravitationalWaveforms, GravitationalWaveData
using GravitationalWaveforms: IMRPhenomXHM
using GravitationalWaveData: H1, L1, V1, gmst, geometry, antenna_response_gmst

# The sampler's phase shear (`sampler.smc_phase_shear` = f, Hz; `sampler.smc_phase_shear_mc` = k, rad per solar mass):
# phase' = phase - pi f t - k (mc - mc0), `_phase_shear` / `_phase_unshear!`, the run_from_config wiring and
# scripts/checkpoint_from_stage.jl.
const RSH = Module(:RSmcShear)
Base.include(RSH, joinpath(@__DIR__, "..", "scripts", "run_from_config.jl"))
Base.include(RSH, joinpath(@__DIR__, "..", "scripts", "checkpoint_from_stage.jl"))

wrapdiff(a, b) = abs.(rem2pi.(a .- b, RoundNearest))
_spec(pr; f=140.0, k=14.0) = RSH._phase_shear_spec(Dict("smc_phase_shear" => f, "smc_phase_shear_mc" => k), pr)
const PR15 = GWPrior{Float64}(; nrows=15, bounds=Dict("mc" => (10.0, 19.0), "q" => (0.1, 1.0)))

# the code before the chirp-mass term, verbatim: the time shear alone must stay bit-identical
function _old_unshear(X, fsh, pr)
    lo, hi, _ = prior_bounds(pr); Y = copy(X)
    for w in axes(Y, 2); Y[7, w] = lo[7] + mod(X[7, w] + pi * fsh * X[6, w] - lo[7], hi[7] - lo[7]); end
    return Y
end

@testset "off / time-only: unchanged" begin
    X = sample_prior(Xoshiro(1), PR15, 5000)
    s0 = RSH._phase_shear_spec(Dict{String,Any}(), PR15)
    @test !RSH._shear_on(s0)
    st = _spec(PR15; k=0.0)
    @test RSH._shear_on(st) && st.k == 0 && st == RSH._phase_shear_spec((; phase_shear=140.0), PR15)
    @test RSH._phase_unshear!(copy(X), st, PR15) == _old_unshear(X, 140.0, PR15) == RSH._phase_unshear!(copy(X), 140.0, PR15)
    @test RSH._phase_shear((l, p) -> l .= p[7, :], nothing, 140.0, PR15)[1](zeros(5000), X) == _old_unshear(X, 140.0, PR15)[7, :]
end

@testset "round trip, wrapping, unit Jacobian" begin
    X = sample_prior(Xoshiro(2), PR15, 20000)
    lo, hi, _ = prior_bounds(PR15)
    for (f, k) in ((140.0, 14.0), (0.0, 14.0), (140.0, -30.0))
        s = _spec(PR15; f, k)
        @test s.mc0 == 14.5
        Y = RSH._phase_shear!(copy(X), s, PR15)
        @test all(lo[7] .<= Y[7, :] .<= hi[7])
        @test Y[[1:6; 8:15], :] == X[[1:6; 8:15], :]                     # masses, time, spins (so chi_eff too) untouched
        @test maximum(wrapdiff(Y[7, :], X[7, :] .- pi * f .* X[6, :] .- k .* (X[1, :] .- 14.5))) < 1e-11
        Z = RSH._phase_unshear!(copy(Y), s, PR15)
        @test maximum(wrapdiff(Z[7, :], X[7, :])) < 1e-11
        @test prior_logpdf!(zeros(20000), PR15, Y) == prior_logpdf!(zeros(20000), PR15, X)     # the prior is unchanged
        # |det| of phase' -> phase by central differences, all rows
        x = Y[:, 1]; x[7] = 3.0; J = zeros(15, 15); h = 1e-6
        for c in 1:15
            a = copy(x); a[c] += h; b = copy(x); b[c] -= h
            A = RSH._phase_unshear!(reshape(a, :, 1), s, PR15); B = RSH._phase_unshear!(reshape(b, :, 1), s, PR15)
            J[:, c] = [r == 7 ? rem2pi(A[r] - B[r], RoundNearest) : A[r] - B[r] for r in 1:15] ./ 2h
        end
        @test abs(det(J)) ≈ 1 atol = 1e-6
    end
    @test_throws ArgumentError _spec(PR15; k=Inf)
end

const FG = collect(20.0:1.0:128.0)
_psdg(f) = 1.0e-46 * (1 + (40 / f)^4 + (f / 150)^2)
function _data(dets)
    hp, hc = GravitationalWaveforms.hphc(IMRPhenomXHM(), FG, 30.0, 22.0, 0.1, -0.1, 1.0, 1.2, 1.1; f_ref=FG[1])
    return collect(map(dets) do det
        Fp, Fc = antenna_response_gmst(geometry(det), 1.2, 0.2, 0.6, gmst(1126259462.4))
        LikelihoodData(FG, (Fp .* hp .+ Fc .* hc) .* cis.(-2pi .* FG .* 0.002), _psdg.(FG), det, 1126259462.4)
    end)
end
const PR11 = GWPrior{Float64}(; nrows=11, bounds=Dict("mc" => (20.0, 26.0), "q" => (0.4, 1.0), "chi1" => (-0.5, 0.5), "chi2" => (-0.5, 0.5),
                                                     "dL" => (0.2, 3.0), "t_c" => (-0.03, 0.03)))

@testset "likelihood and gradient through the shear (XHM, CPU)" begin
    data = _data((H1, L1)); W = 12
    cfg = RSH._pe_config(Float64, FG, W, 1e-3, 1, (; time_reference=1))
    ll! = (l, X) -> RSH._raw_loglikelihood!(l, X, FG, cfg, data, IMRPhenomXHM(), nothing)
    BN = GravitationalWaveBayes.BatchedNUTS
    lpg! = BN.xhm_binparallel_logp_and_grad(data, cfg, FG; backend=BN.KernelAbstractions.CPU(), nwalkers=W, setup=:device,
                                            box=X -> prior_support_vec(PR11, X))
    s = _spec(PR11; k=9.0)
    X = sample_prior(Xoshiro(3), PR11, W); Y = RSH._phase_shear!(copy(X), s, PR11)
    l2!, lpg2! = RSH._phase_shear(ll!, lpg!, s, PR11)
    a = zeros(W); b = zeros(W); ll!(a, X); l2!(b, Y)
    @test maximum(abs, b .- a) < 1e-8 * maximum(abs, a)
    g = zeros(11, W); lp = zeros(W); lpg2!(g, lp, Y, trues(W))
    g0 = zeros(11, W); lp0 = zeros(W); lpg!(g0, lp0, X, trues(W))
    @test lp ≈ lp0 rtol = 1e-9
    @test g[[2:5; 7:11], :] ≈ g0[[2:5; 7:11], :] rtol = 1e-7
    # rows 1 (mc), 6 (t), 7 (phase'): finite differences of the sheared log-density itself
    for (r, h) in ((1, 2e-6), (6, 1e-8), (7, 1e-6))
        P = copy(Y); P[r, :] .+= h; M = copy(Y); M[r, :] .-= h
        lP = zeros(W); lM = zeros(W); gs = zeros(11, W)
        lpg2!(gs, lP, P, trues(W)); lpg2!(gs, lM, M, trues(W))
        fd = (lP .- lM) ./ 2h
        @test maximum(abs.(fd .- g[r, :]) ./ (1 .+ abs.(fd))) < 1e-3
    end
end

@testset "sky / inclination moves are the same moves in phase'" begin
    # the moves shift the phase row by a function of the sky and orientation rows: sheared coordinates must give the
    # image of the physical move (same random numbers), so their proposals stay symmetric and their acceptance the same
    dets = (H1, L1, V1); g = gmst(1126259462.4); s = _spec(PR15)
    X = sample_prior(Xoshiro(4), PR15, 400); Y = RSH._phase_shear!(copy(X), s, PR15)
    loc(d) = geometry(d).location
    for mv in (RSH._sky_ring_move(loc(H1), loc(L1), g, PR15; phase_det=L1, phase_sign=-1),
               RSH._sky_reflect_move([loc(d) for d in dets], g, PR15), RSH._incl_flip_move(L1, g, PR15))
        xp = similar(X); yp = similar(Y)
        mv(xp, X, Xoshiro(9)); mv(yp, Y, Xoshiro(9))
        Z = RSH._phase_unshear!(copy(yp), s, PR15)
        @test Z[[1:6; 8:15], :] == xp[[1:6; 8:15], :]
        @test maximum(wrapdiff(Z[7, :], xp[7, :])) < 1e-10
    end
end

@testset "with the isotropic spin map and the chi_eff coordinate" begin
    s = _spec(PR15); amax = 0.99
    Y = sample_prior(Xoshiro(11), PR15, 500)                                     # spins as y, physical phase
    f!(l, X) = (l .= vec(sum(X .* (1:15); dims=1)) .- 7 .* X[7, :] .+ cos.(X[7, :]); l)     # reads every row, the phase through cos
    want = f!(zeros(500), isotropic_spins!(similar(Y), Y, amax))
    U = chi_eff_coords!(similar(Y), RSH._phase_shear!(copy(Y), s, PR15), amax)   # the sampler's rows
    g1! = RSH._phase_shear(f!, nothing, s, PR15)[1]                              # wrapped in `_run_smc`'s order
    g2! = RSH._support_guard(RSH._spin_isotropic(g1!, nothing, amax)[1], nothing, PR15)[1]
    @test RSH._chi_eff_reparam(g2!, nothing, amax)[1](zeros(500), U) ≈ want rtol = 1e-9
    lp! = RSH._chi_eff_logprior(PR15, amax)                                      # the prior's Jacobian does not see the shear
    @test lp!(zeros(500), U) == lp!(zeros(500), chi_eff_coords!(similar(Y), Y, amax))
end

# A wound ridge with a known answer: phase = a (mc - 14.5) + pi 140 t + N(0, 0.15), mc ~ N(14.5, 0.35), t ~ N(0, 3e-3).
@testset "SMC on a wound phase-mass ridge" begin
    a = 14.0
    function ridge!(l, X)
        for w in axes(X, 2)
            d = rem2pi(X[7, w] - a * (X[1, w] - 14.5) - pi * 140 * X[6, w] - 1.0, RoundNearest)
            l[w] = -0.5 * (((X[1, w] - 14.5) / 0.35)^2 + (X[6, w] / 3e-3)^2 + (d / 0.15)^2)
        end
        return l
    end
    function go(k, seed)
        s = _spec(PR15; k); rng = Xoshiro(seed); n = 1024
        l! = RSH._phase_shear(ridge!, nothing, s, PR15)[1]
        r = smc_sample(sample_prior(rng, PR15, n), l!, nothing, zeros(n); cfg=NUTSConfig{Float64}(; max_treedepth=4, nwarmup=0,
                       bounds=RSH._sampled_space_bounds(PR15)), rng, moves=:rw, max_mutate=300, nfinal=20, rw_thin=5, dense=true,
                       logprior! = (lp, X) -> prior_logpdf!(lp, PR15, X), mode_jumps=true, mode_jump_rows=[1, 2, 6, 7],
                       mode_jump_tries=2)
        C = reshape(copy(r.chain), 15, :); RSH._phase_unshear!(C, s, PR15)
        return (; C, r.logZ, draws=sum(m.draws for m in r.stage_mix))
    end
    lo, hi, _ = prior_bounds(PR15)
    logz = log(0.35 * 3e-3 * 0.15 * (2pi)^1.5 / ((hi[1] - lo[1]) * (hi[6] - lo[6]) * 2pi))
    on = go(14.0, 1); off = go(0.0, 1)
    @info "wound ridge: mutation draws over the ladder" on.draws off.draws on.logZ off.logZ logz
    @test on.draws < off.draws
    @test on.logZ ≈ logz atol = 0.25
    C = on.C
    @test mean(C[1, :]) ≈ 14.5 atol = 0.04
    @test std(C[1, :]) ≈ 0.35 rtol = 0.08
    @test std(C[6, :]) ≈ 3e-3 rtol = 0.08
    d = rem2pi.(C[7, :] .- a .* (C[1, :] .- 14.5) .- pi * 140 .* C[6, :] .- 1.0, RoundNearest)
    @test abs(mean(d)) < 0.02
    @test std(d) ≈ 0.15 rtol = 0.08
end

@testset "end to end (`_run_smc`, XHM, CPU): keys, outputs in the physical phase, checkpoint guard" begin
    data = _data((H1, L1))
    run(dir; kw...) = RSH._run_smc(data, IMRPhenomXHM(); nwalkers=16, step_size=1e-3, max_treedepth=4, rng=Xoshiro(21), enforce_bounds=true,
        outdir=dir, lik_opts=(; time_reference=1), prior=PR11, device="cpu",
        smc_opts=(; moves="rw", max_mutate=4, min_mutate=2, nfinal=2, rw_thin=1, target_cess=0.5, dense=false, sky_ring=true, sky_phase=-1,
                  dump_stages=true, kw...))[1]
    r0 = run(mktempdir(); phase_shear=100.0)
    r1 = run(mktempdir(); phase_shear=100.0, phase_shear_mc=0.0)
    @test r0.positions == r1.positions && r0.logZ == r1.logZ
    d = mktempdir()
    r = run(d; phase_shear=100.0, phase_shear_mc=9.0, checkpoint=true)
    cfg = RSH._pe_config(Float64, FG, 16, 1e-3, 1, (; time_reference=1))
    phys(X) = RSH._raw_loglikelihood!(zeros(16), X, FG, cfg, data, IMRPhenomXHM(), nothing)
    lp = prior_logpdf!(zeros(16), PR11, r.positions)
    @test maximum(abs, r.logp .- lp .- phys(r.positions)) < 1e-6 * maximum(abs, r.logp)       # outputs: physical phase
    ks = sort(filter(startswith("stage_"), readdir(joinpath(d, "stages"))))
    st = deserialize(joinpath(d, "stages", ks[1]))                                             # dumps: the sampler's phase'
    s = RSH._phase_shear_spec((; phase_shear=100.0, phase_shear_mc=9.0), PR11)
    @test phys(RSH._phase_unshear!(copy(st.positions), s, PR11)) ≈ st.ll rtol = 1e-8
    @test deserialize(joinpath(d, "smc_checkpoint.jls")).shear == (100.0, 9.0, 23.0)
    @test_throws ArgumentError run(d; phase_shear=100.0, phase_shear_mc=8.0, resume=true)
    @test_throws ArgumentError run(d; phase_shear=100.0, resume=true)
    @test_throws ArgumentError run(mktempdir(); phase_shear_mc=9.0, extrinsic_sweeps=1)
    # a reference density is built in phase' (chain.jls holds the physical phase)
    ref = mktempdir(); X = sample_prior(Xoshiro(5), PR11, 3000); X[1, :] .= 23 .+ 0.3 .* randn(Xoshiro(6), 3000)
    X[6, :] .= 1e-3 .* randn(Xoshiro(7), 3000); X[7, :] .= mod.(1 .+ 9.0 .* (X[1, :] .- 23) .+ pi * 100 .* X[6, :] .+ 0.1 .* randn(Xoshiro(8), 3000), 2pi)
    serialize(joinpath(ref, "chain.jls"), (; chain=reshape(X, 11, 100, 30)))
    write(joinpath(ref, "config_used.toml"), "[sampler]\nmethod = \"smc\"\n")
    opts = (; phase_shear=100.0, phase_shear_mc=9.0, reference_alpha=0.01)
    R, _ = RSH._smc_reference(ref, PR11, (;), opts, Xoshiro(9))
    S = sample_reference(Xoshiro(10), R, 4000)
    @test abs(mean(cis.(S[7, :]))) > 0.9                                                      # tight in phase', wound in phase
    @test abs(mean(cis.(X[7, :]))) < 0.2
end

@testset "checkpoint from a stage dump (scripts/checkpoint_from_stage.jl)" begin
    data = _data((H1, L1))
    sampler(k) = Dict{String,Any}("smc_moves" => "rw", "smc_phase_shear" => 100.0, "smc_phase_shear_mc" => k, "smc_mode_jumps" => true,
        "smc_mode_jump_learn" => "tails", "smc_mode_jump_tails" => ["mc"], "smc_mode_jump_learn_beta" => 0.0, "smc_mode_jump_tail_min" => 1,
        "smc_mode_jump_tail_frac" => [0.1, 0.2])
    function run(dir, k; kw...)
        smc_opts = (; moves="rw", max_mutate=4, min_mutate=2, nfinal=2, rw_thin=1, target_cess=0.5, dense=false, dump_stages=true, phase_shear=100.0,
                    phase_shear_mc=k, mode_jumps=true, mode_jump_learn="tails", mode_jump_tails=["mc"], mode_jump_learn_beta=0.0, mode_jump_tail_min=1,
                    mode_jump_tail_frac=[0.1, 0.2], checkpoint=true, kw...)
        return RSH._run_smc(data, IMRPhenomXHM(); nwalkers=32, step_size=1e-3, max_treedepth=4, rng=Xoshiro(21), enforce_bounds=true, outdir=dir,
                            lik_opts=(; time_reference=1), prior=PR11, device="cpu", smc_opts)[1]
    end
    d = mktempdir(); run(d, 0.0)
    dumps = [deserialize(joinpath(d, "stages", "stage_1.jls"))]
    full = deserialize(joinpath(d, "smc_checkpoint.jls"))
    ck = RSH.checkpoint_from_stages(dumps, sampler(0.0), sampler(9.0), PR11; step=0.5, logZ=-3.0, seed=1)
    @test keys(ck) == keys(full) && Set(keys(ck.smc)) == Set(keys(full.smc))                  # every field the sampler reads back
    bad = [k for k in keys(ck.smc) if typeof(ck.smc[k]) != typeof(full.smc[k])]
    @test isempty(bad)
    same = RSH.checkpoint_from_stages(dumps, sampler(0.0), sampler(0.0), PR11; step=0.5)
    @test maximum(wrapdiff(same.smc.positions[7, :], dumps[1].positions[7, :])) < 1e-11
    nd = length(same.smc.mj_deltas)
    @test nd > 0 && same.smc.mj_deltas ≈ full.smc.mj_deltas[1:nd]                             # the vectors the run itself learned there
    # the population is the same physical one, in the new coordinates
    s9 = RSH._phase_shear_spec((; phase_shear=100.0, phase_shear_mc=9.0), PR11)
    cfg = RSH._pe_config(Float64, FG, 32, 1e-3, 1, (; time_reference=1))
    @test RSH._raw_loglikelihood!(zeros(32), RSH._phase_unshear!(copy(ck.smc.positions), s9, PR11), FG, cfg, data, IMRPhenomXHM(), nothing) ≈
          dumps[1].ll rtol = 1e-8
    e = mktempdir(); serialize(joinpath(e, "smc_checkpoint.jls"), ck)
    r = run(e, 9.0; resume=true)
    @test isfinite(r.logZ) && all(isfinite, r.logp)
    @test deserialize(joinpath(e, "smc_checkpoint.jls")).smc.schedule[1:2] == [0.0, dumps[1].beta]
    # from the last stage, beta = 1: no tempering is left, only the recorded phase with a proposal rebuilt from the stage's draws
    # (kept in the dumps of runs with an online proposal)
    h = mktempdir(); run(h, 0.0; online_kde=true, online_pool_max=100)
    nst = length(readdir(joinpath(h, "stages")))
    all_dumps = [deserialize(joinpath(h, "stages", "stage_$j.jls")) for j in 1:nst]
    @test all_dumps[end].beta == 1.0
    ck1 = RSH.checkpoint_from_stages(all_dumps, sampler(0.0), sampler(9.0), PR11; step=0.5, logZ=-7.0)
    g = mktempdir(); serialize(joinpath(g, "smc_checkpoint.jls"), ck1)
    r1 = run(g, 9.0; resume=true, online_kde=true, online_pool_max=100)
    summ = readlines(joinpath(g, "smc_summary.txt"))
    val(k) = parse(Float64, split(only(filter(startswith(k * " = "), summ)), " = ")[2])
    @test val("nstages") == nst                                                               # no stage was added
    @test r1.logZ == -7.0 && size(r1.chain, 3) == 2 && all(isfinite, r1.logp)
    @test isfinite(val("independence_accept"))                                                 # the rebuilt proposal was used
    @test any(l -> occursin("mixing of $nst tempering stage(s) is not known", l), summ)         # (the verdict says what it cannot judge)
    @test_throws ArgumentError RSH.checkpoint_from_stages(dumps, sampler(0.0), merge(sampler(9.0), Dict{String,Any}("smc_chi_eff_reparam" => true)), PR11; step=0.5)
end

# Mass-ratio term (`sampler.smc_phase_shear_lnq = b`): phase' = phase - pi f t - k (mc - mc0) - b ln q.
@testset "mass-ratio term (smc_phase_shear_lnq)" begin
    specq(pr; f=140.0, k=14.0, b=16.0) = RSH._phase_shear_spec(Dict("smc_phase_shear" => f, "smc_phase_shear_mc" => k, "smc_phase_shear_lnq" => b), pr)
    @test specq(PR15; b=0.0) == _spec(PR15)                                       # b = 0: the old spec exactly
    @test RSH._shear_tuple(specq(PR15; b=0.0)) == (140.0, 14.0, 14.5)             # old checkpoints still match
    @test RSH._shear_tuple((140.0, 14.0, 14.5, 0.0)) == (140.0, 14.0, 14.5)
    s = specq(PR15); @test RSH._shear_tuple(s) == (140.0, 14.0, 14.5, 16.0) && RSH._shear_on(s) && RSH._shear_mass(s)
    sb = specq(PR15; f=0.0, k=0.0); @test RSH._shear_on(sb) && sb.mc0 == 0 && sb.b == 16
    @test s == RSH._phase_shear_spec((; phase_shear=140.0, phase_shear_mc=14.0, phase_shear_lnq=16.0), PR15)
    @test_throws ArgumentError specq(PR15; b=NaN)
    @test_throws ArgumentError specq(GWPrior{Float64}(; nrows=15, bounds=Dict("mc" => (10.0, 19.0), "q" => (0.0, 1.0))))
    X = sample_prior(Xoshiro(21), PR15, 20000); lo, hi, _ = prior_bounds(PR15)
    for sp in (s, sb)
        Y = RSH._phase_shear!(copy(X), sp, PR15)
        @test all(lo[7] .<= Y[7, :] .<= hi[7]) && Y[[1:6; 8:15], :] == X[[1:6; 8:15], :]
        want = X[7, :] .- pi * sp.f .* X[6, :] .- (sp.k == 0 ? 0.0 : sp.k) .* (X[1, :] .- sp.mc0) .- sp.b .* log.(X[2, :])
        @test maximum(wrapdiff(Y[7, :], want)) < 1e-10
        @test maximum(wrapdiff(RSH._phase_unshear!(copy(Y), sp, PR15)[7, :], X[7, :])) < 1e-10
        x = Y[:, 1]; x[7] = 3.0; J = zeros(15, 15); h = 1e-6
        for c in 1:15
            a = copy(x); a[c] += h; b = copy(x); b[c] -= h
            A = RSH._phase_unshear!(reshape(a, :, 1), sp, PR15); B = RSH._phase_unshear!(reshape(b, :, 1), sp, PR15)
            J[:, c] = [r == 7 ? rem2pi(A[r] - B[r], RoundNearest) : A[r] - B[r] for r in 1:15] ./ 2h
        end
        @test abs(det(J)) ≈ 1 atol = 1e-6
    end
    # likelihood + gradient through the shear (XHM, CPU): rows 1, 2, 6, 7 by finite differences
    data = _data((H1, L1)); W = 12
    cfg = RSH._pe_config(Float64, FG, W, 1e-3, 1, (; time_reference=1))
    ll! = (l, X) -> RSH._raw_loglikelihood!(l, X, FG, cfg, data, IMRPhenomXHM(), nothing)
    BN = GravitationalWaveBayes.BatchedNUTS
    lpg! = BN.xhm_binparallel_logp_and_grad(data, cfg, FG; backend=BN.KernelAbstractions.CPU(), nwalkers=W, setup=:device,
                                            box=X -> prior_support_vec(PR11, X))
    s11 = specq(PR11; k=9.0, b=5.0)
    X = sample_prior(Xoshiro(23), PR11, W); Y = RSH._phase_shear!(copy(X), s11, PR11)
    l2!, lpg2! = RSH._phase_shear(ll!, lpg!, s11, PR11)
    a = zeros(W); b = zeros(W); ll!(a, X); l2!(b, Y)
    @test maximum(abs, b .- a) < 1e-8 * maximum(abs, a)
    g = zeros(11, W); lp = zeros(W); lpg2!(g, lp, Y, trues(W))
    g0 = zeros(11, W); lp0 = zeros(W); lpg!(g0, lp0, X, trues(W))
    @test g[[3:5; 7:11], :] ≈ g0[[3:5; 7:11], :] rtol = 1e-7
    for (r, h) in ((1, 2e-6), (2, 1e-7), (6, 1e-8), (7, 1e-6))
        P = copy(Y); P[r, :] .+= h; M = copy(Y); M[r, :] .-= h
        lP = zeros(W); lM = zeros(W); gs = zeros(11, W)
        lpg2!(gs, lP, P, trues(W)); lpg2!(gs, lM, M, trues(W))
        fd = (lP .- lM) ./ 2h
        @test maximum(abs.(fd .- g[r, :]) ./ (1 .+ abs.(fd))) < 1e-3
    end
end

# Stage fit of the shear (`sampler.smc_phase_shear_fit`): `_shear_fit`, the coordinate maps, and `_run_smc` with SMCCore's `coord_hook`.
@testset "phase-shear stage fit (smc_phase_shear_fit)" begin
    o = RSH._shear_fit_opts((; phase_shear_fit=true))
    @test o.min_r == 0.15 && o.gain == 0.05 && RSH._shear_fit_opts((;)) === nothing
    # a wound ridge with a known answer, two inclination modes with different constants, sampled under a wrong shear
    n = 4096; rng = Xoshiro(31)
    X = sample_prior(rng, PR15, n)
    X[1, :] .= 14.5 .+ 0.05 .* randn(rng, n); X[2, :] .= clamp.(0.25 .+ 0.05 .* randn(rng, n), 0.11, 0.99); X[6, :] .= 1e-3 .* randn(rng, n)
    X[7, :] .= mod.(ifelse.(X[10, :] .>= 0, 1.0, 3.0) .+ pi * 300 .* X[6, :] .+ 80 .* (X[1, :] .- 14.5) .+ 10 .* log.(X[2, :]) .+ 0.3 .* randn(rng, n), 2pi)
    s0 = _spec(PR15; f=140.0, k=14.0)
    Y = RSH._phase_shear!(copy(X), s0, PR15)
    new, info = RSH._shear_fit(Y, s0, PR15, o; rng=Xoshiro(1))
    @test new !== nothing && info.reason == "adopted" && info.r0 < 0.2 && info.r > 0.8
    @test abs(new.f - 300) < 15 && abs(new.k - 80) < 5 && abs(new.b - 10) < 1.5 && new.mc0 == s0.mc0
    Y2 = RSH._reshear!(copy(Y), s0, new, PR15)
    @test maximum(wrapdiff(RSH._phase_unshear!(copy(Y2), new, PR15)[7, :], X[7, :])) < 1e-9        # same physical points
    @test Y2[[1:6; 8:15], :] == Y[[1:6; 8:15], :]
    # refitting at the fitted shear changes nothing
    @test RSH._shear_fit(Y2, new, PR15, o; rng=Xoshiro(2))[1] === nothing
    # no ridge: kept
    Xn = copy(X); Xn[7, :] .= 2pi .* rand(Xoshiro(3), n)
    @test RSH._shear_fit(RSH._phase_shear!(Xn, s0, PR15), s0, PR15, o; rng=Xoshiro(4))[1] === nothing
    # from no shear at all: mc0 set to the prior's middle
    sz = RSH._phase_shear_spec(Dict{String,Any}(), PR15); fz = RSH._shear_fit(copy(X), sz, PR15, o; rng=Xoshiro(5))[1]
    @test fz !== nothing && fz.mc0 == 14.5 && abs(fz.k - 80) < 5
    # a restart from a stage dump (checkpoint_from_stage) starts in the fitted shear, or the configured one without the fit
    dd = (; positions=Y, ll=zeros(n), beta=0.5, pool=nothing)
    cs = Dict{String,Any}("smc_phase_shear" => 140.0, "smc_phase_shear_mc" => 14.0)
    @test RSH._ckpt_start_shear(dd, s0, cs, PR15) == s0
    st = RSH._ckpt_start_shear(dd, s0, merge(cs, Dict{String,Any}("smc_phase_shear_fit" => true, "smc_phase_shear_fit_min_r" => 0.1)), PR15)
    @test abs(st.f - 300) < 15 && abs(st.k - 80) < 5 && abs(st.b - 10) < 1.5
    # mode-jump vectors: exact for the t and mc terms
    s1 = RSH.PhaseShear(140.0, 14.0, 14.5, 0.0); s2 = RSH.PhaseShear(300.0, 80.0, 14.5, 0.0)
    a = Y[:, 1]; b = Y[:, 2]
    A = RSH._reshear!(reshape(copy(a), :, 1), s1, s2, PR15); B = RSH._reshear!(reshape(copy(b), :, 1), s1, s2, PR15)
    d = RSH._reshear_delta!(b .- a, s1, s2, 0.25)
    @test abs(rem2pi(B[7] - A[7] - d[7], RoundNearest)) < 1e-9 && d[[1:6; 8:15]] == (b .- a)[[1:6; 8:15]]
    # end to end: fit every stage (thresholds off, so it always adopts), outputs physical, dumps consistent, exact resume
    data = _data((H1, L1))
    run(dir; kw...) = RSH._run_smc(data, IMRPhenomXHM(); nwalkers=16, step_size=1e-3, max_treedepth=4, rng=Xoshiro(21), enforce_bounds=true,
        outdir=dir, lik_opts=(; time_reference=1), prior=PR11, device="cpu",
        smc_opts=(; moves="rw", max_mutate=4, min_mutate=2, nfinal=2, rw_thin=1, target_cess=0.5, dense=false, sky_ring=true, sky_phase=-1,
                  dump_stages=true, mode_jumps=true, mode_jump_learn="tails", mode_jump_tails=["mc"], mode_jump_learn_beta=0.0, mode_jump_tail_min=1,
                  online_kde=true, phase_shear=100.0, phase_shear_fit=true, phase_shear_fit_min_r=0.0, phase_shear_fit_gain=-1.0, kw...))[1]
    d = mktempdir()
    r = run(d; checkpoint=true)
    cfg = RSH._pe_config(Float64, FG, 16, 1e-3, 1, (; time_reference=1))
    phys(X) = RSH._raw_loglikelihood!(zeros(16), X, FG, cfg, data, IMRPhenomXHM(), nothing)
    @test maximum(abs, r.logp .- prior_logpdf!(zeros(16), PR11, r.positions) .- phys(r.positions)) < 1e-6 * maximum(abs, r.logp)
    ks = sort(filter(startswith("stage_"), readdir(joinpath(d, "stages"))); by=f -> parse(Int, match(r"\d+", f).match))
    shears = [deserialize(joinpath(d, "stages", k)).shear for k in ks]
    @test length(unique(shears)) == length(ks) >= 2                                          # a new shear every stage
    for k in ks
        st = deserialize(joinpath(d, "stages", k))
        @test phys(RSH._phase_unshear!(copy(st.positions), RSH._shear_from_tuple(st.shear), PR11)) ≈ st.ll rtol = 1e-8
    end
    # stop after stage 2, resume: the same run
    d2 = mktempdir()
    try run(d2; checkpoint=true, _stop_after=2) catch end
    @test isfile(joinpath(d2, "smc_checkpoint.jls"))
    r2 = run(d2; checkpoint=true, resume=true)
    @test r2.positions == r.positions && r2.logZ == r.logZ
    @test_throws ArgumentError run(mktempdir(); extrinsic_sweeps=1)
end
