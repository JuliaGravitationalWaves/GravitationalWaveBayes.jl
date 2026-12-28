using Test
using GravitationalWaveBayes
const KFsf = GravitationalWaveBayes.KernelFused

# Regression test of the SEOBNRv5PHM start-frequency policy (programme review, recommendation 1). The (2,2) mode starts at
# 0.9 f_low, or at a separation of 10.5 M if that is reached at a lower frequency, whatever the reference frequency of the phase
# and spins; a reference below the start moves the start down to it. Any change to this rule changes every SEOBNR posterior,
# so it must be a decision: change the number here with it.
const START_FRACTION = 0.9
const R_START_MAX = 10.5
const MM_MAX = 4        # the largest m of SEOBNRv5PHM's co-precessing modes

# Returned rows of `_phm_prep_vals`: 8 = omega_ref, 9 = omega_start (in units of 1/M, (2,2) frequency / 2).
_f22(om, M) = om / (pi * M * KFsf.GMsun_over_c3)
# The start goes through `phm_start_frequency` as in the likelihood stages (default config: 0.9 f_low).
_cfg(fstart = 0.0) = GravitationalWaveBayes.PEConfig{Float64}(16, 1, 0.1, 1; waveform_start_frequency = fstart)
_prep(m1, m2, flow, fphi; cfg = _cfg()) = KFsf._phm_prep_vals(m1, m2, 0.1, 0.1, 1.0, 0.3, 0.5, 0.1, 0.0, 0.0, 0.1, flow, 1 / 4096,
    fphi, KFsf.phm_start_frequency(cfg, flow))

@testset "SEOBNRv5PHM start frequency policy" begin
    for flow in (20.0, 23.0)
        v = _prep(30.0, 25.0, flow, 50.0)
        @test _f22(v[9], 55.0) ≈ START_FRACTION * flow rtol = 1.0e-12
        # independent of the phase / spin reference frequency (the reference only sets omega_ref)
        @test _prep(30.0, 25.0, flow, 0.0)[9] == v[9]
        @test _prep(30.0, 25.0, flow, 100.0)[9] == v[9]
        @test _f22(v[8], 55.0) ≈ 50.0 rtol = 1.0e-12
    end
    # heavy systems: 10.5 M is reached below 0.9 f_low (above about 105 Msun at f_low = 20 Hz)
    v = _prep(100.0, 60.0, 20.0, 50.0)
    @test v[9] ≈ 10.5^(-1.5) rtol = 1.0e-12
    @test _f22(v[9], 160.0) < START_FRACTION * 20.0
    # explicit `waveform_start_frequency` (LVK fmin-template 20 x 2/3) overrides 0.9 f_low
    v = _prep(30.0, 25.0, 20.0, 50.0; cfg = _cfg(40 / 3))
    @test _f22(v[9], 55.0) ≈ 40 / 3 rtol = 1.0e-12
    # mode turn-ons in band: m = 3, 4 start at m / 2 x the (2,2) start, what experiments/events/start_frequency.jl measures
    f22 = START_FRACTION * 20.0
    @test 3 / 2 * f22 ≈ 27.0
    @test 2.0 * f22 ≈ 36.0
    # The review's criterion (every mode in band from f_low: start <= f_low 2 / m_max): NOT met by the sampling rule, on purpose: the policy samples
    # at 18 Hz and reweights the final posterior to 12 Hz (Papers experiments/events/start_reweight.jl; GW250114: ESS fraction 0.914 on 10240 draws).
    @test_broken f22 <= 20.0 * 2 / MM_MAX
end
