# Changelog

## 0.2.0

### Changed (breaking)

- **Time and phase convention.** For IMRPhenomD, IMRPhenomXAS and IMRPhenomXP the sampled `t_c` and `phase` are now
  LALSuite's, the values bilby and LALInference report. Masses, spins and evidences do not depend on the convention,
  but `t_c` and `phase` from 0.1.0 runs of these models are not comparable with new ones.
- IMRPhenomXP uses the precessing final spin in the co-precessing (2,2) mode, as LALSuite does. Its log-likelihoods
  change by up to about 2 at SNR 30-70.

### Fixed

- SEOBNRv5PHM with calibration marginalization: after a device failure in the reconstruction of the distance and the
  calibration curve, the fallback could go on with the previous batch's values and write wrong distances and curves
  without an error. The failure is now reported. Masses, spins and evidences were not affected.
- SEOBNRv5PHM: a proposal whose precession equations diverge is rejected instead of ending the run.

### Added

- Phase coordinates for random-walk SMC, which remove the correlation of the sampled phase with time, masses and sky
  position: `smc_phase_shear`, `smc_phase_shear_mc`, `smc_phase_shear_lnq`, `smc_phase_shear_fit`, `smc_phase_sky`.
- Delayed acceptance with a cheap surrogate likelihood (`smc_da` and related keys).
- Reduced-precision value path for calibration marginalization, IMRPhenomXPHM and SEOBNRv5PHM
  (`likelihood.likelihood_precision`).
- `likelihood.waveform_start_frequency` for SEOBNRv5PHM, and `likelihood.device_chunk` for segments whose whole batch
  does not fit in GPU memory.
- A stop of the recorded phase at a target effective sample size (`smc_final_ess_target`), and a convergence verdict in
  `smc_summary.txt`.
- Evidence from the final population by bridge and importance sampling (`posthoc_logz`, `smc_posthoc_logz`).
- Checkpoints and resuming for SMC (`smc_checkpoint`, `smc_resume`), requests to a running job
  (`scripts/smc_request.sh`), and recovery of a run that stopped before writing its outputs (`scripts/recover_smc.jl`).
- An optional effective-spin sampling coordinate (`smc_chi_eff_reparam`), adaptive numbers of global proposals, and
  spherical walls or latent coordinates for spins in NUTS.

## 0.1.0

First release.
