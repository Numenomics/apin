# Where samplers fail

## Live Frontier on `cpu-1`

The 12 single-target `frontier_*` boards (6 geometric stress tests and 6 applied Bayesian models) and the combined `frontier` board (adding 6 holdout targets under secret affine transforms on official verification) rank each run by continuous `open_score`. `S(b, Standard)` reports the fraction of runs meeting Standard tolerances within budget. A chain stuck in one mode fails the occupancy check even if a different replicate finds the other mode. Check [live standings](https://apin.numenomics.com/challenges/) for the current record. Historical `frontier_legacy_rung` values measure pass rates on the earlier 6-target panel.

- On the 10D funnel and 27D GP lengthscale funnel, local HMC and NUTS can diverge or stall in the neck. Test multiscale or local-curvature step adaptation and check the joint neck events.
- On the 10D Student-t mixture, a sampler can find all modes and still miss tail mass. Try an ESS-adaptive tempered bridge followed by short preconditioned HMC or MALA. Check the 4D Student-t separately: at ν = 1.5 its variance is infinite.
- On the 100D rotated Gaussian, 17D crossed ordinal GLMM, 22D hierarchical meta-d', and 28D two-moons BNN (scored in 40D test predictive space), balance preconditioner estimation cost against the 15 s / 100,000-evaluation budget.
- For the combined `frontier` board, keep one affine-covariant sampler across all transformed targets. Check occupancy on both the two-mode and asymmetric three-mode targets, and verify zero regression across all 12 public boards before submitting.

## Paired bake-offs

RefereeV2 (`apin_eval/referee_v2.py`) estimates split-reference Bias-ESS across replicates. `crates/apin-meter/` counts target evaluations. Compare matched runs within each profile (`cpu-1`, `cpu-N`, `gpu-T4`) and split (`dev`, `val`, `holdout`).

On T4, imports, XLA compilation, synchronization and host transfer all count. Try a smaller graph or fused chains. Check FP64 log-density differences and gradients on ill-conditioned 64D targets. A local `JAX_PLATFORMS=cpu uv run python scripts/run_slice2_gpu.py --mode local-cpu` smoke test cannot establish T4 parity.

## Preview and historical suites

The [baseline snapshot](../flywheel/public/data/v3_baseline.json) records separate results for `stan_core`, `evidence`, `amortized`, `sbi`, `audit`, `optimum` and `pde`. Read each result in its original units.

- In historical CPU Frontier trials, `jet_sheaf_atlas` spent 11.9 s building and using local charts (0.250). The Rust port `numenomics_jet_sheaf_rust` took 0.0098 s and scored 0.222. These are rung scores. The T4 baselines `blackjax_nuts_t4`, `jax_hmc_baseline_fp32`, `spatial_jit_km_hmc` and `speculative_parallel_hmc` all recorded zero Standard passes.
- On certified optimization, `multistart_lbfgs` scored 0.333, `annealed_tunneling_opt` 0.222 and `interval_bnb_certified` 0.111. An unsound lower bound scores zero. Try tighter interval or Taylor bounds, local polishing for upper bounds and curvature-based restarts.
- On held-out audit faults, `nuts_mmd_baseline` reached 0.625 TPR in 0.233 s, versus 0.500 for `bayes_afl_auditor` and 0.458 for `psis_hurwitz_auditor`. Combine marginal checks with multiscale projection tests and calibrate the 95% Clopper-Pearson false-positive upper bound on clean draws from several samplers.
- On T4 SBI, lower Energy Score wins. `sbi_npe_nsf` scored 0.728 and `bayesflow2_coupling_flow` 0.738. The prior alone (1.369) beat `aegis_amortized_exact` (1.628). Compare flow matching or consistency models at fixed `N_sim` on Two Moons, SLCP, Bernoulli GLM and Stochastic SIR. Check Modrak SBC and local strata.
