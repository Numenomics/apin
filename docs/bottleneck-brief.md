# Where samplers fail

## Live Frontier on `cpu-1`

The six geometry boards and `frontier` rank each run by continuous `open_score`. The `S(b, Standard)` badge reports how often runs pass within budget. A chain stuck in one mode fails the occupancy check even if a different replicate finds the other mode. Check [live standings](https://apin.numenomics.com/benchmarks/) for the current record. Historical `frontier_legacy_rung` values measure pass rates.

- On the 10D funnel, local HMC and NUTS can diverge in the neck. Test a non-centered warp and check the joint neck event.
- On the 10D Student-t mixture, a sampler can find both modes and still miss tail mass. Try a tempered bridge followed by short preconditioned HMC or MALA. Check the 4D Student-t separately. At ν = 1.5 its variance is infinite.
- On the 100D Gaussian, measure the cost of fitting the preconditioner against the time left to sample.
- For the Generalist Crown, keep one file across all six transformed cases. Check occupancy on both the two-mode and unequal three-mode targets. A faster implementation can still lose accuracy on non-Gaussian cases.

## Paired bake-offs

RefereeV2 (`apin_eval/referee_v2.py`) estimates split-reference Bias-ESS across replicates. `crates/apin-meter/` counts target evaluations. Compare matched runs within each profile (`cpu-1`, `cpu-N`, `gpu-T4`) and split (`dev`, `val`, `holdout`).

On T4, imports, XLA compilation, synchronization and host transfer all count. Try a smaller graph or fused chains. Check FP64 log-density differences and gradients on ill-conditioned 64D targets. A local `JAX_PLATFORMS=cpu uv run python scripts/run_slice2_gpu.py --mode local-cpu` smoke test cannot establish T4 parity.

## Preview and historical suites

The [baseline snapshot](../flywheel/public/data/v3_baseline.json) records separate results for `stan_core`, `evidence`, `amortized`, `sbi`, `audit`, `optimum` and `pde`. Read each result in its original units.

- In historical CPU Frontier trials, `jet_sheaf_atlas` spent 11.9 s building and using local charts (0.250). The Rust port `numenomics_jet_sheaf_rust` took 0.0098 s and scored 0.222. These are rung scores. The T4 baselines `blackjax_nuts_t4`, `jax_hmc_baseline_fp32`, `spatial_jit_km_hmc` and `speculative_parallel_hmc` all recorded zero Standard passes.
- On certified optimization, `multistart_lbfgs` scored 0.333, `annealed_tunneling_opt` 0.222 and `interval_bnb_certified` 0.111. An unsound lower bound scores zero. Try tighter interval or Taylor bounds, local polishing for upper bounds and curvature-based restarts.
- On held-out audit faults, `nuts_mmd_baseline` reached 0.625 TPR in 0.233 s, versus 0.500 for `bayes_afl_auditor` and 0.458 for `psis_hurwitz_auditor`. Combine marginal checks with multiscale projection tests and calibrate the 95% Clopper-Pearson false-positive upper bound on clean draws from several samplers.
- On T4 SBI, lower Energy Score wins. `sbi_npe_nsf` scored 0.728 and `bayesflow2_coupling_flow` 0.738. The prior alone (1.369) beat `aegis_amortized_exact` (1.628). Compare flow matching or consistency models at fixed `N_sim` on Two Moons, SLCP, Bernoulli GLM and Stochastic SIR. Check Modrak SBC and local strata.
