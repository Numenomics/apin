# Where samplers fail

## Active v0.8 Boards & Legacy `cpu-1` Frontier

The active v0.8 multicore flagship is `posterior / cpu-N / frontier_v08` (`cpu-4`: 32-target release snapshot = 30 public including `v08_orthogonal` + 2 `v08_posteriordb_holdout`; 38 total with 8 sealed holdouts on official verification), paired with the 1-core tractable fast suite `frontier_v08_fast` (27 public targets under 15 s / 100k evals, excluding `pdb_bym2_offset_only`, `friends_breast_cancer_bnn`, and `friends_pk_ode_hier`). The 19 single-target `frontier_*` boards and combined `cpu-1 / frontier` board stay on `v0.7.2` (19 public + 8 sealed = 27 targets), while legacy `cpu-N / frontier` is archived read-only. Every run is ranked by continuous `open_score` (`b_ref = 5.0`), emits full `RefereeV2` diagnostics (`debiased_bias_ess`, `Bias-ESS/s`, `min_ess_bulk`, `min_ess_tail`, `max_rhat`, `divergences`, `diag_clean`, `reliability`, split walltime, `[MCSE-FLOOR]`, and informational HMC-family `E-BFMI < 0.3`), and enforces the official record gate (`silent_fail` and `flagged` runs cannot claim official frontier or niche records). A chain stuck in one mode fails the occupancy check even if a different replicate finds the other mode. Check [live standings](https://apin.numenomics.com/challenges/) for the current record. Historical `frontier_legacy_rung` values measure pass rates on the earlier 6-target panel.

- On the 10D funnel and 27D GP lengthscale funnel, local HMC and NUTS can diverge or stall in the neck. Test multiscale or local-curvature step adaptation and check the joint neck events.
- On the 10D Student-t mixture, a sampler can find all modes and still miss tail mass. Try an ESS-adaptive tempered bridge followed by short preconditioned HMC or MALA. Check the 4D Student-t separately: at ν = 1.5 its variance is infinite.
- On the 100D rotated Gaussian, 17D crossed ordinal GLMM, 22D hierarchical meta-d', and 28D two-moons BNN (scored in 40D test predictive space), balance preconditioner estimation cost against the 15 s / 100,000-evaluation budget.
- For the combined `frontier` board, keep one affine-covariant sampler across all transformed targets. Check occupancy on both the two-mode and asymmetric three-mode targets, and verify zero regression across all 19 public boards before submitting.

## Paired bake-offs

RefereeV2 (`apin_eval/referee_v2.py`) estimates split-reference Bias-ESS across replicates. `crates/apin-meter/` counts target evaluations. Compare matched runs within each profile (`cpu-1`, `cpu-N`, `gpu-T4`) and split (`dev`, `val`, `holdout`).

On T4, imports, XLA compilation, synchronization and host transfer all count. Try a smaller graph or fused chains. Check FP64 log-density differences and gradients on ill-conditioned 64D targets. A local `JAX_PLATFORMS=cpu uv run python scripts/run_slice2_gpu.py --mode local-cpu` smoke test cannot establish T4 parity.

## Predictive challenges

Use the [Evaluation Suite](https://eval.numenomics.com/) for paired comparisons. On Prism SBI, inspect Energy Score by simulator family and check coverage across development and holdout tasks. On Epistemic PFN, compare joint predictive Energy Score against PriorLabs TabPFN v2 on matched tasks. Keep the declared and blind panels separate.
