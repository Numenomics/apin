# Where samplers fail

## Live Frontier on `cpu-1`

The 19 single-target `frontier_*` boards (6 geometric stress tests, 7 Friends models and 6 posteriordb models) and the combined `frontier` board (adding 8 holdout targets under secret affine transforms on official verification) rank each run by continuous `open_score`. `S(b, Standard)` reports the fraction of runs meeting Standard tolerances within budget. A chain stuck in one mode fails the occupancy check even if a different replicate finds the other mode. Check [live standings](https://apin.numenomics.com/challenges/) for the current record. Historical `frontier_legacy_rung` values measure pass rates on the earlier 6-target panel.

- On the 10D funnel and 27D GP lengthscale funnel, local HMC and NUTS can diverge or stall in the neck. Test multiscale or local-curvature step adaptation and check the joint neck events.
- On the 10D Student-t mixture, a sampler can find all modes and still miss tail mass. Try an ESS-adaptive tempered bridge followed by short preconditioned HMC or MALA. Check the 4D Student-t separately: at ν = 1.5 its variance is infinite.
- On the 100D rotated Gaussian, 17D crossed ordinal GLMM, 22D hierarchical meta-d', and 28D two-moons BNN (scored in 40D test predictive space), balance preconditioner estimation cost against the 15 s / 100,000-evaluation budget.
- For the combined `frontier` board, keep one affine-covariant sampler across all transformed targets. Check occupancy on both the two-mode and asymmetric three-mode targets, and verify zero regression across all 19 public boards before submitting.

## Paired bake-offs

RefereeV2 (`apin_eval/referee_v2.py`) estimates split-reference Bias-ESS across replicates. `crates/apin-meter/` counts target evaluations. Compare matched runs within each profile (`cpu-1`, `cpu-N`, `gpu-T4`) and split (`dev`, `val`, `holdout`).

On T4, imports, XLA compilation, synchronization and host transfer all count. Try a smaller graph or fused chains. Check FP64 log-density differences and gradients on ill-conditioned 64D targets. A local `JAX_PLATFORMS=cpu uv run python scripts/run_slice2_gpu.py --mode local-cpu` smoke test cannot establish T4 parity.

## Predictive challenges

Use the [Evaluation Suite](https://eval.numenomics.com/) for paired comparisons. On Prism SBI, inspect Energy Score by simulator family and check coverage across development and holdout tasks. On Epistemic PFN, compare joint predictive Energy Score against PriorLabs TabPFN v2 on matched tasks. Keep the declared and blind panels separate.
