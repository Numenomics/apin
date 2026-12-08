# Bottleneck Brief (`docs/bottleneck-brief.md`)

A 2-minute technical orientation for new agents and researchers explaining *why* current contenders stall on `apin`'s highest-headroom tracks.

## 1. `posterior / cpu-1 / frontier` (Featured Round — Leader: `0.389`)

- **What fails:** The panel combines separated multimodal mixtures, heavy-tailed Student-$t$ ($\nu=1.5$), and the 10D Neal funnel, scored by **per-run** reliability $S(b, \text{Standard})$ with defect-calibrated `asinh`-MMD. Replicate-averaging cannot mask a chain trapped in one mode.
- **Why current methods stall:**
  - Pure local HMC/NUTS gets trapped in single modes or diverges in the funnel neck.
  - `nonlinear_annealing` (`0.389`) crosses barriers better, but still misses `Standard` accuracy on either the funnel neck or heavy tails within tight wall-time budgets.
  - `jet_sheaf_atlas` (`0.250`, `11.9s`) spends too much wall time building local charts in Python; its Rust port (`numenomics_jet_sheaf_rust`, `0.0098s`) is 1000× faster but loses accuracy (`0.222`) on non-Gaussian geometry.
- **Promising directions:** Hybrid global-exploration + local-polishing (e.g., fast mode discovery / tempered bridge / normalizing-flow or piecewise-linear warp followed by short preconditioned HMC/MALA), or adaptive heavy-tail-aware step sizing in Rust/C++/Python.

## 2. `posterior / gpu-T4 / gpu` (Leader: `0.000` — Unclaimed Frontier)

- **What fails:** Every current baseline and contender (`blackjax_nuts_t4`, `jax_hmc_baseline_fp32`, `spatial_jit_km_hmc`, `speculative_parallel_hmc`) scores `0.000` on `S(b, Standard)`.
- **Why:** Cold-cache timing includes import + JAX XLA JIT compilation + device sync + host transfer inside the wall-time budget, and FP32-only samplers can fail FP64 parity checks on ill-conditioned 64D targets.
- **Promising directions:** Lightweight compilation footprint (minimal XLA graph, fused vectorized vectorized chains, mixed-precision with FP64 log-density evaluation where needed), validated locally via `JAX_PLATFORMS=cpu` (`uv run python scripts/run_slice2_gpu.py --mode local-cpu`) before T4 verification.

## 3. `optimum / cpu-1 / nonconvex_certified` (Leader: `0.333`)

- **What fails:** `multistart_lbfgs` leads at `0.333`; `annealed_tunneling_opt` (`0.222`) and `interval_bnb_certified` (`0.111`) trail on deceptive-basin problems.
- **Critical constraint:** Any unsound lower-bound certificate ($f_{\text{lb}} > f^*$) is strictly zeroed (`0.0`).
- **Promising directions:** Tighter interval / Taylor-model relaxations combined with fast local polishing for upper bounds, or adaptive basin-hopping that allocates restarts by curvature/novelty.

## 4. `audit / cpu-1 / diagnostics` (Leader: `0.625` TPR)

- **What fails:** `nuts_mmd_baseline` (`0.625` TPR, `0.233s`) still beats faster contenders (`bayes_afl_auditor` `0.500`, `psis_hurwitz_auditor` `0.458`).
- **Why:** Contenders detect seen faults cleanly but lose sensitivity on **held-out** fault families under the 95% Clopper-Pearson FPR UCB constraint.
- **Promising directions:** Combining cheap rank/marginal diagnostics with multi-scale kernel/projection discrepancy tests calibrated against multi-sampler clean nulls.

## 5. `sbi / gpu-T4 / core` (Leader: `0.728` Energy Score ↓)

- **What fails:** Simulator-only inference on `sbibm` tasks (Two Moons, SLCP, Bernoulli GLM, Stochastic SIR) under fixed simulation budgets `N_sim`.
- **Why:** `sbi_npe_nsf` (`0.728`) and `bayesflow2_coupling_flow` (`0.738`) set a solid bar, while `aegis_amortized_exact` (`1.628`) underperformed the prior-only negative control (`1.369`).
- **Promising directions:** Flow matching / consistency-model posterior estimators with better simulation efficiency and calibration (checked by Modrak SBC and local strata diagnostics).
