# Experienced-Practitioner Competitor Fairness Protocol

This document codifies the mandatory fairness, execution, and reporting rules for every sampler and inference peer benchmarked in `Numenomics/apin` (`v0.8+`).

## 1. Core Principle: Experienced-Practitioner Equivalence

Every competitor must run the way an experienced practitioner of that framework would run it on the same model, data, and hardware profile — never handicapped by avoidable misconfigurations, and never given secret single-peer reparameterizations or upstream bug patches.

### 1.1 Native Framework Idioms

| Framework / Peer | Required Practitioner Idiom |
|---|---|
| **CmdStan (`cmdstan_diag_e`, `cmdstan_dense_e`)** | Native Stan idioms (`normal_id_glm`, `bernoulli_logit_glm`, vectorized likelihoods). Compiled via `stan_toolchain.tuned_tree` with `-march=native` and `stanc --O1`. Single-core (`cpu-1`) compiles *without* `STAN_THREADS=true` (zero TBB overhead); multi-core (`cpu-N`) compiles with `STAN_THREADS=true` and `num_threads=N` (total shared TBB pool, never `N × chains`). |
| **BridgeStan peers (`nutpie`, `walnutpie`)** | Shared host-tuned BridgeStan `.so` (`-march=native`, `stanc --O1`, `STAN_THREADS=true`) behind the passive C-ABI `libapin_meter.so` proxy (zero GIL callbacks on the hot path). Per-chain BLAS/OpenMP threads pinned to `1` (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), `RAYON_NUM_THREADS=N`. |
| **Stanli (`stanli`)** | Native `.stan` program with `parallel_chains=min(chains, cores)`, `threads_per_chain=1`, `parallel_blas=False`, and per-chain BLAS/OpenMP threads pinned to `1` to prevent `N × N` oversubscription. |
| **JAX peers (`numpyro`, `blackjax_smc`)** | `JAX_ENABLE_X64=1` enforced before `import jax` and verified against BridgeStan FP64 on 32 deterministic points (`<= 1e-9` rel `logp`, `<= 1e-7` rel `grad`) before any sampling starts. On `cpu-N`, `--xla_force_host_platform_device_count=N` + `--xla_cpu_multi_thread_eigen=false` with `jax.pmap` (`parallel`) across host CPU devices (NumPyro) or multi-threaded AOT-compiled cloud execution (BlackJAX SMC). On `cpu-1`, `jax.lax.map` (avoids lockstep `vmap` tree-depth padding across chains). Per-chain BLAS/OpenMP pinned to `1`. |
| **Julia / Turing.jl (when added)** | Reverse-mode AD (`Mooncake` / `ReverseDiff` / `Enzyme`) whenever unconstrained dimension $D > 20$; forward-mode (`ForwardDiff`) only on low-dimensional targets ($D \le 20$). Explicit separate precompilation / JIT timing (`compile_s`). |
| **Cascade (`numenomics`)** | Evaluated under explicit 3-regime provenance (Section 4) with identical core pinning, `RAYON_NUM_THREADS=N`, and ground-truth evaluation accounting (`apin_meter` or native engine counter). |

### 1.2 Standard Practitioner Hyperparameters & Matched Iteration Budgets

- **MCMC peers (`cmdstan_diag_e`, `cmdstan_dense_e`, `stanli`, `nutpie`, `walnutpie`, `numpyro`, `cascade`)**:
  - Standard practitioner NUTS defaults: `adapt_delta` / `target_accept_prob = 0.8`, `max_treedepth` / `max_tree_depth = 10` (unless an entire study explicitly specifies a shared higher `adapt_delta` across *all* peers).
  - Comparable iteration schedule across all MCMC peers: **`4 chains × (1,000 warmup + 1,000 post-warmup) = 4,000 draws`** on standard bake-offs.
  - WALNUTS (`walnutpie`) must fix `min_sampling_iter = max_sampling_iter = draws` (1,000 per chain) so adaptive stopping does not prematurely truncate sampling at 50 draws, while preserving WALNUTS's native adaptive warmup (`min_warmup_iter <= max_warmup_iter`).
- **SMC peers (`blackjax_smc`)**:
  - **`4 independent clouds × 1,000 particles = 4,000 draws`** with one final unbiased systematic resample when incremental weights are non-uniform, enabling valid between-cloud split-$\hat{R}$ convergence diagnostics (`log_weights=None`).
- **Hardware pinning**:
  - Every peer in a `(case_id, seed)` block runs on the same pinned CPU affinity (`cpu-1`: 1 core; `cpu-N`: $N$ physical cores, no SMT overlap across concurrent shards) in Latin-square rotated order.

## 2. Prohibited Practices & Transparent Failure Reporting

1. **Never patch upstream competitor bugs** locally or monkey-patch a peer's sampler internals to work around failures or boost speed.
2. **Never hand-craft bespoke mass matrices, per-model step sizes, or single-peer reparameterizations** for one competitor. When a model is benchmarked in its natural (e.g., centered) parameterization, *every* peer sees that exact mathematical target; structural reparameterization is only allowed if performed automatically by the engine itself (and tagged as `whitebox` / `whitebox_ported` / `whitebox_native`).
3. **Never hide or drop failing runs**:
   - Divergences (`divergences`), max-treedepth hits, crashes (`status="crash"`), timeouts (`status="timeout"`), abstentions (`status="abstain"`), and clean structural refusals (`status="unsupported"`) are recorded per seed and reported transparently.
   - Missing or unmeasured diagnostics are recorded as `null` / `—`, never fabricated as `0` or `true`.
   - Incomplete seeds cannot be dropped to let surviving seeds stand in for a failed replicate.

## 3. Mandatory Split Walltime Accounting

Every runner and orchestrator row must separate wall-clock phases without double-counting:

- `compile_s`: model lowering / C++ compilation (`stanc3` + `g++`) / XLA AOT `lower().compile()` (`jit_s`) / `.num` IR compilation. Never blended into sampling wall time on warm lanes; always reported alongside `total_s`.
- `warmup_s`: adaptation / tuning phase duration (`sum` across chains on `cpu-1`, `max` across concurrent chains on `cpu-N`). Omitted (`null`) for non-MCMC methods without a warmup phase (e.g., SMC, Pathfinder) or peers that do not expose phase timings.
- `sample_s` (`sampling_s`): post-warmup sampling phase duration (`sum` on `cpu-1`, `max` on `cpu-N`).
- `total_s`: end-to-end wall time (`compile_s + wall_seconds`, avoiding double-counting any setup compile already inside `wall_seconds`).

## 4. Explicit 3-Regime Provenance

Cascade evaluations always preserve explicit regime and access-contract tags so structural compiler gains are never conflated with black-box sampling performance:

| Regime | `access_contract` | What the engine sees |
|---|---|---|
| **Regime 1: Pure Black-Box** | `blackbox` / `blackbox_native` | Unconstrained `logp` + `grad` (and HVP/Hessian where metered) only; structural Passes 2–5 disabled. |
| **Regime 2: Ported `.stan` (White-Box)** | `whitebox_ported` | Unmodified `.stan` source imported via zero-`stanc` `--stan-import` with certified optimization passes enabled. Clean parser/importer refusals report `status="unsupported"`. |
| **Regime 3: Native `.num` (White-Box)** | `whitebox_native` | Native `.num` model authored directly in Numenomics syntax, backed by a `< 1e-10` FP64 BridgeStan differential parity receipt in `models/num/parity_receipts.json`. |

*Execution-path scope:* Explicit 3-regime provenance (`blackbox_native`, `whitebox_ported`, `whitebox_native`) is dispatched through `apin_eval/baselines/numenomics_adapter.py::run_numenomics_native` (and `scripts/run_native_3regime_eval.py`). The BridgeStan-metered Stan orchestrator path (`apin_eval/eval_orchestrator.py` → `run_numenomics_metered_stan`) dispatches the metered Stan `blackbox` / `whitebox` cells only.

## 5. v0.8 Adapter Audit Findings & Fixes

All six active peer adapters and the orchestrator were audited against this protocol during the v0.8 refresh:

| Adapter / Module | Audit Finding | Resolution |
|---|---|---|
| `apin_eval/baselines/walnutpie_adapter.py` | (1) `run_walnutpie_baseline` passed `min_sampling_iter=min(50, samples)`, allowing WALNUTS adaptive stopping to terminate sampling early at 50 draws instead of delivering `samples`. (2) Missing divergence counts were coerced to `0` instead of `None`. | Fixed `min_sampling_iter=int(samples)` in both whitebox and blackbox paths (matching `_meter.py::_run_walnuts_metered`), and changed `WalnutpieRunMetrics.divergences` to `int \| None` returning `None` whenever unmeasured. |
| `apin_eval/baselines/_meter.py` | `_run_walnuts_metered` left `min_sampling_iter` unset when `draws=None` (`package_defaults=True`), defaulting upstream to `50`. | Set `min_sampling_iter=1000, max_sampling_iter=1000` when `draws is None` so WALNUTS delivers a full 1,000 post-warmup draws per chain while keeping its native adaptive warmup (`50..1000`). |
| `apin_eval/baselines/stanli.py` | `_run_stanli_cold_subprocess` used `cpu_pin_env(cpu_cores_pinned)` which set `OMP/OPENBLAS/MKL_NUM_THREADS=N` even while running `parallel_chains=N`, contradicting `parallel_blas=False` and risking `N × N` BLAS oversubscription on `cpu-N`. | Pinned `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` to `"1"` whenever `parallel_chains > 1` (preserving `STAN_NUM_THREADS=N`). |
| `apin_eval/eval_orchestrator.py` | (1) `_run_isolated_inproc_peer` only pinned BLAS/OpenMP threads to `"1"` when `threads <= 1`, leaving `cpu-N` multi-chain runs (`stanli`, `nutpie`, `walnutpie`) open to `N × nproc` BLAS oversubscription. (2) `_configure_jax_threads` did not set `JAX_ENABLE_X64=1` in `os.environ` prior to `import jax`. | (1) Always pin `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS="1"` in `_run_isolated_inproc_peer` while keeping `RAYON_NUM_THREADS=N` and `STAN_NUM_THREADS=N`. (2) Set `os.environ.setdefault("JAX_ENABLE_X64", "1")` in `_configure_jax_threads`. |
| `apin_eval/baselines/numpyro_adapter.py` | Did not expose standard practitioner NUTS controls (`target_accept_prob`, `max_tree_depth`) or set `JAX_ENABLE_X64=1` in env before import. | Added `target_accept_prob: float = 0.8` and `max_tree_depth: int = 10` (standard practitioner defaults) passed to `infer.NUTS` and recorded in `protocol.extra`, plus `os.environ.setdefault("JAX_ENABLE_X64", "1")`. Confirmed `pmap` on `cpu-N` and `lax.map` on `cpu-1` with AOT compile timing split. |
| `apin_eval/baselines/cmdstan.py` | Exposed `metric` (`diag_e`/`dense_e`) but lacked explicit optional `adapt_delta` / `max_treedepth` practitioner knobs; verified `tuned_tree` (`-march=native`, `--O1`), `STAN_THREADS=true` only for `cpu-N`, and clean warm/cold split timing. | Added optional `adapt_delta` and `max_treedepth` kwargs (defaulting to CmdStan's native `0.8` / `10` when `None`) and recorded both in `protocol.extra`. |
| `apin_eval/baselines/nutpie_adapter.py` | Verified host-tuned BridgeStan (`-march=native`, `--O1`, `STAN_THREADS=true`), C-ABI passive metering (`libapin_meter.so`), `cores=cpu_cores_pinned`, no setup-compile double counting, and honest phase-cost reporting. | Clean (paired with orchestrator BLAS/OMP pinning fix above). |
| `apin_eval/baselines/blackjax_smc_adapter.py` & `blackjax_nuts_adapter.py` | Verified FP64 parity gate, AOT compile split (`jit_s` vs `sampling_s`), multi-cloud `4 × 1000` with final systematic resampling for valid between-cloud $\hat{R}$, and concurrent GIL-free cloud execution on `cpu-N`. | Hardened both adapters with `os.environ.setdefault("JAX_ENABLE_X64", "1")` prior to `import jax`. |

### Native `.num` Corpus Notes (`v0.8`)
- `friends_v06`: 6 of 7 models ship verified native `.num` twins (`< 1e-10` FP64 BridgeStan parity in `models/num/parity_receipts.json`, including non-identity salted `(A, b)` bundles). The 7th model (`friends_pk_ode_hier`) requires general user-defined ODE / implicit TR-BDF2 lowering tracked upstream (`numenomics#202`) and is honestly left on black-box/Stan until supported rather than faking parity.
- Radon models: `models/num/radon_variable_intercept_slope_noncentered.num` (`D=175`, independent slopes) is the exact native twin of the promoted `pdb_radon_variable_intercept_slope_noncentered` target, while `models/num/radon_varying_slopes.num` (`D=176 -> 6`, correlated LKJ(2)) is a distinct correlated-slopes showcase verified in both black-box (176D) and Pass-4 marginalized native (6D) regimes.
