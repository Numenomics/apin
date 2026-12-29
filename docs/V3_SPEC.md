# APIN v3 specification (v1.0)

## 1. Evaluation protocols

**Live Frontier.** Active multicore research targets `posterior / cpu-N / frontier_v08` (32-target v0.8.0 snapshot: 30 public including `v08_orthogonal` + 2 `v08_posteriordb_holdout`; 38 total with 8 sealed holdouts during official verification, with `pdb_radon_variable_intercept_slope_noncentered` replacing retired `pdb_arma11`), with `frontier_v08_fast` (27 tractable public targets) for 1-core `15s / 100k` evaluation. Legacy `posterior / cpu-1 / frontier` stays on `v0.7.2` (19 single-target public boards + 8 sealed holdouts = 27 targets), while `posterior / cpu-N / frontier` is archived read-only for Paper 18/23 provenance. Generalist boards require one unchanged source hash across all targets; the isolated verifier applies secret rotations, shifts, and scales. [Frontier evaluation](../apin_eval/frontier_eval.py) scores each independent run under a fixed budget with unified `OpenEndedConfig.reference_budget_s = 5.0`. The continuous ranking metric is `open_score = accuracy_bits + 0.5 * speed_bits` (higher is better; only errors at or below 1 earn speed credit). [The scorer](../apin_eval/open_ended.py) applies measurement floors and has no ceiling at 1. `frontier_eval.py` emits full `RefereeV2` diagnostics (`debiased_bias_ess`, `Bias-ESS/s`, `min_ess_bulk`, `min_ess_tail`, `max_rhat`, `divergences`, `diag_clean`, `reliability`, split walltime, `[MCSE-FLOOR]`, and informational `E-BFMI < 0.3`), and enforces the official record gate (`silent_fail` and `flagged` runs cannot claim official frontier or niche records).

**Paired bake-offs.** [RefereeV2](../apin_eval/referee_v2.py) reports an empirical-null `iid@n` rung per run and split-reference Bias-ESS across replicates. For each of 64 secret bounded functions, estimate mean squared error by averaging `(f_run - f_A) * (f_run - f_B)` over runs, using independent reference halves A and B. Divide the variance across individual reference draws by that estimate floored at variance divided by the draw count N. This caps each estimate at N. [apin-meter](../crates/apin-meter/) counts target evaluations through a C ABI. Pair methods within a hardware profile (`cpu-1`, `cpu-N`, `gpu-T4`) and a single [split](../apin_eval/split_registry.json) (`dev`, `val`, `holdout`). Report each combination separately.

**Preview and historical suites.** `stan_core`, `evidence`, `amortized`, `sbi`, `audit`, `optimum` and `pde` retain their own metrics. The historical `frontier_legacy_rung` series uses reliability. Exclude these results from live Frontier rankings.

### Repositories

- `Numenomics/apin` owns the referee, oracles, worker execution, benchmark panels, Flywheel and Harbor.
- [Harlequin’s ontology](https://github.com/Numenomics/harlequin/blob/main/ONTOLOGY.md) classifies 161 prototypes and links the catalog to APIN research.
- `Numenomics/bayesgrove` uses inference engines in a modeling workflow that records search over `(P, A, D)`, policy rules and human review.

## 2. Task model

Each case specifies an output, an access contract and a workload.

1. **Output Contract (what to estimate):**
   - `distribution`: reusable posterior `(draws, log_weights)` — answers arbitrary downstream queries and earns joint-distribution scores.
   - `queries`: direct expectations `{query_id: estimate}` (e.g., INLA, quadrature) — competes on declared queries only, never earns a joint-distribution score.
   - `evidence`: marginal likelihood `log_Z_hat` on a fully normalized target (`propto=False, jacobian=True` on unconstrained coordinates).
   - `audit`: failure detection `(flag, severity_score)` on candidate posterior draws.
   - `optimum` (`Output.OPTIMUM`): hard non-convex, multimodal, deceptive-basin, and certified-global optimization `(theta_hat, optional f_lb)`. Referee always re-evaluates `f(theta_hat)` itself, enforces exact box bounds, and fails any unsound lower-bound certificate (`f_lb > cert_upper_limit`, zero slack).
   - `pde_solution` (`Output.PDE_SOLUTION`): high-dimensional forward PDE solver callable `u_hat(X_eval, t_eval)` evaluated by the referee on fresh verifier-owned held-out interior and boundary/terminal points against exact closed-form solutions.
2. **Access Contract (what the method sees):**
   - `blackbox`: parent-owned metered oracle (`log_density`, optional `grad`, optional `hvp`, and batched `*_batch`).
   - `whitebox`: pure target code/closure + observed data inside an isolated worker (native for GPU-fused JAX/PyTorch and compiler/structural methods); model identity and data are explicitly visible, while references, latent truths, verifier seeds, and scores stay strictly outside.
   - `simulator`: prior sampler + forward simulator `simulate(theta)` without `log_density` (likelihood-free SBI).
   - `multifidelity` (`Access.MULTIFIDELITY`): parent-owned metered hierarchy of fidelity levels `log_density(theta, level)` / `log_density_gradient(theta, level)` tracking per-level call counts and end-to-end wall time (never hardcoded cost multipliers for primary scoring).
3. **Workload Size (how costs amortize):**
   - `single`: 1 dataset (zero amortization).
   - `repeated(K)`: stream of $K$ fresh datasets from a generative family ($K \in \{1, 10, 100, 1000\}$). Per-dataset solvers (zero train cost) compete directly against amortized solvers ($T_{\text{train}} + K \cdot T_{\text{infer}}$) on the same board.

The seven arena names are `posterior` (distribution or queries), `evidence`, `amortized`, `sbi`, `audit`, `optimum` and `pde`. Both amortized inference and SBI use `repeated(K)`. Component ablations and upstream C++ compiler patches are diagnostic tools.

## 3. Scoring and accuracy

### 3.1 Reliability $S(b, r)$

A sampler that returns a different single mode on each run can look accurate after pooling. Score each run separately at fixed budgets $b \in \{b_{\text{fast}}, b_{\text{std}}, b_{\text{high}}\}$ and rungs $r \in \{\text{Exploratory}, \text{Standard}, \text{Precision}\}$. The following probability defines the Frontier badge and the primary score for rung-based suites.

$$S(b, r) = \sum_{m} w_m \, \Pr\{\text{one independent run on case } m \text{ completes within budget } b \text{ and meets rung } r\}$$

Freeze eligible cases and family weights $w_m$ before submission. A timeout, crash or out-of-memory failure contributes zero to reliability. Report every budget and continuous per-run errors. For a single rank on a rung-based suite, use the published weighted average across budgets.

If a reference cannot resolve a rung, exclude that case and rung for every method and publish the exclusion. Propagate shared reference uncertainty jointly in paired comparisons. Never bootstrap individual MCMC draws as independent runs.

### 3.2 Reference panels

Core covers applied regression, hierarchical, GP, GARCH and mild mixture models. The broader Frontier research panels include multimodality, funnels, stiff ODEs and high-dimensional sparsity. Stan NUTS, BlackJAX, Pathfinder and SMC are peer baselines.

For applied posteriors, require high effective sample sizes and independent checks of the reference quantities. Two chains can agree within Monte Carlo error while missing the same mode. Analytic mixtures and funnels supply known truth. Use fresh datasets and held-out models to test transfer.

### 3.3 Posterior error and joint discrepancy

For rung-based posterior evaluation, check functionals and joint discrepancy on each `(draws, log_weights)` output. Validate generative families separately.

1. **Properly Scaled Functionals (each in its own natural units):**
   - **Location:** standardized mean error $|\hat{\mu}_j - \mu_j^*| / \sigma_j^*$ (only on coordinates with finite variance; otherwise median quantile error).
   - **Spread:** relative or log-SD error $|\log(\hat{\sigma}_j / \sigma_j^*)|$ (never variance error divided by $\sigma$, which is dimensionally wrong; use IQR/quantile error when variance does not exist).
   - **Tails:** quantile probability error $|F_{\text{ref}}(\hat{q}_p) - p|$ at $p \in \{0.05, 0.95\}$ (directly interpretable even for heavy tails with $\nu \le 2$).
   - **Explicit Geometry & User Queries:** mode-occupancy mass on multimodal cases, funnel-neck joint event (both scale and local conditional spread), tail exceedances, `lp__`, and downstream posterior predictive quantities where meaningful.
2. **Bounded-Kernel Joint Discrepancy (`asinh`-MMD):**
   - Transform coordinates via the one-to-one robust map $z_j = \operatorname{asinh}\!\big((x_j - m_j) / s_j\big)$, with medians $m_j$, positive robust scales $s_j$, and Gaussian kernel bandwidths frozen from an independent reference split (constant coordinates handled explicitly).
   - Compute **Gaussian-kernel MMD** between the **submitted weighted empirical distribution** and the reference (well-defined even for Cauchy / $\nu \le 1$, invariant to duplicating particles and splitting weights).
   - For each case, predeclare a concrete material defect (e.g., shifting 10 percentage points of mass between modes, or 2× conditional neck spread error) and verify detection power at the actual evaluation budget. If MMD lacks power to separate that defect from clean runs on a case, report it as diagnostic there and rely on explicit geometry queries. (Apply coordinate-shuffle negative controls only on genuinely correlated targets.)
3. **Generative Validation (SBC):**
   - Fresh-data SBC (Modrak data-dependent `log_lik`, `log_joint`, plus parameter summaries) runs as **generative-family validation** on fresh draws from actual generative models—never bolted on as a single-dataset pass gate and never using invalid row-bootstraps on time-series or hierarchical models.

### 3.4 Metrics for Other Outputs

- **`evidence` (`log Z`):** Per-run $|\widehat{\log Z} - \log Z^*|$ against fixed accuracy rungs (e.g., `1.0`, `0.2`, `0.05` nats) and replicate RMSE vs. budget, **only** on normalized targets (`propto=False, jacobian=True`) with exact analytical `log Z` or independent cross-algorithm verification with published uncertainty.
- **`repeated(K)` (Amortized & SBI):** Strictly proper scoring rule (**Energy Score**, plus held-out $\log q(\theta^* \mid y_{\text{obs}})$ when normalized density is returned) paired on identical fresh $(\theta^*, y^*)$ draws, reporting total all-in time $T_{\text{train}} + K \cdot T_{\text{infer}}$ (compile included). Training-cost claims require verifier-controlled initial state and metered training; otherwise label as *"inference with supplied artifact"*. Mandatory prior-only negative control on demonstrably informative observations.
- **`audit` (Diagnostics):** Seeded fault generator `(fault_family × severity × target)` with **held-out fault families** and **multi-sampler clean nulls** (NUTS, SMC, exact draws, HMC). Threshold calibrated on separate data; score sensitivity (TPR by severity) at frozen threshold with an honest one-sided FPR upper confidence bound stating the clean-case mixture (noting 0/150 gives ~1.98% 95% UCB—one alarm exceeds 2%). Baseline: *"short NUTS rerun + two-sample test"*.

## 4. Hardware and execution

Measure elapsed time end to end, including method-side linear algebra. Report `n_density`, `n_grad`, `n_hvp` and `batch_calls` separately. Keep hardware profiles separate.

| Profile | Access | Execution | Timing |
|---|---|---|---|
| **`cpu-1`** | `blackbox` | Single-core BridgeStan + framed IPC, OS-confined (Landlock + seccomp / container) | single-core end-to-end wall time (oracle counts reported alongside) |
| **`cpu-N`** *(e.g. `cpu-8`)* | `blackbox` | Multi-core parallel batched BridgeStan (`STAN_THREADS=true` or `N`-process pool) + OS-confined multi-language worker | `N`-core end-to-end wall time (interleaved pairing with baseline) |
| **`gpu-T4`** *(16 GB default)* | `whitebox` | Ephemeral Colab `T4` (16 GB VRAM), pure JAX/PyTorch target closure on GPU-scale real posteriors, externally scored | cold all-in wall time (import + JIT + sync + host transfer) |

### 4.1 Worker isolation

The CPU parent owns the oracle. OS confinement protects the referee. The framed socket protocol supports native workers, including Python, Rust, C++ and Julia. Public Frontier submissions accept Python or single-file standard-library Rust (`rustc -O`). Keep reference data, scores and verifier secrets in the parent. Profile BridgeStan and IPC on real workloads before moving more Python orchestration into the Rust broker (`crates/apin-broker/`).

### 4.2 Measuring GPU runs

1. **Precision:** Allow FP32, mixed precision, and FP64 equally for candidate and baseline; record effective dtypes and accumulation precision. Validate every GPU target against an independent FP64 calculation of **log-density differences** and gradients at representative & stiff points (T4 has ~1:32 FP64:FP32 rate, which affects runtime).
2. **Cold timing:** Every measured invocation gets a **fresh process and private, initially empty JAX/XLA and driver caches**. Parent timer starts at process launch and stops when complete outputs sit in host memory (charging import, compile, execution, `block_until_ready()`, and host transfer). On `repeated(K)` workloads, cache reuse is allowed inside the same paid invocation.
3. **VM variance & 16 GB policy:** Balance candidate-first and baseline-first order on each VM, repeat pairs across independent Colab sessions, and log device identity, memory, clock/throttle telemetry, and software versions. Missing T4 = infrastructure miss; candidate OOM on an eligible T4 case = method failure (`0`). Only add a larger-VRAM GPU profile if a documented benchmark case genuinely exceeds 16 GB.
4. **Local checks.** Local CPU runs (`JAX_PLATFORMS=cpu`) are fast smoke/sanity checks during autoresearch that use no Colab credits. Never require beating CPU wall time before GPU verification, and never treat CPU results as establishing T4 numerical correctness. Official GPU scores always come from actual T4 outputs scored outside the worker on the trusted verifier host.

## 5. Additional evaluations

[The yardstick](../apin_eval/yardstick.py) measures agreement between development and official rankings with noise-filtered Kendall’s τ. [The stanli adapter](../apin_eval/baselines/stanli.py) supplies a NUTS peer.

The [SciML suite](../apin_eval/sciml_targets.py) checks NumPy/SciPy FP64 against JAX and Diffrax. Cases include `stiff_robertson`, `stiff_fhn_neuron`, `darcy_1d_nested` (32, 128 and 512 dimensions), `darcy_2d_mf` (8×8, 16×16 and 32×32) and the three-level `robertson_mf`. Compare `euclidean_hmc_fine`, `pcn_function_space` and `multifidelity_delayed_acceptance`. Count stiff ODE stragglers when assessing survivorship bias.

[Optimization](../apin_eval/optimum.py) covers `multimodal_rastrigin_10d`, `asymmetric_double_well_8d`, `stiff_rosenbrock_valley_10d` and `certified_poly_box_4d`. Compare `single_start_lbfgs`, `multistart_lbfgs`, `annealed_tunneling_opt` and `interval_bnb_certified`. The `invalid_cert_control` must fail.

[Forward PDEs](../apin_eval/pde_solution.py) include `hjb_lqg_12d`, `fokker_planck_ou_16d` and `black_scholes_basket_20d`. Compare `naive_mc_feynman_kac`, `controlled_sde_pde` and `low_rank_spectral_pde` against held-out solutions. Include `trivial_zero_pde` as a negative control.
