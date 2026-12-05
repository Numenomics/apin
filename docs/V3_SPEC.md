# apin v3 Specification — Clean-Slate Architecture (v1.0)

**Status:** v1.0 — reconciled from first principles after 2 rounds of Council review (**Gemini 4 Neon**, **GPT-6.2 Astra**, and Round 1 **Claude Fable 5.2**).
**Mandate:** Ground-up universal Bayesian inference benchmark and autoresearch arena. Zero legacy lane baggage, zero denominator handcuffs, zero defensive theater. Every mechanism earns its keep on a concrete statistical or systems requirement.

---

## 1. Org Split

| Repo | Role | Owns |
|---|---|---|
| `Numenomics/apin` | **Universal Inference Arena & Eval Core** | Single monorepo: reusable evaluation & oracle layers, multi-language worker execution, Core + Frontier + GPU + generative + audit panels, Flywheel, Harbor. |
| `Numenomics/harlequin` | **Showcase / Showroom** | Frozen 108-idea catalog & conceptual taxonomy ([ONTOLOGY.md](../../harlequin/ONTOLOGY.md)). Links to verified `apin` records as ideas graduate; `harlequin/shared/` retired. |
| `Numenomics/bayesgrove` | **Bayesian Modeling Workflow** | Recorded search over `(P, A, D)`, policy rules, human review. Consumer of inference engines. |

---

## 2. Clean-Slate Task Model: `(Output, Access, Workload)`

Instead of encoding one sampler's internals (`C1`–`C3`) or conflating orthogonal axes into rigid lanes, every benchmark case is defined by a **typed triple**:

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
   - `multifidelity` (`Access.MULTIFIDELITY`): parent-owned metered hierarchy of fidelity levels `log_density(theta, level)` / `log_density_gradient(theta, level)` tracking per-level call counts and **real end-to-end wall time** (never hardcoded cost multipliers for primary scoring).
3. **Workload Size (how costs amortize):**
   - `single`: 1 dataset (zero amortization).
   - `repeated(K)`: stream of $K$ fresh datasets from a generative family ($K \in \{1, 10, 100, 1000\}$). Per-dataset solvers (zero train cost) compete directly against amortized solvers ($T_{\text{train}} + K \cdot T_{\text{infer}}$) on the exact same board!

For readability, public leaderboards project this model into **six clean views**: **`posterior`** (`distribution` / `queries`, `single`), **`evidence`** (`evidence`, `single`), **`repeated`** (`distribution`, `repeated(K)` — covering amortized & SBI), **`audit`** (`audit`), **`optimum`** (`optimum`, `single`), and **`pde`** (`pde_solution`, `single`). Component ablations (swapping only a warmup metric, kernel, or bijection) and upstream C++ compiler patches live as optional diagnostic/tooling harnesses, not top-level arenas.

---

## 3. Core Scoring & Accuracy Model (First Principles)

### 3.1 Per-Run Reliability $S(b, r)$ — Replacing Single Cliffs & NUTS Denominators

A real user runs an inference method **once** and trusts that single posterior. Replicate-averaged scoring has a fatal flaw: a method that randomly returns one of two modes per run can achieve perfect average mode occupancy while **every delivered posterior misses a mode**.

Therefore, **every independent run is scored on its own** against fixed, pre-registered wall-time budgets $b \in \{b_{\text{fast}}, b_{\text{std}}, b_{\text{high}}\}$ and accuracy rungs $r \in \{\text{Exploratory}, \text{Standard}, \text{Precision}\}$. At each $(b, r)$, the primary board score is:

$$S(b, r) = \sum_{m} w_m \, \Pr\{\text{one independent run on case } m \text{ completes within budget } b \text{ and meets rung } r\}$$

- **Estimated from independent runs** with case eligibility and family weights $w_m$ frozen before submission.
- **No NUTS denominator handcuff:** A timeout, crash, or OOM cleanly contributes `0`. Partial solves across hard cases have a common denominator in $[0, 1]$, and a method solving one easy case instantly can never beat a method solving more cases.
- **No noisy checkpoint selection:** Every declared budget $b$ is evaluated and published alongside continuous per-run error distributions. When a single scalar rank within rung $r$ is needed, average $S(b, r)$ across the fixed budgets with published weights.
- **Reference-resolution discipline:** If a case's reference cannot resolve rung $r$, exclude `(case, rung)` for **all** methods and publish the exclusion. Propagate shared reference uncertainty jointly across paired comparisons. Never bootstrap individual MCMC draws as independent runs.

### 3.2 Core vs. Frontier Panels (Defined by Problem Difficulty, Never by NUTS)

Both suites are scored first-class; stock Stan NUTS, BlackJAX, Pathfinder, and SMC sit on the board as **named peer baselines**:
- **Core Suite:** Common applied posteriors (regression, hierarchical, GP, GARCH, mild mixture) representing everyday statistical workloads.
- **Frontier Suite:** Declared structural difficulties—separated multimodality, extreme funnel curvature, stiff ODEs, high-D sparsity—where stock NUTS often scores low or `0`.
- **Gold truth discipline:** Admit **both** real Stan/applied posteriors (with high-ESS gold references verified by independent evidence for the certified quantities) **and** exact/analytically-solvable hard cases (e.g., exact multimodal mixtures, exact hierarchical funnels) where ground truth is mathematically exact (two MCMC algorithms can agree within MCSE while both missing the same mode!). Generalization is protected by fresh generative datasets and held-out models, not by forbidding exact-truth cases.

### 3.3 Dimensionally Sound Posterior Error & Bounded-Kernel Joint Discrepancy

Every delivered `(draws, log_weights)` run is checked with **two scale-free, moment-safe layers**:

1. **Properly Scaled Functionals (each in its own natural units):**
   - **Location:** standardized mean error $|\hat{\mu}_j - \mu_j^*| / \sigma_j^*$ (only on coordinates with finite variance; otherwise median quantile error).
   - **Spread:** relative or log-SD error $|\log(\hat{\sigma}_j / \sigma_j^*)|$ (never variance error divided by $\sigma$, which is dimensionally wrong; use IQR/quantile error when variance does not exist).
   - **Tails:** quantile probability error $|F_{\text{ref}}(\hat{q}_p) - p|$ at $p \in \{0.05, 0.95\}$ (directly interpretable even for heavy tails with $\nu \le 2$).
   - **Explicit Geometry & User Queries:** mode-occupancy mass on multimodal cases, funnel-neck joint event (both scale and local conditional spread), tail exceedances, `lp__`, and downstream posterior predictive quantities where meaningful.
2. **Bounded-Kernel Joint Discrepancy (`asinh`-MMD):**
   - Transform coordinates via the one-to-one robust map $z_j = \operatorname{asinh}\!\big((x_j - m_j) / s_j\big)$, with medians $m_j$, positive robust scales $s_j$, and Gaussian kernel bandwidths frozen from an independent reference split (constant coordinates handled explicitly).
   - Compute **Gaussian-kernel MMD** between the **submitted weighted empirical distribution** and the reference (well-defined even for Cauchy / $\nu \le 1$, invariant to duplicating particles and splitting weights).
   - **Calibrated by material defect, not noise alone:** For each case, predeclare a concrete material defect (e.g., shifting 10 percentage points of mass between modes, or 2× conditional neck spread error) and verify detection power at the actual evaluation budget. If MMD lacks power to separate that defect from clean runs on a case, report it as diagnostic there and rely on explicit geometry queries. (Apply coordinate-shuffle negative controls only on genuinely correlated targets.)
3. **Generative Validation (SBC):**
   - Fresh-data SBC (Modrak data-dependent `log_lik`, `log_joint`, plus parameter summaries) runs as **generative-family validation** on fresh draws from actual generative models—never bolted on as a single-dataset pass gate and never using invalid row-bootstraps on time-series or hierarchical models.

### 3.4 Metrics for Other Outputs

- **`evidence` (`log Z`):** Per-run $|\widehat{\log Z} - \log Z^*|$ against fixed accuracy rungs (e.g., `1.0`, `0.2`, `0.05` nats) and replicate RMSE vs. budget, **only** on normalized targets (`propto=False, jacobian=True`) with exact analytical `log Z` or independent cross-algorithm verification with published uncertainty.
- **`repeated(K)` (Amortized & SBI):** Strictly proper scoring rule (**Energy Score**, plus held-out $\log q(\theta^* \mid y_{\text{obs}})$ when normalized density is returned) paired on identical fresh $(\theta^*, y^*)$ draws, reporting total all-in time $T_{\text{train}} + K \cdot T_{\text{infer}}$ (compile included). Training-cost claims require verifier-controlled initial state and metered training; otherwise label as *"inference with supplied artifact"*. Mandatory prior-only negative control on demonstrably informative observations.
- **`audit` (Diagnostics):** Seeded fault generator `(fault_family × severity × target)` with **held-out fault families** and **multi-sampler clean nulls** (NUTS, SMC, exact draws, HMC). Threshold calibrated on separate data; score sensitivity (TPR by severity) at frozen threshold with an honest one-sided FPR upper confidence bound stating the clean-case mixture (noting 0/150 gives ~1.98% 95% UCB—one alarm exceeds 2%). Baseline: *"short NUTS rerun + two-sample test"*.

---

## 4. Hardware Profiles, Execution & Credible-at-Home + Colab `T4`

Three hardware profiles, **never pooled**. All user-facing primary metrics use **end-to-end wall time** (never hiding $O(d^3)$ method-side linear algebra behind frozen oracle exchange rates!), while reporting `n_density`, `n_grad`, `n_hvp`, and `batch_calls` separately as diagnostics:

| Profile | Access | Execution | Primary Score |
|---|---|---|---|
| **`cpu-1`** | `blackbox` | Single-core BridgeStan + framed IPC, OS-confined (Landlock + seccomp / container) | $S(b, r)$ on single-core end-to-end wall time (oracle counts reported alongside) |
| **`cpu-N`** *(e.g. `cpu-8`)* | `blackbox` | Multi-core parallel batched BridgeStan (`STAN_THREADS=true` or `N`-process pool) + OS-confined multi-language worker | $S(b, r)$ on `N`-core end-to-end wall time (interleaved pairing with baseline) |
| **`gpu-T4`** *(16 GB default)* | `whitebox` | Ephemeral Colab `T4` (16 GB VRAM), pure JAX/PyTorch target closure on GPU-scale real posteriors, externally scored | $S(b, r)$ on cold all-in wall time (import + JIT + sync + host transfer) |

### 4.1 Multi-Language Freedom & Hot-Loop Profiling Rule
- **OS confinement + parent-owned oracle** is the sole security boundary on CPU. Drop Python AST `ALLOWED_IMPORTS` blocking so Python (`numpy`/`scipy`/`jax`/`torch`), Rust, C++, and Julia binaries all run natively behind the same framed socket protocol.
- **Profile before writing Rust:** Keep the statistical referee (`eval/`), CLI, and orchestration in **Python**. Profile the Python BridgeStan + framed IPC path on real workloads first; introduce a small Rust hot-loop crate (`crates/apin-broker`) specifically where profiling confirms parent-side serving or `cpu-N` parallel batching bottlenecks wall time.

### 4.2 Four Mandatory Measurement Rules for `gpu-T4` (16 GB Default)
1. **Precision:** Allow FP32, mixed precision, and FP64 equally for candidate and baseline; record effective dtypes and accumulation precision. Validate every GPU target against an independent FP64 calculation of **log-density differences** and gradients at representative & stiff points (T4 has ~1:32 FP64:FP32 rate, so precision choices are a real part of the algorithm!).
2. **Cold timing:** Every measured invocation gets a **fresh process and private, initially empty JAX/XLA and driver caches**. Parent timer starts at process launch and stops when complete outputs sit in host memory (charging import, compile, execution, `block_until_ready()`, and host transfer). On `repeated(K)` workloads, cache reuse is allowed inside the same paid invocation.
3. **VM variance & 16 GB policy:** Balance candidate-first and baseline-first order on each VM, repeat pairs across independent Colab sessions, and log device identity, memory, clock/throttle telemetry, and software versions. Missing T4 = infrastructure miss; candidate OOM on an eligible T4 case = method failure (`0`). Only add a larger-VRAM GPU profile if a documented benchmark case genuinely exceeds 16 GB.
4. **Home vs. Colab split:** Local CPU runs (`JAX_PLATFORMS=cpu`) are fast smoke/sanity checks during autoresearch (**zero Colab credits**)—never require beating CPU wall time before GPU verification, and never treat CPU results as establishing T4 numerical correctness. Official GPU scores always come from actual T4 outputs scored outside the worker on the trusted verifier host.

---

## 5. Build Plan (Start Small, Prove the Core Claim First)

1. **Slice 0 — Acceptance Proof & Core Referee (`eval/`):**
   - Ship **1 exact multimodal case** (known truth + mode weights) + **1 real Stan posterior**, **2 contrasting solvers**, independent repeats, and the end-to-end $S(b, r)$ budget×rung table with properly scaled functionals + `asinh`-MMD calibrated against a material defect.
   - **Mandatory acceptance test:** A pathological solver that returns a *different single mode* on each run of the exact mixture (pooled draws look perfect) **must fail per-run $S(b, r)$ reliably**, and partial Frontier solves must rank cleanly.
   - Profile this real CPU path end to end.
2. **Slice 1 — Core + Frontier CPU Panel (`cpu-1`, `cpu-N`) & Hot-Loop Broker:**
   - Expand to the full Core + Frontier real & exact-truth panel (multi-algorithm gold references + independent evidence checks + generative SBC validation).
   - Remove `ALLOWED_IMPORTS` AST blocking in favor of OS confinement; build `crates/apin-broker` (direct BridgeStan C ABI + `STAN_THREADS=true` / process-pool `cpu-N` parallel batching + native binary launcher) where Slice 0 profiling justifies it.
   - Port 2–3 contrasting `harlequin` contenders (`102_bayessort`, `04_beating_pathfinder`, `06_nonlinear_annealing`) plus a native Rust worker to prove multi-paradigm, multi-language execution.
3. **Slice 2 — First Real `gpu-T4` (16 GB) Colab End-to-End Run:**
   - Short Colab `T4` spike validating cold-cache timing, FP64 diff validation, device sync, balanced A/B ordering, and external host scoring.
   - Ship 2–3 GPU-scale real posteriors fitting in 16 GB VRAM + paired JAX/BlackJAX baseline + 1 GPU-parallel contender.
   - Ship optional `stanli` NUTS peer baseline adapter (`apin_eval/baselines/stanli.py`) and DuoDiscover two-loop yardstick-fidelity tracker (`apin_eval/yardstick.py`, noise-filtered Kendall's $\tau$ against outer-loop official evals).
4. **Slice 3 — `evidence`, `repeated` (Amortized/SBI), `audit` & `harlequin` Showroom:**
   - Add `evidence` (analytical + cross-algorithm-verified `log Z` cases), `repeated(K)` (Energy Score / held-out `log q` + prior-only negative control), and `audit` (seeded fault generator + multi-sampler clean nulls + *"short NUTS + two-sample test"* baseline + `108_bayes_afl`-style contender).
   - Freeze `harlequin/shared/` and refresh `harlequin/README.md` as the curated 108-idea showroom linking graduated ideas to verified `apin` records.
5. **Slice 5 — SciML ODE/PDE Frontier Suite & `multifidelity` Oracle (`apin_eval/sciml_targets.py`, `apin_eval/contenders/sciml_contenders.py`):**
   - Extend `Access` with `Access.MULTIFIDELITY` and `MeteredMultiFidelityOracle` (real wall-time metering per level).
   - Ship 5 SciML Frontier targets with pure NumPy/SciPy FP64 and lazy JAX+Diffrax FP64 parity (`stiff_robertson`, `stiff_fhn_neuron`, `darcy_1d_nested` at `d in {32, 128, 512}`, `darcy_2d_mf` across `8x8/16x16/32x32`, and `robertson_mf` 3-level stiff ODE hierarchy).
   - Ship 3 contrasting contenders (`euclidean_hmc_fine`, `pcn_function_space`, `multifidelity_delayed_acceptance`) plus the stiff-ODE straggler survivorship-bias proof.
6. **Slice 6 — Global Non-Convex & Certified Optimization (`optimum`) + High-D Forward PDE (`pde_solution`) (`apin_eval/optimum.py`, `apin_eval/pde_solution.py`):**
   - Extend `Output` with `Output.OPTIMUM` (`optimum` view) and `Output.PDE_SOLUTION` (`pde` view) across `apin_eval/contracts.py`, Flywheel migration `0012_v3_optimum_pde.sql`, `/arenas/`, and `apin v3 optimum` / `apin v3 pde`.
   - `optimum` panel: `multimodal_rastrigin_10d`, `asymmetric_double_well_8d`, `stiff_rosenbrock_valley_10d`, and `certified_poly_box_4d` with referee re-evaluation, zero-tolerance lower-bound certificate verification, contrasting solvers (`single_start_lbfgs`, `multistart_lbfgs`, `annealed_tunneling_opt`, `interval_bnb_certified`), and mandatory negative control `invalid_cert_control`.
   - `pde_solution` panel: 12D–20D exact closed-form PDEs (`hjb_lqg_12d`, `fokker_planck_ou_16d`, `black_scholes_basket_20d`) evaluated on fresh verifier-drawn held-out interior + boundary points, contrasting solvers (`naive_mc_feynman_kac`, `controlled_sde_pde`, `low_rank_spectral_pde`), and mandatory negative control `trivial_zero_pde`.
