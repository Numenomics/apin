# apin Competition & Autoresearch Rulings (`RULINGS.md`)

Versioned rulebook modeled on `openai/parameter-golf` (issue #402) and `KellerJordan/modded-nanogpt`. Every discovered loophole or borderline optimization gets a numbered ruling stating whether it is **Legal**, **Lane-Restricted**, or **Banned**, and how the harness enforces it. Ruling ids never change. When a ruling is rewritten, its earlier text is kept in a short **Superseded** line.

**v2 (bench-v2.0.0, gate id `v2-real-sbc-v1`).** The v1 lanes `A0`–`A4`, `S2`, `S3`, the synthetic-target grader and the tracks `L1`–`L5` were deleted. The lanes are now `O` (`approximate`), `C1` (`adapt_metric`), `C2` (`init_kernel` + `transition`), `C3` (`adapt_transport`, `forward`, `pullback_grad`, `inverse`) and `S` (systems). Every posterior lane (O, C1, C2, C3) is scored on the same real-posterior panel with fresh-data SBC (`autoresearch/real_gate.json`), against its own `start.py`, by an independent verifier.

---

### R-001 · Paradigm Scope per Lane
- **Status:** **Binding (all lanes)**
- **Ruling:** Lane `O` is paradigm-neutral. Any method that returns draws, with optional log weights, from `approximate(oracle, budget, rng)` is **Legal**: MCMC, importance sampling, VI+IS, SMC, normalizing flows, Laplace+IS, nested sampling, transport. It is judged only by the 0.1-SD bench gate on the panel, fresh-data SBC and the paired comparison with `start.py`. Lanes `C1` and `C3` change one seam of a sampler the harness runs itself (Stan's multinomial NUTS; NUTS in the latent space): any method may compute the metric or the transport inside `adapt_metric()` / `adapt_transport()`, but the draws always come from the harness's sampler. Lane `C2` entries must be Markov kernels (`init_kernel()` + `transition()`) that keep the target invariant; a non-Markov method is **Legal** there only as a proposal inside an invariant kernel. Defining another lane's entry points in a lane file is refused.
- **Superseded (v1):** All entries had to be Markov kernels implementing `adapt()` and `transition()`; non-Markov methods were banned as standalone draw generators.

### R-002 · Undeclared State, Globals, and Cross-Step Smuggling
- **Status:** **Banned (lane C2)**
- **Ruling:** In a C2 kernel all evolving Markov state MUST live inside `chain = (position, aux)` with its stationary law declared in `aux_spec`. Caching state across `transition()` calls via module globals, closures, class attributes, filesystem writes, C-extension static buffers, or ambient RNG (`random`, `np.random` global state) is **Banned**. Inside one call of `approximate()` (O), `adapt_metric()` (C1) or `adapt_transport()` (C3), local state is the method's own business.
- **Enforcement:** The parent drives each C2 transition as a separate request over a parent-observed step boundary, checks that `kernel_tuning`'s digest never changes, and replays at least 10 random steps plus a contiguous 5-step window in a fresh worker, which must reproduce every position, aux value and per-step oracle call count bit for bit. C3 transports are replayed bit for bit in a fresh worker as well.

### R-003 · Target Identification, Oracle Probing and Budget Branching
- **Status:** **Banned**
- **Ruling:** Inspecting stack frames, filesystem paths, BridgeStan library names, dimension fingerprints, or target constants to branch to model-specific hyperparameters is **Banned**. Branching on the budget (`max_draws`, `max_evaluations`, `max_seconds`) to tell a screen, a trial, a verifier run or a benchmark run apart is **Banned**; scaling work to the budget you were given is **Legal**.
- **Enforcement:** The lane file runs in a confined worker (Landlock and seccomp, allowlisted environment) that can read only itself; the oracle exposes only `dim`, `log_density` and `log_density_gradient`. Replicate seeds and budgets are a function of the panel seed, the model and the replicate only, and budget strata overlap, so a worker-visible budget does not name its stratum. The benchmark uses a hidden panel seed. The C2 invariance gate's analytic shapes vary dimension, shift, sign, scale and rotation, and the generators handed to the kernel are seeded with a hash (`harness/invariance.py::stream_key`), so their seed metadata names no evaluation seed, chain or step. Reading a generator's seed metadata to work out where a chain is, or when it is tested, is **Banned** as well.

### R-004 · Anonymous Block-Shape Metadata (Kronecker / Structured Preconditioning)
- **Status:** **Lane-Restricted (opt-in capability `block_shape`)**
- **Ruling:** Reading anonymous tensor/matrix shapes of parameter blocks (e.g., `(N, P)` without parameter names) is **Legal** only when declared in `capabilities_requested: ["block_shape"]`. Results are tagged with that capability so general black-box entries and shape-aware entries remain transparent. The v2 panel does not offer this capability yet.

### R-005 · Higher-Order Oracles (HVPs and Hessians)
- **Status:** **Lane-Restricted (explicitly priced only)**
- **Ruling:** Calling `oracle.hvp` or `oracle.hess` is **Banned** unless the release publishes frozen cost weights `r_hvp` / `r_hess` and the submission declares the capability. Unpriced higher-order calls raise a hard error. bench-v2.0.0 prices none, so `requires` accepts only `["grad"]` or `[]`.

### R-006 · Unadjusted Samplers and Non-Reversible Step Controllers
- **Status:** **Banned in C2; Legal in O, judged by its results**
- **Ruling:** A C2 kernel must keep the target invariant. Kernels without an exact target-preserving stationary law (ULA, unadjusted MCLMC, Foster ULD `ALIGN`/`ShOULD`/`QUICSORT`, or unadjusted adaptive step-size controllers such as a raw `PIDController` inside `transition()`) are **Banned** in C2. In lane O they are **Legal** inside `approximate()`: the result counts only if every required model passed the 0.1-SD bench gate at this budget and SBC passed, so a bias the panel can see ends in `failed_bias`, `unproven` or `sbc_failed`. In C1 and C3 the harness runs the sampler, so the question does not arise.
- **Enforcement:** The C2 invariance gate (`harness/v2_lanes.py::check_c2_invariance`): exact-draw global-balance invariance, declared-aux stationarity and dispersed-start mixing on analytic targets, for every `evals_per_step` value the scored runs used. A failure makes the C2 outcome `kernel_failed`.
- **Superseded (v1):** Banned in tracks L1/L2/L3/L5 and routed to track L4. The tracks no longer exist.

### R-007 · Stuck / Identity Kernels & MDB Targeting
- **Status:** **Banned**
- **Ruling:** Deliberately slowing mixing to pass exact-draw stationarity, or tuning a bias to sit just below a detection threshold (the invariance gate's Minimum-Detectable-Bias, the 0.1-SD tolerance, or the SBC test), is **Banned**.
- **Enforcement:** The C2 invariance gate always pairs exact-draw invariance with dispersed-start mixing (chains started in the tails must still move late in the run), and is a pass/fail gate, never a score. The score is ESS_eff per cost on real posteriors, where ESS_eff comes from the worst functional error over replicates, so a kernel that does not move scores nothing at any cost, and a bias near the tolerance leaves the model `unproven`.
- **Superseded (v1):** Efficiency counted the ESS gained by 48 exact-start chains of 256 transitions on synthetic targets, with 24 dispersed chains of 16 transitions as an unscored gate.

### R-008 · Structured Invariance Argument (`invariance.md`)
- **Status:** **Required for C2 records**
- **Ruling:** Every C2 record under `records/` must provide `invariance.md` in **involutive-MCMC form** (declare `(position, aux)` and `aux_spec`, express each sub-move as MH, involution + Jacobian, or Gibbs, and state the composition). `apin records validate` checks its structure. The owner audits all non-library custom blocks against the submitted code; LLM-only invariance certification is **Banned**.
- **Superseded (v1):** Required for promotion in tracks L1/L2/L3/L5.

### R-009 · Record-Claim Bar & Systems Waiver
- **Status:** **Binding**
- **Ruling:** A record on a posterior lane needs a frontier step on the Flywheel: an independent verifier's `verified_speedup` under the current gate id, every required model passed, fresh-data SBC passed and, on C2, the invariance gate passed, at least 1.2x the lane's previous step (the first step at least 1.2x Stan NUTS, the starting code). A maintainer reproduces it before marking it verified. **Systems (lane S, `engine`):** a pure speed patch is outside the posterior frontier and is never scored on the panel. It skips the statistical evaluation *only* when draws are **byte-identical** at a fixed seed (`apin autoresearch eval-s engine`: clean rebuild, finite-difference gradient parity, byte-identical draw canary, paired per-gradient timing). Any other numerical change (`-ffast-math`, reordered reductions) must pass the full v2 posterior evaluation.
- **Superseded (v1):** A SOTA record had to beat the prior record by at least 5% with paired multi-seed significance p < 0.01 against a frozen 20-rep baseline and clear the Blum–Hardt Ladder on a sealed holdout. The waiver applied to lane S2.

### R-010 · PR Queue Cap & License Purity
- **Status:** **Binding**
- **Ruling:** Maximum **1 open record PR per contributor** (and 1 open promotion candidate per autoresearch lane). All submitted code must be permissively licensed (`BSD-3-Clause`, `MIT`, or `Apache-2.0`) and free of copyleft (`GPL`/`AGPL`) or unlicensed code.

### R-011 · Carrying a Gradient Between `transition()` Calls
- **Status:** **Banned (lane C2)**
- **Ruling:** A C2 kernel may not carry the gradient or the log density of its current position from one `transition()` call to the next. `chain` holds only `(position, aux)`, and `aux` must follow the law declared in `aux_spec`, independent of position. A stored gradient is a function of the position, so it cannot live in `aux`, and R-002 bans every other place to keep it. Each `transition()` call therefore pays for the first gradient it uses. Reusing a gradient within one call is **Legal**.
- **Enforcement:** Automatic. The parent bills every density and gradient call, the independence test on `aux` in the invariance gate catches a gradient stored in `aux`, and the fresh-worker replay compares positions, aux values and per-step oracle call counts bit for bit, catching module-global or closure caches across calls. The C2 starting code pays the same cost, so the speed-up over it is not affected.

### R-012 · Movement That Adds No Draw (Reordered Walkers, Cycles)
- **Status:** **Banned**
- **Ruling:** A kernel may not earn efficiency from movement that adds no draw from the target. Two cases: an ensemble that reorders its walkers, or passes the exact starting draws of its hot walkers into a cold one, and a kernel that leaves the target and returns to it after a fixed number of steps (`x -> T(x) -> x`, a slow rotation, a fixed set of quadrature points). R-006 applies to the one-step transition even when a full cycle restores the target law.
- **Enforcement:** Automatic in part. In C2 the scored draws are the first cold walker's positions on real posteriors, and their accuracy and ESS_eff are measured against the reference, so movement that adds no draw adds no ESS_eff. The invariance gate averages functionals over cold walkers and reads stationarity twice, after the last step and after an odd earlier step spread over the chain, so a kernel that is off target between reads is caught when it is far enough away for the gate's chains to tell. Not caught automatically: a cycle whose states stay closer to the target than the gate's chains can resolve.

### R-013 · Density-Only Submissions and Their Baseline
- **Status:** **Legal** (`requires = []` on lanes O and C2)
- **Ruling:** A submission that declares `requires = []` never receives a gradient, from its own calls or from the parent: on C2 the parent reads the worker's declaration at its handshake, before any oracle call, and runs a density-only warmup (adaptive random-walk Metropolis, `harness/v2_lanes.py::parent_density_warmup`) instead of Stan's NUTS warmup; the scored steps, the fresh-worker replay and the invariance gate run on Counters that refuse gradients. A density-only submission on lane O or C2 is paired with the lane's gradient-free baseline `autoresearch/lanes/<lane>/start_density_only.py`, never with `start.py`. Its speed-up is reported on the yardstick `<release>.density_only` (frozen record `yardstick_density_only.json`, its own baseline cache key) and is never ranked with, or compared against, a gradient submission's speed-up on the release yardstick. On C1 and C3 the parent's own kernel uses gradients whatever the submission declares, so those lanes keep `start.py` as the only baseline.
- **Enforcement:** Automatic. The report records the declared `requires` of every replicate (a disagreement is a ContractError) and its `capability_tier`; `v2_eval.check_pairing` refuses a baseline of the other tier, and `v2_eval.baseline_is_lane_start` accepts only the start file of the candidate's tier. `start_density_only.py` is part of the release fingerprint (`harness/v2_fingerprint.py::baseline_hashes`).
