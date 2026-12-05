# apin v2 Complete Rebuild — 4-Pass Implementation Plan (Astra Rounds 1 & 2 Reviewed)

> **Target Implementer:** Claude Opus 5.5 (`effort: "medium"`) — **execute Pass 1 ONLY**, obtaining required **`gpt-6.2-sol`** reviews at the three checkpoints in Section 2.7 before handing back.
>
> **Status:** Pass 1 implemented by Claude Opus 5.5 (`effort: "medium"`) and reviewed across 16 rounds by `gpt-6.2-sol` (`reasoningEffort: "high"`). Passes 2–4 updated per user directive: **no backwards compatibility required** (clean-slate v2 cutover; delete legacy v1 lanes, synthetic grader, dual ABIs, and Flywheel/Harbor v1 shims outright).
>
> **Branch & Baseline:** `refactor/rebuild-autoresearch-system` (worktree `/home/m0hawk/.t3/worktrees/apin/t3-d526ae7c-ea13c5a5b95caea7`).
>
> **User Scope Releases:**
> 1. Legacy synthetic scores (`yardstick.json`, `frozen_scores.json`, old Flywheel v1 frontiers) have no lasting value.
> 2. **Zero backwards compatibility required** — Passes 2–4 may delete legacy `A0`–`A4`/`S2`–`S3`, `L1`–`L5` (`harness/tracks.py`), `harness/grade.py`, legacy `harness/ipc.py`, legacy `apin run`/`apin score` shims, legacy `screen.py` Markov paths, legacy Harbor `a0`–`a4` tasks, and v1 Flywheel schema/UI compat paths outright.

---

## 0. Architectural Decisions & Hard Invariants

### Core Rule
**Score and validity come from the same parent-owned, process-isolated runs on real Stan posteriors + fresh prior-simulated SBC posteriors, normalized against Stan NUTS (`1.0×`).**
Synthetic shapes (`harness/shapes.py`) are **never scored**; they remain strictly high-power exact-draw global-balance unit tests for Markov kernels in Lane `C2`.

### Seven Non-Negotiable Invariants
1. **Strict Worker Boundary on Every v2 Path:** Every Track `O` submission load, screen, evaluation, and legacy `--sbc` screen runs inside a confined child process (`sandbox.confine_worker(submission_path, mode="strict")` before importing submission code, failing with `SetupError` if strict confinement is unavailable) spawned with `worker_env.sanitized_worker_env()`. The parent exclusively owns `Counter`, targets (`BridgeStan` / prior-simulated), timings, budgets, reference mappings, and verdicts. The child never imports `bridgestan`, `shapes`, `reference`, or `Counter`.
2. **All-In Billing From Call #1:** Warmup, optimization, flow training, tempering, and sampling charge the same parent `Counter`.
   - **Budget limit vs. score cost:** Parent `Counter` enforces `max_evaluations` on raw calls (sticky `counter.exceeded` checked after every phase) and enforces `requires = []` (`density_only`) strictly. Score cost for Stan targets uses `harness/cost.py::weights_for(model)` passed to `harness/cost.py::compute_cost()` — a missing Stan price in `models/costs.json` is a `SetupError`! Default `r_grad = 2.0` is reserved strictly for explicit synthetic test fixtures. **Never** send model-specific `r_grad` inside worker-visible `ApproxBudget`.
3. **Exact Coordinate & Density Convention Parity:**
   - BridgeStan's default is `propto=True`. Therefore, the sampling oracle (`Counter`) **explicitly** calls BridgeStan with `propto=False, jacobian=True` (`harness/logdensity.py:632`), while scoring `lp__` **explicitly** calls BridgeStan with `propto=True, jacobian=True` on the **benchmark** model (`harness/reference.py:325`).
   - Submissions return unconstrained draws (`dim = model.param_unc_num()`). For candidate draws, zip `model.param_names(include_tp=True, include_gq=False)` and `model.param_constrain(theta, include_tp=True, include_gq=False)` with identical flags, then select by `ref.names` (so `eight_schools_noncentered` selects `theta.1..theta.8, mu, tau` in exact order from its 18 constrained columns).
   - Both `SummaryReference` and `DrawReference` compute the exact same shared functional definitions via `harness/reference.py` (`summarise`, `standardise`, `functions`, `targets`) and `harness/gate.py` (`disputed`, constant check, zero-SD check).
4. **Identical Verifier-Owned Evaluation Conditions (Paired Comparison):** Target instances, functional definitions, and budget draws depend ONLY on `(panel_version, panel_seed)` — **never** on `submission_id`. Store unrounded replicate-level errors and costs for paired within-model replicate-block bootstrap.
5. **Measured Calibration Before Freezing Official Scores:** Pass 1 is **diagnostic-only** (never claims a gate pass, speedup, or floor decision). Official `R`, budgets, gated bounds, `4B/B`, and `1.20×`/`0.50×` thresholds are calibrated empirically in Pass 2 before freezing any v2 denominators.
6. **Verifier-Owned Frontier Credit (Flywheel — Pass 4):** Clients may post trials + source + optional `claimed_speedup` (scheduling hint only), while only independent verifiers (`POST /api/verify/claim` + `POST /api/verify/:id/result`) or maintainers write `verified_speedup` and move `frontier_step` / `/api/frontier`.
7. **Strict Claim Wording (`AGENTS.md` Rule 3):** Always say `"passed the 0.1-SD bench gate at this budget"` — never `"is correct"`, `"exact"`, `"unbiased"`, or `"proven"`. Never post upstream (`AGENTS.md` Rule 1).

### Explicit Non-Goals (Deferred Out of This 4-Pass Series)
- Rust `apin-core` rewrite (wait until Python v2 contract + calibration stabilize).
- Offline generation of 200 sealed Stan references.
- Live Cloudflare production deploy (`wrangler d1 migrations apply` + `wrangler deploy` run by maintainer after merge).
- Optional JAX/PyTorch container images.

---

## 1. Staged 4-Pass Execution Roadmap

| Pass | Deliverable | Exit Condition | Status |
|---|---|---|---|
| **Pass 1** *(Implemented & Sol-reviewed)* | **Diagnostic-only** isolated Track `O` execution path (`harness/v2_ipc.py` + private Linux namespaces/seccomp `harness/ns.py`), strict worker boundary & true absolute monotonic deadline, scalar oracle, binary `(draws, log_weights)` wire contract, exact unified `SummaryReference` + `DrawReference` parity mapping, typed diagnostic report, budget-bounded Stan NUTS port (`harness/stan_warmup.py` + `O/start.py`), real CLI smoke | Run `blr` (52 functionals) and `eight_schools_noncentered` (84 functionals) through both CLI entry points (`apin v2 eval-o` and `apin autoresearch screen --lane O`) under the host lock. Verify density flags (`propto=False` vs `propto=True` on `eight_schools_noncentered`), `-inf` zero-weight round-trip, parent-owned limits/deadlines/reaping, exact ordered-list `SummaryReference`↔`DrawReference` parity, `SetupError` handling, zero regressions in `pytest -q`, and **3 `gpt-6.2-sol` review checkpoints closed**. | **DONE** |
| **Pass 2** *(Committed at `e4ac0ff`)* | Shared verifier-owned panel (`v2_panel.py`), gated decision table + resolution-safe `ESS_eff` + paired within-model replicate-block bootstrap (`v2_eval.py`), data-dependent 3-family isolated SBC (`v2_sbc.py`), controls (`examples/v2_controls/`), and empirical calibration (`scripts/calibrate_v2_panel.py`, `docs/V2_CALIBRATION_REPORT.md`) | 47/47 Pass 2 + rebuild fast tests, 6/6 slow tests, 287/287 combined suite, full calibration report, Sol Checkpoints 1 & 2 closed (all P1/P2 findings fixed & regression-tested). | **DONE** |
| **Pass 3** *(Committed at `87afc37`)* | Component lanes `C1`, `C2`, `C3` on `v2_ipc.py` + `ns.py` + `v2_nuts.py` + `stan_warmup.py` (`v2_lanes.py`, `v2_fingerprint.py`, `autoresearch/lanes/{C1,C2,C3}/`, non-reversible GHMC & negative controls, fresh-data SBC parity, full release fingerprint) | 356/356 fast tests, 8/8 slow tests (real `blr` CLI for C1/C2/C3, full 3-family SBC, full 4-target C2 invariance gate), 3 `gpt-6.2-sol` review rounds addressed. | **DONE** |
| **Pass 4A** *(Committed at `21a51ea`)* | Clean-slate Flywheel v2 (`0007_v2_lanes.sql`, `flywheel/src/index.ts`, `flywheel/public/*`, `seed_from_apin.py`, `worker.test.mjs`, `scale.test.mjs`, `real_gate.json`, `harness/real_gate.py`, `harness/flywheel.py`, `verify_flywheel_deploy.py`) | 82/82 Worker tests, scale test passing, 91/91 Python Flywheel/real-gate tests passing, 3 `gpt-6.2-sol` review rounds addressed. | **DONE** |
| **Pass 4B** *(Completed & Sol-reviewed)* | Clean-slate offline Harbor v2 tasks (`O`, `C1`, `C2`, `C3` only; `stan_library.library()` offline prebuilt `.so` loader; explicit public asset staging respecting `data/SOURCES.md`), Lane `S` (`S.engine` + `S.rewind`), `harness/autoresearch.py` & `harness/cli.py` v2 `eval`/`verify-next` cutover, `flywheel/public/assets/benchmark.js` v2 update, outright deletion of retired v1 code (`A0`–`A4`, `S2`–`S3`, `harbor/tasks/a0..a4`, `harness/tracks.py`, `harness/grade.py`, legacy `harness/ipc.py`), and full v2 docs (`AGENTS.md`, `README.md`, `BENCH.md`, `PROTOCOL.md`, `auto-research.md`, `RULINGS.md`, `join.txt`) | 541/541 pytest passing, 82/82 Flywheel worker tests passing, `sync_harbor_tests.py --check` exit 0, cold offline prebuilt smoke passing with BridgeStan tree hidden, `join.txt` == `flywheel/public/join.txt`, 127 retired v1 files deleted, and both `gpt-6.2-sol` review checkpoints closed. *(Remaining post-merge step on a larger host: freeze official v2 denominators via `uv run python scripts/freeze_harbor_references.py --lanes O,C1,C2,C3 --public`.)* | **DONE** |

---

## 2. PASS 1 SPECIFICATION (Immediate Assignment for Claude Opus 5.5 Medium)

> **Scope discipline for Opus (Diagnostic-Only Pass 1):**
> - **DO NOT modify any of the 7 legacy `judge_digest()` modules** (`harness/logdensity.py`, `harness/ipc.py`, `harness/sandbox.py`, `harness/shapes.py`, `harness/invariance.py`, `harness/judge.py`, `harness/grade.py`)!
>   - **Why (Astra Round-2 P0 #1):** All 5 legacy Harbor `frozen_scores.json` and lane `yardstick.json` files are tied to `judge_digest() == 968cb765834422ed` (`tests/test_harbor_scoring.py:148`). Editing any of those 7 files requires a multi-hour legacy synthetic refreeze (`AGENTS.md` Rule 8) on synthetic scores that Pass 4 retires anyway!
>   - Instead, put the entire new v2 isolated worker, strict confinement preflight, binary `(draws, log_weights)` wire protocol, absolute monotonic deadline, process-group reaping, and isolated legacy-SBC runner in **`harness/v2_ipc.py`** (importing `harness/worker_env.py`, `harness/sandbox.py`, and `harness/real_gate.py::SetupError` without editing any `judge_digest()` module!). Legacy `ipc.py` / `grade.py` are retired/replaced in Passes 3–4.
> - **DO NOT** delete legacy `A0`–`A4` / `S2`–`S3` / `tracks.py`, do **NOT** touch `harbor/`, `flywheel/`, `models/`, or `data/`, do **NOT** add `TAG_CMD_RUN_CHAIN` or `TAG_OP_GRAD_BATCH`, do **NOT** add prebuilt `.so` discovery/offline packaging yet (deferred to Pass 4), and do **NOT** freeze any v2 scores or claim gate passes/speedups/floors in Pass 1!
> - **DO NOT** run `git commit` or `git push`.

### 2.1 Strict Isolated Worker Protocol (`harness/v2_ipc.py` — New Module)
Implement a clean, self-contained, testable binary-framed IPC engine for Track `O` (plus an isolated legacy-SBC adapter for `screen.py`):

1. **Trusted Preflight (`check_strict_sandbox_available()`):**
   - Probe once per process in a throwaway child (`sanitized_worker_env()`) calling `sandbox.confine_worker(Path(sandbox.__file__), mode="strict")` and asserting `res["active"] is True`.
   - Raise `real_gate.SetupError` if strict Landlock + seccomp confinement cannot activate on this host. Official v2 paths call this preflight before spawning any candidate worker and **never** downgrade to unconfined execution (unit tests testing non-sandbox failure modes may still pass `strict_sandbox=True` on this Linux host, where strict confinement is confirmed working!).
2. **Process Spawning & Process-Group Cleanup:**
   - Spawn child with `env=worker_env.sanitized_worker_env()`, `start_new_session=True`, `close_fds=True`, `pass_fds=(child_sock.fileno(),)`.
   - On **every** exit path (normal finish, error, timeout, exception), send quit if alive, terminate remaining process-group members (`os.killpg(proc.pid, signal.SIGTERM)` → brief bounded grace → `os.killpg(proc.pid, signal.SIGKILL)` ignoring `ProcessLookupError`), and `wait()` on the direct child so no zombies or orphan grandchildren survive (including when the child leader exits before its grandchild!).
3. **Framing & True End-to-End Absolute Monotonic Deadline:**
   - Outer frame: `<BI` (`tag: uint8`, `length: uint32`), bounded by `MAX_FRAME_BYTES = 64 * 1024 * 1024`. Check `length <= MAX_FRAME_BYTES` **before** allocating/reading payload bytes; raise `ContractError` on oversize or truncated frames.
   - **Carry ONE absolute monotonic deadline (`deadline = time.monotonic() + max_seconds`)** through handshake, every `_recv_exact()` loop iteration, every `_send_all()` write, response acceptance, and bounded cleanup:
     - Inside `_recv_exact(sock, n, deadline)`: before **every** `sock.recv()` call, compute `remaining = deadline - time.monotonic()`. If `remaining <= 0.0`, abort immediately with `BudgetExceeded("wall-clock deadline exceeded")` — **NO** 50 ms floor! Set `sock.settimeout(remaining)` for that `recv()` (and handle `socket.timeout` → `BudgetExceeded`). Same for `_send_all(sock, data, deadline)`.
     - Recheck `time.monotonic() >= deadline` immediately after every synchronous parent oracle call (documenting in code comment that a single in-process native BridgeStan C call cannot be interrupted mid-call by a socket timeout).
4. **Explicit Protocol State Machine (Zero Oracle Calls Before Authorization):**
   - `INIT` (child): Before importing `submission_path`, if `strict_sandbox`, call `sandbox.confine_worker(submission_path, mode="strict")` explicitly (so `APIN_SANDBOX` env cannot downgrade it!). Any pre-import infrastructure/confinement failure sends **`TAG_RESP_SETUP_ERR = 32`** (which the parent converts to `SetupError`). Once confinement succeeds, the child transitions past pre-import so **no submission exception can ever send `TAG_RESP_SETUP_ERR` or impersonate a `SetupError`!**
   - `DECLARE` (child): Child loads `submission_path`, checks callable `approximate(oracle, budget, rng)`, reads module attribute `requires` (default `["grad"]`), and sends **`TAG_HANDSHAKE_READY = 2`** with JSON payload `{"requires": [...]}`.
   - `AUTHORIZE` (parent):
     - Parent rejects ANY `TAG_OP_*` received before `TAG_HANDSHAKE_READY` with **zero target calls** (`ContractError`).
     - Parent rejects a second `TAG_HANDSHAKE_READY` (`ContractError`).
     - Parent validates `requires` against Pass 1 allowed set (`[]` → `density_only`, `["grad"]` → `grad`; reject unknown capabilities or `hvp`/`hess` unless explicitly permitted by parent policy), intersects with parent policy, constructs parent `Counter(target, max_evaluations=budget.max_evaluations, max_seconds=remaining, capabilities=effective_caps)`, and sends **`TAG_CMD_APPROXIMATE = 6`** carrying ONLY `(max_draws, max_evaluations, max_seconds, seed)` — **NEVER** model-specific `r_grad`!
   - `RUNNING` (parent ↔ child):
     - Parent serves scalar `TAG_OP_DENSITY = 10` and `TAG_OP_GRAD = 11` (rejecting `TAG_OP_GRAD` with `TAG_ERR_CAP` if `density_only`; rejecting `HVP`/`HESS` in Pass 1 unless enabled).
     - Child finishes by sending dedicated binary tag **`TAG_RESP_APPROX_BIN = 33`** (NOT `TAG_RESP_OK`, avoiding `decode_canonical`!) or `TAG_RESP_ERR = 31`.
   - `DECODE` (parent):
     - Binary layout of `TAG_RESP_APPROX_BIN`:
       - Header `<III`: `(n_draws, dim, has_log_weights)`.
       - Validate `has_log_weights in (0, 1)`, `dim == target_dim`, `2 <= n_draws <= budget.max_draws`, and exact byte length `12 + n_draws * dim * 8 + (n_draws * 8 if has_log_weights else 0)` **before** decoding arrays!
       - Decode C-contiguous little-endian `float64` `draws` and optional `log_weights`.
     - Validate & normalize **once in parent** via `v2_eval.normalize_weighted_draws()`:
       - `draws`: all finite, shape `(n_draws, dim)`.
       - `log_weights`: **PERMIT `-inf`** as exact zero weight; **STRICTLY REJECT `NaN` and `+inf`** (`ContractError`); require at least one finite entry and positive finite total mass after `logsumexp` over finite entries (entries at `-inf` normalize to `0.0`).
     - Check sticky `counter.exceeded` **after** worker returns (catches submissions that catch and swallow `BudgetExceeded`!).
   - Compute calibrated cost in parent via `harness/cost.py::compute_cost()` using parent-owned cost weights (`cost.weights_for(model)` for Stan targets; explicit synthetic weights dict only for synthetic fixtures).
   - Return typed `IsolatedApproxResult` with: `draws`, `weights`, `log_weights`, `density_evals`, `gradient_evals`, `hvp_evals`, `hess_evals`, `cost`, `eval_s`, `candidate_wall_s`, `overhead_ratio`, `requires`.
5. **Isolated Legacy-SBC Helper (`run_isolated_markov_approximate()`):**
   - For `harness/screen.py --sbc` on legacy Markov lanes (`A0`–`A4`): spawns a confined `v2_ipc` worker (`sanitized_worker_env()`) that loads and wraps the legacy submission inside the child (NEVER importing it in the parent!), closing the `screen.py:137` in-parent import bug while keeping legacy `screen --lane A2 --sbc` working!

### 2.2 BridgeStan Target & Exact Reference Parity (`harness/v2_targets.py`, `harness/v2_eval.py`)
1. **`harness/stan_library.py` (minimal Pass 1 fix only):**
   - Replace hardcoded `MAKEFLAGS="-j4"` (line 45) with configurable `APIN_MAKE_JOBS` defaulting to `max(1, min(2, os.cpu_count() or 1))`. (Defer prebuilt `.so` discovery / offline packaging to Pass 4.)
2. **`StanTarget` in `harness/v2_targets.py` (new module):**
   - Loads `Model` from `models/manifest.json`, checks `model.data_file(fetch=False)` (or explicit `fetch` flag), checks `reference.path(model.name).is_file()`, checks `cost.weights_for(model.name)` exists in `models/costs.json`, builds/opens BridgeStan `.so` via `stan_library.build()`. Any missing data, missing reference, missing Stan cost entry, or build/load error raises **`real_gate.SetupError`** (NEVER a candidate verdict!).
   - Track `setup_wall_s` separately from `candidate_wall_s` and `scoring_wall_s`.
   - **Explicit `Counter` adapter & dual density conventions:**
     - Provide a clean sampling-target adapter passed to `Counter` implementing `param_unc_num()`, `log_density(theta, propto=False, jacobian=True)`, `log_density_gradient(theta, propto=False, jacobian=True)` (matching exact calls in `harness/logdensity.py:632`, explicitly passing `propto=False, jacobian=True` since BridgeStan defaults to `propto=True`!).
     - Provide `scoring_lp(unconstrained_draws)` calling BridgeStan with **`propto=True, jacobian=True`** on the **benchmark** model (exact match to CmdStan / `harness/reference.py:325`).
   - **Exact named constrained mapping (`constrain_draws(unconstrained_draws)`):**
     - Call `names = list(model.param_names(include_tp=True, include_gq=False))` once.
     - For each draw `theta`, call `vals = model.param_constrain(theta, include_tp=True, include_gq=False)` (identical flags!), zip `names` with `vals`, and assemble `{name: arr_of_len_N}` for all names needed by `ref.names` and `ref.constants`!
     - Any non-finite constrained value or non-finite scoring `lp__` produces a candidate failure (`ContractError` / `status = "error"`).
3. **One Unified Functional Definition Across `SummaryReference` & `DrawReference`:**
   - **`SummaryReference`:** Wraps `harness/reference.Reference` loaded via `reference.load(model_name)` (which also loads `models/reference/halves/<model>.json` when present). Computes `disputed_mask = gate.disputed(ref)` (shape `(len(ref.series), len(reference.FUNCTIONS))`).
   - **`DrawReference`:** Preserves chain boundaries via `draws_by_chain: dict[str, np.ndarray]` mapping each variable name to shape `(n_draws, n_chains)` (or explicit `(draws_per_chain, n_chains, d)` + `names` + optional `lp: (n_draws, n_chains)`), selects the exact same named constrained variables (`names`), and constructs its shared functional definitions using **`harness/reference.py::summarise()`** (same half-split correlation eigenvectors, same rounding, same `<=` cutoff tie convention, same `sqrt(p * (1 - p))` indicator SDs, same per-functional MCSEs, and same `gate.disputed()` half-agreement mask)!
     - *(Additional post-commitment seeded random projections on private draws are deferred to Pass 2 so Pass 1 parity is 100% exact on the shared scientific quantities!)*
   - **Weighted Functional Evaluator (shared by both loaders!):**
     - Given weighted draws `(constrained_dict, lp__, weights)` and a `Reference`:
       1. Check `ref.constants`: for every constant `name, expected` in `ref.constants.items()`, compute **`max(abs(values - expected))`** over all positive-weight draws (and verify all draws are finite), rejecting with candidate error if above `harness/gate.py:171`'s tolerance (`1e-6`, matching `gate.py`!).
       2. Standardize all series (`ref.names`, `proj.1..proj.K`, `lp__`) using `ref.loc`, `ref.scale`, `ref.directions`, and `ref.stats["loc"]` / `ref.stats["scale"]` (matching `Reference.standardise()` arithmetic!).
       3. For every series `i` and every `f_idx, fname` in `enumerate(reference.FUNCTIONS)` (`mean`, `square`, `below_q05`, `below_q95`):
          - Evaluate `f_vals = ref.functions(s, i)[f_idx]`.
          - **Reject non-finite derived functionals** (including overflow after `s * s` on a finite extreme draw!) as candidate error!
          - Compute weighted estimate `est = float(np.dot(weights, f_vals))`.
          - Let `ref_mean, ref_sd, ref_mcse` come from `ref.targets()`.
          - If `ref_sd == 0.0` (zero-SD functional): compare `abs(est - ref_mean)` directly against `harness/gate.py:198` tolerance before any division (never divide by zero!).
          - Otherwise record standardized error `(est - ref_mean) / ref_sd` and standardized reference MCSE `ref_mcse / ref_sd`, plus `disputed = bool(disputed_mask[i, f_idx])`.
     - **Exact Expected Functional Counts:**
       - `blr`: **52** named functionals.
       - `eight_schools_noncentered`: **84** named functionals.

### 2.3 Typed Diagnostic Report (`harness/v2_eval.py`)
1. **Pass 1 Diagnostic-Only State Machine (Astra Round-2 P0 #4):**
   - Trusted setup failure → raises `SetupError` (NO candidate verdict).
   - Worker/protocol/ABI/output/constant/nonfinite/budget/deadline failure on ANY replicate → `TargetEvalReport(status="error", ...)` and `V2EvalReport(outcome="invalid", ...)` — even at `R = 1`, preserving partial-run replicate diagnostics and failure reason!
   - Successful execution at ANY `R >= 1` → `TargetEvalReport(status="diagnostic_only", ...)` and `V2EvalReport(outcome="diagnostic_only", ...)`! Pass 1 does **NOT** declare gate passes, speedups, or floor violations (those are calibrated and enabled in Pass 2).
   - **Per-functional fields (unrounded arrays + summary dict):**
     - `functional_names: list[str]` (exact ordered list)
     - `replicate_errors: list[list[float]]` (`(R, J)` unrounded standardized errors)
     - `ref_mcse_sd: list[float]` (`(J,)` per-functional standardized reference MCSE)
     - `disputed: list[bool]` (`(J,)` per-functional `gate.disputed()` mask — never hides an error on another functional!)
     - `below_reference_resolution: list[bool]` (`(J,)` True when empirical MSE is at or below `2 * ref_mcse_sd[j]^2` — never clips `raw_mse - ref_var` at `1e-12`!)
     - `per_replicate`: list of `ReplicateRecord` with `rep_id`, `seed`, `requested_budget`, `n_draws`, `density_evals`, `gradient_evals`, `cost`, `candidate_wall_s`, `scoring_wall_s`, `overhead_ratio`, `max_abs_err_sd`, `worst_functional`.
     - Nullable `ess_eff: float | None`, `ess_eff_per_cost: float | None`, `speedup: float | None` (`None` in Pass 1 diagnostic mode or when below reference resolution).
2. **Existing Test Compatibility (`tests/test_v2_rebuild.py`):**
   - Keep `ApproxBudget` worker-visible fields cleanly `(max_draws, max_evaluations, max_seconds)` (never serialized with `r_grad` over IPC!).
   - Either keep a clearly marked legacy/internal compatibility helper for existing `tests/test_v2_rebuild.py` (`ReferenceTruth`, `evaluate_approximator`, `check_bias_floor`, `sample_overlapping_budget`, `check_sbc`) OR migrate those callers cleanly in `tests/test_v2_rebuild.py` and `v2_eval.py` so `uv run pytest -q` passes 100% with zero broken callers while all official CLI paths (`apin v2 eval-o`, `apin autoresearch screen --lane O`) take ONLY a submission file path and run strictly through `v2_ipc`!

### 2.4 Budget-Bounded Stan NUTS Port (`harness/stan_warmup.py` & `autoresearch/lanes/O/start.py`)
1. **Single Audited Source + Self-Contained Lane File:**
   - Extract the repository's Stan 2.37 diagonal windowed warmup + multinomial NUTS port from `harbor/references/stan_core.py` (documenting its short-warmup and gradient-caching port choices explicitly!) into `harness/stan_warmup.py`.
   - Mirror the exact same self-contained implementation (NumPy/SciPy/stdlib only, zero `harness.*` imports, passes `logdensity.check_imports()`) into `autoresearch/lanes/O/start.py` and `autoresearch/lanes/O/submission.py`, with a minimal `autoresearch/lanes/O/program.md`.
   - Add a **fixed-seed draw & parent-call-count parity test** verifying `harness/stan_warmup.py::stan_nuts_approximate` and `autoresearch/lanes/O/start.py::approximate` produce identical draws and identical oracle call counts!
2. **Implementable Stopping Rule (Astra Round-2 P0 #7 — Never Trips `BudgetExceeded` or Pads Draws):**
   - Maintain a local `calls_used` counter incremented BEFORE every oracle invocation (including initialization, origin check, step-size search, metric-update step-size re-search, and every leapfrog step!).
   - Bound initialization attempts (`max_init_evals = min(20, max_evals // 10)`) and every step-size search (`max_eps_evals = min(20, max_evals // 10)`).
   - Reserve an explicit sampling budget (`min_sampling_reserve = 8` evals, enough for at least 2 completed depth-1 trajectories) so warmup ALWAYS stops early enough to leave room for sampling!
   - Before starting **each** NUTS trajectory (during warmup AND sampling), compute remaining evals `rem` and pick `max_depth` BEFORE building the tree so the worst-case tree (`(2**max_depth) - 1` leapfrogs + 1 cached/initial eval if needed) CANNOT exceed `rem`:
     - If `rem < 2`, stop sampling cleanly immediately (do NOT start a trajectory that could overrun!).
     - Otherwise `max_depth = min(10, int(math.floor(math.log2(rem + 1))) )` (accounting for any extra endpoint/init evals so a single trajectory NEVER exceeds `rem`).
   - **Never** pad with repeated endpoint draws and **never** accept a partially built trajectory!
   - If `budget.max_evaluations` is too small to yield at least 2 completed draws (e.g., `max_evaluations = 5`), raise a clear `ValueError("budget too small to complete at least 2 NUTS draws")` (tested explicitly with a tight-budget trace!).

### 2.5 Real CLI Entry Points (`harness/cli.py`, `harness/screen.py`)
1. **`uv run apin autoresearch screen --lane O --submission <path> [--models blr,eight_schools_noncentered] [--reps 2] [--max-evals ...] [--max-draws ...] [--max-seconds ...]`:**
   - Dispatch `lane == "O"` **at the very start of `run_screen()`** (before `grade.load_check` / Markov replay!).
   - Acquire `queue.eval_slot` once.
   - Run isolated Track `O` diagnostic evaluation via `v2_ipc` + `v2_targets` + `v2_eval`.
   - Print structured human-readable summary showing per-model status (`diagnostic_only` / `error`), requested budget, replicate IDs, raw oracle counts, realized cost, separate setup / candidate / scoring times, max error in SDs, worst functional, and disputed functional count.
   - Exit codes: `0` = diagnostic completed cleanly, `1` = candidate error/invalid, `2` = `SetupError` (never a candidate verdict!).
2. **`uv run apin v2 eval-o --submission <path> --models blr,eight_schools_noncentered --reps 2 [--max-evals ...] [--max-draws ...] [--max-seconds ...] [--json-out <path>]`:**
   - Acquire `queue.eval_slot` once, run the exact same `v2_ipc` + `v2_targets` + `v2_eval` pipeline, optionally emit full JSON report, and enforce the same exit-code contract (`0` diagnostic ok / `1` candidate invalid / `2` `SetupError`).
3. **Keep legacy `apin run` / `apin score` unweighted contract explicit** (unchanged in Pass 1).

### 2.6 Pass 1 Verification Matrix (`tests/test_v2_pass1.py` + Real CLI Runs)
Opus MUST implement and run ALL of the following:
1. **Default pytest suite (`uv run pytest -q`):** 100% passing (zero regressions, including `test_frozen_scores_are_current` and `test_yardsticks_are_current` since `judge_digest()` is untouched!).
2. **Focused Pass 1 tests (`tests/test_v2_pass1.py`):**
   - **Worker & CLI Boundary:**
     - Secret env vars (`APIN_FLYWHEEL_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `T3_ACP_MCP_AUTHORIZATION`) stripped; single-thread BLAS pinned.
     - Strict sandbox activates before submission import; simulated strict unavailability raises `SetupError` (exit code 2 on CLI), and post-import submission exception CANNOT send `TAG_RESP_SETUP_ERR` or produce `SetupError`.
     - Pre-handshake oracle call rejected with **zero** target calls; duplicate `TAG_HANDSHAKE_READY` rejected.
     - Worker receives ONLY `(max_draws, max_evaluations, max_seconds)` — no `r_grad`.
     - `requires = []` (`density_only`) rejects gradient calls with `TAG_ERR_CAP`; `requires = ["hess"]` rejected in Pass 1.
     - Binary wire round-trip with valid weighted draws including `-inf` zero-weight draws normalizes `-inf` to `0.0`; `NaN` and `+inf` weights and all-`-inf` weights rejected (`ContractError`).
     - Oversize frame (`> 64 MiB`) rejected before payload allocation; malformed/truncated frame rejected.
     - Swallowed `BudgetExceeded` caught by sticky `counter.exceeded`.
     - True absolute monotonic deadline tested on: (a) partial-frame slow drip, (b) late final reply after deadline, (c) process-group cleanup when child leader exits after spawning a background grandchild!
     - Legacy `screen.py --sbc` runs in an isolated child worker (never imports submission in parent).
   - **Reference Parity, Disputed Halves & Budget Semantics:**
     - Exact ordered-list parity fixture (`SummaryReference` vs `DrawReference` built via `reference.summarise()` from chain-preserved draws on a transformed-parameter model): assert identical ordered `functional_names`, matching errors/SDs/MCSEs/dispute masks within `1e-6`, including nonuniform weights with `-inf`, an exact quantile cutoff tie (`v == q05`), and an independently hand-calculated weighted expectation!
     - Constant check catches a single bad row (even when weighted mean equals constant!); `sd_j == 0` direct tolerance comparison; non-finite derived functional (e.g., `s * s` overflow from `1e200` draw) rejected as candidate error!
     - `logmesquite_logvash` disputed-half test: confirms `beta.6 / below_q95` is flagged `disputed=True` AND confirms a dispute on one functional does NOT hide a failure/error on another functional!
     - Missing Stan cost in `models/costs.json` or missing data/reference raises `SetupError` (no candidate verdict).
     - `stan_warmup.py` vs `autoresearch/lanes/O/start.py` fixed-seed draw & parent-call-count parity test + tight-budget trace tests (completes cleanly without tripping `BudgetExceeded`, never pads draws, raises clean error when budget < 2 draws).
   - **Slow Real-BridgeStan Tests (`uv run pytest -q -m slow tests/test_v2_pass1.py`):**
     - Fixed-point BridgeStan density convention test on `eight_schools_noncentered` at `u = 0.1 * np.arange(10)` confirming sampling `propto=False, jacobian=True` (`-43.45652951593789`) differs from scoring `propto=True, jacobian=True` (`-3.501772750581639`), and confirming exact named functional counts (**52** on `blr`, **84** on `eight_schools_noncentered`).
     - End-to-end isolated `O/start.py` diagnostic run on `blr` and `eight_schools_noncentered`.
3. **Real CLI Smoke Runs (under the host evaluation lock, explicitly reported):**
   - `uv run apin v2 eval-o --submission autoresearch/lanes/O/start.py --models blr,eight_schools_noncentered --reps 2`
   - `uv run apin autoresearch screen --lane O --submission autoresearch/lanes/O/start.py`
   - Report exact measured setup/build time, per-replicate requested budget, raw oracle counts, realized cost, candidate wall time, scoring wall time, max functional error in SDs, and worst functional for both models (explicitly noting 2 diagnostic replicates measure plumbing and runtime, not panel pass rates!).

### 2.7 Required `gpt-6.2-sol` Reviews Before Handback (Mandatory for Opus!)
Before handing back to the coordinator, Opus MUST obtain independent read-only code reviews from **`gpt-6.2-sol`** (`delegate_task`, `target={"providerInstanceId": "codex", "model": "gpt-6.2-sol", "options": {"reasoningEffort": "high"}}`, `role="review"`, `isolation="shared"`) at these three checkpoints, fix every P0 finding raised by Sol, and include Sol's review thread links and finding dispositions in its final report:

| Checkpoint | Evidence Opus Gives `gpt-6.2-sol` | Acceptance Criterion |
|---|---|---|
| **1. Worker & CLI boundary** | Diff of `v2_ipc.py`, `screen.py`, `cli.py`, protocol state machine, and focused tests for pre-handshake calls, strict setup failure, malformed/partial frames, forbidden gradient, sticky overrun, and process-group cleanup | Zero target calls before authorization. Worker receives only its 3 budget fields. Both CLI paths preserve `SetupError` attribution & exit codes. Legacy `--sbc` stays isolated. |
| **2. Reference & budget semantics** | Diff of `v2_targets.py`, `v2_eval.py`, `stan_warmup.py`, `O/start.py`, both ordered functional lists, fixed-point BridgeStan values on `eight_schools_noncentered`, independently computed weighted parity fixture, dispute/zero-SD/overflow cases, and tight-budget traces | All 52 (`blr`) and 84 (`eight_schools_noncentered`) quantities accounted for. Both reference loaders agree on full ordered functional list. A dispute cannot hide another failure. Parent counts match completed baseline work, including init and warmup. |
| **3. Final handback on revised diff** | Full default `uv run pytest -q`, explicitly selected slow tests (`-m slow`), both direct CLI smoke outputs under the host lock, `git diff --stat` (confirming `judge_digest()` modules untouched and legacy frozen tests still green), and disposition of every earlier Sol finding | Sol can trace each reported measurement to its model, budget, and replicate. Both CLI commands finish with documented `diagnostic_only` outcome. Every P0 is closed against the final diff. |

---

## 3. PASS 2 SPECIFICATION (Current Active Assignment for Claude Opus 5.5 Medium)

> **Scope discipline for Opus (Pass 2 — Zero Backwards Compatibility):**
> - User explicitly authorized **zero backwards compatibility**. You may cleanly remove the old in-process `ReferenceTruth` / `evaluate_approximator` / `check_bias_floor` / `sample_overlapping_budget` legacy helpers from `harness/v2_eval.py` and migrate `tests/test_v2_rebuild.py` to the real Pass 2 isolated APIs!
> - **Still defer to Passes 3–4:** Do NOT build `C1`/`C2`/`C3` lanes yet (Pass 3), do NOT touch `harbor/` or `flywheel/` yet (Pass 4), and do NOT delete legacy `A0`–`A4` / `S2`–`S3` / `tracks.py` / `grade.py` yet (Pass 4, so existing tests stay green during Pass 2). Do NOT run `git commit` or `git push`.
> - **Bounded `gpt-6.2-sol` reviews (2 checkpoints + 1 final check — max 3 Sol rounds total!):** Fix every P0/P1 raised by Sol; do NOT spin into >3 open-ended rounds.

### 3.1 Shared Verifier-Owned Panel & Joint Budget Overlap (`harness/v2_panel.py` — New Module)
1. Define immutable `PanelSpec`:
   - `panel_version: str` (e.g. `"v2-panel-cal-1"`)
   - `panel_seed: int`
   - `required_models: tuple[str, ...]` (e.g. `("blr", "eight_schools_noncentered", "gp_regr", "garch11")`)
   - `reported_models: tuple[str, ...]` (e.g. `("eight_schools_centered",)`)
   - `reps: int`
   - `budget_strata: tuple[ApproxBudget, ...]` (e.g. 2 overlapping budget strata `"low"` and `"high"` shared across public & verifier panels — every replicate's `(max_draws, max_evaluations, max_seconds)` is drawn strictly from `(panel_version, panel_seed, model, rep)` so baseline and candidate get **identical** budgets, seeds, and functional lists!)
   - `bias_floor_models: tuple[str, ...]` (diagnostic `4B/B` models)
   - `sbc_datasets_per_family: int`
2. Add deterministic schedule helpers `replicate_schedule(panel, model) -> list[ReplicatePlan(rep_id, seed, stratum, budget)]` so every replicate is paired 1-to-1 between baseline and candidate, and **never** depends on `submission_id` or candidate source bytes.
3. Add a **validated exchangeable resampling fixture helper** (`build_resampled_blr_instance` or general exchangeable row-bootstrapper strictly allowlisted to exchangeable models — NEVER row-bootstrapping time-series `garch11`!).

### 3.2 Gated Decision Table, Resolution-Safe `ESS_eff` & Paired Bootstrap (`harness/v2_eval.py`)
1. **Gated Mode (`mode="gated"`, `reps >= 3`) alongside Diagnostic Mode (`mode="diagnostic"`, `reps >= 1`):**
   - For each positive-SD functional `j` across `R` replicates:
     - `m_j = mean(e_j)`, `se_emp_j = std(e_j, ddof=1) / sqrt(R)`, `mcse_j = spec.ref_mcse_sd[j]` (shared across replicates — **MUST NOT** be divided by `sqrt(R)`!).
     - Zero-variance safe: when `se_emp_j == 0.0`, `se_emp_j` contributes `0.0` cleanly with no `NaN`/divide-by-zero.
     - **Equivalence ("right") bound** (`alpha_right = 0.005` configurable):
       `upper_j = abs(m_j) + t.ppf(1 - alpha_right, df=R - 1) * se_emp_j + norm.ppf(1 - alpha_right) * mcse_j`.
       Passes iff `upper_j < tolerance_sd` (strict `< 0.10`; exact equality `0.10` is `unproven`, matching `harness/gate.py`). **Disputed functionals are included** in the right bound (never silently treated as passing).
     - **Multiplicity-adjusted failure ("wrong") bound** (`alpha_wrong = 0.01 / (2 * max(1, n_pos_non_disputed))`):
       `lower_j = abs(m_j) - (t.ppf(1 - alpha_wrong, df=R - 1) * se_emp_j + norm.ppf(1 - alpha_wrong) * mcse_j)`.
       Fails bias iff `lower_j > tolerance_sd` on any **non-disputed** functional (disputed functionals are excluded from the wrong bound, matching `harness/gate.py:226`).
     - **Strict precedence:** `error` > `failed_bias` > `unproven` > `passed_0.1sd_gate`. A dispute or `below_reference_resolution` on one functional NEVER hides a failure on another!
2. **Resolution-Safe `ESS_eff` (No `1e-12` → `10^12` Blowup):**
   - For each non-disputed positive-SD functional `j`, compute `raw_mse_j = mean(e_j^2)` and `floor_var_j = 2.0 * mcse_j^2`.
   - Set `below_reference_resolution[j] = (raw_mse_j <= floor_var_j)`.
   - Compute `capped_mse_j = max(raw_mse_j, floor_var_j)` and `ess_eff = 1.0 / max_j(capped_mse_j)` (strictly finite and bounded by reference resolution; report `resolution_limited = all_worst_below_floor`).
   - Compute `ess_eff_per_cost = ess_eff / mean_cost` and `ess_eff_per_s = ess_eff / mean_candidate_wall_s`.
3. **Budget-Stratified Bias Diagnostics & Diagnostic `4B/B` Audit:**
   - Record `stratum` on every `ReplicateRecord` and compute `per_stratum_diagnostics: dict[str, dict]` (`max_abs_mean_err_sd`, `worst_signed_mean_err_sd`, `worst_functional`) so opposite biases at small vs large budgets are surfaced explicitly!
   - Implement `run_diagnostic_bias_floor(target, submission, base_budget, high_budget, ...)` comparing the **same functional `j*` and same target** at `base_budget` vs `high_budget` (~4× cost), recording realized cost ratio `cost_high / cost_base` and `mse_high[j*] / mse_base[j*]`. Strictly **diagnostic** in Pass 2 (never rejects candidates until empirically calibrated).
4. **Paired Comparison & Within-Model Replicate-Block Bootstrap (`compare_paired_reports(baseline, candidate, ...)`):**
   - Validate strict pairing: identical `panel_version`, `panel_seed`, required model list, ordered `functional_names`, `reps`, and per-replicate `(seed, requested_budget)`.
   - Per-model ratios `r_m = cand.ess_eff_per_cost / base.ess_eff_per_cost` and `wall_r_m = cand.ess_eff_per_s / base.ess_eff_per_s`.
   - Aggregate `raw_speedup = exp(mean(log(r_m)))` across required models; check `CLASS_FLOOR = 0.50` (`floor_violated = any(r_m < 0.50)`).
   - **Paired within-model replicate-block bootstrap (`n_boot = 1000`, seeded deterministically):** for each bootstrap draw, independently resample `R` replicate indices with replacement *within each fixed required model* (using the SAME indices for baseline and candidate!), recompute `ESS_eff`, `mean_cost`, `r_m`, and geometric mean speedup → return `(ci_low, ci_high)` 95% CI.
   - Distinct `V2EvalReport.outcome ∈ {"passed", "floor_violation", "unproven", "failed_bias", "sbc_failed", "invalid", "diagnostic_only"}`, preserving `raw_speedup` separately from `effective_speedup` (`0.0` on `floor_violation` or any failure).

### 3.3 Data-Dependent Multi-Family Isolated SBC (`harness/v2_sbc.py` — New Module)
1. **3 Distinct Bayesian Prior-Simulated Families** (each returning `SBCTargetInstance(family, name, dim, theta_true, log_density, log_density_gradient, log_likelihood, log_prior)`):
   - **`CorrelatedLogisticSBC`**: randomized `dim ∈ [4, 10]`, `n_obs ∈ [40, 100]`, correlated design matrix `X`, `beta* ~ N(0, I)`, `y ~ Bernoulli(sigmoid(X beta*))`.
   - **`HierarchicalFunnelSBC`**: centered hierarchical normal funnel (`mu ~ N(0, 2^2)`, `log_tau ~ N(0, 0.8^2)`, `theta_j ~ N(mu, tau^2)`, `y_j ~ N(theta_j, sigma_j^2)`, randomized `J ∈ [5, 10]`).
   - **`StudentTRegressionSBC`**: heavy-tailed Student-t linear regression (`nu ∈ [2.5, 5.0]`, `beta ~ N(0, 1.5^2)`, `log_sigma ~ N(0, 0.5^2)`, correlated `X`, `n_obs ∈ [30, 80]`).
2. **Data-Dependent Test Quantities (Modrák et al. 2023 — Kills Prior-Only Cheats!):**
   - For every dataset `(theta*, y)` and returned posterior draws `(draws, weights)`:
     - `log_lik`: `log p(y | theta)` (data-dependent — catches prior-only samplers immediately!)
     - `log_joint`: `log p(theta, y)` (data-dependent joint target density)
     - `radius`: `||theta||_2` (dimension-invariant)
     - `coord0`, `coord_mean`, `coord_var` (dimension-invariant parameter summaries)
3. **Isolated Execution & Calibrated Finite-Sample Rank Checks:**
   - Every dataset runs inside `v2_ipc.run_isolated_approximate()` (strict confinement, parent `Counter`, sticky `counter.exceeded` checked after EVERY dataset, synthetic cost weights `{"r_grad": 2.0}`).
   - **Weighted draws (`log_weights` present):** compute Kish ESS `1 / sum(w^2)`; reject collapsed weights (`kish_ess < 16`); perform deterministic systematic importance resampling (SIR) to `M = min(128, max(16, int(floor(kish_ess))))` draws before computing randomized-tie ranks!
   - **Unweighted draws:** compute randomized-tie rank `r_i = count(q < q_true) + UniformInteger[0, count(q == q_true)]` normalized to `(r_i + U_i) / (M + 1)` with `U_i ~ Uniform(0, 1)`. *(Amended in Pass 2 after Sol checkpoint 1: a uniform position among the tied values is the exchangeable rank; `Binomial(ties, 0.5)` over-weights the middle positions.)*
   - Evaluate uniformity across datasets per `(family, quantity)` using Kolmogorov–Smirnov + rank-mean z-test with explicit Holm/Bonferroni multiplicity adjustment across families & quantities, returning a typed `SBCReport` (per-family & per-quantity p-values, worst quantity, failure reason, realized cost, wall time).

### 3.4 Self-Contained Control Approximators & Calibration Harness (`scripts/calibrate_v2_panel.py`, `harness/cli.py`)
1. Add clean self-contained control submissions (under `tests/controls/` or `examples/v2_controls/`, passing `logdensity.check_imports()`):
   - **`laplace_is.py`**: weighted Laplace approximation + Student-t Importance Sampling (`approximate() -> (draws, log_weights)`) — non-MCMC weighted positive control!
   - **`prior_only.py`**: draws directly from `N(0, I)` ignoring the oracle/data — negative control that MUST FAIL SBC (caught by `log_lik` / `log_joint`) and Stan gate!
   - **`biased_ula.py`**: fixed-step unadjusted Langevin (no MH correction) — biased negative control caught by gate / SBC / `4B/B` diagnostic!
2. Add `uv run apin v2 calibrate` (backed by `scripts/calibrate_v2_panel.py` / `harness/v2_panel.py`) to run an empirical calibration study on this 2-core host under the host lock:
   - Measure **independent baseline-vs-baseline** (`autoresearch/lanes/O/start.py` on matched panel designs across multiple independent panel seeds) on the 4 required public Stan models (`blr`, `eight_schools_noncentered`, `gp_regr`, `garch11`, plus `eight_schools_centered` reported) + 3-family SBC.
   - Measure `laplace_is.py`, `prior_only.py`, and `biased_ula.py` on SBC + fast real target (`blr`) to verify control detection rates with Wilson CIs.
   - Write measured findings (baseline pass rate, inconclusive rate, false-promotion rate at `1.20×`, false-floor rate at `0.50×`, control detection rates, and exact wall-clock timings on 2 cores) into **`docs/V2_CALIBRATION_REPORT.md`** with an explicit recommendation for official `R` and per-model budgets!

### 3.5 Pass 2 Verification & Bounded `gpt-6.2-sol` Reviews (Max 3 Rounds)
1. **Tests (`tests/test_v2_pass2.py` + updated `tests/test_v2_rebuild.py`):**
   - `uv run pytest -q` (100% passing).
   - Paired-panel invariance: identical seeds/budgets/functionals for baseline & candidate; mismatching panels raise `ValueError`.
   - Gated decision table tests: exact `0.10` boundary -> `unproven`; zero empirical variance (`se_emp == 0`); shared `ref_mcse` does NOT shrink with `sqrt(R)`; `disputed` excluded from wrong bound & included in right bound; resolution-safe `ESS_eff` never explodes to `10^12`; `floor_violation` preserves `raw_speedup` and sets `effective_speedup = 0.0`; budget-stratified bias catches opposite-sign strata; paired bootstrap CI is tighter than unpaired on matched replicates.
   - Data-dependent SBC tests: `O/start.py` (NUTS) passes 3-family SBC; `laplace_is.py` (weighted non-MCMC) passes SBC; **`prior_only.py` FAILS SBC specifically on data-dependent `log_lik` / `log_joint`**; `biased_ula.py` fails SBC/gate; collapsed importance weights (`kish_ess < 16`) rejected; sticky `counter.exceeded` caught inside SBC.
   - Real BridgeStan calibration smoke (`uv run apin v2 calibrate ...` writing `docs/V2_CALIBRATION_REPORT.md`).
2. **Bounded `gpt-6.2-sol` (`reasoningEffort: high`) Reviews:**
   - **Checkpoint 1:** Review `harness/v2_panel.py`, `harness/v2_eval.py` (gated decision table, resolution-safe `ESS_eff`, paired bootstrap, budget-stratified diagnostics), and `harness/v2_sbc.py` (3 families, data-dependent quantities, SIR weighted ranks, prior-only control). Fix all P0/P1s.
   - **Checkpoint 2 (Final):** Review the final diff, `pytest -q` + `-m slow` results, and `docs/V2_CALIBRATION_REPORT.md` measured numbers. Close any P0s and hand back!

---

## 4. PASS 3 SPECIFICATION (Current Active Assignment for Claude Opus 5.5 Medium)

> **Scope discipline for Opus (Pass 3 — Zero Backwards Compatibility for v2 Component Lanes):**
> - Build `C1`, `C2`, `C3` cleanly on top of `harness/v2_ipc.py` + `harness/ns.py` + `harness/v2_nuts.py` + `harness/stan_warmup.py` + `harness/v2_eval.py` + `harness/v2_sbc.py`!
> - Do **NOT** touch `harbor/`, `flywheel/`, `models/`, or `data/` yet (Pass 4), and do **NOT** delete legacy `A0`–`A4`/`S2`–`S3`/`tracks.py`/`grade.py`/`ipc.py` yet (Pass 4 handles the clean retirement sweep all at once!). Also keep the 7 legacy `judge_digest()` modules untouched in Pass 3 so all existing tests stay green until Pass 4 retires them cleanly.
> - Do **NOT** freeze official v2 denominators yet (only build and test the full release fingerprint module!).
> - Do **NOT** run `git commit` or `git push`.
> - **Bounded `gpt-6.2-sol` (`reasoningEffort: high`) reviews:** 2 structured checkpoints (max 3 total Sol rounds). Fix all P0/P1 findings and hand back!

### 4.1 Lane `C1` — Warmup & Preconditioning (`harness/v2_lanes.py`, `harness/v2_ipc.py`, `autoresearch/lanes/C1/`)
1. **Submission ABI (narrow seam, zero `harness.*` imports):**
   - Must define ONLY `adapt_metric(oracle, budget, rng) -> (metric_tuning, x0)` (and optional `requires = ["grad"]` or `[]`); forbid `approximate`, `adapt`, `transition`, `init_kernel`.
   - Supported `metric_tuning` schemas (revalidated strictly in parent!):
     - Diagonal: `{"eps": float, "inv_m": (d,)}`
     - Dense Cholesky: `{"eps": float, "inv_m_chol": (d, d)}` lower-triangular, positive diagonal
     - Low-rank + diagonal: `{"eps": float, "inv_m_diag": (d,), "low_rank_u": (d, k), "low_rank_eigs": (k,)}` with orthonormal columns `U^T U = I`
2. **Parent-Owned Execution (`run_isolated_c1` in `harness/v2_ipc.py` / `harness/v2_lanes.py`):**
   - Runs `adapt_metric()` in the confined `v2_ipc` child worker (`ns.py` + strict sandbox + sanitized env + absolute monotonic deadline) against parent `Counter` with an explicit warmup budget share (leaving room for parent sampling on the SAME `Counter`!).
   - Parent revalidates `metric_tuning` (schema, shapes, finiteness, positive diagonal / orthonormality, `eps` bounds), validates `x0` shape/finiteness, AND checks **`x0` provenance** (parent checks `x0` was evaluated cleanly or evaluates/charges finite `log_density_gradient(x0)` in parent on the SAME `Counter` so a submission cannot smuggle an unbilled or non-finite starting point!).
   - Parent then drives **trusted Stan 2.37 multinomial NUTS (`harness/v2_nuts.py::nuts_metric_transition`) directly in the parent process** on the **same `Counter`** (zero IPC overhead during sampling, all-in cost billed from call #1, using the same budget-safe `sampling_schedule` so NUTS never trips `max_evaluations` or pads draws!).
3. **Self-contained baseline:** `autoresearch/lanes/C1/{start.py, submission.py, program.md}` — standalone Stan 2.37 diagonal windowed warmup (`adapt_metric`) passing `logdensity.check_imports()`. Verify lane-local baseline parity (reasonable agreement & clean completion on `blr` + SBC).

### 4.2 Lane `C2` — Transition Kernel (`harness/v2_lanes.py`, `harness/v2_ipc.py`, `autoresearch/lanes/C2/`)
1. **Submission ABI (Zero-Oracle Initializer + Pure Markov Transition!):**
   - Must define ONLY:
     - `init_kernel(warmup_state, rng) -> (kernel_tuning, chain0, betas, aux_spec)` — **ZERO oracle calls** (no `oracle` argument is passed to `init_kernel`!).
     - `transition(tuning, chain, oracle, rng) -> next_chain`
   - Forbid `approximate`, `adapt`, `adapt_metric`, `adapt_transport`.
   - `warmup_state` provided by parent Stan windowed warmup (`harness/stan_warmup.py`):
     `{"x0": (d,), "eps": float, "inv_m": (d,), "mean": (d,), "sd": (d,), "window_closed": bool, "adapt_evals": int}`
     with explicit deterministic fallback when `window_mean is None` (`mean = x0.copy()`, `sd = np.sqrt(inv_m)`, `window_closed = False`).
   - Parent owns cold-position validation: cold walker(s) (`beta == 1.0`) MUST start at `warmup_state["x0"]` (parent enforces exact match `np.array_equal(cold_pos, x0)` or overwrites/rejects mismatch with `ContractError` so `init_kernel` cannot sneak in a shifted start!), validates legal `betas` and `aux_spec` (`none`, `standard_normal`, `unit_sphere`, `rademacher`, `uniform_01`, `dict`), and freezes `kernel_tuning` (SHA-256 digest checked across steps).
2. **Parent-Observed Step Boundary + Fresh-Process Bit-Exact Replay:**
   - Sampling uses a **parent-observed step boundary** over `v2_ipc` (`TAG_CMD_C2_INIT`, `TAG_CMD_C2_STEP`): for EVERY step `t`, parent sends `(step_seed, chain_state)` to the confined child, serves scalar oracle RPCs through parent `Counter`, validates returned `(position, aux)`, checks per-step position provenance & finiteness, and records parent-observed call counts.
   - Fresh-process unbilled **bit-exact replay** on `>= 10` random steps + a contiguous 5-step window in a brand-new confined worker verifies identical output `(position, aux)` AND identical per-step oracle call counts!
   - Do **NOT** add `TAG_CMD_RUN_CHAIN` batching in Pass 3 (keep parent-observed step boundary cleanly).
3. **Exact-Draw Global-Balance Invariance, Aux Stationarity & Dispersed-Start Mixing (Unit-Test Gate on `shapes.py` — NEVER Scored!):**
   - Add `check_c2_invariance(submission_path, ...)` in `harness/v2_lanes.py` running exact-draw global-balance invariance, declared `aux_spec` stationarity, and dispersed-start mixing on `harness/shapes.py` targets (`IllCondGaussian`, `NealsFunnel`, `Banana`, `StudentT`) through `v2_ipc`'s confined step worker — strictly pass/fail (NEVER produces a score or speedup!).
4. **Baselines & Positive/Negative Controls:**
   - `autoresearch/lanes/C2/{start.py, submission.py, program.md}` — standalone Stan 2.37 multinomial NUTS implementing `init_kernel(warmup_state, rng)` + `transition(tuning, chain, oracle, rng)`.
   - **Non-reversible positive control** (e.g. `examples/v2_controls/c2_nonreversible_ghmc.py` — persistent-momentum / Horowitz GHMC with declared `aux_spec = "standard_normal"` or non-reversible lifted kernel): MUST PASS `check_c2_invariance` (including `aux_spec` stationarity + replay) AND SBC!
   - **Broken kernel negative control** (e.g. unadjusted Langevin or wrong-sign momentum flip): MUST FAIL `check_c2_invariance`!

### 4.3 Lane `C3` — Nonlinear Transport (`harness/v2_lanes.py`, `harness/v2_ipc.py`, `harness/v2_nuts.py`, `autoresearch/lanes/C3/`)
1. **Submission ABI (narrow diffeomorphic transport seam, zero `harness.*` imports):**
   - Must define ONLY `adapt_transport(oracle, budget, rng) -> (transport_tuning, z0)`, `forward(tuning, z) -> (theta, log_abs_det_J)`, `pullback_grad(tuning, z, grad_theta) -> grad_z`, `inverse(tuning, theta) -> z`.
   - Forbid `approximate`, `adapt`, `transition`, `adapt_metric`, `init_kernel`.
2. **Explicit Worker Transform RPCs & Parent-Owned NUTS + Stratified Probes:**
   - Phase 1 (isolated child): runs `adapt_transport(oracle, adapt_budget, rng)` against parent `Counter`, returns frozen `transport_tuning` + `z0` (explicitly in latent **`z`** space!).
   - Phase 2 (separate post-adaptation confined worker holding ONLY frozen `transport_tuning` — NO oracle access!): exposes explicit binary/framed RPCs:
     - `TAG_CMD_C3_FORWARD`: `z -> (theta, log_abs_det_J)`
     - `TAG_CMD_C3_INVERSE`: `theta -> z`
     - `TAG_CMD_C3_PULLBACK_GRAD`: `(z, grad_theta) -> grad_z`
   - **Fix `harness/v2_nuts.py::validate_transport_randomized` (Astra P0 #10!):**
     - Enforce `n_probes >= 32` strictly (reject `< 32`!).
     - Explicitly distinguish `extra_z_points` (latent `z` states, such as accepted chain states!) vs `extra_theta_points` (target `theta` states, converted via `inverse`), fixing the `z`/`theta` mismatch!
     - **Stratify full finite-difference determinant checks across bulk, tails, AND visited chain states** (fixing the `d > 12` bug where all 8 determinant checks came only from bulk!).
     - Explicitly reject ANY nonfinite finite-difference operand (`theta_plus`, `theta_minus`, `ldj`, `z_back`, `grad_z`) with `ContractError`.
   - Parent owns ALL probe selection (hidden RNG), finite differences, Jacobian/log-det/pullback checks, pre-sampling probes (`>= 32` bulk + tail), trusted latent NUTS transitions (`v2_nuts.make_nuts_transport_transition` calling worker RPCs on the SAME parent `Counter`), and post-sampling visited-state probes on accepted `z` states!
3. **Self-contained baseline & negative control:**
   - `autoresearch/lanes/C3/{start.py, submission.py, program.md}` — standalone Stan 2.37 diagonal affine whitening transport (`adapt_transport`, `forward`, `pullback_grad`, `inverse`).
   - **Local-defect transport negative control** (correct near origin/first 3 points, wrong `log_abs_det_J` in tail or visited region): MUST BE REJECTED by parent-owned stratified `>= 32`-probe validation!

### 4.4 Fresh-Data Parity, Unified CLI & Full Release Fingerprint (`harness/v2_fingerprint.py`, `harness/v2_eval.py`, `harness/v2_sbc.py`, `harness/cli.py`)
1. **Fresh-Data Parity for Component Lanes:**
   - Extend `v2_eval.evaluate_lane_v2(lane, submission, ...)` and `v2_sbc.run_sbc(..., lane=lane)` so `O`, `C1`, `C2`, `C3` all run through the **exact same real-posterior panel AND 3-family data-dependent SBC**! (Every component lane earning posterior frontier credit passes the exact same fresh-data checks as Track `O`!)
   - Wire `uv run apin v2 eval --lane <O|C1|C2|C3> --submission <path> ...` and `uv run apin autoresearch screen --lane <O|C1|C2|C3> --submission <path>` cleanly.
2. **Full v2 Release Fingerprint (`harness/v2_fingerprint.py` — New Module):**
   - Compute deterministic `release_fingerprint(...) -> dict` (and compact SHA-256 hex digest) covering EVERY real dependency of pass/fail BEFORE any official v2 freeze (Pass 4):
     - All v2 evaluator & lane code modules (`v2_ipc`, `ns`, `worker_env`, `sandbox`, `stan_warmup`, `v2_nuts`, `v2_targets`, `v2_panel`, `v2_eval`, `v2_sbc`, `v2_lanes`, `v2_fingerprint`, `reference`, `gate`, `cost`, `shapes`, `invariance`),
     - Reference summaries + halves hashes (`models/reference/<m>.json` & `models/reference/halves/<m>.json`),
     - Target `.stan`, data file, and `models/costs.json` hashes,
     - BridgeStan version / library identity,
     - `PanelSpec` (`panel_version`, `panel_seed`, split, required/reported models, reps, budget curves/strata, SBC settings),
     - Baseline `start.py` SHA-256,
     - `numpy` & `scipy` versions,
     - Explicitly keeping **machine-specific wall-time baselines separate** from the score/pass-fail release fingerprint!

### 4.5 Pass 3 Verification & Bounded `gpt-6.2-sol` Reviews (Max 3 Rounds)
1. **Tests (`tests/test_v2_pass3.py`):**
   - `C1`: ABI rejection (forbids `transition`/`approximate`), parent metric validation (diag, dense Cholesky, low-rank+diag, non-orthonormal rejection, `x0` provenance/finiteness), parent NUTS execution on same `Counter`, baseline parity vs `O/start.py` on synthetic target & SBC.
   - `C2`: zero-oracle `init_kernel(warmup_state, rng)` (including `window_mean=None` fallback!), cold-position `x0` ownership enforcement, parent-observed step boundary + fresh-process bit-exact replay (positions, aux, call counts), `check_c2_invariance` passing on `C2/start.py` AND on non-reversible GHMC positive control, failing on broken kernel negative control, and SBC passing on `C2/start.py`.
   - `C3`: explicit `FORWARD`/`INVERSE`/`PULLBACK_GRAD` worker RPCs on frozen tuning (zero oracle access in Phase 2), parent-owned stratified `>= 32`-probe validator catching a local tail/visited-state Jacobian defect (`d > 12` stratified determinant test + nonfinite FD operand rejection + `extra_z_points` vs `extra_theta_points` test), and `C3/start.py` passing synthetic target + SBC.
   - `v2_fingerprint`: changing any target `.stan`, data, reference, half, cost price, panel seed, baseline source, or v2 module changes the release fingerprint; changing machine/wall-time metadata does NOT change it!
   - Slow tests (`@pytest.mark.slow`): real BridgeStan `blr` diagnostic run for `C1/start.py`, `C2/start.py`, and `C3/start.py` via `apin v2 eval --lane <L>`.
   - Full regression check: `uv run pytest -q tests/test_v2_pass1.py tests/test_v2_pass2.py tests/test_v2_pass3.py tests/test_v2_rebuild.py tests/test_harbor_scoring.py`.
2. **Bounded `gpt-6.2-sol` (`reasoningEffort: high`) Reviews (2 Checkpoints, max 3 rounds):**
   - **Checkpoint 1:** Review `C1`/`C2`/`C3` IPC seams (`v2_ipc.py`, `v2_lanes.py`, `v2_nuts.py`), zero-oracle `C2` init + replay, `C3` parent-owned stratified probes, and `v2_fingerprint.py`. Fix all P0/P1 findings.
   - **Checkpoint 2 (Final):** Review final diff, test results (`pytest -q` + `-m slow`), and real CLI outputs for `C1`/`C2`/`C3`. Close any P0s and hand back!

---

## 5. PASS 4A SPECIFICATION — Clean-Slate Flywheel v2 (Current Active Assignment for Claude Opus 5.5 Medium)

> **Scope discipline for Opus (Pass 4A — Zero Backwards Compatibility for v1 Frontiers/Scores):**
> - Focus strictly on **Flywheel v2** (`flywheel/`, `autoresearch/real_gate.json`, `harness/real_gate.py`, `harness/flywheel.py`, `scripts/verify_flywheel_deploy.py`) and their test suites!
> - Do **NOT** delete legacy `A0`–`A4`/`S2`–`S3`/`tracks.py`/`grade.py`/`harbor/tasks/a0..a4` yet (that is Pass 4B right after 4A). Do **NOT** modify `models/` or `data/`. Do **NOT** run `git commit` or `git push`.
> - **Bounded `gpt-6.2-sol` (`reasoningEffort: high`) reviews:** 2 structured checkpoints (max 3 rounds total). Fix all P0/P1 findings and hand back!

### 5.1 Flywheel D1 Migration `flywheel/migrations/0007_v2_lanes.sql`
Applies cleanly on top of `0001`–`0006` (both on fresh DBs and existing deployed DBs with legacy `A0`–`A4`/`S2`–`S3` rows):
1. **Explicit Release-Owned Active Yardstick per v2 Lane (`lane_stats` & `nodes`):**
   - Add columns to `nodes`:
     - `claimed_speedup REAL` (optional client scheduling hint; NEVER moves frontier or sets review bar!)
     - `verified_speedup REAL` (written ONLY by independent verifier `POST /api/verify/:id/result` or maintainer `/api/admin/nodes/:id/verify`!)
     - `eval_digest TEXT` (verifier's `v2_fingerprint` / `judge_digest` string)
     - `panel_version TEXT` (verifier's `PanelSpec.panel_version`)
     - `sbc_passed INTEGER` (`0` / `1` / NULL)
     - `invariance_passed INTEGER` (`0` / `1` / NULL — required for `C2`, optional/NULL for others)
   - Keep `speedup` synchronized cleanly or deprecated in favor of `verified_speedup` (cleanest D1 approach: `verified_speedup` is the canonical frontier/chart/step-walk column; client `POST /api/nodes` writes ONLY `claimed_speedup` and leaves `verified_speedup = NULL`, `real_gate = NULL`, `sbc_passed = NULL`, `invariance_passed = NULL`, `frontier_step = 0`!).
   - **Fix the Astra `lane_stats.yardstick = NULL` queue deadlock:**
     - Seed `lane_stats` with explicit release-owned active yardsticks for v2 algorithm lanes (`O`, `C1`, `C2`, `C3` — e.g., `yardstick = 'v2-real-sbc-v1'` or `lane_stats.active_yardstick` set by release config/migration so the very first source-bearing v2 trial — EVEN when `claimed_speedup IS NULL` and `verified_speedup IS NULL`! — is immediately eligible for `POST /api/verify/claim`!).
   - **Archive legacy v1 lanes & exclude non-posterior lanes from frontier/queue:**
     - Zero out all legacy `frontier_step = 0` for `A0`–`A4`, `S2`, `S3` and exclude retired lanes (`A0`–`A4`, `S2`, `S3`) from `POST /api/verify/claim`!
     - Keep `S` (`S.engine` / `S.rewind`) strictly outside the posterior-gate frontier (different units/acceptance rules!).
2. **Exact Verifier-Owned Frontier Eligibility & Step Walk:**
   - Posterior frontier lanes: `('O', 'C1', 'C2', 'C3')` (`V2_ALGO_LANES`).
   - Step-eligible predicate (`sqlStepEligible`):
     - `lane IN ('O', 'C1', 'C2', 'C3')`
     - `yardstick IS NOT NULL` (matches lane's active release yardstick)
     - `state NOT IN ('retracted', 'disputed')`
     - `(verified = 1 OR state = 'replicated')` — **fixes Astra's P0 #12 where an independent verifier pass (`state='replicated', verified=0`) was previously excluded!**
     - `verified_speedup IS NOT NULL AND verified_speedup > 0`
     - `real_gate = 'v2-real-sbc-v1' AND real_stan_total = 4 AND real_stan_passed = 4` (matching `REAL_GATE` in `flywheel/src/index.ts` and `autoresearch/real_gate.json`!)
     - `sbc_passed = 1` (fresh-data SBC required across ALL posterior-frontier lanes `O`, `C1`, `C2`, `C3`!)
     - `(lane != 'C2' OR invariance_passed = 1)`
   - **First step relative to `1.0×` baseline:** The step walk starts with bar `1.0` (`verified_speedup >= 1.0 * 1.199999999999` — i.e., a candidate must beat the `1.0×` Stan NUTS baseline by at least `STEP_MARGIN = 1.20×` to claim the very first frontier step, and each subsequent step must beat the previous step by `STEP_FACTOR = 1.199999999999`!).
3. **Complete SQL Trigger, Index & Backfill Rewrite:**
   - Rewrite `nodes_steps_dirty_ai`, `nodes_steps_dirty_au`, `nodes_steps_dirty_ad`, `idx_nodes_eligible` (partial index predicate MUST match every forced `INDEXED BY idx_nodes_eligible` query!), `idx_nodes_steps`, `stepSelfStmt`, `SQL_SETTLE_YARDSTICK`, `SQL_SETTLE_STEPS`, the reviewed-best query, and the `BACKFILL` block together!
   - Update `flywheel/seed_from_apin.py` to read `0007_v2_lanes.sql` instead of `0006_real_gate.sql`.

### 5.2 Flywheel Worker (`flywheel/src/index.ts`) & Web UI (`flywheel/public/`)
1. **`flywheel/src/index.ts`:**
   - Update `REAL_GATE = { id: "v2-real-sbc-v1", required: 4, requiredModels: ["blr", "eight_schools_noncentered", "gp_regr", "garch11"], maxModels: 20, algoLanes: ["O", "C1", "C2", "C3"], allLanes: ["O", "C1", "C2", "C3", "S"] } as const`.
   - **`POST /api/nodes`:** Accept source-bearing v2 trials on `O`, `C1`, `C2`, `C3`, `S` with optional `claimed_speedup` (may be omitted/null!). Authors CANNOT set `verified_speedup`, `eval_digest`, `panel_version`, `sbc_passed`, `invariance_passed`, `real_gate`, or `real_gate_by` (ignored/rejected for non-admin).
   - **`POST /api/verify/claim` & `POST /api/verify/:id/result` (Actual Lease Protocol!):**
     - Queue admits source-bearing unverified trials on active v2 algorithm lanes (`O`, `C1`, `C2`, `C3`) matching the lane's active release yardstick — even when `claimed_speedup IS NULL`! Order by `claimed_speedup DESC NULLS LAST, created_at ASC` (scheduling hint only).
     - `POST /api/verify/:id/result` (lease-guarded transaction, independent verifier `handle !== node.author` unless admin): validates `verified_speedup`, `eval_digest`, `panel_version`, `real_gate`, `real_stan_passed`, `real_stan_total`, exact `real_models_passed` membership matching `REAL_GATE.requiredModels` when passing, `sbc_passed`, `invariance_passed`, bound to the trial's current `source_sha256`, `lane`, and `yardstick` in the same lease-guarded transaction! Keep full per-functional reports outside the 8 KiB `metrics` cap (store compact summary metrics only).
     - Clearing rule: source replacement, lane change, invalidation, or verifier purge clears `verified_speedup`, `eval_digest`, `panel_version`, `sbc_passed`, `invariance_passed`, `real_gate`, `real_gate_by` and recomputes frontier steps atomically!
   - **`/api/health`:** Expose `real_gate: "v2-real-sbc-v1"`, `real_gate_required: 4`, `step_margin: 1.2`, `verifier_owned_scoring: true`, `v2_lanes: ["O", "C1", "C2", "C3", "S"]`, `v2_algo_lanes: ["O", "C1", "C2", "C3"]`.
   - **`/api/overview`, `/api/frontier`, `/api/lanes/:lane/chart`:** Serve `verified_speedup` as the official chart/frontier number alongside optional `claimed_speedup`; default overview displays v2 lanes (`O`, `C1`, `C2`, `C3`, `S`).
2. **Web UI (`flywheel/public/assets/{site.js, site.css, lanes.js, autoresearch.js, benchmark.js}`, `flywheel/public/lanes/index.html`):**
   - Replace `LANES` with `O`, `C1`, `C2`, `C3`, `S` (matching CSS swatch vars `--lane-O`, `--lane-C1`, `--lane-C2`, `--lane-C3`, `--lane-S`).
   - Remove legacy `TRACKS` (`L1`–`L5`) table; update `BENCH_TASK` to `{ O: "o-open-inference", C1: "c1-warmup-preconditioning", C2: "c2-transition-kernel", C3: "c3-nonlinear-transport" }`.
   - Display `verified_speedup` cleanly in trial ledgers, charts, and frontier badges (showing unverified trials as pending verification rather than pretending `claimed_speedup` is official).

### 5.3 Python Flywheel Client, Real Gate Config & Deploy Canary
1. **`autoresearch/real_gate.json`:** Update `id` to `"v2-real-sbc-v1"`, `required` to `["blr", "eight_schools_noncentered", "gp_regr", "garch11"]`, `reported` to `["eight_schools_centered"]`, `sbc_required: true`, `c2_invariance_required: true`, matching `REAL_GATE` in `flywheel/src/index.ts`!
2. **`harness/real_gate.py`:** Update `load()` to parse and preserve v2 fields (`sbc_required`, `c2_invariance_required`, `required`, `reported`, `reps`), update `flywheel_fields()` to emit `verified_speedup`, `eval_digest`, `panel_version`, `real_gate`, `real_stan_passed`, `real_stan_total`, `real_models_passed`, `sbc_passed`, `invariance_passed`.
3. **`harness/flywheel.py`:** Post `claimed_speedup` (not authoritative `verified_speedup`) on trial creation; post verifier-owned fields (`verified_speedup`, `eval_digest`, `panel_version`, `real_gate`, `sbc_passed`, `invariance_passed`) on `post_verify_result()`.
4. **`scripts/verify_flywheel_deploy.py`:** Assert `/api/health` exposes `real_gate == "v2-real-sbc-v1"`, `real_gate_required == 4`, `verifier_owned_scoring == true`, and `v2_lanes == ["O", "C1", "C2", "C3", "S"]`.

### 5.4 Pass 4A Verification & Bounded `gpt-6.2-sol` Reviews (Max 3 Rounds)
1. **Flywheel Node Tests (`cd flywheel && node --test tests/worker.test.mjs tests/scale.test.mjs`):**
   - Update migration reader from `0006_real_gate.sql` → `0007_v2_lanes.sql` in both `worker.test.mjs` and `scale.test.mjs`.
   - Assert incremental `frontier_step` flags and `lane_stats` counters match a fresh `BACKFILL` after:
     - First v2 trial posted with **no `claimed_speedup`** admitted to `/api/verify/claim` and promoted by an independent verifier (`state='replicated'`),
     - Author attempting to spoof `verified_speedup` / `real_gate` / `sbc_passed` (ignored/rejected!),
     - Trial failing SBC (`sbc_passed = 0`) or `C2` failing invariance (`invariance_passed = 0`) or missing one required model (cannot become a frontier step!),
     - Trial below `1.20×` baseline (`verified_speedup = 1.19`) cannot claim first step; `verified_speedup = 1.20` claims first step; subsequent step needs `>= 1.20×` previous step,
     - Backdated maintainer insert, score change, deletion, retraction, source replacement under active lease, and verifier purge (clearing all verdicts that verifier posted!),
     - Legacy `A0`–`A4` / `S2`–`S3` rows zeroed by `0007` and excluded from `/api/verify/claim`, and `S` lane excluded from posterior frontier!
2. **Python Tests:** `uv run pytest -q tests/test_flywheel_research.py tests/test_real_gate.py tests/test_v2_pass1.py tests/test_v2_pass2.py tests/test_v2_pass3.py` all passing!
3. **Bounded `gpt-6.2-sol` (`reasoningEffort: high`) Reviews (2 Checkpoints, max 3 rounds):**
   - **Checkpoint 1:** Review `0007_v2_lanes.sql` (triggers, partial indexes vs `INDEXED BY`, backfill, queue admission without client claim, `state='replicated'` step eligibility), `flywheel/src/index.ts`, and `harness/flywheel.py`. Fix all P0/P1s.
   - **Checkpoint 2 (Final):** Review final diff, `worker.test.mjs` + `scale.test.mjs` + Python test outputs, and UI assets. Close any P0s and hand back!

---

## 6. PASS 4B BLUEPRINT — Clean-Slate Offline Harbor v2, Lane `S`, Legacy Deletion & Docs (Final Pass)
- Offline prebuilt `.so` resolution in `harness/stan_library.py` (from actual callers, bypassing `tree()` Makefile check) + `scripts/build_harbor_base.py` explicit public asset staging (respecting `data/SOURCES.md`; zero fetch-only datasets or private draws under `models/`).
- Replace `harbor/tasks/{a0..a4}` with `o-open-inference`, `c1-warmup-preconditioning`, `c2-transition-kernel`, `c3-nonlinear-transport`; rewrite `harbor/verify.py` + `scripts/sync_harbor_tests.py` + `scripts/freeze_harbor_references.py` on `v2_eval` + `v2_lanes` + `v2_sbc` + `v2_fingerprint`; pass cold offline Harbor verifier smoke with networking disabled.
- Migrate `S2` + `S3` → `autoresearch/lanes/S/{engine,rewind}` (`harness/rewind.py` -> `S/rewind/tasks.json`), move `machine_fingerprint()` out of `tracks.py`, wire `harness/autoresearch.py` (`evaluate_lane_trial`, `rerun_for_verification`) and `harness/cli.py` (`_ar_verify_next`) strictly to v2 lanes (`O`, `C1`, `C2`, `C3`, `S`), update `autoresearch/task_catalog.json` and `scripts/choose_research_task.py`.
- Delete retired v1 code outright: `autoresearch/lanes/{A0..A4,S2,S3}`, `harbor/tasks/{a0..a4}`, `harness/tracks.py`, `harness/grade.py`, legacy `harness/ipc.py`, and obsolete v1-only tests.
- Update `AGENTS.md`, `README.md`, `BENCH.md`, `PROTOCOL.md`, `auto-research.md`, `autoresearch/RULINGS.md` (`R-001`, `R-006`–`R-009`), `join.txt`, and `flywheel/public/join.txt` (byte-identical!).
