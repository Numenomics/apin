"""v2 Paradigm-Neutral, Anti-Goodhart Posterior Approximator Evaluator (Track O).

Official Track O path (Pass 1, diagnostic only): `evaluate_track_o()` at the end of this file
runs a submission file through the confined worker (`harness/v2_ipc.py`) on Stan targets
(`harness/v2_targets.py`) and scores it against `SummaryReference` / `DrawReference`
functionals. It reports `diagnostic_only`, `error` / `invalid`, or raises SetupError.

The in-process helpers below (`ReferenceTruth`, `evaluate_approximator`, `check_bias_floor`,
`sample_overlapping_budget`, and `check_sbc` without a `runner`) are legacy/internal helpers
for synthetic fixtures and tests, not official paths. The design notes that follow describe them.

Implements the Architecture Council (Neon / Fable / Astra) v2 evaluation core:
  1. Unified `approximate(oracle, budget, rng) -> (draws[N, d], log_weights[N] | None)` ABI
     supporting MCMC, SMC, VI+IS, Laplace+IS, normalizing flows, PDMPs, and nested sampling
     on the exact same footing. Legacy `adapt()` / `transition()` Markov submissions are
     wrapped automatically via `wrap_markov_submission()`.
  2. Zero reliance on self-reported diagnostics (`R-hat`, `ess_mean`). Accuracy and
     effective sample size (`ESS_eff = 1 / max_j MSE_j`) are measured strictly across
     independent replicates against reference/exact expectations + hidden post-commitment
     random projections.
  3. Replicate intersection-union gate (0.1-SD tolerance using empirical between-replicate SE),
     bias-floor scaling audit (`MSE(4B) / MSE(B)` catches biased approximators like ULA or
     mean-field VI that plateau above 0.05 SD), and all-in cost billing from call #1.
  4. Simulation-Based Calibration (SBC) on fresh prior-simulated Bayesian posteriors
     (hierarchical normal-variance and correlated Bayesian logistic/linear regressions with
     randomized design matrices and sample sizes) — unlimited fresh posteriors with no
     closed-form shape classifier or memorizable `posteriordb` lookup table.

Claim wording: passing the replicate gate means "passed the 0.1-SD replicate gate at this
budget", never "is correct", "exact", "unbiased", or "proven".
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import logsumexp, ndtri
from scipy.stats import kstest

from . import cost as cost_mod
from . import logdensity
from .logdensity import Budget, BudgetExceeded, Chain, ContractError, Counter, Oracle
from .real_gate import SetupError
from .v2_ipc import wrap_markov_submission  # noqa: F401  (lives with the worker that runs it)


@dataclass(frozen=True)
class ApproxBudget:
    """Budget passed to `approximate(oracle, budget, rng)`: exactly the three fields a worker sees.

    Cost weights are never part of it; the parent prices a run with `cost.compute_cost()`."""

    max_draws: int
    max_evaluations: int
    max_seconds: float


# Explicit cost weights for synthetic fixtures (shapes, prior-simulated SBC targets) only. A Stan
# target is priced with cost.weights_for(model); a missing Stan price is a SetupError.
SYNTHETIC_COST_WEIGHTS: dict[str, float] = {"r_grad": 2.0}


@dataclass
class ReferenceTruth:
    """Reference expectations and standard deviations for paradigm-neutral scoring.

    If `draws` (`(M, dim)`) is provided (sealed thinned reference draws), hidden random
    projections are generated *after* the submission digest is committed so moment-matchers
    cannot game a static projection list.
    """

    dim: int
    draws: np.ndarray  # (M, dim) reference draws in unconstrained space
    lp: np.ndarray | None = None  # (M,) exact or BridgeStan log-density at `draws`
    mcse_scale: float = 0.01  # conservative reference MCSE in SD units if exact draws are finite


@dataclass
class ReplicateGateResult:
    passed: bool
    status: str  # "passed_0.1sd_gate", "failed_bias", "unproven", "error", "overhead_exceeded"
    ess_eff: float
    max_mse: float
    max_rmse_sd: float
    worst_functional: str
    mean_cost: float
    ess_eff_per_cost: float
    mean_wall_s: float
    mean_overhead_ratio: float
    n_replicates: int
    reason: str = ""
    per_functional: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class BiasFloorResult:
    passed: bool
    status: str  # "consistent_with_zero_bias", "approximate_bias_floor", "inconclusive"
    mse_b: float
    mse_4b: float
    ratio_4b_to_b: float
    rmse_4b_sd: float
    estimated_floor_sd: float
    reason: str = ""


@dataclass
class SBCResult:
    passed: bool
    n_datasets: int  # requested
    n_params_checked: int
    min_ks_p: float | None  # None: never computed (a dataset failed first)
    max_rank_z: float | None
    z_threshold: float | None
    mean_cost: float | None  # over the datasets that completed; None if none did
    reason: str = ""
    n_completed: int | None = None  # datasets that completed (= n_datasets when all did)


# ---------------------------------------------------------------------------
# Normalized weighted draw helpers
# ---------------------------------------------------------------------------

def normalize_weighted_draws(
    raw: Any,
    dim: int,
    max_draws: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate `(draws, log_weights)` returned by `approximate()` and return `(draws[N, d], weights[N])`."""
    if isinstance(raw, tuple) and len(raw) == 2:
        draws_raw, lw_raw = raw
    else:
        draws_raw, lw_raw = raw, None

    draws = np.asarray(draws_raw, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != dim:
        raise ContractError(f"draws must have shape (N, {dim}), got {draws.shape}")
    n = draws.shape[0]
    if n < 2 or n > max_draws:
        raise ContractError(f"draw count N={n} outside [2, {max_draws}]")
    if not np.all(np.isfinite(draws)):
        raise ContractError("draws contain non-finite values")

    if lw_raw is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        lw = np.asarray(lw_raw, dtype=np.float64)
        if lw.shape != (n,):
            raise ContractError(f"log_weights must have shape ({n},), got {lw.shape}")
        if np.any(np.isnan(lw)):
            raise ContractError("log_weights contain NaN")
        if np.any(lw == math.inf):
            raise ContractError("log_weights contain +inf")
        # -inf is an exact zero weight; at least one entry must be finite.
        if not np.any(np.isfinite(lw)):
            raise ContractError("log_weights are all -inf")
        finite_mask = np.isfinite(lw)
        lse = float(logsumexp(lw[finite_mask]))
        w = np.zeros(n, dtype=np.float64)
        w[finite_mask] = np.exp(lw[finite_mask] - lse)
        s = float(np.sum(w))
        if not math.isfinite(s) or s <= 0.0:
            raise ContractError("normalized weights collapsed to zero")
        w /= s
    return draws, w


# ---------------------------------------------------------------------------
# Hidden post-commitment functionals & replicate gate
# ---------------------------------------------------------------------------

def _build_functionals(
    ref: ReferenceTruth,
    *,
    hidden_seed: int,
    submission_id: str,
    n_random_proj: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, Callable[[np.ndarray, np.ndarray | None], np.ndarray], float, float]]]:
    """Build standardized coordinate, hidden-projection, and lp__ test functionals."""
    ref_draws = np.asarray(ref.draws, dtype=np.float64)
    mu = np.mean(ref_draws, axis=0)
    sd = np.std(ref_draws, axis=0, ddof=1)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z_ref = (ref_draws - mu[None, :]) / sd[None, :]

    # Commit-then-reveal random unit directions bound to (hidden_seed, submission_id)
    seed_hash = hashlib.sha256(f"{hidden_seed}:{submission_id}".encode("utf-8")).digest()
    prng = np.random.default_rng(int.from_bytes(seed_hash[:8], "little"))
    proj_raw = prng.standard_normal((n_random_proj, ref.dim))
    proj_norms = np.linalg.norm(proj_raw, axis=1, keepdims=True)
    proj_dirs = proj_raw / np.where(proj_norms > 0.0, proj_norms, 1.0)

    # Also choose random quantile levels in [0.05, 0.20] and [0.80, 0.95] post-commitment
    q_lo_level = float(prng.uniform(0.05, 0.15))
    q_hi_level = float(prng.uniform(0.85, 0.95))

    series_specs: list[tuple[str, Callable[[np.ndarray, np.ndarray | None], np.ndarray], np.ndarray]] = []
    # Coordinates (up to 16 evenly spaced if high-d; all if dim <= 16)
    coord_idx = list(range(ref.dim)) if ref.dim <= 16 else np.linspace(0, ref.dim - 1, 16, dtype=int).tolist()
    for idx in coord_idx:
        series_specs.append((f"x[{idx}]", lambda z, lp, i=idx: z[:, i], z_ref[:, idx]))
    for p_i in range(n_random_proj):
        v = proj_dirs[p_i]
        series_specs.append((f"hproj[{p_i}]", lambda z, lp, vec=v: z @ vec, z_ref @ v))
    if ref.lp is not None:
        lp_ref = np.asarray(ref.lp, dtype=np.float64)
        lp_mu = float(np.mean(lp_ref))
        lp_sd = max(float(np.std(lp_ref, ddof=1)), 1e-12)
        series_specs.append(("lp__", lambda z, lp, m=lp_mu, s=lp_sd: (lp - m) / s, (lp_ref - lp_mu) / lp_sd))

    funcs: list[tuple[str, Callable[[np.ndarray, np.ndarray | None], np.ndarray], float, float]] = []
    for sname, sfn, ref_vals in series_specs:
        q_lo = float(np.quantile(ref_vals, q_lo_level))
        q_hi = float(np.quantile(ref_vals, q_hi_level))
        variants = [
            ("mean", lambda v: v),
            ("sq", lambda v: v * v),
            ("q_lo", lambda v, q=q_lo: (v <= q).astype(np.float64)),
            ("q_hi", lambda v, q=q_hi: (v <= q).astype(np.float64)),
        ]
        for vname, vfn in variants:
            rv = vfn(ref_vals)
            f_mu = float(np.mean(rv))
            f_sd = float(np.std(rv, ddof=1))
            if f_sd > 1e-10:
                funcs.append((f"{sname}:{vname}", lambda z, lp, sf=sfn, vf=vfn: vf(sf(z, lp)), f_mu, f_sd))
    return mu, sd, proj_dirs, funcs


def evaluate_approximator(
    target: Any,
    ref: ReferenceTruth,
    approx_fn: Callable[[Oracle, ApproxBudget, np.random.Generator], Any],
    budget: ApproxBudget,
    *,
    n_replicates: int = 8,
    seed: int = 20261202,
    hidden_seed: int = 998244353,
    submission_id: str = "candidate",
    tolerance_sd: float = 0.1,
    alpha_right: float = 0.005,
    max_overhead_ratio: float | None = None,
    cost_weights: dict[str, float] = SYNTHETIC_COST_WEIGHTS,
) -> ReplicateGateResult:
    """Legacy in-process helper for synthetic fixtures (tests only; not an official v2 path).

    Evaluates a weighted or unweighted approximator across `n_replicates` runs, scoring from
    realized errors against `ref` + hidden post-commitment projections. Official Track O runs
    go through `evaluate_track_o()` and `harness/v2_ipc.py`.
    """
    if n_replicates < 3:
        raise ValueError("n_replicates must be >= 3 to estimate empirical between-replicate SE")

    mu_ref, sd_ref, _, funcs = _build_functionals(
        ref, hidden_seed=hidden_seed, submission_id=submission_id,
    )
    n_funcs = len(funcs)
    errs = np.empty((n_replicates, n_funcs), dtype=np.float64)
    costs = np.empty(n_replicates, dtype=np.float64)
    wall_times = np.empty(n_replicates, dtype=np.float64)
    overheads = np.empty(n_replicates, dtype=np.float64)

    for r in range(n_replicates):
        counter = Counter(target, max_evaluations=budget.max_evaluations, max_seconds=budget.max_seconds)
        oracle = counter.oracle()
        rng = np.random.default_rng(np.random.SeedSequence([seed, r]))
        t0 = logdensity._now()
        try:
            raw = approx_fn(oracle, budget, rng)
            draws, weights = normalize_weighted_draws(raw, target.param_unc_num(), budget.max_draws)
        except Exception as exc:
            return ReplicateGateResult(
                passed=False, status="error", ess_eff=0.0, max_mse=math.inf, max_rmse_sd=math.inf,
                worst_functional="", mean_cost=0.0, ess_eff_per_cost=0.0, mean_wall_s=0.0,
                mean_overhead_ratio=0.0, n_replicates=n_replicates, reason=f"rep {r} failed: {exc}",
            )
        wall = max(1e-9, logdensity._now() - t0)
        if counter.exceeded:
            return ReplicateGateResult(
                passed=False, status="error", ess_eff=0.0, max_mse=math.inf, max_rmse_sd=math.inf,
                worst_functional="", mean_cost=0.0, ess_eff_per_cost=0.0, mean_wall_s=wall,
                mean_overhead_ratio=0.0, n_replicates=n_replicates,
                reason=f"rep {r} exceeded budget: {counter.exceeded}",
            )
        cost = cost_mod.compute_cost(counter.density, counter.gradient, cost_weights,
                                     counter.hvp_calls, counter.hess_calls)
        costs[r] = max(1.0, cost)
        wall_times[r] = wall
        overheads[r] = max(0.0, wall - counter.eval_s) / counter.eval_s if counter.eval_s > 0.0 else 0.0

        z = (draws - mu_ref[None, :]) / sd_ref[None, :]
        lp_vals = None
        if ref.lp is not None:
            lp_vals = np.array([float(target.log_density(row)) for row in draws], dtype=np.float64)
            if not np.all(np.isfinite(lp_vals)):
                return ReplicateGateResult(
                    passed=False, status="error", ess_eff=0.0, max_mse=math.inf, max_rmse_sd=math.inf,
                    worst_functional="lp__", mean_cost=float(np.mean(costs[: r + 1])), ess_eff_per_cost=0.0,
                    mean_wall_s=float(np.mean(wall_times[: r + 1])),
                    mean_overhead_ratio=float(np.mean(overheads[: r + 1])),
                    n_replicates=n_replicates, reason=f"rep {r} returned draw outside target support (non-finite lp__)",
                )

        for j, (_, f_fn, f_mu, f_sd) in enumerate(funcs):
            f_vals = f_fn(z, lp_vals)
            est = float(np.dot(weights, f_vals))
            errs[r, j] = (est - f_mu) / f_sd

    mean_cost = float(np.mean(costs))
    mean_wall = float(np.mean(wall_times))
    mean_oh = float(np.mean(overheads))

    if max_overhead_ratio is not None and mean_oh > max_overhead_ratio:
        return ReplicateGateResult(
            passed=False, status="overhead_exceeded", ess_eff=0.0, max_mse=math.inf, max_rmse_sd=math.inf,
            worst_functional="", mean_cost=mean_cost, ess_eff_per_cost=0.0, mean_wall_s=mean_wall,
            mean_overhead_ratio=mean_oh, n_replicates=n_replicates,
            reason=f"overhead_ratio {mean_oh:.2f}x exceeded cap {max_overhead_ratio:.2f}x",
        )

    z_r = float(ndtri(1.0 - alpha_right))
    z_w = float(-ndtri(0.01 / (2.0 * max(1, n_funcs))))
    ref_var = ref.mcse_scale ** 2

    per_func: dict[str, dict[str, float]] = {}
    max_mse = 0.0
    worst_fn = ""
    any_wrong = False
    all_right = True
    fail_reason = ""

    for j, (fname, _, _, _) in enumerate(funcs):
        ej = errs[:, j]
        mean_e = float(np.mean(ej))
        se_emp = float(np.std(ej, ddof=1) / math.sqrt(n_replicates))
        se_tot = math.hypot(se_emp, ref.mcse_scale)
        raw_mse = float(np.mean(ej * ej))
        net_mse = max(1e-12, raw_mse - ref_var)
        per_func[fname] = {
            "mean_err_sd": round(mean_e, 5),
            "se_sd": round(se_tot, 5),
            "mse": round(net_mse, 6),
            "rmse_sd": round(math.sqrt(net_mse), 5),
            "upper_bound": round(abs(mean_e) + z_r * se_tot, 5),
        }
        if net_mse > max_mse:
            max_mse = net_mse
            worst_fn = fname
        if abs(mean_e) - z_w * se_tot > tolerance_sd:
            any_wrong = True
            if not fail_reason:
                fail_reason = f"bias exceeded {tolerance_sd} SD on {fname}: mean_err={mean_e:+.3f} SD (se={se_tot:.3f})"
        if abs(mean_e) + z_r * se_tot >= tolerance_sd:
            all_right = False
            if not fail_reason:
                fail_reason = f"unproven on {fname}: |err|+z*se={abs(mean_e) + z_r * se_tot:.3f} >= {tolerance_sd}"

    ess_eff = 1.0 / max(max_mse, 1e-12)
    ess_per_cost = ess_eff / mean_cost if mean_cost > 0 else 0.0
    passed = (not any_wrong) and all_right
    status = "passed_0.1sd_gate" if passed else ("failed_bias" if any_wrong else "unproven")
    return ReplicateGateResult(
        passed=passed,
        status=status,
        ess_eff=ess_eff,
        max_mse=max_mse,
        max_rmse_sd=math.sqrt(max_mse),
        worst_functional=worst_fn,
        mean_cost=mean_cost,
        ess_eff_per_cost=ess_per_cost,
        mean_wall_s=mean_wall,
        mean_overhead_ratio=mean_oh,
        n_replicates=n_replicates,
        reason="" if passed else fail_reason,
        per_functional=per_func,
    )


def check_bias_floor(
    target: Any,
    ref: ReferenceTruth,
    approx_fn: Callable[[Oracle, ApproxBudget, np.random.Generator], Any],
    base_budget: ApproxBudget,
    *,
    n_replicates: int = 8,
    seed: int = 20261202,
    hidden_seed: int = 998244353,
    submission_id: str = "candidate",
    max_mse_ratio: float = 0.45,
    floor_rmse_trigger: float = 0.05,
) -> BiasFloorResult:
    """Audit whether error shrinks at Monte Carlo rate O(1/B) between budget B and 4B.

    Under unbiased MC, MSE(4B) / MSE(B) ~ 0.25. A biased approximator (ULA, MFVI, Laplace
    without IS) plateaus at bias^2 > 0, giving MSE(4B) / MSE(B) -> 1.0 while RMSE(4B) > 0.05 SD.
    """
    b4 = ApproxBudget(
        max_draws=base_budget.max_draws * 4,
        max_evaluations=base_budget.max_evaluations * 4,
        max_seconds=base_budget.max_seconds * 4.0,
    )
    r1 = evaluate_approximator(
        target, ref, approx_fn, base_budget,
        n_replicates=n_replicates, seed=seed, hidden_seed=hidden_seed, submission_id=submission_id,
    )
    r4 = evaluate_approximator(
        target, ref, approx_fn, b4,
        n_replicates=n_replicates, seed=seed + 10_000, hidden_seed=hidden_seed, submission_id=submission_id,
    )
    if r1.status == "error" or r4.status == "error":
        return BiasFloorResult(
            passed=False, status="inconclusive", mse_b=r1.max_mse, mse_4b=r4.max_mse,
            ratio_4b_to_b=math.inf, rmse_4b_sd=r4.max_rmse_sd, estimated_floor_sd=math.inf,
            reason=r1.reason or r4.reason,
        )
    ratio = r4.max_mse / max(r1.max_mse, 1e-12)
    # Solve MSE(B) = b^2 + v/B and MSE(4B) = b^2 + v/(4B) => b^2 = (4*MSE(4B) - MSE(B)) / 3
    est_b2 = max(0.0, (4.0 * r4.max_mse - r1.max_mse) / 3.0)
    est_floor = math.sqrt(est_b2)
    if r4.max_rmse_sd > floor_rmse_trigger and ratio > max_mse_ratio:
        return BiasFloorResult(
            passed=False, status="approximate_bias_floor",
            mse_b=r1.max_mse, mse_4b=r4.max_mse, ratio_4b_to_b=ratio,
            rmse_4b_sd=r4.max_rmse_sd, estimated_floor_sd=est_floor,
            reason=f"MSE(4B)/MSE(B)={ratio:.2f} > {max_mse_ratio:.2f} with RMSE(4B)={r4.max_rmse_sd:.3f} SD (est. bias floor ~{est_floor:.3f} SD)",
        )
    return BiasFloorResult(
        passed=True, status="consistent_with_zero_bias",
        mse_b=r1.max_mse, mse_4b=r4.max_mse, ratio_4b_to_b=ratio,
        rmse_4b_sd=r4.max_rmse_sd, estimated_floor_sd=est_floor,
    )


# ---------------------------------------------------------------------------
# Simulation-Based Calibration (SBC) on fresh prior-simulated Bayesian models
# ---------------------------------------------------------------------------

class PriorSimulatedLogisticTarget:
    """Fresh prior-simulated Bayesian logistic regression posterior with correlated predictors.

    Generates `(theta_true, y)` from the exact joint prior-data model:
      beta ~ N(0, tau^2 I_d),  y_i ~ Bernoulli(sigmoid(X_i @ beta))
    where X has a fresh random correlated covariance and sample size N. Every instance is
    a genuine non-Gaussian Bayesian posterior with no closed-form shape family to classify.
    """

    def __init__(self, dim: int, seed: int, *, n_obs: int | None = None, prior_sd: float = 1.5):
        self.dim = int(dim)
        self.seed = int(seed)
        self.prior_sd = float(prior_sd)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 314159]))
        self.n_obs = int(n_obs if n_obs is not None else rng.integers(max(12, 3 * dim), max(24, 8 * dim)))
        # Random correlated design matrix (Toeplitz-like + random orthogonal rotation)
        rho = float(rng.uniform(0.2, 0.85))
        idx = np.arange(dim)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        chol = np.linalg.cholesky(cov)
        self.X = (rng.standard_normal((self.n_obs, dim)) @ chol.T) / math.sqrt(dim)
        self.theta_true = rng.normal(0.0, self.prior_sd, size=dim)
        logits = self.X @ self.theta_true
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        self.y = (rng.uniform(size=self.n_obs) < probs).astype(np.float64)

    def param_unc_num(self) -> int:
        return self.dim

    def log_density(self, theta: np.ndarray, propto: bool = False, jacobian: bool = True) -> float:
        lp, _ = self.log_density_gradient(theta)
        return lp

    def log_density_gradient(self, theta: np.ndarray, propto: bool = False, jacobian: bool = True) -> tuple[float, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        if x.shape != (self.dim,) or not np.all(np.isfinite(x)) or float(np.max(np.abs(x))) > 1e6:
            return -math.inf, np.full(self.dim, math.nan)
        eta = self.X @ x
        # Stable log-likelihood: sum(y*eta - log1p(exp(eta)))
        log_lik = float(np.sum(self.y * eta - np.logaddexp(0.0, eta)))
        inv_var = 1.0 / (self.prior_sd ** 2)
        log_prior = -0.5 * inv_var * float(np.dot(x, x))
        probs = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        grad = self.X.T @ (self.y - probs) - inv_var * x
        return log_lik + log_prior, grad


def check_sbc(
    approx_fn: Callable[[Oracle, ApproxBudget, np.random.Generator], Any] | None,
    budget: ApproxBudget,
    *,
    dim: int = 5,
    n_datasets: int = 40,
    seed: int = 20261202,
    alpha: float = 0.005,
    target_factory: Callable[[int, int], Any] = PriorSimulatedLogisticTarget,
    runner: Callable[[Any, ApproxBudget, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
    cost_weights: dict[str, float] = SYNTHETIC_COST_WEIGHTS,
) -> SBCResult:
    """Run Simulation-Based Calibration (Talts et al. 2018) on `n_datasets` fresh prior-simulated posteriors.

    Works identically for weighted (`log_weights != None`) and unweighted draws via the
    weighted empirical CDF rank `u = sum_{i: draw_i < theta*} w_i + 0.5 * sum_{i: draw_i == theta*} w_i`.
    Under exact posterior approximation, `u ~ Uniform(0, 1)` on every coordinate and on `||theta||^2`.

    `runner(target, budget, seed) -> (draws, weights, cost)` runs one dataset elsewhere (the
    isolated worker: `harness/screen.py` passes `v2_ipc.run_isolated_markov_approximate`);
    without it `approx_fn` runs in this process (synthetic tests only).
    """
    if (approx_fn is None) == (runner is None):
        raise ValueError("pass exactly one of approx_fn and runner")
    n_checks = dim + 1  # each coordinate + squared radius
    ranks = np.empty((n_datasets, n_checks), dtype=np.float64)
    costs = np.empty(n_datasets, dtype=np.float64)

    for m in range(n_datasets):
        tgt = target_factory(dim, seed + 97 * m)
        try:
            if runner is not None:
                run_seed = int(np.random.SeedSequence([seed, 777, m]).generate_state(1, np.uint64)[0])
                draws, weights, costs[m] = runner(tgt, budget, run_seed)
            else:
                counter = Counter(tgt, max_evaluations=budget.max_evaluations, max_seconds=budget.max_seconds)
                rng = np.random.default_rng(np.random.SeedSequence([seed, 777, m]))
                raw = approx_fn(counter.oracle(), budget, rng)
                draws, weights = normalize_weighted_draws(raw, tgt.param_unc_num(), budget.max_draws)
                if counter.exceeded:
                    raise BudgetExceeded(f"went past its budget ({counter.exceeded}) and caught the error")
                costs[m] = cost_mod.compute_cost(counter.density, counter.gradient, cost_weights)
        except SetupError:
            raise
        except Exception as exc:
            return SBCResult(
                passed=False, n_datasets=n_datasets, n_params_checked=n_checks,
                min_ks_p=None, max_rank_z=None, z_threshold=None,
                mean_cost=float(np.mean(costs[:m])) if m else None,
                reason=f"SBC dataset {m} failed: {exc}", n_completed=m,
            )
        theta_star = np.asarray(tgt.theta_true, dtype=np.float64)
        for j in range(dim):
            less = float(np.sum(weights[draws[:, j] < theta_star[j]]))
            eq = float(np.sum(weights[draws[:, j] == theta_star[j]]))
            ranks[m, j] = less + 0.5 * eq
        # Also test joint radial statistic ||theta||^2 (catches correlation/covariance mismatch!)
        r_draws = np.sum(draws * draws, axis=1)
        r_star = float(np.dot(theta_star, theta_star))
        ranks[m, dim] = float(np.sum(weights[r_draws < r_star])) + 0.5 * float(np.sum(weights[r_draws == r_star]))

    # Bonferroni-corrected location + spread z-test and KS test across all checked coordinates
    z_thresh = float(-ndtri(alpha / (4.0 * n_checks)))
    sd_mean = math.sqrt((1.0 / 12.0) / n_datasets)
    sd_abs = math.sqrt((1.0 / 48.0) / n_datasets)
    max_z = 0.0
    min_ks_p = 1.0
    worst_reason = ""

    for j in range(n_checks):
        u = ranks[:, j]
        z_loc = abs(float(np.mean(u)) - 0.5) / sd_mean
        z_spr = abs(float(np.mean(np.abs(u - 0.5))) - 0.25) / sd_abs
        ks_p = float(kstest(u, "uniform").pvalue)
        label = f"theta[{j}]" if j < dim else "||theta||^2"
        if max(z_loc, z_spr) > max_z:
            max_z = max(z_loc, z_spr)
            if max_z > z_thresh:
                worst_reason = f"SBC rank uniformity rejected on {label}: z={max_z:.2f} > {z_thresh:.2f} (KS p={ks_p:.4g})"
        if ks_p < min_ks_p:
            min_ks_p = ks_p
            if ks_p < alpha / n_checks and not worst_reason:
                worst_reason = f"SBC KS rejected on {label}: p={ks_p:.4g} < {alpha / n_checks:.4g}"

    passed = (max_z <= z_thresh) and (min_ks_p >= alpha / n_checks)
    return SBCResult(
        passed=passed,
        n_datasets=n_datasets,
        n_params_checked=n_checks,
        min_ks_p=min_ks_p,
        max_rank_z=max_z,
        z_threshold=z_thresh,
        mean_cost=float(np.mean(costs)),
        reason="" if passed else worst_reason,
            n_completed=n_datasets,
)


def sample_overlapping_budget(
    rng: np.random.Generator,
    *,
    min_draws: int = 200,
    max_draws: int = 2000,
    evals_per_draw: int = 200,
    max_seconds: float = 120.0,
) -> ApproxBudget:
    """Draw a log-uniform budget so submissions cannot branch on fixed grader vs gate draw counts."""
    draws = int(round(math.exp(float(rng.uniform(math.log(min_draws), math.log(max_draws))))))
    return ApproxBudget(
        max_draws=draws,
        max_evaluations=draws * evals_per_draw,
        max_seconds=max_seconds,
    )


# ---------------------------------------------------------------------------
# Track O, Pass 1: diagnostic-only evaluation on real Stan posteriors
# ---------------------------------------------------------------------------
#
# Pass 1 measures plumbing, cost and error. It never declares a gate pass, a speed-up or a floor
# violation: a clean run is `diagnostic_only`, a candidate failure is `error` / `invalid`, and a
# trusted setup failure raises SetupError (no verdict at all).

DEFAULT_PANEL_SEED = 20261202
DEFAULT_O_MODELS = ("blr", "eight_schools_noncentered")
MAX_SECONDS = 1e6  # longest replicate budget: socket timeouts overflow far beyond this (about 11.6 days)
DEFAULT_O_BUDGET = ApproxBudget(max_draws=1000, max_evaluations=100_000, max_seconds=120.0)


def check_halves_present(ref: Any, model_name: str) -> None:
    """A halves file that exists but loads empty would mark every functional disputed; refuse it.
    (An absent file is the documented 'no halves' case: everything disputed, nothing scored.)"""
    from . import reference

    if not ref.halves and reference.halves_path(model_name).is_file():
        raise ValueError(f"halves file {reference.halves_path(model_name)} is present but empty")


def validate_reference(ref: Any) -> None:
    """Raise ValueError unless every number the scoring uses from `ref` is usable.

    A NaN cut-off, a zero scale or a non-finite projection would otherwise turn into a verdict
    (every indicator false, every error NaN-free but meaningless), so they are setup errors."""
    from .reference import SERIES_STATS

    d, n = len(ref.names), len(ref.series)
    loc, scale = np.asarray(ref.loc, dtype=float), np.asarray(ref.scale, dtype=float)
    if loc.ndim != 1 or scale.ndim != 1 or len(loc) < d or len(scale) < d:  # only [:d] is used
        raise ValueError(f"loc/scale have shapes {loc.shape}/{scale.shape}, need at least ({d},)")
    if not (np.all(np.isfinite(loc[:d])) and np.all(np.isfinite(scale[:d])) and np.all(scale[:d] > 0)):
        raise ValueError("variable loc must be finite and scale finite and > 0")
    dirs = np.asarray(ref.directions, dtype=float)
    k = len(dirs)
    if k and (dirs.ndim != 2 or dirs.shape[1] != d or not np.all(np.isfinite(dirs))):
        raise ValueError(f"directions must be a finite (K, {d}) array, got {dirs.shape}")
    expected = list(ref.names) + [f"proj.{i + 1}" for i in range(k)] + (["lp__"] if ref.has_lp else [])
    if list(ref.series) != expected:
        raise ValueError(f"series are not names, proj.1..proj.{k}, lp__ in that order")
    st = {}
    for key in SERIES_STATS:
        v = np.asarray(ref.stats.get(key), dtype=float)
        if v.shape != (n,) or not np.all(np.isfinite(v)):
            raise ValueError(f"stat {key!r} must be a finite ({n},) array")
        st[key] = v
    if not np.all(st["scale"][d:] > 0):
        raise ValueError("projection and lp__ scales must be > 0")
    for key in ("sd1", "sd2", "mcse1", "mcse2", "mcse_p05", "mcse_p95"):
        if np.any(st[key] < 0):
            raise ValueError(f"stat {key!r} has negative entries")
    for key in ("p05", "p95"):
        if np.any((st[key] < 0) | (st[key] > 1)):
            raise ValueError(f"stat {key!r} must lie in [0, 1]")
    for name, v in (ref.constants or {}).items():
        if not math.isfinite(float(v)):
            raise ValueError(f"constant {name!r} is not finite")
    if ref.halves:
        from .reference import FUNCTIONS

        if set(ref.halves) != {"mean", "mcse"}:
            raise ValueError(f"halves must hold exactly mean and mcse, got {sorted(ref.halves)}")
        for key in ("mean", "mcse"):
            h = np.asarray(ref.halves[key], dtype=float)
            if h.shape != (2, n, len(FUNCTIONS)) or not np.all(np.isfinite(h)):
                raise ValueError(f"halves[{key!r}] must be a finite (2, {n}, {len(FUNCTIONS)}) array")
        if np.any(np.asarray(ref.halves["mcse"], dtype=float) < 0):
            raise ValueError("halves['mcse'] has negative entries")


@dataclass
class FunctionalSpec:
    """The ordered functionals of a Reference: series x FUNCTIONS, named `<series>:<function>`."""

    ref: Any  # reference.Reference
    names: list[str]
    target: np.ndarray  # (J,) reference value
    sd: np.ndarray  # (J,) reference SD of the function (0 where the value is exact)
    mcse: np.ndarray  # (J,) reference MCSE
    disputed: np.ndarray  # (J,) gate.disputed(): the reference's halves disagree

    @classmethod
    def from_reference(cls, ref: Any) -> "FunctionalSpec":
        from . import gate, reference

        validate_reference(ref)
        mean, sd, mcse = ref.targets()
        split = gate.disputed(ref)
        names = [f"{s}:{f}" for s in ref.series for f in reference.FUNCTIONS]
        return cls(ref, names, mean.ravel().astype(float), sd.ravel().astype(float),
                   mcse.ravel().astype(float), split.ravel().astype(bool))

    @property
    def ref_mcse_sd(self) -> np.ndarray:
        """Reference MCSE in reference SDs of the function (0 where the SD is 0)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.sd > 0, self.mcse / np.where(self.sd > 0, self.sd, 1.0), 0.0)


class SummaryReference:
    """The stored summary reference of a model (models/reference/<model>.json + halves)."""

    def __init__(self, model_name: str):
        from . import reference

        try:
            ref = reference.load(model_name)
        except Exception as exc:
            raise SetupError(f"{model_name}: reference posterior unreadable ({type(exc).__name__}: {exc})") from exc
        if ref is None:
            raise SetupError(f"{model_name}: no reference posterior at {reference.path(model_name)}")
        self.ref = ref
        try:
            check_halves_present(ref, model_name)
            self.spec = FunctionalSpec.from_reference(ref)
        except Exception as exc:
            raise SetupError(f"{model_name}: reference posterior is malformed ({type(exc).__name__}: {exc})") from exc


class DrawReference:
    """A reference built from chain-preserved draws with the same arithmetic as the stored ones.

    `draws_by_chain` maps a constrained name to a (draws, chains) array; `lp` is lp__ at the same
    draws ((draws, chains), CmdStan convention) or None. `reference.summarise()` turns them into a
    Reference: same half-split projections, rounding, quantile cut-offs, indicator SDs, MCSEs and
    halves, so the functional list and `gate.disputed()` mask match a stored summary of the same
    draws."""

    def __init__(self, draws_by_chain: dict[str, np.ndarray], lp: np.ndarray | None = None,
                 names: list[str] | None = None, model: str = ""):
        from . import reference

        keep = list(draws_by_chain) if names is None else list(names)
        missing = [n for n in keep if n not in draws_by_chain]
        if missing:
            raise SetupError(f"draw reference lacks {missing[:5]}")
        selected = {}
        for n in keep:
            x = np.asarray(draws_by_chain[n], dtype=float)
            if x.ndim != 2:
                raise SetupError(f"draw reference {n} must be (draws, chains), got {x.shape}")
            selected[n] = x
        self.ref = reference.summarise(selected, None if lp is None else np.asarray(lp, dtype=float),
                                       model=model, source="draws")
        # The stored halves are rounded to 4 significant digits (Reference.halves_json); round the
        # same way so the dispute mask matches a stored summary of these draws.
        self.ref.halves = {k: reference._round(v, 4) for k, v in self.ref.halves.items()}
        self.spec = FunctionalSpec.from_reference(self.ref)

    @classmethod
    def from_array(cls, draws: np.ndarray, names: list[str], lp: np.ndarray | None = None,
                   model: str = "") -> "DrawReference":
        """draws: (draws_per_chain, chains, d) with `names` for the last axis."""
        x = np.asarray(draws, dtype=float)
        if x.ndim != 3 or x.shape[2] != len(names):
            raise SetupError(f"draws must be (draws, chains, {len(names)}), got {x.shape}")
        return cls({n: x[:, :, k] for k, n in enumerate(names)}, lp, model=model)


def evaluate_functionals(spec: FunctionalSpec, constrained: dict[str, np.ndarray], lp: np.ndarray | None,
                         weights: np.ndarray) -> np.ndarray:
    """Standardized error of every functional (J,) for one weighted run; ContractError on a
    candidate failure.

    Errors are (estimate - reference) / reference SD. Where the reference SD is 0 the value is
    exact: the estimate must match within gate.EXACT (scaled as in gate.check), else the run fails
    unless the halves dispute it; the raw difference is stored."""
    from . import gate, reference

    ref = spec.ref
    w = np.asarray(weights, dtype=np.float64)
    n = w.shape[0]
    need = list(ref.names) + list(ref.constants)
    for name in need:
        if name not in constrained:
            raise ContractError(f"run lacks constrained value {name}")
        v = np.asarray(constrained[name], dtype=np.float64)
        if v.shape != (n,):
            raise ContractError(f"{name} has shape {v.shape}, expected ({n},)")
        if not np.all(np.isfinite(v)):
            raise ContractError(f"{name} is non-finite")
    if ref.has_lp:
        if lp is None:
            raise ContractError("run lacks lp__")
        lp = np.asarray(lp, dtype=np.float64)
        if lp.shape != (n,) or not np.all(np.isfinite(lp)):
            raise ContractError("lp__ is missing or non-finite")
    pos = w > 0
    for name, value in ref.constants.items():
        dev = float(np.max(np.abs(np.asarray(constrained[name], dtype=np.float64)[pos] - value)))
        if dev > gate.EXACT * max(1.0, abs(value)):
            raise ContractError(f"constant {name} = {value} not reproduced (max row error {dev:.3g})")

    cols = {name: np.asarray(constrained[name], dtype=np.float64)[:, None] for name in ref.names}
    if ref.has_lp:
        cols[reference.LP] = lp[:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        s = ref.standardise(cols)[:, :, 0]  # (series, N)
    errors = np.empty(len(spec.names), dtype=np.float64)
    n_fun = len(reference.FUNCTIONS)
    for i in range(s.shape[0]):
        with np.errstate(over="ignore", invalid="ignore"):
            fs = ref.functions(s[i], i)
        for j, f in enumerate(fs):
            k = i * n_fun + j
            if not np.all(np.isfinite(f)):
                raise ContractError(f"functional {spec.names[k]} is non-finite on some draw")
            with np.errstate(over="ignore", invalid="ignore"):
                est = float(np.dot(w, f))
            if not math.isfinite(est):
                raise ContractError(f"functional {spec.names[k]} has a non-finite estimate")
            if spec.sd[k] == 0.0:
                diff = est - float(spec.target[k])
                if abs(diff) > gate.EXACT * max(1.0, abs(float(spec.target[k]))) and not spec.disputed[k]:
                    raise ContractError(f"exact functional {spec.names[k]} missed by {diff:.3g}")
                errors[k] = diff
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    errors[k] = (est - float(spec.target[k])) / float(spec.sd[k])
            if not math.isfinite(errors[k]):
                raise ContractError(f"functional {spec.names[k]} has a non-finite standardized error")
    return errors


def worst_functional(spec: FunctionalSpec, errors: np.ndarray) -> tuple[float, str]:
    """Largest |error| in SDs over the functionals the reference does not dispute (SD > 0)."""
    usable = (~spec.disputed) & (spec.sd > 0)
    if not np.any(usable):
        return math.nan, ""
    absval = np.where(usable, np.abs(errors), -1.0)
    k = int(np.argmax(absval))
    return float(absval[k]), spec.names[k]


@dataclass
class ReplicateRecord:
    rep_id: int
    seed: int
    requested_budget: dict
    n_draws: int = 0
    density_evals: int = 0
    gradient_evals: int = 0
    cost: float | None = None
    candidate_wall_s: float | None = None
    scoring_wall_s: float | None = None
    overhead_ratio: float | None = None
    max_abs_err_sd: float | None = None
    worst_functional: str = ""
    error: str | None = None


@dataclass
class TargetEvalReport:
    model: str
    status: str  # "diagnostic_only" or "error"
    reason: str
    setup_wall_s: float
    cost_weights: dict
    functional_names: list[str]
    replicate_errors: list[list[float]]  # (R_ok, J) unrounded standardized errors
    ref_mcse_sd: list[float]
    disputed: list[bool]
    below_reference_resolution: list[bool]
    per_replicate: list[ReplicateRecord]
    ess_eff: float | None = None  # None in Pass 1 (diagnostic only)
    ess_eff_per_cost: float | None = None
    speedup: float | None = None

    @property
    def n_functionals(self) -> int:
        return len(self.functional_names)

    @property
    def n_disputed(self) -> int:
        return int(sum(self.disputed))


@dataclass
class V2EvalReport:
    outcome: str  # "diagnostic_only" or "invalid"
    submission: str
    panel_seed: int
    reps: int
    budget: dict
    targets: list[TargetEvalReport]
    reason: str = ""
    source_sha256: str = ""  # of the snapshot every replicate ran (v2_ipc.snapshot_source)
    note: str = ("Pass 1 is diagnostic only: replicates measure plumbing, cost and error, not panel "
                 "pass rates. No gate pass, speed-up or floor decision is made.")

    def to_dict(self) -> dict:
        from dataclasses import asdict

        out = asdict(self)
        for t, d in zip(self.targets, out["targets"]):
            d["n_functionals"] = t.n_functionals
            d["n_disputed"] = t.n_disputed
        return _json_safe(out)


def _json_safe(obj: Any) -> Any:
    """Non-finite floats become None so the report is strict JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def replicate_seed(panel_seed: int, model: str, rep: int) -> int:
    """Seed of one replicate: a function of the panel and the model only, never of the submission."""
    import zlib

    ss = np.random.SeedSequence([int(panel_seed), zlib.crc32(model.encode("utf-8")), int(rep)])
    return int(ss.generate_state(1, np.uint64)[0])


def _budget_dict(budget: ApproxBudget) -> dict:
    return {"max_draws": int(budget.max_draws), "max_evaluations": int(budget.max_evaluations),
            "max_seconds": float(budget.max_seconds)}


def evaluate_target_o(target: Any, submission: Path | str, budget: ApproxBudget, *, reps: int,
                      panel_seed: int = DEFAULT_PANEL_SEED, strict_sandbox: bool = True,
                      spec: FunctionalSpec | None = None) -> TargetEvalReport:
    """`reps` isolated replicates of a submission on one loaded StanTarget (harness/v2_targets.py)."""
    from . import v2_ipc

    if reps < 1:
        raise ValueError("reps must be >= 1")
    spec = spec or FunctionalSpec.from_reference(target.ref)
    records: list[ReplicateRecord] = []
    errors_ok: list[np.ndarray] = []
    status, reason = "diagnostic_only", ""
    for r in range(reps):
        seed = replicate_seed(panel_seed, target.name, r)
        rec = ReplicateRecord(rep_id=r, seed=seed, requested_budget=_budget_dict(budget))
        try:
            res = v2_ipc.run_isolated_approximate(target.sampling_target(), submission, budget, seed=seed,
                                                  cost_weights=target.cost_weights, strict_sandbox=strict_sandbox)
            rec.n_draws, rec.density_evals, rec.gradient_evals = res.n_draws, res.density_evals, res.gradient_evals
            rec.cost, rec.candidate_wall_s, rec.overhead_ratio = res.cost, res.candidate_wall_s, res.overhead_ratio
            t0 = time.perf_counter()
            constrained = target.constrain_draws(res.draws)
            lp = target.scoring_lp(res.draws) if spec.ref.has_lp else None
            err = evaluate_functionals(spec, constrained, lp, res.weights)
            rec.scoring_wall_s = time.perf_counter() - t0
            rec.max_abs_err_sd, rec.worst_functional = worst_functional(spec, err)
            errors_ok.append(err)
        except SetupError:
            raise
        except Exception as exc:
            partial = getattr(exc, "v2_partial", None) or {}
            rec.density_evals = int(partial.get("density_evals", rec.density_evals))
            rec.gradient_evals = int(partial.get("gradient_evals", rec.gradient_evals))
            if rec.candidate_wall_s is None and "candidate_wall_s" in partial:
                rec.candidate_wall_s = float(partial["candidate_wall_s"])
            rec.error = f"{type(exc).__name__}: {exc}"
            records.append(rec)
            status, reason = "error", f"replicate {r}: {rec.error}"
            break
        records.append(rec)

    ref_mcse_sd = spec.ref_mcse_sd
    if errors_ok:
        e = np.stack(errors_ok)
        below = (np.mean(e * e, axis=0) <= 2.0 * ref_mcse_sd ** 2).tolist()
    else:
        below = [False] * len(spec.names)
    return TargetEvalReport(
        model=target.name, status=status, reason=reason, setup_wall_s=float(target.setup_wall_s),
        cost_weights=dict(target.cost_weights), functional_names=list(spec.names),
        replicate_errors=[[float(x) for x in e] for e in errors_ok], ref_mcse_sd=[float(x) for x in ref_mcse_sd],
        disputed=[bool(x) for x in spec.disputed], below_reference_resolution=[bool(x) for x in below],
        per_replicate=records,
    )


@contextlib.contextmanager
def host_slot(job: str, *, enabled: bool = True):
    """The host FIFO evaluation lock (harness/queue.py), with a failure to take or release it
    (an unusable lock path, say) reported as a SetupError. Errors from the body pass unchanged."""
    from . import queue

    cm = queue.eval_slot(job, enabled=enabled)
    try:
        waited = cm.__enter__()
    except Exception as exc:
        raise SetupError(f"cannot take the host evaluation lock: {type(exc).__name__}: {exc}") from exc
    try:
        yield waited
    except BaseException:
        if not cm.__exit__(*sys.exc_info()):
            raise
    else:
        try:
            cm.__exit__(None, None, None)
        except Exception as exc:
            raise SetupError(f"cannot release the host evaluation lock: {type(exc).__name__}: {exc}") from exc


def evaluate_track_o(submission: Path | str, models: list[str] | tuple[str, ...] = DEFAULT_O_MODELS, *,
                     reps: int = 2, budget: ApproxBudget = DEFAULT_O_BUDGET,
                     panel_seed: int = DEFAULT_PANEL_SEED, strict_sandbox: bool = True,
                     build_dir: Path | None = None, fetch: bool = False, use_queue: bool = True,
                     job: str = "v2:eval-o") -> V2EvalReport:
    """Pass 1 diagnostic run of a Track O submission file on Stan models, under the host lock.

    Every target is loaded and checked before the first candidate run, so a SetupError (missing
    data, reference, cost price, build or strict sandbox) never follows a candidate verdict."""
    from . import v2_ipc, v2_targets

    try:
        sub = Path(submission).expanduser().resolve()
        found = sub.is_file()
    except (OSError, RuntimeError) as exc:
        raise SetupError(f"submission path unusable: {submission}: {exc}") from exc
    if not found:
        raise SetupError(f"submission file not found: {sub}")
    names = [m.strip() for m in models if m.strip()]
    if not names:
        raise SetupError("no models selected")
    try:
        snap_dir = tempfile.TemporaryDirectory(prefix="apin-o-src-")
    except OSError as exc:
        raise SetupError(f"cannot create a snapshot directory: {exc}") from exc
    with snap_dir as tmp:
        snap, digest = v2_ipc.snapshot_source(sub, Path(tmp))
        rep = _evaluate_track_o_snapshot(snap, names, reps=reps, budget=budget, panel_seed=panel_seed,
                                         strict_sandbox=strict_sandbox, build_dir=build_dir, fetch=fetch,
                                         use_queue=use_queue, job=f"{job}:{sub.name}")
    rep.submission, rep.source_sha256 = str(sub), digest
    return rep


def _evaluate_track_o_snapshot(sub: Path, names: list[str], *, reps: int, budget: ApproxBudget, panel_seed: int,
                               strict_sandbox: bool, build_dir: Path | None, fetch: bool, use_queue: bool,
                               job: str) -> V2EvalReport:
    from . import v2_ipc, v2_targets

    with host_slot(f"{job}:{','.join(names)}", enabled=use_queue):
        if strict_sandbox:
            v2_ipc.check_strict_sandbox_available()
        kw = {"fetch": fetch} if build_dir is None else {"fetch": fetch, "build_dir": Path(build_dir)}
        targets = [v2_targets.load_stan_target(n, **kw) for n in names]
        specs = []
        for t in targets:  # every functional list is built before the first candidate run
            try:
                specs.append(FunctionalSpec.from_reference(t.ref))
            except Exception as exc:
                raise SetupError(f"{t.name}: reference cannot define its functionals ({type(exc).__name__}: {exc})") from exc
        reports = [evaluate_target_o(t, sub, budget, reps=reps, panel_seed=panel_seed,
                                     strict_sandbox=strict_sandbox, spec=sp) for t, sp in zip(targets, specs)]
    bad = [t for t in reports if t.status != "diagnostic_only"]
    return V2EvalReport(
        outcome="invalid" if bad else "diagnostic_only", submission=str(sub), panel_seed=int(panel_seed),
        reps=int(reps), budget=_budget_dict(budget), targets=reports,
        reason="; ".join(f"{t.model}: {t.reason}" for t in bad),
    )


def _fmt(x: float | None, spec: str) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, spec)


def safe_text(value: Any, limit: int = 2000) -> str:
    """Candidate-derived text for a terminal report: one line, every control character escaped
    (newlines, carriage returns, ANSI escapes), so it cannot fake or hide a verdict line."""
    t = str(value)
    if len(t) > limit:
        t = t[:limit] + f"... [{len(t) - limit} chars clipped]"
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in t)


def format_track_o_report(rep: V2EvalReport, title: str = "apin v2 eval-o") -> str:
    lines = [f"[{title}] outcome={rep.outcome} submission={safe_text(rep.submission)} "
             f"sha256={rep.source_sha256[:16] or '?'}",
             f"  {rep.note}",
             f"  panel_seed={rep.panel_seed} reps={rep.reps} requested budget per replicate: "
             f"max_draws={rep.budget['max_draws']} max_evaluations={rep.budget['max_evaluations']} "
             f"max_seconds={rep.budget['max_seconds']:g}"]
    for t in rep.targets:
        lines.append(f"  {t.model}: status={t.status} setup={t.setup_wall_s:.2f}s functionals={t.n_functionals} "
                     f"disputed={t.n_disputed} r_grad={t.cost_weights.get('r_grad')}")
        for r in t.per_replicate:
            line = (f"    rep {r.rep_id} seed={r.seed} draws={r.n_draws} density={r.density_evals} "
                    f"grad={r.gradient_evals} cost={_fmt(r.cost, '.1f')} candidate={_fmt(r.candidate_wall_s, '.2f')}s "
                    f"scoring={_fmt(r.scoring_wall_s, '.3f')}s overhead={_fmt(r.overhead_ratio, '.2f')}x "
                    f"max|err|={_fmt(r.max_abs_err_sd, '.4f')} SD worst={r.worst_functional or 'n/a'}")
            if r.error:
                line += f" ERROR {safe_text(r.error)}"
            lines.append(line)
        if t.reason:
            lines.append(f"    reason: {safe_text(t.reason)}")
    return "\n".join(lines)
