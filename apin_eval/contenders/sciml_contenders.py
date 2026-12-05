"""Contrasting SciML contenders and straggler survivorship-bias proof (Slice 5).

Contenders:
1. `run_euclidean_hmc_fine`: Standard Euclidean HMC / RWM baseline on the fine target.
   Demonstrates mesh-resolution acceptance collapse on `darcy_1d_nested` (d = 32 -> 128 -> 512)
   and fine-only wall-time cost on multi-fidelity targets.
2. `run_pcn_function_space` (inspired by `harlequin` #26): Preconditioned Crank-Nicolson
   dimension-independent function-space kernel for N(0, I) whitened priors (`darcy_1d_nested`),
   preserving resolution-invariant acceptance and accuracy across d = 32, 128, 512.
3. `run_multifidelity_delayed_acceptance` (inspired by `harlequin` #29 & #07): Exact two-stage
   coarse-screen / fine-correction delayed-acceptance MH over `MeteredMultiFidelityOracle`,
   preserving the exact fine-level stationary distribution while cutting fine calls and real
   end-to-end wall time on `darcy_2d_mf` and `robertson_mf`.
4. `demonstrate_straggler_survivorship_bias` (inspired by `harlequin` #107): Measures real
   `num_steps` spread on stiff ODEs and demonstrates that naively dropping slow/high-step
   proposals forces target posterior mass above the cutoff to zero and shifts the estimate
   relative to the complete-sample SNIS baseline.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..contracts import MeteredMultiFidelityOracle


@dataclass
class SciMLSamplerResult:
    """Output and real wall-time telemetry from a SciML contender run."""

    method_id: str
    case_id: str
    draws: np.ndarray
    wall_seconds: float
    accept_rate: float
    fine_calls: int
    coarse_calls: int = 0
    stage1_accept_rate: float | None = None
    stage2_accept_rate: float | None = None
    oracle_counts: dict[str, int] = field(default_factory=dict)
    wall_seconds_by_level: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StragglerBiasReport:
    """Measured straggler `num_steps` spread and survivorship-bias comparison."""

    case_id: str
    backend: str
    n_proposals: int
    n_finite: int
    step_cutoff: int
    n_dropped: int
    min_steps: int
    median_steps: float
    p90_steps: float
    max_steps: int
    max_to_median_ratio: float
    complete_mean: np.ndarray
    naive_dropped_mean: np.ndarray
    bias_vector: np.ndarray
    l2_bias: float
    max_abs_bias: float
    complete_ess: float
    naive_ess: float
    dropped_posterior_mass: float


def _std_normal_log_prior(theta: np.ndarray) -> float:
    return -0.5 * float(np.dot(theta, theta)) - 0.5 * theta.size * math.log(2.0 * math.pi)


def _eval_log_likelihood(target: Any, theta: np.ndarray, *, level: int | None = None) -> float:
    if isinstance(target, MeteredMultiFidelityOracle):
        lvl = -1 if level is None else level
        lp = target.log_density(theta, level=lvl)
        return lp - _std_normal_log_prior(theta) if math.isfinite(lp) else float("-inf")
    if hasattr(target, "log_likelihood"):
        if level is not None:
            return float(target.log_likelihood(theta, level=level))
        return float(target.log_likelihood(theta))
    lp = float(target.log_density(theta))
    return lp - _std_normal_log_prior(theta) if math.isfinite(lp) else float("-inf")


def run_euclidean_hmc_fine(
    target: Any,
    *,
    n_draws: int = 200,
    n_warmup: int = 60,
    step_size: float = 0.25,
    n_leapfrog: int = 5,
    init: np.ndarray | None = None,
    seed: int = 0,
) -> SciMLSamplerResult:
    """Standard Euclidean HMC (if `n_leapfrog > 0`) or Euclidean RWM (`n_leapfrog == 0`) on the fine target.

    Operates on either a single-fidelity target or a `MeteredMultiFidelityOracle` (fine level `-1`).
    """
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    is_mf = isinstance(target, MeteredMultiFidelityOracle)
    if is_mf:
        target.reset_telemetry()

    x = np.zeros(dim, dtype=np.float64) if init is None else np.asarray(init, dtype=np.float64).copy()
    if not np.all(np.isfinite(x)):
        raise ValueError("initial state must be finite")
    total_iters = n_warmup + n_draws
    draws = np.empty((n_draws, dim), dtype=np.float64)
    accepted = 0
    fine_calls = 0

    t0 = time.perf_counter()

    if n_leapfrog > 0:
        def _val_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal fine_calls
            fine_calls += 1
            if is_mf:
                return target.log_density_gradient(th, level=-1)
            return target.log_density_gradient(th)

        cur_lp, cur_g = _val_grad(x)
        if not (math.isfinite(cur_lp) and np.all(np.isfinite(cur_g))):
            raise ValueError("initial state has non-finite log density or gradient")
        for it in range(total_iters):
            p0 = rng.standard_normal(dim)
            q = x.copy()
            p = p0 + 0.5 * step_size * cur_g
            valid = math.isfinite(cur_lp) and np.all(np.isfinite(cur_g))
            prop_lp = cur_lp
            prop_g = cur_g
            if valid:
                for lf in range(n_leapfrog):
                    q = q + step_size * p
                    prop_lp, prop_g = _val_grad(q)
                    if not (math.isfinite(prop_lp) and np.all(np.isfinite(prop_g))):
                        valid = False
                        break
                    if lf < n_leapfrog - 1:
                        p = p + step_size * prop_g
                if valid:
                    p = p + 0.5 * step_size * prop_g
            if valid:
                log_alpha = (prop_lp - 0.5 * float(np.dot(p, p))) - (
                    cur_lp - 0.5 * float(np.dot(p0, p0))
                )
                if math.isfinite(log_alpha) and math.log(rng.random()) < min(0.0, log_alpha):
                    x = q
                    cur_lp = prop_lp
                    cur_g = prop_g
                    if it >= n_warmup:
                        accepted += 1
            if it >= n_warmup:
                draws[it - n_warmup] = x
    else:
        def _val(th: np.ndarray) -> float:
            nonlocal fine_calls
            fine_calls += 1
            if is_mf:
                return target.log_density(th, level=-1)
            return float(target.log_density(th))

        cur_lp = _val(x)
        if not math.isfinite(cur_lp):
            raise ValueError("initial state has non-finite log density")
        for it in range(total_iters):
            prop = x + step_size * rng.standard_normal(dim)
            prop_lp = _val(prop)
            if math.isfinite(prop_lp):
                log_alpha = prop_lp - cur_lp
                if math.log(rng.random()) < min(0.0, log_alpha):
                    x = prop
                    cur_lp = prop_lp
                    if it >= n_warmup:
                        accepted += 1
            if it >= n_warmup:
                draws[it - n_warmup] = x

    wall_s = time.perf_counter() - t0
    oracle_counts = target.oracle_counts() if is_mf else {"fine_evals": fine_calls}
    wall_by_level = target.wall_seconds_by_level() if is_mf else {0: wall_s}
    method_id = "euclidean_hmc_fine" if n_leapfrog > 0 else "euclidean_rwm_fine"
    return SciMLSamplerResult(
        method_id=method_id,
        case_id=str(target.case_id),
        draws=draws,
        wall_seconds=wall_s,
        accept_rate=accepted / max(1, n_draws),
        fine_calls=target.fine_calls if is_mf else fine_calls,
        coarse_calls=0,
        oracle_counts=oracle_counts,
        wall_seconds_by_level=wall_by_level,
    )


def run_pcn_function_space(
    target: Any,
    *,
    n_draws: int = 200,
    n_warmup: int = 60,
    beta: float = 0.25,
    fine_level: int = -1,
    init: np.ndarray | None = None,
    seed: int = 0,
) -> SciMLSamplerResult:
    """Preconditioned Crank-Nicolson (pCN) dimension-independent kernel (`harlequin` #26).

    For whitened Gaussian prior theta ~ N(0, I_d):
        theta' = sqrt(1 - beta^2) * theta + beta * xi,   xi ~ N(0, I_d)
        alpha  = min(1, exp(log_lik(theta') - log_lik(theta)))
    Prior cancels identically, yielding resolution-invariant acceptance as d -> inf.
    """
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"pCN beta must be in (0, 1], got {beta}")
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    is_mf = isinstance(target, MeteredMultiFidelityOracle)
    if is_mf:
        target.reset_telemetry()
    c_prev = math.sqrt(max(0.0, 1.0 - beta * beta))

    x = np.zeros(dim, dtype=np.float64) if init is None else np.asarray(init, dtype=np.float64).copy()
    if not np.all(np.isfinite(x)):
        raise ValueError("initial state must be finite")
    total_iters = n_warmup + n_draws
    draws = np.empty((n_draws, dim), dtype=np.float64)
    accepted = 0
    fine_calls = 0

    t0 = time.perf_counter()
    cur_ll = _eval_log_likelihood(target, x, level=fine_level if is_mf else None)
    fine_calls += 1
    if not math.isfinite(cur_ll):
        raise ValueError("initial state has non-finite log likelihood")

    for it in range(total_iters):
        prop = c_prev * x + beta * rng.standard_normal(dim)
        prop_ll = _eval_log_likelihood(target, prop, level=fine_level if is_mf else None)
        fine_calls += 1
        if math.isfinite(prop_ll):
            log_alpha = prop_ll - cur_ll
            if math.log(rng.random()) < min(0.0, log_alpha):
                x = prop
                cur_ll = prop_ll
                if it >= n_warmup:
                    accepted += 1
        if it >= n_warmup:
            draws[it - n_warmup] = x

    wall_s = time.perf_counter() - t0
    if is_mf:
        fine_idx = target.n_levels + fine_level if fine_level < 0 else fine_level
        reported_fine_calls = target.level_stats[fine_idx].total_calls
        oracle_counts = target.oracle_counts()
        wall_by_level = target.wall_seconds_by_level()
    else:
        reported_fine_calls = fine_calls
        oracle_counts = {"fine_evals": fine_calls}
        wall_by_level = {0: wall_s}
    return SciMLSamplerResult(
        method_id="pcn_function_space",
        case_id=str(target.case_id),
        draws=draws,
        wall_seconds=wall_s,
        accept_rate=accepted / max(1, n_draws),
        fine_calls=reported_fine_calls,
        coarse_calls=0,
        oracle_counts=oracle_counts,
        wall_seconds_by_level=wall_by_level,
    )


def run_multifidelity_delayed_acceptance(
    oracle: MeteredMultiFidelityOracle,
    *,
    n_draws: int = 200,
    n_warmup: int = 60,
    step_size: float = 0.25,
    coarse_level: int = 0,
    fine_level: int = -1,
    use_pcn_proposal: bool = False,
    init: np.ndarray | None = None,
    seed: int = 0,
) -> SciMLSamplerResult:
    """Two-stage coarse-screen / fine-correction Delayed-Acceptance MH (`harlequin` #29 & #07).

    Exact detailed balance with respect to the fine-level posterior pi_f:
    - Stage 1 (coarse): alpha_1 = min(1, exp(delta_c)). Rejected proposals never call fine!
    - Stage 2 (fine):   alpha_2 = min(1, exp(delta_f - delta_c)).
    Uses `MeteredMultiFidelityOracle` to track per-level call counts and real end-to-end wall time.
    """
    if not isinstance(oracle, MeteredMultiFidelityOracle):
        raise TypeError("run_multifidelity_delayed_acceptance requires a MeteredMultiFidelityOracle")
    rng = np.random.default_rng(seed)
    dim = oracle.dim
    oracle.reset_telemetry()

    if use_pcn_proposal:
        if not (0.0 < step_size <= 1.0):
            raise ValueError(f"pCN step_size (beta) must be in (0, 1], got {step_size}")
        c_prev = math.sqrt(max(0.0, 1.0 - step_size * step_size))
    else:
        c_prev = 1.0

    def _eval_coarse(th: np.ndarray) -> float:
        raw = oracle.log_density(th, level=coarse_level)
        if not math.isfinite(raw):
            return float("-inf")
        return raw - _std_normal_log_prior(th) if use_pcn_proposal else raw

    def _eval_fine(th: np.ndarray) -> float:
        raw = oracle.log_density(th, level=fine_level)
        if not math.isfinite(raw):
            return float("-inf")
        return raw - _std_normal_log_prior(th) if use_pcn_proposal else raw

    x = np.zeros(dim, dtype=np.float64) if init is None else np.asarray(init, dtype=np.float64).copy()
    if not np.all(np.isfinite(x)):
        raise ValueError("initial state must be finite")
    total_iters = n_warmup + n_draws
    draws = np.empty((n_draws, dim), dtype=np.float64)

    s1_accepts = 0
    s2_attempts = 0
    s2_accepts = 0

    t0 = time.perf_counter()
    cur_c = _eval_coarse(x)
    cur_f = _eval_fine(x)
    if not math.isfinite(cur_f):
        raise ValueError("initial state has non-finite fine log density")

    for it in range(total_iters):
        if use_pcn_proposal:
            prop = c_prev * x + step_size * rng.standard_normal(dim)
        else:
            prop = x + step_size * rng.standard_normal(dim)

        prop_c = _eval_coarse(prop)
        in_sample = it >= n_warmup
        both_coarse_finite = math.isfinite(cur_c) and math.isfinite(prop_c)

        if both_coarse_finite:
            # Standard 2-stage delayed acceptance (symmetric condition: both coarse finite)
            delta_c = prop_c - cur_c
            if math.log(rng.random()) < min(0.0, delta_c):
                if in_sample:
                    s1_accepts += 1
                    s2_attempts += 1
                prop_f = _eval_fine(prop)
                if math.isfinite(prop_f):
                    delta_f = prop_f - cur_f
                    if math.log(rng.random()) < min(0.0, delta_f - delta_c):
                        x = prop
                        cur_c = prop_c
                        cur_f = prop_f
                        if in_sample:
                            s2_accepts += 1
        else:
            # Symmetric fine-only MH fallback whenever either endpoint fails the coarse solve:
            # preserves exact detailed balance and reachability of all fine-supported states.
            if in_sample:
                s1_accepts += 1
                s2_attempts += 1
            prop_f = _eval_fine(prop)
            if math.isfinite(prop_f):
                delta_f = prop_f - cur_f
                if math.log(rng.random()) < min(0.0, delta_f):
                    x = prop
                    cur_c = prop_c
                    cur_f = prop_f
                    if in_sample:
                        s2_accepts += 1
        if in_sample:
            draws[it - n_warmup] = x

    wall_s = time.perf_counter() - t0
    stats = oracle.level_stats
    coarse_idx = oracle.n_levels + coarse_level if coarse_level < 0 else coarse_level
    fine_idx = oracle.n_levels + fine_level if fine_level < 0 else fine_level
    return SciMLSamplerResult(
        method_id="multifidelity_delayed_acceptance",
        case_id=oracle.case_id,
        draws=draws,
        wall_seconds=wall_s,
        accept_rate=s2_accepts / max(1, n_draws),
        fine_calls=stats[fine_idx].total_calls,
        coarse_calls=stats[coarse_idx].total_calls,
        stage1_accept_rate=s1_accepts / max(1, n_draws),
        stage2_accept_rate=(s2_accepts / s2_attempts) if s2_attempts > 0 else 0.0,
        oracle_counts=oracle.oracle_counts(),
        wall_seconds_by_level=oracle.wall_seconds_by_level(),
    )


def demonstrate_straggler_survivorship_bias(
    target: Any,
    *,
    n_proposals: int = 80,
    proposal_scale: float = 0.30,
    drop_quantile: float = 0.65,
    eval_fn: Callable[[np.ndarray], tuple[float, int]] | None = None,
    backend: str = "scipy_fp64",
    seed: int = 20260505,
) -> StragglerBiasReport:
    """Demonstrate straggler survivorship bias on stiff ODEs (`harlequin` #107).

    Draws proposals q(theta) = N(0, proposal_scale^2 I), evaluates real `(log_prob, num_steps)`,
    and compares:
    - Complete-sample self-normalized importance estimate over ALL completed proposals
      (asymptotically unbiased; finite-sample ESS reported explicitly), vs.
    - Naive straggler-dropping estimate that discards proposals with `num_steps > step_cutoff`,
      forcing all target posterior mass above `step_cutoff` (`dropped_posterior_mass`) to zero.
    """
    rng = np.random.default_rng(seed)
    dim = int(target.dim)
    proposals = rng.normal(0.0, proposal_scale, size=(n_proposals, dim))

    fn = target.log_prob_and_steps if eval_fn is None else eval_fn
    lps = np.empty(n_proposals, dtype=np.float64)
    steps = np.empty(n_proposals, dtype=np.int64)
    for i in range(n_proposals):
        lp, st = fn(proposals[i])
        lps[i] = float(lp)
        steps[i] = int(st)

    finite_mask = np.isfinite(lps)
    if int(np.sum(finite_mask)) < 4:
        raise RuntimeError(f"Too few finite proposals ({int(np.sum(finite_mask))}) for straggler test")

    # Proposal log density q(theta) = N(0, proposal_scale^2 I)
    log_q = (
        -0.5 * np.sum((proposals / proposal_scale) ** 2, axis=1)
        - dim * (math.log(proposal_scale) + 0.5 * math.log(2.0 * math.pi))
    )
    log_w = lps - log_q

    def _snis_weights(mask: np.ndarray) -> np.ndarray:
        lw = log_w[mask]
        lw_shift = lw - float(np.max(lw))
        w = np.exp(lw_shift)
        return w / float(np.sum(w))

    w_full = _snis_weights(finite_mask)
    complete_mean = w_full @ proposals[finite_mask]
    complete_ess = 1.0 / float(np.sum(w_full * w_full))

    finite_idx = np.flatnonzero(finite_mask)
    finite_steps = steps[finite_idx]
    step_cutoff = int(math.floor(float(np.quantile(finite_steps, drop_quantile))))
    kept_mask = finite_mask & (steps <= step_cutoff)
    if int(np.sum(kept_mask)) < 2:
        # Fallback: pick the smallest step cutoff that retains at least 2 finite proposals
        # without dropping any samples tied at `step_cutoff`.
        sorted_steps = np.sort(finite_steps)
        k_keep = min(sorted_steps.size - 1, max(1, sorted_steps.size // 4 - 1))
        step_cutoff = int(sorted_steps[k_keep])
        kept_mask = finite_mask & (steps <= step_cutoff)

    w_naive = _snis_weights(kept_mask)
    naive_mean = w_naive @ proposals[kept_mask]
    naive_ess = 1.0 / float(np.sum(w_naive * w_naive))
    bias_vec = naive_mean - complete_mean

    # Target posterior mass residing above step_cutoff (forced to 0.0 by naive dropping)
    dropped_in_finite = ~kept_mask[finite_mask]
    dropped_mass = float(np.sum(w_full[dropped_in_finite]))

    min_st = int(np.min(finite_steps))
    med_st = float(np.median(finite_steps))
    p90_st = float(np.quantile(finite_steps, 0.90))
    max_st = int(np.max(finite_steps))

    return StragglerBiasReport(
        case_id=str(target.case_id),
        backend=backend,
        n_proposals=n_proposals,
        n_finite=int(np.sum(finite_mask)),
        step_cutoff=step_cutoff,
        n_dropped=int(np.sum(finite_mask & ~kept_mask)),
        min_steps=min_st,
        median_steps=med_st,
        p90_steps=p90_st,
        max_steps=max_st,
        max_to_median_ratio=(max_st / med_st) if med_st > 0 else 1.0,
        complete_mean=complete_mean,
        naive_dropped_mean=naive_mean,
        bias_vector=bias_vec,
        l2_bias=float(np.linalg.norm(bias_vec)),
        max_abs_bias=float(np.max(np.abs(bias_vec))),
        complete_ess=complete_ess,
        naive_ess=naive_ess,
        dropped_posterior_mass=dropped_mass,
    )
