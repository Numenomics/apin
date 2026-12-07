"""Exact-start stationarity & reversibility gate for MCMC / transition kernels (Paper 02).

Standard marginal/MMD accuracy metrics on short chains cannot catch subtle detailed-balance
or non-reversible guard violations (which often run *faster* than exact kernels). Starting a
batch of independent chains from exact target draws and applying K transition steps must
preserve the target law; any statistically significant drift in asinh-transformed energy
distance flags an invariance failure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class StationarityReport:
    """Result of a verifier-owned exact-start stationarity (and optional reversibility) gate."""

    case_id: str
    n_particles: int
    n_steps: int
    energy_distance: float
    p_value: float
    alpha: float
    passed: bool
    transform: str
    mean_shift_sd: float
    reversibility_energy_distance: float | None = None
    reversibility_p_value: float | None = None
    reversibility_passed: bool | None = None
    verifier_generated: bool = True


@dataclass(frozen=True)
class ReversibilityReport:
    """Result of an exact-start detailed-balance / reversibility test on transition pairs (X_0, X_T) vs (X_T, X_0)."""

    case_id: str
    n_particles: int
    n_steps: int
    energy_distance: float
    p_value: float
    alpha: float
    passed: bool
    transform: str
    verifier_generated: bool = True


def _asinh_standardize_pooled(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit asinh location/scale on the pooled sample so permutations remain strictly exchangeable."""
    pooled = np.vstack([x, y])
    med = np.median(pooled, axis=0)
    mad = np.median(np.abs(pooled - med), axis=0)
    scale = np.where(mad > 1e-12, 1.4826 * mad, np.std(pooled, axis=0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    return np.arcsinh((x - med) / scale), np.arcsinh((y - med) / scale)


def energy_distance_permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_permutations: int = 199,
    use_asinh: bool = True,
    seed: int = 202607,
) -> tuple[float, float]:
    """Two-sample energy distance and exact Monte Carlo permutation p-value."""
    xa = np.atleast_2d(np.asarray(x, dtype=np.float64))
    ya = np.atleast_2d(np.asarray(y, dtype=np.float64))
    if xa.shape[1] != ya.shape[1]:
        raise ValueError(f"dimension mismatch: {xa.shape} vs {ya.shape}")
    if xa.shape[0] < 4 or ya.shape[0] < 4:
        raise ValueError("need at least 4 samples per group for stationarity test")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return math.inf, 0.0

    if use_asinh:
        xa, ya = _asinh_standardize_pooled(xa, ya)

    z = np.vstack([xa, ya])
    n = xa.shape[0]
    m = ya.shape[0]
    # Vectorized pairwise Euclidean distance matrix
    sq = np.sum(z * z, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (z @ z.T), 0.0)
    dist = np.sqrt(d2)

    def _stat(idx_a: np.ndarray, idx_b: np.ndarray) -> float:
        d_ab = float(dist[np.ix_(idx_a, idx_b)].mean())
        d_aa = float(dist[np.ix_(idx_a, idx_a)].mean())
        d_bb = float(dist[np.ix_(idx_b, idx_b)].mean())
        return max(0.0, 2.0 * d_ab - d_aa - d_bb)

    idx_x = np.arange(n)
    idx_y = np.arange(n, n + m)
    obs = _stat(idx_x, idx_y)

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n + m)
        if _stat(perm[:n], perm[n:]) >= obs - 1e-15:
            ge += 1
    p_val = float((ge + 1) / (n_permutations + 1))
    return float(obs), p_val


def check_exact_start_stationarity(
    *,
    case_id: str,
    exact_sampler: Callable[[np.random.Generator, int], np.ndarray],
    kernel_advance: Callable[[np.ndarray, int, np.random.Generator], np.ndarray],
    n_particles: int = 128,
    n_steps: int = 40,
    alpha: float = 0.01,
    n_permutations: int = 199,
    use_asinh: bool = True,
    seed: int = 202607,
) -> StationarityReport:
    """Test whether `kernel_advance` preserves exact target draws over `n_steps` transitions."""
    rng = np.random.default_rng(seed)
    start_draws = np.asarray(exact_sampler(rng, n_particles), dtype=np.float64)
    ref_draws = np.asarray(exact_sampler(rng, n_particles), dtype=np.float64)
    end_draws = np.asarray(kernel_advance(start_draws.copy(), n_steps, rng), dtype=np.float64)

    if end_draws.shape != start_draws.shape or not np.all(np.isfinite(end_draws)):
        return StationarityReport(
            case_id=case_id,
            n_particles=n_particles,
            n_steps=n_steps,
            energy_distance=math.inf,
            p_value=0.0,
            alpha=alpha,
            passed=False,
            transform="asinh_mad" if use_asinh else "raw",
            mean_shift_sd=math.inf,
        )

    ed, p_val = energy_distance_permutation_test(
        end_draws,
        ref_draws,
        n_permutations=n_permutations,
        use_asinh=use_asinh,
        seed=seed + 17,
    )
    ref_sd = np.maximum(np.std(ref_draws, axis=0), 1e-12)
    mean_shift = float(np.max(np.abs(np.mean(end_draws, axis=0) - np.mean(ref_draws, axis=0)) / ref_sd))
    return StationarityReport(
        case_id=case_id,
        n_particles=n_particles,
        n_steps=n_steps,
        energy_distance=ed,
        p_value=p_val,
        alpha=alpha,
        passed=bool(p_val >= alpha),
        transform="asinh_mad" if use_asinh else "raw",
        mean_shift_sd=mean_shift,
    )


def check_exact_start_reversibility(
    *,
    case_id: str,
    exact_sampler: Callable[[np.random.Generator, int], np.ndarray],
    kernel_advance: Callable[[np.ndarray, int, np.random.Generator], np.ndarray],
    n_particles: int = 128,
    n_steps: int = 1,
    alpha: float = 0.01,
    n_permutations: int = 199,
    use_asinh: bool = True,
    seed: int = 202607,
) -> ReversibilityReport:
    """Test detailed balance / reversibility: `(X_0, X_T) ==_d (X_T, X_0)` for `X_0 ~ pi`.

    Uses two independent particle batches `A` and `B` drawn from `exact_sampler` so the
    forward joint sample `[(X_0^A, X_T^A)]` and reversed joint sample `[(X_T^B, X_0^B)]`
    are strictly independent under the permutation null. Catches stationary-but-nonreversible
    kernels (e.g. deterministic 90-degree Gaussian rotations) that pass marginal stationarity.
    """
    rng = np.random.default_rng(seed)
    x0_a = np.asarray(exact_sampler(rng, n_particles), dtype=np.float64)
    x0_b = np.asarray(exact_sampler(rng, n_particles), dtype=np.float64)
    xt_a = np.asarray(kernel_advance(x0_a.copy(), n_steps, rng), dtype=np.float64)
    xt_b = np.asarray(kernel_advance(x0_b.copy(), n_steps, rng), dtype=np.float64)

    if (
        xt_a.shape != x0_a.shape
        or xt_b.shape != x0_b.shape
        or not (np.all(np.isfinite(xt_a)) and np.all(np.isfinite(xt_b)))
    ):
        return ReversibilityReport(
            case_id=case_id,
            n_particles=n_particles,
            n_steps=n_steps,
            energy_distance=math.inf,
            p_value=0.0,
            alpha=alpha,
            passed=False,
            transform="asinh_mad" if use_asinh else "raw",
        )

    fwd_pairs = np.hstack([x0_a, xt_a])
    rev_pairs = np.hstack([xt_b, x0_b])
    ed, p_val = energy_distance_permutation_test(
        fwd_pairs,
        rev_pairs,
        n_permutations=n_permutations,
        use_asinh=use_asinh,
        seed=seed + 31,
    )
    return ReversibilityReport(
        case_id=case_id,
        n_particles=n_particles,
        n_steps=n_steps,
        energy_distance=ed,
        p_value=p_val,
        alpha=alpha,
        passed=bool(p_val >= alpha),
        transform="asinh_mad" if use_asinh else "raw",
    )


def run_verifier_invariance_gate(
    *,
    case_id: str,
    exact_sampler: Callable[[np.random.Generator, int], np.ndarray],
    kernel_advance: Callable[[np.ndarray, int, np.random.Generator], np.ndarray],
    require_reversibility: bool = False,
    n_particles: int = 128,
    n_steps_stationarity: int = 40,
    n_steps_reversibility: int = 1,
    alpha: float = 0.01,
    n_permutations: int = 199,
    use_asinh: bool = True,
    seed: int = 202607,
) -> StationarityReport:
    """Verifier entry point generating a case-bound stationarity (+ optional reversibility) report."""
    st = check_exact_start_stationarity(
        case_id=case_id,
        exact_sampler=exact_sampler,
        kernel_advance=kernel_advance,
        n_particles=n_particles,
        n_steps=n_steps_stationarity,
        alpha=alpha,
        n_permutations=n_permutations,
        use_asinh=use_asinh,
        seed=seed,
    )
    if not require_reversibility:
        return st
    rev = check_exact_start_reversibility(
        case_id=case_id,
        exact_sampler=exact_sampler,
        kernel_advance=kernel_advance,
        n_particles=n_particles,
        n_steps=n_steps_reversibility,
        alpha=alpha,
        n_permutations=n_permutations,
        use_asinh=use_asinh,
        seed=seed + 101,
    )
    return StationarityReport(
        case_id=case_id,
        n_particles=st.n_particles,
        n_steps=st.n_steps,
        energy_distance=st.energy_distance,
        p_value=st.p_value,
        alpha=st.alpha,
        passed=bool(st.passed and rev.passed),
        transform=st.transform,
        mean_shift_sd=st.mean_shift_sd,
        reversibility_energy_distance=rev.energy_distance,
        reversibility_p_value=rev.p_value,
        reversibility_passed=rev.passed,
        verifier_generated=True,
    )
