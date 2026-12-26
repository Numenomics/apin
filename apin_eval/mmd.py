"""Bounded Gaussian-kernel MMD on 1-to-1 robustly transformed coordinates (asinh-MMD).

Implements V3_SPEC Section 3.3:
- z_j = asinh((x_j - m_j) / s_j), with medians m_j, positive robust scales s_j,
  and Gaussian kernel bandwidths frozen from an independent reference split.
- Explicit handling of constant coordinates (scale=1.0, flagged in is_constant).
- Exact weighted empirical V-statistic MMD, mathematically invariant to duplicating
  particles and splitting their weights.
- Calibrated against a predeclared material defect at the evaluation draw budget;
  marked diagnostic-only automatically if underpowered on a case.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np

from .metrics import normalize_weights

MMDStatus = Literal["active", "diagnostic_only"]


@dataclass(frozen=True)
class AsinhTransform:
    """Frozen 1-to-1 robust coordinate map z_j = asinh((x_j - m_j) / s_j)."""

    medians: np.ndarray
    scales: np.ndarray
    is_constant: np.ndarray

    @classmethod
    def fit(cls, ref_calib: np.ndarray) -> AsinhTransform:
        x = np.asarray(ref_calib, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError(f"ref_calib must be 2D with >=2 rows, got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("ref_calib contains non-finite values")
        # Overflow-safe median: 0.5*x avoids (1e308 + 1e308)/2 overflow on even-length inputs.
        medians = 2.0 * np.median(0.5 * x, axis=0)
        # Overflow-safe centered differences: half_dx = 0.5*x - 0.5*m cannot overflow float64.
        half_dx = 0.5 * x - 0.5 * medians[None, :]
        half_mad = np.median(np.abs(half_dx), axis=0)
        scales = 2.0 * 1.4826 * half_mad

        # Fallback for discrete/zero-MAD coordinates: IQR / 1.349, then centered std
        zero = scales <= 0.0
        if np.any(zero):
            q75 = np.quantile(half_dx[:, zero], 0.75, axis=0)
            q25 = np.quantile(half_dx[:, zero], 0.25, axis=0)
            scales[zero] = 2.0 * (q75 - q25) / 1.3489795

        still_zero = scales <= 0.0
        if np.any(still_zero):
            # Scale down before squaring so extreme finite values cannot overflow std
            hd = half_dx[:, still_zero]
            peak = np.max(np.abs(hd), axis=0)
            safe_peak = np.where(peak > 0.0, peak, 1.0)
            scales[still_zero] = 2.0 * peak * np.std(hd / safe_peak[None, :], axis=0)

        # Cap any overflowed scale to float64 max/4 so scales are always finite positive
        scales = np.where(np.isfinite(scales), scales, 1e307)
        is_constant = scales <= 0.0
        scales = np.where(is_constant, 1.0, scales)
        return cls(medians=medians, scales=scales, is_constant=is_constant)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Overflow-safe 1-to-1 map z_j = asinh((x_j - m_j) / s_j) for all finite float64 inputs."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.medians):
            raise ValueError(f"expected shape (N, {len(self.medians)}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("input draws contain non-finite values")
        # half_dx = (x - m) / 2 is guaranteed finite for all finite float64 x, m.
        half_dx = 0.5 * arr - 0.5 * self.medians[None, :]
        abs_half = np.abs(half_dx)
        s_bcast = np.broadcast_to(self.scales[None, :], arr.shape)
        # Use asymptotic branch whenever |dx/s| > 2e100 (checked in log space so s*1e100 never overflows)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_ratio = np.where(abs_half > 0.0, np.log(abs_half) - np.log(s_bcast), -np.inf)
        large = log_ratio > 230.0  # exp(230) ~ 7.7e99
        out = np.empty_like(arr, dtype=np.float64)
        if np.any(~large):
            # 2 * (half_dx / s) stays well below 1e101 on ~large, so division cannot overflow
            u = 2.0 * (half_dx[~large] / s_bcast[~large])
            out[~large] = np.arcsinh(u)
        if np.any(large):
            # For |u| >= 2e100, asinh(u) == sign(u) * log(2|u|) == sign(half_dx) * (log(4) + log(|half_dx|/s))
            out[large] = np.sign(half_dx[large]) * (math.log(4.0) + log_ratio[large])
        return out


def median_bandwidths(
    z_calib: np.ndarray,
    multipliers: Sequence[float] = (0.5, 1.0, 2.0),
    max_points: int = 1000,
) -> tuple[float, ...]:
    """Compute frozen multi-scale Gaussian kernel bandwidths from an independent reference split."""
    z = np.asarray(z_calib, dtype=np.float64)
    n = z.shape[0]
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        z = z[idx]
    sq_norms = np.sum(z * z, axis=1)
    d2 = np.maximum(0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (z @ z.T))
    tri = d2[np.triu_indices(len(z), k=1)]
    pos = tri[tri > 0.0]
    med = math.sqrt(float(np.median(pos))) if pos.size > 0 else 1.0
    if not (med > 0.0 and math.isfinite(med)):
        med = 1.0
    return tuple(float(m * med) for m in multipliers)


def _accumulate_gaussian_kernel(d2: np.ndarray, inv_2s2: np.ndarray, inv_l: float) -> np.ndarray:
    """Evaluate (1/L) * sum_k exp(-inv_2s2[k] * d2).

    Fast path for the standard geometric (0.5, 1.0, 2.0) bandwidth multipliers where
    inv_2s2 = [16*c, 4*c, c]: computes a single exp(-c * d2) and derives the other two
    scales via 4 squarings (v^4, v^16), matching 3 separate exp calls to <1e-15.
    """
    if len(inv_2s2) == 3:
        c0, c1, c2 = float(inv_2s2[0]), float(inv_2s2[1]), float(inv_2s2[2])
        if c2 > 0.0 and abs(c1 - 4.0 * c2) <= 1e-12 * c1 and abs(c0 - 16.0 * c2) <= 1e-12 * c0:
            v = np.exp(-c2 * d2)
            v2 = v * v
            v4 = v2 * v2
            v8 = v4 * v4
            v16 = v8 * v8
            out = v + v4
            out += v16
            out *= inv_l
            return out
    k_blk = np.zeros_like(d2)
    for c in inv_2s2:
        k_blk += np.exp(-c * d2)
    k_blk *= inv_l
    return k_blk


def _kernel_quadratic_form(
    a: np.ndarray,
    wa: np.ndarray,
    b: np.ndarray,
    wb: np.ndarray,
    inv_2s2: np.ndarray,
    block_size: int = 1024,
) -> float:
    """Compute wa^T K(a, b) wb using multi-scale Gaussian kernel in memory-bounded blocks."""
    n_a = a.shape[0]
    n_b = b.shape[0]
    norm_a = np.sum(a * a, axis=1)
    norm_b = np.sum(b * b, axis=1)
    inv_l = 1.0 / len(inv_2s2)
    total = 0.0

    symmetric = (a is b) and (wa is wb)
    for i0 in range(0, n_a, block_size):
        i1 = min(n_a, i0 + block_size)
        ai = a[i0:i1]
        wai = wa[i0:i1]
        na = norm_a[i0:i1, None]
        j_start = i0 if symmetric else 0
        for j0 in range(j_start, n_b, block_size):
            j1 = min(n_b, j0 + block_size)
            bj = b[j0:j1]
            wbj = wb[j0:j1]
            d2 = np.maximum(0.0, na + norm_b[None, j0:j1] - 2.0 * (ai @ bj.T))
            k_blk = _accumulate_gaussian_kernel(d2, inv_2s2, inv_l)
            blk_val = float(wai @ (k_blk @ wbj))
            if symmetric and j0 > i0:
                total += 2.0 * blk_val
            else:
                total += blk_val
    return total


def _kernel_row_weighted_sum(
    a: np.ndarray,
    wa: np.ndarray,
    b: np.ndarray,
    inv_2s2: np.ndarray,
    block_size: int = 1024,
) -> np.ndarray:
    """Compute vector v_b = wa^T K(a, b) of shape (len(b),) in memory-bounded blocks."""
    n_a = a.shape[0]
    n_b = b.shape[0]
    norm_a = np.sum(a * a, axis=1)
    norm_b = np.sum(b * b, axis=1)
    inv_l = 1.0 / len(inv_2s2)
    out = np.zeros(n_b, dtype=np.float64)
    for i0 in range(0, n_a, block_size):
        i1 = min(n_a, i0 + block_size)
        ai = a[i0:i1]
        wai = wa[i0:i1]
        na = norm_a[i0:i1, None]
        for j0 in range(0, n_b, block_size):
            j1 = min(n_b, j0 + block_size)
            bj = b[j0:j1]
            d2 = np.maximum(0.0, na + norm_b[None, j0:j1] - 2.0 * (ai @ bj.T))
            k_blk = _accumulate_gaussian_kernel(d2, inv_2s2, inv_l)
            out[j0:j1] += wai @ k_blk
    return out


def weighted_mmd(
    z_cand: np.ndarray,
    w_cand: np.ndarray,
    z_ref: np.ndarray,
    w_ref: np.ndarray,
    bandwidths: Sequence[float],
    *,
    ref_self_term: float | None = None,
) -> float:
    """Bounded multi-scale Gaussian-kernel MMD on weighted empirical distributions.

    Uses the full V-statistic quadratic form w_c^T K_cc w_c + w_r^T K_rr w_r - 2 w_c^T K_cr w_r,
    which is strictly invariant to duplicating particles and splitting their weights.
    """
    inv_2s2 = np.array([1.0 / (2.0 * s * s) for s in bandwidths], dtype=np.float64)
    k_cc = _kernel_quadratic_form(z_cand, w_cand, z_cand, w_cand, inv_2s2)
    k_rr = (
        float(ref_self_term)
        if ref_self_term is not None
        else _kernel_quadratic_form(z_ref, w_ref, z_ref, w_ref, inv_2s2)
    )
    k_cr = _kernel_quadratic_form(z_cand, w_cand, z_ref, w_ref, inv_2s2)
    mmd2 = k_cc + k_rr - 2.0 * k_cr
    if not math.isfinite(mmd2):
        raise ValueError("non-finite MMD quadratic form")
    return math.sqrt(max(0.0, mmd2))


@dataclass(frozen=True)
class MMDCalibration:
    """Frozen asinh-MMD calibrator and material-defect power check for one case."""

    transform: AsinhTransform
    bandwidths: tuple[float, ...]
    z_ref_eval: np.ndarray
    w_ref_eval: np.ndarray
    ref_self_term: float
    defect_description: str
    threshold: float
    power: float
    min_power: float
    alpha: float
    status: MMDStatus
    clean_median: float
    clean_q95: float
    defect_median: float
    defect_q05: float
    mmd_mcse: float = 0.0
    calibration_note: str = ""
    # Shared reference bootstrap replicates for directional paired uncertainty propagation:
    # ref_rep_weights has shape (B, N_ref); ref_rep_self_terms has shape (B,).
    ref_rep_weights: np.ndarray | None = None
    ref_rep_self_terms: np.ndarray | None = None

    def score(self, draws: np.ndarray, log_weights: np.ndarray | None = None) -> float:
        mmd, _ = self.score_with_replicates(draws, log_weights)
        return mmd

    def score_with_replicates(
        self, draws: np.ndarray, log_weights: np.ndarray | None = None
    ) -> tuple[float, tuple[float, ...]]:
        """Compute point MMD and MMD against each shared reference replicate in one kernel pass."""
        x = np.asarray(draws, dtype=np.float64)
        w = normalize_weights(x.shape[0], log_weights)
        keep = w > 0.0
        if not np.all(keep):
            x = x[keep]
            w = w[keep]
        z = self.transform.transform(x)
        inv_2s2 = np.array([1.0 / (2.0 * s * s) for s in self.bandwidths], dtype=np.float64)
        k_cc = _kernel_quadratic_form(z, w, z, w, inv_2s2)
        v_r = _kernel_row_weighted_sum(z, w, self.z_ref_eval, inv_2s2)
        k_cr = float(v_r @ self.w_ref_eval)
        mmd2 = k_cc + self.ref_self_term - 2.0 * k_cr
        if not math.isfinite(mmd2):
            raise ValueError("non-finite MMD quadratic form")
        mmd = math.sqrt(max(0.0, mmd2))

        if self.ref_rep_weights is None or self.ref_rep_self_terms is None:
            return mmd, ()
        k_cr_reps = self.ref_rep_weights @ v_r
        mmd2_reps = k_cc + self.ref_rep_self_terms - 2.0 * k_cr_reps
        if not np.all(np.isfinite(mmd2_reps)):
            raise ValueError("non-finite replicate MMD quadratic form")
        reps = tuple(float(math.sqrt(max(0.0, float(v)))) for v in mmd2_reps)
        return mmd, reps


def _kernel_quadratic_forms_batched(
    z: np.ndarray,
    weights: np.ndarray,
    inv_2s2: np.ndarray,
    block_size: int = 1024,
) -> np.ndarray:
    """Compute w_m^T K(z, z) w_m for all rows w_m of `weights` in a single blocked symmetric pass.

    Uses BLAS-3 matrix multiplication (`k_blk @ wj.T`) so `M` weight vectors share one kernel
    evaluation instead of recomputing the `N x N` distance matrix and `exp` evaluations `M` times.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weights must be 2D (M, N), got shape {w.shape}")
    m = w.shape[0]
    n = z.shape[0]
    if w.shape[1] != n:
        raise ValueError(f"weights width {w.shape[1]} does not match len(z)={n}")
    if m == 0:
        return np.empty(0, dtype=np.float64)
    totals = np.zeros(m, dtype=np.float64)
    if n == 0:
        return totals

    norm_z = np.sum(z * z, axis=1)
    inv_l = 1.0 / len(inv_2s2)

    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        zi = z[i0:i1]
        wi = w[:, i0:i1]  # (M, bi)
        ni = norm_z[i0:i1, None]
        for j0 in range(i0, n, block_size):
            j1 = min(n, j0 + block_size)
            zj = z[j0:j1]
            wj = w[:, j0:j1]  # (M, bj)
            d2 = np.maximum(0.0, ni + norm_z[None, j0:j1] - 2.0 * (zi @ zj.T))
            k_blk = _accumulate_gaussian_kernel(d2, inv_2s2, inv_l)
            kw = k_blk @ wj.T  # (bi, M) BLAS-3 DGEMM
            blk_vals = np.sum(wi.T * kw, axis=0)  # (M,)
            if j0 > i0:
                totals += 2.0 * blk_vals
            else:
                totals += blk_vals
    return totals


def _build_ref_replicates(
    z_ref_eval: np.ndarray,
    inv_2s2: np.ndarray,
    n_replicates: int = 32,
    seed: int = 0,
    extra_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate shared Bayesian-bootstrap (Dirichlet) weight replicates on z_ref_eval."""
    n_ref = len(z_ref_eval)
    rng = np.random.default_rng(seed)
    # Dirichlet(1,...,1) weights have exact mean 1/n and match Efron bootstrap variance
    raw_w = rng.exponential(1.0, size=(n_replicates, n_ref))
    rep_w = raw_w / np.sum(raw_w, axis=1, keepdims=True)
    if extra_weights is not None:
        all_w = np.vstack([extra_weights[None, :], rep_w])
        all_self = _kernel_quadratic_forms_batched(z_ref_eval, all_w, inv_2s2)
        return rep_w, all_self
    rep_self = _kernel_quadratic_forms_batched(z_ref_eval, rep_w, inv_2s2)
    return rep_w, rep_self


def calibrate_mmd(
    ref_calib: np.ndarray,
    ref_eval: np.ndarray,
    clean_sampler: Callable[[np.random.Generator, int], np.ndarray],
    defect_sampler: Callable[[np.random.Generator, int], np.ndarray],
    *,
    defect_description: str,
    eval_n_draws: int,
    n_calib_runs: int = 64,
    alpha: float = 0.05,
    min_power: float = 0.80,
    seed: int = 0,
    bandwidth_multipliers: Sequence[float] = (0.5, 1.0, 2.0),
    force_diagnostic_only: bool = False,
    calibration_note: str = "",
) -> MMDCalibration:
    """Freeze asinh transform + bandwidths on ref_calib, then calibrate detection power on ref_eval.

    If detection power for the predeclared material defect at `eval_n_draws` is below
    `min_power` (or `force_diagnostic_only=True`), marks `status="diagnostic_only"`.
    """
    transform = AsinhTransform.fit(ref_calib)
    z_calib = transform.transform(ref_calib)
    bandwidths = median_bandwidths(z_calib, multipliers=bandwidth_multipliers)

    z_ref_eval = transform.transform(ref_eval)
    w_ref_eval = normalize_weights(z_ref_eval.shape[0], None)
    inv_2s2 = np.array([1.0 / (2.0 * s * s) for s in bandwidths], dtype=np.float64)
    # Fuse ref_self_term + all 32 Bayesian-bootstrap replicate self-terms into ONE blocked BLAS-3 pass.
    rep_w, all_self = _build_ref_replicates(
        z_ref_eval, inv_2s2, n_replicates=32, seed=seed + 7919, extra_weights=w_ref_eval
    )
    ref_self_term = float(all_self[0])
    rep_self = all_self[1:]

    rng = np.random.default_rng(seed)
    w_eval = normalize_weights(eval_n_draws, None)

    # Sample all calibration draws sequentially first to preserve exact RNG stream order.
    clean_z_list: list[np.ndarray] = []
    defect_z_list: list[np.ndarray] = []
    for _ in range(n_calib_runs):
        c_draws = np.asarray(clean_sampler(rng, eval_n_draws), dtype=np.float64)
        clean_z_list.append(transform.transform(c_draws))
        d_draws = np.asarray(defect_sampler(rng, eval_n_draws), dtype=np.float64)
        defect_z_list.append(transform.transform(d_draws))

    def _eval_clean(idx_zc: tuple[int, np.ndarray]) -> tuple[float, float | None]:
        idx, zc = idx_zc
        if idx < 6:
            # Reuse k_cc and v_r for both the point MMD and the replicate MCSE probe.
            k_cc = _kernel_quadratic_form(zc, w_eval, zc, w_eval, inv_2s2)
            v_r = _kernel_row_weighted_sum(zc, w_eval, z_ref_eval, inv_2s2)
            mmd2 = k_cc + ref_self_term - 2.0 * float(v_r @ w_ref_eval)
            if not math.isfinite(mmd2):
                raise ValueError("non-finite MMD quadratic form")
            m2 = np.maximum(0.0, k_cc + rep_self - 2.0 * (rep_w @ v_r))
            return math.sqrt(max(0.0, mmd2)), float(np.std(np.sqrt(m2), ddof=1))
        return weighted_mmd(zc, w_eval, z_ref_eval, w_ref_eval, bandwidths, ref_self_term=ref_self_term), None

    def _eval_defect(zd: np.ndarray) -> float:
        return weighted_mmd(zd, w_eval, z_ref_eval, w_ref_eval, bandwidths, ref_self_term=ref_self_term)

    n_workers = min(max(1, os.cpu_count() or 1), 8, max(1, n_calib_runs))
    if n_workers > 1 and n_calib_runs >= 4:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            clean_futs = [pool.submit(_eval_clean, (i, zc)) for i, zc in enumerate(clean_z_list)]
            defect_futs = [pool.submit(_eval_defect, zd) for zd in defect_z_list]
            clean_out = [f.result() for f in clean_futs]
            defect_out = [f.result() for f in defect_futs]
    else:
        clean_out = [_eval_clean((i, zc)) for i, zc in enumerate(clean_z_list)]
        defect_out = [_eval_defect(zd) for zd in defect_z_list]

    clean_mmds = np.array([m for m, _ in clean_out], dtype=np.float64)
    defect_mmds = np.array(defect_out, dtype=np.float64)
    probe_sds = [sd for _, sd in clean_out if sd is not None]

    clean_q = float(np.quantile(clean_mmds, 1.0 - alpha))
    defect_q05 = float(np.quantile(defect_mmds, 0.05))
    # If clean and defect are well separated, place threshold cleanly above clean_q (midpoint toward defect_q05);
    # otherwise threshold stays at the (1 - alpha) clean quantile so false positive rate stays controlled.
    threshold = 0.5 * (clean_q + defect_q05) if defect_q05 > clean_q else clean_q
    power = float(np.mean(defect_mmds > threshold))
    status: MMDStatus = "diagnostic_only" if (force_diagnostic_only or power < min_power) else "active"
    mmd_mcse = float(np.sqrt(np.mean(np.square(probe_sds)))) if probe_sds else 0.0

    return MMDCalibration(
        transform=transform,
        bandwidths=bandwidths,
        z_ref_eval=z_ref_eval,
        w_ref_eval=w_ref_eval,
        ref_self_term=ref_self_term,
        defect_description=defect_description,
        threshold=threshold,
        power=power,
        min_power=min_power,
        alpha=alpha,
        status=status,
        clean_median=float(np.median(clean_mmds)),
        clean_q95=float(np.quantile(clean_mmds, 0.95)),
        defect_median=float(np.median(defect_mmds)),
        defect_q05=defect_q05,
        mmd_mcse=mmd_mcse,
        calibration_note=calibration_note,
        ref_rep_weights=rep_w,
        ref_rep_self_terms=rep_self,
    )
