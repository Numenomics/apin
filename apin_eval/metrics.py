"""Dimensionally sound, moment-safe per-run posterior error checks (V3_SPEC Section 3.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


def normalize_weights(n: int, log_weights: np.ndarray | None) -> np.ndarray:
    """Return normalized probability weights of shape (n,) summing to 1.0.

    Accepts -inf entries as valid zero mass provided at least one weight is finite;
    rejects NaN and +inf.
    """
    if n <= 0:
        raise ValueError(f"need at least 1 draw, got {n}")
    if log_weights is None:
        return np.full(n, 1.0 / n, dtype=np.float64)
    lw = np.asarray(log_weights, dtype=np.float64)
    if lw.shape != (n,):
        raise ValueError(f"log_weights shape {lw.shape} does not match n={n}")
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        raise ValueError("log_weights contains NaN or +inf")
    max_lw = float(np.max(lw))
    if not math.isfinite(max_lw):
        raise ValueError("log_weights has no finite entries")
    w = np.exp(lw - max_lw)
    total = float(np.sum(w))
    if not (total > 0.0 and math.isfinite(total)):
        raise ValueError("log_weights produced non-positive or non-finite normalizer")
    return w / total


def weighted_mean_sd(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Weighted population mean and SD (invariant to duplicating particles and splitting weights)."""
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mean = float(np.sum(w * x))
    var = float(np.sum(w * (x - mean) ** 2))
    return mean, math.sqrt(max(0.0, var))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    """Weighted empirical quantile F^{-1}(p) = inf{x : F(x) >= p}.

    Aggregates equal values first so duplicating particles and splitting their
    weights leaves every quantile mathematically identical.
    """
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("quantile probabilities must lie in [0, 1]")

    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ws = w[order]

    # Collapse identical coordinates and sum their weights.
    uniq_x, idx = np.unique(xs, return_index=True)
    uniq_w = np.add.reduceat(ws, idx)
    cdf = np.cumsum(uniq_w)
    cdf[-1] = 1.0

    # Right-continuous inverse CDF with tiny tolerance for floating-point rounding.
    pos = np.searchsorted(cdf, np.clip(p_arr - 1e-15, 0.0, 1.0), side="left")
    pos = np.clip(pos, 0, len(uniq_x) - 1)
    return uniq_x[pos]


def weighted_cdf(values: np.ndarray, weights: np.ndarray | None, x: float) -> float:
    """Weighted empirical CDF F(x) = sum_{v_i <= x} w_i."""
    v = np.asarray(values, dtype=np.float64)
    if weights is None:
        return float(np.mean(v <= x))
    return float(np.sum(np.asarray(weights, dtype=np.float64)[v <= x]))


def weighted_spearman_corr(draws: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted Spearman rank correlation matrix, invariant to particle duplication & weight splits.

    Moment-safe for all distributions (including infinite variance/kurtosis) and strictly
    invariant to monotone coordinate transforms. Constant coordinates receive 0 off-diagonal
    correlation and 1 on the diagonal.
    """
    x = np.asarray(draws, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"draws must be 2D (N, D), got shape {x.shape}")
    n, d = x.shape
    if n <= 0:
        raise ValueError(f"need at least 1 draw, got {n}")
    w = np.full(n, 1.0 / n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,):
        raise ValueError(f"weights shape {w.shape} does not match n={n}")
    w_sum = float(np.sum(w))
    if not (w_sum > 0.0 and math.isfinite(w_sum)):
        raise ValueError("weights must have positive finite sum")
    w = w / w_sum
    if d == 0:
        return np.empty((0, 0), dtype=np.float64)
    if d == 1:
        return np.ones((1, 1), dtype=np.float64)

    u = np.empty((n, d), dtype=np.float64)
    for j in range(d):
        col = x[:, j]
        order = np.argsort(col, kind="mergesort")
        xs = col[order]
        ws = w[order]
        _, idx, inv = np.unique(xs, return_index=True, return_inverse=True)
        uniq_w = np.add.reduceat(ws, idx)
        cum_hi = np.cumsum(uniq_w)
        cum_lo = cum_hi - uniq_w
        mid_ranks = 0.5 * (cum_lo + cum_hi)
        u[order, j] = mid_ranks[inv]

    mean_u = np.sum(w[:, None] * u, axis=0)
    du = u - mean_u[None, :]
    var_u = np.sum(w[:, None] * (du * du), axis=0)
    sd_u = np.sqrt(np.maximum(var_u, 0.0))
    cov_u = (du * w[:, None]).T @ du
    denom = np.outer(sd_u, sd_u)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    corr = np.where(denom > 0.0, cov_u / safe_denom, 0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


@dataclass(frozen=True)
class CoordinateRef:
    """Reference target for one coordinate (exact analytical or high-ESS empirical)."""

    name: str
    finite_variance: bool = True
    mean: float | None = None
    sd: float | None = None
    median: float | None = None
    iqr: float | None = None
    q05: float | None = None
    q95: float | None = None
    cdf_fn: Callable[[float], float] | None = None
    ref_draws: np.ndarray | None = None
    mean_mcse: float = 0.0
    spread_mcse: float = 0.0
    tail_mcse: float = 0.0
    cdf_left_fn: Callable[[float], float] | None = None  # P(X < x) for references with atoms

    def eval_ref_cdf(self, x: float) -> float | None:
        if self.cdf_fn is not None:
            return float(self.cdf_fn(x))
        if self.ref_draws is not None:
            return weighted_cdf(self.ref_draws, None, x)
        return None


@dataclass(frozen=True)
class GeometryQuery:
    """Explicit geometry or user query evaluated on (draws, weights, lp)."""

    name: str
    evaluator: Callable[[np.ndarray, np.ndarray, np.ndarray | None], float]
    target: float
    mcse: float = 0.0
    scale: float = 1.0
    kind: str = "custom"

    def signed_error(self, draws: np.ndarray, weights: np.ndarray, lp: np.ndarray | None = None) -> float:
        est = float(self.evaluator(draws, weights, lp))
        if not math.isfinite(est):
            return math.inf
        return (est - self.target) / self.scale

    def error(self, draws: np.ndarray, weights: np.ndarray, lp: np.ndarray | None = None) -> float:
        return abs(self.signed_error(draws, weights, lp))


def mode_occupancy_query(
    name: str,
    centers: np.ndarray,
    mode_index: int,
    target_mass: float,
    mcse: float = 0.0,
) -> GeometryQuery:
    """Mode-occupancy mass query: assigns each draw to its nearest mode center."""
    c = np.asarray(centers, dtype=np.float64)
    if c.ndim != 2 or not (0 <= mode_index < c.shape[0]):
        raise ValueError(f"invalid centers shape {c.shape} or mode_index {mode_index}")

    def _eval(draws: np.ndarray, weights: np.ndarray, _lp: np.ndarray | None) -> float:
        d2 = np.sum((draws[:, None, :] - c[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(d2, axis=1)
        return float(np.sum(weights[nearest == mode_index]))

    return GeometryQuery(name=name, evaluator=_eval, target=float(target_mass), mcse=mcse, scale=1.0, kind="mode_occupancy")


def funnel_neck_query(
    name: str,
    scale_idx: int,
    child_idx: int,
    scale_threshold: float,
    child_abs_threshold: float,
    target_prob: float,
    mcse: float = 0.0,
) -> GeometryQuery:
    """Joint funnel-neck probability P(x[:, scale_idx] < s_thr and |x[:, child_idx]| < c_thr)."""

    def _eval(draws: np.ndarray, weights: np.ndarray, _lp: np.ndarray | None) -> float:
        mask = (draws[:, scale_idx] < scale_threshold) & (np.abs(draws[:, child_idx]) < child_abs_threshold)
        return float(np.sum(weights[mask]))

    return GeometryQuery(name=name, evaluator=_eval, target=float(target_prob), mcse=mcse, scale=1.0, kind="funnel_neck")


def funnel_neck_mass_query(
    name: str,
    scale_idx: int,
    scale_threshold: float,
    target_prob: float,
    mcse: float = 0.0,
) -> GeometryQuery:
    """Marginal funnel-neck mass P(x[:, scale_idx] < s_thr)."""

    def _eval(draws: np.ndarray, weights: np.ndarray, _lp: np.ndarray | None) -> float:
        mask = draws[:, scale_idx] < scale_threshold
        return float(np.sum(weights[mask]))

    return GeometryQuery(name=name, evaluator=_eval, target=float(target_prob), mcse=mcse, scale=1.0, kind="funnel_neck")


def funnel_deep_neck_joint_query(
    name: str,
    scale_idx: int,
    child_indices: Sequence[int],
    scale_threshold: float,
    child_abs_threshold: float,
    target_prob: float,
    mcse: float = 0.0,
) -> GeometryQuery:
    """Joint deep-neck probability P(x[:, scale_idx] < s_thr and max_{j in children} |x[:, j]| < c_thr)."""
    c_idx = tuple(int(j) for j in child_indices)
    if not c_idx:
        raise ValueError("child_indices must be non-empty")

    def _eval(draws: np.ndarray, weights: np.ndarray, _lp: np.ndarray | None) -> float:
        child_linf = np.max(np.abs(draws[:, c_idx]), axis=1)
        mask = (draws[:, scale_idx] < scale_threshold) & (child_linf < child_abs_threshold)
        return float(np.sum(weights[mask]))

    return GeometryQuery(name=name, evaluator=_eval, target=float(target_prob), mcse=mcse, scale=1.0, kind="funnel_neck")


def funnel_neck_spread_query(
    name: str,
    scale_idx: int,
    child_idx: int,
    scale_threshold: float,
    target_conditional_sd: float,
    mcse: float = 0.0,
) -> GeometryQuery:
    """Local conditional log-SD of child coordinate inside the funnel neck (scale < threshold)."""
    if target_conditional_sd <= 0:
        raise ValueError("target_conditional_sd must be positive")
    target_log_sd = math.log(target_conditional_sd)

    def _eval(draws: np.ndarray, weights: np.ndarray, _lp: np.ndarray | None) -> float:
        mask = draws[:, scale_idx] < scale_threshold
        neck_w = weights[mask]
        total = float(np.sum(neck_w))
        if total <= 0.0:
            return math.inf
        w_cond = neck_w / total
        _, sd = weighted_mean_sd(draws[mask, child_idx], w_cond)
        if sd <= 0.0:
            return math.inf
        return math.log(sd)

    return GeometryQuery(
        name=name,
        evaluator=_eval,
        target=target_log_sd,
        mcse=mcse,
        scale=1.0,
        kind="funnel_neck_spread",
    )


def tail_exceedance_query(
    name: str,
    coord_idx: int,
    threshold: float,
    target_prob: float,
    upper: bool = True,
    mcse: float = 0.0,
) -> GeometryQuery:
    """Tail exceedance probability P(x_j > threshold) or P(x_j <= threshold)."""

    def _eval(draws: np.ndarray, weights: np.ndarray, _lp: np.ndarray | None) -> float:
        mask = draws[:, coord_idx] > threshold if upper else draws[:, coord_idx] <= threshold
        return float(np.sum(weights[mask]))

    return GeometryQuery(name=name, evaluator=_eval, target=float(target_prob), mcse=mcse, scale=1.0, kind="tail_exceedance")


def lp_mean_query(target_mean: float, target_sd: float, mcse: float = 0.0) -> GeometryQuery:
    """Standardized lp__ mean error |mean_hat(lp__) - mean_ref(lp__)| / sd_ref(lp__)."""
    if target_sd <= 0:
        raise ValueError("target_sd must be positive")

    def _eval(_draws: np.ndarray, weights: np.ndarray, lp: np.ndarray | None) -> float:
        if lp is None:
            return math.inf
        m, _ = weighted_mean_sd(lp, weights)
        return m

    return GeometryQuery(
        name="lp__mean",
        evaluator=_eval,
        target=float(target_mean),
        mcse=float(mcse) / float(target_sd),
        scale=float(target_sd),
        kind="lp__",
    )


@dataclass(frozen=True)
class FunctionalErrors:
    """Dimensionally sound per-run functional error summary."""

    max_mean_err: float
    max_spread_err: float
    max_tail_err: float
    max_query_err: float
    coord_mean_err: dict[str, float] = field(default_factory=dict)
    coord_spread_err: dict[str, float] = field(default_factory=dict)
    coord_tail_err: dict[str, float] = field(default_factory=dict)
    query_err: dict[str, float] = field(default_factory=dict)
    coord_mean_signed: dict[str, float] = field(default_factory=dict)
    coord_spread_signed: dict[str, float] = field(default_factory=dict)
    coord_tail_signed: dict[str, tuple[float, float]] = field(default_factory=dict)
    query_signed: dict[str, float] = field(default_factory=dict)
    max_cov_err: float = 0.0
    cov_diff: np.ndarray | None = None


def evaluate_functionals(
    draws: np.ndarray,
    log_weights: np.ndarray | None,
    coord_refs: Sequence[CoordinateRef],
    queries: Sequence[GeometryQuery] = (),
    lp: np.ndarray | None = None,
    ref_corr: np.ndarray | None = None,
) -> FunctionalErrors:
    """Compute location, spread, tail, and geometry query errors for one independent run."""
    x = np.asarray(draws, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"draws must be 2D (N, D), got shape {x.shape}")
    n, d = x.shape
    if d != len(coord_refs):
        raise ValueError(f"draws dim {d} does not match {len(coord_refs)} coord_refs")
    w = normalize_weights(n, log_weights)
    keep = w > 0.0
    if not np.all(keep):
        x = x[keep]
        w = w[keep]
    if not np.all(np.isfinite(x)):
        raise ValueError("draws contains non-finite values")
    if lp is not None:
        lp_arr = np.asarray(lp, dtype=np.float64)
        if lp_arr.shape != (n,):
            raise ValueError("lp must be 1D array of length N")
        if not np.all(keep):
            lp_arr = lp_arr[keep]
        if not np.all(np.isfinite(lp_arr)):
            raise ValueError("lp contains non-finite values on positive-weight draws")
    else:
        lp_arr = None

    coord_mean_err: dict[str, float] = {}
    coord_spread_err: dict[str, float] = {}
    coord_tail_err: dict[str, float] = {}
    coord_mean_signed: dict[str, float] = {}
    coord_spread_signed: dict[str, float] = {}
    coord_tail_signed: dict[str, tuple[float, float]] = {}

    for j, cref in enumerate(coord_refs):
        col = x[:, j]
        q05_hat, q25_hat, q50_hat, q75_hat, q95_hat = weighted_quantile(col, w, (0.05, 0.25, 0.50, 0.75, 0.95))

        # 1. Location
        if cref.finite_variance:
            if cref.mean is None or cref.sd is None or cref.sd <= 0:
                raise ValueError(f"{cref.name}: finite_variance=True requires mean and positive sd")
            m_hat, s_hat = weighted_mean_sd(col, w)
            m_signed = (m_hat - cref.mean) / cref.sd
        else:
            f_med = cref.eval_ref_cdf(float(q50_hat))
            if f_med is not None:
                m_signed = f_med - 0.5
            elif cref.median is not None and cref.iqr is not None and cref.iqr > 0:
                m_signed = (float(q50_hat) - cref.median) / cref.iqr
            else:
                raise ValueError(f"{cref.name}: finite_variance=False requires cdf_fn, ref_draws, or (median, iqr)")
        coord_mean_signed[cref.name] = float(m_signed)
        coord_mean_err[cref.name] = abs(float(m_signed))

        # 2. Spread (log-SD for finite variance; log-IQR otherwise — NEVER var error / SD)
        if cref.finite_variance:
            assert cref.sd is not None and cref.sd > 0
            _, s_hat = weighted_mean_sd(col, w)
            sp_signed = math.inf if s_hat <= 0.0 else math.log(s_hat / cref.sd)
        else:
            if cref.iqr is None or cref.iqr <= 0:
                raise ValueError(f"{cref.name}: finite_variance=False requires positive reference iqr")
            iqr_hat = float(q75_hat - q25_hat)
            sp_signed = math.inf if iqr_hat <= 0.0 else math.log(iqr_hat / cref.iqr)
        coord_spread_signed[cref.name] = float(sp_signed)
        coord_spread_err[cref.name] = abs(float(sp_signed))

        # 3. Tails: quantile probability error |F_ref(q_hat_p) - p| at p in {0.05, 0.95}
        f05 = cref.eval_ref_cdf(float(q05_hat))
        f95 = cref.eval_ref_cdf(float(q95_hat))
        if f05 is not None and f95 is not None:
            t05, t95 = float(f05 - 0.05), float(f95 - 0.95)
            if cref.cdf_left_fn is not None:
                # Quantized predictive probabilities can have atoms at 0 or 1.
                # A quantile is valid anywhere F(q-) <= p <= F(q).
                left05 = cref.cdf_left_fn(float(q05_hat))
                left95 = cref.cdf_left_fn(float(q95_hat))
                t05 = float(np.clip(0.0, left05 - 0.05, t05))
                t95 = float(np.clip(0.0, left95 - 0.95, t95))
        elif cref.q05 is not None and cref.q95 is not None:
            # Dual probability error when only summary quantiles are shipped (e.g. models/reference/*.json)
            t05 = float(weighted_cdf(col, w, cref.q05) - 0.05)
            t95 = float(weighted_cdf(col, w, cref.q95) - 0.95)
        else:
            raise ValueError(f"{cref.name}: need cdf_fn, ref_draws, or (q05, q95) for tail check")
        coord_tail_signed[cref.name] = (t05, t95)
        coord_tail_err[cref.name] = max(abs(t05), abs(t95))

    # 4. Explicit geometry / user queries
    query_signed: dict[str, float] = {q.name: q.signed_error(x, w, lp_arr) for q in queries}
    query_err: dict[str, float] = {k: abs(v) for k, v in query_signed.items()}

    # 5. Joint off-diagonal Spearman rank correlation discrepancy (anti-comonotonic & moment-safe)
    max_cov_err = 0.0
    cov_diff: np.ndarray | None = None
    if ref_corr is not None and d >= 2:
        rc = np.asarray(ref_corr, dtype=np.float64)
        if rc.shape != (d, d):
            raise ValueError(f"ref_corr shape {rc.shape} does not match draws dim ({d}, {d})")
        hat_corr = weighted_spearman_corr(x, w)
        triu = np.triu_indices(d, k=1)
        cov_diff = (hat_corr - rc)[triu]
        max_cov_err = float(np.max(np.abs(cov_diff))) if np.all(np.isfinite(cov_diff)) else math.inf

    return FunctionalErrors(
        max_mean_err=max(coord_mean_err.values(), default=0.0),
        max_spread_err=max(coord_spread_err.values(), default=0.0),
        max_tail_err=max(coord_tail_err.values(), default=0.0),
        max_query_err=max(query_err.values(), default=0.0),
        coord_mean_err=coord_mean_err,
        coord_spread_err=coord_spread_err,
        coord_tail_err=coord_tail_err,
        query_err=query_err,
        coord_mean_signed=coord_mean_signed,
        coord_spread_signed=coord_spread_signed,
        coord_tail_signed=coord_tail_signed,
        query_signed=query_signed,
        max_cov_err=max_cov_err,
        cov_diff=cov_diff,
    )


def coord_refs_from_stan_reference(
    ref,
    raw_draws: dict[str, np.ndarray] | None = None,
) -> tuple[list[CoordinateRef], list[GeometryQuery]]:
    """Convert a shipped `harness.reference.Reference` into v3 CoordinateRefs + lp__ query."""
    coords: list[CoordinateRef] = []
    for i, name in enumerate(ref.names):
        loc = float(ref.loc[i])
        scale = float(ref.scale[i])
        # Standardized series i stats
        mcse1 = float(ref.stats["mcse1"][i])
        # Delta method: log(sd) = 0.5 * log(Var), Var_std = E[z^2] - E[z]^2 ≈ 1, so SE(log sd) ≈ 0.5 * mcse(z^2)
        spread_mcse = 0.5 * float(ref.stats["mcse2"][i])
        tail_mcse = max(float(ref.stats["mcse_p05"][i]), float(ref.stats["mcse_p95"][i]))
        q05 = loc + scale * float(ref.stats["q05"][i])
        q95 = loc + scale * float(ref.stats["q95"][i])
        rd = np.asarray(raw_draws[name], dtype=np.float64).ravel() if raw_draws and name in raw_draws else None
        coords.append(
            CoordinateRef(
                name=name,
                finite_variance=True,
                mean=loc + scale * float(ref.stats["m1"][i]),
                sd=scale * float(ref.stats["sd1"][i]),
                q05=q05,
                q95=q95,
                ref_draws=rd,
                mean_mcse=mcse1,
                spread_mcse=spread_mcse,
                tail_mcse=tail_mcse,
            )
        )

    queries: list[GeometryQuery] = []
    if ref.has_lp:
        idx = ref.series.index("lp__")
        lp_loc = float(ref.stats["loc"][idx])
        lp_scale = float(ref.stats["scale"][idx])
        lp_mean = lp_loc + lp_scale * float(ref.stats["m1"][idx])
        lp_sd = lp_scale * float(ref.stats["sd1"][idx])
        lp_mcse = lp_scale * float(ref.stats["mcse1"][idx])
        queries.append(lp_mean_query(target_mean=lp_mean, target_sd=lp_sd, mcse=lp_mcse))

    return coords, queries
