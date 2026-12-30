"""apin Referee v2: empirical-null per-run rungs and split-reference secret-functional Bias-ESS.

This module is additive. Legacy callers of `scorer.py` are unaffected.

Two questions are answered separately:

1. **Per-run rung (`iid@n`).** Would this single run be distinguishable from `n` exact
   i.i.d. draws? Five vectorized statistics are computed in a frozen whitened-asinh space:

   - `T1` location: L2 distance between whitened means of the run and `ref_eval`.
   - `T2` copula: RMS off-diagonal Frobenius deviation of the weighted rank-Gaussian
     (normal-score) correlation matrix from `ref_eval`'s.
   - `T3` sliced W1: max over 64 HMAC-SHA256 secret directions of the 1D Wasserstein-1
     distance to `ref_eval`'s projection.
   - `T4` asinh-MMD^2: frozen-bandwidth random-Fourier-feature MMD^2 to `ref_eval`.
   - `T5` domain: max standardized error over smooth mixture responsibilities
     `r_j(x) = softmax(log pi_j + log p_j(x))`, radial masses in both the whitened-asinh space
     and a robust linear (median / MAD / normal-score correlation) whitened space, and any
     target-specific geometry indicators (for example funnel-neck masses).

   A `NullCDFTable` holds, for each rung of the dyadic ladder
   `(max(8, N//64), max(16, N//16), max(32, N//4), N)`, the empirical null of all five
   statistics under exact draws (or a block bootstrap of a reference pool). A run passes
   `iid@n` when every statistic is at or below its conformal `1 - alpha/5` quantile. By the
   union bound and conformal rank validity, exact i.i.d. draws of size `n` pass `iid@n` with
   probability at least `1 - alpha` in any dimension. The reported rung is capped:
   `n_rel = min(n_rung, N_run) <= N`.

2. **Cross-replicate Bias-ESS.** How many exact draws is one run worth on functionals the
   method cannot see? 64 HMAC-SHA256 secret bounded functionals (32 halfspaces, 12 `tanh`
   projections, 12 `tanh` pair products, 4 RBF bumps, 4 three-way sign-product parities)
   are scored with the two laws of `pudding/lean/Cascade/RefereeRisk.lean`:

   - `var_ref = Var_pi(f)` across individual reference draws (never across two halves).
   - Split-reference unbiased MSE `mse_hat = mean_r (f_r - fA)(f_r - fB)`
     (`split_ref_cross_unbiased`) and U-statistic squared bias
     `b2_hat = sum_{r != s} (f_r - fA)(f_s - fB) / (R (R - 1))`
     (`cross_replicate_ustat_eq_sq_bias`).

   `bias_ess_f = var_ref / max(mse_hat, var_floor)` with `var_floor = var_ref / N`, so the
   per-functional value is hard-capped at `N`. Exact draws of size `N` score about `N`;
   a random single-mode hopper scores about 1.

The secret key never leaves `RefereeSecret`: it refuses pickling and its `repr` shows only
`seed_id`. Logs and JSON carry `seed_id` only.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from scipy.special import logsumexp, ndtri
from threadpoolctl import threadpool_limits

from .mmd import AsinhTransform

ALPHA = 0.05
STAT_NAMES: tuple[str, ...] = ("T1_location", "T2_copula", "T3_sliced_w1", "T4_mmd2", "T5_domain")
N_STATS = len(STAT_NAMES)
RUNG_NAMES: tuple[str, ...] = ("Exploratory", "Intermediate", "Standard", "Precision")
N_SLICE_DIRECTIONS = 64
N_QUANTILE_GRID = 256
N_RFF_FEATURES = 384
RFF_BANDWIDTH_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 2.0)
SECRET_FUNCTIONAL_LAYOUT: tuple[tuple[str, int], ...] = (
    ("halfspace", 32),
    ("tanh", 12),
    ("tanh_pair", 12),
    ("rbf", 4),
    ("parity3", 4),
)
N_SECRET_FUNCTIONALS = sum(k for _, k in SECRET_FUNCTIONAL_LAYOUT)
BIAS_ESS_SILENT_FLOOR = 2.0
MIN_LADDER_N = 32

# ok: accurate and converged. flagged: the run's own diagnostics warn that it cannot be trusted.
# timeout / error: explicit runtime failure (no completed finite draws — NEVER a silent_fail).
# silent_fail: completed with finite draws and clean diagnostics, yet failed accuracy.
Reliability = Literal["ok", "abstain", "flagged", "timeout", "error", "silent_fail"]
RELIABILITY_ORDER: dict[str, int] = {
    "ok": 0,
    "abstain": 1,
    "flagged": 2,
    "timeout": 3,
    "error": 4,
    "silent_fail": 5,
}

NullSampler = Callable[[np.random.Generator, int], np.ndarray]
ComponentLogJoint = Callable[[np.ndarray], np.ndarray]
DomainIndicators = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Secret key handling
# ---------------------------------------------------------------------------


class RefereeSecret:
    """HMAC-SHA256 key for secret directions and functionals. Never serialized."""

    __slots__ = ("_key",)

    def __init__(self, key: bytes | str) -> None:
        raw = key.encode("utf-8") if isinstance(key, str) else bytes(key)
        if len(raw) < 16:
            raise ValueError("referee secret key must be at least 16 bytes")
        object.__setattr__(self, "_key", raw)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RefereeSecret is immutable")

    @property
    def seed_id(self) -> str:
        """Public 16-hex identifier of the key; safe to log."""
        return hmac.new(self._key, b"apin-referee-v2:seed-id", hashlib.sha256).hexdigest()[:16]

    def rng(self, label: str) -> np.random.Generator:
        """Deterministic generator seeded by `HMAC-SHA256(key, label)`."""
        digest = hmac.new(self._key, f"apin-referee-v2:{label}".encode("utf-8"), hashlib.sha256).digest()
        return np.random.default_rng(np.random.SeedSequence(int.from_bytes(digest, "little")))

    def __repr__(self) -> str:
        return f"RefereeSecret(seed_id={self.seed_id!r})"

    def __reduce__(self) -> Any:
        raise TypeError("RefereeSecret must never be serialized; log seed_id only")

    def __getstate__(self) -> Any:
        raise TypeError("RefereeSecret must never be serialized; log seed_id only")


# ---------------------------------------------------------------------------
# Frozen whitened-asinh transform (fit on ref_calib ONLY)
# ---------------------------------------------------------------------------


def _ledoit_wolf_cov(a: np.ndarray) -> np.ndarray:
    """Analytical Ledoit-Wolf (2004) shrinkage covariance toward `(tr(S)/D) * I`."""
    n, d = a.shape
    xc = a - a.mean(axis=0, keepdims=True)
    # Biased sample covariance (MLE) as used by Ledoit & Wolf (2004)
    s = (xc.T @ xc) / float(n)
    s = 0.5 * (s + s.T)
    mu = float(np.trace(s)) / float(d)
    f = mu * np.eye(d, dtype=np.float64)
    delta = float(np.sum((s - f) ** 2))
    if delta <= 1e-30:
        return s
    # Compute b_bar^2 = (1/n^2) sum_i || x_i x_i^T - S ||_F^2
    # Efficiently: ||x_i x_i^T - S||_F^2 = ||x_i||^4 - 2 x_i^T S x_i + ||S||_F^2
    sq_norm = np.sum(xc * xc, axis=1)
    quad = np.einsum("ij,jk,ik->i", xc, s, xc)
    s_frob2 = float(np.sum(s * s))
    b2 = float(np.mean(sq_norm * sq_norm - 2.0 * quad + s_frob2)) / float(n)
    shrink = float(np.clip(b2 / delta, 0.0, 1.0))
    out = (1.0 - shrink) * s + shrink * f
    return 0.5 * (out + out.T)


@dataclass(frozen=True)
class WhitenedAsinhTransform:
    """Frozen map `z = (asinh((x - m) / s) - c) @ W` with ZCA whitening `W` fit on `ref_calib`."""

    asinh: AsinhTransform
    center: np.ndarray
    whitener: np.ndarray

    @classmethod
    def fit(
        cls,
        ref_calib: np.ndarray,
        *,
        rel_eig_floor: float = 1e-10,
        asinh_stats: Mapping[str, np.ndarray] | None = None,
        shrink_cov: bool = False,
    ) -> WhitenedAsinhTransform:
        x = np.asarray(ref_calib, dtype=np.float64)
        if asinh_stats is not None:
            medians = np.asarray(asinh_stats["medians"], dtype=np.float64)
            scales = np.asarray(asinh_stats["scales"], dtype=np.float64)
            if "is_constant" in asinh_stats:
                is_constant = np.asarray(asinh_stats["is_constant"], dtype=bool)
            else:
                is_constant = scales <= 0.0
            asinh = AsinhTransform(
                medians=medians,
                scales=scales,
                is_constant=is_constant,
            )
            center = np.asarray(asinh_stats["center"], dtype=np.float64)
            cov = np.atleast_2d(np.asarray(asinh_stats["cov"], dtype=np.float64))
        else:
            if x.ndim != 2:
                raise ValueError(f"ref_calib must be (M, D), got {x.shape}")
            if not shrink_cov and x.shape[0] < x.shape[1] + 2:
                raise ValueError(f"ref_calib must be (M, D) with M >= D + 2, got {x.shape}")
            if shrink_cov and x.shape[0] < 4:
                raise ValueError(f"ref_calib must be (M, D) with M >= 4, got {x.shape}")
            asinh = AsinhTransform.fit(x)
            a = asinh.transform(x)
            center = a.mean(axis=0)
            cov = _ledoit_wolf_cov(a) if shrink_cov else np.atleast_2d(np.cov(a, rowvar=False))
        cov = 0.5 * (cov + cov.T)
        evals, evecs = np.linalg.eigh(cov)
        floor = max(float(np.max(evals)), 1e-300) * rel_eig_floor
        inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, floor))
        whitener = (evecs * inv_sqrt[None, :]) @ evecs.T
        return cls(asinh=asinh, center=center, whitener=whitener)

    @property
    def dim(self) -> int:
        return int(self.center.shape[0])

    def transform(self, x: np.ndarray) -> np.ndarray:
        a = self.asinh.transform(np.asarray(x, dtype=np.float64))
        return (a - self.center[None, :]) @ self.whitener


# ---------------------------------------------------------------------------
# Small vectorized helpers
# ---------------------------------------------------------------------------


def normalize_log_weights(log_weights: np.ndarray | None, n: int) -> np.ndarray | None:
    """Self-normalized weights from log-weights, or None for equal weights."""
    if log_weights is None:
        return None
    lw = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    if lw.shape != (n,):
        raise ValueError(f"log_weights shape {lw.shape} != ({n},)")
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        raise ValueError("log_weights contain NaN or +inf")
    if not np.any(np.isfinite(lw)):
        raise ValueError("log_weights have no finite entries")
    w = np.exp(lw - float(np.max(lw[np.isfinite(lw)])))
    return w / float(np.sum(w))


def _wmean(values: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    if w is None:
        return values.mean(axis=0)
    return w @ values


def _normal_scores(z: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    """Per-column (weighted) mid-rank normal scores `Phi^{-1}(u)`."""
    n, d = z.shape
    if w is None:
        order = np.argsort(z, axis=0)
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(n)[:, None], axis=0)
        return ndtri((ranks + 0.5) / n)
    out = np.empty_like(z)
    for j in range(d):
        order = np.argsort(z[:, j], kind="stable")
        ws = w[order]
        mid = np.cumsum(ws) - 0.5 * ws
        out[order, j] = mid
    u = np.clip(out, 0.5 / (4.0 * n), 1.0 - 0.5 / (4.0 * n))
    return ndtri(u)


def _weighted_corr(s: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    mu = _wmean(s, w)
    c = s - mu[None, :]
    if w is None:
        cov = (c.T @ c) / s.shape[0]
    else:
        cov = (c * w[:, None]).T @ c
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = np.outer(sd, sd)
    return np.where(denom > 0.0, cov / np.where(denom > 0.0, denom, 1.0), 0.0)


def fit_linear_calib_stats(
    ref_calib: np.ndarray,
    *,
    asinh: AsinhTransform | None = None,
    shrink_cov: bool = False,
) -> dict[str, np.ndarray]:
    """Fit robust linear whitening statistics (MAD scale, normal-score correlation, radial quantiles).

    Automatically applies Ledoit-Wolf shrinkage when `shrink_cov=True` or `M < 10 * D` to prevent
    Marchenko-Pastur eigenvalue distortion in the linear whitener.
    """
    x = np.asarray(ref_calib, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 4:
        raise ValueError(f"ref_calib must be (M>=4, D), got {x.shape}")
    tr = AsinhTransform.fit(x) if asinh is None else asinh
    lin_scale = tr.scales.copy()
    y = (x - tr.medians[None, :]) / lin_scale[None, :]
    ns = _normal_scores(y, None)
    use_shrink = shrink_cov or (x.shape[0] < 10 * x.shape[1])
    if use_shrink:
        c_ns = _ledoit_wolf_cov(ns)
        sd_ns = np.sqrt(np.maximum(np.diag(c_ns), 1e-30))
        r_ns = np.atleast_2d(c_ns / np.outer(sd_ns, sd_ns))
    else:
        r_ns = np.atleast_2d(_weighted_corr(ns, None))
    r_ns = 0.5 * (r_ns + r_ns.T)
    ev_r, evec_r = np.linalg.eigh(r_ns)
    whitener = (evec_r / np.sqrt(np.maximum(ev_r, 1e-6))[None, :]) @ evec_r.T
    lin_radial = np.linalg.norm(y @ whitener, axis=1)
    radial_thr = np.quantile(lin_radial, [0.05, 0.5, 0.95])
    return {
        "scale": lin_scale,
        "corr": r_ns,
        "whitener": whitener,
        "radial_thr": radial_thr,
    }


def _quantiles_on_grid(proj: np.ndarray, w: np.ndarray | None, probs: np.ndarray) -> np.ndarray:
    """(G, K) weighted quantiles of each column of `proj` at `probs` (lower inverse CDF)."""
    n, k = proj.shape
    if w is None:
        idx = np.minimum((probs * n).astype(np.int64), n - 1)
        return np.sort(proj, axis=0)[idx, :]
    srt_idx = np.argsort(proj, axis=0)
    srt = np.take_along_axis(proj, srt_idx, axis=0)
    out = np.empty((len(probs), k), dtype=np.float64)
    for j in range(k):
        cw = np.cumsum(w[srt_idx[:, j]])
        pos = np.minimum(np.searchsorted(cw, probs * cw[-1], side="right"), n - 1)
        out[:, j] = srt[pos, j]
    return out


def _unit_rows(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Secret bounded functionals (64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SecretFunctionals:
    """64 HMAC-derived bounded functionals on whitened space. Parameters are secret: no repr."""

    seed_id: str
    names: tuple[str, ...]
    groups: tuple[str, ...]
    _hs_dirs: np.ndarray = field(repr=False)
    _hs_thr: np.ndarray = field(repr=False)
    _tanh_dirs: np.ndarray = field(repr=False)
    _tanh_off: np.ndarray = field(repr=False)
    _tanh_scale: np.ndarray = field(repr=False)
    _pair_idx: np.ndarray = field(repr=False)
    _rbf_centers: np.ndarray = field(repr=False)
    _rbf_h: np.ndarray = field(repr=False)
    _parity_dirs: np.ndarray = field(repr=False)

    @classmethod
    def build(cls, secret: RefereeSecret, z_calib: np.ndarray, case_label: str) -> SecretFunctionals:
        z = np.asarray(z_calib, dtype=np.float64)
        m, d = z.shape
        rng = secret.rng(f"functionals:{case_label}")
        n_hs, n_tanh, n_pair, n_rbf, n_par = (k for _, k in SECRET_FUNCTIONAL_LAYOUT)
        hs_dirs = _unit_rows(rng.standard_normal((n_hs, d)))
        hs_levels = rng.uniform(0.1, 0.9, size=n_hs)
        proj = z @ hs_dirs.T
        hs_thr = np.array([np.quantile(proj[:, k], hs_levels[k]) for k in range(n_hs)])
        tanh_dirs = _unit_rows(rng.standard_normal((n_tanh, d)))
        tanh_off = rng.uniform(-1.0, 1.0, size=n_tanh)
        tanh_scale = rng.uniform(0.5, 2.0, size=n_tanh)
        pair_idx = np.array([rng.choice(n_tanh, size=2, replace=False) for _ in range(n_pair)], dtype=np.int64)
        rbf_centers = z[rng.choice(m, size=n_rbf, replace=False)].copy()
        rbf_h = math.sqrt(max(d, 1)) * rng.uniform(0.6, 1.2, size=n_rbf)
        parity_dirs = _unit_rows(rng.standard_normal((n_par, 3, d)))
        names: list[str] = []
        groups: list[str] = []
        for group, k in SECRET_FUNCTIONAL_LAYOUT:
            names.extend(f"{group}_{i}" for i in range(k))
            groups.extend([group] * k)
        return cls(
            seed_id=secret.seed_id,
            names=tuple(names),
            groups=tuple(groups),
            _hs_dirs=hs_dirs,
            _hs_thr=hs_thr,
            _tanh_dirs=tanh_dirs,
            _tanh_off=tanh_off,
            _tanh_scale=tanh_scale,
            _pair_idx=pair_idx,
            _rbf_centers=rbf_centers,
            _rbf_h=rbf_h,
            _parity_dirs=parity_dirs,
        )

    def per_draw(self, z: np.ndarray) -> np.ndarray:
        """(N, 64) bounded per-draw values."""
        hs = (z @ self._hs_dirs.T > self._hs_thr[None, :]).astype(np.float64)
        th = np.tanh((z @ self._tanh_dirs.T - self._tanh_off[None, :]) / self._tanh_scale[None, :])
        pair = th[:, self._pair_idx[:, 0]] * th[:, self._pair_idx[:, 1]]
        sq = np.sum(z * z, axis=1)[:, None] + np.sum(self._rbf_centers**2, axis=1)[None, :] - 2.0 * z @ self._rbf_centers.T
        rbf = np.exp(-np.maximum(sq, 0.0) / (2.0 * self._rbf_h[None, :] ** 2))
        pp = np.einsum("nd,kjd->nkj", z, self._parity_dirs)
        par = (np.prod(pp, axis=2) > 0.0).astype(np.float64)
        return np.hstack([hs, th, pair, rbf, par])

    def means(self, z: np.ndarray, w: np.ndarray | None) -> np.ndarray:
        return _wmean(self.per_draw(z), w)


# ---------------------------------------------------------------------------
# Null CDF table
# ---------------------------------------------------------------------------


def rung_ladder(n_draws: int) -> tuple[int, int, int, int]:
    """Dyadic `iid@n` ladder `(max(8, N//64), max(16, N//16), max(32, N//4), N)`."""
    n = int(n_draws)
    if n < MIN_LADDER_N:
        raise ValueError(f"N must be >= {MIN_LADDER_N} for the rung ladder, got {n}")
    return (max(8, n // 64), max(16, n // 16), max(32, n // 4), n)


def conformal_threshold(sorted_null: np.ndarray, level: float) -> float:
    """Smallest order statistic `t` with `P(T_new > t) <= 1 - level` for an exchangeable new draw."""
    b = len(sorted_null)
    k = int(math.ceil((b + 1) * level))
    if k > b:
        return math.inf
    return float(sorted_null[k - 1])


@dataclass(frozen=True)
class NullCDFTable:
    """Empirical null of the five statistics at each rung of the ladder."""

    ladder: tuple[int, ...]
    alpha: float
    null_stats: tuple[np.ndarray, ...]  # per rung: (B, N_STATS) column-sorted
    thresholds: np.ndarray  # (L, N_STATS)

    @property
    def level(self) -> float:
        return 1.0 - self.alpha / N_STATS

    def pvalues(self, rung_idx: int, stats: np.ndarray) -> np.ndarray:
        """Conformal p-values `(1 + #{null >= t}) / (B + 1)` per statistic."""
        null = self.null_stats[rung_idx]
        b = null.shape[0]
        ge = np.array([b - np.searchsorted(null[:, k], stats[k], side="left") for k in range(N_STATS)])
        return (1.0 + ge) / (b + 1.0)

    def to_json(self) -> dict[str, Any]:
        return {
            "ladder": list(self.ladder),
            "alpha": self.alpha,
            "level": self.level,
            "n_null": [int(s.shape[0]) for s in self.null_stats],
            "thresholds": {
                str(n): {name: float(self.thresholds[i, k]) for k, name in enumerate(STAT_NAMES)}
                for i, n in enumerate(self.ladder)
            },
        }


# ---------------------------------------------------------------------------
# Referee
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunVerdict:
    """Per-run Referee v2 verdict. `functional_means` feed Bias-ESS and are never logged by name."""

    status: Literal["ok", "abstain", "invalid"]
    n_draws: int
    stats: dict[str, float]
    rung_passes: dict[str, bool]
    n_rung: int
    n_rel: int
    rung: str | None
    reliability: Reliability
    reason: str | None = None
    functional_means: np.ndarray | None = field(default=None, repr=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "n_draws": self.n_draws,
            "stats": {k: (None if not math.isfinite(v) else v) for k, v in self.stats.items()},
            "rung_passes": dict(self.rung_passes),
            "n_rung": self.n_rung,
            "n_rel": self.n_rel,
            "rung": self.rung,
            "reliability": self.reliability,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class BiasESSReport:
    """Cross-replicate secret-functional Bias-ESS (split-reference unbiased MSE)."""

    seed_id: str
    n_replicates: int
    n_cap: int
    bias_ess: float  # min over functionals (worst case; the headline)
    bias_ess_median: float
    bias_ess_bias_only: float  # min_f var_ref / max(b2_hat, floor): squared-bias-only view
    worst_group: str
    group_min: dict[str, float]
    mse_hat: np.ndarray = field(repr=False)
    b2_hat: np.ndarray = field(repr=False)
    var_ref: np.ndarray = field(repr=False)
    bias_ess_f: np.ndarray = field(repr=False)
    reliability: Reliability = "ok"

    def to_json(self) -> dict[str, Any]:
        return {
            "seed_id": self.seed_id,
            "n_replicates": self.n_replicates,
            "n_cap": self.n_cap,
            "bias_ess": self.bias_ess,
            "bias_ess_median": self.bias_ess_median,
            "bias_ess_bias_only": self.bias_ess_bias_only,
            "worst_group": self.worst_group,
            "group_min": dict(self.group_min),
            "reliability": self.reliability,
        }


def split_reference_bias_ess(
    f_hat: np.ndarray,
    f_ref_a: np.ndarray,
    f_ref_b: np.ndarray,
    var_ref: np.ndarray,
    n_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(mse_hat, b2_hat, bias_ess_f)` per functional.

    `mse_hat = mean_r (f_r - fA)(f_r - fB)` is unbiased for `E[(f_r - p)^2]` when the reference
    halves are independent of the runs and of each other (`split_ref_cross_unbiased`).
    `b2_hat = sum_{r != s} (f_r - fA)(f_s - fB) / (R (R - 1))` is unbiased for the squared bias
    (`cross_replicate_ustat_eq_sq_bias`); it is NaN for fewer than two replicates.
    """
    f = np.asarray(f_hat, dtype=np.float64)
    if f.ndim != 2:
        raise ValueError(f"f_hat must be (R, F), got {f.shape}")
    r = f.shape[0]
    da = f - np.asarray(f_ref_a, dtype=np.float64)[None, :]
    db = f - np.asarray(f_ref_b, dtype=np.float64)[None, :]
    mse_hat = np.mean(da * db, axis=0)
    if r >= 2:
        b2_hat = (np.sum(da, axis=0) * np.sum(db, axis=0) - np.sum(da * db, axis=0)) / (r * (r - 1))
    else:
        b2_hat = np.full(f.shape[1], math.nan)
    var = np.asarray(var_ref, dtype=np.float64)
    var_floor = var / float(n_cap)
    with np.errstate(divide="ignore", invalid="ignore"):
        bias_ess_f = np.where(var > 0.0, var / np.maximum(mse_hat, var_floor), float(n_cap))
    return mse_hat, b2_hat, np.minimum(bias_ess_f, float(n_cap))


def _block_inputs(var_ref, *blocks):
    var = np.asarray(var_ref, dtype=float)
    arrays = [np.asarray(x, dtype=float) for x in blocks]
    shape = arrays[0].shape
    if len(shape) != 2 or not all(shape) or any(x.shape != shape or not np.isfinite(x).all() for x in arrays):
        raise ValueError("expected matching finite (blocks, functionals) arrays")
    if var.shape != shape[1:] or not np.isfinite(var).all() or np.any(var <= 0):
        raise ValueError("expected one positive calibration variance per functional")
    return var, *arrays


def _held_out_worst(risk: np.ndarray, selection_risk: np.ndarray | None = None) -> np.ndarray:
    # Exclude the held-out block even from floating point summation. argmax breaks ties by index.
    pilot = risk if selection_risk is None else selection_risk
    return np.array([row[np.argmax(np.delete(pilot, b, axis=0).mean(axis=0))] for b, row in enumerate(risk)])


def _risk_summary(da, db, var, n_cap, *, selection_var=None):
    """Average signed risk first. Only the displayed ESS transformation has a floor."""
    if n_cap <= 0:
        raise ValueError("n_cap must be positive")
    j = len(da)
    products = da * db
    mse = products.mean(axis=0)
    std = products / var
    ess = np.minimum(n_cap, var / np.maximum(mse, var / n_cap))
    out = dict(mse_hat=mse, bias_ess_f=ess, bias_ess=float(ess.min()),
               mean_std_risk=float((mse / var).mean()), b2_hat=np.full_like(mse, np.nan),
               block_std_risk=std)
    if j >= 2:
        b2 = (da.sum(axis=0) * db.sum(axis=0) - products.sum(axis=0)) / (j * (j - 1))
        worst = np.argmax(mse / var)
        held = _held_out_worst(std, None if selection_var is None else products / selection_var)
        risk = float(held.mean())
        out.update(b2_hat=b2, debiased_worst_risk=risk,
                   debiased_worst_risk_se=float(held.std(ddof=1) / math.sqrt(j)),
                   debiased_bias_ess=min(float(n_cap), 1 / max(risk, 1 / n_cap)),
                   # A signed estimate, which can fall outside [0, 1] due to reference noise.
                   worst_bias_share=float(b2[worst] / mse[worst]) if mse[worst] > 0 else None)
    return out


def block_split_reference_risk(f_hat_blocks, f_ref_a_blocks, f_ref_b_blocks, var_ref, n_cap):
    """Paper 18, Thm 1 and §2.5. One independent evaluation pair per row."""
    var, q, a, b = _block_inputs(var_ref, f_hat_blocks, f_ref_a_blocks, f_ref_b_blocks)
    out = _risk_summary(q - a, q - b, var, n_cap)
    out["var_hat"] = q.var(axis=0, ddof=1) if len(q) >= 2 else np.full_like(var, np.nan)
    return out


def _contrast_interval(delta):
    from scipy.stats import t

    j = len(delta)
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / math.sqrt(j)) if j >= 2 else None
    half = float(t.ppf(0.975, j - 1)) * se if se is not None else None
    return dict(n_blocks=j, mean_diff=mean, se=se,
                ci95_low=None if half is None else mean - half, ci95_high=None if half is None else mean + half)


def paired_block_risk_contrast(f_q_blocks, f_p_blocks, f_ref_a_blocks, f_ref_b_blocks, var_ref):
    """Q minus P on shared blocks. The prespecified contrast cancels A*B before averaging."""
    var, q, p, a, b = _block_inputs(var_ref, f_q_blocks, f_p_blocks, f_ref_a_blocks, f_ref_b_blocks)
    delta = (q - p) * ((q - a) + (p - b)) / var
    out = _contrast_interval(delta.mean(axis=1))
    if len(q) >= 3:
        # Select separately for each method, then pair on the held-out block.
        worst_q = _held_out_worst((q - a) * (q - b) / var)
        worst_p = _held_out_worst((p - a) * (p - b) / var)
        out["cross_fitted_worst"] = _contrast_interval(worst_q - worst_p)
    return out


def importance_diagnostics(log_weights):
    """HZ-PSIS audits the supplied weights without changing any estimate."""
    from .diagnostics import compute_hurwitz_psis_diagnostics

    lw = np.asarray(log_weights, dtype=float).ravel()
    w = normalize_log_weights(lw, len(lw))
    k = compute_hurwitz_psis_diagnostics(lw).k_hat if len(lw) >= 10 else math.inf
    converged = bool(math.isfinite(k) and k <= 0.5)
    return dict(pareto_k=float(k) if math.isfinite(k) else None, kish_ess=float(1 / (w @ w)),
                converged=converged, diag_clean=converged)


def run_diagnostics(
    chains,
    log_weights=None,
    divergences=None,
    *,
    incremental_weights=False,
    require_divergences: bool = False,
):
    """Self-diagnostics for one completed run. None means the method exposes neither test.

    `converged` is R-hat <= 1.05, or Pareto k-hat <= 0.5 for weighted draws. `diag_clean` also
    requires no divergences. For HMC/NUTS/WALNUTS peers (`require_divergences=True`, including
    `walnutpie` whose API structurally omits divergence counts), missing divergence evidence
    (`divergences is None`) records `divs_unreported=True` and never produces `diag_clean=True`:
    it returns `False` when convergence failed (`R-hat > 1.05`) and `None` (`N/A`) when
    converged. For non-HMC multi-chain methods (`require_divergences=False`), `divs_unreported=True`
    is recorded while `diag_clean` reflects convergence (and still enforces `divergences == 0`
    if divergences are provided).

    PSIS k-hat (`importance_diagnostics`) is only valid for global one-shot importance
    weights w_i ∝ pi(x_i)/q(x_i) from an i.i.d. proposal q. Pass `incremental_weights=True`
    for SMC/AIS incremental tempering weights so they are never used as a convergence
    certificate.
    """
    from .diagnostics import compute_bulk_tail_ess, rank_normalized_split_rhat

    if log_weights is not None:
        if incremental_weights:
            return {"converged": None, "diag_clean": None}
        lw = np.asarray(log_weights, dtype=float).ravel()
        if np.any(lw != lw[0]):
            return importance_diagnostics(lw)
    elif chains is not None and np.ndim(chains) == 3 and len(chains) >= 2:
        if chains.shape[1] >= 4:
            rh = rank_normalized_split_rhat(chains).max_rhat
            ess = compute_bulk_tail_ess(chains)
            ess_b, ess_t = ess.min_ess_bulk, ess.min_ess_tail
        else:
            rh = ess_b = ess_t = math.nan
        converged = bool(math.isfinite(rh) and rh <= 1.05)
        if divergences is None:
            diag_clean: bool | None = (False if not converged else None) if require_divergences else converged
        else:
            diag_clean = bool(converged and divergences == 0)
        return dict(max_rhat=round(float(rh), 6) if math.isfinite(rh) else None,
                    min_ess_bulk=round(float(ess_b), 2) if math.isfinite(ess_b) else None,
                    min_ess_tail=round(float(ess_t), 2) if math.isfinite(ess_t) else None,
                    converged=converged, diag_clean=diag_clean,
                    divs_unreported=bool(divergences is None),
                    **({"divergences": int(divergences)} if divergences is not None else {}))
    return {"converged": None, "diag_clean": None}


def judge_run(verdict: RunVerdict, diagnostics: Mapping[str, Any]) -> RunVerdict:
    """Combine the accuracy of a completed run with its `run_diagnostics`.

    A run that did not converge is `flagged` even when it is accurate, because nobody without
    the reference could rely on it. Divergences alone do not overrule measured accuracy.
    An inaccurate completed run is classified as `"silent_fail"` ONLY with affirmative clean
    diagnostics (`diag_clean is True`, `divs_unreported` not True, AND either an explicit
    non-None finite `divergences == 0` OR a valid PSIS `pareto_k <= 0.5`). An absent
    `"divergences"` key or missing/failed diagnostics (`diag_clean is None` or `False`, or
    `divs_unreported=True`) are classified as `"flagged"`, never `"silent_fail"`.
    """
    if verdict.status != "ok":
        return verdict
    accurate = verdict.reliability == "ok"
    if accurate:
        return replace(verdict, reliability="flagged") if diagnostics.get("converged") is False else verdict
    diag_clean = diagnostics.get("diag_clean")
    divs_unreported = diagnostics.get("divs_unreported") is True
    divs = diagnostics.get("divergences")
    pk = diagnostics.get("pareto_k")
    has_explicit_divs = "divergences" in diagnostics and divs is not None
    if has_explicit_divs:
        # Whenever divergence count is present, it MUST be finite == 0 (never bypassed by pareto_k).
        has_clean_divs = (
            not divs_unreported
            and isinstance(divs, (int, float))
            and not isinstance(divs, bool)
            and math.isfinite(divs)
            and divs == 0
        )
    else:
        # Pure non-MCMC importance-sampling path: no divergence count present, valid PSIS pareto_k <= 0.5.
        has_clean_divs = (
            not divs_unreported
            and "pareto_k" in diagnostics
            and isinstance(pk, (int, float))
            and not isinstance(pk, bool)
            and math.isfinite(pk)
            and pk <= 0.5
        )
    affirmative_clean = (diag_clean is True) and has_clean_divs
    return verdict if affirmative_clean else replace(verdict, reliability="flagged")


def raw_importance_split_reference_risk(f_hat, f_a, log_w_a, f_b, log_w_b, log_c0):
    """Thm 3 raw products for one block, on the common exp(-2 log_c0) Z² scale."""
    q = np.atleast_1d(np.asarray(f_hat, dtype=float))
    if not np.isfinite(q).all() or not np.isfinite(log_c0):
        raise ValueError("nonfinite estimate or target shift")

    def batch(f, lw):
        values = np.asarray(f, dtype=float)
        logs = np.asarray(lw, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape != (logs.size, q.shape[-1]) or logs.ndim != 1:
            raise ValueError("expected (draws, functionals) and one log weight per draw")
        audit = importance_diagnostics(logs)
        with np.errstate(over="raise", invalid="raise"):
            w = np.exp(logs - log_c0)
            z = w.mean()
            if not np.isfinite(z) or z <= 0:
                raise ValueError("invalid common importance scale")
            s = (w @ values) / len(w)
            t = (w @ (values ** 2)) / len(w)
        return z, s, t, audit

    za, sa, ta, audit_a = batch(f_a, log_w_a)
    zb, sb, tb, audit_b = batch(f_b, log_w_b)
    da, db = q * za - sa, q * zb - sb
    return dict(mse_hat=da * db, var_hat=(ta * zb + tb * za) / 2 - sa * sb,
                w_a=da, w_b=db, audit_a=audit_a, audit_b=audit_b)


def raw_importance_block_summary(blocks, n_cap, calibration_var):
    """Ratio of across-block means for ESS. Neither batch is self-normalized."""
    var = np.mean([r["var_hat"] for r in blocks], axis=0)
    if np.any(var <= 0) or not np.isfinite(var).all():
        raise ValueError("nonpositive raw reference variance")
    # The selection step must not see the held-out batch through the denominator.
    # The fixed calibration variance differs from its unnormalized counterpart
    # by a target-wide factor, irrelevant to the argmax.
    return _risk_summary(np.stack([r["w_a"] for r in blocks]), np.stack([r["w_b"] for r in blocks]),
                         var, n_cap, selection_var=calibration_var)


class RefereeV2:
    """Frozen Referee v2 for one case. Build with `RefereeV2.build`."""

    def __init__(
        self,
        *,
        case_id: str,
        n_draws: int,
        transform: WhitenedAsinhTransform,
        secret_functionals: SecretFunctionals,
        slice_dirs: np.ndarray,
        quantile_probs: np.ndarray,
        ref_slice_quantiles: np.ndarray,
        ref_mean_z: np.ndarray,
        ref_corr: np.ndarray,
        rff_omega: np.ndarray,
        rff_phase: np.ndarray,
        ref_rff_mean: np.ndarray,
        component_log_joint: ComponentLogJoint | None,
        domain_indicators: DomainIndicators | None,
        radial_thresholds: np.ndarray,
        linear_scale: np.ndarray,
        linear_whitener: np.ndarray,
        linear_radial_thresholds: np.ndarray,
        ref_domain_mean: np.ndarray,
        ref_domain_sd: np.ndarray,
        domain_names: tuple[str, ...],
        f_ref_a: np.ndarray,
        f_ref_b: np.ndarray,
        f_var_ref: np.ndarray,
        alpha: float,
    ) -> None:
        self.case_id = case_id
        self.n_draws = int(n_draws)
        self.ladder = rung_ladder(n_draws)
        self.transform = transform
        self.functionals = secret_functionals
        self._slice_dirs = slice_dirs
        self._probs = quantile_probs
        self._ref_q = ref_slice_quantiles
        self._ref_mean_z = ref_mean_z
        self._ref_corr = ref_corr
        self._omega = rff_omega
        self._phase = rff_phase
        self._ref_rff = ref_rff_mean
        self._component_log_joint = component_log_joint
        self._domain_indicators = domain_indicators
        self._radial_thr = radial_thresholds
        self._lin_scale = linear_scale
        self._lin_whitener = linear_whitener
        self._lin_radial_thr = linear_radial_thresholds
        self._ref_dom_mean = ref_domain_mean
        self._ref_dom_sd = ref_domain_sd
        self.domain_names = domain_names
        self._f_ref_a = f_ref_a
        self._f_ref_b = f_ref_b
        self._f_var_ref = f_var_ref
        self.alpha = float(alpha)
        self.null: NullCDFTable | None = None

    @property
    def seed_id(self) -> str:
        return self.functionals.seed_id

    # ---- construction -----------------------------------------------------

    @classmethod
    def build(
        cls,
        *,
        case_id: str,
        n_draws: int,
        ref_calib: np.ndarray,
        ref_eval: np.ndarray,
        null_sampler: NullSampler,
        secret: RefereeSecret,
        component_log_joint: ComponentLogJoint | None = None,
        domain_indicators: DomainIndicators | None = None,
        domain_names: Sequence[str] = (),
        n_null: int | Sequence[int] = 400,
        alpha: float = ALPHA,
        null_seed: int = 0,
        shared_reference: bool = True,
        calib_asinh_stats: Mapping[str, np.ndarray] | None = None,
        calib_lin_stats: Mapping[str, np.ndarray] | None = None,
        shrink_cov: bool = False,
        ref_thresh: np.ndarray | None = None,
    ) -> RefereeV2:
        """Freeze the transform on `ref_calib`, summarize `ref_eval`, and calibrate the null.

        For the legacy shared-pair estimator only, split `ref_eval` into two halves.
        Block scoring supplies separate risk batches and only uses this pool for iid@n.
        """
        calib = np.asarray(ref_calib, dtype=np.float64)
        ev = np.asarray(ref_eval, dtype=np.float64)
        if calib.ndim != 2 or ev.ndim != 2 or calib.shape[1] != ev.shape[1]:
            raise ValueError(f"ref_calib {calib.shape} and ref_eval {ev.shape} must be (M, D) with equal D")
        if ev.shape[0] < 64:
            raise ValueError("ref_eval needs at least 64 draws")
        transform = WhitenedAsinhTransform.fit(
            calib,
            asinh_stats=calib_asinh_stats,
            shrink_cov=shrink_cov,
        )
        d = transform.dim
        z_calib = transform.transform(calib)
        z_eval = transform.transform(ev)

        functionals = SecretFunctionals.build(secret, z_calib, case_id)
        srng = secret.rng(f"slices:{case_id}")
        slice_dirs = _unit_rows(srng.standard_normal((N_SLICE_DIRECTIONS, d))).T  # (D, K)
        probs = (np.arange(N_QUANTILE_GRID) + 0.5) / N_QUANTILE_GRID
        ref_q = _quantiles_on_grid(z_eval @ slice_dirs, None, probs)

        # Frozen multi-bandwidth RFF features (bandwidth from ref_calib only)
        sub = z_calib[: min(len(z_calib), 1000)]
        sq = np.sum(sub * sub, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * sub @ sub.T, 0.0)
        med = float(np.sqrt(np.median(d2[np.triu_indices(len(sub), k=1)])))
        med = med if med > 0.0 and math.isfinite(med) else 1.0
        rrng = secret.rng(f"rff:{case_id}")
        per = N_RFF_FEATURES // len(RFF_BANDWIDTH_MULTIPLIERS)
        omegas = [rrng.standard_normal((d, per)) / (mult * med) for mult in RFF_BANDWIDTH_MULTIPLIERS]
        omega = np.hstack(omegas)
        phase = rrng.uniform(0.0, 2.0 * math.pi, size=omega.shape[1])
        ref_rff = _wmean(np.sqrt(2.0 / omega.shape[1]) * np.cos(z_eval @ omega + phase[None, :]), None)

        if ref_thresh is not None:
            thresh_x = np.asarray(ref_thresh, dtype=np.float64)
            if thresh_x.ndim != 2 or thresh_x.shape[1] != d or thresh_x.shape[0] < 16:
                raise ValueError(f"ref_thresh must be (M>=16, {d}), got {thresh_x.shape}")
            z_thresh = transform.transform(thresh_x)
        else:
            thresh_x = calib
            z_thresh = z_calib

        if ref_thresh is None and calib_asinh_stats is not None and "radial_thr" in calib_asinh_stats:
            radial_thr = np.asarray(calib_asinh_stats["radial_thr"], dtype=np.float64)
            if radial_thr.shape != (3,):
                raise ValueError(f"calib_asinh_stats['radial_thr'] must have shape (3,), got {radial_thr.shape}")
        else:
            radial = np.sqrt(np.sum(z_thresh * z_thresh, axis=1))
            radial_thr = np.quantile(radial, [0.05, 0.5, 0.95])

        # Robust linear whitening (median, MAD scale, normal-score correlation) for Mahalanobis-type
        # radii: exact for Gaussians and finite for infinite-variance targets.
        if calib_lin_stats is not None:
            lin_scale = np.asarray(
                calib_lin_stats["scale"] if "scale" in calib_lin_stats else transform.asinh.scales,
                dtype=np.float64,
            ).copy()
            if lin_scale.shape != (d,):
                raise ValueError(f"calib_lin_stats['scale'] must have shape ({d},), got {lin_scale.shape}")
            if "whitener" in calib_lin_stats:
                lin_whitener = np.atleast_2d(np.asarray(calib_lin_stats["whitener"], dtype=np.float64))
            elif "corr" in calib_lin_stats:
                r_ns = np.atleast_2d(np.asarray(calib_lin_stats["corr"], dtype=np.float64))
                ev_r, evec_r = np.linalg.eigh(0.5 * (r_ns + r_ns.T))
                lin_whitener = (evec_r / np.sqrt(np.maximum(ev_r, 1e-6))[None, :]) @ evec_r.T
            elif "cov" in calib_lin_stats:
                c_lin = np.atleast_2d(np.asarray(calib_lin_stats["cov"], dtype=np.float64))
                sd_lin = np.sqrt(np.maximum(np.diag(c_lin), 1e-30))
                r_ns = np.atleast_2d(c_lin / np.outer(sd_lin, sd_lin))
                ev_r, evec_r = np.linalg.eigh(0.5 * (r_ns + r_ns.T))
                lin_whitener = (evec_r / np.sqrt(np.maximum(ev_r, 1e-6))[None, :]) @ evec_r.T
            else:
                raise ValueError("calib_lin_stats must provide 'corr', 'cov', or 'whitener'")
            if lin_whitener.shape != (d, d):
                raise ValueError(f"linear whitener must have shape ({d}, {d}), got {lin_whitener.shape}")
            if ref_thresh is None and "radial_thr" in calib_lin_stats:
                lin_thr = np.asarray(calib_lin_stats["radial_thr"], dtype=np.float64)
                if lin_thr.shape != (3,):
                    raise ValueError(f"calib_lin_stats['radial_thr'] must have shape (3,), got {lin_thr.shape}")
            else:
                y_thresh = (thresh_x - transform.asinh.medians[None, :]) / lin_scale[None, :]
                lin_radial = np.linalg.norm(y_thresh @ lin_whitener, axis=1)
                lin_thr = np.quantile(lin_radial, [0.05, 0.5, 0.95])
        else:
            lin_fit = fit_linear_calib_stats(calib, asinh=transform.asinh, shrink_cov=shrink_cov)
            lin_scale = lin_fit["scale"]
            lin_whitener = lin_fit["whitener"]
            if ref_thresh is not None:
                y_thresh = (thresh_x - transform.asinh.medians[None, :]) / lin_scale[None, :]
                lin_radial = np.linalg.norm(y_thresh @ lin_whitener, axis=1)
                lin_thr = np.quantile(lin_radial, [0.05, 0.5, 0.95])
            else:
                lin_thr = lin_fit["radial_thr"]

        names = [f"radial_le_q{q:02d}" for q in (5, 50)] + ["radial_gt_q95"]
        names += [f"linear_radial_le_q{q:02d}" for q in (5, 50)] + ["linear_radial_gt_q95"]
        if component_log_joint is not None:
            k = np.asarray(component_log_joint(ev[:2])).shape[1]
            names += [f"responsibility_{j}" for j in range(k)]
        if domain_indicators is not None:
            k = np.asarray(domain_indicators(ev[:2])).shape[1]
            dn = list(domain_names) if domain_names else [f"domain_{j}" for j in range(k)]
            if len(dn) != k:
                raise ValueError(f"domain_names has {len(dn)} entries, indicators return {k}")
            names += dn

        ref = cls(
            case_id=case_id,
            n_draws=n_draws,
            transform=transform,
            secret_functionals=functionals,
            slice_dirs=slice_dirs,
            quantile_probs=probs,
            ref_slice_quantiles=ref_q,
            ref_mean_z=z_eval.mean(axis=0),
            ref_corr=_weighted_corr(_normal_scores(z_eval, None), None),
            rff_omega=omega,
            rff_phase=phase,
            ref_rff_mean=ref_rff,
            component_log_joint=component_log_joint,
            domain_indicators=domain_indicators,
            radial_thresholds=radial_thr,
            linear_scale=lin_scale,
            linear_whitener=lin_whitener,
            linear_radial_thresholds=lin_thr,
            ref_domain_mean=np.zeros(0),
            ref_domain_sd=np.ones(0),
            domain_names=tuple(names),
            f_ref_a=np.zeros(0),
            f_ref_b=np.zeros(0),
            f_var_ref=np.zeros(0),
            alpha=alpha,
        )
        dom_eval = ref._domain_per_draw(ev, z_eval)
        ref._ref_dom_mean = dom_eval.mean(axis=0)
        sd = dom_eval.std(axis=0, ddof=1)
        ref._ref_dom_sd = np.where(sd > 1e-12, sd, 1.0)

        if shared_reference:
            f_eval = functionals.per_draw(z_eval)
            half = f_eval.shape[0] // 2
            ref._f_ref_a = f_eval[:half].mean(axis=0)
            ref._f_ref_b = f_eval[half : 2 * half].mean(axis=0)
        ref._f_var_ref = functionals.per_draw(z_calib).var(axis=0, ddof=1)
        ref.null = ref.calibrate_null(null_sampler, n_null=n_null, seed=null_seed)
        return ref

    def calibrate_null(self, sampler: NullSampler, *, n_null: int | Sequence[int] = 400, seed: int = 0) -> NullCDFTable:
        """Empirical null of all statistics for `iid@n` at each ladder rung."""
        counts = [int(n_null)] * len(self.ladder) if isinstance(n_null, (int, np.integer)) else [int(b) for b in n_null]
        if len(counts) != len(self.ladder) or min(counts) < 20:
            raise ValueError(f"n_null must be an int or {len(self.ladder)} ints, each >= 20")
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5EF2]))
        level = 1.0 - self.alpha / N_STATS
        tables: list[np.ndarray] = []
        thr = np.empty((len(self.ladder), N_STATS))
        # Draws come off `rng` in replicate order; only the pure `_stats` runs on this process's cores.
        # One BLAS thread per replicate, because OpenBLAS serializes concurrent multi-threaded calls.
        workers = min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
        with threadpool_limits(1, user_api="blas"), ThreadPoolExecutor(workers) as pool:
            for i, (n, b) in enumerate(zip(self.ladder, counts)):
                stats = np.empty((b, N_STATS))
                for lo in range(0, b, 2 * workers):  # bounded batches: replicates of wide targets are large
                    xs = [np.asarray(sampler(rng, n), dtype=np.float64) for _ in range(lo, min(b, lo + 2 * workers))]
                    stats[lo : lo + len(xs)] = list(pool.map(lambda x: self._stats(x, None)[0], xs))
                stats = np.sort(stats, axis=0)
                tables.append(stats)
                thr[i] = [conformal_threshold(stats[:, k], level) for k in range(N_STATS)]
        return NullCDFTable(ladder=tuple(self.ladder), alpha=self.alpha, null_stats=tuple(tables), thresholds=thr)

    # ---- statistics -------------------------------------------------------

    def _domain_per_draw(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        r = np.sqrt(np.sum(z * z, axis=1))
        y = (x - self.transform.asinh.medians[None, :]) / self._lin_scale[None, :]
        r_lin = np.linalg.norm(y @ self._lin_whitener, axis=1)
        cols = [
            (r <= self._radial_thr[0]).astype(np.float64),
            (r <= self._radial_thr[1]).astype(np.float64),
            (r > self._radial_thr[2]).astype(np.float64),
            (r_lin <= self._lin_radial_thr[0]).astype(np.float64),
            (r_lin <= self._lin_radial_thr[1]).astype(np.float64),
            (r_lin > self._lin_radial_thr[2]).astype(np.float64),
        ]
        parts = [np.column_stack(cols)]
        if self._component_log_joint is not None:
            lj = np.asarray(self._component_log_joint(x), dtype=np.float64)
            parts.append(np.exp(lj - logsumexp(lj, axis=1, keepdims=True)))
        if self._domain_indicators is not None:
            parts.append(np.asarray(self._domain_indicators(x), dtype=np.float64))
        return np.hstack(parts)

    def _stats(self, x: np.ndarray, w: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Return `(stats (5,), z)` for draws `x` with optional normalized weights."""
        z = self.transform.transform(x)
        d = z.shape[1]
        t1 = float(np.linalg.norm(_wmean(z, w) - self._ref_mean_z))
        if d >= 2:
            c = _weighted_corr(_normal_scores(z, w), w)
            iu = np.triu_indices(d, k=1)
            t2 = float(np.sqrt(np.mean((c[iu] - self._ref_corr[iu]) ** 2)))
        else:
            t2 = 0.0
        q = _quantiles_on_grid(z @ self._slice_dirs, w, self._probs)
        t3 = float(np.max(np.mean(np.abs(q - self._ref_q), axis=0)))
        phi = np.sqrt(2.0 / self._omega.shape[1]) * np.cos(z @ self._omega + self._phase[None, :])
        t4 = float(np.sum((_wmean(phi, w) - self._ref_rff) ** 2))
        dom = _wmean(self._domain_per_draw(x, z), w)
        t5 = float(np.max(np.abs(dom - self._ref_dom_mean) / self._ref_dom_sd))
        return np.array([t1, t2, t3, t4, t5]), z

    # ---- scoring ----------------------------------------------------------

    def evaluate_run(
        self,
        draws: np.ndarray | None,
        log_weights: np.ndarray | None = None,
        *,
        abstain: bool = False,
        abstain_reason: str | None = None,
        allow_over_cap: bool = False,
        run_status: str | None = None,
    ) -> RunVerdict:
        """Score one run. `draws` may be `(N, D)` or chain-major `(C, N, D)`.

        `reliability="silent_fail"` is strictly for runs that completed with finite draws (or
        violated draw/weight contract while claiming completion) without warning. Explicit
        runtime failures (`run_status` in `{"timeout", "crash", "error"}` or `draws is None`)
        report `"timeout"` or `"error"`, never `"silent_fail"`.
        """
        assert self.null is not None, "null table not calibrated"
        empty_stats = {k: math.nan for k in STAT_NAMES}
        no_pass = {name: False for name in RUNG_NAMES}
        if abstain:
            return RunVerdict("abstain", 0, empty_stats, no_pass, 0, 0, None, "abstain", abstain_reason)
        norm_status = str(run_status).strip().lower() if run_status is not None else None
        if norm_status == "timeout":
            return RunVerdict("invalid", 0, empty_stats, no_pass, 0, 0, None, "timeout", abstain_reason or "timeout")
        if norm_status in ("crash", "error"):
            return RunVerdict("invalid", 0, empty_stats, no_pass, 0, 0, None, "error", abstain_reason or norm_status)
        if draws is None:
            reason_str = str(abstain_reason or "run returned no draws")
            is_timeout = "timeout" in reason_str.lower() or "timed out" in reason_str.lower()
            fail_rel: Reliability = "timeout" if is_timeout else "error"
            return RunVerdict("invalid", 0, empty_stats, no_pass, 0, 0, None, fail_rel, reason_str)
        try:
            x = np.asarray(draws, dtype=np.float64)
            if x.ndim == 3:
                x = x.reshape(-1, x.shape[-1])
            if x.ndim != 2 or x.shape[1] != self.transform.dim:
                raise ValueError(f"draws must be (N, {self.transform.dim}) or (C, N, {self.transform.dim}), got {x.shape}")
            n_run = x.shape[0]
            if n_run < 2:
                raise ValueError("need at least 2 draws")
            if not allow_over_cap and n_run > self.n_draws:
                raise ValueError(f"run returned {n_run} draws, over the N={self.n_draws} cap")
            if not np.all(np.isfinite(x)):
                raise ValueError("draws contain non-finite values")
            w = normalize_log_weights(log_weights, n_run)
            stats, z = self._stats(x, w)
            f_means = self.functionals.means(z, w)
        except (ValueError, FloatingPointError) as exc:
            return RunVerdict("invalid", 0, empty_stats, no_pass, 0, 0, None, "error", str(exc))

        passes: dict[str, bool] = {}
        n_rung = 0
        rung: str | None = None
        still = True
        for i, (n, name) in enumerate(zip(self.ladder, RUNG_NAMES)):
            ok = still and bool(np.all(stats <= self.null.thresholds[i]))
            passes[name] = ok
            if ok:
                n_rung, rung = n, name
            still = ok
        n_rel = min(n_rung, n_run, self.n_draws)
        reliability: Reliability = "ok" if n_rung > 0 else "silent_fail"
        return RunVerdict(
            "ok",
            n_run,
            {k: float(v) for k, v in zip(STAT_NAMES, stats)},
            passes,
            n_rung,
            n_rel,
            rung,
            reliability,
            None,
            f_means,
        )

    @property
    def calibration_var(self) -> np.ndarray:
        """Variance of individual draws, frozen independently of the evaluation blocks."""
        return self._f_var_ref

    def block_references(self, n_blocks, *, secret=None, sample_exact=None, pool_b=None):
        """Generate shared evaluation pairs once per target, independent of calibration.

        Contiguous disjoint MCMC segments avoid resampling overlap but may retain serial dependence.
        """
        if n_blocks < 1:
            raise ValueError("need at least one block")
        if pool_b is not None:
            if len(pool_b) < 2 * n_blocks:
                raise ValueError("too few stored draws for disjoint reference halves")
            halves = np.array_split(pool_b, 2 * n_blocks)
        else:
            halves = (part for i in range(n_blocks) for part in np.split(
                sample_exact(secret.rng(f"evaluation:{self.case_id}:{i}"), 8000), 2))
        means = np.stack([self.functionals.means(self.transform.transform(x), None) for x in halves])
        return means[::2], means[1::2]

    def bias_ess(self, verdicts: Sequence[RunVerdict]) -> BiasESSReport:
        """Cross-replicate Bias-ESS over the 64 secret functionals.

        Any abstained replicate makes the set `abstain` and any invalid one `silent_fail`.
        Otherwise see `aggregate_reliability`.
        """
        if not self._f_ref_a.size:
            raise ValueError("block references required for this referee")
        if not verdicts:
            raise ValueError("need at least one replicate")
        groups = self.functionals.groups
        zeros = np.zeros(N_SECRET_FUNCTIONALS)
        if any(v.status == "invalid" for v in verdicts):
            invalid_rel = aggregate_reliability([v.reliability for v in verdicts])
            return BiasESSReport(self.seed_id, len(verdicts), self.n_draws, 0.0, 0.0, 0.0, "invalid", {}, zeros, zeros, self._f_var_ref, zeros, invalid_rel)
        if any(v.status == "abstain" for v in verdicts):
            return BiasESSReport(self.seed_id, len(verdicts), self.n_draws, 0.0, 0.0, 0.0, "abstain", {}, zeros, zeros, self._f_var_ref, zeros, "abstain")
        f_hat = np.vstack([v.functional_means for v in verdicts])  # type: ignore[list-item]
        mse_hat, b2_hat, ess_f = split_reference_bias_ess(f_hat, self._f_ref_a, self._f_ref_b, self._f_var_ref, self.n_draws)
        group_min = {g: float(np.min(ess_f[[i for i, gg in enumerate(groups) if gg == g]])) for g, _ in SECRET_FUNCTIONAL_LAYOUT}
        worst = min(group_min, key=lambda g: group_min[g])
        with np.errstate(divide="ignore", invalid="ignore"):
            floor = self._f_var_ref / float(self.n_draws)
            b_only = np.where(
                np.isfinite(b2_hat) & (self._f_var_ref > 0.0),
                self._f_var_ref / np.maximum(np.nan_to_num(b2_hat, nan=0.0), floor),
                float(self.n_draws),
            )
        bias_ess = float(np.min(ess_f))
        reliability = aggregate_reliability([v.reliability for v in verdicts], bias_ess)
        return BiasESSReport(
            seed_id=self.seed_id,
            n_replicates=len(verdicts),
            n_cap=self.n_draws,
            bias_ess=bias_ess,
            bias_ess_median=float(np.median(ess_f)),
            bias_ess_bias_only=float(np.min(np.minimum(b_only, float(self.n_draws)))),
            worst_group=worst,
            group_min=group_min,
            mse_hat=mse_hat,
            b2_hat=b2_hat,
            var_ref=self._f_var_ref.copy(),
            bias_ess_f=ess_f,
            reliability=reliability,
        )

    def summary_json(self) -> dict[str, Any]:
        """Public, secret-free description (no directions, thresholds of functionals or key)."""
        return {
            "case_id": self.case_id,
            "n_draws": self.n_draws,
            "seed_id": self.seed_id,
            "stats": list(STAT_NAMES),
            "domain_functionals": list(self.domain_names),
            "n_secret_functionals": N_SECRET_FUNCTIONALS,
            "null": None if self.null is None else self.null.to_json(),
        }


# ---------------------------------------------------------------------------
# Null samplers
# ---------------------------------------------------------------------------


def block_bootstrap_sampler(pool: np.ndarray, *, block_len: int | None = None) -> NullSampler:
    """Moving-block bootstrap from a chain-ordered pool `(T, D)` or `(C, T, D)`.

    Blocks never straddle chains. Use for references without an exact sampler.
    """
    arr = np.asarray(pool, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"pool must be (T, D) or (C, T, D), got {arr.shape}")
    c, t, _ = arr.shape
    bl = int(block_len) if block_len is not None else max(1, int(round(t ** (1.0 / 3.0))))
    if bl > t:
        raise ValueError(f"block_len {bl} exceeds chain length {t}")

    def _sample(rng: np.random.Generator, n: int) -> np.ndarray:
        n_blocks = -(-n // bl)
        chains = rng.integers(0, c, size=n_blocks)
        starts = rng.integers(0, t - bl + 1, size=n_blocks)
        idx = starts[:, None] + np.arange(bl)[None, :]
        out = arr[chains[:, None], idx].reshape(-1, arr.shape[2])
        return out[:n]

    return _sample


# ---------------------------------------------------------------------------
# Reliability ranking & Kaplan-Meier RMST
# ---------------------------------------------------------------------------


def aggregate_reliability(labels: Sequence[str], bias_ess: float | None = None) -> Reliability:
    """Worst label over replicates: silent_fail > error > timeout > flagged > abstain > ok.

    A worst-case Bias-ESS at or below `BIAS_ESS_SILENT_FLOOR` is a silent failure of the whole
    set, unless a replicate was explicitly flagged or failed with a loud runtime error/timeout.
    """
    if not labels:
        return "silent_fail"
    worst = max(labels, key=lambda s: RELIABILITY_ORDER[s])
    if bias_ess is not None and bias_ess <= BIAS_ESS_SILENT_FLOOR and worst not in ("flagged", "timeout", "error"):
        return "silent_fail"
    return worst  # type: ignore[return-value]


def kaplan_meier_rmst(times: Sequence[float], events: Sequence[bool], tau: float) -> float:
    """Restricted mean survival time `int_0^tau S(t) dt` of time-to-`n*` with right censoring.

    `events[i]` is True when run `i` reached the target rung at `times[i]`, and False when it
    was censored there (budget exhausted, abstained or failed). Lower RMST is faster.
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    if t.shape != e.shape or t.ndim != 1 or len(t) == 0:
        raise ValueError("times and events must be equal-length non-empty 1D sequences")
    if not (tau > 0 and math.isfinite(tau)):
        raise ValueError("tau must be positive finite")
    t = np.where(np.isfinite(t), t, math.inf)
    order = np.lexsort((~e, t))  # events before censorings at tied times
    t, e = t[order], e[order]
    at_risk = len(t)
    surv = 1.0
    area = 0.0
    prev = 0.0
    i = 0
    while i < len(t) and t[i] < tau:
        ti = t[i]
        d = 0
        c = 0
        while i < len(t) and t[i] == ti:
            d += int(e[i])
            c += int(not e[i])
            i += 1
        area += surv * (ti - prev)
        prev = ti
        if at_risk > 0 and d > 0:
            surv *= 1.0 - d / at_risk
        at_risk -= d + c
    area += surv * (tau - prev)
    return float(area)


@dataclass(frozen=True)
class MethodStanding:
    method_id: str
    reliability: Reliability
    bias_ess: float
    rmst: float


def rank_methods(standings: Sequence[MethodStanding]) -> list[MethodStanding]:
    """Strict order: reliability (ok > abstain > flagged > silent_fail), then lower RMST, then higher Bias-ESS."""
    return sorted(standings, key=lambda s: (RELIABILITY_ORDER[s.reliability], s.rmst, -s.bias_ess, s.method_id))


# ---------------------------------------------------------------------------
# Adapters for the analytic targets
# ---------------------------------------------------------------------------


def gaussian_mixture_log_joint(centers: np.ndarray, log_weights: np.ndarray, cov: np.ndarray) -> ComponentLogJoint:
    """`log pi_j + log N(x; mu_j, Sigma)` for a shared-covariance Gaussian mixture."""
    mu = np.asarray(centers, dtype=np.float64)
    lw = np.asarray(log_weights, dtype=np.float64)
    prec = np.linalg.inv(np.asarray(cov, dtype=np.float64))
    _, logdet = np.linalg.slogdet(cov)
    d = mu.shape[1]
    norm = -0.5 * (d * math.log(2.0 * math.pi) + logdet)

    def _f(x: np.ndarray) -> np.ndarray:
        diff = np.asarray(x, dtype=np.float64)[:, None, :] - mu[None, :, :]
        q = np.einsum("nki,ij,nkj->nk", diff, prec, diff)
        return lw[None, :] + norm - 0.5 * q

    return _f


def student_t_mixture_log_joint(centers: np.ndarray, log_weights: np.ndarray, scale: float, nu: float) -> ComponentLogJoint:
    """`log pi_j + log t_nu(x; mu_j, scale^2 I)` for an isotropic multivariate-t mixture."""
    from scipy.special import gammaln

    mu = np.asarray(centers, dtype=np.float64)
    lw = np.asarray(log_weights, dtype=np.float64)
    d = mu.shape[1]
    norm = float(gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu)) - 0.5 * d * math.log(nu * math.pi * scale * scale)

    def _f(x: np.ndarray) -> np.ndarray:
        diff = np.asarray(x, dtype=np.float64)[:, None, :] - mu[None, :, :]
        q = np.sum(diff * diff, axis=2) / (scale * scale)
        return lw[None, :] + norm - 0.5 * (nu + d) * np.log1p(q / nu)

    return _f


def funnel_neck_indicators(v_thresholds: Sequence[float] = (-4.5, -3.0, -1.5)) -> tuple[DomainIndicators, tuple[str, ...]]:
    """Funnel-neck masses `1{v < c}` on coordinate 0."""
    thr = np.asarray(v_thresholds, dtype=np.float64)

    def _f(x: np.ndarray) -> np.ndarray:
        return (np.asarray(x)[:, :1] < thr[None, :]).astype(np.float64)

    return _f, tuple(f"funnel_neck_v_lt_{c:g}" for c in thr)


def _indicator_fn(cols: Callable[[np.ndarray], Sequence[np.ndarray]]) -> DomainIndicators:
    def _f(x: np.ndarray) -> np.ndarray:
        return np.column_stack(cols(np.atleast_2d(np.asarray(x, dtype=np.float64)))).astype(np.float64)

    return _f


def split_target_domain_spec(target: Any) -> tuple[ComponentLogJoint | None, DomainIndicators | None, tuple[str, ...]] | None:
    """Responsibilities / geometry indicators of the val and holdout targets (`None`: not one of them).

    Indicators are defined in each target's own latent coordinates (`target.latent`, `target.whiten`)
    and thresholds are set so every indicator holds 5-70% of the exact mass.
    """
    name = type(target).__name__
    if name in ("LogisticBimodal8DTarget", "BetaLogitMultimodal10DTarget"):
        return (lambda x: target.component_log_joint(target.latent(x))), None, ()
    if name == "RotatedMultiDriverFunnel16DTarget":

        def mdf(x: np.ndarray) -> list[np.ndarray]:
            w = target.latent(x)
            return [w[:, 0] < -2.5, w[:, 1] < -2.5, (w[:, 0] < -1.0) & (w[:, 1] < -1.0), w[:, 0] > 2.5, w[:, 1] > 2.5]

        return None, _indicator_fn(mdf), ("neck1_t1_lt_-2.5", "neck2_t2_lt_-2.5", "both_necks_t_lt_-1", "mouth1_t1_gt_2.5", "mouth2_t2_gt_2.5")
    if name == "RotatedBanana12DTarget":

        def ban(x: np.ndarray) -> list[np.ndarray]:
            w = target.latent(x)
            return [np.abs(target.ridge_residual(w)) < 0.5, w[:, 0] < -2.0, w[:, 0] > 2.0, w[:, 1] > 1.5]

        return None, _indicator_fn(ban), ("banana_ridge_abs_r_lt_0.5", "banana_left_w1_lt_-2", "banana_right_w1_gt_2", "banana_arms_w2_gt_1.5")
    if name == "CrossedHierarchy20DTarget":

        def crossed(x: np.ndarray) -> list[np.ndarray]:
            w = target.latent(x)
            eta = w[:, : target.n_drivers] @ target.loadings.T
            return [w[:, 0] < -1.5, w[:, 1] < -1.5, w[:, 2] < -1.5, np.mean(eta, axis=1) < -0.5, np.min(eta, axis=1) < -2.0]

        return None, _indicator_fn(crossed), ("driver0_lt_-1.5", "driver1_lt_-1.5", "driver2_lt_-1.5", "eta_mean_lt_-0.5", "eta_min_lt_-2")
    if name == "SkewNormal64DTarget":

        def skew(x: np.ndarray) -> list[np.ndarray]:
            y = target.whiten(x)
            ap = y @ target.alpha
            return [ap < 0.0, ap > 2.0, np.sum(y * y, axis=1) > 80.0]

        return None, _indicator_fn(skew), ("skew_alpha_y_lt_0", "skew_alpha_y_gt_2", "skew_radius2_gt_80")
    return None


def target_domain_spec(target: Any) -> tuple[ComponentLogJoint | None, DomainIndicators | None, tuple[str, ...]]:
    """Mixture responsibilities and geometry indicators for the built-in analytic targets."""
    split_spec = split_target_domain_spec(target)
    if split_spec is not None:
        return split_spec
    name = type(target).__name__
    if name == "ExactBimodalTarget":
        return gaussian_mixture_log_joint(target.centers, np.log([0.5, 0.5]), target.cov), None, ()
    if name == "ExactMultimodal4DTarget":
        return gaussian_mixture_log_joint(target.centers, target.log_weights, target.var * np.eye(target.dim)), None, ()
    if name == "StudentTMixture10DTarget":
        return student_t_mixture_log_joint(target.centers, target.log_weights, target.scale, target.nu), None, ()
    if name == "ExactFunnel10DTarget":
        fn, names = funnel_neck_indicators()
        return None, fn, names
    return None, None, ()


def build_exact_referee(
    case_id: str,
    target: Any,
    n_draws: int,
    secret: RefereeSecret,
    *,
    seed: int = 0,
    ref_calib_n: int | None = None,
    ref_eval_n: int | None = None,
    shared_reference: bool = True,
    n_null: int | Sequence[int] = 400,
    alpha: float = ALPHA,
) -> RefereeV2:
    """Referee for a target with `sample_exact(rng, n)`; nulls use fresh exact draws."""
    d = int(getattr(target, "dim"))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xC0DE]))
    m_cal = int(ref_calib_n or max(4000, 20 * d))
    m_eval = int(ref_eval_n or max(8000, 4 * int(n_draws)))
    ref_calib = target.sample_exact(rng, m_cal)
    ref_eval = target.sample_exact(rng, m_eval)
    comp, dom, names = target_domain_spec(target)
    return RefereeV2.build(
        case_id=case_id,
        n_draws=n_draws,
        ref_calib=ref_calib,
        ref_eval=ref_eval,
        shared_reference=shared_reference,
        null_sampler=lambda r, n: target.sample_exact(r, n),
        secret=secret,
        component_log_joint=comp,
        domain_indicators=dom,
        domain_names=names,
        n_null=n_null,
        alpha=alpha,
        null_seed=seed + 1,
    )


def build_frontier_referee(case: Any, n_draws: int, secret: RefereeSecret, **kwargs: Any) -> RefereeV2:
    """Referee v2 for one canonical Frontier `PanelCase` (exact-truth targets only)."""
    target = case.target
    if not hasattr(target, "sample_exact"):
        raise ValueError(f"{case.case_id}: Referee v2 exact nulls need target.sample_exact")
    return build_exact_referee(case.case_id, target, n_draws, secret, **kwargs)


def evaluate_replicates(
    referee: RefereeV2,
    runs: Sequence[tuple[np.ndarray | None, np.ndarray | None] | Mapping[str, Any]],
) -> tuple[list[RunVerdict], BiasESSReport]:
    """Score replicate runs and their Bias-ESS. A mapping may carry `abstain`/`abstain_reason`."""
    verdicts: list[RunVerdict] = []
    for run in runs:
        if isinstance(run, Mapping):
            verdicts.append(
                referee.evaluate_run(
                    run.get("draws"),
                    run.get("log_weights"),
                    abstain=bool(run.get("abstain", False)),
                    abstain_reason=run.get("abstain_reason"),
                    run_status=run.get("status"),
                )
            )
        else:
            draws, lw = run
            verdicts.append(referee.evaluate_run(draws, lw))
    return verdicts, referee.bias_ess(verdicts)


__all__ = [
    "ALPHA",
    "BIAS_ESS_SILENT_FLOOR",
    "N_SECRET_FUNCTIONALS",
    "RUNG_NAMES",
    "SECRET_FUNCTIONAL_LAYOUT",
    "STAT_NAMES",
    "BiasESSReport",
    "MethodStanding",
    "NullCDFTable",
    "RefereeSecret",
    "RefereeV2",
    "RunVerdict",
    "SecretFunctionals",
    "WhitenedAsinhTransform",
    "aggregate_reliability",
    "judge_run",
    "block_bootstrap_sampler",
    "block_split_reference_risk",
    "paired_block_risk_contrast",
    "raw_importance_split_reference_risk",
    "raw_importance_block_summary",
    "importance_diagnostics",
    "run_diagnostics",
    "build_exact_referee",
    "build_frontier_referee",
    "conformal_threshold",
    "evaluate_replicates",
    "fit_linear_calib_stats",
    "funnel_neck_indicators",
    "gaussian_mixture_log_joint",
    "kaplan_meier_rmst",
    "normalize_log_weights",
    "rank_methods",
    "rung_ladder",
    "split_reference_bias_ess",
    "student_t_mixture_log_joint",
    "split_target_domain_spec",
    "target_domain_spec",
]
