"""Paper-derived MCMC, parallel-straggler, and importance-sampling diagnostics.

Implements diagnostic upgrades from the apin audit & redesign:
- Papers 02 & 11: Uncapped rank-normalized split-Rhat preserving `(n_chains, n_draws, dim)`
  chain & iteration identity. Distinct constant chains return `math.inf`; identical
  constant chains return explicit `status="undefined_identical_constants"` (never 1.0).
- Paper 11: Straggler prefix-survival telemetry exposing batch-weighted post-warmup
  survivorship bias (`scheduled_count`, `completed_count`, `timed_out_count`,
  `committed_steps`, `prefix_survival_rate`).
- Paper 14: Side-by-side Hurwitz-zeta PSIS diagnostics (`k_hat`, `k_hat_2nd`, `k_hat_safe`)
  strictly as diagnostic metadata (never used in primary leaderboard ranking).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.special import ndtri
from scipy.stats import norm, rankdata

RhatStatus = Literal[
    "ok",
    "divergent_constant_chains",
    "undefined_identical_constants",
    "non_finite",
]


@dataclass(frozen=True)
class SplitRhatResult:
    """Uncapped rank-normalized split-Rhat summary with explicit constant-chain semantics."""

    rhat_per_dim: tuple[float, ...]
    status_per_dim: tuple[RhatStatus, ...]
    max_rhat: float
    status: RhatStatus
    n_chains: int
    n_draws_per_chain: int
    dim: int


def preserve_chain_identity(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Return `(flat_draws_2d, chain_draws_3d)` preserving chain identity when available.

    - If `draws` has shape `(n_chains, n_draws, dim)`, returns the flattened `(n_chains * n_draws, dim)`
      view alongside the original 3D array so chain diagnostics run before flattening.
    - If `draws` is already 2D `(n_total, dim)`, returns `(draws, None)`.
    """
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim == 3:
        n_chains, n_draws, dim = arr.shape
        return arr.reshape(n_chains * n_draws, dim), arr
    if arr.ndim == 2:
        return arr, None
    raise ValueError(f"draws must be 2D (N, D) or 3D (C, N, D), got shape {arr.shape}")


def _split_rhat_matrix(sub: np.ndarray) -> tuple[float, RhatStatus]:
    """Compute raw split-Rhat on `(n_split_chains, n_half)` with uncapped constant-chain handling."""
    if not np.all(np.isfinite(sub)):
        return math.nan, "non_finite"
    m, n = sub.shape
    chain_means = np.mean(sub, axis=1)
    chain_vars = np.var(sub, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n * np.var(chain_means, ddof=1))

    if w == 0.0:
        if b == 0.0 and float(np.ptp(sub)) == 0.0:
            return math.nan, "undefined_identical_constants"
        return math.inf, "divergent_constant_chains"

    var_plus = ((n - 1.0) / n) * w + (1.0 / n) * b
    return math.sqrt(max(0.0, var_plus / w)), "ok"


def _rank_normalize_1d_chains(sub: np.ndarray) -> np.ndarray:
    """Vehtari et al. (2021) inverse-normal rank transformation across all split chains."""
    flat = sub.ravel()
    s = flat.size
    ranks = rankdata(flat, method="average")
    u = (ranks - 0.375) / (s + 0.25)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    return ndtri(u).reshape(sub.shape)


def _rank_normalized_split_rhat_1d(chains_2d: np.ndarray) -> tuple[float, RhatStatus]:
    """Compute uncapped max(bulk, folded) rank-normalized split-Rhat for one parameter."""
    n_chains, n_draws = chains_2d.shape
    n_half = n_draws // 2
    if n_chains < 2 or n_half < 2:
        raise ValueError(
            f"split-Rhat requires >= 2 chains and >= 4 draws/chain, got ({n_chains}, {n_draws})"
        )
    if not np.all(np.isfinite(chains_2d)):
        return math.nan, "non_finite"
    sub = _split_chains(chains_2d)

    # Scale-invariant exact constancy checks BEFORE rank-normalization so neither stuck
    # constant chains nor tiny-scale varying chains (e.g. 1e-200) are misclassified.
    if bool(np.all(sub == sub.flat[0])):
        return math.nan, "undefined_identical_constants"
    if bool(np.all(sub == sub[:, :1])):
        return math.inf, "divergent_constant_chains"

    z_bulk = _rank_normalize_1d_chains(sub)
    r_bulk, st_bulk = _split_rhat_matrix(z_bulk)
    if st_bulk != "ok":
        return r_bulk, st_bulk

    folded = _split_chains(np.abs(chains_2d - float(np.median(chains_2d))))
    if bool(np.all(folded == folded.flat[0])):
        return float(r_bulk), "ok"
    if bool(np.all(folded == folded[:, :1])):
        return math.inf, "divergent_constant_chains"
    z_folded = _rank_normalize_1d_chains(folded)
    r_folded, st_folded = _split_rhat_matrix(z_folded)
    if st_folded == "divergent_constant_chains":
        return math.inf, "divergent_constant_chains"
    if st_folded != "ok":
        return float(r_bulk), "ok"

    return float(max(r_bulk, r_folded)), "ok"


def rank_normalized_split_rhat(chains: np.ndarray) -> SplitRhatResult:
    """Compute uncapped rank-normalized split-Rhat preserving `(n_chains, n_draws, dim)` identity.

    Semantics (Papers 02 & 11):
    - Distinct constant chains (e.g. stuck chains at different values) -> `math.inf`
      with `status="divergent_constant_chains"`.
    - Identical constant chains (zero variance within and between) -> `math.nan`
      with `status="undefined_identical_constants"` (NEVER silently returns 1.0).
    - Normal varying chains -> finite uncapped max(bulk, folded) rank-normalized split-Rhat.
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim != 3:
        raise ValueError(f"chains must be 2D (C, N) or 3D (C, N, D), got shape {arr.shape}")

    n_chains, n_draws, dim = arr.shape
    rhats: list[float] = []
    statuses: list[RhatStatus] = []
    for j in range(dim):
        val, st = _rank_normalized_split_rhat_1d(arr[:, :, j])
        rhats.append(val)
        statuses.append(st)

    if any(st == "non_finite" for st in statuses):
        agg_status: RhatStatus = "non_finite"
        max_rhat = math.nan
    elif any(st == "divergent_constant_chains" for st in statuses):
        agg_status = "divergent_constant_chains"
        max_rhat = math.inf
    elif any(st == "undefined_identical_constants" for st in statuses):
        agg_status = "undefined_identical_constants"
        finite_vals = [v for v, st in zip(rhats, statuses) if st == "ok"]
        max_rhat = max(finite_vals) if finite_vals else math.nan
    else:
        agg_status = "ok"
        max_rhat = max(rhats) if rhats else math.nan

    return SplitRhatResult(
        rhat_per_dim=tuple(rhats),
        status_per_dim=tuple(statuses),
        max_rhat=float(max_rhat),
        status=agg_status,
        n_chains=int(n_chains),
        n_draws_per_chain=int(n_draws),
        dim=int(dim),
    )


# ---------------------------------------------------------------------------
# Paper 11: Straggler Prefix-Survival Telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StragglerTelemetry:
    """Structured telemetry exposing parallel/GPU straggler survivorship bias (Paper 11)."""

    scheduled_count: int
    completed_count: int
    timed_out_count: int
    failed_count: int
    committed_steps: tuple[int, ...]
    prefix_survival_rate: float
    completion_rate: float
    straggler_bias_flag: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "scheduled_count": self.scheduled_count,
            "completed_count": self.completed_count,
            "timed_out_count": self.timed_out_count,
            "failed_count": self.failed_count,
            "committed_steps": list(self.committed_steps),
            "prefix_survival_rate": self.prefix_survival_rate,
            "completion_rate": self.completion_rate,
            "straggler_bias_flag": self.straggler_bias_flag,
        }


def compute_straggler_telemetry(
    *,
    scheduled_count: int,
    completed_count: int,
    timed_out_count: int,
    committed_steps: Sequence[int],
    planned_steps_per_unit: int | Sequence[int] | None = None,
    target_steps_per_unit: int | None = None,
    batch_weights: Sequence[float] | None = None,
    failed_count: int = 0,
) -> StragglerTelemetry:
    """Record straggler counts and batch-weighted post-warmup prefix survival rate.

    Requires `planned_steps_per_unit` (int or per-unit sequence, or legacy alias
    `target_steps_per_unit`) whenever `scheduled_count > 0` so batches that all stop
    short of their planned budget accurately report `< 1.0` rather than `1.0`.
    Missing scheduled units beyond `len(committed_steps)` are padded with 0 committed steps.
    """
    if scheduled_count < 0 or completed_count < 0 or timed_out_count < 0 or failed_count < 0:
        raise ValueError("counts must be non-negative")
    if completed_count + timed_out_count + failed_count > scheduled_count:
        raise ValueError(
            f"completed ({completed_count}) + timed_out ({timed_out_count}) + failed ({failed_count}) "
            f"exceeds scheduled_count ({scheduled_count})"
        )

    steps = tuple(max(0, int(s)) for s in committed_steps)
    completion_rate = (completed_count / scheduled_count) if scheduled_count > 0 else 0.0

    if scheduled_count == 0:
        prefix_survival = 0.0
    else:
        planned = planned_steps_per_unit if planned_steps_per_unit is not None else target_steps_per_unit
        if planned is None:
            raise ValueError(
                "planned_steps_per_unit is required when scheduled_count > 0 so partial batches "
                "cannot silently report prefix_survival_rate=1.0"
            )

        padded = list(steps[:scheduled_count])
        if len(padded) < scheduled_count:
            padded.extend([0] * (scheduled_count - len(padded)))

        if isinstance(planned, (int, np.integer)):
            if int(planned) <= 0:
                raise ValueError(f"planned_steps_per_unit must be > 0, got {planned}")
            planned_arr = np.full(scheduled_count, float(int(planned)), dtype=np.float64)
        else:
            if len(planned) != scheduled_count:
                raise ValueError(
                    f"planned_steps_per_unit length {len(planned)} must equal scheduled_count {scheduled_count}"
                )
            planned_arr = np.asarray(planned, dtype=np.float64)
            if not np.all(np.isfinite(planned_arr)) or np.any(planned_arr <= 0.0):
                raise ValueError("planned_steps_per_unit entries must be finite and > 0")

        if batch_weights is not None:
            if len(batch_weights) != scheduled_count:
                raise ValueError(
                    f"batch_weights length {len(batch_weights)} must equal scheduled_count {scheduled_count}"
                )
            w = np.asarray(batch_weights, dtype=np.float64)
            if np.any(w < 0.0) or not np.all(np.isfinite(w)) or float(np.sum(w)) <= 0.0:
                raise ValueError("batch_weights must be finite non-negative with positive sum")
            w = w / float(np.sum(w))
        else:
            w = np.full(scheduled_count, 1.0 / scheduled_count, dtype=np.float64)

        unit_survival = np.minimum(np.asarray(padded, dtype=np.float64), planned_arr) / planned_arr
        prefix_survival = float(np.dot(w, unit_survival))

    bias_flag = bool(timed_out_count > 0 or failed_count > 0 or prefix_survival < 1.0 - 1e-12)
    return StragglerTelemetry(
        scheduled_count=int(scheduled_count),
        completed_count=int(completed_count),
        timed_out_count=int(timed_out_count),
        failed_count=int(failed_count),
        committed_steps=steps,
        prefix_survival_rate=float(np.clip(prefix_survival, 0.0, 1.0)),
        completion_rate=float(np.clip(completion_rate, 0.0, 1.0)),
        straggler_bias_flag=bias_flag,
    )


@dataclass(frozen=True)
class BulkTailESSResult:
    """Vehtari et al. (2021) rank-normalized split bulk-ESS and tail-ESS."""

    ess_bulk: np.ndarray
    ess_tail: np.ndarray
    min_ess_bulk: float
    min_ess_tail: float
    n_chains: int
    n_draws_per_chain: int


def _fft_autocorr_1d(x: np.ndarray) -> np.ndarray:
    """Unbiased-lag autocorrelation via zero-padded FFT for a single 1D chain."""
    n = x.size
    if n < 2:
        return np.ones(1, dtype=np.float64)
    xc = x - float(np.mean(x))
    var = float(np.dot(xc, xc) / n)
    if var <= 0.0 or not math.isfinite(var):
        return np.zeros(n, dtype=np.float64)
    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=n_fft)
    acov = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n] / n
    return acov / var


def _split_chains(chains_2d: np.ndarray) -> np.ndarray:
    """Halve every chain of a (C, N) array; an odd N drops the middle draw."""
    n = chains_2d.shape[1]
    half = n // 2
    return np.concatenate([chains_2d[:, :half], chains_2d[:, n - half :]], axis=0)


def _ess(split: np.ndarray) -> float:
    """ESS of already split chains: the estimator of Stan's `posterior` R package.

    Like theirs, it can exceed the number of draws. Antithetic NUTS chains often do, and capping
    them at C*N would understate exactly the samplers that mix best.
    """
    m, k = split.shape
    if k < 3:
        return 0.0
    biased_vars = np.var(split, axis=1)
    acov = np.mean([_fft_autocorr_1d(x) * v for x, v in zip(split, biased_vars)], axis=0)
    w = float(acov[0]) * k / (k - 1.0)
    var_plus = float(acov[0]) + float(np.var(np.mean(split, axis=1), ddof=1))
    if var_plus <= 1e-30 or not math.isfinite(var_plus) or w <= 1e-30:
        return 0.0
    rho = 1.0 - (w - acov) / var_plus
    rho[0] = 1.0

    # Geyer: keep lag pairs while their sum is positive, then make the sums non-increasing.
    pairs = rho[: 2 * (k // 2)].reshape(-1, 2).sum(axis=1)
    usable = max(1, (k - 3) // 2)  # the noisiest last lags are never used
    ends = np.flatnonzero(~(pairs[:usable] > 0.0))
    stop = int(ends[0]) if ends.size else usable
    kept = np.minimum.accumulate(pairs[:stop])
    # The even lag after the cut lowers the variance for antithetic chains.
    extra = max(0.0, float(rho[2 * stop])) if 2 * stop < k else 0.0
    n_total = m * k
    tau = max(-1.0 + 2.0 * float(np.sum(kept)) + extra, 1.0 / math.log10(n_total))
    return float(n_total / tau)


def compute_bulk_tail_ess(chains: np.ndarray) -> BulkTailESSResult:
    """Rank-normalized split bulk-ESS and tail-ESS (Vehtari et al. 2021), as in `posterior` 1.8.1.

    Accepts `(n_chains, n_draws, dim)` or `(n_draws, dim)` (treated as 1 chain).
    Constant/stuck chains cleanly return 0.0 ESS rather than NaN or inflated values.
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"expected 2D or 3D chain array, got shape {arr.shape}")
    c, n, d = arr.shape
    ess_bulk = np.zeros(d, dtype=np.float64)
    ess_tail = np.zeros(d, dtype=np.float64)
    for j in range(d):
        x = arr[:, :, j]
        if not np.all(np.isfinite(x)):
            ess_bulk[j] = 0.0
            ess_tail[j] = 0.0
            continue
        # Scale-invariant constant detection: never treat valid tiny-unit chains (e.g. 1e-16 scale) as stuck
        if bool(np.all(x == x.flat[0])):
            ess_bulk[j] = 0.0
            ess_tail[j] = 0.0
            continue
        # As in `posterior`: split, then rank-normalize with average ranks for ties.
        split = _split_chains(x)
        ranks = rankdata(split, method="average").reshape(split.shape)
        ess_bulk[j] = _ess(norm.ppf((ranks - 0.375) / (split.size + 0.25)))

        # The upper tail is `x >= q95`, not `x <= q95`, so that ties at a quantile count the same
        # way in both tails (posterior#471; ArviZ still uses `<=`).
        q05, q95 = np.quantile(x, [0.05, 0.95])
        ess_tail[j] = min(
            _ess(_split_chains((x <= q05).astype(np.float64))),
            _ess(_split_chains((x >= q95).astype(np.float64))),
        )

    return BulkTailESSResult(
        ess_bulk=ess_bulk,
        ess_tail=ess_tail,
        min_ess_bulk=float(np.min(ess_bulk)) if d > 0 else 0.0,
        min_ess_tail=float(np.min(ess_tail)) if d > 0 else 0.0,
        n_chains=c,
        n_draws_per_chain=n,
    )


def hurwitz_k_star_threshold(n_weights: int, *, target_rmse: float = 0.10) -> float:
    """Sample-size-dependent PSIS reliability frontier k*(S) from Paper 14 Theorem 3.

    Replaces the fixed 0.7 rule (which Paper 14 shows is too loose at S < 400 and
    overly conservative at S >= 10^4) using the asymptotic bias-concentration scaling
    `k*(S) = 1 - log(c / target_rmse) / log(S)` calibrated to Paper 14's exact frontier
    (`k*(108) ~ 0.61`, `k*(384) ~ 0.70`, `k*(2000) ~ 0.76`, `k*(10000) ~ 0.79`).
    """
    s = max(10, int(n_weights))
    if target_rmse <= 0.0 or not math.isfinite(target_rmse):
        raise ValueError(f"target_rmse must be positive finite, got {target_rmse}")
    # Calibrated closed-form envelope matching Paper 14 Theorem 3 within <= 0.015 across S in [50, 1e6]
    # Exact Hurwitz-zeta leading bias slope is (1 - k) * log(S) ~ log(0.62 / target_rmse)
    k_star = 1.0 - math.log(0.62 / target_rmse) / math.log(float(s))
    return float(min(0.85, max(0.35, k_star)))


# ---------------------------------------------------------------------------
# Paper 14: Side-by-Side Hurwitz-Zeta PSIS Diagnostics (Diagnostic Metadata ONLY)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HurwitzPSISDiagnostics:
    """Side-by-side PSIS tail diagnostics (Paper 14) — diagnostic metadata ONLY.

    Per Paper 14's ROC findings, prefer comparing `k_hat` against the sample-size-dependent
    frontier `k_star_threshold` (`exceeds_k_star`) rather than `k_hat_2nd` / `k_hat_safe`
    (retained for backward compatibility).
    Status tiers:
      - `< 0.5`: `"good"`
      - `0.5 <= k < min(0.7, k_star)`: `"warn_infinite_var"` (never `"ok"`)
      - `>= min(0.7, k_star)`: `"fail"`
    """

    k_hat: float
    k_hat_2nd: float
    k_hat_safe: float
    se_k: float
    tail_size: int
    n_weights: int
    reliability_tier: Literal["good", "warn_infinite_var", "fail"]
    diagnostic_only: bool = True
    k_hat_gmr: float = 0.0
    tail_drift: float = 0.0
    k_star_threshold: float = 0.7
    exceeds_k_star: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "k_hat": self.k_hat,
            "k_hat_2nd": self.k_hat_2nd,
            "k_hat_safe": self.k_hat_safe,
            "k_hat_gmr": self.k_hat_gmr,
            "tail_drift": self.tail_drift,
            "se_k": self.se_k,
            "tail_size": self.tail_size,
            "n_weights": self.n_weights,
            "k_star_threshold": self.k_star_threshold,
            "exceeds_k_star": self.exceeds_k_star,
            "reliability_tier": self.reliability_tier,
            "diagnostic_only": self.diagnostic_only,
        }


def _gpd_fit_zhang_stephens(
    excesses: np.ndarray,
    *,
    wip: bool = True,
    min_grid: int = 30,
) -> tuple[float, float]:
    """Scale-equivariant Zhang & Stephens (2009) empirical-Bayes GPD estimator (Paper 14)."""
    x = np.sort(np.asarray(excesses, dtype=np.float64))
    n = x.size
    if n < 5:
        return 0.0, 0.0
    x_max = float(x[-1])
    if x_max <= 0.0 or not math.isfinite(x_max):
        return 0.0, 0.0

    # Dimensionless normalization guarantees exact scale equivariance
    xn = x / x_max
    q25_idx = max(0, int(math.floor(n / 4.0 + 0.5)) - 1)
    x25 = float(xn[q25_idx])
    if x25 <= 0.0:
        pos = xn[xn > 0.0]
        if pos.size == 0:
            return 0.0, 0.0
        x25 = float(pos[0])
    # Guard against extreme single-weight collapse where x25 ~ 0 would overflow 1 / (3 * x25)
    if x25 <= 1e-15 or int(np.sum(xn > 1e-12)) < 3:
        return math.inf, 0.0

    m = int(min_grid + math.floor(math.sqrt(n)))
    jj = np.arange(1, m + 1, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        theta = 1.0 + (1.0 - np.sqrt(m / (jj - 0.5))) / (3.0 * x25)
        arg = -np.outer(theta, xn)
    valid_arg = np.isfinite(arg) & (arg > -1.0)
    safe_arg = np.where(valid_arg, arg, -1.0 + 1e-300)
    k_theta = np.mean(np.log1p(safe_arg), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_theta = np.where(np.abs(theta) > 1e-12, -k_theta / theta, float(np.mean(xn)))
    valid = (sigma_theta > 0.0) & np.isfinite(sigma_theta) & np.isfinite(k_theta)
    if not np.any(valid):
        return (0.5 if wip else 0.0), float(x25 * x_max)

    theta = theta[valid]
    k_theta = k_theta[valid]
    sigma_theta = sigma_theta[valid]

    l_theta = -n * (np.log(sigma_theta) + k_theta + 1.0)
    l_theta = l_theta - float(np.max(l_theta))
    w_theta = np.exp(l_theta)
    w_sum = float(np.sum(w_theta))
    if not (w_sum > 0.0 and math.isfinite(w_sum)):
        theta_hat = float(theta[int(np.argmax(l_theta))])
    else:
        theta_hat = float(np.dot(w_theta / w_sum, theta))

    prod_hat = np.maximum(-theta_hat * xn, -1.0 + 1e-300)
    k_hat = float(np.mean(np.log1p(prod_hat)))
    sigma_norm = -k_hat / theta_hat if abs(theta_hat) > 1e-12 else float(np.mean(xn))

    if wip:
        k_hat = (n * k_hat + 10.0 * 0.5) / (n + 10.0)

    return float(k_hat), float(max(sigma_norm * x_max, 0.0))


def compute_hurwitz_psis_diagnostics(
    log_weights: np.ndarray,
    *,
    alpha: float = 0.05,
) -> HurwitzPSISDiagnostics:
    """Compute Paper 14 Algorithm 2 side-by-side PSIS diagnostics strictly as metadata.

    Implements the shift-invariant GPD moment-ratio (`k_gmr`), nested inner-tail drift
    (`drift = k_inner - k_raw`), second-order drift-adjusted diagnostic
    (`k_hat_2nd = k_gmr + 0.5 * drift`), and safety-buffered diagnostic
    (`k_hat_safe = k_gmr + max(0, 0.5 * drift) + z_alpha * (1 + max(k_gmr, 0)) / sqrt(M)`).
    """
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    if lw.size < 10:
        raise ValueError(f"need at least 10 importance weights for PSIS diagnostics, got {lw.size}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        raise ValueError("log_weights contains NaN or +inf")

    finite_lw = lw[np.isfinite(lw)]
    s = finite_lw.size
    if s == 0:
        raise ValueError("need at least 1 finite log_weight for PSIS diagnostics, got 0")

    # Detect catastrophic weight collapse BEFORE requiring >= 10 finite tail samples
    # (e.g. 1 finite weight + 99 `-inf` weights has Kish ESS = 1.0 and must report fail!).
    lw_shifted = finite_lw - float(np.max(finite_lw))
    w_norm = np.exp(lw_shifted - float(np.log(np.sum(np.exp(lw_shifted)))))
    kish_ess = float(1.0 / max(float(np.sum(w_norm * w_norm)), 1e-300))
    max_w = float(np.max(w_norm))
    k_star_s = hurwitz_k_star_threshold(int(lw.size))
    if kish_ess <= 1.5 or max_w >= 0.95 or s < 10:
        return HurwitzPSISDiagnostics(
            k_hat=math.inf,
            k_hat_2nd=math.inf,
            k_hat_safe=math.inf,
            se_k=math.inf,
            tail_size=0,
            n_weights=int(lw.size),
            reliability_tier="fail",
            diagnostic_only=True,
            k_hat_gmr=math.inf,
            tail_drift=math.inf,
            k_star_threshold=k_star_s,
            exceeds_k_star=True,
        )

    m = max(5, min(int(math.floor(s / 5.0)), int(math.floor(3.0 * math.sqrt(s)))))
    m = min(m, s - 1)

    if float(np.ptp(lw_shifted)) <= 1e-14:
        return HurwitzPSISDiagnostics(
            k_hat=0.0,
            k_hat_2nd=0.0,
            k_hat_safe=0.0,
            se_k=0.0,
            tail_size=int(m),
            n_weights=int(s),
            reliability_tier="good",
            diagnostic_only=True,
            k_hat_gmr=0.0,
            tail_drift=0.0,
            k_star_threshold=hurwitz_k_star_threshold(int(s)),
            exceeds_k_star=False,
        )

    # Upper tail order statistics on exponentiated weights above cutoff u = w_(S - M).
    # Guard against float64 exp overflow from extreme tail spread.
    sorted_lw = np.sort(lw_shifted)
    cutoff_lw = float(sorted_lw[s - m - 1])
    tail_lw = sorted_lw[s - m :]
    tail_diffs = tail_lw - cutoff_lw
    max_diff = float(tail_diffs[-1])
    k_star_s = hurwitz_k_star_threshold(int(s))
    if not math.isfinite(max_diff) or max_diff > 700.0:
        return HurwitzPSISDiagnostics(
            k_hat=math.inf,
            k_hat_2nd=math.inf,
            k_hat_safe=math.inf,
            se_k=math.inf,
            tail_size=int(tail_diffs.size),
            n_weights=int(s),
            reliability_tier="fail",
            diagnostic_only=True,
            k_hat_gmr=math.inf,
            tail_drift=math.inf,
            k_star_threshold=k_star_s,
            exceeds_k_star=True,
        )
    # Shift by max_diff when large (> 50) to keep scaled excesses strictly finite in [0, 1]
    if max_diff > 50.0:
        excesses = np.exp(tail_diffs - max_diff) - math.exp(-max_diff)
    else:
        excesses = np.expm1(tail_diffs)
    if excesses.size < 5 or not np.all(np.isfinite(excesses)) or float(excesses[-1]) <= 0.0:
        return HurwitzPSISDiagnostics(
            k_hat=0.0 if (excesses.size >= 5 and np.all(np.isfinite(excesses))) else math.inf,
            k_hat_2nd=0.0 if (excesses.size >= 5 and np.all(np.isfinite(excesses))) else math.inf,
            k_hat_safe=0.0 if (excesses.size >= 5 and np.all(np.isfinite(excesses))) else math.inf,
            se_k=0.0 if (excesses.size >= 5 and np.all(np.isfinite(excesses))) else math.inf,
            tail_size=int(excesses.size),
            n_weights=int(s),
            reliability_tier="good" if (excesses.size >= 5 and np.all(np.isfinite(excesses))) else "fail",
            diagnostic_only=True,
            k_hat_gmr=0.0,
            tail_drift=0.0,
            k_star_threshold=k_star_s,
            exceeds_k_star=not (excesses.size >= 5 and np.all(np.isfinite(excesses))),
        )

    m_eff = int(excesses.size)
    k_std, _ = _gpd_fit_zhang_stephens(excesses, wip=True)
    k_raw, sig_raw = _gpd_fit_zhang_stephens(excesses, wip=False)

    # Paper 14 Algorithm 2: fitted log-spacing moment ratio M2 / (2 * M1)
    if k_raw > 1e-4 and sig_raw > 0.0:
        t_spacings = np.log1p(np.maximum((k_raw / sig_raw) * excesses, 0.0))
        m1 = float(np.mean(t_spacings))
        m2 = float(np.mean(t_spacings * t_spacings))
        k_gmr = float(m2 / (2.0 * m1)) if m1 > 1e-12 else float(k_raw)
    else:
        k_gmr = float(k_raw)

    # Nested inner tail M_in = max(20, M // 2) strictly inside the POT tail
    m_in = max(20, m_eff // 2)
    if m_in < m_eff - 2:
        u_in = float(excesses[m_eff - m_in - 1])
        k_in, _ = _gpd_fit_zhang_stephens(excesses[m_eff - m_in :] - u_in, wip=False)
    else:
        k_in = k_raw

    drift = float(k_in - k_raw)
    k_hat_2nd = float(k_gmr + 0.5 * drift)
    se_k = float((1.0 + max(k_gmr, 0.0)) / math.sqrt(float(m_eff)))
    z_alpha = float(norm.ppf(1.0 - alpha))
    k_hat_safe = float(k_gmr + max(0.0, 0.5 * drift) + z_alpha * se_k)

    k_star = hurwitz_k_star_threshold(int(s))
    # Thresholds: k >= 0.5 is NEVER labeled "ok"; small-S frontier tightens below 0.7
    fail_cut = min(0.7, k_star)
    k_tier = max(k_std, k_hat_safe)
    if k_tier < 0.5:
        tier: Literal["good", "warn_infinite_var", "fail"] = "good"
    elif k_tier < fail_cut:
        tier = "warn_infinite_var"
    else:
        tier = "fail"

    return HurwitzPSISDiagnostics(
        k_hat=float(k_std),
        k_hat_2nd=k_hat_2nd,
        k_hat_safe=k_hat_safe,
        se_k=se_k,
        tail_size=int(m_eff),
        n_weights=int(s),
        reliability_tier=tier,
        diagnostic_only=True,
        k_hat_gmr=k_gmr,
        tail_drift=drift,
        k_star_threshold=k_star,
        exceeds_k_star=bool(k_std >= k_star),
    )


# ---------------------------------------------------------------------------
# Informational HMC-Family E-BFMI Diagnostic (NEVER a hard gate)
# ---------------------------------------------------------------------------

EBFMI_WARNING_THRESHOLD: float = 0.3


def compute_ebfmi(energies: np.ndarray | Sequence[float] | None) -> float | None:
    """Compute Betancourt (2016) Energy-Bayesian Fraction of Missing Information (E-BFMI).

    Accepts 1D `(N,)` or 2D `(C, N)` Hamiltonian energy transition traces and returns the
    minimum across chains (worst-chain E-BFMI, matching Stan/ArviZ), or `None` for
    non-Hamiltonian samplers / missing / degenerate traces.

    Strictly informational (`< 0.3` warning badge) — NEVER a hard pass/fail gate.
    """
    if energies is None:
        return None
    arr = np.asarray(energies, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        return None
    vals: list[float] = []
    for row in arr:
        finite = row[np.isfinite(row)]
        if finite.size < 2:
            continue
        centered = finite - float(np.mean(finite))
        denom = float(np.dot(centered, centered))
        if denom <= 0.0 or not math.isfinite(denom):
            continue
        diffs = np.diff(finite)
        num = float(np.dot(diffs, diffs))
        if math.isfinite(num):
            vals.append(num / denom)
    return float(min(vals)) if vals else None


def ebfmi_warning(ebfmi: float | None) -> bool:
    """Return True if an informational E-BFMI reading is below the 0.3 warning threshold."""
    return ebfmi is not None and math.isfinite(float(ebfmi)) and float(ebfmi) < EBFMI_WARNING_THRESHOLD


# ---------------------------------------------------------------------------
# Wall-Time to 400 Min-ESS and 400 Bias-ESS Metrics
# ---------------------------------------------------------------------------

TARGET_ESS_400: float = 400.0
RHAT_CONVERGENCE_THRESHOLD: float = 1.05


def _pos_finite(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float, np.number)):
        return None
    val = float(value)
    return val if (math.isfinite(val) and val > 0.0) else None


def _nonneg_finite(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float, np.number)):
        return None
    val = float(value)
    return val if (math.isfinite(val) and val >= 0.0) else None


def _is_converged_for_ess(
    *,
    status: str = "ok",
    converged: bool | None = None,
    max_rhat: float | None = None,
    rhat_threshold: float = RHAT_CONVERGENCE_THRESHOLD,
) -> bool:
    if status != "ok":
        return False
    if converged is False:
        return False
    if max_rhat is not None:
        if isinstance(max_rhat, bool) or not isinstance(max_rhat, (int, float, np.number)):
            return False
        rh = float(max_rhat)
        if not math.isfinite(rh) or rh > float(rhat_threshold):
            return False
    return True


def compute_time_to_400_min_ess(
    *,
    min_ess_bulk: float | None,
    min_ess_tail: float | None = None,
    wall_seconds: float | None = None,
    sampling_seconds: float | None = None,
    warmup_seconds: float | None = None,
    compile_seconds: float | None = None,
    total_seconds: float | None = None,
    converged: bool | None = None,
    max_rhat: float | None = None,
    status: str = "ok",
    target_ess: float = TARGET_ESS_400,
) -> tuple[float | None, float | None]:
    """Estimate `(time_to_400_min_ess_warm_s, time_to_400_min_ess_cold_s)` for one run.

    - Uses `min_ess = min(min_ess_bulk, min_ess_tail)` when both bulk and tail ESS are present
      (Vehtari et al. 2021), falling back to `min_ess_bulk` when tail ESS is omitted.
    - Respects actual convergence: non-`"ok"` runs, `converged is False`, `max_rhat > 1.05`,
      zero/negative/non-finite ESS, or non-positive wall-time all return `(None, None)`
      (serialized as JSON `null`, never `0.0`).
    - When `sampling_seconds` is available (`0 < sampling_seconds <= wall_seconds`), fixed warm
      overhead `(wall_seconds - sampling_seconds)` (warmup + extraction) is preserved unscaled
      while post-warmup sampling scales linearly with `target_ess / min_ess`:
      `warm_s = (wall_s - sampling_s) + sampling_s * (target_ess / min_ess)`.
      At `min_ess == target_ess`, `warm_s == wall_s` exactly.
    - Cold wall-time adds one-time compile/JIT overhead:
      `cold_s = compile_s + warm_s`.
    """
    if not _is_converged_for_ess(status=status, converged=converged, max_rhat=max_rhat):
        return None, None
    t_ess = _pos_finite(target_ess)
    if t_ess is None:
        return None, None

    ess_b = _pos_finite(min_ess_bulk)
    if ess_b is None:
        return None, None
    if min_ess_tail is not None:
        ess_t = _pos_finite(min_ess_tail)
        if ess_t is None:
            return None, None
        eff_min_ess = min(ess_b, ess_t)
    else:
        eff_min_ess = ess_b

    samp_s = _pos_finite(sampling_seconds)
    warm_phase_s = _nonneg_finite(warmup_seconds)
    wall_s = _pos_finite(wall_seconds)
    if wall_s is None and samp_s is not None and warm_phase_s is not None:
        wall_s = warm_phase_s + samp_s
    if wall_s is None:
        return None, None

    scale = t_ess / eff_min_ess
    if samp_s is not None and samp_s <= wall_s + 1e-9:
        fixed_warm_s = max(0.0, wall_s - samp_s)
        warm_to_400 = fixed_warm_s + samp_s * scale
    else:
        warm_to_400 = wall_s * scale

    comp_s = _nonneg_finite(compile_seconds)
    if comp_s is None:
        tot_s = _pos_finite(total_seconds)
        comp_s = max(0.0, tot_s - wall_s) if (tot_s is not None and tot_s >= wall_s) else 0.0
    cold_to_400 = comp_s + warm_to_400

    if not (math.isfinite(warm_to_400) and warm_to_400 > 0.0 and math.isfinite(cold_to_400) and cold_to_400 > 0.0):
        return None, None
    return round(float(warm_to_400), 6), round(float(cold_to_400), 6)


def compute_time_to_400_bias_ess(
    *,
    bias_ess: float | None,
    wall_seconds: float | None,
    sampling_seconds: float | None = None,
    converged: bool | None = None,
    max_rhat: float | None = None,
    status: str = "ok",
    target_ess: float = TARGET_ESS_400,
) -> float | None:
    """Estimate `time_to_400_bias_ess_s` from `apin`'s Bias-ESS and wall-time.

    Returns `None` (JSON `null`) for non-converged, failed, zero/negative/non-finite Bias-ESS,
    or non-positive wall-time runs (never silent `0.0`).
    """
    if not _is_converged_for_ess(status=status, converged=converged, max_rhat=max_rhat):
        return None
    t_ess = _pos_finite(target_ess)
    bess = _pos_finite(bias_ess)
    wall_s = _pos_finite(wall_seconds)
    if t_ess is None or bess is None or wall_s is None:
        return None

    samp_s = _pos_finite(sampling_seconds)
    scale = t_ess / bess
    if samp_s is not None and samp_s <= wall_s + 1e-9:
        val = max(0.0, wall_s - samp_s) + samp_s * scale
    else:
        val = wall_s * scale
    return round(float(val), 6) if (math.isfinite(val) and val > 0.0) else None


__all__ = [
    "BulkTailESSResult",
    "EBFMI_WARNING_THRESHOLD",
    "HurwitzPSISDiagnostics",
    "RHAT_CONVERGENCE_THRESHOLD",
    "RhatStatus",
    "SplitRhatResult",
    "StragglerTelemetry",
    "TARGET_ESS_400",
    "compute_bulk_tail_ess",
    "compute_ebfmi",
    "compute_hurwitz_psis_diagnostics",
    "compute_straggler_telemetry",
    "compute_time_to_400_bias_ess",
    "compute_time_to_400_min_ess",
    "ebfmi_warning",
    "hurwitz_k_star_threshold",
    "preserve_chain_identity",
    "rank_normalized_split_rhat",
]
