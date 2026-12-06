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
    # Trim trailing odd draw if n_draws is odd so both halves have equal length.
    trimmed = chains_2d[:, : 2 * n_half]
    sub = np.vstack([trimmed[:, :n_half], trimmed[:, n_half : 2 * n_half]])

    if not np.all(np.isfinite(sub)):
        return math.nan, "non_finite"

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

    med = float(np.median(sub))
    folded = np.abs(sub - med)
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


# ---------------------------------------------------------------------------
# Paper 14: Side-by-Side Hurwitz-Zeta PSIS Diagnostics (Diagnostic Metadata ONLY)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HurwitzPSISDiagnostics:
    """Side-by-side PSIS tail diagnostics (Paper 14) — diagnostic metadata ONLY.

    Never used for primary leaderboard ranking due to the finite-sample ROC tradeoff.
    Status tiers:
      - `< 0.5`: `"good"`
      - `0.5 <= k < 0.7`: `"warn_infinite_var"` (never `"ok"`)
      - `>= 0.7`: `"fail"`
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

    m = int(min_grid + math.floor(math.sqrt(n)))
    jj = np.arange(1, m + 1, dtype=np.float64)
    theta = 1.0 + (1.0 - np.sqrt(m / (jj - 0.5))) / (3.0 * x25)

    arg = -np.outer(theta, xn)
    valid_arg = arg > -1.0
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
    if s < 10:
        raise ValueError(f"need at least 10 finite log_weights, got {s}")

    lw_shifted = finite_lw - float(np.max(finite_lw))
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
        )

    # Upper tail order statistics on exponentiated weights above cutoff u = w_(S - M)
    sorted_lw = np.sort(lw_shifted)
    cutoff_lw = float(sorted_lw[s - m - 1])
    tail_lw = sorted_lw[s - m :]
    excesses = np.expm1(tail_lw - cutoff_lw)
    if excesses.size < 5 or float(excesses[-1]) <= 0.0:
        return HurwitzPSISDiagnostics(
            k_hat=0.0,
            k_hat_2nd=0.0,
            k_hat_safe=0.0,
            se_k=0.0,
            tail_size=int(excesses.size),
            n_weights=int(s),
            reliability_tier="good",
            diagnostic_only=True,
            k_hat_gmr=0.0,
            tail_drift=0.0,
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

    # Thresholds: k >= 0.5 is NEVER labeled "ok"
    k_tier = max(k_std, k_hat_safe)
    if k_tier < 0.5:
        tier: Literal["good", "warn_infinite_var", "fail"] = "good"
    elif k_tier < 0.7:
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
    )


__all__ = [
    "HurwitzPSISDiagnostics",
    "RhatStatus",
    "SplitRhatResult",
    "StragglerTelemetry",
    "compute_hurwitz_psis_diagnostics",
    "compute_straggler_telemetry",
    "preserve_chain_identity",
    "rank_normalized_split_rhat",
]
