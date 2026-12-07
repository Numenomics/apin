"""Cascade `audit` contender: studentized Stein / clustering / basin-mass probes with clean-null fusion.

`CascadeAuditor` subclasses `apin_eval.audit.BayesAFLAuditor`, so `evaluate_auditor` drives it
through the unchanged contract:

1. `compute_probes(candidate, oracle, rng)` on every clean calibration candidate,
2. `fit_calibration(clean_probe_matrix, target_fpr=...)` -> frozen threshold,
3. `score_candidate(candidate, oracle, rng) > threshold` on the evaluation split.

The auditor only sees unlabeled draws, optional log-weights, and the metered target score
oracle. Every probe is justified by an identity that holds for *any* valid sampler
output and is studentized so that its clean-null scale does not depend on the target's
dimension or units:

* **Importance-weight health.** Kish ESS/N and a generalized-Pareto tail index of the
  supplied log-weights. Unweighted output has perfect weight health by definition.
* **Distinct-state clustering.** A valid continuous transition kernel either repeats a
  state exactly (Metropolis rejection, resampling) or moves to a new state; distinct
  states closer than a tiny radius are a measure-zero event for independent draws.
  The probe counts distinct-but-epsilon-close pairs (exact duplicates excluded) against a
  Poisson null whose rate is extrapolated from the sample's own pair-distance law
  (`r^d` small-ball scaling), plus a capped multiplicity term for exact repeats.
* **Whitened multi-scale IMQ-KSD.** Draws are whitened by their own (weighted)
  covariance and the exact scores are transformed consistently, so the Stein kernel
  is affine-equivariant. The degenerate U-statistic over distinct states is studentized
  by a block wild bootstrap in draw order (block multipliers absorb chain
  autocorrelation and adjacent resampling duplicates). Maximum over three IMQ scales.
* **Stein moment identities.** In whitened coordinates `E[s] = 0` and `E[z s^T] = -I`
  (the trace is the energy-balance identity `E[z.s] = -d`). Each component is
  studentized with the larger of the i.i.d. and batch-means standard errors.
* **Basin census and mass balance.** Every draw (and multi-scale dispersed scouts) is
  pushed uphill; endpoints are merged when the straight path between them shows no
  density barrier. Each basin's probability mass is estimated by defensive Student-t
  importance sampling; observed occupancy is compared with expected mass by a binomial
  z-test, which also catches basins the draws never visit.

Fusion: each probe is standardized by its clean median and MAD (with a natural-unit
floor), the candidate score is the maximum standardized probe, and the threshold is
the conformal quantile of leave-one-out clean scores (inflated when the requested FPR
is below the conformal resolution `1 / (n_clean + 1)`).
"""

from __future__ import annotations

import ctypes
import json
import math
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.special import gammaln, logsumexp, ndtri
from scipy.stats import chi2

from apin_eval.audit import BayesAFLAuditor, MeteredAuditOracle, UnlabeledAuditInput
from apin_eval.contenders.bayessort import estimate_pareto_k
from contenders_cascade import _native

__all__ = ["PROBE_NAMES", "CascadeAuditor"]

PROBE_NAMES: tuple[str, ...] = ("weight_health", "near_duplicates", "ksd", "stein_moments", "basin_mass")
# Natural-unit floors for the clean-null spread of each probe (probes that are exactly
# zero on every valid sampler output still need a finite yardstick).
_PROBE_FLOORS = np.array([0.25, 1.0, 1.0, 1.0, 1.0])

# Feature vector for output that no valid sampler can produce (supplied log-weights with
# NaN / +inf entries or zero total mass): every probe saturates, so the fused score is
# far above any clean-calibrated threshold. Finite so calibration statistics stay finite.
_ANOMALY_PROBE_VALUE = 1.0e3
_ANOMALY_PROBES = np.full(len(_PROBE_FLOORS), _ANOMALY_PROBE_VALUE)


def _invalid_log_weights(n: int, log_weights: np.ndarray | None) -> str | None:
    """Reason the supplied log-weights are not a valid weighting of ``n`` draws, else None."""
    if log_weights is None:
        return None
    lw = np.asarray(log_weights, dtype=np.float64)
    if lw.shape != (n,):
        return f"log_weights shape {lw.shape} != ({n},)"
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        return "log_weights contain NaN or +inf"
    if not np.any(np.isfinite(lw)):
        return "log_weights have zero total mass (no finite entry)"
    return None


def _normalized_weights(n: int, log_weights: np.ndarray | None) -> np.ndarray:
    if log_weights is None:
        return np.full(n, 1.0 / n)
    lw = np.asarray(log_weights, dtype=np.float64)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    if not np.any(np.isfinite(lw)):
        return np.full(n, 1.0 / n)
    w = np.exp(lw - np.max(lw))
    return w / np.sum(w)


def _whiten(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (z, W) with z = (x - mean) W^T and Cov_w(z) = I (W lower-triangular inverse Cholesky)."""
    d = x.shape[1]
    mu = w @ x
    xc = x - mu
    cov = (xc * w[:, None]).T @ xc
    scale = float(np.trace(cov)) / d
    cov = cov + max(scale, 1e-300) * 1e-9 * np.eye(d)
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        ev, vec = np.linalg.eigh(cov)
        chol = vec * np.sqrt(np.maximum(ev, 1e-12 * max(ev.max(), 1e-300)))
    w_mat = np.linalg.inv(chol)
    return xc @ w_mat.T, w_mat


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _probe_weight_health(n: int, log_weights: np.ndarray | None, w: np.ndarray) -> float:
    if log_weights is None:
        return 0.0
    ess_frac = 1.0 / max(float(np.sum(w * w)), 1e-300) / n
    lw = np.asarray(log_weights, dtype=np.float64)
    fin = lw[np.isfinite(lw)]
    if fin.size == 0:
        return _ANOMALY_PROBE_VALUE  # zero total mass: maximal weight-health anomaly
    k_hat = 0.0
    if fin.size > 1 and np.ptp(fin) > 1e-12:
        k_hat = float(estimate_pareto_k(fin))
        if not math.isfinite(k_hat):
            k_hat = 1.0
    return float(math.log10(1.0 / max(ess_frac, 1e-300)) + 4.0 * max(0.0, k_hat - 0.5))


def _probe_near_duplicates(z: np.ndarray, dist: np.ndarray | None = None) -> float:
    """-log10 Poisson tail of distinct-but-close pairs, plus a capped exact-repeat term."""
    n, d = z.shape
    dist = pdist(z) if dist is None else dist
    distinct = dist[dist > 0.0]
    n_exact_pairs = dist.size - distinct.size
    evidence = 0.0
    if distinct.size >= 10:
        # Null rate from the bulk of the pair-distance law (the median is not moved by a
        # few percent of contaminating near-duplicates), extrapolated with r^d scaling.
        r0 = float(np.median(distinct))
        c0 = float(np.sum(distinct <= r0))
        eps = 0.01 * r0
        lam = max(c0 * (eps / r0) ** d, 1e-12)
        c_eps = int(np.sum(distinct <= eps))
        if c_eps > lam:
            # Poisson upper tail via Chernoff bound: P(N >= c) <= exp(-lam) (e lam / c)^c
            log_p = -lam + c_eps * (1.0 + math.log(lam) - math.log(c_eps))
            evidence = max(0.0, -log_p / math.log(10.0))
    # exact repeats: fraction of states that are copies (resampling/rejection make some)
    # no zero pair distance means no exact repeats: skip the row sort
    n_unique = n if n_exact_pairs == 0 else np.unique(z, axis=0).shape[0]
    repeat = math.log10(n / max(n_unique, 1))
    return float(min(evidence, 50.0) + 2.0 * repeat + 0.0 * n_exact_pairs)


def _stein_parts(z: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bandwidth-free pieces of the Langevin-Stein kernel: ``(r2, s.s', (s_i - s_j).(z_i - z_j))``.

    Computed once per candidate and shared by every IMQ bandwidth; the cross term uses
    BLAS products instead of an ``(n, n, d)`` difference tensor."""
    zz = np.sum(z * z, axis=1)
    zzt = z @ z.T
    r2 = np.maximum(zz[:, None] + zz[None, :] - 2.0 * zzt, 0.0)
    np.fill_diagonal(r2, 0.0)
    sz = np.sum(s * z, axis=1)
    sz_cross = s @ z.T  # [i, j] = s_i . z_j
    s_diff = sz[:, None] + sz[None, :] - sz_cross - sz_cross.T
    return r2, s @ s.T, s_diff


def _stein_kernel(parts: tuple[np.ndarray, np.ndarray, np.ndarray], d: int, c: float) -> np.ndarray:
    """IMQ (c^2 + r^2)^(-1/2) Langevin-Stein kernel matrix."""
    r2, s_dot, s_diff = parts
    ib = 1.0 / (c * c + r2)
    k = np.sqrt(ib)
    k3 = k * ib
    k5 = k3 * ib
    # grad_x k = -(x - y) k^3 ; grad_y k = (x - y) k^3
    # s(x).grad_y k + s(y).grad_x k = (s(x) - s(y)).(x - y) k^3
    trace = d * k3 - 3.0 * r2 * k5
    return s_dot * k + s_diff * k3 + trace


def _iat(f: np.ndarray) -> float:
    """Largest Geyer initial-positive-sequence autocorrelation time over columns."""
    n = f.shape[0]
    if n < 8:
        return 1.0
    g = f - f.mean(axis=0)
    var = np.sum(g * g, axis=0)
    ok = var > 0
    if not np.any(ok):
        return 1.0
    g = g[:, ok] / np.sqrt(var[ok])
    m = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(g, n=m, axis=0)
    rho = np.fft.irfft(spec * np.conj(spec), n=m, axis=0)[: n // 2]
    taus = []
    for j in range(rho.shape[1]):
        r = rho[:, j]
        pairs = r[0 : 2 * (len(r) // 2) : 2] + r[1 : 2 * (len(r) // 2) : 2]
        neg = np.flatnonzero(pairs <= 0.0)
        k = int(neg[0]) if neg.size else pairs.size
        taus.append(max(1.0, -1.0 + 2.0 * float(np.sum(pairs[:k]))))
    return float(max(taus))


def _pearson_z(stat: float, boot: np.ndarray) -> float:
    """Normal score of ``stat`` under a three-moment (Pearson) shifted chi-square
    fit to the bootstrap null; degenerate U-statistics are right-skewed, so the
    plain stat/sd ratio over-reacts on clean chains."""
    mu = float(np.mean(boot))
    sd = float(np.std(boot))
    if not sd > 0.0:
        return 0.0
    skew = float(np.mean(((boot - mu) / sd) ** 3))
    if skew <= 0.05:
        return (stat - mu) / sd
    nu = min(8.0 / (skew * skew), 1e6)
    q = nu + (stat - mu) / sd * math.sqrt(2.0 * nu)
    if q <= 0.0:
        return (stat - mu) / sd
    lsf = float(chi2.logsf(q, nu))
    return float(-ndtri(math.exp(lsf))) if lsf > -700 else float(math.sqrt(-2.0 * lsf))


def _probe_ksd(
    z: np.ndarray, s: np.ndarray, w: np.ndarray, rng: np.random.Generator, n_boot: int, dist: np.ndarray | None = None
) -> float:
    n, d = z.shape
    same = squareform(pdist(z) if dist is None else dist) == 0.0  # exact repeats are one state: drop their pairs
    mask = ~same
    best = -math.inf
    # block multipliers long enough to span the chain's autocorrelation
    tau = _iat(np.concatenate([z, s, np.sum(s * z, axis=1, keepdims=True)], axis=1))
    block = max(1, int(round(math.sqrt(n) / 2)), int(math.ceil(2.0 * tau)))
    block = min(block, max(1, n // 4))
    n_blocks = int(math.ceil(n / block))
    eps = rng.choice([-1.0, 1.0], size=(n_boot, n_blocks))
    # The multiplier is constant on each block, so eps' (block-summed W K W) eps equals the
    # row-wise quadratic form mult' (W K W) mult on an (n_blocks x n_blocks) matrix.
    starts = np.arange(0, n, block)
    parts = _stein_parts(z, s)
    for c in (0.5 * math.sqrt(d), math.sqrt(d), 2.0 * math.sqrt(d)):
        k = _stein_kernel(parts, d, c) * mask
        wk = w[:, None] * k * w[None, :]
        stat = float(np.sum(wk))
        b_mat = np.add.reduceat(np.add.reduceat(wk, starts, axis=0), starts, axis=1)
        boot = np.sum((eps @ b_mat) * eps, axis=1)
        best = max(best, _pearson_z(stat, boot))
    return float(best if math.isfinite(best) else 0.0)


def _probe_stein_moments(z: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    n, d = z.shape
    h = np.concatenate([s, (z[:, :, None] * s[:, None, :] + np.eye(d)[None]).reshape(n, d * d)], axis=1)
    mean = w @ h
    # i.i.d. standard error with weights
    var_iid = np.sum((w * w)[:, None] * (h - mean) ** 2, axis=0)
    # batch means in draw order (absorbs autocorrelation and adjacent duplicates)
    n_b = 10
    bs = n // n_b
    if bs >= 2:
        hb = np.stack([(w[i * bs : (i + 1) * bs] @ h[i * bs : (i + 1) * bs]) / max(float(np.sum(w[i * bs : (i + 1) * bs])), 1e-300) for i in range(n_b)])
        var_bm = np.var(hb, axis=0, ddof=1) / n_b
    else:
        var_bm = var_iid
    se = np.sqrt(np.maximum(np.maximum(var_iid, var_bm), 1e-300))
    t = np.abs(mean) / se
    return float(np.max(t))


def _ascend(oracle: MeteredAuditOracle, starts: np.ndarray, w_mat: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Batched Adam ascent in whitened coordinates (step 0.1 whitened units)."""
    x = starts.copy()
    w_inv_t = np.linalg.inv(w_mat).T  # dx = dz W^{-T}
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    lps = np.full(len(x), -np.inf)
    for t in range(1, steps + 1):
        lps, g = oracle.log_density_gradient_batch(x)
        g = np.where(np.isfinite(g), g, 0.0)
        gz = g @ w_inv_t.T  # score in z coordinates: W^{-T} grad_x
        m = 0.9 * m + 0.1 * gz
        v = 0.999 * v + 0.001 * gz * gz
        step = 0.1 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-12)
        x = x + step @ w_inv_t
    lps, _ = oracle.log_density_gradient_batch(x)
    return x, np.where(np.isfinite(lps), lps, -np.inf)


def _merge_basins(oracle: MeteredAuditOracle, ends: np.ndarray, lps: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
    """Label endpoints; two endpoints share a basin when no density barrier separates them."""
    n = len(ends)
    labels = -np.ones(n, dtype=int)
    reps: list[int] = []
    order = np.argsort(-lps)
    ts = np.linspace(0.0, 1.0, 9)[1:-1]
    for i in order:
        if not math.isfinite(lps[i]):
            continue
        assigned = False
        for k, r in enumerate(reps):
            dz = (ends[i] - ends[r]) @ w_mat.T
            if float(np.linalg.norm(dz)) < 0.25:
                labels[i] = k
                assigned = True
                break
            path = ends[r][None, :] + ts[:, None] * (ends[i] - ends[r])[None, :]
            lp_path, _ = oracle.log_density_gradient_batch(path)
            if float(np.min(lp_path)) >= min(lps[i], lps[r]) - 1.0:
                labels[i] = k
                assigned = True
                break
        if not assigned:
            reps.append(int(i))
            labels[i] = len(reps) - 1
    return labels


def _cell_masses(
    oracle: MeteredAuditOracle, centres: np.ndarray, covs: list[np.ndarray], w_mat: np.ndarray, rng: np.random.Generator, m_per: int = 192, df: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Log-mass of each basin's Voronoi cell (whitened metric) by mixture IS.

    One defensive Student-t mixture proposal over all basins; each sample is
    credited only to the cell of its nearest basin centre, so a heavy tail
    reaching a neighbouring mode cannot leak that mode's mass into this one.
    """
    k_all, d = centres.shape
    chols = [np.linalg.cholesky(c + 1e-9 * np.trace(c) / d * np.eye(d)) for c in covs]
    ys = []
    for k in range(k_all):
        zz = rng.standard_normal((m_per, d))
        g = rng.chisquare(df, size=m_per) / df
        ys.append(centres[k] + (zz / np.sqrt(g)[:, None]) @ chols[k].T)
    y = np.vstack(ys)
    log_qk = np.empty((k_all, y.shape[0]))
    for k in range(k_all):
        q = np.sum(np.linalg.solve(chols[k], (y - centres[k]).T) ** 2, axis=0)
        log_qk[k] = (
            float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df))
            - 0.5 * d * math.log(df * math.pi)
            - float(np.sum(np.log(np.diag(chols[k]))))
            - 0.5 * (df + d) * np.log1p(q / df)
        )
    log_q = logsumexp(log_qk, axis=0) - math.log(k_all)
    lp, _ = oracle.log_density_gradient_batch(y)
    lw = np.where(np.isfinite(lp), lp - log_q, -np.inf)
    zc = centres @ w_mat.T
    zy = y @ w_mat.T
    cell = np.argmin(((zy[:, None, :] - zc[None, :, :]) ** 2).sum(-1), axis=1)
    m = y.shape[0]
    onehot = cell[None, :] == np.arange(k_all)[:, None]
    lw_c = np.where(onehot, lw[None, :], -np.inf)
    out = logsumexp(lw_c, axis=1) - math.log(m)
    # bootstrap of the IS sample gives the spread of the normalized cell masses
    idx = rng.integers(0, m, size=(64, m))
    boot = logsumexp(lw_c[:, idx], axis=2)  # (k, B)
    boot = boot - logsumexp(boot, axis=0, keepdims=True)
    with np.errstate(invalid="ignore"):
        pi_sd = np.nan_to_num(np.std(np.exp(boot), axis=1), nan=0.0)
    return out, pi_sd


def _mass_subsample(w: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Mass-preserving subsample: (unique row indices, their normalized weights).

    All rows when ``n <= m``; otherwise a systematic (stratified) grid on the weight CDF,
    so every pick lands on a positive-weight row, rows holding >= 1/m of the mass are
    always kept, and the subsample weights (pick multiplicities / m) preserve the measure.
    For equal weights this reduces to an evenly spaced positional grid.
    """
    n = w.size
    if n <= m:
        return np.arange(n), w / np.sum(w)
    c = np.cumsum(w)
    c = c / c[-1]
    pick = np.minimum(np.searchsorted(c, (np.arange(m) + 0.5) / m), n - 1)
    idx, counts = np.unique(pick, return_counts=True)
    return idx, counts / float(m)


def _probe_basin_mass(
    x: np.ndarray, w: np.ndarray, oracle: MeteredAuditOracle, rng: np.random.Generator, w_mat: np.ndarray, *, steps: int, n_scouts: int
) -> float:
    n, d = x.shape
    mu = w @ x
    chol = np.linalg.inv(w_mat)  # x = mu + z chol^T
    # dispersed multi-scale scouts (whitened radii 1..16)
    radii = np.repeat(np.array([1.0, 2.0, 4.0, 8.0, 16.0]), max(1, n_scouts // 5))
    u = rng.standard_normal((radii.size, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    scouts = mu + (radii[:, None] * u) @ chol.T
    sub, w_sub = _mass_subsample(w, 120)
    n_sub = sub.size
    starts = np.vstack([x[sub], scouts])
    ends, lps = _ascend(oracle, starts, w_mat, steps)
    labels = _merge_basins(oracle, ends, lps, w_mat)
    k_all = int(labels.max()) + 1 if np.any(labels >= 0) else 0
    if k_all <= 1:
        return 0.0
    # basin masses by defensive Student-t mixture IS over Voronoi cells
    zcov = chol @ chol.T
    centres = np.empty((k_all, d))
    covs = []
    for k in range(k_all):
        members = np.flatnonzero(labels == k)
        centres[k] = ends[members[int(np.argmax(lps[members]))]]
        dm = members[members < n_sub]
        if dm.size >= d + 2:
            cov_k = np.atleast_2d(np.cov(x[sub][dm], rowvar=False, aweights=w_sub[dm] + 1e-300))
        else:
            cov_k = zcov / 4.0
        covs.append(cov_k * 1.5)
    log_z, pi_sd = _cell_masses(oracle, centres, covs, w_mat, rng)
    # occupancy of the FULL weighted draw set, measured with the same Voronoi cells as the
    # mass estimate (no oracle calls needed, so no draw's mass is ever dropped)
    zc = centres @ w_mat.T
    zx = x @ w_mat.T
    cell_x = np.argmin(((zx[:, None, :] - zc[None, :, :]) ** 2).sum(-1), axis=1)
    occ = np.bincount(cell_x, weights=w, minlength=k_all)[:k_all]
    pi = np.exp(log_z - logsumexp(log_z))
    # conservative effective size: never larger than the ascended subsample's
    n_eff = min(1.0 / float(np.sum(w * w)), 1.0 / float(np.sum(w_sub * w_sub)))
    se = np.sqrt(np.maximum(pi * (1.0 - pi), 1e-4) / n_eff + pi_sd * pi_sd)
    zstat = np.abs(occ - pi) / se
    # basins holding < 0.5% of the expected mass are not informative either way
    zstat = np.where(pi >= 0.005, zstat, 0.0)
    return float(np.max(zstat))


# ---------------------------------------------------------------------------
# Auditor
# ---------------------------------------------------------------------------


class CascadeAuditor(BayesAFLAuditor):
    """Studentized multi-probe auditor with leave-one-out clean-null fusion."""

    auditor_id = "cascade_auditor"

    def __init__(self, *, n_boot: int = 400, ascent_steps: int = 80, n_scouts: int = 20) -> None:
        super().__init__(n_scouts=n_scouts, scout_steps=ascent_steps)
        self.n_boot = n_boot
        self.ascent_steps = ascent_steps
        self.n_scouts_ms = n_scouts
        self._med: np.ndarray | None = None
        self._spread: np.ndarray | None = None
        self._calibration_json: bytes | None = None  # frozen Rust calibration (native path)
        self.threshold = 0.0

    # -- probes ------------------------------------------------------------
    def compute_probes(
        self,
        candidate: UnlabeledAuditInput,
        oracle: MeteredAuditOracle,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Raw 5-probe vector: Rust `numenomics_audit_probes[_batch]_json` when available, else NumPy."""
        x = np.asarray(candidate.draws, dtype=np.float64)
        n = x.shape[0]
        if n == 0 or _invalid_log_weights(n, candidate.log_weights) is not None or not np.all(np.isfinite(x)):
            # no valid sampler emits this: high-severity anomaly, without spending oracle calls
            return _ANOMALY_PROBES.copy()
        lib = _native.native_lib("audit")
        if lib is not None:
            return self._native_probes(lib, x, candidate.log_weights, oracle, rng)
        return self._python_probes(x, candidate.log_weights, oracle, rng)

    def _native_probes(
        self,
        lib: ctypes.CDLL,
        x: np.ndarray,
        log_weights: np.ndarray | None,
        oracle: MeteredAuditOracle,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n, d = x.shape
        x = np.ascontiguousarray(x)
        # exact scores in one metered batch call (as the NumPy path); the census uses the callback
        _, grads = oracle.log_density_gradient_batch(x)
        scores = np.ascontiguousarray(np.where(np.isfinite(grads), grads, 0.0), dtype=np.float64).reshape(n, d)
        lw = None if log_weights is None else np.ascontiguousarray(log_weights, dtype=np.float64).reshape(n)
        config = {
            "n_boot": int(self.n_boot),
            "ascent_steps": int(self.ascent_steps),
            "n_scouts": int(self.n_scouts_ms),
            "seed": int(rng.integers(0, 2**63 - 1)),
        }
        # batched census (one Python crossing per Rust batch) when the library exports it
        batched = _native.has_symbol(lib, "numenomics_audit_probes_batch_json")
        cb: _AuditOracleCallback | _AuditOracleBatchCallback = (
            _AuditOracleBatchCallback(oracle) if batched else _AuditOracleCallback(oracle)
        )
        out = ctypes.c_void_p()
        try:
            _native.call(
                lib,
                "numenomics_audit_probes_batch_json" if batched else "numenomics_audit_probes_json",
                _dptr(x),
                _dptr(scores),
                None if lw is None else _dptr(lw),
                n,
                d,
                cb.fn,
                None,
                json.dumps(config).encode(),
                ctypes.byref(out),
            )
            payload = json.loads(_native.take_string(lib, out))
        finally:
            cb.reraise()  # a budget / interrupt raised inside the callback wins over everything
        return np.array([float(payload[k]) for k in PROBE_NAMES], dtype=np.float64)

    def _python_probes(
        self,
        x: np.ndarray,
        log_weights: np.ndarray | None,
        oracle: MeteredAuditOracle,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n, d = x.shape
        w = _normalized_weights(n, log_weights)
        p_weight = _probe_weight_health(n, log_weights, w)
        z, w_mat = _whiten(x, w)
        dist = pdist(z)  # shared by the duplicate and KSD probes
        p_dup = _probe_near_duplicates(z, dist)
        lps, grads = oracle.log_density_gradient_batch(x)
        grads = np.where(np.isfinite(grads), grads, 0.0)
        s = grads @ np.linalg.inv(w_mat)  # score in z: W^{-T} grad_x  (row form: g W^{-1})
        p_ksd = _probe_ksd(z, s, w, rng, self.n_boot, dist)
        p_mom = _probe_stein_moments(z, s, w)
        # A weighting concentrated on fewer rows than a covariance needs collapses the
        # weighted whitening; the basin census then takes its scout/merge metric from the
        # unweighted draw geometry (occupancy and n_eff still use the weights).
        if 1.0 / float(np.sum(w * w)) < 2.0 * (d + 1):
            _, w_mat_mass = _whiten(x, np.full(n, 1.0 / n))
        else:
            w_mat_mass = w_mat
        p_mass = _probe_basin_mass(x, w, oracle, rng, w_mat_mass, steps=self.ascent_steps, n_scouts=self.n_scouts_ms)
        return np.array([p_weight, p_dup, p_ksd, p_mom, p_mass], dtype=np.float64)

    # -- fusion ------------------------------------------------------------
    @staticmethod
    def _standardizer(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        med = np.median(rows, axis=0)
        mad = 1.4826 * np.median(np.abs(rows - med), axis=0)
        return med, np.maximum(mad, _PROBE_FLOORS)

    def _combine(self, raw_probes: np.ndarray) -> float:
        if self._med is None or self._spread is None:
            return float(np.max(raw_probes))
        return float(np.max((np.asarray(raw_probes) - self._med) / self._spread))

    def fit_calibration(self, clean_probe_matrix: np.ndarray, *, target_fpr: float = 0.01) -> float:
        """Leave-one-out conformal threshold: Rust `numenomics_audit_calibrate_json` when available."""
        rows = np.atleast_2d(np.asarray(clean_probe_matrix, dtype=np.float64))
        self._calibration_json = None
        lib = _native.native_lib("audit")
        if lib is not None:
            out = ctypes.c_void_p()
            _native.call(lib, "numenomics_audit_calibrate_json", _probes_json(rows), float(target_fpr), ctypes.byref(out))
            text = _native.take_string(lib, out)
            cal = json.loads(text)
            self._calibration_json = text.encode()
            self._med = np.asarray(cal["median"], dtype=np.float64)
            self._spread = np.asarray(cal["spread"], dtype=np.float64)
            self.threshold = float(cal["threshold"])
            return self.threshold
        n = rows.shape[0]
        # leave-one-out clean scores: each clean row scored by a standardizer fitted without it
        loo = np.empty(n)
        for i in range(n):
            med, spread = self._standardizer(np.delete(rows, i, axis=0))
            loo[i] = float(np.max((rows[i] - med) / spread))
        self._med, self._spread = self._standardizer(rows)
        alpha = float(target_fpr)
        rank = int(math.ceil((n + 1) * (1.0 - alpha)))
        srt = np.sort(loo)
        # exponential fit to the top LOO scores extrapolates the clean tail; it
        # guards small calibration pools, where one conformal order statistic is noisy
        top = srt[-max(3, n // 5) :]
        beta = max(float(np.mean(top - top[0])), 0.5)
        p_top = top.size / (n + 1)
        thr = float(top[0] + beta * math.log(max(p_top / alpha, 1.0)))
        if rank <= n:
            thr = max(thr, float(srt[rank - 1]))
        self.threshold = max(thr, 3.0)
        return self.threshold

    def score_candidate(
        self,
        candidate: UnlabeledAuditInput,
        oracle: MeteredAuditOracle,
        rng: np.random.Generator,
    ) -> float:
        probes = self.compute_probes(candidate, oracle, rng)
        lib = _native.native_lib("audit") if self._calibration_json is not None else None
        if lib is None:
            return self._combine(probes)
        score = ctypes.c_double()
        flagged = ctypes.c_int()
        _native.call(
            lib,
            "numenomics_audit_score_json",
            self._calibration_json,
            _probes_json(probes),
            ctypes.byref(score),
            ctypes.byref(flagged),
        )
        return float(score.value)


def _dptr(a: np.ndarray) -> Any:
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _probes_json(rows: np.ndarray) -> bytes:
    """Probe row(s) as JSON arrays (non-finite saturated: strict JSON has no NaN / inf)."""
    clean = np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=_ANOMALY_PROBE_VALUE, posinf=_ANOMALY_PROBE_VALUE, neginf=0.0)
    return json.dumps(clean.tolist()).encode()


# Exceptions a log-density raises outside its support / domain: the point is undefined (the
# census skips it), the run goes on.
_DOMAIN_ERRORS = (ValueError, ArithmeticError)
_BUDGET_WORDS = ("budget", "exhaust", "evaluation limit", "eval limit", "limit reached")


def _is_budget_error(exc: BaseException) -> bool:
    return any(w in f"{type(exc).__name__} {exc}".lower() for w in _BUDGET_WORDS)


class _AuditOracleCallback:
    """`NumenomicsAuditOracleFn` around `oracle.log_density_gradient`.

    Domain errors and non-finite output return 1 (undefined point). Any other exception,
    budget exhaustion and `BaseException` (KeyboardInterrupt, SystemExit) is stored, every
    later call returns 2 at once (Rust cannot be interrupted mid-census), and `reraise`
    raises it after the native call returns."""

    def __init__(self, oracle: MeteredAuditOracle) -> None:
        self.oracle = oracle
        self.error: BaseException | None = None
        self.fn = _native.AUDIT_ORACLE_FN(self._call)

    def _call(self, theta: Any, dim: int, out_lp: Any, out_grad: Any, _ctx: Any) -> int:
        if self.error is not None:
            return 2
        try:
            x = np.ctypeslib.as_array(theta, shape=(dim,)).copy()
            lp, g = self.oracle.log_density_gradient(x)
            lp = float(lp)
            g = np.asarray(g, dtype=np.float64).reshape(-1)
            if g.size != dim or not math.isfinite(lp) or not np.isfinite(g).all():
                return 1
            out_lp[0] = lp
            ctypes.memmove(out_grad, np.ascontiguousarray(g).ctypes.data, dim * 8)
            return 0
        except _DOMAIN_ERRORS as exc:
            if _is_budget_error(exc):
                self.error = exc
                return 2
            return 1
        except BaseException as exc:  # noqa: BLE001 - re-raised by `reraise` after the native call
            self.error = exc
            return 2

    def reraise(self) -> None:
        if self.error is not None:
            err, self.error = self.error, None
            raise err


class _AuditOracleBatchCallback(_AuditOracleCallback):
    """`NumenomicsAuditOracleBatchFn` around `oracle.log_density_gradient_batch`.

    Rows outside the support (non-finite value or gradient) get ``-inf`` / zero gradient and
    the batch still returns 0. A domain error on the whole batch falls back to one batch call
    per row, so only the offending rows become ``-inf``. Budget, other exceptions and
    `BaseException` are stored and return 2, as in the scalar callback."""

    def __init__(self, oracle: MeteredAuditOracle) -> None:
        self.oracle = oracle
        self.error = None
        self.fn = _native.AUDIT_ORACLE_BATCH_FN(self._call_batch)

    def _call_batch(self, thetas: Any, n: int, dim: int, out_lps: Any, out_grads: Any, _ctx: Any) -> int:
        if self.error is not None:
            return 2
        if n == 0:
            return 0
        try:
            x = np.ctypeslib.as_array(thetas, shape=(n, dim)).copy()
            lps_out = np.ctypeslib.as_array(out_lps, shape=(n,))
            grads_out = np.ctypeslib.as_array(out_grads, shape=(n, dim))
            try:
                lps, gs = self._eval(x)
            except _DOMAIN_ERRORS as exc:
                if _is_budget_error(exc):
                    raise
                lps, gs = self._eval_rows(x)
            ok = np.isfinite(lps) & np.isfinite(gs).all(axis=1)
            lps_out[:] = np.where(ok, lps, -np.inf)
            grads_out[:] = np.where(ok[:, None], gs, 0.0)
            return 0
        except _DOMAIN_ERRORS as exc:
            # only a budget-worded domain error (or a malformed oracle output) reaches here
            self.error = exc
            return 2
        except BaseException as exc:  # noqa: BLE001 - re-raised by `reraise` after the native call
            self.error = exc
            return 2

    def _eval(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, dim = x.shape
        lps, gs = self.oracle.log_density_gradient_batch(x)
        return np.asarray(lps, dtype=np.float64).reshape(n), np.asarray(gs, dtype=np.float64).reshape(n, dim)

    def _eval_rows(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lps = np.full(x.shape[0], -np.inf)
        gs = np.zeros_like(x)
        for i in range(x.shape[0]):
            try:
                lp_i, g_i = self._eval(x[i : i + 1])
            except _DOMAIN_ERRORS as exc:
                if _is_budget_error(exc):
                    raise
                continue
            lps[i], gs[i] = lp_i[0], g_i[0]
        return lps, gs
