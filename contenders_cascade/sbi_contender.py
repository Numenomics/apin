"""Cascade repeated-inference solver for the ``sbi`` and ``amortized`` arenas.

Zero CUDA, zero PyTorch: the neural posterior runs in Rust (`libnumenomics_ffi.so`, CPU/Rayon)
through ctypes; everything else is NumPy/SciPy.

Training (metered, simulator only; ``train()`` is the only place anything is fitted)
    1. Draw ``N = train_budget`` prior-predictive pairs ``(theta_s, y_s)``.
    2. When the native Rust ``CascadeSbiAuto`` handle API is available and ``N >= 32``:
       * If ``d_y <= 32``: fit ``CascadeSbiAuto`` (parallel 6-candidate Haar/axis-aligned
         RQS flow + MDN pool combined by convex validation-NLL EM inside Rust, which
         already standardizes ``y`` with ``signed_log1p`` and holds out its own 10%
         validation split) directly on all finite raw ``(y_s, theta_s)`` pairs. Zero
         simulations are wasted on external CV splits, and no leaky in-sample ridge
         summaries or k-NN bank blending pollute the neural posterior.
       * If ``d_y > 32``: compress observations to ``2 * d_theta`` learned ridge summaries
         using leakage-free 5-fold out-of-fold predictions so every simulation trains
         ``CascadeSbiAuto`` without in-sample ridge optimism.
    3. Fallback (when native FFI is unavailable, ``NUMENOMICS_SBI_BACKEND=numpy``, or
       ``N < 32``): learn ridge summaries, index them in a k-d tree, fit a NumPy MDN
       (K = 8 vs K = 1 by held-out NLL), and select among bank, MDN, and blends on
       held-out energy score.

Inference per observation (frozen artifact; never fits or simulates)
    * ``sbi`` (no oracle): frozen neural posterior (``numenomics_sbi_model_sample`` on
      the frozen handle, with adaptive prior-support rejection sampling when
      ``family.prior_log_density`` is declared), or bank/MDN fallback.
    * ``amortized`` (oracle given): the posterior above seeds a full-support defensive
      Student-t mixture, one batch of ``log_joint`` evaluations, self-normalized IS; high
      Pareto k-hat triggers Newton/Laplace refinement and then tempered SMC (MH moves,
      systematic resampling).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import time
import weakref
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import gammaln, logsumexp

from apin_eval.contenders.bayessort import estimate_pareto_k
from apin_eval.sbi import (
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    RepeatedInferenceOutput,
)
from contenders_cascade import _native

_N_FEAT = 384
_K_GRID = (32, 64, 128, 256, 512, 1024, 2048)
_MAX_DRAWS = 256
_CV_DRAWS = 128  # draws per held-out row while grid-searching the bank (inference keeps _MAX_DRAWS)
_MIN_TRAIN = 12  # fewest finite simulations that support a ridge fit plus a held-out stage
_MIN_RUST_DIRECT = 32  # fewest finite simulations to fit Rust CascadeSbiAuto directly on all rows
_RAW_Y_MAX_DIM = 32  # fit Rust CascadeSbiAuto directly on raw y when d_y <= 32 (2*d_y <= 64 ctx)
_SUPPORT_REJ_ROUNDS = 4  # adaptive prior-support rejection sampling rounds per observation
_MIN_CV = 10  # fewest held-out rows per validation stage for model selection to be meaningful
_SMC_MAX_STEPS = 200


def _normalized_weights(lw: np.ndarray) -> np.ndarray | None:
    """Probability weights from log-weights, or ``None`` when the total mass is zero/non-finite."""
    lw = np.asarray(lw, dtype=np.float64)
    if lw.size == 0 or np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        return None
    m = float(np.max(lw))
    if not math.isfinite(m):
        return None
    w = np.exp(lw - m)
    tot = float(w.sum())
    if not (tot > 0.0 and math.isfinite(tot)):
        return None
    return w / tot


def _thin(adj: np.ndarray, raw: np.ndarray, w: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified thinning by weight (deterministic grid) to ``m`` equal-weight rows."""
    c = np.cumsum(w)
    c[-1] = 1.0
    pick = np.minimum(np.searchsorted(c, (np.arange(m) + 0.5) / m), len(w) - 1)
    return adj[pick], raw[pick], np.full(m, 1.0 / m)


def _systematic(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling indices (lower variance than multinomial ``rng.choice``)."""
    n = w.size
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.minimum(np.searchsorted(c, (rng.random() + np.arange(n)) / n), n - 1)


# ---------------------------------------------------------------------------
# Feature map and summary regression
# ---------------------------------------------------------------------------


class _FeatureMap:
    def __init__(self, y: np.ndarray, rng: np.random.Generator, n_feat: int) -> None:
        self.loc = np.median(y, axis=0)
        iqr = np.subtract(*np.percentile(y, [75, 25], axis=0)) / 1.349
        sd = np.std(y, axis=0)
        self.scale = np.where(iqr > 1e-8, iqr, np.where(sd > 1e-8, sd, 1.0))
        d = y.shape[1]
        self.w = rng.standard_normal((d, n_feat)) / math.sqrt(d)
        self.b = rng.uniform(-1.5, 1.5, size=n_feat)
        self.pairs = d <= 12
        self.iu = np.triu_indices(d, k=1)

    def standardize(self, y: np.ndarray) -> np.ndarray:
        return np.clip((np.atleast_2d(y) - self.loc) / self.scale, -50.0, 50.0)

    def __call__(self, y: np.ndarray) -> np.ndarray:
        u = self.standardize(y)
        # signed log1p compresses heavy right tails (counts, prevalences) without losing sign
        cols = [np.ones((u.shape[0], 1)), u, np.sign(u) * np.log1p(np.abs(u)), u * u]
        if self.pairs:
            cols.append(u[:, self.iu[0]] * u[:, self.iu[1]])
        cols.append(np.maximum(u @ self.w + self.b, 0.0))
        return np.hstack(cols)


def _ridge_fit_lam(phi: np.ndarray, t: np.ndarray, lam_per_100: float) -> np.ndarray:
    """Fit ridge regression coefficients at a fixed per-100-row regularization strength."""
    mu = phi.mean(axis=0)
    sd = phi.std(axis=0)
    sd[0] = 1.0
    mu[0] = 0.0
    sd = np.where(sd > 1e-10, sd, 1.0)
    a = (phi - mu) / sd
    lam = lam_per_100 * phi.shape[0] / 100.0
    g = a.T @ a
    g[np.diag_indices_from(g)] += lam
    coef = np.linalg.solve(g, a.T @ t) / sd[:, None]
    coef[0] -= mu @ coef
    return coef


def _ridge_path(phi: np.ndarray, t: np.ndarray, phi_v: np.ndarray, t_v: np.ndarray) -> np.ndarray:
    """Ridge coefficients with the strength chosen on a validation split."""
    coef, _ = _ridge_path_with_lam(phi, t, phi_v, t_v)
    return coef


def _ridge_path_with_lam(
    phi: np.ndarray, t: np.ndarray, phi_v: np.ndarray, t_v: np.ndarray
) -> tuple[np.ndarray, float]:
    """Ridge coefficients and selected per-100-row regularization strength."""
    mu = phi.mean(axis=0)
    sd = phi.std(axis=0)
    sd[0] = 1.0
    mu[0] = 0.0
    sd = np.where(sd > 1e-10, sd, 1.0)
    a = (phi - mu) / sd
    av = (phi_v - mu) / sd
    g = a.T @ a
    rhs = a.T @ t
    evals, evecs = np.linalg.eigh(g)
    proj = evecs.T @ rhs
    av_v = av @ evecs
    best: tuple[float, np.ndarray, float] | None = None
    for lam_base in np.geomspace(1e-3, 1e3, 13):
        lam = float(lam_base) * phi.shape[0] / 100.0
        pc = proj / (evals + lam)[:, None]
        err = float(np.mean((av_v @ pc - t_v) ** 2))
        if best is None or err < best[0]:
            best = (err, pc, float(lam_base))
    assert best is not None
    coef = (evecs @ best[1]) / sd[:, None]
    coef[0] -= mu @ coef
    return coef, best[2]


def _ridge_oof(
    phi: np.ndarray, targets: np.ndarray, rng: np.random.Generator, n_folds: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leakage-free K-fold out-of-fold ridge summaries, residual scales, and full-data weights."""
    n = phi.shape[0]
    perm = rng.permutation(n)
    k = min(n_folds, max(2, n // 4))
    folds = np.array_split(perm, k)
    va0 = folds[0]
    tr0 = np.concatenate(folds[1:])
    _, lam_base = _ridge_path_with_lam(phi[tr0], targets[tr0], phi[va0], targets[va0])
    oof = np.empty_like(targets)
    for f_idx in range(k):
        val_f = folds[f_idx]
        tr_f = np.concatenate([folds[j] for j in range(k) if j != f_idx])
        c_f = _ridge_fit_lam(phi[tr_f], targets[tr_f], lam_base)
        oof[val_f] = phi[val_f] @ c_f
    resid_sd = np.std(oof - targets, axis=0) + 1e-6
    coef_full = _ridge_fit_lam(phi, targets, lam_base)
    return oof / resid_sd, resid_sd, coef_full


# ---------------------------------------------------------------------------
# Local posterior from the simulation bank
# ---------------------------------------------------------------------------


def _energy_score(x: np.ndarray, w: np.ndarray, th: np.ndarray) -> float:
    d_true = np.linalg.norm(x - th, axis=1)
    return float(w @ d_true - 0.5 * w @ cdist(x, x) @ w)


def _bank_from_neighbours(
    p: dict[str, Any],
    s_obs: np.ndarray,
    dist: np.ndarray,
    idx: np.ndarray,
    adjust: str,
    cols: str,
    max_draws: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(adjusted draws, unadjusted draws, normalized weights) from given k nearest neighbours."""
    sel = p["trees"][cols][1]
    h = float(dist[-1]) * 1.0001 + 1e-12
    w = np.maximum(1.0 - (dist / h) ** 2, 1e-3)
    w /= w.sum()
    th = p["theta"][idx]
    if adjust == "resid":
        # posterior-mean shift: theta_i + m(y_obs) - m(y_i), m = learned E[theta | y]
        d_t = th.shape[1]
        adj = th + (s_obs[:d_t] - p["summ"][idx, :d_t]) * p["mean_unit"]
    elif adjust == "linear":
        # weighted local-linear regression; the intercept is profiled out by weighted centring
        ds = p["summ"][idx][:, sel] - s_obs[sel]
        dsc = ds - w @ ds
        thc = th - w @ th
        dw = dsc * w[:, None]
        beta = np.linalg.solve(dw.T @ dsc + 1e-3 * np.eye(ds.shape[1]), dw.T @ thc)
        adj = th - ds @ beta
    else:
        adj = th
    if len(idx) > max_draws:
        # stratified thinning by weight (deterministic grid): keeps the weighted measure
        return _thin(adj, th, w, max_draws)
    return adj, th, w


def _local_posterior(
    p: dict[str, Any], s_obs: np.ndarray, k: int, adjust: str, cols: str, max_draws: int = _MAX_DRAWS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tree, sel = p["trees"][cols]
    dist, idx = tree.query(s_obs[sel], k=k)
    return _bank_from_neighbours(p, s_obs, np.atleast_1d(dist), np.atleast_1d(idx), adjust, cols, max_draws)


def _loo_neighbours(tree: cKDTree, q: np.ndarray, rows: np.ndarray, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """One batched query for all held-out rows; drops each row's own index (leave-one-out)."""
    dist, idx = tree.query(q, k=k_max + 1)
    dist = dist.reshape(len(rows), -1)
    idx = idx.reshape(len(rows), -1)
    keep = idx != rows[:, None]
    # every row keeps exactly k_max entries: drop self if present, else the farthest neighbour
    keep[~np.any(~keep, axis=1), -1] = False
    return dist[keep].reshape(len(rows), k_max), idx[keep].reshape(len(rows), k_max)


def _support_guard(family: GenerativeFamily, adj: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Keep the unadjusted draw where the adjusted one leaves the declared prior support."""
    if family.prior_log_density is None:
        return adj
    pld = family.prior_log_density
    bad = np.fromiter((not (math.isfinite(v := pld(a)) and v > -1e8) for a in adj), dtype=bool, count=adj.shape[0])
    if not bad.any():
        return adj
    out = adj.copy()
    out[bad] = raw[bad]
    return out


def _inside_support(family: GenerativeFamily, th: np.ndarray) -> np.ndarray:
    pld = family.prior_log_density
    if pld is None:
        return np.ones(th.shape[0], dtype=bool)
    return np.fromiter((pld(t) > -1e8 for t in th), dtype=bool, count=th.shape[0])


# ---------------------------------------------------------------------------
# Defensive importance sampling (amortized arena)
# ---------------------------------------------------------------------------


def _t_mixture(
    centre: np.ndarray, ch: np.ndarray, scales: np.ndarray, mix: np.ndarray, n: int, rng: np.random.Generator, df: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Draws and log-density of ``sum_c mix_c t_df(centre, (scales_c ch)(scales_c ch)^T)``.

    The components share one Cholesky factor up to a scalar, so a single triangular solve
    gives every component's Mahalanobis distance."""
    d = centre.size
    comp = rng.choice(len(scales), size=n, p=mix)
    z = rng.standard_normal((n, d))
    g = rng.chisquare(df, size=n) / df
    z = z * (scales[comp] / np.sqrt(g))[:, None]
    x = centre + z @ ch.T
    sol = solve_triangular(ch, (x - centre).T, lower=True, check_finite=False)
    q0 = np.sum(sol * sol, axis=0)
    c0 = float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df)) - 0.5 * d * math.log(df * math.pi)
    logdet = float(np.sum(np.log(np.diag(ch))))
    log_q = np.log(mix)[:, None] + c0 - logdet - d * np.log(scales)[:, None] - 0.5 * (df + d) * np.log1p(q0[None, :] / (df * scales[:, None] ** 2))
    return x, logsumexp(log_q, axis=0)


def _safe_chol(cov: np.ndarray) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    floor = max(float(evals.max()), 1e-12) * 1e-6
    evals = np.maximum(evals, floor)
    return np.linalg.cholesky((evecs * evals) @ evecs.T)


def _is_round(
    oracle: ObservationOracle, mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float]:
    ch = _safe_chol(cov)
    x, log_q = _t_mixture(mean, ch, np.array([1.2, 3.0]), np.array([0.85, 0.15]), n, rng)
    lp = np.asarray(oracle.log_joint(x), dtype=np.float64)
    lw = np.where(np.isfinite(lp), lp - log_q, -np.inf)
    return x, lw, _pareto_k(lw)


def _pareto_k(lw: np.ndarray) -> float:
    fin = lw[np.isfinite(lw)]
    if fin.size < 16:
        return math.inf
    try:
        return float(estimate_pareto_k(fin))
    except Exception:  # noqa: BLE001 - diagnostic only
        return math.inf


def _laplace(oracle: ObservationOracle, x0: np.ndarray, cov0: np.ndarray, iters: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Damped Newton on log density with finite-difference Hessians of the gradient."""
    d = x0.size
    x = x0.copy()
    lp, g = oracle.log_density_gradient(x)
    cov = cov0
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        return x0, cov0  # outside the support: no local curvature to use
    for _ in range(iters):
        eps = 1e-4 * np.sqrt(np.maximum(np.diag(cov), 1e-12))
        h = np.empty((d, d))
        for j in range(d):
            e = np.zeros(d)
            e[j] = eps[j]
            gp = oracle.log_density_gradient(x + e)[1]
            gm = oracle.log_density_gradient(x - e)[1]
            h[:, j] = (gp - gm) / (2.0 * eps[j])
        if not np.all(np.isfinite(h)):
            break
        neg_h = -0.5 * (h + h.T)
        evals, evecs = np.linalg.eigh(neg_h)
        evals = np.maximum(evals, 1e-6 * max(float(evals.max()), 1e-6))
        cov = (evecs / evals) @ evecs.T
        step = cov @ g
        t = 1.0
        for _ in range(20):
            lp_n, g_n = oracle.log_density_gradient(x + t * step)
            if math.isfinite(lp_n) and lp_n >= lp - 1e-10:
                break
            t *= 0.5
        else:
            break
        x, lp, g = x + t * step, lp_n, g_n
        if float(np.max(np.abs(t * step) / np.sqrt(np.maximum(np.diag(cov), 1e-300)))) < 1e-6:
            break
    return x, cov


def _smc(
    oracle: ObservationOracle, mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray] | None:
    """Tempered SMC from a broad Gaussian reference with random-walk rejuvenation.

    Returns ``None`` (caller falls back) when the reference population has zero target
    mass, i.e. no particle lands inside the oracle's support. The tempering schedule is
    clamped to ``beta <= 1`` and capped at ``_SMC_MAX_STEPS`` temperatures; a step whose
    reweighting would leave zero mass keeps the previous valid population. Resampling is
    systematic.
    """
    if n < 2:
        return None
    d = mean.size
    ch = _safe_chol(cov * 4.0)

    def log_ref(z: np.ndarray) -> np.ndarray:
        sol = solve_triangular(ch, (z - mean).T, lower=True, check_finite=False)
        return -0.5 * np.sum(sol * sol, axis=0)

    x = mean + rng.standard_normal((n, d)) @ ch.T
    lr = log_ref(x)
    lp = np.asarray(oracle.log_joint(x), dtype=np.float64)
    lp = np.where(np.isfinite(lp), lp, -np.inf)
    if not np.any(np.isfinite(lp)):
        return None
    beta = 0.0
    lw = np.zeros(n)

    def reweighted(b: float) -> np.ndarray:
        # (b - beta) * inc with 0 * -inf := 0 and out-of-support rows at -inf for b > beta
        step = b - beta
        inc = np.where(np.isfinite(lp), step * (lp - lr), -np.inf if step > 0.0 else 0.0)
        return lw + inc

    def ess(b: float) -> float:
        wn = _normalized_weights(reweighted(b))
        return 0.0 if wn is None else float(1.0 / np.sum(wn * wn))

    for n_step in range(_SMC_MAX_STEPS):
        if beta >= 1.0:
            break
        if n_step == _SMC_MAX_STEPS - 1 or ess(1.0) >= 0.5 * n:
            nb = 1.0
        else:
            lo, hi = beta, 1.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if ess(mid) >= 0.5 * n:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-6:
                    break
            nb = min(1.0, max(lo, beta + 1e-4))
        wn = _normalized_weights(reweighted(nb))
        if wn is None:
            break  # zero mass at the next temperature: keep the current valid population
        beta = nb
        idx = _systematic(wn, rng)
        x, lp, lr = x[idx], lp[idx], lr[idx]
        lw = np.zeros(n)
        cov_m = np.cov(x, rowvar=False).reshape(d, d) + 1e-9 * np.eye(d)
        chm = _safe_chol(cov_m) * (2.38 / math.sqrt(d))
        for _ in range(3):
            prop = x + rng.standard_normal((n, d)) @ chm.T
            lp_p = np.asarray(oracle.log_joint(prop), dtype=np.float64)
            lp_p = np.where(np.isfinite(lp_p), lp_p, -np.inf)
            lr_p = log_ref(prop)
            cur = beta * lp + (1 - beta) * lr
            new = np.where(np.isfinite(lp_p), beta * lp_p + (1 - beta) * lr_p, -np.inf)
            acc = np.log(rng.random(n)) < new - cur
            x[acc], lp[acc], lr[acc] = prop[acc], lp_p[acc], lr_p[acc]
    if beta < 1.0:
        # stopped early: importance-correct the remaining temperature gap
        lw = np.where(np.isfinite(lp), (1.0 - beta) * (lp - lr), -np.inf)
        if _normalized_weights(lw) is None:
            return None
    return x, lw


# ---------------------------------------------------------------------------
# Fallback neural posterior: NumPy mixture density network (used only when the Rust
# `CascadeSbiAuto` handle API is not exported by the loaded library)
# ---------------------------------------------------------------------------

_LOG_2PI = math.log(2.0 * math.pi)
_LOGIT_CAP = 8.0  # mixture logits pass through cap * tanh(raw / cap): bounded, smooth temperature
_NPE_TIME_CAP_S = 40.0  # wall cap per NumPy MDN fit (CPU)


class _MixtureNPE:
    """q(theta | x) = sum_k pi_k(x) N(mu_k(x), (L_k(x) L_k(x)^T)^-1) on standardized theta.

    Network: tanh input layer, ``n_res`` residual tanh blocks, linear head emitting per component
    a mean, log-diagonal and strictly-lower Cholesky entries of the precision, plus K mixture
    logits squashed by ``_LOGIT_CAP * tanh(. / _LOGIT_CAP)``. Inputs are z-scored with
    training-set statistics; ``K = 1`` is the full-covariance Gaussian NPE.
    """

    def __init__(self, d_in: int, d: int, rng: np.random.Generator, *, n_comp: int = 8, hidden: int = 128, n_res: int = 2) -> None:
        self.d = d
        self.k = int(n_comp)
        self.tril = np.tril_indices(d, k=-1)
        self.per = 2 * d + len(self.tril[0])
        d_out = self.k * self.per + self.k
        params = [rng.standard_normal((d_in, hidden)) / math.sqrt(d_in), np.zeros(hidden)]
        for _ in range(n_res):
            params += [rng.standard_normal((hidden, hidden)) * (0.5 / math.sqrt(hidden)), np.zeros(hidden)]
        w_out = rng.standard_normal((hidden, d_out)) * (0.01 / math.sqrt(hidden))
        b_out = np.zeros(d_out)
        if self.k > 1:
            # break the component symmetry: spread initial means over the standardized prior
            for c in range(self.k):
                b_out[c * self.per : c * self.per + d] = rng.standard_normal(d)
        params += [w_out, b_out]
        self.params = params
        self.n_res = n_res
        self.x_loc = np.zeros(d_in)
        self.x_sd = np.ones(d_in)
        self.backend = "numpy"

    # -- forward -----------------------------------------------------------------------
    def _forward(self, x: np.ndarray, params: list[np.ndarray] | None = None) -> tuple[list[np.ndarray], np.ndarray]:
        p = self.params if params is None else params
        xs = (x - self.x_loc) / self.x_sd
        h = np.tanh(xs @ p[0] + p[1])
        hs = [xs, h]
        for r in range(self.n_res):
            h = h + np.tanh(h @ p[2 + 2 * r] + p[3 + 2 * r])
            hs.append(h)
        return hs, h @ p[-2] + p[-1]

    def _unpack(self, o: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b, d, k = o.shape[0], self.d, self.k
        comp = o[:, : k * self.per].reshape(b, k, self.per)
        mu = comp[:, :, :d]
        a = 9.0 * np.tanh(comp[:, :, d : 2 * d] / 9.0)
        lmat = np.zeros((b, k, d, d))
        lmat[:, :, self.tril[0], self.tril[1]] = comp[:, :, 2 * d :]
        idx = np.arange(d)
        lmat[:, :, idx, idx] = np.exp(a)
        raw = o[:, k * self.per :]
        lg = _LOGIT_CAP * np.tanh(raw / _LOGIT_CAP)
        log_pi = lg - logsumexp(lg, axis=1, keepdims=True)
        return mu, a, lmat, log_pi, lg

    def _log_terms(self, x: np.ndarray, t: np.ndarray, params: list[np.ndarray] | None = None):
        hs, o = self._forward(x, params)
        mu, a, lmat, log_pi, lg = self._unpack(o)
        r = t[:, None, :] - mu
        z = np.einsum("bkij,bki->bkj", lmat, r)
        log_n = np.sum(a, axis=2) - 0.5 * np.sum(z * z, axis=2) - 0.5 * self.d * _LOG_2PI
        ll = log_pi + log_n
        return hs, o, mu, a, lmat, log_pi, lg, r, z, ll

    def nll(self, x: np.ndarray, t: np.ndarray, params: list[np.ndarray] | None = None, chunk: int = 4096) -> float:
        tot = 0.0
        for i in range(0, x.shape[0], chunk):
            ll = self._log_terms(x[i : i + chunk], t[i : i + chunk], params)[-1]
            tot += float(np.sum(logsumexp(ll, axis=1)))
        return -tot / max(1, x.shape[0])

    def _grads(self, x: np.ndarray, t: np.ndarray) -> tuple[float, list[np.ndarray]]:
        hs, _o, _mu, a, lmat, log_pi, lg, r, z, ll = self._log_terms(x, t)
        b, d, k = x.shape[0], self.d, self.k
        lse = logsumexp(ll, axis=1, keepdims=True)
        gam = np.exp(ll - lse)  # responsibilities
        pi = np.exp(log_pi)
        lz = np.einsum("bkij,bkj->bki", lmat, z)
        rz = r[:, :, :, None] * z[:, :, None, :]
        idx = np.arange(d)
        g_mu = -gam[:, :, None] * lz
        g_a = -gam[:, :, None] * (1.0 - rz[:, :, idx, idx] * np.exp(a)) * (1.0 - (a / 9.0) ** 2)
        g_off = gam[:, :, None] * rz[:, :, self.tril[0], self.tril[1]]
        g_lg = -(gam - pi) * (1.0 - (lg / _LOGIT_CAP) ** 2)
        g_o = np.concatenate([np.concatenate([g_mu, g_a, g_off], axis=2).reshape(b, k * self.per), g_lg], axis=1) / b
        p = self.params
        grads: list[np.ndarray] = [None] * len(p)  # type: ignore[list-item]
        h_last = hs[-1]
        grads[-2] = h_last.T @ g_o
        grads[-1] = g_o.sum(0)
        gh = g_o @ p[-2].T
        for rr in reversed(range(self.n_res)):
            h_in, h_out = hs[1 + rr], hs[2 + rr]
            tr = h_out - h_in
            g_pre = gh * (1.0 - tr * tr)
            grads[2 + 2 * rr] = h_in.T @ g_pre
            grads[3 + 2 * rr] = g_pre.sum(0)
            gh = gh + g_pre @ p[2 + 2 * rr].T
        h0 = hs[1]
        g_pre0 = gh * (1.0 - h0 * h0)
        grads[0] = hs[0].T @ g_pre0
        grads[1] = g_pre0.sum(0)
        return -float(np.mean(lse)), grads

    # -- training ------------------------------------------------------------------------
    def fit(
        self,
        x: np.ndarray,
        t: np.ndarray,
        xv: np.ndarray,
        tv: np.ndarray,
        rng: np.random.Generator,
        *,
        epochs: int = 80,
        lr: float = 1e-3,
        batch: int = 256,
        patience: int = 40,
        time_cap: float = _NPE_TIME_CAP_S,
    ) -> float:
        if x.shape[0] == 0 or xv.shape[0] == 0:
            raise ValueError(f"NPE needs non-empty train and validation sets, got {x.shape[0]} / {xv.shape[0]}")
        self.x_loc = x.mean(axis=0)
        sd = x.std(axis=0)
        self.x_sd = np.where(sd > 1e-8, sd, 1.0)
        t_end = time.perf_counter() + time_cap
        m = [np.zeros_like(q) for q in self.params]
        v = [np.zeros_like(q) for q in self.params]
        step = 0
        best = (self.nll(xv, tv), [q.copy() for q in self.params])
        stale = 0
        n = x.shape[0]
        n_batches = max(1, -(-n // batch))
        total = epochs * n_batches
        warm = min(200, total // 20 + 1)
        for _ep in range(epochs):
            perm = rng.permutation(n)
            for i in range(0, n, batch):
                j = perm[i : i + batch]
                _, grads = self._grads(x[j], t[j])
                gn = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                scale = 1.0 if not math.isfinite(gn) or gn <= 5.0 else 5.0 / gn
                if not math.isfinite(gn):
                    continue
                step += 1
                frac = min(1.0, step / total)
                lr_t = lr * min(1.0, step / warm) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                b1c, b2c = 1 - 0.9**step, 1 - 0.999**step
                for q_i, (q, g) in enumerate(zip(self.params, grads)):
                    g = g * scale
                    m[q_i] = 0.9 * m[q_i] + 0.1 * g
                    v[q_i] = 0.999 * v[q_i] + 0.001 * g * g
                    q -= lr_t * (m[q_i] / b1c) / (np.sqrt(v[q_i] / b2c) + 1e-8)
            val = self.nll(xv, tv)
            if math.isfinite(val) and val < best[0] - 1e-4:
                best = (val, [q.copy() for q in self.params])
                stale = 0
            else:
                stale += 1
            if stale >= patience or time.perf_counter() > t_end:
                break
        self.params = best[1]
        return best[0]

    # -- sampling ------------------------------------------------------------------------
    def sample(self, x1: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        _, o = self._forward(x1)
        mu, _, lmat, log_pi, _ = self._unpack(o)
        pi = np.exp(log_pi[0] - logsumexp(log_pi[0]))
        comp = rng.choice(self.k, size=n, p=pi / pi.sum())
        out = np.empty((n, self.d))
        for c in np.unique(comp):
            sel = np.flatnonzero(comp == c)
            eps = rng.standard_normal((self.d, sel.size))
            out[sel] = mu[0, c] + solve_triangular(lmat[0, c].T, eps, lower=False).T
        return out

    def sample_batch(self, x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """``(m, n, d)`` standardized-theta draws, one conditioning row at a time."""
        x = np.atleast_2d(x)
        return np.stack([self.sample(x[r : r + 1], n, rng) for r in range(x.shape[0])])


class _NPEEnsemble:
    """Equal-weight mixture of independently trained ``_MixtureNPE`` members."""

    def __init__(self, members: list[_MixtureNPE]) -> None:
        self.members = members
        self.d = members[0].d
        self.k = members[0].k

    def nll(self, x: np.ndarray, t: np.ndarray) -> float:
        lls = []
        for mem in self.members:
            ll = mem._log_terms(x, t)[-1]
            lls.append(logsumexp(ll, axis=1))
        return -float(np.mean(logsumexp(np.stack(lls), axis=0) - math.log(len(self.members))))

    def sample(self, x1: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        which = rng.integers(0, len(self.members), size=n)
        out = np.empty((n, self.d))
        for i, mem in enumerate(self.members):
            sel = np.flatnonzero(which == i)
            if sel.size:
                out[sel] = mem.sample(x1, sel.size, rng)
        return out

    def sample_batch(self, x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """``(m, n, d)`` standardized-theta draws, one conditioning row at a time."""
        x = np.atleast_2d(x)
        return np.stack([self.sample(x[r : r + 1], n, rng) for r in range(x.shape[0])])


# ---------------------------------------------------------------------------
# Native Rust `CascadeSbiAuto` handle (stateful fit -> frozen model -> sample)
# ---------------------------------------------------------------------------

_SBI_FIT_SYMBOLS = ("numenomics_sbi_auto_fit", "numenomics_sbi_model_sample", "numenomics_sbi_model_free")
_RUST_COMPONENTS = 8
_RUST_FLOW_BLOCKS = 6  # Rust `CascadeSbiAutoConfig::default`
_RUST_HIDDEN = 128  # same width as the NumPy fallback
_RUST_MAX_EPOCHS = 200
SBI_BACKEND_ENV = "NUMENOMICS_SBI_BACKEND"  # auto | rust | numpy


class _SbiFFI:
    """ctypes bindings for the stateful SBI handle API of `libnumenomics_ffi.so`."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        vp, sz, dp = ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double)
        self.lib = lib  # from `_native.load_cdll`: error / string-free signatures already bound
        lib.numenomics_sbi_auto_fit.argtypes = [
            dp, sz, sz, dp, sz,  # train_y, n_train, d_y, train_theta, d_theta
            sz, sz, sz, sz, ctypes.c_uint64,  # n_components, n_flow_blocks, hidden_dim, max_epochs, seed
            ctypes.POINTER(vp), ctypes.POINTER(vp), ctypes.POINTER(vp),  # out_model, out_summary_json, out_err
        ]
        lib.numenomics_sbi_auto_fit.restype = ctypes.c_int
        lib.numenomics_sbi_model_sample.argtypes = [vp, dp, sz, sz, ctypes.c_uint64, dp, dp, ctypes.POINTER(vp)]
        lib.numenomics_sbi_model_sample.restype = ctypes.c_int
        lib.numenomics_sbi_model_free.argtypes = [vp]
        lib.numenomics_sbi_model_free.restype = None

    def error(self, err: ctypes.c_void_p, fn: str, rc: int) -> RuntimeError:
        return RuntimeError(f"{fn} failed (rc={rc}): {_native.consume_error(self.lib, err)}")

    def take_string(self, ptr: ctypes.c_void_p) -> str:
        return _native.take_string(self.lib, ptr)


_SBI_FFI_CACHE: list[_SbiFFI | None] = []


def _sbi_ffi() -> _SbiFFI | None:
    """Bindings when the loaded `libnumenomics_ffi.so` exports the handle API, else ``None``."""
    if not _SBI_FFI_CACHE:
        ffi = None
        try:
            path = _native.resolve_default_lib_path()
            if path.is_file():
                lib = _native.load_cdll(path)
                if all(hasattr(lib, s) for s in _SBI_FIT_SYMBOLS):
                    ffi = _SbiFFI(lib)
        except Exception:  # noqa: BLE001 - missing / older library -> NumPy fallback
            ffi = None
        _SBI_FFI_CACHE.append(ffi)
    return _SBI_FFI_CACHE[0]


def _c_doubles(a: np.ndarray) -> Any:
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class _RustSbiModel:
    """Frozen opaque `NumenomicsSbiModel` handle; freed exactly once when collected."""

    backend = "rust:CascadeSbiAuto"

    def __init__(self, ffi: _SbiFFI, x: np.ndarray, t: np.ndarray, seed: int) -> None:
        x = np.ascontiguousarray(x, dtype=np.float64)
        t = np.ascontiguousarray(t, dtype=np.float64)
        self._ffi = ffi
        self.d_in, self.d = x.shape[1], t.shape[1]
        model, summ, err = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        rc = ffi.lib.numenomics_sbi_auto_fit(
            _c_doubles(x), x.shape[0], self.d_in, _c_doubles(t), self.d,
            _RUST_COMPONENTS, _RUST_FLOW_BLOCKS, _RUST_HIDDEN, _RUST_MAX_EPOCHS, ctypes.c_uint64(seed),
            ctypes.byref(model), ctypes.byref(summ), ctypes.byref(err),
        )
        if rc != 0 or not model.value:
            raise ffi.error(err, "numenomics_sbi_auto_fit", rc)
        self._ptr = model
        self._finalizer = weakref.finalize(self, ffi.lib.numenomics_sbi_model_free, ctypes.c_void_p(model.value))
        text = ffi.take_string(summ)
        try:
            self.summary: dict[str, Any] = json.loads(text) if text else {}
        except json.JSONDecodeError:
            self.summary = {"raw": text}

    def free(self) -> None:
        self._finalizer()

    def sample_batch(self, x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """``(m, n, d)`` standardized-theta draws for ``m`` conditioning rows (one native call)."""
        if not self._finalizer.alive:
            raise RuntimeError("SBI model handle already freed")
        x = np.ascontiguousarray(np.atleast_2d(x), dtype=np.float64)
        m = x.shape[0]
        out = np.empty((m, n, self.d), dtype=np.float64)
        err = ctypes.c_void_p()
        rc = self._ffi.lib.numenomics_sbi_model_sample(
            self._ptr, _c_doubles(x), m, n, ctypes.c_uint64(int(rng.integers(0, 2**63 - 1))),
            _c_doubles(out), None, ctypes.byref(err),  # NULL out_log_q: densities unused
        )
        if rc != 0:
            raise self._ffi.error(err, "numenomics_sbi_model_sample", rc)
        return out


def _sbi_backend_choice() -> str:
    c = os.environ.get(SBI_BACKEND_ENV, "auto").strip().lower()
    return c if c in ("auto", "rust", "numpy") else "auto"


def _neural_draws(
    p: dict[str, Any], family: GenerativeFamily, x: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """``(m, n, d_theta)`` neural-posterior draws in theta units, in-support draws first.

    Uses adaptive prior-support rejection sampling when ``family.prior_log_density`` is
    provided: draws an initial oversampled batch and only draws extra batches for rows
    that still have fewer than ``n`` in-support samples (capped at ``_SUPPORT_REJ_ROUNDS``).
    Out-of-support draws only pad when all rounds still yield fewer than ``n`` inside."""
    net = p["npe"]
    x = np.atleast_2d(x)
    if family.prior_log_density is None:
        z = net.sample_batch(x, n, rng)
        return p["t_loc"] + z * p["t_sd"]
    m = x.shape[0]
    over = 2 if isinstance(net, _RustSbiModel) else 4
    th = p["t_loc"] + net.sample_batch(x, over * n, rng) * p["t_sd"]
    d = th.shape[2]
    out = np.empty((m, n, d), dtype=np.float64)
    for r in range(m):
        inside = _inside_support(family, th[r])
        kept = [th[r, inside]] if inside.any() else []
        n_kept = int(inside.sum())
        fallback = th[r, ~inside] if (~inside).any() else np.empty((0, d), dtype=np.float64)
        for _rd in range(1, _SUPPORT_REJ_ROUNDS):
            if n_kept >= n:
                break
            extra = p["t_loc"] + net.sample_batch(x[r : r + 1], 4 * n, rng)[0] * p["t_sd"]
            ins_e = _inside_support(family, extra)
            if ins_e.any():
                kept.append(extra[ins_e])
                n_kept += int(ins_e.sum())
            if fallback.shape[0] < n and (~ins_e).any():
                fallback = np.vstack([fallback, extra[~ins_e]])
        if n_kept >= n:
            out[r] = np.vstack(kept)[:n]
        elif kept:
            out[r] = np.vstack([*kept, fallback])[:n]
        else:
            out[r] = fallback[:n]
    return out


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


_NPE_COMPONENTS = (8, 1)
_BLEND_GRID = (0.25, 0.5, 0.75)  # neural share of a bank/neural blend, chosen on held-out energy score
_NPE_ENSEMBLE_MIN_TRAIN = 2000  # train a second NumPy member only with enough simulations to vary


def _select_numpy_npe(
    xin: np.ndarray, tz: np.ndarray, tr: np.ndarray, es_rows: np.ndarray, cv: np.ndarray, d_t: int, rng: np.random.Generator
) -> tuple[Any, dict[str, Any]]:
    """NumPy fallback: fit K-component MDNs, pick by held-out NLL on ``cv``; optionally add a 2nd member."""
    info: dict[str, Any] = {"backend": "numpy:mdn", "cv_nll": {}, "fit_s": {}}
    best: tuple[float, int, Any] | None = None
    for k in _NPE_COMPONENTS:
        t0 = time.perf_counter()
        net = _MixtureNPE(xin.shape[1], d_t, rng, n_comp=k)
        net.fit(xin[tr], tz[tr], xin[es_rows], tz[es_rows], rng)
        info["fit_s"][f"K{k}"] = round(time.perf_counter() - t0, 2)
        val = net.nll(xin[cv], tz[cv])
        info["cv_nll"][f"K{k}"] = val
        if math.isfinite(val) and (best is None or val < best[0]):
            best = (val, k, net)
    if best is None:
        raise RuntimeError("every NPE candidate produced a non-finite held-out NLL")
    chosen: Any = best[2]
    info["n_comp"] = best[1]
    info["members"] = 1
    if tr.size >= _NPE_ENSEMBLE_MIN_TRAIN:
        t0 = time.perf_counter()
        twin = _MixtureNPE(xin.shape[1], d_t, rng, n_comp=best[1])
        twin.fit(xin[tr], tz[tr], xin[es_rows], tz[es_rows], rng)
        info["fit_s"]["twin"] = round(time.perf_counter() - t0, 2)
        ens = _NPEEnsemble([best[2], twin])
        ens_val = ens.nll(xin[cv], tz[cv])
        info["cv_nll"]["ensemble"] = ens_val
        if math.isfinite(ens_val) and ens_val < best[0]:
            chosen = ens
            info["members"] = 2
    return chosen, info


def _fit_neural(
    xin: np.ndarray, tz: np.ndarray, tr: np.ndarray, es_rows: np.ndarray, cv: np.ndarray, d_t: int, rng: np.random.Generator
) -> tuple[Any, dict[str, Any]]:
    """Rust `CascadeSbiAuto` on ``tr + es_rows`` (Rust holds out its own validation split);
    NumPy MDN fallback when the handle API is missing or ``NUMENOMICS_SBI_BACKEND=numpy``.
    ``cv`` is never seen by either fit."""
    choice = _sbi_backend_choice()
    ffi = _sbi_ffi() if choice != "numpy" else None
    if ffi is not None:
        fit_rows = np.concatenate([tr, es_rows])
        t0 = time.perf_counter()
        model = _RustSbiModel(ffi, xin[fit_rows], tz[fit_rows], int(rng.integers(0, 2**63 - 1)))
        return model, {"backend": model.backend, "fit_s": round(time.perf_counter() - t0, 2), "rust_summary": model.summary}
    if choice == "rust":
        raise RuntimeError(f"{SBI_BACKEND_ENV}=rust but libnumenomics_ffi.so lacks {_SBI_FIT_SYMBOLS}")
    return _select_numpy_npe(xin, tz, tr, es_rows, cv, d_t, rng)


class CascadeRepeatedSolver:
    """Learned-summary local-regression posterior + frozen neural posterior; defensive IS when
    log p is available."""

    method_id = "cascade_repeated"

    def train(self, family: GenerativeFamily, train_budget: int, rng: np.random.Generator) -> tuple[dict[str, Any], int]:
        """Simulate exactly ``train_budget`` pairs (never more) and freeze the artifact.

        When the native Rust ``CascadeSbiAuto`` handle API is available and ``n_ok >= 32``,
        100% of finite simulations go directly into Rust ``CascadeSbiAuto`` (which runs its
        own 90/10 validation split and convex EM ensemble across 6 diverse flow/MDN models):
        raw ``y`` when ``d_y <= 32``, or leakage-free 5-fold out-of-fold ridge summaries
        when ``d_y > 32``. Otherwise falls back to the k-NN simulation bank + NumPy MDN
        with held-out energy-score model selection.
        """
        n = int(train_budget)
        if n < _MIN_TRAIN:
            raise ValueError(f"train_budget={train_budget} too small (need >= {_MIN_TRAIN} simulations)")
        theta = np.asarray(family.sample_prior(n, rng), dtype=np.float64)
        y = np.asarray(family.simulate(theta, rng), dtype=np.float64)
        ok = np.all(np.isfinite(y), axis=1) & np.all(np.isfinite(theta), axis=1)
        theta, y = theta[ok], y[ok]
        n_ok = theta.shape[0]
        if n_ok < _MIN_TRAIN:
            raise ValueError(f"only {n_ok}/{n} finite simulations; need >= {_MIN_TRAIN}")

        d_t = theta.shape[1]
        d_y = y.shape[1]
        choice = _sbi_backend_choice()
        ffi = _sbi_ffi() if choice != "numpy" else None
        if choice == "rust" and ffi is None:
            raise RuntimeError(f"{SBI_BACKEND_ENV}=rust but libnumenomics_ffi.so lacks {_SBI_FIT_SYMBOLS}")

        if ffi is not None and n_ok >= _MIN_RUST_DIRECT:
            t0 = time.perf_counter()
            if d_y <= _RAW_Y_MAX_DIM:
                model = _RustSbiModel(ffi, y, theta, int(rng.integers(0, 2**63 - 1)))
                fit_s = round(time.perf_counter() - t0, 2)
                payload = {
                    "mode": "npe",
                    "input_mode": "raw_y",
                    "backend": model.backend,
                    "npe": model,
                    "t_loc": np.zeros(d_t, dtype=np.float64),
                    "t_sd": np.ones(d_t, dtype=np.float64),
                    "npe_info": {
                        "backend": model.backend,
                        "fit_s": fit_s,
                        "rust_summary": model.summary,
                        "input": "raw_y",
                    },
                    "n_sim": n,
                    "split": {"train": int(n_ok), "val": 0},
                    "cv_es": None,
                    "model_selection": "rust_auto_val_nll_em",
                }
                return payload, n

            # High-dimensional observations (d_y > 32): leakage-free 5-fold OOF ridge summaries
            t_loc = theta.mean(axis=0)
            t_sd = theta.std(axis=0) + 1e-12
            tz = (theta - t_loc) / t_sd
            targets = np.hstack([tz, tz * tz])
            fmap = _FeatureMap(y, rng, _N_FEAT)
            phi = fmap(y)
            summ_oof, resid_sd, coef = _ridge_oof(phi, targets, rng)
            model = _RustSbiModel(ffi, summ_oof, theta, int(rng.integers(0, 2**63 - 1)))
            fit_s = round(time.perf_counter() - t0, 2)
            payload = {
                "mode": "npe",
                "input_mode": "summ_only",
                "backend": model.backend,
                "fmap": fmap,
                "coef": coef,
                "resid_sd": resid_sd,
                "npe": model,
                "t_loc": np.zeros(d_t, dtype=np.float64),
                "t_sd": np.ones(d_t, dtype=np.float64),
                "npe_info": {
                    "backend": model.backend,
                    "fit_s": fit_s,
                    "rust_summary": model.summary,
                    "input": "summ_oof",
                },
                "n_sim": n,
                "split": {"train": int(n_ok), "val": 0},
                "cv_es": None,
                "model_selection": "rust_auto_val_nll_em",
            }
            return payload, n

        t_loc = theta.mean(axis=0)
        t_sd = theta.std(axis=0) + 1e-12
        tz = (theta - t_loc) / t_sd
        targets = np.hstack([tz, tz * tz])

        fmap = _FeatureMap(y, rng, _N_FEAT)
        phi = fmap(y)
        perm = rng.permutation(n_ok)
        n_val = min(max(50, n_ok // 5), n_ok // 2)  # >= 1 because n_ok >= _MIN_TRAIN
        va, tr = perm[:n_val], perm[n_val:]
        coef = _ridge_path(phi[tr], targets[tr], phi[va], targets[va])
        summ_raw = phi @ coef
        # scale each summary by its residual spread so distances are in posterior-sd units
        resid_sd = np.std(summ_raw[va] - targets[va], axis=0) + 1e-6
        summ = summ_raw / resid_sd
        trees = {"m": (cKDTree(summ[:, :d_t]), np.arange(d_t)), "m2": (cKDTree(summ), np.arange(2 * d_t))}
        payload = {
            "fmap": fmap,
            "coef": coef,
            "resid_sd": resid_sd,
            "summ": summ,
            "theta": theta,
            "trees": trees,
            "k": int(min(64, max(1, n_ok // 4))),
            "adjust": "linear" if n_ok >= 8 * (2 * d_t + 1) else "none",
            "mean_unit": resid_sd[:d_t] * t_sd,
            "cols": "m2",
            "mode": "bank",
            "backend": "numpy:bank",
            "n_sim": n,
            "split": {"train": int(tr.size), "val": int(n_val)},
        }

        # Two disjoint held-out stages: cv (model selection) and es_rows (neural validation).
        n_cv = min(150, n_val // 2)
        if n_cv < _MIN_CV or n_val - n_cv < _MIN_CV:
            payload["cv_es"] = None
            payload["model_selection"] = "skipped: held-out split too small for two validation stages"
            return payload, n
        cv, es_rows = va[:n_cv], va[n_cv:]
        payload["split"].update(cv=int(cv.size), npe_val=int(es_rows.size))

        # Bank grid: k x summary set x adjustment, leave-one-out against the bank and scored at
        # the held-out true theta. One batched k-d tree query per summary set.
        best = None
        k_ok = [k for k in _K_GRID if k <= n_ok // 4]
        for cols in ("m2", "m"):
            if not k_ok:
                break
            tree, sel = trees[cols]
            dist_all, idx_all = _loo_neighbours(tree, summ[cv][:, sel], cv, max(k_ok))
            for k in k_ok:
                for adjust in ("linear", "resid", "none"):
                    es = 0.0
                    for r, i in enumerate(cv):
                        adj, raw, w = _bank_from_neighbours(payload, summ[i], dist_all[r, :k], idx_all[r, :k], adjust, cols, _CV_DRAWS)
                        if adjust != "none":
                            adj = _support_guard(family, adj, raw)
                        es += _energy_score(adj, w, theta[i])
                    es /= n_cv
                    if best is None or es < best[0]:
                        best = (es, k, adjust, cols)
        if best is not None:
            payload["k"], payload["adjust"], payload["cols"] = best[1], best[2], best[3]

        # Neural posterior on [standardized y, learned summaries], fitted once and frozen.
        xin = np.hstack([fmap.standardize(y), summ])
        npe, npe_info = _fit_neural(xin, tz, tr, es_rows, cv, d_t, rng)
        payload.update(npe=npe, t_loc=t_loc, t_sd=t_sd, npe_info=npe_info)

        # Held-out energy score of the neural posterior alone and of neural/bank blends
        # (stacking) on ``cv`` rows that neither the bank (leave-one-out) nor the network saw.
        th_cv = _neural_draws(payload, family, xin[cv], _MAX_DRAWS, rng)
        w_npe = np.full(_MAX_DRAWS, 1.0 / _MAX_DRAWS)
        es_npe = 0.0
        es_bank = 0.0  # the selected bank re-scored at _MAX_DRAWS, like npe (no (M-1)/M bias)
        es_blend = dict.fromkeys(_BLEND_GRID, 0.0)
        if best is not None:
            tree, sel = trees[payload["cols"]]
            dist_b, idx_b = _loo_neighbours(tree, summ[cv][:, sel], cv, payload["k"])
        for r, i in enumerate(cv):
            th_i = th_cv[r]
            es_npe += _energy_score(th_i, w_npe, theta[i])
            if best is not None:
                adj, raw, w_b = _bank_from_neighbours(payload, summ[i], dist_b[r], idx_b[r], payload["adjust"], payload["cols"], _MAX_DRAWS)
                if payload["adjust"] != "none":
                    adj = _support_guard(family, adj, raw)
                es_bank += _energy_score(adj, w_b, theta[i])
                both = np.vstack([adj, th_i])
                for a in _BLEND_GRID:
                    es_blend[a] += _energy_score(both, np.concatenate([(1.0 - a) * w_b, a * w_npe]), theta[i])
        scores: dict[str, float | None] = {"bank": None if best is None else es_bank / n_cv, "npe": es_npe / n_cv}
        if best is not None:
            scores.update({f"blend_{a}": v / n_cv for a, v in es_blend.items()})
        winner = min((k for k, v in scores.items() if v is not None), key=lambda k: scores[k])  # type: ignore[arg-type,return-value]
        if winner == "npe":
            payload["mode"] = "npe"
            payload["backend"] = npe_info["backend"]
        elif winner.startswith("blend_"):
            payload["mode"] = "blend"
            payload["blend"] = float(winner.split("_", 1)[1])
            payload["backend"] = npe_info["backend"]
        else:
            # the bank won: release the native handle now instead of carrying it in the artifact
            if isinstance(npe, _RustSbiModel):
                npe.free()
            payload["npe"] = None
            payload["backend"] = "numpy:bank"
        payload["cv_es"] = scores
        payload["model_selection"] = "held-out energy score"
        return payload, n

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        """At most ``min(infer_budget, _MAX_DRAWS)`` draws; queries frozen state only (no fitting,
        no simulator calls)."""
        n_out = int(min(int(infer_budget), _MAX_DRAWS))
        if n_out < 1:
            raise ValueError(f"infer_budget must be >= 1, got {infer_budget}")
        p = artifact.payload
        y1 = np.asarray(y_obs, dtype=np.float64).reshape(-1)
        input_mode = p.get("input_mode")
        if input_mode == "raw_y" and p["mode"] == "npe":
            adj = _neural_draws(p, family, y1, n_out, rng)[0]
            w = np.full(adj.shape[0], 1.0 / adj.shape[0])
        elif input_mode == "summ_only" and p["mode"] == "npe":
            s_obs = (p["fmap"](y1) @ p["coef"])[0] / p["resid_sd"]
            adj = _neural_draws(p, family, s_obs, n_out, rng)[0]
            w = np.full(adj.shape[0], 1.0 / adj.shape[0])
        else:
            s_obs = (p["fmap"](y1) @ p["coef"])[0] / p["resid_sd"]
            if p["mode"] in ("npe", "blend"):
                # neural share alpha of the draws; a blend fills the rest from the bank posterior
                alpha = 1.0 if p["mode"] == "npe" else float(p["blend"])
                n_npe = round(alpha * n_out)
                n_bank = n_out - n_npe
                parts_x: list[np.ndarray] = []
                parts_w: list[np.ndarray] = []
                if n_npe > 0:
                    xin = np.concatenate([p["fmap"].standardize(y1)[0], s_obs])
                    th = _neural_draws(p, family, xin, n_npe, rng)[0]
                    parts_x.append(th)
                    parts_w.append(np.full(th.shape[0], (alpha if n_bank > 0 else 1.0) / th.shape[0]))
                if n_bank > 0:
                    k = int(max(1, min(p["k"], p["theta"].shape[0] - 1)))
                    adj_b, raw_b, w_b = _local_posterior(p, s_obs, k, p["adjust"], p["cols"], max_draws=n_bank)
                    if p["adjust"] != "none":
                        adj_b = _support_guard(family, adj_b, raw_b)
                    parts_x.append(adj_b)
                    parts_w.append(w_b * ((1.0 - alpha) if n_npe > 0 else 1.0))
                adj = np.vstack(parts_x)
                w = np.concatenate(parts_w)
                w = w / w.sum()
            else:
                k = int(max(1, min(p["k"], p["theta"].shape[0] - 1)))
                adj, raw, w = _local_posterior(p, s_obs, k, p["adjust"], p["cols"], max_draws=n_out)
                if p["adjust"] != "none":
                    adj = _support_guard(family, adj, raw)
        if oracle is None:
            return RepeatedInferenceOutput(draws=adj, log_weights=np.log(w), log_q_fn=None)

        # amortized arena: defensive full-support IS seeded by the local posterior
        n_draws = n_out
        mean = w @ adj
        diff = adj - mean
        cov = (diff * w[:, None]).T @ diff + 1e-10 * np.eye(adj.shape[1])
        x, lw, k_hat = _is_round(oracle, mean, cov, n_draws, rng)
        if k_hat >= 0.5:
            mode, cov_l = _laplace(oracle, mean, cov)
            x2, lw2, k_hat2 = _is_round(oracle, mode, cov_l, n_draws, rng)
            if _normalized_weights(lw2) is not None or _normalized_weights(lw) is None:
                x, lw, k_hat = x2, lw2, k_hat2
            if k_hat >= 0.7:
                res = _smc(oracle, mode, cov_l, n_draws, rng)
                if res is not None:
                    x, lw = res
        lw = np.where(np.isfinite(lw), lw, -np.inf)
        if _normalized_weights(lw) is None:
            # zero target mass everywhere we looked: report the simulation-bank posterior
            # (finite, valid weights) instead of an all -inf weighting
            x, lw = adj, np.log(w)
        return RepeatedInferenceOutput(draws=x, log_weights=lw, log_q_fn=None)
