"""Cascade repeated-inference solver for the ``sbi`` and ``amortized`` arenas.

Training (metered, simulator only)
    1. Draw ``N = train_budget`` prior-predictive pairs ``(theta_s, y_s)``.
    2. Learn summary statistics by ridge regression of ``[theta, theta^2]``
       (prior-standardized) on a fixed feature map of the standardized
       observation: affine + quadratic terms + random ReLU features.  The
       ridge strength is picked on a held-out split.  This is the
       semi-automatic ABC construction: the summaries estimate posterior
       first and second moments, so sign-symmetric parameters keep their
       information through ``theta^2``.
    3. Index all summaries in a k-d tree.  Neighbourhood size ``k`` and the
       local-linear regression adjustment are chosen by the mean energy
       score on held-out simulations (scored against their true theta).

Inference per observation (frozen artifact)
    * ``sbi`` (no oracle): k nearest simulations in summary space,
      Epanechnikov weights, weighted local-linear adjustment
      ``theta_i - (s_i - s_obs) B``.  An adjusted draw that leaves the
      declared prior support (``prior_log_density`` reports it as outside)
      keeps its unadjusted value instead.  No clipping to sample extrema.
    * ``amortized`` (oracle given): the local posterior above seeds a
      full-support defensive proposal (Student-t df=5 around the local mean
      and inflated covariance, plus a broad Student-t component), one batch
      of ``log_joint`` evaluations, self-normalized IS.  When the Pareto k-hat
      of the weights is >= 0.5 the solver refines with Newton/Laplace steps
      on ``log_density_gradient`` and redoes the IS; if k-hat is still high
      it falls back to a short tempered SMC with MALA moves.

Backend: NumPy/SciPy only (CPU).  The same code runs unchanged on a Colab
GPU runtime's host CPU; it does not use the GPU.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
from scipy.special import gammaln, logsumexp

from apin_eval.contenders.bayessort import estimate_pareto_k
from apin_eval.sbi import FrozenArtifact, GenerativeFamily, ObservationOracle, RepeatedInferenceOutput

_N_FEAT = 384
_K_GRID = (32, 64, 128, 256, 512, 1024, 2048)
_MAX_DRAWS = 256
_MIN_TRAIN = 12  # fewest finite simulations that support a ridge fit plus a held-out stage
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

    def __call__(self, y: np.ndarray) -> np.ndarray:
        u = (np.atleast_2d(y) - self.loc) / self.scale
        u = np.clip(u, -50.0, 50.0)
        cols = [np.ones((u.shape[0], 1)), u, u * u]
        if self.pairs:
            iu = np.triu_indices(u.shape[1], k=1)
            cols.append(u[:, iu[0]] * u[:, iu[1]])
        cols.append(np.maximum(u @ self.w + self.b, 0.0))
        return np.hstack(cols)


def _ridge_path(phi: np.ndarray, t: np.ndarray, phi_v: np.ndarray, t_v: np.ndarray) -> np.ndarray:
    """Ridge coefficients with the strength chosen on a validation split."""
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
    best = None
    for lam in np.geomspace(1e-3, 1e3, 13) * phi.shape[0] / 100.0:
        coef = evecs @ (proj / (evals + lam)[:, None])
        err = float(np.mean((av @ coef - t_v) ** 2))
        if best is None or err < best[0]:
            best = (err, coef)
    coef = best[1] / sd[:, None]
    coef[0] -= mu @ coef
    return coef


# ---------------------------------------------------------------------------
# Local posterior from the simulation bank
# ---------------------------------------------------------------------------


def _energy_score(x: np.ndarray, w: np.ndarray, th: np.ndarray) -> float:
    d_true = np.linalg.norm(x - th, axis=1)
    diff = x[:, None, :] - x[None, :, :]
    d_pair = np.sqrt(np.sum(diff * diff, axis=2))
    return float(w @ d_true - 0.5 * w @ d_pair @ w)


def _local_posterior(
    p: dict[str, Any],
    s_obs: np.ndarray,
    k: int,
    adjust: str,
    cols: str,
    exclude: int | None = None,
    max_draws: int = _MAX_DRAWS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (adjusted draws, unadjusted draws, normalized weights), at most ``max_draws`` rows."""
    tree, sel = p["trees"][cols]
    so = s_obs[sel]
    kq = k + 1 if exclude is not None else k
    dist, idx = tree.query(so, k=kq)
    dist = np.atleast_1d(dist)
    idx = np.atleast_1d(idx)
    if exclude is not None:
        keep = idx != exclude
        dist, idx = dist[keep][:k], idx[keep][:k]
    h = float(dist[-1]) * 1.0001 + 1e-12
    w = np.maximum(1.0 - (dist / h) ** 2, 1e-3)
    w /= w.sum()
    th = p["theta"][idx]
    if adjust == "resid":
        # posterior-mean shift: theta_i + m(y_obs) - m(y_i), m = learned E[theta | y]
        d_t = th.shape[1]
        adj = th + (s_obs[:d_t] - p["summ"][idx][:, :d_t]) * p["mean_unit"]
    elif adjust == "linear":
        ds = p["summ"][idx][:, sel] - so
        x = np.hstack([np.ones((k, 1)), ds])
        xw = x * w[:, None]
        reg = 1e-3 * np.eye(x.shape[1])
        reg[0, 0] = 0.0
        beta = np.linalg.solve(xw.T @ x + reg, xw.T @ th)
        adj = th - ds @ beta[1:]
    else:
        adj = th
    if len(idx) > max_draws:
        # stratified thinning by weight (deterministic grid): keeps the weighted measure
        return _thin(adj, th, w, max_draws)
    return adj, th, w


def _support_guard(family: GenerativeFamily, adj: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Keep the unadjusted draw where the adjusted one leaves the declared prior support."""
    if family.prior_log_density is None:
        return adj
    out = adj.copy()
    for i in range(adj.shape[0]):
        lp = family.prior_log_density(adj[i])
        if not (math.isfinite(lp) and lp > -1e8):
            out[i] = raw[i]
    return out


# ---------------------------------------------------------------------------
# Defensive importance sampling (amortized arena)
# ---------------------------------------------------------------------------


def _t_mixture(
    centre: np.ndarray, chols: list[np.ndarray], mix: np.ndarray, n: int, rng: np.random.Generator, df: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    d = centre.size
    comp = rng.choice(len(chols), size=n, p=mix)
    z = rng.standard_normal((n, d))
    g = rng.chisquare(df, size=n) / df
    z = z / np.sqrt(g)[:, None]
    x = np.empty((n, d))
    for c, ch in enumerate(chols):
        sel = comp == c
        x[sel] = centre + z[sel] @ ch.T
    log_q = np.empty((len(chols), n))
    c0 = float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df)) - 0.5 * d * math.log(df * math.pi)
    for c, ch in enumerate(chols):
        sol = np.linalg.solve(ch, (x - centre).T)
        q = np.sum(sol * sol, axis=0)
        log_q[c] = math.log(mix[c]) + c0 - float(np.sum(np.log(np.diag(ch)))) - 0.5 * (df + d) * np.log1p(q / df)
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
    x, log_q = _t_mixture(mean, [ch * 1.2, ch * 3.0], np.array([0.85, 0.15]), n, rng)
    lp = np.asarray(oracle.log_joint(x), dtype=np.float64)
    lw = np.where(np.isfinite(lp), lp - log_q, -np.inf)
    k_hat = _pareto_k(lw)
    return x, lw, k_hat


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
    reweighting would leave zero mass keeps the previous valid population.
    """
    if n < 2:
        return None
    d = mean.size
    ch = _safe_chol(cov * 4.0)
    x = mean + rng.standard_normal((n, d)) @ ch.T
    sol = np.linalg.solve(ch, (x - mean).T)
    log_ref = lambda z: -0.5 * np.sum(np.linalg.solve(ch, (z - mean).T) ** 2, axis=0)  # noqa: E731
    lr = -0.5 * np.sum(sol * sol, axis=0)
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
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if ess(mid) >= 0.5 * n:
                    lo = mid
                else:
                    hi = mid
            nb = min(1.0, max(lo, beta + 1e-4))
        wn = _normalized_weights(reweighted(nb))
        if wn is None:
            break  # zero mass at the next temperature: keep the current valid population
        beta = nb
        idx = rng.choice(n, size=n, p=wn)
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
# Gaussian neural posterior estimator (NumPy MLP, full precision Cholesky)
# ---------------------------------------------------------------------------


class _GaussNPE:
    """q(theta | y) = N(mu(y), (L(y) L(y)^T)^-1), two tanh layers, Adam on the NLL."""

    def __init__(self, d_in: int, d: int, rng: np.random.Generator, hidden: int = 128) -> None:
        self.d = d
        self.tril = np.tril_indices(d, k=-1)
        d_out = 2 * d + len(self.tril[0])
        self.params = [
            rng.standard_normal((d_in, hidden)) / math.sqrt(d_in),
            np.zeros(hidden),
            rng.standard_normal((hidden, hidden)) / math.sqrt(hidden),
            np.zeros(hidden),
            rng.standard_normal((hidden, d_out)) * (0.01 / math.sqrt(hidden)),
            np.zeros(d_out),
        ]

    def _forward(self, x: np.ndarray, params: list[np.ndarray] | None = None):
        w1, b1, w2, b2, w3, b3 = self.params if params is None else params
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        return h1, h2, h2 @ w3 + b3

    def _unpack(self, o: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self.d
        mu = o[:, :d]
        a = np.clip(o[:, d : 2 * d], -9.0, 9.0)
        lmat = np.zeros((o.shape[0], d, d))
        lmat[:, self.tril[0], self.tril[1]] = o[:, 2 * d :]
        idx = np.arange(d)
        lmat[:, idx, idx] = np.exp(a)
        return mu, a, lmat

    def nll(self, x: np.ndarray, t: np.ndarray, params: list[np.ndarray] | None = None) -> float:
        mu, a, lmat = self._unpack(self._forward(x, params)[2])
        z = np.einsum("bij,bi->bj", lmat, t - mu)
        return float(np.mean(-np.sum(a, axis=1) + 0.5 * np.sum(z * z, axis=1)))

    def fit(self, x: np.ndarray, t: np.ndarray, xv: np.ndarray, tv: np.ndarray, rng: np.random.Generator, epochs: int = 80, lr: float = 2e-3, batch: int = 256) -> float:
        if x.shape[0] == 0 or xv.shape[0] == 0:
            raise ValueError(f"NPE needs non-empty train and validation sets, got {x.shape[0]} / {xv.shape[0]}")
        d = self.d
        m = [np.zeros_like(q) for q in self.params]
        v = [np.zeros_like(q) for q in self.params]
        step = 0
        best = (self.nll(xv, tv), [q.copy() for q in self.params])
        patience = 0
        n = x.shape[0]
        idx_d = np.arange(d)
        for ep in range(epochs):
            perm = rng.permutation(n)
            lr_ep = lr * (0.5 * (1.0 + math.cos(math.pi * ep / epochs)) * 0.9 + 0.1)
            for i in range(0, n, batch):
                j = perm[i : i + batch]
                xb, tb = x[j], t[j]
                h1, h2, o = self._forward(xb)
                mu, a, lmat = self._unpack(o)
                r = tb - mu
                z = np.einsum("bij,bi->bj", lmat, r)
                g_mu = -np.einsum("bij,bj->bi", lmat, z)
                g_l = r[:, :, None] * z[:, None, :]
                g_a = -1.0 + g_l[:, idx_d, idx_d] * np.exp(a)
                g_off = g_l[:, self.tril[0], self.tril[1]]
                g_o = np.hstack([g_mu, g_a, g_off]) / xb.shape[0]
                w1, b1, w2, b2, w3, b3 = self.params
                gh2 = (g_o @ w3.T) * (1.0 - h2 * h2)
                gh1 = (gh2 @ w2.T) * (1.0 - h1 * h1)
                grads = [xb.T @ gh1, gh1.sum(0), h1.T @ gh2, gh2.sum(0), h2.T @ g_o, g_o.sum(0)]
                step += 1
                for k, (q, g) in enumerate(zip(self.params, grads)):
                    g = np.clip(g, -10.0, 10.0)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    q -= lr_ep * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
            val = self.nll(xv, tv)
            if math.isfinite(val) and val < best[0] - 1e-4:
                best = (val, [q.copy() for q in self.params])
                patience = 0
            else:
                patience += 1
                if patience >= 12:
                    break
        self.params = best[1]
        return best[0]

    def sample(self, x1: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        mu, _, lmat = self._unpack(self._forward(x1)[2])
        eps = rng.standard_normal((self.d, n))
        return mu[0] + solve_triangular(lmat[0].T, eps, lower=False).T


def _npe_draws(p: dict[str, Any], family: GenerativeFamily, x1: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """NPE draws in theta units, restricted to the declared prior support by rejection."""
    z = p["npe"].sample(x1, 2 * n, rng)
    th = p["t_loc"] + z * p["t_sd"]
    if family.prior_log_density is None:
        return th[:n]
    inside = np.array([family.prior_log_density(t) > -1e8 for t in th])
    order = np.concatenate([np.flatnonzero(inside), np.flatnonzero(~inside)])
    return th[order[:n]]


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


class CascadeRepeatedSolver:
    """Learned-summary local-regression posterior; defensive IS when log p is available."""

    method_id = "cascade_repeated"

    def train(self, family: GenerativeFamily, train_budget: int, rng: np.random.Generator) -> tuple[dict[str, Any], int]:
        """Simulate exactly ``train_budget`` pairs (never more) and freeze the artifact.

        Splits: ridge-train rows ``tr`` and held-out rows ``va``. When ``va`` supports two
        validation stages of at least ``_MIN_CV`` rows each, the first (``cv``) selects the
        bank configuration and compares it with NPE, the disjoint second (``es_rows``)
        early-stops NPE. Otherwise model selection and NPE are skipped (bank mode with
        defaults) rather than training on an empty validation set.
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
        d_t = theta.shape[1]
        trees = {"m": (cKDTree(summ[:, :d_t]), np.arange(d_t)), "m2": (cKDTree(summ), np.arange(2 * d_t))}
        payload: dict[str, Any] = {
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
            "n_sim": n,
            "split": {"train": int(tr.size), "val": int(n_val)},
        }

        # Two disjoint held-out stages: cv (model selection) and es_rows (NPE early stop).
        n_cv = min(150, n_val // 2)
        if n_cv < _MIN_CV or n_val - n_cv < _MIN_CV:
            payload["cv_es"] = None
            payload["model_selection"] = "skipped: held-out split too small for two validation stages"
            return payload, n
        cv, es_rows = va[:n_cv], va[n_cv:]
        payload["split"].update(cv=int(cv.size), npe_val=int(es_rows.size))

        # choose k, summary set and the adjustment by held-out energy score
        # (leave-one-out against the bank, scored at the held-out true theta)
        best = None
        for cols in ("m2", "m"):
            for k in _K_GRID:
                if k > n_ok // 4:
                    continue
                for adjust in ("linear", "resid", "none"):
                    es = 0.0
                    for i in cv:
                        adj, raw, w = _local_posterior(payload, summ[i], k, adjust, cols, exclude=int(i))
                        if adjust != "none":
                            adj = _support_guard(family, adj, raw)
                        es += _energy_score(adj, w, theta[i])
                    es /= n_cv
                    if best is None or es < best[0]:
                        best = (es, k, adjust, cols)
        if best is not None:
            payload["k"], payload["adjust"], payload["cols"] = best[1], best[2], best[3]

        # Gaussian NPE on [standardized y, learned summaries]; early stopping on the
        # validation rows not used for the CV comparison
        u = np.clip((y - fmap.loc) / fmap.scale, -50.0, 50.0)
        xin = np.hstack([u, summ])
        npe = _GaussNPE(xin.shape[1], d_t, rng)
        npe.fit(xin[tr], tz[tr], xin[es_rows], tz[es_rows], rng)
        payload.update(npe=npe, t_loc=t_loc, t_sd=t_sd)
        es_npe = 0.0
        for i in cv:
            th_i = _npe_draws(payload, family, xin[i : i + 1], _MAX_DRAWS, rng)
            es_npe += _energy_score(th_i, np.full(th_i.shape[0], 1.0 / th_i.shape[0]), theta[i])
        es_npe /= n_cv
        if best is None or es_npe < best[0]:
            payload["mode"] = "npe"
        payload["cv_es"] = {"bank": None if best is None else best[0], "npe": es_npe}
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
        """At most ``min(infer_budget, _MAX_DRAWS)`` draws; no simulator calls at inference."""
        n_out = int(min(int(infer_budget), _MAX_DRAWS))
        if n_out < 1:
            raise ValueError(f"infer_budget must be >= 1, got {infer_budget}")
        p = artifact.payload
        y1 = np.asarray(y_obs, dtype=np.float64)
        s_obs = (p["fmap"](y1) @ p["coef"])[0] / p["resid_sd"]
        if p["mode"] == "npe":
            u = np.clip((y1 - p["fmap"].loc) / p["fmap"].scale, -50.0, 50.0)
            adj = _npe_draws(p, family, np.concatenate([u, s_obs])[None, :], n_out, rng)
            w = np.full(adj.shape[0], 1.0 / adj.shape[0])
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
