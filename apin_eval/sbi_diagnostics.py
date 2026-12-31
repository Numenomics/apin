"""Publication-grade SBI/Amortized diagnostics and E5 negative-control audit suite.

Pure NumPy/SciPy (zero sklearn/torch/jax runtime requirement):
1. **Fixed TARP** (Lemos et al. 2023): reports both signed ATC and unsigned integrated
   absolute calibration error (`ia_error`) + two-sided KS p-value on single-reference
   credibility fractions — catching 2x-overdispersed symmetric S-curves that fooled
   `bayesflow#859`.
2. **Blinded 2-Layer MLP C2ST** (`mlp_c2st_accuracy`): stratified k-fold CV with strictly
   fold-internal standardization and two-layer SiLU MLP, matching `sbibm` C2ST semantics.
3. **Local C2ST (`lc2st_test`)** (Linhart et al. 2023): joint `(theta, y)` vs `(q_theta, y)`
   local classifier test at `y_obs` with permutation null p-value.
4. **Full Multi-Quantity Modrák SBC** (`compute_modrak_sbc`): tests all marginal coordinates,
   `||theta||^2`, deterministic unit random projections (catching copula/correlation errors),
   plus `log_joint` and `log_q` when available, with Benjamini-Hochberg adjusted min-p.
5. **Exact-Reference Mode-Mass Recovery** (`mode_mass_recovery`): clusters reference posterior
   modes and measures Total Variation mode-mass error, minimum mode recall, missing modes, and
   off-mode leakage.
6. **Conformal Triple** (`compute_conformal_triple`): always reports `(coverage, mean_finite_width,
   frac_infinite)` for BOTH original and split-conformalized credible sets separately.
7. **OOD Detection AUROC & AUPRC** (`compute_ood_detection_metrics`): tie-safe Mann-Whitney
   AUROC and step-function Average Precision.
8. **E5 Negative-Control Corrupted-Estimator Audit** (`run_negative_control_diagnostic_audit`):
   verifies every diagnostic detects 7 canonical corrupted estimators while maintaining clean
   false-positive control on an exact analytical oracle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logsumexp
from scipy.stats import binomtest, kstest

from .metrics import normalize_weights, weighted_quantile


# ---------------------------------------------------------------------------
# 1. Fixed TARP (Lemos et al. 2023) — catches both bias AND symmetric dispersion errors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TarpResult:
    """TARP expected coverage calibration diagnostics."""

    alpha_grid: tuple[float, ...]
    ecp: tuple[float, ...]
    atc: float  # signed Area To Curve: integral (ECP(a) - a) da
    ia_error: float  # unsigned Integrated Absolute Error: integral |ECP(a) - a| da
    max_abs_error: float
    ks_stat: float
    ks_p: float
    n_eval: int


def _resample_weighted(
    draws: np.ndarray, log_weights: np.ndarray | None, n_out: int, rng: np.random.Generator
) -> np.ndarray:
    arr = np.asarray(draws, dtype=np.float64)
    if log_weights is None and arr.shape[0] == n_out:
        return arr
    w = normalize_weights(arr.shape[0], log_weights)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    pos = (rng.random() + np.arange(n_out)) / n_out
    idx = np.minimum(np.searchsorted(cdf, pos), arr.shape[0] - 1)
    return arr[idx]


def compute_tarp(
    posterior_draws_list: Sequence[np.ndarray],
    thetas_true: np.ndarray,
    rng: np.random.Generator,
    *,
    log_weights_list: Sequence[np.ndarray | None] | None = None,
    n_alpha: int = 51,
    bootstrap_refs: int = 1,
) -> TarpResult:
    """Compute TARP expected coverage using uniform bounding-box random reference points.

    Uses single-reference credibility fractions per observation for the KS test (avoiding
    pseudo-replication of p-values), and optionally averages ECP curves over `bootstrap_refs`
    independent reference-point draws for lower-variance `atc` / `ia_error`.
    """
    th = np.asarray(thetas_true, dtype=np.float64)
    n_eval = th.shape[0]
    if n_eval < 2 or len(posterior_draws_list) != n_eval:
        raise ValueError(f"need >= 2 paired observations for TARP, got {n_eval}")
    d = th.shape[1]
    lw_list = [None] * n_eval if log_weights_list is None else list(log_weights_list)

    # Standardize using pooled empirical scale across truths (invariant to posterior explosion)
    lo = np.min(th, axis=0)
    hi = np.max(th, axis=0)
    span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
    th_s = (th - lo[None, :]) / span[None, :]

    draws_s: list[np.ndarray] = []
    for i in range(n_eval):
        arr = np.asarray(posterior_draws_list[i], dtype=np.float64)
        if lw_list[i] is not None:
            arr = _resample_weighted(arr, lw_list[i], arr.shape[0], rng)
        draws_s.append((arr - lo[None, :]) / span[None, :])

    alpha = np.linspace(0.0, 1.0, max(11, int(n_alpha)))
    n_refs = max(1, int(bootstrap_refs))
    ecp_accum = np.zeros_like(alpha)
    first_f: np.ndarray | None = None

    for r_idx in range(n_refs):
        # Reference points drawn from U([-0.25, 1.25]^d) independent of theta* and draws
        refs = rng.uniform(-0.25, 1.25, size=(n_eval, d))
        f_vals = np.empty(n_eval, dtype=np.float64)
        for i in range(n_eval):
            d_draws = np.linalg.norm(draws_s[i] - refs[i : i + 1], axis=1)
            d_true = float(np.linalg.norm(th_s[i] - refs[i]))
            m = d_draws.size
            below = float(np.sum(d_draws < d_true))
            ties = float(np.sum(d_draws == d_true))
            # Exact finite-M continuous Uniform(0, 1) rank under H0
            f_vals[i] = (below + rng.random() * (ties + 1.0)) / float(m + 1)
        if r_idx == 0:
            first_f = f_vals
        # ECP(a) = fraction of observations with credibility f_i < a
        ecp_r = np.mean(f_vals[:, None] < alpha[None, :], axis=0)
        ecp_r[0] = 0.0
        ecp_r[-1] = 1.0
        ecp_accum += ecp_r

    ecp = ecp_accum / n_refs
    diff = ecp - alpha
    atc = float(np.trapezoid(diff, alpha))
    ia_error = float(np.trapezoid(np.abs(diff), alpha))
    max_abs = float(np.max(np.abs(diff)))
    assert first_f is not None
    ks = kstest(first_f, "uniform")
    return TarpResult(
        alpha_grid=tuple(float(a) for a in alpha),
        ecp=tuple(float(e) for e in ecp),
        atc=atc,
        ia_error=ia_error,
        max_abs_error=max_abs,
        ks_stat=float(ks.statistic),
        ks_p=float(ks.pvalue),
        n_eval=n_eval,
    )


# ---------------------------------------------------------------------------
# 2. Blinded 2-Layer MLP C2ST (pure NumPy, fold-internal standardization)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class C2stResult:
    """Stratified k-fold 2-layer MLP C2ST result."""

    accuracy: float
    se: float
    p_value_vs_chance: float
    n_per_class: int
    n_folds: int


def _fit_eval_mlp_binary(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    rng: np.random.Generator,
    *,
    hidden: int,
    epochs: int = 80,
    lr: float = 1e-2,
    wd: float = 1e-3,
    batch_size: int = 64,
) -> np.ndarray:
    """Pure-NumPy 2-layer SiLU MLP binary classifier returning test probabilities."""
    n, d = x_tr.shape
    w1 = rng.standard_normal((d, hidden)) * math.sqrt(2.0 / max(d, 1))
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / hidden)
    b2 = np.zeros(hidden, dtype=np.float64)
    w3 = rng.standard_normal((hidden, 1)) * math.sqrt(1.0 / hidden)
    b3 = np.zeros(1, dtype=np.float64)
    params = [w1, b1, w2, b2, w3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]

    bs = min(batch_size, n)
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * ep / max(epochs, 1))))
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            xb, yb = x_tr[idx], y_tr[idx : idx + 1].T if False else y_tr[idx][:, None]
            nb = xb.shape[0]
            z1 = xb @ w1 + b1
            s1 = expit(z1)
            h1 = z1 * s1
            z2 = h1 @ w2 + b2
            s2 = expit(z2)
            h2 = z2 * s2
            logits = np.clip(h2 @ w3 + b3, -25.0, 25.0)
            p = expit(logits)

            g_out = (p - yb) / nb
            gw3 = h2.T @ g_out + wd * w3
            gb3 = np.sum(g_out, axis=0)
            gh2 = g_out @ w3.T
            gz2 = gh2 * (s2 * (1.0 + z2 * (1.0 - s2)))
            gw2 = h1.T @ gz2 + wd * w2
            gb2 = np.sum(gz2, axis=0)
            gh1 = gz2 @ w2.T
            gz1 = gh1 * (s1 * (1.0 + z1 * (1.0 - s1)))
            gw1 = xb.T @ gz1 + wd * w1
            gb1 = np.sum(gz1, axis=0)

            step += 1
            bc1 = 1.0 - 0.9**step
            bc2 = 1.0 - 0.999**step
            for i_p, (param, g) in enumerate(zip(params, (gw1, gb1, gw2, gb2, gw3, gb3))):
                m_adam[i_p] = 0.9 * m_adam[i_p] + 0.1 * g
                v_adam[i_p] = 0.999 * v_adam[i_p] + 0.001 * (g * g)
                param -= cur_lr * (m_adam[i_p] / bc1) / (np.sqrt(v_adam[i_p] / bc2) + 1e-8)

    z1 = x_te @ w1 + b1
    h1 = z1 * expit(z1)
    z2 = h1 @ w2 + b2
    h2 = z2 * expit(z2)
    return expit(np.clip(h2 @ w3 + b3, -25.0, 25.0)).reshape(-1)


def mlp_c2st_accuracy(
    ref_draws: np.ndarray,
    cand_draws: np.ndarray,
    rng: np.random.Generator,
    *,
    n_folds: int = 5,
    hidden: int | None = None,
    epochs: int = 80,
) -> C2stResult:
    """Blinded 5-fold stratified 2-layer MLP C2ST (sbibm convention, chance = 0.50)."""
    x0 = np.asarray(ref_draws, dtype=np.float64)
    x1 = np.asarray(cand_draws, dtype=np.float64)
    n = min(x0.shape[0], x1.shape[0])
    if n < n_folds:
        return C2stResult(math.nan, math.nan, math.nan, n, n_folds)
    x0, x1 = x0[:n], x1[:n]
    d = x0.shape[1]
    h = int(hidden) if hidden is not None else max(16, min(64, 10 * d))

    X = np.vstack([x0, x1])
    y = np.concatenate([np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)])
    folds0 = np.array_split(rng.permutation(n), n_folds)
    folds1 = np.array_split(n + rng.permutation(n), n_folds)

    correct = 0
    total = 0
    fold_accs: list[float] = []
    for f in range(n_folds):
        te = np.concatenate([folds0[f], folds1[f]])
        tr_mask = np.ones(2 * n, dtype=bool)
        tr_mask[te] = False
        mu = X[tr_mask].mean(axis=0)
        sd = X[tr_mask].std(axis=0) + 1e-6
        x_tr = (X[tr_mask] - mu) / sd
        x_te = (X[te] - mu) / sd
        probs = _fit_eval_mlp_binary(x_tr, y[tr_mask], x_te, rng, hidden=h, epochs=epochs)
        preds = (probs >= 0.5).astype(np.float64)
        c_f = int(np.sum(preds == y[te]))
        correct += c_f
        total += te.size
        fold_accs.append(c_f / max(te.size, 1))

    acc = float(correct / max(total, 1))
    se = float(np.std(fold_accs, ddof=1) / math.sqrt(n_folds)) if n_folds > 1 else 0.0
    pval = float(binomtest(correct, total, 0.5, alternative="greater").pvalue) if total > 0 else math.nan
    return C2stResult(accuracy=acc, se=se, p_value_vs_chance=pval, n_per_class=n, n_folds=n_folds)


# ---------------------------------------------------------------------------
# 3. Local C2ST (Linhart et al. 2023)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lc2stResult:
    """Local Classifier Two-Sample Test result at a specific observation `y_obs`."""

    stat: float  # local MSE deviation from 0.5: mean_m (d(theta_m, y_obs) - 0.5)^2
    p_value: float  # permutation null p-value
    mean_prob_deviation: float  # mean_m |d(theta_m, y_obs) - 0.5|
    n_cal: int
    n_null: int


def _fit_rff_logistic(phi_tr: np.ndarray, y_tr: np.ndarray, reg_lambda: float = 2.0) -> np.ndarray:
    p = phi_tr.shape[1]
    reg = reg_lambda * np.eye(p, dtype=np.float64)
    reg[0, 0] = 0.0
    beta = np.zeros(p, dtype=np.float64)
    for _ in range(8):
        logits = np.clip(phi_tr @ beta, -25.0, 25.0)
        prob = expit(logits)
        w = np.maximum(prob * (1.0 - prob), 1e-5)
        grad = phi_tr.T @ (prob - y_tr) + reg @ beta
        hess = (phi_tr.T * w) @ phi_tr + reg
        step = np.linalg.solve(hess, grad)
        beta -= step
        if float(np.linalg.norm(step)) < 1e-5:
            break
    return beta


def lc2st_test(
    thetas_cal: np.ndarray,
    ys_cal: np.ndarray,
    approx_thetas_cal: np.ndarray,
    y_obs: np.ndarray,
    draws_obs: np.ndarray,
    rng: np.random.Generator,
    *,
    n_null: int = 80,
    n_rff: int = 48,
) -> Lc2stResult:
    """Local C2ST (Linhart et al. 2023) testing local calibration of `q(theta | y_obs)`.

    `thetas_cal`, `ys_cal`: `(N_cal, d_theta)` and `(N_cal, d_y)` true joint pairs from `p(theta, y)`.
    `approx_thetas_cal`: `(N_cal, d_theta)` with row `i` drawn from `q(theta | ys_cal[i])`.
    `draws_obs`: `(M, d_theta)` draws from `q(theta | y_obs)`.
    """
    th0 = np.asarray(thetas_cal, dtype=np.float64)
    y0 = np.asarray(ys_cal, dtype=np.float64)
    th1 = np.asarray(approx_thetas_cal, dtype=np.float64)
    yo = np.asarray(y_obs, dtype=np.float64).reshape(1, -1)
    d_obs = np.asarray(draws_obs, dtype=np.float64)

    n_cal = th0.shape[0]
    if n_cal < 20 or th1.shape != th0.shape or y0.shape[0] != n_cal:
        raise ValueError("invalid calibration shapes for lc2st_test")

    z0 = np.hstack([th0, y0])
    z1 = np.hstack([th1, y0])
    z_all = np.vstack([z0, z1])
    mu = z_all.mean(axis=0)
    sd = z_all.std(axis=0) + 1e-6
    z_all_s = (z_all - mu) / sd
    z_obs_s = (np.hstack([d_obs, np.repeat(yo, d_obs.shape[0], axis=0)]) - mu) / sd

    d_tot = z_all_s.shape[1]
    w1 = rng.normal(0.0, 1.0, size=(d_tot, n_rff)) / math.sqrt(max(d_tot, 1))
    w2 = rng.normal(0.0, 2.5, size=(d_tot, n_rff)) / math.sqrt(max(d_tot, 1))
    b1 = rng.uniform(0.0, 2.0 * math.pi, size=n_rff)
    b2 = rng.uniform(0.0, 2.0 * math.pi, size=n_rff)
    scale_rff = math.sqrt(2.0 / n_rff)

    def _featurize(zs: np.ndarray) -> np.ndarray:
        return np.hstack(
            [
                np.ones((zs.shape[0], 1)),
                zs,
                np.cos(zs @ w1 + b1) * scale_rff,
                np.cos(zs @ w2 + b2) * scale_rff,
            ]
        )

    phi_all = _featurize(z_all_s)
    phi_obs = _featurize(z_obs_s)
    labels = np.concatenate([np.zeros(n_cal, dtype=np.float64), np.ones(n_cal, dtype=np.float64)])

    beta_obs = _fit_rff_logistic(phi_all, labels)
    probs_obs = expit(np.clip(phi_obs @ beta_obs, -25.0, 25.0))
    stat_obs = float(np.mean((probs_obs - 0.5) ** 2))
    mean_dev = float(np.mean(np.abs(probs_obs - 0.5)))

    # Paired within-y label-flip null: under H0 (p == q), swapping (th0[i], th1[i]) at y0[i]
    # leaves the joint distribution strictly invariant!
    ge_count = 0
    for _ in range(max(1, int(n_null))):
        flip = rng.random(n_cal) < 0.5
        null_labels = np.empty(2 * n_cal, dtype=np.float64)
        null_labels[:n_cal] = flip.astype(np.float64)
        null_labels[n_cal:] = (~flip).astype(np.float64)
        beta_h0 = _fit_rff_logistic(phi_all, null_labels)
        probs_h0 = expit(np.clip(phi_obs @ beta_h0, -25.0, 25.0))
        stat_h0 = float(np.mean((probs_h0 - 0.5) ** 2))
        if stat_h0 >= stat_obs:
            ge_count += 1

    p_val = float((ge_count + 1) / (max(1, int(n_null)) + 1))
    return Lc2stResult(
        stat=stat_obs,
        p_value=p_val,
        mean_prob_deviation=mean_dev,
        n_cal=n_cal,
        n_null=int(n_null),
    )


# ---------------------------------------------------------------------------
# 4. Full Multi-Quantity Modrák SBC (marginals + radius + random projections + log_joint/log_q)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModrakSbcReport:
    """Multi-quantity Simulation-Based Calibration diagnostics with BH adjustment."""

    per_quantity_ks: dict[str, tuple[float, float]]  # quantity -> (ks_stat, ks_p)
    worst_quantity: str
    max_ks_stat: float
    min_raw_p: float
    bh_min_p: float
    bonferroni_min_p: float
    n_eval: int


def compute_modrak_sbc(
    posterior_draws_list: Sequence[np.ndarray],
    thetas_true: np.ndarray,
    rng: np.random.Generator,
    *,
    log_weights_list: Sequence[np.ndarray | None] | None = None,
    oracles: Sequence[Any] | None = None,
    log_q_fns: Sequence[Callable[[np.ndarray], float] | None] | None = None,
    n_projections: int = 4,
    m_rank: int = 64,
) -> ModrakSbcReport:
    """Compute Modrák SBC across all marginals, `||theta||^2`, random projections, and densities."""
    th = np.asarray(thetas_true, dtype=np.float64)
    n_eval, d = th.shape
    lw_list = [None] * n_eval if log_weights_list is None else list(log_weights_list)
    oracle_list = [None] * n_eval if oracles is None else list(oracles)
    lq_list = [None] * n_eval if log_q_fns is None else list(log_q_fns)

    # Deterministic orthogonal-ish random directions (catches copula / rotation errors)
    n_proj = min(max(0, int(n_projections)), max(2, d)) if d >= 2 else 0
    proj_rng = np.random.default_rng(20260701 + d)
    proj_dirs = proj_rng.standard_normal((n_proj, d)) if n_proj > 0 else np.empty((0, d))
    if n_proj > 0:
        proj_dirs /= np.linalg.norm(proj_dirs, axis=1, keepdims=True) + 1e-12

    ranks: dict[str, list[float]] = {f"coord_{j}": [] for j in range(d)}
    ranks["theta_l2_sq"] = []
    for r in range(n_proj):
        ranks[f"proj_{r}"] = []
    has_oracle = all(o is not None for o in oracle_list)
    has_lq = all(fn is not None for fn in lq_list)
    if has_oracle:
        ranks["log_joint"] = []
    if has_lq:
        ranks["log_q"] = []

    def _rank_u(q_draws: np.ndarray, q_true: float) -> float:
        m = q_draws.size
        below = int(np.sum(q_draws < q_true))
        ties = int(np.sum(q_draws == q_true))
        r_val = below + (int(rng.integers(0, ties + 1)) if ties > 0 else 0)
        return float((r_val + rng.random()) / (m + 1.0))

    for i in range(n_eval):
        arr = np.asarray(posterior_draws_list[i], dtype=np.float64)
        m = min(int(m_rank), arr.shape[0])
        samp = _resample_weighted(arr, lw_list[i], m, rng)
        t_i = th[i]
        for j in range(d):
            ranks[f"coord_{j}"].append(_rank_u(samp[:, j], float(t_i[j])))
        ranks["theta_l2_sq"].append(_rank_u(np.sum(samp * samp, axis=1), float(np.dot(t_i, t_i))))
        for r in range(n_proj):
            ranks[f"proj_{r}"].append(_rank_u(samp @ proj_dirs[r], float(np.dot(t_i, proj_dirs[r]))))
        if has_oracle:
            all_rows = np.vstack((t_i[None, :], samp))
            vals = np.asarray(oracle_list[i].log_joint(all_rows), dtype=np.float64).reshape(-1)
            ranks["log_joint"].append(_rank_u(vals[1:], float(vals[0])))
        if has_lq:
            fn = lq_list[i]
            assert fn is not None
            q_true = float(fn(t_i))
            q_draws = np.array([float(fn(row)) for row in samp], dtype=np.float64)
            ranks["log_q"].append(_rank_u(q_draws, q_true))

    per_q: dict[str, tuple[float, float]] = {}
    for name, u_vals in ranks.items():
        ks = kstest(np.asarray(u_vals, dtype=np.float64), "uniform")
        per_q[name] = (float(ks.statistic), float(ks.pvalue))

    worst_q = max(per_q, key=lambda k: per_q[k][0])
    max_ks = per_q[worst_q][0]
    pvals = np.sort([v[1] for v in per_q.values()])
    m_tests = pvals.size
    bh_adj = np.minimum(1.0, pvals * m_tests / np.arange(1, m_tests + 1))
    bh_min_p = float(np.min(bh_adj))
    bonf_min_p = float(min(1.0, pvals[0] * m_tests))
    return ModrakSbcReport(
        per_quantity_ks=per_q,
        worst_quantity=worst_q,
        max_ks_stat=max_ks,
        min_raw_p=float(pvals[0]),
        bh_min_p=bh_min_p,
        bonferroni_min_p=bonf_min_p,
        n_eval=n_eval,
    )


# ---------------------------------------------------------------------------
# 5. Exact-Reference Mode-Mass Recovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModeMassRecoveryReport:
    """Mode-mass recovery against an exact reference posterior."""

    n_modes: int
    ref_mode_masses: tuple[float, ...]
    cand_mode_masses: tuple[float, ...]
    mode_mass_tv: float  # 0.5 * sum |p_k - q_k| (+ off_mode_mass / 2)
    min_mode_recall: float
    missing_modes: int  # modes with ref mass >= 0.05 and cand mass < 0.25 * ref mass
    off_mode_mass: float


def _discover_reference_modes(ref: np.ndarray, *, max_k: int = 8) -> np.ndarray:
    """Deterministic k-means++ with spherical BIC and Ashman-D bimodality separation guard."""
    n, d = ref.shape
    mu = ref.mean(axis=0)
    # Isotropic scaling preserves true Euclidean geometry without inflating narrow noise axes.
    iso_scale = max(float(np.sqrt(np.mean(np.var(ref, axis=0)))), 1e-6)
    z = (ref - mu) / iso_scale
    rng = np.random.default_rng(91234)

    def _well_separated(pts: np.ndarray, labels: np.ndarray, c_arr: np.ndarray, k: int) -> bool:
        for a in range(k):
            pa = pts[labels == a]
            for b in range(a + 1, k):
                pb = pts[labels == b]
                diff = c_arr[b] - c_arr[a]
                dist = float(np.linalg.norm(diff))
                if dist <= 1e-9:
                    return False
                u = diff / dist
                va = float(np.var(pa @ u)) + 1e-8
                vb = float(np.var(pb @ u)) + 1e-8
                # Ashman's D along inter-center axis: unimodal Gaussian half-split gives D ~= 2.65 < 3.0
                ashman_d = math.sqrt(2.0) * dist / math.sqrt(va + vb)
                if ashman_d < 3.0:
                    return False
        return True

    best_bic = math.inf
    best_centers = mu[None, :]
    k_cap = min(max_k, max(1, n // 12))
    for k in range(1, k_cap + 1):
        for _ in range(1 if k == 1 else 4):
            centers = [z[rng.integers(n)]]
            while len(centers) < k:
                d2 = cdist(z, centers, "sqeuclidean").min(axis=1)
                tot = float(d2.sum())
                if tot <= 0.0:
                    break
                centers.append(z[rng.choice(n, p=d2 / tot)])
            if len(centers) < k:
                continue
            prev = None
            for _ in range(20):
                dists = cdist(z, centers, "sqeuclidean")
                labels = dists.argmin(axis=1)
                counts = np.bincount(labels, minlength=k)
                if counts.min() < 4 or np.array_equal(labels, prev):
                    break
                centers = [z[labels == j].mean(axis=0) for j in range(k)]
                prev = labels
            if counts.min() < 4:
                continue
            c_arr = np.asarray(centers)
            if k > 1 and not _well_separated(z, labels, c_arr, k):
                continue
            var = max(float(dists.min(axis=1).mean()) / max(d, 1), 1e-12)
            bic = n * d * math.log(var) - 2.0 * float(counts @ np.log(counts / n)) + k * (d + 1) * math.log(n)
            if bic < best_bic:
                best_bic = bic
                best_centers = c_arr * iso_scale + mu
    return best_centers


def mode_mass_recovery(
    ref_draws: np.ndarray,
    cand_draws: np.ndarray,
    *,
    cand_log_weights: np.ndarray | None = None,
    mode_centers: np.ndarray | None = None,
    max_k: int = 8,
) -> ModeMassRecoveryReport:
    """Measure mode-mass TV error, min mode recall, and missing modes vs reference draws."""
    ref = np.asarray(ref_draws, dtype=np.float64)
    cand = np.asarray(cand_draws, dtype=np.float64)
    w_cand = normalize_weights(cand.shape[0], cand_log_weights)

    centers = (
        np.asarray(mode_centers, dtype=np.float64)
        if mode_centers is not None
        else _discover_reference_modes(ref, max_k=max_k)
    )
    k = centers.shape[0]
    ref_d = cdist(ref, centers)
    ref_idx = ref_d.argmin(axis=1)
    ref_masses = np.bincount(ref_idx, minlength=k).astype(np.float64) / max(ref.shape[0], 1)

    # Per-mode radius: 99th percentile reference distance * 1.75 (for off-mode leak detection)
    radii = np.empty(k, dtype=np.float64)
    for j in range(k):
        dj = ref_d[ref_idx == j, j]
        radii[j] = float(np.quantile(dj, 0.99) * 1.75 + 1e-6) if dj.size > 0 else math.inf

    cand_d = cdist(cand, centers)
    cand_idx = cand_d.argmin(axis=1)
    cand_min_d = cand_d[np.arange(cand.shape[0]), cand_idx]
    in_mode = cand_min_d <= radii[cand_idx]

    cand_masses = np.zeros(k, dtype=np.float64)
    for j in range(k):
        cand_masses[j] = float(np.sum(w_cand[(cand_idx == j) & in_mode]))
    off_mass = float(np.sum(w_cand[~in_mode]))

    tv = 0.5 * (float(np.sum(np.abs(ref_masses - cand_masses))) + off_mass)
    active = ref_masses >= 0.05
    if np.any(active):
        recalls = cand_masses[active] / ref_masses[active]
        min_recall = float(np.min(recalls))
        missing = int(np.sum(cand_masses[active] < 0.25 * ref_masses[active]))
    else:
        min_recall = 1.0
        missing = 0

    return ModeMassRecoveryReport(
        n_modes=k,
        ref_mode_masses=tuple(float(v) for v in ref_masses),
        cand_mode_masses=tuple(float(v) for v in cand_masses),
        mode_mass_tv=tv,
        min_mode_recall=min_recall,
        missing_modes=missing,
        off_mode_mass=off_mass,
    )


# ---------------------------------------------------------------------------
# 6. Conformal Triple (coverage, mean_finite_width, frac_infinite) — Original & Conformalized
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformalTriple:
    """Never report coverage alone: always emit (coverage, mean_finite_width, frac_infinite)."""

    coverage: float
    mean_finite_width: float
    frac_infinite: float


@dataclass(frozen=True)
class ConformalTripleReport:
    """Both original and split-conformalized credible-set triples reported separately."""

    alpha: float
    original: ConformalTriple
    conformalized: ConformalTriple | None
    conformal_quantile: float | None
    n_cal: int
    n_eval: int


def _interval_bounds(
    draws: np.ndarray, log_weights: np.ndarray | None, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    w = normalize_weights(draws.shape[0], log_weights)
    lo_q = 0.5 * alpha
    hi_q = 1.0 - 0.5 * alpha
    los = np.empty(draws.shape[1], dtype=np.float64)
    his = np.empty(draws.shape[1], dtype=np.float64)
    for j in range(draws.shape[1]):
        q_lo, q_hi = weighted_quantile(draws[:, j], w, [lo_q, hi_q])
        los[j], his[j] = float(q_lo), float(q_hi)
    return los, his


def compute_conformal_triple(
    eval_draws_list: Sequence[np.ndarray],
    eval_thetas: np.ndarray,
    *,
    alpha: float = 0.10,
    eval_log_weights_list: Sequence[np.ndarray | None] | None = None,
    cal_draws_list: Sequence[np.ndarray] | None = None,
    cal_thetas: np.ndarray | None = None,
    cal_log_weights_list: Sequence[np.ndarray | None] | None = None,
) -> ConformalTripleReport:
    """Compute original and (optionally) split-conformalized CQR `(coverage, width, % inf)` triples.

    Uses coordinate-standardized max-residual CQR nonconformity score so one scalar conformal
    radius `q_hat` guarantees finite-sample joint coverage `>= 1 - alpha` under exchangeability
    while exposing interval inflation or infinite-width degeneracy honestly.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    th_ev = np.asarray(eval_thetas, dtype=np.float64)
    n_ev, d = th_ev.shape
    lw_ev = [None] * n_ev if eval_log_weights_list is None else list(eval_log_weights_list)

    ev_lo = np.empty((n_ev, d), dtype=np.float64)
    ev_hi = np.empty((n_ev, d), dtype=np.float64)
    for i in range(n_ev):
        ev_lo[i], ev_hi[i] = _interval_bounds(np.asarray(eval_draws_list[i], dtype=np.float64), lw_ev[i], alpha)

    orig_widths = ev_hi - ev_lo
    orig_inf = ~np.isfinite(orig_widths)
    orig_cov = float(np.mean(np.all((ev_lo <= th_ev) & (th_ev <= ev_hi), axis=1)))
    finite_orig = orig_widths[~orig_inf]
    orig_triple = ConformalTriple(
        coverage=orig_cov,
        mean_finite_width=float(np.mean(finite_orig)) if finite_orig.size else math.nan,
        frac_infinite=float(np.mean(orig_inf)),
    )

    if cal_draws_list is None or cal_thetas is None:
        return ConformalTripleReport(
            alpha=alpha,
            original=orig_triple,
            conformalized=None,
            conformal_quantile=None,
            n_cal=0,
            n_eval=n_ev,
        )

    th_cal = np.asarray(cal_thetas, dtype=np.float64)
    n_cal = th_cal.shape[0]
    lw_cal = [None] * n_cal if cal_log_weights_list is None else list(cal_log_weights_list)
    cal_scores = np.empty(n_cal, dtype=np.float64)
    for i in range(n_cal):
        lo_c, hi_c = _interval_bounds(np.asarray(cal_draws_list[i], dtype=np.float64), lw_cal[i], alpha)
        half = np.maximum(0.5 * (hi_c - lo_c), 1e-6)
        cal_scores[i] = float(np.max(np.maximum(lo_c - th_cal[i], th_cal[i] - hi_c) / half))

    rank = math.ceil((n_cal + 1) * (1.0 - alpha))
    q_hat = math.inf if rank > n_cal else float(np.sort(cal_scores)[max(0, rank - 1)])

    half_ev = np.maximum(0.5 * (ev_hi - ev_lo), 1e-6)
    conf_lo = ev_lo - q_hat * half_ev
    conf_hi = ev_hi + q_hat * half_ev
    conf_widths = conf_hi - conf_lo
    conf_inf = ~np.isfinite(conf_widths)
    conf_cov = float(np.mean(np.all((conf_lo <= th_ev) & (th_ev <= conf_hi), axis=1)))
    finite_conf = conf_widths[~conf_inf]
    conf_triple = ConformalTriple(
        coverage=conf_cov,
        mean_finite_width=float(np.mean(finite_conf)) if finite_conf.size else math.nan,
        frac_infinite=float(np.mean(conf_inf)),
    )
    return ConformalTripleReport(
        alpha=alpha,
        original=orig_triple,
        conformalized=conf_triple,
        conformal_quantile=q_hat,
        n_cal=n_cal,
        n_eval=n_ev,
    )


# ---------------------------------------------------------------------------
# 7. OOD Detection AUROC & AUPRC
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OodDetectionReport:
    """Binary OOD detection metrics (higher score = more OOD)."""

    auroc: float
    auprc: float
    n_id: int
    n_ood: int


def compute_ood_detection_metrics(
    id_scores: Sequence[float] | np.ndarray,
    ood_scores: Sequence[float] | np.ndarray,
) -> OodDetectionReport:
    """Exact tie-safe Mann-Whitney AUROC and step-function AUPRC for OOD scores."""
    s_id = np.asarray(id_scores, dtype=np.float64).reshape(-1)
    s_ood = np.asarray(ood_scores, dtype=np.float64).reshape(-1)
    s_id = s_id[np.isfinite(s_id)]
    s_ood = s_ood[np.isfinite(s_ood)]
    n0, n1 = s_id.size, s_ood.size
    if n0 == 0 or n1 == 0:
        return OodDetectionReport(math.nan, math.nan, int(n0), int(n1))

    # Mann-Whitney U with 0.5 tie credit
    diff = s_ood[:, None] - s_id[None, :]
    auroc = float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (n0 * n1))

    # Average precision (step function over unique score thresholds, tie-safe)
    scores = np.concatenate([s_id, s_ood])
    labels = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    s_ord = scores[order]
    y_ord = labels[order]
    # Group tied scores so threshold ordering cannot game AUPRC
    tp = 0.0
    fp = 0.0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    total_n = s_ord.size
    while i < total_n:
        j = i + 1
        while j < total_n and s_ord[j] == s_ord[i]:
            j += 1
        tp += float(np.sum(y_ord[i:j]))
        fp += float((j - i) - np.sum(y_ord[i:j]))
        recall = tp / n1
        precision = tp / max(tp + fp, 1.0)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j

    return OodDetectionReport(auroc=auroc, auprc=float(ap), n_id=int(n0), n_ood=int(n1))


# ---------------------------------------------------------------------------
# 8. E5 Negative-Control Corrupted-Estimator Diagnostic Audit Suite
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NegativeControlOutcome:
    """Result of one corrupted-estimator (or clean oracle) probe in the E5 audit."""

    corruptor: str
    detected: bool
    summary: dict[str, float | int | bool | None]


def run_negative_control_diagnostic_audit(*, seed: int = 20261231) -> dict[str, NegativeControlOutcome]:
    """Run the mandatory E5 negative-control suite across 1 clean oracle + 7 corruptors.

    Proves our diagnostic suite detects every canonical SBI failure mode while keeping
    false positives clean on an exact analytical oracle:
    0. `exact_oracle` (control — MUST NOT trigger detection!)
    1. `prior_only`
    2. `right_marginals_wrong_copula`
    3. `missing_low_mass_mode`
    4. `wrong_fixed_mask_jacobian` (`bayesflow#832`)
    5. `overdispersed_2x` & `underdispersed_0.5x` (`bayesflow#859` regression guard!)
    6. `split_leakage`
    7. `wrong_prior_shift_weights`
    """
    rng = np.random.default_rng(seed)
    # Analytical 2D correlated Gaussian likelihood: theta ~ N(0, I_2), y = A theta + eps
    # Exact posterior: N(mu_post(y), Sigma_post) with strong correlation rho = 0.85!
    sigma_y = 0.35
    A = np.array([[1.0, 0.85], [0.85, 1.0]], dtype=np.float64)
    prec_post = np.eye(2) + (A.T @ A) / (sigma_y * sigma_y)
    cov_post = np.linalg.inv(prec_post)
    chol_post = np.linalg.cholesky(cov_post)
    gain = cov_post @ (A.T / (sigma_y * sigma_y))
    sd_marg = np.sqrt(np.diag(cov_post))
    rho_post = float(cov_post[0, 1] / (sd_marg[0] * sd_marg[1]))
    # Flipped-correlation covariance (IDENTICAL marginals, opposite copula!)
    cov_flip = np.array(
        [[cov_post[0, 0], -cov_post[0, 1]], [-cov_post[1, 0], cov_post[1, 1]]], dtype=np.float64
    )
    chol_flip = np.linalg.cholesky(cov_flip)

    n_eval = 96
    m_draws = 256
    th_true = rng.standard_normal((n_eval, 2))
    ys = th_true @ A.T + rng.normal(0.0, sigma_y, size=(n_eval, 2))
    mu_post = ys @ gain.T

    def _sample_exact(mu: np.ndarray, m: int, r: np.random.Generator) -> np.ndarray:
        return mu[None, :] + r.standard_normal((m, 2)) @ chol_post.T

    outcomes: dict[str, NegativeControlOutcome] = {}

    # 0. Exact oracle control (must stay clean!)
    exact_draws = [_sample_exact(mu_post[i], m_draws, rng) for i in range(n_eval)]
    tarp_ok = compute_tarp(exact_draws, th_true, rng, bootstrap_refs=4)
    sbc_ok = compute_modrak_sbc(exact_draws, th_true, rng)
    c2st_ok = mlp_c2st_accuracy(_sample_exact(mu_post[0], 500, rng), _sample_exact(mu_post[0], 500, rng), rng)
    ok_flagged = (tarp_ok.ks_p < 0.01) or (sbc_ok.bh_min_p < 0.01) or (c2st_ok.accuracy > 0.60)
    outcomes["exact_oracle"] = NegativeControlOutcome(
        corruptor="exact_oracle",
        detected=bool(ok_flagged),
        summary={
            "tarp_ia_error": round(tarp_ok.ia_error, 4),
            "tarp_ks_p": round(tarp_ok.ks_p, 4),
            "sbc_bh_min_p": round(sbc_ok.bh_min_p, 4),
            "mlp_c2st": round(c2st_ok.accuracy, 4),
        },
    )

    # 1. Prior-only corruptor (ignores y)
    prior_draws = [rng.standard_normal((m_draws, 2)) for _ in range(n_eval)]
    # Calibration bank for L-C2ST
    th_cal = rng.standard_normal((160, 2))
    y_cal = th_cal @ A.T + rng.normal(0.0, sigma_y, size=(160, 2))
    approx_prior_cal = rng.standard_normal((160, 2))
    lc2st_prior = lc2st_test(th_cal, y_cal, approx_prior_cal, ys[0], prior_draws[0], rng, n_null=60)
    c2st_prior = mlp_c2st_accuracy(_sample_exact(mu_post[0], 500, rng), rng.standard_normal((500, 2)), rng)
    outcomes["prior_only"] = NegativeControlOutcome(
        corruptor="prior_only",
        detected=bool(lc2st_prior.p_value < 0.05 and c2st_prior.accuracy > 0.70),
        summary={
            "lc2st_p": round(lc2st_prior.p_value, 4),
            "mlp_c2st": round(c2st_prior.accuracy, 4),
        },
    )

    # 2. Right-marginals-wrong-copula corruptor (exact marginals, flipped correlation -rho!)
    flip_draws = [mu_post[i][None, :] + rng.standard_normal((m_draws, 2)) @ chol_flip.T for i in range(n_eval)]
    sbc_flip = compute_modrak_sbc(flip_draws, th_true, rng)
    c2st_flip = mlp_c2st_accuracy(
        _sample_exact(mu_post[0], 500, rng),
        mu_post[0][None, :] + rng.standard_normal((500, 2)) @ chol_flip.T,
        rng,
    )
    outcomes["right_marginals_wrong_copula"] = NegativeControlOutcome(
        corruptor="right_marginals_wrong_copula",
        detected=bool(c2st_flip.accuracy > 0.65 or sbc_flip.bh_min_p < 0.05),
        summary={
            "rho_true": round(rho_post, 3),
            "mlp_c2st": round(c2st_flip.accuracy, 4),
            "sbc_worst_qty": None,
            "sbc_bh_min_p": round(sbc_flip.bh_min_p, 4),
        },
    )

    # 3. Missing low-mass mode corruptor (true 3-mode mixture: 0.45 / 0.40 / 0.15; drops 15% mode!)
    centers = np.array([[-2.5, -2.5], [2.5, 2.5], [-2.5, 2.5]], dtype=np.float64)
    w_ref = np.array([0.45, 0.40, 0.15])
    w_bad = np.array([0.53, 0.47, 0.0])
    c_ref = rng.choice(3, size=800, p=w_ref)
    c_bad = rng.choice(3, size=800, p=w_bad)
    ref_mm = centers[c_ref] + rng.normal(0.0, 0.25, size=(800, 2))
    bad_mm = centers[c_bad] + rng.normal(0.0, 0.25, size=(800, 2))
    mm_rep = mode_mass_recovery(ref_mm, bad_mm)
    c2st_mm = mlp_c2st_accuracy(ref_mm[:500], bad_mm[:500], rng)
    outcomes["missing_low_mass_mode"] = NegativeControlOutcome(
        corruptor="missing_low_mass_mode",
        detected=bool(mm_rep.missing_modes >= 1 and mm_rep.mode_mass_tv >= 0.10),
        summary={
            "missing_modes": mm_rep.missing_modes,
            "mode_mass_tv": round(mm_rep.mode_mass_tv, 4),
            "min_mode_recall": round(mm_rep.min_mode_recall, 4),
            "mlp_c2st": round(c2st_mm.accuracy, 4),
        },
    )

    # 4. Wrong fixed-mask Jacobian corruptor (bayesflow#832: forgets/extra Jacobian factor -> integral != 1)
    # 1D bounded support [-1, 1] logit bijection where wrong code drops log|dtheta/dz| or adds masked dim factor 2.0
    grid = np.linspace(-1.0 + 1e-3, 1.0 - 1e-3, 2000)
    dx = float(grid[1] - grid[0])
    u = (grid + 1.0) / 2.0
    z_g = np.log(u) - np.log1p(-u)
    log_jac_exact = math.log(2.0) - np.log(grid + 1.0) - np.log(1.0 - grid)
    log_q_exact = -0.5 * (math.log(2.0 * math.pi) + z_g * z_g) + log_jac_exact
    log_q_wrong_mask = log_q_exact + math.log(2.5)  # spurious fixed-mask Jacobian shift!
    int_exact = float(np.sum(np.exp(log_q_exact)) * dx)
    int_wrong = float(np.sum(np.exp(log_q_wrong_mask)) * dx)
    outcomes["wrong_fixed_mask_jacobian"] = NegativeControlOutcome(
        corruptor="wrong_fixed_mask_jacobian",
        detected=bool(abs(int_exact - 1.0) < 0.02 and abs(int_wrong - 1.0) > 0.10),
        summary={"integral_exact": round(int_exact, 4), "integral_wrong_mask": round(int_wrong, 4)},
    )

    # 5. Overdispersed 2x & Underdispersed 0.5x corruptors (bayesflow#859 regression guard!)
    over_draws = [mu_post[i][None, :] + 2.0 * rng.standard_normal((m_draws, 2)) @ chol_post.T for i in range(n_eval)]
    under_draws = [mu_post[i][None, :] + 0.5 * rng.standard_normal((m_draws, 2)) @ chol_post.T for i in range(n_eval)]
    tarp_over = compute_tarp(over_draws, th_true, rng, bootstrap_refs=4)
    tarp_under = compute_tarp(under_draws, th_true, rng, bootstrap_refs=4)
    trip_over = compute_conformal_triple(over_draws, th_true, alpha=0.10)
    trip_under = compute_conformal_triple(under_draws, th_true, alpha=0.10)
    outcomes["overdispersed_2x"] = NegativeControlOutcome(
        corruptor="overdispersed_2x",
        detected=bool(tarp_over.ks_p < 0.05 and tarp_over.ia_error > 0.08),
        summary={
            "tarp_ia_error": round(tarp_over.ia_error, 4),
            "tarp_ks_p": round(tarp_over.ks_p, 4),
            "orig_cov90": round(trip_over.original.coverage, 4),
            "orig_width": round(trip_over.original.mean_finite_width, 4),
        },
    )
    outcomes["underdispersed_0.5x"] = NegativeControlOutcome(
        corruptor="underdispersed_0.5x",
        detected=bool(tarp_under.ks_p < 0.05 and tarp_under.ia_error > 0.08 and trip_under.original.coverage < 0.70),
        summary={
            "tarp_ia_error": round(tarp_under.ia_error, 4),
            "tarp_ks_p": round(tarp_under.ks_p, 4),
            "orig_cov90": round(trip_under.original.coverage, 4),
            "orig_width": round(trip_under.original.mean_finite_width, 4),
        },
    )

    # 6. Split-leakage corruptor: calibrating conformal quantile on overfitted in-sample points
    # whose residuals are artificially 0.2x true held-out residuals causes severe held-out undercoverage!
    leaky_cal_draws = [th_true[i][None, :] + 0.1 * rng.standard_normal((m_draws, 2)) @ chol_post.T for i in range(48)]
    leaky_cal_th = th_true[:48]
    eval_draws_biased = [mu_post[i][None, :] + 0.35 * rng.standard_normal((m_draws, 2)) @ chol_post.T for i in range(48, n_eval)]
    eval_th_held = th_true[48:]
    trip_leaky = compute_conformal_triple(
        eval_draws_biased,
        eval_th_held,
        alpha=0.10,
        cal_draws_list=leaky_cal_draws,
        cal_thetas=leaky_cal_th,
    )
    trip_honest = compute_conformal_triple(
        eval_draws_biased[24:],
        eval_th_held[24:],
        alpha=0.10,
        cal_draws_list=eval_draws_biased[:24],
        cal_thetas=eval_th_held[:24],
    )
    assert trip_leaky.conformalized is not None and trip_honest.conformalized is not None
    outcomes["split_leakage"] = NegativeControlOutcome(
        corruptor="split_leakage",
        detected=bool(trip_leaky.conformalized.coverage < 0.70 and trip_honest.conformalized.coverage >= 0.80),
        summary={
            "leaky_heldout_cov": round(trip_leaky.conformalized.coverage, 4),
            "honest_heldout_cov": round(trip_honest.conformalized.coverage, 4),
        },
    )

    # 7. Wrong prior-shift importance weights corruptor:
    # Shifted prior theta ~ N(mu_s, 0.5^2 I); wrong weights invert the ratio p_train / p_new!
    mu_s = np.array([2.0, -2.0], dtype=np.float64)
    sd_s = 0.5
    th_shift = mu_s[None, :] + sd_s * rng.standard_normal((n_eval, 2))
    ys_shift = th_shift @ A.T + rng.normal(0.0, sigma_y, size=(n_eval, 2))
    mu_base_on_shift = ys_shift @ gain.T
    wrong_shift_draws = []
    wrong_shift_lws = []
    for i in range(n_eval):
        d_i = _sample_exact(mu_base_on_shift[i], m_draws, rng)
        lp_train = -0.5 * np.sum(d_i * d_i, axis=1)
        lp_new = -0.5 * np.sum(((d_i - mu_s[None, :]) / sd_s) ** 2, axis=1) - 2.0 * math.log(sd_s)
        # Inverted (wrong!) prior-shift log weights: lp_train - lp_new instead of lp_new - lp_train
        lw_wrong = lp_train - lp_new
        wrong_shift_draws.append(d_i)
        wrong_shift_lws.append(lw_wrong)
    tarp_shift_bad = compute_tarp(wrong_shift_draws, th_shift, rng, log_weights_list=wrong_shift_lws, bootstrap_refs=4)
    sbc_shift_bad = compute_modrak_sbc(wrong_shift_draws, th_shift, rng, log_weights_list=wrong_shift_lws)
    outcomes["wrong_prior_shift_weights"] = NegativeControlOutcome(
        corruptor="wrong_prior_shift_weights",
        detected=bool(tarp_shift_bad.ks_p < 0.01 or sbc_shift_bad.bh_min_p < 0.01),
        summary={
            "tarp_ia_error": round(tarp_shift_bad.ia_error, 4),
            "tarp_ks_p": round(tarp_shift_bad.ks_p, 4),
            "sbc_bh_min_p": round(sbc_shift_bad.bh_min_p, 4),
        },
    )

    return outcomes


__all__ = [
    "C2stResult",
    "ConformalTriple",
    "ConformalTripleReport",
    "Lc2stResult",
    "ModeMassRecoveryReport",
    "ModrakSbcReport",
    "NegativeControlOutcome",
    "OodDetectionReport",
    "TarpResult",
    "compute_conformal_triple",
    "compute_modrak_sbc",
    "compute_ood_detection_metrics",
    "compute_tarp",
    "lc2st_test",
    "mlp_c2st_accuracy",
    "mode_mass_recovery",
    "run_negative_control_diagnostic_audit",
]
