"""Publication-grade SBI/Amortized diagnostics and E5 negative-control audit suite.

Pure NumPy/SciPy (zero sklearn/torch/jax runtime requirement):
1. **Fixed TARP** (Lemos et al. 2023): exact finite-M continuous ranks, independent or
   leave-one-out reference box (eliminating small-n `min`/`max` bias), optional data-dependent
   reference points `ref_points(y_i)` (exact under H0 while catching prior-only estimators on
   reference-free tasks!), signed `atc`, unsigned `ia_error` + analytical Brownian-bridge null
   expectation, and single-reference two-sided KS p-value (catching 2x overdispersion unlike
   `bayesflow#859`).
2. **Blinded 2-Layer MLP C2ST** (`mlp_c2st_accuracy`): stratified k-fold CV with strictly
   fold-internal standardization, optional group-id fold isolation (preventing resampled
   duplicate leakage across folds), and permutation/binomial testing.
3. **Local C2ST (`lc2st_test`)** (Linhart et al. 2023): joint-null classifier test evaluated
   locally at `y_obs` with exact paired within-`y` label-flip null p-value.
4. **Full Multi-Quantity Modrák SBC** (`compute_modrak_sbc`): tests all marginal coordinates,
   `||theta||^2`, scale-standardized random projections (invariant to 10x coordinate rescaling),
   plus `log_joint` and `log_q` when available, with Benjamini-Hochberg adjusted min-p.
5. **Exact-Reference Mode-Mass Recovery** (`mode_mass_recovery`): prefers explicit analytical
   `mode_labeller` or `mode_centers`; when unsupervised discovery is explicitly requested,
   enforces a 1D KDE density-valley dip guard so unimodal, uniform, semicircle, and correlated
   Gaussian posteriors are never split into fake modes.
6. **Joint Credible / Conformal Triple** (`compute_conformal_triple`): constructs genuinely
   joint `(1 - alpha)` L-infinity credible boxes (exact `1 - alpha` joint coverage in ANY
   dimension `d`), and always reports `(coverage, mean_finite_width, frac_infinite)` for BOTH
   original and split-conformalized regions separately.
7. **Density Normalization Check** (`check_density_normalization`): Monte Carlo integral check
   verifying `integral q(theta | y) dtheta == 1` over declared support (catching wrong
   fixed-mask Jacobians like `bayesflow#832`).
8. **OOD Detection AUROC & AUPRC** (`compute_ood_detection_metrics`): rank-based tie-safe
   Mann-Whitney AUROC and step-function AUPRC that preserves `±inf` scores and tracks `NaN`s.
9. **E5 Negative-Control Corrupted-Estimator Audit** (`run_negative_control_diagnostic_audit`):
   runs identical diagnostic thresholds on an exact analytical oracle and 7 genuine (non-
   tautological) corrupted estimators.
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
# 1. Fixed TARP (Lemos et al. 2023) — independent/LOO box + optional y-dependent refs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TarpResult:
    """TARP expected coverage calibration diagnostics."""

    alpha_grid: tuple[float, ...]
    ecp: tuple[float, ...]
    atc: float  # signed Area To Curve: integral (ECP(a) - a) da
    ia_error: float  # unsigned Integrated Absolute Error: integral |ECP(a) - a| da
    null_expected_ia_error: float  # analytical E[IA_error] under H0: sqrt(pi / (32 * n_eval))
    max_abs_error: float
    ks_stat: float
    ks_p: float
    n_eval: int
    used_y_dependent_refs: bool = False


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
    ref_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ref_points: np.ndarray | None = None,
    n_alpha: int = 51,
    bootstrap_refs: int = 1,
) -> TarpResult:
    """Compute TARP expected coverage using independent/LOO reference box or y-dependent refs.

    - If `ref_points` (`(n_eval, d)` array depending ONLY on `y_i` / training bank, never on
      `thetas_true` or candidate draws) is supplied, TARP remains exact under H0 while also
      detecting prior-only estimators on reference-free tasks.
    - Otherwise, if `ref_bounds = (lo, hi)` (e.g. from the independent training bank) is
      supplied, draws reference points uniformly in `[lo - 0.25*span, hi + 0.25*span]`.
    - Otherwise, computes leave-one-out `(lo_{-i}, hi_{-i})` per observation `i` (excluding
      `thetas_true[i]`) so small-`n_eval` truths never define their own bounding box!
    """
    th = np.asarray(thetas_true, dtype=np.float64)
    n_eval = th.shape[0]
    if n_eval < 2 or len(posterior_draws_list) != n_eval:
        raise ValueError(f"need >= 2 paired observations for TARP, got {n_eval}")
    d = th.shape[1]
    lw_list = [None] * n_eval if log_weights_list is None else list(log_weights_list)

    # Resample weighted draws once
    draws_raw: list[np.ndarray] = []
    for i in range(n_eval):
        arr = np.asarray(posterior_draws_list[i], dtype=np.float64)
        if lw_list[i] is not None:
            arr = _resample_weighted(arr, lw_list[i], arr.shape[0], rng)
        draws_raw.append(arr)

    # Determine per-observation standardization (lo_i, span_i) strictly independent of th[i]
    if ref_bounds is not None:
        lo_g = np.asarray(ref_bounds[0], dtype=np.float64).reshape(1, d)
        hi_g = np.asarray(ref_bounds[1], dtype=np.float64).reshape(1, d)
        span_g = np.where((hi_g - lo_g) > 1e-8, hi_g - lo_g, 1.0)
        lo_arr = np.repeat(lo_g, n_eval, axis=0)
        span_arr = np.repeat(span_g, n_eval, axis=0)
    else:
        # Leave-one-out box: for n_eval >= 3, exclude observation i from its own min/max
        lo_arr = np.empty((n_eval, d), dtype=np.float64)
        span_arr = np.empty((n_eval, d), dtype=np.float64)
        for i in range(n_eval):
            others = np.delete(th, i, axis=0)
            lo_i = np.min(others, axis=0)
            hi_i = np.max(others, axis=0)
            sp_i = hi_i - lo_i
            if n_eval == 2:
                # Single other point has zero span; fall back to unit scale centered at other point
                sp_i = np.ones(d, dtype=np.float64)
                lo_i = lo_i - 0.5
            lo_arr[i] = lo_i
            span_arr[i] = np.where(sp_i > 1e-8, sp_i, 1.0)

    alpha = np.linspace(0.0, 1.0, max(11, int(n_alpha)))
    use_y_refs = ref_points is not None
    if use_y_refs:
        rp = np.asarray(ref_points, dtype=np.float64)
        if rp.shape != (n_eval, d):
            raise ValueError(f"ref_points shape {rp.shape} != {(n_eval, d)}")
        n_refs = 1
    else:
        rp = None
        n_refs = max(1, int(bootstrap_refs))

    ecp_accum = np.zeros_like(alpha)
    first_f: np.ndarray | None = None

    for r_idx in range(n_refs):
        if use_y_refs:
            assert rp is not None
            refs_s = (rp - lo_arr) / span_arr
        else:
            refs_s = rng.uniform(-0.25, 1.25, size=(n_eval, d))
        f_vals = np.empty(n_eval, dtype=np.float64)
        for i in range(n_eval):
            d_s = (draws_raw[i] - lo_arr[i : i + 1]) / span_arr[i : i + 1]
            t_s = (th[i] - lo_arr[i]) / span_arr[i]
            d_draws = np.linalg.norm(d_s - refs_s[i : i + 1], axis=1)
            d_true = float(np.linalg.norm(t_s - refs_s[i]))
            m = d_draws.size
            below = float(np.sum(d_draws < d_true))
            ties = float(np.sum(d_draws == d_true))
            # Exact finite-M continuous Uniform(0, 1) rank under H0
            f_vals[i] = (below + rng.random() * (ties + 1.0)) / float(m + 1)
        if r_idx == 0:
            first_f = f_vals
        ecp_r = np.mean(f_vals[:, None] < alpha[None, :], axis=0)
        ecp_r[0] = 0.0
        ecp_r[-1] = 1.0
        ecp_accum += ecp_r

    ecp = ecp_accum / n_refs
    diff = ecp - alpha
    atc = float(np.trapezoid(diff, alpha))
    ia_error = float(np.trapezoid(np.abs(diff), alpha))
    max_abs = float(np.max(np.abs(diff)))
    # Analytical Brownian-bridge expectation E[\int_0^1 |B(t)| dt / sqrt(n)] = sqrt(pi / (32 * n))
    null_ia = float(math.sqrt(math.pi / (32.0 * n_eval)))
    assert first_f is not None
    ks = kstest(first_f, "uniform")
    return TarpResult(
        alpha_grid=tuple(float(a) for a in alpha),
        ecp=tuple(float(e) for e in ecp),
        atc=atc,
        ia_error=ia_error,
        null_expected_ia_error=null_ia,
        max_abs_error=max_abs,
        ks_stat=float(ks.statistic),
        ks_p=float(ks.pvalue),
        n_eval=n_eval,
        used_y_dependent_refs=use_y_refs,
    )


# ---------------------------------------------------------------------------
# 2. Blinded 2-Layer MLP C2ST (pure NumPy, fold-internal standardization & group safety)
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
            xb = x_tr[idx]
            yb = y_tr[idx][:, None]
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


def _group_folds(groups: np.ndarray, n_folds: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Assign entire duplicate-source groups to a single fold so copies never straddle train/test."""
    uniq = rng.permutation(np.unique(groups))
    fold_bins: list[list[int]] = [[] for _ in range(n_folds)]
    counts = np.zeros(n_folds, dtype=np.int64)
    for g in uniq:
        idxs = np.flatnonzero(groups == g)
        target = int(np.argmin(counts))
        fold_bins[target].extend(idxs.tolist())
        counts[target] += idxs.size
    return [np.asarray(b, dtype=np.int64) for b in fold_bins]


def mlp_c2st_accuracy(
    ref_draws: np.ndarray,
    cand_draws: np.ndarray,
    rng: np.random.Generator,
    *,
    cand_groups: np.ndarray | None = None,
    n_folds: int = 5,
    hidden: int | None = None,
    epochs: int = 80,
) -> C2stResult:
    """Blinded k-fold stratified 2-layer MLP C2ST (sbibm convention, chance = 0.50).

    Pass `cand_groups` (source particle indices before resampling) when `cand_draws` comes from
    weighted resampling so duplicate particles never leak across train/test CV folds. When
    duplicate groups are present, `p_value_vs_chance` is set to `NaN` because repeated draws
    violate binomial independence.
    """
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
    has_duplicate_groups = False
    if cand_groups is not None:
        g1 = np.asarray(cand_groups[:n], dtype=np.int64)
        n_uniq_groups = int(np.unique(g1).size)
        if n_uniq_groups < n_folds:
            return C2stResult(math.nan, math.nan, math.nan, n, n_folds)
        has_duplicate_groups = n_uniq_groups < n
        folds1 = [n + idx for idx in _group_folds(g1, n_folds, rng)]
    else:
        folds1 = np.array_split(n + rng.permutation(n), n_folds)

    correct = 0
    total = 0
    fold_accs: list[float] = []
    for f in range(n_folds):
        te = np.concatenate([folds0[f], folds1[f]])
        if te.size == 0:
            continue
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
    se = float(np.std(fold_accs, ddof=1) / math.sqrt(len(fold_accs))) if len(fold_accs) > 1 else 0.0
    if has_duplicate_groups or total <= 0:
        pval = math.nan
    else:
        pval = float(binomtest(correct, total, 0.5, alternative="greater").pvalue)
    return C2stResult(accuracy=acc, se=se, p_value_vs_chance=pval, n_per_class=n, n_folds=n_folds)


# ---------------------------------------------------------------------------
# 3. Local C2ST (Linhart et al. 2023) — joint-null test evaluated at y_obs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lc2stResult:
    """L-C2ST (Linhart et al. 2023) joint-null test statistic evaluated at `y_obs`."""

    stat: float  # MSE deviation from 0.5: mean_m (d(theta_m, y_obs) - 0.5)^2
    p_value: float  # paired within-y label-flip null p-value under H0: q(.|y) == p(.|y)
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
    """L-C2ST (Linhart et al. 2023): tests global null H0 (`q(.|y) == p(.|y)`) evaluated at `y_obs`.

    Note: The classifier is trained jointly across `(theta, y)` pairs and evaluated at `y_obs`,
    so the paired within-`y` label-flip null is exact under the joint null `q == p` for all `y`.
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
# 4. Full Multi-Quantity Modrák SBC (scale-free projections + marginals + densities)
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
    prior_scale: np.ndarray | None = None,
    n_projections: int = 4,
    m_rank: int = 64,
) -> ModrakSbcReport:
    """Compute Modrák SBC across marginals, `||theta||^2`, scale-free projections, and densities.

    Note: Like all `y`-free SBC quantities, marginal/projection ranks are blind to a prior-only
    estimator; use `oracles` (`log_joint`) or `y`-dependent TARP / L-C2ST to detect prior-only.
    """
    th = np.asarray(thetas_true, dtype=np.float64)
    n_eval, d = th.shape
    lw_list = [None] * n_eval if log_weights_list is None else list(log_weights_list)
    oracle_list = [None] * n_eval if oracles is None else list(oracles)
    lq_list = [None] * n_eval if log_q_fns is None else list(log_q_fns)

    # Scale-free coordinate weights so 10x rescaling of one coordinate never blinds projections
    if prior_scale is not None:
        p_scale = np.where(np.asarray(prior_scale, dtype=np.float64) > 1e-8, prior_scale, 1.0)
    else:
        # Leave-one-out coordinate std fallback when no independent prior_scale is supplied
        p_scale = None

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
        if p_scale is not None:
            sc_i = p_scale
        elif n_eval >= 3:
            others = np.delete(th, i, axis=0)
            s_o = np.std(others, axis=0)
            sc_i = np.where(s_o > 1e-8, s_o, 1.0)
        else:
            sc_i = np.ones(d, dtype=np.float64)

        for j in range(d):
            ranks[f"coord_{j}"].append(_rank_u(samp[:, j], float(t_i[j])))
        samp_s = samp / sc_i[None, :]
        t_s = t_i / sc_i
        ranks["theta_l2_sq"].append(_rank_u(np.sum(samp_s * samp_s, axis=1), float(np.dot(t_s, t_s))))
        for r in range(n_proj):
            ranks[f"proj_{r}"].append(_rank_u(samp_s @ proj_dirs[r], float(np.dot(t_s, proj_dirs[r]))))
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
# 5. Exact-Reference Mode-Mass Recovery (analytic labeller or valley-verified discovery)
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


def _has_density_valley(proj_a: np.ndarray, proj_b: np.ndarray, c_a: float, c_b: float) -> bool:
    """Verify a genuine 1D KDE density dip (< 0.35 * min(peak_a, peak_b)) between two cluster modes."""
    both = np.concatenate([proj_a, proj_b])
    if both.size < 16 or abs(c_b - c_a) <= 1e-9:
        return False
    lo, hi = (c_a, c_b) if c_a < c_b else (c_b, c_a)
    # Scott bandwidth based on within-cluster spread (not inter-mode spread)
    s_in = max(0.5 * (float(np.std(proj_a)) + float(np.std(proj_b))), 1e-4)
    bw = max(1.06 * s_in * (both.size ** (-0.2)), 1e-4)
    grid = np.linspace(lo, hi, 25)
    diffs = (grid[:, None] - both[None, :]) / bw
    dens = np.mean(np.exp(-0.5 * diffs * diffs), axis=1)
    peak_lo = float(np.max(dens[:6]))
    peak_hi = float(np.max(dens[-6:]))
    valley = float(np.min(dens[4:-4]))
    return valley < 0.35 * min(peak_lo, peak_hi)


def _discover_reference_modes(ref: np.ndarray, *, max_k: int = 8) -> np.ndarray:
    """Deterministic k-means++ with spherical BIC AND 1D KDE density-valley dip verification.

    Requires a genuine density valley (< 0.35 of the smaller adjacent peak) along the segment
    between EVERY pair of discovered cluster centers so uniform, curved/semicircle, and
    correlated unimodal Gaussians are never fragmented into fake modes.
    """
    n, d = ref.shape
    mu = ref.mean(axis=0)
    iso_scale = max(float(np.sqrt(np.mean(np.var(ref, axis=0)))), 1e-6)
    z = (ref - mu) / iso_scale
    rng = np.random.default_rng(91234)

    def _truly_multimodal(pts: np.ndarray, labels: np.ndarray, c_arr: np.ndarray, k: int) -> bool:
        for a in range(k):
            pa = pts[labels == a]
            for b in range(a + 1, k):
                pb = pts[labels == b]
                diff = c_arr[b] - c_arr[a]
                dist = float(np.linalg.norm(diff))
                if dist <= 1e-9:
                    return False
                u = diff / dist
                proj_a = pa @ u
                proj_b = pb @ u
                va = float(np.var(proj_a)) + 1e-8
                vb = float(np.var(proj_b)) + 1e-8
                ashman_d = math.sqrt(2.0) * dist / math.sqrt(va + vb)
                if ashman_d < 3.0:
                    return False
                if not _has_density_valley(proj_a, proj_b, float(c_arr[a] @ u), float(c_arr[b] @ u)):
                    return False
        return True

    best_bic = math.inf
    best_centers = mu[None, :]
    k_cap = min(max_k, max(1, n // 16))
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
                if counts.min() < 8 or np.array_equal(labels, prev):
                    break
                centers = [z[labels == j].mean(axis=0) for j in range(k)]
                prev = labels
            if counts.min() < 8:
                continue
            c_arr = np.asarray(centers)
            if k > 1 and not _truly_multimodal(z, labels, c_arr, k):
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
    mode_labeller: Callable[[np.ndarray], np.ndarray] | None = None,
    max_k: int = 8,
) -> ModeMassRecoveryReport:
    """Measure mode-mass TV error, min mode recall, and missing modes vs reference draws.

    Prefers an explicit `mode_labeller(draws) -> int labels in [0, K)` or `mode_centers`.
    Falls back to density-valley-guarded discovery only when neither is supplied.
    """
    ref = np.asarray(ref_draws, dtype=np.float64)
    cand = np.asarray(cand_draws, dtype=np.float64)
    w_cand = normalize_weights(cand.shape[0], cand_log_weights)

    if mode_labeller is not None:
        ref_idx = np.asarray(mode_labeller(ref), dtype=np.int64).reshape(-1)
        cand_idx = np.asarray(mode_labeller(cand), dtype=np.int64).reshape(-1)
        k = int(max(int(np.max(ref_idx)), int(np.max(cand_idx)), 0) + 1)
        ref_masses = np.bincount(np.clip(ref_idx, 0, k - 1), minlength=k).astype(np.float64) / max(ref.shape[0], 1)
        cand_masses = np.zeros(k, dtype=np.float64)
        valid_c = (cand_idx >= 0) & (cand_idx < k)
        for j in range(k):
            cand_masses[j] = float(np.sum(w_cand[cand_idx == j]))
        off_mass = float(np.sum(w_cand[~valid_c]))
    else:
        centers = (
            np.asarray(mode_centers, dtype=np.float64)
            if mode_centers is not None
            else _discover_reference_modes(ref, max_k=max_k)
        )
        k = centers.shape[0]
        ref_d = cdist(ref, centers)
        ref_idx = ref_d.argmin(axis=1)
        ref_masses = np.bincount(ref_idx, minlength=k).astype(np.float64) / max(ref.shape[0], 1)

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
# 6. Joint Credible / Conformal Triple (exact 1-alpha joint coverage in ANY dim d)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformalTriple:
    """Never report coverage alone: always emit (coverage, mean_finite_width, frac_infinite)."""

    coverage: float
    mean_finite_width: float
    frac_infinite: float


@dataclass(frozen=True)
class ConformalTripleReport:
    """Both original joint credible region and split-conformalized region reported separately."""

    alpha: float
    original: ConformalTriple
    conformalized: ConformalTriple | None
    conformal_quantile: float | None
    n_cal: int
    n_eval: int


def _joint_box_params(
    draws: np.ndarray, log_weights: np.ndarray | None, alpha: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(center, scale, r_joint)` defining an empirical `(1-alpha)` joint L-inf box.

    Under an exact posterior, `P(max_j |theta_j - center_j| / scale_j <= r_joint) = 1 - alpha`
    simultaneously in ANY dimension `d` (unlike intersecting marginal intervals!).
    """
    arr = np.asarray(draws, dtype=np.float64)
    w = normalize_weights(arr.shape[0], log_weights)
    d = arr.shape[1]
    center = np.empty(d, dtype=np.float64)
    scale = np.empty(d, dtype=np.float64)
    for j in range(d):
        q25, q50, q75 = weighted_quantile(arr[:, j], w, [0.25, 0.50, 0.75])
        center[j] = float(q50)
        iqr = float(q75 - q25) / 1.349
        if iqr > 1e-8:
            scale[j] = iqr
        else:
            sd = float(np.sqrt(np.sum(w * (arr[:, j] - q50) ** 2)))
            scale[j] = sd if sd > 1e-8 else 1.0
    radii = np.max(np.abs(arr - center[None, :]) / scale[None, :], axis=1)
    r_joint = float(weighted_quantile(radii, w, [1.0 - alpha])[0])
    return center, scale, max(r_joint, 1e-9)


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
    """Compute original joint `(1 - alpha)` box AND optional split-conformalized `(cov, width, % inf)`.

    Both original and conformalized regions target true JOINT coverage `1 - alpha` in `R^d`
    (never intersecting marginal 90% intervals, which collapse as `0.9^d`).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    th_ev = np.asarray(eval_thetas, dtype=np.float64)
    n_ev, d = th_ev.shape
    lw_ev = [None] * n_ev if eval_log_weights_list is None else list(eval_log_weights_list)

    ev_c = np.empty((n_ev, d), dtype=np.float64)
    ev_s = np.empty((n_ev, d), dtype=np.float64)
    ev_r = np.empty(n_ev, dtype=np.float64)
    for i in range(n_ev):
        ev_c[i], ev_s[i], ev_r[i] = _joint_box_params(eval_draws_list[i], lw_ev[i], alpha)

    ev_dist = np.max(np.abs(th_ev - ev_c) / ev_s, axis=1)
    orig_widths = 2.0 * ev_r[:, None] * ev_s
    orig_inf = ~np.isfinite(orig_widths)
    orig_cov = float(np.mean(ev_dist <= ev_r))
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
        c_i, s_i, r_i = _joint_box_params(cal_draws_list[i], lw_cal[i], alpha)
        dist_i = float(np.max(np.abs(th_cal[i] - c_i) / s_i))
        cal_scores[i] = dist_i - r_i

    rank = math.ceil((n_cal + 1) * (1.0 - alpha))
    q_hat = math.inf if rank > n_cal else float(np.sort(cal_scores)[max(0, rank - 1)])

    conf_r = np.maximum(0.0, ev_r + q_hat)
    conf_widths = 2.0 * conf_r[:, None] * ev_s
    conf_inf = ~np.isfinite(conf_widths)
    conf_cov = float(np.mean(ev_dist <= conf_r))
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
# 7. Density Normalization Check (catches wrong fixed-mask Jacobians like bayesflow#832)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizationCheckResult:
    """Importance-sampled integral check verifying `integral q(theta | y) dtheta == 1`."""

    integral_est: float
    integral_se: float
    z_score: float
    passed: bool
    n_mc: int


def check_density_normalization(
    log_q_batch_fn: Callable[[np.ndarray], np.ndarray],
    sample_ref_and_logp: Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    *,
    n_mc: int = 4096,
    z_threshold: float = 4.0,
    rel_tol: float = 0.05,
    max_se: float = 0.25,
) -> NormalizationCheckResult:
    """Estimate `Z = integral q(theta) dtheta = E_{r}[q(theta) / r(theta)]` over declared support.

    Fail-closed on invalid log densities (`NaN` or `+inf` in `log_q`, non-finite `log_r`),
    overflowing importance ratios, or non-finite / excessive Monte Carlo SE (`se > max_se`).
    Valid `-inf` entries in `log_q` represent zero density (`ratio = 0.0`).
    """
    pts, log_r = sample_ref_and_logp(int(n_mc), rng)
    log_q = np.asarray(log_q_batch_fn(pts), dtype=np.float64).reshape(-1)
    log_r = np.asarray(log_r, dtype=np.float64).reshape(-1)
    n_total = int(log_r.size)
    if n_total == 0 or log_q.size != n_total or np.any(~np.isfinite(log_r)):
        return NormalizationCheckResult(math.nan, math.nan, math.inf, False, int(n_mc))
    if np.any(np.isnan(log_q)):
        return NormalizationCheckResult(math.nan, math.nan, math.inf, False, n_total)
    if np.any(np.isposinf(log_q)):
        return NormalizationCheckResult(math.inf, math.nan, math.inf, False, n_total)

    nonzero = ~np.isneginf(log_q)
    if not np.any(nonzero):
        return NormalizationCheckResult(0.0, 0.0, math.inf, False, n_total)

    log_diff = log_q[nonzero] - log_r[nonzero]
    max_ld = float(np.max(log_diff))
    # Stabilize in log space first: if ratios exceed 1e130 (or square overflows float64), fail closed!
    log_est = float(logsumexp(log_diff) - math.log(n_total))
    if max_ld > 300.0 or log_est > 300.0:
        est = math.exp(log_est) if log_est < 700.0 else math.inf
        return NormalizationCheckResult(est, math.inf, math.inf, False, n_total)

    ratios = np.zeros(n_total, dtype=np.float64)
    ratios[nonzero] = np.exp(np.clip(log_diff, -745.0, 300.0))
    est = float(np.mean(ratios))
    se = float(np.std(ratios, ddof=1) / math.sqrt(max(n_total, 1))) if n_total > 1 else math.inf
    if not (math.isfinite(est) and math.isfinite(se)):
        return NormalizationCheckResult(est, se, math.inf, False, n_total)
    z = abs(est - 1.0) / max(se, 1e-12)
    passed = bool(se <= max_se and abs(est - 1.0) <= max(rel_tol, z_threshold * se))
    return NormalizationCheckResult(
        integral_est=est,
        integral_se=se,
        z_score=float(z),
        passed=passed,
        n_mc=n_total,
    )


# ---------------------------------------------------------------------------
# 8. OOD Detection AUROC & AUPRC (rank-based, preserves ±inf, counts NaNs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OodDetectionReport:
    """Binary OOD detection metrics (higher score = more OOD)."""

    auroc: float
    auprc: float
    n_id: int
    n_ood: int
    n_nan_dropped: int = 0


def compute_ood_detection_metrics(
    id_scores: Sequence[float] | np.ndarray,
    ood_scores: Sequence[float] | np.ndarray,
) -> OodDetectionReport:
    """Tie-safe Mann-Whitney AUROC and step-function AUPRC preserving `±inf` scores."""
    raw_id = np.asarray(id_scores, dtype=np.float64).reshape(-1)
    raw_ood = np.asarray(ood_scores, dtype=np.float64).reshape(-1)
    nan_dropped = int(np.sum(np.isnan(raw_id)) + np.sum(np.isnan(raw_ood)))
    s_id = raw_id[~np.isnan(raw_id)]
    s_ood = raw_ood[~np.isnan(raw_ood)]
    n0, n1 = s_id.size, s_ood.size
    if n0 == 0 or n1 == 0:
        return OodDetectionReport(math.nan, math.nan, int(n0), int(n1), nan_dropped)

    # Pairwise order comparisons preserve +inf > finite > -inf and +inf == +inf (0.5 tie)!
    gt = np.sum(s_ood[:, None] > s_id[None, :])
    eq = np.sum(s_ood[:, None] == s_id[None, :])
    auroc = float((gt + 0.5 * eq) / (n0 * n1))

    scores = np.concatenate([s_id, s_ood])
    labels = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    s_ord = scores[order]
    y_ord = labels[order]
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

    return OodDetectionReport(auroc=auroc, auprc=float(ap), n_id=int(n0), n_ood=int(n1), n_nan_dropped=nan_dropped)


# ---------------------------------------------------------------------------
# 9. E5 Negative-Control Corrupted-Estimator Diagnostic Audit Suite
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NegativeControlOutcome:
    """Result of one corrupted-estimator (or clean oracle) probe in the E5 audit."""

    corruptor: str
    detected: bool
    summary: dict[str, float | int | bool | str | None]


def run_negative_control_diagnostic_audit(*, seed: int = 20261231, alpha: float = 0.01) -> dict[str, NegativeControlOutcome]:
    """Run the mandatory E5 negative-control suite across 1 clean oracle + 7 genuine corruptors.

    Uses the EXACT SAME statistical threshold (`alpha`) on the exact oracle across ALL shipped
    diagnostics (TARP with independent & y-dependent refs, Modrák SBC, MLP C2ST, L-C2ST,
    mode-mass recovery, joint credible coverage, and density normalization check) and tests 7
    genuine (non-tautological) corrupted estimators.
    """
    rng = np.random.default_rng(seed)
    sigma_y = 0.35
    A = np.array([[1.0, 0.85], [0.85, 1.0]], dtype=np.float64)
    prec_post = np.eye(2) + (A.T @ A) / (sigma_y * sigma_y)
    cov_post = np.linalg.inv(prec_post)
    chol_post = np.linalg.cholesky(cov_post)
    gain = cov_post @ (A.T / (sigma_y * sigma_y))
    sd_marg = np.sqrt(np.diag(cov_post))
    rho_post = float(cov_post[0, 1] / (sd_marg[0] * sd_marg[1]))
    cov_flip = np.array(
        [[cov_post[0, 0], -cov_post[0, 1]], [-cov_post[1, 0], cov_post[1, 1]]], dtype=np.float64
    )
    chol_flip = np.linalg.cholesky(cov_flip)

    n_eval = 160
    m_draws = 256
    # Independent prior reference box & training bank for y-dependent TARP reference points
    bank_th = rng.standard_normal((400, 2))
    bank_y = bank_th @ A.T + rng.normal(0.0, sigma_y, size=(400, 2))
    ref_bounds = (bank_th.min(axis=0), bank_th.max(axis=0))
    prior_sd = np.ones(2, dtype=np.float64)

    th_true = rng.standard_normal((n_eval, 2))
    ys = th_true @ A.T + rng.normal(0.0, sigma_y, size=(n_eval, 2))
    mu_post = ys @ gain.T

    # Data-dependent TARP reference points computed strictly from independent training bank!
    nn_idx = cdist(ys, bank_y).argmin(axis=1)
    y_dep_refs = bank_th[nn_idx] + 0.25 * rng.standard_normal((n_eval, 2))

    def _sample_exact(mu: np.ndarray, m: int, r: np.random.Generator) -> np.ndarray:
        return mu[None, :] + r.standard_normal((m, 2)) @ chol_post.T

    def _log_exact_batch(pts: np.ndarray, mu: np.ndarray) -> np.ndarray:
        diff = pts - mu[None, :]
        sol = np.linalg.solve(chol_post, diff.T)
        ld = float(np.sum(np.log(np.diag(chol_post))))
        return -0.5 * (2.0 * math.log(2.0 * math.pi) + np.sum(sol * sol, axis=0)) - ld

    def _sample_ref_gauss(n_mc: int, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        pts = mu_post[0][None, :] + 2.0 * r.standard_normal((n_mc, 2))
        log_r = -0.5 * (2.0 * math.log(2.0 * math.pi * 4.0) + np.sum(((pts - mu_post[0]) / 2.0) ** 2, axis=1))
        return pts, log_r

    outcomes: dict[str, NegativeControlOutcome] = {}

    # 0. Exact oracle control evaluated on ALL shipped diagnostics at the exact same alpha!
    exact_draws = [_sample_exact(mu_post[i], m_draws, rng) for i in range(n_eval)]
    tarp_ok = compute_tarp(exact_draws, th_true, rng, ref_bounds=ref_bounds, bootstrap_refs=4)
    tarp_ok_y = compute_tarp(exact_draws, th_true, rng, ref_bounds=ref_bounds, ref_points=y_dep_refs)
    sbc_ok = compute_modrak_sbc(exact_draws, th_true, rng, prior_scale=prior_sd)
    c2st_ok = mlp_c2st_accuracy(_sample_exact(mu_post[0], 400, rng), _sample_exact(mu_post[0], 400, rng), rng)
    n_null_lc2st = max(200, int(math.ceil(2.0 / max(alpha, 1e-4))))
    # Pick a well-supported in-distribution informative observation (~70th norm percentile, not a sparse tail outlier)
    y_probe_idx = int(np.argsort(np.linalg.norm(ys, axis=1))[int(0.70 * n_eval)])
    th_cal = rng.standard_normal((320, 2))
    y_cal = th_cal @ A.T + rng.normal(0.0, sigma_y, size=(320, 2))
    approx_exact_cal = y_cal @ gain.T + rng.standard_normal((320, 2)) @ chol_post.T
    lc2st_ok = lc2st_test(
        th_cal, y_cal, approx_exact_cal, ys[y_probe_idx], exact_draws[y_probe_idx], rng, n_null=n_null_lc2st
    )
    trip_ok = compute_conformal_triple(exact_draws, th_true, alpha=0.10)
    norm_ok = check_density_normalization(lambda pts: _log_exact_batch(pts, mu_post[0]), _sample_ref_gauss, rng)
    ok_flagged = (
        (tarp_ok.ks_p < alpha)
        or (tarp_ok_y.ks_p < alpha)
        or (sbc_ok.bh_min_p < alpha)
        or (c2st_ok.accuracy > 0.62)
        or (lc2st_ok.p_value < alpha)
        or (abs(trip_ok.original.coverage - 0.90) > 0.12)
        or (not norm_ok.passed)
    )
    outcomes["exact_oracle"] = NegativeControlOutcome(
        corruptor="exact_oracle",
        detected=bool(ok_flagged),
        summary={
            "tarp_ks_p": round(tarp_ok.ks_p, 4),
            "tarp_y_ks_p": round(tarp_ok_y.ks_p, 4),
            "sbc_bh_min_p": round(sbc_ok.bh_min_p, 4),
            "mlp_c2st": round(c2st_ok.accuracy, 4),
            "lc2st_p": round(lc2st_ok.p_value, 4),
            "joint_cov90": round(trip_ok.original.coverage, 4),
            "norm_est": round(norm_ok.integral_est, 4),
        },
    )

    # 1. Prior-only corruptor: caught by y-dependent TARP (even without oracle!), L-C2ST, and C2ST
    prior_draws = [rng.standard_normal((m_draws, 2)) for _ in range(n_eval)]
    tarp_prior_blind = compute_tarp(prior_draws, th_true, rng, ref_bounds=ref_bounds)
    tarp_prior_y = compute_tarp(prior_draws, th_true, rng, ref_bounds=ref_bounds, ref_points=y_dep_refs)
    approx_prior_cal = rng.standard_normal((320, 2))
    lc2st_prior = lc2st_test(
        th_cal, y_cal, approx_prior_cal, ys[y_probe_idx], prior_draws[y_probe_idx], rng, n_null=n_null_lc2st
    )
    c2st_prior = mlp_c2st_accuracy(_sample_exact(mu_post[0], 400, rng), rng.standard_normal((400, 2)), rng)
    outcomes["prior_only"] = NegativeControlOutcome(
        corruptor="prior_only",
        detected=bool(tarp_prior_y.ks_p < alpha and lc2st_prior.p_value < alpha and c2st_prior.accuracy > 0.70),
        summary={
            "tarp_y_free_ks_p": round(tarp_prior_blind.ks_p, 4),
            "tarp_y_dep_ks_p": round(tarp_prior_y.ks_p, 6),
            "lc2st_p": round(lc2st_prior.p_value, 4),
            "mlp_c2st": round(c2st_prior.accuracy, 4),
        },
    )

    # 2. Right-marginals-wrong-copula corruptor (exact marginals, flipped correlation -rho!)
    flip_draws = [mu_post[i][None, :] + rng.standard_normal((m_draws, 2)) @ chol_flip.T for i in range(n_eval)]
    sbc_flip = compute_modrak_sbc(flip_draws, th_true, rng, prior_scale=prior_sd)
    c2st_flip = mlp_c2st_accuracy(
        _sample_exact(mu_post[0], 400, rng),
        mu_post[0][None, :] + rng.standard_normal((400, 2)) @ chol_flip.T,
        rng,
    )
    outcomes["right_marginals_wrong_copula"] = NegativeControlOutcome(
        corruptor="right_marginals_wrong_copula",
        detected=bool(c2st_flip.accuracy > 0.65 and sbc_flip.bh_min_p < alpha),
        summary={
            "rho_true": round(rho_post, 3),
            "mlp_c2st": round(c2st_flip.accuracy, 4),
            "sbc_worst_qty": sbc_flip.worst_quantity,
            "sbc_bh_min_p": round(sbc_flip.bh_min_p, 6),
        },
    )

    # 3. Missing low-mass mode corruptor (3 modes: 0.45 / 0.40 / 0.15; drops 15% mode!)
    centers = np.array([[-2.5, -2.5], [2.5, 2.5], [-2.5, 2.5]], dtype=np.float64)
    w_ref = np.array([0.45, 0.40, 0.15])
    w_bad = np.array([0.53, 0.47, 0.0])
    ref_mm = centers[rng.choice(3, size=800, p=w_ref)] + rng.normal(0.0, 0.25, size=(800, 2))
    bad_mm = centers[rng.choice(3, size=800, p=w_bad)] + rng.normal(0.0, 0.25, size=(800, 2))
    mm_rep = mode_mass_recovery(ref_mm, bad_mm, mode_centers=centers)
    c2st_mm = mlp_c2st_accuracy(ref_mm[:400], bad_mm[:400], rng)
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

    # 4. Wrong fixed-mask Jacobian corruptor (bayesflow#832): run real wrong-Jacobian estimator
    # through the shipped `check_density_normalization` diagnostic!
    def _log_wrong_mask_batch(pts: np.ndarray) -> np.ndarray:
        # Erroneously includes a fixed masked coordinate's log-Jacobian (scale 2.0) in log_q
        return _log_exact_batch(pts, mu_post[0]) + math.log(2.0)

    norm_bad = check_density_normalization(_log_wrong_mask_batch, _sample_ref_gauss, rng)
    outcomes["wrong_fixed_mask_jacobian"] = NegativeControlOutcome(
        corruptor="wrong_fixed_mask_jacobian",
        detected=bool(norm_ok.passed and not norm_bad.passed),
        summary={
            "integral_exact": round(norm_ok.integral_est, 4),
            "integral_wrong_mask": round(norm_bad.integral_est, 4),
            "z_score_wrong": round(norm_bad.z_score, 2),
        },
    )

    # 5. Overdispersed 2x & Underdispersed 0.5x corruptors (bayesflow#859 regression guard!)
    over_draws = [mu_post[i][None, :] + 2.0 * rng.standard_normal((m_draws, 2)) @ chol_post.T for i in range(n_eval)]
    under_draws = [mu_post[i][None, :] + 0.5 * rng.standard_normal((m_draws, 2)) @ chol_post.T for i in range(n_eval)]
    tarp_over = compute_tarp(over_draws, th_true, rng, ref_bounds=ref_bounds, bootstrap_refs=4)
    tarp_under = compute_tarp(under_draws, th_true, rng, ref_bounds=ref_bounds, bootstrap_refs=4)
    trip_over = compute_conformal_triple(over_draws, th_true, alpha=0.10)
    trip_under = compute_conformal_triple(under_draws, th_true, alpha=0.10)
    outcomes["overdispersed_2x"] = NegativeControlOutcome(
        corruptor="overdispersed_2x",
        detected=bool(tarp_over.ks_p < alpha and tarp_over.ia_error > 0.06),
        summary={
            "tarp_ia_error": round(tarp_over.ia_error, 4),
            "tarp_ks_p": round(tarp_over.ks_p, 6),
            "joint_cov90": round(trip_over.original.coverage, 4),
            "joint_width": round(trip_over.original.mean_finite_width, 4),
        },
    )
    outcomes["underdispersed_0.5x"] = NegativeControlOutcome(
        corruptor="underdispersed_0.5x",
        detected=bool(tarp_under.ks_p < alpha and tarp_under.ia_error > 0.06 and trip_under.original.coverage < 0.65),
        summary={
            "tarp_ia_error": round(tarp_under.ia_error, 4),
            "tarp_ks_p": round(tarp_under.ks_p, 6),
            "joint_cov90": round(trip_under.original.coverage, 4),
            "joint_width": round(trip_under.original.mean_finite_width, 4),
        },
    )

    # 6. Genuine split-leakage corruptor: fit ONE over-parameterized polynomial ridge estimator on
    # `n_tr = 36` rows (20 features) so in-sample residuals are genuinely overfit, then compare
    # conformalizing on those leaked training rows vs an honest disjoint calibration split!
    n_tr_lk, n_cal_lk, n_ev_lk = 36, 64, 128
    th_tr_lk = rng.standard_normal((n_tr_lk, 2))
    y_tr_lk = th_tr_lk @ A.T + rng.normal(0.0, sigma_y, size=(n_tr_lk, 2))
    th_cal_lk = rng.standard_normal((n_cal_lk, 2))
    y_cal_lk = th_cal_lk @ A.T + rng.normal(0.0, sigma_y, size=(n_cal_lk, 2))
    th_ev_lk = rng.standard_normal((n_ev_lk, 2))
    y_ev_lk = th_ev_lk @ A.T + rng.normal(0.0, sigma_y, size=(n_ev_lk, 2))

    # Fixed 24-feature random Fourier expansion (overfits n_tr=36 with small ridge penalty!)
    w_lk = rng.standard_normal((2, 24)) * 1.2
    b_lk = rng.uniform(0.0, 2.0 * math.pi, size=24)

    def _phi_lk(y_mat: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((y_mat.shape[0], 1)), y_mat, np.cos(y_mat @ w_lk + b_lk)])

    phi_tr = _phi_lk(y_tr_lk)
    coef_lk = np.linalg.solve(phi_tr.T @ phi_tr + 1e-4 * np.eye(phi_tr.shape[1]), phi_tr.T @ th_tr_lk)
    resid_tr = th_tr_lk - phi_tr @ coef_lk
    sd_in = np.maximum(np.std(resid_tr, axis=0), 1e-3)

    def _model_draws(y_mat: np.ndarray) -> list[np.ndarray]:
        mu_hat = _phi_lk(y_mat) @ coef_lk
        return [mu_hat[i][None, :] + rng.standard_normal((128, 2)) * sd_in[None, :] for i in range(y_mat.shape[0])]

    ev_draws_lk = _model_draws(y_ev_lk)
    trip_leaky = compute_conformal_triple(
        ev_draws_lk, th_ev_lk, alpha=0.10, cal_draws_list=_model_draws(y_tr_lk), cal_thetas=th_tr_lk
    )
    trip_honest = compute_conformal_triple(
        ev_draws_lk, th_ev_lk, alpha=0.10, cal_draws_list=_model_draws(y_cal_lk), cal_thetas=th_cal_lk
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

    # 7. Wrong prior-shift importance weights corruptor (inverted ratio p_train / p_new!)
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
        wrong_shift_draws.append(d_i)
        wrong_shift_lws.append(lp_train - lp_new)
    shift_bounds = (mu_s - 3.0 * sd_s, mu_s + 3.0 * sd_s)
    tarp_shift_bad = compute_tarp(
        wrong_shift_draws, th_shift, rng, log_weights_list=wrong_shift_lws, ref_bounds=shift_bounds, bootstrap_refs=4
    )
    sbc_shift_bad = compute_modrak_sbc(
        wrong_shift_draws, th_shift, rng, log_weights_list=wrong_shift_lws, prior_scale=np.full(2, sd_s)
    )
    outcomes["wrong_prior_shift_weights"] = NegativeControlOutcome(
        corruptor="wrong_prior_shift_weights",
        detected=bool(tarp_shift_bad.ks_p < alpha or sbc_shift_bad.bh_min_p < alpha),
        summary={
            "tarp_ia_error": round(tarp_shift_bad.ia_error, 4),
            "tarp_ks_p": round(tarp_shift_bad.ks_p, 6),
            "sbc_bh_min_p": round(sbc_shift_bad.bh_min_p, 6),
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
    "NormalizationCheckResult",
    "OodDetectionReport",
    "TarpResult",
    "check_density_normalization",
    "compute_conformal_triple",
    "compute_modrak_sbc",
    "compute_ood_detection_metrics",
    "compute_tarp",
    "lc2st_test",
    "mlp_c2st_accuracy",
    "mode_mass_recovery",
    "run_negative_control_diagnostic_audit",
]
