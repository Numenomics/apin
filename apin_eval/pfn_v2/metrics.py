"""Honest, un-gameable multivariate posterior & predictive scoring engine for `apin.pfn_suite.v2`.

Directly reuses `apin_eval.sbi_diagnostics` (TARP with y-dependent refs, blinded MLP-C2ST,
Modrak SBC, mode-mass recovery, joint L-inf conformal triple, OOD AUROC/AUPRC, density
normalization check) and adds:
- Unbiased U-statistic Energy Score & Energy Score Skill vs prior control
- Variogram Score (order p=0.5) sharply sensitive to off-diagonal covariance errors
- Sliced Wasserstein-1 (64 deterministic projections) & Bures-Wasserstein-2 moment distance
- Bernstein-von Mises log-log contraction slope & saturation_N* detector
- Area Under Degradation Curve (AUDC) across OOD shift levels
- Real split-reference MCSE (never hardcoded 0.0)
- Unclipped joint NLL with explicit `inf` markers & strict-JSON sanitization
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.spatial.distance import pdist

from apin_eval import sbi_diagnostics as diag


# ---------------------------------------------------------------------------
# Strictly proper multivariate scoring rules
# ---------------------------------------------------------------------------


def _even_subsample(x: np.ndarray, max_n: int) -> np.ndarray:
    """Deterministically subsample rows uniformly across the full array (chain-order safe)."""
    if x.shape[0] <= max_n:
        return x
    idx = np.linspace(0, x.shape[0] - 1, num=max_n, dtype=np.int64)
    return x[idx]


def unbiased_energy_score(draws: np.ndarray, target: np.ndarray) -> float:
    """Unbiased U-statistic Energy Score (Ferro 2014; Gneiting & Raftery 2007)."""
    x = np.asarray(draws, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or y.shape != (x.shape[1],):
        raise ValueError(f"invalid shapes for energy score: draws={x.shape}, target={y.shape}")
    s = x.shape[0]
    term1 = float(np.linalg.norm(x - y[None, :], axis=1).mean())
    if s <= 512:
        pair_mean = float(pdist(x, metric="euclidean").mean())
    else:
        pair_mean = float(pdist(_even_subsample(x, 512), metric="euclidean").mean())
    return float(term1 - 0.5 * pair_mean)


def energy_score_skill(es_model: float, es_prior: float) -> float:
    """Normalized skill `1 - ES(q, y) / ES(prior, y)`. Higher is better; 0 = prior-only."""
    if not math.isfinite(es_prior) or es_prior <= 1e-12:
        return float("nan")
    return float(1.0 - es_model / es_prior)


def variogram_score(draws: np.ndarray, target: np.ndarray, p: float = 0.5) -> float:
    """Variogram score of order p (Scheuerer & Hamill 2015) — sensitive to off-diagonal correlation."""
    x = np.asarray(draws, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    d = y.shape[0]
    if d < 2:
        return 0.0
    # E_X[|X_i - X_j|^p] vs |y_i - y_j|^p averaged over all pairs i < j
    diff_y = np.abs(y[:, None] - y[None, :]) ** p
    sub = _even_subsample(x, 512)
    diff_x = np.mean(np.abs(sub[:, :, None] - sub[:, None, :]) ** p, axis=0)
    triu = np.triu_indices(d, k=1)
    return float(np.mean((diff_y[triu] - diff_x[triu]) ** 2))


def sliced_wasserstein_1(
    draws_a: np.ndarray,
    draws_b: np.ndarray,
    *,
    n_projections: int = 64,
    seed: int = 2027,
) -> float:
    """Deterministic Sliced Wasserstein-1 distance between two multivariate point clouds."""
    a = np.asarray(draws_a, dtype=np.float64)
    b = np.asarray(draws_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("incompatible shapes for sliced Wasserstein-1")
    d = a.shape[1]
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(d, n_projections))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
    pa = np.sort(a @ dirs, axis=0)
    pb = np.sort(b @ dirs, axis=0)
    if pa.shape[0] == pb.shape[0]:
        return float(np.mean(np.abs(pa - pb)))
    # Interpolate quantile functions onto a common uniform grid
    m = max(pa.shape[0], pb.shape[0])
    q = (np.arange(m) + 0.5) / m
    qa = np.column_stack(
        [np.interp(q, (np.arange(pa.shape[0]) + 0.5) / pa.shape[0], pa[:, j]) for j in range(n_projections)]
    )
    qb = np.column_stack(
        [np.interp(q, (np.arange(pb.shape[0]) + 0.5) / pb.shape[0], pb[:, j]) for j in range(n_projections)]
    )
    return float(np.mean(np.abs(qa - qb)))


def _psd_sqrtm(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    return (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.T


def bures_wasserstein_2(
    mean_a: np.ndarray,
    cov_a: np.ndarray,
    mean_b: np.ndarray,
    cov_b: np.ndarray,
) -> float:
    """Exact Gaussian Bures-Wasserstein-2 distance W_2(N(m_a, C_a), N(m_b, C_b)) via symmetric eigh."""
    ma = np.asarray(mean_a, dtype=np.float64)
    mb = np.asarray(mean_b, dtype=np.float64)
    ca = 0.5 * (np.asarray(cov_a, dtype=np.float64) + np.asarray(cov_a, dtype=np.float64).T)
    cb = 0.5 * (np.asarray(cov_b, dtype=np.float64) + np.asarray(cov_b, dtype=np.float64).T)
    mean_sq = float(np.sum((ma - mb) ** 2))
    s_b = _psd_sqrtm(cb)
    inner = _psd_sqrtm(s_b @ ca @ s_b)
    bures_sq = max(0.0, float(np.trace(ca) + np.trace(cb) - 2.0 * np.trace(inner)))
    return math.sqrt(max(0.0, mean_sq + bures_sq))


def split_reference_mcse(
    ref_draws: np.ndarray, target: np.ndarray, *, seed: int = 99
) -> dict[str, float]:
    """Randomly shuffled split-half MCSE estimate of reference draws (chain-order safe)."""
    r = np.asarray(ref_draws, dtype=np.float64)
    half = r.shape[0] // 2
    if half < 4:
        return {"es_mcse": float("nan"), "sw1_mcse": float("nan")}
    perm = np.random.default_rng(seed).permutation(r.shape[0])
    h1, h2 = r[perm[:half]], r[perm[half : 2 * half]]
    es1 = unbiased_energy_score(h1, target)
    es2 = unbiased_energy_score(h2, target)
    sw1 = sliced_wasserstein_1(h1, h2, n_projections=32, seed=seed)
    return {
        "es_mcse": float(abs(es1 - es2) / math.sqrt(2.0)),
        "sw1_mcse": float(sw1 / math.sqrt(2.0)),
    }


def marginal_cov90_and_width(draws: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Central 90% marginal credible coverage & mean finite interval width."""
    x = np.asarray(draws, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    lo = np.quantile(x, 0.05, axis=0)
    hi = np.quantile(x, 0.95, axis=0)
    cov = float(np.mean((lo <= y) & (y <= hi)))
    width = float(np.mean(hi - lo))
    return cov, width


def joint_box_cov90(draws: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """Genuinely joint 90% L-infinity box coverage in R^d (matches `sbi_diagnostics` convention)."""
    x = np.asarray(draws, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    center = np.median(x, axis=0)
    scale = np.maximum(np.std(x, axis=0, ddof=1), 1e-8)
    radii = np.max(np.abs(x - center[None, :]) / scale[None, :], axis=1)
    q90 = float(np.quantile(radii, 0.90))
    dist_y = float(np.max(np.abs(y - center) / scale))
    covered = 1.0 if dist_y <= q90 else 0.0
    mean_width = float(2.0 * q90 * np.mean(scale))
    frac_inf = 0.0 if math.isfinite(mean_width) else 1.0
    return covered, mean_width, frac_inf


def marginal_shuffle_draws(draws: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Destroy joint dependence while preserving exact 1D marginals."""
    x = np.array(draws, dtype=np.float64, copy=True)
    for j in range(x.shape[1]):
        rng.shuffle(x[:, j])
    return x


# ---------------------------------------------------------------------------
# Per-task & aggregated evaluation metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskScore:
    task_id: str
    family_id: str
    n_context: int
    shift_level: float
    energy_score: float
    prior_energy_score: float | None
    energy_skill: float | None
    shuffle_energy_score: float
    variogram_05: float
    shuffle_variogram_05: float
    cov90_marginal: float
    width90_marginal: float
    cov90_joint_box: float
    width90_joint_box: float
    joint_log_q: float | None
    joint_log_q_inf: bool
    marginal_log_q_mean: float | None
    dependence_gain: float | None
    mean_rmse: float | None
    truth_rmse: float | None
    post_mean_std: float
    cov_frob_rel: float | None
    sliced_w1: float | None
    bures_w2: float | None
    mlp_c2st: float | None
    mode_recovery_tv: float | None
    ref_es_mcse: float | None
    ref_sw1_mcse: float | None
    ood_score: float | None
    wall_ms: float


def score_posterior_task(
    *,
    task_id: str,
    family_id: str,
    n_context: int,
    shift_level: float,
    draws: np.ndarray,
    theta_true: np.ndarray | None,
    reference_draws: np.ndarray | None,
    reference_mean: np.ndarray | None,
    reference_cov: np.ndarray | None,
    prior_draws: np.ndarray | None,
    mode_centers: np.ndarray | None,
    log_q_fn: Callable[[np.ndarray], np.ndarray] | None,
    ood_score: float | None,
    wall_ms: float,
    rng: np.random.Generator,
    compute_c2st: bool = True,
) -> TaskScore:
    x = np.asarray(draws, dtype=np.float64)
    target = theta_true if theta_true is not None else (
        reference_mean if reference_mean is not None else np.mean(reference_draws, axis=0)
    )
    es = unbiased_energy_score(x, target)
    prior_es = unbiased_energy_score(prior_draws, target) if prior_draws is not None else None
    es_skill = energy_score_skill(es, prior_es) if prior_es is not None else None
    shuf = marginal_shuffle_draws(x, rng)
    shuf_es = unbiased_energy_score(shuf, target)
    vscore = variogram_score(x, target, p=0.5)
    shuf_vscore = variogram_score(shuf, target, p=0.5)
    cov90_m, w90_m = marginal_cov90_and_width(x, target)
    cov90_j, w90_j, _ = joint_box_cov90(x, target)

    joint_lq = None
    joint_lq_inf = False
    if log_q_fn is not None and theta_true is not None:
        val = float(np.asarray(log_q_fn(theta_true[None, :]), dtype=np.float64).reshape(-1)[0])
        if math.isfinite(val):
            joint_lq = val
        else:
            joint_lq_inf = True

    post_mean = np.mean(x, axis=0)
    post_cov = np.cov(x, rowvar=False) if x.shape[1] > 1 else np.array([[np.var(x, ddof=1)]])
    post_mean_std = float(np.mean(np.std(x, axis=0, ddof=1)))

    ref_m = reference_mean
    ref_c = reference_cov
    if ref_m is None and reference_draws is not None:
        ref_m = np.mean(reference_draws, axis=0)
    if ref_c is None and reference_draws is not None:
        ref_c = (
            np.cov(reference_draws, rowvar=False)
            if reference_draws.shape[1] > 1
            else np.array([[np.var(reference_draws, ddof=1)]])
        )

    truth_rmse = (
        float(np.sqrt(np.mean((post_mean - theta_true) ** 2))) if theta_true is not None else None
    )
    mean_rmse = (
        float(np.sqrt(np.mean((post_mean - ref_m) ** 2))) if ref_m is not None else truth_rmse
    )
    cov_frob_rel = None
    bw2 = None
    if ref_m is not None and ref_c is not None:
        denom = float(np.linalg.norm(ref_c, ord="fro"))
        if denom > 1e-12:
            cov_frob_rel = float(np.linalg.norm(post_cov - ref_c, ord="fro") / denom)
        bw2 = bures_wasserstein_2(post_mean, post_cov, ref_m, ref_c)

    sw1 = None
    c2st_acc = None
    mode_tv = None
    ref_es_mcse = None
    ref_sw1_mcse = None
    if reference_draws is not None:
        sw1 = sliced_wasserstein_1(x, reference_draws)
        mcse = split_reference_mcse(reference_draws, target)
        ref_es_mcse = mcse["es_mcse"]
        ref_sw1_mcse = mcse["sw1_mcse"]
        if compute_c2st:
            n_sub = min(256, x.shape[0], reference_draws.shape[0])
            if n_sub >= 32:
                sub_rng = np.random.default_rng(int(rng.integers(2**31)))
                ref_idx = sub_rng.choice(reference_draws.shape[0], size=n_sub, replace=False)
                cand_idx = sub_rng.choice(x.shape[0], size=n_sub, replace=False)
                c2st_res = diag.mlp_c2st_accuracy(
                    reference_draws[ref_idx],
                    x[cand_idx],
                    rng=sub_rng,
                    n_folds=4,
                    hidden=16,
                    epochs=40,
                )
                c2st_acc = float(c2st_res.accuracy)
        if mode_centers is not None:
            mmr = diag.mode_mass_recovery(
                reference_draws, x, mode_centers=mode_centers
            )
            mode_tv = float(mmr.mode_mass_tv)

    return TaskScore(
        task_id=task_id,
        family_id=family_id,
        n_context=n_context,
        shift_level=shift_level,
        energy_score=es,
        prior_energy_score=prior_es,
        energy_skill=es_skill,
        shuffle_energy_score=shuf_es,
        variogram_05=vscore,
        shuffle_variogram_05=shuf_vscore,
        cov90_marginal=cov90_m,
        width90_marginal=w90_m,
        cov90_joint_box=cov90_j,
        width90_joint_box=w90_j,
        joint_log_q=joint_lq,
        joint_log_q_inf=joint_lq_inf,
        marginal_log_q_mean=None,
        dependence_gain=None,
        mean_rmse=mean_rmse,
        truth_rmse=truth_rmse,
        post_mean_std=post_mean_std,
        cov_frob_rel=cov_frob_rel,
        sliced_w1=sw1,
        bures_w2=bw2,
        mlp_c2st=c2st_acc,
        mode_recovery_tv=mode_tv,
        ref_es_mcse=ref_es_mcse,
        ref_sw1_mcse=ref_sw1_mcse,
        ood_score=ood_score,
        wall_ms=wall_ms,
    )


def score_predictive_task(
    *,
    task_id: str,
    family_id: str,
    n_context: int,
    shift_level: float,
    draws: np.ndarray,
    y_query_true: np.ndarray,
    reference_pred_draws: np.ndarray | None,
    prior_pred_draws: np.ndarray | None,
    joint_log_prob_fn: Callable[[np.ndarray], float] | None,
    marginal_log_prob_fn: Callable[[int, float], float] | None,
    ood_score: float | None,
    wall_ms: float,
    rng: np.random.Generator,
) -> TaskScore:
    x = np.asarray(draws, dtype=np.float64)
    y = np.asarray(y_query_true, dtype=np.float64)
    m = y.shape[0]
    es = unbiased_energy_score(x, y)
    prior_es = unbiased_energy_score(prior_pred_draws, y) if prior_pred_draws is not None else None
    es_skill = energy_score_skill(es, prior_es) if prior_es is not None else None
    shuf = marginal_shuffle_draws(x, rng)
    shuf_es = unbiased_energy_score(shuf, y)
    vscore = variogram_score(x, y, p=0.5)
    shuf_vscore = variogram_score(shuf, y, p=0.5)
    cov90_m, w90_m = marginal_cov90_and_width(x, y)
    cov90_j, w90_j, _ = joint_box_cov90(x, y)

    joint_lq = None
    joint_lq_inf = False
    marg_lq = None
    dep_gain = None
    if joint_log_prob_fn is not None:
        val = float(joint_log_prob_fn(y))
        if math.isfinite(val):
            joint_lq = val / m
        else:
            joint_lq_inf = True
    if marginal_log_prob_fn is not None:
        mvals = [float(marginal_log_prob_fn(j, float(y[j]))) for j in range(m)]
        if all(math.isfinite(v) for v in mvals):
            marg_lq = float(np.mean(mvals))
    if joint_lq is not None and marg_lq is not None:
        dep_gain = float(joint_lq - marg_lq)  # positive = joint beats product of marginals!

    pred_mean = np.mean(x, axis=0)
    mean_rmse = float(np.sqrt(np.mean((pred_mean - y) ** 2)))
    post_mean_std = float(np.mean(np.std(x, axis=0, ddof=1)))
    sw1 = sliced_wasserstein_1(x, reference_pred_draws) if reference_pred_draws is not None else None
    ref_mcse = (
        split_reference_mcse(reference_pred_draws, y) if reference_pred_draws is not None else None
    )

    return TaskScore(
        task_id=task_id,
        family_id=family_id,
        n_context=n_context,
        shift_level=shift_level,
        energy_score=es,
        prior_energy_score=prior_es,
        energy_skill=es_skill,
        shuffle_energy_score=shuf_es,
        variogram_05=vscore,
        shuffle_variogram_05=shuf_vscore,
        cov90_marginal=cov90_m,
        width90_marginal=w90_m,
        cov90_joint_box=cov90_j,
        width90_joint_box=w90_j,
        joint_log_q=joint_lq,
        joint_log_q_inf=joint_lq_inf,
        marginal_log_q_mean=marg_lq,
        dependence_gain=dep_gain,
        mean_rmse=mean_rmse,
        truth_rmse=mean_rmse,
        post_mean_std=post_mean_std,
        cov_frob_rel=None,
        sliced_w1=sw1,
        bures_w2=None,
        mlp_c2st=None,
        mode_recovery_tv=None,
        ref_es_mcse=None if ref_mcse is None else ref_mcse["es_mcse"],
        ref_sw1_mcse=None if ref_mcse is None else ref_mcse["sw1_mcse"],
        ood_score=ood_score,
        wall_ms=wall_ms,
    )


# ---------------------------------------------------------------------------
# Family-level calibration (TARP, Modrak SBC), BvM scaling & OOD AUDC
# ---------------------------------------------------------------------------


def compute_family_calibration(
    draws_list: Sequence[np.ndarray],
    truths: np.ndarray,
    *,
    y_summaries: np.ndarray | None = None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute TARP (with optional y-dependent refs to catch prior-only cheats) & Modrak SBC."""
    if len(draws_list) < 8:
        return {"n_eval": len(draws_list), "tarp_ia_error": None, "sbc_min_bh_p": None}
    ref_points = None
    if y_summaries is not None and y_summaries.shape == truths.shape:
        # Data-dependent reference points strictly catch prior-only cheats under TARP H0!
        ref_points = y_summaries
    tarp = diag.compute_tarp(
        draws_list,
        truths,
        rng=np.random.default_rng(int(rng.integers(2**31))),
        ref_points=ref_points,
        n_alpha=41,
    )
    sbc = diag.compute_modrak_sbc(
        draws_list,
        truths,
        rng=np.random.default_rng(int(rng.integers(2**31))),
    )
    return {
        "n_eval": int(tarp.n_eval),
        "tarp_ia_error": float(tarp.ia_error),
        "tarp_null_ia": float(tarp.null_expected_ia_error),
        "tarp_atc": float(tarp.atc),
        "tarp_ks_p": float(tarp.ks_p),
        "used_y_dependent_refs": bool(tarp.used_y_dependent_refs),
        "sbc_min_bh_p": float(sbc.bh_min_p),
        "sbc_any_rejected": bool(sbc.bh_min_p < 0.01),
        "sbc_worst_quantity": str(sbc.worst_quantity),
    }


def compute_bvm_scaling_summary(
    n_values: Sequence[int],
    rmse_by_n: Sequence[float],
    std_by_n: Sequence[float],
    wall_ms_by_n: Sequence[float],
    tarp_ia_by_n: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Compute Bernstein-von Mises log-log contraction slopes, saturation N*, and latency exponent."""
    ns = np.asarray(n_values, dtype=np.float64)
    rmses = np.asarray(rmse_by_n, dtype=np.float64)
    stds = np.asarray(std_by_n, dtype=np.float64)
    ms = np.asarray(wall_ms_by_n, dtype=np.float64)
    if len(ns) < 2:
        return {"bvm_rmse_slope": None, "bvm_std_slope": None, "latency_exp": None}

    log_n = np.log(ns)

    def _slope(vals: np.ndarray) -> float | None:
        if np.any(vals <= 0) or not np.isfinite(vals).all():
            return None
        coef = np.polyfit(log_n, np.log(vals), 1)
        return float(coef[0])

    # Detect saturation N*: first N step where local RMSE slope flattens above -0.15
    sat_n: int | None = None
    for i in range(len(ns) - 1):
        if rmses[i] > 0 and rmses[i + 1] > 0:
            local_slope = math.log(rmses[i + 1] / rmses[i]) / math.log(ns[i + 1] / ns[i])
            if local_slope > -0.15:
                sat_n = int(ns[i])
                break

    tarp_drift = None
    if tarp_ia_by_n is not None:
        valid = [float(v) for v in tarp_ia_by_n if v is not None and math.isfinite(v)]
        if len(valid) >= 2:
            tarp_drift = float(max(valid) - min(valid))

    return {
        "n_grid": [int(n) for n in ns],
        "bvm_rmse_slope": _slope(rmses),
        "bvm_std_slope": _slope(stds),
        "bvm_sqrt_n_rmse": [float(math.sqrt(n) * r) for n, r in zip(ns, rmses)],
        "saturation_n_star": sat_n,
        "latency_exp": _slope(np.maximum(ms, 1e-4)),
        "tarp_drift": tarp_drift,
    }


def compute_audc(shift_levels: Sequence[float], losses: Sequence[float]) -> float | None:
    """Area Under Degradation Curve (normalized trapezoidal integral of loss over shift_levels)."""
    if len(shift_levels) < 2:
        return None
    pairs = sorted(zip(shift_levels, losses), key=lambda p: p[0])
    xs = np.array([p[0] for p in pairs], dtype=np.float64)
    ys = np.array([p[1] for p in pairs], dtype=np.float64)
    span = float(xs[-1] - xs[0])
    if span <= 0 or not np.isfinite(ys).all():
        return None
    return float(np.trapezoid(ys, xs) / span)


def compute_ood_metrics(
    id_scores: Sequence[float | None],
    ood_scores: Sequence[float | None],
) -> dict[str, Any]:
    """Compute tie-safe AUROC/AUPRC using `sbi_diagnostics.compute_ood_detection_metrics`."""
    ids = [float(v) for v in id_scores if v is not None]
    oods = [float(v) for v in ood_scores if v is not None]
    if len(ids) < 2 or len(oods) < 2:
        return {"ood_auroc": None, "ood_auprc": None}
    rep = diag.compute_ood_detection_metrics(np.array(ids), np.array(oods))
    return {
        "ood_auroc": float(rep.auroc),
        "ood_auprc": float(rep.auprc),
    }


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with JSON-safe markers (allow_nan=False)."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj
