"""Multi-regime task generators for `apin.pfn_suite.v2` (4 Regimes / 3 Pillars).

Every generator is strictly deterministic from its integer seed, cleanly separates
visible context/query inputs from hidden truth & references, and caches Grade-B
Cascade MCMC references on disk by content hash so repeated prototyping runs are fast.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .cascade_ref import (
    NUM_HIER_BINOMIAL_GLMM,
    NUM_HIERARCHICAL_FUNNEL,
    NUM_LOGISTIC_REGRESSION,
    NUM_MISSING_MAR_REGRESSION,
    NUM_SPARSE_HORSESHOE,
    NUM_STUDENT_T_REGRESSION,
    has_numenomics_bin,
    sample_numenomics_cascade,
)
from .contracts import PosteriorTask, PredictiveTask

APIN_ROOT = Path(__file__).resolve().parents[2]
BNN_DATA_NPZ = APIN_ROOT / "models" / "bnn" / "regression_data.npz"
DEFAULT_REF_CACHE = Path(
    os.environ.get(
        "APIN_PFN_V2_REF_CACHE",
        str(Path(tempfile.gettempdir()) / "apin_pfn_v2_ref_cache"),
    )
)


def _derive_seed(base_seed: int, *parts: object) -> int:
    """Collision-free deterministic 31-bit integer seed derived from `(base_seed, *parts)`."""
    payload = "|".join([str(int(base_seed))] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _uniform_subsample_draws(draws: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly subsample pooled MCMC draws without chain-major head-slicing bias."""
    m = draws.shape[0]
    if m <= n_target:
        return np.array(draws, dtype=np.float64, copy=True)
    idx = rng.choice(m, size=n_target, replace=False)
    return np.ascontiguousarray(draws[idx], dtype=np.float64)


# ---------------------------------------------------------------------------
# Exact linear-algebra helpers
# ---------------------------------------------------------------------------


def _toeplitz_cov(d: int, rho: float, scales: np.ndarray | None = None) -> np.ndarray:
    idx = np.arange(d)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    if scales is None:
        return corr
    s = np.asarray(scales, dtype=np.float64)
    return (s[:, None] * corr) * s[None, :]


def _mvnorm_logpdf(points: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    d = mean.shape[0]
    c, lower = cho_factor(cov + 1e-10 * np.eye(d), lower=True)
    diff = (pts - mean[None, :]).T  # (d, K)
    sol = cho_solve((c, lower), diff)
    quad = np.sum(diff * sol, axis=0)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
    return -0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)


def _exact_conjugate_blr(
    X: np.ndarray,
    y: np.ndarray,
    sigma_obs: float,
    prior_mean: np.ndarray,
    prior_cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    d = X.shape[1]
    prior_prec = np.linalg.inv(prior_cov)
    inv_var = 1.0 / (sigma_obs * sigma_obs)
    post_prec = prior_prec + inv_var * (X.T @ X)
    c, lower = cho_factor(post_prec, lower=True)
    post_cov = cho_solve((c, lower), np.eye(d))
    post_cov = 0.5 * (post_cov + post_cov.T)
    rhs = prior_prec @ prior_mean + inv_var * (X.T @ y)
    post_mean = cho_solve((c, lower), rhs)
    return post_mean, post_cov


def _laplace_is_logistic(
    X: np.ndarray,
    y: np.ndarray,
    prior_sd: float,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact large-N logistic posterior via Newton-Laplace + Student-t5 Self-Normalized IS."""
    d = X.shape[1]
    inv_p2 = 1.0 / (prior_sd * prior_sd)

    def neg_log_post(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        p = expit(eta)
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        val = nll + 0.5 * inv_p2 * float(beta @ beta)
        grad = X.T @ (p - y) + inv_p2 * beta
        return val, grad

    res = minimize(neg_log_post, np.zeros(d), jac=True, method="BFGS")
    mu = res.x
    p_map = expit(X @ mu)
    w = np.maximum(p_map * (1.0 - p_map), 1e-8)
    H = (X.T * w) @ X + inv_p2 * np.eye(d)
    c, lower = cho_factor(H, lower=True)
    cov = cho_solve((c, lower), np.eye(d))
    cov = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))

    # Oversample 4x with Student-t(df=8) proposal and systematic-resample by exact IS weights
    m_prop = max(2048, 4 * n_draws)
    df = 8.0
    z = rng.normal(size=(m_prop, d))
    chi = rng.chisquare(df, size=m_prop)
    scale = np.sqrt(df / chi)
    props = mu[None, :] + (z @ L.T) * scale[:, None]

    # Exact target log-density
    etas = props @ X.T  # (m_prop, N)
    log_lik = np.sum(etas * y[None, :] - np.logaddexp(0.0, etas), axis=1)
    log_prior = -0.5 * inv_p2 * np.sum(props * props, axis=1)
    # Student-t proposal log-density up to constant
    quad_prop = np.sum(z * z, axis=1) * (df / chi)
    log_prop = -0.5 * (df + d) * np.log1p(quad_prop / df)
    log_w = log_lik + log_prior - log_prop
    log_w -= logsumexp(log_w)
    weights = np.exp(log_w)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u = (rng.random() + np.arange(n_draws)) / n_draws
    idx = np.minimum(np.searchsorted(cdf, u), m_prop - 1)
    return props[idx]


# ---------------------------------------------------------------------------
# Regime 1 / Pillar 1: Joint Multivariate Posteriors (d = 2..32, Track A)
# ---------------------------------------------------------------------------


def make_corr_gauss_task(
    seed: int,
    *,
    d: int = 8,
    n_context: int = 64,
    cond_number: float = 100.0,
    rho: float = 0.85,
    sigma_obs: float = 0.5,
    split: str = "test",
    n_ref_draws: int = 512,
    family_id: str | None = None,
    pillar: str = "P1_joint_multivariate",
    regime: str = "R1_joint_multivariate",
    shift_level: float = 0.0,
    nominal_family_id: str | None = None,
    prior_scale_mult: float = 1.0,
    prior_mean_shift: float = 0.0,
    t_contamination_frac: float = 0.0,
    t_df: float = 2.5,
    outlier_frac: float = 0.0,
    outlier_mag: float = 10.0,
    include_ref: bool = True,
    base_seed: int | None = None,
) -> PosteriorTask:
    rng_base = np.random.default_rng(base_seed if base_seed is not None else seed)
    rng_noise = np.random.default_rng(_derive_seed(seed, "noise", shift_level)) if base_seed is not None else rng_base
    fid = family_id or f"r1_corr_gauss_d{d}"
    # Anisotropic Toeplitz(rho=0.65) feature covariance scaled geometrically by eig_scales
    eig_scales = np.geomspace(1.0, 1.0 / math.sqrt(cond_number), d)
    cov_x = _toeplitz_cov(d, rho=0.65, scales=eig_scales)
    Lx = np.linalg.cholesky(cov_x + 1e-10 * np.eye(d))
    X = rng_base.normal(size=(n_context, d)) @ Lx.T

    prior_cov_nom = _toeplitz_cov(d, rho=rho)
    prior_mean_nom = np.zeros(d)
    prior_cov_true = (prior_scale_mult**2) * prior_cov_nom
    prior_mean_true = np.full(d, prior_mean_shift)

    L_nom = np.linalg.cholesky(prior_cov_nom + 1e-10 * np.eye(d))
    z_theta = rng_base.normal(size=d)
    theta_true = prior_mean_true + prior_scale_mult * (L_nom @ z_theta)

    eps = rng_base.normal(scale=sigma_obs, size=n_context)
    contaminated = t_contamination_frac > 0.0 or outlier_frac > 0.0
    if t_contamination_frac > 0.0:
        n_t = max(1, int(round(t_contamination_frac * n_context)))
        t_idx = rng_noise.choice(n_context, size=n_t, replace=False)
        eps[t_idx] = sigma_obs * rng_noise.standard_t(t_df, size=n_t)
    if outlier_frac > 0.0:
        n_out = max(1, int(round(outlier_frac * n_context)))
        o_idx = rng_noise.choice(n_context, size=n_out, replace=False)
        signs = rng_noise.choice([-1.0, 1.0], size=n_out)
        eps[o_idx] += signs * outlier_mag * sigma_obs
    y = X @ theta_true + eps

    ref_draws = ref_mean = ref_cov = ref_lp = prior_draws = None
    ref_grade = "C" if contaminated else "A"
    if include_ref:
        ref_rng = np.random.default_rng(_derive_seed(seed, "ref"))
        # Prior draws match the true DGP prior so energy_skill is consistent under prior shift
        L_true = np.linalg.cholesky(prior_cov_true + 1e-10 * np.eye(d))
        prior_draws = prior_mean_true[None, :] + ref_rng.normal(size=(n_ref_draws, d)) @ L_true.T
        if not contaminated:
            # Exact Grade-A conjugate posterior under true Gaussian DGP (nominal or shifted prior)
            post_mean, post_cov = _exact_conjugate_blr(X, y, sigma_obs, prior_mean_true, prior_cov_true)
            L_post = np.linalg.cholesky(post_cov + 1e-10 * np.eye(d))
            ref_draws = post_mean[None, :] + ref_rng.normal(size=(n_ref_draws, d)) @ L_post.T
            ref_mean = post_mean
            ref_cov = post_cov
            ref_lp = lambda pts, m=post_mean, c=post_cov: _mvnorm_logpdf(pts, m, c)

    return PosteriorTask(
        task_id=f"{fid}_s{seed}_n{n_context}",
        family_id=fid,
        pillar=pillar,  # type: ignore[arg-type]
        regime=regime,  # type: ignore[arg-type]
        split=split,  # type: ignore[arg-type]
        reference_grade=ref_grade,  # type: ignore[arg-type]
        context_x=X,
        context_y=y,
        theta_dim=d,
        theta_names=tuple(f"beta[{j}]" for j in range(d)),
        prior_token={
            "kind": "mv_normal_toeplitz",
            "dim": d,
            "rho": rho,
            "scale": 1.0,
            "sigma_obs": sigma_obs,
        },
        theta_true=theta_true,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        reference_log_prob=ref_lp,
        prior_draws=prior_draws,
        is_ood=(shift_level > 0.0 and nominal_family_id is not None),
        shift_level=shift_level,
        nominal_family_id=nominal_family_id,
        oracle_spec={
            "kind": "conjugate_blr",
            "sigma_obs": sigma_obs,
            "prior_mean": prior_mean_true.tolist(),
            "prior_cov": prior_cov_true.tolist(),
            "nominal_prior_mean": prior_mean_nom.tolist(),
            "nominal_prior_cov": prior_cov_nom.tolist(),
            "contaminated": contaminated,
        },
    )


def make_banana_d8_task(
    seed: int,
    *,
    d: int = 8,
    n_context: int = 64,
    bend: float = 0.65,
    sigma_obs: float = 0.45,
    split: str = "test",
    n_ref_draws: int = 512,
    include_ref: bool = True,
) -> PosteriorTask:
    """Exact Grade-A twisted banana posterior in R^d via volume-preserving diffeomorphism.

    Latent z ~ N(0, Sigma_0), theta_0 = z_0, theta_k = z_k + b_k * (z_0^2 - 1) for k >= 1.
    Observations y = X @ z + eps are nonlinear in theta (`z_k = theta_k - b_k*(theta_0^2 - 1)`),
    with unit Jacobian everywhere, yielding an exact curved non-Gaussian posterior in theta!
    """
    rng = np.random.default_rng(seed)
    b = np.array([bend * ((-1.0) ** k) for k in range(1, d)], dtype=np.float64)
    # Keep coordinate 0 moderately informative so posterior z_0 retains noticeable spread (~0.55)
    # and the quadratic banana ridge curves strongly!
    x_scales = np.ones(d)
    x_scales[0] = 0.22
    cov_x = _toeplitz_cov(d, rho=0.4, scales=x_scales)
    Lx = np.linalg.cholesky(cov_x + 1e-10 * np.eye(d))
    X = rng.normal(size=(n_context, d)) @ Lx.T

    prior_cov_z = _toeplitz_cov(d, rho=0.6)
    Lz = np.linalg.cholesky(prior_cov_z + 1e-10 * np.eye(d))
    z_true = Lz @ rng.normal(size=d)

    def z_to_theta(z: np.ndarray) -> np.ndarray:
        out = np.array(z, dtype=np.float64, copy=True)
        if out.ndim == 1:
            out[1:] = out[1:] + b * (out[0] ** 2 - 1.0)
        else:
            out[:, 1:] = out[:, 1:] + (out[:, 0:1] ** 2 - 1.0) * b[None, :]
        return out

    def theta_to_z(theta: np.ndarray) -> np.ndarray:
        out = np.array(theta, dtype=np.float64, copy=True)
        if out.ndim == 1:
            out[1:] = out[1:] - b * (out[0] ** 2 - 1.0)
        else:
            out[:, 1:] = out[:, 1:] - (out[:, 0:1] ** 2 - 1.0) * b[None, :]
        return out

    theta_true = z_to_theta(z_true)
    y = X @ z_true + rng.normal(scale=sigma_obs, size=n_context)

    ref_draws = ref_mean = ref_cov = ref_lp = prior_draws = None
    if include_ref:
        post_mean_z, post_cov_z = _exact_conjugate_blr(X, y, sigma_obs, np.zeros(d), prior_cov_z)
        L_post = np.linalg.cholesky(post_cov_z + 1e-10 * np.eye(d))
        ref_rng = np.random.default_rng(seed + 20_000_033)
        z_draws = post_mean_z[None, :] + ref_rng.normal(size=(n_ref_draws, d)) @ L_post.T
        ref_draws = z_to_theta(z_draws)
        ref_mean = np.mean(ref_draws, axis=0)
        ref_cov = np.cov(ref_draws, rowvar=False)
        ref_lp = lambda pts, mz=post_mean_z, cz=post_cov_z: _mvnorm_logpdf(theta_to_z(pts), mz, cz)
        z_prior = ref_rng.normal(size=(n_ref_draws, d)) @ Lz.T
        prior_draws = z_to_theta(z_prior)

    return PosteriorTask(
        task_id=f"r1_banana_d{d}_s{seed}",
        family_id=f"r1_banana_d{d}",
        pillar="P1_joint_multivariate",
        regime="R1_joint_multivariate",
        split=split,  # type: ignore[arg-type]
        reference_grade="A",
        context_x=X,
        context_y=y,
        theta_dim=d,
        theta_names=tuple(f"theta[{j}]" for j in range(d)),
        theta_true=theta_true,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        reference_log_prob=ref_lp,
        prior_draws=prior_draws,
        oracle_spec={
            "kind": "banana_diffeo",
            "bend": bend,
            "sigma_obs": sigma_obs,
            "prior_cov_z": prior_cov_z.tolist(),
        },
    )


def make_multimodal_d8_task(
    seed: int,
    *,
    d: int = 8,
    n_context: int = 64,
    sigma_obs: float = 0.5,
    split: str = "test",
    n_ref_draws: int = 512,
    include_ref: bool = True,
) -> PosteriorTask:
    """Exact Grade-A 4-mode asymmetric mixture posterior in R^8 with data-dependent mode weights."""
    rng = np.random.default_rng(seed)
    # 4 well-separated modes on coordinates (0, 1); coords 2..7 informative & correlated
    mode_centers = np.zeros((4, d), dtype=np.float64)
    mode_centers[0, :2] = [-2.5, -2.5]
    mode_centers[1, :2] = [-2.5, +2.5]
    mode_centers[2, :2] = [+2.5, -2.5]
    mode_centers[3, :2] = [+2.5, +2.5]
    prior_weights = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float64)
    comp_cov = 0.35**2 * _toeplitz_cov(d, rho=0.5)
    L_comp = np.linalg.cholesky(comp_cov + 1e-10 * np.eye(d))

    # Calibrated SNR (~1 nat between ±2.5 modes) shifts posterior weights from prior while keeping all 4 modes alive!
    x_scales = np.ones(d)
    x_scales[:2] = 0.018
    X = rng.normal(size=(n_context, d)) * x_scales[None, :]

    true_c = int(rng.choice(4, p=prior_weights))
    theta_true = mode_centers[true_c] + L_comp @ rng.normal(size=d)
    y = X @ theta_true + rng.normal(scale=sigma_obs, size=n_context)

    ref_draws = ref_mean = ref_cov = ref_lp = prior_draws = None
    if include_ref:
        # Exact conjugate Gaussian-mixture posterior!
        log_ev = np.zeros(4)
        post_means = []
        post_covs = []
        for c in range(4):
            pm, pc = _exact_conjugate_blr(X, y, sigma_obs, mode_centers[c], comp_cov)
            post_means.append(pm)
            post_covs.append(pc)
            # Marginal likelihood y ~ N(X m_c, X Sigma_0 X^T + sigma^2 I) via Woodbury / direct
            cov_y = X @ comp_cov @ X.T + (sigma_obs**2) * np.eye(n_context)
            log_ev[c] = math.log(prior_weights[c]) + float(
                _mvnorm_logpdf(y[None, :], X @ mode_centers[c], cov_y)[0]
            )
        log_w = log_ev - logsumexp(log_ev)
        post_w = np.exp(log_w)

        ref_rng = np.random.default_rng(seed + 30_000_047)
        comps = ref_rng.choice(4, size=n_ref_draws, p=post_w)
        ref_draws = np.empty((n_ref_draws, d), dtype=np.float64)
        for c in range(4):
            mask = comps == c
            if np.any(mask):
                Lc = np.linalg.cholesky(post_covs[c] + 1e-10 * np.eye(d))
                ref_draws[mask] = post_means[c][None, :] + ref_rng.normal(size=(int(mask.sum()), d)) @ Lc.T
        ref_mean = np.sum(post_w[:, None] * np.array(post_means), axis=0)
        ref_cov = np.cov(ref_draws, rowvar=False)

        def _mix_lp(pts: np.ndarray, lw=log_w, pms=post_means, pcs=post_covs) -> np.ndarray:
            arr = np.atleast_2d(pts)
            lps = np.stack([lw[c] + _mvnorm_logpdf(arr, pms[c], pcs[c]) for c in range(4)], axis=0)
            return logsumexp(lps, axis=0)

        ref_lp = _mix_lp
        p_comps = ref_rng.choice(4, size=n_ref_draws, p=prior_weights)
        prior_draws = mode_centers[p_comps] + ref_rng.normal(size=(n_ref_draws, d)) @ L_comp.T

    return PosteriorTask(
        task_id=f"r1_multimodal_d{d}_s{seed}",
        family_id=f"r1_multimodal_d{d}",
        pillar="P1_joint_multivariate",
        regime="R1_joint_multivariate",
        split=split,  # type: ignore[arg-type]
        reference_grade="A",
        context_x=X,
        context_y=y,
        theta_dim=d,
        theta_names=tuple(f"theta[{j}]" for j in range(d)),
        theta_true=theta_true,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        reference_log_prob=ref_lp,
        prior_draws=prior_draws,
        mode_centers=mode_centers,
        oracle_spec={
            "kind": "gmm_blr",
            "mode_centers": mode_centers.tolist(),
            "prior_weights": prior_weights.tolist(),
            "comp_cov": comp_cov.tolist(),
            "sigma_obs": sigma_obs,
        },
    )


def make_funnel_hier_d10_task(
    seed: int,
    *,
    sigma_obs: float = 0.5,
    split: str = "test",
    n_ref_draws: int = 512,
    include_ref: bool = True,
    cache_dir: Path | str | None = DEFAULT_REF_CACHE,
) -> PosteriorTask:
    """Grade-B hierarchical 8-schools funnel (d=10: mu, log_tau, theta_0..7) via Cascade MCMC."""
    rng = np.random.default_rng(seed)
    G = 8
    sizes = np.array([1, 1, 2, 2, 5, 5, 10, 14], dtype=np.int64)
    group_ids = np.repeat(np.arange(G, dtype=np.int64), sizes)
    n_obs = len(group_ids)

    mu = float(rng.normal(0.0, 2.0))
    log_tau = float(rng.normal(0.0, 0.75))
    tau = math.exp(log_tau)
    theta_g = mu + tau * rng.normal(size=G)
    y = theta_g[group_ids] + rng.normal(scale=sigma_obs, size=n_obs)

    theta_true = np.concatenate(([mu, log_tau], theta_g))
    # Visible context: one-hot group indicator + log group size
    X = np.eye(G, dtype=np.float64)[group_ids]
    param_names = ("mu", "log_tau") + tuple(f"theta_out[{g}]" for g in range(G))

    ref_draws = ref_mean = ref_cov = prior_draws = None
    ref_grade = "B"
    cascade_diag: dict[str, object] | None = None
    if include_ref:
        res = sample_numenomics_cascade(
            NUM_HIERARCHICAL_FUNNEL,
            {"G": G, "Obs": n_obs, "y": y.tolist(), "group": group_ids.tolist(), "sigma_obs": sigma_obs},
            param_names,
            chains=4,
            warmup=400,
            draws=max(250, n_ref_draws // 4),
            seed=seed + 100,
            cache_dir=cache_dir,
        )
        cascade_diag = {
            "ok": res.ok,
            "max_rhat": res.max_rhat,
            "min_ess_bulk": res.min_ess_bulk,
            "divergences": res.divergences,
        }
        prng = np.random.default_rng(_derive_seed(seed, "funnel_ref"))
        if res.ok:
            ref_draws = _uniform_subsample_draws(res.draws, n_ref_draws, prng)
            ref_mean = np.mean(ref_draws, axis=0)
            ref_cov = np.cov(ref_draws, rowvar=False)
        else:
            ref_grade = "C"
        p_mu = prng.normal(0.0, 2.0, size=n_ref_draws)
        p_lt = prng.normal(0.0, 0.75, size=n_ref_draws)
        p_th = p_mu[:, None] + np.exp(p_lt)[:, None] * prng.normal(size=(n_ref_draws, G))
        prior_draws = np.column_stack((p_mu, p_lt, p_th))

    return PosteriorTask(
        task_id=f"r1_funnel_hier_d10_s{seed}",
        family_id="r1_funnel_hier_d10",
        pillar="P1_joint_multivariate",
        regime="R1_joint_multivariate",
        split=split,  # type: ignore[arg-type]
        reference_grade=ref_grade,  # type: ignore[arg-type]
        context_x=X,
        context_y=y,
        theta_dim=10,
        theta_names=param_names,
        group_ids=group_ids,
        theta_true=theta_true,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        prior_draws=prior_draws,
        oracle_spec={
            "kind": "cascade_num",
            "num_source": NUM_HIERARCHICAL_FUNNEL,
            "data": {"G": G, "Obs": n_obs, "y": y.tolist(), "group": group_ids.tolist(), "sigma_obs": sigma_obs},
            "param_names": list(param_names),
            "cascade_diagnostics": cascade_diag,
        },
    )


def make_horseshoe_d16_task(
    seed: int,
    *,
    d: int = 16,
    n_context: int = 64,
    sigma_obs: float = 0.5,
    tau0: float = 0.25,
    split: str = "test",
    n_ref_draws: int = 512,
    include_ref: bool = True,
    cache_dir: Path | str | None = DEFAULT_REF_CACHE,
) -> PosteriorTask:
    """Grade-B 16D regularized Finnish Horseshoe sparse regression with correlated predictors."""
    rng = np.random.default_rng(seed)
    cov_x = _toeplitz_cov(d, rho=0.6)
    Lx = np.linalg.cholesky(cov_x + 1e-10 * np.eye(d))
    X = rng.normal(size=(n_context, d)) @ Lx.T

    def _draw_prior(r: np.random.Generator, n: int) -> np.ndarray:
        tau = np.abs(r.standard_cauchy(size=(n, 1))) * tau0
        c2 = 4.0 * (2.0 / r.gamma(2.0, 1.0, size=(n, 1)))
        lam = np.abs(r.standard_cauchy(size=(n, d)))
        z = r.normal(size=(n, d))
        lam_tilde = np.sqrt(c2 * lam * lam / (c2 + tau * tau * lam * lam))
        return tau * lam_tilde * z

    theta_true = _draw_prior(rng, 1)[0]
    y = X @ theta_true + rng.normal(scale=sigma_obs, size=n_context)
    param_names = tuple(f"beta_out[{j}]" for j in range(d))

    ref_draws = ref_mean = ref_cov = prior_draws = None
    ref_grade = "B"
    cascade_diag: dict[str, object] | None = None
    if include_ref:
        res = sample_numenomics_cascade(
            NUM_SPARSE_HORSESHOE,
            {"N": n_context, "D": d, "X": X.tolist(), "y": y.tolist(), "sigma_obs": sigma_obs, "tau0": tau0},
            param_names,
            chains=4,
            warmup=500,
            draws=max(250, n_ref_draws // 4),
            seed=seed + 200,
            cache_dir=cache_dir,
        )
        cascade_diag = {
            "ok": res.ok,
            "max_rhat": res.max_rhat,
            "min_ess_bulk": res.min_ess_bulk,
            "divergences": res.divergences,
        }
        prng = np.random.default_rng(_derive_seed(seed, "horseshoe_ref"))
        if res.ok:
            ref_draws = _uniform_subsample_draws(res.draws, n_ref_draws, prng)
            ref_mean = np.mean(ref_draws, axis=0)
            ref_cov = np.cov(ref_draws, rowvar=False)
        else:
            ref_grade = "C"
        prior_draws = _draw_prior(prng, n_ref_draws)

    return PosteriorTask(
        task_id=f"r1_horseshoe_d{d}_s{seed}",
        family_id=f"r1_horseshoe_d{d}",
        pillar="P1_joint_multivariate",
        regime="R1_joint_multivariate",
        split=split,  # type: ignore[arg-type]
        reference_grade=ref_grade,  # type: ignore[arg-type]
        context_x=X,
        context_y=y,
        theta_dim=d,
        theta_names=param_names,
        theta_true=theta_true,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        prior_draws=prior_draws,
        oracle_spec={
            "kind": "cascade_num",
            "num_source": NUM_SPARSE_HORSESHOE,
            "data": {"N": n_context, "D": d, "X": X.tolist(), "y": y.tolist(), "sigma_obs": sigma_obs, "tau0": tau0},
            "param_names": list(param_names),
            "cascade_diagnostics": cascade_diag,
        },
    )


def make_missing_mar_d8_task(
    seed: int,
    *,
    d: int = 8,
    n_context: int = 64,
    miss_rate: float = 0.30,
    sigma_obs: float = 0.5,
    prior_sd: float = 1.0,
    split: str = "test",
    n_ref_draws: int = 512,
    include_ref: bool = True,
    cache_dir: Path | str | None = DEFAULT_REF_CACHE,
) -> PosteriorTask:
    """Grade-B exact marginalized MAR missing-data regression posterior (d=8)."""
    rng = np.random.default_rng(seed)
    Sigma = _toeplitz_cov(d, rho=0.65)
    Lx = np.linalg.cholesky(Sigma + 1e-10 * np.eye(d))
    X_full = rng.normal(size=(n_context, d)) @ Lx.T
    theta_true = rng.normal(scale=prior_sd, size=d)
    y = X_full @ theta_true + rng.normal(scale=sigma_obs, size=n_context)

    # MAR missingness on columns 1..d-1 driven by always-observed column 0
    logit_bias = math.log(miss_rate / max(1e-4, 1.0 - miss_rate))
    p_miss = expit(logit_bias + 0.7 * X_full[:, 0:1])
    mask = np.ones((n_context, d), dtype=np.float64)
    mask[:, 1:] = (rng.random((n_context, d - 1)) >= p_miss).astype(np.float64)
    X_visible = X_full * mask

    # Exact marginalized conditional mean & conditional variance Cholesky per row
    X_cond = np.zeros((n_context, d), dtype=np.float64)
    C_chol = np.zeros((n_context, d, d), dtype=np.float64)
    for i in range(n_context):
        obs = np.flatnonzero(mask[i] > 0.5)
        mis = np.flatnonzero(mask[i] <= 0.5)
        X_cond[i, obs] = X_full[i, obs]
        if len(mis) > 0:
            S_oo = Sigma[np.ix_(obs, obs)]
            S_mo = Sigma[np.ix_(mis, obs)]
            S_mm = Sigma[np.ix_(mis, mis)]
            gain = np.linalg.solve(S_oo, S_mo.T).T
            X_cond[i, mis] = gain @ X_full[i, obs]
            C_mm = S_mm - gain @ S_mo.T
            L_mm = np.linalg.cholesky(C_mm + 1e-10 * np.eye(len(mis)))
            C_chol[i][np.ix_(mis, mis)] = L_mm.T

    param_names = tuple(f"beta[{j}]" for j in range(d))
    ref_draws = ref_mean = ref_cov = prior_draws = None
    if include_ref:
        res = sample_numenomics_cascade(
            NUM_MISSING_MAR_REGRESSION,
            {
                "N": n_context,
                "D": d,
                "X_cond": X_cond.tolist(),
                "C_chol": C_chol.tolist(),
                "y": y.tolist(),
                "sigma_obs": sigma_obs,
                "prior_sd": prior_sd,
            },
            param_names,
            chains=4,
            warmup=400,
            draws=max(250, n_ref_draws // 4),
            seed=seed + 300,
            cache_dir=cache_dir,
        )
        ref_grade = "B" if res.ok else "C"
        prng = np.random.default_rng(_derive_seed(seed, "missing_mar_ref"))
        if res.ok:
            ref_draws = _uniform_subsample_draws(res.draws, n_ref_draws, prng)
            ref_mean = np.mean(ref_draws, axis=0)
            ref_cov = np.cov(ref_draws, rowvar=False)
        prior_draws = prng.normal(scale=prior_sd, size=(n_ref_draws, d))
        cascade_diag = {
            "ok": res.ok,
            "max_rhat": res.max_rhat,
            "min_ess_bulk": res.min_ess_bulk,
            "divergences": res.divergences,
        }
    else:
        ref_grade = "B"
        cascade_diag = None

    return PosteriorTask(
        task_id=f"r1_missing_mar_d{d}_s{seed}",
        family_id=f"r1_missing_mar_d{d}",
        pillar="P3_real_hier_missing_ood",
        regime="R1_joint_multivariate",
        split=split,  # type: ignore[arg-type]
        reference_grade=ref_grade,  # type: ignore[arg-type]
        context_x=X_visible,
        context_y=y,
        theta_dim=d,
        theta_names=param_names,
        context_mask=mask,
        theta_true=theta_true,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        prior_draws=prior_draws,
        oracle_spec={
            "kind": "cascade_num",
            "num_source": NUM_MISSING_MAR_REGRESSION,
            "data": {
                "N": n_context,
                "D": d,
                "X_cond": X_cond.tolist(),
                "C_chol": C_chol.tolist(),
                "y": y.tolist(),
                "sigma_obs": sigma_obs,
                "prior_sd": prior_sd,
            },
            "param_names": list(param_names),
            "cascade_diagnostics": cascade_diag,
        },
    )


def make_heavy_t_corr_d8_task(
    seed: int,
    *,
    d: int = 8,
    n_context: int = 64,
    nu: float = 2.5,
    sigma_obs: float = 0.5,
    prior_sd: float = 1.0,
    split: str = "test",
    n_ref_draws: int = 512,
    include_ref: bool = True,
    cache_dir: Path | str | None = DEFAULT_REF_CACHE,
) -> PosteriorTask:
    """Grade-B correlated heavy-tailed Student-t(nu=2.5) regression posterior (d=8)."""
    rng = np.random.default_rng(seed)
    Lx = np.linalg.cholesky(_toeplitz_cov(d, rho=0.7) + 1e-10 * np.eye(d))
    X = rng.normal(size=(n_context, d)) @ Lx.T
    theta_true = rng.normal(scale=prior_sd, size=d)
    y = X @ theta_true + sigma_obs * rng.standard_t(nu, size=n_context)
    param_names = tuple(f"beta[{j}]" for j in range(d))

    ref_draws = ref_mean = ref_cov = prior_draws = None
    ref_grade = "B"
    cascade_diag: dict[str, object] | None = None
    if include_ref:
        res = sample_numenomics_cascade(
            NUM_STUDENT_T_REGRESSION,
            {"N": n_context, "D": d, "X": X.tolist(), "y": y.tolist(), "nu": nu, "sigma_obs": sigma_obs, "prior_sd": prior_sd},
            param_names,
            chains=4,
            warmup=400,
            draws=max(250, n_ref_draws // 4),
            seed=seed + 400,
            cache_dir=cache_dir,
        )
        cascade_diag = {
            "ok": res.ok,
            "max_rhat": res.max_rhat,
            "min_ess_bulk": res.min_ess_bulk,
            "divergences": res.divergences,
        }
        prng = np.random.default_rng(_derive_seed(seed, "heavy_t_ref"))
        if res.ok:
            ref_draws = _uniform_subsample_draws(res.draws, n_ref_draws, prng)
            ref_mean = np.mean(ref_draws, axis=0)
            ref_cov = np.cov(ref_draws, rowvar=False)
        else:
            ref_grade = "C"
        prior_draws = prng.normal(scale=prior_sd, size=(n_ref_draws, d))

    return PosteriorTask(
        task_id=f"r1_heavy_t_corr_d{d}_s{seed}",
        family_id=f"r1_heavy_t_corr_d{d}",
        pillar="P1_joint_multivariate",
        regime="R1_joint_multivariate",
        split=split,  # type: ignore[arg-type]
        reference_grade=ref_grade,  # type: ignore[arg-type]
        context_x=X,
        context_y=y,
        theta_dim=d,
        theta_names=param_names,
        theta_true=theta_true,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        prior_draws=prior_draws,
        oracle_spec={
            "kind": "cascade_num",
            "num_source": NUM_STUDENT_T_REGRESSION,
            "data": {"N": n_context, "D": d, "X": X.tolist(), "y": y.tolist(), "nu": nu, "sigma_obs": sigma_obs, "prior_sd": prior_sd},
            "param_names": list(param_names),
            "cascade_diagnostics": cascade_diag,
        },
    )


# ---------------------------------------------------------------------------
# Regime 2 / Pillar 2: Context-Size Scaling & BvM Asymptotics (Paired Nested Streams)
# ---------------------------------------------------------------------------


def make_bvm_linear_ladder(
    seed: int,
    n_grid: Sequence[int] = (10, 50, 200, 1000, 5000, 10000),
    *,
    d: int = 8,
    sigma_obs: float = 0.6,
    n_ref_draws: int = 512,
    include_ref: bool = True,
) -> list[PosteriorTask]:
    """Paired nested stream for conjugate BLR across N_ctx = 10 -> 10,000."""
    n_max = max(n_grid)
    rng = np.random.default_rng(seed)
    Lx = np.linalg.cholesky(_toeplitz_cov(d, rho=0.5) + 1e-10 * np.eye(d))
    X_full = rng.normal(size=(n_max, d)) @ Lx.T
    prior_cov = _toeplitz_cov(d, rho=0.5)
    Lp = np.linalg.cholesky(prior_cov + 1e-10 * np.eye(d))
    theta_true = Lp @ rng.normal(size=d)
    y_full = X_full @ theta_true + rng.normal(scale=sigma_obs, size=n_max)

    tasks: list[PosteriorTask] = []
    for n in n_grid:
        Xn, yn = X_full[:n], y_full[:n]
        ref_draws = ref_mean = ref_cov = ref_lp = prior_draws = None
        if include_ref:
            pm, pc = _exact_conjugate_blr(Xn, yn, sigma_obs, np.zeros(d), prior_cov)
            Lc = np.linalg.cholesky(pc + 1e-10 * np.eye(d))
            rrng = np.random.default_rng(seed * 31 + n)
            ref_draws = pm[None, :] + rrng.normal(size=(n_ref_draws, d)) @ Lc.T
            ref_mean, ref_cov = pm, pc
            ref_lp = lambda pts, m=pm, c=pc: _mvnorm_logpdf(pts, m, c)
            prior_draws = rrng.normal(size=(n_ref_draws, d)) @ Lp.T
        tasks.append(
            PosteriorTask(
                task_id=f"r2_bvm_linear_d{d}_s{seed}_n{n}",
                family_id=f"r2_bvm_linear_d{d}",
                pillar="P2_context_scaling_bvm",
                regime="R2_context_scaling_bvm",
                split="test",
                reference_grade="A",
                context_x=Xn,
                context_y=yn,
                theta_dim=d,
                theta_names=tuple(f"beta[{j}]" for j in range(d)),
                theta_true=theta_true,
                reference_draws=ref_draws,
                reference_mean=ref_mean,
                reference_cov=ref_cov,
                reference_log_prob=ref_lp,
                prior_draws=prior_draws,
                oracle_spec={
                    "kind": "conjugate_blr",
                    "sigma_obs": sigma_obs,
                    "prior_mean": np.zeros(d).tolist(),
                    "prior_cov": prior_cov.tolist(),
                },
            )
        )
    return tasks


def make_bvm_logistic_ladder(
    seed: int,
    n_grid: Sequence[int] = (10, 50, 200, 1000, 5000, 10000),
    *,
    d: int = 8,
    prior_sd: float = 1.0,
    n_ref_draws: int = 512,
    include_ref: bool = True,
    use_cascade: bool | None = None,
    cache_dir: Path | str | None = DEFAULT_REF_CACHE,
) -> list[PosteriorTask]:
    """Paired nested stream for non-conjugate correlated logistic regression (N = 10 -> 10,000)."""
    use_casc = has_numenomics_bin() if use_cascade is None else bool(use_cascade)
    n_max = max(n_grid)
    rng = np.random.default_rng(seed)
    Lx = np.linalg.cholesky(_toeplitz_cov(d, rho=0.5) + 1e-10 * np.eye(d))
    X_full = rng.normal(size=(n_max, d)) @ Lx.T
    theta_true = rng.normal(scale=0.6 * prior_sd, size=d)
    y_full = (rng.random(n_max) < expit(X_full @ theta_true)).astype(np.float64)
    param_names = tuple(f"beta[{j}]" for j in range(d))

    tasks: list[PosteriorTask] = []
    for n in n_grid:
        Xn, yn = X_full[:n], y_full[:n]
        ref_draws = ref_mean = ref_cov = prior_draws = None
        ref_grade = "B"
        ref_method = "laplace_snis"
        cascade_diag: dict[str, object] | None = None
        if include_ref:
            rrng = np.random.default_rng(_derive_seed(seed, "bvm_logistic_ref", n))
            if use_casc and n <= 500:
                res = sample_numenomics_cascade(
                    NUM_LOGISTIC_REGRESSION,
                    {"N": n, "D": d, "X": Xn.tolist(), "y": yn.astype(int).tolist(), "prior_sd": prior_sd},
                    param_names,
                    chains=4,
                    warmup=400,
                    draws=max(250, n_ref_draws // 4),
                    seed=seed + n,
                    cache_dir=cache_dir,
                )
                ref_method = "cascade_mcmc"
                cascade_diag = {
                    "ok": res.ok,
                    "max_rhat": res.max_rhat,
                    "min_ess_bulk": res.min_ess_bulk,
                    "divergences": res.divergences,
                }
                if res.ok:
                    ref_draws = _uniform_subsample_draws(res.draws, n_ref_draws, rrng)
                else:
                    ref_grade = "C"
            else:
                ref_draws = _laplace_is_logistic(Xn, yn, prior_sd, n_ref_draws, rrng)
            if ref_draws is not None:
                ref_mean = np.mean(ref_draws, axis=0)
                ref_cov = np.cov(ref_draws, rowvar=False)
            prior_draws = rrng.normal(scale=prior_sd, size=(n_ref_draws, d))
        tasks.append(
            PosteriorTask(
                task_id=f"r2_bvm_logistic_d{d}_s{seed}_n{n}",
                family_id=f"r2_bvm_logistic_d{d}",
                pillar="P2_context_scaling_bvm",
                regime="R2_context_scaling_bvm",
                split="test",
                reference_grade=ref_grade,  # type: ignore[arg-type]
                context_x=Xn,
                context_y=yn,
                theta_dim=d,
                theta_names=param_names,
                theta_true=theta_true,
                reference_draws=ref_draws,
                reference_mean=ref_mean,
                reference_cov=ref_cov,
                prior_draws=prior_draws,
                oracle_spec={
                    "kind": "logistic_laplace_is",
                    "prior_sd": prior_sd,
                    "reference_method": ref_method,
                    "cascade_diagnostics": cascade_diag,
                },
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Regime 3 / Pillar 3b: Misspecification & OOD Stress Curves (Zero Retraining)
# ---------------------------------------------------------------------------


def make_r3_ood_track_a_suite(
    seeds: Sequence[int],
    *,
    n_ref_draws: int = 512,
) -> dict[str, list[PosteriorTask]]:
    """Generate paired, collision-free Track-A OOD stress curves sharing `r1_corr_gauss_d8`."""
    out: dict[str, list[PosteriorTask]] = {
        "r3_heavy_tail_t3": [],
        "r3_prior_scale_shift": [],
        "r3_outliers_10pct": [],
    }
    for idx, s in enumerate(seeds):
        ht_base = _derive_seed(s, "r3_heavy_tail_t3", "base", idx)
        for eps in (0.0, 0.15, 0.30, 1.0):
            out["r3_heavy_tail_t3"].append(
                make_corr_gauss_task(
                    _derive_seed(s, "r3_heavy_tail_t3", eps, idx),
                    base_seed=ht_base,
                    d=8,
                    n_context=64,
                    family_id="r3_heavy_tail_t3",
                    pillar="P3_real_hier_missing_ood",
                    regime="R3_misspec_ood",
                    split="ood",
                    shift_level=eps,
                    nominal_family_id="r1_corr_gauss_d8",
                    t_contamination_frac=eps,
                    t_df=2.5,
                    n_ref_draws=n_ref_draws,
                )
            )
        ps_base = _derive_seed(s, "r3_prior_scale_shift", "base", idx)
        for mult in (1.0, 2.0, 4.0):
            out["r3_prior_scale_shift"].append(
                make_corr_gauss_task(
                    _derive_seed(s, "r3_prior_scale_shift", mult, idx),
                    base_seed=ps_base,
                    d=8,
                    n_context=64,
                    family_id="r3_prior_scale_shift",
                    pillar="P3_real_hier_missing_ood",
                    regime="R3_misspec_ood",
                    split="ood",
                    shift_level=mult - 1.0,
                    nominal_family_id="r1_corr_gauss_d8",
                    prior_scale_mult=mult,
                    prior_mean_shift=0.5 * (mult - 1.0),
                    n_ref_draws=n_ref_draws,
                )
            )
        out_base = _derive_seed(s, "r3_outliers_10pct", "base", idx)
        for frac in (0.0, 0.10, 0.25):
            out["r3_outliers_10pct"].append(
                make_corr_gauss_task(
                    _derive_seed(s, "r3_outliers_10pct", frac, idx),
                    base_seed=out_base,
                    d=8,
                    n_context=64,
                    family_id="r3_outliers_10pct",
                    pillar="P3_real_hier_missing_ood",
                    regime="R3_misspec_ood",
                    split="ood",
                    shift_level=frac,
                    nominal_family_id="r1_corr_gauss_d8",
                    outlier_frac=frac,
                    outlier_mag=10.0,
                    n_ref_draws=n_ref_draws,
                )
            )
    return out


def make_r3_covariate_and_confounder_ppd(
    seed: int,
    *,
    kind: str = "covariate_shift",
    shift_level: float = 2.0,
    n_context: int = 96,
    m_queries: int = 16,
    d: int = 6,
    n_ref_draws: int = 256,
    base_seed: int | None = None,
) -> PredictiveTask:
    """Track-B raw-tabular OOD PPD stress test (covariate shift or shared unmodeled confounder)."""
    rng = np.random.default_rng(base_seed if base_seed is not None else seed)
    rng_shift = np.random.default_rng(_derive_seed(seed, kind, shift_level)) if base_seed is not None else rng
    Lx = np.linalg.cholesky(_toeplitz_cov(d, rho=0.6) + 1e-10 * np.eye(d))
    x_ctx = rng.normal(size=(n_context, d)) @ Lx.T
    x_query = rng.normal(size=(m_queries, d)) @ Lx.T
    # Cluster queries mildly so joint cross-query covariance is nontrivial
    cluster_shift = rng.normal(scale=0.5, size=(1, d))
    x_query = 0.6 * x_query + cluster_shift
    if kind == "covariate_shift":
        x_query = x_query + shift_level * np.ones((1, d)) / math.sqrt(d)

    beta = rng.normal(scale=1.0, size=d)
    f_ctx = x_ctx @ beta + 0.4 * np.sin(x_ctx[:, 0] * x_ctx[:, 1])
    f_query = x_query @ beta + 0.4 * np.sin(x_query[:, 0] * x_query[:, 1])
    if kind == "unmodeled_confounder":
        z_ctx = rng_shift.normal(size=n_context)
        # Include a shared cluster latent across queries so joint cross-query covariance is nontrivial
        z_shared = float(rng_shift.normal())
        z_q = 0.7 * z_shared + math.sqrt(1.0 - 0.49) * rng_shift.normal(size=m_queries)
        f_ctx = f_ctx + shift_level * (z_ctx * x_ctx[:, 0] + 0.5 * (z_ctx**2 - 1.0))
        f_query = f_query + shift_level * (z_q * x_query[:, 0] + 0.5 * (z_q**2 - 1.0))

    y_ctx = f_ctx + rng.normal(scale=0.35, size=n_context)
    y_query = f_query + rng.normal(scale=0.35, size=m_queries)

    # Prior predictive control from context marginal scale
    prng = np.random.default_rng(seed + 88_001)
    y_sd = max(float(np.std(y_ctx)), 0.5)
    prior_draws = prng.normal(loc=float(np.mean(y_ctx)), scale=y_sd, size=(n_ref_draws, m_queries))

    fid = "r3_covariate_shift" if kind == "covariate_shift" else "r3_unmodeled_confounder"
    return PredictiveTask(
        task_id=f"{fid}_s{seed}_lvl{shift_level:.2f}",
        family_id=fid,
        pillar="P3_real_hier_missing_ood",
        regime="R3_misspec_ood",
        split="ood",
        reference_grade="C",
        x_ctx=x_ctx,
        y_ctx=y_ctx,
        x_query=x_query,
        y_query_true=y_query,
        prior_pred_draws=prior_draws,
        is_ood=(shift_level > 0.0),
        shift_level=shift_level,
    )


# ---------------------------------------------------------------------------
# Regime 4 / Pillar 3a: Real-World Applied, Tabular & Amortized Tasks
# ---------------------------------------------------------------------------


def make_real_tabular_ppd_tasks(
    dataset_name: str,
    *,
    n_folds: int = 5,
    m_queries: int = 16,
    max_context: int = 256,
    miss_rate: float = 0.0,
    seed: int = 42,
    n_prior_draws: int = 256,
) -> list[PredictiveTask]:
    """Build deterministic K-fold Track-B raw-tabular joint PPD tasks from `regression_data.npz`."""
    if not BNN_DATA_NPZ.is_file():
        raise FileNotFoundError(f"missing checksummed BNN regression dataset archive: {BNN_DATA_NPZ}")
    archive = np.load(BNN_DATA_NPZ, allow_pickle=False)
    if dataset_name not in archive.files:
        raise KeyError(f"unknown dataset {dataset_name!r}; available={archive.files}")
    raw = np.asarray(archive[dataset_name], dtype=np.float64)
    X_all, y_all = raw[:, :-1], raw[:, -1]
    n_total = X_all.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)

    tasks: list[PredictiveTask] = []
    fold_size = max(m_queries, n_total // max(n_folds, 2))
    for fold in range(n_folds):
        start = (fold * fold_size) % max(1, n_total - m_queries)
        # Select a spatially localized query block (nearest neighbors to an anchor) so
        # cross-query epistemic covariance matters strongly — kills 1D marginal predictors!
        q_pool = perm[start : min(n_total, start + fold_size)]
        if len(q_pool) < m_queries:
            q_pool = perm[-m_queries:]
        ctx_pool = np.setdiff1d(perm, q_pool, assume_unique=False)
        if len(ctx_pool) > max_context:
            ctx_idx = rng.choice(ctx_pool, size=max_context, replace=False)
        else:
            ctx_idx = ctx_pool

        # Standardize strictly using context rows ONLY (zero test leakage!)
        xc = X_all[ctx_idx].copy()
        yc = y_all[ctx_idx].copy()
        x_mu = xc.mean(axis=0)
        x_sd = np.maximum(xc.std(axis=0), 1e-6)
        y_mu = float(yc.mean())
        y_sd = max(float(yc.std()), 1e-6)

        xc_std = (xc - x_mu) / x_sd
        yc_std = (yc - y_mu) / y_sd
        xq_pool_std = (X_all[q_pool] - x_mu) / x_sd
        anchor = xq_pool_std[0]
        dists = np.linalg.norm(xq_pool_std - anchor[None, :], axis=1)
        near = np.argsort(dists)[:m_queries]
        q_idx = q_pool[near]
        xq_std = xq_pool_std[near]
        yq_std = (y_all[q_idx] - y_mu) / y_sd

        xc_mask = xq_mask = None
        if miss_rate > 0.0:
            xc_mask = (rng.random(xc_std.shape) >= miss_rate).astype(np.float64)
            xq_mask = (rng.random(xq_std.shape) >= miss_rate).astype(np.float64)
            xc_mask[:, 0] = 1.0
            xq_mask[:, 0] = 1.0
            xc_std = xc_std * xc_mask
            xq_std = xq_std * xq_mask

        prng = np.random.default_rng(seed * 101 + fold)
        prior_draws = prng.normal(0.0, 1.0, size=(n_prior_draws, m_queries))

        suffix = f"_miss{int(miss_rate * 100)}" if miss_rate > 0.0 else ""
        fid = f"r4_real_{dataset_name}{suffix}"
        tasks.append(
            PredictiveTask(
                task_id=f"{fid}_f{fold}",
                family_id=fid,
                pillar="P3_real_hier_missing_ood",
                regime="R4_real_world_applied",
                split="test",
                reference_grade="C",
                x_ctx=xc_std,
                y_ctx=yc_std,
                x_query=xq_std,
                y_query_true=yq_std,
                x_ctx_mask=xc_mask,
                x_query_mask=xq_mask,
                prior_pred_draws=prior_draws,
            )
        )
    return tasks


def make_real_efron_morris_task(
    *,
    seed: int = 42,
    n_ref_draws: int = 512,
    cache_dir: Path | str | None = DEFAULT_REF_CACHE,
) -> PosteriorTask:
    """Real Efron-Morris 1975 baseball hierarchical partial-pooling posterior (18 players, d=20)."""
    from apin_eval.v09_pymc_jax_data import load_efron_morris_baseball_data

    d_raw = load_efron_morris_baseball_data()
    n_trials = np.asarray(d_raw["at_bats"], dtype=np.int64)
    k_succ = np.asarray(d_raw["hits"], dtype=np.int64)
    G = len(n_trials)
    param_names = ("mu", "log_tau") + tuple(f"eta_out[{g}]" for g in range(G))
    res = sample_numenomics_cascade(
        NUM_HIER_BINOMIAL_GLMM,
        {"G": G, "n_trials": n_trials.tolist(), "k_success": k_succ.tolist()},
        param_names,
        chains=4,
        warmup=500,
        draws=max(250, n_ref_draws // 4),
        seed=seed,
        cache_dir=cache_dir,
    )
    prng = np.random.default_rng(_derive_seed(seed, "efron_morris_ref"))
    ref_draws = _uniform_subsample_draws(res.draws, n_ref_draws, prng) if res.ok else None
    p_mu = prng.normal(0.0, 2.5, size=n_ref_draws)
    p_lt = prng.normal(-0.5, 0.75, size=n_ref_draws)
    p_eta = p_mu[:, None] + np.exp(p_lt)[:, None] * prng.normal(size=(n_ref_draws, G))
    prior_draws = np.column_stack((p_mu, p_lt, p_eta))

    # Visible context: each group row has [n_trials, observed_rate]
    ctx_x = np.column_stack((n_trials.astype(np.float64), np.arange(G, dtype=np.float64)))
    ctx_y = k_succ.astype(np.float64)
    return PosteriorTask(
        task_id="r4_real_efron_morris",
        family_id="r4_real_efron_morris",
        pillar="P3_real_hier_missing_ood",
        regime="R4_real_world_applied",
        split="test",
        reference_grade=("B" if res.ok else "C"),
        context_x=ctx_x,
        context_y=ctx_y,
        theta_dim=G + 2,
        theta_names=param_names,
        group_ids=np.arange(G, dtype=np.int64),
        reference_draws=ref_draws,
        reference_mean=(np.mean(ref_draws, axis=0) if ref_draws is not None else None),
        reference_cov=(np.cov(ref_draws, rowvar=False) if ref_draws is not None else None),
        prior_draws=prior_draws,
        oracle_spec={
            "kind": "cascade_num",
            "num_source": NUM_HIER_BINOMIAL_GLMM,
            "data": {"G": G, "n_trials": n_trials.tolist(), "k_success": k_succ.tolist()},
            "param_names": list(param_names),
            "cascade_diagnostics": {
                "ok": res.ok,
                "max_rhat": res.max_rhat,
                "min_ess_bulk": res.min_ess_bulk,
                "divergences": res.divergences,
            },
        },
    )


def _rk4_lotka_volterra_batch(
    theta_batch: np.ndarray,
    y0: np.ndarray,
    t_end: float,
    n_steps: int,
    sample_steps: np.ndarray,
) -> np.ndarray:
    """Vectorized fixed-step RK4 integrator for Lotka-Volterra ODE over a batch of (B, 4) params."""
    b_sz = theta_batch.shape[0]
    dt = t_end / n_steps
    a, b, g, d = theta_batch[:, 0], theta_batch[:, 1], theta_batch[:, 2], theta_batch[:, 3]
    u = np.full(b_sz, float(y0[0]), dtype=np.float64)
    v = np.full(b_sz, float(y0[1]), dtype=np.float64)
    out = np.empty((b_sz, len(sample_steps), 2), dtype=np.float64)
    step_map = {int(s): idx for idx, s in enumerate(sample_steps)}
    for s in range(1, n_steps + 1):
        k1u = a * u - b * u * v
        k1v = d * u * v - g * v
        u2 = np.clip(u + 0.5 * dt * k1u, 1e-6, 1e4)
        v2 = np.clip(v + 0.5 * dt * k1v, 1e-6, 1e4)
        k2u = a * u2 - b * u2 * v2
        k2v = d * u2 * v2 - g * v2
        u3 = np.clip(u + 0.5 * dt * k2u, 1e-6, 1e4)
        v3 = np.clip(v + 0.5 * dt * k2v, 1e-6, 1e4)
        k3u = a * u3 - b * u3 * v3
        k3v = d * u3 * v3 - g * v3
        u4 = np.clip(u + dt * k3u, 1e-6, 1e4)
        v4 = np.clip(v + dt * k3v, 1e-6, 1e4)
        k4u = a * u4 - b * u4 * v4
        k4v = d * u4 * v4 - g * v4
        u = np.clip(u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u), 1e-6, 1e4)
        v = np.clip(v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v), 1e-6, 1e4)
        if s in step_map:
            out[:, step_map[s], 0] = u
            out[:, step_map[s], 1] = v
    return out


def make_lotka_volterra_task(
    seed: int,
    *,
    n_times: int = 12,
    sigma_obs: float = 0.5,
    split: str = "test",
    n_ref_draws: int = 512,
    include_ref: bool = True,
    cache_dir: Path | str | None = DEFAULT_REF_CACHE,
) -> PosteriorTask:
    """Scientific amortized ODE inference: d=4 Lotka-Volterra predator-prey parameters (exact AIS ref)."""
    rng = np.random.default_rng(seed)
    prior_mu = np.array([-0.35, -2.50, -0.70, -3.20], dtype=np.float64)
    prior_sd = np.array([0.22, 0.22, 0.22, 0.22], dtype=np.float64)
    y0 = np.array([10.0, 5.0], dtype=np.float64)
    t_end = 6.0
    n_steps = 60
    sample_steps = np.linspace(5, n_steps, n_times, dtype=int)
    ts = sample_steps * (t_end / n_steps)

    log_theta = rng.normal(prior_mu, prior_sd)
    sol_true = _rk4_lotka_volterra_batch(np.exp(log_theta)[None, :], y0, t_end, n_steps, sample_steps)[0]
    y_obs = sol_true + rng.normal(scale=sigma_obs, size=(n_times, 2))
    param_names = tuple(f"log_theta[{j}]" for j in range(4))

    ref_draws = ref_mean = ref_cov = prior_draws = None
    ais_ess: float | None = None
    ref_grade = "B"
    if include_ref:
        rrng = np.random.default_rng(_derive_seed(seed, "lotka_volterra_ref"))
        n_prop = 8192
        # Reference model is the exact clipped-RK4 (60 steps, [1e-6, 1e4]) Gaussian-noise simulator
        props = rrng.normal(prior_mu, prior_sd, size=(n_prop, 4))
        preds = _rk4_lotka_volterra_batch(np.exp(props), y0, t_end, n_steps, sample_steps)
        ll = -0.5 * np.sum(((preds - y_obs[None, :, :]) / sigma_obs) ** 2, axis=(1, 2))
        lw = ll - logsumexp(ll)
        w = np.exp(lw)
        mu_est = w @ props
        cov_est = ((props - mu_est).T * w) @ (props - mu_est) + 1e-3 * np.eye(4)

        df = 6.0
        ess = 0.0
        for _ in range(3):
            L = np.linalg.cholesky(0.5 * (cov_est + cov_est.T) + 1e-6 * np.eye(4))
            z = rrng.normal(size=(n_prop, 4))
            chi = rrng.chisquare(df, size=n_prop)
            props = mu_est[None, :] + (z @ L.T) * np.sqrt(df / chi)[:, None]
            preds = _rk4_lotka_volterra_batch(np.exp(props), y0, t_end, n_steps, sample_steps)
            ll = -0.5 * np.sum(((preds - y_obs[None, :, :]) / sigma_obs) ** 2, axis=(1, 2))
            lp = -0.5 * np.sum(((props - prior_mu) / prior_sd) ** 2, axis=1)
            q_quad = np.sum(z * z, axis=1) * (df / chi)
            lq = -0.5 * (df + 4.0) * np.log1p(q_quad / df)
            lw = ll + lp - lq
            lw -= logsumexp(lw)
            w = np.exp(lw)
            mu_est = w @ props
            cov_est = ((props - mu_est).T * w) @ (props - mu_est) + 1e-5 * np.eye(4)
            ess = 1.0 / float(np.sum(w * w))
            if ess >= 400.0:
                break
        ais_ess = float(ess)
        if ais_ess < 200.0:
            ref_grade = "C"

        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        u = (rrng.random() + np.arange(n_ref_draws)) / n_ref_draws
        idx = np.minimum(np.searchsorted(cdf, u), n_prop - 1)
        ref_draws = props[idx]
        ref_mean = np.mean(ref_draws, axis=0)
        ref_cov = np.cov(ref_draws, rowvar=False)
        prior_draws = rrng.normal(prior_mu, prior_sd, size=(n_ref_draws, 4))

    return PosteriorTask(
        task_id=f"r4_lotka_volterra_s{seed}",
        family_id="r4_lotka_volterra",
        pillar="P3_real_hier_missing_ood",
        regime="R4_real_world_applied",
        split=split,  # type: ignore[arg-type]
        reference_grade=ref_grade,  # type: ignore[arg-type]
        context_x=ts[:, None],
        context_y=y_obs,
        theta_dim=4,
        theta_names=param_names,
        theta_true=log_theta,
        reference_draws=ref_draws,
        reference_mean=ref_mean,
        reference_cov=ref_cov,
        prior_draws=prior_draws,
        oracle_spec={
            "kind": "lotka_volterra_clipped_rk4_ais",
            "sigma_obs": sigma_obs,
            "ais_ess": ais_ess,
        },
    )


def make_blind_hetero_heavy_ppd(
    seed: int,
    *,
    n_context: int = 64,
    m_queries: int = 12,
    n_prior_draws: int = 256,
) -> PredictiveTask:
    """Reproducible raw-tabular heavy-tailed heteroscedastic nonlinear PPD (H4/H6 kill-gate anchor)."""
    rng = np.random.default_rng(seed)
    n_tot = n_context + m_queries
    x = rng.uniform(-2.0, 2.0, size=(n_tot, 4))
    beta = rng.normal(size=4)
    # Pure 2nd-order interaction + heteroscedastic heavy-tailed t(2.5) noise
    mean = x @ beta + 0.8 * x[:, 0] * x[:, 1]
    scale = 0.10 + 0.30 * (x[:, 2] + 0.5) ** 2
    y = mean + scale * rng.standard_t(2.5, size=n_tot)
    y_sd = max(float(np.std(y[:n_context])), 0.5)
    prior_draws = np.random.default_rng(seed + 7777).normal(
        float(np.mean(y[:n_context])), y_sd, size=(n_prior_draws, m_queries)
    )
    return PredictiveTask(
        task_id=f"r4_hetero_heavy_interact_s{seed}",
        family_id="r4_hetero_heavy_interact",
        pillar="P3_real_hier_missing_ood",
        regime="R4_real_world_applied",
        split="test",
        reference_grade="C",
        x_ctx=x[:n_context],
        y_ctx=y[:n_context],
        x_query=x[n_context:],
        y_query_true=y[n_context:],
        prior_pred_draws=prior_draws,
    )


# ---------------------------------------------------------------------------
# Training stream generators (zero overlap with test seeds!)
# ---------------------------------------------------------------------------


def generate_training_tasks(
    family_id: str,
    n_tasks: int,
    *,
    seed: int = 100_000,
) -> list[PosteriorTask]:
    """Generate clean `dev`-split training tasks without running MCMC references."""
    makers: dict[str, Callable[[int], PosteriorTask]] = {
        "r1_corr_gauss_d8": lambda s: make_corr_gauss_task(s, d=8, split="dev", include_ref=False),
        "r1_corr_gauss_d32": lambda s: make_corr_gauss_task(s, d=32, cond_number=1e4, split="dev", include_ref=False),
        "r1_banana_d8": lambda s: make_banana_d8_task(s, d=8, split="dev", include_ref=False),
        "r1_multimodal_d8": lambda s: make_multimodal_d8_task(s, d=8, split="dev", include_ref=False),
        "r1_funnel_hier_d10": lambda s: make_funnel_hier_d10_task(s, split="dev", include_ref=False),
        "r1_horseshoe_d16": lambda s: make_horseshoe_d16_task(s, d=16, split="dev", include_ref=False),
        "r1_missing_mar_d8": lambda s: make_missing_mar_d8_task(s, d=8, split="dev", include_ref=False),
        "r1_heavy_t_corr_d8": lambda s: make_heavy_t_corr_d8_task(s, d=8, split="dev", include_ref=False),
        "r2_bvm_linear_d8": lambda s: make_corr_gauss_task(
            s, d=8, n_context=int(np.random.default_rng(s).choice([16, 32, 64, 128, 256])),
            sigma_obs=0.6, cond_number=1.0, rho=0.5, family_id="r2_bvm_linear_d8",
            pillar="P2_context_scaling_bvm", regime="R2_context_scaling_bvm",
            split="dev", include_ref=False,
        ),
        "r2_bvm_logistic_d8": lambda s: _make_bvm_logistic_dev_task(s),
        "r4_lotka_volterra": lambda s: make_lotka_volterra_task(s, split="dev", include_ref=False),
    }
    if family_id not in makers:
        return []
    fn = makers[family_id]
    return [fn(seed + i) for i in range(n_tasks)]


def _make_bvm_logistic_dev_task(seed: int, *, d: int = 8, prior_sd: float = 1.0) -> PosteriorTask:
    """Fast `dev`-split logistic regression task with variable N in {16..256} (no MCMC ref)."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([16, 32, 64, 128, 256]))
    Lx = np.linalg.cholesky(_toeplitz_cov(d, rho=0.5) + 1e-10 * np.eye(d))
    X = rng.normal(size=(n, d)) @ Lx.T
    theta_true = rng.normal(scale=0.6 * prior_sd, size=d)
    y = (rng.random(n) < expit(X @ theta_true)).astype(np.float64)
    return PosteriorTask(
        task_id=f"r2_bvm_logistic_d{d}_dev_s{seed}_n{n}",
        family_id=f"r2_bvm_logistic_d{d}",
        pillar="P2_context_scaling_bvm",
        regime="R2_context_scaling_bvm",
        split="dev",
        reference_grade="B",
        context_x=X,
        context_y=y,
        theta_dim=d,
        theta_names=tuple(f"beta[{j}]" for j in range(d)),
        theta_true=theta_true,
        oracle_spec={"kind": "logistic_laplace_is", "prior_sd": prior_sd},
    )
