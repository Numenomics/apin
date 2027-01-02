"""Non-strawman baselines & mandatory negative controls implementing the unified `PFNSolver` protocol.

Included out-of-the-box (pure NumPy/SciPy + optional PyTorch/TabPFN/TabICL/BayesFlow/Cascade):
1. Mandatory Negative Controls:
   - `PriorOnlyControl`: draws from the prior / context marginal (Energy Skill ~ 0, fails y-TARP)
   - `DiagonalGaussianControl`: matches marginal mean & variance only (must lose on Variogram & MLP-C2ST!)
   - `MarginalShuffleWrapper`: wraps any solver and shuffles coordinates independently (tests dependence gain!)
2. Exact / Classical Reference Baselines:
   - `ExactAnalyticOracle`: exact closed-form conjugate / banana / 4-mode GMM posterior (Grade-A anchor)
   - `ExactGPBaseline`: empirical-Bayes Matérn-3/2 + linear + ARD-like GP for Track B raw tabular PPD
   - `LaplaceBaseline`: ridge / IRLS / BFGS Laplace approximation for Track A & Track B
   - `CascadeMCMCBaseline`: exact compiled Numenomics Cascade MCMC on Track A `.num` models
3. Neural & External Foundation Baselines (lazy-imported so missing optional deps report `unavailable`):
   - `SimpleSetFlowBaseline`: clean PyTorch CPU DeepSets + Conditional RealNVP baseline (Track A)
   - `TabPFNV2Baseline`: PriorLabs TabPFN v2 adapter (Track B, uses cached `~/.cache/tabpfn/`)
   - `TabICLBaseline`: TabICL adapter (Track B, if installed)
   - `BayesFlowBaseline`: BayesFlow 2.1.1 adapter (Track A, if installed)
   - `LegacyNumenomicsPFNAutoBaseline`: existing `apin_eval._pfn_worker.NumenomicsPFNAuto` (Track B anchor)
"""

from __future__ import annotations

import importlib
import math
import time
from typing import Any, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, logsumexp

from .cascade_ref import NUM_LOGISTIC_REGRESSION, sample_numenomics_cascade
from .contracts import (
    BasePFNSolver,
    PosteriorEstimate,
    PosteriorTask,
    PredictiveEstimate,
    PredictiveTask,
)
from .metrics import marginal_shuffle_draws
from .tasks import _exact_conjugate_blr, _mvnorm_logpdf, _uniform_subsample_draws


# ---------------------------------------------------------------------------
# 1. Mandatory Negative Controls
# ---------------------------------------------------------------------------


class PriorOnlyControl(BasePFNSolver):
    method_id = "PriorOnlyControl"
    capability = "posterior_sampler"
    access_contract = "negative_control"
    supports_param = True
    supports_raw_ppd = True

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        if task.prior_draws is not None:
            idx = rng.choice(task.prior_draws.shape[0], size=n_draws, replace=True)
            draws = task.prior_draws[idx]
        else:
            draws = rng.normal(size=(n_draws, task.theta_dim))
        return PosteriorEstimate(draws=draws, capability="posterior_sampler", metadata={"method_id": self.method_id})

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        req = task.visible_request()
        mu = float(np.mean(req.y_ctx))
        sd = max(float(np.std(req.y_ctx)), 0.5)
        draws = rng.normal(loc=mu, scale=sd, size=(n_draws, req.n_queries))
        return PredictiveEstimate(draws=draws, capability="posterior_sampler", metadata={"method_id": self.method_id})


class DiagonalGaussianControl(BasePFNSolver):
    """Factorized diagonal-covariance Gaussian baseline (matches 1D marginals, drops all correlations).

    Uses exact ridge/Laplace diagonal marginals on Track A and independent ridge marginals on Track B.
    Proves that the benchmark genuinely separates joint multivariate solvers from factorized ones!
    """

    method_id = "DiagonalGaussianControl"
    capability = "normalized_posterior"
    access_contract = "negative_control"
    supports_param = True
    supports_raw_ppd = True
    supports_log_prob = True

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        # Honest factorized ridge/Laplace estimate from visible context
        ctx = task.visible_context()
        d = ctx.theta_dim
        if ctx.context_x.shape[1] == d and ctx.context_y.ndim == 1:
            X, y = ctx.context_x, ctx.context_y
            # Ridge mean & diagonal precision
            prec = X.T @ X / 0.25 + np.eye(d)
            mu = np.linalg.solve(prec, X.T @ y / 0.25)
            cov_full = np.linalg.inv(prec)
            var_diag = np.maximum(np.diag(cov_full), 1e-6)
        else:
            mu = np.zeros(d)
            var_diag = np.ones(d)
        sd = np.sqrt(var_diag)
        draws = mu[None, :] + rng.normal(size=(n_draws, d)) * sd[None, :]
        cov_diag = np.diag(var_diag)
        return PosteriorEstimate(
            draws=draws,
            capability="normalized_posterior",
            log_q_fn=lambda pts, m=mu, c=cov_diag: _mvnorm_logpdf(pts, m, c),
            metadata={"method_id": self.method_id},
        )

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        req = task.visible_request()
        n, p = req.x_ctx.shape
        X = np.column_stack((np.ones(n), req.x_ctx))
        Q = np.column_stack((np.ones(req.n_queries), req.x_query))
        lam = 1.0
        P = X.T @ X + lam * np.eye(p + 1)
        c, lower = cho_factor(P, lower=True)
        beta = cho_solve((c, lower), X.T @ req.y_ctx)
        resid = req.y_ctx - X @ beta
        s2 = max(float(np.mean(resid**2)), 1e-4)
        mu_q = Q @ beta
        # Diagonal predictive variance only — zero cross-query covariance!
        var_q = np.array([s2 * (1.0 + float(q @ cho_solve((c, lower), q))) for q in Q])
        sd_q = np.sqrt(np.maximum(var_q, 1e-6))
        draws = mu_q[None, :] + rng.normal(size=(n_draws, req.n_queries)) * sd_q[None, :]

        def _jlp(y: np.ndarray, m=mu_q, s=sd_q) -> float:
            z = (y - m) / s
            return float(np.sum(-0.5 * (math.log(2.0 * math.pi) + z * z) - np.log(s)))

        def _mlp(j: int, yj: float, m=mu_q, s=sd_q) -> float:
            z = (yj - m[j]) / s[j]
            return float(-0.5 * (math.log(2.0 * math.pi) + z * z) - math.log(s[j]))

        return PredictiveEstimate(
            draws=draws,
            capability="normalized_posterior",
            joint_log_prob_fn=_jlp,
            marginal_log_prob_fn=_mlp,
            metadata={"method_id": self.method_id},
        )


class MarginalShuffleWrapper(BasePFNSolver):
    """Wraps any solver and destroys cross-coordinate dependence while keeping exact 1D marginals."""

    capability = "posterior_sampler"
    access_contract = "negative_control"

    def __init__(self, inner: BasePFNSolver):
        self.inner = inner
        self.method_id = f"MarginalShuffle({inner.method_id})"
        self.supports_param = inner.supports_param
        self.supports_raw_ppd = inner.supports_raw_ppd

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        est = self.inner.infer_posterior(task, n_draws=n_draws, rng=rng, loop_budget=loop_budget)
        return PosteriorEstimate(
            draws=marginal_shuffle_draws(est.draws, rng),
            capability="posterior_sampler",
            metadata={"method_id": self.method_id},
        )

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        est = self.inner.infer_predictive(task, n_draws=n_draws, rng=rng, loop_budget=loop_budget)
        return PredictiveEstimate(
            draws=marginal_shuffle_draws(est.draws, rng),
            capability="posterior_sampler",
            metadata={"method_id": self.method_id},
        )


# ---------------------------------------------------------------------------
# 2. Exact / Classical Reference Baselines
# ---------------------------------------------------------------------------


class ExactAnalyticOracle(BasePFNSolver):
    """Exact closed-form oracle on Grade-A tasks (analytic anchor; tagged `analytic_oracle`)."""

    method_id = "ExactAnalyticOracle"
    capability = "normalized_posterior"
    access_contract = "analytic_oracle"
    supports_param = True
    supports_log_prob = True
    supports_ood_score = True

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        spec = task.oracle_spec
        kind = spec.get("kind")
        if kind == "conjugate_blr":
            pm, pc = _exact_conjugate_blr(
                task.context_x,
                task.context_y,
                float(spec["sigma_obs"]),
                np.asarray(spec["prior_mean"], dtype=np.float64),
                np.asarray(spec["prior_cov"], dtype=np.float64),
            )
            L = np.linalg.cholesky(pc + 1e-10 * np.eye(task.theta_dim))
            draws = pm[None, :] + rng.normal(size=(n_draws, task.theta_dim)) @ L.T
            X, y = task.context_x, task.context_y
            sig2 = float(spec["sigma_obs"]) ** 2
            resid = y - X @ pm
            ood = float(np.mean((resid**2) / sig2))
            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=lambda pts, m=pm, c=pc: _mvnorm_logpdf(pts, m, c),
                ood_score=ood,
                metadata={"method_id": self.method_id},
            )
        if kind == "banana_diffeo":
            d = task.theta_dim
            bend = float(spec["bend"])
            b = np.array([bend * ((-1.0) ** k) for k in range(1, d)], dtype=np.float64)
            prior_cov_z = np.asarray(spec["prior_cov_z"], dtype=np.float64)
            pm_z, pc_z = _exact_conjugate_blr(
                task.context_x, task.context_y, float(spec["sigma_obs"]), np.zeros(d), prior_cov_z
            )
            Lz = np.linalg.cholesky(pc_z + 1e-10 * np.eye(d))
            z_draws = pm_z[None, :] + rng.normal(size=(n_draws, d)) @ Lz.T
            draws = z_draws.copy()
            draws[:, 1:] = draws[:, 1:] + (draws[:, 0:1] ** 2 - 1.0) * b[None, :]

            def _banana_logq(pts: np.ndarray, mz: np.ndarray = pm_z, cz: np.ndarray = pc_z, bv: np.ndarray = b) -> np.ndarray:
                arr = np.atleast_2d(np.asarray(pts, dtype=np.float64)).copy()
                arr[:, 1:] = arr[:, 1:] - (arr[:, 0:1] ** 2 - 1.0) * bv[None, :]
                # Volume-preserving triangular diffeomorphism: |det J| == 1
                return _mvnorm_logpdf(arr, mz, cz)

            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=_banana_logq,
                metadata={"method_id": self.method_id},
            )
        if kind == "gmm_blr":
            d = task.theta_dim
            centers = np.asarray(spec["mode_centers"], dtype=np.float64)
            pw = np.asarray(spec["prior_weights"], dtype=np.float64)
            comp_cov = np.asarray(spec["comp_cov"], dtype=np.float64)
            sigma_obs = float(spec["sigma_obs"])
            X, y = task.context_x, task.context_y
            n = X.shape[0]
            log_ev = np.zeros(len(pw))
            pms, pcs = [], []
            cov_y = X @ comp_cov @ X.T + (sigma_obs**2) * np.eye(n)
            for c in range(len(pw)):
                pm, pc = _exact_conjugate_blr(X, y, sigma_obs, centers[c], comp_cov)
                pms.append(pm)
                pcs.append(pc)
                log_ev[c] = math.log(pw[c]) + float(_mvnorm_logpdf(y[None, :], X @ centers[c], cov_y)[0])
            log_post_w = log_ev - logsumexp(log_ev)
            post_w = np.exp(log_post_w)
            comps = rng.choice(len(pw), size=n_draws, p=post_w)
            draws = np.empty((n_draws, d), dtype=np.float64)
            for c in range(len(pw)):
                m = comps == c
                if np.any(m):
                    Lc = np.linalg.cholesky(pcs[c] + 1e-10 * np.eye(d))
                    draws[m] = pms[c][None, :] + rng.normal(size=(int(m.sum()), d)) @ Lc.T

            def _gmm_logq(
                pts: np.ndarray,
                lw: np.ndarray = log_post_w,
                means: list[np.ndarray] = pms,
                covs: list[np.ndarray] = pcs,
            ) -> np.ndarray:
                arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
                comp_lp = np.stack([lw[c] + _mvnorm_logpdf(arr, means[c], covs[c]) for c in range(len(lw))], axis=0)
                return logsumexp(comp_lp, axis=0)

            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=_gmm_logq,
                metadata={"method_id": self.method_id},
            )
        raise NotImplementedError(f"ExactAnalyticOracle unsupported for task {task.family_id}")


class LaplaceBaseline(BasePFNSolver):
    """Dense-Hessian mode-based Laplace baseline (Track A analytic/logistic + Track B Bayesian linear ridge)."""

    method_id = "LaplaceBaseline"
    capability = "normalized_posterior"
    access_contract = "likelihood_oracle"
    supports_param = True
    supports_raw_ppd = True
    supports_log_prob = True
    supports_ood_score = True

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        ctx = task.visible_context()
        d = ctx.theta_dim
        spec = task.oracle_spec
        kind = spec.get("kind")

        if kind == "banana_diffeo":
            # Genuine mode-based Laplace in theta-space using the exact banana log-posterior
            bend = float(spec["bend"])
            b = np.array([bend * ((-1.0) ** k) for k in range(1, d)], dtype=np.float64)
            prior_cov_z = np.asarray(spec["prior_cov_z"], dtype=np.float64)
            pm_z, pc_z = _exact_conjugate_blr(
                ctx.context_x, ctx.context_y, float(spec["sigma_obs"]), np.zeros(d), prior_cov_z
            )
            prec_z = np.linalg.inv(pc_z + 1e-10 * np.eye(d))
            # Exact MAP in theta-space is T(pm_z) since |det J(T)| == 1 everywhere!
            mu = pm_z.copy()
            mu[1:] = mu[1:] + b * (pm_z[0] ** 2 - 1.0)
            # Exact Jacobian d(z)/d(theta) at MAP: J = I - 2 * mu[0] * [0, b]^T e_0^T
            J = np.eye(d, dtype=np.float64)
            J[1:, 0] = -2.0 * mu[0] * b
            H = J.T @ prec_z @ J
            cov = np.linalg.inv(H + 1e-8 * np.eye(d))
            cov = 0.5 * (cov + cov.T)
            L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))
            draws = mu[None, :] + rng.normal(size=(n_draws, d)) @ L.T
            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=lambda pts, m=mu, c=cov: _mvnorm_logpdf(pts, m, c),
                metadata={"method_id": self.method_id},
            )

        if kind == "gmm_blr":
            # Genuine single-mode Laplace at the highest-weight posterior component
            centers = np.asarray(spec["mode_centers"], dtype=np.float64)
            pw = np.asarray(spec["prior_weights"], dtype=np.float64)
            comp_cov = np.asarray(spec["comp_cov"], dtype=np.float64)
            sigma_obs = float(spec["sigma_obs"])
            X, y = ctx.context_x, ctx.context_y
            cov_y = X @ comp_cov @ X.T + (sigma_obs**2) * np.eye(X.shape[0])
            best_c = 0
            best_ev = -math.inf
            best_pair = None
            for c in range(len(pw)):
                pm, pc = _exact_conjugate_blr(X, y, sigma_obs, centers[c], comp_cov)
                ev = math.log(pw[c]) + float(_mvnorm_logpdf(y[None, :], X @ centers[c], cov_y)[0])
                if ev > best_ev:
                    best_ev = ev
                    best_c = c
                    best_pair = (pm, pc)
            assert best_pair is not None
            pm, pc = best_pair
            L = np.linalg.cholesky(pc + 1e-10 * np.eye(d))
            draws = pm[None, :] + rng.normal(size=(n_draws, d)) @ L.T
            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=lambda pts, m=pm, c=pc: _mvnorm_logpdf(pts, m, c),
                metadata={"method_id": self.method_id, "dominant_mode": best_c},
            )

        if kind == "logistic_laplace_is" or (
            ctx.context_x.shape[1] == d and set(np.unique(ctx.context_y)).issubset({0.0, 1.0})
        ):
            X, y = ctx.context_x, ctx.context_y
            inv_p2 = 1.0 / (float(spec.get("prior_sd", 1.0)) ** 2)

            def nlp(b: np.ndarray) -> tuple[float, np.ndarray]:
                eta = X @ b
                p = expit(eta)
                return float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * inv_p2 * (b @ b)), (
                    X.T @ (p - y) + inv_p2 * b
                )

            res = minimize(nlp, np.zeros(d), jac=True, method="BFGS")
            mu = res.x
            p_m = expit(X @ mu)
            w = np.maximum(p_m * (1.0 - p_m), 1e-8)
            H = (X.T * w) @ X + inv_p2 * np.eye(d)
            cov = np.linalg.inv(H)
            cov = 0.5 * (cov + cov.T)
            L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))
            draws = mu[None, :] + rng.normal(size=(n_draws, d)) @ L.T
            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=lambda pts, m=mu, c=cov: _mvnorm_logpdf(pts, m, c),
                metadata={"method_id": self.method_id},
            )

        if ctx.context_x.shape[1] == d and ctx.context_y.ndim == 1:
            X, y = ctx.context_x, ctx.context_y
            sigma_obs = float(spec.get("sigma_obs", 0.5))
            p_mean = np.asarray(spec.get("nominal_prior_mean", spec.get("prior_mean", np.zeros(d))), dtype=np.float64)
            p_cov = np.asarray(spec.get("nominal_prior_cov", spec.get("prior_cov", np.eye(d))), dtype=np.float64)
            pm, pc = _exact_conjugate_blr(X, y, sigma_obs, p_mean, p_cov)
            L = np.linalg.cholesky(pc + 1e-10 * np.eye(d))
            draws = pm[None, :] + rng.normal(size=(n_draws, d)) @ L.T
            ood = float(np.mean(((y - X @ pm) / sigma_obs) ** 2))
            return PosteriorEstimate(
                draws=draws,
                capability="normalized_posterior",
                log_q_fn=lambda pts, m=pm, c=pc: _mvnorm_logpdf(pts, m, c),
                ood_score=ood,
                metadata={"method_id": self.method_id},
            )
        raise NotImplementedError(f"LaplaceBaseline unsupported for {task.family_id}")

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        """Joint Bayesian Linear Ridge PPD (unpenalized intercept + full Schur query covariance)."""
        req = task.visible_request()
        n, p = req.x_ctx.shape
        y_mean = float(np.mean(req.y_ctx))
        yc = req.y_ctx - y_mean
        X = np.column_stack((np.ones(n), req.x_ctx))
        Q = np.column_stack((np.ones(req.n_queries), req.x_query))
        best_ev = -math.inf
        best = None
        for lam in (0.1, 1.0, 10.0):
            pen = np.diag(np.concatenate(([1e-6], np.full(p, lam))))
            P = X.T @ X + pen
            c, lower = cho_factor(P, lower=True)
            beta = cho_solve((c, lower), X.T @ yc)
            resid = yc - X @ beta
            rss = float(resid @ resid + beta @ (pen @ beta))
            s2 = max(rss / max(1, n), 1e-4)
            logdet = 2.0 * float(np.sum(np.log(np.diag(c)))) - p * math.log(lam)
            ev = -0.5 * (n * math.log(s2) + logdet)
            if ev > best_ev:
                best_ev = ev
                best = (c, lower, beta, s2)
        assert best is not None
        c, lower, beta, s2 = best
        mu_q = y_mean + Q @ beta
        V = cho_solve((c, lower), Q.T)
        cov_q = s2 * (np.eye(req.n_queries) + Q @ V)
        cov_q = 0.5 * (cov_q + cov_q.T)
        Lq = np.linalg.cholesky(cov_q + 1e-10 * np.eye(req.n_queries))
        draws = mu_q[None, :] + rng.normal(size=(n_draws, req.n_queries)) @ Lq.T
        marg_sd = np.sqrt(np.maximum(np.diag(cov_q), 1e-8))
        return PredictiveEstimate(
            draws=draws,
            capability="normalized_posterior",
            joint_log_prob_fn=lambda y, m=mu_q, cov=cov_q: float(_mvnorm_logpdf(y[None, :], m, cov)[0]),
            marginal_log_prob_fn=lambda j, yj, m=mu_q, sd=marg_sd: float(
                -0.5 * (math.log(2.0 * math.pi) + ((yj - m[j]) / sd[j]) ** 2) - math.log(sd[j])
            ),
            ood_score=float(np.mean(np.diag(Q @ V))),
            metadata={"method_id": self.method_id},
        )


class ExactGPBaseline(BasePFNSolver):
    """Empirical-Bayes centered Matérn-3/2 + linear GP baseline for Track B (`PFN-Raw`) joint PPD."""

    method_id = "ExactGPBaseline"
    capability = "normalized_posterior"
    access_contract = "classical_nonparametric"
    supports_raw_ppd = True
    supports_log_prob = True
    supports_ood_score = True

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        req = task.visible_request()
        Xc, yc_raw, Xq = req.x_ctx, req.y_ctx, req.x_query
        n, m = Xc.shape[0], Xq.shape[0]
        if n > 512:
            idx = rng.choice(n, size=512, replace=False)
            Xc, yc_raw = Xc[idx], yc_raw[idx]
            n = 512
        y_mean = float(np.mean(yc_raw))
        yc = yc_raw - y_mean
        d_cc = cdist(Xc, Xc, metric="euclidean")
        med = float(np.median(d_cc[d_cc > 0])) if np.any(d_cc > 0) else 1.0
        lin_cc = (1.0 + Xc @ Xc.T / max(1, Xc.shape[1]))

        best_ev = -math.inf
        best_hp = (med, 0.2, 0.1)
        best_chol = None
        for ls_mult in (0.4, 1.0, 2.5):
            ls = max(1e-3, med * ls_mult)
            r = math.sqrt(3.0) * d_cc / ls
            k_mat = (1.0 + r) * np.exp(-r)
            for lin_w in (0.0, 0.25):
                for noise in (0.05, 0.25, 0.7):
                    K = k_mat + lin_w * lin_cc + (noise**2) * np.eye(n)
                    try:
                        c, lower = cho_factor(K, lower=True)
                    except np.linalg.LinAlgError:
                        continue
                    alpha = cho_solve((c, lower), yc)
                    quad = float(yc @ alpha)
                    s2 = max(quad / n, 1e-6)
                    logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
                    ev = -0.5 * (n * math.log(s2) + logdet)
                    if ev > best_ev:
                        best_ev = ev
                        best_hp = (ls, lin_w, noise)
                        best_chol = (c, lower, alpha, s2)

        assert best_chol is not None
        ls, lin_w, noise = best_hp
        c, lower, alpha, s2 = best_chol
        d_qc = cdist(Xq, Xc, metric="euclidean")
        d_qq = cdist(Xq, Xq, metric="euclidean")
        r_qc = math.sqrt(3.0) * d_qc / ls
        r_qq = math.sqrt(3.0) * d_qq / ls
        K_qc = (1.0 + r_qc) * np.exp(-r_qc) + lin_w * (1.0 + Xq @ Xc.T / max(1, Xc.shape[1]))
        K_qq = (1.0 + r_qq) * np.exp(-r_qq) + lin_w * (1.0 + Xq @ Xq.T / max(1, Xc.shape[1]))

        mu_q = y_mean + K_qc @ alpha
        V = cho_solve((c, lower), K_qc.T)
        cov_q = s2 * (K_qq + (noise**2) * np.eye(m) - K_qc @ V)
        cov_q = 0.5 * (cov_q + cov_q.T)
        eigvals, eigvecs = np.linalg.eigh(cov_q)
        cov_q = (eigvecs * np.maximum(eigvals, 1e-7)) @ eigvecs.T
        Lq = np.linalg.cholesky(cov_q)
        draws = mu_q[None, :] + rng.normal(size=(n_draws, m)) @ Lq.T
        marg_sd = np.sqrt(np.maximum(np.diag(cov_q), 1e-8))
        return PredictiveEstimate(
            draws=draws,
            capability="normalized_posterior",
            joint_log_prob_fn=lambda y, mu=mu_q, cov=cov_q: float(_mvnorm_logpdf(y[None, :], mu, cov)[0]),
            marginal_log_prob_fn=lambda j, yj, mu=mu_q, sd=marg_sd: float(
                -0.5 * (math.log(2.0 * math.pi) + ((yj - mu[j]) / sd[j]) ** 2) - math.log(sd[j])
            ),
            ood_score=float(np.mean(np.diag(cov_q)) / max(s2, 1e-6)),
            metadata={"method_id": self.method_id},
        )


class CascadeMCMCBaseline(BasePFNSolver):
    """Exact Numenomics Cascade MCMC baseline on Track A `.num` tasks (`likelihood_oracle`)."""

    method_id = "CascadeMCMCBaseline"
    capability = "posterior_sampler"
    access_contract = "likelihood_oracle"
    supports_param = True

    def __init__(self, chains: int = 4, warmup: int = 300):
        self.chains = chains
        self.warmup = warmup

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        spec = task.oracle_spec
        if spec.get("kind") == "cascade_num":
            res = sample_numenomics_cascade(
                spec["num_source"],
                spec["data"],
                spec["param_names"],
                chains=self.chains,
                warmup=self.warmup,
                draws=max(128, (n_draws + self.chains - 1) // self.chains),
                seed=int(rng.integers(2**31)),
                cache_dir=None,  # live timed competitor run!
            )
            if not res.ok:
                raise RuntimeError(
                    f"CascadeMCMCBaseline unconverged: max_rhat={res.max_rhat:.4f}, "
                    f"min_ess={res.min_ess_bulk:.1f}, divergences={res.divergences}"
                )
            return PosteriorEstimate(
                draws=_uniform_subsample_draws(res.draws, n_draws, rng),
                capability="posterior_sampler",
                metadata={
                    "method_id": self.method_id,
                    "max_rhat": res.max_rhat,
                    "min_ess_bulk": res.min_ess_bulk,
                    "divergences": res.divergences,
                },
            )
        if spec.get("kind") == "logistic_laplace_is" and task.n_context <= 500:
            # Run genuine Cascade MCMC on logistic GLM instead of circularly copying `_laplace_is_logistic`
            res = sample_numenomics_cascade(
                NUM_LOGISTIC_REGRESSION,
                {
                    "N": task.n_context,
                    "D": task.theta_dim,
                    "X": task.context_x.tolist(),
                    "y": task.context_y.astype(int).tolist(),
                    "prior_sd": float(spec["prior_sd"]),
                },
                task.theta_names,
                chains=self.chains,
                warmup=self.warmup,
                draws=max(128, (n_draws + self.chains - 1) // self.chains),
                seed=int(rng.integers(2**31)),
                cache_dir=None,
            )
            if not res.ok:
                raise RuntimeError(
                    f"CascadeMCMCBaseline unconverged: max_rhat={res.max_rhat:.4f}, "
                    f"min_ess={res.min_ess_bulk:.1f}, divergences={res.divergences}"
                )
            return PosteriorEstimate(
                draws=_uniform_subsample_draws(res.draws, n_draws, rng),
                capability="posterior_sampler",
                metadata={
                    "method_id": self.method_id,
                    "max_rhat": res.max_rhat,
                    "min_ess_bulk": res.min_ess_bulk,
                    "divergences": res.divergences,
                },
            )
        raise NotImplementedError(f"CascadeMCMCBaseline unsupported for {task.family_id}")


# ---------------------------------------------------------------------------
# 3. Genuine Neural Amortized Baseline (PyTorch CPU DeepSets + RealNVP Flow)
# ---------------------------------------------------------------------------


class SimpleSetFlowBaseline(BasePFNSolver):
    """Honest, un-cheated PyTorch neural baseline: DeepSets context encoder + Conditional RealNVP.

    Trains purely on `train_tasks` (`VisiblePosteriorContext` -> `theta_true`) via exact negative
    log-likelihood. Serves as the Day-1 neural baseline that H1/H2/H3/H5/H6 must decisively beat!
    """

    method_id = "SimpleSetFlowBaseline"
    capability = "normalized_posterior"
    access_contract = "amortized_in_context"
    supports_param = True
    supports_log_prob = True
    supports_missing_mask = True
    supports_ood_score = True

    def __init__(self, hidden_dim: int = 64, n_layers: int = 4, epochs: int = 60, lr: float = 2e-3):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.epochs = epochs
        self.lr = lr
        self._models: dict[str, Any] = {}

    def _encode_rows(self, ctx: Any) -> np.ndarray:
        x = ctx.context_x
        y = ctx.context_y[:, None] if ctx.context_y.ndim == 1 else ctx.context_y
        parts = [x, y]
        if ctx.context_mask is not None:
            parts.append(ctx.context_mask)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def prepare(
        self, family_id: str, train_tasks: Sequence[PosteriorTask], *, seed: int
    ) -> dict[str, Any]:
        if not train_tasks:
            return {"train_tasks": 0, "train_wall_s": 0.0}
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        t0 = time.perf_counter()
        sample_ctx = train_tasks[0].visible_context()
        in_dim = self._encode_rows(sample_ctx).shape[1]
        d = sample_ctx.theta_dim
        h = self.hidden_dim

        # Compute training standardization from training targets only
        thetas = np.stack([t.theta_true for t in train_tasks if t.theta_true is not None], axis=0).astype(
            np.float32
        )
        th_mu = thetas.mean(axis=0)
        th_sd = np.maximum(thetas.std(axis=0), 1e-3)

        class _SetRealNVP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.row_enc = nn.Sequential(
                    nn.Linear(in_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()
                )
                self.ctx_proj = nn.Sequential(
                    nn.Linear(2 * h + 1, h), nn.SiLU(), nn.Linear(h, h)
                )
                self.masks = []
                self.nets = nn.ModuleList()
                for i in range(n_layers):
                    mask = torch.zeros(d)
                    mask[i % 2 :: 2] = 1.0
                    self.masks.append(mask)
                    self.nets.append(
                        nn.Sequential(
                            nn.Linear(d + h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * d)
                        )
                    )
                    nn.init.zeros_(self.nets[-1][-1].weight)
                    nn.init.zeros_(self.nets[-1][-1].bias)

            def encode_ctx(self, rows: torch.Tensor) -> torch.Tensor:
                r = self.row_enc(rows)  # (N, h)
                mean_r = r.mean(dim=0)
                std_r = r.std(dim=0, unbiased=False)
                log_n = torch.tensor([math.log1p(rows.shape[0])], dtype=rows.dtype)
                return self.ctx_proj(torch.cat([mean_r, std_r, log_n], dim=0))

            def log_prob(self, z_in: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
                # z_in: (B, d), c: (B, h)
                x = z_in
                log_det = torch.zeros(x.shape[0], dtype=x.dtype)
                for mask, net in zip(self.masks, self.nets):
                    xm = x * mask
                    st = net(torch.cat([xm, c], dim=-1))
                    s, t = st.chunk(2, dim=-1)
                    s = 2.0 * torch.tanh(s / 2.0) * (1.0 - mask)
                    t = t * (1.0 - mask)
                    x = xm + (1.0 - mask) * (x * torch.exp(s) + t)
                    log_det = log_det + s.sum(dim=-1)
                base = -0.5 * (d * math.log(2.0 * math.pi) + (x * x).sum(dim=-1))
                return base + log_det

            def sample(self, c: torch.Tensor, n_samples: int) -> torch.Tensor:
                z = torch.randn(n_samples, d)
                c_rep = c.unsqueeze(0).expand(n_samples, -1)
                x = z
                for mask, net in reversed(list(zip(self.masks, self.nets))):
                    xm = x * mask
                    st = net(torch.cat([xm, c_rep], dim=-1))
                    s, t = st.chunk(2, dim=-1)
                    s = 2.0 * torch.tanh(s / 2.0) * (1.0 - mask)
                    t = t * (1.0 - mask)
                    x = xm + (1.0 - mask) * ((x - t) * torch.exp(-s))
                return x

        n_layers = self.n_layers
        model = _SetRealNVP()
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)

        encoded_rows = [torch.from_numpy(self._encode_rows(t.visible_context())) for t in train_tasks]
        y_targets = torch.from_numpy((thetas - th_mu) / th_sd)
        n_tr = len(train_tasks)
        bs = min(32, n_tr)
        # Vectorize uniform-length batches (10-20x faster on CPU) while supporting variable-N tasks
        lengths = {r.shape[0] for r in encoded_rows}
        uniform_tensor = torch.stack(encoded_rows, dim=0) if len(lengths) == 1 else None

        for _ in range(self.epochs):
            perm = torch.randperm(n_tr)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                if uniform_tensor is not None:
                    batch_rows = uniform_tensor[idx]  # (B, N, in_dim)
                    r = model.row_enc(batch_rows)  # (B, N, h)
                    mean_r = r.mean(dim=1)
                    std_r = r.std(dim=1, unbiased=False)
                    log_n = torch.full((batch_rows.shape[0], 1), math.log1p(batch_rows.shape[1]), dtype=r.dtype)
                    cs = model.ctx_proj(torch.cat([mean_r, std_r, log_n], dim=-1))
                else:
                    cs = torch.stack([model.encode_ctx(encoded_rows[int(i)]) for i in idx], dim=0)
                zs = y_targets[idx]
                loss = -model.log_prob(zs, cs).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        model.eval()
        # Store mean context embedding norm for simple OOD distance
        with torch.no_grad():
            train_cs = torch.stack([model.encode_ctx(r) for r in encoded_rows[: min(64, n_tr)]], dim=0)
            c_mean = train_cs.mean(dim=0)
            c_std = train_cs.std(dim=0).clamp_min(1e-3)
        self._models[family_id] = (model, th_mu, th_sd, c_mean, c_std)
        return {"train_tasks": n_tr, "train_wall_s": time.perf_counter() - t0}

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        ctx = task.visible_context()
        if ctx.family_id not in self._models:
            raise RuntimeError(f"SimpleSetFlowBaseline not trained for {ctx.family_id}")
        import torch

        model, th_mu, th_sd, c_mean, c_std = self._models[ctx.family_id]
        rows = torch.from_numpy(self._encode_rows(ctx))
        torch.manual_seed(int(rng.integers(2**31)))
        with torch.no_grad():
            c = model.encode_ctx(rows)
            z_draws = model.sample(c, n_draws).numpy().astype(np.float64)
            draws = th_mu[None, :] + z_draws * th_sd[None, :]
            ood = float(torch.norm((c - c_mean) / c_std).item())

        log_jac = float(np.sum(np.log(th_sd)))

        def _lp(pts: np.ndarray, m=model, cc=c, mu=th_mu, sd=th_sd, lj=log_jac) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(pts, dtype=np.float32))
            z = torch.from_numpy((arr - mu[None, :]) / sd[None, :])
            with torch.no_grad():
                c_rep = cc.unsqueeze(0).expand(z.shape[0], -1)
                return m.log_prob(z, c_rep).numpy().astype(np.float64) - lj

        return PosteriorEstimate(
            draws=draws,
            capability="normalized_posterior",
            log_q_fn=_lp,
            ood_score=ood,
            metadata={"method_id": self.method_id},
        )


# ---------------------------------------------------------------------------
# 4. Lazy Optional External Foundation & Legacy Adapters
# ---------------------------------------------------------------------------


class TabPFNV2Baseline(BasePFNSolver):
    """PriorLabs TabPFN v2 adapter for Track B (`PFN-Raw`), strictly CPU-safe & lazy-imported.

    Caches the loaded checkpoint across tasks so warm inference measures true forward cost,
    and exposes exact factorized `NativeHalfNormalBarLaw` log-densities (`DepGn = 0.0`) so
    TabPFN v2 can be compared apples-to-apples on `jLogQ`, `ES`, `Var05`, `Cov90`, and `AUDC`.
    """

    method_id = "TabPFNV2Baseline"
    capability = "normalized_posterior"
    access_contract = "pretrained_foundation"
    supports_raw_ppd = True
    supports_log_prob = True
    supports_missing_mask = True

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._reg: Any = None
        self._clf: Any = None

    def _get_model(self, binary: bool) -> Any:
        try:
            tabpfn = importlib.import_module("tabpfn")
            constants = importlib.import_module("tabpfn.constants")
        except ImportError as exc:
            raise RuntimeError(f"tabpfn not installed: {exc}") from exc
        if binary:
            if self._clf is None:
                self._clf = tabpfn.TabPFNClassifier.create_default_for_version(
                    constants.ModelVersion.V2, device=self.device, random_state=0
                )
            return self._clf
        if self._reg is None:
            self._reg = tabpfn.TabPFNRegressor.create_default_for_version(
                constants.ModelVersion.V2, device=self.device, random_state=0
            )
        return self._reg

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        req = task.visible_request()
        xc = req.x_ctx.copy()
        xq = req.x_query.copy()
        if req.x_ctx_mask is not None:
            xc[req.x_ctx_mask <= 0.5] = np.nan
        if req.x_query_mask is not None:
            xq[req.x_query_mask <= 0.5] = np.nan
        model = self._get_model(req.binary)
        if req.binary:
            model.fit(xc, req.y_ctx.astype(int).copy())
            probs = np.clip(model.predict_proba(xq)[:, 1], 1e-7, 1.0 - 1e-7)
            draws = (rng.random((n_draws, req.n_queries)) < probs[None, :]).astype(np.float64)
            return PredictiveEstimate(
                draws=draws,
                capability="normalized_posterior",
                joint_log_prob_fn=lambda y, p=probs: float(
                    np.sum(np.where(y > 0.5, np.log(p), np.log(1.0 - p)))
                ),
                marginal_log_prob_fn=lambda j, yj, p=probs: float(
                    math.log(p[j]) if yj > 0.5 else math.log(1.0 - p[j])
                ),
                metadata={"method_id": self.method_id},
            )
        from apin_eval._pfn_external import NativeHalfNormalBarLaw, _bar_arrays

        model.fit(xc, req.y_ctx.copy())
        borders, weights = _bar_arrays(model, xq)
        law = NativeHalfNormalBarLaw(borders, weights)
        draws = law.sample_joint(n_draws, rng)
        return PredictiveEstimate(
            draws=draws,
            capability="normalized_posterior",
            joint_log_prob_fn=lambda y, lw=law: float(lw.joint_log_prob(y)),
            marginal_log_prob_fn=lambda j, yj, lw=law: float(lw.marginal_log_prob(j, yj)),
            ood_score=float(np.mean(np.std(draws, axis=0))),
            metadata={"method_id": self.method_id},
        )


class TabICLBaseline(BasePFNSolver):
    """TabICL v2 adapter for Track B (`PFN-Raw`), strictly CPU-safe & lazy-imported."""

    method_id = "TabICLBaseline"
    capability = "posterior_sampler"
    access_contract = "pretrained_foundation"
    supports_raw_ppd = True
    supports_missing_mask = True

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._reg: Any = None
        self._clf: Any = None

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        try:
            tabicl = importlib.import_module("tabicl")
        except ImportError as exc:
            raise RuntimeError(f"tabicl not installed: {exc}") from exc
        req = task.visible_request()
        xc = req.x_ctx.copy()
        xq = req.x_query.copy()
        if req.x_ctx_mask is not None:
            xc[req.x_ctx_mask <= 0.5] = np.nan
        if req.x_query_mask is not None:
            xq[req.x_query_mask <= 0.5] = np.nan
        if req.binary:
            if self._clf is None:
                self._clf = tabicl.TabICLClassifier(device=self.device, random_state=0)
            self._clf.fit(xc, req.y_ctx.astype(int))
            p = self._clf.predict_proba(xq)[:, 1]
            draws = (rng.random((n_draws, req.n_queries)) < p[None, :]).astype(np.float64)
            return PredictiveEstimate(
                draws=draws, capability="posterior_sampler", metadata={"method_id": self.method_id}
            )
        if not hasattr(tabicl, "TabICLRegressor"):
            raise NotImplementedError("TabICLRegressor unavailable in installed tabicl version")
        if self._reg is None:
            self._reg = tabicl.TabICLRegressor(device=self.device, random_state=0)
        self._reg.fit(xc, req.y_ctx.copy())
        alphas = np.linspace(0.01, 0.99, 99).tolist()
        qmat = np.asarray(self._reg.predict(xq, output_type="quantiles", alphas=alphas), dtype=np.float64)
        # qmat shape: (m_queries, len(alphas)) -> inverse-CDF draw per query
        if qmat.shape[0] != req.n_queries and qmat.shape[1] == req.n_queries:
            qmat = qmat.T
        qmat = np.sort(qmat, axis=1)
        u = rng.uniform(0.01, 0.99, size=(n_draws, req.n_queries))
        grid = np.asarray(alphas, dtype=np.float64)
        draws = np.column_stack([np.interp(u[:, j], grid, qmat[j]) for j in range(req.n_queries)])
        return PredictiveEstimate(
            draws=draws, capability="posterior_sampler", metadata={"method_id": self.method_id}
        )


class BayesFlowBaseline(BasePFNSolver):
    """BayesFlow 2.1.1 amortized flow baseline (`SetTransformer` + `CouplingFlow`, Track A).

    Lazy-imported so environments without `bayesflow`/`keras`/`jax` cleanly skip it.
    Always runs CPU-only unless explicitly placed on GPU after coordination.
    """

    method_id = "BayesFlow21_SetCoupling"
    capability = "posterior_sampler"
    access_contract = "amortized_in_context"
    supports_param = True
    supports_missing_mask = True

    def __init__(self, epochs: int = 40, batch_size: int = 32, summary_dim: int = 32):
        self.epochs = epochs
        self.batch_size = batch_size
        self.summary_dim = summary_dim
        self._workflows: dict[str, Any] = {}

    def _encode_rows(self, ctx: Any) -> np.ndarray:
        x = ctx.context_x
        y = ctx.context_y[:, None] if ctx.context_y.ndim == 1 else ctx.context_y
        parts = [x, y]
        if ctx.context_mask is not None:
            parts.append(ctx.context_mask)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def prepare(
        self, family_id: str, train_tasks: Sequence[PosteriorTask], *, seed: int
    ) -> dict[str, Any]:
        valid = [t for t in train_tasks if t.theta_true is not None]
        if not valid:
            return {"train_tasks": 0, "train_wall_s": 0.0}
        try:
            bf = importlib.import_module("bayesflow")
        except ImportError as exc:
            raise RuntimeError(f"bayesflow not installed: {exc}") from exc

        t0 = time.perf_counter()
        rows_list = [self._encode_rows(t.visible_context()) for t in valid]
        max_n = max(r.shape[0] for r in rows_list)
        obs_dim = rows_list[0].shape[1]
        X_pad = np.zeros((len(valid), max_n, obs_dim + 1), dtype=np.float32)
        for i, r in enumerate(rows_list):
            ni = r.shape[0]
            X_pad[i, :ni, :obs_dim] = r
            X_pad[i, :ni, obs_dim] = 1.0  # valid-row indicator
        thetas = np.stack([t.theta_true for t in valid], axis=0).astype(np.float32)

        summary_net = bf.networks.SetTransformer(
            summary_dim=self.summary_dim, embed_dims=(32, 32), num_heads=(2, 2), num_seeds=1
        )
        inference_net = bf.networks.CouplingFlow(depth=4)
        workflow = bf.BasicWorkflow(
            inference_network=inference_net,
            summary_network=summary_net,
            inference_variables=["theta"],
            summary_variables=["obs"],
        )
        workflow.fit_offline(
            {"theta": thetas, "obs": X_pad},
            epochs=self.epochs,
            batch_size=min(self.batch_size, len(valid)),
            verbose=0,
        )
        self._workflows[family_id] = (workflow, obs_dim, max_n)
        return {"train_tasks": len(valid), "train_wall_s": time.perf_counter() - t0}

    def infer_posterior(
        self, task: PosteriorTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PosteriorEstimate:
        ctx = task.visible_context()
        entry = self._workflows.get(ctx.family_id)
        if entry is None:
            raise NotImplementedError(f"BayesFlowBaseline not trained for {ctx.family_id}")
        workflow, obs_dim, max_n = entry
        rows = self._encode_rows(ctx)
        n_rows = rows.shape[0]
        if n_rows < max_n:
            # Match training zero-padding + valid-row indicator distribution
            obs = np.zeros((1, max_n, obs_dim + 1), dtype=np.float32)
            obs[0, :n_rows, :obs_dim] = rows
            obs[0, :n_rows, obs_dim] = 1.0
        else:
            obs = np.concatenate([rows, np.ones((n_rows, 1), dtype=np.float32)], axis=1)[None, :, :]
        samples = workflow.sample(conditions={"obs": obs}, num_samples=n_draws)
        draws = np.asarray(samples["theta"][0], dtype=np.float64)
        return PosteriorEstimate(
            draws=draws,
            capability="posterior_sampler",
            metadata={"method_id": self.method_id},
        )


class LegacyNumenomicsPFNAutoBaseline(BasePFNSolver):
    """Legacy `NumenomicsPFNAuto` worker wrapper on Track B (`PFN-Raw`) to anchor progress."""

    method_id = "LegacyNumenomicsPFNAuto"
    capability = "normalized_posterior"
    access_contract = "amortized_in_context"
    supports_raw_ppd = True
    supports_log_prob = True

    def __init__(self) -> None:
        self._worker: Any = None

    def _get_worker(self) -> Any:
        if self._worker is None:
            from apin_eval._pfn_worker import NumenomicsPFNAuto

            self._worker = NumenomicsPFNAuto(timeout=60.0, seed=0)
            self._worker.__enter__()
        return self._worker

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def __del__(self) -> None:
        self.close()

    def infer_predictive(
        self, task: PredictiveTask, *, n_draws: int, rng: np.random.Generator, loop_budget: int | None = None
    ) -> PredictiveEstimate:
        from apin_eval._pfn_blind import _table

        req = task.visible_request()
        if req.binary:
            raise NotImplementedError("LegacyNumenomicsPFNAuto supports continuous blind tables only")
        legacy_req = _table(req.x_ctx, req.y_ctx, req.x_query, latent=False)
        worker = self._get_worker()
        law = worker.predict(legacy_req, rng=rng, size=n_draws)
        draws = law.sample_joint(n_draws, rng)
        return PredictiveEstimate(
            draws=draws,
            capability="normalized_posterior",
            joint_log_prob_fn=lambda y, lw=law: float(lw.joint_log_prob(y)),
            marginal_log_prob_fn=lambda j, yj, lw=law: float(lw.marginal_log_prob(j, yj)),
            metadata={"method_id": self.method_id},
        )
