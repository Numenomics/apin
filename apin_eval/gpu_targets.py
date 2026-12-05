"""GPU-scale real posteriors for the `gpu-T4` (16 GB default) white-box profile.

Implements V3_SPEC Section 4.2 & Section 5 (Slice 2):
- 3 GPU-scale posteriors that fit comfortably in 16 GB T4 VRAM while large enough
  that sampling dominates XLA compilation:
  1. `gpu_blr_50k_64d`: Large-N correlated Bayesian logistic regression (N=50,000, D=64).
  2. `gpu_hier_500g_20k`: Large non-centered hierarchical regression (G=500, N=20,000, P=4, dim=507).
  3. `gpu_highd_bimodal_64d`: High-D correlated separated bimodal Gaussian mixture (dim=64).
- Every target provides:
  - Pure-NumPy/SciPy FP64 reference log-density and gradient evaluators (zero JAX dependency).
  - Representative and stiff probe points `(x_a, x_b)` for FP64 log-density difference validation.
  - Lazy pure-JAX target closure factory `make_jax_log_density(target, dtype=...)` for white-box GPU workers.
  - External host `CaseSpec` builder (`access="whitebox"`) so references stay strictly on the trusted host.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, ndtr

from .contracts import TaskContract, WorkloadSpec
from .metrics import CoordinateRef, GeometryQuery, mode_occupancy_query
from .scorer import CaseSpec

TargetScale = Literal["t4", "smoke"]


@dataclass(frozen=True)
class ProbePair:
    """Pair of unconstrained points `(x_a, x_b)` for FP64 log-density diff & grad checks."""

    label: str
    kind: Literal["representative", "dispersed", "stiff"]
    x_a: np.ndarray
    x_b: np.ndarray


class GPULogisticRegressionTarget:
    """Large-N correlated Bayesian logistic regression: N=50,000, D=64 (t4) or N=4,000, D=16 (smoke).

    Model:
        beta ~ Normal(0, prior_sd^2 I_D)
        y_i | x_i, beta ~ Bernoulli(sigmoid(x_i^T beta)), i = 1..N
    """

    def __init__(
        self,
        *,
        n_obs: int = 50_000,
        dim: int = 64,
        rho: float = 0.7,
        prior_sd: float = 2.5,
        seed: int = 20260401,
    ) -> None:
        self.case_id = f"gpu_blr_{n_obs // 1000}k_{dim}d"
        self.n_obs = int(n_obs)
        self.dim = int(dim)
        self.rho = float(rho)
        self.prior_sd = float(prior_sd)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        idx = np.arange(self.dim)
        corr = self.rho ** np.abs(idx[:, None] - idx[None, :])
        chol = np.linalg.cholesky(corr)
        X = (rng.standard_normal((self.n_obs, self.dim)) @ chol.T) / math.sqrt(self.dim)
        beta_true = rng.normal(0.0, 0.8, size=self.dim)
        logits = X @ beta_true
        probs = expit(logits)
        y = (rng.random(self.n_obs) < probs).astype(np.float64)

        self.X = np.ascontiguousarray(X, dtype=np.float64)
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.beta_true = beta_true
        self._map_cache: tuple[np.ndarray, np.ndarray] | None = None

    def vram_estimate_mb(self, dtype_bytes: int = 4) -> float:
        return (self.X.size + self.y.size) * dtype_bytes / (1024.0 * 1024.0)

    def log_density(self, theta: np.ndarray) -> float:
        b = np.asarray(theta, dtype=np.float64)
        eta = self.X @ b
        # Numerically stable log-likelihood: sum(y * eta - log1p(exp(eta)))
        ll = float(np.sum(self.y * eta - np.logaddexp(0.0, eta)))
        lp = -0.5 * float(np.dot(b, b)) / (self.prior_sd**2)
        return ll + lp

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = np.asarray(theta, dtype=np.float64)
        eta = self.X @ b
        ll = float(np.sum(self.y * eta - np.logaddexp(0.0, eta)))
        lp = -0.5 * float(np.dot(b, b)) / (self.prior_sd**2)
        p = expit(eta)
        grad = self.X.T @ (self.y - p) - b / (self.prior_sd**2)
        return ll + lp, grad

    def laplace_reference(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact FP64 Newton-Raphson MAP and inverse-Hessian covariance.

        For N=50,000, D=64 log-concave logistic regression, the Bernstein-von Mises
        Laplace approximation matches the exact posterior to O(D/N) ~ 1e-3 SD.
        """
        if self._map_cache is not None:
            return self._map_cache
        inv_var = 1.0 / (self.prior_sd**2)
        b = np.zeros(self.dim, dtype=np.float64)
        for _ in range(25):
            eta = self.X @ b
            p = expit(eta)
            w = np.maximum(p * (1.0 - p), 1e-12)
            grad = self.X.T @ (self.y - p) - b * inv_var
            hess = (self.X.T * w) @ self.X + inv_var * np.eye(self.dim, dtype=np.float64)
            step = np.linalg.solve(hess, grad)
            b = b + step
            if float(np.linalg.norm(step)) < 1e-11:
                break
        eta = self.X @ b
        p = expit(eta)
        w = np.maximum(p * (1.0 - p), 1e-12)
        hess = (self.X.T * w) @ self.X + inv_var * np.eye(self.dim, dtype=np.float64)
        cov = np.linalg.inv(hess)
        self._map_cache = (b, cov)
        return b, cov

    def build_case_spec(self, *, weight: float = 1.0) -> CaseSpec:
        mean, cov = self.laplace_reference()
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        # Conservative Laplace approximation uncertainty floor: excludes Precision (tol/4=0.0075)
        # while keeping Exploratory and Standard honestly resolvable until gold IS/MCMC draws are frozen.
        approx_mcse = max(0.024, 20.0 * self.dim / self.n_obs)

        def _make_cdf(mu_j: float, sd_j: float) -> Callable[[float], float]:
            return lambda v, m=mu_j, s=sd_j: float(ndtr((v - m) / s))

        coord_refs = tuple(
            CoordinateRef(
                name=f"beta.{j}",
                finite_variance=True,
                mean=float(mean[j]),
                sd=float(sd[j]),
                cdf_fn=_make_cdf(float(mean[j]), float(sd[j])),
                mean_mcse=approx_mcse,
                spread_mcse=approx_mcse,
                tail_mcse=approx_mcse * 0.5,
            )
            for j in range(self.dim)
        )
        return CaseSpec(
            case_id=self.case_id,
            contract=TaskContract(output="distribution", access="whitebox", workload=WorkloadSpec.single()),
            weight=weight,
            coord_refs=coord_refs,
            queries=(),
            mmd_calibration=None,
        )

    def probe_pairs(self) -> tuple[ProbePair, ...]:
        rng = np.random.default_rng(self.seed + 99)
        mean, cov = self.laplace_reference()
        sd = np.sqrt(np.diag(cov))
        return (
            ProbePair(
                label="map_neighborhood",
                kind="representative",
                x_a=mean + 0.5 * sd * rng.standard_normal(self.dim),
                x_b=mean + 0.5 * sd * rng.standard_normal(self.dim),
            ),
            ProbePair(
                label="prior_dispersed",
                kind="dispersed",
                x_a=rng.normal(0.0, 1.5, size=self.dim),
                x_b=rng.normal(0.0, 1.5, size=self.dim),
            ),
            ProbePair(
                label="stiff_large_logits",
                kind="stiff",
                x_a=mean + 6.0 * np.ones(self.dim) / math.sqrt(self.dim),
                x_b=mean - 6.0 * np.ones(self.dim) / math.sqrt(self.dim),
            ),
        )

    def export_data(self) -> dict[str, Any]:
        return {
            "kind": "gpu_blr",
            "case_id": self.case_id,
            "n_obs": self.n_obs,
            "dim": self.dim,
            "rho": self.rho,
            "prior_sd": self.prior_sd,
            "seed": self.seed,
        }


class GPUHierarchicalRegressionTarget:
    """Large non-centered hierarchical normal regression: G=500, N=20,000, P=4 (dim=507).

    Unconstrained parameter vector theta = [mu_0, log_tau, log_sigma, beta_0..beta_{P-1}, z_0..z_{G-1}]:
        mu_0 ~ Normal(0, 2^2)
        log_tau ~ Normal(-0.5, 0.7^2)
        log_sigma ~ Normal(0.0, 0.7^2)
        beta ~ Normal(0, 1.5^2 I_P)
        z_g ~ Normal(0, 1), alpha_g = mu_0 + exp(log_tau) * z_g
        y_i ~ Normal(alpha_{g[i]} + x_i^T beta, exp(log_sigma)^2)
    """

    def __init__(
        self,
        *,
        n_groups: int = 500,
        n_obs: int = 20_000,
        n_features: int = 4,
        seed: int = 20260402,
    ) -> None:
        self.case_id = f"gpu_hier_{n_groups}g_{n_obs // 1000}k"
        self.n_groups = int(n_groups)
        self.n_obs = int(n_obs)
        self.n_features = int(n_features)
        self.dim = 3 + self.n_features + self.n_groups
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        group_idx = rng.integers(0, self.n_groups, size=self.n_obs, dtype=np.int32)
        X = rng.standard_normal((self.n_obs, self.n_features))
        mu0_true = 0.4
        tau_true = 0.65
        sigma_true = 1.1
        beta_true = np.linspace(-0.6, 0.8, self.n_features)
        z_true = rng.standard_normal(self.n_groups)
        alpha_true = mu0_true + tau_true * z_true
        y = alpha_true[group_idx] + X @ beta_true + sigma_true * rng.standard_normal(self.n_obs)

        self.group_idx = np.ascontiguousarray(group_idx, dtype=np.int32)
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self._map_cache: tuple[np.ndarray, np.ndarray] | None = None

    def vram_estimate_mb(self, dtype_bytes: int = 4) -> float:
        return (self.X.size + self.y.size + self.group_idx.size) * dtype_bytes / (1024.0 * 1024.0)

    def log_density(self, theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        mu0 = t[0]
        log_tau = t[1]
        log_sigma = t[2]
        beta = t[3 : 3 + self.n_features]
        z = t[3 + self.n_features :]

        if not (math.isfinite(log_tau) and math.isfinite(log_sigma)) or abs(log_tau) > 700.0 or abs(log_sigma) > 350.0:
            return -math.inf
        tau = math.exp(float(log_tau))
        inv_sigma2 = math.exp(-2.0 * float(log_sigma))
        alpha = mu0 + tau * z
        resid = self.y - (alpha[self.group_idx] + self.X @ beta)
        ll = -self.n_obs * log_sigma - 0.5 * inv_sigma2 * float(np.dot(resid, resid))
        lp = (
            -0.5 * (mu0 / 2.0) ** 2
            - 0.5 * ((log_tau + 0.5) / 0.7) ** 2
            - 0.5 * (log_sigma / 0.7) ** 2
            - 0.5 * float(np.dot(beta, beta)) / (1.5**2)
            - 0.5 * float(np.dot(z, z))
        )
        return float(ll + lp)

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        t = np.asarray(theta, dtype=np.float64)
        mu0 = t[0]
        log_tau = t[1]
        log_sigma = t[2]
        beta = t[3 : 3 + self.n_features]
        z = t[3 + self.n_features :]

        if not (math.isfinite(log_tau) and math.isfinite(log_sigma)) or abs(log_tau) > 700.0 or abs(log_sigma) > 350.0:
            return -math.inf, np.full(self.dim, np.nan, dtype=np.float64)
        tau = math.exp(float(log_tau))
        inv_sigma2 = math.exp(-2.0 * float(log_sigma))
        alpha = mu0 + tau * z
        resid = self.y - (alpha[self.group_idx] + self.X @ beta)
        rss = float(np.dot(resid, resid))

        ll = -self.n_obs * log_sigma - 0.5 * inv_sigma2 * rss
        lp = (
            -0.5 * (mu0 / 2.0) ** 2
            - 0.5 * ((log_tau + 0.5) / 0.7) ** 2
            - 0.5 * (log_sigma / 0.7) ** 2
            - 0.5 * float(np.dot(beta, beta)) / (1.5**2)
            - 0.5 * float(np.dot(z, z))
        )

        # d(ll)/d(alpha_g) = inv_sigma2 * sum_{i in g} resid_i
        sum_resid_g = np.bincount(self.group_idx, weights=resid, minlength=self.n_groups)
        g_alpha = inv_sigma2 * sum_resid_g

        g_mu0 = float(np.sum(g_alpha)) - mu0 / 4.0
        g_log_tau = float(np.dot(g_alpha, tau * z)) - (log_tau + 0.5) / (0.7**2)
        g_log_sigma = -self.n_obs + inv_sigma2 * rss - log_sigma / (0.7**2)
        g_beta = inv_sigma2 * (self.X.T @ resid) - beta / (1.5**2)
        g_z = tau * g_alpha - z

        grad = np.empty(self.dim, dtype=np.float64)
        grad[0] = g_mu0
        grad[1] = g_log_tau
        grad[2] = g_log_sigma
        grad[3 : 3 + self.n_features] = g_beta
        grad[3 + self.n_features :] = g_z
        return float(ll + lp), grad

    def laplace_reference(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute FP64 L-BFGS MAP and diagonal-plus-global Hessian SDs for global parameters."""
        if self._map_cache is not None:
            return self._map_cache
        x0 = np.zeros(self.dim, dtype=np.float64)

        def neg_lp_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            lp, g = self.log_density_gradient(x)
            return -lp, -g

        res = minimize(neg_lp_and_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-8, "maxiter": 400})
        mode = res.x
        # Finite-difference diagonal precision at MAP for fast, accurate marginal scale estimates.
        eps = 1e-5
        diag_sd = np.empty(self.dim, dtype=np.float64)
        _, g0 = self.log_density_gradient(mode)
        # Exact analytical diagonal curvature for z_g; central diff for global params.
        n_g = np.bincount(self.group_idx, minlength=self.n_groups).astype(np.float64)
        tau = math.exp(float(mode[1]))
        inv_sigma2 = math.exp(-2.0 * float(mode[2]))
        prec_z = 1.0 + (tau**2) * inv_sigma2 * n_g
        diag_sd[3 + self.n_features :] = 1.0 / np.sqrt(np.maximum(prec_z, 1e-12))
        n_global = 3 + self.n_features
        h_global = np.zeros((n_global, n_global), dtype=np.float64)
        for j in range(n_global):
            dx = np.zeros(self.dim, dtype=np.float64)
            dx[j] = eps
            _, gp = self.log_density_gradient(mode + dx)
            _, gm = self.log_density_gradient(mode - dx)
            h_global[:, j] = -(gp[:n_global] - gm[:n_global]) / (2.0 * eps)
        h_global = 0.5 * (h_global + h_global.T)
        cov_global = np.linalg.inv(h_global + 1e-9 * np.eye(n_global))
        diag_sd[:n_global] = np.sqrt(np.maximum(np.diag(cov_global), 1e-12))
        self._map_cache = (mode, diag_sd)
        return mode, diag_sd

    def build_case_spec(self, *, weight: float = 1.0) -> CaseSpec:
        mean, sd = self.laplace_reference()
        names = (
            ["mu0", "log_tau", "log_sigma"]
            + [f"beta.{j}" for j in range(self.n_features)]
            + [f"z.{g}" for g in range(self.n_groups)]
        )
        # Conservative Laplace approximation uncertainty floor: excludes Precision until gold draws are frozen.
        approx_mcse = max(0.03, 15.0 / self.n_groups)

        def _make_cdf(mu_j: float, sd_j: float) -> Callable[[float], float]:
            return lambda v, m=mu_j, s=sd_j: float(ndtr((v - m) / s))

        coord_refs = tuple(
            CoordinateRef(
                name=names[j],
                finite_variance=True,
                mean=float(mean[j]),
                sd=float(sd[j]),
                cdf_fn=_make_cdf(float(mean[j]), float(sd[j])),
                mean_mcse=approx_mcse,
                spread_mcse=approx_mcse,
                tail_mcse=approx_mcse * 0.5,
            )
            for j in range(self.dim)
        )
        return CaseSpec(
            case_id=self.case_id,
            contract=TaskContract(output="distribution", access="whitebox", workload=WorkloadSpec.single()),
            weight=weight,
            coord_refs=coord_refs,
            queries=(),
            mmd_calibration=None,
        )

    def probe_pairs(self) -> tuple[ProbePair, ...]:
        rng = np.random.default_rng(self.seed + 99)
        mean, sd = self.laplace_reference()
        stiff_a = mean.copy()
        stiff_a[1] = -3.0  # small tau (funnel neck)
        stiff_a[2] = -2.0  # small sigma (sharp likelihood)
        stiff_b = mean.copy()
        stiff_b[1] = 1.5
        stiff_b[2] = 1.5
        return (
            ProbePair(
                label="map_neighborhood",
                kind="representative",
                x_a=mean + 0.5 * sd * rng.standard_normal(self.dim),
                x_b=mean + 0.5 * sd * rng.standard_normal(self.dim),
            ),
            ProbePair(
                label="prior_dispersed",
                kind="dispersed",
                x_a=rng.normal(0.0, 0.8, size=self.dim),
                x_b=rng.normal(0.0, 0.8, size=self.dim),
            ),
            ProbePair(
                label="stiff_small_sigma",
                kind="stiff",
                x_a=stiff_a,
                x_b=stiff_b,
            ),
        )

    def export_data(self) -> dict[str, Any]:
        return {
            "kind": "gpu_hier",
            "case_id": self.case_id,
            "n_groups": self.n_groups,
            "n_obs": self.n_obs,
            "n_features": self.n_features,
            "seed": self.seed,
        }


class GPUHighDBimodalTarget:
    """High-D correlated separated bimodal Gaussian mixture: dim=64 (t4) or dim=16 (smoke).

    Exact analytical truth:
        0.5 * Normal(-m, Sigma) + 0.5 * Normal(+m, Sigma)
    with m = (mode_shift / sqrt(dim)) * ones(dim) and AR(1) correlation rho=0.6.
    """

    def __init__(
        self,
        *,
        dim: int = 64,
        rho: float = 0.6,
        mode_shift: float = 3.5,
        seed: int = 20260403,
    ) -> None:
        self.case_id = f"gpu_highd_bimodal_{dim}d"
        self.dim = int(dim)
        self.rho = float(rho)
        self.mode_shift = float(mode_shift)
        self.seed = int(seed)

        idx = np.arange(self.dim)
        self.cov = self.rho ** np.abs(idx[:, None] - idx[None, :])
        self.prec = np.linalg.inv(self.cov)
        sign, logdet = np.linalg.slogdet(self.cov)
        assert sign > 0
        self.log_norm = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(logdet))
        # Shift placed primarily on first 4 coordinates so Euclidean separation is 2*mode_shift=7.0
        # while every marginal shift is clean and interpretable.
        center = np.zeros(self.dim, dtype=np.float64)
        k = min(4, self.dim)
        center[:k] = self.mode_shift / math.sqrt(k)
        self.center = center
        self.centers = np.stack([-center, center], axis=0)

    def vram_estimate_mb(self, dtype_bytes: int = 4) -> float:
        return (self.prec.size + self.centers.size) * dtype_bytes / (1024.0 * 1024.0)

    def log_density(self, theta: np.ndarray) -> float:
        x = np.asarray(theta, dtype=np.float64)
        d0 = x - self.centers[0]
        d1 = x - self.centers[1]
        lp0 = self.log_norm - 0.5 * float(d0 @ self.prec @ d0)
        lp1 = self.log_norm - 0.5 * float(d1 @ self.prec @ d1)
        return float(logsumexp([lp0, lp1]) - math.log(2.0))

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        d0 = x - self.centers[0]
        d1 = x - self.centers[1]
        pd0 = self.prec @ d0
        pd1 = self.prec @ d1
        lp0 = self.log_norm - 0.5 * float(d0 @ pd0)
        lp1 = self.log_norm - 0.5 * float(d1 @ pd1)
        lse = float(logsumexp([lp0, lp1]))
        w0 = math.exp(lp0 - lse)
        w1 = math.exp(lp1 - lse)
        return lse - math.log(2.0), -(w0 * pd0 + w1 * pd1)

    def build_case_spec(self, *, weight: float = 1.0) -> CaseSpec:
        def _make_cdf(c_j: float) -> Callable[[float], float]:
            return lambda v, c=c_j: 0.5 * float(ndtr(v + c)) + 0.5 * float(ndtr(v - c))

        coord_refs = tuple(
            CoordinateRef(
                name=f"x.{j}",
                finite_variance=True,
                mean=0.0,
                sd=math.sqrt(1.0 + float(self.center[j]) ** 2),
                cdf_fn=_make_cdf(float(self.center[j])),
                mean_mcse=0.0,
                spread_mcse=0.0,
                tail_mcse=0.0,
            )
            for j in range(self.dim)
        )
        # Explicit adjacent-correlation query across non-mode coordinates (catches coordinate-shuffle defects).
        k_mode = min(4, self.dim)
        if self.dim > k_mode + 1:
            corr_start = k_mode
            corr_end = self.dim

            def _adj_corr(draws: np.ndarray, weights: np.ndarray, _lp: np.ndarray | None) -> float:
                sub = np.asarray(draws[:, corr_start:corr_end], dtype=np.float64)
                w = np.asarray(weights, dtype=np.float64)
                mu = np.sum(w[:, None] * sub, axis=0)
                xc = sub - mu[None, :]
                var = np.sum(w[:, None] * (xc**2), axis=0)
                cov_adj = np.sum(w[:, None] * (xc[:, :-1] * xc[:, 1:]), axis=0)
                denom = np.sqrt(np.maximum(var[:-1] * var[1:], 1e-30))
                return float(np.mean(cov_adj / denom))

            corr_query: tuple[GeometryQuery, ...] = (
                GeometryQuery(
                    name="adjacent_corr_non_mode",
                    evaluator=_adj_corr,
                    target=float(self.rho),
                    mcse=0.0,
                    scale=1.0,
                    kind="correlation",
                ),
            )
        else:
            corr_query = ()

        queries: tuple[GeometryQuery, ...] = (
            mode_occupancy_query("mode_0_mass", self.centers, mode_index=0, target_mass=0.5, mcse=0.0),
            mode_occupancy_query("mode_1_mass", self.centers, mode_index=1, target_mass=0.5, mcse=0.0),
        ) + corr_query
        return CaseSpec(
            case_id=self.case_id,
            contract=TaskContract(output="distribution", access="whitebox", workload=WorkloadSpec.single()),
            weight=weight,
            coord_refs=coord_refs,
            queries=queries,
            mmd_calibration=None,
        )

    def probe_pairs(self) -> tuple[ProbePair, ...]:
        rng = np.random.default_rng(self.seed + 99)
        return (
            ProbePair(
                label="around_modes",
                kind="representative",
                x_a=self.centers[0] + 0.5 * rng.standard_normal(self.dim),
                x_b=self.centers[1] + 0.5 * rng.standard_normal(self.dim),
            ),
            ProbePair(
                label="saddle_region",
                kind="dispersed",
                x_a=0.2 * rng.standard_normal(self.dim),
                x_b=self.centers[1] + 1.2 * rng.standard_normal(self.dim),
            ),
            ProbePair(
                label="stiff_far_tail",
                kind="stiff",
                x_a=self.centers[0] - 4.0 * np.ones(self.dim) / math.sqrt(self.dim),
                x_b=self.centers[1] + 4.0 * np.ones(self.dim) / math.sqrt(self.dim),
            ),
        )

    def export_data(self) -> dict[str, Any]:
        return {
            "kind": "gpu_highd_bimodal",
            "case_id": self.case_id,
            "dim": self.dim,
            "rho": self.rho,
            "mode_shift": self.mode_shift,
            "seed": self.seed,
        }


GPUTarget = GPULogisticRegressionTarget | GPUHierarchicalRegressionTarget | GPUHighDBimodalTarget


def build_gpu_t4_targets(scale: TargetScale = "t4") -> tuple[GPUTarget, ...]:
    """Build the 3 Slice-2 GPU-scale targets (`t4` full scale or `smoke` fast scale)."""
    if scale == "t4":
        return (
            GPULogisticRegressionTarget(n_obs=50_000, dim=64),
            GPUHierarchicalRegressionTarget(n_groups=500, n_obs=20_000, n_features=4),
            GPUHighDBimodalTarget(dim=64),
        )
    if scale == "smoke":
        return (
            GPULogisticRegressionTarget(n_obs=4_000, dim=16),
            GPUHierarchicalRegressionTarget(n_groups=40, n_obs=1_000, n_features=4),
            GPUHighDBimodalTarget(dim=16),
        )
    raise ValueError(f"unknown scale: {scale!r}")


def make_jax_log_density(
    target: GPUTarget,
    *,
    dtype: str = "float32",
    accum_dtype: str | None = None,
) -> Callable[[Any], Any]:
    """Build a pure-JAX log-density closure for white-box `gpu-T4` execution.

    Imports `jax` lazily so default CPU/CI environments do not require JAX.
    `dtype` controls array storage/compute precision (`float32` or `float64`);
    `accum_dtype` optionally overrides reduction accumulation precision (mixed precision).
    """
    import jax
    import jax.numpy as jnp

    if dtype == "float64" or accum_dtype == "float64":
        jax.config.update("jax_enable_x64", True)

    dt = jnp.float64 if dtype == "float64" else jnp.float32
    acc_dt = jnp.float64 if (accum_dtype or dtype) == "float64" else jnp.float32

    if isinstance(target, GPULogisticRegressionTarget):
        X = jnp.asarray(target.X, dtype=dt)
        y = jnp.asarray(target.y, dtype=dt)
        inv_var = jnp.asarray(1.0 / (target.prior_sd**2), dtype=acc_dt)

        def log_density_blr(theta: Any) -> Any:
            b = jnp.asarray(theta, dtype=dt)
            eta = jnp.matmul(X, b)
            terms = y * eta - jnp.logaddexp(jnp.zeros_like(eta), eta)
            ll = jnp.sum(terms, dtype=acc_dt)
            lp = -0.5 * jnp.sum(jnp.asarray(b, dtype=acc_dt) ** 2, dtype=acc_dt) * inv_var
            return ll + lp

        return log_density_blr

    if isinstance(target, GPUHierarchicalRegressionTarget):
        X = jnp.asarray(target.X, dtype=dt)
        y = jnp.asarray(target.y, dtype=dt)
        g_idx = jnp.asarray(target.group_idx, dtype=jnp.int32)
        n_obs = float(target.n_obs)
        n_feat = target.n_features

        def log_density_hier(theta: Any) -> Any:
            t = jnp.asarray(theta, dtype=dt)
            mu0 = t[0]
            log_tau = t[1]
            log_sigma = t[2]
            beta = t[3 : 3 + n_feat]
            z = t[3 + n_feat :]
            tau = jnp.exp(log_tau)
            inv_sigma2 = jnp.exp(-2.0 * log_sigma)
            alpha = mu0 + tau * z
            resid = y - (alpha[g_idx] + jnp.matmul(X, beta))
            rss = jnp.sum(jnp.asarray(resid, dtype=acc_dt) ** 2, dtype=acc_dt)
            ll = -jnp.asarray(n_obs, dtype=acc_dt) * jnp.asarray(log_sigma, dtype=acc_dt) - 0.5 * jnp.asarray(inv_sigma2, dtype=acc_dt) * rss
            lp = (
                -0.5 * (jnp.asarray(mu0, dtype=acc_dt) / 2.0) ** 2
                - 0.5 * ((jnp.asarray(log_tau, dtype=acc_dt) + 0.5) / 0.7) ** 2
                - 0.5 * (jnp.asarray(log_sigma, dtype=acc_dt) / 0.7) ** 2
                - 0.5 * jnp.sum(jnp.asarray(beta, dtype=acc_dt) ** 2, dtype=acc_dt) / (1.5**2)
                - 0.5 * jnp.sum(jnp.asarray(z, dtype=acc_dt) ** 2, dtype=acc_dt)
            )
            return ll + lp

        return log_density_hier

    if isinstance(target, GPUHighDBimodalTarget):
        prec = jnp.asarray(target.prec, dtype=dt)
        c0 = jnp.asarray(target.centers[0], dtype=dt)
        c1 = jnp.asarray(target.centers[1], dtype=dt)
        log_norm = jnp.asarray(target.log_norm, dtype=acc_dt)
        log2 = jnp.asarray(math.log(2.0), dtype=acc_dt)

        def log_density_bimodal(theta: Any) -> Any:
            x = jnp.asarray(theta, dtype=dt)
            d0 = x - c0
            d1 = x - c1
            q0 = jnp.sum(jnp.asarray(d0, dtype=acc_dt) * jnp.asarray(jnp.matmul(prec, d0), dtype=acc_dt), dtype=acc_dt)
            q1 = jnp.sum(jnp.asarray(d1, dtype=acc_dt) * jnp.asarray(jnp.matmul(prec, d1), dtype=acc_dt), dtype=acc_dt)
            lp0 = log_norm - 0.5 * q0
            lp1 = log_norm - 0.5 * q1
            return jnp.logaddexp(lp0, lp1) - log2

        return log_density_bimodal

    raise TypeError(f"unsupported GPU target type: {type(target)!r}")
