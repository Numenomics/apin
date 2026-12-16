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
from scipy.special import expit, gammaln, logsumexp, ndtr

from .contracts import TaskContract, WorkloadSpec
from .metrics import CoordinateRef, GeometryQuery, mode_occupancy_query
from .mmd import MMDCalibration, calibrate_mmd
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

    def _draw_is_raw(
        self,
        *,
        n_draws: int,
        df: float = 100.0,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Student-t proposals, raw log weights and the fixed MAP log-weight shift."""
        mean_map, cov_map = self.laplace_reference()
        chol = np.linalg.cholesky(cov_map + 1e-12 * np.eye(self.dim))
        sign, logdet = np.linalg.slogdet(cov_map + 1e-12 * np.eye(self.dim))
        assert sign > 0

        z = rng.standard_normal((n_draws, self.dim))
        chi = rng.chisquare(df, size=n_draws) / df
        scale = 1.0
        draws = mean_map[None, :] + (z @ chol.T) * (scale / np.sqrt(chi)[:, None])

        # Vectorized FP64 target log-density in moderate chunks for bounded peak memory
        inv_var = 1.0 / (self.prior_sd**2)
        log_p = np.empty(n_draws, dtype=np.float64)
        chunk = 512
        for start in range(0, n_draws, chunk):
            b_chunk = draws[start : start + chunk]  # (C, D)
            eta = self.X @ b_chunk.T  # (N, C)
            ll = np.sum(self.y[:, None] * eta - np.logaddexp(0.0, eta), axis=0)
            lp = -0.5 * np.sum(b_chunk * b_chunk, axis=1) * inv_var
            log_p[start : start + chunk] = ll + lp

        # Exact multivariate Student-t proposal log-density
        diff = (draws - mean_map[None, :]) / scale
        sol = np.linalg.solve(chol, diff.T)  # (D, n_draws)
        quad = np.sum(sol * sol, axis=0)
        log_q_mode = (
            float(gammaln(0.5 * (df + self.dim)) - gammaln(0.5 * df))
            - 0.5 * self.dim * math.log(df * math.pi)
            - 0.5 * float(logdet)
            - self.dim * math.log(scale)
        )
        log_q = log_q_mode - 0.5 * (df + self.dim) * np.log1p(quad / df)
        return draws, log_p - log_q, self.log_density(mean_map) - log_q_mode

    def _draw_is_weighted(self, *, n_draws, rng, df=100.0):
        draws, log_w, _ = self._draw_is_raw(n_draws=n_draws, df=df, rng=rng)
        log_w_norm = log_w - float(logsumexp(log_w))
        w = np.exp(log_w_norm)
        return draws, w

    def _sample_independent_is_pool(
        self,
        *,
        n_out: int,
        rng: np.random.Generator,
        df: float = 100.0,
    ) -> np.ndarray:
        """Draw `n_out` systematic-resampled posterior draws from an independent IS sample."""
        n_prop = max(int(math.ceil(1.25 * int(n_out))), 160)
        draws, w = self._draw_is_weighted(n_draws=n_prop, df=df, rng=rng)
        u0 = (rng.random() + np.arange(n_out)) / n_out
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        return draws[np.searchsorted(cdf, u0)]

    def is_reference(self, *, n_draws: int = 2560, df: float = 100.0) -> dict[str, Any]:
        """Exact defensive Student-t importance-sampled posterior reference around Newton MAP.

        Replaces the overly loose hardcoded Laplace uncertainty floor (which accidentally
        excluded both Exploratory and Standard rungs) with genuine Kish-ESS MCSEs.
        """
        cache_key = (int(n_draws), float(df))
        if getattr(self, "_is_ref_cache_key", None) == cache_key and getattr(self, "_is_ref_cache", None) is not None:
            return self._is_ref_cache

        rng = np.random.default_rng(self.seed + 7771)
        draws, w = self._draw_is_weighted(n_draws=n_draws, df=df, rng=rng)
        ess = float(1.0 / np.sum(w * w))

        mean = np.sum(w[:, None] * draws, axis=0)
        centered = draws - mean[None, :]
        var = np.sum(w[:, None] * (centered * centered), axis=0)
        sd = np.sqrt(np.maximum(var, 1e-12))

        # Genuine empirical Kish-ESS MCSEs in standardized units
        mean_mcse = float(1.0 / math.sqrt(max(ess, 1.0)))
        spread_mcse = float(1.0 / math.sqrt(max(2.0 * ess, 1.0)))
        tail_mcse = float(math.sqrt(0.05 * 0.95 / max(ess, 1.0)))

        # Systematic resample for diagnostics
        u0 = (rng.random() + np.arange(min(1024, n_draws))) / min(1024, n_draws)
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        resamp = draws[np.searchsorted(cdf, u0)]

        out = {
            "mean": mean,
            "sd": sd,
            "draws": draws,
            "weights": w,
            "resamp": resamp,
            "ess": ess,
            "mean_mcse": mean_mcse,
            "spread_mcse": spread_mcse,
            "tail_mcse": tail_mcse,
        }
        self._is_ref_cache_key = cache_key
        self._is_ref_cache = out
        return out

    def build_case_spec(self, *, weight: float = 1.0, include_mmd: bool = True) -> CaseSpec:
        ref = self.is_reference(n_draws=2560)
        mean = ref["mean"]
        sd = ref["sd"]
        mean_mcse = float(ref["mean_mcse"])
        spread_mcse = float(ref["spread_mcse"])
        tail_mcse = float(ref["tail_mcse"])
        draws = ref["draws"]
        w = ref["weights"]

        # Exact weighted empirical CDF per coordinate from IS reference
        cdfs = []
        for j in range(self.dim):
            order = np.argsort(draws[:, j])
            xs = draws[order, j]
            cs = np.cumsum(w[order])
            cs[-1] = 1.0
            cdfs.append((xs, cs))

        def _make_cdf(xs: np.ndarray, cs: np.ndarray) -> Callable[[float], float]:
            def _cdf(v: float) -> float:
                idx = int(np.searchsorted(xs, v, side="right")) - 1
                return 0.0 if idx < 0 else float(cs[idx])

            return _cdf

        coord_refs = tuple(
            CoordinateRef(
                name=f"beta.{j}",
                finite_variance=True,
                mean=float(mean[j]),
                sd=float(sd[j]),
                cdf_fn=_make_cdf(cdfs[j][0], cdfs[j][1]),
                mean_mcse=mean_mcse,
                spread_mcse=spread_mcse,
                tail_mcse=tail_mcse,
            )
            for j in range(self.dim)
        )

        mmd_cal: MMDCalibration | None = None
        if include_mmd:
            # Independent disjoint IS pools for ref_calib, ref_eval, and every clean/defect run
            # so calibration never resamples from the same finite pool containing ref_eval.
            calib_rng = np.random.default_rng(self.seed + 7772)
            eval_rng = np.random.default_rng(self.seed + 7773)
            ref_calib = self._sample_independent_is_pool(n_out=160, rng=calib_rng)
            ref_eval = self._sample_independent_is_pool(n_out=160, rng=eval_rng)
            shift_vec = 0.5 * sd

            def _clean(r: np.random.Generator, n: int) -> np.ndarray:
                return self._sample_independent_is_pool(n_out=n, rng=r)

            def _defect(r: np.random.Generator, n: int) -> np.ndarray:
                return self._sample_independent_is_pool(n_out=n, rng=r) + shift_vec[None, :]

            mmd_cal = calibrate_mmd(
                ref_calib,
                ref_eval,
                clean_sampler=_clean,
                defect_sampler=_defect,
                defect_description="0.5-SD global mean shift on correlated logistic posterior",
                eval_n_draws=128,
                n_calib_runs=8,
                alpha=0.05,
                min_power=0.80,
                seed=self.seed + 501,
            )

        return CaseSpec(
            case_id=self.case_id,
            contract=TaskContract(output="distribution", access="whitebox", workload=WorkloadSpec.single()),
            weight=weight,
            coord_refs=coord_refs,
            queries=(),
            mmd_calibration=mmd_cal,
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

    def _marginal_proposal_and_eval(self) -> tuple[Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray]], np.ndarray, np.ndarray, float]:
        """Cache exact 7D marginal sufficient statistics, MAP, and Laplace proposal."""
        if getattr(self, "_marg_prop_cache", None) is not None:
            return self._marg_prop_cache

        n_global = 3 + self.n_features
        n_g = np.bincount(self.group_idx, minlength=self.n_groups).astype(np.float64)
        sum_y_g = np.bincount(self.group_idx, weights=self.y, minlength=self.n_groups)
        sum_X_g = np.zeros((self.n_groups, self.n_features), dtype=np.float64)
        for p_idx in range(self.n_features):
            sum_X_g[:, p_idx] = np.bincount(self.group_idx, weights=self.X[:, p_idx], minlength=self.n_groups)
        A = np.column_stack([np.ones(self.n_obs, dtype=np.float64), self.X])
        G_AA = A.T @ A  # (P+1, P+1)
        g_Ay = A.T @ self.y  # (P+1,)
        y_sq = float(np.dot(self.y, self.y))

        def _marginal_lp_and_cond(phi: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            mu0 = float(phi[0])
            log_tau = float(phi[1])
            log_sigma = float(phi[2])
            beta = phi[3:]
            if abs(log_tau) > 20.0 or abs(log_sigma) > 20.0:
                return -math.inf, np.zeros(self.n_groups), np.ones(self.n_groups)
            tau = math.exp(log_tau)
            inv_s2 = math.exp(-2.0 * log_sigma)
            u = np.concatenate([[mu0], beta])
            rss0 = max(0.0, y_sq - 2.0 * float(np.dot(g_Ay, u)) + float(u @ G_AA @ u))
            s_g = sum_y_g - n_g * mu0 - sum_X_g @ beta
            prec_g = 1.0 + (tau * tau) * inv_s2 * n_g
            var_g = 1.0 / prec_g
            mean_g = (tau * inv_s2 * s_g) * var_g
            ll_marg = (
                -self.n_obs * log_sigma
                - 0.5 * inv_s2 * rss0
                + 0.5 * float(np.sum(prec_g * (mean_g * mean_g) - np.log(prec_g)))
            )
            lp_prior = (
                -0.5 * (mu0 / 2.0) ** 2
                - 0.5 * ((log_tau + 0.5) / 0.7) ** 2
                - 0.5 * (log_sigma / 0.7) ** 2
                - 0.5 * float(np.dot(beta, beta)) / (1.5**2)
            )
            return float(ll_marg + lp_prior), mean_g, var_g

        mode_full, _ = self.laplace_reference()
        res = minimize(
            lambda ph: -_marginal_lp_and_cond(ph)[0],
            mode_full[:n_global].copy(),
            method="BFGS",
            options={"gtol": 1e-7, "maxiter": 200},
        )
        phi_map = res.x
        eps = 1e-4
        h_marg = np.zeros((n_global, n_global), dtype=np.float64)
        f0 = _marginal_lp_and_cond(phi_map)[0]
        for i in range(n_global):
            ei = np.zeros(n_global)
            ei[i] = eps
            fp = _marginal_lp_and_cond(phi_map + ei)[0]
            fm = _marginal_lp_and_cond(phi_map - ei)[0]
            h_marg[i, i] = -(fp - 2.0 * f0 + fm) / (eps * eps)
            for j in range(i + 1, n_global):
                ej = np.zeros(n_global)
                ej[j] = eps
                fpp = _marginal_lp_and_cond(phi_map + ei + ej)[0]
                fpm = _marginal_lp_and_cond(phi_map + ei - ej)[0]
                fmp = _marginal_lp_and_cond(phi_map - ei + ej)[0]
                fmm = _marginal_lp_and_cond(phi_map - ei - ej)[0]
                hij = -(fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
                h_marg[i, j] = hij
                h_marg[j, i] = hij
        eigvals, eigvecs = np.linalg.eigh(0.5 * (h_marg + h_marg.T))
        eigvals = np.maximum(eigvals, 1e-6)
        cov_phi = (eigvecs / eigvals[None, :]) @ eigvecs.T
        chol_phi = np.linalg.cholesky(cov_phi + 1e-12 * np.eye(n_global))
        _, logdet_phi = np.linalg.slogdet(cov_phi + 1e-12 * np.eye(n_global))
        suff = (n_g, sum_y_g, sum_X_g, G_AA, g_Ay, y_sq)
        self._marg_prop_cache = (_marginal_lp_and_cond, phi_map, chol_phi, float(logdet_phi), suff)
        return self._marg_prop_cache

    def _draw_marginal_raw(
        self,
        *,
        n_draws: int,
        df: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Raw marginal weights and conditional moments of the group effects."""
        marginal, phi_map, chol_phi, logdet_phi, suff = self._marginal_proposal_and_eval()
        n_g, sum_y_g, sum_X_g, G_AA, g_Ay, y_sq = suff
        n_global = 3 + self.n_features
        z_raw = rng.standard_normal((n_draws, n_global))
        chi = rng.chisquare(df, size=n_draws) / df
        scale = 1.08
        phi_draws = phi_map[None, :] + (z_raw @ chol_phi.T) * (scale / np.sqrt(chi)[:, None])

        mu0 = phi_draws[:, 0]
        log_tau = phi_draws[:, 1]
        log_sigma = phi_draws[:, 2]
        beta = phi_draws[:, 3:]
        valid = (np.abs(log_tau) <= 20.0) & (np.abs(log_sigma) <= 20.0)
        lt_safe = np.where(valid, log_tau, 0.0)
        ls_safe = np.where(valid, log_sigma, 0.0)
        tau = np.exp(lt_safe)
        inv_s2 = np.exp(-2.0 * ls_safe)
        u = np.column_stack([mu0, beta])
        quad_u = np.einsum("si,ij,sj->s", u, G_AA, u)
        rss0 = np.maximum(0.0, y_sq - 2.0 * (u @ g_Ay) + quad_u)
        s_g = sum_y_g[None, :] - mu0[:, None] * n_g[None, :] - beta @ sum_X_g.T
        prec_g = 1.0 + ((tau * tau) * inv_s2)[:, None] * n_g[None, :]
        cond_vars = 1.0 / prec_g
        cond_means = ((tau * inv_s2)[:, None] * s_g) * cond_vars
        ll_marg = (
            -self.n_obs * ls_safe
            - 0.5 * inv_s2 * rss0
            + 0.5 * np.sum(prec_g * (cond_means * cond_means) - np.log(prec_g), axis=1)
        )
        lp_prior = (
            -0.5 * (mu0 / 2.0) ** 2
            - 0.5 * ((lt_safe + 0.5) / 0.7) ** 2
            - 0.5 * (ls_safe / 0.7) ** 2
            - 0.5 * np.sum(beta * beta, axis=1) / (1.5**2)
        )
        log_p = np.where(valid, ll_marg + lp_prior, -math.inf)
        cond_means = np.where(valid[:, None], cond_means, 0.0)
        cond_vars = np.where(valid[:, None], cond_vars, 1.0)

        diff = (phi_draws - phi_map[None, :]) / scale
        sol = np.linalg.solve(chol_phi, diff.T)
        quad = np.sum(sol * sol, axis=0)
        log_q_mode = (
            float(gammaln(0.5 * (df + n_global)) - gammaln(0.5 * df))
            - 0.5 * n_global * math.log(df * math.pi)
            - 0.5 * logdet_phi
            - n_global * math.log(scale)
        )
        log_q = log_q_mode - 0.5 * (df + n_global) * np.log1p(quad / df)
        return phi_draws, log_p - log_q, cond_means, cond_vars, marginal(phi_map)[0] - log_q_mode

    def _draw_is_raw(self, *, n_draws, rng, df=10.0):
        phi, lw, mu, var, log_c0 = self._draw_marginal_raw(n_draws=n_draws, df=df, rng=rng)
        z = mu + np.sqrt(var) * rng.standard_normal(mu.shape)
        return np.hstack([phi, z]), lw, log_c0

    def _draw_marginal_is(self, *, n_draws, df, rng):
        phi_draws, log_w, cond_means, cond_vars, _ = self._draw_marginal_raw(n_draws=n_draws, df=df, rng=rng)
        log_w_norm = log_w - float(logsumexp(log_w))
        w = np.exp(log_w_norm)
        return phi_draws, w, cond_means, cond_vars

    def _sample_independent_hier_pool(
        self,
        *,
        n_out: int,
        rng: np.random.Generator,
        df: float = 10.0,
    ) -> np.ndarray:
        """Draw `n_out` full-dim posterior draws from an independent Rao-Blackwellized IS run."""
        n_prop = max(int(math.ceil(1.25 * int(n_out))), 200)
        phi_draws, w, cond_means, cond_vars = self._draw_marginal_is(n_draws=n_prop, df=df, rng=rng)
        u0 = (rng.random() + np.arange(n_out)) / n_out
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        idx_pool = np.searchsorted(cdf, u0)
        z_samp = cond_means[idx_pool] + np.sqrt(cond_vars[idx_pool]) * rng.standard_normal((n_out, self.n_groups))
        return np.hstack([phi_draws[idx_pool], z_samp])

    def marginal_is_reference(self, *, n_draws: int = 2500, df: float = 10.0) -> dict[str, Any]:
        """Exact Rao-Blackwellized IS reference by analytically integrating out all G group effects z_g.

        Given global parameters phi = (mu0, log_tau, log_sigma, beta), z_0..z_{G-1} are conditionally
        independent Gaussians. Integrating z out in closed form via per-group sufficient statistics
        reduces the 507D target to an exact 7D marginal posterior, achieving high Kish-ESS in < 50ms
        with genuine MCSEs that cleanly resolve Exploratory and Standard rungs.
        """
        cache_key = (int(n_draws), float(df))
        if getattr(self, "_is_ref_cache_key", None) == cache_key and getattr(self, "_is_ref_cache", None) is not None:
            return self._is_ref_cache

        rng = np.random.default_rng(self.seed + 8881)
        phi_draws, w, cond_means, cond_vars = self._draw_marginal_is(n_draws=n_draws, df=df, rng=rng)
        ess = float(1.0 / np.sum(w * w))

        # Exact posterior mean & SD for global params (IS) + Rao-Blackwellized z_g moments
        mean_phi = np.sum(w[:, None] * phi_draws, axis=0)
        var_phi = np.sum(w[:, None] * ((phi_draws - mean_phi[None, :]) ** 2), axis=0)

        mean_z = np.sum(w[:, None] * cond_means, axis=0)
        var_z = np.sum(w[:, None] * (cond_vars + (cond_means - mean_z[None, :]) ** 2), axis=0)

        mean_all = np.concatenate([mean_phi, mean_z])
        sd_all = np.sqrt(np.maximum(np.concatenate([var_phi, var_z]), 1e-12))

        mean_mcse = float(1.0 / math.sqrt(max(ess, 1.0)))
        spread_mcse = float(1.0 / math.sqrt(max(2.0 * ess, 1.0)))
        tail_mcse = float(math.sqrt(0.05 * 0.95 / max(ess, 1.0)))

        # Draw exact full-dim resampled pool for diagnostics
        n_pool = 512
        u0 = (rng.random() + np.arange(n_pool)) / n_pool
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        idx_pool = np.searchsorted(cdf, u0)
        z_samp = cond_means[idx_pool] + np.sqrt(cond_vars[idx_pool]) * rng.standard_normal((n_pool, self.n_groups))
        pool_full = np.hstack([phi_draws[idx_pool], z_samp])

        out = {
            "mean": mean_all,
            "sd": sd_all,
            "phi_draws": phi_draws,
            "cond_means": cond_means,
            "cond_sds": np.sqrt(np.maximum(cond_vars, 1e-18)),
            "weights": w,
            "pool": pool_full,
            "ess": ess,
            "mean_mcse": mean_mcse,
            "spread_mcse": spread_mcse,
            "tail_mcse": tail_mcse,
        }
        self._is_ref_cache_key = cache_key
        self._is_ref_cache = out
        return out

    def build_case_spec(self, *, weight: float = 1.0, include_mmd: bool = True) -> CaseSpec:
        ref = self.marginal_is_reference(n_draws=2500)
        mean = ref["mean"]
        sd = ref["sd"]
        mean_mcse = float(ref["mean_mcse"])
        spread_mcse = float(ref["spread_mcse"])
        tail_mcse = float(ref["tail_mcse"])
        phi_draws = ref["phi_draws"]
        cond_means = ref["cond_means"]
        cond_sds = ref["cond_sds"]
        w = ref["weights"]
        n_global = 3 + self.n_features
        names = (
            ["mu0", "log_tau", "log_sigma"]
            + [f"beta.{j}" for j in range(self.n_features)]
            + [f"z.{g}" for g in range(self.n_groups)]
        )

        # Exact weighted empirical CDF for global parameters phi, and exact Rao-Blackwellized
        # conditional-Gaussian mixture CDF sum_s w_s * Phi((v - m_{s,g}) / s_{s,g}) for z_g.
        def _make_emp_cdf(vals: np.ndarray, weights: np.ndarray) -> Callable[[float], float]:
            order = np.argsort(vals)
            xs = vals[order]
            cs = np.cumsum(weights[order])
            cs[-1] = 1.0

            def _cdf(v: float) -> float:
                idx = int(np.searchsorted(xs, v, side="right")) - 1
                return 0.0 if idx < 0 else float(cs[idx])

            return _cdf

        def _make_rb_mix_cdf(ms: np.ndarray, sds: np.ndarray, weights: np.ndarray) -> Callable[[float], float]:
            def _cdf(v: float) -> float:
                return float(np.dot(weights, ndtr((v - ms) / sds)))

            return _cdf

        coord_refs_list: list[CoordinateRef] = []
        for j in range(self.dim):
            if j < n_global:
                cdf_fn = _make_emp_cdf(phi_draws[:, j], w)
            else:
                g = j - n_global
                cdf_fn = _make_rb_mix_cdf(cond_means[:, g], cond_sds[:, g], w)
            coord_refs_list.append(
                CoordinateRef(
                    name=names[j],
                    finite_variance=True,
                    mean=float(mean[j]),
                    sd=float(sd[j]),
                    cdf_fn=cdf_fn,
                    mean_mcse=mean_mcse,
                    spread_mcse=spread_mcse,
                    tail_mcse=tail_mcse,
                )
            )
        coord_refs = tuple(coord_refs_list)

        mmd_cal: MMDCalibration | None = None
        if include_mmd:
            # Disjoint independent IS pools for ref_calib, ref_eval, and every calibration draw
            calib_rng = np.random.default_rng(self.seed + 8882)
            eval_rng = np.random.default_rng(self.seed + 8883)
            ref_calib = self._sample_independent_hier_pool(n_out=160, rng=calib_rng)
            ref_eval = self._sample_independent_hier_pool(n_out=160, rng=eval_rng)
            shift_vec = 0.5 * sd

            def _clean(r: np.random.Generator, n: int) -> np.ndarray:
                return self._sample_independent_hier_pool(n_out=n, rng=r)

            def _defect(r: np.random.Generator, n: int) -> np.ndarray:
                return self._sample_independent_hier_pool(n_out=n, rng=r) + shift_vec[None, :]

            mmd_cal = calibrate_mmd(
                ref_calib,
                ref_eval,
                clean_sampler=_clean,
                defect_sampler=_defect,
                defect_description="0.5-SD global shift on hierarchical posterior",
                eval_n_draws=128,
                n_calib_runs=8,
                alpha=0.05,
                min_power=0.80,
                seed=self.seed + 502,
            )

        return CaseSpec(
            case_id=self.case_id,
            contract=TaskContract(output="distribution", access="whitebox", workload=WorkloadSpec.single()),
            weight=weight,
            coord_refs=coord_refs,
            queries=(),
            mmd_calibration=mmd_cal,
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

    def sample_exact(self, rng: np.random.Generator, n: int, *, p0: float = 0.5) -> np.ndarray:
        """Exact i.i.d. draws from the 2-mode correlated high-D Gaussian mixture."""
        comp = rng.random(n) >= p0
        chol = getattr(self, "_chol_cache", None)
        if chol is None:
            chol = np.linalg.cholesky(self.cov)
            self._chol_cache = chol
        z = rng.standard_normal((n, self.dim)) @ chol.T
        return z + self.centers[comp.astype(int)]

    def build_case_spec(self, *, weight: float = 1.0, include_mmd: bool = True) -> CaseSpec:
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

        mmd_cal: MMDCalibration | None = None
        if include_mmd:
            rng = np.random.default_rng(self.seed + 503)
            ref_calib = self.sample_exact(rng, 400, p0=0.5)
            ref_eval = self.sample_exact(rng, 400, p0=0.5)
            mmd_cal = calibrate_mmd(
                ref_calib,
                ref_eval,
                clean_sampler=lambda r, n: self.sample_exact(r, n, p0=0.5),
                defect_sampler=lambda r, n: self.sample_exact(r, n, p0=0.65),
                defect_description="15pp mode-mass shift (0.65/0.35 instead of 0.50/0.50) in high-D",
                eval_n_draws=300,
                n_calib_runs=10,
                alpha=0.05,
                min_power=0.80,
                seed=self.seed + 504,
            )

        return CaseSpec(
            case_id=self.case_id,
            contract=TaskContract(output="distribution", access="whitebox", workload=WorkloadSpec.single()),
            weight=weight,
            coord_refs=coord_refs,
            queries=queries,
            mmd_calibration=mmd_cal,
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


def make_jaxpr(
    target: GPUTarget,
    *,
    dtype: str = "float64",
    accum_dtype: str | None = None,
) -> Any:
    """Expose the traced white-box `ClosedJaxpr` computation graph for `target`.

    Enables genuine compiler-pass reparameterization (Paper 07) and backward linear
    bound propagation / CROWN-OS* (Paper 05) without breaking the opaque callable path.
    """
    import jax
    import jax.numpy as jnp

    fn = make_jax_log_density(target, dtype=dtype, accum_dtype=accum_dtype)
    dt = jnp.float64 if dtype == "float64" else jnp.float32
    x0 = jnp.zeros((target.dim,), dtype=dt)
    return jax.make_jaxpr(fn)(x0)
