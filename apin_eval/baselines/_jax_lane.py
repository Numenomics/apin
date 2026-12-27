"""Shared JAX peer lane: mandatory BridgeStan-vs-JAX parity gate and JIT/sampling timing split.

A JAX re-implementation of a Stan target is only allowed to run as a peer after it matches the
BridgeStan model on 32 deterministic points:

    |lp_jax - lp_bs|           <= 1e-9 * max(1, |lp_bs|)
    max |grad_jax - grad_bs|   <= 1e-7 * max(1, max |grad_bs|)

in float64 (`jax_enable_x64`). A failed gate raises `ParityGateError` and the peer does not run.
Timing is reported as `jit_s` (ahead-of-time compile of the value-and-gradient) and
`sampling_s` (the sampler call), never as one blended number.
"""

from __future__ import annotations

import importlib
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..bnn_suite import bnn_jax_lp_u, is_bnn_suite_case

PARITY_POINTS = 32
LP_TOL = 1e-9
GRAD_TOL = 1e-7

LpGrad = Callable[[np.ndarray], tuple[float, np.ndarray]]


class ParityGateError(RuntimeError):
    """The JAX density disagrees with BridgeStan beyond tolerance; the peer must not run."""


class JaxUnavailableError(RuntimeError):
    """An optional JAX-family dependency is missing."""


def import_optional(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise JaxUnavailableError(f"optional peer dependency `{name}` is not installed") from exc


def is_available(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


@dataclass(frozen=True)
class ParityReport:
    n_points: int
    max_lp_err: float
    max_grad_err: float
    lp_tol: float
    grad_tol: float

    @property
    def passed(self) -> bool:
        return self.max_lp_err <= self.lp_tol and self.max_grad_err <= self.grad_tol

    def to_json(self) -> dict[str, Any]:
        return {
            "n_points": self.n_points,
            "max_lp_err": self.max_lp_err,
            "max_grad_err": self.max_grad_err,
            "lp_tol": self.lp_tol,
            "grad_tol": self.grad_tol,
            "passed": self.passed,
        }


def parity_points(dim: int, *, seed: int = 0, scale: float = 1.0, center: np.ndarray | None = None) -> np.ndarray:
    """32 deterministic unconstrained points: half Gaussian, half on a scaled sphere shell."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x7A11]))
    g = rng.standard_normal((PARITY_POINTS, dim))
    g[PARITY_POINTS // 2 :] *= 2.0 / np.maximum(np.linalg.norm(g[PARITY_POINTS // 2 :], axis=1, keepdims=True) / math.sqrt(dim), 1e-12)
    g *= scale
    c = np.zeros(dim) if center is None else np.asarray(center, dtype=np.float64)
    return c[None, :] + g


def check_parity(reference: LpGrad, candidate: LpGrad, points: np.ndarray, *, lp_tol: float = LP_TOL, grad_tol: float = GRAD_TOL) -> ParityReport:
    lp_err = 0.0
    g_err = 0.0
    for x in np.asarray(points, dtype=np.float64):
        lp_r, g_r = reference(x)
        lp_c, g_c = candidate(x)
        g_r = np.asarray(g_r, dtype=np.float64)
        g_c = np.asarray(g_c, dtype=np.float64)
        if (
            not (math.isfinite(lp_r) and math.isfinite(lp_c))
            or g_r.shape != g_c.shape
            or not (np.all(np.isfinite(g_r)) and np.all(np.isfinite(g_c)))
        ):
            return ParityReport(len(points), math.inf, math.inf, lp_tol, grad_tol)
        lp_err = max(lp_err, abs(lp_c - lp_r) / max(1.0, abs(lp_r)))
        g_err = max(g_err, float(np.max(np.abs(g_c - g_r))) / max(1.0, float(np.max(np.abs(g_r)))))
    return ParityReport(len(points), lp_err, g_err, lp_tol, grad_tol)


def require_parity(reference: LpGrad, candidate: LpGrad, points: np.ndarray, **kw: float) -> ParityReport:
    rep = check_parity(reference, candidate, points, **kw)
    if not rep.passed:
        raise ParityGateError(
            f"JAX/BridgeStan parity failed on {rep.n_points} points: lp err {rep.max_lp_err:.3e} "
            f"(tol {rep.lp_tol:.0e}), grad err {rep.max_grad_err:.3e} (tol {rep.grad_tol:.0e})"
        )
    return rep


def bridgestan_lp_grad(model: Any) -> LpGrad:
    """`(lp, grad)` of a `bridgestan.StanModel` on the unconstrained scale (jacobian=True)."""

    def _f(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = model.log_density_gradient(np.ascontiguousarray(x, dtype=np.float64), propto=False, jacobian=True)
        return float(lp), np.asarray(g, dtype=np.float64)

    return _f


def jax_lp_grad(logp: Callable[[Any], Any], jax: Any | None = None) -> LpGrad:
    """Jitted float64 `(lp, grad)` of a JAX log density as NumPy values."""
    jax = jax or import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    vg = jax.jit(jax.value_and_grad(logp))
    compiled: dict[tuple[int, int], Any] = {}
    logp_key = id(logp)

    def _f(x: np.ndarray) -> tuple[float, np.ndarray]:
        d = int(np.asarray(x).shape[0])
        key = (logp_key, d)
        if key not in compiled:
            compiled[key] = vg.lower(np.zeros(d)).compile()
        lp, g = compiled[key](np.asarray(x, dtype=np.float64))
        return float(lp), np.asarray(g, dtype=np.float64)

    return _f


def compile_seconds(logp: Callable[[Any], Any], dim: int, jax: Any | None = None) -> float:
    """Wall seconds to AOT-compile `value_and_grad(logp)` for a `(dim,)` float64 input."""
    jax = jax or import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    t0 = time.perf_counter()
    jax.jit(jax.value_and_grad(logp)).lower(np.zeros(dim)).compile()
    return time.perf_counter() - t0


@dataclass(frozen=True)
class LaneTiming:
    jit_s: float
    sampling_s: float
    warmup_s: float = 0.0

    @property
    def sample_wall_s(self) -> float:
        """Warmup + sampling wall time, excluding ahead-of-time density JIT compilation."""
        return self.warmup_s + self.sampling_s

    @property
    def total_s(self) -> float:
        return self.jit_s + self.warmup_s + self.sampling_s

    def to_json(self) -> dict[str, float]:
        return {"jit_s": self.jit_s, "warmup_s": self.warmup_s, "sampling_s": self.sampling_s, "total_s": self.total_s}


def case_parity_spec(case_id: str, dim: int, seed: int) -> tuple[np.ndarray, float, float]:
    """Return `(points, lp_tol, grad_tol)` for the mandatory JAX-vs-BridgeStan parity gate.

    Analytic targets use the standard zero-centered `parity_points` and `1e-9 / 1e-7` tolerances.
    `pdb_lotka_volterra` uses Stan's adaptive `integrate_ode_rk45(..., 1e-5, 1e-3, 500)`, which
    diverges to `log(0)` far outside the prior support and carries `~1e-5` RK45 solver error;
    its parity points are centered near the prior median with ODE-solver tolerances.
    """
    if case_id == "pdb_lotka_volterra":
        center = np.array([-0.60, -3.58, -0.22, -3.73, 3.53, 1.78, -1.39, -1.38], dtype=np.float64)
        return parity_points(dim, seed=seed, scale=0.15, center=center), 1e-4, 1e-3
    if case_id == "pdb_bym2_offset_only":
        # Poisson-log likelihood overflows exp(eta) when unconstrained log-sigma * max(theta) > 709;
        # scale=0.3 exercises the full unconstrained geometry while staying strictly finite in FP64.
        return parity_points(dim, seed=seed, scale=0.3), LP_TOL, GRAD_TOL
    return parity_points(dim, seed=seed), LP_TOL, GRAD_TOL


def jax_bundle_logp(case_id: str, data: dict[str, Any], jnp: Any | None = None) -> Callable[[Any], Any]:
    """JAX log density `log p_u(A z + b) + log|det A|` of a Frontier/Friends/PosteriorDB Stan bundle."""
    if jnp is None:
        jax = import_optional("jax")
        jax.config.update("jax_enable_x64", True)
        jnp = import_optional("jax.numpy")
    if case_id in _POSTERIORDB_CASES:
        return _posteriordb_logp(case_id, data, jnp)
    A = np.asarray(data["A"], dtype=np.float64)
    b = np.asarray(data["b"], dtype=np.float64)
    logdet_a = float(data["log_abs_det_A"])
    d = int(data["D"])

    def lse(v: Any) -> Any:
        m = jnp.max(v)
        return m + jnp.log(jnp.sum(jnp.exp(v - m)))

    def mvn_parts(sigma: np.ndarray) -> tuple[np.ndarray, float]:
        chol = np.linalg.cholesky(sigma)
        return np.linalg.inv(chol), float(np.sum(np.log(np.diag(chol))))

    if case_id in ("exact_bimodal_2d", "exact_multimodal_4d", "student_t_mix_10d", "exact_student_t_4d", "ill_cond_gaussian_100d"):
        sigma = np.asarray(data["L"]) @ np.asarray(data["L"]).T if case_id == "ill_cond_gaussian_100d" else np.asarray(data["Sigma"])
        linv, half_logdet = mvn_parts(sigma)
    if case_id in ("exact_bimodal_2d", "exact_multimodal_4d"):
        mu, lw = np.asarray(data["mu"]), np.asarray(data["log_w"])
        const = -half_logdet - 0.5 * d * math.log(2.0 * math.pi)

        def lp_u(u: Any) -> Any:
            q = jnp.sum(((u[None, :] - mu) @ linv.T) ** 2, axis=1)
            return lse(lw + const - 0.5 * q)

    elif case_id in ("exact_student_t_4d", "student_t_mix_10d"):
        from scipy.special import gammaln

        nu = float(data["nu"])
        mu = np.atleast_2d(np.asarray(data["mu"], dtype=np.float64))
        lw = np.asarray(data.get("log_w", [0.0]), dtype=np.float64)
        const = float(gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu)) - 0.5 * d * math.log(nu * math.pi) - half_logdet

        def lp_u(u: Any) -> Any:
            q = jnp.sum(((u[None, :] - mu) @ linv.T) ** 2, axis=1)
            return lse(lw + const - 0.5 * (nu + d) * jnp.log1p(q / nu))

    elif case_id == "exact_funnel_10d":
        v_sd = float(data["v_sd"])

        def lp_u(u: Any) -> Any:
            v = u[0]
            x = u[1:]
            lp_v = -0.5 * (v / v_sd) ** 2 - math.log(v_sd) - 0.5 * math.log(2.0 * math.pi)
            return lp_v - 0.5 * jnp.sum(x**2) * jnp.exp(-v) - (d - 1) * (0.5 * v + 0.5 * math.log(2.0 * math.pi))

    elif case_id == "ill_cond_gaussian_100d":
        mu1 = np.asarray(data["mu"], dtype=np.float64)
        const = -half_logdet - 0.5 * d * math.log(2.0 * math.pi)

        def lp_u(u: Any) -> Any:
            return const - 0.5 * jnp.sum(((u - mu1) @ linv.T) ** 2)

    elif case_id in _SPLIT_CASES:
        lp_u = _split_lp_u(case_id, data, jnp, lse)

    elif case_id in _FRIENDS_CASES:
        lp_u = _friends_lp_u(case_id, data, jnp, lse)

    elif case_id in _FRIENDS_V06_CASES:
        from ..friends_v06 import friends_v06_jax_lp_u

        lp_u = friends_v06_jax_lp_u(case_id, data, jnp, lse)

    elif is_bnn_suite_case(case_id):
        lp_u = bnn_jax_lp_u(case_id, data, jnp)

    else:
        raise ValueError(f"unknown Frontier/Friends case {case_id!r}")

    def logp(z: Any) -> Any:
        return lp_u(A @ z + b) + logdet_a

    return logp


_SPLIT_CASES: frozenset[str] = frozenset(
    {
        "val_rotated_multidriver_funnel_16d",
        "val_twisted_banana_12d",
        "val_logistic_tail_bimodal_8d",
        "holdout_crossed_hierarchy_20d",
        "holdout_skew_anisotropic_64d",
        "holdout_laplace_multimodal_10d",
    }
)

_FRIENDS_CASES: frozenset[str] = frozenset(
    {
        "friends_few_group_j4",
        "friends_ordinal_j5_k4",
        "friends_hmetad_sdt",
        "friends_gp_lengthscale_funnel",
        "friends_bnn_xor_moons",
        "friends_breast_cancer_bnn",
        "friends_digits_bnn",
    }
)

_FRIENDS_V06_CASES: frozenset[str] = frozenset(
    {
        "friends_horseshoe_sparse",
        "friends_pk_ode_hier",
        "friends_meas_error_missing",
        "friends_dyadic_network",
        "friends_weibull_survival",
        "friends_mrp_crossed_logistic",
        "friends_hmm_regime",
    }
)

_POSTERIORDB_CASES: frozenset[str] = frozenset(
    {
        "pdb_eight_schools_centered",
        "pdb_eight_schools_noncentered",
        "pdb_gp_regr",
        "pdb_garch11",
        "pdb_low_dim_gauss_mix",
        "pdb_blr",
        "pdb_lotka_volterra",
        "pdb_arma11",
        "pdb_diamonds",
        "pdb_radon_variable_intercept_slope_noncentered",
        "pdb_bym2_offset_only",
    }
)


def _posteriordb_logp(case_id: str, data: dict[str, Any], jnp: Any) -> Callable[[Any], Any]:
    """Native JAX unconstrained `log p(u) + log|det J|` matching the 8 PosteriorDB Stan models (`propto=False`)."""
    from scipy.special import gammaln

    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    log_pi = math.log(math.pi)
    is_jax = str(getattr(jnp, "__name__", "")).startswith("jax")

    def arr(key: str, dtype: Any = np.float64) -> Any:
        return jnp.asarray(np.asarray(data[key], dtype=dtype))

    def sp(t: Any) -> Any:
        return jnp.logaddexp(0.0, t)

    def normal_lpdf(x: Any, mu: Any, sigma: Any) -> Any:
        return -0.5 * ((x - mu) / sigma) ** 2 - jnp.log(sigma) - half_log_2pi

    def cauchy_lpdf(x: Any, loc: float, scale: float) -> Any:
        return -log_pi - math.log(scale) - jnp.log1p(((x - loc) / scale) ** 2)

    def lognormal_lpdf(y: Any, mu: Any, sigma: Any) -> Any:
        log_y = jnp.log(y)
        return -0.5 * ((log_y - mu) / sigma) ** 2 - jnp.log(sigma) - log_y - half_log_2pi

    if case_id == "pdb_eight_schools_centered":
        j_dim = int(data["J"])
        y = arr("y")
        sigma = arr("sigma")

        def eight_c(u: Any) -> Any:
            theta = u[:j_dim]
            mu = u[j_dim]
            log_tau = u[j_dim + 1]
            tau = jnp.exp(log_tau)
            return (
                cauchy_lpdf(tau, 0.0, 5.0)
                + jnp.sum(normal_lpdf(theta, mu, tau))
                + jnp.sum(normal_lpdf(y, theta, sigma))
                + normal_lpdf(mu, 0.0, 5.0)
                + log_tau
            )

        return eight_c

    if case_id == "pdb_eight_schools_noncentered":
        j_dim = int(data["J"])
        y = arr("y")
        sigma = arr("sigma")

        def eight_nc(u: Any) -> Any:
            theta_trans = u[:j_dim]
            mu = u[j_dim]
            log_tau = u[j_dim + 1]
            tau = jnp.exp(log_tau)
            theta = theta_trans * tau + mu
            return (
                jnp.sum(normal_lpdf(theta_trans, 0.0, 1.0))
                + jnp.sum(normal_lpdf(y, theta, sigma))
                + normal_lpdf(mu, 0.0, 5.0)
                + cauchy_lpdf(tau, 0.0, 5.0)
                + log_tau
            )

        return eight_nc

    if case_id == "pdb_gp_regr":
        n = int(data["N"])
        x = np.asarray(data["x"], dtype=np.float64)
        y = arr("y")
        sq_dist = jnp.asarray((x[:, None] - x[None, :]) ** 2, dtype=np.float64)
        eye = jnp.asarray(np.eye(n, dtype=np.float64))
        gamma_const = 25.0 * math.log(4.0) - float(gammaln(25.0))
        if is_jax:
            from jax.scipy.linalg import solve_triangular
        else:
            from scipy.linalg import solve_triangular

        def gp_regr(u: Any) -> Any:
            log_rho, log_alpha, log_sigma = u[0], u[1], u[2]
            rho = jnp.exp(log_rho)
            alpha = jnp.exp(log_alpha)
            sigma = jnp.exp(log_sigma)
            cov = (alpha * alpha) * jnp.exp(-0.5 * sq_dist / (rho * rho)) + sigma * eye
            L = jnp.linalg.cholesky(cov)
            w = solve_triangular(L, y, lower=True)
            lp_y = -0.5 * n * math.log(2.0 * math.pi) - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * jnp.sum(w * w)
            lp_rho = gamma_const + 24.0 * log_rho - 4.0 * rho
            return (
                lp_rho
                + normal_lpdf(alpha, 0.0, 2.0)
                + normal_lpdf(sigma, 0.0, 1.0)
                + lp_y
                + log_rho
                + log_alpha
                + log_sigma
            )

        return gp_regr

    if case_id == "pdb_garch11":
        y = arr("y")
        y_prev = y[:-1]
        sigma1_sq = float(data["sigma1"]) ** 2

        if is_jax:
            import jax as _jax

            def garch11(u: Any) -> Any:
                mu, log_a0, raw_a1, raw_b1 = u[0], u[1], u[2], u[3]
                alpha0 = jnp.exp(log_a0)
                log_s1 = -sp(-raw_a1)
                log_1ms1 = -sp(raw_a1)
                alpha1 = jnp.exp(log_s1)
                one_minus_a1 = jnp.exp(log_1ms1)
                log_sb = -sp(-raw_b1)
                log_1msb = -sp(raw_b1)
                beta1 = one_minus_a1 * jnp.exp(log_sb)
                sq_res = (y_prev - mu) ** 2

                def step(sig_sq_prev: Any, sq_r: Any) -> tuple[Any, Any]:
                    sig_sq = alpha0 + alpha1 * sq_r + beta1 * sig_sq_prev
                    return sig_sq, sig_sq

                _, sig_sq_rest = _jax.lax.scan(step, jnp.asarray(sigma1_sq, dtype=jnp.float64), sq_res)
                sig_sq_all = jnp.concatenate([jnp.asarray([sigma1_sq], dtype=jnp.float64), sig_sq_rest])
                sigma = jnp.sqrt(sig_sq_all)
                jac = log_a0 + (log_s1 + log_1ms1) + (log_1ms1 + log_sb + log_1msb)
                return jnp.sum(normal_lpdf(y, mu, sigma)) + jac

        else:

            def garch11(u: Any) -> Any:
                mu, log_a0, raw_a1, raw_b1 = u[0], u[1], u[2], u[3]
                alpha0 = jnp.exp(log_a0)
                log_s1 = -sp(-raw_a1)
                log_1ms1 = -sp(raw_a1)
                alpha1 = jnp.exp(log_s1)
                one_minus_a1 = jnp.exp(log_1ms1)
                log_sb = -sp(-raw_b1)
                log_1msb = -sp(raw_b1)
                beta1 = one_minus_a1 * jnp.exp(log_sb)
                sig_sq = [sigma1_sq]
                for t in range(len(y_prev)):
                    sig_sq.append(alpha0 + alpha1 * (y_prev[t] - mu) ** 2 + beta1 * sig_sq[-1])
                sigma = jnp.sqrt(jnp.asarray(sig_sq, dtype=np.float64))
                jac = log_a0 + (log_s1 + log_1ms1) + (log_1ms1 + log_sb + log_1msb)
                return jnp.sum(normal_lpdf(y, mu, sigma)) + jac

        return garch11

    if case_id == "pdb_low_dim_gauss_mix":
        y = arr("y")
        beta_const = float(gammaln(10.0) - 2.0 * gammaln(5.0))

        def gauss_mix(u: Any) -> Any:
            mu1 = u[0]
            log_dmu = u[1]
            mu2 = mu1 + jnp.exp(log_dmu)
            log_s1, log_s2 = u[2], u[3]
            s1, s2 = jnp.exp(log_s1), jnp.exp(log_s2)
            raw_th = u[4]
            log_th = -sp(-raw_th)
            log_1mth = -sp(raw_th)
            lp1 = log_th + normal_lpdf(y, mu1, s1)
            lp2 = log_1mth + normal_lpdf(y, mu2, s2)
            m = jnp.maximum(lp1, lp2)
            ll = jnp.sum(m + jnp.log(jnp.exp(lp1 - m) + jnp.exp(lp2 - m)))
            lp_prior = (
                normal_lpdf(s1, 0.0, 2.0)
                + normal_lpdf(s2, 0.0, 2.0)
                + normal_lpdf(mu1, 0.0, 2.0)
                + normal_lpdf(mu2, 0.0, 2.0)
                + beta_const
                + 4.0 * log_th
                + 4.0 * log_1mth
            )
            jac = log_dmu + log_s1 + log_s2 + log_th + log_1mth
            return lp_prior + ll + jac

        return gauss_mix

    if case_id == "pdb_blr":
        d_beta = int(data["D"])
        X = arr("X")
        y = arr("y")

        def blr(u: Any) -> Any:
            beta = u[:d_beta]
            log_sigma = u[d_beta]
            sigma = jnp.exp(log_sigma)
            return (
                jnp.sum(normal_lpdf(beta, 0.0, 10.0))
                + normal_lpdf(sigma, 0.0, 10.0)
                + jnp.sum(normal_lpdf(y, X @ beta, sigma))
                + log_sigma
            )

        return blr

    if case_id == "pdb_arma11":
        y = arr("y")
        y0 = y[0]
        y_prev = y[:-1]
        y_curr = y[1:]

        if is_jax:
            import jax as _jax

            def arma11(u: Any) -> Any:
                mu, phi, theta, log_sigma = u[0], u[1], u[2], u[3]
                sigma = jnp.exp(log_sigma)
                err0 = y0 - (mu + phi * mu)

                def step(err_prev: Any, pair: tuple[Any, Any]) -> tuple[Any, Any]:
                    yp, yc = pair
                    nu_t = mu + phi * yp + theta * err_prev
                    err_t = yc - nu_t
                    return err_t, err_t

                _, err_rest = _jax.lax.scan(step, err0, (y_prev, y_curr))
                err = jnp.concatenate([err0[None], err_rest])
                return (
                    normal_lpdf(mu, 0.0, 10.0)
                    + normal_lpdf(phi, 0.0, 2.0)
                    + normal_lpdf(theta, 0.0, 2.0)
                    + cauchy_lpdf(sigma, 0.0, 2.5)
                    + jnp.sum(normal_lpdf(err, 0.0, sigma))
                    + log_sigma
                )

        else:

            def arma11(u: Any) -> Any:
                mu, phi, theta, log_sigma = u[0], u[1], u[2], u[3]
                sigma = jnp.exp(log_sigma)
                errs = [y0 - (mu + phi * mu)]
                for t in range(len(y_prev)):
                    errs.append(y_curr[t] - (mu + phi * y_prev[t] + theta * errs[-1]))
                err = jnp.asarray(errs, dtype=np.float64)
                return (
                    normal_lpdf(mu, 0.0, 10.0)
                    + normal_lpdf(phi, 0.0, 2.0)
                    + normal_lpdf(theta, 0.0, 2.0)
                    + cauchy_lpdf(sigma, 0.0, 2.5)
                    + jnp.sum(normal_lpdf(err, 0.0, sigma))
                    + log_sigma
                )

        return arma11

    if case_id == "pdb_lotka_volterra":
        ts = np.asarray(data["ts"], dtype=np.float64)
        dts = np.diff(np.concatenate([[0.0], ts]))
        n_sub = 16
        sub_dts_np = np.repeat(dts / n_sub, n_sub)
        sample_idx_np = np.arange(1, len(ts) + 1) * n_sub - 1
        y_init = arr("y_init")
        y_obs = arr("y")
        log_10 = math.log(10.0)

        if not is_jax:
            def lv_np(u: Any) -> Any:
                theta = np.exp(u[:4])
                log_z0 = np.asarray(u[4:6], dtype=np.float64)
                z_init = np.exp(log_z0)
                sigma = np.exp(u[6:8])
                alpha, beta, gamma, delta = theta

                def rhs(ls: np.ndarray) -> np.ndarray:
                    ls_c = np.clip(ls, -35.0, 35.0)
                    return np.array([alpha - beta * np.exp(ls_c[1]), -gamma + delta * np.exp(ls_c[0])])

                ls = log_z0.copy()
                traj = np.empty((len(sub_dts_np), 2), dtype=np.float64)
                for i, h in enumerate(sub_dts_np):
                    k1 = rhs(ls)
                    k2 = rhs(ls + 0.5 * h * k1)
                    k3 = rhs(ls + 0.5 * h * k2)
                    k4 = rhs(ls + h * k3)
                    ls = np.clip(ls + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -40.0, 40.0)
                    traj[i] = ls
                log_z = traj[sample_idx_np]
                if not np.isfinite(log_z).all() or np.any(np.abs(log_z) >= 39.0):
                    return float("-inf")
                lp = (
                    normal_lpdf(alpha, 1.0, 0.5)
                    + normal_lpdf(gamma, 1.0, 0.5)
                    + normal_lpdf(beta, 0.05, 0.05)
                    + normal_lpdf(delta, 0.05, 0.05)
                    + np.sum(lognormal_lpdf(sigma, -1.0, 1.0))
                    + np.sum(lognormal_lpdf(z_init, log_10, 1.0))
                    + np.sum(lognormal_lpdf(y_init, log_z0, sigma))
                    + np.sum(lognormal_lpdf(y_obs, log_z, sigma[None, :]))
                    + np.sum(u)
                )
                return float(lp)

            return lv_np

        import jax as _jax

        sub_dts = jnp.asarray(sub_dts_np, dtype=jnp.float64)
        sample_idx = jnp.asarray(sample_idx_np, dtype=jnp.int32)

        def lotka_volterra(u: Any) -> Any:
            theta = jnp.exp(u[:4])
            log_z0 = u[4:6]
            z_init = jnp.exp(log_z0)
            sigma = jnp.exp(u[6:8])
            alpha, beta, gamma, delta = theta[0], theta[1], theta[2], theta[3]

            def rhs(ls: Any) -> Any:
                # Log-state Lotka-Volterra: mathematically identical to du/dt=(a-b*v)*u, dv/dt=(-g+d*u)*v
                # while keeping states strictly positive and vectorizable under fixed-step RK4.
                ls_c = jnp.clip(ls, -35.0, 35.0)
                return jnp.stack([alpha - beta * jnp.exp(ls_c[1]), -gamma + delta * jnp.exp(ls_c[0])])

            def step(ls: Any, h: Any) -> tuple[Any, Any]:
                k1 = rhs(ls)
                k2 = rhs(ls + 0.5 * h * k1)
                k3 = rhs(ls + 0.5 * h * k2)
                k4 = rhs(ls + h * k3)
                nxt = jnp.clip(ls + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -40.0, 40.0)
                return nxt, nxt

            _, traj = _jax.lax.scan(step, log_z0, sub_dts)
            log_z = traj[sample_idx]
            lp = (
                normal_lpdf(alpha, 1.0, 0.5)
                + normal_lpdf(gamma, 1.0, 0.5)
                + normal_lpdf(beta, 0.05, 0.05)
                + normal_lpdf(delta, 0.05, 0.05)
                + jnp.sum(lognormal_lpdf(sigma, -1.0, 1.0))
                + jnp.sum(lognormal_lpdf(z_init, log_10, 1.0))
                + jnp.sum(lognormal_lpdf(y_init, log_z0, sigma))
                + jnp.sum(lognormal_lpdf(y_obs, log_z, sigma[None, :]))
                + jnp.sum(u)
            )
            bad = jnp.any(~jnp.isfinite(log_z)) | jnp.any(jnp.abs(log_z) >= 39.0)
            return jnp.where(bad, -jnp.inf, lp)

        return lotka_volterra

    if case_id == "pdb_diamonds":
        n_obs = int(data["N"])
        k_all = int(data["K"])
        kc = k_all - 1
        prior_only = bool(int(data.get("prior_only", 0)))
        X_np = np.asarray(data["X"], dtype=np.float64)
        Xc_np = X_np[:, 1:] - X_np[:, 1:].mean(axis=0, keepdims=True)
        Xc = jnp.asarray(Xc_np, dtype=np.float64)
        Y = arr("Y")
        t3_const = float(gammaln(2.0) - gammaln(1.5)) - 0.5 * math.log(3.0 * math.pi) - math.log(10.0)
        log_2 = math.log(2.0)

        def student_t3_lpdf(x: Any, mu: float) -> Any:
            return t3_const - 2.0 * jnp.log1p(((x - mu) / 10.0) ** 2 / 3.0)

        def diamonds(u: Any) -> Any:
            b = u[:kc]
            intercept = u[kc]
            log_sigma = u[kc + 1]
            sigma = jnp.exp(log_sigma)
            lp = (
                jnp.sum(normal_lpdf(b, 0.0, 1.0))
                + student_t3_lpdf(intercept, 8.0)
                + student_t3_lpdf(sigma, 0.0)
                + log_2
                + log_sigma
            )
            if not prior_only:
                resid = Y - (intercept + Xc @ b)
                lp = lp - 0.5 * jnp.sum(resid * resid) * jnp.exp(-2.0 * log_sigma) - n_obs * (log_sigma + half_log_2pi)
            return lp

        return diamonds

    if case_id == "pdb_radon_variable_intercept_slope_noncentered":
        j_dim = int(data["J"])
        county_idx = np.asarray(data["county_idx"], dtype=np.int64) - 1
        floor_measure = arr("floor_measure")
        log_radon = arr("log_radon")

        def radon_nc(u: Any) -> Any:
            log_sy, log_sa, log_sb = u[0], u[1], u[2]
            sy, sa, sb = jnp.exp(log_sy), jnp.exp(log_sa), jnp.exp(log_sb)
            alpha_raw = u[3 : 3 + j_dim]
            beta_raw = u[3 + j_dim : 3 + 2 * j_dim]
            mu_alpha = u[3 + 2 * j_dim]
            mu_beta = u[4 + 2 * j_dim]
            alpha = mu_alpha + sa * alpha_raw
            beta = mu_beta + sb * beta_raw
            mu = alpha[county_idx] + floor_measure * beta[county_idx]
            return (
                normal_lpdf(sy, 0.0, 1.0)
                + normal_lpdf(sa, 0.0, 1.0)
                + normal_lpdf(sb, 0.0, 1.0)
                + normal_lpdf(mu_alpha, 0.0, 10.0)
                + normal_lpdf(mu_beta, 0.0, 10.0)
                + jnp.sum(normal_lpdf(alpha_raw, 0.0, 1.0))
                + jnp.sum(normal_lpdf(beta_raw, 0.0, 1.0))
                + jnp.sum(normal_lpdf(log_radon, mu, sy))
                + log_sy
                + log_sa
                + log_sb
            )

        return radon_nc

    if case_id == "pdb_bym2_offset_only":
        n_obs = int(data["N"])
        node1 = np.asarray(data["node1"], dtype=np.int64) - 1
        node2 = np.asarray(data["node2"], dtype=np.int64) - 1
        y_np = np.asarray(data["y"], dtype=np.float64)
        y = jnp.asarray(y_np, dtype=np.float64)
        log_fact_sum = float(np.sum(gammaln(y_np + 1.0)))
        log_E = jnp.asarray(np.log(np.asarray(data["E"], dtype=np.float64)), dtype=np.float64)
        scaling_factor = float(data["scaling_factor"])
        beta_half_const = float(gammaln(1.0) - 2.0 * gammaln(0.5))
        soft_sum_sd = 0.001 * float(n_obs)

        def bym2(u: Any) -> Any:
            beta0 = u[0]
            log_sigma = u[1]
            logit_rho = u[2]
            theta = u[3 : 3 + n_obs]
            phi = u[3 + n_obs : 3 + 2 * n_obs]
            sigma = jnp.exp(log_sigma)
            log_rho = -sp(-logit_rho)
            log_1m_rho = -sp(logit_rho)
            rho = jnp.exp(log_rho)
            one_m_rho = jnp.exp(log_1m_rho)
            convolved_re = jnp.sqrt(one_m_rho) * theta + jnp.sqrt(rho / scaling_factor) * phi
            eta = log_E + beta0 + convolved_re * sigma
            diff_phi = phi[node1] - phi[node2]
            lp_pois = jnp.sum(y * eta - jnp.exp(eta)) - log_fact_sum
            lp_icar = -0.5 * jnp.sum(diff_phi * diff_phi)
            lp_priors = (
                normal_lpdf(beta0, 0.0, 1.0)
                + jnp.sum(normal_lpdf(theta, 0.0, 1.0))
                + normal_lpdf(sigma, 0.0, 1.0)
                + beta_half_const
                - 0.5 * log_rho
                - 0.5 * log_1m_rho
                + normal_lpdf(jnp.sum(phi), 0.0, soft_sum_sd)
            )
            jac = log_sigma + log_rho + log_1m_rho
            return lp_pois + lp_icar + lp_priors + jac

        return bym2

    raise ValueError(f"unknown PosteriorDB case {case_id!r}")


def _split_lp_u(case_id: str, data: dict[str, Any], jnp: Any, lse: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """`log p_u(u)` of the val / holdout targets, built only from ops NumPy shares with `jax.numpy`.

    Constants are read from `data` (the target's `export_data()`), never recomputed by another route.
    """
    d = int(data["D"])
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)

    def arr(key: str) -> Any:
        return jnp.asarray(np.asarray(data[key], dtype=np.float64))

    def sp(t: Any) -> Any:  # stable softplus == Stan log1p_exp (exact derivative 0.5 at t=0)
        return jnp.logaddexp(0.0, t)

    if case_id == "holdout_skew_anisotropic_64d":
        if str(getattr(jnp, "__name__", "")).startswith("jax"):
            from jax.scipy.special import ndtr
        else:
            from scipy.special import ndtr
        linv, alpha = arr("Linv"), arr("alpha")
        c = math.log(2.0) - d * half_log_2pi - float(data["logdet_L"])
        switch = -30.0  # == frontier_stan.LOG_PHI_SWITCH == the Stan `log_Phi_exact` branch point

        def log_phi(x: Any) -> Any:
            # Stan twin `log_Phi_exact`; double `where` keeps the unused branch's gradient finite.
            big = x > switch
            xb = jnp.where(big, x, 0.0)
            xs = jnp.where(big, switch - 1.0, x)
            x2 = xs * xs
            tail = -0.5 * x2 - jnp.log(-xs) - half_log_2pi + jnp.log1p(-1 / x2 + 3 / x2**2 - 15 / x2**3 + 105 / x2**4)
            return jnp.where(big, jnp.log(ndtr(xb)), tail)

        def skew(u: Any) -> Any:
            y = linv @ u
            return c - 0.5 * jnp.sum(y * y) + log_phi(jnp.sum(alpha * y))

        return skew

    q = arr("Qval")
    if case_id == "val_rotated_multidriver_funnel_16d":
        st = float(data["sigma_t"])
        c = 2.0 * (-math.log(st) - half_log_2pi) - 14.0 * half_log_2pi

        def multidriver(u: Any) -> Any:
            w = q.T @ u
            t1, t2 = w[0], w[1]
            return (
                c - 0.5 * (t1 * t1 + t2 * t2) / (st * st) - 3.5 * (t1 + t2)
                - 0.5 * jnp.exp(-t1) * jnp.sum(w[2:9] ** 2) - 0.5 * jnp.exp(-t2) * jnp.sum(w[9:16] ** 2)
            )

        return multidriver
    if case_id == "val_twisted_banana_12d":
        s1, s2, bb = float(data["s1"]), float(data["s2"]), float(data["banana_b"])
        sr = arr("s_rest")
        c = -math.log(s1) - math.log(s2) - float(np.sum(np.log(np.asarray(data["s_rest"], dtype=np.float64)))) - d * half_log_2pi

        def banana(u: Any) -> Any:
            w = q.T @ u
            r = w[1] - bb * (w[0] ** 2 - s1 * s1)
            return c - 0.5 * (w[0] / s1) ** 2 - 0.5 * (r / s2) ** 2 - 0.5 * jnp.sum((w[2:] / sr) ** 2)

        return banana
    if case_id == "val_logistic_tail_bimodal_8d":
        mu, lw, s = arr("mu"), arr("log_w"), arr("s")
        c = -float(np.sum(np.asarray(data["log_s"], dtype=np.float64)))

        def logistic(u: Any) -> Any:
            t = ((q.T @ u)[None, :] - mu) / s[None, :]
            return lse(lw + c + jnp.sum(-t - 2.0 * sp(-t), axis=1))

        return logistic
    if case_id == "holdout_crossed_hierarchy_20d":
        nv = int(data["NV"])
        lam, sv = arr("Lambda"), arr("sigma_v")
        c = -float(np.sum(np.log(np.asarray(data["sigma_v"], dtype=np.float64)))) - d * half_log_2pi

        def crossed(u: Any) -> Any:
            w = q.T @ u
            v, eff = w[:nv], w[nv:]
            eta = lam @ v
            return c - 0.5 * jnp.sum((v / sv) ** 2) - 0.5 * jnp.sum(eta) - 0.5 * jnp.sum(jnp.exp(-eta) * eff**2)

        return crossed
    if case_id == "holdout_laplace_multimodal_10d":
        mu, lw, s, cj, p, qs = arr("mu"), arr("log_w"), arr("s"), arr("const_j"), arr("p_shape"), arr("q_shape")

        def beta_logit(u: Any) -> Any:
            t = ((q.T @ u)[None, :] - mu) / s[None, :]
            return lse(lw + jnp.sum(cj[None, :] - p[None, :] * sp(-t) - qs[None, :] * sp(t), axis=1))

        return beta_logit
    raise ValueError(f"unknown Frontier case {case_id!r}")


def _friends_lp_u(case_id: str, data: dict[str, Any], jnp: Any, lse: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """`log p_u(u)` of the 7 Friends Benchmark targets, built from ops shared by NumPy and `jax.numpy`."""
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    log_2 = math.log(2.0)
    neg_log_2 = -log_2

    def arr(key: str, dtype: Any = np.float64) -> Any:
        return jnp.asarray(np.asarray(data[key], dtype=dtype))

    def sp(t: Any) -> Any:
        return jnp.logaddexp(0.0, t)

    def log1m_exp(x: Any) -> Any:
        near = x > neg_log_2
        x_near = jnp.where(near, x, neg_log_2)
        x_far = jnp.where(near, neg_log_2, x)
        return jnp.where(near, jnp.log(-jnp.expm1(x_near)), jnp.log1p(-jnp.exp(x_far)))

    def log_normal(x: Any, mu: float, sigma: float) -> Any:
        return -0.5 * ((x - mu) / sigma) ** 2 - math.log(sigma) - half_log_2pi

    def log_half_normal_logscale(log_s: Any, sigma: float) -> Any:
        s = jnp.exp(log_s)
        return -0.5 * (s / sigma) ** 2 - math.log(sigma) - half_log_2pi + log_2 + log_s

    if case_id == "friends_few_group_j4":
        j_dim = int(data["J"])
        n_j = arr("n_j")
        y_bar = arr("y_bar")
        sy = float(data["sigma_y"])
        smu = float(data["sigma_mu"])
        stau = float(data["sigma_tau"])
        inv_sy2 = 1.0 / (sy * sy)

        def few_group(u: Any) -> Any:
            mu = u[0]
            log_tau = u[1]
            theta = u[2 : 2 + j_dim]
            inv_tau2 = jnp.exp(-2.0 * log_tau)
            diff = theta - mu
            return (
                log_normal(mu, 0.0, smu)
                + log_half_normal_logscale(log_tau, stau)
                - 0.5 * jnp.sum(diff * diff) * inv_tau2
                - j_dim * (log_tau + half_log_2pi)
                - 0.5 * jnp.sum(n_j * (theta - y_bar) ** 2) * inv_sy2
            )

        return few_group

    if case_id == "friends_ordinal_j5_k4":
        n_subj = int(data["n_subj"])
        n_item = int(data["n_item"])
        subj_idx = np.asarray(data["subj_idx"], dtype=np.int64) - 1
        item_idx = np.asarray(data["item_idx"], dtype=np.int64) - 1
        x_cov = arr("x_cov")
        y = np.asarray(data["y"], dtype=np.int64)
        m0 = jnp.asarray((y == 0).astype(np.float64))
        m1 = jnp.asarray((y == 1).astype(np.float64))
        m2 = jnp.asarray((y == 2).astype(np.float64))
        m3 = jnp.asarray((y == 3).astype(np.float64))
        tv_idx = 5 + n_subj

        def ordinal(u: Any) -> Any:
            k1 = u[0]
            d2 = u[1]
            d3 = u[2]
            e2 = jnp.exp(d2)
            e3 = jnp.exp(d3)
            k2 = k1 + e2
            k3 = k2 + e3
            beta = u[3]
            log_tu = u[4]
            u_eff = u[5:tv_idx]
            log_tv = u[tv_idx]
            v_eff = u[tv_idx + 1 : tv_idx + 1 + n_item]

            lp = (
                d2
                + d3
                + log_normal(k1, 0.0, 2.5)
                + log_normal(k2, 0.0, 2.5)
                + log_normal(k3, 0.0, 2.5)
                + log_normal(beta, 0.0, 2.0)
                + log_half_normal_logscale(log_tu, 1.0)
                - 0.5 * jnp.sum(u_eff * u_eff) * jnp.exp(-2.0 * log_tu)
                - n_subj * (log_tu + half_log_2pi)
                + log_half_normal_logscale(log_tv, 1.0)
                - 0.5 * jnp.sum(v_eff * v_eff) * jnp.exp(-2.0 * log_tv)
                - n_item * (log_tv + half_log_2pi)
            )
            eta = u_eff[subj_idx] + v_eff[item_idx] + beta * x_cov
            c0 = -sp(-(k1 - eta))
            c1 = -sp(-(k2 - eta)) - sp(k1 - eta) + log1m_exp(-e2)
            c2 = -sp(-(k3 - eta)) - sp(k2 - eta) + log1m_exp(-e3)
            c3 = -sp(k3 - eta)
            return lp + jnp.sum(m0 * c0 + m1 * c1 + m2 * c2 + m3 * c3)

        return ordinal

    if case_id == "friends_hmetad_sdt":
        if str(getattr(jnp, "__name__", "")).startswith("jax"):
            from jax.scipy.special import ndtr
        else:
            from scipy.special import ndtr

        n_subj = int(data["n_subj"])
        counts = arr("counts")  # (4, 2, 2, 3)
        n_r0 = jnp.sum(counts[:, :, 0, :], axis=-1)
        n_r1 = jnp.sum(counts[:, :, 1, :], axis=-1)
        sgn = jnp.asarray(np.array([-0.5, 0.5], dtype=np.float64))
        switch = -30.0

        def log_phi(x: Any) -> Any:
            big = x > switch
            xb = jnp.where(big, x, 0.0)
            xs = jnp.where(big, switch - 1.0, x)
            x2 = xs * xs
            tail = -0.5 * x2 - jnp.log(-xs) - half_log_2pi + jnp.log1p(-1.0 / x2 + 3.0 / x2**2 - 15.0 / x2**3 + 105.0 / x2**4)
            return jnp.where(big, jnp.log(ndtr(xb)), tail)

        def log_phi_diff(a: Any, b: Any) -> Any:
            neg = (a + b) <= 0.0
            lo = jnp.where(neg, a, -b)
            hi = jnp.where(neg, b, -a)
            l_lo = log_phi(lo)
            l_hi = log_phi(hi)
            return l_hi + log1m_exp(l_lo - l_hi)

        def hmetad(u: Any) -> Any:
            mu_d, log_td = u[0], u[1]
            mu_c, log_tc = u[2], u[3]
            mu_lm, log_tm = u[4], u[5]
            dp = u[6 : 6 + n_subj]
            c = u[10 : 10 + n_subj]
            lm = u[14 : 14 + n_subj]
            inc = u[18:22]
            e01, e00, e10, e11 = jnp.exp(inc[0]), jnp.exp(inc[1]), jnp.exp(inc[2]), jnp.exp(inc[3])

            lp = (
                log_normal(mu_d, 1.0, 2.0)
                + log_normal(mu_c, 0.0, 1.5)
                + log_normal(mu_lm, 0.0, 1.0)
                + log_half_normal_logscale(log_td, 1.0)
                + log_half_normal_logscale(log_tc, 1.0)
                + log_half_normal_logscale(log_tm, 1.0)
                + jnp.sum(log_normal(inc, -0.5, 1.0))
                - 0.5 * jnp.sum((dp - mu_d) ** 2) * jnp.exp(-2.0 * log_td)
                - n_subj * (log_td + half_log_2pi)
                - 0.5 * jnp.sum((c - mu_c) ** 2) * jnp.exp(-2.0 * log_tc)
                - n_subj * (log_tc + half_log_2pi)
                - 0.5 * jnp.sum((lm - mu_lm) ** 2) * jnp.exp(-2.0 * log_tm)
                - n_subj * (log_tm + half_log_2pi)
            )

            md = dp * jnp.exp(lm)
            c20_1 = c - e01
            c20_0 = c20_1 - e00
            c21_0 = c + e10
            c21_1 = c21_0 + e11

            z1 = c[:, None] - sgn[None, :] * dp[:, None]
            lp = lp + jnp.sum(n_r0 * log_phi(z1) + n_r1 * log_phi(-z1))

            mu2 = sgn[None, :] * md[:, None]
            zc = c[:, None] - mu2
            z00 = c20_0[:, None] - mu2
            z01 = c20_1[:, None] - mu2
            z10 = c21_0[:, None] - mu2
            z11 = c21_1[:, None] - mu2

            lp = lp + jnp.sum(
                -n_r0 * log_phi(zc)
                + counts[:, :, 0, 0] * log_phi(z00)
                + counts[:, :, 0, 1] * log_phi_diff(z00, z01)
                + counts[:, :, 0, 2] * log_phi_diff(z01, zc)
                - n_r1 * log_phi(-zc)
                + counts[:, :, 1, 0] * log_phi_diff(zc, z10)
                + counts[:, :, 1, 1] * log_phi_diff(z10, z11)
                + counts[:, :, 1, 2] * log_phi(-z11)
            )
            return lp

        return hmetad

    if case_id == "friends_gp_lengthscale_funnel":
        n = int(data["N"])
        y_obs = arr("y_obs")
        sq_dist = arr("sq_dist")
        eye_jitter = jnp.asarray(1e-6 * np.eye(n, dtype=np.float64))

        def gp_funnel(u: Any) -> Any:
            log_alpha = u[0]
            log_ell = u[1]
            log_sigma = u[2]
            z_gp = u[3 : 3 + n]

            alpha = jnp.exp(log_alpha)
            inv_ell2 = jnp.exp(-2.0 * log_ell)
            inv_s2 = jnp.exp(-2.0 * log_sigma)

            R = jnp.exp(-0.5 * sq_dist * inv_ell2) + eye_jitter
            L_R = jnp.linalg.cholesky(R)
            f = alpha * (L_R @ z_gp)
            r = y_obs - f
            return (
                log_half_normal_logscale(log_alpha, 2.0)
                + log_normal(log_ell, 0.0, 0.7)
                + log_half_normal_logscale(log_sigma, 1.0)
                - 0.5 * jnp.sum(z_gp * z_gp)
                - n * half_log_2pi
                - 0.5 * jnp.sum(r * r) * inv_s2
                - n * (log_sigma + half_log_2pi)
            )

        return gp_funnel

    if case_id == "friends_bnn_xor_moons":
        d_in = int(data["D_in"])
        h = int(data["H"])
        n_w1 = h * d_in
        X_train = arr("X_train")
        y_train = arr("y_train")
        y_sign = 1.0 - 2.0 * y_train

        def moons_bnn(u: Any) -> Any:
            w1_vec = u[:n_w1]
            W1 = w1_vec.reshape((h, d_in))
            b1 = u[n_w1 : n_w1 + h]
            w2 = u[n_w1 + h : n_w1 + 2 * h]
            b2 = u[n_w1 + 2 * h]
            ls_w1 = u[n_w1 + 2 * h + 1]
            ls_b1 = u[n_w1 + 2 * h + 2]
            ls_w2 = u[n_w1 + 2 * h + 3]

            act = jnp.tanh(X_train @ W1.T + b1[None, :])
            logits = act @ w2 + b2
            return (
                log_half_normal_logscale(ls_w1, 1.5)
                + log_half_normal_logscale(ls_b1, 1.5)
                + log_half_normal_logscale(ls_w2, 1.5)
                - 0.5 * jnp.sum(w1_vec * w1_vec) * jnp.exp(-2.0 * ls_w1)
                - n_w1 * (ls_w1 + half_log_2pi)
                - 0.5 * jnp.sum(b1 * b1) * jnp.exp(-2.0 * ls_b1)
                - h * (ls_b1 + half_log_2pi)
                - 0.5 * jnp.sum(w2 * w2) * jnp.exp(-2.0 * ls_w2)
                - h * (ls_w2 + half_log_2pi)
                + log_normal(b2, 0.0, 2.0)
                - jnp.sum(sp(y_sign * logits))
            )

        return moons_bnn

    if case_id == "friends_breast_cancer_bnn":
        d_in = int(data["D_in"])
        h = int(data["H"])
        n_w1 = h * d_in
        X_train = arr("X_train")
        y_train = arr("y_train")
        y_sign = 1.0 - 2.0 * y_train

        def bc_bnn(u: Any) -> Any:
            w1_vec = u[:n_w1]
            W1 = w1_vec.reshape((h, d_in))
            b1 = u[n_w1 : n_w1 + h]
            w2 = u[n_w1 + h : n_w1 + 2 * h]
            b2 = u[n_w1 + 2 * h]
            lt1 = u[n_w1 + 2 * h + 1]
            lt2 = u[n_w1 + 2 * h + 2]

            act = jnp.tanh(X_train @ W1.T + b1[None, :])
            logits = act @ w2 + b2
            return (
                log_normal(lt1, 0.0, 1.0)
                + log_normal(lt2, 0.0, 1.0)
                - 0.5 * jnp.sum(w1_vec * w1_vec) * jnp.exp(-2.0 * lt1)
                - n_w1 * (lt1 + half_log_2pi)
                + jnp.sum(log_normal(b1, 0.0, 2.0))
                - 0.5 * jnp.sum(w2 * w2) * jnp.exp(-2.0 * lt2)
                - h * (lt2 + half_log_2pi)
                + log_normal(b2, 0.0, 2.0)
                - jnp.sum(sp(y_sign * logits))
            )

        return bc_bnn

    if case_id == "friends_digits_bnn":
        d_in = int(data["D_in"])
        h = int(data["H"])
        c_cls = int(data["C"])
        n_w1 = h * d_in
        n_w2 = c_cls * h
        X_train = arr("X_train")
        y_idx = np.asarray(data["y_train"], dtype=np.int64) - 1
        row_idx = np.arange(len(y_idx), dtype=np.int64)

        def digits_bnn(u: Any) -> Any:
            w1_vec = u[:n_w1]
            W1 = w1_vec.reshape((h, d_in))
            b1 = u[n_w1 : n_w1 + h]
            w2_vec = u[n_w1 + h : n_w1 + h + n_w2]
            W2 = w2_vec.reshape((c_cls, h))
            b2 = u[n_w1 + h + n_w2 : n_w1 + h + n_w2 + c_cls]
            lt1 = u[n_w1 + h + n_w2 + c_cls]
            lt2 = u[n_w1 + h + n_w2 + c_cls + 1]

            act = jnp.tanh(X_train @ W1.T + b1[None, :])
            logits = act @ W2.T + b2[None, :]
            m = jnp.max(logits, axis=1, keepdims=True)
            lse_row = m[:, 0] + jnp.log(jnp.sum(jnp.exp(logits - m), axis=1))
            return (
                log_normal(lt1, 0.0, 1.0)
                + log_normal(lt2, 0.0, 1.0)
                - 0.5 * jnp.sum(w1_vec * w1_vec) * jnp.exp(-2.0 * lt1)
                - n_w1 * (lt1 + half_log_2pi)
                + jnp.sum(log_normal(b1, 0.0, 2.0))
                - 0.5 * jnp.sum(w2_vec * w2_vec) * jnp.exp(-2.0 * lt2)
                - n_w2 * (lt2 + half_log_2pi)
                + jnp.sum(log_normal(b2, 0.0, 2.0))
                + jnp.sum(logits[row_idx, y_idx] - lse_row)
            )

        return digits_bnn

    raise ValueError(f"unknown Friends case {case_id!r}")


__all__ = [
    "GRAD_TOL",
    "LP_TOL",
    "PARITY_POINTS",
    "JaxUnavailableError",
    "LaneTiming",
    "ParityGateError",
    "ParityReport",
    "bridgestan_lp_grad",
    "case_parity_spec",
    "check_parity",
    "compile_seconds",
    "import_optional",
    "is_available",
    "jax_bundle_logp",
    "jax_lp_grad",
    "parity_points",
    "require_parity",
]
