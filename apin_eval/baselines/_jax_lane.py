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
    g = rng.standard_normal((PARITY_POINTS, dim)) * scale
    g[PARITY_POINTS // 2 :] *= 2.0 / np.maximum(np.linalg.norm(g[PARITY_POINTS // 2 :], axis=1, keepdims=True) / math.sqrt(dim), 1e-12)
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
        if not (math.isfinite(lp_r) and math.isfinite(lp_c)) or g_r.shape != g_c.shape:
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

    @property
    def total_s(self) -> float:
        return self.jit_s + self.sampling_s

    def to_json(self) -> dict[str, float]:
        return {"jit_s": self.jit_s, "sampling_s": self.sampling_s, "total_s": self.total_s}


def jax_bundle_logp(case_id: str, data: dict[str, Any], jnp: Any | None = None) -> Callable[[Any], Any]:
    """JAX log density `log p_u(A z + b) + log|det A|` of a Frontier Stan bundle (single point)."""
    if jnp is None:
        jnp = import_optional("jax.numpy")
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

    else:
        raise ValueError(f"unknown Frontier case {case_id!r}")

    def logp(z: Any) -> Any:
        return lp_u(A @ z + b) + logdet_a

    return logp


__all__ = [
    "GRAD_TOL",
    "LP_TOL",
    "PARITY_POINTS",
    "JaxUnavailableError",
    "LaneTiming",
    "ParityGateError",
    "ParityReport",
    "bridgestan_lp_grad",
    "check_parity",
    "compile_seconds",
    "import_optional",
    "is_available",
    "jax_bundle_logp",
    "jax_lp_grad",
    "parity_points",
    "require_parity",
]
