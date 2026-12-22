"""BlackJAX adaptive-tempered SMC peer on a Frontier Stan bundle, behind the JAX parity gate.

Tempering runs from a broad Gaussian reference `N(0, prior_scale^2 I)` on the sampled `z`
scale to the bundle density, with an HMC mutation kernel and systematic resampling. The final
particles carry equal weights after the last resample. Timing is split into `jit_s` and
`sampling_s`.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..contracts import RunSubmission
from . import BaselineProtocolMetadata
from ._jax_lane import LaneTiming, LpGrad, case_parity_spec, compile_seconds, import_optional, is_available, jax_lp_grad, require_parity
from .numpyro_adapter import JaxPeerRun


def is_blackjax_available() -> bool:
    return is_available("blackjax") and is_available("jax")


def _tempering(state: Any) -> float:
    """Current tempering exponent (`tempering_param` in blackjax >= 1.2, `lmbda` before)."""
    for name in ("tempering_param", "lmbda"):
        if hasattr(state, name):
            return float(getattr(state, name))
    raise AttributeError(f"{type(state).__name__} has neither tempering_param nor lmbda")


def _smc_weights(state: Any, n_particles: int) -> np.ndarray:
    """Normalized particle weights as log-weights; uniform when state carries no weights."""
    for name in ("weights", "log_weights"):
        if hasattr(state, name):
            w = np.asarray(getattr(state, name), dtype=np.float64).reshape(-1)
            if w.shape[0] != n_particles:
                break
            if name == "log_weights":
                w = w - np.max(w)
                return w - np.log(np.sum(np.exp(w)))
            s = float(np.sum(w))
            if not np.isfinite(s) or s <= 0.0:
                break
            w = w / s
            return np.log(np.clip(w, 1e-300, None))
    # Uniform (e.g. systematic resampling leaves equal weights).
    return np.full(int(n_particles), -math.log(max(1, int(n_particles))), dtype=np.float64)


def run_blackjax_smc(
    *,
    case_id: str,
    logp: Any,
    dim: int,
    reference_lp_grad: LpGrad,
    run_id: int = 0,
    method_id: str = "blackjax_adaptive_smc",
    n_particles: int = 2000,
    num_mcmc_steps: int = 10,
    step_size: float | None = None,
    num_integration_steps: int = 8,
    prior_scale: float = 5.0,
    target_ess: float = 0.5,
    seed: int = 1,
    max_iterations: int = 500,
    cpu_cores_pinned: int = 1,
) -> JaxPeerRun:
    jax = import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = import_optional("jax.numpy")
    blackjax = import_optional("blackjax")
    hw_profile = "cpu-1" if int(cpu_cores_pinned) <= 1 else "cpu-N"
    protocol = BaselineProtocolMetadata(
        adapter="blackjax_smc",
        access_contract="whitebox",
        timing_policy="cold",
        package_version=str(getattr(blackjax, "__version__", "unknown")),
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        extra=(("jax", str(getattr(jax, "__version__", "unknown"))), ("n_particles", str(int(n_particles)))),
    )
    pts, lp_tol, grad_tol = case_parity_spec(case_id, dim, seed)
    parity = require_parity(reference_lp_grad, jax_lp_grad(logp, jax), pts, lp_tol=lp_tol, grad_tol=grad_tol)
    jit_s = compile_seconds(logp, dim, jax)
    log_norm = -0.5 * dim * math.log(2.0 * math.pi * prior_scale**2)

    def logprior(z: Any) -> Any:
        return log_norm - 0.5 * jnp.sum(z**2) / prior_scale**2

    def loglik(z: Any) -> Any:
        return logp(z) - logprior(z)

    t0 = time.perf_counter()
    it = 0
    try:
        # BlackJAX 1.7.1 vmaps mcmc_parameters over particles unless marked as shared.
        extend_params = getattr(getattr(blackjax, "smc", None), "extend_params", None)
        n_mcmc = int(num_mcmc_steps)
        n_int = int(num_integration_steps)

        def _make_smc(inv_mass_vec: Any, eps_scalar: Any) -> Any:
            mcmc_parameters: dict[str, Any] = {
                "step_size": eps_scalar,
                "inverse_mass_matrix": inv_mass_vec,
                "num_integration_steps": n_int,
            }
            if callable(extend_params):
                try:
                    mcmc_parameters = extend_params(mcmc_parameters)
                except Exception:
                    # Keep unwrapped params; older blackjax versions do not need wrapping.
                    pass
            return blackjax.adaptive_tempered_smc(
                logprior,
                loglik,
                blackjax.hmc.build_kernel(),
                blackjax.hmc.init,
                mcmc_parameters,
                blackjax.smc.resampling.systematic,
                target_ess,
                num_mcmc_steps=n_mcmc,
            )

        inv_mass = jnp.full((dim,), float(prior_scale) ** 2, dtype=jnp.float64)
        init_eps = float(step_size) if step_size is not None else min(0.5, 0.75 / (max(1.0, float(dim)) ** 0.25))
        cur_step_size = jnp.asarray(init_eps, dtype=jnp.float64)

        init_smc = _make_smc(inv_mass, cur_step_size)
        key = jax.random.PRNGKey(int(seed))
        key, k0 = jax.random.split(key)
        state = init_smc.init(prior_scale * jax.random.normal(k0, (int(n_particles), dim), dtype=jnp.float64))

        @jax.jit
        def smc_one_step(sk: Any, st: Any, inv_mass_vec: Any, eps_scalar: Any) -> tuple[Any, Any, Any]:
            next_state, info = _make_smc(inv_mass_vec, eps_scalar).step(sk, st)
            pts = next_state.particles
            raw_w = getattr(next_state, "weights", None)
            if raw_w is not None:
                w = jnp.asarray(raw_w, dtype=jnp.float64).reshape(-1)
                w_sum = jnp.sum(w)
                w = jnp.where(jnp.isfinite(w_sum) & (w_sum > 0.0), w / w_sum, jnp.full_like(w, 1.0 / pts.shape[0]))
                mu_p = jnp.sum(w[:, None] * pts, axis=0)
                var_p = jnp.sum(w[:, None] * (pts - mu_p) ** 2, axis=0)
            else:
                var_p = jnp.var(pts, axis=0)
            var_p = jnp.where(jnp.isfinite(var_p), var_p, inv_mass_vec)
            next_inv_mass = jnp.clip(var_p + 1e-6, 1e-8, 1e6)
            update_info = getattr(info, "update_info", None)
            acc_rate = None
            if update_info is not None:
                acc_rate = getattr(update_info, "acceptance_rate", None)
                if acc_rate is None:
                    acc_rate = getattr(update_info, "is_accepted", None)
            if acc_rate is not None:
                mean_acc = jnp.mean(jnp.asarray(acc_rate, dtype=jnp.float64))
                mean_acc = jnp.where(jnp.isfinite(mean_acc), mean_acc, 0.65)
                next_eps = jnp.clip(eps_scalar * jnp.exp(0.5 * (mean_acc - 0.65)), 1e-4, 2.0)
            else:
                next_eps = eps_scalar
            return next_state, next_inv_mass, next_eps

        while _tempering(state) < 1.0 and it < max_iterations:
            key, sk = jax.random.split(key)
            state, inv_mass, cur_step_size = smc_one_step(sk, state, inv_mass, cur_step_size)
            it += 1
        if _tempering(state) < 1.0:
            raise RuntimeError(f"tempering did not reach lambda=1 within {max_iterations} steps")
        particles = np.asarray(state.particles, dtype=np.float64)
        x = particles.reshape(1, -1, dim)
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        lw = _smc_weights(state, n_particles=particles.shape[0])
        grad_evals = it * int(n_particles) * (1 + n_mcmc * n_int)
        lp_evals = 2 * it * int(n_particles)
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            timing.total_s,
            "ok",
            draws=x[0],
            log_weights=lw,
            oracle_counts={"log_density_gradient": grad_evals, "log_density": lp_evals},
            chains=x,
        )
        return JaxPeerRun(sub, x, parity, timing, protocol)
    except Exception as exc:
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        status = "timeout" if isinstance(exc, TimeoutError) else "crash"
        grad_evals = it * int(n_particles) * (1 + int(num_mcmc_steps) * int(num_integration_steps))
        lp_evals = 2 * it * int(n_particles)
        counts = {"log_density_gradient": grad_evals, "log_density": lp_evals} if it > 0 else {}
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            timing.total_s,
            status,
            oracle_counts=counts,
            error=f"{type(exc).__name__}: {exc}",
        )
        return JaxPeerRun(sub, None, parity, timing, protocol)


__all__ = ["is_blackjax_available", "run_blackjax_smc"]
