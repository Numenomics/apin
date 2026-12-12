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
from ._jax_lane import LaneTiming, LpGrad, compile_seconds, import_optional, is_available, jax_lp_grad, parity_points, require_parity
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
    step_size: float = 0.1,
    num_integration_steps: int = 8,
    prior_scale: float = 5.0,
    target_ess: float = 0.5,
    seed: int = 1,
    max_iterations: int = 500,
) -> JaxPeerRun:
    jax = import_optional("jax")
    jnp = import_optional("jax.numpy")
    blackjax = import_optional("blackjax")
    jax.config.update("jax_enable_x64", True)
    protocol = BaselineProtocolMetadata(
        adapter="blackjax_smc",
        access_contract="whitebox",
        timing_policy="cold",
        package_version=str(getattr(blackjax, "__version__", "unknown")),
        git_sha=None,
        cpu_cores_pinned=1,
        hardware_profile="cpu-1",
        extra=(("jax", str(getattr(jax, "__version__", "unknown"))), ("n_particles", str(int(n_particles)))),
    )
    parity = require_parity(reference_lp_grad, jax_lp_grad(logp, jax), parity_points(dim, seed=seed))
    jit_s = compile_seconds(logp, dim, jax)
    log_norm = -0.5 * dim * math.log(2.0 * math.pi * prior_scale**2)

    def logprior(z: Any) -> Any:
        return log_norm - 0.5 * jnp.sum(z**2) / prior_scale**2

    def loglik(z: Any) -> Any:
        return logp(z) - logprior(z)

    t0 = time.perf_counter()
    try:
        mcmc_parameters = {
            "step_size": float(step_size),
            "inverse_mass_matrix": jnp.ones((dim,), dtype=jnp.float64),
            "num_integration_steps": int(num_integration_steps),
        }
        # BlackJAX 1.7.1 vmaps mcmc_parameters over particles unless marked as shared.
        extend_params = getattr(getattr(blackjax, "smc", None), "extend_params", None)
        if callable(extend_params):
            try:
                mcmc_parameters = extend_params(mcmc_parameters)
            except Exception:
                # Keep unwrapped params; older blackjax versions do not need wrapping.
                pass

        smc = blackjax.adaptive_tempered_smc(
            logprior,
            loglik,
            blackjax.hmc.build_kernel(),
            blackjax.hmc.init,
            mcmc_parameters,
            blackjax.smc.resampling.systematic,
            target_ess,
            num_mcmc_steps=int(num_mcmc_steps),
        )
        key = jax.random.PRNGKey(int(seed))
        key, k0 = jax.random.split(key)
        state = smc.init(prior_scale * jax.random.normal(k0, (int(n_particles), dim), dtype=jnp.float64))
        step = jax.jit(smc.step)
        it = 0
        while _tempering(state) < 1.0 and it < max_iterations:
            key, sk = jax.random.split(key)
            state, _ = step(sk, state)
            it += 1
        if _tempering(state) < 1.0:
            raise RuntimeError(f"tempering did not reach lambda=1 within {max_iterations} steps")
        particles = np.asarray(state.particles, dtype=np.float64)
        x = particles.reshape(1, -1, dim)
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        lw = _smc_weights(state, n_particles=particles.shape[0])
        sub = RunSubmission(case_id, method_id, int(run_id), timing.total_s, "ok", draws=x[0], log_weights=lw, chains=x)
        return JaxPeerRun(sub, x, parity, timing, protocol)
    except Exception as exc:
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        sub = RunSubmission(case_id, method_id, int(run_id), timing.total_s, "crash", error=f"{type(exc).__name__}: {exc}")
        return JaxPeerRun(sub, None, parity, timing, protocol)


__all__ = ["is_blackjax_available", "run_blackjax_smc"]
