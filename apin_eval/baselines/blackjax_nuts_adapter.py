"""BlackJAX NUTS (window adaptation) peer on a Frontier Stan bundle, behind the JAX parity gate.

Uses `blackjax.window_adaptation(blackjax.nuts, logp)` for warmup/adaptation and
`jax.lax.scan` for sampling. Multi-chain draws are returned as `(chains, samples, dim)`.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..contracts import RunSubmission
from . import BaselineProtocolMetadata
from ._jax_lane import (
    LaneTiming,
    LpGrad,
    compile_seconds,
    import_optional,
    is_available,
    jax_lp_grad,
    parity_points,
    require_parity,
)
from .numpyro_adapter import JaxPeerRun


def is_blackjax_nuts_available() -> bool:
    return is_available("blackjax") and is_available("jax")


def _sum_integration_steps(obj: Any, jnp: Any) -> Any:
    """Safely sum `num_integration_steps` from a BlackJAX warmup or step info object."""
    inner = getattr(obj, "info", obj)
    steps = getattr(inner, "num_integration_steps", None)
    if steps is None:
        steps = getattr(obj, "num_integration_steps", None)
    if steps is None:
        return jnp.asarray(0, dtype=jnp.int64)
    return jnp.sum(jnp.asarray(steps, dtype=jnp.int64))


def run_blackjax_nuts(
    *,
    case_id: str,
    logp: Any,
    dim: int,
    reference_lp_grad: LpGrad,
    run_id: int = 0,
    method_id: str = "blackjax_nuts",
    num_warmup: int = 500,
    num_samples: int = 500,
    num_chains: int = 1,
    seed: int = 1,
    cpu_cores_pinned: int = 1,
) -> JaxPeerRun:
    """Gate `logp` against `reference_lp_grad`, then run BlackJAX window-adapted NUTS."""
    jax = import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = import_optional("jax.numpy")
    blackjax = import_optional("blackjax")
    hw_profile = "cpu-1" if int(cpu_cores_pinned) <= 1 else "cpu-N"
    protocol = BaselineProtocolMetadata(
        adapter="blackjax_nuts",
        access_contract="whitebox",
        timing_policy="cold",
        package_version=str(getattr(blackjax, "__version__", "unknown")),
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        extra=(("jax", str(getattr(jax, "__version__", "unknown"))),),
    )
    parity = require_parity(reference_lp_grad, jax_lp_grad(logp, jax), parity_points(dim, seed=seed))
    jit_s = compile_seconds(logp, dim, jax)
    t0 = time.perf_counter()
    try:
        def run_one_chain(init_pos: Any, kw: Any, ks: Any) -> tuple[Any, Any, Any]:
            warmup = blackjax.window_adaptation(blackjax.nuts, logp)
            (state, params), warmup_info = warmup.run(kw, init_pos, num_steps=int(num_warmup))
            warm_steps = _sum_integration_steps(warmup_info, jnp)
            kernel = blackjax.nuts(logp, **params).step

            def one_step(st: Any, k: Any) -> tuple[Any, tuple[Any, Any, Any]]:
                st, info = kernel(k, st)
                step_cnt = getattr(info, "num_integration_steps", jnp.asarray(0, dtype=jnp.int64))
                is_div = getattr(info, "is_divergent", jnp.asarray(False))
                return st, (
                    st.position,
                    jnp.asarray(step_cnt, dtype=jnp.int64),
                    jnp.asarray(is_div, dtype=jnp.int64),
                )

            keys = jax.random.split(ks, int(num_samples))
            _, (draws, samp_steps, samp_divs) = jax.lax.scan(one_step, state, keys)
            return draws, warm_steps + jnp.sum(samp_steps), jnp.sum(samp_divs)

        key = jax.random.PRNGKey(int(seed))
        k_init, k_warm, k_samp = jax.random.split(key, 3)
        init_positions = jax.random.uniform(k_init, (int(num_chains), dim), dtype=jnp.float64, minval=-2.0, maxval=2.0)
        if int(num_chains) == 1:
            # Keep single-chain path simple and deterministic.
            draws, steps, divs = run_one_chain(init_positions[0], k_warm, k_samp)
            x = np.asarray(draws, dtype=np.float64).reshape(1, int(num_samples), dim)
        else:
            kw = jax.random.split(k_warm, int(num_chains))
            ks = jax.random.split(k_samp, int(num_chains))
            run_vmap = jax.vmap(run_one_chain)
            draws, steps, divs = run_vmap(init_positions, kw, ks)
            x = np.asarray(draws, dtype=np.float64).reshape(int(num_chains), int(num_samples), dim)

        total_evals = int(np.sum(np.asarray(steps))) + int(num_chains)
        total_divs = int(np.sum(np.asarray(divs)))
        sampling_s = time.perf_counter() - t0
        timing = LaneTiming(jit_s, sampling_s)
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            timing.total_s,
            "ok",
            draws=x.reshape(-1, dim),
            oracle_counts={"log_density_gradient": total_evals},
            chains=x,
        )
        return JaxPeerRun(sub, x, parity, timing, protocol, divergences=total_divs)
    except Exception as exc:
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        status = "timeout" if isinstance(exc, TimeoutError) else "crash"
        sub = RunSubmission(case_id, method_id, int(run_id), timing.total_s, status, error=f"{type(exc).__name__}: {exc}")
        return JaxPeerRun(sub, None, parity, timing, protocol)


__all__ = ["JaxPeerRun", "is_blackjax_nuts_available", "run_blackjax_nuts"]
