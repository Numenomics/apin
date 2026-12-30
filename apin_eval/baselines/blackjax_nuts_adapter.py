"""BlackJAX NUTS (window adaptation) peer on a Frontier Stan bundle, behind the JAX parity gate.

Uses `blackjax.window_adaptation(blackjax.nuts, logp)` for warmup/adaptation and
`jax.lax.scan` for sampling. Multi-chain draws are returned as `(chains, samples, dim)`.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np

from ..contracts import RunSubmission
from . import BaselineProtocolMetadata
from ._jax_lane import (
    LaneTiming,
    LpGrad,
    case_parity_spec,
    compile_seconds,
    configure_jax_cpu_env,
    import_optional,
    is_available,
    jax_lp_grad,
    require_parity,
    resolve_jax_device_count,
)
from .numpyro_adapter import JaxPeerRun

_LOG = logging.getLogger(__name__)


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
    num_warmup: int | None = 500,
    num_samples: int = 500,
    num_chains: int = 1,
    seed: int = 1,
    cpu_cores_pinned: int = 1,
) -> JaxPeerRun:
    """Gate `logp` against `reference_lp_grad`, then run BlackJAX window-adapted NUTS."""
    n = int(num_chains)
    jax_env = configure_jax_cpu_env(threads=int(cpu_cores_pinned), n_chains=n)
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    jax = import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = import_optional("jax.numpy")
    blackjax = import_optional("blackjax")
    jax_device_count = resolve_jax_device_count(jax)
    use_pmap = n > 1 and int(cpu_cores_pinned) > 1 and jax_device_count >= n
    jax_exec_mode = "sequential" if n <= 1 else ("pmap" if use_pmap else "lax.map")
    pmap_fallback = bool(n > 1 and int(cpu_cores_pinned) > 1 and not use_pmap)
    if pmap_fallback:
        _LOG.warning(
            "BlackJAX NUTS multi-core pmap fallback to serial lax.map on case=%s: "
            "n_chains=%d cpu_cores_pinned=%d jax_device_count=%d (requested=%d, jax_already_imported=%s)",
            case_id,
            n,
            int(cpu_cores_pinned),
            jax_device_count,
            jax_env["requested_device_count"],
            jax_env["jax_already_imported"],
        )
    hw_profile = "cpu-1" if int(cpu_cores_pinned) <= 1 else "cpu-N"
    protocol = BaselineProtocolMetadata(
        adapter="blackjax_nuts",
        access_contract="whitebox",
        timing_policy="cold",
        package_version=str(getattr(blackjax, "__version__", "unknown")),
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        extra=(
            ("jax", str(getattr(jax, "__version__", "unknown"))),
            ("jax_device_count", str(jax_device_count)),
            ("jax_execution_mode", jax_exec_mode),
            ("jax_pmap_fallback", str(pmap_fallback).lower()),
            ("xla_host_device_count_requested", str(jax_env["requested_device_count"])),
        ),
    )
    pts, lp_tol, grad_tol = case_parity_spec(case_id, dim, seed)
    cand = jax_lp_grad(logp, jax)
    parity = require_parity(reference_lp_grad, cand, pts, lp_tol=lp_tol, grad_tol=grad_tol)
    cached_compile_s = getattr(cand, "compile_seconds", lambda: None)()
    jit_s = float(cached_compile_s) if cached_compile_s is not None else compile_seconds(logp, dim, jax)
    t0 = time.perf_counter()
    try:
        def adapt(init_pos: Any, kw: Any) -> tuple[Any, Any, Any]:
            warmup = blackjax.window_adaptation(blackjax.nuts, logp)
            (state, params), warmup_info = (
                warmup.run(kw, init_pos)
                if num_warmup is None
                else warmup.run(kw, init_pos, num_steps=int(num_warmup))
            )
            return state, params, _sum_integration_steps(warmup_info, jnp)

        def sample(state, params, ks):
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
            return draws, jnp.sum(samp_steps), jnp.sum(samp_divs)

        key = jax.random.PRNGKey(int(seed))
        k_init, k_warm, k_samp = jax.random.split(key, 3)
        init_positions = jax.random.uniform(k_init, (n, dim), dtype=jnp.float64, minval=-2.0, maxval=2.0)

        def _block_tree(tree: Any) -> Any:
            jax.tree_util.tree_map(
                lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a,
                tree,
            )
            return tree

        if n == 1:
            adapt_xform = jax.jit(adapt)
            sample_xform = jax.jit(sample)
            adapt_args = (init_positions[0], k_warm)
            samp_keys = k_samp
        elif use_pmap:
            adapt_xform = jax.pmap(adapt)
            sample_xform = jax.pmap(sample)
            adapt_args = (init_positions, jax.random.split(k_warm, n))
            samp_keys = jax.random.split(k_samp, n)
        else:
            # Single-core multi-chain: sequential lax.map avoids lockstep tree-depth padding across chains.
            adapt_xform = jax.jit(lambda pos, ks: jax.lax.map(lambda pk: adapt(pk[0], pk[1]), (pos, ks)))
            sample_xform = jax.jit(lambda sts, pars, ks: jax.lax.map(lambda spk: sample(spk[0], spk[1], spk[2]), (sts, pars, ks)))
            adapt_args = (init_positions, jax.random.split(k_warm, n))
            samp_keys = jax.random.split(k_samp, n)

        tc0 = time.perf_counter()
        adapt_exec = adapt_xform.lower(*adapt_args).compile()
        jit_s += time.perf_counter() - tc0

        tw0 = time.perf_counter()
        state, params, warm = _block_tree(adapt_exec(*adapt_args))
        warm_s = time.perf_counter() - tw0
        warm_evals = int(np.sum(np.asarray(warm))) + n  # one initialization per chain

        tc1 = time.perf_counter()
        sample_exec = sample_xform.lower(state, params, samp_keys).compile()
        jit_s += time.perf_counter() - tc1

        ts0 = time.perf_counter()
        draws, steps, divs = _block_tree(sample_exec(state, params, samp_keys))
        samp_s = time.perf_counter() - ts0

        x = np.asarray(draws, dtype=np.float64).reshape(n, int(num_samples), dim)
        samp_evals = int(np.sum(np.asarray(steps)))
        total_evals = warm_evals + samp_evals
        total_divs = int(np.sum(np.asarray(divs)))
        timing = LaneTiming(jit_s, samp_s, warm_s)
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            timing.sample_wall_s,
            "ok",
            draws=x.reshape(-1, dim),
            oracle_counts={"log_density_gradient": total_evals},
            chains=x,
        )
        return JaxPeerRun(
            sub,
            x,
            parity,
            timing,
            protocol,
            divergences=total_divs,
            warmup_seconds=timing.warmup_s,
            sampling_seconds=timing.sampling_s,
            warmup_evals=warm_evals,
            sampling_evals=samp_evals,
            jax_device_count=jax_device_count,
            jax_execution_mode=jax_exec_mode,
        )
    except Exception as exc:
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        status = "timeout" if isinstance(exc, TimeoutError) else "crash"
        sub = RunSubmission(case_id, method_id, int(run_id), timing.sample_wall_s, status, error=f"{type(exc).__name__}: {exc}")
        return JaxPeerRun(
            sub,
            None,
            parity,
            timing,
            protocol,
            jax_device_count=jax_device_count,
            jax_execution_mode=jax_exec_mode,
        )


__all__ = ["JaxPeerRun", "is_blackjax_nuts_available", "run_blackjax_nuts"]
