"""BlackJAX NUTS (window adaptation) peer on a Frontier Stan bundle, behind the JAX parity gate.

Uses `blackjax.window_adaptation(blackjax.nuts, logp)` for warmup/adaptation and
`jax.lax.scan` for sampling. Multi-chain draws are returned as `(chains, samples, dim)`.
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..contracts import RunSubmission
from . import BaselineProtocolMetadata
from ._jax_lane import (
    LaneTiming,
    LpGrad,
    ParityReport,
    case_parity_spec,
    compile_seconds,
    configure_jax_cpu_env,
    import_optional,
    is_available,
    jax_lp_grad,
    require_parity,
    resolve_jax_device_count,
    sample_finite_init_points,
)
from .numpyro_adapter import JaxPeerRun

_LOG = logging.getLogger(__name__)


def _strip_static_nuts_params(params: Any) -> Any:
    """Strip static Python-int hyperparameters (`max_num_doublings`) before `pmap`/`lax.map` tracing."""
    if isinstance(params, Mapping):
        return {k: v for k, v in params.items() if k != "max_num_doublings"}
    return params


def _window_adaptation_kwargs(
    fn: Any,
    *,
    is_mass_matrix_diagonal: bool,
    target_accept_prob: float,
    max_tree_depth: int,
) -> dict[str, Any]:
    """Forward `is_mass_matrix_diagonal`, `target_acceptance_rate`, and `max_num_doublings` to `window_adaptation`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    pnames = sig.parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in pnames.values())
    kw: dict[str, Any] = {}
    if "is_mass_matrix_diagonal" in pnames or has_var_kw:
        kw["is_mass_matrix_diagonal"] = bool(is_mass_matrix_diagonal)
    if "target_acceptance_rate" in pnames or has_var_kw:
        kw["target_acceptance_rate"] = float(target_accept_prob)
    if "max_num_doublings" in pnames or has_var_kw:
        kw["max_num_doublings"] = int(max_tree_depth)
    return kw


def _nuts_kernel_kwargs(fn: Any, *, max_tree_depth: int) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    pnames = sig.parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in pnames.values())
    if "max_num_doublings" in pnames or has_var_kw:
        return {"max_num_doublings": int(max_tree_depth)}
    return {}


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
    reference_lp_grad: LpGrad | None = None,
    run_id: int = 0,
    method_id: str = "blackjax_nuts",
    num_warmup: int | None = 500,
    num_samples: int = 500,
    num_chains: int = 1,
    seed: int = 1,
    cpu_cores_pinned: int = 1,
    target_accept_prob: float = 0.8,
    is_mass_matrix_diagonal: bool = True,
    max_tree_depth: int = 10,
    init_radius: float = 2.0,
    init_max_tries: int = 100,
) -> JaxPeerRun:
    """Gate `logp` against `reference_lp_grad` (when provided), then run BlackJAX window-adapted NUTS."""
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
            ("target_accept_prob", str(float(target_accept_prob))),
            ("is_mass_matrix_diagonal", str(bool(is_mass_matrix_diagonal)).lower()),
            ("max_tree_depth", str(int(max_tree_depth))),
        ),
    )
    cand = jax_lp_grad(logp, jax)
    parity: ParityReport | None = None
    if reference_lp_grad is not None:
        pts, lp_tol, grad_tol = case_parity_spec(case_id, dim, seed)
        parity = require_parity(reference_lp_grad, cand, pts, lp_tol=lp_tol, grad_tol=grad_tol)
    cached_compile_s = getattr(cand, "compile_seconds", lambda: None)()
    jit_s = float(cached_compile_s) if cached_compile_s is not None else compile_seconds(logp, dim, jax)
    t0 = time.perf_counter()
    try:
        wa_kw = _window_adaptation_kwargs(
            blackjax.window_adaptation,
            is_mass_matrix_diagonal=bool(is_mass_matrix_diagonal),
            target_accept_prob=float(target_accept_prob),
            max_tree_depth=int(max_tree_depth),
        )
        nuts_static_kw = _nuts_kernel_kwargs(blackjax.nuts, max_tree_depth=int(max_tree_depth))
        td_step_thresh = ((1 << int(max_tree_depth)) - 1) if int(max_tree_depth) >= 2 else 2

        def adapt(init_pos: Any, kw: Any) -> tuple[Any, Any, Any]:
            warmup = blackjax.window_adaptation(blackjax.nuts, logp, **wa_kw)
            (state, params), warmup_info = (
                warmup.run(kw, init_pos)
                if num_warmup is None
                else warmup.run(kw, init_pos, num_steps=int(num_warmup))
            )
            return state, _strip_static_nuts_params(params), _sum_integration_steps(warmup_info, jnp)

        def sample(state, params, ks):
            dyn_params = _strip_static_nuts_params(params)
            kernel = blackjax.nuts(logp, **nuts_static_kw, **dyn_params).step

            def one_step(st: Any, k: Any) -> tuple[Any, tuple[Any, Any, Any, Any]]:
                st, info = kernel(k, st)
                step_cnt = getattr(info, "num_integration_steps", jnp.asarray(0, dtype=jnp.int64))
                is_div = getattr(info, "is_divergent", jnp.asarray(False))
                expansions = getattr(info, "num_trajectory_expansions", None)
                if expansions is not None:
                    hit_td = jnp.asarray(expansions >= int(max_tree_depth), dtype=jnp.int64)
                else:
                    hit_td = jnp.asarray(jnp.asarray(step_cnt, dtype=jnp.int64) >= td_step_thresh, dtype=jnp.int64)
                return st, (
                    st.position,
                    jnp.asarray(step_cnt, dtype=jnp.int64),
                    jnp.asarray(is_div, dtype=jnp.int64),
                    hit_td,
                )

            keys = jax.random.split(ks, int(num_samples))
            _, (draws, samp_steps, samp_divs, samp_td) = jax.lax.scan(one_step, state, keys)
            return draws, jnp.sum(samp_steps), jnp.sum(samp_divs), jnp.sum(samp_td)

        key = jax.random.PRNGKey(int(seed))
        _, k_warm, k_samp = jax.random.split(key, 3)
        init_np = sample_finite_init_points(
            cand,
            n_chains=n,
            dim=int(dim),
            seed=int(seed),
            radius=float(init_radius),
            max_tries=int(init_max_tries),
        )
        init_positions = jnp.asarray(init_np, dtype=jnp.float64)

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
        params = _strip_static_nuts_params(params)
        warm_evals = int(np.sum(np.asarray(warm))) + n  # one initialization per chain

        tc1 = time.perf_counter()
        sample_exec = sample_xform.lower(state, params, samp_keys).compile()
        jit_s += time.perf_counter() - tc1

        ts0 = time.perf_counter()
        sample_out = _block_tree(sample_exec(state, params, samp_keys))
        samp_s = time.perf_counter() - ts0
        if len(sample_out) == 4:
            draws, steps, divs, td_arr = sample_out
            max_td_hits: int | None = int(np.sum(np.asarray(td_arr)))
            max_td_pct: float | None = round(100.0 * max_td_hits / max(1, n * int(num_samples)), 4)
        else:
            draws, steps, divs = sample_out
            max_td_hits = None
            max_td_pct = None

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
            max_treedepth_hits=max_td_hits,
            max_treedepth_pct=max_td_pct,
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
