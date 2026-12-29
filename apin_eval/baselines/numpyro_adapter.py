"""NumPyro NUTS peer on a Frontier Stan bundle, behind the mandatory JAX parity gate.

The JAX density (`_jax_lane.jax_bundle_logp`) must match the BridgeStan model of the same bundle
on 32 points (`1e-9` lp, `1e-7` grad) before NumPyro runs. Timing separates XLA compilation (`jit_s`)
from adaptation (`warmup_s`) and sampling (`sampling_s`), matching CmdStan/BridgeStan warm-execution
boundaries. On multi-core CPU (`cpu_cores_pinned > 1`), multi-chain sampling uses `jax.pmap` across
host CPU devices rather than lockstep single-device `vmap`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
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
    import_optional,
    is_available,
    jax_lp_grad,
    load_cached_parity,
    require_parity,
    save_cached_parity,
)


def is_numpyro_available() -> bool:
    return is_available("numpyro") and is_available("jax")


@dataclass(frozen=True)
class JaxPeerRun:
    submission: RunSubmission
    draws_chains: np.ndarray | None
    parity: ParityReport | None
    timing: LaneTiming
    protocol: BaselineProtocolMetadata
    divergences: int | None = None
    warmup_seconds: float | None = None
    sampling_seconds: float | None = None
    warmup_evals: int | None = None
    sampling_evals: int | None = None


def _block_tree(jax: Any, tree: Any) -> Any:
    jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )
    return tree


def run_numpyro_nuts(
    *,
    case_id: str,
    logp: Any,
    dim: int,
    reference_lp_grad: LpGrad,
    run_id: int = 0,
    method_id: str = "numpyro_nuts",
    num_warmup: int = 500,
    num_samples: int = 500,
    num_chains: int = 1,
    seed: int = 1,
    cpu_cores_pinned: int = 1,
    target_accept_prob: float = 0.8,
    max_tree_depth: int = 10,
    data_sha256: str | None = None,
    parity_cache_dir: str | None = None,
) -> JaxPeerRun:
    """Gate `logp` against `reference_lp_grad`, then run NumPyro NUTS with `potential = -logp`."""
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    jax = import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    numpyro = import_optional("numpyro")
    infer = import_optional("numpyro.infer")
    hw_profile = "cpu-1" if int(cpu_cores_pinned) <= 1 else "cpu-N"
    protocol = BaselineProtocolMetadata(
        adapter="numpyro",
        access_contract="whitebox",
        timing_policy="cold",
        package_version=str(getattr(numpyro, "__version__", "unknown")),
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        extra=(
            ("jax", str(getattr(jax, "__version__", "unknown"))),
            ("target_accept_prob", str(float(target_accept_prob))),
            ("max_tree_depth", str(int(max_tree_depth))),
        ),
    )
    pts, lp_tol, grad_tol = case_parity_spec(case_id, dim, seed)
    parity = (
        load_cached_parity(
            parity_cache_dir,
            case_id=case_id,
            dim=dim,
            data_sha256=data_sha256,
            lp_tol=lp_tol,
            grad_tol=grad_tol,
        )
        if (parity_cache_dir and data_sha256)
        else None
    )
    if parity is None:
        cand = jax_lp_grad(logp, jax)
        parity = require_parity(reference_lp_grad, cand, pts, lp_tol=lp_tol, grad_tol=grad_tol)
        cached_compile_s = getattr(cand, "compile_seconds", lambda: None)()
        jit_s = float(cached_compile_s) if cached_compile_s is not None else compile_seconds(logp, dim, jax)
        if parity_cache_dir and data_sha256 and getattr(parity, "passed", False):
            save_cached_parity(
                parity_cache_dir,
                parity,
                case_id=case_id,
                dim=dim,
                data_sha256=data_sha256,
                lp_tol=lp_tol,
                grad_tol=grad_tol,
            )
    else:
        jit_s = 0.0
    t0 = time.perf_counter()
    warm_evals = 0
    phase_compile_s: list[float] = []
    phase_exec_s: list[float] = []
    try:
        n_chains = int(num_chains)
        use_pmap = n_chains > 1 and int(cpu_cores_pinned) > 1 and len(jax.devices()) >= n_chains

        def _make_aot_chain_method(base_xform: Any) -> Any:
            def _wrap(fn: Any) -> Any:
                def _call(map_args: Any) -> Any:
                    xformed = base_xform(fn)
                    if hasattr(xformed, "lower"):
                        tc0 = time.perf_counter()
                        compiled = xformed.lower(map_args).compile()
                        phase_compile_s.append(time.perf_counter() - tc0)
                        te0 = time.perf_counter()
                        out = _block_tree(jax, compiled(map_args))
                        phase_exec_s.append(time.perf_counter() - te0)
                        return out
                    te0 = time.perf_counter()
                    out = _block_tree(jax, xformed(map_args))
                    phase_exec_s.append(time.perf_counter() - te0)
                    return out

                return _call

            return _wrap

        if n_chains > 1:
            if use_pmap:
                chain_method: Any = _make_aot_chain_method(jax.pmap)
            else:
                # Single-core multi-chain: sequential lax.map avoids lockstep tree-depth padding
                # across chains while allowing AOT XLA compilation of the chain loop.
                chain_method = _make_aot_chain_method(lambda fn: jax.jit(lambda xs: jax.lax.map(fn, xs)))
        else:
            chain_method = "sequential"

        kernel = infer.NUTS(
            potential_fn=lambda z: -logp(z),
            target_accept_prob=float(target_accept_prob),
            max_tree_depth=int(max_tree_depth),
        )
        mcmc = infer.MCMC(
            kernel,
            num_warmup=int(num_warmup),
            num_samples=int(num_samples),
            num_chains=n_chains,
            progress_bar=False,
            chain_method=chain_method,
        )
        rng = np.random.default_rng(int(seed))
        init = rng.uniform(-2.0, 2.0, size=(n_chains, dim)) if n_chains > 1 else rng.uniform(-2.0, 2.0, size=(dim,))
        k_warm, k_samp = jax.random.split(jax.random.PRNGKey(int(seed)), 2)
        mcmc.warmup(k_warm, init_params=init, collect_warmup=True, extra_fields=("num_steps",))
        warm_fields = mcmc.get_extra_fields() or {}
        warm_evals = int(np.sum(np.asarray(warm_fields.get("num_steps", 0))))
        t_sample = time.perf_counter()
        mcmc.run(k_samp, extra_fields=("num_steps", "diverging"))
        samp_fields = mcmc.get_extra_fields() or {}
        samp_evals = int(np.sum(np.asarray(samp_fields.get("num_steps", 0))))
        divergences = int(np.sum(np.asarray(samp_fields.get("diverging", 0)) > 0))
        x = np.asarray(mcmc.get_samples(group_by_chain=True), dtype=np.float64).reshape(n_chains, -1, dim)
        if len(phase_exec_s) >= 2:
            total_jit_s = jit_s + sum(phase_compile_s)
            warm_s = phase_exec_s[0]
            samp_s = phase_exec_s[1]
        else:
            total_jit_s = jit_s + sum(phase_compile_s)
            warm_s = max(0.0, (t_sample - t0) - (phase_compile_s[0] if phase_compile_s else 0.0))
            samp_s = max(0.0, (time.perf_counter() - t_sample) - (phase_compile_s[1] if len(phase_compile_s) > 1 else 0.0))
        timing = LaneTiming(total_jit_s, samp_s, warm_s)
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            timing.sample_wall_s,
            "ok",
            draws=x.reshape(-1, dim),
            oracle_counts={"log_density_gradient": warm_evals + samp_evals + n_chains},
            chains=x,
        )
        return JaxPeerRun(sub, x, parity, timing, protocol, divergences=divergences,
                          warmup_seconds=timing.warmup_s, sampling_seconds=timing.sampling_s,
                          warmup_evals=warm_evals + n_chains, sampling_evals=samp_evals)
    except Exception as exc:
        timing = LaneTiming(jit_s + sum(phase_compile_s), time.perf_counter() - t0)
        status = "timeout" if isinstance(exc, TimeoutError) else "crash"
        counts = {"log_density_gradient": warm_evals + n_chains} if warm_evals > 0 else {}
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            timing.sample_wall_s,
            status,
            oracle_counts=counts,
            error=f"{type(exc).__name__}: {exc}",
        )
        return JaxPeerRun(sub, None, parity, timing, protocol)


__all__ = ["JaxPeerRun", "is_numpyro_available", "run_numpyro_nuts"]
