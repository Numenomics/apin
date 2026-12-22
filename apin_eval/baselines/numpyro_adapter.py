"""NumPyro NUTS peer on a Frontier Stan bundle, behind the mandatory JAX parity gate.

The JAX density (`_jax_lane.jax_bundle_logp`) must match the BridgeStan model of the same bundle
on 32 points (`1e-9` lp, `1e-7` grad) before NumPyro runs. Timing separates density JIT, adaptation and sampling.
Sampler-internal compilation is included in the phase where it occurs.
"""

from __future__ import annotations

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
    require_parity,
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
) -> JaxPeerRun:
    """Gate `logp` against `reference_lp_grad`, then run NumPyro NUTS with `potential = -logp`."""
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
        extra=(("jax", str(getattr(jax, "__version__", "unknown"))),),
    )
    pts, lp_tol, grad_tol = case_parity_spec(case_id, dim, seed)
    parity = require_parity(reference_lp_grad, jax_lp_grad(logp, jax), pts, lp_tol=lp_tol, grad_tol=grad_tol)
    jit_s = compile_seconds(logp, dim, jax)
    t0 = time.perf_counter()
    warm_evals = 0
    try:
        n_chains = int(num_chains)
        chain_method = "vectorized" if n_chains > 1 else "sequential"
        kernel = infer.NUTS(potential_fn=lambda z: -logp(z))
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
        t_sample = time.perf_counter()  # host conversion of num_steps synchronized warmup
        mcmc.run(k_samp, extra_fields=("num_steps", "diverging"))
        samp_fields = mcmc.get_extra_fields() or {}
        samp_evals = int(np.sum(np.asarray(samp_fields.get("num_steps", 0))))
        divergences = int(np.sum(np.asarray(samp_fields.get("diverging", 0)) > 0))
        x = np.asarray(mcmc.get_samples(group_by_chain=True), dtype=np.float64).reshape(n_chains, -1, dim)
        timing = LaneTiming(jit_s, time.perf_counter() - t_sample, t_sample - t0)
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
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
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
