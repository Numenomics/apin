"""NumPyro NUTS peer on a Frontier Stan bundle, behind the mandatory JAX parity gate.

The JAX density (`_jax_lane.jax_bundle_logp`) must match the BridgeStan model of the same bundle
on 32 points (`1e-9` lp, `1e-7` grad) before NumPyro runs. Timing is split into `jit_s` and
`sampling_s`.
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
    compile_seconds,
    import_optional,
    is_available,
    jax_lp_grad,
    parity_points,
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
) -> JaxPeerRun:
    """Gate `logp` against `reference_lp_grad`, then run NumPyro NUTS with `potential = -logp`."""
    jax = import_optional("jax")
    numpyro = import_optional("numpyro")
    infer = import_optional("numpyro.infer")
    jax.config.update("jax_enable_x64", True)
    protocol = BaselineProtocolMetadata(
        adapter="numpyro",
        access_contract="whitebox",
        timing_policy="cold",
        package_version=str(getattr(numpyro, "__version__", "unknown")),
        git_sha=None,
        cpu_cores_pinned=1,
        hardware_profile="cpu-1",
        extra=(("jax", str(getattr(jax, "__version__", "unknown"))),),
    )
    parity = require_parity(reference_lp_grad, jax_lp_grad(logp, jax), parity_points(dim, seed=seed))
    jit_s = compile_seconds(logp, dim, jax)
    t0 = time.perf_counter()
    try:
        kernel = infer.NUTS(potential_fn=lambda z: -logp(z))
        mcmc = infer.MCMC(kernel, num_warmup=int(num_warmup), num_samples=int(num_samples), num_chains=int(num_chains), progress_bar=False, chain_method="sequential")
        init = np.zeros((int(num_chains), dim)) if num_chains > 1 else np.zeros(dim)
        mcmc.run(jax.random.PRNGKey(int(seed)), init_params=init)
        x = np.asarray(mcmc.get_samples(group_by_chain=True), dtype=np.float64).reshape(int(num_chains), -1, dim)
        sampling_s = time.perf_counter() - t0
        timing = LaneTiming(jit_s, sampling_s)
        sub = RunSubmission(case_id, method_id, int(run_id), timing.total_s, "ok", draws=x.reshape(-1, dim), chains=x)
        return JaxPeerRun(sub, x, parity, timing, protocol)
    except Exception as exc:
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        sub = RunSubmission(case_id, method_id, int(run_id), timing.total_s, "crash", error=f"{type(exc).__name__}: {exc}")
        return JaxPeerRun(sub, None, parity, timing, protocol)


__all__ = ["JaxPeerRun", "is_numpyro_available", "run_numpyro_nuts"]
