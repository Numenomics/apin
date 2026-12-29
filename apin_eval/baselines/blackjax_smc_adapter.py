"""BlackJAX adaptive-tempered SMC peer on a Frontier Stan bundle, behind the JAX parity gate.

Tempering runs from a broad Gaussian reference `N(0, prior_scale^2 I)` on the sampled `z`
scale to the bundle density, with an HMC mutation kernel and systematic resampling.

BlackJAX executes `resample -> mutate -> reweight`, so `state.weights` at `lambda = 1`
holds the final single-step incremental tempering weights (whose ESS is forced to
`>= target_ess` by adaptive tempering, NOT global importance weights `pi(x)/q(x)`). Each
independent cloud therefore applies one final unbiased systematic resample when its final
incremental weights are non-uniform, yielding equal-weight draws `(num_chains, n_particles,
dim)` with `log_weights=None`. Running `num_chains=4` independent clouds of `n_particles=1000`
particles (4,000 total, matching all 4x1000 peers) enables genuine between-cloud split-R-hat
convergence diagnostics. Timing is split into `jit_s` and `sampling_s`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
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
    import_optional,
    is_available,
    jax_lp_grad,
    load_cached_parity,
    require_parity,
    save_cached_parity,
)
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
                raise RuntimeError(
                    f"unexpected SMC {name} length {w.shape[0]} for n_particles={n_particles}"
                )
            if name == "log_weights":
                if np.any(np.isnan(w)) or np.any(np.isposinf(w)) or not np.any(np.isfinite(w)):
                    raise RuntimeError("non-finite SMC particle log_weights")
                w = w - np.max(w)
                lse = float(np.log(np.sum(np.exp(w))))
                if not np.isfinite(lse):
                    raise RuntimeError("non-finite SMC log_weights normalization")
                return w - lse
            if not np.all(np.isfinite(w)) or np.any(w < 0.0):
                raise RuntimeError("non-finite or negative SMC particle weights")
            s = float(np.sum(w))
            if not np.isfinite(s) or s <= 0.0:
                raise RuntimeError("non-positive SMC particle weight sum")
            w = w / s
            return np.log(np.clip(w, 1e-300, None))
    # Uniform (e.g. a state carrying no explicit weight vector).
    return np.full(int(n_particles), -math.log(max(1, int(n_particles))), dtype=np.float64)


def _resample_final_particles(
    blackjax: Any, jnp: Any, key: Any, state: Any, n_particles: int
) -> np.ndarray:
    """Apply one final systematic resample when BlackJAX left non-uniform incremental weights."""
    particles = state.particles
    lw = _smc_weights(state, n_particles=int(n_particles))
    if np.ptp(lw) > 1e-12:
        w = np.exp(lw - np.max(lw))
        w = w / np.sum(w)
        idx = blackjax.smc.resampling.systematic(
            key, jnp.asarray(w, dtype=jnp.float64), int(n_particles)
        )
        particles = particles[idx]
    return np.asarray(particles, dtype=np.float64)


def run_blackjax_smc(
    *,
    case_id: str,
    logp: Any,
    dim: int,
    reference_lp_grad: LpGrad,
    run_id: int = 0,
    method_id: str = "blackjax_adaptive_smc",
    n_particles: int = 1000,
    num_chains: int = 4,
    num_mcmc_steps: int = 10,
    step_size: float | None = None,
    num_integration_steps: int = 8,
    prior_scale: float = 5.0,
    target_ess: float = 0.5,
    seed: int = 1,
    max_iterations: int = 500,
    cpu_cores_pinned: int = 1,
    data_sha256: str | None = None,
    parity_cache_dir: str | None = None,
) -> JaxPeerRun:
    n_chains = int(num_chains)
    n_part = int(n_particles)
    if n_chains < 1:
        raise ValueError(f"num_chains must be >= 1, got {num_chains}")
    if n_part < 1:
        raise ValueError(f"n_particles must be >= 1, got {n_particles}")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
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
        extra=(
            ("jax", str(getattr(jax, "__version__", "unknown"))),
            ("num_chains", str(n_chains)),
            ("n_particles_per_chain", str(n_part)),
            ("n_particles", str(n_chains * n_part)),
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
    log_norm = -0.5 * dim * math.log(2.0 * math.pi * prior_scale**2)

    def logprior(z: Any) -> Any:
        return log_norm - 0.5 * jnp.sum(z**2) / prior_scale**2

    def loglik(z: Any) -> Any:
        return logp(z) - logprior(z)

    t0 = time.perf_counter()
    total_it = 0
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

        init_inv_mass = jnp.full((dim,), float(prior_scale) ** 2, dtype=jnp.float64)
        init_eps = float(step_size) if step_size is not None else min(0.5, 0.75 / (max(1.0, float(dim)) ** 0.25))
        init_step_size = jnp.asarray(init_eps, dtype=jnp.float64)

        init_smc = _make_smc(init_inv_mass, init_step_size)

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

        root_key = jax.random.PRNGKey(int(seed))
        chain_keys = (
            [root_key] if n_chains == 1 else list(jax.random.split(root_key, n_chains))
        )

        # AOT-compile `smc_one_step` before starting the sampling clock, matching CmdStan/BridgeStan
        # and the NUTS JAX peers (`jit_s` vs `sample_wall_s`).
        smc_step_fn = smc_one_step
        if hasattr(smc_one_step, "lower"):
            tc0 = time.perf_counter()
            dummy_key, dummy_sk = jax.random.split(chain_keys[0])
            dummy_state = init_smc.init(jnp.zeros((n_part, dim), dtype=jnp.float64))
            smc_step_fn = smc_one_step.lower(dummy_sk, dummy_state, init_inv_mass, init_step_size).compile()
            jit_s += time.perf_counter() - tc0

        t0 = time.perf_counter()

        def _run_cloud(chain_idx: int, key: Any) -> tuple[np.ndarray, int]:
            key, k0 = jax.random.split(key)
            inv_mass = init_inv_mass
            cur_step_size = init_step_size
            state = init_smc.init(prior_scale * jax.random.normal(k0, (n_part, dim), dtype=jnp.float64))
            it = 0
            while _tempering(state) < 1.0 and it < max_iterations:
                key, sk = jax.random.split(key)
                state, inv_mass, cur_step_size = smc_step_fn(sk, state, inv_mass, cur_step_size)
                it += 1
            if _tempering(state) < 1.0:
                raise RuntimeError(
                    f"chain {chain_idx} tempering did not reach lambda=1 within {max_iterations} steps"
                )
            key, rk = jax.random.split(key)
            particles = _resample_final_particles(blackjax, jnp, rk, state, n_particles=n_part)
            return particles.reshape(n_part, dim), it

        if int(cpu_cores_pinned) > 1 and n_chains > 1 and hasattr(smc_one_step, "lower"):
            # Compiled XLA releases the GIL; run independent clouds concurrently across CPU cores.
            with ThreadPoolExecutor(max_workers=min(n_chains, int(cpu_cores_pinned))) as pool:
                futs = [pool.submit(_run_cloud, idx, k) for idx, k in enumerate(chain_keys)]
                cloud_results = [f.result() for f in futs]
        else:
            cloud_results = [_run_cloud(idx, k) for idx, k in enumerate(chain_keys)]

        cloud_draws = [pts for pts, _ in cloud_results]
        total_it = sum(it for _, it in cloud_results)

        x = np.stack(cloud_draws, axis=0)
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        grad_evals = total_it * n_part * (1 + n_mcmc * n_int)
        lp_evals = 2 * total_it * n_part
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            timing.sample_wall_s,
            "ok",
            draws=x.reshape(-1, dim),
            log_weights=None,
            oracle_counts={"log_density_gradient": grad_evals, "log_density": lp_evals},
            chains=x,
        )
        return JaxPeerRun(
            sub,
            x,
            parity,
            timing,
            protocol,
            sampling_seconds=timing.sampling_s,
            sampling_evals=grad_evals + lp_evals,
        )
    except Exception as exc:
        timing = LaneTiming(jit_s, time.perf_counter() - t0)
        status = "timeout" if isinstance(exc, TimeoutError) else "crash"
        grad_evals = total_it * n_part * (1 + int(num_mcmc_steps) * int(num_integration_steps))
        lp_evals = 2 * total_it * n_part
        counts = {"log_density_gradient": grad_evals, "log_density": lp_evals} if total_it > 0 else {}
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


__all__ = ["is_blackjax_available", "run_blackjax_smc"]
