"""BlackJAX adaptive-tempered SMC peer on a Frontier Stan bundle, behind the JAX parity gate.

Supports two explicit tempering modes:
- `"prior_to_posterior"`: when separate `(logprior_fn, sample_prior_fn)` (and optional `loglik_fn`,
  or a `PriorLikelihoodSpec` / native model object exposing those callables) is provided, tempers
  directly from the true prior `p_0(z) = exp(logprior(z))` along `logprior(z) + beta * loglik(z)`
  to `beta = 1`.
- `"gaussian_reference"`: when only a black-box `logp` density oracle is available, tempers from
  a broad Gaussian reference `N(0, prior_scale^2 I)` on the sampled `z` scale to `logp`.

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
from typing import Any, Callable, Literal

import numpy as np

from ..contracts import RunSubmission
from . import BaselineProtocolMetadata
from ._jax_lane import (
    LaneTiming,
    LpGrad,
    PriorLikelihoodSpec,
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

TemperingMode = Literal["prior_to_posterior", "gaussian_reference"]
DENSE_MASS_MAX_DIM: int = 128
DEFAULT_PRIOR_SCALE: float = 1.5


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


def _resolve_tempering_spec(
    logp: Any,
    *,
    logprior_fn: Callable[[Any], Any] | None = None,
    loglik_fn: Callable[[Any], Any] | None = None,
    sample_prior_fn: Callable[[Any, int], Any] | None = None,
    prior_spec: PriorLikelihoodSpec | None = None,
) -> tuple[
    TemperingMode,
    Callable[[Any], Any] | None,
    Callable[[Any], Any] | None,
    Callable[[Any, int], Any] | None,
]:
    """Resolve prior-to-posterior tempering functions or fall back cleanly to Gaussian reference."""
    explicit = any(x is not None for x in (logprior_fn, loglik_fn, sample_prior_fn, prior_spec))
    if explicit:
        lp = logprior_fn if logprior_fn is not None else (prior_spec.logprior_fn if prior_spec is not None else None)
        ll = loglik_fn if loglik_fn is not None else (prior_spec.loglik_fn if prior_spec is not None else None)
        sp = (
            sample_prior_fn
            if sample_prior_fn is not None
            else (prior_spec.sample_prior_fn if prior_spec is not None else None)
        )
        if lp is None or sp is None:
            raise ValueError(
                "prior_to_posterior tempering requires both `logprior_fn` and `sample_prior_fn`"
            )
        return "prior_to_posterior", lp, ll, sp

    obj_lp = getattr(logp, "logprior_fn", None) or getattr(logp, "logprior", None)
    obj_ll = getattr(logp, "loglik_fn", None) or getattr(logp, "loglik", None)
    obj_sp = getattr(logp, "sample_prior_fn", None) or getattr(logp, "sample_prior", None)
    if callable(obj_lp) and callable(obj_sp):
        return "prior_to_posterior", obj_lp, obj_ll if callable(obj_ll) else None, obj_sp

    return "gaussian_reference", None, None, None


def _regularized_inv_mass(
    pts: Any,
    w: Any | None,
    fallback: Any,
    *,
    dense: bool,
    dim: int,
    jnp: Any,
) -> Any:
    """Compute regularized inverse mass matrix (dense SPD for D <= 128, diagonal for D > 128)."""
    n_p = pts.shape[0]
    if w is not None:
        w_vec = jnp.asarray(w, dtype=jnp.float64).reshape(-1)
        w_sum = jnp.sum(w_vec)
        w_vec = jnp.where(jnp.isfinite(w_sum) & (w_sum > 0.0), w_vec / w_sum, jnp.full((n_p,), 1.0 / n_p, dtype=jnp.float64))
    else:
        w_vec = jnp.full((n_p,), 1.0 / n_p, dtype=jnp.float64)
    mu_p = jnp.sum(w_vec[:, None] * pts, axis=0)
    diff = pts - mu_p[None, :]
    if not dense:
        var_p = jnp.sum(w_vec[:, None] * (diff ** 2), axis=0)
        var_p = jnp.where(jnp.isfinite(var_p), var_p, fallback)
        return jnp.clip(var_p + 1e-6, 1e-8, 1e6)
    cov_p = (diff * w_vec[:, None]).T @ diff
    cov_p = 0.5 * (cov_p + cov_p.T)
    cov_ok = jnp.all(jnp.isfinite(cov_p)) & (jnp.max(jnp.abs(cov_p)) <= 1e6)
    safe_cov = jnp.where(cov_ok, cov_p, fallback)
    n_eff = 1.0 / jnp.maximum(jnp.sum(w_vec * w_vec), 1e-12)
    shrink = 5.0 / (n_eff + 5.0)
    ridge = jnp.where(n_eff > float(dim), 1e-6, 1e-2)
    eye = jnp.eye(dim, dtype=jnp.float64)
    return (1.0 - shrink) * safe_cov + (shrink * 1e-3 + ridge) * eye


def run_blackjax_smc(
    *,
    case_id: str,
    logp: Any,
    dim: int,
    reference_lp_grad: LpGrad | None = None,
    run_id: int = 0,
    method_id: str = "blackjax_adaptive_smc",
    n_particles: int = 1000,
    num_chains: int = 4,
    num_mcmc_steps: int = 10,
    step_size: float | None = None,
    num_integration_steps: int = 8,
    prior_scale: float = DEFAULT_PRIOR_SCALE,
    target_ess: float = 0.5,
    seed: int = 1,
    max_iterations: int = 500,
    cpu_cores_pinned: int = 1,
    logprior_fn: Callable[[Any], Any] | None = None,
    loglik_fn: Callable[[Any], Any] | None = None,
    sample_prior_fn: Callable[[Any, int], Any] | None = None,
    prior_spec: PriorLikelihoodSpec | None = None,
    use_dense_mass: bool | None = None,
) -> JaxPeerRun:
    n_chains = int(num_chains)
    n_part = int(n_particles)
    if n_chains < 1:
        raise ValueError(f"num_chains must be >= 1, got {num_chains}")
    if n_part < 1:
        raise ValueError(f"n_particles must be >= 1, got {n_particles}")
    dense_mass = (int(dim) <= DENSE_MASS_MAX_DIM) if use_dense_mass is None else bool(use_dense_mass)
    tempering_mode, resolved_logprior, resolved_loglik, resolved_sample_prior = _resolve_tempering_spec(
        logp,
        logprior_fn=logprior_fn,
        loglik_fn=loglik_fn,
        sample_prior_fn=sample_prior_fn,
        prior_spec=prior_spec,
    )
    jax_env = configure_jax_cpu_env(threads=int(cpu_cores_pinned), n_chains=n_chains)
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    jax = import_optional("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = import_optional("jax.numpy")
    blackjax = import_optional("blackjax")
    jax_device_count = resolve_jax_device_count(jax)
    hw_profile = "cpu-1" if int(cpu_cores_pinned) <= 1 else "cpu-N"
    jax_exec_mode = "single_cloud" if n_chains == 1 else "sequential_clouds"

    def _build_protocol(exec_mode: str, *, final_rejuv: int = 0) -> BaselineProtocolMetadata:
        return BaselineProtocolMetadata(
            adapter="blackjax_smc",
            access_contract="whitebox",
            timing_policy="cold",
            package_version=str(getattr(blackjax, "__version__", "unknown")),
            git_sha=None,
            cpu_cores_pinned=int(cpu_cores_pinned),
            hardware_profile=hw_profile,
            extra=(
                ("jax", str(getattr(jax, "__version__", "unknown"))),
                ("jax_device_count", str(jax_device_count)),
                ("jax_execution_mode", exec_mode),
                ("xla_host_device_count_requested", str(jax_env["requested_device_count"])),
                ("tempering_mode", tempering_mode),
                ("prior_scale", f"{float(prior_scale):g}"),
                ("mass_matrix", "dense" if dense_mass else "diagonal"),
                ("final_rejuvenation_steps", str(int(final_rejuv))),
                ("num_chains", str(n_chains)),
                ("n_particles_per_chain", str(n_part)),
                ("n_particles", str(n_chains * n_part)),
            ),
        )

    protocol = _build_protocol(jax_exec_mode)
    if tempering_mode == "prior_to_posterior":
        assert resolved_logprior is not None and resolved_sample_prior is not None
        logprior = resolved_logprior
        if resolved_loglik is not None:
            loglik = resolved_loglik
        else:
            loglik = lambda z: logp(z) - logprior(z)
        # Always gate the reconstructed endpoint `logprior(z) + loglik(z)` (density and gradient)
        # in both explicit-likelihood and derived-likelihood modes so non-finite `logprior` or
        # catastrophic cancellation in `logp - logprior` is caught before SMC runs.
        parity_logp: Callable[[Any], Any] = lambda z: logprior(z) + loglik(z)
    else:
        log_norm = -0.5 * dim * math.log(2.0 * math.pi * prior_scale**2)

        def logprior(z: Any) -> Any:
            return log_norm - 0.5 * jnp.sum(z**2) / prior_scale**2

        def loglik(z: Any) -> Any:
            return logp(z) - logprior(z)

        parity_logp = logp

    cand = jax_lp_grad(parity_logp, jax)
    parity = None
    if reference_lp_grad is not None:
        pts, lp_tol, grad_tol = case_parity_spec(case_id, dim, seed)
        parity = require_parity(reference_lp_grad, cand, pts, lp_tol=lp_tol, grad_tol=grad_tol)
        if tempering_mode == "prior_to_posterior" and callable(logp):
            require_parity(jax_lp_grad(logp, jax), cand, pts, lp_tol=lp_tol, grad_tol=grad_tol)
    cached_compile_s = getattr(cand, "compile_seconds", lambda: None)()
    jit_s = float(cached_compile_s) if cached_compile_s is not None else compile_seconds(parity_logp, dim, jax)

    t0 = time.perf_counter()
    total_it = 0
    try:
        # BlackJAX 1.7.1 vmaps mcmc_parameters over particles unless marked as shared.
        extend_params = getattr(getattr(blackjax, "smc", None), "extend_params", None)
        n_mcmc = int(num_mcmc_steps)
        n_int = int(num_integration_steps)
        hmc_kernel_fn = blackjax.hmc.build_kernel()
        hmc_init_fn = blackjax.hmc.init

        def _make_smc(inv_mass_arg: Any, eps_scalar: Any) -> Any:
            mcmc_parameters: dict[str, Any] = {
                "step_size": eps_scalar,
                "inverse_mass_matrix": inv_mass_arg,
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
                hmc_kernel_fn,
                hmc_init_fn,
                mcmc_parameters,
                blackjax.smc.resampling.systematic,
                target_ess,
                num_mcmc_steps=n_mcmc,
            )

        if dense_mass:
            init_inv_mass = jnp.eye(dim, dtype=jnp.float64) * (float(prior_scale) ** 2)
        else:
            init_inv_mass = jnp.full((dim,), float(prior_scale) ** 2, dtype=jnp.float64)
        init_eps = float(step_size) if step_size is not None else min(0.5, 0.75 / (max(1.0, float(dim)) ** 0.25))
        init_step_size = jnp.asarray(init_eps, dtype=jnp.float64)

        init_smc = _make_smc(init_inv_mass, init_step_size)

        @jax.jit
        def smc_one_step(sk: Any, st: Any, inv_mass_arg: Any, eps_scalar: Any) -> tuple[Any, Any, Any]:
            next_state, info = _make_smc(inv_mass_arg, eps_scalar).step(sk, st)
            pts = next_state.particles
            raw_w = getattr(next_state, "weights", None)
            next_inv_mass = _regularized_inv_mass(
                pts, raw_w, inv_mass_arg, dense=dense_mass, dim=dim, jnp=jnp
            )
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

        # One final HMC rejuvenation step at lambda = 1.0 after final resampling eliminates
        # ~50% duplicate particles produced by systematic resampling.
        final_mutate_fn: Any | None = None
        if callable(hmc_kernel_fn) and callable(hmc_init_fn) and hasattr(jax, "vmap"):

            @jax.jit
            def _final_mutate(mk: Any, pts: Any, inv_mass_arg: Any, eps_scalar: Any) -> Any:
                p_keys = jax.random.split(mk, pts.shape[0])

                def _one(k: Any, pos: Any) -> Any:
                    st0 = hmc_init_fn(pos, parity_logp)
                    st1, _ = hmc_kernel_fn(k, st0, parity_logp, eps_scalar, inv_mass_arg, n_int)
                    return st1.position

                return jax.vmap(_one)(p_keys, pts)

            final_mutate_fn = _final_mutate

        use_threadpool = int(cpu_cores_pinned) > 1 and n_chains > 1 and hasattr(smc_one_step, "lower")
        jax_exec_mode = (
            "single_cloud"
            if n_chains == 1
            else ("threadpool_clouds" if use_threadpool else "sequential_clouds")
        )
        protocol = _build_protocol(jax_exec_mode, final_rejuv=1 if final_mutate_fn is not None else 0)

        root_key = jax.random.PRNGKey(int(seed))
        chain_keys = (
            [root_key] if n_chains == 1 else list(jax.random.split(root_key, n_chains))
        )

        # AOT-compile `smc_one_step` (and final lambda=1.0 rejuvenation) before starting the
        # sampling clock, matching CmdStan/BridgeStan and the NUTS JAX peers (`jit_s` vs `sample_wall_s`).
        smc_step_fn = smc_one_step
        if hasattr(smc_one_step, "lower"):
            tc0 = time.perf_counter()
            dummy_key, dummy_sk = jax.random.split(chain_keys[0])
            if tempering_mode == "prior_to_posterior":
                assert resolved_sample_prior is not None
                dummy_particles = jnp.asarray(resolved_sample_prior(dummy_key, n_part), dtype=jnp.float64)
                if dummy_particles.shape != (n_part, dim):
                    raise ValueError(
                        f"sample_prior_fn returned shape {dummy_particles.shape}, expected {(n_part, dim)}"
                    )
            else:
                dummy_particles = jnp.zeros((n_part, dim), dtype=jnp.float64)
            dummy_state = init_smc.init(dummy_particles)
            smc_step_fn = smc_one_step.lower(dummy_sk, dummy_state, init_inv_mass, init_step_size).compile()
            if final_mutate_fn is not None and hasattr(final_mutate_fn, "lower"):
                final_mutate_fn = final_mutate_fn.lower(
                    dummy_sk, dummy_particles, init_inv_mass, init_step_size
                ).compile()
            jit_s += time.perf_counter() - tc0

        t0 = time.perf_counter()

        def _run_cloud(chain_idx: int, key: Any) -> tuple[np.ndarray, int]:
            key, k0 = jax.random.split(key)
            cur_step_size = init_step_size
            if tempering_mode == "prior_to_posterior":
                assert resolved_sample_prior is not None
                init_particles = jnp.asarray(resolved_sample_prior(k0, n_part), dtype=jnp.float64)
                if init_particles.shape != (n_part, dim):
                    raise ValueError(
                        f"sample_prior_fn returned shape {init_particles.shape}, expected {(n_part, dim)}"
                    )
                inv_mass = _regularized_inv_mass(
                    init_particles, None, init_inv_mass, dense=dense_mass, dim=dim, jnp=jnp
                )
            else:
                init_particles = prior_scale * jax.random.normal(k0, (n_part, dim), dtype=jnp.float64)
                inv_mass = init_inv_mass
            state = init_smc.init(init_particles)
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
            if final_mutate_fn is not None:
                key, mk = jax.random.split(key)
                mutated = final_mutate_fn(mk, jnp.asarray(particles, dtype=jnp.float64), inv_mass, cur_step_size)
                if hasattr(mutated, "block_until_ready"):
                    mutated.block_until_ready()
                particles = np.asarray(mutated, dtype=np.float64)
            return particles.reshape(n_part, dim), it

        if use_threadpool:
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
        final_rejuv_grads = (n_chains * n_part * (1 + n_int)) if final_mutate_fn is not None else 0
        grad_evals = total_it * n_part * (1 + n_mcmc * n_int) + final_rejuv_grads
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
            jax_device_count=jax_device_count,
            jax_execution_mode=jax_exec_mode,
            tempering_mode=tempering_mode,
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
        return JaxPeerRun(
            sub,
            None,
            parity,
            timing,
            protocol,
            jax_device_count=jax_device_count,
            jax_execution_mode=jax_exec_mode,
            tempering_mode=tempering_mode,
        )


__all__ = [
    "DEFAULT_PRIOR_SCALE",
    "DENSE_MASS_MAX_DIM",
    "PriorLikelihoodSpec",
    "TemperingMode",
    "is_blackjax_available",
    "run_blackjax_smc",
]
