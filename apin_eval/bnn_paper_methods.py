"""The samplers that the two BNN papers propose or compare with, at the settings that they report.

- `wiese_nuts`: NumPyro NUTS, 1,024 warmup steps, then one draw from each of 1,274 chains (Wiese et al. 2023, Sections 4.2 and
  5.1, Supplement C.2). Their proposal.
- `wiese_single_chain`: the same sampler, 1,274 draws from one chain. Their MCMC comparison.
- `izmailov_hmc`: full-batch HMC with trajectory length `pi sd / 2` for prior standard deviation `sd`, step size 1e-5, one
  chain, 10 iterations of burn-in and 90 that count (Izmailov et al. 2021, Section 4.1, Table 5). Their reference.
- `map_ensemble`: ten modes from random starts, the deep ensemble of both papers. We run L-BFGS to convergence, which finds
  higher modes than their RMSProp and SGD schedules, so this is the stronger baseline.

Written from the papers. A method with a suffix, such as `wiese_nuts:128`, runs that many chains (or iterations of HMC) and
is then not at the paper's setting. All work in the coordinates of the target, without the salt of a bundle.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from .bnn_suite import MlpRegressionPosterior, bnn_jax_lp_u

WARMUP, CHAINS = 1024, 1274
HMC_STEP, HMC_BURN_IN, HMC_ITERATIONS = 1e-5, 10, 90
ENSEMBLE_SIZE = 10


def _configure_xla_single_thread(env: dict[str, str] | None = None) -> str:
    """Prevent XLA's multi-threaded Eigen pool from oversubscribing concurrent chain threads.

    Must be called before `import jax` takes effect. Preserves any user-supplied flags.
    """
    target_env = os.environ if env is None else env
    existing = target_env.get("XLA_FLAGS", "").strip()
    tokens = existing.split() if existing else []
    required = [
        "--xla_cpu_multi_thread_eigen=false",
        "intra_op_parallelism_threads=1",
    ]
    for flag in required:
        key = flag.split("=", 1)[0]
        if not any(t == flag or t.startswith(f"{key}=") for t in tokens):
            tokens.append(flag)
    updated = " ".join(tokens)
    target_env["XLA_FLAGS"] = updated
    return updated


def _jax_target(t: MlpRegressionPosterior) -> tuple[Any, Callable[[Any], Any]]:
    _configure_xla_single_thread()
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax, bnn_jax_lp_u(t.case_id, t.export_data(), jax.numpy)


def _nuts(t: MlpRegressionPosterior, seed: int, chains: int, draws: int, threads: int) -> tuple[np.ndarray, int]:
    """One compiled chain at a time per thread. Vectorized chains would all wait for the deepest tree of every step."""
    jax, lp = _jax_target(t)
    jnp, lax = jax.numpy, jax.lax
    from numpyro.infer.hmc import hmc

    init_kernel, sample_kernel = hmc(potential_fn=lambda u: -lp(u), algo="NUTS")

    @jax.jit
    def chain(key: Any, start: Any) -> tuple[Any, Any]:
        def step(i: Any, carry: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
            state, kept, evals = carry
            state = sample_kernel(state)
            # Draws of the warmup fall on the first row, which the first one that counts overwrites.
            return state, kept.at[jnp.maximum(i - WARMUP, 0)].set(state.z), evals + state.num_steps

        state = init_kernel(start, num_warmup=WARMUP, rng_key=key)
        _, kept, evals = lax.fori_loop(0, WARMUP + draws, step, (state, jnp.zeros((draws, t.dim)), 0))
        return kept, evals

    key, start = jax.random.split(jax.random.PRNGKey(seed))
    # NumPyro's default starting points.
    init = jax.random.uniform(start, (chains, t.dim), minval=-2.0, maxval=2.0, dtype=np.float64)
    keys = jax.random.split(key, chains)
    chain.lower(keys[0], init[0]).compile()
    with ThreadPoolExecutor(threads) as pool:
        out = list(pool.map(lambda c: jax.device_get(chain(keys[c], init[c])), range(chains)))
    return np.stack([kept for kept, _ in out]), int(sum(evals for _, evals in out))


def _hmc(t: MlpRegressionPosterior, seed: int, iterations: int, _threads: int) -> tuple[np.ndarray, int]:
    jax, lp = _jax_target(t)
    jnp, lax = jax.numpy, jax.lax
    sd = math.sqrt(t.arch.prior_var)
    steps = round(math.pi * sd / 2.0 / HMC_STEP)
    grad = jax.grad(lp)

    @jax.jit
    def iterate(u: Any, key: Any) -> tuple[Any, Any]:
        k_momentum, k_accept = jax.random.split(key)
        p = jax.random.normal(k_momentum, u.shape, dtype=u.dtype)

        def leapfrog(_: int, state: tuple[Any, Any]) -> tuple[Any, Any]:
            x, m = state
            x = x + HMC_STEP * m
            return x, m + HMC_STEP * grad(x)

        x, m = lax.fori_loop(0, steps, leapfrog, (u, p + 0.5 * HMC_STEP * grad(u)))
        m = m - 0.5 * HMC_STEP * grad(x)
        log_ratio = lp(x) - lp(u) - 0.5 * (m @ m - p @ p)
        accept = jnp.log(jax.random.uniform(k_accept)) < log_ratio
        return jnp.where(accept, x, u), accept

    key, start = jax.random.split(jax.random.PRNGKey(seed))
    u = sd * jax.random.normal(start, (t.dim,), dtype=np.float64)
    draws = []
    for i, k in enumerate(jax.random.split(key, HMC_BURN_IN + iterations)):
        u, _ = iterate(u, k)
        if i >= HMC_BURN_IN:
            draws.append(np.asarray(u))
    return np.stack(draws)[None], (HMC_BURN_IN + iterations) * (steps + 2)


def _map_ensemble(t: MlpRegressionPosterior, seed: int, members: int, _threads: int) -> tuple[np.ndarray, int]:
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    evals = 0

    def objective(u: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal evals
        evals += 1
        lp, grad = t.log_density_gradient(u)
        return -lp, -grad

    fits = []
    for _ in range(members):
        start = rng.normal(size=t.dim) * math.sqrt(t.arch.prior_var)
        fits.append(minimize(objective, start, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 10000}).x)
    return np.stack(fits)[:, None], evals


# Name -> (size at the paper's setting, sampler for a seed, size and thread count, returning weights `(C, N, D)` and gradient evaluations).
_METHODS: dict[str, tuple[int, Callable[[MlpRegressionPosterior, int, int, int], tuple[np.ndarray, int]]]] = {
    "wiese_nuts": (CHAINS, lambda t, seed, size, threads: _nuts(t, seed, size, 1, threads)),
    "wiese_single_chain": (CHAINS, lambda t, seed, size, threads: _nuts(t, seed, 1, size, threads)),
    "izmailov_hmc": (HMC_ITERATIONS, _hmc),
    "map_ensemble": (ENSEMBLE_SIZE, _map_ensemble),
}
PAPER_METHODS: tuple[str, ...] = tuple(_METHODS)


def is_paper_method(method: str) -> bool:
    return method.partition(":")[0] in _METHODS


def run_paper_method(t: MlpRegressionPosterior, method: str, seed: int, threads: int = 1) -> dict[str, Any]:
    """`draws` `(C, N, D)`, `evals`, `wall_seconds` and whether this is the paper's setting."""
    name, _, suffix = method.partition(":")
    paper_size, sampler = _METHODS[name]
    size = int(suffix) if suffix else paper_size
    start = time.perf_counter()
    draws, evals = sampler(t, seed, size, threads)
    return {"draws": draws, "evals": evals, "wall_seconds": time.perf_counter() - start, "paper_setting": size == paper_size}
