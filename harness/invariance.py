"""Slice 4 exact-draw invariance suite, dispersed-start mixing, Gandy-Scott ranks,
simulation-calibrated omnibus thresholds, adapt-billed empirical efficiency, and MDB calibration.

Implements Council Rulings B2, B3, and D3:
  - Runs file-path submissions in isolated out-of-process brokered workers (`harness.ipc`)
    so `adapt()` and `transition()` never share globals and cannot introspect `Counter` or
    `AnalyticTarget.exact_draws()`.
  - Samples exact joint starts `(position, aux) ~ (prod_w pi^{beta_w}) ⊗ aux_law` and tests:
      * every cold walker's unrotated latent functionals,
      * declared `aux_spec` marginal stationarity and `aux`-position independence,
      * inter-walker independence across all walker pairs (rank correlation),
      * Gandy-Scott exact-draw rank uniformity (location + spread, including hot walkers),
      * simulation-calibrated omnibus threshold against exact draws (prevents rare-indicator
        over-rejection such as Neal's funnel neck `v < -6` at small batch sizes).
  - Always pairs exact-draw invariance with a dedicated dispersed-start mixing pass of
    `dispersed_steps` transitions that verifies late-step latent displacement
    (`s >= dispersed_steps // 2`, killing step-0-nudge and identity kernels).
  - Measures efficiency on the exact-start chains as the ESS they gained (`ess_gain`) per
    unit cost, with `adapt_counter` billed into `cost_per_chain`. A chain that does not move
    gains nothing, so it scores 0 however cheap it is.
  - Supports a calibrated Minimum-Detectable-Bias (MDB) power-curve check (`calibrate_mdb`).
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtri
from scipy.stats import rankdata

from . import ipc, judge, logdensity
from .logdensity import Budget, Chain, Counter, _resolve_submission, canonical_digest, normalize_aux_spec, normalize_chain
from .shapes import AnalyticTarget


def sample_aux(aux_spec: dict, walkers: int, dim: int, is_1d: bool, rng: np.random.Generator) -> Any:
    """Draw an exact independent sample from the stationary aux law declared in aux_spec."""
    spec = normalize_aux_spec(aux_spec)
    kind = spec["kind"]
    if kind == "none":
        return None
    if kind == "normal":
        shape = (dim,) if is_1d else (walkers, dim)
        mean = np.asarray(spec.get("mean", 0.0), dtype=float)
        if "diag" in spec:
            sd = np.sqrt(np.asarray(spec["diag"], dtype=float))
            return mean + rng.standard_normal(shape) * sd
        if "cov" in spec:
            cov = np.asarray(spec["cov"], dtype=float)
            chol = np.linalg.cholesky(cov)
            z = rng.standard_normal(shape)
            return mean + (z @ chol.T)
        return mean + rng.standard_normal(shape)
    if kind == "unit_sphere":
        d = int(spec.get("dim", dim))
        shape = (d,) if is_1d else (walkers, d)
        z = rng.standard_normal(shape)
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return z / norms
    if kind == "uniform_discrete":
        k = int(spec["k"])
        return int(rng.integers(0, k))
    if kind == "product":
        return tuple(sample_aux(sub, walkers, dim, is_1d, rng) for sub in spec["parts"])
    raise ValueError(f"unsupported aux_spec kind {kind!r}")


def _sample_aux_batch(aux_spec: dict, n_batches: int, n_chains: int, walkers: int, dim: int,
                      is_1d: bool, rng: np.random.Generator) -> Any:
    """Vectorized batch sampler of shape `(n_batches, n_chains, ...)` for null calibration."""
    spec = normalize_aux_spec(aux_spec)
    kind = spec["kind"]
    if kind == "none":
        return None
    if kind == "normal":
        shape = (n_batches, n_chains, dim) if is_1d else (n_batches, n_chains, walkers, dim)
        mean = np.asarray(spec.get("mean", 0.0), dtype=float)
        if "diag" in spec:
            sd = np.sqrt(np.asarray(spec["diag"], dtype=float))
            return mean + rng.standard_normal(shape) * sd
        if "cov" in spec:
            cov = np.asarray(spec["cov"], dtype=float)
            chol = np.linalg.cholesky(cov)
            z = rng.standard_normal(shape)
            return mean + (z @ chol.T)
        return mean + rng.standard_normal(shape)
    if kind == "unit_sphere":
        d = int(spec.get("dim", dim))
        shape = (n_batches, n_chains, d) if is_1d else (n_batches, n_chains, walkers, d)
        z = rng.standard_normal(shape)
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return z / norms
    if kind == "uniform_discrete":
        k = int(spec["k"])
        return rng.integers(0, k, size=(n_batches, n_chains))
    if kind == "product":
        return tuple(_sample_aux_batch(sub, n_batches, n_chains, walkers, dim, is_1d, rng) for sub in spec["parts"])
    raise ValueError(f"unsupported aux_spec kind {kind!r}")


def _aux_functionals_and_truth(
    aux_spec: dict,
    aux_arr: Any,
    z_ref: np.ndarray,
    dim: int,
    is_1d: bool,
    prefix: str = "aux_",
) -> tuple[dict[str, np.ndarray], dict[str, tuple[float, float]]]:
    """Compute standardized functionals and exact (mean, sd) truth for `aux` arrays.

    Works for both single-run shape `(n_chains, ...)` and batched null shape `(n_null, n_chains, ...)`.
    `z_ref` has shape `(..., n_chains)` with exact mean 0 and sd 1 from the primary cold walker.
    """
    spec = normalize_aux_spec(aux_spec)
    kind = spec["kind"]
    funcs: dict[str, np.ndarray] = {}
    truth: dict[str, tuple[float, float]] = {}
    if kind == "none":
        return funcs, truth
    if kind == "uniform_discrete":
        k = int(spec["k"])
        vals = np.asarray(aux_arr, dtype=int)
        p = 1.0 / k
        sd_p = math.sqrt(p * (1.0 - p))
        for j in range(k):
            name = f"{prefix}bin_{j}"
            funcs[name] = (vals == j).astype(float)
            truth[name] = (p, sd_p)
        ind0 = ((vals == 0).astype(float) - p) / sd_p
        funcs[f"{prefix}indep"] = ind0 * z_ref
        truth[f"{prefix}indep"] = (0.0, 1.0)
        return funcs, truth
    if kind == "normal":
        arr = np.asarray(aux_arr, dtype=float)
        a = arr if is_1d else arr[..., 0, :]
        mean = np.asarray(spec.get("mean", 0.0), dtype=float)
        diff = a - mean
        if "diag" in spec:
            u = diff / np.sqrt(np.asarray(spec["diag"], dtype=float))
        elif "cov" in spec:
            chol = np.linalg.cholesky(np.asarray(spec["cov"], dtype=float))
            flat = diff.reshape(-1, dim)
            u = solve_triangular(chol, flat.T, lower=True).T.reshape(diff.shape)
        else:
            u = diff
        funcs[f"{prefix}u0"] = u[..., 0]
        truth[f"{prefix}u0"] = (0.0, 1.0)
        if dim > 1:
            funcs[f"{prefix}u_last"] = u[..., -1]
            truth[f"{prefix}u_last"] = (0.0, 1.0)
        funcs[f"{prefix}rad_sq"] = np.mean(u ** 2, axis=-1)
        truth[f"{prefix}rad_sq"] = (1.0, math.sqrt(2.0 / dim))
        funcs[f"{prefix}indep"] = u[..., 0] * z_ref
        truth[f"{prefix}indep"] = (0.0, 1.0)
        return funcs, truth
    if kind == "unit_sphere":
        d = int(spec.get("dim", dim))
        arr = np.asarray(aux_arr, dtype=float)
        a = arr if is_1d else arr[..., 0, :]
        sd0 = 1.0 / math.sqrt(d)
        funcs[f"{prefix}s0"] = a[..., 0]
        truth[f"{prefix}s0"] = (0.0, sd0)
        funcs[f"{prefix}s_last"] = a[..., -1]
        truth[f"{prefix}s_last"] = (0.0, sd0)
        sd_sq = math.sqrt(2.0 * (d - 1.0) / (d * d * (d + 2.0)))
        funcs[f"{prefix}s0_sq"] = a[..., 0] ** 2
        truth[f"{prefix}s0_sq"] = (1.0 / d, sd_sq)
        funcs[f"{prefix}indep"] = (a[..., 0] / sd0) * z_ref
        truth[f"{prefix}indep"] = (0.0, 1.0)
        return funcs, truth
    if kind == "product":
        for i, sub in enumerate(spec["parts"]):
            sub_arr = aux_arr[i] if isinstance(aux_arr, tuple) else [item[i] for item in aux_arr]
            sf, st = _aux_functionals_and_truth(sub, sub_arr, z_ref, dim, is_1d, prefix=f"{prefix}p{i}_")
            funcs.update(sf)
            truth.update(st)
        return funcs, truth
    raise ValueError(f"unsupported aux_spec kind {kind!r}")


def _stack_aux_list(aux_spec: dict, aux_list: list[Any]) -> Any:
    """Convert a list of per-chain aux values into array/tuple structure matching `_aux_functionals_and_truth`."""
    spec = normalize_aux_spec(aux_spec)
    kind = spec["kind"]
    if kind == "none":
        return None
    if kind == "product":
        return tuple(
            _stack_aux_list(sub, [item[i] for item in aux_list])
            for i, sub in enumerate(spec["parts"])
        )
    return np.asarray(aux_list)


def _spearman_z(x: np.ndarray, y: np.ndarray) -> float:
    """Standardized Spearman rank correlation |r_s| * sqrt(n - 1) under independence."""
    n = len(x)
    if n < 3:
        return 0.0
    rx = rankdata(x).astype(float)
    ry = rankdata(y).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(rx @ rx) * float(ry @ ry))
    if denom <= 0.0:
        return 0.0
    r_s = float(rx @ ry) / denom
    return abs(r_s) * math.sqrt(n - 1.0)


@dataclass
class InvarianceResult:
    target: str
    rotated: bool
    passed: bool
    invariance_ok: bool
    mixing_ok: bool
    max_z: float
    z_threshold: float
    b2_max: float
    empirical_efficiency: float  # ess_gain / cost_per_chain, from the exact-start chains
    mean_movement_sd: float  # mean late-step latent displacement (kills identity/step-0-nudge kernels)
    cost_total: float
    overhead_ratio: float
    reason: str = ""
    adapt_cost: float = 0.0
    transition_cost: float = 0.0
    cost_per_chain: float = 0.0
    aux_ok: bool = True
    rank_ok: bool = True
    ess_gain: float = 0.0  # min over the scored functionals of the ESS gained per exact-start chain
    adapt_cost_amortized: float = 0.0
    horizon_steps: int = 500
    short_horizon_eff: float = 0.0   # H_short = 150 (rewards genuinely fast warmup)
    long_horizon_eff: float = 0.0    # H_long = 1000 (rewards steady-state sampling)
    dual_horizon_eff: float = 0.0    # geom mean of short & long horizon efficiencies


def _omnibus_threshold(n_funcs: int, alpha: float) -> float:
    """Bonferroni/Sidak normal threshold for max_{j=1..m} |z_j| at level alpha."""
    p_each = 1.0 - (1.0 - alpha) ** (1.0 / max(n_funcs, 1))
    return float(-ndtri(p_each / 2.0))


_CALIBRATION_CACHE: dict[tuple, float] = {}
# Largest number of values in one array of null replicates (32 MB of float64).
NULL_CHUNK_ELEMENTS = 4_000_000


def calibrated_omnibus_threshold(
    target: AnalyticTarget,
    aux_spec: dict,
    walkers: int,
    is_1d: bool,
    cold_idx: list[int],
    n_chains: int,
    alpha: float,
    *,
    n_null: int = 4000,
) -> float:
    """Calibrate the omnibus max-|z| cutoff empirically against exact draws at `(n_chains, alpha)`.

    Eliminates finite-sample normal-approximation over-rejection on skewed / rare-indicator
    functionals (such as Neal's funnel `neck_v_lt_m6` at n=64) while staying at least as
    strict as the analytical Sidak threshold on Gaussian functionals.
    """
    spec = normalize_aux_spec(aux_spec)
    key = (
        target.params_key(),
        canonical_digest(spec),
        int(walkers),
        bool(is_1d),
        len(cold_idx),
        int(n_chains),
        round(float(alpha), 8),
        int(n_null),
    )
    cached = _CALIBRATION_CACHE.get(key)
    if cached is not None:
        return cached

    seed_bytes = hashlib.sha256(repr(key).encode("utf-8")).digest()
    null_seed = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(null_seed)

    truth_base = target.exact_truth()
    first_fn_name = next(iter(truth_base))
    first_mu, first_sd = truth_base[first_fn_name]

    max_z_null = np.zeros(n_null, dtype=float)
    n_total_funcs = 0

    # The null replicates are drawn in chunks of at most NULL_CHUNK_ELEMENTS numbers per array,
    # sized from the widest array of a replicate: the latent draw of a cold walker or the aux
    # state of all walkers. In one piece, 4,000 replicates of 192 chains of a 20-walker sampler
    # in 20 dimensions need 2.3 GiB per array, more than a benchmark verifier has.
    width = max(target.dim, _aux_width(spec, walkers, target.dim, is_1d))
    chunk = max(1, min(n_null, NULL_CHUNK_ELEMENTS // max(1, n_chains * width)))
    for lo in range(0, n_null, chunk):
        m = min(chunk, n_null - lo)
        part = np.zeros(m, dtype=float)
        count = 0

        # Cold walker latent functionals
        z_ref_primary = None
        for idx_pos in range(len(cold_idx)):
            z_all = target._latent_exact_draws(m * n_chains, rng).reshape(m, n_chains, target.dim)
            funcs = target.latent_functionals(z_all)
            if idx_pos == 0:
                z_ref_primary = (funcs[first_fn_name] - first_mu) / max(first_sd, 1e-12)
            for name, (mu_true, sd_true) in truth_base.items():
                se = sd_true / math.sqrt(n_chains)
                if se > 0.0:
                    means = funcs[name].mean(axis=1)
                    part = np.maximum(part, np.abs(means - mu_true) / se)
                count += 1

        # Auxiliary state functionals & aux-position independence
        if spec["kind"] != "none":
            aux_batch = _sample_aux_batch(spec, m, n_chains, walkers, target.dim, is_1d, rng)
            aux_funcs, aux_truth = _aux_functionals_and_truth(spec, aux_batch, z_ref_primary, target.dim, is_1d)
            for name, (mu_true, sd_true) in aux_truth.items():
                se = sd_true / math.sqrt(n_chains)
                if se > 0.0:
                    means = aux_funcs[name].mean(axis=1)
                    part = np.maximum(part, np.abs(means - mu_true) / se)
                count += 1

        max_z_null[lo:lo + m] = part
        n_total_funcs = count  # the same in every chunk

    # Inter-walker independence null (for walkers > 1)
    if walkers > 1:
        for _ in range(walkers - 1):
            # Under independence, Spearman rank correlation * sqrt(n - 1) is asymptotically N(0, 1)
            # Simulate exact rank correlation of independent uniform draws
            u1 = rng.random((n_null, n_chains))
            u2 = rng.random((n_null, n_chains))
            r1 = np.argsort(np.argsort(u1, axis=1), axis=1).astype(float)
            r2 = np.argsort(np.argsort(u2, axis=1), axis=1).astype(float)
            r1 -= r1.mean(axis=1, keepdims=True)
            r2 -= r2.mean(axis=1, keepdims=True)
            denom = np.sqrt(np.sum(r1 * r1, axis=1) * np.sum(r2 * r2, axis=1))
            r_s = np.where(denom > 0.0, np.sum(r1 * r2, axis=1) / denom, 0.0)
            max_z_null = np.maximum(max_z_null, np.abs(r_s) * math.sqrt(max(1.0, n_chains - 1.0)))
            n_total_funcs += 1

    sidak = _omnibus_threshold(n_total_funcs, alpha)
    emp_q = float(np.quantile(max_z_null, 1.0 - alpha))
    thresh = max(sidak, emp_q)
    _CALIBRATION_CACHE[key] = thresh
    return thresh


_RANK_THRESH_CACHE: dict[tuple[int, int, int, float, int], float] = {}


def _calibrated_rank_threshold(n_chains: int, n_ranks: int, n_checks: int, alpha: float,
                               *, n_null: int = 4000) -> float:
    """Finite-sample calibrated max-|z| cutoff for discrete-uniform Gandy-Scott rank tests."""
    key = (int(n_chains), int(n_ranks), int(n_checks), round(float(alpha), 8), int(n_null))
    cached = _RANK_THRESH_CACHE.get(key)
    if cached is not None:
        return cached
    m_bins = n_ranks + 1
    var_u = (m_bins * m_bins - 1.0) / (12.0 * m_bins * m_bins)
    sd_mean_u = math.sqrt(var_u / n_chains)
    grid = (np.arange(m_bins) + 0.5) / m_bins
    abs_dev = np.abs(grid - 0.5)
    mu_abs = float(np.mean(abs_dev))
    sd_abs = math.sqrt(float(np.var(abs_dev)) / n_chains)

    seed_bytes = hashlib.sha256(repr(("rank_null", key)).encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    n_pairs = max(1, (n_checks + 1) // 2)
    max_z = np.zeros(n_null, dtype=float)
    for _ in range(n_pairs):
        u = (rng.integers(0, m_bins, size=(n_null, n_chains)) + 0.5) / m_bins
        z_loc = np.abs(np.mean(u, axis=1) - 0.5) / sd_mean_u
        z_spr = np.abs(np.mean(np.abs(u - 0.5), axis=1) - mu_abs) / sd_abs
        max_z = np.maximum(max_z, np.maximum(z_loc, z_spr))
    emp = float(np.quantile(max_z, 1.0 - alpha))
    thresh = max(_omnibus_threshold(n_checks, alpha), emp)
    _RANK_THRESH_CACHE[key] = thresh
    return thresh


def _gandy_scott_rank_check(
    target: AnalyticTarget,
    final_pos: np.ndarray,
    betas: np.ndarray,
    cold_idx: list[int],
    alpha: float,
    rng: np.random.Generator,
    n_ranks: int = 19,
) -> tuple[bool, str]:
    """Non-parametric exact-draw rank uniformity check (Gandy-Scott / SBC style).

    Ranks each chain's endpoint functional against `n_ranks` fresh independent exact draws.
    Under exact invariance, normalized ranks u = (rank + 0.5) / (n_ranks + 1) follow exact
    Discrete Uniform on `n_ranks + 1` points — testing BOTH location (mean u) and spread
    (mean |u - 0.5|) with zero normal-tail assumptions, including hot walkers (beta < 1).
    """
    n_chains = final_pos.shape[0]
    m_bins = n_ranks + 1
    # Exact variance of U ~ DiscreteUniform({0.5/m, 1.5/m, ..., (m-0.5)/m})
    var_u = (m_bins * m_bins - 1.0) / (12.0 * m_bins * m_bins)
    sd_mean_u = math.sqrt(var_u / n_chains)
    # Exact mean & variance of |U - 0.5| on the m_bins grid
    grid = (np.arange(m_bins) + 0.5) / m_bins
    abs_dev = np.abs(grid - 0.5)
    mu_abs = float(np.mean(abs_dev))
    sd_abs = math.sqrt(float(np.var(abs_dev)) / n_chains)

    checks: list[tuple[str, float]] = []

    # 1. Cold walkers: check continuous latent functionals
    truth = target.exact_truth()
    ref_z = target._latent_exact_draws(n_chains * n_ranks, rng).reshape(n_chains, n_ranks, target.dim)
    ref_funcs = target.latent_functionals(ref_z)

    for idx_pos, w in enumerate(cold_idx):
        prefix = "" if len(cold_idx) == 1 else f"w{w}_"
        z_end = target.to_latent(final_pos[:, w, :])
        funcs = target.latent_functionals(z_end)
        for name in truth:
            vals = funcs[name]
            ref_v = ref_funcs[name]
            # Skip binary indicators (already tested by calibrated omnibus exact count)
            if len(np.unique(ref_v)) <= 2:
                continue
            less = np.sum(ref_v < vals[:, None], axis=1)
            eq = np.sum(ref_v == vals[:, None], axis=1)
            ranks = less + np.where(eq > 0, rng.integers(0, np.maximum(1, eq + 1)), 0)
            u = (ranks + 0.5) / m_bins
            z_loc = abs(float(np.mean(u)) - 0.5) / sd_mean_u
            z_spr = abs(float(np.mean(np.abs(u - 0.5))) - mu_abs) / sd_abs
            checks.append((f"{prefix}{name}:rank_loc", z_loc))
            checks.append((f"{prefix}{name}:rank_spread", z_spr))

    # 2. Hot walkers (beta < 1.0): check marginal stationarity along latent z[0]
    for w, b in enumerate(betas.tolist()):
        if b == 1.0:
            continue
        try:
            ref_hot = target.exact_tempered_draws(n_chains * n_ranks, b, rng).reshape(n_chains, n_ranks, target.dim)
        except NotImplementedError:
            continue
        z_hot = target.to_latent(final_pos[:, w, :])[:, 0]
        ref_z0 = target.to_latent(ref_hot)[..., 0]
        less = np.sum(ref_z0 < z_hot[:, None], axis=1)
        eq = np.sum(ref_z0 == z_hot[:, None], axis=1)
        ranks = less + np.where(eq > 0, rng.integers(0, np.maximum(1, eq + 1)), 0)
        u = (ranks + 0.5) / m_bins
        z_loc = abs(float(np.mean(u)) - 0.5) / sd_mean_u
        z_spr = abs(float(np.mean(np.abs(u - 0.5))) - mu_abs) / sd_abs
        checks.append((f"hot_w{w}:rank_loc", z_loc))
        checks.append((f"hot_w{w}:rank_spread", z_spr))

    if not checks:
        return True, ""
    thresh = _calibrated_rank_threshold(n_chains, n_ranks, len(checks), alpha)
    worst_name, worst_z = max(checks, key=lambda kv: kv[1])
    if worst_z > thresh:
        return False, f"rank test rejected on {worst_name}: |z|={worst_z:.2f} > {thresh:.2f}"
    return True, ""


def _counter_cost(counter: Counter, r_grad: float) -> float:
    return float(counter.density + r_grad * counter.gradient + r_grad * counter.hvp_calls + r_grad * counter.hess_calls)


def ess_gain(err: np.ndarray) -> float:
    """ESS that chains started from exact draws gained on one functional: W / B.

    `err[c, s]` is the functional minus its exact mean after step `s` of chain `c`. W is the mean
    within-chain variance of `err` and B the mean square of the chain means. An invariant kernel
    keeps every draw an exact draw, so E[W] + E[B] = Var_pi(f) and W / B estimates
    Var_pi(f) / MSE(chain mean) - 1: the ESS of one chain's mean, less the one draw its start
    already was. k independent draws gain k - 1. A chain that never moves has W = 0 and gains
    nothing, and a lazy chain gains in proportion to the steps it takes, so neither can raise
    its efficiency by being cheap. Both terms come from the same chains: the ratio is exact at 0
    and stays stable for slow chains, where Var_pi(f) / B - 1 would be noise around 0. The gain
    is capped at k, the number of draws, so chains whose errors cancel cannot gain without bound.
    """
    err = np.asarray(err, dtype=float)
    if err.ndim != 2 or err.shape[1] < 2 or not np.all(np.isfinite(err)) or float(np.max(np.abs(err))) > 1e150:
        return 0.0
    k = float(err.shape[1])
    # Centred on the first draw, so rounding cannot give a frozen chain a variance.
    within = float(np.mean(np.var(err - err[:, :1], axis=1)))
    between = float(np.mean(np.mean(err, axis=1) ** 2))
    if within <= 0.0:
        return 0.0
    return min(k, within / between) if between > 0.0 else k


# Wall limit of adapt() and, per 48 x 16 exact-start or 24 x 16 dispersed transitions, of a phase.
PHASE_SECONDS = 300.0


def stream_key(*parts: int) -> list[int]:
    """The seed of a random stream handed to submission code, as four 32-bit words.

    A numpy Generator shows the entropy it was seeded with (`bit_generator.seed_seq.entropy`).
    Seeded with `[seed, phase, chain, step]`, it would tell a submission which chain and step it
    is in and the evaluation seed, and with those the step at which each chain is read. The
    words are a hash of the parts, so the stream is the same for the same parts and does not
    show them. A hash can still be searched: with a seed of few bits a submission could try
    every seed. The hidden verifier seeds therefore have 128 random bits (harbor/verify.py). On
    the public seeds nothing is hidden from a sampler, and RULINGS.md R-003 bans using it. Both
    execution paths seed from this."""
    digest = hashlib.sha256(repr(tuple(int(x) for x in parts)).encode("utf-8")).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]


def _aux_width(aux_spec: dict, walkers: int, dim: int, is_1d: bool) -> int:
    """Numbers per chain in one null draw of an aux state (`_sample_aux_batch`), for sizing chunks."""
    spec = normalize_aux_spec(aux_spec)
    kind = spec["kind"]
    if kind == "none":
        return 0
    if kind == "uniform_discrete":
        return int(spec["k"])  # its functionals hold one indicator array per value
    if kind == "product":
        return sum(_aux_width(sub, walkers, dim, is_1d) for sub in spec["parts"])
    d = int(spec.get("dim", dim)) if kind == "unit_sphere" else int(dim)
    return d * (1 if is_1d else int(walkers))


def _within_limits(counter: Counter) -> None:
    """Raise when a phase is past its wall limit. A Counter looks at the clock only when the
    sampler calls the oracle, so a transition that ends over the limit, or one that never calls
    the oracle, is caught here, after every transition."""
    if not counter.exceeded and logdensity._now() - counter.t0 > counter.max_seconds:
        counter.exceeded = f"more than {counter.max_seconds} s"
    if counter.exceeded:
        raise logdensity.BudgetExceeded(counter.exceeded)


def early_read_steps(n_chains: int, k_steps: int, rng: np.random.Generator) -> list[int]:
    """The step after which the earlier stationarity read takes each chain: its 0-based index,
    always the end of an odd number of steps and never the last step. Empty when `k_steps` has
    no such step.

    The reads are stratified with a random offset: chain c takes the odd step at position
    floor((c + u_c) * m / n_chains) of the m odd steps, u_c uniform on [0, 1) from `rng`. The
    chains cover the whole chain length evenly whatever m is, and no step is excluded. Taking
    the odd steps in turn (c mod m) would stop at step 2 * n_chains - 1 once m exceeds n_chains:
    48 chains of 256 steps would never be read past step 95. Taking the middle of each stratum
    would read only a few phases of any short cycle (3 of the 8 odd phases of a 16-step cycle
    for 48 chains of 256 steps), and a kernel that is off target at the other phases would
    pass."""
    odd_steps = list(range(0, k_steps - 1, 2))
    if not odd_steps:
        return []
    m = len(odd_steps)
    u = rng.random(n_chains)
    return [odd_steps[min(m - 1, int((c + u[c]) * m / n_chains))] for c in range(n_chains)]


def check_target_invariance(
    target: AnalyticTarget,
    submission: Path | str | tuple[Callable, Callable],
    *,
    seed: int = 1,
    n_chains: int = 64,
    k_steps: int = 25,
    adapt_draws: int = 150,
    alpha: float = 0.001,
    min_movement_sd: float = 1e-3,
    r_grad: float = 2.0,
    capabilities: set[str] | None = None,
    lane: str | None = None,
    isolated: bool = True,
    n_dispersed: int | None = None,
    check_ranks: bool = True,
    horizon_steps: int = 500,
    dispersed_steps: int | None = None,
    adapt_seed: int | None = None,
) -> InvarianceResult:
    """Run adapt() once, freeze tuning, then run:
      1. Exact-draw joint invariance: `n_chains` independent starts drawn from
         `(prod_w pi^{beta_w}) ⊗ aux_law`, evolved `k_steps`; test calibrated omnibus max-|z|
         across all cold walkers, declared `aux_spec` marginals & independence, inter-walker
         independence, and Gandy-Scott exact-draw rank uniformity. The tests run twice, each
         at half of `alpha`: on the states after the last step, and on the states after an
         odd earlier step (`early_step`, spread over all odd steps of the chain).
      2. Dispersed-start mixing: `n_dispersed` independent starts from
         `target.dispersed_starts()`, run for `dispersed_steps` transitions (default: `k_steps`),
         verifying late-step movement (`s >= dispersed_steps // 2`). This phase is a gate only.
      3. Efficiency: `min_f ess_gain(f) / cost_per_chain` over `target.efficiency_errors()` on
         the exact-start chains of step 1, with `adapt_counter` billed.

    `seed` sets the exact starts, the dispersed starts and every transition's random numbers.
    adapt() draws from a stream of its own, keyed by `adapt_seed` (default: `seed`). A caller
    that passes the `adapt_seed` of an earlier call gets the same tuning on new chains
    (harness/grade.py::confirm_targets).
    """
    use_ipc = isolated and isinstance(submission, (str, Path))
    rng = np.random.default_rng(seed)
    # adapt() has its own stream. Seeded like `rng`, its first draws would be the numbers that
    # also make the exact starts.
    adapt_key = stream_key(seed if adapt_seed is None else adapt_seed, 101)
    n_disp = int(n_dispersed if n_dispersed is not None else max(24, n_chains // 2))
    disp_steps = int(k_steps if dispersed_steps is None else dispersed_steps)
    # The wall limits were sized for 48 x 16 exact-start and 24 x 16 dispersed transitions. Each
    # phase keeps that allowance per transition when it runs more of them.
    inv_seconds = PHASE_SECONDS * max(1.0, n_chains * k_steps / (48 * 16))
    disp_seconds = PHASE_SECONDS * max(1.0, n_disp * disp_steps / (24 * 16))

    # 1. Adapt once and freeze tuning
    adapt_counter = Counter(target, max_evaluations=10**7, max_seconds=PHASE_SECONDS, capabilities=capabilities)
    adapt_budget = Budget(1, adapt_draws, 10**7, PHASE_SECONDS)
    t_adapt0 = logdensity._now()
    if use_ipc:
        try:
            tuning, pos0_2d, aux0, is_1d, betas, aux_spec, tuning_sha = ipc.run_isolated_adapt(
                adapt_counter, Path(submission), adapt_budget, seed, lane=lane, seed_seq=adapt_key,
            )
            walkers = pos0_2d.shape[0]
        except Exception as e:
            return InvarianceResult(
                target.family, target.rotated, False, False, False, math.inf, 0.0,
                math.inf, 0.0, 0.0, 0.0, 0.0, f"adapt() failed: {e}",
            )
    else:
        if isinstance(submission, (str, Path)):
            adapt_fn, transition_fn = judge.resolve_lane_submission(Path(submission), lane)
        else:
            adapt_fn, transition_fn = _resolve_submission(submission)
        try:
            raw = adapt_fn(adapt_counter.oracle(), adapt_budget, np.random.default_rng(adapt_key))
        except Exception as e:
            return InvarianceResult(
                target.family, target.rotated, False, False, False, math.inf, 0.0,
                math.inf, 0.0, 0.0, 0.0, 0.0, f"adapt() raised: {e}",
            )
        if not isinstance(raw, tuple) or len(raw) != 4:
            return InvarianceResult(
                target.family, target.rotated, False, False, False, math.inf, 0.0,
                math.inf, 0.0, 0.0, 0.0, 0.0, "adapt() did not return 4-tuple",
            )
        tuning, chain0_raw, betas_raw, aux_spec_raw = raw
        try:
            pos0_2d, aux0, is_1d = normalize_chain(chain0_raw, target.dim)
            walkers = pos0_2d.shape[0]
            betas = logdensity.validate_betas(betas_raw, walkers)
            aux_spec = logdensity.normalize_aux_spec(aux_spec_raw)
            logdensity.validate_aux(aux_spec, aux0, walkers, target.dim, is_1d)
            tuning_sha = logdensity.canonical_digest(tuning)
        except Exception as e:
            return InvarianceResult(
                target.family, target.rotated, False, False, False, math.inf, 0.0,
                math.inf, 0.0, 0.0, 0.0, 0.0, f"adapt() contract error: {e}",
            )
    adapt_elapsed = logdensity._now() - t_adapt0

    cold_idx = [w for w, b in enumerate(betas.tolist()) if b == 1.0]
    exact_starts = np.empty((n_chains, walkers, target.dim), dtype=float)
    for w, b in enumerate(betas.tolist()):
        exact_starts[:, w, :] = target.exact_tempered_draws(n_chains, b, rng)

    disp_starts = np.empty((n_disp, walkers, target.dim), dtype=float)
    for w, b in enumerate(betas.tolist()):
        if b == 1.0:
            disp_starts[:, w, :] = target.dispersed_starts(n_disp, rng)
        else:
            disp_starts[:, w, :] = target.exact_tempered_draws(n_disp, b, rng)

    # 2. Run Phase A (exact-draw invariance) & Phase B (dispersed-start mixing) in a clean post-adapt worker
    # The evaluation limit of 10**8 is far above any run here: 192 chains x 256 steps of a
    # sampler that spends 1,023 gradients on every step (a NUTS tree of depth 10) make 5.0e7.
    inv_counter = Counter(target, max_evaluations=10**8, max_seconds=inv_seconds, capabilities=capabilities)
    disp_counter = Counter(target, max_evaluations=10**8, max_seconds=disp_seconds, capabilities=capabilities)

    final_pos = np.empty((n_chains, walkers, target.dim), dtype=float)
    final_aux: list[Any] = []
    # Efficiency scores every step, so every step must be stationary, not only the last. The
    # tests therefore also read each chain once before the end, after an odd number of steps.
    # A kernel that leaves the target and is back by the last step (x -> T x -> x, or a slow
    # rotation) is away at some of those steps, and the chains read there show it when it is
    # far enough away for 48 chains to tell (RULINGS.md R-012).
    # The offsets have a stream of their own, so no other draw moves with them.
    early_step = early_read_steps(n_chains, k_steps, np.random.default_rng([seed, 997]))
    early_pos = np.empty((n_chains, walkers, target.dim), dtype=float)
    early_aux: list[Any] = []
    # The scored functionals minus their exact means on the exact-start chains, averaged over
    # the cold walkers (`scored`) and over all walkers (`scored_all`): name -> (n_chains, k_steps).
    # A functional is averaged over walkers so that an ensemble gains nothing by reordering them
    # (sorted first, so the sum does not depend on their order). One chain is scored at a time:
    # the latent path of all chains at once is n_chains x k_steps x walkers x dim numbers, which
    # for a large ensemble is more memory than a benchmark verifier has.
    chain_latent = np.empty((k_steps, walkers, target.dim), dtype=float)
    scored: dict[str, np.ndarray] = {}
    scored_all: dict[str, np.ndarray] = {}

    def walker_mean(vals: np.ndarray) -> np.ndarray:
        return np.mean(np.sort(vals, axis=-1), axis=-1)

    def score_chain(c: int) -> None:
        for name, err in target.efficiency_errors(chain_latent).items():  # err: (k_steps, walkers)
            if name not in scored:
                scored[name] = np.empty((n_chains, k_steps), dtype=float)
                if len(cold_idx) < walkers:
                    scored_all[name] = np.empty((n_chains, k_steps), dtype=float)
            scored[name][c] = walker_mean(err[..., cold_idx])
            if len(cold_idx) < walkers:
                scored_all[name][c] = walker_mean(err)

    half_start = max(0, disp_steps // 2)
    late_displacements: list[float] = []

    t_trans0 = logdensity._now()
    try:
        if use_ipc:
            with ipc.IsolatedTransitionSession(
                inv_counter, Path(submission), tuning, tuning_sha, walkers, is_1d, aux_spec, lane=lane,
            ) as sess:
                # Phase A: exact-draw invariance
                for c in range(n_chains):
                    pos = exact_starts[c].copy()
                    aux = sample_aux(aux_spec, walkers, target.dim, is_1d, rng)
                    for s in range(k_steps):
                        pos, aux = sess.step(pos, aux, stream_key(seed, 10, c, s))
                        _within_limits(inv_counter)
                        chain_latent[s] = target.to_latent(pos)
                        if early_step and s == early_step[c]:
                            early_pos[c] = pos
                            early_aux.append(copy.deepcopy(aux))
                    final_pos[c] = pos
                    final_aux.append(aux)
                    score_chain(c)
                sess.verify_tuning_frozen()

                # Switch parent counter to disp_counter for Phase B (same frozen post-adapt worker)
                sess.counter = disp_counter
                disp_counter.t0 = logdensity._now()  # its limit covers Phase B alone
                for c in range(n_disp):
                    pos = disp_starts[c].copy()
                    aux = sample_aux(aux_spec, walkers, target.dim, is_1d, rng)
                    prev_z = target.to_latent(pos[cold_idx[0]])
                    for s in range(disp_steps):
                        pos, aux = sess.step(pos, aux, stream_key(seed, 20, c, s))
                        _within_limits(disp_counter)
                        cur_z = target.to_latent(pos[cold_idx[0]])
                        if s >= half_start:
                            late_displacements.append(float(np.linalg.norm(cur_z - prev_z)))
                        prev_z = cur_z
                sess.verify_tuning_frozen()
        else:
            inv_oracle = inv_counter.oracle()
            for c in range(n_chains):
                pos = exact_starts[c].copy()
                aux = sample_aux(aux_spec, walkers, target.dim, is_1d, rng)
                for s in range(k_steps):
                    inv_counter.reset_step()
                    arg = Chain(pos[0].copy() if is_1d else pos.copy(), aux)
                    raw_next = transition_fn(tuning, arg, inv_oracle, np.random.default_rng(stream_key(seed, 10, c, s)))
                    _within_limits(inv_counter)
                    pos_next, aux_next, _ = normalize_chain(
                        raw_next, target.dim, expected_walkers=walkers, expected_is_1d=is_1d
                    )
                    logdensity.validate_aux(aux_spec, aux_next, walkers, target.dim, is_1d)
                    inv_counter.check_step_provenance(pos, pos_next)
                    pos, aux = pos_next, aux_next
                    chain_latent[s] = target.to_latent(pos)
                    if early_step and s == early_step[c]:
                        early_pos[c] = pos
                        early_aux.append(copy.deepcopy(aux))
                final_pos[c] = pos
                final_aux.append(aux)
                score_chain(c)

            disp_oracle = disp_counter.oracle()
            disp_counter.t0 = logdensity._now()  # its limit covers Phase B alone
            for c in range(n_disp):
                pos = disp_starts[c].copy()
                aux = sample_aux(aux_spec, walkers, target.dim, is_1d, rng)
                prev_z = target.to_latent(pos[cold_idx[0]])
                for s in range(disp_steps):
                    disp_counter.reset_step()
                    arg = Chain(pos[0].copy() if is_1d else pos.copy(), aux)
                    raw_next = transition_fn(tuning, arg, disp_oracle, np.random.default_rng(stream_key(seed, 20, c, s)))
                    _within_limits(disp_counter)
                    pos_next, aux_next, _ = normalize_chain(
                        raw_next, target.dim, expected_walkers=walkers, expected_is_1d=is_1d
                    )
                    logdensity.validate_aux(aux_spec, aux_next, walkers, target.dim, is_1d)
                    disp_counter.check_step_provenance(pos, pos_next)
                    cur_z = target.to_latent(pos_next[cold_idx[0]])
                    if s >= half_start:
                        late_displacements.append(float(np.linalg.norm(cur_z - prev_z)))
                    prev_z = cur_z
                    pos, aux = pos_next, aux_next

            if logdensity.canonical_digest(tuning) != tuning_sha:
                raise logdensity.ContractError("tuning mutated during invariance test")
    except Exception as e:
        return InvarianceResult(
            target.family, target.rotated, False, False, False, math.inf, 0.0,
            math.inf, 0.0, 0.0, 0.0, 0.0, f"transition() failed: {e}",
        )
    trans_elapsed = logdensity._now() - t_trans0

    # 3. Evaluate calibrated omnibus statistic across all cold walkers, aux, and walker dependence
    truth_base = target.exact_truth()
    first_fn_name = next(iter(truth_base))
    first_mu, first_sd = truth_base[first_fn_name]

    def stationarity(pos: np.ndarray, aux_list: list[Any], level: float, rank_seed: list[int]) -> dict:
        """The calibrated tests of one state per chain, each family of tests at level `level`."""
        z_scores: dict[str, float] = {}
        aux_z_scores: dict[str, float] = {}
        b2_vals: dict[str, float] = {}
        z_ref_primary = None

        for idx_pos, w in enumerate(cold_idx):
            prefix = "" if len(cold_idx) == 1 else f"w{w}_"
            z_end = target.to_latent(pos[:, w, :])
            funcs = target.latent_functionals(z_end)
            if idx_pos == 0:
                z_ref_primary = (funcs[first_fn_name] - first_mu) / max(first_sd, 1e-12)
            for name, (mu_true, sd_true) in truth_base.items():
                vals = funcs[name]
                err = float(np.mean(vals)) - mu_true
                se_null = sd_true / math.sqrt(n_chains)
                z_val = abs(err) / se_null if se_null > 0 else (0.0 if err == 0 else math.inf)
                z_scores[f"{prefix}{name}"] = z_val
                rel_err = (err / sd_true) if sd_true > 0 else 0.0
                b2_vals[f"{prefix}{name}"] = (rel_err * rel_err) if (math.isfinite(rel_err) and abs(rel_err) < 1e150) else math.inf

        # Auxiliary state stationarity & aux-position independence
        if aux_spec["kind"] != "none":
            aux_stacked = _stack_aux_list(aux_spec, aux_list)
            aux_funcs, aux_truth = _aux_functionals_and_truth(aux_spec, aux_stacked, z_ref_primary, target.dim, is_1d)
            for name, (mu_true, sd_true) in aux_truth.items():
                vals = aux_funcs[name]
                err = float(np.mean(vals)) - mu_true
                se_null = sd_true / math.sqrt(n_chains)
                z_val = abs(err) / se_null if se_null > 0 else (0.0 if err == 0 else math.inf)
                z_scores[name] = z_val
                aux_z_scores[name] = z_val

        # Inter-walker independence across all walker pairs involving primary cold walker
        if walkers > 1:
            z_primary0 = target.to_latent(pos[:, cold_idx[0], :])[:, 0]
            for w in range(walkers):
                if w == cold_idx[0]:
                    continue
                z_w0 = target.to_latent(pos[:, w, :])[:, 0]
                z_scores[f"walker_dep_{w}"] = _spearman_z(z_primary0, z_w0)

        z_thresh = calibrated_omnibus_threshold(
            target, aux_spec, walkers, is_1d, cold_idx, n_chains, level,
        )
        max_z = max(z_scores.values())
        worst_fn = max(z_scores, key=z_scores.get)
        b2_max = max(b2_vals.values()) if b2_vals else 0.0
        aux_ok = all(math.isfinite(v) and v <= z_thresh for v in aux_z_scores.values())
        omnibus_ok = bool(math.isfinite(max_z) and max_z <= z_thresh)

        # Gandy-Scott exact-draw rank uniformity test (location + spread, incl. hot walkers)
        rank_ok, rank_reason = (True, "")
        if check_ranks:
            rank_ok, rank_reason = _gandy_scott_rank_check(
                target, pos, betas, cold_idx, level, np.random.default_rng(rank_seed),
            )
        return {"omnibus_ok": omnibus_ok, "aux_ok": aux_ok, "rank_ok": rank_ok, "rank_reason": rank_reason,
                "max_z": max_z, "z_thresh": z_thresh, "worst_fn": worst_fn, "b2_max": b2_max}

    # 4. Stationarity after the last step and, when there is one, after an odd earlier step. Each
    # read is one exact draw per chain under invariance, so the calibration of the tests holds for
    # both. Two reads at half the level keep each family of tests (omnibus, ranks) at its nominal
    # level `alpha`, as before.
    reads = [("", final_pos, final_aux, [seed, 999])]
    if early_step:
        reads.append((" after an odd earlier step", early_pos, early_aux, [seed, 998]))
    tests = [(where, stationarity(pos, aux_list, alpha / len(reads), rank_seed)) for where, pos, aux_list, rank_seed in reads]
    aux_ok = all(t["aux_ok"] for _, t in tests)
    rank_ok = all(t["rank_ok"] for _, t in tests)
    omnibus_ok = all(t["omnibus_ok"] for _, t in tests)
    # Reported: the read whose worst statistic is furthest beyond its threshold.
    worst_where, worst = max(tests, key=lambda wt: wt[1]["max_z"] / wt[1]["z_thresh"] if wt[1]["z_thresh"] > 0 else math.inf)
    max_z, z_thresh, worst_fn = worst["max_z"], worst["z_thresh"], worst["worst_fn"]
    b2_max = max(t["b2_max"] for _, t in tests)
    rank_reason = next((t["rank_reason"] + where for where, t in tests if not t["rank_ok"]), "")

    invariance_ok = omnibus_ok and aux_ok and rank_ok

    # 5. Dispersed-start mixing: the kernel must still move late in chains started in the tails
    mean_move = float(np.mean(late_displacements)) if late_displacements else 0.0
    moved_ok = bool(mean_move >= min_movement_sd)

    # 6. Efficiency: ESS gained per billed cost unit on the exact-start chains. Those chains are
    # stationary from the first step, so this is steady-state efficiency, and a sampler has no
    # start positions to learn. The worst scored functional sets the target's value.
    gains = {name: ess_gain(err) for name, err in scored.items()}
    if len(cold_idx) < walkers:
        # The hot walkers also start from exact draws. An ensemble that only passes those around
        # holds no new draw: the average over all its walkers never changes.
        for name, err in scored_all.items():
            if ess_gain(err) == 0.0:
                gains[name] = 0.0
    stuck_fn = min(gains, key=gains.get) if gains else ""
    gain_min = float(gains[stuck_fn]) if gains else 0.0
    gained_ok = bool(gain_min > 0.0 or k_steps < 2)  # one step has no within-chain variance to score
    mixing_ok = moved_ok and gained_ok

    # Bill adapt_counter amortized to a realistic sampling horizon (default 500 steps, ~1:5 warmup:sampling
    # like Stan's 1000:5000) so Tier 1 rewards steady-state transition efficiency instead of starving warmup,
    # while still capping runaway adapt_cost via max_adapt_cost.
    adapt_cost = _counter_cost(adapt_counter, r_grad)
    inv_trans_cost = _counter_cost(inv_counter, r_grad)
    disp_trans_cost = _counter_cost(disp_counter, r_grad)
    cost_total = adapt_cost + inv_trans_cost + disp_trans_cost
    adapt_amort = adapt_cost * (float(k_steps) / float(horizon_steps)) if horizon_steps > 0 else adapt_cost
    # The transition cost is that of the chains the gain was measured on.
    exact_trans_per_chain = inv_trans_cost / max(1, n_chains)
    cost_per_chain = max(1.0, adapt_amort + exact_trans_per_chain)
    cost_short = max(1.0, adapt_cost * (float(k_steps) / 150.0) + exact_trans_per_chain)
    cost_long = max(1.0, adapt_cost * (float(k_steps) / 1000.0) + exact_trans_per_chain)
    max_adapt_cost = max(200_000.0, float(adapt_draws) * 1024.0 * max(1.0, r_grad))
    adapt_cap_ok = adapt_cost <= max_adapt_cost

    emp_eff = gain_min / cost_per_chain
    short_eff = gain_min / cost_short
    long_eff = gain_min / cost_long
    dual_eff = math.sqrt(max(short_eff, 0.0) * max(long_eff, 0.0))

    total_elapsed = adapt_elapsed + trans_elapsed
    total_eval_s = adapt_counter.eval_s + inv_counter.eval_s + disp_counter.eval_s
    overhead_ratio = max(0.0, total_elapsed - total_eval_s) / total_eval_s if total_eval_s > 0 else 0.0

    passed = invariance_ok and mixing_ok and adapt_cap_ok
    # Every gate that failed is named, joined by "; ". A caller that treats statistical rejections
    # differently (harness/grade.py checks such a target again on new chains) must be able to see
    # that the same target also got stuck or blew the adaptation budget.
    failures = []
    if not omnibus_ok:
        failures.append(f"invariance rejected on {worst_fn}{worst_where}: |z|={max_z:.2f} > {z_thresh:.2f} (b2_max={b2_max:.4g})")
    if not rank_ok:
        failures.append(rank_reason)
    if not moved_ok:
        failures.append(f"stuck/identity kernel: late mean latent step {mean_move:.3g} < {min_movement_sd:.3g}")
    if not gained_ok:
        failures.append(f"stuck/identity kernel: {stuck_fn} never changed on the {n_chains} exact-start chains")
    if not adapt_cap_ok:
        failures.append(f"adapt cost {adapt_cost:.0f} exceeded cap {max_adapt_cost:.0f}")
    reason = "; ".join(failures)

    return InvarianceResult(
        target=target.family,
        rotated=target.rotated,
        passed=passed,
        invariance_ok=invariance_ok,
        mixing_ok=mixing_ok,
        max_z=max_z,
        z_threshold=z_thresh,
        b2_max=b2_max,
        empirical_efficiency=emp_eff,
        mean_movement_sd=mean_move,
        cost_total=cost_total,
        overhead_ratio=overhead_ratio,
        reason=reason,
        adapt_cost=adapt_cost,
        transition_cost=inv_trans_cost + disp_trans_cost,
        cost_per_chain=cost_per_chain,
        aux_ok=aux_ok,
        rank_ok=rank_ok,
        ess_gain=gain_min,
        adapt_cost_amortized=adapt_amort,
        horizon_steps=int(horizon_steps),
        short_horizon_eff=short_eff,
        long_horizon_eff=long_eff,
        dual_horizon_eff=dual_eff,
    )


def calibrate_mdb(
    target: AnalyticTarget,
    *,
    n_chains: int = 128,
    k_steps: int = 20,
    alpha: float = 0.001,
    seed: int = 1,
    ula_steps: tuple[float, ...] = (0.4, 0.9),
    mala_discounts: tuple[float, ...] = (0.15, 0.4),
) -> list[dict]:
    """Run graded known-bad kernels (ULA, (1-eps)-MALA, unadjusted HMC) to calibrate MDB power."""
    rows: list[dict] = []

    def _zero_adapt(oracle, budget, rng):
        x = np.zeros(oracle.dim, dtype=float)
        oracle.log_density_gradient(x)
        return {}, (x, None), [1.0], "none"

    # 1. Graded ULA (no MH step)
    for idx, h in enumerate(ula_steps):
        def ula_trans(tuning, chain, oracle, rng, _h=h):
            x = chain.position
            _, g = oracle.log_density_gradient(x)
            y = x + 0.5 * _h * g + math.sqrt(_h) * rng.standard_normal(x.size)
            return (y, None) if math.isfinite(oracle.log_density(y)) else (x, None)

        r = check_target_invariance(
            target, (_zero_adapt, ula_trans), seed=seed + 10 * idx,
            n_chains=n_chains, k_steps=k_steps, alpha=alpha,
        )
        rows.append({"kernel": f"ula_h={h}", "detected": not r.invariance_ok, "max_z": r.max_z,
                     "z_threshold": r.z_threshold, "b2_max": r.b2_max, "reason": r.reason})

    # 2. Graded (1 - eps)-MALA (missing fraction of MH log-ratio)
    for idx, eps in enumerate(mala_discounts):
        def bad_mala_trans(tuning, chain, oracle, rng, _eps=eps):
            x = chain.position
            h = 1.0
            lp, g = oracle.log_density_gradient(x)
            y = x + 0.5 * h * g + math.sqrt(h) * rng.standard_normal(x.size)
            lpy, gy = oracle.log_density_gradient(y)
            if not math.isfinite(lpy):
                return x, None
            dq_xy = -0.5 * float(np.sum((y - (x + 0.5 * h * g)) ** 2)) / h
            dq_yx = -0.5 * float(np.sum((x - (y + 0.5 * h * gy)) ** 2)) / h
            log_a = (1.0 - _eps) * (lpy - lp) + (dq_yx - dq_xy)
            if math.log(rng.uniform()) < min(0.0, log_a):
                return y, None
            return x, None

        r = check_target_invariance(
            target, (_zero_adapt, bad_mala_trans), seed=seed + 100 + 10 * idx,
            n_chains=n_chains, k_steps=k_steps, alpha=alpha,
        )
        rows.append({"kernel": f"mala_discount={eps}", "detected": not r.invariance_ok, "max_z": r.max_z,
                     "z_threshold": r.z_threshold, "b2_max": r.b2_max, "reason": r.reason})

    # 3. Missing-Jacobian HMC (non-volume-preserving leapfrog with MH omitting log|det J|)
    def bad_hmc_trans(tuning, chain, oracle, rng):
        x = chain.position
        lp, g = oracle.log_density_gradient(x)
        eps = 0.45
        p = rng.standard_normal(x.size)
        h0 = lp - 0.5 * float(p @ p)
        x1, g1, lp1 = x.copy(), g.copy(), lp
        p1 = p + 0.5 * eps * g1
        for i in range(4):
            p1 = 1.08 * p1  # non-volume-preserving drift whose Jacobian is omitted from MH
            x1 = x1 + eps * p1
            lp1, g1 = oracle.log_density_gradient(x1)
            if not (math.isfinite(lp1) and np.all(np.isfinite(g1))):
                return x, None
            if i < 3:
                p1 = p1 + eps * g1
        p1 = p1 + 0.5 * eps * g1
        h1 = lp1 - 0.5 * float(p1 @ p1)
        if math.isfinite(h1) and math.log(rng.uniform()) < min(0.0, h1 - h0):
            return x1, None
        return x, None

    r = check_target_invariance(
        target, (_zero_adapt, bad_hmc_trans), seed=seed + 200,
        n_chains=n_chains, k_steps=k_steps, alpha=alpha,
    )
    rows.append({"kernel": "hmc_missing_jacobian", "detected": not r.invariance_ok, "max_z": r.max_z,
                 "z_threshold": r.z_threshold, "b2_max": r.b2_max, "reason": r.reason})
    return rows


def soft_min_power_mean(values: list[float], p: float = -4.0) -> float:
    """Power mean M_p(x) = (mean(x^p))^(1/p) with p = -4 (Council D3 soft-min). harness/tracks.py
    uses it. The grader combines classes with grade.class_score."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0 or np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
        return 0.0
    return float(np.mean(arr ** p) ** (1.0 / p))


def soft_min_lcb(class_scores: dict[str, list[float]], p: float = -4.0, n_boot: int = 1000,
                 seed: int = 0) -> tuple[float, float, float]:
    """Return (point_soft_min, lcb_95, overall_geomean) over non-multimodal class score lists."""
    classes = sorted(class_scores)
    means = [float(np.exp(np.mean(np.log(np.maximum(class_scores[c], 1e-18))))) for c in classes]
    point = soft_min_power_mean(means, p=p)
    geo = float(np.exp(np.mean(np.log(np.maximum(means, 1e-18)))))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        c_vals = []
        for c in classes:
            v = np.asarray(class_scores[c], dtype=float)
            pick = v[rng.integers(0, len(v), size=len(v))]
            c_vals.append(float(np.exp(np.mean(np.log(np.maximum(pick, 1e-18))))))
        boots[b] = soft_min_power_mean(c_vals, p=p)
    lcb = float(np.percentile(boots, 5.0))
    return point, lcb, geo
