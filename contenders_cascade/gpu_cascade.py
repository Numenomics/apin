"""Numenomics Cascade: GPU-T4 path for `posterior/gpu-T4/gpu` (zero CUDA in this module).

Backend order (``NUMENOMICS_GPU_BACKEND=auto|vulkan|jax``, default ``auto``):

  1. Native vendor-neutral Vulkan: data-defined targets with an exact native form (isotropic-
     prior Bayesian logistic regression) run in the Rust `VulkanCascadeEngine` through
     `numenomics_run_vulkan_cascade_raw` (`_json` on older libraries; `wgpu` SHADER_F64; the
     engine falls back to CPU FP64 itself). The device label is derived here from the run's
     `backend_used` and the adapter probe: ``vulkan:gpu:<adapter>`` only for a hardware Vulkan
     GPU that really executed the run, otherwise ``cpu:fp64`` (CpuReference),
     ``vulkan:cpu:<adapter>`` (software Vulkan: llvmpipe/lavapipe/SwiftShader) or
     ``mixed:vulkan+cpu:<adapter>``. ``vulkan`` (forced) raises unless a hardware Vulkan GPU
     executed the run. The output is kept only if it passes the same PSIS/ESS gate as Tier-0.
  2. JAX/XLA fallback for targets without a native form (`make_jax_log_density`), CPU only:
     JAX is pinned to the CPU platform and a visible CUDA device makes the run raise
     `UnsupportedTargetError` (zero-CUDA policy: this module never executes on CUDA).

Implements CASCADE_DESIGN.md §2 item 1 (the "<= 2 XLA kernels" GPU path) as a sibling
contender. It never edits or monkey-patches `apin_eval/`; it only imports the public
`make_jax_log_density`, `GPUWorkerResult`, and `RunSubmission` contracts.

Pipeline (one call to `run_gpu_cascade`)
----------------------------------------
Every target evaluation goes through exactly one of two compiled XLA programs:

  Kernel 1  `jit(vmap(value_and_grad(lp)))` at ONE fixed batch shape `(B, d)`.
            All host phases (scout, chord barriers, FD Hessians, gate pilot, shell
            audit, Tier-0 production) pad/chunk their rows into that one shape, so
            Kernel 1 compiles exactly once per run.
  Kernel 2  Only when the routing gate fails: ONE jitted program holding either
            (K == 1) a preconditioned multi-chain HMC (two-window dual averaging +
            cross-chain diagonal refinement, then a frozen sampling `lax.scan`), or
            (K >= 2) a frozen-ladder tempered SMC whose base is the analytic defensive
            mixture q0 (exact pre-resampling evidence update, systematic resampling,
            HMC mutations using the closed-form grad log q0).

Host phases (NumPy, Philox stage streams derived with SplitMix64, disjoint tags):
  1. STAGE_SCOUT     8 overdispersed antithetic starts -> batched L-BFGS (each iteration
                     evaluates a 10-point step-length ladder for every active start in a
                     single Kernel-1 launch) -> 5-point chord barrier merge (<= 0.35 nats)
                     -> K charts -> central-difference Hessian per chart -> conservative
                     eigenvalue floor -> analytic defensive mixture
                         q0 = sum_k pi_k [0.75 t_7(mu_k, L_k) + 0.25 t_3(mu_k, 1.5 L_k)].
  2. STAGE_GATE_PILOT  M_gate = 128 fresh q0 draws + shell-audit points, one Kernel-1 launch.
                     RoutingGate (GuaranteeLevel::Empirical): PSIS k_hat < 0.50,
                     min(ESS_raw, ESS_psis)/M >= 0.15, shift-invariant shell audit <= 4 nats.
                     M_prod is fixed from the pilot BEFORE any production draw (no top-ups).
  3. STAGE_TIER0_PROD  fresh q0 batch, raw (never PSIS-smoothed) weights, log Z_hat.
     else STAGE_HMC / STAGE_SMC_PROD on Kernel 2.
The production result is always reported; post-hoc diagnostics only downgrade
`meta["diagnostic_status"]`, they never trigger re-escalation.

Deviations from the Rust spec (documented, GPU-path only)
---------------------------------------------------------
* The black-box funnel pass (T_nc) is not part of the GPU path; T = T_aff only.
* Full central-difference Hessians are used up to `fd_hessian_max_dim` (default 1024)
  instead of the CPU cut-off d <= 128: on a GPU, 2d gradient rows are a handful of
  Kernel-1 launches.
* SMC mutation step size adapts multiplicatively from the previous temperature's mean
  acceptance (standard adaptive SMC) instead of being frozen on a separate pilot.
* `target_ess` defaults to 4000 (spec: 1500) because the apin Standard rung takes a
  max over every coordinate's 5%/95% tail probability error (<= 0.025).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import gammaln, logsumexp

APIN_ROOT = Path(__file__).resolve().parents[1]
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))

METHOD_ID = "numenomics_cascade_t4"

# ---------------------------------------------------------------------------
# Disjoint per-stage seeds (SplitMix64 mixer -> numpy Philox stream per stage)
# ---------------------------------------------------------------------------

STAGE_TAGS: dict[str, int] = {
    "STAGE_SCOUT": 0x5C0,
    "STAGE_FUNNEL": 0xF0E,
    "STAGE_GATE_PILOT": 0x6A7E,
    "STAGE_TIER0_PROD": 0x7140,
    "STAGE_TIER1_PILOT": 0x7141,
    "STAGE_TIER1_PROD": 0x7142,
    "STAGE_SMC_PILOT": 0x5AC0,
    "STAGE_SMC_PROD": 0x5AC1,
    "STAGE_NUTS": 0x4075,
    "STAGE_BRIDGE": 0xB1D6,
}

_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def derive_stage_seed(root_seed: int, stage: str) -> int:
    """Bijective SplitMix64 mix of `(root_seed, STAGE_TAG)` into a 64-bit stage seed."""
    return _splitmix64((int(root_seed) & _MASK64) ^ _splitmix64(STAGE_TAGS[stage]))


def stage_rng(root_seed: int, stage: str) -> np.random.Generator:
    return np.random.Generator(np.random.Philox(derive_stage_seed(root_seed, stage)))


def _raw_jax_key(root_seed: int, stage: str) -> np.ndarray:
    """Legacy raw uint32[2] PRNG key built on host (no eager XLA op, no extra kernel)."""
    s = derive_stage_seed(root_seed, stage)
    return np.array([(s >> 32) & 0xFFFFFFFF, s & 0xFFFFFFFF], dtype=np.uint32)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CascadeConfig:
    batch_size: int = 256
    # Phase 1 scout
    n_start_pairs: int = 4  # 4 antithetic pairs -> 8 overdispersed starts
    start_scale: float = 1.5
    lbfgs_max_iter: int = 400
    lbfgs_memory: int = 12
    merge_barrier_nats: float = 0.35
    max_charts: int = 4
    chart_log_mass_gap: float = 20.0
    fd_rel_step_fp64: float = 1e-3
    fd_rel_step_fp32: float = 3e-2
    fd_hessian_max_dim: int = 1024
    eig_floor_cap: float = 1e-2
    eig_floor_rel: float = 1e-4
    # Defensive mixture q0: (weight, df, scale multiplier)
    # 80% t_30(1.0) preserves high-D radial ESS (~2x vs t_7 alone), while 15% t_7(1.0) +
    # 5% t_3(1.5) retain a strictly heavy-tailed defensive floor in every direction.
    q0_components: tuple[tuple[float, float, float], ...] = (
        (0.80, 30.0, 1.0),
        (0.15, 7.0, 1.0),
        (0.05, 3.0, 1.5),
    )
    min_chart_weight_frac: float = 0.05
    # Phase 2 routing gate
    m_gate: int = 128
    gate_khat_max: float = 0.50
    gate_ess_frac_min: float = 0.15
    gate_shell_nats: float = 4.0
    shell_radii: tuple[float, ...] = (3.0, 6.0)
    shell_dirs: int = 16
    # Phase 3 Tier-0 production
    target_ess: float = 4000.0
    target_ess_per_log_dim: float = 2800.0  # extreme-value scaling: max_j error ~ sqrt(2 ln(2d) / ESS)
    m_prod_min: int = 2048
    m_prod_max: int = 65536
    # Kernel 2: HMC (K == 1)
    hmc_chains: int = 128
    hmc_warmup: int = 200
    hmc_samples: int = 96
    hmc_target_accept: float = 0.80
    hmc_traj_lo: float = 1.5
    hmc_traj_hi: float = 3.0
    hmc_max_leapfrog: int = 64
    init_temper: float = 0.5
    # Kernel 2: tempered SMC (K >= 2)
    smc_particles: int = 4096
    smc_mutations: int = 5
    smc_leapfrog: int = 6
    smc_cess: float = 0.5
    smc_max_temps: int = 64
    smc_min_temps: int = 10
    # Testing hook: "tier0" | "hmc" | "smc" | None
    force_route: str | None = None


# ---------------------------------------------------------------------------
# Importance-sampling diagnostics (self-contained PSIS)
# ---------------------------------------------------------------------------


def _gpd_fit(x: np.ndarray) -> tuple[float, float]:
    """Zhang-Stephens GPD fit with the Vehtari weakly-informative shape prior.

    `x` are positive, ascending exceedances. Returns (xi, sigma)."""
    n = len(x)
    m = 30 + int(math.sqrt(n))
    q25 = x[max(0, int(n / 4.0 + 0.5) - 1)]
    if q25 <= 0.0:
        q25 = float(np.mean(x))
    j = np.arange(1, m + 1, dtype=np.float64)
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(m / (j - 0.5))) / (3.0 * q25)
    k = -np.mean(np.log1p(-np.clip(theta[:, None] * x[None, :], -np.inf, 1.0 - 1e-15)), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = n * (np.log(theta / k) + k - 1.0)
    ll = np.where(np.isfinite(ll), ll, -np.inf)
    if not np.any(np.isfinite(ll)):
        return 0.0, float(np.mean(x))
    w = np.exp(ll - np.max(ll))
    w /= np.sum(w)
    theta_hat = float(np.sum(w * theta))
    xi = float(np.mean(np.log1p(-np.clip(theta_hat * x, -np.inf, 1.0 - 1e-15))))
    sigma = -xi / theta_hat if theta_hat != 0.0 else float(np.mean(x))
    xi = (n * xi + 10.0 * 0.5) / (n + 10.0)
    return float(xi), float(max(sigma, 1e-300))


def psis(log_weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Pareto-smoothed log weights and k_hat (offset-invariant). k_hat=inf on degeneracy."""
    lw = np.asarray(log_weights, dtype=np.float64).copy()
    s = lw.size
    finite = np.isfinite(lw)
    if s < 20 or not np.any(finite):
        return lw, float("inf")
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        return lw, float("inf")
    lw = lw - np.max(lw[finite])
    m_tail = int(min(0.2 * s, math.ceil(3.0 * math.sqrt(s))))
    order = np.argsort(lw)
    cutoff = lw[order[s - m_tail - 1]]
    tail_idx = order[s - m_tail :]
    if not np.isfinite(cutoff):
        return lw, float("inf")
    x = np.exp(lw[tail_idx]) - math.exp(cutoff)
    if np.sum(x > 0.0) < 5:
        return lw, 0.0
    x = np.maximum(x, 1e-300)
    xi, sigma = _gpd_fit(x)
    p = (np.arange(1, m_tail + 1) - 0.5) / m_tail
    if abs(xi) < 1e-10:
        qs = -sigma * np.log1p(-p)
    else:
        qs = sigma / xi * (np.power(1.0 - p, -xi) - 1.0)
    smoothed = np.log(np.minimum(math.exp(cutoff) + qs, 1.0))
    lw[tail_idx] = smoothed
    return lw, float(xi)


def ess_from_log_weights(lw: np.ndarray) -> float:
    lw = np.asarray(lw, dtype=np.float64)
    fin = np.isfinite(lw)
    if not np.any(fin):
        return 0.0
    w = np.exp(lw[fin] - np.max(lw[fin]))
    return float(np.sum(w) ** 2 / np.sum(w * w))


def _log_mean_exp(lw: np.ndarray) -> float:
    lw = np.asarray(lw, dtype=np.float64)
    return float(logsumexp(lw) - math.log(len(lw)))


# ---------------------------------------------------------------------------
# MCMC diagnostics (host side)
# ---------------------------------------------------------------------------


ZERO_VARIANCE_EPS = 1e-30


def split_rhat(chains: np.ndarray) -> float:
    """Max classic split-R_hat across coordinates. chains: (C, N, d).

    Degenerate coordinates are never reported as converged: zero within-chain variance
    `W <= ZERO_VARIANCE_EPS` gives `inf` whenever the split chains sit at different values
    (`B > 0`), and `1.0` only when every split chain is the same constant. Callers must
    still reject zero-variance output via `min_within_chain_var` (a frozen sampler is
    unhealthy even if all chains froze at the same point).
    """
    c, n, d = chains.shape
    h = n // 2
    if c * 2 < 2 or h < 4:
        return float("nan")
    x = np.concatenate([chains[:, :h], chains[:, h : 2 * h]], axis=0)
    if not np.all(np.isfinite(x)):
        return float("nan")
    cm = x.mean(axis=1)
    w = x.var(axis=1, ddof=1).mean(axis=0)
    b = h * cm.var(axis=0, ddof=1)
    var_plus = (h - 1) / h * w + b / h
    degenerate = w <= ZERO_VARIANCE_EPS
    r = np.sqrt(var_plus / np.where(degenerate, 1.0, w))
    r = np.where(degenerate, np.where(b > 0.0, np.inf, 1.0), r)
    return float(np.max(r))


def min_within_chain_var(chains: np.ndarray) -> float:
    """Min over coordinates of the mean within-chain variance. chains: (C, N, d)."""
    if chains.shape[1] < 2:
        return 0.0
    return float(np.min(chains.var(axis=1, ddof=1).mean(axis=0)))


def hmc_diagnostic_status(rhat: float, n_divergences: int, min_w: float, rhat_max: float = 1.05) -> str:
    """HMC health gate: finite R_hat <= rhat_max, no divergences, non-degenerate chains."""
    healthy = (
        np.isfinite(rhat)
        and rhat <= rhat_max
        and n_divergences == 0
        and np.isfinite(min_w)
        and min_w > ZERO_VARIANCE_EPS
    )
    return "clean" if healthy else "flagged"


def min_bulk_ess(chains: np.ndarray) -> float:
    """Min over coordinates of a Geyer-truncated multi-chain ESS. chains: (C, N, d)."""
    c, n, d = chains.shape
    if n < 8:
        return float("nan")
    x = chains - chains.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n  # (C, n, d)
    w = acov[:, 0, :].mean(axis=0) * n / (n - 1)
    var_plus = w * (n - 1) / n + chains.mean(axis=1).var(axis=0, ddof=1) if c > 1 else w
    rho = 1.0 - (w[None, :] - acov.mean(axis=0)) / np.maximum(var_plus[None, :], 1e-300)
    rho[0] = 1.0
    ess = np.empty(d)
    for j in range(d):
        s = 0.0
        t = 1
        while t + 1 < n:
            pair = rho[t, j] + rho[t + 1, j]
            if pair < 0.0:
                break
            s += pair
            t += 2
        tau = -1.0 + 2.0 * s + 2.0 * 1.0
        tau = max(tau, 1.0 / math.log10(max(c * n, 10)))
        ess[j] = c * n / tau
    return float(np.min(ess))


# ---------------------------------------------------------------------------
# Kernel 1: fixed-shape batched value-and-grad oracle
# ---------------------------------------------------------------------------


class Kernel1Oracle:
    """Host-facing batched (lp, grad) oracle over ONE compiled `(B, d)` XLA program."""

    def __init__(self, lp_fn: Callable[[Any], Any], dim: int, batch_size: int, dtype: str) -> None:
        import jax

        self.dim = int(dim)
        self.batch = int(batch_size)
        self.np_dtype = np.float64 if dtype == "float64" else np.float32
        self._fn = jax.jit(jax.vmap(jax.value_and_grad(lp_fn)))
        self.launches = 0
        self.rows = 0

    def __call__(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
        n, b = len(x), self.batch
        pending = []
        for s in range(0, n, b):
            chunk = x[s : s + b]
            buf = np.empty((b, self.dim), dtype=self.np_dtype)
            buf[: len(chunk)] = chunk
            buf[len(chunk) :] = chunk[0]
            pending.append((s, len(chunk), self._fn(buf)))  # async dispatch, pipelined
            self.launches += 1
        lp = np.empty(n, dtype=np.float64)
        g = np.empty((n, self.dim), dtype=np.float64)
        for s, m, (lp_d, g_d) in pending:
            lp[s : s + m] = np.asarray(lp_d, dtype=np.float64)[:m]
            g[s : s + m] = np.asarray(g_d, dtype=np.float64)[:m]
        self.rows += n
        bad = ~np.isfinite(lp)
        lp[bad] = -np.inf
        g[~np.isfinite(g)] = 0.0
        return lp, g

    def compiled_programs(self) -> int:
        try:
            return int(self._fn._cache_size())
        except Exception:
            return -1


# ---------------------------------------------------------------------------
# Phase 1: batched L-BFGS scout, chord merge, FD Hessian, defensive mixture
# ---------------------------------------------------------------------------

_LS_ALPHAS = np.array([4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 1.0 / 16, 1.0 / 64, 1.0 / 256, 1.0 / 4096])


def _two_loop(g: np.ndarray, s_hist: list[np.ndarray], y_hist: list[np.ndarray]) -> np.ndarray:
    q = g.copy()
    alphas = []
    for s, y in zip(reversed(s_hist), reversed(y_hist)):
        rho = 1.0 / float(y @ s)
        a = rho * float(s @ q)
        alphas.append((rho, a))
        q -= a * y
    if s_hist:
        s, y = s_hist[-1], y_hist[-1]
        q *= float(s @ y) / float(y @ y)
    for (s, y), (rho, a) in zip(zip(s_hist, y_hist), reversed(alphas)):
        b = rho * float(y @ q)
        q += (a - b) * s
    return q


@dataclass
class ScoutResult:
    x: np.ndarray  # (S, d) end points
    lp: np.ndarray  # (S,)
    inv_diag: np.ndarray  # (S, d) L-BFGS inverse-Hessian diagonal estimates
    iters: int
    converged: np.ndarray


def batched_lbfgs(oracle: Kernel1Oracle, x0: np.ndarray, cfg: CascadeConfig, ftol: float) -> ScoutResult:
    """Vectorized multi-start L-BFGS maximizing lp; one Kernel-1 launch per iteration."""
    x = np.array(x0, dtype=np.float64)
    S, d = x.shape
    lp, g = oracle(x)
    f, gf = -lp, -g
    s_hist: list[list[np.ndarray]] = [[] for _ in range(S)]
    y_hist: list[list[np.ndarray]] = [[] for _ in range(S)]
    active = np.isfinite(f)
    converged = np.zeros(S, dtype=bool)
    small_steps = np.zeros(S, dtype=int)
    A = len(_LS_ALPHAS)
    it = 0
    for it in range(1, cfg.lbfgs_max_iter + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        P = np.empty((idx.size, d))
        for j, i in enumerate(idx):
            p = -_two_loop(gf[i], s_hist[i], y_hist[i])
            if not s_hist[i] or float(p @ gf[i]) >= 0.0 or not np.all(np.isfinite(p)):
                s_hist[i].clear()
                y_hist[i].clear()
                gn = float(np.linalg.norm(gf[i]))
                p = -gf[i] / max(gn, 1.0)
            P[j] = p
        trials = x[idx][:, None, :] + _LS_ALPHAS[None, :, None] * P[:, None, :]
        lpt, gt = oracle(trials.reshape(-1, d))
        ft = -lpt.reshape(idx.size, A)
        gt = -gt.reshape(idx.size, A, d)
        slope = np.einsum("jd,jd->j", P, gf[idx])
        armijo = ft <= f[idx][:, None] + 1e-4 * _LS_ALPHAS[None, :] * slope[:, None]
        cand = np.where(armijo & np.isfinite(ft), ft, np.inf)
        best = np.argmin(cand, axis=1)
        for j, i in enumerate(idx):
            a = best[j]
            if not np.isfinite(cand[j, a]):
                if s_hist[i]:
                    s_hist[i].clear()
                    y_hist[i].clear()
                else:
                    active[i] = False
                    converged[i] = True
                continue
            x_new = trials[j, a]
            f_new, g_new = ft[j, a], gt[j, a]
            s_vec, y_vec = x_new - x[i], g_new - gf[i]
            if float(s_vec @ y_vec) > 1e-12 * float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec) + 1e-300):
                s_hist[i].append(s_vec)
                y_hist[i].append(y_vec)
                if len(s_hist[i]) > cfg.lbfgs_memory:
                    s_hist[i].pop(0)
                    y_hist[i].pop(0)
            rel_impr = (f[i] - f_new) / max(1.0, abs(f_new))
            x[i], f[i], gf[i] = x_new, f_new, g_new
            small_steps[i] = small_steps[i] + 1 if rel_impr <= ftol else 0
            if small_steps[i] >= 3 or float(np.max(np.abs(g_new))) <= 1e-9:
                active[i] = False
                converged[i] = True
    inv_diag = np.empty((S, d))
    for i in range(S):
        if s_hist[i]:
            # diag of the L-BFGS inverse Hessian via two-loop on unit vectors (O(m d^2)).
            eye = np.eye(d)
            inv_diag[i] = np.array([_two_loop(eye[k], s_hist[i], y_hist[i])[k] for k in range(d)])
        else:
            inv_diag[i] = 1.0
    inv_diag = np.where(np.isfinite(inv_diag) & (inv_diag > 0), inv_diag, 1.0)
    return ScoutResult(x=x, lp=-f, inv_diag=inv_diag, iters=it, converged=converged)


def chord_merge(oracle: Kernel1Oracle, xs: np.ndarray, lps: np.ndarray, barrier_nats: float) -> list[list[int]]:
    """Merge basins whose 5-point chord valley barrier is <= `barrier_nats` (union-find)."""
    S = len(xs)
    order = [i for i in np.argsort(-lps) if np.isfinite(lps[i])]
    pairs = [(a, b) for ai, a in enumerate(order) for b in order[ai + 1 :]]
    parent = list(range(S))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if pairs:
        ts = np.arange(1, 6) / 6.0
        pts = np.concatenate([xs[a][None, :] + ts[:, None] * (xs[b] - xs[a])[None, :] for a, b in pairs])
        chord_lp, _ = oracle(pts)
        chord_lp = chord_lp.reshape(len(pairs), 5)
        for (a, b), cl in zip(pairs, chord_lp):
            barrier = min(lps[a], lps[b]) - float(np.min(cl))
            if barrier <= barrier_nats:
                ra, rb = find(a), find(b)
                if ra != rb:
                    # keep the higher-lp representative as root
                    if lps[ra] >= lps[rb]:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i in order:
        groups.setdefault(find(i), []).append(i)
    return [sorted(g, key=lambda i: -lps[i]) for g in groups.values()]


def fd_hessian_batch(
    oracle: Kernel1Oracle, centers: np.ndarray, steps: np.ndarray
) -> list[np.ndarray]:
    """Central-difference NEGATIVE Hessian of lp at each center (all charts, one batch)."""
    K, d = centers.shape
    rows = []
    for k in range(K):
        E = np.diag(steps[k])
        rows.append(centers[k][None, :] + E)
        rows.append(centers[k][None, :] - E)
    _, g = oracle(np.concatenate(rows))
    out = []
    for k in range(K):
        gp = g[(2 * k) * d : (2 * k + 1) * d]
        gm = g[(2 * k + 1) * d : (2 * k + 2) * d]
        H = -(gp - gm) / (2.0 * steps[k][:, None])  # row j = d grad / d x_j
        out.append(0.5 * (H + H.T))
    return out


@dataclass
class DefensiveMixture:
    """Analytic defensive multivariate-t mixture q0 over K whitened charts."""

    mus: np.ndarray  # (K, d)
    Ls: np.ndarray  # (K, d, d) square roots of chart covariance: Sigma = L L^T
    Ws: np.ndarray  # (K, d, d) whitening: u = W (x - mu), W = L^{-1}
    logdetL: np.ndarray  # (K,)
    log_pi: np.ndarray  # (K,)
    components: tuple[tuple[float, float, float], ...]

    @property
    def K(self) -> int:
        return int(self.mus.shape[0])

    @property
    def dim(self) -> int:
        return int(self.mus.shape[1])

    def _comp_table(self) -> list[tuple[float, float, float, float]]:
        d = self.dim
        tab = []
        for w, nu, s in self.components:
            c = gammaln(0.5 * (nu + d)) - gammaln(0.5 * nu) - 0.5 * d * math.log(nu * math.pi) - d * math.log(s)
            tab.append((math.log(w), nu, s, c))
        return tab

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        terms = []
        for k in range(self.K):
            u = (x - self.mus[k]) @ self.Ws[k].T
            r2 = np.einsum("nd,nd->n", u, u)
            for lw, nu, s, c in self._comp_table():
                terms.append(self.log_pi[k] + lw + c - self.logdetL[k] - 0.5 * (nu + self.dim) * np.log1p(r2 / (s * s * nu)))
        return logsumexp(np.stack(terms), axis=0)

    def sample(
        self, rng: np.random.Generator, n: int, *, stratified_antithetic: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        d = self.dim
        comps = self.components
        pi = np.exp(self.log_pi - logsumexp(self.log_pi))
        cw = np.array([w for w, _, _ in comps], dtype=np.float64)
        cw /= cw.sum()
        if stratified_antithetic and n >= 2:
            # Exact-marginal variance reduction: randomized systematic stratification over
            # (chart, component) pairs + antithetic pairing (mu_k +/- delta) around each mode.
            # Every draw keeps the exact marginal density q0(x), so raw IS weights p(x)/q0(x)
            # remain strictly unbiased while cancelling linear/odd-order MC error and
            # eliminating multinomial chart-count variance.
            n_pairs = n // 2
            rem = n - 2 * n_pairs
            probs = (pi[:, None] * cw[None, :]).ravel()
            probs /= probs.sum()
            u = (rng.random() + np.arange(n_pairs)) / n_pairs
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            flat = np.clip(np.searchsorted(cdf, u), 0, len(probs) - 1)
            rng.shuffle(flat)
            n_c = len(comps)
            ch_p = flat // n_c
            co_p = flat % n_c
            eps_p = rng.standard_normal((n_pairs, d))
            nus = np.array([comps[c][1] for c in co_p])
            scl = np.array([comps[c][2] for c in co_p])
            eps_p *= (scl / np.sqrt(rng.chisquare(nus) / nus))[:, None]
            x = np.empty((n, d), dtype=np.float64)
            chart = np.empty(n, dtype=int)
            for k in range(self.K):
                m = ch_p == k
                if not np.any(m):
                    continue
                delta = eps_p[m] @ self.Ls[k].T
                idx = np.flatnonzero(m)
                x[2 * idx] = self.mus[k] + delta
                x[2 * idx + 1] = self.mus[k] - delta
                chart[2 * idx] = k
                chart[2 * idx + 1] = k
            if rem:
                xr, cr = self.sample(rng, rem, stratified_antithetic=False)
                x[-rem:] = xr
                chart[-rem:] = cr
            return x, chart
        chart = rng.choice(self.K, size=n, p=pi)
        comp = rng.choice(len(comps), size=n, p=cw)
        eps = rng.standard_normal((n, d))
        nus = np.array([comps[c][1] for c in comp])
        scl = np.array([comps[c][2] for c in comp])
        eps *= (scl / np.sqrt(rng.chisquare(nus) / nus))[:, None]
        x = np.empty((n, d))
        for k in range(self.K):
            m = chart == k
            x[m] = self.mus[k] + eps[m] @ self.Ls[k].T
        return x, chart

    def pooled_within_sqrt_cov(self) -> np.ndarray:
        pi = np.exp(self.log_pi - logsumexp(self.log_pi))
        cov = sum(pi[k] * self.Ls[k] @ self.Ls[k].T for k in range(self.K))
        cov = 0.5 * (cov + cov.T)
        lam, V = np.linalg.eigh(cov)
        lam = np.maximum(lam, 1e-12 * max(float(lam.max()), 1e-300))
        return V * np.sqrt(lam)[None, :]

    def to_dict(self) -> dict[str, Any]:
        return {
            "K": self.K,
            "pi": np.exp(self.log_pi - logsumexp(self.log_pi)).round(6).tolist(),
            "components": [list(c) for c in self.components],
        }


def _chart_from_hessian(H: np.ndarray, cfg: CascadeConfig) -> tuple[np.ndarray, np.ndarray, float, int]:
    lam, V = np.linalg.eigh(H)
    pos = lam[lam > 0]
    n_floored = int(np.sum(lam <= 0))
    lam_safe = min(cfg.eig_floor_cap, cfg.eig_floor_rel * float(np.median(pos))) if pos.size else cfg.eig_floor_cap
    lam = np.where(lam > 0, lam, lam_safe)
    L = V * (lam ** -0.5)[None, :]
    W = (V * (lam**0.5)[None, :]).T
    logdetL = -0.5 * float(np.sum(np.log(lam)))
    return L, W, logdetL, n_floored


def build_geometry(
    oracle: Kernel1Oracle, rng: np.random.Generator, cfg: CascadeConfig, dtype: str
) -> tuple[DefensiveMixture, dict[str, Any]]:
    d = oracle.dim
    half = rng.standard_normal((cfg.n_start_pairs, d)) * cfg.start_scale
    starts = np.concatenate([half, -half])  # antithetic: covers both sides of every hyperplane
    ftol = 1e-12 if dtype == "float64" else 1e-7
    scout = batched_lbfgs(oracle, starts, cfg, ftol=ftol)
    groups = chord_merge(oracle, scout.x, scout.lp, cfg.merge_barrier_nats)
    reps = [g[0] for g in groups][: cfg.max_charts]
    if not reps:
        raise FloatingPointError("scout found no finite log-density point")
    centers = scout.x[reps]
    rel = cfg.fd_rel_step_fp64 if dtype == "float64" else cfg.fd_rel_step_fp32
    steps = rel * np.sqrt(scout.inv_diag[reps])
    if d <= cfg.fd_hessian_max_dim:
        Hs = fd_hessian_batch(oracle, centers, steps)
        # Refine steps once if the L-BFGS diagonal mis-scaled any coordinate by > 10x.
        new_steps = []
        refine = False
        for k, H in enumerate(Hs):
            dg = np.diag(H)
            sd = np.where(dg > 0, 1.0 / np.sqrt(np.maximum(dg, 1e-300)), np.sqrt(scout.inv_diag[reps[k]]))
            ns = rel * sd
            ratio = steps[k] / ns
            refine |= bool(np.any((ratio > 10.0) | (ratio < 0.1)))
            new_steps.append(ns)
        if refine:
            Hs = fd_hessian_batch(oracle, centers, np.array(new_steps))
    else:
        Hs = [np.diag(1.0 / scout.inv_diag[r]) for r in reps]
    Ls, Ws, logdets, log_mass, floored = [], [], [], [], []
    for k, H in enumerate(Hs):
        L, W, ld, nf = _chart_from_hessian(H, cfg)
        Ls.append(L)
        Ws.append(W)
        logdets.append(ld)
        floored.append(nf)
        log_mass.append(float(scout.lp[reps[k]]) + 0.5 * d * math.log(2 * math.pi) + ld)
    log_mass = np.array(log_mass)
    keep = log_mass >= np.max(log_mass) - cfg.chart_log_mass_gap
    K = int(np.sum(keep))
    pi = np.exp(log_mass[keep] - logsumexp(log_mass[keep]))
    pi = np.maximum(pi, cfg.min_chart_weight_frac / K)
    pi /= pi.sum()
    q0 = DefensiveMixture(
        mus=centers[keep],
        Ls=np.stack(Ls)[keep],
        Ws=np.stack(Ws)[keep],
        logdetL=np.array(logdets)[keep],
        log_pi=np.log(pi),
        components=cfg.q0_components,
    )
    info = {
        "lbfgs_iters": scout.iters,
        "starts_converged": int(scout.converged.sum()),
        "start_lps": np.round(scout.lp, 4).tolist(),
        "basin_groups": [len(g) for g in groups],
        "K": K,
        "chart_log_mass": np.round(log_mass[keep], 4).tolist(),
        "eig_floored": [floored[i] for i in np.flatnonzero(keep)],
        "hessian": "central_diff_grad" if d <= cfg.fd_hessian_max_dim else "lbfgs_diag",
    }
    return q0, info


# ---------------------------------------------------------------------------
# Phase 2: routing gate on an independent pilot
# ---------------------------------------------------------------------------


@dataclass
class GateResult:
    passed: bool
    khat: float
    ess_raw_frac: float
    ess_psis_frac: float
    shell_excess_nats: float
    m_gate: int
    m_prod: int
    reasons: list[str] = field(default_factory=list)
    guarantee_level: str = "Empirical"


def _dim_target_ess(cfg: CascadeConfig, dim: int) -> float:
    """Dimension-aware Tier-0 target ESS for max-over-coordinates Precision control."""
    return max(float(cfg.target_ess), float(cfg.target_ess_per_log_dim) * math.log(max(2 * int(dim), 4)))


def routing_gate(
    oracle: Kernel1Oracle, q0: DefensiveMixture, rng: np.random.Generator, cfg: CascadeConfig
) -> tuple[GateResult, np.ndarray]:
    d = q0.dim
    pilot, _ = q0.sample(rng, cfg.m_gate)
    shells = []
    for k in range(q0.K):
        u = rng.standard_normal((cfg.shell_dirs, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        for r in cfg.shell_radii:
            shells.append(q0.mus[k] + (r * u) @ q0.Ls[k].T)
    shell_x = np.concatenate(shells)
    lp, _ = oracle(np.concatenate([pilot, shell_x]))
    lq = q0.log_prob(np.concatenate([pilot, shell_x]))
    lw_all = lp - lq
    lw = lw_all[: cfg.m_gate]
    lw_shell = lw_all[cfg.m_gate :]
    lw_s, khat = psis(lw)
    ess_raw = ess_from_log_weights(lw) / cfg.m_gate
    ess_ps = ess_from_log_weights(lw_s) / cfg.m_gate
    fin = lw[np.isfinite(lw)]
    med = float(np.median(fin)) if fin.size else -np.inf
    shell_excess = float(np.max(lw_shell) - med) if np.any(np.isfinite(lw_shell)) else -np.inf
    reasons = []
    if not (khat < cfg.gate_khat_max):
        reasons.append(f"khat={khat:.3f}>={cfg.gate_khat_max}")
    eff = min(ess_raw, ess_ps)
    if not (eff >= cfg.gate_ess_frac_min):
        reasons.append(f"ess_frac={eff:.3f}<{cfg.gate_ess_frac_min}")
    if not (shell_excess <= cfg.gate_shell_nats):
        reasons.append(f"shell_excess={shell_excess:.2f}>{cfg.gate_shell_nats}")
    b = cfg.batch_size
    eff_target_ess = _dim_target_ess(cfg, d)
    m_prod = int(np.clip(math.ceil(eff_target_ess / max(eff, 1e-6)), cfg.m_prod_min, cfg.m_prod_max))
    m_prod = int(math.ceil(m_prod / b) * b)
    return (
        GateResult(
            passed=not reasons,
            khat=float(khat),
            ess_raw_frac=float(ess_raw),
            ess_psis_frac=float(ess_ps),
            shell_excess_nats=float(shell_excess),
            m_gate=cfg.m_gate,
            m_prod=m_prod,
            reasons=reasons,
        ),
        lw,
    )


def smc_ladder_from_pilot(lw_pilot: np.ndarray, cess: float, max_temps: int, min_temps: int = 2) -> np.ndarray:
    """Freeze a tempering ladder on the (demoted) pilot via conditional-ESS bisection."""
    lw = np.where(np.isfinite(lw_pilot), lw_pilot, np.min(lw_pilot[np.isfinite(lw_pilot)]) - 50.0)
    n = len(lw)

    def cess_of(db: float) -> float:
        a = db * lw
        a -= a.max()
        w = np.exp(a)
        return float(w.sum() ** 2 / (n * (w * w).sum()))

    betas = [0.0]
    while betas[-1] < 1.0 and len(betas) < max_temps:
        b0 = betas[-1]
        if cess_of(1.0 - b0) >= cess:
            betas.append(1.0)
            break
        lo, hi = 0.0, 1.0 - b0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if cess_of(mid) >= cess:
                lo = mid
            else:
                hi = mid
        betas.append(b0 + max(lo, 1e-6))
    if betas[-1] < 1.0:
        # Ladder budget exhausted: finish geometrically over the remaining gap.
        tail = 1.0 - (1.0 - betas[-1]) * np.geomspace(1.0, 1e-3, 8)[1:]
        betas = betas + tail.tolist() + [1.0]
    out = np.array(betas, dtype=np.float64)
    if len(out) < min_temps:
        # A benign-looking 128-draw pilot cannot see heavy tails: guarantee enough
        # mutation sweeps by subdividing the widest rungs (ladder stays frozen).
        while len(out) < min_temps:
            i = int(np.argmax(np.diff(out)))
            out = np.insert(out, i + 1, 0.5 * (out[i] + out[i + 1]))
    return out


def overdispersed_inits(
    oracle: Kernel1Oracle, q0: DefensiveMixture, rng: np.random.Generator, n: int, beta: float
) -> np.ndarray:
    """Overdispersed chain inits: SIR from q0 with tempered weights (pi/q0)^beta, beta < 1.

    The resampled law ~ pi^beta q0^(1-beta) is wider than pi (honest R_hat) yet avoids
    seeding chains in absurd t_3 tails where the target gradient explodes."""
    cand, _ = q0.sample(rng, 4 * n)
    lp, _ = oracle(cand)
    a = beta * (lp - q0.log_prob(cand))
    a = np.where(np.isfinite(a), a, -np.inf)
    w = np.exp(a - np.max(a))
    w /= w.sum()
    idx = rng.choice(len(cand), size=n, replace=False, p=w) if np.sum(w > 0) >= n else rng.choice(len(cand), size=n, p=w)
    return cand[idx]


# ---------------------------------------------------------------------------
# Kernel 2a: preconditioned multi-chain HMC (K == 1)
# ---------------------------------------------------------------------------


def build_hmc_kernel(lp_fn: Callable, mu: np.ndarray, L: np.ndarray, cfg: CascadeConfig, np_dtype: Any):
    import jax
    import jax.numpy as jnp
    from jax import lax

    d = mu.shape[0]
    mu_j = jnp.asarray(mu.astype(np_dtype))
    L_j = jnp.asarray(L.astype(np_dtype))
    jd = mu_j.dtype
    vg = jax.vmap(jax.value_and_grad(lambda u: lp_fn(mu_j + L_j @ u)))
    C = cfg.hmc_chains
    n_half = max(cfg.hmc_warmup // 2, 1)
    t0, gamma, kappa = 10.0, 0.05, 0.75
    target = cfg.hmc_target_accept

    def eval_v(v, s):
        lp, g = vg(v * s)
        lp = jnp.where(jnp.isfinite(lp), lp, -jnp.inf)
        g = jnp.where(jnp.isfinite(g), g, 0.0)
        return lp, g * s

    def hmc_step(state, key, eps, s):
        v, lp, g = state
        kp, ka, kt = jax.random.split(key, 3)
        p = jax.random.normal(kp, v.shape, dtype=jd)
        traj = jax.random.uniform(kt, (), dtype=jd, minval=cfg.hmc_traj_lo, maxval=cfg.hmc_traj_hi)
        n_leap = jnp.clip(jnp.ceil(traj / eps), 1, cfg.hmc_max_leapfrog).astype(jnp.int32)

        def body(_, c):
            vv, pp, gg, ll = c
            pp = pp + 0.5 * eps * gg
            vv = vv + eps * pp
            ll, gg = eval_v(vv, s)
            pp = pp + 0.5 * eps * gg
            return vv, pp, gg, ll

        vn, pn, gn, lpn = lax.fori_loop(0, n_leap, body, (v, p, g, lp))
        dH = (-lpn + 0.5 * jnp.sum(pn * pn, axis=1)) - (-lp + 0.5 * jnp.sum(p * p, axis=1))
        dH = jnp.where(jnp.isfinite(dH), dH, jnp.inf)
        acc = jnp.minimum(1.0, jnp.exp(-dH))
        ok = jax.random.uniform(ka, (C,), dtype=jd) < acc
        v = jnp.where(ok[:, None], vn, v)
        lp = jnp.where(ok, lpn, lp)
        g = jnp.where(ok[:, None], gn, g)
        return (v, lp, g), acc, dH > 1000.0

    def warm_window(state, keys, s, log_eps0):
        mu_da = jnp.log(10.0) + log_eps0

        def body(carry, key):
            st, log_eps, hbar, log_eps_bar, t = carry
            st, acc, _ = hmc_step(st, key, jnp.exp(log_eps), s)
            t = t + 1.0
            a = jnp.mean(acc)
            hbar = (1.0 - 1.0 / (t + t0)) * hbar + (target - a) / (t + t0)
            log_eps = mu_da - jnp.sqrt(t) / gamma * hbar
            eta = t ** (-kappa)
            log_eps_bar = eta * log_eps + (1.0 - eta) * log_eps_bar
            return (st, log_eps, hbar, log_eps_bar, t), a

        init = (state, log_eps0, jnp.zeros((), jd), log_eps0, jnp.zeros((), jd))
        (st, _, _, log_eps_bar, _), accs = lax.scan(body, init, keys)
        return st, log_eps_bar, accs

    def run(u0, key):
        k1, k2, k3 = jax.random.split(key, 3)
        s = jnp.ones((d,), jd)
        lp0, g0 = eval_v(u0, s)
        log_eps0 = jnp.log(jnp.asarray(min(1.0, 1.3 * d ** -0.25), jd))
        st, log_eps, acc1 = warm_window((u0, lp0, g0), jax.random.split(k1, n_half), s, log_eps0)
        # Cross-chain diagonal refinement (Welford-equivalent over C chains) in whitened u.
        u = st[0] * s
        s_new = jnp.clip(jnp.std(u, axis=0), 0.2, 5.0)
        v = u / s_new
        lpv, gv = eval_v(v, s_new)
        st, log_eps, acc2 = warm_window((v, lpv, gv), jax.random.split(k2, n_half), s_new, log_eps)
        eps = jnp.exp(log_eps)

        def samp(carry, key):
            carry, acc, div = hmc_step(carry, key, eps, s_new)
            return carry, (carry[0] * s_new, acc, div)

        _, (us, accs, divs) = lax.scan(samp, st, jax.random.split(k3, cfg.hmc_samples))
        thetas = mu_j + jnp.einsum("tcd,ed->tce", us, L_j)
        return thetas, accs, divs, eps, jnp.concatenate([acc1, acc2])

    return jax.jit(run)


# ---------------------------------------------------------------------------
# Kernel 2b: frozen-ladder tempered SMC from analytic q0 (K >= 2)
# ---------------------------------------------------------------------------


def _jnp_logq0(q0: DefensiveMixture, np_dtype: Any):
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp as jlse

    mus = jnp.asarray(q0.mus.astype(np_dtype))
    Ws = jnp.asarray(q0.Ws.astype(np_dtype))
    consts = []
    for k in range(q0.K):
        for lw, nu, s, c in q0._comp_table():
            consts.append((k, float(q0.log_pi[k] + lw + c - q0.logdetL[k]), nu, s))
    d = q0.dim

    def logq(x):
        terms = []
        for k, c, nu, s in consts:
            u = Ws[k] @ (x - mus[k])
            r2 = jnp.sum(u * u)
            terms.append(c - 0.5 * (nu + d) * jnp.log1p(r2 / (s * s * nu)))
        return jlse(jnp.stack(terms))

    return logq


def build_smc_kernel(lp_fn: Callable, q0: DefensiveMixture, betas: np.ndarray, cfg: CascadeConfig, np_dtype: Any):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.scipy.special import logsumexp as jlse

    logq = _jnp_logq0(q0, np_dtype)
    Lw = jnp.asarray(q0.pooled_within_sqrt_cov().astype(np_dtype))
    jd = Lw.dtype
    N = cfg.smc_particles
    d = q0.dim
    both = jax.vmap(lambda x: (jax.value_and_grad(lp_fn)(x), jax.value_and_grad(logq)(x)))

    def ev(x):
        (lp, glp), (lq, glq) = both(x)
        lp = jnp.where(jnp.isfinite(lp), lp, -jnp.inf)
        glp = jnp.where(jnp.isfinite(glp), glp, 0.0)
        return lp, glp, lq, glq

    def mutate(state, key, beta, eps):
        x, lp, glp, lq, glq = state

        def logpi(lp_, lq_):
            return (1.0 - beta) * lq_ + beta * lp_

        def grad_v(glp_, glq_):
            return ((1.0 - beta) * glq_ + beta * glp_) @ Lw  # L^T grad, row form

        def one(carry, k):
            x, lp, glp, lq, glq = carry
            kp, ka = jax.random.split(k)
            p = jax.random.normal(kp, (N, d), dtype=jd)
            xn, pn = x, p
            gv = grad_v(glp, glq)
            lpn, glpn, lqn, glqn = lp, glp, lq, glq
            for _ in range(cfg.smc_leapfrog):
                pn = pn + 0.5 * eps * gv
                xn = xn + eps * (pn @ Lw.T)
                lpn, glpn, lqn, glqn = ev(xn)
                gv = grad_v(glpn, glqn)
                pn = pn + 0.5 * eps * gv
            dH = (-logpi(lpn, lqn) + 0.5 * jnp.sum(pn * pn, 1)) - (-logpi(lp, lq) + 0.5 * jnp.sum(p * p, 1))
            dH = jnp.where(jnp.isfinite(dH), dH, jnp.inf)
            acc = jnp.minimum(1.0, jnp.exp(-dH))
            ok = jax.random.uniform(ka, (N,), dtype=jd) < acc
            sel = lambda a, b: jnp.where(ok.reshape((N,) + (1,) * (a.ndim - 1)), a, b)
            return (sel(xn, x), sel(lpn, lp), sel(glpn, glp), sel(lqn, lq), sel(glqn, glq)), jnp.mean(acc)

        state, accs = lax.scan(one, state, jax.random.split(key, cfg.smc_mutations))
        return state, jnp.mean(accs)

    def run(x0, key, betas_j):
        lp, glp, lq, glq = ev(x0)
        eps0 = jnp.asarray(min(1.0, 1.0 * d ** -0.25), jd)

        def step(carry, inp):
            state, logZ, eps, key = carry
            b_prev, b = inp
            x, lp, glp, lq, glq = state
            key, kr, km = jax.random.split(key, 3)
            inc = (b - b_prev) * (lp - lq)
            inc = jnp.where(jnp.isfinite(inc), inc, -jnp.inf)
            logZ = logZ + jlse(inc) - jnp.log(N)  # exact pre-resampling evidence update
            w = jnp.exp(inc - jlse(inc))
            pos = (jax.random.uniform(kr, (), dtype=jd) + jnp.arange(N, dtype=jd)) / N
            idx = jnp.clip(jnp.searchsorted(jnp.cumsum(w), pos), 0, N - 1)
            state = tuple(a[idx] for a in state)
            state, acc = mutate(state, km, b, eps)
            eps = eps * jnp.exp(jnp.clip(acc - 0.70, -0.5, 0.5))
            ess = 1.0 / jnp.sum(w * w)
            return (state, logZ, eps, key), (acc, ess / N)

        (state, logZ, eps, _), (accs, cess) = lax.scan(
            step, ((x0, lp, glp, lq, glq), jnp.zeros((), jd), eps0, key), (betas_j[:-1], betas_j[1:])
        )
        return state[0], logZ, accs, cess

    return jax.jit(run)


# ---------------------------------------------------------------------------
# Native vendor-neutral Vulkan (`wgpu` SHADER_F64) path via `libnumenomics_ffi.so`
# ---------------------------------------------------------------------------
#
# Zero-CUDA policy: this module never imports a CUDA runtime. The native path calls the Rust
# `VulkanCascadeEngine` (Vulkan SHADER_F64, CPU FP64 fallback inside Rust) through ctypes.
# JAX/XLA is kept only as the fallback for targets the native engine cannot express.

GPU_BACKEND_ENV = "NUMENOMICS_GPU_BACKEND"  # auto | vulkan | jax
_NATIVE_PARTICLES = 16_384


class VulkanFFI:
    """ctypes bridge to `numenomics_vulkan_probe_json` and the Vulkan cascade runners.

    `run` prefers `numenomics_run_vulkan_cascade_raw` (draws and log-weights written straight
    into preallocated NumPy buffers, only the small summary crosses as JSON) and falls back to
    `numenomics_run_vulkan_cascade_json` on an older library without the raw symbol.
    """

    def __init__(self, lib_path: str | Path) -> None:
        import ctypes

        from contenders_cascade import _native

        self._ct = ctypes
        self._native = _native
        lib = _native.load_cdll(lib_path)  # error / string-free signatures already bound
        self.lib = lib
        self.has_probe = hasattr(lib, "numenomics_vulkan_probe_json")
        self.has_raw = hasattr(lib, "numenomics_run_vulkan_cascade_raw")
        self.has_run = self.has_raw or hasattr(lib, "numenomics_run_vulkan_cascade_json")
        pvp = ctypes.POINTER(ctypes.c_void_p)
        dp, sz = ctypes.POINTER(ctypes.c_double), ctypes.c_size_t
        if self.has_probe:
            lib.numenomics_vulkan_probe_json.argtypes = [pvp, pvp]
            lib.numenomics_vulkan_probe_json.restype = ctypes.c_int
        if hasattr(lib, "numenomics_run_vulkan_cascade_json"):
            lib.numenomics_run_vulkan_cascade_json.argtypes = [ctypes.c_char_p, pvp, pvp]
            lib.numenomics_run_vulkan_cascade_json.restype = ctypes.c_int
        if self.has_raw:
            lib.numenomics_run_vulkan_cascade_raw.argtypes = [ctypes.c_char_p, dp, sz, dp, sz, pvp, pvp]
            lib.numenomics_run_vulkan_cascade_raw.restype = ctypes.c_int

    def _take_json(self, rc: int, out: Any, err: Any, fn: str) -> dict[str, Any]:
        if rc != 0:
            if out.value:
                self._native.take_string(self.lib, out)
            raise RuntimeError(f"{fn} failed (rc={rc}): {self._native.consume_error(self.lib, err)}")
        text = self._native.take_string(self.lib, out)
        return json.loads(text or "{}")

    def probe(self) -> dict[str, Any]:
        ct = self._ct
        out, err = ct.c_void_p(), ct.c_void_p()
        rc = self.lib.numenomics_vulkan_probe_json(ct.byref(out), ct.byref(err))
        return self._take_json(rc, out, err, "numenomics_vulkan_probe_json")

    def run(self, spec: dict[str, Any], n_particles: int, dim: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """``(draws (n, dim), log_weights (n,), summary)`` for one native Vulkan cascade run."""
        ct = self._ct
        spec_bytes = json.dumps(spec).encode("utf-8")
        out, err = ct.c_void_p(), ct.c_void_p()
        if not self.has_raw:
            res = self._take_json(
                self.lib.numenomics_run_vulkan_cascade_json(spec_bytes, ct.byref(out), ct.byref(err)),
                out, err, "numenomics_run_vulkan_cascade_json",
            )
            draws = np.asarray(res.pop("draws"), dtype=np.float64).reshape(-1, dim)
            lw = np.asarray(res.pop("log_weights"), dtype=np.float64)
            return draws, lw, res
        draws = np.empty((n_particles, dim), dtype=np.float64)
        lw = np.empty(n_particles, dtype=np.float64)
        dp = ct.POINTER(ct.c_double)
        rc = self.lib.numenomics_run_vulkan_cascade_raw(
            spec_bytes, draws.ctypes.data_as(dp), draws.size, lw.ctypes.data_as(dp), lw.size,
            ct.byref(out), ct.byref(err),
        )
        summary = self._take_json(rc, out, err, "numenomics_run_vulkan_cascade_raw")
        n = int(summary.get("n_draws", n_particles))
        n = min(max(n, 0), n_particles)
        return draws[:n], lw[:n], summary


_VULKAN_CACHE: list[VulkanFFI | None] = []


def get_vulkan_ffi() -> VulkanFFI | None:
    """Cached bridge when `libnumenomics_ffi.so` loads and exports the probe and a run symbol."""
    if _VULKAN_CACHE:
        return _VULKAN_CACHE[0]
    ffi: VulkanFFI | None = None
    try:
        from contenders_cascade._native import resolve_default_lib_path

        path = resolve_default_lib_path()
        if path.is_file():
            cand = VulkanFFI(path)
            ffi = cand if (cand.has_probe and cand.has_run) else None
    except Exception:  # noqa: BLE001 - missing/old library; never cache failures
        ffi = None
    if ffi is not None:
        _VULKAN_CACHE.append(ffi)
    return ffi


class UnsupportedTargetError(RuntimeError):
    """The target has no native Vulkan implementation and no CUDA-free fallback can run it."""


_CUDA_PLATFORMS = ("cuda", "gpu")  # "gpu" is the CUDA platform name in older JAX releases


def _cuda_free_jax() -> Any:
    """Import JAX pinned to the CPU platform; raise when any visible device is CUDA-backed.

    Zero-CUDA policy: the platform pin is applied before JAX initializes a backend (the env
    var before first import, the config flag otherwise). If another module already initialized
    a CUDA backend, the pin cannot take effect and the run is reported unsupported.
    """
    if "jax" not in sys.modules:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax

    try:
        jax.config.update("jax_platforms", "cpu")
    except Exception:  # noqa: BLE001, S110 - backend already initialized: the device check decides
        pass
    cuda = [str(dv) for dv in jax.devices() if str(dv.platform).lower() in _CUDA_PLATFORMS]
    if cuda:
        raise UnsupportedTargetError(
            "unsupported: target has no native Vulkan implementation and the only JAX backend "
            f"available is CUDA ({cuda}); gpu_cascade never executes on CUDA (zero-CUDA policy)"
        )
    return jax


_SOFTWARE_VULKAN_MARKERS = ("llvmpipe", "lavapipe", "swiftshader", "software")
_HARDWARE_DEVICE_TYPES = ("discretegpu", "integratedgpu", "virtualgpu")


def classify_native_device(summary: dict[str, Any], probe: dict[str, Any] | None) -> tuple[str, bool]:
    """``(device_label, hardware_vulkan_gpu)`` for one native run, derived honestly.

    The run executed on a hardware Vulkan GPU only when its execution path (`backend_used`) is
    pure Vulkan (contains ``vulkan``, no ``cpu``) AND the probed adapter is a hardware GPU (not
    ``Cpu``/``Other``/``None`` and not a software rasterizer such as llvmpipe/lavapipe/
    SwiftShader). The Rust ``device_label`` is not trusted: it says ``vulkan:gpu:`` for any
    Vulkan adapter, software ones included.
    """
    path = str(summary.get("backend_used", "")).lower()
    probe = probe or {}
    name = str(probe.get("adapter_name") or "")
    if not name:
        label = str(summary.get("device_label", ""))
        name = label.split(":", 2)[2] if label.count(":") >= 2 else "unknown"
    if "vulkan" not in path:
        return "cpu:fp64", False
    if "cpu" in path:
        return f"mixed:vulkan+cpu:{name}", False
    dev_type = str(probe.get("device_type", "")).lower()
    software = any(m in name.lower() or m in dev_type for m in _SOFTWARE_VULKAN_MARKERS)
    if software or dev_type not in _HARDWARE_DEVICE_TYPES:
        return f"vulkan:cpu:{name}", False
    return f"vulkan:gpu:{name}", True


def vulkan_probe() -> dict[str, Any] | None:
    """`numenomics_vulkan_probe_json` report (with `device_label`), or None when unavailable."""
    ffi = get_vulkan_ffi()
    if ffi is None:
        return None
    try:
        return ffi.probe()
    except Exception:  # noqa: BLE001
        return None


def _gpu_backend_choice() -> str:
    choice = os.environ.get(GPU_BACKEND_ENV, "auto").strip().lower()
    return choice if choice in ("auto", "vulkan", "jax") else "auto"


def _blr_laplace(X: np.ndarray, y: np.ndarray, prior_prec: float) -> tuple[np.ndarray, np.ndarray]:
    """FP64 Newton MAP + inverse Hessian for an isotropic-prior logistic regression."""
    d = X.shape[1]
    b = np.zeros(d)
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        w = np.maximum(p * (1.0 - p), 1e-12)
        g = X.T @ (y - p) - prior_prec * b
        h = (X.T * w) @ X + prior_prec * np.eye(d)
        step = np.linalg.solve(h, g)
        b = b + step
        if float(np.linalg.norm(step)) < 1e-11:
            break
    p = 1.0 / (1.0 + np.exp(-(X @ b)))
    w = np.maximum(p * (1.0 - p), 1e-12)
    return b, np.linalg.inv((X.T * w) @ X + prior_prec * np.eye(d))


def _diag_chart_ess_fraction(cov: np.ndarray, sd: np.ndarray, seed: int, m: int = 2048) -> float:
    """Pilot ESS/M of a diagonal Gaussian chart against the Laplace Gaussian (host NumPy, no
    target evaluations). The native engine only accepts diagonal charts, so a strongly
    correlated posterior is detected here instead of after a full native run."""
    rng = stage_rng(seed, "STAGE_GATE_PILOT")
    z = rng.standard_normal((m, sd.size))
    x = z * sd
    try:
        ch = np.linalg.cholesky(0.5 * (cov + cov.T))
    except np.linalg.LinAlgError:
        return 0.0
    from scipy.linalg import solve_triangular

    u = solve_triangular(ch, x.T, lower=True, check_finite=False)
    lw = -0.5 * np.sum(u * u, axis=0) - float(np.sum(np.log(np.diag(ch)))) + 0.5 * np.sum(z * z, axis=1) + float(np.sum(np.log(sd)))
    return ess_from_log_weights(lw) / m


def _is_exact_blr_target(target: Any) -> bool:
    """Exact-class + contract check for the isotropic-prior logistic-regression target."""
    try:
        from apin_eval.gpu_targets import GPULogisticRegressionTarget
    except Exception:  # noqa: BLE001 - no apin_eval: nothing maps natively
        return False
    if type(target) is not GPULogisticRegressionTarget:
        return False
    try:
        X = np.asarray(target.X, dtype=np.float64)
        y = np.asarray(target.y, dtype=np.float64)
        prior_sd = float(target.prior_sd)
        d = int(target.dim)
    except (AttributeError, TypeError, ValueError):
        return False
    if X.ndim != 2 or X.shape[1] != d or y.shape != (X.shape[0],) or not np.all((y == 0.0) | (y == 1.0)):
        return False
    if not (math.isfinite(prior_sd) and prior_sd > 0.0 and np.all(np.isfinite(X))):
        return False
    return True


def native_vulkan_spec(
    target: Any, seed: int, n_particles: int = _NATIVE_PARTICLES, min_ess_frac: float = 0.15
) -> dict[str, Any] | None:
    """JSON spec for `numenomics_run_vulkan_cascade_json`, or None when the target has no exact
    native form. Only data-defined targets map exactly (no Python callables cross the ABI).

    Only `apin_eval.gpu_targets.GPULogisticRegressionTarget` maps (to
    `BayesianLogisticRegression`), verified by exact class and finite data/prior shape
    (zero target-evaluation fingerprinting); any other object, even one exposing `X`, `y`,
    `prior_sd`, is unsupported (None).
    """
    if not _is_exact_blr_target(target):
        return None
    X = np.ascontiguousarray(target.X, dtype=np.float64)
    y = np.ascontiguousarray(target.y, dtype=np.float64)
    n_obs, d = X.shape
    prec = 1.0 / float(target.prior_sd) ** 2
    mu, cov = _blr_laplace(X, y, prec)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    cov_sym = 0.5 * (cov + cov.T)
    chol: np.ndarray | None = None
    try:
        chol = np.linalg.cholesky(cov_sym)
    except np.linalg.LinAlgError:
        try:
            jitter = 1e-10 * float(np.mean(np.diag(cov_sym)) + 1.0)
            chol = np.linalg.cholesky(cov_sym + jitter * np.eye(d))
        except np.linalg.LinAlgError:
            chol = None
    chart: dict[str, Any] = {"weight": 1.0, "center": mu.tolist(), "diag_scale": sd.tolist()}
    if chol is not None and np.all(np.isfinite(chol)) and np.all(np.diag(chol) > 0.0):
        chart["chol_lower"] = np.ascontiguousarray(np.tril(chol), dtype=np.float64).ravel().tolist()
    elif _diag_chart_ess_fraction(cov, sd, seed) < min_ess_frac:
        return None  # Cholesky failed and diagonal chart cannot cover posterior correlation
    return {
        "target": {"BayesianLogisticRegression": {
            "x_flat": X.ravel().tolist(), "y": y.tolist(), "n_obs": int(n_obs), "dim": int(d), "prior_precision": prec,
        }},
        "proposal_charts": [chart],
        "config": {
            "n_particles": int(n_particles), "n_chains": 16, "n_hmc_steps": 0, "n_leapfrog": 8, "step_size": 0.15,
            "seed": int(derive_stage_seed(seed, "STAGE_TIER0_PROD")), "prefer_vulkan": True, "adapter_index": None,
        },
    }


def run_native_vulkan(target: Any, seed: int, cfg: CascadeConfig) -> tuple[np.ndarray | None, dict[str, Any]] | None:
    """Native Rust Vulkan/FP64 defensive IS. Returns None (caller falls back) when the target is
    not natively expressible, the library is missing, or the IS gate (PSIS k_hat, ESS) fails."""
    ffi = get_vulkan_ffi()
    if ffi is None:
        return None
    t_start = time.perf_counter()
    spec = native_vulkan_spec(target, seed, min_ess_frac=cfg.gate_ess_frac_min)
    if spec is None:
        return None
    d = int(spec["target"]["BayesianLogisticRegression"]["dim"])
    draws, lw, res = ffi.run(spec, int(spec["config"]["n_particles"]), d)
    try:
        probe = ffi.probe()
    except Exception:  # noqa: BLE001 - no adapter info: cannot verify hardware execution
        probe = None
    device_label, hw_gpu = classify_native_device(res, probe)
    lw = np.where(np.isnan(lw), -np.inf, lw)
    _, khat = psis(lw)
    ess = ess_from_log_weights(lw)
    gate_ok = bool(khat < cfg.gate_khat_max and ess >= cfg.gate_ess_frac_min * len(lw) and log_weight_error(lw, len(draws)) is None)
    meta: dict[str, Any] = {
        "method_id": METHOD_ID,
        "backend": "native_vulkan",
        "device_label": device_label,
        "vulkan_hardware_gpu": hw_gpu,
        "native_device_label_raw": res.get("device_label"),
        "adapter_name": (probe or {}).get("adapter_name"),
        "adapter_device_type": (probe or {}).get("device_type"),
        "backend_used": res.get("backend_used"),
        "route": "native_tier0",
        "dtype": "float64",
        "dim": d,
        "n_draws": len(draws),
        "log_Z_hat": _log_mean_exp(lw),
        "prod_khat": float(khat),
        "prod_ess": float(ess),
        "native_elapsed_ms": float(res.get("elapsed_ms", 0.0)),
        "native_abi": "raw" if ffi.has_raw else "json",
        "native_gate_passed": gate_ok,
        "diagnostic_status": "clean" if gate_ok else "flagged",
        "log_weights": lw,
        "wall_seconds": time.perf_counter() - t_start,
    }
    # On a failed gate the meta still comes back (draws=None) so the caller can report it.
    return (draws, meta) if gate_ok else (None, meta)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def run_gpu_cascade(
    target: Any,
    seed: int,
    dtype: str = "float64",
    *,
    config: CascadeConfig | None = None,
    lp_fn: Callable[[Any], Any] | None = None,
    dim: int | None = None,
    **overrides: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the GPU Cascade once. Returns `(draws, meta)`.

    `meta["log_weights"]` holds raw importance log-weights for Tier-0 (None for
    equal-weight MCMC/SMC output); pass both to `RunSubmission` / `GPUWorkerResult`.
    `target` may be any `apin_eval.gpu_targets` target; or pass `lp_fn` + `dim`.
    """
    t_start = time.perf_counter()
    cfg = replace(config or CascadeConfig(), **overrides)
    if dtype not in ("float64", "float32"):
        raise ValueError(f"dtype must be float64 or float32, got {dtype!r}")
    backend = _gpu_backend_choice()
    native_note: dict[str, Any] | None = None
    if backend == "vulkan" and (lp_fn is not None or dtype != "float64" or cfg.force_route is not None):
        raise RuntimeError(
            f"{GPU_BACKEND_ENV}=vulkan requires float64, target-backed spec (lp_fn=None), "
            f"and force_route=None (got dtype={dtype!r}, lp_fn={lp_fn is not None}, force_route={cfg.force_route!r})"
        )
    if lp_fn is None and dtype == "float64" and backend != "jax" and cfg.force_route is None:
        try:
            native = run_native_vulkan(target, seed, cfg)
        except Exception as exc:  # noqa: BLE001 - reported in meta, JAX fallback below
            native, native_note = None, {"native_error": f"{type(exc).__name__}: {exc}"}
        if native is not None:
            draws_n, meta_n = native
            hw_gpu = bool(meta_n.get("vulkan_hardware_gpu"))
            if draws_n is not None and (hw_gpu or backend == "auto"):
                # auto keeps a gated CPU/software-Vulkan result, honestly labelled by
                # `classify_native_device` (never vulkan:gpu:); forced vulkan needs hardware
                meta_n["wall_seconds"] = time.perf_counter() - t_start
                return draws_n, meta_n
            native_note = {k: meta_n[k] for k in ("device_label", "backend_used", "prod_khat", "prod_ess", "native_gate_passed")}
        if backend == "vulkan":
            raise RuntimeError(
                f"{GPU_BACKEND_ENV}=vulkan but no gated run executed on a hardware Vulkan GPU "
                f"(CpuReference / software Vulkan / failed gate / unsupported target): {native_note}"
            )
    jax = _cuda_free_jax()  # zero-CUDA: CPU-only JAX, raises UnsupportedTargetError on CUDA
    if lp_fn is None:
        from apin_eval.gpu_targets import make_jax_log_density

        lp_fn = make_jax_log_density(target, dtype=dtype)
    elif dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    d = int(dim if dim is not None else target.dim)
    np_dtype = np.float64 if dtype == "float64" else np.float32
    timings: dict[str, float] = {}

    oracle = Kernel1Oracle(lp_fn, d, cfg.batch_size, dtype)
    t0 = time.perf_counter()
    q0, geo = build_geometry(oracle, stage_rng(seed, "STAGE_SCOUT"), cfg, dtype)
    timings["phase1_geometry_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    gate, lw_pilot = routing_gate(oracle, q0, stage_rng(seed, "STAGE_GATE_PILOT"), cfg)
    timings["phase2_gate_s"] = time.perf_counter() - t0

    route = cfg.force_route or ("tier0" if gate.passed else ("hmc" if q0.K == 1 else "smc"))
    meta: dict[str, Any] = {
        "method_id": METHOD_ID,
        "backend": "jax",
        "jax_platform": "cpu",
        "device_label": "cpu:jax",
        "native_attempt": native_note,
        "route": route,
        "route_forced": cfg.force_route is not None,
        "dtype": dtype,
        "dim": d,
        "geometry": geo,
        "q0": q0.to_dict(),
        "gate": asdict(gate),
    }
    kernel2 = None
    t0 = time.perf_counter()
    if route == "tier0":
        x, _ = q0.sample(stage_rng(seed, "STAGE_TIER0_PROD"), gate.m_prod, stratified_antithetic=True)
        lp, _ = oracle(x)
        lw = lp - q0.log_prob(x)
        lw = np.where(np.isnan(lw), -np.inf, lw)
        weight_error = log_weight_error(lw, len(x))
        _, khat_prod = psis(lw)
        ess = ess_from_log_weights(lw)
        draws, log_weights = x, lw
        meta.update(
            n_draws=len(x),
            log_Z_hat=_log_mean_exp(lw),
            prod_khat=float(khat_prod),
            prod_ess=float(ess),
            diagnostic_status="clean" if (khat_prod < cfg.gate_khat_max and ess >= 0.5 * cfg.target_ess) else "flagged",
        )
        if weight_error is not None:
            meta.update(log_Z_hat=float("-inf"), diagnostic_status="invalid", invalid_reason=weight_error)
    elif route == "hmc":
        chart = int(np.argmax(q0.log_pi))
        init = overdispersed_inits(oracle, q0, stage_rng(seed, "STAGE_NUTS"), cfg.hmc_chains, cfg.init_temper)
        u0 = ((init - q0.mus[chart]) @ q0.Ws[chart].T).astype(np_dtype)
        kernel2 = build_hmc_kernel(lp_fn, q0.mus[chart], q0.Ls[chart], cfg, np_dtype)
        th, accs, divs, eps, wacc = kernel2(u0, _raw_jax_key(seed, "STAGE_NUTS"))
        th = np.asarray(th, dtype=np.float64)  # (T, C, d)
        chains = np.transpose(th, (1, 0, 2))
        draws, log_weights = chains.reshape(-1, d), None
        rhat = split_rhat(chains)
        ess = min_bulk_ess(chains)
        n_div = int(np.asarray(divs).sum())
        min_w = min_within_chain_var(chains)
        meta.update(
            n_draws=len(draws),
            hmc_step_size=float(eps),
            hmc_accept=float(np.mean(np.asarray(accs))),
            hmc_warmup_accept=float(np.mean(np.asarray(wacc)[-20:])),
            divergences=n_div,
            rhat_max=rhat,
            ess_bulk_min=ess,
            min_within_chain_var=min_w,
            zero_variance_chains=bool(not (min_w > ZERO_VARIANCE_EPS)),
            diagnostic_status=hmc_diagnostic_status(rhat, n_div, min_w),
        )
    elif route == "smc":
        betas = smc_ladder_from_pilot(lw_pilot, cfg.smc_cess, cfg.smc_max_temps, cfg.smc_min_temps)
        x0, _ = q0.sample(stage_rng(seed, "STAGE_SMC_PROD"), cfg.smc_particles)
        kernel2 = build_smc_kernel(lp_fn, q0, betas, cfg, np_dtype)
        xs, logZ, accs, cess = kernel2(x0.astype(np_dtype), _raw_jax_key(seed, "STAGE_SMC_PROD"), betas.astype(np_dtype))
        draws, log_weights = np.asarray(xs, dtype=np.float64), None
        accs = np.asarray(accs)
        meta.update(
            n_draws=len(draws),
            n_temps=len(betas),
            log_Z_hat=float(logZ),
            smc_min_accept=float(accs.min()),
            smc_min_cess=float(np.asarray(cess).min()),
            diagnostic_status="clean" if float(accs.min()) >= 0.2 else "flagged",
        )
    else:
        raise ValueError(f"unknown route {route!r}")
    timings["phase3_production_s"] = time.perf_counter() - t0
    k2 = 0
    if kernel2 is not None:
        try:
            k2 = int(kernel2._cache_size())
        except Exception:
            k2 = -1
    meta.update(
        log_weights=log_weights,
        kernel1_launches=oracle.launches,
        kernel1_rows=oracle.rows,
        xla_programs_compiled={"kernel1": oracle.compiled_programs(), "kernel2": k2},
        timings=timings,
        wall_seconds=time.perf_counter() - t_start,
    )
    if not np.all(np.isfinite(draws)):
        meta["diagnostic_status"] = "invalid"
        meta.setdefault("invalid_reason", "non-finite draws")
    return draws, meta


# ---------------------------------------------------------------------------
# Adapters for apin_eval.gpu_t4 and scripts/colab_bench_gpu_t4.py
# ---------------------------------------------------------------------------


def log_weight_error(log_weights: np.ndarray | None, n: int) -> str | None:
    """`None` if `log_weights` is a valid scorer weighting for `n` draws, else the reason.

    Delegates to `apin_eval.metrics.normalize_weights` (the referee's own normalizer), so
    zero total mass (all `-inf`), NaN, `+inf` and shape mismatches are rejected exactly as
    the scorer would reject them.
    """
    from apin_eval.metrics import normalize_weights

    try:
        normalize_weights(n, log_weights)
    except ValueError as exc:
        return f"invalid log_weights: {exc}"
    return None


def systematic_resample(draws: np.ndarray, log_weights: np.ndarray | None, n_out: int, seed: int) -> np.ndarray:
    """Equal-weight systematic resample. Raises `ValueError` on zero-mass / invalid weights."""
    if log_weights is None:
        return draws
    from apin_eval.metrics import normalize_weights

    w = normalize_weights(len(draws), log_weights)  # raises on all -inf / NaN / +inf
    rng = stage_rng(seed, "STAGE_BRIDGE")
    pos = (rng.random() + np.arange(n_out)) / n_out
    idx = np.minimum(np.searchsorted(np.cumsum(w), pos), len(draws) - 1)
    return draws[idx]


def colab_runner(target: Any, seed: int, dtype: str = "float64") -> tuple[np.ndarray, float]:
    """`fn(target, seed) -> (draws, wall_s)` drop-in for `colab_bench_gpu_t4.run_gpu_posterior`.

    That runner builds `RunSubmission` without log-weights, so Tier-0 output is
    systematically resampled to equal weights here; prefer `make_run_submission`.
    Wall time includes JIT compilation (cold in-process, no warm-up run)."""
    draws, meta = run_gpu_cascade(target, seed, dtype)
    out = systematic_resample(draws, meta["log_weights"], len(draws), seed)
    return out, float(meta["wall_seconds"])


COLAB_RUNNER_SPEC = (
    METHOD_ID,
    "contender",
    "fp64",
    "cold_in_process",
    "whitebox",
    "Numenomics Cascade GPU path: batched L-BFGS scout + chord-merged Laplace charts -> defensive "
    "t-mixture q0 -> PSIS/ESS/shell routing gate -> Tier-0 IS, else fused-scan HMC (K=1) or "
    "frozen-ladder tempered SMC (K>=2); <= 2 XLA programs per run.",
    colab_runner,
)


def make_run_submission(target: Any, seed: int, run_id: int, dtype: str = "float64"):
    """Weighted `RunSubmission` (keeps raw Tier-0 log-weights) for `apin_eval.scorer`."""
    from apin_eval.contracts import RunSubmission

    try:
        draws, meta = run_gpu_cascade(target, seed, dtype)
    except Exception as exc:  # reported, never hidden
        return RunSubmission(case_id=target.case_id, method_id=METHOD_ID, run_id=run_id, wall_seconds=0.0,
                             status="crash", error=f"{type(exc).__name__}: {exc}"), None
    err = _output_error(draws, meta)
    ok = err is None
    return (
        RunSubmission(
            case_id=target.case_id,
            method_id=METHOD_ID,
            run_id=run_id,
            wall_seconds=float(meta["wall_seconds"]),
            status="ok" if ok else "invalid",
            draws=draws if ok else None,
            log_weights=meta["log_weights"] if ok else None,
            error=err,
        ),
        meta,
    )


def _output_error(draws: np.ndarray, meta: dict[str, Any]) -> str | None:
    """Reason the run's output is unscorable (invalid draws or zero-mass weights), else None."""
    if meta.get("diagnostic_status") == "invalid":
        return str(meta.get("invalid_reason") or "invalid output")
    err = log_weight_error(meta.get("log_weights"), len(draws))
    if err is not None:
        meta["diagnostic_status"] = "invalid"
        meta["invalid_reason"] = err
    return err


def make_worker_result(target: Any, seed: int, run_id: int, *, parent_wall_seconds: float | None = None,
                       dtype: str = "float64", pair_index: int = 0, pair_order_label: str = "candidate_first"):
    """`GPUWorkerResult` for `apin_eval.gpu_t4.worker_result_to_submission`."""
    from apin_eval.gpu_t4 import GPUWorkerResult, collect_gpu_telemetry

    tel = collect_gpu_telemetry()
    try:
        draws, meta = run_gpu_cascade(target, seed, dtype)
        err = _output_error(draws, meta)
        outcome = "ok" if err is None else "invalid"
    except Exception as exc:
        draws, meta = None, {"wall_seconds": 0.0, "log_weights": None}
        msg = f"{type(exc).__name__}: {exc}"
        outcome, err = ("oom" if "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg else "crash"), msg
    return GPUWorkerResult(
        case_id=target.case_id,
        method_id=METHOD_ID,
        run_id=run_id,
        pair_index=pair_index,
        pair_order_label=pair_order_label,
        precision_mode="fp64" if dtype == "float64" else "fp32",
        effective_dtype=dtype,
        accumulation_dtype=dtype,
        parent_wall_seconds=float(parent_wall_seconds if parent_wall_seconds is not None else meta["wall_seconds"]),
        worker_compile_and_run_seconds=float(meta["wall_seconds"]),
        outcome=outcome,  # type: ignore[arg-type]
        telemetry=tel,
        draws=draws,
        log_weights=meta.get("log_weights"),
        error=err,
    )


def worker_devices(meta: dict[str, Any]) -> list[str]:
    """Devices the run actually executed on: the honest native `device_label` (e.g.
    ``vulkan:gpu:Tesla T4`` or ``cpu:fp64``) for the Rust path, else the CPU-only JAX devices."""
    if meta.get("backend") == "native_vulkan":
        return [str(meta.get("device_label", "cpu:fp64"))]
    jax = _cuda_free_jax()
    return [f"{dv.platform}:{getattr(dv, 'device_kind', dv)}" for dv in jax.devices()]


def _json_meta(meta: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in meta.items() if k != "log_weights"}
    return json.loads(json.dumps(out, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def _build_target(case: str, scale: str):
    from apin_eval.gpu_targets import build_gpu_t4_targets

    for t in build_gpu_t4_targets(scale=scale):  # type: ignore[arg-type]
        if t.case_id.startswith(case) or case in t.case_id:
            return t
    raise SystemExit(f"no target matching {case!r} at scale {scale!r}")


def main(argv: list[str] | None = None) -> int:
    """Cold-subprocess worker: `python contenders_cascade/gpu_cascade.py --case gpu_blr --out r.npz`."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, help="case-id prefix, e.g. gpu_blr | gpu_hier | gpu_highd")
    ap.add_argument("--scale", default="t4", choices=("t4", "smoke"))
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    ap.add_argument("--out", default=None, help="optional .npz path for draws + log_weights")
    a = ap.parse_args(argv)
    target = _build_target(a.case, a.scale)
    draws, meta = run_gpu_cascade(target, a.seed, a.dtype)
    err = _output_error(draws, meta)
    devices = worker_devices(meta)
    if a.out:
        lw = meta["log_weights"]
        np.savez(a.out, draws=draws, log_weights=lw if lw is not None else np.zeros(0),
                 has_log_weights=np.asarray(lw is not None))
    print(json.dumps({"case_id": target.case_id, "worker_devices": devices, "output_error": err, **_json_meta(meta)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
