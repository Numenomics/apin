"""Paired lighthouse evaluation on verifier-owned training, test and reference banks.

Track A only exposes frozen simulations and schema to estimators. Track C may
add a query oracle. Track D changes the test distribution without refitting.
"""

from __future__ import annotations

import gc
import importlib
import inspect
import math
import os
import sys
import time
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import combinations
from typing import Any, ClassVar, Literal

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, log_expit, logsumexp, ndtr
from scipy.stats import kstest, norm, truncnorm

from .metrics import normalize_weights, weighted_quantile
from .mmd import median_bandwidths, weighted_mmd
from .prism_tempering import tempered_resample
from .rusage import current_process_max_rss_mb
from .sbi import (
    DEFAULT_K_GRID,
    AmortizedNPESolver,
    FrozenArtifact,
    GenerativeFamily,
    LocalStratumReport,
    ObservationOracle,
    PriorOnlyNegativeControl,
    RepeatedBenchmarkReport,
    RepeatedInferenceOutput,
    RepeatedMethod,
    RepeatedMethodReport,
    RepeatedPairedDiff,
    _assign_observation_strata,
    make_amortized_gaussian_linear_family,
    make_amortized_nonlinear_harmonic_family,
    make_slcp_family,
    make_stochastic_sir_family,
    make_two_moons_family,
    weighted_energy_score,
)
from .sbi_contracts import (
    PosteriorCapability,
    SimulationBudgetLedger,
    assert_normalized_posterior_eligible,
    enforce_capability_output,
    infer_effective_cpu_cores,
    method_capability,
    pin_sbi_threads,
    resolve_hardware_profile,
    track_jax_compile_seconds,
)
from .sbi_diagnostics import (
    compute_conformal_triple,
    compute_modrak_sbc,
    compute_tarp,
    mlp_c2st_accuracy,
    mode_mass_recovery,
)

SupportKind = Literal["unbounded", "bounded", "lower", "upper"]
ObsKind = Literal["dense", "exchangeable_set", "sequence_1d", "nested_set"]
SplitTag = Literal["dev", "holdout", "frontier"]
RefTier = Literal["analytical", "numerical", "approximate", "none"]


@dataclass(frozen=True)
class ParamBound:
    """Declared coordinate support for one parameter dimension."""

    kind: SupportKind = "unbounded"
    lo: float = -math.inf
    hi: float = math.inf

    def contains(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.kind == "unbounded":
            return np.isfinite(arr)
        if self.kind == "bounded":
            return np.isfinite(arr) & (arr >= self.lo) & (arr <= self.hi)
        if self.kind == "lower":
            return np.isfinite(arr) & (arr > self.lo)
        if self.kind == "upper":
            return np.isfinite(arr) & (arr < self.hi)
        raise ValueError(f"unknown support kind {self.kind!r}")

    def ffi_code(self) -> int:
        return {"unbounded": 0, "bounded": 1, "lower": 2, "upper": 3}[self.kind]


@dataclass(frozen=True)
class StructuredFamily:
    """Generative family enriched with declared support geometry, observation schema, and reference oracle."""

    base: GenerativeFamily
    param_bounds: tuple[ParamBound, ...]
    obs_kind: ObsKind = "dense"
    item_dim: int = 1
    split: SplitTag = "dev"
    variable_n_range: tuple[int, int] | None = None
    simulate_set: Callable[[np.ndarray, int, np.random.Generator], np.ndarray] | None = None
    reference_posterior: Callable[[np.ndarray, int, np.random.Generator], np.ndarray] | None = None
    shifted_prior_sample: Callable[[int, np.random.Generator], np.ndarray] | None = None
    shifted_prior_log_density: Callable[[np.ndarray], float] | None = None
    mode_labeller: Callable[[np.ndarray], np.ndarray] | None = None
    ref_tier: RefTier | None = None
    misspecified_simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None
    robust_pseudo_true: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if len(self.param_bounds) != self.base.theta_dim:
            raise ValueError(f"param_bounds len {len(self.param_bounds)} != theta_dim {self.base.theta_dim}")
        if self.obs_kind != "dense" and self.base.obs_dim % self.item_dim != 0:
            raise ValueError(f"obs_dim {self.base.obs_dim} not divisible by item_dim {self.item_dim}")

    @property
    def resolved_ref_tier(self) -> RefTier:
        """Explicit reference-posterior fidelity tier (`analytical`, `numerical`, `approximate`, or `none`)."""
        if self.ref_tier is not None:
            return self.ref_tier
        return "none" if self.reference_posterior is None else "numerical"

    @property
    def family_id(self) -> str:
        return self.base.family_id

    @property
    def theta_dim(self) -> int:
        return self.base.theta_dim

    @property
    def obs_dim(self) -> int:
        return self.base.obs_dim

    def in_support_mask(self, draws: np.ndarray) -> np.ndarray:
        arr = np.asarray(draws, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        mask = np.ones(arr.shape[0], dtype=bool)
        for j, b in enumerate(self.param_bounds):
            mask &= b.contains(arr[:, j])
        return mask

    def reshape_structured(self, y: np.ndarray) -> np.ndarray:
        """Convert flat observation row(s) into `(batch, n_items, item_dim)` or `(n_items, item_dim)`."""
        arr = np.asarray(y, dtype=np.float64)
        if self.obs_kind == "dense":
            return arr
        if arr.ndim == 1:
            n_items = arr.size // self.item_dim
            return arr.reshape(n_items, self.item_dim)
        if arr.ndim == 2:
            n_items = arr.shape[1] // self.item_dim
            return arr.reshape(arr.shape[0], n_items, self.item_dim)
        return arr


@dataclass(frozen=True)
class SharedSupportBijection:
    """Map the open support to R^d. Densities add the forward log determinant."""

    bounds: tuple[ParamBound, ...]

    def forward(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        if x.shape[-1] != len(self.bounds):
            raise ValueError("theta dimension does not match bounds")
        w = x.copy()
        ld = np.zeros(x.shape[:-1])
        with np.errstate(divide="ignore", invalid="ignore"):
            for j, b in enumerate(self.bounds):
                if b.kind == "bounded":
                    a, c = np.log(x[..., j] - b.lo), np.log(b.hi - x[..., j])
                    w[..., j] = a - c
                    ld += math.log(b.hi - b.lo) - a - c
                elif b.kind == "lower":
                    w[..., j] = np.log(x[..., j] - b.lo)
                    ld -= w[..., j]
                elif b.kind == "upper":
                    w[..., j] = -np.log(b.hi - x[..., j])
                    ld += w[..., j]
        return w, np.where(np.isfinite(w).all(axis=-1), ld, -np.inf)

    def inverse(self, w: np.ndarray) -> np.ndarray:
        x = np.array(w, dtype=np.float64, copy=True)
        if x.shape[-1] != len(self.bounds) or not np.isfinite(x).all():
            raise ValueError("invalid unconstrained posterior coordinates")
        for j, b in enumerate(self.bounds):
            z = x[..., j]
            if b.kind == "bounded":
                x[..., j] = np.clip(
                    b.lo + (b.hi - b.lo) * expit(z), np.nextafter(b.lo, b.hi), np.nextafter(b.hi, b.lo)
                )
            elif b.kind == "lower":
                x[..., j] = np.maximum(b.lo + np.exp(np.minimum(z, 709)), np.nextafter(b.lo, np.inf))
            elif b.kind == "upper":
                x[..., j] = np.minimum(b.hi - np.exp(np.minimum(-z, 709)), np.nextafter(b.hi, -np.inf))
        return x

    def log_prob(self, theta, log_q_w):
        w, ld = self.forward(theta)
        return float(log_q_w(w) + ld) if np.isfinite(ld) else -math.inf

    def inverse_geometry(self, z):
        """Return log |d theta/d z|, its diagonal Jacobian and the log-det gradient."""
        z = np.asarray(z, dtype=np.float64)
        log_diag = np.zeros_like(z)
        grad = np.zeros_like(z)
        for j, b in enumerate(self.bounds):
            x = z[..., j]
            if b.kind == "bounded":
                log_diag[..., j] = math.log(b.hi - b.lo) - np.logaddexp(0, x) - np.logaddexp(0, -x)
                grad[..., j] = 1 - 2 * expit(x)
            elif b.kind in ("lower", "upper"):
                sign = 1 if b.kind == "lower" else -1
                log_diag[..., j] = sign * x
                grad[..., j] = sign
        return log_diag.sum(-1), np.exp(np.minimum(log_diag, 709)), grad


def _freeze(a):
    # A bytes owner also prevents callers from re-enabling WRITEABLE.
    a = np.asarray(a, dtype=np.float64)
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _set_features(rows):
    """Fixed view for vector-only models. Preserve N, scale, tails and cross moments."""
    return np.stack(
        [
            np.concatenate(
                (
                    [np.log1p(len(x))],
                    x.mean(0),
                    x.std(0),
                    np.quantile(x, [0, 0.1, 0.5, 0.9, 1], axis=0).ravel(),
                    (x.T @ x / len(x)).ravel(),
                )
            )
            for x in rows
        ]
    )


def _pad(rows, width=0):
    y = np.full((len(rows), max(width, max(map(len, rows))), rows[0].shape[-1]), np.nan)
    for i, row in enumerate(rows):
        y[i, : len(row)] = row
    return y


@dataclass(frozen=True)
class SharedSimulationBank:
    """The entire training interface. No family, prior, simulator, or reference handles."""

    family_id: str
    param_bounds: tuple[ParamBound, ...]
    obs_kind: ObsKind
    item_dim: int
    thetas: np.ndarray
    ys_dense: np.ndarray
    ys_fixed: np.ndarray
    _sets: tuple[np.ndarray, ...] | None = None

    @property
    def ys_sets(self) -> list[np.ndarray] | None:
        return None if self._sets is None else list(self._sets)

    @property
    def n_sim(self):
        return len(self.thetas)

    @property
    def variable_n(self):
        return self.ys_dense.ndim == 3

    @property
    def lengths(self):
        if not self.variable_n:
            return None
        return np.fromiter(map(len, self._sets), dtype=int, count=self.n_sim)

    @property
    def theta_dim(self):
        return self.thetas.shape[1]

    @classmethod
    def generate(cls, sf: StructuredFamily, n_sim: int, rng: np.random.Generator):
        if n_sim < 1:
            raise ValueError("empty simulation budget")
        # A prior may draw one column at a time. Generate rows in a fixed order
        # and keep the length stream independent of the number of prior draws.
        prior_rng, length_rng, sim_rng = rng.spawn(3)
        theta = _freeze(np.concatenate([sf.base.sample_prior(1, prior_rng) for _ in range(n_sim)]))
        if theta.shape != (n_sim, sf.theta_dim) or not sf.in_support_mask(theta).all():
            raise ValueError("invalid training parameters")

        if sf.variable_n_range:
            if sf.simulate_set is None:
                raise ValueError("variable-N family requires a set simulator")
            lo, hi = sf.variable_n_range
            lengths = length_rng.integers(lo, hi + 1, n_sim)
            padded = np.full((n_sim, hi, sf.item_dim), np.nan)
            for i, n in enumerate(lengths):
                padded[i, :n] = sf.simulate_set(theta[i], int(n), sim_rng)
            dense = _freeze(padded)
            sets = tuple(row[:n] for row, n in zip(dense, lengths))
            fixed = _freeze(_set_features(sets))
        else:
            # Size-dependent random draws in multi-step simulators must not
            # change a previous observation when the bank grows by one row.
            dense = fixed = _freeze(np.concatenate([sf.base.simulate(row[None], sim_rng) for row in theta]))
            sets = None if sf.obs_kind == "dense" else tuple(dense.reshape(n_sim, -1, sf.item_dim))
        if fixed.ndim != 2 or len(fixed) != n_sim or not np.isfinite(fixed).all():
            raise ValueError("invalid training observations")
        return cls(sf.family_id, sf.param_bounds, sf.obs_kind, sf.item_dim, theta, dense, fixed, sets)


def build_shared_simulation_bank(sf: StructuredFamily, n_sim: int, seed: int) -> SharedSimulationBank:
    return SharedSimulationBank.generate(sf, n_sim, np.random.default_rng(seed))


class _FrozenQueryFamilyProxy:
    """Legacy schema facade. Never retain the real family, even indirectly."""

    access = "simulator"
    arena = "sbi"
    has_log_density = prior_full_support = False
    prior_log_density = likelihood_log_density = None

    def __init__(self, bank):
        self.family_id = bank.family_id
        self.theta_dim = bank.theta_dim
        self.obs_dim = bank.ys_fixed.shape[1]
        self.param_bounds, self.obs_kind, self.item_dim = bank.param_bounds, bank.obs_kind, bank.item_dim

    def _blocked(self, *args, **kwargs):
        raise RuntimeError(
            f"Track-A frozen artifact violation on {self.family_id!r}: use the shared bank only"
        )

    sample_prior = simulate = make_oracle = _blocked


def _two_moons_reference_posterior(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Exact inverse-transform draw from the Two Moons posterior (truncated on `[-1, 1]^2`)."""
    y = np.asarray(y_obs, dtype=np.float64).reshape(2)
    collected: list[np.ndarray] = []
    needed = int(n_draws)
    while sum(c.shape[0] for c in collected) < needed:
        m = max(needed * 4, 1024)
        a = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=m)
        r = rng.normal(0.1, 0.01, size=m)
        p0 = r * np.cos(a) + 0.25
        p1 = r * np.sin(a)
        # x1 = p1 + (-th0 + th1) / sqrt(2) => -th0 + th1 = sqrt(2) * (y1 - p1)
        s_abs = math.sqrt(2.0) * (p0 - y[0])
        d_val = math.sqrt(2.0) * (y[1] - p1)
        pos_mask = s_abs >= 0.0
        if not np.any(pos_mask):
            continue
        s_abs = s_abs[pos_mask]
        d_val = d_val[pos_mask]
        signs = rng.choice([-1.0, 1.0], size=s_abs.size)
        s_signed = signs * s_abs
        th0 = 0.5 * (s_signed - d_val)
        th1 = 0.5 * (s_signed + d_val)
        cand = np.column_stack([th0, th1])
        inside = np.all((cand >= -1.0) & (cand <= 1.0), axis=1)
        if np.any(inside):
            collected.append(cand[inside])
    return np.vstack(collected)[:needed]


def _slcp_log_joint_batch(thetas: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
    """Exact SLCP log joint density on `[-3, 3]^5` matching `make_slcp_family`."""
    th = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
    y = np.asarray(y_obs, dtype=np.float64).reshape(4, 2)
    inside = np.all((th >= -3.0) & (th <= 3.0), axis=1)
    out = np.full(th.shape[0], -np.inf, dtype=np.float64)
    if not np.any(inside):
        return out
    ti = th[inside]
    mu0 = ti[:, 0:1]
    mu1 = ti[:, 1:2]
    s1 = ti[:, 2:3] ** 2 + 1e-4
    s2 = ti[:, 3:4] ** 2 + 1e-4
    rho = np.tanh(ti[:, 4:5])
    one_m_r2 = np.maximum(1.0 - rho * rho, 1e-8)

    d0 = (y[None, :, 0] - mu0) / s1
    d1 = (y[None, :, 1] - mu1) / s2
    quad = np.sum((d0 * d0 - 2.0 * rho * d0 * d1 + d1 * d1) / one_m_r2, axis=1)
    log_norm = -4.0 * (
        math.log(2.0 * math.pi) + np.log(s1[:, 0]) + np.log(s2[:, 0]) + 0.5 * np.log(one_m_r2[:, 0])
    )
    log_prior = -5.0 * math.log(6.0)
    out[inside] = log_prior + log_norm - 0.5 * quad
    return out


_SLCP_GL_NODES, _SLCP_GL_WEIGHTS = np.polynomial.legendre.leggauss(16)
_SLCP_LOG_GL_W = np.log(_SLCP_GL_WEIGHTS)


def _slcp_log_box_prob_and_mu_weights(
    y_bar: np.ndarray, s1: np.ndarray, s2: np.ndarray, rho: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composite 16-pt Gauss-Legendre quadrature for `log P(mu in [-3, 3]^2 | y_bar, Sigma/4)`.

    Splits the active `mu0` domain at the conditional-boundary transitions `m1(mu0) = ±3`
    (plus `±4 * sd1_cond / |slope|`) so even sharp high-correlation ridges (`|rho| = tanh(3)`)
    achieve ~1e-9 accuracy while remaining fully vectorized over SMC particles.
    """
    sd0 = 0.5 * s1
    sd1 = 0.5 * s2
    sqrt_omr2 = np.sqrt(np.maximum(1.0 - rho * rho, 1e-8))
    sd1_cond = sd1 * sqrt_omr2
    a0 = np.maximum(-3.0, y_bar[0] - 8.0 * sd0)
    b0 = np.minimum(3.0, y_bar[0] + 8.0 * sd0)
    empty = b0 <= a0 + 1e-12
    a0 = np.where(empty, -3.0, a0)
    b0 = np.where(empty, 3.0, b0)

    slope = rho * sd1 / sd0
    strong = np.abs(rho) > 0.05
    safe_slope = np.where(strong, slope, 1.0)
    hw = np.where(strong, 4.0 * sd1_cond / np.abs(safe_slope), 0.0)
    k_lo = np.where(strong, y_bar[0] + (-3.0 - y_bar[1]) / safe_slope, a0)
    k_hi = np.where(strong, y_bar[0] + (3.0 - y_bar[1]) / safe_slope, b0)

    raw_knots = np.column_stack([a0, b0, k_lo - hw, k_lo, k_lo + hw, k_hi - hw, k_hi, k_hi + hw])
    knots = np.sort(np.clip(raw_knots, a0[:, None], b0[:, None]), axis=1)  # (M, 8) -> 7 sub-intervals
    left = knots[:, :-1]
    right = knots[:, 1:]
    half = 0.5 * (right - left)  # (M, 7)
    mid = 0.5 * (left + right)  # (M, 7)
    active = half > 1e-14  # (M, 7)

    # Broadcast `(M, 7, 16)` -> flatten to `(M, 112)`
    mu0_grid = (mid[:, :, None] + half[:, :, None] * _SLCP_GL_NODES[None, None, :]).reshape(s1.shape[0], -1)
    log_half = np.where(active, np.log(np.maximum(half, 1e-300)), -np.inf)
    log_w_seg = (log_half[:, :, None] + _SLCP_LOG_GL_W[None, None, :]).reshape(s1.shape[0], -1)

    z0 = (mu0_grid - y_bar[0]) / sd0[:, None]
    log_p0 = -0.5 * (math.log(2.0 * math.pi) + z0 * z0) - np.log(sd0[:, None])
    m1_cond = y_bar[1] + slope[:, None] * (mu0_grid - y_bar[0])
    z_hi = (3.0 - m1_cond) / sd1_cond[:, None]
    z_lo = (-3.0 - m1_cond) / sd1_cond[:, None]
    p_diff = norm.cdf(z_hi) - norm.cdf(z_lo)
    log_p1 = np.where(
        p_diff > 1e-15,
        np.log(np.maximum(p_diff, 1e-300)),
        np.where(
            z_lo > 0.0,
            norm.logsf(z_lo) + np.log1p(-np.exp(np.minimum(norm.logsf(z_hi) - norm.logsf(z_lo), -1e-15))),
            norm.logcdf(z_hi) + np.log1p(-np.exp(np.minimum(norm.logcdf(z_lo) - norm.logcdf(z_hi), -1e-15))),
        ),
    )
    log_terms = log_w_seg + log_p0 + log_p1
    log_prob = logsumexp(log_terms, axis=1)
    return log_prob, mu0_grid, log_terms


def _slcp_reference_posterior(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Rao-Blackwellized 3D tempered SMC on Q_+ with transition-split box quadrature + 4-mode sign flip.

    Analytical Rao-Blackwellization of SLCP:
      p(th2, th3, th4 | y) ∝ det(Sigma)^(-3/2) exp(-0.5 tr(S_y Sigma^-1)) * P(mu in [-3, 3]^2 | y_bar, Sigma/4)
    The 2D bivariate-normal box probability `P(mu in [-3, 3]^2 | y_bar, Sigma/4)` is integrated via
    composite 16-point Gauss-Legendre quadrature split at the conditional boundary transitions
    `m1(mu0) = ±3` combined with conditional Gaussian `norm.cdf` for `mu1 | mu0`. Conditional
    `(mu0, mu1)` is drawn from the truncated bivariate normal via weighted quadrature initialization
    plus 3 truncated-normal Gibbs sweeps, and uniform quadrant sign flips recover all 4 mirror modes.
    """
    n_draws = int(n_draws)
    y_mat = np.asarray(y_obs, dtype=np.float64).reshape(4, 2)
    y_bar = np.mean(y_mat, axis=0)
    yc = y_mat - y_bar[None, :]
    s00 = float(np.sum(yc[:, 0] ** 2))
    s11 = float(np.sum(yc[:, 1] ** 2))
    s01 = float(np.sum(yc[:, 0] * yc[:, 1]))

    def _log_q3d_exact(t3: np.ndarray) -> np.ndarray:
        """Truncated marginal log-density of `(th2, th3, th4)` on `[0,3] x [0,3] x [-3,3]`."""
        in_box = (
            (t3[:, 0] >= 0.0) & (t3[:, 0] <= 3.0)
            & (t3[:, 1] >= 0.0) & (t3[:, 1] <= 3.0)
            & (t3[:, 2] >= -3.0) & (t3[:, 2] <= 3.0)
        )
        out = np.full(t3.shape[0], -np.inf, dtype=np.float64)
        if not np.any(in_box):
            return out
        ti = t3[in_box]
        s1 = ti[:, 0] ** 2 + 1e-4
        s2 = ti[:, 1] ** 2 + 1e-4
        rho = np.tanh(ti[:, 2])
        omr2 = np.maximum(1.0 - rho * rho, 1e-8)
        log_det = 2.0 * (np.log(s1) + np.log(s2)) + np.log(omr2)
        tr_term = (s00 / (s1 * s1) - 2.0 * rho * s01 / (s1 * s2) + s11 / (s2 * s2)) / omr2
        log_box, _, _ = _slcp_log_box_prob_and_mu_weights(y_bar, s1, s2, rho)
        out[in_box] = -1.5 * log_det - 0.5 * tr_term + log_box
        return out

    n_p = max(1536, 2 * n_draws)
    eps = 1e-3
    u_lo = math.log(eps)
    u_hi = math.log(3.0 + eps)
    lo_u = np.array([u_lo, u_lo, -3.0], dtype=np.float64)
    hi_u = np.array([u_hi, u_hi, 3.0], dtype=np.float64)

    def _u_to_t3(u: np.ndarray) -> np.ndarray:
        return np.column_stack([np.exp(u[:, 0]) - eps, np.exp(u[:, 1]) - eps, u[:, 2]])

    def _log_jac_u(u: np.ndarray) -> np.ndarray:
        return u[:, 0] + u[:, 1]

    t3_init = np.column_stack([rng.uniform(0.0, 3.0, n_p), rng.uniform(0.0, 3.0, n_p), rng.uniform(-3.0, 3.0, n_p)])
    u_pts = np.column_stack([np.log(t3_init[:, 0] + eps), np.log(t3_init[:, 1] + eps), t3_init[:, 2]])
    ll = _log_q3d_exact(t3_init)
    beta = 0.0
    target_ess = 0.70 * n_p

    def _weights_and_ess(delta: float) -> tuple[np.ndarray, float]:
        lw = delta * ll
        lse = float(logsumexp(lw))
        w = np.exp(lw - lse)
        w /= np.sum(w)
        ess = 1.0 / float(np.sum(w * w))
        return w, ess

    def _systematic_resample(w: np.ndarray) -> np.ndarray:
        u0 = rng.random() / n_p
        positions = u0 + np.arange(n_p, dtype=np.float64) / n_p
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        return np.searchsorted(cdf, positions)

    def _mh_rejuvenate_u(u: np.ndarray, ll_cur: np.ndarray, b_val: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        cov = np.cov(u, rowvar=False) + 1e-6 * np.eye(3)
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            chol = np.diag(np.maximum(np.std(u, axis=0), 1e-3))
        scale = 2.38 / math.sqrt(3.0)
        lj_cur = _log_jac_u(u)
        for _ in range(n_steps):
            prop = u + (rng.standard_normal(u.shape) @ chol.T) * scale
            in_box = np.all((prop >= lo_u[None, :]) & (prop <= hi_u[None, :]), axis=1)
            ll_prop = np.full(u.shape[0], -np.inf, dtype=np.float64)
            if np.any(in_box):
                ll_prop[in_box] = _log_q3d_exact(_u_to_t3(prop[in_box]))
            lj_prop = _log_jac_u(prop)
            log_alpha = (lj_prop - lj_cur) + b_val * (ll_prop - ll_cur)
            acc = in_box & (np.log(rng.random(u.shape[0])) < log_alpha)
            u[acc] = prop[acc]
            ll_cur[acc] = ll_prop[acc]
            lj_cur[acc] = lj_prop[acc]
            acc_rate = float(np.mean(acc))
            if acc_rate < 0.18:
                scale *= 0.65
            elif acc_rate > 0.45:
                scale = min(scale * 1.25, 2.5)
        return u, ll_cur

    for _ in range(96):
        if beta >= 1.0 - 1e-12:
            break
        rem = 1.0 - beta
        w_full, ess_full = _weights_and_ess(rem)
        if ess_full >= target_ess:
            w, next_beta = w_full, 1.0
        else:
            log_hi = math.log(rem)
            log_lo = log_hi - 30.0
            while _weights_and_ess(math.exp(log_lo))[1] < target_ess and log_lo > -60.0:
                log_lo -= 15.0
            for _ in range(24):
                mid = 0.5 * (log_lo + log_hi)
                if _weights_and_ess(math.exp(mid))[1] >= target_ess:
                    log_lo = mid
                else:
                    log_hi = mid
            delta = min(rem, math.exp(log_lo))
            w, _ = _weights_and_ess(delta)
            next_beta = min(1.0, beta + delta)
        idx = _systematic_resample(w)
        u_pts = u_pts[idx].copy()
        ll = ll[idx].copy()
        beta = next_beta
        u_pts, ll = _mh_rejuvenate_u(u_pts, ll, beta, n_steps=8)

    if beta < 1.0 - 1e-12:
        w, _ = _weights_and_ess(1.0 - beta)
        idx = _systematic_resample(w)
        u_pts = u_pts[idx].copy()
        ll = ll[idx].copy()

    u_pts, ll = _mh_rejuvenate_u(u_pts, ll, 1.0, n_steps=16)
    u_pts, ll = _mh_rejuvenate_u(u_pts, ll, 1.0, n_steps=16)
    sel = rng.choice(n_p, size=n_draws, replace=(n_draws > n_p))
    t3 = _u_to_t3(u_pts[sel])

    # Sample `(mu0, mu1) | t3, y` from exact truncated bivariate normal on `[-3, 3]^2`!
    s1 = t3[:, 0] ** 2 + 1e-4
    s2 = t3[:, 1] ** 2 + 1e-4
    rho = np.tanh(t3[:, 2])
    sd0 = 0.5 * s1
    sd1 = 0.5 * s2
    sd1_cond = sd1 * np.sqrt(np.maximum(1.0 - rho * rho, 1e-8))
    _, mu0_grid, log_terms = _slcp_log_box_prob_and_mu_weights(y_bar, s1, s2, rho)
    # Draw `mu0` from exact 20-point marginal weights + exact conditional `mu1 | mu0` via truncated-normal inverse CDF,
    # followed by 3 fast exact truncated-bivariate Gibbs sweeps so `mu0` is continuous (no discrete grid artifacts!).
    w_mu0 = np.exp(log_terms - logsumexp(log_terms, axis=1, keepdims=True))
    cdf_mu0 = np.cumsum(w_mu0, axis=1)
    cdf_mu0[:, -1] = 1.0
    u_pick = rng.random(n_draws)[:, None]
    g_idx = np.argmax(cdf_mu0 >= u_pick, axis=1)
    mu0 = mu0_grid[np.arange(n_draws), g_idx]

    def _sample_truncnorm(mean: np.ndarray, sd: np.ndarray, lo: float, hi: float) -> np.ndarray:
        a = (lo - mean) / sd
        b = (hi - mean) / sd
        # Numerically stable truncated-normal inverse CDF across interior and extreme tails
        u = rng.random(mean.shape)
        fa, fb = norm.cdf(a), norm.cdf(b)
        interior = (fb - fa) > 1e-12
        z = np.empty_like(mean)
        if np.any(interior):
            z[interior] = norm.ppf(np.clip(fa[interior] + u[interior] * (fb[interior] - fa[interior]), 1e-15, 1.0 - 1e-15))
        if np.any(~interior):
            # Tail fallback via log-space survival/cdf inversion (exact for a > 5 or b < -5)
            idx_t = np.flatnonzero(~interior)
            for k in idx_t:
                ak, bk = float(a[k]), float(b[k])
                if ak > 0.0:
                    la, lb = float(norm.logsf(ak)), float(norm.logsf(bk))
                    lu = la + math.log(max(1.0 - float(u[k]) * (1.0 - math.exp(min(lb - la, -1e-15))), 1e-15))
                    z[k] = float(norm.isf(math.exp(lu)))
                else:
                    la, lb = float(norm.logcdf(ak)), float(norm.logcdf(bk))
                    lu = lb + math.log(max(float(u[k]) + (1.0 - float(u[k])) * math.exp(min(la - lb, -1e-15)), 1e-15))
                    z[k] = float(norm.ppf(math.exp(lu)))
        return np.clip(mean + sd * z, lo, hi)

    sd0_cond = sd0 * np.sqrt(np.maximum(1.0 - rho * rho, 1e-8))
    mu1 = _sample_truncnorm(y_bar[1] + (rho * sd1 / sd0) * (mu0 - y_bar[0]), sd1_cond, -3.0, 3.0)
    for _ in range(3):
        mu0 = _sample_truncnorm(y_bar[0] + (rho * sd0 / sd1) * (mu1 - y_bar[1]), sd0_cond, -3.0, 3.0)
        mu1 = _sample_truncnorm(y_bar[1] + (rho * sd1 / sd0) * (mu0 - y_bar[0]), sd1_cond, -3.0, 3.0)

    draws = np.column_stack([mu0, mu1, t3])
    draws[:, 2:4] *= rng.choice([-1.0, 1.0], size=(n_draws, 2))
    return draws


def _amortized_linear_4d_reference(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Exact closed-form conjugate Gaussian posterior for `amortized_linear_4d`."""
    X = np.random.default_rng(301).normal(0.0, 1.0, size=(20, 4))
    inv_s2 = 1.0 / (0.45 * 0.45)
    prec = np.eye(4, dtype=np.float64) + inv_s2 * (X.T @ X)
    cov = np.linalg.inv(prec)
    chol = np.linalg.cholesky(cov)
    mu = cov @ (inv_s2 * (X.T @ np.asarray(y_obs, dtype=np.float64).reshape(20)))
    return mu[None, :] + rng.standard_normal((int(n_draws), 4)) @ chol.T


def _amortized_harmonic_3d_reference(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Exact orthogonal-conjugate + 1D-grid posterior for `amortized_harmonic_3d`."""
    y = np.asarray(y_obs, dtype=np.float64).reshape(24)
    t_grid = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    sin_t = np.sin(t_grid)
    cos_t = np.cos(t_grid)
    inv_s2 = 1.0 / (0.35 * 0.35)
    prec_12 = 1.0 + 12.0 * inv_s2
    sd_12 = 1.0 / math.sqrt(prec_12)
    mu1 = inv_s2 * float(np.dot(y, sin_t)) / prec_12
    mu2 = inv_s2 * float(np.dot(y, cos_t)) / prec_12

    grid = np.linspace(-8.0, 8.0, 8001)
    y_bar = float(np.mean(y))
    lp0 = -0.5 * (grid * grid) - 0.5 * inv_s2 * 24.0 * (y_bar - (grid + 0.15 * grid * grid)) ** 2
    w0 = np.exp(lp0 - float(np.max(lp0)))
    cdf = np.cumsum(w0[:-1] + w0[1:])
    th0 = np.interp(rng.random(int(n_draws)), np.r_[0.0, cdf / cdf[-1]], grid)
    th1 = mu1 + sd_12 * rng.standard_normal(int(n_draws))
    th2 = mu2 + sd_12 * rng.standard_normal(int(n_draws))
    return np.column_stack([th0, th1, th2])


def make_amortized_slcp_family() -> GenerativeFamily:
    """Tractable-likelihood 5D SLCP family (`arena="amortized"`) with exact 4-mode `logp_grad`."""
    base_sbi = make_slcp_family()
    theta_dim = 5
    obs_dim = 8
    log_prior = -5.0 * math.log(6.0)

    def make_oracle(y_obs: np.ndarray) -> ObservationOracle:
        y = np.asarray(y_obs, dtype=np.float64).reshape(4, 2)

        def log_joint(ths: np.ndarray) -> np.ndarray:
            return _slcp_log_joint_batch(ths, y)

        def logp_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            t = np.asarray(th, dtype=np.float64)
            if not np.all((t > -3.0) & (t < 3.0)):
                return -math.inf, np.zeros(theta_dim, dtype=np.float64)
            mu0, mu1 = float(t[0]), float(t[1])
            s1 = float(t[2] * t[2] + 1e-4)
            s2 = float(t[3] * t[3] + 1e-4)
            ds1 = 2.0 * float(t[2])
            ds2 = 2.0 * float(t[3])
            rho = math.tanh(float(t[4]))
            drho = 1.0 - rho * rho
            omr2 = max(1.0 - rho * rho, 1e-8)

            d0 = (y[:, 0] - mu0) / s1
            d1 = (y[:, 1] - mu1) / s2
            quad_vec = d0 * d0 - 2.0 * rho * d0 * d1 + d1 * d1
            quad_sum = float(np.sum(quad_vec))
            lp = (
                log_prior
                - 4.0 * (math.log(2.0 * math.pi) + math.log(s1) + math.log(s2) + 0.5 * math.log(omr2))
                - 0.5 * quad_sum / omr2
            )
            dq_da = (2.0 * d0 - 2.0 * rho * d1) / omr2
            dq_db = (2.0 * d1 - 2.0 * rho * d0) / omr2
            dq_drho = float(np.sum((-2.0 * d0 * d1 * omr2 + 2.0 * rho * quad_vec) / (omr2 * omr2)))

            g = np.empty(theta_dim, dtype=np.float64)
            g[0] = 0.5 * float(np.sum(dq_da)) / s1
            g[1] = 0.5 * float(np.sum(dq_db)) / s2
            g[2] = (-4.0 / s1 + 0.5 * float(np.sum(dq_da * d0)) / s1) * ds1
            g[3] = (-4.0 / s2 + 0.5 * float(np.sum(dq_db * d1)) / s2) * ds2
            g[4] = (4.0 * rho / omr2 - 0.5 * dq_drho) * drho
            return float(lp), g

        return ObservationOracle(dim=theta_dim, logp_grad=logp_grad, log_joint=log_joint)

    return GenerativeFamily(
        family_id="amortized_slcp_5d",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="whitebox",
        sample_prior=base_sbi.sample_prior,
        simulate=base_sbi.simulate,
        prior_log_density=base_sbi.prior_log_density,
        make_oracle=make_oracle,
        prior_full_support=False,
        description="5D SLCP 4-mode posterior with exact evaluable log_joint & gradient (tests multimodal oracle polish).",
    )


def make_exchangeable_normal_varn_structured(
    *,
    default_n: int = 32,
    n_min: int = 8,
    n_max: int = 96,
) -> StructuredFamily:
    """Exchangeable variable-$N$ location-scale trials (`theta = (mu, sigma)`, `sigma > 0`).

    Tests permutation-invariant set encoders (`DeepSet` / `SetTransformer` / `Prism DeepSet++`)
    and variable-$N$ generalization across `N in [n_min, n_max]`. Includes an exact 2D posterior
    reference sampler via marginal log-sigma grid + conditional Normal `mu | sigma, y`.
    """
    theta_dim = 2
    prior_mu_sd = 2.0
    prior_log_sig_sd = 0.55

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        mu = rng.normal(0.0, prior_mu_sd, size=n)
        sig = np.exp(rng.normal(0.0, prior_log_sig_sd, size=n))
        return np.column_stack([mu, sig])

    def simulate_set(theta: np.ndarray, n_items: int, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, 2) if single else th
        draws = arr[:, 0:1, None] + np.maximum(arr[:, 1:2, None], 1e-5) * rng.standard_normal(
            (arr.shape[0], int(n_items), 1)
        )
        return draws[0] if single else draws

    def simulate_fixed(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        s = simulate_set(theta, default_n, rng)
        return s.reshape(-1) if np.asarray(theta).ndim == 1 else s.reshape(s.shape[0], default_n)

    def prior_log_density(theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        if t[1] <= 0.0 or not np.all(np.isfinite(t)):
            return -1e9
        ls = math.log(float(t[1]))
        lp_mu = (
            -0.5 * math.log(2.0 * math.pi) - math.log(prior_mu_sd) - 0.5 * (float(t[0]) / prior_mu_sd) ** 2
        )
        lp_sig = (
            -0.5 * math.log(2.0 * math.pi)
            - math.log(prior_log_sig_sd)
            - ls
            - 0.5 * (ls / prior_log_sig_sd) ** 2
        )
        return float(lp_mu + lp_sig)

    def reference_posterior(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        y = np.asarray(y_obs, dtype=np.float64).reshape(-1)
        n_obs = y.size
        y_bar = float(np.mean(y))
        sse = float(np.sum((y - y_bar) ** 2))
        ls_grid = np.linspace(-2.5, 2.5, 2000)
        sig2 = np.exp(2.0 * ls_grid)
        prec_post = (1.0 / (prior_mu_sd * prior_mu_sd)) + (n_obs / sig2)
        # Marginal log p(log_sigma | y) integrating out mu analytically:
        quad_marginal = sse / sig2 + (n_obs * y_bar * y_bar / sig2) - (n_obs * y_bar / sig2) ** 2 / prec_post
        log_p_ls = (
            -0.5 * (ls_grid / prior_log_sig_sd) ** 2
            - n_obs * ls_grid
            - 0.5 * np.log(prec_post)
            - 0.5 * quad_marginal
        )
        w = np.exp(log_p_ls - float(logsumexp(log_p_ls)))
        w /= np.sum(w)
        idx = rng.choice(ls_grid.size, size=int(n_draws), p=w)
        # Small grid jitter within bin width
        dl = float(ls_grid[1] - ls_grid[0])
        ls_draw = ls_grid[idx] + rng.uniform(-0.5 * dl, 0.5 * dl, size=int(n_draws))
        sig_draw = np.exp(ls_draw)
        prec_d = (1.0 / (prior_mu_sd * prior_mu_sd)) + (n_obs / (sig_draw * sig_draw))
        mu_m = (n_obs * y_bar / (sig_draw * sig_draw)) / prec_d
        mu_draw = mu_m + rng.standard_normal(int(n_draws)) / np.sqrt(prec_d)
        return np.column_stack([mu_draw, sig_draw])

    base = GenerativeFamily(
        family_id="exchangeable_normal_varn",
        theta_dim=theta_dim,
        obs_dim=default_n,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate_fixed,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="Variable-N exchangeable Normal(mu, sigma^2) trials with exact analytical reference posterior.",
    )
    return StructuredFamily(
        base=base,
        param_bounds=(ParamBound("unbounded"), ParamBound("lower", lo=0.0)),
        obs_kind="exchangeable_set",
        item_dim=1,
        split="dev",
        variable_n_range=(n_min, n_max),
        simulate_set=simulate_set,
        reference_posterior=reference_posterior,
        ref_tier="numerical",
        shifted_prior_sample=lambda n, rng: np.column_stack(
            [rng.normal(1.2, 1.2, size=n), np.exp(rng.normal(0.25, 0.4, size=n))]
        ),
        shifted_prior_log_density=lambda th: (
            -1e9
            if float(th[1]) <= 0.0
            else float(
                norm.logpdf(float(th[0]), loc=1.2, scale=1.2)
                + norm.logpdf(math.log(float(th[1])), loc=0.25, scale=0.4)
                - math.log(float(th[1]))
            )
        ),
    )


def make_lotka_volterra_seq_structured() -> StructuredFamily:
    """4D positive-rate Lotka-Volterra predator-prey sequence simulator (`20 x 2` sequence_1d)."""
    theta_dim = 4
    n_steps_obs = 20
    obs_dim = n_steps_obs * 2
    mu_log = np.array([math.log(0.7), math.log(0.04), math.log(0.8), math.log(0.03)], dtype=np.float64)
    sd_log = np.array([0.30, 0.30, 0.30, 0.30], dtype=np.float64)
    c_prior = -0.5 * theta_dim * math.log(2.0 * math.pi) - float(np.sum(np.log(sd_log)))

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return np.exp(mu_log[None, :] + rng.standard_normal((n, theta_dim)) * sd_log[None, :])

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, theta_dim) if single else th
        n = arr.shape[0]
        alpha = np.clip(arr[:, 0], 1e-3, 10.0)
        beta = np.clip(arr[:, 1], 1e-4, 2.0)
        gamma = np.clip(arr[:, 2], 1e-3, 10.0)
        delta = np.clip(arr[:, 3], 1e-4, 2.0)

        prey = np.full(n, 30.0, dtype=np.float64)
        pred = np.full(n, 8.0, dtype=np.float64)
        dt = 0.05
        substeps = 10  # obs every 0.5 time units up to T = 10.0
        out = np.empty((n, n_steps_obs, 2), dtype=np.float64)
        for obs_i in range(n_steps_obs):
            for _ in range(substeps):
                # Midpoint step with positive population floor
                dp1 = alpha * prey - beta * prey * pred
                dq1 = delta * prey * pred - gamma * pred
                pm = np.clip(prey + 0.5 * dt * dp1, 0.05, 5000.0)
                qm = np.clip(pred + 0.5 * dt * dq1, 0.05, 5000.0)
                dp2 = alpha * pm - beta * pm * qm
                dq2 = delta * pm * qm - gamma * qm
                prey = np.clip(prey + dt * dp2, 0.05, 5000.0)
                pred = np.clip(pred + dt * dq2, 0.05, 5000.0)
            out[:, obs_i, 0] = np.log(prey) + rng.normal(0.0, 0.12, size=n)
            out[:, obs_i, 1] = np.log(pred) + rng.normal(0.0, 0.12, size=n)
        flat = out.reshape(n, obs_dim)
        return flat[0] if single else flat

    def prior_log_density(theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        if np.any(t <= 0.0) or not np.all(np.isfinite(t)):
            return -1e9
        lt = np.log(t)
        z = (lt - mu_log) / sd_log
        return float(c_prior - float(np.sum(lt)) - 0.5 * float(np.dot(z, z)))

    base = GenerativeFamily(
        family_id="lotka_volterra_ts",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="4D Lotka-Volterra positive-rate predator-prey trajectory (`20 x 2` log-population sequence).",
    )
    return StructuredFamily(
        base=base,
        param_bounds=tuple(ParamBound("lower", lo=0.0) for _ in range(4)),
        obs_kind="sequence_1d",
        item_dim=2,
        split="dev",
    )


def make_holdout_gaussian_mixture_structured() -> StructuredFamily:
    """Locked holdout: `sbibm` 2D scale-mismatched Gaussian mixture (`0.5 N(th, I) + 0.5 N(th, 0.01 I)`)."""
    theta_dim = 2
    obs_dim = 2
    log_prior = -2.0 * math.log(20.0)

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-10.0, 10.0, size=(n, theta_dim))

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, 2) if single else th
        scales = np.where(rng.random(arr.shape[0]) < 0.5, 1.0, 0.1)[:, None]
        out = arr + scales * rng.standard_normal(arr.shape)
        return out[0] if single else out

    def prior_log_density(theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        return float(log_prior) if np.all((t >= -10.0) & (t <= 10.0)) else -1e9

    def reference_posterior(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        y = np.asarray(y_obs, dtype=np.float64).reshape(2)
        collected: list[np.ndarray] = []
        while sum(c.shape[0] for c in collected) < int(n_draws):
            m = max(int(n_draws) * 2, 512)
            scales = np.where(rng.random(m) < 0.5, 1.0, 0.1)[:, None]
            cand = y[None, :] + scales * rng.standard_normal((m, 2))
            inside = np.all((cand >= -10.0) & (cand <= 10.0), axis=1)
            if np.any(inside):
                collected.append(cand[inside])
        return np.vstack(collected)[: int(n_draws)]

    base = GenerativeFamily(
        family_id="holdout_gaussian_mixture_2d",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="Locked holdout sbibm scale-mismatched 2D Gaussian mixture (`[-10, 10]^2`).",
    )
    return StructuredFamily(
        base=base,
        param_bounds=(ParamBound("bounded", -10.0, 10.0), ParamBound("bounded", -10.0, 10.0)),
        obs_kind="dense",
        item_dim=2,
        split="holdout",
        reference_posterior=reference_posterior,
    )


def make_holdout_damped_oscillator_structured() -> StructuredFamily:
    """Locked holdout: 3D damped harmonic oscillator sequence with sign-symmetric amplitude (`2 modes`)."""
    theta_dim = 3  # (amp in [-3, 3] bimodal sign!, omega > 0, damping zeta in (0, 1))
    obs_dim = 24
    t_grid = np.linspace(0.15, 4.0, obs_dim)

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        amp = rng.uniform(-2.5, 2.5, size=n)
        omega = rng.uniform(1.0, 5.0, size=n)
        zeta = rng.uniform(0.05, 0.75, size=n)
        return np.column_stack([amp, omega, zeta])

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, 3) if single else th
        amp = arr[:, 0:1]
        omega = arr[:, 1:2]
        zeta = arr[:, 2:3]
        # Energy/envelope + squared displacement coupling makes +amp and -amp near-symmetric!
        disp = (
            amp
            * np.exp(-zeta * omega * t_grid[None, :])
            * np.cos(omega * np.sqrt(np.maximum(1.0 - zeta * zeta, 1e-4)) * t_grid[None, :])
        )
        obs = 0.75 * (disp * disp) + 0.08 * disp + rng.normal(0.0, 0.08, size=disp.shape)
        return obs[0] if single else obs

    def prior_log_density(theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        if (-2.5 <= t[0] <= 2.5) and (1.0 <= t[1] <= 5.0) and (0.05 <= t[2] <= 0.75):
            return -math.log(5.0 * 4.0 * 0.70)
        return -1e9

    base = GenerativeFamily(
        family_id="holdout_damped_oscillator_seq",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        make_oracle=None,
        description="Locked holdout 3D damped oscillator sequence with bimodal amplitude symmetry.",
    )
    return StructuredFamily(
        base=base,
        param_bounds=(
            ParamBound("bounded", -2.5, 2.5),
            ParamBound("bounded", 1.0, 5.0),
            ParamBound("bounded", 0.05, 0.75),
        ),
        obs_kind="sequence_1d",
        item_dim=1,
        split="holdout",
    )


def _unbounded_task(
    name,
    d,
    obs_dim,
    sample_prior,
    simulate,
    reference,
    description,
    split="dev",
    *,
    log_prior,
    obs_kind: ObsKind = "dense",
    item_dim: int = 1,
    ref_tier: RefTier | None = None,
):
    base = GenerativeFamily(
        name,
        d,
        obs_dim,
        "simulator",
        sample_prior,
        simulate,
        prior_full_support=True,
        prior_log_density=log_prior,
        description=description,
    )
    return StructuredFamily(
        base,
        (ParamBound(),) * d,
        obs_kind=obs_kind,
        item_dim=item_dim,
        split=split,
        reference_posterior=reference,
        ref_tier=ref_tier,
    )


def _two_moons_mode_labeller(draws: np.ndarray) -> np.ndarray:
    """Exact 2-mode symmetry partition for Two Moons (`sign(theta_0 + theta_1)`)."""
    arr = np.atleast_2d(np.asarray(draws, dtype=np.float64))
    return ((arr[:, 0] + arr[:, 1]) >= 0.0).astype(np.int64)


def _slcp_mode_labeller(draws: np.ndarray) -> np.ndarray:
    """Exact 4-mode symmetry quadrants for SLCP (`(sign(theta_2), sign(theta_3))`)."""
    arr = np.atleast_2d(np.asarray(draws, dtype=np.float64))
    b2 = (arr[:, 2] >= 0.0).astype(np.int64)
    b3 = (arr[:, 3] >= 0.0).astype(np.int64)
    return 2 * b2 + b3


def make_slcp_distractors_structured():
    """Lueckmann et al. (2021) SLCP variant with t(2) nuisance coordinates."""
    slcp = make_slcp_family()
    perm = np.random.default_rng(42).permutation(100)
    signal = np.argsort(perm)[:8]

    def simulate(theta, rng):
        x = slcp.simulate(theta, rng)
        return np.concatenate([x, rng.standard_t(2, (*x.shape[:-1], 92))], axis=-1)[..., perm]

    def reference(y, n, rng):
        return _slcp_reference_posterior(y[signal], n, rng)

    return StructuredFamily(
        replace(
            slcp,
            family_id="slcp_distractors",
            obs_dim=100,
            simulate=simulate,
            description="SLCP with 92 permuted Student-t(2) distractors.",
        ),
        (ParamBound("bounded", -3.0, 3.0),) * 5,
        reference_posterior=reference,
        mode_labeller=_slcp_mode_labeller,
    )


def make_gaussian_linear_structured():
    sd = math.sqrt(0.1)

    def prior(n, rng):
        return rng.normal(0, sd, (n, 10))

    def simulate(theta, rng):
        return theta + rng.normal(0, sd, theta.shape)

    def reference(y, n, rng):
        return 0.5 * y + rng.normal(0, math.sqrt(0.05), (n, 10))

    return _unbounded_task(
        "gaussian_linear_10d",
        10,
        10,
        prior,
        simulate,
        reference,
        "sbibm Gaussian linear, prior and noise covariance 0.1 I.",
        log_prior=lambda t: float(norm.logpdf(t, scale=sd).sum()),
        ref_tier="analytical",
    )


def make_gaussian_linear_uniform_structured() -> StructuredFamily:
    """Canonical sbibm `gaussian_linear_uniform` (10D): U(-1, 1)^10 prior + N(theta, 0.1 I) likelihood.

    Exact analytical reference posterior is coordinate-wise TruncatedNormal(loc=y_j, scale=sqrt(0.1))
    on [-1, 1], sampled via log-space inverse-CDF (`scipy.stats.truncnorm`).
    """
    sd = math.sqrt(0.1)
    log_prior_const = -10.0 * math.log(2.0)

    def prior(n, rng):
        return rng.uniform(-1.0, 1.0, size=(int(n), 10))

    def simulate(theta, rng):
        arr = np.asarray(theta, dtype=np.float64)
        return arr + rng.normal(0.0, sd, size=arr.shape)

    def reference(y, n, rng):
        y_vec = np.asarray(y, dtype=np.float64).reshape(10)
        a = (-1.0 - y_vec) / sd
        b = (1.0 - y_vec) / sd
        draws = truncnorm.rvs(a, b, loc=y_vec, scale=sd, size=(int(n), 10), random_state=rng)
        return np.clip(draws, np.nextafter(-1.0, 0.0), np.nextafter(1.0, 0.0))

    def log_prior(t):
        arr = np.asarray(t, dtype=np.float64)
        if arr.shape != (10,) or not np.all((arr > -1.0) & (arr < 1.0)):
            return -math.inf
        return log_prior_const

    base = GenerativeFamily(
        family_id="gaussian_linear_uniform",
        theta_dim=10,
        obs_dim=10,
        access="simulator",
        sample_prior=prior,
        simulate=simulate,
        prior_log_density=log_prior,
        description="sbibm Gaussian linear uniform: U(-1, 1)^10 prior, N(theta, 0.1 I) likelihood.",
    )
    return StructuredFamily(
        base=base,
        param_bounds=(ParamBound("bounded", -1.0, 1.0),) * 10,
        obs_kind="dense",
        item_dim=1,
        split="dev",
        reference_posterior=reference,
        ref_tier="analytical",
    )


def make_hodgkin_huxley_7d_structured() -> StructuredFamily:
    """7-parameter single-compartment Pospischil-style Hodgkin-Huxley neuroscience simulator variant.

    Parameters (`theta_dim = 7`, uniform box prior):
      0. `g_Na` in `[0.5, 80.0]` mS/cm^2
      1. `g_K` in `[1e-4, 15.0]` mS/cm^2
      2. `g_M` in `[1e-4, 0.6]` mS/cm^2
      3. `g_leak` in `[1e-4, 0.6]` mS/cm^2
      4. `E_leak` in `[-100.0, -35.0]` mV
      5. `V_T` in `[-90.0, -40.0]` mV
      6. `tau_max` in `[50.0, 3000.0]` ms

    Integrates the HH voltage + `(m, h, n, p)` gating ODEs over `t in [0, 120] ms` (`dt = 0.05 ms`,
    unscaled step-current density `I_stim = 1.5 uA/cm^2` on `[10, 110] ms`, `C_m = 1 uF/cm^2`) using
    Rush-Larsen exponential updates for gating variables and semi-implicit exponential stepping for
    membrane voltage, returning 7 summary stats computed via centered two-pass moments:
    `[spike_count, rest_mean, rest_std, stim_mean, stim_std, stim_skew, stim_kurt_excess]`.
    """
    bounds = (
        ParamBound("bounded", 0.5, 80.0),
        ParamBound("bounded", 1e-4, 15.0),
        ParamBound("bounded", 1e-4, 0.6),
        ParamBound("bounded", 1e-4, 0.6),
        ParamBound("bounded", -100.0, -35.0),
        ParamBound("bounded", -90.0, -40.0),
        ParamBound("bounded", 50.0, 3000.0),
    )
    lo = np.array([b.lo for b in bounds], dtype=np.float64)
    hi = np.array([b.hi for b in bounds], dtype=np.float64)
    log_prior_const = float(-np.sum(np.log(hi - lo)))

    dt = 0.05
    n_steps = 2400  # 120 ms
    stim_start = 200  # 10 ms
    stim_end = 2200  # 110 ms
    i_stim = 1.5  # uA/cm^2 step current
    sigma_v = 0.25  # mV / sqrt(ms)
    sqrt_dt = math.sqrt(dt)
    e_na = 53.0
    e_k = -107.0

    def _efun(z: np.ndarray) -> np.ndarray:
        """Numerically stable `z / (exp(z) - 1)` avoiding 0/0 cancellation near `z = 0`."""
        zc = np.clip(z, -50.0, 50.0)
        small = np.abs(zc) < 1e-5
        safe = np.where(small, 1.0, zc)
        return np.where(small, 1.0 - 0.5 * zc + (zc * zc) / 12.0, safe / np.expm1(safe))

    def prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(lo, hi, size=(int(n), 7))

    def log_prior(t: np.ndarray) -> float:
        arr = np.asarray(t, dtype=np.float64)
        if arr.shape != (7,) or not np.all((arr > lo) & (arr < hi)):
            return -math.inf
        return log_prior_const

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raw = np.asarray(theta, dtype=np.float64)
        single = raw.ndim == 1
        arr = np.atleast_2d(raw)
        if arr.shape[1] != 7:
            raise ValueError(f"hodgkin_huxley_7d expects theta width 7, got {arr.shape[1]}")
        b = arr.shape[0]
        g_na = arr[:, 0]
        g_k = arr[:, 1]
        g_m = arr[:, 2]
        g_l = arr[:, 3]
        e_l = arr[:, 4]
        v_t = arr[:, 5]
        tau_max = np.maximum(arr[:, 6], 1.0)

        v = np.full(b, -70.0, dtype=np.float64)
        dv0 = v - v_t
        am0 = 0.32 * 4.0 * _efun((13.0 - dv0) / 4.0)
        bm0 = 0.28 * 5.0 * _efun((dv0 - 40.0) / 5.0)
        ah0 = 0.128 * np.exp(np.clip((17.0 - dv0) / 18.0, -50.0, 50.0))
        bh0 = 4.0 / (1.0 + np.exp(np.clip((40.0 - dv0) / 5.0, -50.0, 50.0)))
        an0 = 0.032 * 5.0 * _efun((15.0 - dv0) / 5.0)
        bn0 = 0.5 * np.exp(np.clip((10.0 - dv0) / 40.0, -50.0, 50.0))
        m = am0 / np.maximum(am0 + bm0, 1e-12)
        h = ah0 / np.maximum(ah0 + bh0, 1e-12)
        n_gate = an0 / np.maximum(an0 + bn0, 1e-12)
        p_gate = 1.0 / (1.0 + np.exp(np.clip(-(v + 35.0) / 10.0, -50.0, 50.0)))

        # Store rest and stimulus voltage windows for exact centered two-pass central moments
        rest_trace = np.empty((stim_start, b), dtype=np.float64)
        stim_trace = np.empty((stim_end - stim_start, b), dtype=np.float64)
        spikes = np.zeros(b, dtype=np.float64)
        prev_above = np.zeros(b, dtype=bool)
        noise = rng.standard_normal((n_steps, b)) * (sigma_v * sqrt_dt)

        for step in range(n_steps):
            dv = v - v_t
            am = 0.32 * 4.0 * _efun((13.0 - dv) / 4.0)
            bm = 0.28 * 5.0 * _efun((dv - 40.0) / 5.0)
            ah = 0.128 * np.exp(np.clip((17.0 - dv) / 18.0, -50.0, 50.0))
            bh = 4.0 / (1.0 + np.exp(np.clip((40.0 - dv) / 5.0, -50.0, 50.0)))
            an = 0.032 * 5.0 * _efun((15.0 - dv) / 5.0)
            bn = 0.5 * np.exp(np.clip((10.0 - dv) / 40.0, -50.0, 50.0))
            p_inf = 1.0 / (1.0 + np.exp(np.clip(-(v + 35.0) / 10.0, -50.0, 50.0)))
            tau_p = tau_max / (
                3.3 * np.exp(np.clip((v + 35.0) / 20.0, -50.0, 50.0))
                + np.exp(np.clip(-(v + 35.0) / 20.0, -50.0, 50.0))
            )

            # Unconditionally stable Rush-Larsen exponential updates
            rm = np.maximum(am + bm, 1e-12)
            rh = np.maximum(ah + bh, 1e-12)
            rn = np.maximum(an + bn, 1e-12)
            m = (am / rm) + (m - am / rm) * np.exp(-dt * rm)
            h = (ah / rh) + (h - ah / rh) * np.exp(-dt * rh)
            n_gate = (an / rn) + (n_gate - an / rn) * np.exp(-dt * rn)
            p_gate = p_inf + (p_gate - p_inf) * np.exp(-dt / np.maximum(tau_p, 1e-6))

            # Semi-implicit exponential voltage step
            gna_eff = g_na * (m * m * m) * h
            gk_eff = g_k * (n_gate * n_gate * n_gate * n_gate) + g_m * p_gate
            g_tot = np.maximum(gna_eff + gk_eff + g_l, 1e-9)
            i_ext = i_stim if (stim_start <= step < stim_end) else 0.0
            v_inf = (gna_eff * e_na + gk_eff * e_k + g_l * e_l + i_ext) / g_tot
            v = v_inf + (v - v_inf) * np.exp(-dt * g_tot) + noise[step]
            v = np.clip(v, -150.0, 100.0)

            if step < stim_start:
                rest_trace[step] = v
            elif step < stim_end:
                above = v > -10.0
                spikes += (above & ~prev_above).astype(np.float64)
                prev_above = above
                stim_trace[step - stim_start] = v

        rest_mean = np.mean(rest_trace, axis=0)
        rest_std = np.std(rest_trace, axis=0)

        stim_mean = np.mean(stim_trace, axis=0)
        centered = stim_trace - stim_mean[None, :]
        m2 = np.mean(centered * centered, axis=0)
        stim_std = np.sqrt(np.maximum(m2, 0.0))
        m3 = np.mean((centered ** 3), axis=0)
        m4 = np.mean((centered ** 4), axis=0)
        # Smooth shrinkage denominator avoids an abrupt threshold discontinuity at low variance
        denom_sd = np.sqrt(m2 + 1e-8)
        skew = np.clip(m3 / (denom_sd ** 3), -20.0, 20.0)
        kurt = np.clip(m4 / (denom_sd ** 4) - 3.0, -20.0, 50.0)

        out = np.column_stack([spikes, rest_mean, rest_std, stim_mean, stim_std, skew, kurt])
        return out[0] if single else out

    base = GenerativeFamily(
        family_id="hodgkin_huxley_7d",
        theta_dim=7,
        obs_dim=7,
        access="simulator",
        sample_prior=prior,
        simulate=simulate,
        prior_log_density=log_prior,
        description="7-parameter single-compartment Pospischil-style Hodgkin-Huxley neuroscience simulator variant.",
    )
    return StructuredFamily(
        base=base,
        param_bounds=bounds,
        obs_kind="dense",
        item_dim=7,
        split="dev",
        reference_posterior=None,
        ref_tier="none",
    )


def hmm_chain_16d_joint_cov(
    *, n_steps: int = 8, phi: float = 0.85, sigma_y: float = 0.45
) -> np.ndarray:
    """Return closed-form `(2*n_steps, 2*n_steps)` joint covariance of the linear-Gaussian HMM.

    Latent AR(1) chain `x_0 ~ N(0, 1)`, `x_t = phi * x_{t-1} + sqrt(1 - phi^2) * eps_t`
    (`t = 1..n_steps-1`) and emissions `y_t = x_t + sigma_y * eta_t` (`t = 0..n_steps-1`).
    Joint vector is ordered `z = [x_0, ..., x_{T-1}, y_0, ..., y_{T-1}]`.
    """
    t = int(n_steps)
    idx = np.arange(t)
    sig_xx = float(phi) ** np.abs(idx[:, None] - idx[None, :])
    sig_yy = sig_xx + (float(sigma_y) ** 2) * np.eye(t, dtype=np.float64)
    return np.block([[sig_xx, sig_xx], [sig_xx, sig_yy]])


def make_hmm_chain_16d_structured() -> StructuredFamily:
    """16D linear-Gaussian HMM (`theta_dim = 8` latent AR(1) states, `obs_dim = 8` noisy emissions).

    Closed-form Gaussian Schur-complement smoother reference posterior (`ref_tier="analytical"`),
    and closed-form conditional Gaussian for arbitrary conditioning masks over all 16 joint variables.
    """
    from scipy.linalg import cho_factor, cho_solve

    t = 8
    phi = 0.85
    sigma_p = math.sqrt(1.0 - phi * phi)
    sigma_y = 0.45
    joint_cov = hmm_chain_16d_joint_cov(n_steps=t, phi=phi, sigma_y=sigma_y)
    sig_xx = joint_cov[:t, :t]
    sig_xy = joint_cov[:t, t:]
    sig_yy = joint_cov[t:, t:]
    cf_yy = cho_factor(sig_yy, lower=True, check_finite=False)
    k_gain = cho_solve(cf_yy, sig_xy.T, check_finite=False).T
    post_cov = sig_xx - k_gain @ sig_xy.T
    post_cov = 0.5 * (post_cov + post_cov.T)
    post_chol = np.linalg.cholesky(post_cov)

    def prior(n: int, rng: np.random.Generator) -> np.ndarray:
        n = int(n)
        x = np.empty((n, t), dtype=np.float64)
        x[:, 0] = rng.standard_normal(n)
        eps = rng.standard_normal((n, t - 1)) * sigma_p
        for step in range(1, t):
            x[:, step] = phi * x[:, step - 1] + eps[:, step - 1]
        return x

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        arr = np.asarray(theta, dtype=np.float64)
        return arr + rng.normal(0.0, sigma_y, size=arr.shape)

    def reference(y: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        y_vec = np.asarray(y, dtype=np.float64).reshape(t)
        mean = k_gain @ y_vec
        return mean[None, :] + rng.standard_normal((int(n), t)) @ post_chol.T

    def log_prior(theta: np.ndarray) -> float:
        x = np.asarray(theta, dtype=np.float64).reshape(t)
        lp = float(norm.logpdf(x[0], 0.0, 1.0))
        resid = x[1:] - phi * x[:-1]
        lp += float(np.sum(norm.logpdf(resid, 0.0, sigma_p)))
        return lp

    return _unbounded_task(
        "hmm_chain_16d",
        t,
        t,
        prior,
        simulate,
        reference,
        "16D linear-Gaussian HMM (8 latent AR(1) states + 8 emissions) with closed-form Schur-complement smoother reference.",
        "dev",
        log_prior=log_prior,
        ref_tier="analytical",
    )


def _simulate_sir_ode_fractions(
    beta: np.ndarray,
    gamma: np.ndarray,
    *,
    n_pop: float = 1_000_000.0,
    i0: float = 1.0,
    t_max: float = 160.0,
    dt: float = 0.5,
    n_obs_times: int = 10,
) -> np.ndarray:
    """Vectorized RK4 integration of deterministic SIR ODE returning `I(t_k)/N` at `n_obs_times` evenly spaced times."""
    b_arr = np.asarray(beta, dtype=np.float64).reshape(-1)
    g_arr = np.asarray(gamma, dtype=np.float64).reshape(-1)
    n_batch = b_arr.shape[0]
    n_steps = int(round(t_max / dt))
    obs_steps = np.linspace(n_steps // n_obs_times, n_steps, n_obs_times, dtype=np.int64)
    obs_map = {int(s): k for k, s in enumerate(obs_steps)}

    s = np.full(n_batch, (n_pop - i0) / n_pop, dtype=np.float64)
    inf = np.full(n_batch, i0 / n_pop, dtype=np.float64)
    out = np.empty((n_batch, n_obs_times), dtype=np.float64)

    def _deriv(sv: np.ndarray, iv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        si = b_arr * sv * iv
        return -si, si - g_arr * iv

    for step in range(1, n_steps + 1):
        ds1, di1 = _deriv(s, inf)
        s2 = np.clip(s + 0.5 * dt * ds1, 0.0, 1.0)
        i2 = np.clip(inf + 0.5 * dt * di1, 0.0, 1.0)
        ds2, di2 = _deriv(s2, i2)
        s3 = np.clip(s + 0.5 * dt * ds2, 0.0, 1.0)
        i3 = np.clip(inf + 0.5 * dt * di2, 0.0, 1.0)
        ds3, di3 = _deriv(s3, i3)
        s4 = np.clip(s + dt * ds3, 0.0, 1.0)
        i4 = np.clip(inf + dt * di3, 0.0, 1.0)
        ds4, di4 = _deriv(s4, i4)
        s = np.clip(s + (dt / 6.0) * (ds1 + 2.0 * ds2 + 2.0 * ds3 + ds4), 0.0, 1.0)
        inf = np.clip(inf + (dt / 6.0) * (di1 + 2.0 * di2 + 2.0 * di3 + di4), 0.0, 1.0)
        # Preserve simplex S + I <= 1
        tot = np.maximum(s + inf, 1.0)
        s = s / tot
        inf = inf / tot
        col = obs_map.get(step)
        if col is not None:
            out[:, col] = inf
    return out


def make_bernoulli_glm_structured() -> StructuredFamily:
    """Classic sbibm `bernoulli_glm` 10D exponential-family sufficient-statistic parity wrapper.

    Uses the identical lagged-stimulus design matrix (`RandomState(42)`), smooth 2nd-order filter
    prior precision, and MALA reference kernel as `bernoulli_glm_raw`, emitting the canonical 10D
    sufficient statistic `s = X^T y` (`s[0] = sum(spikes)`, `s[1:] = X[:, 1:]^T spikes`).
    """
    stimulus = np.random.RandomState(42).randn(100).astype(np.float32)
    design = np.ones((100, 10), dtype=np.float64)
    for j in range(9):
        design[:j, j + 1] = 0.0
        design[j:, j + 1] = stimulus[: 100 - j]
    diff = np.eye(9) - np.eye(9, k=-1)
    filt = diff @ diff + np.diag(np.sqrt(np.arange(9) / 9))
    precision = np.eye(10) * 0.5
    precision[1:, 1:] = filt.T @ filt
    chol = np.linalg.cholesky(np.linalg.inv(precision))

    def prior(n, rng):
        return rng.normal(size=(int(n), 10)) @ chol.T

    def simulate(theta, rng):
        arr = np.asarray(theta, dtype=np.float64)
        single = arr.ndim == 1
        th2 = np.atleast_2d(arr)
        spikes = rng.binomial(1, expit(th2 @ design.T)).astype(np.float64)
        suff = spikes @ design
        return suff[0] if single else suff

    def reference(y_suff, n, rng):
        s_vec = np.asarray(y_suff, dtype=np.float64).reshape(10)
        mode = np.zeros(10)
        for _ in range(30):
            p = expit(design @ mode)
            h = precision + (design.T * (p * (1.0 - p))) @ design
            step = np.linalg.solve(h, s_vec - design.T @ p - precision @ mode)
            mode += step
            if np.linalg.norm(step) < 1e-8:
                break
        p_final = expit(design @ mode)
        h = precision + (design.T * (p_final * (1.0 - p_final))) @ design
        L = np.linalg.cholesky(np.linalg.inv(h))

        def target(z):
            theta = mode + z @ L.T
            eta = theta @ design.T
            lp = theta @ s_vec - np.logaddexp(0.0, eta).sum(1) - 0.5 * ((theta @ precision) * theta).sum(1)
            grad = (s_vec[None, :] - expit(eta) @ design - theta @ precision) @ L
            return lp, z + 0.5 * 0.7**2 * grad

        z = rng.normal(size=(int(n), 10))
        lp, mu = target(z)
        for _ in range(96):
            prop = mu + 0.7 * rng.normal(size=z.shape)
            val, back = target(prop)
            ratio = val - lp + (((prop - mu) ** 2 - (z - back) ** 2).sum(1)) / (2.0 * 0.7**2)
            ok = np.log(rng.random(int(n))) < ratio
            z[ok], lp[ok], mu[ok] = prop[ok], val[ok], back[ok]
        return mode + z @ L.T

    return _unbounded_task(
        "bernoulli_glm",
        10,
        10,
        prior,
        simulate,
        reference,
        "Classic sbibm Bernoulli GLM with canonical 10D sufficient statistics s = X^T y.",
        log_prior=lambda t: float(
            -5.0 * math.log(2.0 * math.pi) - np.log(chol.diagonal()).sum() - 0.5 * t @ precision @ t
        ),
        ref_tier="numerical",
    )


def make_sbibm_sir_ode_structured() -> StructuredFamily:
    """Classic sbibm deterministic SIR ODE (`N=1e6, I0=1`, 10 Binomial count observations) with 2D grid ref."""
    from scipy.special import gammaln as _gammaln

    mu_b, sd_b = math.log(0.4), 0.5
    mu_g, sd_g = math.log(0.125), 0.2
    n_trials = 1000
    bounds = (ParamBound("lower", lo=0.0), ParamBound("lower", lo=0.0))

    def prior(n, rng):
        n = int(n)
        return np.column_stack(
            [
                np.exp(rng.normal(mu_b, sd_b, size=n)),
                np.exp(rng.normal(mu_g, sd_g, size=n)),
            ]
        )

    def log_prior(t):
        arr = np.asarray(t, dtype=np.float64)
        if arr.shape != (2,) or arr[0] <= 0.0 or arr[1] <= 0.0:
            return -math.inf
        lb, lg = math.log(float(arr[0])), math.log(float(arr[1]))
        return float(
            norm.logpdf(lb, mu_b, sd_b) - lb + norm.logpdf(lg, mu_g, sd_g) - lg
        )

    def simulate(theta, rng):
        raw = np.asarray(theta, dtype=np.float64)
        single = raw.ndim == 1
        arr = np.atleast_2d(raw)
        probs = np.clip(_simulate_sir_ode_fractions(arr[:, 0], arr[:, 1]), 0.0, 1.0)
        counts = rng.binomial(n_trials, probs).astype(np.float64)
        return counts[0] if single else counts

    # Stage 1 precomputed 75x75 coarse prior grid -> Stage 2 local Laplace mode + 2x2 Hessian ->
    # Stage 3 rotated 65x65 principal-axis grid in whitened coordinates u in [-6, 6]^2 (>5 pts/SD)
    zb_coarse = np.linspace(-4.0, 4.0, 75)
    zg_coarse = np.linspace(-4.0, 4.0, 75)
    ZB_c, ZG_c = np.meshgrid(zb_coarse, zg_coarse, indexing="ij")
    zb_c_flat = ZB_c.ravel()
    zg_c_flat = ZG_c.ravel()
    lb_c = mu_b + sd_b * zb_c_flat
    lg_c = mu_g + sd_g * zg_c_flat
    probs_c = np.clip(_simulate_sir_ode_fractions(np.exp(lb_c), np.exp(lg_c)), 1e-12, 1.0 - 1e-12)
    lp_prior_c = -0.5 * (zb_c_flat * zb_c_flat + zg_c_flat * zg_c_flat)

    def _sir_ll(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sum(
            _gammaln(n_trials + 1.0)
            - _gammaln(y + 1.0)
            - _gammaln(n_trials - y + 1.0)
            + y[None, :] * np.log(probs)
            + (n_trials - y)[None, :] * np.log1p(-probs),
            axis=1,
        )

    def _eval_lp_z(z_pts: np.ndarray, y: np.ndarray) -> np.ndarray:
        zb = z_pts[:, 0]
        zg = z_pts[:, 1]
        probs = np.clip(
            _simulate_sir_ode_fractions(np.exp(mu_b + sd_b * zb), np.exp(mu_g + sd_g * zg)),
            1e-12,
            1.0 - 1e-12,
        )
        return -0.5 * (zb * zb + zg * zg) + _sir_ll(probs, y)

    def reference(y_obs, n, rng):
        from scipy.optimize import minimize as _minimize

        y = np.asarray(y_obs, dtype=np.float64).reshape(10)
        lp_c = lp_prior_c + _sir_ll(probs_c, y)
        best_idx = int(np.argmax(lp_c))
        z_init = np.array([zb_c_flat[best_idx], zg_c_flat[best_idx]], dtype=np.float64)

        # Stage 2: local mode refinement + finite-difference 2x2 negative Hessian in z-space
        opt = _minimize(
            lambda z_v: float(-_eval_lp_z(np.asarray(z_v, dtype=np.float64).reshape(1, 2), y)[0]),
            z_init,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 80},
        )
        z_hat = np.clip(np.asarray(opt.x, dtype=np.float64), -5.0, 5.0)
        eps = 2e-3
        stencil = np.array(
            [
                z_hat,
                z_hat + [eps, 0.0],
                z_hat + [-eps, 0.0],
                z_hat + [0.0, eps],
                z_hat + [0.0, -eps],
                z_hat + [eps, eps],
                z_hat + [eps, -eps],
                z_hat + [-eps, eps],
                z_hat + [-eps, -eps],
            ],
            dtype=np.float64,
        )
        f = _eval_lp_z(stencil, y)
        h00 = -(f[1] - 2.0 * f[0] + f[2]) / (eps * eps)
        h11 = -(f[3] - 2.0 * f[0] + f[4]) / (eps * eps)
        h01 = -(f[5] - f[6] - f[7] + f[8]) / (4.0 * eps * eps)
        hess = np.array([[h00, h01], [h01, h11]], dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(hess)
        # Ensure strictly positive-definite local metric (floor curvature at prior precision 1.0)
        eigvals_pd = np.maximum(eigvals, 1.0)
        cov_z = (eigvecs * (1.0 / eigvals_pd)) @ eigvecs.T
        cov_z = 0.5 * (cov_z + cov_z.T)
        l_z = np.linalg.cholesky(cov_z)

        # Stage 3: 65x65 rotated grid in whitened local coordinates u in [-6, 6]^2 (du = 0.1875 -> 5.3 pts/SD)
        u_1d = np.linspace(-6.0, 6.0, 65)
        du = float(u_1d[1] - u_1d[0])
        U0, U1 = np.meshgrid(u_1d, u_1d, indexing="ij")
        u_grid = np.column_stack([U0.ravel(), U1.ravel()])
        z_grid = z_hat[None, :] + u_grid @ l_z.T
        # Constant Jacobian |det l_z| cancels in normalized weights
        lp_f = _eval_lp_z(z_grid, y)
        w_f = np.exp(lp_f - float(logsumexp(lp_f)))
        w_f /= float(np.sum(w_f))

        u0 = rng.random() / int(n)
        positions = u0 + np.arange(int(n), dtype=np.float64) / int(n)
        cdf = np.cumsum(w_f)
        cdf[-1] = 1.0
        idx = np.clip(np.searchsorted(cdf, positions), 0, u_grid.shape[0] - 1)
        rng.shuffle(idx)
        # Uniform jitter within each rotated u-cell mapped back through l_z
        u_jitter = u_grid[idx] + (rng.random((int(n), 2)) - 0.5) * du
        z_draws = z_hat[None, :] + u_jitter @ l_z.T
        return np.column_stack(
            [np.exp(mu_b + sd_b * z_draws[:, 0]), np.exp(mu_g + sd_g * z_draws[:, 1])]
        )

    base = GenerativeFamily(
        family_id="sbibm_sir_ode",
        theta_dim=2,
        obs_dim=10,
        access="simulator",
        sample_prior=prior,
        simulate=simulate,
        prior_log_density=log_prior,
        description="Classic sbibm deterministic SIR ODE (N=1e6, I0=1) with 10 Binomial count observations.",
    )
    return StructuredFamily(
        base=base,
        param_bounds=bounds,
        obs_kind="dense",
        item_dim=10,
        split="dev",
        reference_posterior=reference,
        ref_tier="numerical",
    )


def make_gw_chirp_lowsnr_structured() -> StructuredFamily:
    """Compact low-SNR gravitational-wave inspiral chirp waveform task (`theta_dim=4, obs_dim=64`, `sequence_1d`).

    Parameters (uniform box prior):
      0. `chirp_mass` `M_c in [10.0, 40.0]`
      1. `t_c in [0.65, 0.85]` (coalescence time inside `[0, 1]`)
      2. `phi_c in [0.0, 2*pi]` (coalescence phase)
      3. `log_amp in [-0.7, 0.7]` (log signal amplitude)

    Evaluates a Newtonian inspiral chirp `h(t; theta)` with smooth merger cutoff on 64 uniform
    time samples plus additive white Gaussian detector noise (`sigma = 1.6`, matched-filter SNR ~3-6).
    Note: `phi_c` uses a box `[0, 2*pi]` representation and `ref_tier="none"` (evaluated via SBC/TARP/predictive checks).
    """
    bounds = (
        ParamBound("bounded", 10.0, 40.0),
        ParamBound("bounded", 0.65, 0.85),
        ParamBound("bounded", 0.0, 2.0 * math.pi),
        ParamBound("bounded", -0.7, 0.7),
    )
    lo = np.array([b.lo for b in bounds], dtype=np.float64)
    hi = np.array([b.hi for b in bounds], dtype=np.float64)
    log_prior_const = float(-np.sum(np.log(hi - lo)))
    t_grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    noise_sd = 1.6

    def prior(n, rng):
        return rng.uniform(lo, hi, size=(int(n), 4))

    def log_prior(t):
        arr = np.asarray(t, dtype=np.float64)
        if arr.shape != (4,) or not np.all((arr > lo) & (arr < hi)):
            return -math.inf
        return log_prior_const

    def _waveform(th2: np.ndarray) -> np.ndarray:
        mc = th2[:, 0:1] / 25.0  # normalized chirp mass
        tc = th2[:, 1:2]
        phi_c = th2[:, 2:3]
        amp = np.exp(th2[:, 3:4])
        tau = np.maximum(tc - t_grid[None, :], 0.0)
        active = tau > 1e-4
        tau_safe = np.where(active, tau, 1.0)
        # Smooth merger taper over the final 0.04 time units before t_c
        taper = np.where(active, np.minimum(tau_safe / 0.04, 1.0), 0.0)
        taper = 0.5 * (1.0 - np.cos(math.pi * taper))
        env = amp * taper * np.power(tau_safe + 0.05, -0.25)
        phase = phi_c - 18.0 * np.power(mc, -5.0 / 8.0) * np.power(tau_safe, 5.0 / 8.0)
        return np.where(active, env * np.cos(phase), 0.0)

    def simulate(theta, rng):
        raw = np.asarray(theta, dtype=np.float64)
        single = raw.ndim == 1
        th2 = np.atleast_2d(raw)
        y = _waveform(th2) + rng.normal(0.0, noise_sd, size=(th2.shape[0], 64))
        return y[0] if single else y

    base = GenerativeFamily(
        family_id="gw_chirp_lowsnr",
        theta_dim=4,
        obs_dim=64,
        access="simulator",
        sample_prior=prior,
        simulate=simulate,
        prior_log_density=log_prior,
        description="Compact low-SNR gravitational-wave inspiral chirp waveform (4D params, 64-sample sequence).",
    )
    return StructuredFamily(
        base=base,
        param_bounds=bounds,
        obs_kind="sequence_1d",
        item_dim=1,
        split="dev",
        reference_posterior=None,
        ref_tier="none",
    )


def make_bernoulli_glm_raw_structured():
    """sbibm stimulus and smooth filter precision, retaining all 100 binary trials."""
    stimulus = np.random.RandomState(42).randn(100).astype(np.float32)
    design = np.ones((100, 10))
    for j in range(9):
        design[:j, j + 1] = 0
        design[j:, j + 1] = stimulus[: 100 - j]
    diff = np.eye(9) - np.eye(9, k=-1)
    filt = diff @ diff + np.diag(np.sqrt(np.arange(9) / 9))
    precision = np.eye(10) * 0.5
    precision[1:, 1:] = filt.T @ filt
    chol = np.linalg.cholesky(np.linalg.inv(precision))

    def prior(n, rng):
        return rng.normal(size=(n, 10)) @ chol.T

    def simulate(theta, rng):
        return rng.binomial(1, expit(theta @ design.T)).astype(float)

    def reference(y, n, rng):
        # Laplace initialization and constant metric, MH-corrected in whitened space.
        mode = np.zeros(10)
        for _ in range(30):
            p = expit(design @ mode)
            h = precision + (design.T * (p * (1 - p))) @ design
            step = np.linalg.solve(h, design.T @ (y - p) - precision @ mode)
            mode += step
            if np.linalg.norm(step) < 1e-8:
                break
        L = np.linalg.cholesky(np.linalg.inv(h))

        def target(z):
            theta = mode + z @ L.T
            eta = theta @ design.T
            lp = eta @ y - np.logaddexp(0, eta).sum(1) - 0.5 * ((theta @ precision) * theta).sum(1)
            grad = ((y - expit(eta)) @ design - theta @ precision) @ L
            return lp, z + 0.5 * 0.7**2 * grad

        z = rng.normal(size=(n, 10))
        lp, mu = target(z)
        for _ in range(96):
            prop = mu + 0.7 * rng.normal(size=z.shape)
            val, back = target(prop)
            ratio = val - lp + (((prop - mu) ** 2 - (z - back) ** 2).sum(1)) / (2 * 0.7**2)
            ok = np.log(rng.random(n)) < ratio
            z[ok], lp[ok], mu[ok] = prop[ok], val[ok], back[ok]
        return mode + z @ L.T

    # Stimulus matrix X is fixed and unobserved, so X^T y is position-specific rather
    # than translation-invariant; keep obs_kind="dense" so encoders preserve positions.
    return _unbounded_task(
        "bernoulli_glm_raw",
        10,
        100,
        prior,
        simulate,
        reference,
        "Lueckmann et al. (2021) lagged-stimulus GLM, raw spikes.",
        log_prior=lambda t: float(
            -5 * math.log(2 * math.pi) - np.log(chol.diagonal()).sum() - 0.5 * t @ precision @ t
        ),
    )


def _importance_mh(prior, loglik, n, rng, proposal=None):
    """Prior importance initialization. Independent prior or symmetric random-walk MH."""
    pool = prior(max(65536, 128 * n), rng)
    ll = loglik(pool)
    idx = rng.choice(len(pool), n, p=np.exp(ll - logsumexp(ll)))
    state, cur = pool[idx], ll[idx]
    for _ in range(96):
        if proposal is None:
            prop, correction = prior(n, rng), 0.0
        else:
            prop, correction = proposal(state, rng)
        val = loglik(prop)
        ok = np.log(rng.random(n)) < val - cur + correction
        state[ok], cur[ok] = prop[ok], val[ok]
    return state


def make_inverse_kinematics_structured():
    """Ardizzone et al. arm with a vertical base offset and Gaussian sensor noise."""
    sd = np.array([0.25, 0.5, 0.5, 0.5])

    def prior(n, rng):
        return rng.normal(size=(n, 4)) * sd

    def endpoint(theta):
        angles = np.cumsum(theta[..., 1:], axis=-1)
        lengths = np.array([0.5, 0.5, 1.0])
        return np.stack((np.cos(angles) @ lengths, theta[..., 0] + np.sin(angles) @ lengths), axis=-1)

    def simulate(theta, rng):
        y = endpoint(theta)
        return y + rng.normal(0, 0.02, y.shape)

    def reference(y, n, rng):
        def proposal(x, rng):
            z = x + rng.normal(size=x.shape) * rng.choice([0.01, 0.03, 0.09], size=(len(x), 1))
            return z, 0.5 * ((x**2 - z**2) / sd**2).sum(1)

        return _importance_mh(
            prior, lambda x: -0.5 * (((endpoint(x) - y) / 0.02) ** 2).sum(1), n, rng, proposal
        )

    return _unbounded_task(
        "inverse_kinematics_4d",
        4,
        2,
        prior,
        simulate,
        reference,
        "Noisy three-link inverse kinematics (Ardizzone et al., 2019).",
        log_prior=lambda t: float(norm.logpdf(t, scale=sd).sum()),
    )


_WFPT_KS = np.arange(-8, 9, dtype=np.float64)
_WFPT_KL = np.arange(1, 13, dtype=np.float64)


def wfpt_logpdf(
    tau: np.ndarray | float,
    choice: np.ndarray | float,
    v: np.ndarray | float,
    a: np.ndarray | float,
    w: np.ndarray | float,
) -> np.ndarray:
    """Log first-passage time density for the Wiener diffusion `dx = v dt + dW` on `(0, a)`.

    Uses Navarro & Fuss (2009) dual-regime small-time (`t_s < 0.25`) and large-time (`t_s >= 0.25`)
    series evaluated in shifted log-space (zero overflow/underflow). `choice < 0` evaluates the
    lower boundary `0`; `choice > 0` uses exact symmetry `(v, w) -> (-v, 1 - w)` for boundary `a`.
    """
    tau_arr, ch_arr, v_arr, a_arr, w_arr = np.broadcast_arrays(
        np.asarray(tau, dtype=np.float64),
        np.asarray(choice, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
        np.asarray(a, dtype=np.float64),
        np.asarray(w, dtype=np.float64),
    )
    valid = (
        np.isfinite(tau_arr)
        & (tau_arr > 0.0)
        & np.isfinite(v_arr)
        & np.isfinite(a_arr)
        & (a_arr > 0.0)
        & np.isfinite(w_arr)
        & (w_arr > 0.0)
        & (w_arr < 1.0)
    )
    out = np.full(tau_arr.shape, -np.inf, dtype=np.float64)
    if not np.any(valid):
        return out

    t_v = tau_arr[valid]
    c_v = ch_arr[valid]
    v_eff = np.where(c_v >= 0.0, -v_arr[valid], v_arr[valid])
    a_v = a_arr[valid]
    w_eff = np.where(c_v >= 0.0, 1.0 - w_arr[valid], w_arr[valid])

    t_s = t_v / (a_v * a_v)
    small = t_s < 0.25
    log_p0 = np.empty_like(t_s)

    if np.any(small):
        ts_s = t_s[small]
        w_s = w_eff[small]
        w_2k = w_s[:, None] + 2.0 * _WFPT_KS[None, :]
        exp_s = -2.0 * _WFPT_KS[None, :] * (_WFPT_KS[None, :] + w_s[:, None]) / ts_s[:, None]
        series_s = np.sum(w_2k * np.exp(exp_s), axis=-1)
        log_p0[small] = (
            -0.5 * math.log(2.0 * math.pi)
            - 1.5 * np.log(ts_s)
            - (w_s * w_s) / (2.0 * ts_s)
            + np.log(np.maximum(series_s, 1e-300))
        )

    if np.any(~small):
        ts_l = t_s[~small]
        w_l = w_eff[~small]
        kl = _WFPT_KL[None, :]
        exp_l = -0.5 * (kl * kl - 1.0) * (math.pi * math.pi) * ts_l[:, None]
        series_l = np.sum(kl * np.sin(kl * math.pi * w_l[:, None]) * np.exp(exp_l), axis=-1)
        log_p0[~small] = (
            math.log(math.pi)
            - 0.5 * (math.pi * math.pi) * ts_l
            + np.log(np.maximum(series_l, 1e-300))
        )

    out[valid] = -2.0 * np.log(a_v) - v_eff * a_v * w_eff - 0.5 * (v_eff * v_eff) * t_v + log_p0
    return out


def wfpt_log_survival(
    t_max: float,
    v: np.ndarray | float,
    a: np.ndarray | float,
    w: np.ndarray | float,
) -> np.ndarray:
    """Log total survival probability `log P(tau >= t_max | v, a, w)` for censored DDM trials.

    Uses the exact killed-Brownian image-method Gaussian CDF series for short scaled times
    (`t_s = t_max / a^2 < 0.25`) and the exact Fourier integral series for `t_s >= 0.25`,
    returning exact `0.0` for `t_max <= 0` and guaranteeing `log_surv <= 0.0`.
    """
    v_arr, a_arr, w_arr = np.broadcast_arrays(
        np.asarray(v, dtype=np.float64),
        np.asarray(a, dtype=np.float64),
        np.asarray(w, dtype=np.float64),
    )
    t_val = float(t_max)
    if not math.isfinite(t_val) or t_val <= 0.0:
        return np.zeros(v_arr.shape, dtype=np.float64)

    flat_shape = v_arr.size
    v_r = v_arr.ravel()
    a_r = a_arr.ravel()
    w_r = w_arr.ravel()
    t_s = t_val / (a_r * a_r)
    small = t_s < 0.25
    out = np.empty(flat_shape, dtype=np.float64)

    if np.any(small):
        vs = v_r[small][:, None]
        as_ = a_r[small][:, None]
        ws = w_r[small][:, None]
        x0 = ws * as_
        sqrt_t = math.sqrt(t_val)
        ks = _WFPT_KS[None, :]
        # Exact integral of killed-BM transition density over (0, a)
        m_pos = x0 - 2.0 * ks * as_ + vs * t_val
        m_neg = -x0 - 2.0 * ks * as_ + vs * t_val
        c_pos = ndtr((as_ - m_pos) / sqrt_t) - ndtr((-m_pos) / sqrt_t)
        c_neg = ndtr((as_ - m_neg) / sqrt_t) - ndtr((-m_neg) / sqrt_t)
        # Evaluate in log-safe form only where CDF differences are strictly positive
        e_pos = -2.0 * ks * as_ * vs
        e_neg = -2.0 * (x0 + ks * as_) * vs
        term_pos = np.where(c_pos > 0.0, np.exp(np.clip(e_pos, -700.0, 700.0)) * c_pos, 0.0)
        term_neg = np.where(c_neg > 0.0, np.exp(np.clip(e_neg, -700.0, 700.0)) * c_neg, 0.0)
        surv_s = np.sum(term_pos - term_neg, axis=-1)
        out[small] = np.log(np.clip(surv_s, 1e-300, 1.0))

    if np.any(~small):
        vl = v_r[~small][:, None]
        al = a_r[~small][:, None]
        wl = w_r[~small][:, None]
        va_l = vl * al
        kl = _WFPT_KL
        kpi = kl * math.pi
        sin_kw = np.sin(kpi[None, :] * wl)
        sign_k = np.where((kl.astype(np.int64) % 2) == 1, 1.0, -1.0)[None, :]
        base_decay = -0.5 * (vl * vl + (kpi[None, :] / al) ** 2) * t_val
        e_lo = -va_l * wl + base_decay
        e_hi = va_l * (1.0 - wl) + base_decay
        shift = np.maximum(np.max(e_lo, axis=-1, keepdims=True), np.max(e_hi, axis=-1, keepdims=True))
        coeff = (2.0 * kpi[None, :]) / (va_l * va_l + kpi[None, :] ** 2) * sin_kw
        terms = coeff * (np.exp(e_lo - shift) + sign_k * np.exp(e_hi - shift))
        total = np.sum(terms, axis=-1)
        out[~small] = np.minimum(shift[:, 0] + np.log(np.maximum(total, 1e-300)), 0.0)

    return out.reshape(v_arr.shape)


def _ddm_log_posterior_batch(
    thetas: np.ndarray, choices: np.ndarray, rts: np.ndarray
) -> np.ndarray:
    """Vectorized Navarro-Fuss DDM approximate log posterior for batch `thetas: (M, 4)`.

    Enforces exact simulator support `max(0.1, max(rt) - 5.0) < t0 < min(0.5, min(rt))` so no
    candidate `t0` yields an impossible elapsed decision time `tau > 5.0`.
    """
    arr = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
    v = arr[:, 0]
    a = arr[:, 1]
    w = arr[:, 2]
    t0 = arr[:, 3]
    min_rt = float(np.min(rts))
    max_rt = float(np.max(rts))
    t0_lo_eff = max(0.1, max_rt - 5.0 - 1e-6)
    in_sup = (
        np.isfinite(arr).all(axis=1)
        & (a > 0.6)
        & (a < 2.5)
        & (w > 0.25)
        & (w < 0.75)
        & (t0 > t0_lo_eff)
        & (t0 < min(0.5, min_rt))
    )
    out = np.full(arr.shape[0], -np.inf, dtype=np.float64)
    if not np.any(in_sup):
        return out

    idx = np.flatnonzero(in_sup)
    v_i, a_i, w_i, t0_i = v[idx], a[idx], w[idx], t0[idx]
    tau = rts[None, :] - t0_i[:, None]  # (K, N)
    impossible = tau > (5.0 + 1e-6)
    cens = np.abs(tau - 5.0) <= 1e-6

    ll = np.zeros(idx.size, dtype=np.float64)
    if np.any(~cens & ~impossible):
        ll_mat = np.where(
            cens | impossible,
            0.0,
            wfpt_logpdf(
                np.where(cens | impossible, 1.0, tau),
                choices[None, :],
                v_i[:, None],
                a_i[:, None],
                w_i[:, None],
            ),
        )
        ll += np.sum(ll_mat, axis=1)
    if np.any(cens):
        n_cens = np.sum(cens, axis=1)
        ll += n_cens * wfpt_log_survival(5.0, v_i, a_i, w_i)
    ll = np.where(np.any(impossible, axis=1), -np.inf, ll)

    lp = norm.logpdf(v_i, scale=1.5) - math.log(1.9 * 0.5 * 0.4)
    out[idx] = np.where(np.isfinite(ll), ll + lp, -np.inf)
    return out


def _ddm_reference_posterior(
    y: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Approximate continuous Navarro-Fuss DDM reference posterior via vectorized multi-chain MH.

    Note (`ref_tier = "approximate"`): evaluates the continuous Wiener first-passage likelihood
    with total survival censoring at `tau = 5.0`, rather than the discrete `dt = 0.005`
    Euler-Maruyama boundary-crossing lattice and nearer-boundary censoring rule of `simulate_set`.
    """
    mat = np.asarray(y, dtype=np.float64).reshape(-1, 2)
    choices = mat[:, 0]
    rts = mat[:, 1]
    min_rt = float(np.min(rts))
    max_rt = float(np.max(rts))
    t0_lo = max(0.1, max_rt - 5.0)
    t0_hi = min(0.5, min_rt)
    if t0_hi <= t0_lo + 1e-6:
        raise ValueError(
            f"ddm_varn observation has empty feasible t0 interval ({t0_lo}, {t0_hi})"
        )

    a_lo, a_hi = 0.6, 2.5
    w_lo, w_hi = 0.25, 0.75

    def u_to_theta_and_ld(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = u[:, 0]
        ua, uw, ut = u[:, 1], u[:, 2], u[:, 3]
        sa = expit(ua)
        sw = expit(uw)
        st = expit(ut)
        a = a_lo + (a_hi - a_lo) * sa
        w = w_lo + (w_hi - w_lo) * sw
        t0 = t0_lo + (t0_hi - t0_lo) * st
        # Exact unclipped log-sigmoid Jacobian (`log(s(u)*(1-s(u))) = log_expit(u) + log_expit(-u)`)
        ld = (
            math.log(a_hi - a_lo)
            + log_expit(ua)
            + log_expit(-ua)
            + math.log(w_hi - w_lo)
            + log_expit(uw)
            + log_expit(-uw)
            + math.log(t0_hi - t0_lo)
            + log_expit(ut)
            + log_expit(-ut)
        )
        # Reject numerically saturated boundary proposals fail-closed
        in_open = (
            np.isfinite(u).all(axis=1)
            & (a > a_lo)
            & (a < a_hi)
            & (w > w_lo)
            & (w < w_hi)
            & (t0 > t0_lo)
            & (t0 < t0_hi)
        )
        ld = np.where(in_open, ld, -np.inf)
        return np.column_stack((v, a, w, t0)), ld

    def theta_to_u(th: np.ndarray) -> np.ndarray:
        eps = 1e-6
        pa = np.clip((th[:, 1] - a_lo) / (a_hi - a_lo), eps, 1.0 - eps)
        pw = np.clip((th[:, 2] - w_lo) / (w_hi - w_lo), eps, 1.0 - eps)
        pt = np.clip((th[:, 3] - t0_lo) / (t0_hi - t0_lo), eps, 1.0 - eps)
        return np.column_stack(
            (th[:, 0], np.log(pa / (1.0 - pa)), np.log(pw / (1.0 - pw)), np.log(pt / (1.0 - pt)))
        )

    n_chains = 8
    n_init = 512
    a_margin = min(1e-4, 0.1 * (a_hi - a_lo))
    w_margin = min(1e-4, 0.1 * (w_hi - w_lo))
    t0_margin = min(1e-4, 0.1 * (t0_hi - t0_lo))
    init_th = np.column_stack(
        (
            rng.normal(0.0, 1.5, n_init),
            rng.uniform(a_lo + a_margin, a_hi - a_margin, n_init),
            rng.uniform(w_lo + w_margin, w_hi - w_margin, n_init),
            rng.uniform(t0_lo + t0_margin, t0_hi - t0_margin, n_init),
        )
    )
    init_lp = _ddm_log_posterior_batch(init_th, choices, rts)
    finite_mask = np.isfinite(init_lp)
    if np.any(finite_mask):
        lp_f = init_lp[finite_mask]
        probs = np.exp(lp_f - float(logsumexp(lp_f)))
        probs /= probs.sum()
        pick = rng.choice(np.flatnonzero(finite_mask), size=n_chains, replace=True, p=probs)
        u_cur = theta_to_u(init_th[pick])
    else:
        u_cur = np.zeros((n_chains, 4), dtype=np.float64)

    th_cur, ld_cur = u_to_theta_and_ld(u_cur)
    lp_cur = _ddm_log_posterior_batch(th_cur, choices, rts) + ld_cur

    chol = np.eye(4, dtype=np.float64) * 0.35
    scale = 1.0
    n_warmup = 450
    thin = 3
    steps_per_chain = max(int(math.ceil(int(n_draws) / n_chains)), 32)
    warm_hist = np.empty((n_warmup, n_chains, 4), dtype=np.float64)

    for step in range(n_warmup):
        prop_u = u_cur + (rng.standard_normal((n_chains, 4)) @ chol.T) * scale
        prop_th, prop_ld = u_to_theta_and_ld(prop_u)
        prop_lp = _ddm_log_posterior_batch(prop_th, choices, rts) + prop_ld
        log_acc = prop_lp - lp_cur
        accept = np.isfinite(prop_lp) & (np.log(rng.random(n_chains)) < log_acc)
        u_cur[accept] = prop_u[accept]
        th_cur[accept] = prop_th[accept]
        lp_cur[accept] = prop_lp[accept]
        warm_hist[step] = u_cur
        acc_rate = float(np.mean(accept))
        scale *= math.exp(0.05 * (acc_rate - 0.28))
        scale = float(np.clip(scale, 0.05, 5.0))
        if step in (150, 300, 420):
            pts = warm_hist[max(0, step - 120) : step + 1].reshape(-1, 4)
            cov = np.cov(pts, rowvar=False) + 1e-4 * np.eye(4)
            chol = np.linalg.cholesky(cov) * (2.38 / math.sqrt(4.0))
            scale = 1.0

    collected = np.empty((steps_per_chain, n_chains, 4), dtype=np.float64)
    for s_idx in range(steps_per_chain):
        for _ in range(thin):
            prop_u = u_cur + (rng.standard_normal((n_chains, 4)) @ chol.T) * scale
            prop_th, prop_ld = u_to_theta_and_ld(prop_u)
            prop_lp = _ddm_log_posterior_batch(prop_th, choices, rts) + prop_ld
            accept = np.isfinite(prop_lp) & (np.log(rng.random(n_chains)) < (prop_lp - lp_cur))
            u_cur[accept] = prop_u[accept]
            th_cur[accept] = prop_th[accept]
            lp_cur[accept] = prop_lp[accept]
        collected[s_idx] = th_cur

    flat = collected.reshape(-1, 4)
    perm = rng.permutation(flat.shape[0])[: int(n_draws)]
    return flat[perm]


def make_ddm_varn_structured(default_n=48, n_min=24, n_max=96):
    """BayesFlow-style drift diffusion. Unfinished trials use the nearer boundary at 5 s."""

    def prior(n, rng):
        return np.column_stack(
            (
                rng.normal(0, 1.5, n),
                rng.uniform(0.6, 2.5, n),
                rng.uniform(0.25, 0.75, n),
                rng.uniform(0.1, 0.5, n),
            )
        )

    def simulate_set(theta, n, rng):
        v, a, w, t0 = np.repeat(np.atleast_2d(theta), n, axis=0).T
        x = w * a
        rt = t0 + 5.0
        active = np.arange(len(v))
        for step in range(1, 1001):
            x[active] += 0.005 * v[active] + math.sqrt(0.005) * rng.standard_normal(len(active))
            hit = (x[active] <= 0) | (x[active] >= a[active])
            done = active[hit]
            rt[done] = t0[done] + 0.005 * step
            active = active[~hit]
            if not len(active):
                break
        return np.column_stack((np.where(x >= a * 0.5, 1.0, -1.0), rt)).reshape(*theta.shape[:-1], n, 2)

    def simulate(theta, rng):
        return simulate_set(theta, default_n, rng).reshape(*theta.shape[:-1], default_n * 2)

    def shifted(n, rng):
        x = prior(n, rng)
        x[:, 0] += 1.5
        return x

    def log_prior(t):
        if not (0.6 <= t[1] <= 2.5 and 0.25 <= t[2] <= 0.75 and 0.1 <= t[3] <= 0.5):
            return -math.inf
        return float(norm.logpdf(t[0], scale=1.5) - math.log(1.9 * 0.5 * 0.4))

    base = GenerativeFamily(
        "ddm_varn",
        4,
        default_n * 2,
        "simulator",
        prior,
        simulate,
        prior_log_density=log_prior,
        description="Radev et al. drift diffusion with variable trial counts.",
    )
    return StructuredFamily(
        base,
        (
            ParamBound(),
            ParamBound("bounded", 0.6, 2.5),
            ParamBound("bounded", 0.25, 0.75),
            ParamBound("bounded", 0.1, 0.5),
        ),
        "exchangeable_set",
        2,
        variable_n_range=(n_min, n_max),
        simulate_set=simulate_set,
        reference_posterior=_ddm_reference_posterior,
        shifted_prior_sample=shifted,
        ref_tier="approximate",
    )


def make_ricker_structured():
    bounds = (
        ParamBound("bounded", 3.0, 4.5),
        ParamBound("bounded", 0.05, 0.6),
        ParamBound("bounded", 2.0, 12.0),
    )

    def prior(n, rng):
        return rng.uniform([3.0, 0.05, 2.0], [4.5, 0.6, 12.0], (n, 3))

    def simulate(theta, rng):
        log_r, sigma, phi = np.atleast_2d(theta).T
        log_n = np.zeros_like(phi)
        out = np.empty((len(phi), 50))
        for j in range(50):
            log_n += log_r - np.exp(log_n) + sigma * rng.normal(size=len(phi))
            out[:, j] = rng.poisson(phi * np.exp(log_n))
        return out.reshape(*theta.shape[:-1], 50)

    return StructuredFamily(
        GenerativeFamily(
            "holdout_ricker_chaotic_ts",
            3,
            50,
            "simulator",
            prior,
            simulate,
            prior_log_density=lambda t: (
                -math.log(1.5 * 0.55 * 10) if all(b.contains(x) for b, x in zip(bounds, t)) else -math.inf
            ),
            description="Wood (2010) stochastic Ricker map with Poisson counts.",
        ),
        bounds,
        "sequence_1d",
        1,
        "holdout",
    )


def make_simformer_tree_structured():
    """Simformer-inspired tree. Marginalize noisy leaves in the ancestral independence MH."""

    def ancestors(n, rng):
        root = rng.normal(size=n)
        return np.column_stack(
            (root, np.sin(2 * root) + rng.normal(0, 0.3, n), np.cos(2 * root) + rng.normal(0, 0.3, n))
        )

    def means(x):
        a, b = x[:, 1], x[:, 2]
        return np.column_stack((a * a, np.sin(3 * a), b * b, np.sin(3 * b)))

    def prior(n, rng):
        x = ancestors(n, rng)
        return np.column_stack((x, means(x) + rng.normal(0, 0.2, (n, 4))))

    def simulate(theta, rng):
        return theta[..., 3:] + rng.normal(0, 0.15, theta[..., 3:].shape)

    def reference(y, n, rng):
        var = 0.2**2 + 0.15**2
        x = _importance_mh(ancestors, lambda x: -0.5 * ((y - means(x)) ** 2).sum(1) / var, n, rng)
        m = (0.15**2 * means(x) + 0.2**2 * y) / var
        return np.column_stack((x, m + rng.normal(0, 0.2 * 0.15 / math.sqrt(var), (n, 4))))

    def log_prior(t):
        mu = np.r_[0.0, np.sin(2 * t[0]), np.cos(2 * t[0]), means(t[None, :3])[0]]
        return float(norm.logpdf(t, mu, [1.0, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2]).sum())

    return _unbounded_task(
        "holdout_simformer_tree_7d",
        7,
        4,
        prior,
        simulate,
        reference,
        "Nonlinear ancestral tree inspired by Glöckler et al. (2024).",
        "holdout",
        log_prior=log_prior,
    )


def make_funnel_structured():
    def prior(n, rng):
        tau = rng.normal(0, 1.2, (n, 1))
        return np.hstack((tau, np.exp(0.5 * tau) * rng.normal(size=(n, 15))))

    def simulate(theta, rng):
        return theta[..., 1:] + rng.normal(0, 0.35, theta[..., 1:].shape)

    def reference(y, n, rng):
        grid = np.linspace(-12, 12, 12001)
        v = np.exp(grid) + 0.35**2
        lp = -0.5 * ((grid / 1.2) ** 2 + 15 * np.log(v) + y @ y / v)
        weights = np.exp(lp - lp.max())
        cdf = np.cumsum(weights[:-1] + weights[1:])
        tau = np.interp(rng.random(n), np.r_[0, cdf / cdf[-1]], grid)[:, None]
        gain = expit(tau - math.log(0.35**2))
        return np.hstack((tau, gain * y + 0.35 * np.sqrt(gain) * rng.normal(size=(n, 15))))

    return _unbounded_task(
        "holdout_hierarchical_funnel_16d",
        16,
        15,
        prior,
        simulate,
        reference,
        "Neal-style hierarchical funnel with Gaussian observations.",
        "holdout",
        log_prior=lambda t: float(
            norm.logpdf(t[0], scale=1.2) + norm.logpdf(t[1:], scale=np.exp(0.5 * t[0])).sum()
        ),
    )


def build_prism_sbi_panel(
    *, include_holdout: bool = False, split: Literal["dev", "holdout", "all"] | None = None
):
    """Holdout tasks require explicit selection. Independent of family filters and ordering."""
    split = split or ("all" if include_holdout else "dev")
    if split not in ("dev", "holdout", "all"):
        raise ValueError(f"unknown split {split}")
    tasks = ()
    if split != "holdout":
        tasks = (
            StructuredFamily(
                make_two_moons_family(),
                (ParamBound("bounded", -1.0, 1.0),) * 2,
                item_dim=2,
                reference_posterior=_two_moons_reference_posterior,
                mode_labeller=_two_moons_mode_labeller,
                ref_tier="analytical",
            ),
            StructuredFamily(
                make_slcp_family(),
                (ParamBound("bounded", -3.0, 3.0),) * 5,
                "exchangeable_set",
                2,
                reference_posterior=_slcp_reference_posterior,
                mode_labeller=_slcp_mode_labeller,
                ref_tier="numerical",
            ),
            make_slcp_distractors_structured(),
            make_gaussian_linear_structured(),
            make_bernoulli_glm_raw_structured(),
            make_inverse_kinematics_structured(),
            make_ddm_varn_structured(),
            make_lotka_volterra_seq_structured(),
        )
    if split != "dev":
        tasks += (
            make_holdout_gaussian_mixture_structured(),
            StructuredFamily(
                replace(make_stochastic_sir_family(), family_id="holdout_stochastic_sir"),
                (ParamBound("lower", lo=0.0),) * 2,
                "sequence_1d",
                1,
                "holdout",
                ref_tier="none",
            ),
            make_ricker_structured(),
            make_simformer_tree_structured(),
            make_funnel_structured(),
        )
    return tasks


def build_sbibm_parity_panel() -> tuple[StructuredFamily, ...]:
    """Return classic sbibm parity tasks including `gaussian_linear_uniform`."""
    dev_by_id = {sf.family_id: sf for sf in build_prism_sbi_panel(split="dev")}
    hold_by_id = {sf.family_id: sf for sf in build_prism_sbi_panel(split="holdout")}
    return (
        dev_by_id["two_moons"],
        dev_by_id["slcp"],
        dev_by_id["slcp_distractors"],
        dev_by_id["gaussian_linear_10d"],
        make_gaussian_linear_uniform_structured(),
        dev_by_id["bernoulli_glm_raw"],
        hold_by_id["holdout_gaussian_mixture_2d"],
        dev_by_id["lotka_volterra_ts"],
    )


def build_sbi_field_parity_panel() -> tuple[StructuredFamily, ...]:
    """Return expanded field-standard SBI v2 panel (`sbibm` + 5 Wave 2/3 tasks: `bernoulli_glm`, `sbibm_sir_ode`, `hodgkin_huxley_7d`, `hmm_chain_16d`, `gw_chirp_lowsnr`)."""
    return (
        *build_sbibm_parity_panel(),
        make_bernoulli_glm_structured(),
        make_sbibm_sir_ode_structured(),
        make_hodgkin_huxley_7d_structured(),
        make_hmm_chain_16d_structured(),
        make_gw_chirp_lowsnr_structured(),
    )


def build_prism_amortized_panel() -> tuple[StructuredFamily, ...]:
    """Return the Track-C (`amortized`, oracle-assisted) evaluation panel."""
    return (
        StructuredFamily(
            base=make_amortized_gaussian_linear_family(),
            param_bounds=tuple(ParamBound("unbounded") for _ in range(4)),
            obs_kind="dense",
            item_dim=20,
            split="dev",
            reference_posterior=_amortized_linear_4d_reference,
        ),
        StructuredFamily(
            base=make_amortized_nonlinear_harmonic_family(),
            param_bounds=tuple(ParamBound("unbounded") for _ in range(3)),
            obs_kind="sequence_1d",
            item_dim=1,
            split="dev",
            reference_posterior=_amortized_harmonic_3d_reference,
        ),
        StructuredFamily(
            base=make_amortized_slcp_family(),
            param_bounds=tuple(ParamBound("bounded", -3.0, 3.0) for _ in range(5)),
            obs_kind="exchangeable_set",
            item_dim=2,
            split="dev",
            reference_posterior=_slcp_reference_posterior,
            mode_labeller=_slcp_mode_labeller,
        ),
    )


def build_prism_frontier_sbi_families() -> tuple[StructuredFamily, ...]:
    from .prism_frontier import hierarchical_ddm, porous_darcy

    return porous_darcy(), hierarchical_ddm()


def build_prism_frontier_amortized_families() -> tuple[StructuredFamily, ...]:
    from .prism_frontier import damped_spectral, ill_posed_inverse

    return ill_posed_inverse(), damped_spectral()


def build_prism_frontier_panel() -> tuple[StructuredFamily, ...]:
    return build_prism_frontier_sbi_families() + build_prism_frontier_amortized_families()


# ---------------------------------------------------------------------------
# Reference-posterior C2ST & MMD + Out-of-support & Break-Even K* scoring
# ---------------------------------------------------------------------------


def classifier_c2st_accuracy(
    ref_draws: np.ndarray,
    cand_draws: np.ndarray,
    rng: np.random.Generator,
    *,
    n_folds: int = 5,
    n_hidden: int = 32,
) -> float:
    """Stratified random-Fourier logistic C2ST accuracy (chance level 0.50)."""
    x0 = np.asarray(ref_draws, dtype=np.float64)
    x1 = np.asarray(cand_draws, dtype=np.float64)
    n = min(x0.shape[0], x1.shape[0])
    if n < n_folds:
        return math.nan
    x0 = x0[:n]
    x1 = x1[:n]
    X = np.vstack([x0, x1])
    y = np.concatenate([np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)])

    # Draw the feature map once. Estimate scaling only within each training fold.
    d = X.shape[1]
    w1 = rng.normal(0.0, 1.0, size=(d, n_hidden)) / math.sqrt(max(d, 1))
    w2 = rng.normal(0.0, 2.5, size=(d, n_hidden)) / math.sqrt(max(d, 1))
    b1 = rng.uniform(0.0, 2.0 * math.pi, size=n_hidden)
    b2 = rng.uniform(0.0, 2.0 * math.pi, size=n_hidden)
    perm0 = rng.permutation(n)
    perm1 = n + rng.permutation(n)
    folds0 = np.array_split(perm0, n_folds)
    folds1 = np.array_split(perm1, n_folds)

    correct = 0
    total = 0
    p_dim = 1 + 2 * d + 2 * n_hidden
    reg = 1.5 * np.eye(p_dim, dtype=np.float64)
    reg[0, 0] = 0.0

    for f in range(n_folds):
        te_idx = np.concatenate([folds0[f], folds1[f]])
        tr_mask = np.ones(2 * n, dtype=bool)
        tr_mask[te_idx] = False
        Xs = (X - X[tr_mask].mean(0)) / (X[tr_mask].std(0) + 1e-6)
        Phi = np.hstack(
            [
                np.ones((2 * n, 1)),
                Xs,
                Xs * Xs,
                np.cos(Xs @ w1 + b1) * math.sqrt(2.0 / n_hidden),
                np.cos(Xs @ w2 + b2) * math.sqrt(2.0 / n_hidden),
            ]
        )

        P_tr, y_tr = Phi[tr_mask], y[tr_mask]
        P_te, y_te = Phi[te_idx], y[te_idx]

        beta = np.zeros(p_dim, dtype=np.float64)
        for _ in range(8):
            logits = np.clip(P_tr @ beta, -25.0, 25.0)
            prob = 1.0 / (1.0 + np.exp(-logits))
            w_irls = np.maximum(prob * (1.0 - prob), 1e-5)
            grad = P_tr.T @ (prob - y_tr) + reg @ beta
            hess = (P_tr.T * w_irls) @ P_tr + reg
            step = np.linalg.solve(hess, grad)
            beta -= step
            if float(np.linalg.norm(step)) < 1e-5:
                break
        preds = (P_te @ beta >= 0.0).astype(np.float64)
        correct += int(np.sum(preds == y_te))
        total += y_te.size

    return float(correct / max(total, 1))


@dataclass(frozen=True)
class PrismExtendedMethodMetrics:
    """Extended metrics augmenting `RepeatedMethodReport` with support, reference C2ST, and MMD."""

    method_id: str
    family_id: str
    split: SplitTag
    n_sim: int
    train_wall_s: float
    infer_wall_ms: float
    mean_energy_score: float
    se_energy_score: float
    es_skill: float | None
    worst_stratum_es: float | None
    mean_heldout_log_q: float | None
    coverage_50: float
    coverage_90: float
    sbc_ks_stat: float
    out_of_support_rate: float
    ref_c2st_mean: float | None
    ref_mmd_mean: float | None
    total_wall_k1000_s: float | None

    batch_infer_ms_per_obs: float
    single_obs_b1_ms: float
    hardware_used: str
    worst_stratum_cov90: float
    ref_sw1_mean: float | None
    scenario: str
    seed: int
    status: str = "ok"
    backend: str | None = None
    ood_score_mean: float | None = None
    ood_score_max: float | None = None
    t_jit_infer_s: float = 0.0
    capability: PosteriorCapability = "posterior_sampler"
    hardware_profile: str = "cpu-1"
    process_peak_rss_mb: float | None = None
    method_peak_rss_mb: float | None = None
    artifact_bytes: int | None = None
    budget_ledger: dict[str, Any] | None = None
    tarp_ia_error: float | None = None
    tarp_atc: float | None = None
    tarp_ks_p: float | None = None
    tarp_y_dep_ks_p: float | None = None
    sbc_max_ks_stat: float | None = None
    sbc_bh_min_p: float | None = None
    sbc_worst_quantity: str | None = None
    ref_mlp_c2st_mean: float | None = None
    ref_mode_mass_tv_mean: float | None = None
    ref_missing_modes_total: int | None = None
    joint_cred90_cov: float | None = None
    joint_cred90_width: float | None = None
    joint_cred90_frac_inf: float | None = None
    ref_tier: RefTier = "none"


def sliced_wasserstein_w1(
    ref_draws: np.ndarray, cand_draws: np.ndarray, rng: np.random.Generator, n_projections: int = 64
) -> float:
    """Average empirical one-dimensional W1 on uniform unit directions."""
    a, b = np.asarray(ref_draws), np.asarray(cand_draws)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a), len(b), n_projections) < 1:
        raise ValueError(
            "expected non-empty draw matrices with equal dimension and positive projection count"
        )
    directions = rng.normal(size=(a.shape[1], n_projections))
    directions /= np.linalg.norm(directions, axis=0)
    x, y = np.sort(a @ directions, axis=0), np.sort(b @ directions, axis=0)
    if len(x) == len(y):
        return float(np.mean(np.abs(x - y)))
    edges = np.union1d(np.arange(len(x) + 1) / len(x), np.arange(len(y) + 1) / len(y))
    mid = (edges[:-1] + edges[1:]) * 0.5
    delta = x[(mid * len(x)).astype(int)] - y[(mid * len(y)).astype(int)]
    return float(np.diff(edges) @ np.abs(delta).mean(1))


@dataclass(frozen=True)
class SharedTestBank:
    test_thetas: np.ndarray
    test_ys: np.ndarray
    ref_posteriors: tuple[np.ndarray, ...]
    scenario: str = "in_distribution"
    family_id: str = ""
    obs_mask: np.ndarray | None = None


def build_shared_test_bank(
    sf: StructuredFamily,
    n_eval: int,
    n_draws: int,
    n_ref_cases: int,
    seed: int,
    scenario: str = "in_distribution",
) -> SharedTestBank:
    rng = np.random.default_rng(seed + 50_000)
    prior = sf.shifted_prior_sample if scenario == "prior_shift" else sf.base.sample_prior
    th = _freeze(prior(n_eval, rng))
    if scenario == "unseen_n_160":
        y = sf.simulate_set(th, 160, rng)
    elif scenario == "structural_misspec":
        if sf.misspecified_simulate is None:
            raise ValueError(f"family {sf.family_id!r} does not define misspecified_simulate")
        y = np.asarray(sf.misspecified_simulate(th, rng), dtype=np.float64)
        if y.ndim < 2 or y.shape[0] != n_eval:
            raise ValueError(
                f"misspecified_simulate returned shape {y.shape}; expected leading dimension {n_eval}"
            )
        if sf.variable_n_range:
            if y.size % (n_eval * sf.item_dim) != 0:
                raise ValueError(
                    f"misspecified_simulate returned shape {y.shape} not divisible by n_eval*item_dim ({n_eval}*{sf.item_dim})"
                )
        elif y.shape != (n_eval, sf.obs_dim):
            raise ValueError(
                f"misspecified_simulate returned shape {y.shape}; expected {(n_eval, sf.obs_dim)}"
            )
    else:
        y = sf.base.simulate(th, rng)
    if sf.variable_n_range:
        y = y.reshape(n_eval, -1, sf.item_dim)
    obs_mask: np.ndarray | None = None
    if scenario == "contamination":
        if sf.obs_kind == "nested_set" and y.ndim == 3 and y.shape[-1] >= 2:
            # Preserve discrete group IDs in column 0; contaminate only observation value columns!
            y = y.copy()
            mask = rng.random(y[..., 1:].shape) < 0.1
            y[..., 1:] = y[..., 1:] + mask * rng.standard_t(2, y[..., 1:].shape)
        else:
            mask = rng.random(y.shape) < 0.1
            y = y + mask * rng.standard_t(2, y.shape)
    elif scenario == "missing_obs_mcar":
        # Store explicit boolean `obs_mask` (`True=observed`, `False=missing`) and zero-impute
        # masked values in `test_ys` so `_conditions` never conflates missing data with NaN padding.
        y = y.copy()
        obs_mask = np.ones(y.shape, dtype=bool)
        if sf.obs_kind == "nested_set" and y.ndim == 3 and y.shape[-1] >= 2:
            drop = rng.random(y[..., 1:].shape) < 0.25
            for i in range(y.shape[0]):
                if np.all(drop[i]):
                    drop[i].ravel()[int(rng.integers(0, drop[i].size))] = False
            obs_mask[..., 1:] = ~drop
            y[..., 1:][drop] = 0.0
        else:
            drop = rng.random(y.shape) < 0.25
            for i in range(y.shape[0]):
                if np.all(drop[i]):
                    drop[i].ravel()[int(rng.integers(0, drop[i].size))] = False
            obs_mask = ~drop
            y[drop] = 0.0
        obs_mask = np.asarray(obs_mask, dtype=bool).copy()
        obs_mask.setflags(write=False)
    elif scenario == "missing_obs_block":
        # Explicit contiguous 25% missing block in `obs_mask` with finite zero-imputation in `test_ys`
        y = y.copy()
        obs_mask = np.ones(y.shape, dtype=bool)
        if y.ndim == 3:
            n_seq = y.shape[1]
            blk = max(1, min(n_seq - 1, n_seq // 4)) if n_seq > 1 else 0
            for i in range(y.shape[0]):
                if blk > 0:
                    start = int(rng.integers(0, max(1, n_seq - blk + 1)))
                    if sf.obs_kind == "nested_set" and y.shape[-1] >= 2:
                        obs_mask[i, start : start + blk, 1:] = False
                        y[i, start : start + blk, 1:] = 0.0
                    else:
                        obs_mask[i, start : start + blk, :] = False
                        y[i, start : start + blk, :] = 0.0
        else:
            d_obs = y.shape[1]
            blk = max(1, min(d_obs - 1, d_obs // 4)) if d_obs > 1 else 0
            for i in range(y.shape[0]):
                if blk > 0:
                    start = int(rng.integers(0, max(1, d_obs - blk + 1)))
                    obs_mask[i, start : start + blk] = False
                    y[i, start : start + blk] = 0.0
        obs_mask = np.asarray(obs_mask, dtype=bool).copy()
        obs_mask.setflags(write=False)
    y = _freeze(y)
    # A clean reference would be invalid after changing the prior or noise law.
    # For `structural_misspec`, attach the exact working-model posterior p_model(theta | y_misspec)
    # so evaluators can separate working-model fidelity from misspecified pseudo-true recovery.
    refs = ()
    if scenario in ("in_distribution", "unseen_n_160", "structural_misspec") and sf.reference_posterior:
        refs = tuple(_freeze(sf.reference_posterior(row, n_draws, rng)) for row in y[: max(0, n_ref_cases)])
    return SharedTestBank(th, y, refs, scenario, sf.family_id, obs_mask=obs_mask)


class FrozenBankAbcBaseline:
    method_id = "frozen_bank_abc"
    capability: PosteriorCapability = "posterior_sampler"

    def fit_from_bank(self, bank, rng):
        from scipy.spatial import cKDTree

        y = bank.ys_fixed
        scale = np.maximum(y.std(0), 1e-6)
        return (bank.thetas, cKDTree(y / scale), scale, bank.variable_n), bank.n_sim

    def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
        theta, tree, scale, ragged = artifact.payload
        y = _set_features([y_obs])[0] if ragged else y_obs
        k = min(len(theta), max(64, infer_budget // 2))
        dist, idx = tree.query(y / scale, k=np.arange(1, k + 1))
        w = np.maximum(0, 1 - (dist / (dist[-1] * 1.001 + 1e-12)) ** 2)
        return RepeatedInferenceOutput(draws=theta[rng.choice(idx, infer_budget, p=w / w.sum())])


class _VectorBankAdapter:
    """Bridge the two existing vector solvers' one-shot training API to bank lookups."""

    def __init__(self, inner, native_oracle=False):
        self.native_oracle = native_oracle
        self.inner, self.method_id = inner, inner.method_id

    def effective_capability(self, *, has_oracle: bool = False) -> PosteriorCapability | None:
        return method_capability(self.inner, has_oracle=has_oracle)

    def fit_from_bank(self, bank, rng):
        bij = SharedSupportBijection(
            (ParamBound(),) * bank.theta_dim if self.native_oracle else bank.param_bounds
        )
        w, _ = bij.forward(bank.thetas)
        w = _freeze(w)

        def lookup(theta, rng):
            if theta is not w:
                raise RuntimeError("only a complete frozen bank lookup is permitted")
            return bank.ys_fixed

        replay = GenerativeFamily(
            bank.family_id,
            bank.theta_dim,
            bank.ys_fixed.shape[1],
            "simulator",
            lambda n, rng: w,
            lookup,
            prior_full_support=True,
        )
        if isinstance(self.inner, AmortizedNPESolver) and bank.n_sim < 400:
            # The historical solver silently raises the budget to 400 before splitting.
            # Use its polynomial basis and ridge fit at the actual bank length instead.
            payload = _small_bank_npe(w, bank.ys_fixed)
        else:
            payload, _ = self.inner.train(replay, bank.n_sim, rng)
        if isinstance(self.inner, AmortizedNPESolver) and isinstance(payload, dict):
            n_fit = int(0.8 * bank.n_sim)
            payload["budget_ledger"] = SimulationBudgetLedger(
                train=n_fit, calibration=bank.n_sim - n_fit
            ).to_dict()
        return (payload, bij, bank.variable_n), bank.n_sim

    def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
        payload, bij, ragged = artifact.payload
        y = _set_features([y_obs])[0] if ragged else y_obs
        if self.native_oracle:
            return self.inner.infer(replace(artifact, payload=payload), family, y, oracle, infer_budget, rng)
        inner_art = replace(artifact, payload=payload)
        raw = self.inner.infer(inner_art, family, y, None, infer_budget, rng)
        if isinstance(self.inner, AmortizedNPESolver) and len(raw.draws) != infer_budget:
            # Its standalone API clamps each call to 64..256. Keep the requested
            # sample count while leaving weighted Cascade atoms intact.
            blocks = [raw.draws]
            for _ in range(len(raw.draws), infer_budget, len(raw.draws)):
                blocks.append(self.inner.infer(inner_art, family, y, None, infer_budget, rng).draws)
            raw = replace(raw, draws=np.concatenate(blocks)[:infer_budget])

        def batch(theta):
            w, ld = bij.forward(theta)
            valid = np.isfinite(ld)
            if valid.any():
                ld[valid] += raw.log_q_batch(w[valid])
            return ld

        return replace(
            raw,
            draws=bij.inverse(raw.draws),
            log_q_batch=batch if raw.log_q_batch else None,
            log_q_fn=(lambda th: bij.log_prob(th, raw.log_q_fn)) if raw.log_q_fn else None,
        )


def _small_bank_npe(theta, y):
    from .sbi import _poly_features

    n = int(0.8 * len(y))
    mean, scale = y[:n].mean(0), y[:n].std(0) + 1e-4
    x = _poly_features((y - mean) / scale)

    def ridge(a, b, penalty):
        reg = penalty * np.eye(a.shape[1])
        reg[0, 0] = 0
        return np.linalg.solve(a.T @ a + reg, a.T @ b)

    wm = ridge(x[:n], theta[:n], 0.01)
    residual = theta[n:] - x[n:] @ wm
    cov = np.atleast_2d(np.cov(residual, rowvar=False)) + 1e-4 * np.eye(theta.shape[1])
    sd = np.sqrt(np.diag(cov))
    eig, vec = np.linalg.eigh(cov / np.outer(sd, sd))
    wv = ridge(x[n:], np.log(residual**2 + 1e-4), 2.0)
    var = np.exp(np.clip(x[n:] @ wv, -8, 4))
    return {
        "y_mean": mean,
        "y_scale": scale,
        "W_mean": wm,
        "W_logv": wv,
        "base_sd": sd,
        "var_scale": (residual**2).mean(0) / var.mean(0),
        "corr_chol": np.linalg.cholesky((vec * np.maximum(eig, 1e-3)) @ vec.T),
    }


def _adapt(method, oracle=False):
    from apin_eval.contenders.sbi_contender import CascadeRepeatedSolver

    if isinstance(method, (AmortizedNPESolver, CascadeRepeatedSolver)):
        return _VectorBankAdapter(method, oracle and isinstance(method, CascadeRepeatedSolver))
    return method


def _fit(method, bank, seed):
    rng = np.random.default_rng(seed + 1000)
    start = time.perf_counter()
    if hasattr(method, "fit_from_bank"):
        payload, used = method.fit_from_bank(bank, rng)
    else:
        payload, used = method.train(_FrozenQueryFamilyProxy(bank), bank.n_sim, rng)
    return FrozenArtifact(
        method.method_id, bank.family_id, "trained_under_meter", time.perf_counter() - start, used, payload
    )


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _se(values):
    return float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0


def _reference_scores(ref, draws, w, rng):
    # Use the weights directly in MMD. Systematically resample for unweighted metrics.
    sd = np.maximum(ref.std(0), 1e-6)
    r = (ref - ref.mean(0)) / sd
    d = (draws - ref.mean(0)) / sd
    mmd = weighted_mmd(d, w, r, np.full(len(r), 1 / len(r)), median_bandwidths(r, (0.25, 0.5, 1.0, 2.0, 4.0)))
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, (np.arange(len(r)) + rng.random()) / len(r))
    c = draws[idx]
    n_proj = 256 if ref.shape[1] >= 128 else 64
    return classifier_c2st_accuracy(ref, c, rng), mmd, sliced_wasserstein_w1(ref, c, rng, n_projections=n_proj)


def _score(
    sf,
    bank,
    test,
    method,
    art,
    n_draws,
    seed,
    prior_es,
    *,
    raw_proposal=False,
    ood_scores_out: dict[tuple[str, str], list[float | None]] | None = None,
):
    th, ys = test.test_thetas, test.test_ys
    n = len(th)
    oracles = [sf.base.make_oracle(y) if sf.base.make_oracle else None for y in ys]
    query_oracles = [None] * n if raw_proposal else oracles
    has_oracle = any(o is not None for o in query_oracles)
    family = sf.base if sf.base.has_log_density else _FrozenQueryFamilyProxy(bank)
    declared_cap = method_capability(method, has_oracle=has_oracle)

    cold_batch_s: float | None = None
    warmup_compile_s = 0.0
    if hasattr(method, "warmup_infer") and type(method) is not PriorOnlyNegativeControl:
        warm_rng = np.random.default_rng(seed + 666_666)
        with track_jax_compile_seconds() as warmup_compile_box:
            t_w0 = time.perf_counter()
            method.warmup_infer(art, family, ys, query_oracles, n_draws, warm_rng)
            cold_batch_s = float(time.perf_counter() - t_w0)
        warmup_compile_s = float(warmup_compile_box[0])

    def query(size, offset):
        rng = np.random.default_rng(seed + offset)
        start = time.perf_counter()
        if type(method) is PriorOnlyNegativeControl:
            # The verifier alone can draw from the prior. Use the same sample
            # count as the contenders, even outside the legacy 64..256 range.
            outputs = [
                RepeatedInferenceOutput(
                    draws=sf.base.sample_prior(n_draws, rng), log_q_fn=sf.base.prior_log_density
                )
                for _ in range(size)
            ]
        elif hasattr(method, "infer_batch"):
            outputs = list(method.infer_batch(art, family, ys[:size], query_oracles[:size], n_draws, rng))
        else:
            outputs = [method.infer(art, family, ys[i], query_oracles[i], n_draws, rng) for i in range(size)]
        elapsed = time.perf_counter() - start
        if len(outputs) != size:
            raise ValueError("wrong number of batch results")
        return outputs, elapsed / size

    with track_jax_compile_seconds() as steady_compile_box:
        outputs, raw_elapsed = query(n, 777_777)
    steady_compile_s = float(steady_compile_box[0])
    warm_batch_s = raw_elapsed * n
    # Subtract any per-call XLA recompile time (e.g. BayesFlow FlowMatching/Diffusion) from
    # steady-state per-observation latency and charge it ONCE in t_jit_infer_s instead of
    # multiplying by K / n_eval.
    net_warm_batch_s = max(0.0, warm_batch_s - steady_compile_s)
    elapsed = net_warm_batch_s / n
    if warmup_compile_s > 0.0 or steady_compile_s > 0.0:
        t_jit_infer_s = float(max(warmup_compile_s, steady_compile_s))
    elif cold_batch_s is not None:
        t_jit_infer_s = float(max(0.0, cold_batch_s - net_warm_batch_s))
    else:
        t_jit_infer_s = 0.0

    if hasattr(method, "warmup_infer_b1") and type(method) is not PriorOnlyNegativeControl:
        method.warmup_infer_b1(art, family, ys[:1], query_oracles[:1], n_draws, np.random.default_rng(seed + 666_667))
    with track_jax_compile_seconds() as b1_compile_box:
        _, raw_b1 = query(1, 888_888)
    b1 = max(0.0, raw_b1 - float(b1_compile_box[0]))
    for out in outputs:
        enforce_capability_output(declared_cap, out, method_id=method.method_id)
    effective_cap: PosteriorCapability = (
        declared_cap
        if declared_cap is not None
        else ("normalized_posterior" if all(x.log_q_fn for x in outputs) else "posterior_sampler")
    )
    if effective_cap == "normalized_posterior" and hasattr(method, "log_prob_batch") and all(x.log_q_fn for x in outputs):
        logs = np.asarray(method.log_prob_batch(art, ys, th)).reshape(n)
    elif effective_cap == "normalized_posterior" and all(x.log_q_fn for x in outputs):
        logs = np.array([x.log_q_fn(t) for x, t in zip(outputs, th)])
    else:
        logs = []
    if not np.all(np.isfinite(logs)):
        raise ValueError("nonfinite held-out log density")
    es, cov, ranks, refs = [], [], [], []
    eff_draws_list: list[np.ndarray] = []
    eff_lw_list: list[np.ndarray | None] = []
    ref_mlp_c2sts: list[float] = []
    ref_mode_tvs: list[float] = []
    ref_missing_total = 0
    outside = total = refused = 0
    rng = np.random.default_rng(seed + 90_000)
    for i, (t, out, oracle) in enumerate(zip(th, outputs, oracles)):
        if out.refused:
            refused += 1
            out = RepeatedInferenceOutput(draws=sf.base.sample_prior(n_draws, rng))
        d = np.asarray(out.draws)
        if d.ndim != 2 or d.shape[1] != sf.theta_dim or not len(d) or not np.isfinite(d).all():
            raise ValueError(f"invalid posterior draws at observation {i}")
        eff_draws_list.append(d)
        eff_lw_list.append(out.log_weights)
        outside += int((~sf.in_support_mask(d)).sum())
        total += len(d)
        w = normalize_weights(len(d), out.log_weights)
        es.append(weighted_energy_score(d, t, out.log_weights))
        lo, midlo, midhi, hi = np.array(
            [weighted_quantile(col, w, [0.05, 0.25, 0.75, 0.95]) for col in d.T]
        ).T
        cov.append([np.mean((midlo <= t) & (t <= midhi)), np.mean((lo <= t) & (t <= hi))])
        m = min(64, len(d))
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        samples = d[np.searchsorted(cdf, (rng.random() + np.arange(m)) / m)]
        all_rows = np.vstack((t, samples))
        q = oracle.log_joint(all_rows) if oracle else (all_rows**2).sum(1)
        ranks.append(((q < q[0]).sum() + rng.random() * (q == q[0]).sum()) / (m + 1))
        if i < len(test.ref_posteriors):
            ref_i = test.ref_posteriors[i]
            ref_rng = np.random.default_rng(seed + 123456 + i)
            refs.append(_reference_scores(ref_i, d, w, ref_rng))
            if sf.mode_labeller is not None:
                mm = mode_mass_recovery(
                    ref_i, d, cand_log_weights=out.log_weights, mode_labeller=sf.mode_labeller
                )
                ref_mode_tvs.append(mm.mode_mass_tv)
                ref_missing_total += mm.missing_modes
            if min(len(ref_i), len(d)) >= 64:
                if out.log_weights is None and len(d) >= len(ref_i):
                    cand_idx = ref_rng.choice(len(d), size=len(ref_i), replace=False)
                    cand_u = d[cand_idx]
                    cand_g = None
                else:
                    cdf_r = np.cumsum(w)
                    cdf_r[-1] = 1.0
                    cand_idx = np.minimum(
                        np.searchsorted(cdf_r, (np.arange(len(ref_i)) + ref_rng.random()) / len(ref_i)),
                        len(d) - 1,
                    )
                    cand_u = d[cand_idx]
                    cand_g = cand_idx
                mlp_res = mlp_c2st_accuracy(ref_i, cand_u, ref_rng, cand_groups=cand_g, epochs=40)
                if math.isfinite(mlp_res.accuracy):
                    ref_mlp_c2sts.append(mlp_res.accuracy)
    es, cov = np.array(es), np.array(cov)
    if not np.isfinite(es).all():
        raise ValueError("nonfinite energy score")
    strata = tuple(
        LocalStratumReport(
            name, int(mask.sum()), _mean(es[mask]), _se(es[mask]), *_float_pair(cov[mask].mean(0))
        )
        for name, mask in _assign_observation_strata(ys.reshape(n, -1)).items()
        if mask.any()
    )
    c50, c90 = _float_pair(cov.mean(0))
    worst = max(strata, key=lambda s: abs(s.diag_coverage_90 - 0.9))
    ks = kstest(ranks, "uniform")
    ratio = _mean(es) / prior_es if prior_es > 0 else None
    rep = RepeatedMethodReport(
        method_id=method.method_id,
        family_id=sf.family_id,
        access=sf.base.access,
        provenance=art.provenance,
        n_eval=n,
        train_wall_seconds=art.train_wall_seconds,
        train_simulations=art.train_simulations,
        mean_infer_wall_seconds=elapsed,
        total_wall_by_k={k: art.train_wall_seconds + t_jit_infer_s + k * elapsed for k in DEFAULT_K_GRID},
        mean_energy_score=_mean(es),
        se_energy_score=_se(es),
        energy_scores=tuple(map(float, es)),
        mean_heldout_log_q=_mean(logs),
        se_heldout_log_q=_se(logs) if len(logs) else None,
        diag_coverage_50=c50,
        diag_coverage_90=c90,
        diag_sbc_ks_stat=float(ks.statistic),
        diag_sbc_ks_p=float(ks.pvalue),
        diag_sbc_quantity="log_joint" if sf.base.has_log_density else "theta_l2_sq",
        local_strata=strata,
        worst_stratum_energy_score=max(s.mean_energy_score for s in strata),
        beats_prior_control=bool(ratio is not None and ratio < 1),
        es_skill=1 - ratio if ratio is not None else None,
        open_ended_log_skill=-math.log10(max(ratio, 1e-6)) if ratio is not None else None,
        local_sbc_illusion_gap=max(0.0, abs(worst.diag_coverage_90 - 0.9) - abs(c90 - 0.9)),
        refusal_rate=refused / n,
        eligible_for_ranking=bool(
            method.method_id != "prior_only_control" and ratio is not None and ratio < 1 and refused < n
        ),
    )
    c2st, mmd, sw = zip(*refs) if refs else ([], [], [])
    payload = art.payload if isinstance(art.payload, dict) else {}
    inner_payload = (
        art.payload[0] if isinstance(art.payload, tuple) and art.payload and isinstance(art.payload[0], dict) else {}
    )
    ood = [out.ood_score for out in outputs if out.ood_score is not None]
    hw_used = payload.get("hardware_used", "cpu")
    pinned_cores = payload.get("cpu_cores_pinned")
    hw_profile = payload.get("hardware_profile") or resolve_hardware_profile(
        hw_used, cpu_cores_pinned=infer_effective_cpu_cores(pinned_cores)
    )
    method_rss_mb = payload.get("method_peak_rss_mb")
    process_rss_mb = payload.get("process_peak_rss_mb")
    if process_rss_mb is None:
        process_rss_mb = current_process_max_rss_mb()
    art_bytes = payload.get("artifact_bytes")
    if art_bytes is None and hasattr(method, "serialized_size_bytes"):
        try:
            art_bytes = method.serialized_size_bytes(art)
        except Exception:
            art_bytes = None
    ledger = payload.get("budget_ledger") or inner_payload.get("budget_ledger")
    if ledger is None:
        ledger = SimulationBudgetLedger(train=int(art.train_simulations)).to_dict()
    if art.train_simulations > 0:
        SimulationBudgetLedger.from_dict(ledger).validate_fixed_bank(bank.n_sim)

    diag_rng = np.random.default_rng(seed + 246810)
    # Use independent training-bank bounds & prior scales (never test_thetas!) for TARP & SBC
    bank_bounds = (bank.thetas.min(axis=0), bank.thetas.max(axis=0))
    bank_prior_sd = np.where(bank.thetas.std(axis=0) > 1e-8, bank.thetas.std(axis=0), 1.0)
    tarp_res = (
        compute_tarp(
            eff_draws_list, th, diag_rng, log_weights_list=eff_lw_list, ref_bounds=bank_bounds, bootstrap_refs=2
        )
        if n >= 2
        else None
    )
    # Data-dependent TARP reference points from independent bank (catches prior-only on ref-free tasks!)
    tarp_y_res = None
    if n >= 2 and bank.n_sim >= 8:
        y_fixed_eval = _set_features(ys) if bank.variable_n else ys.reshape(n, -1)
        y_sc = np.where(bank.ys_fixed.std(axis=0) > 1e-8, bank.ys_fixed.std(axis=0), 1.0)
        d_bank = cdist(y_fixed_eval / y_sc[None, :], bank.ys_fixed / y_sc[None, :])
        nn_b = d_bank.argmin(axis=1)
        y_refs = bank.thetas[nn_b] + 0.25 * bank_prior_sd[None, :] * diag_rng.standard_normal((n, sf.theta_dim))
        tarp_y_res = compute_tarp(
            eff_draws_list,
            th,
            diag_rng,
            log_weights_list=eff_lw_list,
            ref_bounds=bank_bounds,
            ref_points=y_refs,
        )
    modrak_res = (
        compute_modrak_sbc(
            eff_draws_list,
            th,
            diag_rng,
            log_weights_list=eff_lw_list,
            oracles=oracles,
            prior_scale=bank_prior_sd,
        )
        if n >= 2
        else None
    )
    conf_res = compute_conformal_triple(
        eff_draws_list, th, alpha=0.10, eval_log_weights_list=eff_lw_list
    )
    orig_w = conf_res.original.mean_finite_width
    if ood_scores_out is not None:
        ood_scores_out[(rep.method_id, test.scenario)] = [o.ood_score for o in outputs]
    return rep, PrismExtendedMethodMetrics(
        method_id=rep.method_id,
        family_id=sf.family_id,
        split=sf.split,
        n_sim=bank.n_sim,
        train_wall_s=art.train_wall_seconds,
        infer_wall_ms=elapsed * 1000,
        batch_infer_ms_per_obs=elapsed * 1000,
        single_obs_b1_ms=b1 * 1000,
        hardware_used=hw_used,
        backend=payload.get("backend"),
        ood_score_mean=_mean(ood),
        ood_score_max=max(ood, default=None),
        mean_energy_score=rep.mean_energy_score,
        se_energy_score=rep.se_energy_score,
        es_skill=rep.es_skill,
        worst_stratum_es=rep.worst_stratum_energy_score,
        mean_heldout_log_q=rep.mean_heldout_log_q,
        coverage_50=c50,
        coverage_90=c90,
        worst_stratum_cov90=worst.diag_coverage_90,
        sbc_ks_stat=rep.diag_sbc_ks_stat,
        out_of_support_rate=outside / total,
        ref_c2st_mean=_mean([v for v in c2st if np.isfinite(v)]),
        ref_mmd_mean=_mean(mmd),
        ref_sw1_mean=_mean(sw),
        total_wall_k1000_s=rep.total_wall_by_k[1000],
        scenario=test.scenario,
        seed=seed,
        t_jit_infer_s=t_jit_infer_s,
        capability=effective_cap,
        hardware_profile=hw_profile,
        process_peak_rss_mb=process_rss_mb,
        method_peak_rss_mb=method_rss_mb,
        artifact_bytes=art_bytes,
        budget_ledger=ledger,
        tarp_ia_error=tarp_res.ia_error if tarp_res is not None else None,
        tarp_atc=tarp_res.atc if tarp_res is not None else None,
        tarp_ks_p=tarp_res.ks_p if tarp_res is not None else None,
        tarp_y_dep_ks_p=tarp_y_res.ks_p if tarp_y_res is not None else None,
        sbc_max_ks_stat=modrak_res.max_ks_stat if modrak_res is not None else None,
        sbc_bh_min_p=modrak_res.bh_min_p if modrak_res is not None else None,
        sbc_worst_quantity=modrak_res.worst_quantity if modrak_res is not None else None,
        ref_mlp_c2st_mean=_mean(ref_mlp_c2sts) if ref_mlp_c2sts else None,
        ref_mode_mass_tv_mean=_mean(ref_mode_tvs) if ref_mode_tvs else None,
        ref_missing_modes_total=ref_missing_total if ref_mode_tvs else None,
        joint_cred90_cov=conf_res.original.coverage,
        joint_cred90_width=orig_w if math.isfinite(orig_w) else None,
        joint_cred90_frac_inf=conf_res.original.frac_infinite,
        ref_tier=sf.resolved_ref_tier,
    )


def _float_pair(values):
    return float(values[0]), float(values[1])


def _release_method_memory(*, clear_jax_compilations: bool = False) -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if (
        torch_mod is not None
        and getattr(torch_mod, "cuda", None) is not None
        and torch_mod.cuda.is_available()
    ):
        torch_mod.cuda.empty_cache()
    if clear_jax_compilations:
        jax_mod = sys.modules.get("jax")
        if jax_mod is not None and hasattr(jax_mod, "clear_caches"):
            jax_mod.clear_caches()
        gc.collect()


def _fit_groups(methods, bank, oracle):
    """Group by actual training identity, never just a display name."""
    from apin_eval.contenders.prism_contender import PrismContender

    groups = {}
    for i, method in enumerate(methods):
        wrapped = isinstance(method, OraclePolishedMethodWrapper)
        inner = method._inner if wrapped else method
        key = id(inner)
        if oracle and isinstance(inner, PrismContender):
            key = (type(inner), inner.config_json)
        elif oracle and type(inner) is AmortizedNPESolver:
            key = AmortizedNPESolver  # Stateless, with no training options.
        base = _adapt(inner, oracle)
        if wrapped:
            method = OraclePolishedMethodWrapper(
                base, method_id=method.method_id, param_bounds=bank.param_bounds
            )
        else:
            method = base
        groups.setdefault(key, (base, []))[1].append((i, method))
    return groups.values()


def _is_oom(exc):
    message = f"{type(exc).__name__} {exc}".lower()
    return (
        isinstance(exc, MemoryError)
        or "oom" in message.split()
        or any(tag in message for tag in ("out of memory", "outofmemory", "resource_exhausted"))
    )


def evaluate_frozen_banks(
    sf,
    methods,
    bank,
    tests,
    n_draws,
    seed,
    on_error=None,
    on_result=None,
    cell_guard=nullcontext,
    *,
    clear_jax_compilations=False,
    artifacts_out: dict[str, FrozenArtifact] | None = None,
    ood_scores_out: dict[tuple[str, str], list[float | None]] | None = None,
):
    """Fit each method once and stream results before training the next method."""
    if (bank.family_id, bank.param_bounds, bank.obs_kind, bank.item_dim) != (
        sf.family_id,
        sf.param_bounds,
        sf.obs_kind,
        sf.item_dim,
    ):
        raise ValueError("training bank family mismatch")
    # Compute the verifier-owned negative control once per test bank, including
    # when the caller selected a subset that excludes the displayed control.
    controls = {}
    for test in tests:
        if test.family_id and test.family_id != sf.family_id:
            raise ValueError("test bank family mismatch")
        rng = np.random.default_rng(seed + 777_777)
        controls[test.scenario] = _mean(
            [weighted_energy_score(sf.base.sample_prior(n_draws, rng), t, None) for t in test.test_thetas]
        )

    def failure(method, test, exc, phase, elapsed, hardware):
        # Older library clients take (method_id, scenario, exception) or (..., phase, elapsed_s, hardware_used).
        params = inspect.signature(on_error).parameters
        has_varkw = any(p.kind == p.VAR_KEYWORD for p in params.values())
        details: dict[str, Any] = {}
        if "phase" in params or has_varkw:
            details.update(phase=phase, elapsed_s=elapsed, hardware_used=hardware)
        if "status" in params or has_varkw:
            details["status"] = getattr(exc, "status", "error")
        on_error(method.method_id, test.scenario, exc, **details)

    results = []
    for base, variants in _fit_groups(methods, bank, sf.base.has_log_density):
        start = time.perf_counter()
        try:
            with cell_guard():
                art = _fit(base, bank, seed)
            if artifacts_out is not None:
                artifacts_out[base.method_id] = art
        except Exception as exc:
            elapsed = time.perf_counter() - start
            _release_method_memory(clear_jax_compilations=_is_oom(exc))
            if on_error is None:
                raise
            hardware = getattr(base, "hardware_used", "cpu")
            for _, method in variants:
                for test in tests:
                    failure(method, test, exc, "fit", elapsed, hardware)
            continue
        paired = any(isinstance(m, OraclePolishedMethodWrapper) for _, m in variants)
        for index, method in variants:
            raw = paired and not isinstance(method, OraclePolishedMethodWrapper)
            for test in tests:
                start = time.perf_counter()
                try:
                    with cell_guard():
                        rep, row = _score(
                            sf,
                            bank,
                            test,
                            method,
                            art,
                            n_draws,
                            seed,
                            controls[test.scenario],
                            raw_proposal=raw,
                            ood_scores_out=ood_scores_out,
                        )
                        if any(isinstance(v, float) and not math.isfinite(v) for v in vars(row).values()):
                            raise ValueError("nonfinite evaluation metric")
                except Exception as exc:
                    elapsed = time.perf_counter() - start
                    if _is_oom(exc):
                        _release_method_memory(clear_jax_compilations=True)
                    if on_error is None:
                        raise
                    hardware = (
                        art.payload.get("hardware_used", "cpu") if isinstance(art.payload, dict) else "cpu"
                    )
                    failure(method, test, exc, "score", elapsed, hardware)
                    continue
                results.append((index, rep, row))
                if on_result:
                    on_result(row)
        del art
        _release_method_memory()
    if clear_jax_compilations:
        _release_method_memory(clear_jax_compilations=True)
    results.sort(key=lambda result: result[0])
    return tuple(rep for _, rep, _ in results), tuple(row for _, _, row in results)


def evaluate_structured_panel_family(
    sf,
    methods,
    *,
    n_sim=2000,
    n_eval=40,
    n_draws=256,
    n_ref_cases=8,
    seed=202612,
    bank=None,
    test_bank=None,
    on_error=None,
    on_result=None,
):
    bank = bank or build_shared_simulation_bank(sf, n_sim, seed)
    test = test_bank or build_shared_test_bank(sf, n_eval, n_draws, n_ref_cases, seed)
    reports, rows = evaluate_frozen_banks(sf, methods, bank, [test], n_draws, seed, on_error, on_result)
    diffs = []
    for a, b in combinations(reports, 2):
        delta = np.subtract(a.energy_scores, b.energy_scores)
        lq = (
            None
            if a.mean_heldout_log_q is None or b.mean_heldout_log_q is None
            else a.mean_heldout_log_q - b.mean_heldout_log_q
        )
        diffs.append(
            RepeatedPairedDiff(
                sf.family_id, a.method_id, b.method_id, len(delta), _mean(delta), _se(delta), lq
            )
        )
    return RepeatedBenchmarkReport(
        sf.family_id, sf.base.access, DEFAULT_K_GRID, len(test.test_ys), reports, tuple(diffs)
    ), rows


def evaluate_robustness_panel(
    sf,
    methods,
    *,
    n_sim=2000,
    n_eval=40,
    n_draws=256,
    n_ref_cases=8,
    seed=202612,
    bank=None,
    test_banks=None,
    on_error=None,
    on_result=None,
):
    """Fit once, then reuse the identical artifact for all applicable stress tests."""
    bank = bank or build_shared_simulation_bank(sf, n_sim, seed)
    tests = test_banks or build_robustness_test_banks(sf, n_eval, n_draws, n_ref_cases, seed)
    return evaluate_frozen_banks(sf, methods, bank, tests, n_draws, seed, on_error, on_result)[1]


def build_robustness_test_banks(sf, n_eval, n_draws, n_ref_cases, seed, *, include_missing: bool = False):
    scenarios = ["contamination"]
    if sf.shifted_prior_sample:
        scenarios.append("prior_shift")
    if sf.variable_n_range:
        scenarios.append("unseen_n_160")
    if sf.misspecified_simulate is not None:
        scenarios.append("structural_misspec")
    if include_missing:
        scenarios.extend(["missing_obs_mcar", "missing_obs_block"])
    return tuple(build_shared_test_bank(sf, n_eval, n_draws, n_ref_cases, seed, s) for s in scenarios)


def oracle_proposal_count(n_draws: int) -> int:
    return max(4 * n_draws, 1024)


@dataclass(frozen=True)
class SharedTemperedOraclePolisher:
    """One support-aware Track C policy for all normalized proposal densities."""

    param_bounds: tuple[ParamBound, ...] | None = None
    lam: float = 0.10
    df: float = 5.0
    max_stages: int = 8

    def polish(
        self,
        base_out: RepeatedInferenceOutput,
        oracle: ObservationOracle,
        n_draws: int,
        rng: np.random.Generator,
        *,
        log_q_batch: Callable[[np.ndarray], np.ndarray] | None = None,
        sample_extra_fn: Callable[[int], np.ndarray] | None = None,
    ) -> RepeatedInferenceOutput:
        """Use an existing pool or top it up with independent draws from q."""
        log_q = log_q_batch or base_out.log_q_batch
        if base_out.draws is None or (log_q is None and base_out.log_q_fn is None):
            return base_out
        if not (0 < self.lam < 1 and self.df > 0 and n_draws > 0 and 1 <= self.max_stages <= 8):
            raise ValueError("invalid tempering settings")
        if log_q is None:

            def log_q(theta):
                return np.fromiter(map(base_out.log_q_fn, theta), dtype=float, count=len(theta))

        draws = np.asarray(base_out.draws, dtype=float)
        missing = oracle_proposal_count(n_draws) - len(draws)
        if sample_extra_fn is not None and missing > 0:
            draws = np.vstack((draws, sample_extra_fn(missing)))
        bij = SharedSupportBijection(self.param_bounds or (ParamBound(),) * draws.shape[1])
        z, ld = bij.forward(draws)
        z = z[np.isfinite(ld)]
        if len(z) < 2:
            raise ValueError("need at least two proposal draws in the open support")
        revised = tempered_resample(z, bij, log_q, oracle, n_draws, rng, self.lam, self.df, self.max_stages)
        # q describes the base model only. Keep the observation diagnostic.
        return RepeatedInferenceOutput(draws=revised, ood_score=base_out.ood_score)

    __call__ = polish


def apply_shared_defensive_oracle_polish(
    base_out: RepeatedInferenceOutput,
    oracle: ObservationOracle,
    n_draws: int,
    rng: np.random.Generator,
    *,
    param_bounds: tuple[ParamBound, ...] | None = None,
    log_q_batch: Callable[[np.ndarray], np.ndarray] | None = None,
    sample_extra_fn: Callable[[int], np.ndarray] | None = None,
    lam: float = 0.10,
    df: float = 5.0,
) -> RepeatedInferenceOutput:
    return SharedTemperedOraclePolisher(param_bounds, lam, df)(
        base_out, oracle, n_draws, rng, log_q_batch=log_q_batch, sample_extra_fn=sample_extra_fn
    )


class OraclePolishedMethodWrapper:
    """Apply the shared Track C correction to a fitted normalized-density proposal."""

    capability: PosteriorCapability = "posterior_sampler"

    def __init__(self, inner: RepeatedMethod, *, method_id: str | None = None, param_bounds=None) -> None:
        assert_normalized_posterior_eligible(inner, action="OraclePolishedMethodWrapper")
        self._inner = inner
        self.method_id = method_id or f"{inner.method_id}_oracle_polished"
        self.param_bounds = param_bounds

    def fit_from_bank(self, bank, rng):
        self.param_bounds = bank.param_bounds
        return self._inner.fit_from_bank(bank, rng)

    def warmup_infer(self, artifact, family, ys, oracles, infer_budget, rng):
        if hasattr(self._inner, "warmup_infer"):
            # Run the identical batched workload (sampling + log_prob polishing) so cold vs warm
            # timings are strictly apples-to-apples and all polisher density shapes are compiled.
            _ = self.infer_batch(artifact, family, ys, oracles, infer_budget, rng)

    def warmup_infer_b1(self, artifact, family, ys1, oracles1, infer_budget, rng):
        if hasattr(self._inner, "warmup_infer_b1"):
            _ = self.infer_batch(artifact, family, ys1, oracles1, infer_budget, rng)

    def infer_batch(self, artifact, family, ys, oracles, infer_budget, rng):
        pool = oracle_proposal_count(infer_budget) if any(o is not None for o in oracles) else infer_budget
        if hasattr(self._inner, "infer_batch"):
            raw = self._inner.infer_batch(artifact, family, ys, [None] * len(ys), pool, rng)
        else:
            raw = [self._inner.infer(artifact, family, y, None, pool, rng) for y in ys]
        outputs = []
        for out, y, oracle in zip(raw, ys, oracles, strict=True):
            batch = out.log_q_batch
            if batch is None and hasattr(self._inner, "log_prob_batch"):

                def batch(points, y=y):
                    cond = np.broadcast_to(y, (len(points), *y.shape))
                    return self._inner.log_prob_batch(artifact, cond, points)

            if oracle is not None:
                out = apply_shared_defensive_oracle_polish(
                    out, oracle, infer_budget, rng, param_bounds=self.param_bounds, log_q_batch=batch
                )
            elif pool != infer_budget:
                out = replace(out, draws=out.draws[:infer_budget])
            outputs.append(out)
        return outputs

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        return self.infer_batch(artifact, family, y_obs[None, ...], [oracle], infer_budget, rng)[0]


# ---------------------------------------------------------------------------
# Repaired JAX Aegis Baseline (Static Binary RealNVP Masks!) & Upgraded Peers
# ---------------------------------------------------------------------------


class _UnconstrainedPeer:
    """Shared pushforward for all real-valued neural estimators."""

    def fit_from_bank(self, bank, rng):
        bij = SharedSupportBijection(bank.param_bounds)
        w, _ = bij.forward(bank.thetas)
        if not np.isfinite(w).all():
            raise ValueError("training parameters must lie in the open support")
        payload = self._fit(bank, w.astype(np.float32), rng)
        payload.update(bij=bij, item_dim=bank.item_dim, variable_n=bank.variable_n)
        return payload, bank.n_sim

    def infer_batch(self, artifact, family, ys, oracles, infer_budget, rng):
        p = artifact.payload
        w = self._sample(p, ys, infer_budget, rng)
        draws = p["bij"].inverse(w)
        if draws.shape != (len(ys), infer_budget, len(p["bij"].bounds)):
            raise ValueError(f"unexpected neural sample shape {draws.shape}")
        outputs = []
        for y, d in zip(ys, draws, strict=True):

            def logq(theta, y=y):
                return float(self.log_prob_batch(artifact, y[None, ...], np.atleast_2d(theta))[0])

            outputs.append(RepeatedInferenceOutput(draws=d, log_q_fn=logq if p["density"] else None))
        return outputs

    def infer(self, artifact, family, y_obs, oracle, infer_budget, rng):
        return self.infer_batch(artifact, family, np.asarray(y_obs)[None, ...], [oracle], infer_budget, rng)[
            0
        ]

    def log_prob_batch(self, artifact, ys, theta):
        p = artifact.payload
        w, ld = p["bij"].forward(theta)
        valid = np.isfinite(ld)
        if valid.any():
            ld[valid] += np.asarray(self._log_prob(p, ys[valid], w[valid].astype(np.float32))).reshape(
                valid.sum()
            )
        return ld


class RepairedAegisJaxMethod(_UnconstrainedPeer):
    """JAX RealNVP with a Student-t base and fixed binary masks outside Adam."""

    method_id = "aegis_repaired_static_mask"
    capability: PosteriorCapability = "normalized_posterior"

    def __init__(
        self,
        *,
        n_layers: int = 6,
        hidden: int = 96,
        max_steps: int = 450,
        cpu_cores_pinned: int = 1,
        hardware_profile: str | None = None,
    ) -> None:
        self.n_layers = n_layers
        self.hidden = hidden
        self.max_steps = max_steps
        self.cpu_cores_pinned = max(1, int(cpu_cores_pinned))
        self.hardware_profile = hardware_profile

    def _fit(self, bank, thetas, rng):
        pin_sbi_threads(self.cpu_cores_pinned, set_xla=True, set_torch=False)
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        self.hardware_used = "cuda" if jax.default_backend() == "gpu" else "cpu"
        hw_profile = resolve_hardware_profile(
            self.hardware_used, cpu_cores_pinned=self.cpu_cores_pinned, override=self.hardware_profile
        )
        ys = bank.ys_fixed.astype(np.float32)
        n_tr = int(0.9 * bank.n_sim)
        th_mean = np.mean(thetas[:n_tr], axis=0)
        th_std = np.std(thetas[:n_tr], axis=0) + 1e-4
        y_mean = np.mean(ys[:n_tr], axis=0)
        y_std = np.std(ys[:n_tr], axis=0) + 1e-4

        th_norm = jnp.asarray((thetas - th_mean) / th_std, dtype=jnp.float32)
        y_norm = jnp.asarray((ys - y_mean) / y_std, dtype=jnp.float32)

        dim = bank.theta_dim
        cond_dim = ys.shape[1]
        key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))

        # Only the MLP parameters enter the optimizer.
        params = []
        for _ in range(self.n_layers):
            key, k1, k2, k3 = jax.random.split(key, 4)
            in_d = dim + cond_dim
            h = self.hidden
            w1 = jax.random.normal(k1, (in_d, h)) * math.sqrt(2.0 / in_d)
            b1 = jnp.zeros((h,))
            w2 = jax.random.normal(k2, (h, h)) * math.sqrt(2.0 / h)
            b2 = jnp.zeros((h,))
            w3 = jax.random.normal(k3, (h, 2 * dim)) * 0.01
            b3 = jnp.zeros((2 * dim,))
            params.append((w1, b1, w2, b2, w3, b3))

        flow_log_prob, flow_sample, val_loss, train_block = self._kernels(dim, cond_dim, self.n_layers)
        zeros = jax.tree.map(jnp.zeros_like, params)
        state = (params, zeros, zeros)
        batch_size = min(128, n_tr)
        best_val = float(val_loss(params, th_norm[n_tr:], y_norm[n_tr:]))
        best_params, best_step = params, 0
        for start in range(0, self.max_steps, 25):
            end = min(start + 25, self.max_steps)
            steps = np.arange(start + 1, end + 1)
            indices = rng.integers(0, n_tr, size=(len(steps), batch_size))
            # Precompute scalar constants in double precision, as in the
            # original Python Adam loop, then transfer one block at a time.
            lr = 2.5e-3 * 0.5 * (1 + np.cos(np.pi * steps / self.max_steps))
            schedule = (indices, lr, 1 - 0.9**steps, 1 - 0.999**steps)
            state = train_block(state, th_norm, y_norm, schedule)
            vl = float(val_loss(state[0], th_norm[n_tr:], y_norm[n_tr:]))
            if math.isfinite(vl) and vl < best_val:
                best_val, best_params, best_step = vl, state[0], end
            elif end - best_step >= 125:
                break

        ledger = SimulationBudgetLedger(train=n_tr, val=bank.n_sim - n_tr)
        return {
            "params": best_params,
            "th_mean": th_mean.astype(np.float64),
            "th_std": th_std.astype(np.float64),
            "y_mean": y_mean.astype(np.float64),
            "y_std": y_std.astype(np.float64),
            "log_jac_std": -float(np.sum(np.log(th_std.astype(np.float64)))),
            "flow_log_prob": flow_log_prob,
            "flow_sample": flow_sample,
            "jax": jax,
            "jnp": jnp,
            "hardware_used": self.hardware_used,
            "hardware_profile": hw_profile,
            "cpu_cores_pinned": self.cpu_cores_pinned,
            "budget_ledger": ledger.to_dict(),
            "density": True,
        }

    @staticmethod
    @lru_cache(maxsize=16)
    def _kernels(dim, cond_dim, n_layers):
        """Cache by architecture. Training data and parameter trees are dynamic arguments."""
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        static_masks = []
        for i in range(n_layers):
            mask = np.zeros(dim, dtype=np.float32)
            if dim > 1:
                mask[i % 2 :: 2] = 1.0
            static_masks.append(jnp.asarray(mask))

        df = 5.0
        c_t = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)

        def _apply_mlp(p: Any, x: Any) -> Any:
            w1, b1, w2, b2, w3, b3 = p
            h = jax.nn.silu(x @ w1 + b1)
            h = jax.nn.silu(h @ w2 + b2)
            return h @ w3 + b3

        @jax.jit
        def _flow_log_prob(p_list: Any, theta: Any, cond: Any) -> Any:
            z = theta
            log_det = jnp.zeros((theta.shape[0],), dtype=jnp.float32)
            for mask, mlp in zip(static_masks, p_list):
                z_m = z * mask
                st = _apply_mlp(mlp, jnp.concatenate([z_m, cond], axis=-1))
                s, t = jnp.split(st, 2, axis=-1)
                s = jnp.tanh(s) * 1.5 * (1.0 - mask)
                t = t * (1.0 - mask)
                z = z_m + (1.0 - mask) * (z * jnp.exp(s) + t)
                log_det = log_det + jnp.sum(s, axis=-1)
            lp0 = jnp.sum(c_t - 0.5 * (df + 1.0) * jnp.log1p((z * z) / df), axis=-1)
            return lp0 + log_det

        @partial(jax.jit, static_argnames=("n_samples",))
        def _flow_sample(p_list: Any, rng_key: Any, cond_1d: Any, n_samples: int) -> Any:
            k1, k2 = jax.random.split(rng_key)
            g = jax.random.normal(k1, (n_samples, dim), dtype=jnp.float32)
            chi2 = jax.random.gamma(k2, 0.5 * df, shape=(n_samples, dim), dtype=jnp.float32) * 2.0
            z = g / jnp.sqrt(chi2 / df)
            cond = jnp.broadcast_to(cond_1d[None, :], (n_samples, cond_dim))
            x = z
            for mask, mlp in reversed(list(zip(static_masks, p_list))):
                x_m = x * mask
                st = _apply_mlp(mlp, jnp.concatenate([x_m, cond], axis=-1))
                s, t = jnp.split(st, 2, axis=-1)
                s = jnp.tanh(s) * 1.5 * (1.0 - mask)
                t = t * (1.0 - mask)
                x = x_m + (1.0 - mask) * ((x - t) * jnp.exp(-s))
            return x

        def loss_fn(p_list: Any, th_b: Any, y_b: Any) -> Any:
            return -jnp.mean(_flow_log_prob(p_list, th_b, y_b))

        grad = jax.grad(loss_fn)

        @jax.jit
        def train_block(state, theta, y, schedule):
            def adam(carry, inputs):
                params, m, v = carry
                idx, lr, m_bias, v_bias = inputs
                grads = grad(params, theta[idx], y[idx])
                m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grads)
                v = jax.tree.map(lambda a, g: 0.999 * a + 0.001 * (g * g), v, grads)
                params = jax.tree.map(
                    lambda p, a, b: p - lr * (a / m_bias) / (jnp.sqrt(b / v_bias) + 1e-8), params, m, v
                )
                return (params, m, v), None

            return jax.lax.scan(adam, state, schedule)[0]

        return _flow_log_prob, _flow_sample, jax.jit(loss_fn), train_block

    def _condition(self, p, ys):
        y = _set_features(ys) if p["variable_n"] else ys
        return p["jnp"].asarray((y - p["y_mean"]) / p["y_std"], dtype=p["jnp"].float32)

    def _sample(self, p, ys, n, rng):
        jax = p["jax"]
        keys = jax.random.split(jax.random.PRNGKey(int(rng.integers(1, 2**30))), len(ys))
        sample = jax.vmap(lambda key, y: p["flow_sample"](p["params"], key, y, n))
        return np.asarray(sample(keys, self._condition(p, ys))) * p["th_std"] + p["th_mean"]

    def _log_prob(self, p, ys, w):
        z = p["jnp"].asarray((w - p["th_mean"]) / p["th_std"], dtype=p["jnp"].float32)
        return np.asarray(p["flow_log_prob"](p["params"], z, self._condition(p, ys))) + p["log_jac_std"]

    def warmup_infer(self, artifact, family, ys, oracles, infer_budget, rng):
        """Pre-compile XLA batched sampling kernel for `(len(ys), n)` shape."""
        p = artifact.payload
        _ = self._sample(p, ys, infer_budget, rng)

    def warmup_infer_b1(self, artifact, family, ys1, oracles1, infer_budget, rng):
        """Pre-compile XLA single-observation `(1, n)` kernel before B=1 timing."""
        p = artifact.payload
        _ = self._sample(p, ys1, infer_budget, rng)


def _build_early_stopping(keras: Any, *, patience: int, start_from_epoch: int = 0) -> Any:
    kwargs: dict[str, Any] = {"monitor": "val_loss", "patience": patience, "restore_best_weights": True}
    if start_from_epoch > 0:
        es_cls = keras.callbacks.EarlyStopping
        try:
            params = inspect.signature(es_cls).parameters
            accepts_start = "start_from_epoch" in params or any(
                p.kind == p.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_start = True
        if accepts_start:
            kwargs["start_from_epoch"] = start_from_epoch
    return keras.callbacks.EarlyStopping(**kwargs)


class ScalingSkipError(RuntimeError):
    """Raised when a peer exceeds its explicit token/memory scaling cap (never silently dropped).

    Propagated through `evaluate_frozen_banks(..., on_error=...)` with `status="skipped_oom_scaling"`
    so runners such as `sbi_gpu_lane` record an explicit skip status instead of crashing or dropping.
    """

    status: str = "skipped_oom_scaling"


def _named_keyword_params(callable_obj: Any) -> set[str] | None:
    """Return explicit keyword-accepting parameter names (excluding `POSITIONAL_ONLY` / `*args` / `**kwargs`)."""
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError) as exc:
        warnings.warn(
            f"Could not inspect signature of {callable_obj!r} ({exc}); skipping optional kwargs",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    return {
        name
        for name, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def _filter_accepted_kwargs(callable_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments strictly to explicit named keyword parameters of `callable_obj`."""
    named = _named_keyword_params(callable_obj)
    if named is None:
        return {}
    return {k: v for k, v in kwargs.items() if k in named}


class BayesFlowPeerMethod(_UnconstrainedPeer):
    """BayesFlow 2.1 offline workflow with JIT isolation, architecture-fair early stopping,
    and strict `NormalizedPosterior` vs `PosteriorSampler` capability separation."""

    architectures: ClassVar[dict[str, str]] = {
        "coupling_affine": "CouplingFlow",
        "coupling_spline": "CouplingFlow",
        "flow_matching": "FlowMatching",
        "diffusion": "DiffusionModel",
        "consistency": "StableConsistencyModel",
        "meanflow": "MeanFlow",
    }
    normalized_architectures: ClassVar[frozenset[str]] = frozenset({"coupling_affine", "coupling_spline"})

    def __init__(
        self,
        *,
        architecture="coupling_affine",
        epochs: int | None = None,
        batch_size: int | None = None,
        train_budget_s=math.inf,
        method_id=None,
        summary_kind="auto",
        cpu_cores_pinned: int = 1,
        hardware_profile: str | None = None,
    ):
        self.architecture = "coupling_affine" if architecture == "coupling_flow" else architecture
        if self.architecture not in self.architectures:
            raise ValueError(f"unknown BayesFlow architecture {architecture!r}")
        self.method_id = method_id or f"bf_{self.architecture}"
        is_freeform = self.architecture not in self.normalized_architectures
        is_fewstep = self.architecture in {"consistency", "meanflow"}
        self.epochs = int(epochs) if epochs is not None else (200 if is_fewstep else 150)
        self.batch_size = int(batch_size) if batch_size is not None else (64 if is_freeform else 32)
        self.train_budget_s = train_budget_s
        self.summary_kind = summary_kind
        self.cpu_cores_pinned = max(1, int(cpu_cores_pinned))
        self.hardware_profile = hardware_profile
        self.capability: PosteriorCapability = (
            "normalized_posterior" if self.architecture in self.normalized_architectures else "posterior_sampler"
        )

    @staticmethod
    def _conditions(kind, item_dim, ys):
        if kind == "features":
            rows = [row[~np.isnan(row).all(-1)] for row in ys]
            return {"y": _set_features(rows).astype(np.float32)}
        y = np.asarray(ys, dtype=np.float32)
        if kind == "dense":
            return {"y": y.reshape(len(y), -1)}
        y = y.reshape(len(y), -1, item_dim)
        if kind == "ragged":
            mask = ~np.isnan(y).all(-1)
            return {
                "y": np.where(mask[..., None], y, 0.0),
                "summary_mask": mask,
                "log_n": np.log1p(mask.sum(1, keepdims=True)).astype(np.float32),
            }
        return {"y": y}

    def _resolve_network_cls(self, bf: Any) -> Any:
        name = self.architectures[self.architecture]
        cls = getattr(bf.networks, name, None)
        if cls is None and hasattr(bf, "experimental"):
            cls = getattr(bf.experimental, name, None)
        if cls is None:
            raise RuntimeError(f"BayesFlow network {name!r} is unavailable in this bayesflow build")
        return cls

    def _fit(self, bank, w, rng):
        os.environ.setdefault("KERAS_BACKEND", "jax")
        pin_sbi_threads(self.cpu_cores_pinned, set_xla=True, set_torch=False)
        bf = importlib.import_module("bayesflow")
        keras = importlib.import_module("keras")
        if hasattr(keras, "backend") and keras.backend.backend() != "jax":
            raise RuntimeError("BayesFlow requires KERAS_BACKEND=jax before importing Keras")
        self.hardware_used = "cuda" if importlib.import_module("jax").default_backend() == "gpu" else "cpu"
        hw_profile = resolve_hardware_profile(
            self.hardware_used, cpu_cores_pinned=self.cpu_cores_pinned, override=self.hardware_profile
        )
        keras.utils.set_random_seed(int(rng.integers(1, 2**30)))
        cls = self._resolve_network_cls(bf)
        net_kwargs: dict[str, Any] = {}
        if self.architecture == "coupling_spline":
            net_kwargs["transform"] = "spline"
            if bank.theta_dim >= 256:
                net_kwargs.update(
                    depth=4,
                    transform_kwargs={"bins": 6},
                    subnet_kwargs={"widths": (256, 256), "dropout": 0.1},
                )
        elif self.architecture == "coupling_affine" and bank.theta_dim >= 256:
            net_kwargs.update(
                depth=6,
                subnet_kwargs={"widths": (256, 256), "dropout": 0.05},
            )
        elif self.architecture not in self.normalized_architectures and bank.theta_dim >= 256:
            net_kwargs.update(subnet_kwargs={"widths": (512, 512)})
        net = cls(**_filter_accepted_kwargs(cls, net_kwargs)) if net_kwargs else cls()
        opts = {"inference_network": net, "inference_variables": ["theta"]}
        kind = "ragged" if bank.variable_n else bank.obs_kind
        if self.summary_kind == "none":
            kind = "features" if bank.variable_n else "dense"
        if kind in {"dense", "features"}:
            opts.update(inference_conditions=["y"])
        else:
            if kind == "sequence_1d":
                sum_cls = bf.networks.TimeSeriesNetwork
                summary = sum_cls(**_filter_accepted_kwargs(sum_cls, {"summary_dim": 64}))
            elif self.summary_kind == "deepset":
                sum_cls = bf.networks.DeepSet
                s_dim = max(32, min(160, bank.theta_dim))
                summary = sum_cls(**_filter_accepted_kwargs(sum_cls, {"summary_dim": s_dim}))
            else:
                sum_cls = bf.networks.SetTransformer
                s_dim = max(32, min(160, bank.theta_dim))
                summary = sum_cls(**_filter_accepted_kwargs(sum_cls, {"summary_dim": s_dim}))
            opts.update(summary_network=summary, summary_variables=["y"])
            if kind == "ragged":
                # Attention pooling normalizes by count. Supply the same N observable
                # as the permutation-invariant sbi embedding alongside its mask.
                opts.update(inference_conditions=["log_n"])
        workflow = bf.workflows.BasicWorkflow(**opts)
        data = {"theta": w, **self._conditions(kind, bank.item_dim, bank.ys_dense)}
        split = int(0.9 * bank.n_sim)
        start, budget = time.perf_counter(), self.train_budget_s

        class WallClockBudgetCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if time.perf_counter() - start >= budget:
                    self.model.stop_training = True

        # Coupling flows have exact deterministic NLL val_loss; free-form and few-step
        # models (FlowMatching, Diffusion, StableConsistency, MeanFlow) evaluate noisy
        # single-draw MC val_loss and need higher patience + warmup epochs so EarlyStopping
        # does not halt prematurely on MC noise.
        if self.architecture in self.normalized_architectures:
            early = _build_early_stopping(keras, patience=15, start_from_epoch=0)
        elif self.architecture in {"consistency", "meanflow"}:
            early = _build_early_stopping(keras, patience=50, start_from_epoch=40)
        else:
            early = _build_early_stopping(keras, patience=40, start_from_epoch=25)

        workflow.fit_offline(
            data={k: v[:split] for k, v in data.items()},
            validation_data={k: v[split:] for k, v in data.items()},
            batch_size=min(self.batch_size, split),
            epochs=self.epochs,
            verbose=0,
            callbacks=[early, WallClockBudgetCallback()],
        )
        ledger = SimulationBudgetLedger(train=split, val=bank.n_sim - split)
        return {
            "workflow": workflow,
            "kind": kind,
            "obs_chunk": 8 if bank.theta_dim >= 256 else None,
            "density": self.capability == "normalized_posterior",
            "hardware_used": self.hardware_used,
            "hardware_profile": hw_profile,
            "cpu_cores_pinned": self.cpu_cores_pinned,
            "budget_ledger": ledger.to_dict(),
        }

    def _sample(self, p, ys, n, rng):
        chunk = p.get("obs_chunk")
        if chunk is not None and len(ys) > chunk:
            parts = []
            for start in range(0, len(ys), chunk):
                cond = self._conditions(p["kind"], p["item_dim"], ys[start : start + chunk])
                raw = p["workflow"].sample(conditions=cond, num_samples=n)
                parts.append(np.asarray(raw["theta"] if isinstance(raw, dict) else raw, dtype=np.float64))
            return np.concatenate(parts, axis=0)
        cond = self._conditions(p["kind"], p["item_dim"], ys)
        raw = p["workflow"].sample(conditions=cond, num_samples=n)
        return np.asarray(raw["theta"] if isinstance(raw, dict) else raw, dtype=np.float64)

    def _log_prob(self, p, ys, w):
        data = dict(theta=w, **self._conditions(p["kind"], p["item_dim"], ys))
        raw = p["workflow"].log_prob(data=data)
        return raw["theta"] if isinstance(raw, dict) else raw

    def warmup_infer(self, artifact, family, ys, oracles, infer_budget, rng):
        """Warm XLA/Keras batched sampling graph for `(len(ys), n)` shape."""
        p = artifact.payload
        _ = self._sample(p, ys, infer_budget, rng)

    def warmup_infer_b1(self, artifact, family, ys1, oracles1, infer_budget, rng):
        """Warm XLA/Keras single-observation `(1, n)` graph before B=1 timing."""
        p = artifact.payload
        _ = self._sample(p, ys1, infer_budget, rng)


class _NoFileTracker:
    """sbi otherwise creates TensorBoard event files in the working directory."""

    log_dir = None

    def log_metric(self, *args, **kwargs):
        pass

    log_metrics = log_params = add_figure = flush = log_metric


class SbiPeerMethod(_UnconstrainedPeer):
    """Single-round sbi 0.28 estimators on unconstrained parameters."""

    def __init__(
        self,
        *,
        method_kind="npe",
        device=None,
        method_id=None,
        cpu_cores_pinned: int = 1,
        hardware_profile: str | None = None,
        max_simformer_tokens: int = 768,
    ):
        self.method_kind = method_kind
        self.device = device
        self.method_id = method_id or ("sbi_npe_nsf" if method_kind == "npe" else f"sbi_{method_kind}")
        self.cpu_cores_pinned = max(1, int(cpu_cores_pinned))
        self.hardware_profile = hardware_profile
        self.max_simformer_tokens = max(1, int(max_simformer_tokens))
        self.capability: PosteriorCapability = (
            "normalized_posterior" if method_kind == "npe" else "posterior_sampler"
        )

    def _fit(self, bank, w, rng):
        simformer = self.method_kind == "simformer"
        tokens = bank.theta_dim + bank.ys_fixed.shape[1]
        torch = importlib.import_module("torch")
        inf = importlib.import_module("sbi.inference")
        nets = importlib.import_module("sbi.neural_nets")
        torch.manual_seed(int(rng.integers(1, 2**30)))
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hardware_used = "cuda" if dev.startswith("cuda") else "cpu"
        if self.hardware_used == "cpu":
            pin_sbi_threads(self.cpu_cores_pinned, set_xla=False, set_torch=True)
        hw_profile = resolve_hardware_profile(
            self.hardware_used, cpu_cores_pinned=self.cpu_cores_pinned, override=self.hardware_profile
        )
        opts = {"device": dev, "tracker": _NoFileTracker(), "show_progress_bars": False}
        x = bank.ys_fixed
        width = 0
        sequence_cnn = False
        if simformer:
            if tokens > self.max_simformer_tokens:
                raise ScalingSkipError(
                    f"sbi_simformer skipped_oom_scaling: tokens={tokens} exceeds max_simformer_tokens={self.max_simformer_tokens}"
                )
            cls = getattr(inf, "FlowMatchingSimformer", None) or inf.Simformer
            d = bank.theta_dim
            opts.update(
                posterior_latent_idx=list(range(d)), posterior_observed_idx=list(range(d, d + x.shape[1]))
            )
        else:
            cls = getattr(inf, self.method_kind.upper())
            config = None
            if self.method_kind == "npe":
                config = getattr(nets, "ZukoNSFConfig", None) or nets.NSFConfig
            elif self.method_kind == "fmpe":
                config = getattr(nets, "FlowMatchingConfig", None)
            elif self.method_kind == "npse":
                config = getattr(nets, "VEScoreConfig", None)
            config_opts: dict[str, Any] = {}
            if self.method_kind == "npe" and config is not None and bank.theta_dim >= 256:
                named_cfg = _named_keyword_params(config) or set()
                npe_cap: dict[str, Any] = {"hidden_features": 256, "num_transforms": 5}
                if "num_bins" in named_cfg:
                    npe_cap["num_bins"] = 6
                elif "bins" in named_cfg:
                    npe_cap["bins"] = 6
                config_opts.update(_filter_accepted_kwargs(config, npe_cap))
            if bank.obs_kind in {"exchangeable_set", "nested_set"}:
                embedding = importlib.import_module("sbi.neural_nets.embedding_nets")
                params = inspect.signature(config).parameters
                if "embedding_net" not in params:
                    raise TypeError(f"{config.__name__} does not expose a set embedding")
                trial_out = max(20, min(256, bank.theta_dim))
                config_opts["embedding_net"] = embedding.PermutationInvariantEmbedding(
                    trial_net=embedding.FCEmbedding(input_dim=bank.item_dim),
                    trial_net_output_dim=trial_out,
                )
                # Independent per-position standardization breaks exchangeability
                # and is undefined for the NaN-only padding columns.
                if "z_score_condition" in params:
                    config_opts["z_score_condition"] = "none"
                width = bank.ys_dense.shape[1] if bank.variable_n else x.shape[1] // bank.item_dim
                if bank.variable_n:
                    # The posterior validates a fixed event shape even for masked sets.
                    width = max(width, 160)
                    x = _pad(bank.ys_sets, width)
                else:
                    x = x.reshape(bank.n_sim, width, bank.item_dim)
            elif bank.obs_kind == "sequence_1d" and config is not None:
                seq_len = x.shape[1] // bank.item_dim
                try:
                    embedding = importlib.import_module("sbi.neural_nets.embedding_nets")
                except Exception:
                    embedding = None
                cnn_cls = getattr(embedding, "CNNEmbedding", None) if embedding is not None else None
                params = inspect.signature(config).parameters
                if cnn_cls is not None and "embedding_net" in params and seq_len >= 8:
                    cnn_params = inspect.signature(cnn_cls).parameters
                    if "input_shape" in cnn_params:
                        n_layers = min(3, max(1, int(math.log2(seq_len)) - 1))
                        cnn_kw: dict[str, Any] = {"input_shape": (seq_len,)}
                        if "in_channels" in cnn_params:
                            cnn_kw["in_channels"] = bank.item_dim
                        if "num_conv_layers" in cnn_params:
                            cnn_kw["num_conv_layers"] = n_layers
                        elif "num_layers" in cnn_params:
                            cnn_kw["num_layers"] = n_layers
                        if "kernel_size" in cnn_params:
                            cnn_kw["kernel_size"] = 3
                        if "pool_kernel_size" in cnn_params:
                            cnn_kw["pool_kernel_size"] = 2
                        if "output_dim" in cnn_params:
                            cnn_kw["output_dim"] = max(16, min(64, bank.theta_dim * 4))
                        config_opts["embedding_net"] = cnn_cls(**cnn_kw)
                        # Preserve sbi's default z-scoring for unscaled sequences (e.g. Ricker counts).
                        x = x.reshape(bank.n_sim, seq_len, bank.item_dim).transpose(0, 2, 1)
                        sequence_cnn = True
            if config is not None and (self.method_kind == "npe" or config_opts):
                key = "density_estimator" if self.method_kind == "npe" else "vf_estimator"
                opts[key] = config(**config_opts)
        inference = cls(**opts)

        def tensor(a):
            return torch.as_tensor(np.asarray(a, dtype=np.float32), dtype=torch.float32, device=dev)

        if simformer:
            inference.append_simulations(tensor(np.column_stack((w, x))))
        else:
            args = {"exclude_invalid_x": False} if bank.variable_n else {}
            inference.append_simulations(tensor(w), tensor(x), **args)
        # Bound quadratic attention memory against sbi's 200-sample default batch.
        train_options = {}
        if simformer and tokens > 48:
            train_options["training_batch_size"] = max(
                1, min(bank.n_sim // 2, max(16, int(200 * (48 / tokens) ** 2)))
            )
        estimator = inference.train(**train_options)
        posterior = inference.build_posterior(estimator)
        val_dl = getattr(inference, "_val_dataloader", None)
        val_ds = getattr(val_dl, "dataset", None) if val_dl is not None else None
        if val_ds is not None and hasattr(val_ds, "__len__"):
            n_val = int(len(val_ds))
        else:
            n_val = max(1, int(round(0.1 * bank.n_sim)))
        n_val = min(n_val, bank.n_sim)
        ledger = SimulationBudgetLedger(train=max(0, bank.n_sim - n_val), val=n_val)
        return {
            "posterior": posterior,
            "tensor": tensor,
            "width": width,
            "sequence_cnn": sequence_cnn,
            "simformer": simformer,
            "density": self.capability == "normalized_posterior",
            "hardware_used": self.hardware_used,
            "hardware_profile": hw_profile,
            "cpu_cores_pinned": self.cpu_cores_pinned,
            "budget_ledger": ledger.to_dict(),
            "observation_chunk": (
                (1 if tokens > 384 else (2 if tokens > 128 else (8 if tokens > 48 else 16)))
                if simformer
                else max(1, 256 // max(1, bank.theta_dim))
            ),
        }

    @staticmethod
    def _x(p, ys):
        if p.get("sequence_cnn"):
            y = ys.reshape(len(ys), -1, p["item_dim"]).transpose(0, 2, 1)
        elif p["width"]:
            y = ys.reshape(len(ys), -1, p["item_dim"])
            if p["variable_n"]:
                y = _pad(y, p["width"])
        else:
            y = _set_features(ys) if p["variable_n"] else ys
        return p["tensor"](y)

    def _sample(self, p, ys, n, rng):
        posterior = p["posterior"]
        size = p["observation_chunk"]
        chunks = []
        for start in range(0, len(ys), size):
            x = self._x(p, ys[start : start + size])
            raw = posterior.sample_batched((n,), x=x, show_progress_bars=False, reject_outside_prior=False)
            chunks.append(raw.detach().cpu().numpy().swapaxes(0, 1))
        return np.concatenate(chunks, axis=0)

    def _log_prob(self, p, ys, w):
        # The transformed support is all of R^d, so leakage correction is exactly one.
        chunks = []
        for start in range(0, len(ys), 256):
            end = start + 256
            raw = p["posterior"].log_prob_batched(
                p["tensor"](w[start:end]), x=self._x(p, ys[start:end]), norm_posterior=False
            )
            chunks.append(raw.detach().cpu().numpy().reshape(-1))
        return np.concatenate(chunks, axis=0)

    def warmup_infer(self, artifact, family, ys, oracles, infer_budget, rng):
        """Warm CUDA kernels once when running on GPU; no-op on CPU."""
        p = artifact.payload
        if p.get("hardware_used") == "cuda":
            _ = self._sample(p, ys[:1], min(infer_budget, 16), rng)
