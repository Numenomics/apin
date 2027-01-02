"""Wave 0 PR W0-3: Seven independent SBI/Amortized benchmark tracks, 5-stage compute funnel,
Stage 1 `#72` discrete-XOR task, variable-(J, N_j) `nested_set` hierarchical task, Track E
Amortized Model Comparison (exact Bayes factors + BF-SBC), E6 conditional escalation metrics,
and non-neural hybrid controls (`LaplaceProposalControl`, `PriorSmcControl`).

Design invariants (locked to the Blueprint):
- **Never collapse tracks into one grand-champion scalar.** Each of the 7 tracks emits its own
  typed report dataclass with explicit track ID, evidence tier, and hardware profile.
- **Strict likelihood-free separation:** Track 5 (`hybrid_evaluable_target`) fails closed if
  passed a simulator-only family (`has_log_density == False`).
- **Hard simulation-budget accounting:** Track 4 (`focused_sequential`, `K = 1`) counts ALL
  simulator calls across rounds (`train + val + sel + hpo + cal + ood + rejected + low_fidelity`)
  and raises `ValueError` on budget overrun.
- **True per-method peak RSS:** Track 6 (`deployment_telemetry`) isolates each contender in a
  child subprocess measured via `run_with_rusage` (`wait4`), never polluting RSS across methods.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp
from scipy.stats import binomtest, chi2, norm

from .metrics import normalize_weights
from .prism_eval import (
    OraclePolishedMethodWrapper,
    ParamBound,
    PrismExtendedMethodMetrics,
    SharedSimulationBank,
    SharedTestBank,
    StructuredFamily,
    _adapt as _prism_adapt,
    _fit as _prism_fit,
    _freeze as _prism_freeze,
    _set_features as _prism_set_features,
    build_prism_amortized_panel,
    build_prism_frontier_amortized_families,
    build_prism_frontier_sbi_families,
    build_prism_sbi_panel,
    build_robustness_test_banks,
    build_shared_simulation_bank,
    build_shared_test_bank,
    evaluate_frozen_banks,
)
from .rusage import run_with_rusage
from .sbi import (
    DEFAULT_K_GRID,
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    RepeatedInferenceOutput,
    RepeatedMethod,
    weighted_energy_score,
)
from .sbi_contracts import (
    PosteriorCapability,
    SimulationBudgetLedger,
    assert_normalized_posterior_eligible,
    resolve_hardware_profile,
)
from .sbi_diagnostics import compute_ood_detection_metrics

_LOG_2PI = math.log(2.0 * math.pi)
SimulatorBackendKind = Literal["precomputed", "python_numpy", "jax_vmap", "cpp_callback", "num_native"]
EvidenceTier = Literal["fast_dev", "dev_regression", "sealed_promotion", "scale_stress", "publication"]


# ---------------------------------------------------------------------------
# 1. New Benchmark Tasks: Stage 1 `#72` Discrete-XOR & Variable-(J, N_j) `nested_set`
# ---------------------------------------------------------------------------


def make_discrete_xor_interaction_structured() -> StructuredFamily:
    """Stage 1 `#72` diagnostic task: 24D binary parity/XOR regression with ZERO linear signal.

    Prior: `theta ~ Normal(0, I_4)`.
    Simulator (`obs_dim = 24 > 16`, `obs_kind = "dense"`):
      Draws 12 binary spin pairs `(a_k, b_k) in {-1, +1}^2` (3 pairs per `theta_g`, `g = k % 4`):
        `a_k ~ Rademacher({-1, +1})` (independent of `theta`)
        `s_k in {-1, +1}` with `P(s_k = +1 | theta_g) = sigmoid(2.2 * theta_g)`
        `b_k = a_k * s_k`
      Every single coordinate has exact marginal mean `E[y_j | theta] = 0` and exact linear
      covariance `Cov(y_j, theta) = 0`, while pairwise XOR products `z_k = a_k * b_k = s_k` are
      sufficient statistics for `theta`. Directly exposes `numenomics#72` (dropped pairwise
      interactions when `obs_dim > 16`).
    """
    theta_dim = 4
    n_pairs = 12
    obs_dim = 2 * n_pairs
    beta_xor = 2.2
    c_prior = -0.5 * theta_dim * _LOG_2PI

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal((int(n), theta_dim))

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        arr = th.reshape(1, theta_dim) if single else th
        n = arr.shape[0]
        a = rng.choice(np.array([-1.0, 1.0]), size=(n, n_pairs))
        # Map pair k to g = k % 4 so interactions span adjacent coordinates `(2k, 2k+1)`
        g_idx = np.arange(n_pairs) % theta_dim
        p_pos = expit(beta_xor * arr[:, g_idx])
        s = np.where(rng.random((n, n_pairs)) < p_pos, 1.0, -1.0)
        b = a * s
        out = np.empty((n, obs_dim), dtype=np.float64)
        out[:, 0::2] = a
        out[:, 1::2] = b
        return out[0] if single else out

    def prior_log_density(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float64)
        return float(c_prior - 0.5 * np.dot(th, th))

    def reference_posterior(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Exact coordinate-independent 1D grid posterior over `z_k = y[2k] * y[2k+1]`."""
        y = np.asarray(y_obs, dtype=np.float64).reshape(obs_dim)
        z = y[0::2] * y[1::2]  # exact XOR sufficient statistics in {-1, +1}^12
        grid = np.linspace(-6.0, 6.0, 4001)
        draws = np.empty((int(n_draws), theta_dim), dtype=np.float64)
        g_idx = np.arange(n_pairs) % theta_dim
        for g in range(theta_dim):
            zg = z[g_idx == g]
            # log p(th_g | z_g) = -0.5 th_g^2 + sum_k log sigmoid(beta_xor * z_k * th_g)
            logits = beta_xor * zg[:, None] * grid[None, :]
            ll = np.sum(-np.logaddexp(0.0, -logits), axis=0)
            lp = -0.5 * (grid * grid) + ll
            w = np.exp(lp - float(np.max(lp)))
            cdf = np.cumsum(w[:-1] + w[1:])
            draws[:, g] = np.interp(rng.random(int(n_draws)), np.r_[0.0, cdf / cdf[-1]], grid)
        return draws

    base = GenerativeFamily(
        family_id="discrete_xor_24d",
        theta_dim=theta_dim,
        obs_dim=obs_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        prior_full_support=True,
        description="Stage 1 #72 task: 24D binary XOR parity regression with zero linear correlation.",
    )
    return StructuredFamily(
        base=base,
        param_bounds=tuple(ParamBound("unbounded") for _ in range(theta_dim)),
        obs_kind="dense",
        item_dim=obs_dim,
        split="dev",
        reference_posterior=reference_posterior,
    )


def make_nested_hierarchical_normal_structured(
    *,
    default_n: int = 48,
    n_min: int = 24,
    n_max: int = 96,
    min_groups: int = 4,
    max_groups: int = 10,
) -> StructuredFamily:
    """BayesFlow home-turf multilevel hierarchical model with variable `(J, N_j)` (`obs_kind="nested_set"`).

    Parameters (`theta_dim = 3`):
      - `mu ~ Normal(0, 1.5^2)` (population mean)
      - `log_tau ~ Normal(-0.3, 0.5^2)` (between-group log-SD)
      - `log_sigma ~ Normal(-0.5, 0.5^2)` (within-group log-SD)
    Observations (`item_dim = 2`, default `variable_n_range = (24, 96)`):
      Variable `J in [min_groups, max_groups]` groups with unequal group sizes `N_j >= 2` summing to `N`.
      Each row is `[group_id / max(max_groups - 1, 1), x_{j,i}]`, compatible with both two-level
      hierarchical encoders and set-based encoders (`SetTransformer`/`DeepSet`/SBI
      `PermutationInvariantEmbedding`).
    Exact reference posterior:
      Analytically marginalizes group random effects `alpha_j` AND population mean `mu`,
      leaving an exact 2D posterior on `(log_tau, log_sigma)` + exact conditional Gaussian `mu`.
    """
    theta_dim = 3
    item_dim = 2
    default_n = int(default_n)
    n_min = int(n_min)
    n_max = int(n_max)
    min_groups = max(int(min_groups), 2)
    max_groups = max(int(max_groups), min_groups)
    if n_min < 2 * min_groups or default_n < 2 * min_groups or n_max < n_min:
        raise ValueError(
            f"invalid nested hierarchical sizes: default_n={default_n}, n_min={n_min}, "
            f"n_max={n_max}, min_groups={min_groups}, max_groups={max_groups}"
        )
    mu_sd = 1.5
    lt_loc, lt_sd = -0.3, 0.5
    ls_loc, ls_sd = -0.5, 0.5
    id_scale = float(max(max_groups - 1, 1))

    def sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
        n = int(n)
        return np.column_stack(
            [
                rng.normal(0.0, mu_sd, size=n),
                rng.normal(lt_loc, lt_sd, size=n),
                rng.normal(ls_loc, ls_sd, size=n),
            ]
        )

    def prior_log_density(theta: np.ndarray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        return float(
            norm.logpdf(t[0], 0.0, mu_sd)
            + norm.logpdf(t[1], lt_loc, lt_sd)
            + norm.logpdf(t[2], ls_loc, ls_sd)
        )

    def simulate_set(theta: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        b = arr.shape[0]
        n = int(n)
        out = np.empty((b, n, item_dim), dtype=np.float64)
        j_hi = min(max_groups, max(min_groups, n // 2))
        for i in range(b):
            mu_i = float(arr[i, 0])
            tau_i = math.exp(float(arr[i, 1]))
            sig_i = math.exp(float(arr[i, 2]))
            j_cnt = int(rng.integers(min_groups, j_hi + 1)) if j_hi > min_groups else min_groups
            # Guarantee >= 2 observations per group + random uneven allocation of remainder
            counts = np.full(j_cnt, 2, dtype=np.int64)
            rem = n - 2 * j_cnt
            if rem > 0:
                extra = rng.integers(0, j_cnt, size=rem)
                counts += np.bincount(extra, minlength=j_cnt)
            alphas = rng.normal(mu_i, tau_i, size=j_cnt)
            g_ids = np.repeat(np.arange(j_cnt, dtype=np.float64), counts)
            x_vals = rng.normal(np.repeat(alphas, counts), sig_i)
            perm = rng.permutation(n)
            out[i, :, 0] = g_ids[perm] / id_scale
            out[i, :, 1] = x_vals[perm]
        return out[0] if theta.ndim == 1 else out

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        s = simulate_set(theta, default_n, rng)
        return s.reshape(*np.asarray(theta).shape[:-1], default_n * item_dim)

    def _eval_log_post_2d(
        lt_grid: np.ndarray,
        ls_grid: np.ndarray,
        ns: np.ndarray,
        xbars: np.ndarray,
        df_within: float,
        ss_within: float,
    ) -> np.ndarray:
        LT, LS = np.meshgrid(lt_grid, ls_grid, indexing="ij")
        tau2 = np.exp(2.0 * LT)[..., None]
        sig2 = np.exp(2.0 * LS)[..., None]
        ll_within = -0.5 * df_within * (np.log(2.0 * math.pi) + 2.0 * LS) - 0.5 * ss_within * np.exp(-2.0 * LS)
        v_j = tau2 + sig2 / ns[None, None, :]
        inv_v = 1.0 / v_j
        prec_mu = (1.0 / (mu_sd * mu_sd)) + np.sum(inv_v, axis=-1)
        sum_x_inv_v = np.sum(xbars[None, None, :] * inv_v, axis=-1)
        mean_mu = sum_x_inv_v / prec_mu
        ll_between = (
            -0.5 * np.sum(np.log(2.0 * math.pi * v_j) + (xbars[None, None, :] ** 2) * inv_v, axis=-1)
            - 0.5 * np.log((mu_sd * mu_sd) * prec_mu)
            + 0.5 * prec_mu * (mean_mu ** 2)
        )
        lp_prior_2d = (
            -0.5 * ((LT - lt_loc) / lt_sd) ** 2
            - 0.5 * ((LS - ls_loc) / ls_sd) ** 2
        )
        return ll_within + ll_between + lp_prior_2d

    def reference_posterior(y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Two-stage adaptive-zoom 2D numerical grid `(log_tau, log_sigma)` + exact conditional Gaussian `mu`."""
        mat = np.asarray(y_obs, dtype=np.float64).reshape(-1, item_dim)
        g_ids = np.round(mat[:, 0] * id_scale).astype(np.int64)
        vals = mat[:, 1]
        uniq = np.unique(g_ids)
        ns = np.array([int(np.sum(g_ids == g)) for g in uniq], dtype=np.float64)
        xbars = np.array([float(np.mean(vals[g_ids == g])) for g in uniq], dtype=np.float64)
        sss = np.array([float(np.sum((vals[g_ids == g] - xbars[k]) ** 2)) for k, g in enumerate(uniq)], dtype=np.float64)
        df_within = float(np.sum(ns - 1.0))
        ss_within = float(np.sum(sss))

        # Stage 1: coarse prior scan to locate high-mass region even for tight J=500 posteriors
        lt_coarse = np.linspace(lt_loc - 4.5 * lt_sd, lt_loc + 4.5 * lt_sd, 121)
        ls_coarse = np.linspace(ls_loc - 4.5 * ls_sd, ls_loc + 4.5 * ls_sd, 121)
        lp_c = _eval_log_post_2d(lt_coarse, ls_coarse, ns, xbars, df_within, ss_within)
        w_c = np.exp(lp_c - float(logsumexp(lp_c)))
        w_c /= np.sum(w_c)
        w_lt = np.sum(w_c, axis=1)
        w_ls = np.sum(w_c, axis=0)
        lt_mean = float(np.sum(w_lt * lt_coarse))
        ls_mean = float(np.sum(w_ls * ls_coarse))
        lt_step_c = float(lt_coarse[1] - lt_coarse[0])
        ls_step_c = float(ls_coarse[1] - ls_coarse[0])
        lt_std = max(math.sqrt(max(float(np.sum(w_lt * (lt_coarse - lt_mean) ** 2)), 0.0)), 0.5 * lt_step_c)
        ls_std = max(math.sqrt(max(float(np.sum(w_ls * (ls_coarse - ls_mean) ** 2)), 0.0)), 0.5 * ls_step_c)

        # Stage 2: zoomed 121x121 grid spanning +/- 6 posterior SDs (step ~0.10 SD even at J=500)
        lt_lo = max(lt_loc - 5.0 * lt_sd, lt_mean - 6.0 * lt_std)
        lt_hi = min(lt_loc + 5.0 * lt_sd, lt_mean + 6.0 * lt_std)
        ls_lo = max(ls_loc - 5.0 * ls_sd, ls_mean - 6.0 * ls_std)
        ls_hi = min(ls_loc + 5.0 * ls_sd, ls_mean + 6.0 * ls_std)
        lt_grid = np.linspace(lt_lo, lt_hi, 121)
        ls_grid = np.linspace(ls_lo, ls_hi, 121)
        d_lt = float(lt_grid[1] - lt_grid[0])
        d_ls = float(ls_grid[1] - ls_grid[0])
        log_post_2d = _eval_log_post_2d(lt_grid, ls_grid, ns, xbars, df_within, ss_within)
        flat_lp = log_post_2d.ravel()
        w = np.exp(flat_lp - float(logsumexp(flat_lp)))
        w /= np.sum(w)

        n_draws = int(n_draws)
        idx = rng.choice(flat_lp.size, size=n_draws, p=w)
        i_lt, i_ls = np.unravel_index(idx, log_post_2d.shape)
        lt_s = lt_grid[i_lt] + rng.uniform(-0.5 * d_lt, 0.5 * d_lt, size=n_draws)
        ls_s = ls_grid[i_ls] + rng.uniform(-0.5 * d_ls, 0.5 * d_ls, size=n_draws)
        v_s = np.exp(2.0 * lt_s)[:, None] + np.exp(2.0 * ls_s)[:, None] / ns[None, :]
        inv_vs = 1.0 / v_s
        p_mu_s = (1.0 / (mu_sd * mu_sd)) + np.sum(inv_vs, axis=1)
        m_mu_s = np.sum(xbars[None, :] * inv_vs, axis=1) / p_mu_s
        mu_s = m_mu_s + rng.standard_normal(n_draws) / np.sqrt(p_mu_s)
        return np.column_stack([mu_s, lt_s, ls_s])

    base = GenerativeFamily(
        family_id="nested_hierarchical_normal_varn",
        theta_dim=theta_dim,
        obs_dim=default_n * item_dim,
        access="simulator",
        sample_prior=sample_prior,
        simulate=simulate,
        prior_log_density=prior_log_density,
        prior_full_support=True,
        description="Multilevel variable-(J, N_j) hierarchical Normal model (BayesFlow home-turf nested_set).",
    )
    return StructuredFamily(
        base=base,
        param_bounds=tuple(ParamBound("unbounded") for _ in range(theta_dim)),
        obs_kind="nested_set",
        item_dim=item_dim,
        split="frontier",
        variable_n_range=(n_min, n_max),
        simulate_set=simulate_set,
        reference_posterior=reference_posterior,
        ref_tier="numerical",
    )


@dataclass(frozen=True)
class CompositionalScalingSpec:
    """Specification for multi-observation / multi-group compositional scaling benchmarks."""

    family: StructuredFamily
    n_obs_grid: tuple[int, ...]
    axis_name: Literal["n_obs", "n_groups"]
    description: str
    simulate_at_scale: Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


def build_compositional_scaling_suite() -> tuple[CompositionalScalingSpec, ...]:
    """Build the compositional `N_obs` and `J`-group scaling suite (including `exchangeable_normal_varn`)."""
    from .prism_eval import make_ddm_varn_structured, make_exchangeable_normal_varn_structured

    exch_fam = make_exchangeable_normal_varn_structured(default_n=25, n_min=1, n_max=100)
    ddm_fam = make_ddm_varn_structured(default_n=48, n_min=10, n_max=96)
    nested_max_j = 500
    nested_fam = make_nested_hierarchical_normal_structured(
        default_n=100, n_min=20, n_max=1500, min_groups=10, max_groups=nested_max_j
    )

    def simulate_exact_groups(
        theta: np.ndarray, n_groups: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Simulate exact `J = n_groups` distinct groups (3 obs/group) matching `nested_fam`."""
        j_cnt = int(n_groups)
        if j_cnt < 2 or j_cnt > nested_max_j:
            raise ValueError(f"n_groups={j_cnt} outside supported range [2, {nested_max_j}]")
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        b = arr.shape[0]
        n_per = 3
        n_tot = j_cnt * n_per
        id_scale = float(nested_max_j - 1)
        out = np.empty((b, n_tot, 2), dtype=np.float64)
        g_base = np.repeat(np.arange(j_cnt, dtype=np.float64), n_per)
        for i in range(b):
            mu_i = float(arr[i, 0])
            tau_i = math.exp(float(arr[i, 1]))
            sig_i = math.exp(float(arr[i, 2]))
            alphas = rng.normal(mu_i, tau_i, size=j_cnt)
            x_vals = rng.normal(np.repeat(alphas, n_per), sig_i)
            perm = rng.permutation(n_tot)
            out[i, :, 0] = g_base[perm] / id_scale
            out[i, :, 1] = x_vals[perm]
        return out[0] if np.asarray(theta).ndim == 1 else out

    return (
        CompositionalScalingSpec(
            family=exch_fam,
            n_obs_grid=(1, 5, 10, 25, 50, 100),
            axis_name="n_obs",
            description="Exchangeable Normal(mu, sigma^2) compositional pooling across N_obs in {1..100} with numerical ref and prior shift.",
            simulate_at_scale=exch_fam.simulate_set,
        ),
        CompositionalScalingSpec(
            family=ddm_fam,
            n_obs_grid=(10, 24, 48, 96),
            axis_name="n_obs",
            description="Drift diffusion compositional pooling across N_obs in {10..96} with approximate Navarro-Fuss reference posterior.",
            simulate_at_scale=ddm_fam.simulate_set,
        ),
        CompositionalScalingSpec(
            family=nested_fam,
            n_obs_grid=(10, 25, 100, 500),
            axis_name="n_groups",
            description="Multilevel nested hierarchical Normal scaling across exact J in {10, 25, 100, 500} groups with two-stage adaptive numerical reference posterior.",
            simulate_at_scale=simulate_exact_groups,
        ),
    )


# ---------------------------------------------------------------------------
# 1b. Arbitrary-Conditioning Mask Query Protocol (`p(z_T | z_C)` over joint `z = [theta, y]`)
# ---------------------------------------------------------------------------

MaskFamilyKind = Literal["posterior", "likelihood", "partial_obs_50", "mixed_joint"]


@dataclass(frozen=True)
class ArbitraryConditioningMask:
    """Typed arbitrary conditioning query `p(z_T | z_C)` over a `joint_dim`-dimensional joint vector.

    `cond_indices` and `target_indices` are disjoint subsets of `0..joint_dim-1` (`target_indices`
    non-empty); any indices in neither set are marginalized out (e.g., `partial_obs_50`).
    """

    mask_id: str
    mask_family: MaskFamilyKind
    cond_indices: tuple[int, ...]
    target_indices: tuple[int, ...]

    def validate(self, joint_dim: int) -> None:
        if len(self.target_indices) == 0:
            raise ValueError(f"mask {self.mask_id!r} must have at least one target index")
        c_set = set(self.cond_indices)
        t_set = set(self.target_indices)
        if len(c_set) != len(self.cond_indices) or len(t_set) != len(self.target_indices):
            raise ValueError(f"mask {self.mask_id!r} contains duplicate indices")
        if c_set & t_set:
            raise ValueError(f"mask {self.mask_id!r} has overlapping cond and target indices")
        all_idx = c_set | t_set
        if any(i < 0 or i >= joint_dim for i in all_idx):
            raise ValueError(f"mask {self.mask_id!r} has index outside [0, {joint_dim})")


def exact_gaussian_conditional(
    mean: np.ndarray,
    cov: np.ndarray,
    z_obs: np.ndarray,
    cond_indices: Sequence[int],
    target_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Gaussian conditional `(mu_{T|C}, Sigma_{T|C})` via Cholesky Schur complement."""
    mu = np.asarray(mean, dtype=np.float64)
    sig = np.asarray(cov, dtype=np.float64)
    z = np.asarray(z_obs, dtype=np.float64).reshape(-1)
    if mu.ndim != 1:
        raise ValueError(f"mean must be 1D, got shape {mu.shape}")
    d = mu.shape[0]
    if sig.shape != (d, d):
        raise ValueError(f"cov shape {sig.shape} does not match mean dim {d}")
    if z.shape != (d,):
        raise ValueError(f"z_obs length {z.shape[0]} does not match joint_dim {d}")
    c_idx = np.asarray(cond_indices, dtype=np.int64)
    t_idx = np.asarray(target_indices, dtype=np.int64)
    if t_idx.size == 0:
        raise ValueError("target_indices must be non-empty")
    if np.any((c_idx < 0) | (c_idx >= d)) or np.any((t_idx < 0) | (t_idx >= d)):
        raise ValueError(f"indices out of range for joint_dim={d}")
    if set(c_idx.tolist()) & set(t_idx.tolist()):
        raise ValueError("cond_indices and target_indices must be disjoint")

    mu_t = mu[t_idx]
    sig_tt = sig[np.ix_(t_idx, t_idx)]
    if c_idx.size == 0:
        return mu_t.copy(), 0.5 * (sig_tt + sig_tt.T)

    sig_cc = sig[np.ix_(c_idx, c_idx)]
    sig_tc = sig[np.ix_(t_idx, c_idx)]
    cf = cho_factor(sig_cc, lower=True, check_finite=False)
    diff_c = z[c_idx] - mu[c_idx]
    mu_cond = mu_t + sig_tc @ cho_solve(cf, diff_c, check_finite=False)
    gain_t = cho_solve(cf, sig_tc.T, check_finite=False)
    cov_cond = sig_tt - sig_tc @ gain_t
    cov_cond = 0.5 * (cov_cond + cov_cond.T)
    eigvals, eigvecs = np.linalg.eigh(cov_cond)
    min_eig = float(np.min(eigvals))
    if min_eig < -1e-9:
        raise ValueError(f"singular or indefinite Schur complement (min eigenvalue {min_eig:.3e})")
    if min_eig < 1e-12:
        cov_cond = (eigvecs * np.maximum(eigvals, 1e-12)) @ eigvecs.T
        cov_cond = 0.5 * (cov_cond + cov_cond.T)
    return mu_cond, cov_cond


def simformer_tree_arbitrary_reference_with_diagnostics(
    z_obs: np.ndarray,
    cond_indices: Sequence[int],
    target_indices: Sequence[int],
    n_draws: int,
    rng: np.random.Generator,
    *,
    init_proposals: int = 16384,
    max_proposals: int = 262144,
    min_ess_factor: float = 2.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Rao-Blackwellized self-normalised importance sampling for `holdout_simformer_tree_7d`.

    Joint vector ordering (`joint_dim = 11`):
      `z[0] = root ~ N(0, 1)`
      `z[1] ~ N(sin(2*z[0]), 0.3^2)`, `z[2] ~ N(cos(2*z[0]), 0.3^2)`
      `z[3] ~ N(z[1]^2, 0.2^2)`, `z[4] ~ N(sin(3*z[1]), 0.2^2)`
      `z[5] ~ N(z[2]^2, 0.2^2)`, `z[6] ~ N(sin(3*z[2]), 0.2^2)`
      `z[7..10] ~ N(z[3..6], 0.15^2)`

    Whenever a latent parent `z[3+k]` is unobserved and its noisy leaf `z[7+k]` is observed,
    `z[3+k]` is analytically marginalized (`y_k ~ N(mu_{3+k}, 0.2^2 + 0.15^2)`) during weighting
    and sampled from its closed-form Gaussian conditional after ancestor weighting. Proposal
    budget doubles adaptively up to `max_proposals` until Kish ESS >= `min_ess_factor * n_draws`,
    failing closed with `ValueError` if ESS still collapses.
    """
    z_obs_arr = np.asarray(z_obs, dtype=np.float64).reshape(11)
    c_set = set(int(i) for i in cond_indices)
    t_idx = np.asarray(target_indices, dtype=np.int64)
    n_d = int(n_draws)
    target_ess = max(float(min_ess_factor) * n_d, 64.0)
    sd_mid = 0.2
    sd_leaf = 0.15
    var_mid = sd_mid * sd_mid
    var_leaf = sd_leaf * sd_leaf
    var_marg = var_mid + var_leaf
    sd_marg = math.sqrt(var_marg)
    sd_mid_cond = (sd_mid * sd_leaf) / sd_marg

    n_prop = max(int(init_proposals), n_d * 4)
    best_draws: np.ndarray | None = None
    best_diag: dict[str, float] = {}

    while True:
        z = np.empty((n_prop, 11), dtype=np.float64)
        log_w = np.zeros(n_prop, dtype=np.float64)

        def _step(node: int, mu: np.ndarray, sd: float) -> None:
            if node in c_set:
                val = float(z_obs_arr[node])
                z[:, node] = val
                log_w[:] += -0.5 * ((val - mu) / sd) ** 2 - math.log(sd) - 0.5 * _LOG_2PI
            else:
                z[:, node] = mu + rng.normal(0.0, sd, size=n_prop)

        _step(0, np.zeros(n_prop, dtype=np.float64), 1.0)
        _step(1, np.sin(2.0 * z[:, 0]), 0.3)
        _step(2, np.cos(2.0 * z[:, 0]), 0.3)

        mid_means = (
            z[:, 1] ** 2,
            np.sin(3.0 * z[:, 1]),
            z[:, 2] ** 2,
            np.sin(3.0 * z[:, 2]),
        )
        for k in range(4):
            mid_node = 3 + k
            leaf_node = 7 + k
            mu_k = mid_means[k]
            if (mid_node not in c_set) and (leaf_node in c_set):
                # Rao-Blackwellized marginalization of latent z[mid_node] given observed leaf z[leaf_node]
                y_val = float(z_obs_arr[leaf_node])
                z[:, leaf_node] = y_val
                log_w[:] += -0.5 * ((y_val - mu_k) / sd_marg) ** 2 - math.log(sd_marg) - 0.5 * _LOG_2PI
                post_mu = (var_leaf * mu_k + var_mid * y_val) / var_marg
                z[:, mid_node] = post_mu + rng.normal(0.0, sd_mid_cond, size=n_prop)
            else:
                _step(mid_node, mu_k, sd_mid)
                _step(leaf_node, z[:, mid_node], sd_leaf)

        lw_shift = log_w - float(np.max(log_w))
        w = np.exp(lw_shift)
        w_sum = float(np.sum(w))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            ess = 0.0
        else:
            w /= w_sum
            ess = float(1.0 / np.sum(w * w))

        if ess >= target_ess or n_prop >= int(max_proposals):
            if ess < target_ess:
                raise ValueError(
                    f"simformer_tree_7d importance reference collapsed (ESS={ess:.1f} < {target_ess:.1f} "
                    f"at n_proposals={n_prop}, cond={sorted(c_set)})"
                )
            u0 = rng.random() / n_d
            positions = u0 + np.arange(n_d, dtype=np.float64) / n_d
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            chosen = np.clip(np.searchsorted(cdf, positions), 0, n_prop - 1)
            n_unique = int(np.unique(chosen).size)
            rng.shuffle(chosen)
            best_draws = z[chosen][:, t_idx]
            best_diag = {
                "ess": ess,
                "n_proposals": float(n_prop),
                "n_unique": float(n_unique),
                "unique_frac": float(n_unique) / float(max(n_d, 1)),
            }
            break
        n_prop = min(n_prop * 2, int(max_proposals))

    assert best_draws is not None
    return best_draws, best_diag


def _simformer_tree_arbitrary_reference(
    z_obs: np.ndarray,
    cond_indices: Sequence[int],
    target_indices: Sequence[int],
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    draws, _ = simformer_tree_arbitrary_reference_with_diagnostics(
        z_obs, cond_indices, target_indices, n_draws, rng
    )
    return draws


@dataclass(frozen=True)
class ArbitraryConditioningTask:
    """Joint `(theta, y)` task supporting arbitrary mask queries `p(z_T | z_C)`."""

    task_id: str
    family: StructuredFamily
    joint_dim: int
    ref_tier: Literal["analytical", "numerical"]
    sample_joint: Callable[[int, np.random.Generator], np.ndarray]
    reference_conditional: Callable[
        [np.ndarray, Sequence[int], Sequence[int], int, np.random.Generator], np.ndarray
    ]
    description: str = ""


class ArbitraryConditioningMethod(Protocol):
    """Protocol for any joint/arbitrary-conditioning method evaluated on mask queries."""

    method_id: str

    def fit_joint(self, z_train: np.ndarray, *, theta_dim: int, seed: int) -> None: ...

    def sample_conditional(
        self,
        z_obs: np.ndarray,
        cond_indices: Sequence[int],
        target_indices: Sequence[int],
        n_draws: int,
        rng: np.random.Generator,
    ) -> np.ndarray: ...


class PriorJointMarginalControl:
    """Null control sampling target coordinates from empirical training marginals (ignores `z_C`)."""

    def __init__(self, method_id: str = "prior_joint_control") -> None:
        self.method_id = method_id
        self._z_train: np.ndarray | None = None

    def fit_joint(self, z_train: np.ndarray, *, theta_dim: int, seed: int) -> None:
        del theta_dim, seed
        self._z_train = np.asarray(z_train, dtype=np.float64).copy()

    def sample_conditional(
        self,
        z_obs: np.ndarray,
        cond_indices: Sequence[int],
        target_indices: Sequence[int],
        n_draws: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        del z_obs, cond_indices
        if self._z_train is None:
            raise RuntimeError("PriorJointMarginalControl.fit_joint must be called first")
        idx = rng.integers(0, self._z_train.shape[0], size=int(n_draws))
        return self._z_train[idx][:, np.asarray(target_indices, dtype=np.int64)]


@dataclass(frozen=True)
class ArbitraryConditioningMaskRow:
    """Evaluation summary for one mask family on an arbitrary-conditioning task."""

    mask_family: MaskFamilyKind
    n_queries: int
    mean_energy_score_skill: float
    mean_abs_err: float
    mean_std_log_ratio: float


@dataclass(frozen=True)
class ArbitraryConditioningReport:
    """Track report for arbitrary-conditioning mask queries `p(z_T | z_C)`."""

    track_id: str
    task_id: str
    method_id: str
    ref_tier: Literal["analytical", "numerical"]
    joint_dim: int
    n_train: int
    n_eval_cases: int
    n_draws: int
    seed: int
    per_mask_family: tuple[ArbitraryConditioningMaskRow, ...]
    overall_energy_score_skill: float
    overall_mean_abs_err: float


def generate_canonical_masks(
    theta_dim: int,
    obs_dim: int,
    rng: np.random.Generator,
    *,
    n_random_per_family: int = 2,
) -> tuple[ArbitraryConditioningMask, ...]:
    """Generate seeded canonical masks across posterior, likelihood, partial-obs, and mixed joint."""
    d_th = int(theta_dim)
    d_y = int(obs_dim)
    joint_dim = d_th + d_y
    th_idx = tuple(range(d_th))
    y_idx = tuple(range(d_th, joint_dim))
    masks: list[ArbitraryConditioningMask] = [
        ArbitraryConditioningMask("posterior_full", "posterior", y_idx, th_idx),
        ArbitraryConditioningMask("likelihood_full", "likelihood", th_idx, y_idx),
    ]
    n_keep_y = max(1, d_y // 2)
    for k in range(int(n_random_per_family)):
        c_y = tuple(sorted(int(i) for i in rng.choice(y_idx, size=n_keep_y, replace=False)))
        masks.append(ArbitraryConditioningMask(f"partial_obs_50_{k}", "partial_obs_50", c_y, th_idx))

    n_keep_th = max(1, d_th // 2)
    for k in range(int(n_random_per_family)):
        c_th = set(int(i) for i in rng.choice(th_idx, size=n_keep_th, replace=False))
        c_y = set(int(i) for i in rng.choice(y_idx, size=n_keep_y, replace=False))
        c_all = tuple(sorted(c_th | c_y))
        t_all = tuple(i for i in range(joint_dim) if i not in (c_th | c_y))
        if t_all:
            masks.append(ArbitraryConditioningMask(f"mixed_joint_{k}", "mixed_joint", c_all, t_all))
    for m in masks:
        m.validate(joint_dim)
    return tuple(masks)


def build_arbitrary_conditioning_suite() -> tuple[ArbitraryConditioningTask, ...]:
    """Build the 3-task Simformer-aligned arbitrary-conditioning suite (`hmm_chain_16d`, `gaussian_linear_10d`, `holdout_simformer_tree_7d`)."""
    from .prism_eval import (
        hmm_chain_16d_joint_cov,
        make_gaussian_linear_structured,
        make_hmm_chain_16d_structured,
        make_simformer_tree_structured,
    )

    # 1. hmm_chain_16d (joint_dim = 16, exact Gaussian Schur complement)
    hmm_fam = make_hmm_chain_16d_structured()
    hmm_cov = hmm_chain_16d_joint_cov(n_steps=8, phi=0.85, sigma_y=0.45)
    hmm_mean = np.zeros(16, dtype=np.float64)

    def _hmm_joint(n: int, rng: np.random.Generator) -> np.ndarray:
        th = hmm_fam.base.sample_prior(int(n), rng)
        y = hmm_fam.base.simulate(th, rng)
        return np.hstack([th, y])

    def _hmm_ref(
        z_obs: np.ndarray,
        c_idx: Sequence[int],
        t_idx: Sequence[int],
        n_draws: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        mu_c, cov_c = exact_gaussian_conditional(hmm_mean, hmm_cov, z_obs, c_idx, t_idx)
        chol = np.linalg.cholesky(cov_c)
        return mu_c[None, :] + rng.standard_normal((int(n_draws), len(t_idx))) @ chol.T

    # 2. gaussian_linear_10d (joint_dim = 20, exact Gaussian Schur complement)
    gl_fam = make_gaussian_linear_structured()
    gl_var = 0.1
    gl_cov = np.block(
        [
            [gl_var * np.eye(10, dtype=np.float64), gl_var * np.eye(10, dtype=np.float64)],
            [gl_var * np.eye(10, dtype=np.float64), 2.0 * gl_var * np.eye(10, dtype=np.float64)],
        ]
    )
    gl_mean = np.zeros(20, dtype=np.float64)

    def _gl_joint(n: int, rng: np.random.Generator) -> np.ndarray:
        th = gl_fam.base.sample_prior(int(n), rng)
        y = gl_fam.base.simulate(th, rng)
        return np.hstack([th, y])

    def _gl_ref(
        z_obs: np.ndarray,
        c_idx: Sequence[int],
        t_idx: Sequence[int],
        n_draws: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        mu_c, cov_c = exact_gaussian_conditional(gl_mean, gl_cov, z_obs, c_idx, t_idx)
        chol = np.linalg.cholesky(cov_c)
        return mu_c[None, :] + rng.standard_normal((int(n_draws), len(t_idx))) @ chol.T

    # 3. holdout_simformer_tree_7d (joint_dim = 11, exact topological DAG importance sampling)
    tree_fam = make_simformer_tree_structured()

    def _tree_joint(n: int, rng: np.random.Generator) -> np.ndarray:
        th = tree_fam.base.sample_prior(int(n), rng)
        y = tree_fam.base.simulate(th, rng)
        return np.hstack([th, y])

    return (
        ArbitraryConditioningTask(
            task_id="hmm_chain_16d",
            family=hmm_fam,
            joint_dim=16,
            ref_tier="analytical",
            sample_joint=_hmm_joint,
            reference_conditional=_hmm_ref,
            description="16D linear-Gaussian HMM with exact Kalman/Schur arbitrary conditioning.",
        ),
        ArbitraryConditioningTask(
            task_id="gaussian_linear_10d",
            family=gl_fam,
            joint_dim=20,
            ref_tier="analytical",
            sample_joint=_gl_joint,
            reference_conditional=_gl_ref,
            description="20D joint Gaussian linear model with exact Schur-complement arbitrary conditioning.",
        ),
        ArbitraryConditioningTask(
            task_id="holdout_simformer_tree_7d",
            family=tree_fam,
            joint_dim=11,
            ref_tier="numerical",
            sample_joint=_tree_joint,
            reference_conditional=_simformer_tree_arbitrary_reference,
            description="11D nonlinear ancestral tree with exact topological DAG importance-resampling conditioning.",
        ),
    )


def evaluate_arbitrary_conditioning_task(
    task: ArbitraryConditioningTask,
    method: ArbitraryConditioningMethod,
    *,
    n_train: int = 2000,
    n_eval_cases: int = 8,
    n_draws: int = 256,
    n_random_per_family: int = 2,
    seed: int = 42,
    masks: Sequence[ArbitraryConditioningMask] | None = None,
) -> ArbitraryConditioningReport:
    """Evaluate a method on arbitrary conditioning queries `p(z_T | z_C)` against reference conditionals."""
    rng_train = np.random.default_rng(int(seed))
    rng_eval = np.random.default_rng(int(seed) + 10_000)
    rng_masks = np.random.default_rng(int(seed) + 20_000)
    rng_ref = np.random.default_rng(int(seed) + 30_000)
    rng_meth = np.random.default_rng(int(seed) + 40_000)
    rng_prior = np.random.default_rng(int(seed) + 50_000)

    z_train = task.sample_joint(int(n_train), rng_train)
    z_eval = task.sample_joint(int(n_eval_cases), rng_eval)
    method.fit_joint(z_train, theta_dim=task.family.base.theta_dim, seed=int(seed))

    if masks is None:
        query_masks = generate_canonical_masks(
            task.family.base.theta_dim,
            task.family.base.obs_dim,
            rng_masks,
            n_random_per_family=int(n_random_per_family),
        )
    else:
        query_masks = tuple(masks)
        for m in query_masks:
            m.validate(task.joint_dim)

    by_family: dict[MaskFamilyKind, list[tuple[float, float, float, float]]] = {}
    all_es_pred: list[float] = []
    all_es_prior: list[float] = []
    all_maes: list[float] = []

    for m in query_masks:
        t_idx = np.asarray(m.target_indices, dtype=np.int64)
        prior_pool = z_train[:, t_idx]
        for case_i in range(int(n_eval_cases)):
            z_obs = z_eval[case_i]
            z_true_t = z_obs[t_idx]
            ref_draws = task.reference_conditional(
                z_obs, m.cond_indices, m.target_indices, int(n_draws), rng_ref
            )
            pred_draws = np.asarray(
                method.sample_conditional(
                    z_obs, m.cond_indices, m.target_indices, int(n_draws), rng_meth
                ),
                dtype=np.float64,
            )
            if pred_draws.shape != (int(n_draws), len(m.target_indices)):
                raise ValueError(
                    f"method {method.method_id!r} returned shape {pred_draws.shape}, "
                    f"expected {(int(n_draws), len(m.target_indices))}"
                )
            if not np.all(np.isfinite(pred_draws)):
                raise ValueError(f"method {method.method_id!r} returned non-finite draws on {m.mask_id}")

            # Decoupled prior baseline RNG stream + pooled ES ratio per family to avoid small-denominator ratio bias
            p_idx = rng_prior.integers(0, prior_pool.shape[0], size=int(n_draws))
            prior_draws = prior_pool[p_idx]
            es_pred = float(weighted_energy_score(pred_draws, z_true_t))
            es_prior = float(weighted_energy_score(prior_draws, z_true_t))

            mae = float(np.mean(np.abs(np.mean(pred_draws, axis=0) - np.mean(ref_draws, axis=0))))
            sd_pred = np.maximum(np.std(pred_draws, axis=0), 1e-6)
            sd_ref = np.maximum(np.std(ref_draws, axis=0), 1e-6)
            std_lr = float(np.mean(np.abs(np.log(sd_pred / sd_ref))))

            by_family.setdefault(m.mask_family, []).append((es_pred, es_prior, mae, std_lr))
            all_es_pred.append(es_pred)
            all_es_prior.append(es_prior)
            all_maes.append(mae)

    rows: list[ArbitraryConditioningMaskRow] = []
    for fam_kind in ("posterior", "likelihood", "partial_obs_50", "mixed_joint"):
        vals = by_family.get(fam_kind)
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        fam_skill = 1.0 - float(np.sum(arr[:, 0])) / max(float(np.sum(arr[:, 1])), 1e-12)
        rows.append(
            ArbitraryConditioningMaskRow(
                mask_family=fam_kind,
                n_queries=int(arr.shape[0]),
                mean_energy_score_skill=fam_skill,
                mean_abs_err=float(np.mean(arr[:, 2])),
                mean_std_log_ratio=float(np.mean(arr[:, 3])),
            )
        )

    overall_skill = (
        1.0 - float(np.sum(all_es_pred)) / max(float(np.sum(all_es_prior)), 1e-12)
        if all_es_pred
        else 0.0
    )
    return ArbitraryConditioningReport(
        track_id="arbitrary_conditioning",
        task_id=task.task_id,
        method_id=method.method_id,
        ref_tier=task.ref_tier,
        joint_dim=task.joint_dim,
        n_train=int(n_train),
        n_eval_cases=int(n_eval_cases),
        n_draws=int(n_draws),
        seed=int(seed),
        per_mask_family=tuple(rows),
        overall_energy_score_skill=overall_skill,
        overall_mean_abs_err=float(np.mean(all_maes)) if all_maes else 0.0,
    )


# ---------------------------------------------------------------------------
# 2. Track E: Amortized Model Comparison / Bayes Factors (exact marginal likelihoods + BF-SBC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelComparisonTask:
    """Binary Bayesian model comparison problem `M0` vs `M1` with exact marginal likelihoods."""

    task_id: str
    obs_dim: int
    model_names: tuple[str, str]
    prior_prob_m1: float
    simulate_model: Callable[[int, int, np.random.Generator], np.ndarray]  # (model_idx, n, rng) -> (n, obs_dim)
    exact_log_marginal_liks: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # (ys) -> (log_p_y_m0, log_p_y_m1)
    description: str = ""

    def exact_posterior_m1_and_log_bf10(self, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lm0, lm1 = self.exact_log_marginal_liks(np.atleast_2d(np.asarray(ys, dtype=np.float64)))
        log_bf10 = lm1 - lm0
        log_prior_odds = math.log(self.prior_prob_m1 / (1.0 - self.prior_prob_m1))
        p_m1 = expit(np.clip(log_bf10 + log_prior_odds, -40.0, 40.0))
        return p_m1, log_bf10


class ModelComparisonMethod(Protocol):
    method_id: str

    def fit(
        self,
        ys_train: np.ndarray,
        labels_train: np.ndarray,
        rng: np.random.Generator,
    ) -> Any: ...

    def predict_proba_m1(self, artifact: Any, ys_eval: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ModelComparisonReport:
    """Track E Amortized Model Comparison report with exact-BF RMSE, ECE, and Bayes-Factor SBC."""

    task_id: str
    method_id: str
    n_train: int
    n_eval: int
    seed: int
    log_loss: float
    oracle_log_loss: float
    brier_score: float
    log_bf10_rmse: float
    ece_10bin: float
    accuracy: float
    bf_sbc_mean_pred_m1: float
    bf_sbc_emp_rate_m1: float
    bf_sbc_abs_bias: float
    bf_sbc_z_score: float
    bf_sbc_marginal_p_value: float
    bf_sbc_cond_chisq_p: float | None
    t_train_s: float
    t_infer_s: float


def make_mc_gauss_vs_student_t() -> ModelComparisonTask:
    """Nested model comparison: M0 Gaussian `N(mu, sigma^2)` vs M1 heavy-tailed Student-t(df=3), N=24.

    Exact marginal likelihoods:
      - M0 (Gaussian): `mu` is marginalized analytically in closed form for every `log_sigma`,
        leaving an exact 1D 201-point midpoint quadrature over `log_sigma` (~1e-12 accuracy).
      - M1 (Student-t): adaptive per-dataset data-centered change of variables
        `mu = y_med + u * (sigma / sqrt(N))` over `101 x 101` `(u, log_sigma)` midpoint grid with
        exact Jacobian `sigma / sqrt(N)`, resolving the posterior peak cleanly at every scale `sigma`.
    """
    n_obs = 24
    sqrt_n = math.sqrt(float(n_obs))
    nu = 3.0
    mu_sd = 1.5
    mu_var = mu_sd * mu_sd
    ls_loc, ls_sd = 0.0, 0.5
    c_t = float(gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi))

    def simulate_model(model_idx: int, n: int, rng: np.random.Generator) -> np.ndarray:
        n = int(n)
        mu = rng.normal(0.0, mu_sd, size=(n, 1))
        sig = np.exp(rng.normal(ls_loc, ls_sd, size=(n, 1)))
        if model_idx == 0:
            return mu + sig * rng.standard_normal((n, n_obs))
        if model_idx == 1:
            return mu + sig * rng.standard_t(nu, size=(n, n_obs))
        raise ValueError(f"invalid model_idx {model_idx}")

    # 1D midpoint grid over log_sigma for M0 (closed-form mu marginalization)
    ls_lo, ls_hi = ls_loc - 5.0 * ls_sd, ls_loc + 5.0 * ls_sd
    n_ls0 = 200
    d_ls0 = (ls_hi - ls_lo) / n_ls0
    ls0_g = ls_lo + (np.arange(n_ls0, dtype=np.float64) + 0.5) * d_ls0
    sig0_2 = np.exp(2.0 * ls0_g)
    log_w_ls0 = norm.logpdf(ls0_g, ls_loc, ls_sd) + math.log(d_ls0)
    log_w_ls0 -= float(logsumexp(log_w_ls0))

    # 2D adaptive data-centered midpoint grid `(u, log_sigma)` for M1 Student-t:
    # `mu = y_loc + u * (sigma / sqrt(N))` with `u in [-12, 12]`
    n_ls1, n_u1 = 100, 100
    d_ls1 = (ls_hi - ls_lo) / n_ls1
    ls1_g = ls_lo + (np.arange(n_ls1, dtype=np.float64) + 0.5) * d_ls1
    sig1_g = np.exp(ls1_g)
    log_w_ls1 = norm.logpdf(ls1_g, ls_loc, ls_sd) + math.log(d_ls1)
    log_w_ls1 -= float(logsumexp(log_w_ls1))

    u_lo, u_hi = -12.0, 12.0
    d_u1 = (u_hi - u_lo) / n_u1
    u1_g = u_lo + (np.arange(n_u1, dtype=np.float64) + 0.5) * d_u1

    def exact_log_marginal_liks(ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.atleast_2d(np.asarray(ys, dtype=np.float64))
        lm0 = np.empty(y.shape[0], dtype=np.float64)
        lm1 = np.empty(y.shape[0], dtype=np.float64)
        for i in range(y.shape[0]):
            yi = y[i]
            y_bar = float(np.mean(yi))
            ss = float(np.sum((yi - y_bar) ** 2))
            # Exact M0 analytical marginalization over `mu ~ N(0, mu_var)`:
            # p(y | sigma) = (2*pi*sig^2)^(-(N-1)/2) * exp(-ss/(2*sig^2)) * (1/sqrt(N)) * N(y_bar; 0, mu_var + sig^2/N)
            v_bar = mu_var + sig0_2 / n_obs
            ll0_ls = (
                -0.5 * (n_obs - 1.0) * (_LOG_2PI + 2.0 * ls0_g)
                - 0.5 * ss / sig0_2
                - 0.5 * math.log(float(n_obs))
                - 0.5 * (_LOG_2PI + np.log(v_bar) + (y_bar * y_bar) / v_bar)
            )
            lm0[i] = float(logsumexp(log_w_ls0 + ll0_ls))

            # Exact M1 data-centered change of variables `mu = y_med + u * (sigma / sqrt(N))`
            # Jacobian `dmu / du = sigma / sqrt(N)` -> `+ ls1_g - 0.5*log(N) + log(d_u1)`
            y_loc = float(np.median(yi))
            mu_mat = y_loc + (sig1_g[:, None] / sqrt_n) * u1_g[None, :]  # (n_ls1, n_u1)
            log_p_mu = norm.logpdf(mu_mat, 0.0, mu_sd) + ls1_g[:, None] - 0.5 * math.log(float(n_obs)) + math.log(d_u1)
            # Vectorized Student-t log-likelihood over `(n_ls1, n_u1, N)`
            z = (yi[None, None, :] - mu_mat[:, :, None]) / sig1_g[:, None, None]
            ll1_mat = np.sum(c_t - ls1_g[:, None, None] - 0.5 * (nu + 1.0) * np.log1p((z * z) / nu), axis=-1)
            ll1_ls = logsumexp(log_p_mu + ll1_mat, axis=1)
            lm1[i] = float(logsumexp(log_w_ls1 + ll1_ls))
        return lm0, lm1

    return ModelComparisonTask(
        task_id="mc_gauss_vs_student_t",
        obs_dim=n_obs,
        model_names=("gaussian", "student_t_df3"),
        prior_prob_m1=0.5,
        simulate_model=simulate_model,
        exact_log_marginal_liks=exact_log_marginal_liks,
        description="Nested heavy-tail detection: i.i.d. Gaussian vs Student-t(df=3) (N=24).",
    )


def make_mc_ar1_vs_ar2() -> ModelComparisonTask:
    """Order-selection model comparison: stationary AR(1) vs stationary AR(2) (T=48, sigma=0.5)."""
    t_len = 48
    sigma = 0.5
    inv_s2 = 1.0 / (sigma * sigma)
    bound = 0.85

    def simulate_model(model_idx: int, n: int, rng: np.random.Generator) -> np.ndarray:
        n = int(n)
        y = np.zeros((n, t_len), dtype=np.float64)
        y[:, 0] = rng.normal(0.0, sigma, size=n)
        y[:, 1] = rng.normal(0.0, sigma, size=n)
        eps = rng.normal(0.0, sigma, size=(n, t_len))
        if model_idx == 0:
            phi1 = rng.uniform(-bound, bound, size=n)
            for t in range(2, t_len):
                y[:, t] = phi1 * y[:, t - 1] + eps[:, t]
            return y
        if model_idx == 1:
            # Exact uniform draw over the stationary triangle `{|phi2| < bound, |phi1| < bound * (1 - phi2)}`
            # PDF of phi2 is proportional to (1 - phi2) on [-bound, bound]: inverse-CDF sampling!
            u_v = rng.random(n)
            # CDF(v) = ( (v + b) - 0.5*(v^2 - b^2) ) / (2*b) -> solve 0.5*v^2 - v + (2*b*u - b - 0.5*b^2) = 0
            c_q = 2.0 * bound * u_v - bound - 0.5 * bound * bound
            phi2 = 1.0 - np.sqrt(np.maximum(1.0 - 2.0 * c_q, 0.0))
            phi1 = rng.uniform(-1.0, 1.0, size=n) * bound * (1.0 - phi2)
            for t in range(2, t_len):
                y[:, t] = phi1 * y[:, t - 1] + phi2 * y[:, t - 2] + eps[:, t]
            return y
        raise ValueError(f"invalid model_idx {model_idx}")

    # Exact 1D midpoint quadrature for AR(1) and exact Jacobian-weighted 2D midpoint quadrature for AR(2) triangle
    p1_1d = -bound + (np.arange(200, dtype=np.float64) + 0.5) * (2.0 * bound / 200.0)
    log_w1 = np.full(p1_1d.size, -math.log(p1_1d.size), dtype=np.float64)

    u_2d = -1.0 + (np.arange(96, dtype=np.float64) + 0.5) * (2.0 / 96.0)
    v_2d = -bound + (np.arange(96, dtype=np.float64) + 0.5) * (2.0 * bound / 96.0)
    U2, V2 = np.meshgrid(u_2d, v_2d, indexing="ij")
    p2_2d = V2.ravel()
    p1_2d = (U2 * bound * (1.0 - V2)).ravel()
    jac_2d = np.maximum(bound * (1.0 - V2).ravel(), 1e-12)
    log_w2 = np.log(jac_2d) - float(logsumexp(np.log(jac_2d)))
    c_lik_ar = -0.5 * (t_len - 2) * math.log(2.0 * math.pi * sigma * sigma)

    def exact_log_marginal_liks(ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.atleast_2d(np.asarray(ys, dtype=np.float64))
        lm0 = np.empty(y.shape[0], dtype=np.float64)
        lm1 = np.empty(y.shape[0], dtype=np.float64)
        for i in range(y.shape[0]):
            yt = y[i, 2:]
            y1 = y[i, 1:-1]
            y2 = y[i, :-2]
            # Sufficient quadratic stats for exact vectorized quadrature!
            s_tt = float(np.dot(yt, yt))
            s_11 = float(np.dot(y1, y1))
            s_22 = float(np.dot(y2, y2))
            s_t1 = float(np.dot(yt, y1))
            s_t2 = float(np.dot(yt, y2))
            s_12 = float(np.dot(y1, y2))

            rss0 = s_tt - 2.0 * p1_1d * s_t1 + (p1_1d * p1_1d) * s_11
            ll0 = c_lik_ar - 0.5 * inv_s2 * rss0
            lm0[i] = float(logsumexp(log_w1 + ll0))

            rss1 = (
                s_tt
                - 2.0 * p1_2d * s_t1
                - 2.0 * p2_2d * s_t2
                + (p1_2d * p1_2d) * s_11
                + (p2_2d * p2_2d) * s_22
                + 2.0 * (p1_2d * p2_2d) * s_12
            )
            ll1 = c_lik_ar - 0.5 * inv_s2 * rss1
            lm1[i] = float(logsumexp(log_w2 + ll1))
        return lm0, lm1

    return ModelComparisonTask(
        task_id="mc_ar1_vs_ar2",
        obs_dim=t_len,
        model_names=("ar1", "ar2"),
        prior_prob_m1=0.5,
        simulate_model=simulate_model,
        exact_log_marginal_liks=exact_log_marginal_liks,
        description="Time-series order selection: stationary AR(1) vs AR(2) (T=48, exact marginal likelihoods).",
    )


def make_mc_sir_vs_seir() -> ModelComparisonTask:
    """Mechanistic Track-E model comparison: deterministic SIR ODE (`M0`) vs SEIR ODE (`M1`).

    Both models share the same 2D log-normal prior over `(beta, gamma)`:
      `log beta ~ Normal(log(0.45), 0.35^2)`, `log gamma ~ Normal(log(0.14), 0.20^2)`,
    with `M1` adding an exposed compartment (`sigma_E = 0.25 day^-1`, mean 4-day incubation).
    Observations are 10 evenly spaced prevalence measurements `1000 * I(t_k)/N + Normal(0, 12^2)`
    over `t in [0, 80]` (`I0 / N = 0.01`). Marginal likelihoods are evaluated via 64x64 2D
    midpoint quadrature in prior `z`-space (`[-4.5, 4.5]^2`).
    """
    mu_b, sd_b = math.log(0.45), 0.35
    mu_g, sd_g = math.log(0.14), 0.20
    sigma_e = 0.25
    obs_scale = 1000.0
    obs_sd = 12.0
    n_obs = 10
    dt = 0.5
    n_steps = 160  # t_max = 80 days
    obs_steps = np.linspace(n_steps // n_obs, n_steps, n_obs, dtype=np.int64)
    obs_map = {int(s): k for k, s in enumerate(obs_steps)}

    def _ode_trajectories(beta: np.ndarray, gamma: np.ndarray, *, with_exposed: bool) -> np.ndarray:
        b = np.asarray(beta, dtype=np.float64).reshape(-1)
        g = np.asarray(gamma, dtype=np.float64).reshape(-1)
        m = b.shape[0]
        s = np.full(m, 0.99, dtype=np.float64)
        e = np.zeros(m, dtype=np.float64)
        inf = np.full(m, 0.01, dtype=np.float64)
        out = np.empty((m, n_obs), dtype=np.float64)

        def _deriv(sv: np.ndarray, ev: np.ndarray, iv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            flow = b * sv * iv
            if with_exposed:
                inc = sigma_e * ev
                return -flow, flow - inc, inc - g * iv
            return -flow, np.zeros_like(ev), flow - g * iv

        for step in range(1, n_steps + 1):
            ds1, de1, di1 = _deriv(s, e, inf)
            ds2, de2, di2 = _deriv(
                np.clip(s + 0.5 * dt * ds1, 0.0, 1.0),
                np.clip(e + 0.5 * dt * de1, 0.0, 1.0),
                np.clip(inf + 0.5 * dt * di1, 0.0, 1.0),
            )
            ds3, de3, di3 = _deriv(
                np.clip(s + 0.5 * dt * ds2, 0.0, 1.0),
                np.clip(e + 0.5 * dt * de2, 0.0, 1.0),
                np.clip(inf + 0.5 * dt * di2, 0.0, 1.0),
            )
            ds4, de4, di4 = _deriv(
                np.clip(s + dt * ds3, 0.0, 1.0),
                np.clip(e + dt * de3, 0.0, 1.0),
                np.clip(inf + dt * di3, 0.0, 1.0),
            )
            s = np.clip(s + (dt / 6.0) * (ds1 + 2.0 * ds2 + 2.0 * ds3 + ds4), 0.0, 1.0)
            e = np.clip(e + (dt / 6.0) * (de1 + 2.0 * de2 + 2.0 * de3 + de4), 0.0, 1.0)
            inf = np.clip(inf + (dt / 6.0) * (di1 + 2.0 * di2 + 2.0 * di3 + di4), 0.0, 1.0)
            tot = np.maximum(s + e + inf, 1.0)
            s, e, inf = s / tot, e / tot, inf / tot
            col = obs_map.get(step)
            if col is not None:
                out[:, col] = obs_scale * inf
        return out

    # Precompute 64x64 coarse prior scan + local adaptive 49x49 zoomed Riemann refinement per obs
    n_grid = 64
    z_lim = 4.5
    dz = (2.0 * z_lim) / n_grid
    z_1d = -z_lim + (np.arange(n_grid, dtype=np.float64) + 0.5) * dz
    Z0, Z1 = np.meshgrid(z_1d, z_1d, indexing="ij")
    z0_f, z1_f = Z0.ravel(), Z1.ravel()
    beta_g = np.exp(mu_b + sd_b * z0_f)
    gamma_g = np.exp(mu_g + sd_g * z1_f)
    # Exact 2D Gaussian Riemann cell measure log(dz^2 / (2*pi)) - 0.5 ||z||^2
    log_cell_coarse = 2.0 * math.log(dz) - _LOG_2PI - 0.5 * (z0_f * z0_f + z1_f * z1_f)
    traj_sir = _ode_trajectories(beta_g, gamma_g, with_exposed=False)
    traj_seir = _ode_trajectories(beta_g, gamma_g, with_exposed=True)
    c_lik = -0.5 * n_obs * math.log(2.0 * math.pi * obs_sd * obs_sd)
    inv_2v = 0.5 / (obs_sd * obs_sd)

    def _adaptive_log_evidence(y_vec: np.ndarray, traj_coarse: np.ndarray, *, with_exposed: bool) -> float:
        d_c = traj_coarse - y_vec[None, :]
        ll_c = c_lik - inv_2v * np.sum(d_c * d_c, axis=1)
        log_post_c = log_cell_coarse + ll_c
        log_z_coarse = float(logsumexp(log_post_c))
        # Estimate local posterior box around coarse weights (or MAP if single-cell peaked)
        w_c = np.exp(log_post_c - log_z_coarse)
        m0 = float(np.sum(w_c * z0_f))
        m1 = float(np.sum(w_c * z1_f))
        s0 = max(math.sqrt(max(float(np.sum(w_c * (z0_f - m0) ** 2)), 0.0)), 0.75 * dz)
        s1 = max(math.sqrt(max(float(np.sum(w_c * (z1_f - m1) ** 2)), 0.0)), 0.75 * dz)
        # Zoom a fine 33x33 midpoint grid over [m - 5*s, m + 5*s] capped to [-5.5, 5.5]
        lo0, hi0 = max(-5.5, m0 - 5.0 * s0), min(5.5, m0 + 5.0 * s0)
        lo1, hi1 = max(-5.5, m1 - 5.0 * s1), min(5.5, m1 + 5.0 * s1)
        n_fine = 33
        dz0 = (hi0 - lo0) / n_fine
        dz1 = (hi1 - lo1) / n_fine
        zf0 = lo0 + (np.arange(n_fine, dtype=np.float64) + 0.5) * dz0
        zf1 = lo1 + (np.arange(n_fine, dtype=np.float64) + 0.5) * dz1
        ZF0, ZF1 = np.meshgrid(zf0, zf1, indexing="ij")
        f0, f1 = ZF0.ravel(), ZF1.ravel()
        traj_f = _ode_trajectories(
            np.exp(mu_b + sd_b * f0), np.exp(mu_g + sd_g * f1), with_exposed=with_exposed
        )
        d_f = traj_f - y_vec[None, :]
        ll_f = c_lik - inv_2v * np.sum(d_f * d_f, axis=1)
        log_cell_f = math.log(dz0 * dz1) - _LOG_2PI - 0.5 * (f0 * f0 + f1 * f1)
        log_z_in = float(logsumexp(log_cell_f + ll_f))
        # Combine exact fine inner integral with coarse integral strictly outside the zoomed box
        outside = (z0_f < lo0) | (z0_f > hi0) | (z1_f < lo1) | (z1_f > hi1)
        if np.any(outside):
            log_z_out = float(logsumexp(log_post_c[outside]))
            return float(np.logaddexp(log_z_in, log_z_out))
        return log_z_in

    def simulate_model(model_idx: int, n: int, rng: np.random.Generator) -> np.ndarray:
        n = int(n)
        b_draw = np.exp(rng.normal(mu_b, sd_b, size=n))
        g_draw = np.exp(rng.normal(mu_g, sd_g, size=n))
        mu_y = _ode_trajectories(b_draw, g_draw, with_exposed=(int(model_idx) == 1))
        return mu_y + rng.normal(0.0, obs_sd, size=mu_y.shape)

    def exact_log_marginal_liks(ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.atleast_2d(np.asarray(ys, dtype=np.float64))
        lm0 = np.empty(y.shape[0], dtype=np.float64)
        lm1 = np.empty(y.shape[0], dtype=np.float64)
        for i in range(y.shape[0]):
            lm0[i] = _adaptive_log_evidence(y[i], traj_sir, with_exposed=False)
            lm1[i] = _adaptive_log_evidence(y[i], traj_seir, with_exposed=True)
        return lm0, lm1

    return ModelComparisonTask(
        task_id="mc_sir_vs_seir",
        obs_dim=n_obs,
        model_names=("sir", "seir"),
        prior_prob_m1=0.5,
        simulate_model=simulate_model,
        exact_log_marginal_liks=exact_log_marginal_liks,
        description="Mechanistic epidemiological model comparison: SIR vs SEIR ODE with adaptive 2D quadrature marginal likelihoods.",
    )


class PriorModelControl:
    """Negative control that always predicts the empirical training class prior `P(M1)`."""

    method_id = "prior_model_control"

    def fit(self, ys_train: np.ndarray, labels_train: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
        return {"p_m1": float(np.clip(np.mean(labels_train), 1e-6, 1.0 - 1e-6))}

    def predict_proba_m1(self, artifact: dict[str, float], ys_eval: np.ndarray) -> np.ndarray:
        return np.full(np.atleast_2d(ys_eval).shape[0], artifact["p_m1"], dtype=np.float64)


class SummaryLogisticModelClassifier:
    """Lightweight nonlinear-summary + L2 logistic classifier baseline for Track E model comparison."""

    method_id = "summary_logistic_mc"

    @staticmethod
    def _features(ys: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(ys, dtype=np.float64))
        mu = np.mean(arr, axis=1, keepdims=True)
        xc = arr - mu
        var = np.mean(xc * xc, axis=1, keepdims=True) + 1e-8
        sd = np.sqrt(var)
        z = xc / sd
        kurt = np.log1p(np.mean(z ** 4, axis=1, keepdims=True))
        max_abs_z = np.max(np.abs(z), axis=1, keepdims=True)
        iqr = (np.percentile(arr, 75, axis=1, keepdims=True) - np.percentile(arr, 25, axis=1, keepdims=True)) / (sd + 1e-6)
        # Lag-1 and lag-2 autocorrelations + partial lag-2 autocorrelation (captures AR1 vs AR2)
        if arr.shape[1] >= 4:
            ac1 = np.mean(z[:, 1:] * z[:, :-1], axis=1, keepdims=True)
            ac2 = np.mean(z[:, 2:] * z[:, :-2], axis=1, keepdims=True)
            pac2 = (ac2 - ac1 * ac1) / np.maximum(1.0 - ac1 * ac1, 1e-3)
        else:
            ac1 = np.zeros_like(mu)
            ac2 = np.zeros_like(mu)
            pac2 = np.zeros_like(mu)
        return np.hstack([np.log(sd), kurt, max_abs_z, iqr, ac1, ac2, pac2, ac1 * ac1, pac2 * pac2])

    def fit(self, ys_train: np.ndarray, labels_train: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
        feats = self._features(ys_train)
        f_mu = np.mean(feats, axis=0)
        f_sd = np.where(np.std(feats, axis=0) > 1e-6, np.std(feats, axis=0), 1.0)
        Z = np.hstack([np.ones((feats.shape[0], 1)), (feats - f_mu) / f_sd])
        y = np.asarray(labels_train, dtype=np.float64).reshape(-1)
        reg = 1.0 * np.eye(Z.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        beta = np.zeros(Z.shape[1], dtype=np.float64)
        for _ in range(15):
            p = expit(np.clip(Z @ beta, -25.0, 25.0))
            w = np.maximum(p * (1.0 - p), 1e-6)
            grad = Z.T @ (p - y) + reg @ beta
            hess = (Z.T * w) @ Z + reg
            step = np.linalg.solve(hess, grad)
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        return {"f_mu": f_mu, "f_sd": f_sd, "beta": beta}

    def predict_proba_m1(self, artifact: dict[str, Any], ys_eval: np.ndarray) -> np.ndarray:
        feats = self._features(ys_eval)
        Z = np.hstack([np.ones((feats.shape[0], 1)), (feats - artifact["f_mu"]) / artifact["f_sd"]])
        return np.clip(expit(np.clip(Z @ artifact["beta"], -20.0, 20.0)), 1e-6, 1.0 - 1e-6)


def evaluate_model_comparison_task(
    task: ModelComparisonTask,
    methods: Sequence[ModelComparisonMethod],
    *,
    n_train: int = 2000,
    n_eval: int = 400,
    seed: int = 20261231,
) -> list[ModelComparisonReport]:
    """Evaluate amortized model-comparison methods against exact marginal likelihoods + BF-SBC."""
    rng_bank = np.random.default_rng(seed)
    n_tr_1 = int(rng_bank.binomial(n_train, task.prior_prob_m1))
    n_tr_0 = n_train - n_tr_1
    ys_tr = np.vstack([task.simulate_model(0, n_tr_0, rng_bank), task.simulate_model(1, n_tr_1, rng_bank)])
    lab_tr = np.concatenate([np.zeros(n_tr_0, dtype=np.int64), np.ones(n_tr_1, dtype=np.int64)])
    perm_tr = rng_bank.permutation(n_train)
    ys_tr, lab_tr = ys_tr[perm_tr], lab_tr[perm_tr]

    n_ev_1 = int(rng_bank.binomial(n_eval, task.prior_prob_m1))
    n_ev_0 = n_eval - n_ev_1
    ys_ev = np.vstack([task.simulate_model(0, n_ev_0, rng_bank), task.simulate_model(1, n_ev_1, rng_bank)])
    lab_ev = np.concatenate([np.zeros(n_ev_0, dtype=np.int64), np.ones(n_ev_1, dtype=np.int64)])
    perm_ev = rng_bank.permutation(n_eval)
    ys_ev, lab_ev = ys_ev[perm_ev], lab_ev[perm_ev]

    p_exact, log_bf_exact = task.exact_posterior_m1_and_log_bf10(ys_ev)
    p_ex_c = np.clip(p_exact, 1e-6, 1.0 - 1e-6)
    oracle_ll = float(-np.mean(lab_ev * np.log(p_ex_c) + (1.0 - lab_ev) * np.log(1.0 - p_ex_c)))
    log_prior_odds = math.log(task.prior_prob_m1 / (1.0 - task.prior_prob_m1))

    reports: list[ModelComparisonReport] = []
    for m_idx, method in enumerate(methods):
        m_rng = np.random.default_rng(seed + 1009 * (m_idx + 1))
        t0 = time.perf_counter()
        art = method.fit(ys_tr, lab_tr, m_rng)
        t_train = time.perf_counter() - t0

        t1 = time.perf_counter()
        p_hat = np.clip(np.asarray(method.predict_proba_m1(art, ys_ev), dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
        t_infer = time.perf_counter() - t1

        ll = float(-np.mean(lab_ev * np.log(p_hat) + (1.0 - lab_ev) * np.log(1.0 - p_hat)))
        brier = float(np.mean((p_hat - lab_ev) ** 2))
        log_bf_hat = np.log(p_hat / (1.0 - p_hat)) - log_prior_odds
        # Clip exact log BF to [-15, 15] so saturated likelihood ratios don't explode RMSE artificially
        bf_rmse = float(np.sqrt(np.mean((np.clip(log_bf_hat, -15.0, 15.0) - np.clip(log_bf_exact, -15.0, 15.0)) ** 2)))
        acc = float(np.mean((p_hat >= 0.5).astype(np.int64) == lab_ev))

        # 10-bin Expected Calibration Error (ECE)
        edges = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for b in range(10):
            mask = (p_hat >= edges[b]) & (p_hat < edges[b + 1] if b < 9 else p_hat <= edges[b + 1])
            if np.any(mask):
                ece += (float(np.sum(mask)) / n_eval) * abs(float(np.mean(p_hat[mask])) - float(np.mean(lab_ev[mask])))

        # Marginal Bayes-Factor SBC: E[P(M1|y) - I(M=1)] = 0 with variance E[p(1-p)] / n_eval
        mean_pred = float(np.mean(p_hat))
        emp_rate = float(np.mean(lab_ev))
        diff = mean_pred - emp_rate
        se_sbc = math.sqrt(max(float(np.mean(p_hat * (1.0 - p_hat))) / max(n_eval, 1), 1e-12))
        z_sbc = abs(diff) / se_sbc
        p_sbc_marg = float(2.0 * norm.sf(z_sbc))

        # Conditional Bayes-Factor SBC (Hosmer-Lemeshow quintile calibration chi-square test):
        # checks calibration conditional on predicted probability bin, not only the global mean!
        q_edges = np.unique(np.quantile(p_hat, np.linspace(0.0, 1.0, 6)))
        hl_stat = 0.0
        hl_bins = 0
        if q_edges.size >= 3:
            for b in range(q_edges.size - 1):
                if b < q_edges.size - 2:
                    m_b = (p_hat >= q_edges[b]) & (p_hat < q_edges[b + 1])
                else:
                    m_b = (p_hat >= q_edges[b]) & (p_hat <= q_edges[b + 1])
                n_b = int(np.sum(m_b))
                if n_b >= 5:
                    p_b = float(np.mean(p_hat[m_b]))
                    var_b = max(float(np.sum(p_hat[m_b] * (1.0 - p_hat[m_b]))), 1e-6)
                    obs_b = float(np.sum(lab_ev[m_b]))
                    exp_b = float(np.sum(p_hat[m_b]))
                    hl_stat += ((obs_b - exp_b) ** 2) / var_b
                    hl_bins += 1
        p_sbc_cond = round(float(chi2.sf(hl_stat, df=hl_bins)), 6) if hl_bins >= 2 else None

        reports.append(
            ModelComparisonReport(
                task_id=task.task_id,
                method_id=method.method_id,
                n_train=int(n_train),
                n_eval=int(n_eval),
                seed=int(seed),
                log_loss=round(ll, 6),
                oracle_log_loss=round(oracle_ll, 6),
                brier_score=round(brier, 6),
                log_bf10_rmse=round(bf_rmse, 6),
                ece_10bin=round(float(ece), 6),
                accuracy=round(acc, 6),
                bf_sbc_mean_pred_m1=round(mean_pred, 6),
                bf_sbc_emp_rate_m1=round(emp_rate, 6),
                bf_sbc_abs_bias=round(abs(diff), 6),
                bf_sbc_z_score=round(float(z_sbc), 4),
                bf_sbc_marginal_p_value=round(p_sbc_marg, 6),
                bf_sbc_cond_chisq_p=p_sbc_cond,
                t_train_s=round(float(t_train), 6),
                t_infer_s=round(float(t_infer), 6),
            )
        )
    return reports


# ---------------------------------------------------------------------------
# 3. Non-Neural White-Box Controls for Track 3 & Track 5 (`LaplaceProposalControl`, `PriorSmcControl`)
# ---------------------------------------------------------------------------


class LaplaceProposalControl:
    """Classical non-neural white-box control: per-observation MAP + finite-diff Hessian Laplace Gaussian."""

    method_id = "laplace_proposal_control"
    capability: PosteriorCapability = "normalized_posterior"

    def __init__(self, *, maxiter: int = 80, fd_eps: float = 1e-4) -> None:
        self.maxiter = int(maxiter)
        self.fd_eps = float(fd_eps)

    def fit_from_bank(
        self, bank: SharedSimulationBank, rng: np.random.Generator
    ) -> tuple[dict[str, Any], int]:
        init_mean = np.mean(bank.thetas, axis=0)
        init_sd = np.maximum(np.std(bank.thetas, axis=0), 0.25)
        return {
            "init_mean": init_mean,
            "init_sd": init_sd,
            "budget_ledger": SimulationBudgetLedger(train=0),
        }, 0

    def train(
        self, family: GenerativeFamily, train_budget: int, rng: np.random.Generator
    ) -> tuple[dict[str, Any], int]:
        return {
            "init_mean": np.zeros(family.theta_dim, dtype=np.float64),
            "init_sd": np.ones(family.theta_dim, dtype=np.float64),
            "budget_ledger": SimulationBudgetLedger(train=0),
        }, 0

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        if oracle is None:
            raise ValueError("LaplaceProposalControl requires an evaluable ObservationOracle (has_log_density=True)")
        n_draws = int(infer_budget)
        d = family.theta_dim
        x0 = np.asarray(artifact.payload["init_mean"], dtype=np.float64).copy()
        grad_evals = 0

        def _neg_lp_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal grad_evals
            grad_evals += 1
            lp, g = oracle.logp_grad(x)
            if not math.isfinite(lp) or not np.all(np.isfinite(g)):
                return 1e12, np.zeros(d, dtype=np.float64)
            return -float(lp), -np.asarray(g, dtype=np.float64)

        res = minimize(_neg_lp_and_grad, x0, jac=True, method="BFGS", options={"maxiter": self.maxiter})
        mu = np.asarray(res.x, dtype=np.float64)
        # Central finite-difference negative Hessian from oracle gradients
        H = np.zeros((d, d), dtype=np.float64)
        eps = self.fd_eps
        for j in range(d):
            ej = np.zeros(d, dtype=np.float64)
            ej[j] = eps
            _, gp = _neg_lp_and_grad(mu + ej)
            _, gm = _neg_lp_and_grad(mu - ej)
            H[:, j] = (gp - gm) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        evals, evecs = np.linalg.eigh(H)
        evals = np.maximum(evals, 1e-3)
        cov = (evecs / evals[None, :]) @ evecs.T
        chol = np.linalg.cholesky(cov + 1e-8 * np.eye(d))
        draws = mu[None, :] + rng.standard_normal((n_draws, d)) @ chol.T
        ld = float(np.sum(np.log(np.diag(chol))))

        def _log_q(th: np.ndarray) -> float:
            diff = np.asarray(th, dtype=np.float64) - mu
            sol = np.linalg.solve(chol, diff)
            return float(-0.5 * (d * _LOG_2PI + float(np.dot(sol, sol))) - ld)

        return RepeatedInferenceOutput(
            draws=draws,
            log_weights=None,
            log_q_fn=_log_q,
        )


class PriorSmcControl:
    """Classical non-neural white-box control: prior-initialized adaptive tempered SMC using `oracle.log_joint`."""

    method_id = "prior_smc_control"
    capability: PosteriorCapability = "posterior_sampler"

    def __init__(self, *, n_particles: int = 256, max_stages: int = 20, mh_steps: int = 4) -> None:
        self.n_particles = int(n_particles)
        self.max_stages = int(max_stages)
        self.mh_steps = int(mh_steps)

    def fit_from_bank(
        self, bank: SharedSimulationBank, rng: np.random.Generator
    ) -> tuple[dict[str, Any], int]:
        return {"budget_ledger": SimulationBudgetLedger(train=0)}, 0

    def train(
        self, family: GenerativeFamily, train_budget: int, rng: np.random.Generator
    ) -> tuple[dict[str, Any], int]:
        return {"budget_ledger": SimulationBudgetLedger(train=0)}, 0

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        if oracle is None:
            raise ValueError("PriorSmcControl requires an evaluable ObservationOracle (has_log_density=True)")
        if family.prior_log_density is None:
            raise ValueError(
                f"PriorSmcControl requires family.prior_log_density on {family.family_id!r} "
                f"to separate log_likelihood = log_joint - log_prior cleanly without double-counting the prior"
            )
        n_draws = int(infer_budget)
        n_p = max(self.n_particles, n_draws)
        d = family.theta_dim
        pts = family.sample_prior(n_p, rng)
        oracle_evals = n_p

        def _log_prior_vec(x: np.ndarray) -> np.ndarray:
            assert family.prior_log_density is not None
            return np.array([float(family.prior_log_density(row)) for row in x], dtype=np.float64)

        lp_joint = np.asarray(oracle.log_joint(pts), dtype=np.float64)
        lp_prior = _log_prior_vec(pts)
        ll = np.where(np.isfinite(lp_joint) & np.isfinite(lp_prior), lp_joint - lp_prior, -1e12)
        beta = 0.0
        target_ess = 0.60 * n_p

        for _ in range(self.max_stages):
            if beta >= 1.0 - 1e-12:
                break
            rem = 1.0 - beta

            def _ess(delta: float) -> tuple[np.ndarray, float]:
                lw = delta * ll
                w = np.exp(lw - float(logsumexp(lw)))
                w /= np.sum(w)
                return w, 1.0 / float(np.sum(w * w))

            w_full, ess_full = _ess(rem)
            if ess_full >= target_ess:
                w, next_beta = w_full, 1.0
            else:
                lo_l, hi_l = math.log(rem) - 25.0, math.log(rem)
                for _ in range(18):
                    mid = 0.5 * (lo_l + hi_l)
                    if _ess(math.exp(mid))[1] >= target_ess:
                        lo_l = mid
                    else:
                        hi_l = mid
                delta = min(rem, math.exp(lo_l))
                w, _ = _ess(delta)
                next_beta = min(1.0, beta + delta)

            u0 = rng.random() / n_p
            idx = np.searchsorted(np.cumsum(w), u0 + np.arange(n_p) / n_p)
            idx = np.clip(idx, 0, n_p - 1)
            pts = pts[idx].copy()
            lp_prior = lp_prior[idx].copy()
            ll = ll[idx].copy()
            beta = next_beta

            cov = np.cov(pts, rowvar=False) + 1e-5 * np.eye(d) if d > 1 else np.array([[max(float(np.var(pts)), 1e-5)]])
            chol = np.linalg.cholesky(cov)
            scale = 2.38 / math.sqrt(max(d, 1))
            for _ in range(self.mh_steps):
                prop = pts + (rng.standard_normal(pts.shape) @ chol.T) * scale
                lp_j_p = np.asarray(oracle.log_joint(prop), dtype=np.float64)
                oracle_evals += n_p
                lp_pr_p = _log_prior_vec(prop)
                valid = np.isfinite(lp_j_p) & np.isfinite(lp_pr_p)
                ll_p = np.where(valid, lp_j_p - lp_pr_p, -np.inf)
                log_alpha = (lp_pr_p - lp_prior) + beta * (ll_p - ll)
                acc = valid & (np.log(rng.random(n_p)) < log_alpha)
                pts[acc] = prop[acc]
                lp_prior[acc] = lp_pr_p[acc]
                ll[acc] = ll_p[acc]

        if beta < 1.0 - 1e-6:
            raise RuntimeError(
                f"PriorSmcControl failed to reach beta=1.0 on {family.family_id!r} within "
                f"{self.max_stages} stages (stopped at beta={beta:.6f})"
            )

        sel = rng.choice(n_p, size=int(n_draws), replace=False) if int(n_draws) <= n_p else rng.choice(n_p, size=int(n_draws), replace=True)
        return RepeatedInferenceOutput(
            draws=pts[sel].copy(),
            log_weights=None,
            log_q_fn=None,
        )


# ---------------------------------------------------------------------------
# 4. Seven Independent Track Runners (Tracks 1..7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimulatorBackendSpec:
    """Explicit simulator backend declaration for Track 2 (`online_sim_to_posterior`)."""

    backend_kind: SimulatorBackendKind
    label: str
    simulate_batch_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None


@dataclass(frozen=True)
class Track2OnlineSimRow:
    track_id: str
    family_id: str
    method_id: str
    sim_backend: SimulatorBackendKind
    sim_label: str
    n_sim: int
    t_sim_s: float
    sim_throughput_per_s: float
    t_train_s: float
    t_infer_per_obs_s: float
    total_wall_with_sim_by_k: dict[str, float]
    energy_score: float
    budget_ledger: dict[str, int]
    hardware_profile: str


def run_track2_online_sim(
    sf: StructuredFamily,
    methods: Sequence[RepeatedMethod],
    backend: SimulatorBackendSpec,
    *,
    n_sim: int = 1000,
    n_eval: int = 24,
    n_draws: int = 256,
    seed: int = 20261231,
    k_grid: tuple[int, ...] = DEFAULT_K_GRID,
) -> list[Track2OnlineSimRow]:
    """Track 2: Metered end-to-end `T_sim + T_train + K * T_infer` across simulator backends.

    Requires an explicit `simulate_batch_fn` for non-NumPy backends (`jax_vmap`, `cpp_callback`,
    `num_native`) so mislabelled backends never silently time the default Python simulator, and
    times ONLY the simulator call (not prior sampling or bank post-processing).
    """
    if backend.backend_kind not in {"precomputed", "python_numpy"} and backend.simulate_batch_fn is None:
        raise ValueError(
            f"Track 2 backend {backend.backend_kind!r} requires an explicit simulate_batch_fn; "
            f"refusing to silently fall back to the default Python/NumPy simulator."
        )
    rng_sim = np.random.default_rng(seed)
    t_sim_s = 0.0
    if backend.backend_kind == "precomputed":
        bank = build_shared_simulation_bank(sf, n_sim, seed)
    elif backend.simulate_batch_fn is not None:
        thetas = _prism_freeze(sf.base.sample_prior(n_sim, rng_sim))
        t0 = time.perf_counter()
        raw_ys = np.asarray(backend.simulate_batch_fn(thetas, rng_sim), dtype=np.float64)
        t_sim_s = time.perf_counter() - t0
        if sf.obs_kind == "dense":
            ys_dense = _prism_freeze(raw_ys.reshape(n_sim, -1))
            ys_fixed = ys_dense
            ys_sets = None
        else:
            ys_3d = raw_ys.reshape(n_sim, -1, sf.item_dim)
            ys_dense = _prism_freeze(raw_ys.reshape(n_sim, -1))
            ys_sets = tuple(_prism_freeze(ys_3d[i]) for i in range(n_sim))
            ys_fixed = _prism_freeze(_prism_set_features(ys_sets)) if sf.variable_n_range else ys_dense
        bank = SharedSimulationBank(
            sf.family_id, sf.param_bounds, sf.obs_kind, sf.item_dim, thetas, ys_dense, ys_fixed, ys_sets
        )
    else:
        # Default `python_numpy` backend: time vectorized simulation strictly (excluding prior/feature prep)
        thetas = _prism_freeze(sf.base.sample_prior(n_sim, rng_sim))
        if sf.variable_n_range is not None and sf.simulate_set is not None:
            lo, hi = sf.variable_n_range
            ns = rng_sim.integers(lo, hi + 1, size=n_sim)
            t0 = time.perf_counter()
            rows = [sf.simulate_set(thetas[i], int(ns[i]), rng_sim) for i in range(n_sim)]
            t_sim_s = time.perf_counter() - t0
            ys_sets = tuple(_prism_freeze(r) for r in rows)
            width = max(len(r) for r in ys_sets)
            padded = np.full((n_sim, width, sf.item_dim), np.nan, dtype=np.float64)
            for i, r in enumerate(ys_sets):
                padded[i, : len(r)] = r
            ys_dense = _prism_freeze(padded)
            ys_fixed = _prism_freeze(_prism_set_features(ys_sets))
        else:
            t0 = time.perf_counter()
            raw_ys = np.asarray(sf.base.simulate(thetas, rng_sim), dtype=np.float64)
            t_sim_s = time.perf_counter() - t0
            ys_dense = _prism_freeze(raw_ys.reshape(n_sim, -1))
            ys_sets = None if sf.obs_kind == "dense" else tuple(_prism_freeze(ys_dense[i].reshape(-1, sf.item_dim)) for i in range(n_sim))
            ys_fixed = ys_dense
        bank = SharedSimulationBank(
            sf.family_id, sf.param_bounds, sf.obs_kind, sf.item_dim, thetas, ys_dense, ys_fixed, ys_sets
        )

    test_bank = build_shared_test_bank(sf, n_eval, n_draws, 0, seed + 17)
    _, rows = evaluate_frozen_banks(sf, methods, bank, [test_bank], n_draws, seed + 31)
    out: list[Track2OnlineSimRow] = []
    throughput = float(n_sim / max(t_sim_s, 1e-9)) if t_sim_s > 0.0 else math.inf
    for r in rows:
        t_inf_s = r.batch_infer_ms_per_obs / 1000.0
        wall_by_k = {
            str(k): round(t_sim_s + r.train_wall_s + r.t_jit_infer_s + k * t_inf_s, 6)
            for k in k_grid
        }
        out.append(
            Track2OnlineSimRow(
                track_id="track2_online_sim",
                family_id=sf.family_id,
                method_id=r.method_id,
                sim_backend=backend.backend_kind,
                sim_label=backend.label,
                n_sim=int(n_sim),
                t_sim_s=round(t_sim_s, 6),
                sim_throughput_per_s=round(throughput, 2) if math.isfinite(throughput) else -1.0,
                t_train_s=r.train_wall_s,
                t_infer_per_obs_s=round(t_inf_s, 6),
                total_wall_with_sim_by_k=wall_by_k,
                energy_score=r.mean_energy_score,
                budget_ledger=r.budget_ledger or {},
                hardware_profile=r.hardware_profile,
            )
        )
    return out


BreakevenRegime = Literal[
    "amortized_faster_above_k_star",
    "amortized_always_faster",
    "amortized_faster_below_k_star",
    "per_dataset_always_faster",
]


@dataclass(frozen=True)
class Track3BreakevenRow:
    track_id: str
    family_id: str
    amortized_method_id: str
    per_dataset_method_id: str
    k_star_wall: float | None  # exact K where T_train + T_jit + K * t_am == K * t_per_ds
    breakeven_regime: BreakevenRegime
    amortized_es: float
    per_dataset_es: float
    es_delta: float  # amortized_es - per_dataset_es (negative = amortized better)
    wall_by_k: dict[str, dict[str, float]]
    amortized_wins_wall_at_k: dict[str, bool]


def run_track3_breakeven(
    sf: StructuredFamily,
    amortized_methods: Sequence[RepeatedMethod],
    per_dataset_solver: RepeatedMethod,
    *,
    n_sim: int = 1000,
    n_eval: int = 16,
    n_draws: int = 256,
    seed: int = 20261231,
    k_grid: tuple[int, ...] = DEFAULT_K_GRID,
) -> list[Track3BreakevenRow]:
    """Track 3: Amortization break-even crossover `K*` & paired accuracy delta vs a per-dataset solver."""
    bank = build_shared_simulation_bank(sf, n_sim, seed)
    test_bank = build_shared_test_bank(sf, n_eval, n_draws, 0, seed + 19)
    _, all_rows = evaluate_frozen_banks(
        sf, [per_dataset_solver, *amortized_methods], bank, [test_bank], n_draws, seed + 41
    )
    ref_row = all_rows[0]
    ref_inf_s = ref_row.batch_infer_ms_per_obs / 1000.0
    out: list[Track3BreakevenRow] = []
    for row in all_rows[1:]:
        am_inf_s = row.batch_infer_ms_per_obs / 1000.0
        upfront = row.train_wall_s + row.t_jit_infer_s - (ref_row.train_wall_s + ref_row.t_jit_infer_s)
        per_obs_savings = ref_inf_s - am_inf_s
        if per_obs_savings > 1e-12:
            if upfront <= 0.0:
                k_star: float | None = 0.0
                regime: BreakevenRegime = "amortized_always_faster"
            else:
                k_star = upfront / per_obs_savings
                regime = "amortized_faster_above_k_star"
        elif per_obs_savings < -1e-12:
            if upfront < 0.0:
                k_star = upfront / per_obs_savings  # positive K below which amortized wins
                regime = "amortized_faster_below_k_star"
            else:
                k_star = None
                regime = "per_dataset_always_faster"
        else:
            k_star = 0.0 if upfront < 0.0 else None
            regime = "amortized_always_faster" if upfront < 0.0 else "per_dataset_always_faster"
        wall_by_k: dict[str, dict[str, float]] = {}
        wins_wall: dict[str, bool] = {}
        for k in k_grid:
            w_am = row.train_wall_s + row.t_jit_infer_s + k * am_inf_s
            w_pd = ref_row.train_wall_s + ref_row.t_jit_infer_s + k * ref_inf_s
            wall_by_k[str(k)] = {"amortized_s": round(w_am, 6), "per_dataset_s": round(w_pd, 6)}
            wins_wall[str(k)] = bool(w_am < w_pd)
        out.append(
            Track3BreakevenRow(
                track_id="track3_amortization_breakeven",
                family_id=sf.family_id,
                amortized_method_id=row.method_id,
                per_dataset_method_id=ref_row.method_id,
                k_star_wall=round(k_star, 3) if k_star is not None else None,
                breakeven_regime=regime,
                amortized_es=row.mean_energy_score,
                per_dataset_es=ref_row.mean_energy_score,
                es_delta=round(row.mean_energy_score - ref_row.mean_energy_score, 6),
                wall_by_k=wall_by_k,
                amortized_wins_wall_at_k=wins_wall,
            )
        )
    return out


class MeteredSequentialFamilyProxy:
    """Sandboxed simulator proxy for Track 4 sequential inference.

    Exposes ONLY prior sampling, metered `simulate` / `simulate_set`, and schema metadata —
    NEVER exposes `reference_posterior`, `make_oracle`, or the unwrapped `StructuredFamily`.
    Every simulator call is counted independently and reconciled fail-closed against the ledger.
    """

    def __init__(self, sf: StructuredFamily, *, max_sim_budget: int) -> None:
        self._sf = sf
        self._max_sim_budget = int(max_sim_budget)
        self.family_id = sf.family_id
        self.theta_dim = sf.theta_dim
        self.obs_dim = sf.obs_dim
        self.param_bounds = sf.param_bounds
        self.obs_kind = sf.obs_kind
        self.item_dim = sf.item_dim
        self.variable_n_range = sf.variable_n_range
        self.sim_calls: int = 0

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self._sf.base.sample_prior(int(n), rng)

    def prior_log_density(self, theta: np.ndarray) -> float | None:
        if self._sf.base.prior_log_density is None:
            return None
        return float(self._sf.base.prior_log_density(theta))

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        arr = np.asarray(theta, dtype=np.float64)
        count = 1 if arr.ndim == 1 else int(arr.shape[0])
        self.sim_calls += count
        if self.sim_calls > self._max_sim_budget:
            raise ValueError(
                f"Track 4 metered simulator budget exceeded on {self.family_id!r}: "
                f"{self.sim_calls} > {self._max_sim_budget}"
            )
        return self._sf.base.simulate(theta, rng)

    def simulate_set(self, theta: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        if self._sf.simulate_set is None:
            raise ValueError(f"family {self.family_id!r} does not define simulate_set")
        arr = np.asarray(theta, dtype=np.float64)
        count = 1 if arr.ndim == 1 else int(arr.shape[0])
        self.sim_calls += count
        if self.sim_calls > self._max_sim_budget:
            raise ValueError(
                f"Track 4 metered simulator budget exceeded on {self.family_id!r}: "
                f"{self.sim_calls} > {self._max_sim_budget}"
            )
        return self._sf.simulate_set(theta, int(n), rng)


class SequentialMethod(Protocol):
    method_id: str

    def infer_sequential(
        self,
        proxy: MeteredSequentialFamilyProxy,
        y_obs: np.ndarray,
        total_sim_budget: int,
        n_draws: int,
        rng: np.random.Generator,
    ) -> tuple[RepeatedInferenceOutput, SimulationBudgetLedger]: ...


@dataclass(frozen=True)
class Track4SequentialRow:
    track_id: str
    family_id: str
    method_id: str
    declared_budget: int
    total_sims_used: int
    metered_sim_calls: int
    low_fidelity_sims_used: int
    energy_score: float
    wall_s: float
    budget_ledger: dict[str, int | float]


def run_track4_focused_sequential(
    sf: StructuredFamily,
    method: SequentialMethod,
    *,
    total_sim_budget: int = 1000,
    n_obs: int = 5,
    n_draws: int = 256,
    seed: int = 20261231,
) -> Track4SequentialRow:
    """Track 4: Focused sequential (`K = 1`) evaluation with metered proxy & fail-closed ledger."""
    test_bank = build_shared_test_bank(sf, n_obs, n_draws, 0, seed)
    ess_list: list[float] = []
    tot_wall = 0.0
    tot_sims = 0
    tot_metered = 0
    tot_lf = 0
    last_ledger: dict[str, int | float] = {}
    for i in range(n_obs):
        y_i = _prism_freeze(test_bank.test_ys[i])
        proxy = MeteredSequentialFamilyProxy(sf, max_sim_budget=total_sim_budget)
        t0 = time.perf_counter()
        out, ledger = method.infer_sequential(proxy, y_i, total_sim_budget, n_draws, np.random.default_rng(seed + 100 + i))
        tot_wall += time.perf_counter() - t0
        if not math.isfinite(ledger.low_fidelity_cost_ratio) or ledger.low_fidelity_cost_ratio < 0.0:
            raise ValueError(
                f"Track 4 sequential ledger for {method.method_id!r} has invalid low_fidelity_cost_ratio "
                f"{ledger.low_fidelity_cost_ratio!r}"
            )
        if ledger.low_fidelity > 0 and ledger.low_fidelity_cost_ratio <= 0.0:
            raise ValueError(
                f"Track 4 sequential ledger for {method.method_id!r} declared {ledger.low_fidelity} "
                f"low_fidelity calls with non-positive cost ratio {ledger.low_fidelity_cost_ratio}"
            )
        if proxy.sim_calls > ledger.total_simulations:
            raise ValueError(
                f"Track 4 sequential ledger under-reporting for {method.method_id!r} on {sf.family_id!r}: "
                f"metered {proxy.sim_calls} simulator calls > declared {ledger.total_simulations}"
            )
        if proxy.sim_calls > total_sim_budget or ledger.effective_simulations > float(total_sim_budget) + 1e-9:
            raise ValueError(
                f"Track 4 sequential budget violation for {method.method_id!r} on {sf.family_id!r}: "
                f"metered={proxy.sim_calls}, effective={ledger.effective_simulations:.2f} > declared {total_sim_budget} ({ledger.to_dict()})"
            )
        tot_sims += ledger.total_simulations
        tot_metered += proxy.sim_calls
        tot_lf += ledger.low_fidelity
        last_ledger = ledger.to_dict()
        ess_list.append(weighted_energy_score(out.draws, test_bank.test_thetas[i], out.log_weights))
    return Track4SequentialRow(
        track_id="track4_focused_sequential",
        family_id=sf.family_id,
        method_id=method.method_id,
        declared_budget=int(total_sim_budget),
        total_sims_used=int(round(tot_sims / max(n_obs, 1))),
        metered_sim_calls=int(round(tot_metered / max(n_obs, 1))),
        low_fidelity_sims_used=int(round(tot_lf / max(n_obs, 1))),
        energy_score=round(float(np.mean(ess_list)), 6),
        wall_s=round(float(tot_wall / max(n_obs, 1)), 6),
        budget_ledger=last_ledger,
    )


@dataclass(frozen=True)
class HybridEscalationReport:
    """Track 5 E6 conditional escalation report for hybrid evaluable-target SBI+oracle methods."""

    track_id: str
    family_id: str
    method_id: str
    n_eval: int
    pre_escalation_es: float
    accepted_es: float | None
    escalated_es: float | None
    overall_es: float
    accepted_rate: float
    escalated_rate: float
    incorrectly_accepted_rate: float
    unnecessary_escalation_rate: float
    delta_es_tol: float
    oracle_evals_mean: float
    grad_evals_mean: float
    t_train_s: float
    t_infer_per_obs_s: float


def run_track5_hybrid_evaluable(
    sf: StructuredFamily,
    base_method: RepeatedMethod,
    *,
    n_sim: int = 1000,
    n_eval: int = 24,
    n_draws: int = 256,
    seed: int = 20261231,
    ess_accept_ratio: float = 0.25,
    delta_es_tol: float = 0.05,
    include_non_neural_controls: bool = True,
) -> dict[str, Any]:
    """Track 5: Hybrid Evaluable-Target evaluation with mandatory E6 conditional escalation metrics
    and non-neural white-box controls (`LaplaceProposalControl`, `PriorSmcControl`).

    Strictly fails closed if `sf.base.has_log_density` is False!
    """
    if not sf.base.has_log_density or sf.base.make_oracle is None:
        raise ValueError(
            f"Track 5 hybrid_evaluable_target requires an evaluable likelihood oracle; "
            f"family {sf.family_id!r} is strictly likelihood-free (arena={sf.base.arena!r})."
        )
    assert_normalized_posterior_eligible(base_method, action="Track 5 hybrid_evaluable_target")

    bank = build_shared_simulation_bank(sf, n_sim, seed)
    test_bank = build_shared_test_bank(sf, n_eval, n_draws, 0, seed + 23)

    # 1. Fit base amortized model once on the frozen bank using standard prism_eval wrapping
    wrapped_base = _prism_adapt(base_method, oracle=False)
    base_art = _prism_fit(wrapped_base, bank, seed + 5)
    t_train = float(base_art.train_wall_seconds or 0.0)

    polisher = OraclePolishedMethodWrapper(wrapped_base, param_bounds=sf.param_bounds)
    polish_art = FrozenArtifact(
        method_id=polisher.method_id,
        family_id=sf.family_id,
        provenance="trained_under_meter",
        train_wall_seconds=t_train,
        train_simulations=base_art.train_simulations,
        payload=base_art.payload,
    )

    pre_es_all: list[float] = []
    post_es_all: list[float] = []
    overall_es_all: list[float] = []
    accepted_es_list: list[float] = []
    escalated_es_list: list[float] = []
    incorr_acc = 0
    unnec_esc = 0
    n_acc = 0
    n_esc = 0
    oracle_evals_list: list[float] = []
    grad_evals_list: list[float] = []

    def _wrap_counting_oracle(raw_oracle: ObservationOracle) -> tuple[ObservationOracle, dict[str, int]]:
        counts = {"log_joint": 0, "grad": 0}

        def _lp_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            counts["grad"] += 1
            return raw_oracle.logp_grad(th)

        def _log_joint(ths: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(ths, dtype=np.float64))
            counts["log_joint"] += int(arr.shape[0])
            return raw_oracle.log_joint(ths)

        def _grad_batch(ths: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(ths, dtype=np.float64))
            counts["grad"] += int(arr.shape[0])
            assert raw_oracle.gradient_batch is not None
            return raw_oracle.gradient_batch(ths)

        wrapped = ObservationOracle(
            dim=raw_oracle.dim,
            logp_grad=_lp_grad,
            log_joint=_log_joint,
            gradient_batch=_grad_batch if raw_oracle.gradient_batch is not None else None,
        )
        return wrapped, counts

    t_inf_total = 0.0
    for i in range(n_eval):
        y_i = test_bank.test_ys[i]
        th_i = test_bank.test_thetas[i]
        raw_oracle_i = sf.base.make_oracle(np.asarray(y_i, dtype=np.float64).reshape(-1))
        r_i = np.random.default_rng(seed + 500 + i)

        # Time ONLY base inference + IS escalation gate (excluding ES scoring and unexecuted polish!)
        t_bg0 = time.perf_counter()
        pre_out = wrapped_base.infer(base_art, sf.base, y_i, None, n_draws, r_i)

        # Fail-closed IS ESS gate on pre-escalation proposal: ANY non-finite log_q (NaN, +inf, -inf)
        # or zero finite log_p forces ess_ratio = 0.0 (100% escalation)!
        ess_ratio = 0.0
        gate_evals = 0
        if pre_out.log_q_fn is not None and pre_out.draws is not None and pre_out.draws.shape[0] > 0:
            log_q = np.array([float(pre_out.log_q_fn(row)) for row in pre_out.draws], dtype=np.float64)
            log_p = np.asarray(raw_oracle_i.log_joint(pre_out.draws), dtype=np.float64)
            gate_evals += int(pre_out.draws.shape[0])
            if np.all(np.isfinite(log_q)):
                finite_mask = np.isfinite(log_p)
                if np.any(finite_mask):
                    lw_f = log_p[finite_mask] - log_q[finite_mask]
                    w_f = np.exp(lw_f - float(logsumexp(lw_f)))
                    w_f /= float(np.sum(w_f))
                    ess = 1.0 / max(float(np.sum(w_f * w_f)), 1e-12)
                    ess_ratio = float(ess / pre_out.draws.shape[0])
        t_base_gate = time.perf_counter() - t_bg0

        # Compute counterfactual polished draws with a metered counting oracle (timed separately!).
        # If the proposal's log_q is invalid/degenerate for IS polishing, escalate to oracle-only PriorSmcControl.
        counted_oracle, counts = _wrap_counting_oracle(raw_oracle_i)
        t_p0 = time.perf_counter()
        try:
            post_out = polisher.infer(
                polish_art, sf.base, y_i, counted_oracle, n_draws, np.random.default_rng(seed + 900 + i)
            )
        except ValueError:
            smc_fallback = PriorSmcControl(n_particles=max(128, n_draws))
            post_out = smc_fallback.infer(
                polish_art, sf.base, y_i, counted_oracle, n_draws, np.random.default_rng(seed + 900 + i)
            )
        t_polish = time.perf_counter() - t_p0
        post_o = float(counts["log_joint"])
        post_g = float(counts["grad"])

        es_pre = weighted_energy_score(pre_out.draws, th_i, pre_out.log_weights)
        es_post = weighted_energy_score(post_out.draws, th_i, post_out.log_weights)
        pre_es_all.append(es_pre)
        post_es_all.append(es_post)

        escalated = ess_ratio < ess_accept_ratio
        if escalated:
            t_inf_total += t_base_gate + t_polish
            n_esc += 1
            escalated_es_list.append(es_post)
            overall_es_all.append(es_post)
            oracle_evals_list.append(gate_evals + post_o)
            grad_evals_list.append(post_g)
            if (es_pre - es_post) <= delta_es_tol:
                unnec_esc += 1
        else:
            t_inf_total += t_base_gate
            n_acc += 1
            accepted_es_list.append(es_pre)
            overall_es_all.append(es_pre)
            oracle_evals_list.append(float(gate_evals))
            grad_evals_list.append(0.0)
            if (es_pre - es_post) > delta_es_tol:
                incorr_acc += 1
    t_inf = t_inf_total / max(n_eval, 1)

    escalation = HybridEscalationReport(
        track_id="track5_hybrid_evaluable",
        family_id=sf.family_id,
        method_id=f"{base_method.method_id}+e6_hybrid",
        n_eval=int(n_eval),
        pre_escalation_es=round(float(np.mean(pre_es_all)), 6),
        accepted_es=round(float(np.mean(accepted_es_list)), 6) if accepted_es_list else None,
        escalated_es=round(float(np.mean(escalated_es_list)), 6) if escalated_es_list else None,
        overall_es=round(float(np.mean(overall_es_all)), 6),
        accepted_rate=round(n_acc / max(n_eval, 1), 6),
        escalated_rate=round(n_esc / max(n_eval, 1), 6),
        incorrectly_accepted_rate=round(incorr_acc / max(n_acc, 1), 6) if n_acc > 0 else 0.0,
        unnecessary_escalation_rate=round(unnec_esc / max(n_esc, 1), 6) if n_esc > 0 else 0.0,
        delta_es_tol=float(delta_es_tol),
        oracle_evals_mean=round(float(np.mean(oracle_evals_list)), 2),
        grad_evals_mean=round(float(np.mean(grad_evals_list)), 2),
        t_train_s=round(float(t_train), 6),
        t_infer_per_obs_s=round(float(t_inf), 6),
    )

    controls: list[PrismExtendedMethodMetrics] = []
    if include_non_neural_controls:
        _, controls = evaluate_frozen_banks(
            sf,
            [LaplaceProposalControl(), PriorSmcControl(n_particles=max(128, n_draws))],
            bank,
            [test_bank],
            n_draws,
            seed + 77,
        )
    return {
        "track_id": "track5_hybrid_evaluable",
        "escalation": escalation,
        "non_neural_controls": controls,
    }


@dataclass(frozen=True)
class Track6TelemetryReport:
    """Track 6 isolated-subprocess deployment telemetry (true per-method peak RSS + artifact roundtrip)."""

    track_id: str
    family_id: str
    method_id: str
    method_peak_rss_mb: float | None
    artifact_bytes: int
    cold_load_ms: float
    warm_infer_b1_ms: float
    roundtrip_verified: bool
    hardware_profile: str


def measure_track6_deployment_telemetry(
    family_id: str,
    method_id: str,
    *,
    n_sim: int = 256,
    n_draws: int = 128,
    seed: int = 20261231,
    cpu_threads: int = 1,
    timeout_s: float = 120.0,
) -> Track6TelemetryReport:
    """Track 6: Isolated two-process deployment telemetry.

    Process 1 fits the contender on the bank, runs reference B=1 inference, and serializes the
    artifact to disk (measuring true isolated training/inference `method_peak_rss_mb` via `wait4`).
    Process 2 starts completely cold with a fresh method instance, loads the serialized artifact,
    measures genuine `cold_load_ms` and `warm_infer_b1_ms`, and checks draw roundtrip parity
    (catching any hidden state left on the method instance outside the serialized artifact).
    """
    train_worker = """
import json, os, pickle, sys
import numpy as np
from apin_eval.sbi_contracts import pin_sbi_threads, resolve_hardware_profile
pin_sbi_threads(int(sys.argv[4]), set_xla=True, set_torch=False, enforce_affinity=True)
from apin_eval.prism_eval import build_prism_sbi_panel, build_prism_amortized_panel, build_shared_simulation_bank, build_shared_test_bank, _adapt, _fit
from apin_eval.sbi_tracks import make_discrete_xor_interaction_structured, make_nested_hierarchical_normal_structured
from apin_eval.sbi import AmortizedNPESolver, PriorOnlyNegativeControl
from apin_eval.contenders.prism_contender import PrismContender

fam_id, meth_id, n_sim, cpu_t, n_draws, seed, art_path, ref_path = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7], sys.argv[8]
)
all_fams = {f.family_id: f for f in (
    list(build_prism_sbi_panel(split="all"))
    + list(build_prism_amortized_panel())
    + [make_discrete_xor_interaction_structured(), make_nested_hierarchical_normal_structured()]
)}
sf = all_fams[fam_id]
methods = {
    "prior_only_control": PriorOnlyNegativeControl(),
    "amortized_npe": AmortizedNPESolver(),
    "prism": PrismContender(polish_with_oracle=False, cpu_cores_pinned=cpu_t),
}
m = _adapt(methods[meth_id], oracle=False)
bank = build_shared_simulation_bank(sf, n_sim, seed)
tb = build_shared_test_bank(sf, 2, n_draws, 0, seed + 1)
art = _fit(m, bank, seed + 2)
y0 = tb.test_ys[0]
out1 = m.infer(art, sf.base, y0, None, n_draws, np.random.default_rng(seed + 99))
with open(art_path, "wb") as fp:
    pickle.dump(art, fp)
np.savez(ref_path, y0=y0, draws=out1.draws)
hw = resolve_hardware_profile("cpu", cpu_cores_pinned=cpu_t)
print(json.dumps({"artifact_bytes": int(os.path.getsize(art_path)), "hardware_profile": hw}))
"""
    infer_worker = """
import json, pickle, sys, time
import numpy as np
from apin_eval.sbi_contracts import pin_sbi_threads
pin_sbi_threads(int(sys.argv[3]), set_xla=True, set_torch=False, enforce_affinity=True)
from apin_eval.prism_eval import build_prism_sbi_panel, build_prism_amortized_panel, _adapt
from apin_eval.sbi_tracks import make_discrete_xor_interaction_structured, make_nested_hierarchical_normal_structured
from apin_eval.sbi import AmortizedNPESolver, PriorOnlyNegativeControl
from apin_eval.contenders.prism_contender import PrismContender

fam_id, meth_id, cpu_t, n_draws, seed, art_path, ref_path = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7]
)
all_fams = {f.family_id: f for f in (
    list(build_prism_sbi_panel(split="all"))
    + list(build_prism_amortized_panel())
    + [make_discrete_xor_interaction_structured(), make_nested_hierarchical_normal_structured()]
)}
sf = all_fams[fam_id]
methods = {
    "prior_only_control": PriorOnlyNegativeControl(),
    "amortized_npe": AmortizedNPESolver(),
    "prism": PrismContender(polish_with_oracle=False, cpu_cores_pinned=cpu_t),
}
m_fresh = _adapt(methods[meth_id], oracle=False)
ref = np.load(ref_path)
y0, ref_draws = ref["y0"], ref["draws"]
t0 = time.perf_counter()
with open(art_path, "rb") as fp:
    art2 = pickle.load(fp)
cold_load_ms = (time.perf_counter() - t0) * 1000.0
t1 = time.perf_counter()
out2 = m_fresh.infer(art2, sf.base, y0, None, n_draws, np.random.default_rng(seed + 99))
warm_b1_ms = (time.perf_counter() - t1) * 1000.0
ok = bool(ref_draws.shape == out2.draws.shape and np.allclose(ref_draws, out2.draws, atol=1e-6, rtol=1e-5))
print(json.dumps({
    "cold_load_ms": round(cold_load_ms, 3),
    "warm_infer_b1_ms": round(warm_b1_ms, 3),
    "roundtrip_verified": ok,
}))
"""
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.TemporaryDirectory(prefix="apin_t6_") as tmpdir:
        art_path = str(Path(tmpdir) / "artifact.pkl")
        ref_path = str(Path(tmpdir) / "ref.npz")
        p1 = run_with_rusage(
            [
                sys.executable, "-c", train_worker,
                family_id, method_id, str(int(n_sim)), str(int(cpu_threads)),
                str(int(n_draws)), str(int(seed)), art_path, ref_path,
            ],
            env=env,
            timeout=timeout_s,
        )
        if p1.returncode != 0:
            raise RuntimeError(f"Track 6 train subprocess failed ({p1.returncode}): {p1.stderr.strip()}")
        d1 = json.loads(p1.stdout.strip().splitlines()[-1])

        p2 = run_with_rusage(
            [
                sys.executable, "-c", infer_worker,
                family_id, method_id, str(int(cpu_threads)),
                str(int(n_draws)), str(int(seed)), art_path, ref_path,
            ],
            env=env,
            timeout=timeout_s,
        )
        if p2.returncode != 0:
            raise RuntimeError(f"Track 6 cold-infer subprocess failed ({p2.returncode}): {p2.stderr.strip()}")
        d2 = json.loads(p2.stdout.strip().splitlines()[-1])

    rss_vals = [v for v in (p1.max_rss_mb, p2.max_rss_mb) if v is not None]
    peak_rss = max(rss_vals) if rss_vals else None
    return Track6TelemetryReport(
        track_id="track6_deployment_telemetry",
        family_id=family_id,
        method_id=method_id,
        method_peak_rss_mb=peak_rss,
        artifact_bytes=int(d1["artifact_bytes"]),
        cold_load_ms=float(d2["cold_load_ms"]),
        warm_infer_b1_ms=float(d2["warm_infer_b1_ms"]),
        roundtrip_verified=bool(d2["roundtrip_verified"]),
        hardware_profile=str(d1["hardware_profile"]),
    )


def _fixed_obs_features(bank: SharedSimulationBank, test_ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return matched fixed-width `(train_feats, test_feats)` for both dense and variable-N/nested_set banks."""
    if bank.variable_n or bank.obs_kind in {"exchangeable_set", "nested_set"} and test_ys.ndim == 3:
        train_f = np.asarray(bank.ys_fixed, dtype=np.float64)
        test_rows = [np.asarray(test_ys[i], dtype=np.float64) for i in range(test_ys.shape[0])]
        test_f = _prism_set_features(test_rows)
        if train_f.shape[1] != test_f.shape[1] and bank.ys_sets is not None:
            train_f = _prism_set_features(bank.ys_sets)
        return train_f, test_f
    train_f = np.asarray(bank.ys_dense, dtype=np.float64).reshape(bank.n_sim, -1)
    test_f = np.asarray(test_ys, dtype=np.float64).reshape(test_ys.shape[0], -1)
    return train_f, test_f


def run_track7_calibration_shift_ood_mc(
    sf: StructuredFamily,
    methods: Sequence[RepeatedMethod],
    *,
    n_sim: int = 500,
    n_eval: int = 24,
    n_draws: int = 128,
    seed: int = 20261231,
    include_model_comparison: bool = True,
) -> dict[str, Any]:
    """Track 7: Calibration (TARP, y-dep TARP, Modrák SBC, joint cred90) + leak-free Shift/OOD AUROC + Track E MC.

    Zero OOD label leakage:
      - Custom `method.ood_scores(artifact, ys_readonly)` receives ONLY frozen `test_ys` (never
        `SharedTestBank` / `scenario` / `test_thetas` / `ref_posteriors`) and reuses the exact
        already-fitted artifact (no refit).
      - Native `RepeatedInferenceOutput.ood_score` is read directly when emitted.
      - Methods without an OOD detector receive `ood_auroc=None, ood_score_source="none"` (never
        credited with the bank z-norm baseline, which is reported separately under
        `"bank_znorm_ood_baseline"`).
    """
    bank = build_shared_simulation_bank(sf, n_sim, seed)
    id_bank = build_shared_test_bank(sf, n_eval, n_draws, 0, seed + 11)
    rob_list = build_robustness_test_banks(sf, n_eval, n_draws, 0, seed + 13)
    rob_banks = {tb.scenario: tb for tb in rob_list}

    # Fit each method ONCE inside evaluate_frozen_banks and capture BOTH the exact artifact AND
    # the exact evaluated per-observation native `ood_score`s (zero refit, zero inference rerun!).
    captured_arts: dict[str, FrozenArtifact] = {}
    captured_ood: dict[tuple[str, str], list[float | None]] = {}
    _, all_rows = evaluate_frozen_banks(
        sf,
        methods,
        bank,
        [id_bank, *rob_list],
        n_draws,
        seed + 17,
        artifacts_out=captured_arts,
        ood_scores_out=captured_ood,
    )
    id_rows = [r for r in all_rows if r.scenario == "in_distribution"]
    rob_rows: dict[str, list[PrismExtendedMethodMetrics]] = {
        scen_name: [r for r in all_rows if r.scenario == scen_name] for scen_name in rob_banks
    }

    ood_metrics: dict[str, Any] = {}
    bank_znorm_baseline: dict[str, float] | None = None
    if "contamination" in rob_banks:
        id_by_m = {r.method_id: r for r in id_rows}
        ood_by_m = {r.method_id: r for r in rob_rows["contamination"]}
        tr_f, id_f = _fixed_obs_features(bank, id_bank.test_ys)
        _, ood_f = _fixed_obs_features(bank, rob_banks["contamination"].test_ys)
        y_bank_mu = np.mean(tr_f, axis=0)
        y_bank_sd = np.where(np.std(tr_f, axis=0) > 1e-6, np.std(tr_f, axis=0), 1.0)
        bank_z_id = np.linalg.norm((id_f - y_bank_mu) / y_bank_sd, axis=1)
        bank_z_ood = np.linalg.norm((ood_f - y_bank_mu) / y_bank_sd, axis=1)
        base_rep = compute_ood_detection_metrics(bank_z_id, bank_z_ood)
        bank_znorm_baseline = {
            "ood_auroc": round(base_rep.auroc, 6),
            "ood_auprc": round(base_rep.auprc, 6),
        }

        ys_id_ro = _prism_freeze(id_bank.test_ys)
        ys_ood_ro = _prism_freeze(rob_banks["contamination"].test_ys)

        for method in methods:
            m_id = method.method_id
            r_id, r_ood = id_by_m[m_id], ood_by_m[m_id]
            adapted = _prism_adapt(method, oracle=False)
            art = captured_arts[m_id]
            s_id: np.ndarray | None = None
            s_ood: np.ndarray | None = None
            source = "none"
            if hasattr(method, "ood_scores"):
                # Pass ONLY frozen observation array — never SharedTestBank or scenario metadata!
                s_id = np.asarray(method.ood_scores(art, ys_id_ro), dtype=np.float64).reshape(-1)
                s_ood = np.asarray(method.ood_scores(art, ys_ood_ro), dtype=np.float64).reshape(-1)
                source = "method_ood_scores_hook"
            else:
                # Use the EXACT per-observation native `ood_score`s captured during evaluation (no rerun!)
                raw_id = captured_ood.get((m_id, "in_distribution"), [])
                raw_ood = captured_ood.get((m_id, "contamination"), [])
                vals_id = [v for v in raw_id if v is not None]
                vals_ood = [v for v in raw_ood if v is not None]
                if len(vals_id) == len(ys_id_ro) and len(vals_ood) == len(ys_ood_ro) and len(vals_id) > 0:
                    s_id = np.asarray(vals_id, dtype=np.float64)
                    s_ood = np.asarray(vals_ood, dtype=np.float64)
                    source = "method_native_ood_score"

            if s_id is not None and s_ood is not None:
                ood_rep = compute_ood_detection_metrics(s_id, s_ood)
                auroc_v: float | None = round(ood_rep.auroc, 6)
                auprc_v: float | None = round(ood_rep.auprc, 6)
            else:
                auroc_v = None
                auprc_v = None
            ood_metrics[m_id] = {
                "id_es": r_id.mean_energy_score,
                "ood_es": r_ood.mean_energy_score,
                "ood_es_inflation": round(r_ood.mean_energy_score - r_id.mean_energy_score, 6),
                "ood_score_source": source,
                "ood_auroc": auroc_v,
                "ood_auprc": auprc_v,
                "id_tarp_ks_p": r_id.tarp_ks_p,
                "id_tarp_y_dep_ks_p": r_id.tarp_y_dep_ks_p,
                "id_sbc_bh_min_p": r_id.sbc_bh_min_p,
            }

    mc_reports: list[ModelComparisonReport] = []
    if include_model_comparison:
        mc_methods: list[ModelComparisonMethod] = [PriorModelControl(), SummaryLogisticModelClassifier()]
        for task in (make_mc_gauss_vs_student_t(), make_mc_ar1_vs_ar2()):
            mc_reports.extend(evaluate_model_comparison_task(task, mc_methods, n_train=600, n_eval=200, seed=seed))

    return {
        "track_id": "track7_calibration_shift_ood_mc",
        "family_id": sf.family_id,
        "in_distribution": id_rows,
        "robustness": rob_rows,
        "ood_summary": ood_metrics,
        "bank_znorm_ood_baseline": bank_znorm_baseline,
        "model_comparison": mc_reports,
    }


# ---------------------------------------------------------------------------
# 5. Five-Stage Compute Funnel (`--stage 1..5`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FunnelStageSpec:
    """Explicit compute-funnel stage configuration (prevents brute-force 9,000-fit explosions)."""

    stage: int
    name: str
    evidence_tier: EvidenceTier
    families: tuple[StructuredFamily, ...]
    budgets: tuple[int, ...]
    n_eval: int
    n_draws: int
    n_ref_cases: int
    seeds: int
    include_model_comparison: bool
    description: str


def build_funnel_stage(stage: int) -> FunnelStageSpec:
    """Return the locked 5-stage compute-funnel specification (`stage in {1, 2, 3, 4, 5}`)."""
    dev_by_id = {sf.family_id: sf for sf in build_prism_sbi_panel(split="dev")}
    xor_task = make_discrete_xor_interaction_structured()
    nested_task = make_nested_hierarchical_normal_structured()

    if stage == 1:
        fams = (
            dev_by_id["ddm_varn"],
            dev_by_id["slcp"],
            dev_by_id["slcp_distractors"],
            dev_by_id["bernoulli_glm_raw"],
            xor_task,
        )
        return FunnelStageSpec(
            stage=1,
            name="stage1_fast_dev",
            evidence_tier="fast_dev",
            families=fams,
            budgets=(1000, 5000, 20000),
            n_eval=32,
            n_draws=256,
            n_ref_cases=8,
            seeds=1,
            include_model_comparison=False,
            description="5 diagnostic tasks targeting real Lighthouse gaps + #72 discrete-XOR.",
        )
    if stage == 2:
        fams = (*build_prism_sbi_panel(split="dev"), xor_task, *build_prism_amortized_panel())
        return FunnelStageSpec(
            stage=2,
            name="stage2_dev_regression",
            evidence_tier="dev_regression",
            families=fams,
            budgets=(1000, 5000, 20000),
            n_eval=40,
            n_draws=256,
            n_ref_cases=10,
            seeds=2,
            include_model_comparison=False,
            description="Full dev Lighthouse regression board (explicitly labeled dev_regression evidence).",
        )
    if stage == 3:
        fams = tuple(build_prism_sbi_panel(split="holdout"))
        return FunnelStageSpec(
            stage=3,
            name="stage3_sealed_promotion",
            evidence_tier="sealed_promotion",
            families=fams,
            budgets=(1000, 5000, 20000),
            n_eval=40,
            n_draws=512,
            n_ref_cases=10,
            seeds=3,
            include_model_comparison=False,
            description="Sealed holdout families for promotion gating with paired task-clustered CIs.",
        )
    if stage == 4:
        fams = (
            nested_task,
            *build_prism_frontier_sbi_families(),
            *build_prism_frontier_amortized_families(),
        )
        return FunnelStageSpec(
            stage=4,
            name="stage4_scale_and_structure",
            evidence_tier="scale_stress",
            families=fams,
            budgets=(50000, 250000),
            n_eval=40,
            n_draws=512,
            n_ref_cases=10,
            seeds=2,
            include_model_comparison=True,
            description="Large-N (50k-250k), nested_set multilevel hierarchical (J, N_j), frontier & Track E MC.",
        )
    if stage == 5:
        fams = (
            *build_prism_sbi_panel(split="all"),
            xor_task,
            nested_task,
            *build_prism_amortized_panel(),
            *build_prism_frontier_sbi_families(),
            *build_prism_frontier_amortized_families(),
        )
        return FunnelStageSpec(
            stage=5,
            name="stage5_publication_campaign",
            evidence_tier="publication",
            families=fams,
            budgets=(1000, 5000, 20000, 50000),
            n_eval=60,
            n_draws=1000,
            n_ref_cases=15,
            seeds=5,
            include_model_comparison=True,
            description="Frozen publication campaign across all dev, holdout, nested_set, frontier, and Track E tasks.",
        )
    raise ValueError(f"stage must be in 1..5, got {stage!r}")


__all__ = [
    "ArbitraryConditioningMask",
    "ArbitraryConditioningMaskRow",
    "ArbitraryConditioningMethod",
    "ArbitraryConditioningReport",
    "ArbitraryConditioningTask",
    "BreakevenRegime",
    "CompositionalScalingSpec",
    "EvidenceTier",
    "FunnelStageSpec",
    "HybridEscalationReport",
    "LaplaceProposalControl",
    "MaskFamilyKind",
    "MeteredSequentialFamilyProxy",
    "ModelComparisonMethod",
    "ModelComparisonReport",
    "ModelComparisonTask",
    "PriorJointMarginalControl",
    "PriorModelControl",
    "PriorSmcControl",
    "SequentialMethod",
    "SimulatorBackendKind",
    "SimulatorBackendSpec",
    "SummaryLogisticModelClassifier",
    "Track2OnlineSimRow",
    "Track3BreakevenRow",
    "Track4SequentialRow",
    "Track6TelemetryReport",
    "build_arbitrary_conditioning_suite",
    "build_compositional_scaling_suite",
    "build_funnel_stage",
    "evaluate_arbitrary_conditioning_task",
    "evaluate_model_comparison_task",
    "exact_gaussian_conditional",
    "generate_canonical_masks",
    "simformer_tree_arbitrary_reference_with_diagnostics",
    "make_discrete_xor_interaction_structured",
    "make_mc_ar1_vs_ar2",
    "make_mc_gauss_vs_student_t",
    "make_mc_sir_vs_seir",
    "make_nested_hierarchical_normal_structured",
    "measure_track6_deployment_telemetry",
    "run_track2_online_sim",
    "run_track3_breakeven",
    "run_track4_focused_sequential",
    "run_track5_hybrid_evaluable",
    "run_track7_calibration_shift_ood_mc",
]
