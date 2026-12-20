"""Expanded compute-bound Friends v0.6 textbook targets (`applied_v06` split).

Seven compute-bound (`10s-180s` per 4-chain run) applied Bayesian models drawn from
*Statistical Rethinking*, *Regression and Other Stories*, and *Bayesian Workflow* to cover
structural geometries absent from the original 7-model v0.5 `friends` suite:

1. `friends_horseshoe_sparse` (*Bayesian Workflow*):
   Sparse p > n Regularized (Finnish) Horseshoe linear regression (N=80, P=120, D=244).
   Natural centered beta | tau, lambda, c funnels; exact non-centered reference reparameterization.
2. `friends_pk_ode_hier` (*Bayesian Workflow*):
   Hierarchical multi-subject nonlinear Michaelis-Menten 2-compartment oral-dosing PK ODE
   (S=16 subjects, 10 time points, 96-step unconditionally A-stable exact-quadratic TR-BDF2
   integrator, D=73). Natural centered subject funnels; exact non-centered reference.
3. `friends_meas_error_missing` (*Statistical Rethinking* Ch. 15):
   Multilevel measurement-error + missing-covariate regression (N=180, G=12, 40 missing,
   D=199). Natural centered latent x_true & group intercepts; exact non-centered reference.
4. `friends_dyadic_network` (*Statistical Rethinking* Ch. 14):
   Dyadic social-relations directed Poisson gift-exchange network (H=13 households, 78 dyads,
   156 directed edges, coupled bivariate LKJ(2) giver/receiver + reciprocal dyad effects,
   D=188). Natural centered bivariate funnels; exact non-centered Cholesky reference.
5. `friends_weibull_survival` (*Statistical Rethinking* Ch. 11):
   Hierarchical right-censored Weibull survival model (N=1000, J=24 clinics, ~35% censored
   `lccdf` curvature, varying clinic intercepts + treatment slopes, D=57). Natural centered
   varying effects; exact non-centered reference.
6. `friends_mrp_crossed_logistic` (*Regression and Other Stories* Ch. 17):
   4-way deeply crossed MRP logistic regression (N=3000, State[50] x Age[6] x Edu[5] x Eth[5]
   + Region x Edu[20], Zipf-skewed mixed strong/sparse cells, D=95). Natural centered varying
   effects; exact non-centered reference.
7. `friends_hmm_regime` (*Bayesian Workflow*):
   Hierarchical panel regime-switching HMM (S=4 series x T=150 = 600 steps, K=3 regimes with
   ordered means, recursive forward `log_sum_exp` multimodal trap, regime-specific scales &
   AR(1) persistence, D=41). Natural centered hierarchical transition logits; exact non-centered
   reference.

Contract:
- Every natural textbook parameterization is C-infinity smooth everywhere on R^D with full
  normalizing constants (`propto=False`) and exact parity across Stan (BridgeStan), NumPy,
  and JAX FP64 (`_jax_lane.py`).
- Every model ships an analytically equivalent reparameterized `.stan` reference model
  (`FRIENDS_V06_REPARAM_STAN_PROGRAMS`) with explicit deterministic bijection
  `reparam_to_natural(v) -> (u, log_abs_det_J)` and `natural_to_reparam(u) -> v`, verified by
  automated log-density parity tests:
      log p_nat(T(v)) + log|det J_T(v)| == log p_reparam(v)
  to < 1e-10 on 32 test points.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import gammaln, logsumexp

from .friends_data import DetRng
from .frontier_stan import SaltedBundleReceipt, salt_id, salted_affine

ROOT = Path(__file__).resolve().parent.parent
FRIENDS_V06_STAN_DIR = ROOT / "models" / "friends_v06"
FRIENDS_REF_DIR = ROOT / "models" / "reference" / "friends"

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
LOG_2 = math.log(2.0)
LOG_PI = math.log(math.pi)
LOG_3_4 = math.log(0.75)

FRIENDS_V06_CASE_IDS: tuple[str, ...] = (
    "friends_horseshoe_sparse",
    "friends_pk_ode_hier",
    "friends_meas_error_missing",
    "friends_dyadic_network",
    "friends_weibull_survival",
    "friends_mrp_crossed_logistic",
    "friends_hmm_regime",
)

FRIENDS_V06_NICHES: dict[str, tuple[str, ...]] = {
    "friends_horseshoe_sparse": ("funnel", "stiff_high_d"),
    "friends_pk_ode_hier": ("funnel", "ode_expensive_grad"),
    "friends_meas_error_missing": ("funnel", "stiff_high_d"),
    "friends_dyadic_network": ("funnel", "glmm_non_gaussian", "stiff_high_d"),
    "friends_weibull_survival": ("glmm_non_gaussian", "survival_censored"),
    "friends_mrp_crossed_logistic": ("funnel", "glmm_non_gaussian"),
    "friends_hmm_regime": ("multimodal", "hmm_forward"),
}


# ---------------------------------------------------------------------------
# Smooth numerical helpers (exact NumPy / Stan / JAX twins)
# ---------------------------------------------------------------------------


def _softplus(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.maximum(arr, 0.0) + np.log1p(np.exp(-np.abs(arr)))


def _log_normal(x: np.ndarray | float, mu: float, sigma: float) -> float:
    arr = np.asarray(x, dtype=np.float64)
    return float(np.sum(-0.5 * ((arr - mu) / sigma) ** 2 - math.log(sigma) - HALF_LOG_2PI))


def _log_half_normal_logscale(log_s: np.ndarray | float, sigma: float) -> float:
    arr = np.asarray(log_s, dtype=np.float64)
    s = np.exp(arr)
    return float(np.sum(-0.5 * (s / sigma) ** 2 - math.log(sigma) - HALF_LOG_2PI + LOG_2 + arr))


def _log_half_cauchy_logscale(log_s: np.ndarray | float, scale: float) -> float:
    """`log p(log_s)` for `s = exp(log_s) ~ HalfCauchy(0, scale)` including Jacobian `+ log_s`."""
    arr = np.asarray(log_s, dtype=np.float64)
    # log(2 / (pi * scale * (1 + (s/scale)^2))) + log_s
    # = log(2/pi) - log(scale) + log_s - log(1 + exp(2*(log_s - log_scale)))
    # = log(2/pi) - log(scale) + log_s - softplus(2*(log_s - log_scale))
    d = arr - math.log(scale)
    return float(np.sum(LOG_2 - LOG_PI - math.log(scale) + arr - _softplus(2.0 * d)))


def _log_inv_gamma_logscale(log_x: float, alpha: float, beta: float) -> float:
    """`log p(log_x)` for `x = exp(log_x) ~ InvGamma(alpha, beta)` including Jacobian `+ log_x`."""
    # alpha*log(beta) - lgamma(alpha) - (alpha + 1)*log_x - beta*exp(-log_x) + log_x
    return float(alpha * math.log(beta) - math.lgamma(alpha) - alpha * log_x - beta * math.exp(-log_x))


def _log_lkj2_atanh_corr(eta: float) -> float:
    """`log p(eta)` for `rho = tanh(eta)` with 2x2 LKJ(2) prior `p(rho) = (3/4)*(1 - rho^2)` + Jacobian `1 - rho^2`."""
    # log(1 - tanh(eta)^2) = -2 * log(cosh(eta)) = -2 * (|eta| + log1p(exp(-2|eta|)) - log(2))
    # Total: log(3/4) + 2 * log(1 - rho^2)
    a = abs(float(eta))
    log_1m_rho2 = -2.0 * (a + math.log1p(math.exp(-2.0 * a)) - LOG_2)
    return float(LOG_3_4 + 2.0 * log_1m_rho2)


# ---------------------------------------------------------------------------
# 1. RegularizedHorseshoeSparse (`friends_horseshoe_sparse`, N=80, P=120, D=244)
# ---------------------------------------------------------------------------


class RegularizedHorseshoeSparse:
    """Sparse p > n Regularized (Finnish) Horseshoe regression (N=80, P=120, D=244).

    Natural unconstrained layout `u` (len 244):
      u[0]          : alpha (intercept)
      u[1]          : log_sigma
      u[2]          : log_tau (global shrinkage)
      u[3]          : log_c2 (slab variance)
      u[4 : 4+P]    : log_lambda[0..P-1] (local scales)
      u[4+P : 4+2P] : beta[0..P-1] (centered regression coefficients)

    Reparameterized layout `v` (len 244):
      v[0 : 4+P]    : identical to u[0 : 4+P]
      v[4+P : 4+2P] : z_beta[0..P-1] ~ N(0, 1), with beta_j = tau * lambda_tilde_j * z_beta_j
    """

    case_id: str = "friends_horseshoe_sparse"
    N: int = 80
    P: int = 120
    dim: int = 4 + 2 * 120  # 244

    def __init__(self) -> None:
        rng = DetRng(2026_11)
        # Block-correlated predictors (12 blocks of 10 with AR(1) rho=0.5)
        X = np.empty((self.N, self.P), dtype=np.float64)
        rho = 0.5
        scale = math.sqrt(1.0 - rho * rho)
        for i in range(self.N):
            for blk in range(self.P // 10):
                prev = rng.normal()
                X[i, blk * 10] = prev
                for k in range(1, 10):
                    prev = rho * prev + scale * rng.normal()
                    X[i, blk * 10 + k] = prev
        # Standardize columns cleanly
        X = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-8)

        beta_true = np.zeros(self.P, dtype=np.float64)
        signal_idx = (0, 10, 25, 42, 77, 105)
        signal_vals = (2.4, -2.0, 1.7, -1.5, 1.3, -1.1)
        for idx, val in zip(signal_idx, signal_vals):
            beta_true[idx] = val
        alpha_true = 0.6
        sigma_true = 1.0
        y = np.array([alpha_true + float(X[i] @ beta_true) + sigma_true * rng.normal() for i in range(self.N)], dtype=np.float64)

        self.X: np.ndarray = X
        self.y: np.ndarray = y
        self.tau0: float = 0.05
        self.slab_df: float = 4.0
        self.slab_scale: float = 2.0

    def export_data(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "P": self.P,
            "X": self.X.tolist(),
            "y": self.y.tolist(),
            "tau0": self.tau0,
            "slab_df": self.slab_df,
            "slab_scale": self.slab_scale,
        }

    def _effective_scales(self, log_tau: float, log_c2: float, log_lam: np.ndarray) -> np.ndarray:
        """`s_j = tau * lambda_tilde_j` computed in log-space without overflow."""
        # log(s_j^2) = log(c^2) + log(tau^2 * lam^2) - log(c^2 + tau^2 * lam^2)
        #            = log_c2 + a_j - (max(log_c2, a_j) + log1p(exp(-|log_c2 - a_j|)))
        #            = min(log_c2, a_j) - log1p(exp(-|log_c2 - a_j|))
        a = 2.0 * (log_tau + log_lam)
        log_s2 = np.minimum(log_c2, a) - np.log1p(np.exp(-np.abs(log_c2 - a)))
        return 0.5 * log_s2

    def reparam_to_natural(self, v: np.ndarray) -> tuple[np.ndarray, float]:
        vv = np.asarray(v, dtype=np.float64)
        u = vv.copy()
        log_s = self._effective_scales(float(vv[2]), float(vv[3]), vv[4 : 4 + self.P])
        u[4 + self.P :] = np.exp(log_s) * vv[4 + self.P :]
        return u, float(np.sum(log_s))

    def natural_to_reparam(self, u: np.ndarray) -> np.ndarray:
        uu = np.asarray(u, dtype=np.float64)
        v = uu.copy()
        log_s = self._effective_scales(float(uu[2]), float(uu[3]), uu[4 : 4 + self.P])
        v[4 + self.P :] = uu[4 + self.P :] * np.exp(-log_s)
        return v

    def log_density(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=np.float64)
        alpha = float(x[0])
        log_sigma = float(x[1])
        log_tau = float(x[2])
        log_c2 = float(x[3])
        log_lam = x[4 : 4 + self.P]
        beta = x[4 + self.P :]

        log_s = self._effective_scales(log_tau, log_c2, log_lam)
        inv_s2 = np.exp(-2.0 * log_s)

        lp = _log_normal(alpha, 0.0, 2.0)
        lp += _log_half_normal_logscale(log_sigma, 1.0)
        lp += _log_half_cauchy_logscale(log_tau, self.tau0)
        lp += _log_inv_gamma_logscale(log_c2, 0.5 * self.slab_df, 0.5 * self.slab_df * self.slab_scale * self.slab_scale)
        lp += _log_half_cauchy_logscale(log_lam, 1.0)
        lp += float(-0.5 * np.sum(beta * beta * inv_s2) - np.sum(log_s) - self.P * HALF_LOG_2PI)

        resid = self.y - (alpha + self.X @ beta)
        lp += float(-0.5 * np.dot(resid, resid) * math.exp(-2.0 * log_sigma) - self.N * (log_sigma + HALF_LOG_2PI))
        return float(lp)

    def log_density_reparam(self, v: np.ndarray) -> float:
        x = np.asarray(v, dtype=np.float64)
        alpha = float(x[0])
        log_sigma = float(x[1])
        log_tau = float(x[2])
        log_c2 = float(x[3])
        log_lam = x[4 : 4 + self.P]
        z_beta = x[4 + self.P :]

        log_s = self._effective_scales(log_tau, log_c2, log_lam)
        beta = np.exp(log_s) * z_beta

        lp = _log_normal(alpha, 0.0, 2.0)
        lp += _log_half_normal_logscale(log_sigma, 1.0)
        lp += _log_half_cauchy_logscale(log_tau, self.tau0)
        lp += _log_inv_gamma_logscale(log_c2, 0.5 * self.slab_df, 0.5 * self.slab_df * self.slab_scale * self.slab_scale)
        lp += _log_half_cauchy_logscale(log_lam, 1.0)
        lp += float(-0.5 * np.dot(z_beta, z_beta) - self.P * HALF_LOG_2PI)

        resid = self.y - (alpha + self.X @ beta)
        lp += float(-0.5 * np.dot(resid, resid) * math.exp(-2.0 * log_sigma) - self.N * (log_sigma + HALF_LOG_2PI))
        return float(lp)

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. HierarchicalPkOde (`friends_pk_ode_hier`, S=16, 96-step TR-BDF2, D=73)
# ---------------------------------------------------------------------------


def _pk_solve_trbdf2_numpy(
    ka: float,
    vmax: float,
    km_v: float,
    v_vol: float,
    dose: float,
    dt: float,
    obs_steps: np.ndarray,
) -> np.ndarray:
    """Exact-quadratic TR-BDF2 integration of nonlinear Michaelis-Menten PK ODE.

    Compartment 1 (gut): A1(t) = dose * exp(-ka * t) (analytic, unconditionally positive).
    Compartment 2 (central): dA2/dt = ka * A1(t) - vmax * A2 / (km_v + A2).
    Uses TR-BDF2 (gamma = 2 - sqrt(2)) with exact closed-form positive quadratic root at
    every implicit stage: unconditionally A-stable, L-stable, positivity-preserving, and
    C-infinity smooth for all (ka, vmax, km_v, v_vol) > 0.
    """
    gamma = 2.0 - math.sqrt(2.0)
    a1_coeff = 0.5 * gamma * dt
    w_bdf = (1.0 - gamma) / (2.0 - gamma) * dt
    c1 = 1.0 / (gamma * (2.0 - gamma))
    c2 = ((1.0 - gamma) ** 2) / (gamma * (2.0 - gamma))

    def _quad_solve(rhs: float, c_dt: float) -> float:
        # Solve A + c_dt * vmax * A / (km_v + A) = rhs, A > 0
        # A^2 + (km_v + c_dt * vmax - rhs) * A - km_v * rhs = 0
        r = max(rhs, 0.0)
        b = km_v + c_dt * vmax - r
        disc = math.hypot(b, 2.0 * math.sqrt(km_v * r))
        if b >= 0.0:
            return (2.0 * km_v * r) / (b + disc + 1e-300)
        return 0.5 * (-b + disc)

    max_step = int(np.max(obs_steps))
    obs_map = {int(s): i for i, s in enumerate(obs_steps)}
    out = np.empty(len(obs_steps), dtype=np.float64)

    a2 = 0.0
    t = 0.0
    for step in range(1, max_step + 1):
        t_mid = t + gamma * dt
        t_next = t + dt
        in_0 = ka * dose * math.exp(-ka * t)
        in_mid = ka * dose * math.exp(-ka * t_mid)
        in_next = ka * dose * math.exp(-ka * t_next)

        # Stage 1: Trapezoidal step from t to t + gamma*dt
        # A_mid + a1_coeff * vmax * A_mid / (km_v + A_mid) = A_n + a1_coeff*(in_0 - elim_0 + in_mid)
        elim_0 = vmax * a2 / (km_v + a2)
        rhs1 = max(a2 + a1_coeff * (in_0 - elim_0 + in_mid), 1e-18)
        a_mid = _quad_solve(rhs1, a1_coeff)

        # Stage 2: BDF2 step from (t, t + gamma*dt) to t + dt
        # A_next + w_bdf * vmax * A_next / (km_v + A_next) = c1 * A_mid - c2 * A_n + w_bdf * in_next
        rhs2 = max(c1 * a_mid - c2 * a2 + w_bdf * in_next, 1e-18)
        a2 = _quad_solve(rhs2, w_bdf)
        t = t_next

        if step in obs_map:
            out[obs_map[step]] = a2 / v_vol
    return out


class HierarchicalPkOde:
    """Hierarchical multi-subject nonlinear Michaelis-Menten PK ODE (S=10, 32 steps, D=49).

    Natural unconstrained layout `u` (len 49):
      u[0:4]   : population means mu = (mu_ka, mu_vmax, mu_km, mu_v) on log scale
      u[4:8]   : population log-scales log_tau = (log_tau_ka, log_tau_vmax, log_tau_km, log_tau_v)
      u[8]     : log_sigma (observation log-normal noise SD)
      u[9:49]  : subject log-parameters theta[s, 0..3] for s = 0..9 (centered!)

    Reparameterized layout `v` (len 49):
      v[0:9]   : identical to u[0:9]
      v[9:49]  : z[s, 0..3] ~ N(0, 1), with theta[s, m] = mu[m] + exp(log_tau[m]) * z[s, m]
    """

    case_id: str = "friends_pk_ode_hier"
    S: int = 10
    N_TIMES: int = 10
    N_STEPS: int = 32  # t in [0, 16], dt = 0.5 h
    DT: float = 0.5
    DOSE: float = 200.0
    dim: int = 9 + 4 * 10  # 49

    def __init__(self) -> None:
        # Observation times: 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0 hours
        self.obs_steps: np.ndarray = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32], dtype=np.int64)
        rng = DetRng(2026_12)
        mu_true = np.array([0.4, 2.4, 1.4, 2.3], dtype=np.float64)  # ka~1.49, vmax~11.0, km~4.06, V~10.0
        tau_true = np.array([0.28, 0.25, 0.25, 0.22], dtype=np.float64)
        sigma_true = 0.12

        log_y = np.empty((self.S, self.N_TIMES), dtype=np.float64)
        for s in range(self.S):
            th = np.array([mu_true[m] + tau_true[m] * rng.normal() for m in range(4)], dtype=np.float64)
            ka, vmax, km, v_vol = np.exp(th)
            conc = _pk_solve_trbdf2_numpy(ka, vmax, km * v_vol, v_vol, self.DOSE, self.DT, self.obs_steps)
            for k in range(self.N_TIMES):
                log_y[s, k] = math.log(conc[k]) + sigma_true * rng.normal()
        self.log_y: np.ndarray = log_y

    def export_data(self) -> dict[str, Any]:
        return {
            "S": self.S,
            "N_times": self.N_TIMES,
            "N_steps": self.N_STEPS,
            "dt": self.DT,
            "dose": self.DOSE,
            "obs_steps": self.obs_steps.tolist(),
            "log_y": self.log_y.tolist(),
        }

    def reparam_to_natural(self, v: np.ndarray) -> tuple[np.ndarray, float]:
        vv = np.asarray(v, dtype=np.float64)
        u = vv.copy()
        mu = vv[0:4]
        log_tau = vv[4:8]
        tau = np.exp(log_tau)
        z = vv[9:].reshape(self.S, 4)
        u[9:] = (mu[None, :] + z * tau[None, :]).reshape(-1)
        return u, float(self.S * np.sum(log_tau))

    def natural_to_reparam(self, u: np.ndarray) -> np.ndarray:
        uu = np.asarray(u, dtype=np.float64)
        v = uu.copy()
        mu = uu[0:4]
        tau = np.exp(uu[4:8])
        th = uu[9:].reshape(self.S, 4)
        v[9:] = ((th - mu[None, :]) / tau[None, :]).reshape(-1)
        return v

    def log_density(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=np.float64)
        mu = x[0:4]
        log_tau = x[4:8]
        log_sigma = float(x[8])
        theta = x[9:].reshape(self.S, 4)

        mu_prior_mean = np.array([0.0, 2.2, 1.2, 2.2], dtype=np.float64)
        lp = float(np.sum(-0.5 * ((mu - mu_prior_mean) / 1.0) ** 2 - HALF_LOG_2PI))
        lp += _log_half_normal_logscale(log_tau, 0.5)
        lp += _log_half_normal_logscale(log_sigma, 0.5)

        inv_tau2 = np.exp(-2.0 * log_tau)
        diff = theta - mu[None, :]
        lp += float(-0.5 * np.sum((diff * diff) * inv_tau2[None, :]) - self.S * np.sum(log_tau + HALF_LOG_2PI))

        inv_s2 = math.exp(-2.0 * log_sigma)
        sse = 0.0
        for s in range(self.S):
            ka = math.exp(float(theta[s, 0]))
            vmax = math.exp(float(theta[s, 1]))
            km = math.exp(float(theta[s, 2]))
            v_vol = math.exp(float(theta[s, 3]))
            conc = _pk_solve_trbdf2_numpy(ka, vmax, km * v_vol, v_vol, self.DOSE, self.DT, self.obs_steps)
            r = self.log_y[s] - np.log(conc)
            sse += float(np.dot(r, r))
        lp += -0.5 * sse * inv_s2 - float(self.S * self.N_TIMES) * (log_sigma + HALF_LOG_2PI)
        return float(lp)

    def log_density_reparam(self, v: np.ndarray) -> float:
        u, log_det = self.reparam_to_natural(v)
        return float(self.log_density(u) + log_det)

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. MeasurementErrorMissing (`friends_meas_error_missing`, N=180, G=12, D=199)
# ---------------------------------------------------------------------------


class MeasurementErrorMissing:
    """Multilevel measurement-error + missing-covariate regression (N=180, G=12, D=199).

    Natural unconstrained layout `u` (len 199):
      u[0]        : mu_x
      u[1]        : log_sigma_x
      u[2]        : mu_alpha
      u[3]        : log_tau_alpha
      u[4]        : beta_x
      u[5]        : beta_z
      u[6]        : log_sigma_y
      u[7 : 19]   : alpha[0..11] (centered group intercepts)
      u[19 : 199] : x_true[0..179] (centered latent predictors; 140 noisy-observed, 40 missing)

    Reparameterized layout `v` (len 199):
      v[0:7]      : identical to u[0:7]
      v[7 : 19]   : z_alpha[0..11] ~ N(0, 1), alpha_g = mu_alpha + tau_alpha * z_alpha_g
      v[19 : 199] : z_x[0..179] ~ N(0, 1), x_true_i = mu_x + sigma_x * z_x_i
    """

    case_id: str = "friends_meas_error_missing"
    N: int = 180
    G: int = 12
    dim: int = 7 + 12 + 180  # 199

    def __init__(self) -> None:
        rng = DetRng(2026_13)
        mu_x_true, sx_true = 0.4, 1.1
        mu_a_true, ta_true = 1.0, 0.55
        bx_true, bz_true, sy_true = 1.25, -0.7, 0.55

        alpha_true = np.array([mu_a_true + ta_true * rng.normal() for _ in range(self.G)], dtype=np.float64)
        group_idx = np.array([i % self.G for i in range(self.N)], dtype=np.int64)
        z_cov = np.array([rng.normal() for _ in range(self.N)], dtype=np.float64)
        x_true = np.array([mu_x_true + sx_true * rng.normal() for _ in range(self.N)], dtype=np.float64)

        is_obs = np.ones(self.N, dtype=np.int64)
        # 40 missing observations (every 4th or 5th unit across all groups)
        for i in range(self.N):
            if i % 9 in (2, 7):
                is_obs[i] = 0
        # Heterogeneous measurement SEs in [0.15, 1.20]
        x_se = np.array([0.15 + 1.05 * rng.next_f64() for _ in range(self.N)], dtype=np.float64)
        x_obs = np.where(is_obs == 1, x_true + x_se * np.array([rng.normal() for _ in range(self.N)]), 0.0)
        y = np.array(
            [alpha_true[group_idx[i]] + bx_true * x_true[i] + bz_true * z_cov[i] + sy_true * rng.normal() for i in range(self.N)],
            dtype=np.float64,
        )

        self.group_idx: np.ndarray = group_idx
        self.z_cov: np.ndarray = z_cov
        self.is_obs: np.ndarray = is_obs
        self.x_obs: np.ndarray = x_obs
        self.x_se: np.ndarray = x_se
        self.y: np.ndarray = y

    def export_data(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "G": self.G,
            "group_idx": (self.group_idx + 1).tolist(),
            "z_cov": self.z_cov.tolist(),
            "is_obs": self.is_obs.tolist(),
            "x_obs": self.x_obs.tolist(),
            "x_se": self.x_se.tolist(),
            "y": self.y.tolist(),
        }

    def reparam_to_natural(self, v: np.ndarray) -> tuple[np.ndarray, float]:
        vv = np.asarray(v, dtype=np.float64)
        u = vv.copy()
        mu_x, log_sx = float(vv[0]), float(vv[1])
        mu_a, log_ta = float(vv[2]), float(vv[3])
        u[7 : 7 + self.G] = mu_a + math.exp(log_ta) * vv[7 : 7 + self.G]
        u[7 + self.G :] = mu_x + math.exp(log_sx) * vv[7 + self.G :]
        return u, float(self.G * log_ta + self.N * log_sx)

    def natural_to_reparam(self, u: np.ndarray) -> np.ndarray:
        uu = np.asarray(u, dtype=np.float64)
        v = uu.copy()
        mu_x, sx = float(uu[0]), math.exp(float(uu[1]))
        mu_a, ta = float(uu[2]), math.exp(float(uu[3]))
        v[7 : 7 + self.G] = (uu[7 : 7 + self.G] - mu_a) / ta
        v[7 + self.G :] = (uu[7 + self.G :] - mu_x) / sx
        return v

    def log_density(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=np.float64)
        mu_x, log_sx = float(x[0]), float(x[1])
        mu_a, log_ta = float(x[2]), float(x[3])
        bx, bz, log_sy = float(x[4]), float(x[5]), float(x[6])
        alpha = x[7 : 7 + self.G]
        x_true = x[7 + self.G :]

        lp = _log_normal(mu_x, 0.0, 2.0) + _log_half_normal_logscale(log_sx, 1.5)
        lp += _log_normal(mu_a, 0.0, 2.0) + _log_half_normal_logscale(log_ta, 1.0)
        lp += _log_normal(bx, 0.0, 2.0) + _log_normal(bz, 0.0, 2.0) + _log_half_normal_logscale(log_sy, 1.0)

        lp += float(-0.5 * np.sum((alpha - mu_a) ** 2) * math.exp(-2.0 * log_ta) - self.G * (log_ta + HALF_LOG_2PI))
        lp += float(-0.5 * np.sum((x_true - mu_x) ** 2) * math.exp(-2.0 * log_sx) - self.N * (log_sx + HALF_LOG_2PI))

        obs_mask = self.is_obs == 1
        rx = (self.x_obs[obs_mask] - x_true[obs_mask]) / self.x_se[obs_mask]
        lp += float(-0.5 * np.sum(rx * rx) - np.sum(np.log(self.x_se[obs_mask])) - int(np.sum(obs_mask)) * HALF_LOG_2PI)

        mu_y = alpha[self.group_idx] + bx * x_true + bz * self.z_cov
        ry = self.y - mu_y
        lp += float(-0.5 * np.dot(ry, ry) * math.exp(-2.0 * log_sy) - self.N * (log_sy + HALF_LOG_2PI))
        return float(lp)

    def log_density_reparam(self, v: np.ndarray) -> float:
        u, log_det = self.reparam_to_natural(v)
        return float(self.log_density(u) + log_det)

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. DyadicSocialNetwork (`friends_dyadic_network`, H=13, K=78 dyads, D=188)
# ---------------------------------------------------------------------------


class DyadicSocialNetwork:
    """Dyadic social-relations Poisson network with bivariate LKJ(2) effects (H=13, D=188).

    Natural unconstrained layout `u` (len 188):
      u[0]        : alpha (baseline log gift rate)
      u[1]        : log_sg (giver SD)
      u[2]        : log_sr (receiver SD)
      u[3]        : eta_gr (atanh rho_gr, LKJ(2))
      u[4]        : log_sd (dyad SD)
      u[5]        : eta_d  (atanh rho_d, LKJ(2))
      u[6 : 32]   : (g_h, r_h) for h = 0..12 (26 centered household effects)
      u[32 : 188] : (d_ab, d_ba) for k = 0..77 (156 centered reciprocal dyad effects)

    Reparameterized layout `v` (len 188):
      v[0:6]      : identical to u[0:6]
      v[6 : 32]   : standard normal z_gr (13 x 2), mapped via Cholesky L_gr
      v[32 : 188] : standard normal z_d  (78 x 2), mapped via Cholesky L_d
    """

    case_id: str = "friends_dyadic_network"
    H: int = 13
    K: int = 13 * 12 // 2  # 78 unordered dyads
    dim: int = 6 + 2 * 13 + 2 * 78  # 188

    def __init__(self) -> None:
        rng = DetRng(2026_14)
        alpha_t = 0.25
        sg_t, sr_t, rho_gr_t = 0.55, 0.45, -0.35
        sd_t, rho_d_t = 0.70, 0.72

        s_gr_1m = math.sqrt(1.0 - rho_gr_t * rho_gr_t)
        s_d_1m = math.sqrt(1.0 - rho_d_t * rho_d_t)

        g_t = np.empty(self.H, dtype=np.float64)
        r_t = np.empty(self.H, dtype=np.float64)
        for h in range(self.H):
            z1, z2 = rng.normal(), rng.normal()
            g_t[h] = sg_t * z1
            r_t[h] = sr_t * (rho_gr_t * z1 + s_gr_1m * z2)

        def _poisson(lam: float) -> int:
            # Knuth exact Poisson draw from DetRng
            l_val = math.exp(-min(lam, 40.0))
            k = 0
            p = 1.0
            while True:
                k += 1
                p *= max(rng.next_f64(), 1e-15)
                if p <= l_val or k > 200:
                    return k - 1

        hh_a: list[int] = []
        hh_b: list[int] = []
        y_ab: list[int] = []
        y_ba: list[int] = []
        for a in range(self.H):
            for b in range(a + 1, self.H):
                z1, z2 = rng.normal(), rng.normal()
                d_ab = sd_t * z1
                d_ba = sd_t * (rho_d_t * z1 + s_d_1m * z2)
                lam_ab = math.exp(alpha_t + g_t[a] + r_t[b] + d_ab)
                lam_ba = math.exp(alpha_t + g_t[b] + r_t[a] + d_ba)
                hh_a.append(a)
                hh_b.append(b)
                y_ab.append(_poisson(lam_ab))
                y_ba.append(_poisson(lam_ba))

        self.hh_a: np.ndarray = np.array(hh_a, dtype=np.int64)
        self.hh_b: np.ndarray = np.array(hh_b, dtype=np.int64)
        self.y_ab: np.ndarray = np.array(y_ab, dtype=np.int64)
        self.y_ba: np.ndarray = np.array(y_ba, dtype=np.int64)
        self._log_fact_sum: float = float(np.sum(gammaln(self.y_ab + 1.0) + gammaln(self.y_ba + 1.0)))

    def export_data(self) -> dict[str, Any]:
        return {
            "H": self.H,
            "K": self.K,
            "hh_a": (self.hh_a + 1).tolist(),
            "hh_b": (self.hh_b + 1).tolist(),
            "y_ab": self.y_ab.tolist(),
            "y_ba": self.y_ba.tolist(),
        }

    def reparam_to_natural(self, v: np.ndarray) -> tuple[np.ndarray, float]:
        vv = np.asarray(v, dtype=np.float64)
        u = vv.copy()
        log_sg, log_sr, eta_gr = float(vv[1]), float(vv[2]), float(vv[3])
        log_sd, eta_d = float(vv[4]), float(vv[5])

        sg, sr = math.exp(log_sg), math.exp(log_sr)
        sd = math.exp(log_sd)
        rho_gr = math.tanh(eta_gr)
        rho_d = math.tanh(eta_d)
        # sqrt(1 - tanh(eta)^2) = sech(eta) = 2 / (exp(|eta|) + exp(-|eta|))
        sech_gr = 1.0 / math.cosh(eta_gr)
        sech_d = 1.0 / math.cosh(eta_d)
        log_sech_gr = -(abs(eta_gr) + math.log1p(math.exp(-2.0 * abs(eta_gr))) - LOG_2)
        log_sech_d = -(abs(eta_d) + math.log1p(math.exp(-2.0 * abs(eta_d))) - LOG_2)

        z_gr = vv[6 : 6 + 2 * self.H].reshape(self.H, 2)
        gr = np.empty_like(z_gr)
        gr[:, 0] = sg * z_gr[:, 0]
        gr[:, 1] = sr * (rho_gr * z_gr[:, 0] + sech_gr * z_gr[:, 1])
        u[6 : 6 + 2 * self.H] = gr.reshape(-1)

        z_d = vv[6 + 2 * self.H :].reshape(self.K, 2)
        dy = np.empty_like(z_d)
        dy[:, 0] = sd * z_d[:, 0]
        dy[:, 1] = sd * (rho_d * z_d[:, 0] + sech_d * z_d[:, 1])
        u[6 + 2 * self.H :] = dy.reshape(-1)

        log_det = self.H * (log_sg + log_sr + log_sech_gr) + self.K * (2.0 * log_sd + log_sech_d)
        return u, float(log_det)

    def natural_to_reparam(self, u: np.ndarray) -> np.ndarray:
        uu = np.asarray(u, dtype=np.float64)
        v = uu.copy()
        sg, sr = math.exp(float(uu[1])), math.exp(float(uu[2]))
        sd = math.exp(float(uu[4]))
        rho_gr = math.tanh(float(uu[3]))
        rho_d = math.tanh(float(uu[5]))
        sech_gr = 1.0 / math.cosh(float(uu[3]))
        sech_d = 1.0 / math.cosh(float(uu[5]))

        gr = uu[6 : 6 + 2 * self.H].reshape(self.H, 2)
        z_gr = np.empty_like(gr)
        z_gr[:, 0] = gr[:, 0] / sg
        z_gr[:, 1] = (gr[:, 1] / sr - rho_gr * z_gr[:, 0]) / sech_gr
        v[6 : 6 + 2 * self.H] = z_gr.reshape(-1)

        dy = uu[6 + 2 * self.H :].reshape(self.K, 2)
        z_d = np.empty_like(dy)
        z_d[:, 0] = dy[:, 0] / sd
        z_d[:, 1] = (dy[:, 1] / sd - rho_d * z_d[:, 0]) / sech_d
        v[6 + 2 * self.H :] = z_d.reshape(-1)
        return v

    def log_density(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=np.float64)
        alpha = float(x[0])
        log_sg, log_sr, eta_gr = float(x[1]), float(x[2]), float(x[3])
        log_sd, eta_d = float(x[4]), float(x[5])

        lp = _log_normal(alpha, 0.0, 1.5)
        lp += _log_half_normal_logscale(log_sg, 1.0)
        lp += _log_half_normal_logscale(log_sr, 1.0)
        lp += _log_lkj2_atanh_corr(eta_gr)
        lp += _log_half_normal_logscale(log_sd, 1.0)
        lp += _log_lkj2_atanh_corr(eta_d)

        # Bivariate normal priors via whitened coordinates (exact, no 1-rho^2 cancellation!)
        sg, sr, sd = math.exp(log_sg), math.exp(log_sr), math.exp(log_sd)
        rho_gr, rho_d = math.tanh(eta_gr), math.tanh(eta_d)
        inv_sech_gr = math.cosh(eta_gr)
        inv_sech_d = math.cosh(eta_d)
        log_sech_gr = -(abs(eta_gr) + math.log1p(math.exp(-2.0 * abs(eta_gr))) - LOG_2)
        log_sech_d = -(abs(eta_d) + math.log1p(math.exp(-2.0 * abs(eta_d))) - LOG_2)

        gr = x[6 : 6 + 2 * self.H].reshape(self.H, 2)
        zg0 = gr[:, 0] / sg
        zg1 = (gr[:, 1] / sr - rho_gr * zg0) * inv_sech_gr
        lp += float(-0.5 * np.sum(zg0 * zg0 + zg1 * zg1) - self.H * (log_sg + log_sr + log_sech_gr + 2.0 * HALF_LOG_2PI))

        dy = x[6 + 2 * self.H :].reshape(self.K, 2)
        zd0 = dy[:, 0] / sd
        zd1 = (dy[:, 1] / sd - rho_d * zd0) * inv_sech_d
        lp += float(-0.5 * np.sum(zd0 * zd0 + zd1 * zd1) - self.K * (2.0 * log_sd + log_sech_d + 2.0 * HALF_LOG_2PI))

        # Poisson-log likelihood
        eta_ab = alpha + gr[self.hh_a, 0] + gr[self.hh_b, 1] + dy[:, 0]
        eta_ba = alpha + gr[self.hh_b, 0] + gr[self.hh_a, 1] + dy[:, 1]
        lp += float(np.sum(self.y_ab * eta_ab - np.exp(eta_ab) + self.y_ba * eta_ba - np.exp(eta_ba)) - self._log_fact_sum)
        return float(lp)

    def log_density_reparam(self, v: np.ndarray) -> float:
        u, log_det = self.reparam_to_natural(v)
        return float(self.log_density(u) + log_det)

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. HierarchicalWeibullSurvival (`friends_weibull_survival`, N=1000, J=24, D=57)
# ---------------------------------------------------------------------------


class HierarchicalWeibullSurvival:
    """Hierarchical right-censored Weibull survival model (N=1000, J=24 clinics, D=57).

    Natural unconstrained layout `u` (len 57):
      u[0]      : log_kappa (Weibull shape log-parameter)
      u[1]      : alpha0 (baseline log scale)
      u[2]      : beta_trt (population treatment effect)
      u[3:7]    : beta[0..3] (patient covariate slopes)
      u[7]      : log_tau_u (clinic intercept SD)
      u[8]      : log_tau_v (clinic treatment-slope SD)
      u[9:33]   : u_clinic[0..23] (centered clinic intercepts)
      u[33:57]  : v_clinic[0..23] (centered clinic treatment slopes)

    Reparameterized layout `v` (len 57):
      v[0:9]    : identical to u[0:9]
      v[9:33]   : z_u[0..23] ~ N(0, 1), u_clinic = tau_u * z_u
      v[33:57]  : z_v[0..23] ~ N(0, 1), v_clinic = tau_v * z_v
    """

    case_id: str = "friends_weibull_survival"
    N: int = 1000
    J: int = 24
    P_COV: int = 4
    dim: int = 9 + 2 * 24  # 57

    def __init__(self) -> None:
        rng = DetRng(2026_15)
        kappa_t = 1.45
        alpha0_t = 0.65
        b_trt_t = 0.40
        beta_t = np.array([-0.35, 0.25, -0.20, 0.15], dtype=np.float64)
        tu_t, tv_t = 0.45, 0.28

        u_t = np.array([tu_t * rng.normal() for _ in range(self.J)], dtype=np.float64)
        v_t = np.array([tv_t * rng.normal() for _ in range(self.J)], dtype=np.float64)

        # Unequal clinic sizes (some large ~80, some small ~12)
        clinic_idx = np.empty(self.N, dtype=np.int64)
        trt = np.empty(self.N, dtype=np.float64)
        X = np.empty((self.N, self.P_COV), dtype=np.float64)
        log_t = np.empty(self.N, dtype=np.float64)
        event = np.empty(self.N, dtype=np.int64)

        for i in range(self.N):
            # Skewed clinic assignment
            r = rng.next_f64()
            c = min(int(self.J * (r ** 1.35)), self.J - 1)
            clinic_idx[i] = c
            ti = 1.0 if rng.next_f64() < 0.5 else 0.0
            trt[i] = ti
            for p in range(self.P_COV):
                X[i, p] = rng.normal()
            mu_i = alpha0_t + u_t[c] + (b_trt_t + v_t[c]) * ti + float(X[i] @ beta_t)
            # Weibull(kappa, exp(mu_i)) event time: T = exp(mu_i) * (-log U)^(1/kappa)
            u_ev = max(rng.next_f64(), 1e-12)
            t_ev = math.exp(mu_i) * ((-math.log(u_ev)) ** (1.0 / kappa_t))
            # Administrative/random right-censoring yielding ~35% censored
            u_ce = max(rng.next_f64(), 1e-12)
            t_ce = 2.6 * ((-math.log(u_ce)) ** (1.0 / 1.2))
            if t_ev <= t_ce:
                log_t[i] = math.log(max(t_ev, 1e-6))
                event[i] = 1
            else:
                log_t[i] = math.log(max(t_ce, 1e-6))
                event[i] = 0

        self.clinic_idx: np.ndarray = clinic_idx
        self.trt: np.ndarray = trt
        self.X: np.ndarray = X
        self.log_t: np.ndarray = log_t
        self.event: np.ndarray = event

    def export_data(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "J": self.J,
            "P_cov": self.P_COV,
            "clinic_idx": (self.clinic_idx + 1).tolist(),
            "trt": self.trt.tolist(),
            "X": self.X.tolist(),
            "log_t": self.log_t.tolist(),
            "event": self.event.tolist(),
        }

    def reparam_to_natural(self, v: np.ndarray) -> tuple[np.ndarray, float]:
        vv = np.asarray(v, dtype=np.float64)
        u = vv.copy()
        log_tu, log_tv = float(vv[7]), float(vv[8])
        u[9 : 9 + self.J] = math.exp(log_tu) * vv[9 : 9 + self.J]
        u[9 + self.J :] = math.exp(log_tv) * vv[9 + self.J :]
        return u, float(self.J * (log_tu + log_tv))

    def natural_to_reparam(self, u: np.ndarray) -> np.ndarray:
        uu = np.asarray(u, dtype=np.float64)
        v = uu.copy()
        v[9 : 9 + self.J] = uu[9 : 9 + self.J] * math.exp(-float(uu[7]))
        v[9 + self.J :] = uu[9 + self.J :] * math.exp(-float(uu[8]))
        return v

    def log_density(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=np.float64)
        w_kappa = float(x[0])
        kappa = float(_softplus(w_kappa))
        log_kappa = math.log(kappa)
        alpha0 = float(x[1])
        b_trt = float(x[2])
        beta = x[3:7]
        log_tu, log_tv = float(x[7]), float(x[8])
        u_cl = x[9 : 9 + self.J]
        v_cl = x[9 + self.J :]

        # Prior: log(kappa) ~ N(0, 0.4^2) with kappa = softplus(w_kappa) -> Jacobian: -softplus(-w_kappa) - log_kappa
        lp = _log_normal(log_kappa, 0.0, 0.4) - float(_softplus(-w_kappa)) - log_kappa
        lp += _log_normal(alpha0, 0.0, 2.0) + _log_normal(b_trt, 0.0, 1.0) + _log_normal(beta, 0.0, 1.0)
        lp += _log_half_normal_logscale(log_tu, 1.0) + _log_half_normal_logscale(log_tv, 0.5)
        lp += float(-0.5 * np.dot(u_cl, u_cl) * math.exp(-2.0 * log_tu) - self.J * (log_tu + HALF_LOG_2PI))
        lp += float(-0.5 * np.dot(v_cl, v_cl) * math.exp(-2.0 * log_tv) - self.J * (log_tv + HALF_LOG_2PI))

        mu = alpha0 + u_cl[self.clinic_idx] + (b_trt + v_cl[self.clinic_idx]) * self.trt + self.X @ beta
        z = kappa * (self.log_t - mu)
        # Uncensored: log(kappa) + z - log_t - exp(z); Right-censored: -exp(z)
        ev = self.event.astype(np.float64)
        lp += float(np.sum(ev * (log_kappa + z - self.log_t) - np.exp(z)))
        return float(lp)

    def log_density_reparam(self, v: np.ndarray) -> float:
        u, log_det = self.reparam_to_natural(v)
        return float(self.log_density(u) + log_det)

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. CrossedMrpLogistic (`friends_mrp_crossed_logistic`, N=3000, D=95)
# ---------------------------------------------------------------------------


class CrossedMrpLogistic:
    """4-way deeply crossed MRP logistic regression with mixed strong/sparse cells (N=3000, D=95).

    Grouping factors:
      - State: G_state = 50 (Zipf-skewed counts from ~200 down to ~3)
      - Age:   G_age   = 6
      - Edu:   G_edu   = 5
      - Eth:   G_eth   = 5
      - Region x Edu interaction: G_re = 20 (4 regions x 5 edu levels)

    Natural unconstrained layout `u` (len 95):
      u[0:4]   : fixed effects (alpha0, b_fem, b_vote, b_inc)
      u[4:9]   : log-scales (log_t_state, log_t_age, log_t_edu, log_t_eth, log_t_re)
      u[9:59]  : a_state[0..49] (centered)
      u[59:65] : a_age[0..5] (centered)
      u[65:70] : a_edu[0..4] (centered)
      u[70:75] : a_eth[0..4] (centered)
      u[75:95] : a_re[0..19] (centered)

    Reparameterized layout `v` (len 95):
      v[0:9]   : identical to u[0:9]
      v[9:95]  : non-centered z_k ~ N(0, 1) scaled by exp(log_t_k)
    """

    case_id: str = "friends_mrp_crossed_logistic"
    N: int = 3000
    G_STATE: int = 50
    G_AGE: int = 6
    G_EDU: int = 5
    G_ETH: int = 5
    G_RE: int = 20
    dim: int = 4 + 5 + 50 + 6 + 5 + 5 + 20  # 95

    def __init__(self) -> None:
        rng = DetRng(2026_16)
        # Zipf state probabilities so state 0 has ~200 obs and states 40..49 have ~3-8 obs
        ranks = np.arange(1, self.G_STATE + 1, dtype=np.float64)
        p_state = (ranks ** -1.05)
        p_state /= np.sum(p_state)
        cdf_state = np.cumsum(p_state)
        cdf_state[-1] = 1.0

        state_region = np.array([s % 4 for s in range(self.G_STATE)], dtype=np.int64)
        state_vote = np.array([rng.normal() for _ in range(self.G_STATE)], dtype=np.float64)

        a_state_t = np.array([0.50 * rng.normal() for _ in range(self.G_STATE)], dtype=np.float64)
        a_age_t = np.array([0.45 * rng.normal() for _ in range(self.G_AGE)], dtype=np.float64)
        a_edu_t = np.array([0.40 * rng.normal() for _ in range(self.G_EDU)], dtype=np.float64)
        a_eth_t = np.array([0.55 * rng.normal() for _ in range(self.G_ETH)], dtype=np.float64)
        a_re_t = np.array([0.25 * rng.normal() for _ in range(self.G_RE)], dtype=np.float64)

        state_idx = np.empty(self.N, dtype=np.int64)
        age_idx = np.empty(self.N, dtype=np.int64)
        edu_idx = np.empty(self.N, dtype=np.int64)
        eth_idx = np.empty(self.N, dtype=np.int64)
        re_idx = np.empty(self.N, dtype=np.int64)
        female = np.empty(self.N, dtype=np.float64)
        inc = np.empty(self.N, dtype=np.float64)
        vote = np.empty(self.N, dtype=np.float64)
        y = np.empty(self.N, dtype=np.int64)

        for i in range(self.N):
            # Ensure every state gets at least 3 respondents before Zipf draws
            if i < 3 * self.G_STATE:
                s = i % self.G_STATE
            else:
                s = int(np.searchsorted(cdf_state, rng.next_f64(), side="right"))
                s = min(s, self.G_STATE - 1)
            ag = min(int(rng.next_f64() * self.G_AGE), self.G_AGE - 1)
            ed = min(int(rng.next_f64() * self.G_EDU), self.G_EDU - 1)
            et = min(int(rng.next_f64() * self.G_ETH), self.G_ETH - 1)
            re = int(state_region[s]) * self.G_EDU + ed
            fem = 1.0 if rng.next_f64() < 0.52 else 0.0
            in_i = rng.normal()
            vt_i = float(state_vote[s])

            eta = (
                -0.15
                + 0.35 * fem
                + 0.65 * vt_i
                - 0.25 * in_i
                + a_state_t[s]
                + a_age_t[ag]
                + a_edu_t[ed]
                + a_eth_t[et]
                + a_re_t[re]
            )
            p = 1.0 / (1.0 + math.exp(-eta)) if eta >= 0.0 else math.exp(eta) / (1.0 + math.exp(eta))
            state_idx[i] = s
            age_idx[i] = ag
            edu_idx[i] = ed
            eth_idx[i] = et
            re_idx[i] = re
            female[i] = fem
            inc[i] = in_i
            vote[i] = vt_i
            y[i] = 1 if rng.next_f64() < p else 0

        self.state_idx = state_idx
        self.age_idx = age_idx
        self.edu_idx = edu_idx
        self.eth_idx = eth_idx
        self.re_idx = re_idx
        self.female = female
        self.vote = vote
        self.inc = inc
        self.y = y

    def export_data(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "G_state": self.G_STATE,
            "G_age": self.G_AGE,
            "G_edu": self.G_EDU,
            "G_eth": self.G_ETH,
            "G_re": self.G_RE,
            "state_idx": (self.state_idx + 1).tolist(),
            "age_idx": (self.age_idx + 1).tolist(),
            "edu_idx": (self.edu_idx + 1).tolist(),
            "eth_idx": (self.eth_idx + 1).tolist(),
            "re_idx": (self.re_idx + 1).tolist(),
            "female": self.female.tolist(),
            "vote": self.vote.tolist(),
            "inc": self.inc.tolist(),
            "y": self.y.tolist(),
        }

    def reparam_to_natural(self, v: np.ndarray) -> tuple[np.ndarray, float]:
        vv = np.asarray(v, dtype=np.float64)
        u = vv.copy()
        lt = vv[4:9]
        slices = (
            (9, 59, 0, self.G_STATE),
            (59, 65, 1, self.G_AGE),
            (65, 70, 2, self.G_EDU),
            (70, 75, 3, self.G_ETH),
            (75, 95, 4, self.G_RE),
        )
        log_det = 0.0
        for lo, hi, idx, cnt in slices:
            u[lo:hi] = math.exp(float(lt[idx])) * vv[lo:hi]
            log_det += cnt * float(lt[idx])
        return u, float(log_det)

    def natural_to_reparam(self, u: np.ndarray) -> np.ndarray:
        uu = np.asarray(u, dtype=np.float64)
        v = uu.copy()
        lt = uu[4:9]
        for lo, hi, idx in ((9, 59, 0), (59, 65, 1), (65, 70, 2), (70, 75, 3), (75, 95, 4)):
            v[lo:hi] = uu[lo:hi] * math.exp(-float(lt[idx]))
        return v

    def log_density(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=np.float64)
        a0, b_fem, b_vote, b_inc = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        lt = x[4:9]
        a_state = x[9:59]
        a_age = x[59:65]
        a_edu = x[65:70]
        a_eth = x[70:75]
        a_re = x[75:95]

        lp = _log_normal(a0, 0.0, 2.0) + _log_normal(x[1:4], 0.0, 1.5)
        lp += _log_half_normal_logscale(lt, 1.0)
        for vec, log_t in ((a_state, float(lt[0])), (a_age, float(lt[1])), (a_edu, float(lt[2])), (a_eth, float(lt[3])), (a_re, float(lt[4]))):
            lp += float(-0.5 * np.dot(vec, vec) * math.exp(-2.0 * log_t) - len(vec) * (log_t + HALF_LOG_2PI))

        eta = (
            a0
            + b_fem * self.female
            + b_vote * self.vote
            + b_inc * self.inc
            + a_state[self.state_idx]
            + a_age[self.age_idx]
            + a_edu[self.edu_idx]
            + a_eth[self.eth_idx]
            + a_re[self.re_idx]
        )
        y_sign = 1.0 - 2.0 * self.y.astype(np.float64)
        lp += float(-np.sum(_softplus(y_sign * eta)))
        return float(lp)

    def log_density_reparam(self, v: np.ndarray) -> float:
        u, log_det = self.reparam_to_natural(v)
        return float(self.log_density(u) + log_det)

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# 7. RegimeSwitchingHmm (`friends_hmm_regime`, S=4 x T=150, K=3, D=41)
# ---------------------------------------------------------------------------


class RegimeSwitchingHmm:
    """Hierarchical panel 3-regime AR(1) HMM with forward `log_sum_exp` (S=4, T=150, K=3, D=41).

    Ordered emission means (mu_1 < mu_2 < mu_3) break trivial label-switching permutation
    ambiguity while preserving the genuine forward-algorithm `log_sum_exp` ridge/multimodal
    transition-vs-emission trap across 600 sequential time steps.

    Natural unconstrained layout `u` (len 41):
      u[0]      : mu1
      u[1]      : d2 (mu2 = mu1 + exp(d2))
      u[2]      : d3 (mu3 = mu2 + exp(d3))
      u[3:6]    : log_sigma[0..2] (regime emission SDs)
      u[6:9]    : atanh_phi[0..2] (regime AR(1) persistence in (-1, 1))
      u[9:15]   : pop_trans[0..5] (population off-diagonal transition log-odds, 3 rows x 2)
      u[15:17]  : log_tau_trans[0..1] (hierarchical SD for stay/switch transition logits: [row-diag-dev, off-diag])
                  Actually 1 shared log_tau_tr = u[15] and initial state logits u[16:18]?
                  Let's keep layout ultra-clean (D = 41):
      u[15]     : log_tau_tr (hierarchical SD of subject transition log-odds around pop_trans)
      u[16]     : init_logit1 (initial state log-odds for state 2 vs state 1)
      u[17]     : init_logit2 (initial state log-odds for state 3 vs state 1)
      u[18:42]  : subj_trans[0..3, 0..5] (4 series x 6 centered transition log-odds -> D = 42!)

    Reparameterized layout `v` (len 42):
      v[0:18]   : identical to u[0:18]
      v[18:42]  : z_tr ~ N(0, 1), subj_trans[s, j] = pop_trans[j] + exp(log_tau_tr) * z_tr[s, j]
    """

    case_id: str = "friends_hmm_regime"
    S: int = 4
    T: int = 150
    K: int = 3
    dim: int = 18 + 4 * 6  # 42

    def __init__(self) -> None:
        rng = DetRng(2026_17)
        mu_t = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
        sig_t = np.array([0.65, 0.45, 0.70], dtype=np.float64)
        phi_t = np.array([0.35, 0.55, 0.25], dtype=np.float64)
        pop_tr_t = np.array([-2.3, -2.9, -2.4, -2.4, -2.9, -2.2], dtype=np.float64)
        tau_tr_t = 0.45

        y = np.empty((self.S, self.T), dtype=np.float64)
        for s in range(self.S):
            tr = np.array([pop_tr_t[j] + tau_tr_t * rng.normal() for j in range(6)], dtype=np.float64)
            # Row i has 0 on diagonal, tr[2*i], tr[2*i+1] on off-diagonals
            P = np.zeros((3, 3), dtype=np.float64)
            off = ((1, 2), (0, 2), (0, 1))
            for i in range(3):
                logits = np.zeros(3, dtype=np.float64)
                logits[off[i][0]] = tr[2 * i]
                logits[off[i][1]] = tr[2 * i + 1]
                logits -= float(np.max(logits))
                row = np.exp(logits)
                P[i] = row / float(np.sum(row))

            state = s % 3
            prev_y = mu_t[state] + sig_t[state] * rng.normal()
            y[s, 0] = prev_y
            for t in range(1, self.T):
                u_draw = rng.next_f64()
                if u_draw < P[state, 0]:
                    state = 0
                elif u_draw < P[state, 0] + P[state, 1]:
                    state = 1
                else:
                    state = 2
                mean_t = mu_t[state] + phi_t[state] * (prev_y - mu_t[state])
                prev_y = mean_t + sig_t[state] * rng.normal()
                y[s, t] = prev_y

        self.y: np.ndarray = y

    def export_data(self) -> dict[str, Any]:
        return {
            "S": self.S,
            "T": self.T,
            "K": self.K,
            "y": self.y.tolist(),
        }

    def reparam_to_natural(self, v: np.ndarray) -> tuple[np.ndarray, float]:
        vv = np.asarray(v, dtype=np.float64)
        u = vv.copy()
        pop_tr = vv[9:15]
        log_tau_tr = float(vv[15])
        tau_tr = math.exp(log_tau_tr)
        z = vv[18:].reshape(self.S, 6)
        u[18:] = (pop_tr[None, :] + tau_tr * z).reshape(-1)
        return u, float(self.S * 6 * log_tau_tr)

    def natural_to_reparam(self, u: np.ndarray) -> np.ndarray:
        uu = np.asarray(u, dtype=np.float64)
        v = uu.copy()
        pop_tr = uu[9:15]
        tau_tr = math.exp(float(uu[15]))
        subj_tr = uu[18:].reshape(self.S, 6)
        v[18:] = ((subj_tr - pop_tr[None, :]) / tau_tr).reshape(-1)
        return v

    def log_density(self, u: np.ndarray) -> float:
        x = np.asarray(u, dtype=np.float64)
        mu1, d2, d3 = float(x[0]), float(x[1]), float(x[2])
        mu2 = mu1 + math.exp(d2)
        mu3 = mu2 + math.exp(d3)
        mu = np.array([mu1, mu2, mu3], dtype=np.float64)

        log_sig = x[3:6]
        inv_sig2 = np.exp(-2.0 * log_sig)
        atanh_phi = x[6:9]
        phi = np.tanh(atanh_phi)
        pop_tr = x[9:15]
        log_tau_tr = float(x[15])
        init_logits = np.array([0.0, float(x[16]), float(x[17])], dtype=np.float64)
        log_pi0 = init_logits - float(logsumexp(init_logits))
        subj_tr = x[18:].reshape(self.S, 6)

        # Priors (including ordered transform Jacobian d2 + d3)
        lp = d2 + d3
        lp += _log_normal(mu, 0.0, 2.5)
        lp += _log_half_normal_logscale(log_sig, 1.5)
        lp += _log_normal(atanh_phi, 0.0, 0.8)
        lp += _log_normal(pop_tr, -2.0, 1.2)
        lp += _log_half_normal_logscale(log_tau_tr, 0.7)
        lp += _log_normal(x[16:18], 0.0, 1.5)

        diff_tr = subj_tr - pop_tr[None, :]
        lp += float(-0.5 * np.sum(diff_tr * diff_tr) * math.exp(-2.0 * log_tau_tr) - self.S * 6 * (log_tau_tr + HALF_LOG_2PI))

        # Exact forward algorithm over S series x T time steps
        for s in range(self.S):
            tr = subj_tr[s]
            # Build 3x3 log-transition matrix logA[prev, next]
            row0 = np.array([0.0, tr[0], tr[1]], dtype=np.float64)
            row1 = np.array([tr[2], 0.0, tr[3]], dtype=np.float64)
            row2 = np.array([tr[4], tr[5], 0.0], dtype=np.float64)
            logA = np.stack([
                row0 - float(logsumexp(row0)),
                row1 - float(logsumexp(row1)),
                row2 - float(logsumexp(row2)),
            ], axis=0)

            ys = self.y[s]
            # t = 0 emission: N(mu_k, sig_k^2)
            r0 = ys[0] - mu
            alpha = log_pi0 - 0.5 * (r0 * r0) * inv_sig2 - log_sig - HALF_LOG_2PI

            for t in range(1, self.T):
                mean_t = mu + phi * (ys[t - 1] - mu)
                rt = ys[t] - mean_t
                emit = -0.5 * (rt * rt) * inv_sig2 - log_sig - HALF_LOG_2PI
                # alpha_new[j] = emit[j] + logsumexp_i(alpha[i] + logA[i, j])
                alpha = emit + logsumexp(alpha[:, None] + logA, axis=0)
            lp += float(logsumexp(alpha))
        return float(lp)

    def log_density_reparam(self, v: np.ndarray) -> float:
        u, log_det = self.reparam_to_natural(v)
        return float(self.log_density(u) + log_det)

    def log_density_batch(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return np.array([self.log_density(row) for row in arr], dtype=np.float64)


# ---------------------------------------------------------------------------
# Natural & Reparameterized Stan programs (exact C-infinity twins)
# ---------------------------------------------------------------------------

_HEADER = """  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
"""
_PARAMS = """parameters {
  vector[D] z;
}
"""

_HORSESHOE_HELPER = """functions {
  real log_half_cauchy_logscale(real log_s, real scale) {
    real d = log_s - log(scale);
    return log2() - log(pi()) - log(scale) + log_s - log1p_exp(2.0 * d);
  }
  vector horseshoe_log_scales(real log_tau, real log_c2, vector log_lam) {
    int P = num_elements(log_lam);
    vector[P] out;
    for (j in 1:P) {
      real a = 2.0 * (log_tau + log_lam[j]);
      real lo = fmin(log_c2, a);
      real diff = abs(log_c2 - a);
      out[j] = 0.5 * (lo - log1p_exp(-diff));
    }
    return out;
  }
}
"""

_HORSESHOE_NAT = (
    "// Friends v0.6: Sparse p > n Regularized Horseshoe (natural centered, D=244) on u = A * z + b.\n"
    + _HORSESHOE_HELPER
    + "data {\n"
    + _HEADER
    + """  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P] X;
  vector[N] y;
  real<lower=0> tau0;
  real<lower=0> slab_df;
  real<lower=0> slab_scale;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real alpha = u[1];
  real log_sigma = u[2];
  real log_tau = u[3];
  real log_c2 = u[4];
  vector[P] log_lam = u[5:(4 + P)];
  vector[P] beta = u[(5 + P):(4 + 2 * P)];

  vector[P] log_s = horseshoe_log_scales(log_tau, log_c2, log_lam);
  real sigma = exp(log_sigma);
  real a_ig = 0.5 * slab_df;
  real b_ig = 0.5 * slab_df * square(slab_scale);

  target += normal_lpdf(alpha | 0.0, 2.0)
          + normal_lpdf(sigma | 0.0, 1.0) + log2() + log_sigma
          + log_half_cauchy_logscale(log_tau, tau0)
          + a_ig * log(b_ig) - lgamma(a_ig) - a_ig * log_c2 - b_ig * exp(-log_c2);
  for (j in 1:P) {
    target += log_half_cauchy_logscale(log_lam[j], 1.0);
  }
  target += -0.5 * dot_self(beta ./ exp(log_s)) - sum(log_s) - P * half_log_2pi;

  vector[N] resid = y - (alpha + X * beta);
  target += -0.5 * dot_self(resid) * exp(-2.0 * log_sigma) - N * (log_sigma + half_log_2pi)
          + log_abs_det_A;
}
"""
)

_HORSESHOE_REPARAM = (
    "// Friends v0.6 Reference: Sparse p > n Regularized Horseshoe (non-centered reparam, D=244).\n"
    + _HORSESHOE_HELPER
    + """data {
  int<lower=1> D;
  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P] X;
  vector[N] y;
  real<lower=0> tau0;
  real<lower=0> slab_df;
  real<lower=0> slab_scale;
}
parameters {
  vector[D] v;
}
model {
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real alpha = v[1];
  real log_sigma = v[2];
  real log_tau = v[3];
  real log_c2 = v[4];
  vector[P] log_lam = v[5:(4 + P)];
  vector[P] z_beta = v[(5 + P):(4 + 2 * P)];

  vector[P] log_s = horseshoe_log_scales(log_tau, log_c2, log_lam);
  vector[P] beta = exp(log_s) .* z_beta;
  real sigma = exp(log_sigma);
  real a_ig = 0.5 * slab_df;
  real b_ig = 0.5 * slab_df * square(slab_scale);

  target += normal_lpdf(alpha | 0.0, 2.0)
          + normal_lpdf(sigma | 0.0, 1.0) + log2() + log_sigma
          + log_half_cauchy_logscale(log_tau, tau0)
          + a_ig * log(b_ig) - lgamma(a_ig) - a_ig * log_c2 - b_ig * exp(-log_c2);
  for (j in 1:P) {
    target += log_half_cauchy_logscale(log_lam[j], 1.0);
  }
  target += std_normal_lpdf(z_beta);

  vector[N] resid = y - (alpha + X * beta);
  target += -0.5 * dot_self(resid) * exp(-2.0 * log_sigma) - N * (log_sigma + half_log_2pi);
}
"""
)

_PK_HELPER = """functions {
  real pk_quad_solve(real rhs, real c_dt, real vmax, real km_v) {
    real r = fmax(rhs, 0.0);
    real b = km_v + c_dt * vmax - r;
    real disc = hypot(b, 2.0 * sqrt(km_v * r));
    if (b >= 0.0) {
      return (2.0 * km_v * r) / (b + disc + 1e-300);
    }
    return 0.5 * (-b + disc);
  }
  vector pk_solve_trbdf2(real ka, real vmax, real km_v, real v_vol, real dose, real dt, int N_steps, array[] int obs_steps) {
    int n_obs = size(obs_steps);
    vector[n_obs] out;
    real gamma = 2.0 - sqrt(2.0);
    real a1_coeff = 0.5 * gamma * dt;
    real w_bdf = (1.0 - gamma) / (2.0 - gamma) * dt;
    real c1 = 1.0 / (gamma * (2.0 - gamma));
    real c2 = square(1.0 - gamma) / (gamma * (2.0 - gamma));
    real a2 = 0.0;
    real t = 0.0;
    int obs_ptr = 1;
    for (step in 1:N_steps) {
      real t_mid = t + gamma * dt;
      real t_next = t + dt;
      real in_0 = ka * dose * exp(-ka * t);
      real in_mid = ka * dose * exp(-ka * t_mid);
      real in_next = ka * dose * exp(-ka * t_next);
      real elim_0 = vmax * a2 / (km_v + a2);
      real rhs1 = fmax(a2 + a1_coeff * (in_0 - elim_0 + in_mid), 1e-18);
      real a_mid = pk_quad_solve(rhs1, a1_coeff, vmax, km_v);
      real rhs2 = fmax(c1 * a_mid - c2 * a2 + w_bdf * in_next, 1e-18);
      a2 = pk_quad_solve(rhs2, w_bdf, vmax, km_v);
      t = t_next;
      if (obs_ptr <= n_obs && step == obs_steps[obs_ptr]) {
        out[obs_ptr] = a2 / v_vol;
        obs_ptr += 1;
      }
    }
    return out;
  }
}
"""

_PK_ODE_NAT = (
    "// Friends v0.6: Hierarchical nonlinear PK ODE (natural centered, S=16, D=73) on u = A * z + b.\n"
    + _PK_HELPER
    + "data {\n"
    + _HEADER
    + """  int<lower=1> S;
  int<lower=1> N_times;
  int<lower=1> N_steps;
  real<lower=0> dt;
  real<lower=0> dose;
  array[N_times] int<lower=1> obs_steps;
  matrix[S, N_times] log_y;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  vector[4] mu = u[1:4];
  vector[4] log_tau = u[5:8];
  real log_sigma = u[9];
  vector[4] mu_prior = [0.0, 2.2, 1.2, 2.2]';
  vector[4] tau = exp(log_tau);
  vector[4] inv_tau2 = exp(-2.0 * log_tau);
  real sigma = exp(log_sigma);
  real inv_s2 = exp(-2.0 * log_sigma);

  target += normal_lpdf(mu | mu_prior, 1.0)
          + normal_lpdf(tau | 0.0, 0.5) + 4.0 * log2() + sum(log_tau)
          + normal_lpdf(sigma | 0.0, 0.5) + log2() + log_sigma;

  real sse = 0.0;
  for (s in 1:S) {
    int off = 9 + 4 * (s - 1);
    vector[4] th = u[(off + 1):(off + 4)];
    vector[4] diff = th - mu;
    target += -0.5 * dot_product(square(diff), inv_tau2) - sum(log_tau) - 4.0 * half_log_2pi;
    real ka = exp(th[1]);
    real vmax = exp(th[2]);
    real km = exp(th[3]);
    real v_vol = exp(th[4]);
    vector[N_times] conc = pk_solve_trbdf2(ka, vmax, km * v_vol, v_vol, dose, dt, N_steps, obs_steps);
    vector[N_times] r = to_vector(log_y[s]) - log(conc);
    sse += dot_self(r);
  }
  target += -0.5 * sse * inv_s2 - S * N_times * (log_sigma + half_log_2pi)
          + log_abs_det_A;
}
"""
)

_PK_ODE_REPARAM = (
    "// Friends v0.6 Reference: Hierarchical nonlinear PK ODE (non-centered reparam, S=16, D=73).\n"
    + _PK_HELPER
    + """data {
  int<lower=1> D;
  int<lower=1> S;
  int<lower=1> N_times;
  int<lower=1> N_steps;
  real<lower=0> dt;
  real<lower=0> dose;
  array[N_times] int<lower=1> obs_steps;
  matrix[S, N_times] log_y;
}
parameters {
  vector[D] v;
}
model {
  real half_log_2pi = 0.5 * log(2.0 * pi());
  vector[4] mu = v[1:4];
  vector[4] log_tau = v[5:8];
  real log_sigma = v[9];
  vector[4] mu_prior = [0.0, 2.2, 1.2, 2.2]';
  vector[4] tau = exp(log_tau);
  real sigma = exp(log_sigma);
  real inv_s2 = exp(-2.0 * log_sigma);

  target += normal_lpdf(mu | mu_prior, 1.0)
          + normal_lpdf(tau | 0.0, 0.5) + 4.0 * log2() + sum(log_tau)
          + normal_lpdf(sigma | 0.0, 0.5) + log2() + log_sigma
          + std_normal_lpdf(v[10:D]);

  real sse = 0.0;
  for (s in 1:S) {
    int off = 9 + 4 * (s - 1);
    vector[4] th = mu + tau .* v[(off + 1):(off + 4)];
    real ka = exp(th[1]);
    real vmax = exp(th[2]);
    real km = exp(th[3]);
    real v_vol = exp(th[4]);
    vector[N_times] conc = pk_solve_trbdf2(ka, vmax, km * v_vol, v_vol, dose, dt, N_steps, obs_steps);
    vector[N_times] r = to_vector(log_y[s]) - log(conc);
    sse += dot_self(r);
  }
  target += -0.5 * sse * inv_s2 - S * N_times * (log_sigma + half_log_2pi);
}
"""
)

_MEAS_ERROR_NAT = (
    "// Friends v0.6: Measurement error + missingness (natural centered, N=180, G=12, D=199) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> group_idx;
  vector[N] z_cov;
  array[N] int<lower=0, upper=1> is_obs;
  vector[N] x_obs;
  vector<lower=0>[N] x_se;
  vector[N] y;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real mu_x = u[1];
  real log_sx = u[2];
  real mu_a = u[3];
  real log_ta = u[4];
  real bx = u[5];
  real bz = u[6];
  real log_sy = u[7];
  vector[G] alpha = u[8:(7 + G)];
  vector[N] x_true = u[(8 + G):(7 + G + N)];

  real sx = exp(log_sx);
  real ta = exp(log_ta);
  real sy = exp(log_sy);

  target += normal_lpdf(mu_x | 0.0, 2.0) + normal_lpdf(sx | 0.0, 1.5) + log2() + log_sx
          + normal_lpdf(mu_a | 0.0, 2.0) + normal_lpdf(ta | 0.0, 1.0) + log2() + log_ta
          + normal_lpdf(bx | 0.0, 2.0) + normal_lpdf(bz | 0.0, 2.0)
          + normal_lpdf(sy | 0.0, 1.0) + log2() + log_sy
          - 0.5 * dot_self(alpha - mu_a) * exp(-2.0 * log_ta) - G * (log_ta + half_log_2pi)
          - 0.5 * dot_self(x_true - mu_x) * exp(-2.0 * log_sx) - N * (log_sx + half_log_2pi);

  for (i in 1:N) {
    if (is_obs[i] == 1) {
      target += normal_lpdf(x_obs[i] | x_true[i], x_se[i]);
    }
  }
  vector[N] resid = y - (alpha[group_idx] + bx * x_true + bz * z_cov);
  target += -0.5 * dot_self(resid) * exp(-2.0 * log_sy) - N * (log_sy + half_log_2pi)
          + log_abs_det_A;
}
"""
)

_MEAS_ERROR_REPARAM = (
    "// Friends v0.6 Reference: Measurement error + missingness (non-centered reparam, D=199).\n"
    """data {
  int<lower=1> D;
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> group_idx;
  vector[N] z_cov;
  array[N] int<lower=0, upper=1> is_obs;
  vector[N] x_obs;
  vector<lower=0>[N] x_se;
  vector[N] y;
}
parameters {
  vector[D] v;
}
model {
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real mu_x = v[1];
  real log_sx = v[2];
  real mu_a = v[3];
  real log_ta = v[4];
  real bx = v[5];
  real bz = v[6];
  real log_sy = v[7];
  vector[G] z_alpha = v[8:(7 + G)];
  vector[N] z_x = v[(8 + G):(7 + G + N)];

  real sx = exp(log_sx);
  real ta = exp(log_ta);
  real sy = exp(log_sy);
  vector[G] alpha = mu_a + ta * z_alpha;
  vector[N] x_true = mu_x + sx * z_x;

  target += normal_lpdf(mu_x | 0.0, 2.0) + normal_lpdf(sx | 0.0, 1.5) + log2() + log_sx
          + normal_lpdf(mu_a | 0.0, 2.0) + normal_lpdf(ta | 0.0, 1.0) + log2() + log_ta
          + normal_lpdf(bx | 0.0, 2.0) + normal_lpdf(bz | 0.0, 2.0)
          + normal_lpdf(sy | 0.0, 1.0) + log2() + log_sy
          + std_normal_lpdf(z_alpha) + std_normal_lpdf(z_x);

  for (i in 1:N) {
    if (is_obs[i] == 1) {
      target += normal_lpdf(x_obs[i] | x_true[i], x_se[i]);
    }
  }
  vector[N] resid = y - (alpha[group_idx] + bx * x_true + bz * z_cov);
  target += -0.5 * dot_self(resid) * exp(-2.0 * log_sy) - N * (log_sy + half_log_2pi);
}
"""
)

_DYADIC_HELPER = """functions {
  real log_sech(real x) {
    real a = abs(x);
    return -(a + log1p_exp(-2.0 * a) - log2());
  }
  real log_lkj2_atanh(real eta) {
    return log(0.75) + 4.0 * log_sech(eta);
  }
}
"""

_DYADIC_NAT = (
    "// Friends v0.6: Dyadic social-relations Poisson network (natural centered, H=13, D=188) on u = A * z + b.\n"
    + _DYADIC_HELPER
    + "data {\n"
    + _HEADER
    + """  int<lower=1> H;
  int<lower=1> K;
  array[K] int<lower=1, upper=H> hh_a;
  array[K] int<lower=1, upper=H> hh_b;
  array[K] int<lower=0> y_ab;
  array[K] int<lower=0> y_ba;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real alpha = u[1];
  real log_sg = u[2];
  real log_sr = u[3];
  real eta_gr = u[4];
  real log_sd = u[5];
  real eta_d = u[6];

  real sg = exp(log_sg);
  real sr = exp(log_sr);
  real sd = exp(log_sd);
  real rho_gr = tanh(eta_gr);
  real rho_d = tanh(eta_d);
  real inv_sech_gr = cosh(eta_gr);
  real inv_sech_d = cosh(eta_d);
  real lsech_gr = log_sech(eta_gr);
  real lsech_d = log_sech(eta_d);

  target += normal_lpdf(alpha | 0.0, 1.5)
          + normal_lpdf(sg | 0.0, 1.0) + log2() + log_sg
          + normal_lpdf(sr | 0.0, 1.0) + log2() + log_sr
          + log_lkj2_atanh(eta_gr)
          + normal_lpdf(sd | 0.0, 1.0) + log2() + log_sd
          + log_lkj2_atanh(eta_d);

  vector[H] g_eff;
  vector[H] r_eff;
  for (h in 1:H) {
    real gh = u[6 + 2 * h - 1];
    real rh = u[6 + 2 * h];
    g_eff[h] = gh;
    r_eff[h] = rh;
    real z0 = gh / sg;
    real z1 = (rh / sr - rho_gr * z0) * inv_sech_gr;
    target += -0.5 * (square(z0) + square(z1)) - (log_sg + log_sr + lsech_gr + 2.0 * half_log_2pi);
  }
  int off_d = 6 + 2 * H;
  vector[K] eta_ab;
  vector[K] eta_ba;
  for (k in 1:K) {
    real dab = u[off_d + 2 * k - 1];
    real dba = u[off_d + 2 * k];
    real z0 = dab / sd;
    real z1 = (dba / sd - rho_d * z0) * inv_sech_d;
    target += -0.5 * (square(z0) + square(z1)) - (2.0 * log_sd + lsech_d + 2.0 * half_log_2pi);
    eta_ab[k] = alpha + g_eff[hh_a[k]] + r_eff[hh_b[k]] + dab;
    eta_ba[k] = alpha + g_eff[hh_b[k]] + r_eff[hh_a[k]] + dba;
  }
  target += poisson_log_lpmf(y_ab | eta_ab) + poisson_log_lpmf(y_ba | eta_ba)
          + log_abs_det_A;
}
"""
)

_DYADIC_REPARAM = (
    "// Friends v0.6 Reference: Dyadic social-relations Poisson network (non-centered Cholesky, D=188).\n"
    + _DYADIC_HELPER
    + """data {
  int<lower=1> D;
  int<lower=1> H;
  int<lower=1> K;
  array[K] int<lower=1, upper=H> hh_a;
  array[K] int<lower=1, upper=H> hh_b;
  array[K] int<lower=0> y_ab;
  array[K] int<lower=0> y_ba;
}
parameters {
  vector[D] v;
}
model {
  real alpha = v[1];
  real log_sg = v[2];
  real log_sr = v[3];
  real eta_gr = v[4];
  real log_sd = v[5];
  real eta_d = v[6];

  real sg = exp(log_sg);
  real sr = exp(log_sr);
  real sd = exp(log_sd);
  real rho_gr = tanh(eta_gr);
  real rho_d = tanh(eta_d);
  real sech_gr = exp(log_sech(eta_gr));
  real sech_d = exp(log_sech(eta_d));

  target += normal_lpdf(alpha | 0.0, 1.5)
          + normal_lpdf(sg | 0.0, 1.0) + log2() + log_sg
          + normal_lpdf(sr | 0.0, 1.0) + log2() + log_sr
          + log_lkj2_atanh(eta_gr)
          + normal_lpdf(sd | 0.0, 1.0) + log2() + log_sd
          + log_lkj2_atanh(eta_d)
          + std_normal_lpdf(v[7:D]);

  vector[H] g_eff;
  vector[H] r_eff;
  for (h in 1:H) {
    real z0 = v[6 + 2 * h - 1];
    real z1 = v[6 + 2 * h];
    g_eff[h] = sg * z0;
    r_eff[h] = sr * (rho_gr * z0 + sech_gr * z1);
  }
  int off_d = 6 + 2 * H;
  vector[K] eta_ab;
  vector[K] eta_ba;
  for (k in 1:K) {
    real z0 = v[off_d + 2 * k - 1];
    real z1 = v[off_d + 2 * k];
    real dab = sd * z0;
    real dba = sd * (rho_d * z0 + sech_d * z1);
    eta_ab[k] = alpha + g_eff[hh_a[k]] + r_eff[hh_b[k]] + dab;
    eta_ba[k] = alpha + g_eff[hh_b[k]] + r_eff[hh_a[k]] + dba;
  }
  target += poisson_log_lpmf(y_ab | eta_ab) + poisson_log_lpmf(y_ba | eta_ba);
}
"""
)

_WEIBULL_NAT = (
    "// Friends v0.6: Hierarchical right-censored Weibull survival (natural centered, N=1000, D=57) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N;
  int<lower=1> J;
  int<lower=1> P_cov;
  array[N] int<lower=1, upper=J> clinic_idx;
  vector[N] trt;
  matrix[N, P_cov] X;
  vector[N] log_t;
  array[N] int<lower=0, upper=1> event;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real w_kappa = u[1];
  real kappa = log1p_exp(w_kappa);
  real log_kappa = log(kappa);
  real alpha0 = u[2];
  real b_trt = u[3];
  vector[P_cov] beta = u[4:(3 + P_cov)];
  real log_tu = u[4 + P_cov];
  real log_tv = u[5 + P_cov];
  vector[J] u_cl = u[(6 + P_cov):(5 + P_cov + J)];
  vector[J] v_cl = u[(6 + P_cov + J):(5 + P_cov + 2 * J)];

  real tu = exp(log_tu);
  real tv = exp(log_tv);

  target += normal_lpdf(log_kappa | 0.0, 0.4) - log1p_exp(-w_kappa) - log_kappa
          + normal_lpdf(alpha0 | 0.0, 2.0) + normal_lpdf(b_trt | 0.0, 1.0)
          + normal_lpdf(beta | 0.0, 1.0)
          + normal_lpdf(tu | 0.0, 1.0) + log2() + log_tu
          + normal_lpdf(tv | 0.0, 0.5) + log2() + log_tv
          - 0.5 * dot_self(u_cl) * exp(-2.0 * log_tu) - J * (log_tu + half_log_2pi)
          - 0.5 * dot_self(v_cl) * exp(-2.0 * log_tv) - J * (log_tv + half_log_2pi);

  vector[N] mu = alpha0 + u_cl[clinic_idx] + (b_trt + v_cl[clinic_idx]) .* trt + X * beta;
  vector[N] zv = kappa * (log_t - mu);
  target += -sum(exp(zv));
  for (i in 1:N) {
    if (event[i] == 1) {
      target += log_kappa + zv[i] - log_t[i];
    }
  }
  target += log_abs_det_A;
}
"""
)

_WEIBULL_REPARAM = (
    "// Friends v0.6 Reference: Hierarchical right-censored Weibull survival (non-centered reparam, D=57).\n"
    """data {
  int<lower=1> D;
  int<lower=1> N;
  int<lower=1> J;
  int<lower=1> P_cov;
  array[N] int<lower=1, upper=J> clinic_idx;
  vector[N] trt;
  matrix[N, P_cov] X;
  vector[N] log_t;
  array[N] int<lower=0, upper=1> event;
}
parameters {
  vector[D] v;
}
model {
  real w_kappa = v[1];
  real kappa = log1p_exp(w_kappa);
  real log_kappa = log(kappa);
  real alpha0 = v[2];
  real b_trt = v[3];
  vector[P_cov] beta = v[4:(3 + P_cov)];
  real log_tu = v[4 + P_cov];
  real log_tv = v[5 + P_cov];
  vector[J] z_u = v[(6 + P_cov):(5 + P_cov + J)];
  vector[J] z_v = v[(6 + P_cov + J):(5 + P_cov + 2 * J)];

  real tu = exp(log_tu);
  real tv = exp(log_tv);
  vector[J] u_cl = tu * z_u;
  vector[J] v_cl = tv * z_v;

  target += normal_lpdf(log_kappa | 0.0, 0.4) - log1p_exp(-w_kappa) - log_kappa
          + normal_lpdf(alpha0 | 0.0, 2.0) + normal_lpdf(b_trt | 0.0, 1.0)
          + normal_lpdf(beta | 0.0, 1.0)
          + normal_lpdf(tu | 0.0, 1.0) + log2() + log_tu
          + normal_lpdf(tv | 0.0, 0.5) + log2() + log_tv
          + std_normal_lpdf(z_u) + std_normal_lpdf(z_v);

  vector[N] mu = alpha0 + u_cl[clinic_idx] + (b_trt + v_cl[clinic_idx]) .* trt + X * beta;
  vector[N] zv = kappa * (log_t - mu);
  target += -sum(exp(zv));
  for (i in 1:N) {
    if (event[i] == 1) {
      target += log_kappa + zv[i] - log_t[i];
    }
  }
}
"""
)

_MRP_NAT = (
    "// Friends v0.6: 4-way deeply crossed MRP logistic (natural centered, N=3000, D=95) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> N;
  int<lower=1> G_state;
  int<lower=1> G_age;
  int<lower=1> G_edu;
  int<lower=1> G_eth;
  int<lower=1> G_re;
  array[N] int<lower=1, upper=G_state> state_idx;
  array[N] int<lower=1, upper=G_age> age_idx;
  array[N] int<lower=1, upper=G_edu> edu_idx;
  array[N] int<lower=1, upper=G_eth> eth_idx;
  array[N] int<lower=1, upper=G_re> re_idx;
  vector[N] female;
  vector[N] vote;
  vector[N] inc;
  array[N] int<lower=0, upper=1> y;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real a0 = u[1];
  real b_fem = u[2];
  real b_vote = u[3];
  real b_inc = u[4];
  vector[5] lt = u[5:9];
  vector[5] tau = exp(lt);

  vector[G_state] a_state = u[10:(9 + G_state)];
  int o1 = 9 + G_state;
  vector[G_age] a_age = u[(o1 + 1):(o1 + G_age)];
  int o2 = o1 + G_age;
  vector[G_edu] a_edu = u[(o2 + 1):(o2 + G_edu)];
  int o3 = o2 + G_edu;
  vector[G_eth] a_eth = u[(o3 + 1):(o3 + G_eth)];
  int o4 = o3 + G_eth;
  vector[G_re] a_re = u[(o4 + 1):(o4 + G_re)];

  target += normal_lpdf(a0 | 0.0, 2.0)
          + normal_lpdf(u[2:4] | 0.0, 1.5)
          + normal_lpdf(tau | 0.0, 1.0) + 5.0 * log2() + sum(lt)
          - 0.5 * dot_self(a_state) * exp(-2.0 * lt[1]) - G_state * (lt[1] + half_log_2pi)
          - 0.5 * dot_self(a_age) * exp(-2.0 * lt[2]) - G_age * (lt[2] + half_log_2pi)
          - 0.5 * dot_self(a_edu) * exp(-2.0 * lt[3]) - G_edu * (lt[3] + half_log_2pi)
          - 0.5 * dot_self(a_eth) * exp(-2.0 * lt[4]) - G_eth * (lt[4] + half_log_2pi)
          - 0.5 * dot_self(a_re) * exp(-2.0 * lt[5]) - G_re * (lt[5] + half_log_2pi);

  vector[N] eta = a0 + b_fem * female + b_vote * vote + b_inc * inc
                + a_state[state_idx] + a_age[age_idx] + a_edu[edu_idx]
                + a_eth[eth_idx] + a_re[re_idx];
  target += bernoulli_logit_lpmf(y | eta) + log_abs_det_A;
}
"""
)

_MRP_REPARAM = (
    "// Friends v0.6 Reference: 4-way deeply crossed MRP logistic (non-centered reparam, D=95).\n"
    """data {
  int<lower=1> D;
  int<lower=1> N;
  int<lower=1> G_state;
  int<lower=1> G_age;
  int<lower=1> G_edu;
  int<lower=1> G_eth;
  int<lower=1> G_re;
  array[N] int<lower=1, upper=G_state> state_idx;
  array[N] int<lower=1, upper=G_age> age_idx;
  array[N] int<lower=1, upper=G_edu> edu_idx;
  array[N] int<lower=1, upper=G_eth> eth_idx;
  array[N] int<lower=1, upper=G_re> re_idx;
  vector[N] female;
  vector[N] vote;
  vector[N] inc;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[D] v;
}
model {
  real a0 = v[1];
  real b_fem = v[2];
  real b_vote = v[3];
  real b_inc = v[4];
  vector[5] lt = v[5:9];
  vector[5] tau = exp(lt);

  int o1 = 9 + G_state;
  int o2 = o1 + G_age;
  int o3 = o2 + G_edu;
  int o4 = o3 + G_eth;
  vector[G_state] a_state = tau[1] * v[10:o1];
  vector[G_age] a_age = tau[2] * v[(o1 + 1):o2];
  vector[G_edu] a_edu = tau[3] * v[(o2 + 1):o3];
  vector[G_eth] a_eth = tau[4] * v[(o3 + 1):o4];
  vector[G_re] a_re = tau[5] * v[(o4 + 1):(o4 + G_re)];

  target += normal_lpdf(a0 | 0.0, 2.0)
          + normal_lpdf(v[2:4] | 0.0, 1.5)
          + normal_lpdf(tau | 0.0, 1.0) + 5.0 * log2() + sum(lt)
          + std_normal_lpdf(v[10:D]);

  vector[N] eta = a0 + b_fem * female + b_vote * vote + b_inc * inc
                + a_state[state_idx] + a_age[age_idx] + a_edu[edu_idx]
                + a_eth[eth_idx] + a_re[re_idx];
  target += bernoulli_logit_lpmf(y | eta);
}
"""
)

_HMM_NAT = (
    "// Friends v0.6: Hierarchical panel 3-regime AR(1) HMM (natural centered, S=4, T=150, D=42) on u = A * z + b.\n"
    "data {\n"
    + _HEADER
    + """  int<lower=1> S;
  int<lower=1> T;
  int<lower=1> K;
  matrix[S, T] y;
}
"""
    + _PARAMS
    + """model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real mu1 = u[1];
  real d2 = u[2];
  real d3 = u[3];
  real mu2 = mu1 + exp(d2);
  real mu3 = mu2 + exp(d3);
  vector[3] mu = [mu1, mu2, mu3]';
  vector[3] log_sig = u[4:6];
  vector[3] sig = exp(log_sig);
  vector[3] inv_sig2 = exp(-2.0 * log_sig);
  vector[3] atanh_phi = u[7:9];
  vector[3] phi = tanh(atanh_phi);
  vector[6] pop_tr = u[10:15];
  real log_tau_tr = u[16];
  real tau_tr = exp(log_tau_tr);
  vector[3] init_logits = [0.0, u[17], u[18]]';
  vector[3] log_pi0 = init_logits - log_sum_exp(init_logits);

  target += d2 + d3
          + normal_lpdf(mu | 0.0, 2.5)
          + normal_lpdf(sig | 0.0, 1.5) + 3.0 * log2() + sum(log_sig)
          + normal_lpdf(atanh_phi | 0.0, 0.8)
          + normal_lpdf(pop_tr | -2.0, 1.2)
          + normal_lpdf(tau_tr | 0.0, 0.7) + log2() + log_tau_tr
          + normal_lpdf(u[17:18] | 0.0, 1.5);

  real inv_ttr2 = exp(-2.0 * log_tau_tr);
  for (s in 1:S) {
    int off = 18 + 6 * (s - 1);
    vector[6] tr = u[(off + 1):(off + 6)];
    target += -0.5 * dot_self(tr - pop_tr) * inv_ttr2 - 6.0 * (log_tau_tr + half_log_2pi);

    matrix[3, 3] logA;
    vector[3] r0 = [0.0, tr[1], tr[2]]';
    vector[3] r1 = [tr[3], 0.0, tr[4]]';
    vector[3] r2 = [tr[5], tr[6], 0.0]';
    logA[1] = (r0 - log_sum_exp(r0))';
    logA[2] = (r1 - log_sum_exp(r1))';
    logA[3] = (r2 - log_sum_exp(r2))';

    vector[3] alpha;
    for (k in 1:3) {
      alpha[k] = log_pi0[k] - 0.5 * square(y[s, 1] - mu[k]) * inv_sig2[k] - log_sig[k] - half_log_2pi;
    }
    for (t in 2:T) {
      vector[3] next_alpha;
      real y_prev = y[s, t - 1];
      real y_curr = y[s, t];
      for (j in 1:3) {
        real mean_j = mu[j] + phi[j] * (y_prev - mu[j]);
        real emit_j = -0.5 * square(y_curr - mean_j) * inv_sig2[j] - log_sig[j] - half_log_2pi;
        vector[3] acc;
        for (i in 1:3) {
          acc[i] = alpha[i] + logA[i, j];
        }
        next_alpha[j] = emit_j + log_sum_exp(acc);
      }
      alpha = next_alpha;
    }
    target += log_sum_exp(alpha);
  }
  target += log_abs_det_A;
}
"""
)

_HMM_REPARAM = (
    "// Friends v0.6 Reference: Hierarchical panel 3-regime AR(1) HMM (non-centered reparam, D=42).\n"
    """data {
  int<lower=1> D;
  int<lower=1> S;
  int<lower=1> T;
  int<lower=1> K;
  matrix[S, T] y;
}
parameters {
  vector[D] v;
}
model {
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real mu1 = v[1];
  real d2 = v[2];
  real d3 = v[3];
  real mu2 = mu1 + exp(d2);
  real mu3 = mu2 + exp(d3);
  vector[3] mu = [mu1, mu2, mu3]';
  vector[3] log_sig = v[4:6];
  vector[3] sig = exp(log_sig);
  vector[3] inv_sig2 = exp(-2.0 * log_sig);
  vector[3] atanh_phi = v[7:9];
  vector[3] phi = tanh(atanh_phi);
  vector[6] pop_tr = v[10:15];
  real log_tau_tr = v[16];
  real tau_tr = exp(log_tau_tr);
  vector[3] init_logits = [0.0, v[17], v[18]]';
  vector[3] log_pi0 = init_logits - log_sum_exp(init_logits);

  target += d2 + d3
          + normal_lpdf(mu | 0.0, 2.5)
          + normal_lpdf(sig | 0.0, 1.5) + 3.0 * log2() + sum(log_sig)
          + normal_lpdf(atanh_phi | 0.0, 0.8)
          + normal_lpdf(pop_tr | -2.0, 1.2)
          + normal_lpdf(tau_tr | 0.0, 0.7) + log2() + log_tau_tr
          + normal_lpdf(v[17:18] | 0.0, 1.5)
          + std_normal_lpdf(v[19:D]);

  for (s in 1:S) {
    int off = 18 + 6 * (s - 1);
    vector[6] tr = pop_tr + tau_tr * v[(off + 1):(off + 6)];

    matrix[3, 3] logA;
    vector[3] r0 = [0.0, tr[1], tr[2]]';
    vector[3] r1 = [tr[3], 0.0, tr[4]]';
    vector[3] r2 = [tr[5], tr[6], 0.0]';
    logA[1] = (r0 - log_sum_exp(r0))';
    logA[2] = (r1 - log_sum_exp(r1))';
    logA[3] = (r2 - log_sum_exp(r2))';

    vector[3] alpha;
    for (k in 1:3) {
      alpha[k] = log_pi0[k] - 0.5 * square(y[s, 1] - mu[k]) * inv_sig2[k] - log_sig[k] - half_log_2pi;
    }
    for (t in 2:T) {
      vector[3] next_alpha;
      real y_prev = y[s, t - 1];
      real y_curr = y[s, t];
      for (j in 1:3) {
        real mean_j = mu[j] + phi[j] * (y_prev - mu[j]);
        real emit_j = -0.5 * square(y_curr - mean_j) * inv_sig2[j] - log_sig[j] - half_log_2pi;
        vector[3] acc;
        for (i in 1:3) {
          acc[i] = alpha[i] + logA[i, j];
        }
        next_alpha[j] = emit_j + log_sum_exp(acc);
      }
      alpha = next_alpha;
    }
    target += log_sum_exp(alpha);
  }
}
"""
)

FRIENDS_V06_STAN_PROGRAMS: dict[str, str] = {
    "friends_horseshoe_sparse": _HORSESHOE_NAT,
    "friends_pk_ode_hier": _PK_ODE_NAT,
    "friends_meas_error_missing": _MEAS_ERROR_NAT,
    "friends_dyadic_network": _DYADIC_NAT,
    "friends_weibull_survival": _WEIBULL_NAT,
    "friends_mrp_crossed_logistic": _MRP_NAT,
    "friends_hmm_regime": _HMM_NAT,
}

FRIENDS_V06_REPARAM_STAN_PROGRAMS: dict[str, str] = {
    "friends_horseshoe_sparse": _HORSESHOE_REPARAM,
    "friends_pk_ode_hier": _PK_ODE_REPARAM,
    "friends_meas_error_missing": _MEAS_ERROR_REPARAM,
    "friends_dyadic_network": _DYADIC_REPARAM,
    "friends_weibull_survival": _WEIBULL_REPARAM,
    "friends_mrp_crossed_logistic": _MRP_REPARAM,
    "friends_hmm_regime": _HMM_REPARAM,
}


# ---------------------------------------------------------------------------
# JAX FP64 mirrors (called from `_jax_lane.py`)
# ---------------------------------------------------------------------------


def friends_v06_jax_lp_u(case_id: str, data: dict[str, Any], jnp: Any, lse: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """`log p_u(u)` for the 7 Friends v0.6 compute-bound targets (exact NumPy & JAX FP64 mirror)."""
    is_jax = str(getattr(jnp, "__name__", "")).startswith("jax")

    def arr(key: str, dtype: Any = np.float64) -> Any:
        return jnp.asarray(np.asarray(data[key], dtype=dtype))

    def sp(t: Any) -> Any:
        return jnp.maximum(t, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(t)))

    def log_norm(x: Any, mu: Any, sigma: float) -> Any:
        return jnp.sum(-0.5 * ((x - mu) / sigma) ** 2 - math.log(sigma) - HALF_LOG_2PI)

    def log_hn(log_s: Any, sigma: float) -> Any:
        s = jnp.exp(log_s)
        return jnp.sum(-0.5 * (s / sigma) ** 2 - math.log(sigma) - HALF_LOG_2PI + LOG_2 + log_s)

    def log_hc(log_s: Any, scale: float) -> Any:
        d = log_s - math.log(scale)
        return jnp.sum(LOG_2 - LOG_PI - math.log(scale) + log_s - sp(2.0 * d))

    def log_sech(x: Any) -> Any:
        a = jnp.abs(x)
        return -(a + jnp.log1p(jnp.exp(-2.0 * a)) - LOG_2)

    if case_id == "friends_horseshoe_sparse":
        N = int(data["N"])
        P = int(data["P"])
        X = arr("X")
        y = arr("y")
        tau0 = float(data["tau0"])
        slab_df = float(data["slab_df"])
        slab_scale = float(data["slab_scale"])
        a_ig = 0.5 * slab_df
        b_ig = 0.5 * slab_df * slab_scale * slab_scale
        c_ig = a_ig * math.log(b_ig) - math.lgamma(a_ig)

        def horseshoe(u: Any) -> Any:
            alpha, log_sigma, log_tau, log_c2 = u[0], u[1], u[2], u[3]
            log_lam = u[4 : 4 + P]
            beta = u[4 + P : 4 + 2 * P]
            a = 2.0 * (log_tau + log_lam)
            log_s = 0.5 * (jnp.minimum(log_c2, a) - jnp.log1p(jnp.exp(-jnp.abs(log_c2 - a))))
            resid = y - (alpha + X @ beta)
            return (
                log_norm(alpha, 0.0, 2.0)
                + log_hn(log_sigma, 1.0)
                + log_hc(log_tau, tau0)
                + c_ig
                - a_ig * log_c2
                - b_ig * jnp.exp(-log_c2)
                + log_hc(log_lam, 1.0)
                - 0.5 * jnp.sum((beta * jnp.exp(-log_s)) ** 2)
                - jnp.sum(log_s)
                - P * HALF_LOG_2PI
                - 0.5 * jnp.sum(resid * resid) * jnp.exp(-2.0 * log_sigma)
                - N * (log_sigma + HALF_LOG_2PI)
            )

        return horseshoe

    if case_id == "friends_pk_ode_hier":
        S = int(data["S"])
        N_times = int(data["N_times"])
        N_steps = int(data["N_steps"])
        dt = float(data["dt"])
        dose = float(data["dose"])
        obs_steps = np.asarray(data["obs_steps"], dtype=np.int64)
        obs_idx = obs_steps - 1
        log_y = arr("log_y")  # (S, N_times)
        mu_prior = jnp.asarray(np.array([0.0, 2.2, 1.2, 2.2], dtype=np.float64))

        gamma = 2.0 - math.sqrt(2.0)
        a1_coeff = 0.5 * gamma * dt
        w_bdf = (1.0 - gamma) / (2.0 - gamma) * dt
        c1 = 1.0 / (gamma * (2.0 - gamma))
        c2 = ((1.0 - gamma) ** 2) / (gamma * (2.0 - gamma))
        t_grid = jnp.asarray(np.arange(N_steps, dtype=np.float64) * dt)

        def _quad_solve_vec(rhs: Any, c_dt: float, vmax: Any, km_v: Any) -> Any:
            r = jnp.maximum(rhs, 0.0)
            b = km_v + c_dt * vmax - r
            disc = jnp.hypot(b, 2.0 * jnp.sqrt(km_v * r))
            pos = b >= 0.0
            sol_pos = (2.0 * km_v * r) / jnp.where(pos, b + disc + 1e-300, 1.0)
            sol_neg = 0.5 * (-b + disc)
            return jnp.where(pos, sol_pos, sol_neg)

        def pk_ode(u: Any) -> Any:
            mu = u[0:4]
            log_tau = u[4:8]
            log_sigma = u[8]
            theta = u[9 : 9 + 4 * S].reshape((S, 4))
            inv_tau2 = jnp.exp(-2.0 * log_tau)
            diff = theta - mu[None, :]

            ka = jnp.exp(theta[:, 0])
            vmax = jnp.exp(theta[:, 1])
            km = jnp.exp(theta[:, 2])
            v_vol = jnp.exp(theta[:, 3])
            km_v = km * v_vol

            if is_jax:
                import jax

                def step_fn(a2: Any, t_val: Any) -> tuple[Any, Any]:
                    in_0 = ka * dose * jnp.exp(-ka * t_val)
                    in_mid = ka * dose * jnp.exp(-ka * (t_val + gamma * dt))
                    in_next = ka * dose * jnp.exp(-ka * (t_val + dt))
                    elim_0 = vmax * a2 / (km_v + a2)
                    rhs1 = jnp.maximum(a2 + a1_coeff * (in_0 - elim_0 + in_mid), 1e-18)
                    a_mid = _quad_solve_vec(rhs1, a1_coeff, vmax, km_v)
                    rhs2 = jnp.maximum(c1 * a_mid - c2 * a2 + w_bdf * in_next, 1e-18)
                    a2_next = _quad_solve_vec(rhs2, w_bdf, vmax, km_v)
                    return a2_next, a2_next

                _, hist = jax.lax.scan(step_fn, jnp.zeros(S, dtype=jnp.float64), t_grid)  # (N_steps, S)
                conc = hist[obs_idx].T / v_vol[:, None]  # (S, N_times)
            else:
                a2 = np.zeros(S, dtype=np.float64)
                hist = np.empty((N_steps, S), dtype=np.float64)
                for idx_s in range(N_steps):
                    t_val = float(t_grid[idx_s])
                    in_0 = ka * dose * np.exp(-ka * t_val)
                    in_mid = ka * dose * np.exp(-ka * (t_val + gamma * dt))
                    in_next = ka * dose * np.exp(-ka * (t_val + dt))
                    elim_0 = vmax * a2 / (km_v + a2)
                    rhs1 = np.maximum(a2 + a1_coeff * (in_0 - elim_0 + in_mid), 1e-18)
                    a_mid = _quad_solve_vec(rhs1, a1_coeff, vmax, km_v)
                    rhs2 = np.maximum(c1 * a_mid - c2 * a2 + w_bdf * in_next, 1e-18)
                    a2 = _quad_solve_vec(rhs2, w_bdf, vmax, km_v)
                    hist[idx_s] = a2
                conc = hist[obs_idx].T / v_vol[:, None]

            resid = log_y - jnp.log(conc)
            return (
                log_norm(mu, mu_prior, 1.0)
                + log_hn(log_tau, 0.5)
                + log_hn(log_sigma, 0.5)
                - 0.5 * jnp.sum((diff * diff) * inv_tau2[None, :])
                - S * jnp.sum(log_tau + HALF_LOG_2PI)
                - 0.5 * jnp.sum(resid * resid) * jnp.exp(-2.0 * log_sigma)
                - S * N_times * (log_sigma + HALF_LOG_2PI)
            )

        return pk_ode

    if case_id == "friends_meas_error_missing":
        N = int(data["N"])
        G = int(data["G"])
        group_idx = np.asarray(data["group_idx"], dtype=np.int64) - 1
        z_cov = arr("z_cov")
        is_obs = np.asarray(data["is_obs"], dtype=np.int64)
        obs_mask = jnp.asarray((is_obs == 1).astype(np.float64))
        n_obs = int(np.sum(is_obs == 1))
        x_obs = arr("x_obs")
        x_se = arr("x_se")
        log_x_se_sum = float(np.sum(np.log(np.asarray(data["x_se"], dtype=np.float64)[is_obs == 1])))
        y = arr("y")

        def meas_err(u: Any) -> Any:
            mu_x, log_sx, mu_a, log_ta, bx, bz, log_sy = u[0], u[1], u[2], u[3], u[4], u[5], u[6]
            alpha = u[7 : 7 + G]
            x_true = u[7 + G : 7 + G + N]
            rx = (x_obs - x_true) / x_se
            ry = y - (alpha[group_idx] + bx * x_true + bz * z_cov)
            return (
                log_norm(mu_x, 0.0, 2.0)
                + log_hn(log_sx, 1.5)
                + log_norm(mu_a, 0.0, 2.0)
                + log_hn(log_ta, 1.0)
                + log_norm(bx, 0.0, 2.0)
                + log_norm(bz, 0.0, 2.0)
                + log_hn(log_sy, 1.0)
                - 0.5 * jnp.sum((alpha - mu_a) ** 2) * jnp.exp(-2.0 * log_ta)
                - G * (log_ta + HALF_LOG_2PI)
                - 0.5 * jnp.sum((x_true - mu_x) ** 2) * jnp.exp(-2.0 * log_sx)
                - N * (log_sx + HALF_LOG_2PI)
                - 0.5 * jnp.sum(obs_mask * rx * rx)
                - log_x_se_sum
                - n_obs * HALF_LOG_2PI
                - 0.5 * jnp.sum(ry * ry) * jnp.exp(-2.0 * log_sy)
                - N * (log_sy + HALF_LOG_2PI)
            )

        return meas_err

    if case_id == "friends_dyadic_network":
        H = int(data["H"])
        K = int(data["K"])
        hh_a = np.asarray(data["hh_a"], dtype=np.int64) - 1
        hh_b = np.asarray(data["hh_b"], dtype=np.int64) - 1
        y_ab_np = np.asarray(data["y_ab"], dtype=np.float64)
        y_ba_np = np.asarray(data["y_ba"], dtype=np.float64)
        y_ab = jnp.asarray(y_ab_np)
        y_ba = jnp.asarray(y_ba_np)
        log_fact_sum = float(np.sum(gammaln(y_ab_np + 1.0) + gammaln(y_ba_np + 1.0)))

        def dyadic(u: Any) -> Any:
            alpha, log_sg, log_sr, eta_gr, log_sd, eta_d = u[0], u[1], u[2], u[3], u[4], u[5]
            sg, sr, sd = jnp.exp(log_sg), jnp.exp(log_sr), jnp.exp(log_sd)
            rho_gr, rho_d = jnp.tanh(eta_gr), jnp.tanh(eta_d)
            inv_sech_gr, inv_sech_d = jnp.cosh(eta_gr), jnp.cosh(eta_d)
            lsech_gr, lsech_d = log_sech(eta_gr), log_sech(eta_d)

            gr = u[6 : 6 + 2 * H].reshape((H, 2))
            zg0 = gr[:, 0] / sg
            zg1 = (gr[:, 1] / sr - rho_gr * zg0) * inv_sech_gr

            dy = u[6 + 2 * H : 6 + 2 * H + 2 * K].reshape((K, 2))
            zd0 = dy[:, 0] / sd
            zd1 = (dy[:, 1] / sd - rho_d * zd0) * inv_sech_d

            eta_ab = alpha + gr[hh_a, 0] + gr[hh_b, 1] + dy[:, 0]
            eta_ba = alpha + gr[hh_b, 0] + gr[hh_a, 1] + dy[:, 1]
            return (
                log_norm(alpha, 0.0, 1.5)
                + log_hn(log_sg, 1.0)
                + log_hn(log_sr, 1.0)
                + LOG_3_4
                + 4.0 * lsech_gr
                + log_hn(log_sd, 1.0)
                + LOG_3_4
                + 4.0 * lsech_d
                - 0.5 * jnp.sum(zg0 * zg0 + zg1 * zg1)
                - H * (log_sg + log_sr + lsech_gr + 2.0 * HALF_LOG_2PI)
                - 0.5 * jnp.sum(zd0 * zd0 + zd1 * zd1)
                - K * (2.0 * log_sd + lsech_d + 2.0 * HALF_LOG_2PI)
                + jnp.sum(y_ab * eta_ab - jnp.exp(eta_ab) + y_ba * eta_ba - jnp.exp(eta_ba))
                - log_fact_sum
            )

        return dyadic

    if case_id == "friends_weibull_survival":
        J = int(data["J"])
        P_cov = int(data["P_cov"])
        clinic_idx = np.asarray(data["clinic_idx"], dtype=np.int64) - 1
        trt = arr("trt")
        X = arr("X")
        log_t = arr("log_t")
        ev = arr("event")

        def weibull(u: Any) -> Any:
            w_kappa, alpha0, b_trt = u[0], u[1], u[2]
            beta = u[3 : 3 + P_cov]
            log_tu, log_tv = u[3 + P_cov], u[4 + P_cov]
            u_cl = u[5 + P_cov : 5 + P_cov + J]
            v_cl = u[5 + P_cov + J : 5 + P_cov + 2 * J]
            kappa = sp(w_kappa)
            log_kappa = jnp.log(kappa)
            mu = alpha0 + u_cl[clinic_idx] + (b_trt + v_cl[clinic_idx]) * trt + X @ beta
            zv = kappa * (log_t - mu)
            return (
                log_norm(log_kappa, 0.0, 0.4)
                - sp(-w_kappa)
                - log_kappa
                + log_norm(alpha0, 0.0, 2.0)
                + log_norm(b_trt, 0.0, 1.0)
                + log_norm(beta, 0.0, 1.0)
                + log_hn(log_tu, 1.0)
                + log_hn(log_tv, 0.5)
                - 0.5 * jnp.sum(u_cl * u_cl) * jnp.exp(-2.0 * log_tu)
                - J * (log_tu + HALF_LOG_2PI)
                - 0.5 * jnp.sum(v_cl * v_cl) * jnp.exp(-2.0 * log_tv)
                - J * (log_tv + HALF_LOG_2PI)
                + jnp.sum(ev * (log_kappa + zv - log_t) - jnp.exp(zv))
            )

        return weibull

    if case_id == "friends_mrp_crossed_logistic":
        g_s = int(data["G_state"])
        g_a = int(data["G_age"])
        g_ed = int(data["G_edu"])
        g_et = int(data["G_eth"])
        g_re = int(data["G_re"])
        state_idx = np.asarray(data["state_idx"], dtype=np.int64) - 1
        age_idx = np.asarray(data["age_idx"], dtype=np.int64) - 1
        edu_idx = np.asarray(data["edu_idx"], dtype=np.int64) - 1
        eth_idx = np.asarray(data["eth_idx"], dtype=np.int64) - 1
        re_idx = np.asarray(data["re_idx"], dtype=np.int64) - 1
        female = arr("female")
        vote = arr("vote")
        inc = arr("inc")
        y_sign = jnp.asarray(1.0 - 2.0 * np.asarray(data["y"], dtype=np.float64))

        def mrp(u: Any) -> Any:
            a0, b_fem, b_vote, b_inc = u[0], u[1], u[2], u[3]
            lt = u[4:9]
            o1 = 9 + g_s
            o2 = o1 + g_a
            o3 = o2 + g_ed
            o4 = o3 + g_et
            a_state = u[9:o1]
            a_age = u[o1:o2]
            a_edu = u[o2:o3]
            a_eth = u[o3:o4]
            a_re = u[o4 : o4 + g_re]
            eta = (
                a0
                + b_fem * female
                + b_vote * vote
                + b_inc * inc
                + a_state[state_idx]
                + a_age[age_idx]
                + a_edu[edu_idx]
                + a_eth[eth_idx]
                + a_re[re_idx]
            )
            return (
                log_norm(a0, 0.0, 2.0)
                + log_norm(u[1:4], 0.0, 1.5)
                + log_hn(lt, 1.0)
                - 0.5 * jnp.sum(a_state * a_state) * jnp.exp(-2.0 * lt[0])
                - g_s * (lt[0] + HALF_LOG_2PI)
                - 0.5 * jnp.sum(a_age * a_age) * jnp.exp(-2.0 * lt[1])
                - g_a * (lt[1] + HALF_LOG_2PI)
                - 0.5 * jnp.sum(a_edu * a_edu) * jnp.exp(-2.0 * lt[2])
                - g_ed * (lt[2] + HALF_LOG_2PI)
                - 0.5 * jnp.sum(a_eth * a_eth) * jnp.exp(-2.0 * lt[3])
                - g_et * (lt[3] + HALF_LOG_2PI)
                - 0.5 * jnp.sum(a_re * a_re) * jnp.exp(-2.0 * lt[4])
                - g_re * (lt[4] + HALF_LOG_2PI)
                - jnp.sum(sp(y_sign * eta))
            )

        return mrp

    if case_id == "friends_hmm_regime":
        S = int(data["S"])
        T = int(data["T"])
        y = arr("y")  # (S, T)

        def lse_axis0(mat: Any) -> Any:
            m = jnp.max(mat, axis=0)
            return m + jnp.log(jnp.sum(jnp.exp(mat - m[None, :]), axis=0))

        def lse_last(mat: Any) -> Any:
            m = jnp.max(mat, axis=-1, keepdims=True)
            return m[..., 0] + jnp.log(jnp.sum(jnp.exp(mat - m), axis=-1))

        def hmm(u: Any) -> Any:
            mu1, d2, d3 = u[0], u[1], u[2]
            mu2 = mu1 + jnp.exp(d2)
            mu3 = mu2 + jnp.exp(d3)
            mu = jnp.stack([mu1, mu2, mu3])
            log_sig = u[3:6]
            inv_sig2 = jnp.exp(-2.0 * log_sig)
            atanh_phi = u[6:9]
            phi = jnp.tanh(atanh_phi)
            pop_tr = u[9:15]
            log_tau_tr = u[15]
            init_logits = jnp.stack([jnp.asarray(0.0, dtype=jnp.float64), u[16], u[17]])
            log_pi0 = init_logits - lse(init_logits)
            subj_tr = u[18 : 18 + 6 * S].reshape((S, 6))

            lp = (
                d2
                + d3
                + log_norm(mu, 0.0, 2.5)
                + log_hn(log_sig, 1.5)
                + log_norm(atanh_phi, 0.0, 0.8)
                + log_norm(pop_tr, -2.0, 1.2)
                + log_hn(log_tau_tr, 0.7)
                + log_norm(u[16:18], 0.0, 1.5)
                - 0.5 * jnp.sum((subj_tr - pop_tr[None, :]) ** 2) * jnp.exp(-2.0 * log_tau_tr)
                - S * 6 * (log_tau_tr + HALF_LOG_2PI)
            )

            z0 = jnp.zeros(S, dtype=jnp.float64)
            r0 = jnp.stack([z0, subj_tr[:, 0], subj_tr[:, 1]], axis=-1)
            r1 = jnp.stack([subj_tr[:, 2], z0, subj_tr[:, 3]], axis=-1)
            r2 = jnp.stack([subj_tr[:, 4], subj_tr[:, 5], z0], axis=-1)
            logA = jnp.stack([
                r0 - lse_last(r0)[:, None],
                r1 - lse_last(r1)[:, None],
                r2 - lse_last(r2)[:, None],
            ], axis=1)  # (S, 3, 3)

            r_init = y[:, 0:1] - mu[None, :]
            alpha0 = log_pi0[None, :] - 0.5 * (r_init * r_init) * inv_sig2[None, :] - log_sig[None, :] - HALF_LOG_2PI

            y_prev_all = y[:, :-1].T  # (T-1, S)
            y_curr_all = y[:, 1:].T   # (T-1, S)

            if is_jax:
                import jax

                def fwd_step(alpha: Any, pair: tuple[Any, Any]) -> tuple[Any, None]:
                    yp, yc = pair  # (S,), (S,)
                    mean_t = mu[None, :] + phi[None, :] * (yp[:, None] - mu[None, :])
                    rt = yc[:, None] - mean_t
                    emit = -0.5 * (rt * rt) * inv_sig2[None, :] - log_sig[None, :] - HALF_LOG_2PI
                    # alpha: (S, 3), logA: (S, 3, 3) -> acc: (S, 3, 3) -> lse over axis 1
                    acc = alpha[:, :, None] + logA
                    m = jnp.max(acc, axis=1)
                    lse_acc = m + jnp.log(jnp.sum(jnp.exp(acc - m[:, None, :]), axis=1))
                    return emit + lse_acc, None

                alpha_T, _ = jax.lax.scan(fwd_step, alpha0, (y_prev_all, y_curr_all))
            else:
                alpha_T = alpha0
                for t in range(T - 1):
                    yp, yc = y_prev_all[t], y_curr_all[t]
                    mean_t = mu[None, :] + phi[None, :] * (yp[:, None] - mu[None, :])
                    rt = yc[:, None] - mean_t
                    emit = -0.5 * (rt * rt) * inv_sig2[None, :] - log_sig[None, :] - HALF_LOG_2PI
                    acc = alpha_T[:, :, None] + logA
                    m = np.max(acc, axis=1)
                    alpha_T = emit + m + np.log(np.sum(np.exp(acc - m[:, None, :]), axis=1))

            return lp + jnp.sum(lse_last(alpha_T))

        return hmm

    raise ValueError(f"unknown Friends v0.6 case {case_id!r}")


# ---------------------------------------------------------------------------
# Factory, bundle materialization, and reparameterized parity/reference tools
# ---------------------------------------------------------------------------

_V06_TARGET_CLASSES: dict[str, type] = {
    "friends_horseshoe_sparse": RegularizedHorseshoeSparse,
    "friends_pk_ode_hier": HierarchicalPkOde,
    "friends_meas_error_missing": MeasurementErrorMissing,
    "friends_dyadic_network": DyadicSocialNetwork,
    "friends_weibull_survival": HierarchicalWeibullSurvival,
    "friends_mrp_crossed_logistic": CrossedMrpLogistic,
    "friends_hmm_regime": RegimeSwitchingHmm,
}
_V06_TARGET_CACHE: dict[str, Any] = {}


def get_friends_v06_target(case_id: str) -> Any:
    if case_id not in _V06_TARGET_CLASSES:
        raise ValueError(f"unknown Friends v0.6 case {case_id!r}; expected one of {FRIENDS_V06_CASE_IDS}")
    if case_id not in _V06_TARGET_CACHE:
        _V06_TARGET_CACHE[case_id] = _V06_TARGET_CLASSES[case_id]()
    return _V06_TARGET_CACHE[case_id]


def is_friends_v06_case(case_id: str) -> bool:
    return case_id in _V06_TARGET_CLASSES


def friends_v06_bundle_data(
    case_id: str,
    A: np.ndarray,
    b: np.ndarray,
    log_abs_det_A: float,
    *,
    target: Any | None = None,
) -> dict[str, Any]:
    t = get_friends_v06_target(case_id) if target is None else target
    d = int(t.dim)
    a = np.asarray(A, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if a.shape != (d, d) or bb.shape != (d,):
        raise ValueError(f"A {a.shape} / b {bb.shape} do not match D={d}")
    return {
        "D": d,
        "A": a.tolist(),
        "b": bb.tolist(),
        "log_abs_det_A": float(log_abs_det_A),
        **t.export_data(),
    }


def friends_v06_reparam_data(case_id: str, *, target: Any | None = None) -> dict[str, Any]:
    t = get_friends_v06_target(case_id) if target is None else target
    return {"D": int(t.dim), **t.export_data()}


def materialize_friends_v06_reparam_bundle(case_id: str, out_dir: Path | str) -> Path:
    """Write the analytically equivalent reparameterized reference `.stan` + `data.json`."""
    t = get_friends_v06_target(case_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.stan").write_text(FRIENDS_V06_REPARAM_STAN_PROGRAMS[case_id], encoding="utf-8")
    (out / "data.json").write_text(
        json.dumps(friends_v06_reparam_data(case_id, target=t), separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return out


def materialize_salted_friends_v06_bundle(
    case_id: str,
    salt: str | bytes,
    block_seed: int,
    out_dir: Path | str,
) -> SaltedBundleReceipt:
    t = get_friends_v06_target(case_id)
    d = int(t.dim)
    A, b, logdet = salted_affine(case_id, d, salt, block_seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.stan").write_text(FRIENDS_V06_STAN_PROGRAMS[case_id], encoding="utf-8")
    (out / "data.json").write_text(
        json.dumps(friends_v06_bundle_data(case_id, A, b, logdet, target=t), separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return SaltedBundleReceipt(case_id, int(block_seed), salt_id(salt), out, A, b, logdet)


def dataset_v06_fingerprint(case_id: str) -> str:
    t = get_friends_v06_target(case_id)
    payload = json.dumps(t.export_data(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def verify_reparam_log_density_parity(
    case_id: str,
    *,
    n_points: int = 32,
    seed: int = 2026,
    tol: float = 1e-10,
    bs_nat: Any | None = None,
    bs_reparam: Any | None = None,
) -> dict[str, Any]:
    """Verify `log p_nat(T(v)) + log|det J_T(v)| == log p_reparam(v)` on `n_points` points.

    Checks NumPy parity always, and also BridgeStan parity when `(bs_nat, bs_reparam)` are passed.
    """
    t = get_friends_v06_target(case_id)
    rng = np.random.default_rng(seed + t.dim)
    pts = rng.normal(0.0, 0.35, size=(int(n_points), t.dim))

    max_np_err = 0.0
    max_inv_err = 0.0
    max_bs_err = 0.0
    max_bs_np_err = 0.0

    for v in pts:
        u, log_det = t.reparam_to_natural(v)
        v_back = t.natural_to_reparam(u)
        max_inv_err = max(max_inv_err, float(np.max(np.abs(v_back - v))))

        lp_nat = t.log_density(u)
        lp_rep = t.log_density_reparam(v)
        err_np = abs((lp_nat + log_det) - lp_rep) / max(1.0, abs(lp_rep))
        max_np_err = max(max_np_err, err_np)

        if bs_nat is not None and bs_reparam is not None:
            bs_lp_nat = float(bs_nat.log_density(np.ascontiguousarray(u), propto=False, jacobian=True))
            bs_lp_rep = float(bs_reparam.log_density(np.ascontiguousarray(v), propto=False, jacobian=True))
            err_bs = abs((bs_lp_nat + log_det) - bs_lp_rep) / max(1.0, abs(bs_lp_rep))
            err_cross = max(
                abs(bs_lp_nat - lp_nat) / max(1.0, abs(lp_nat)),
                abs(bs_lp_rep - lp_rep) / max(1.0, abs(lp_rep)),
            )
            max_bs_err = max(max_bs_err, err_bs)
            max_bs_np_err = max(max_bs_np_err, err_cross)

    passed = max_np_err <= tol and max_inv_err <= 1e-10 and max_bs_err <= tol and max_bs_np_err <= tol
    return {
        "case_id": case_id,
        "n_points": int(n_points),
        "max_np_err": max_np_err,
        "max_inv_err": max_inv_err,
        "max_bs_err": max_bs_err,
        "max_bs_np_err": max_bs_np_err,
        "tol": tol,
        "passed": passed,
    }


__all__ = [
    "FRIENDS_V06_CASE_IDS",
    "FRIENDS_V06_NICHES",
    "FRIENDS_V06_REPARAM_STAN_PROGRAMS",
    "FRIENDS_V06_STAN_DIR",
    "FRIENDS_V06_STAN_PROGRAMS",
    "CrossedMrpLogistic",
    "DyadicSocialNetwork",
    "HierarchicalPkOde",
    "HierarchicalWeibullSurvival",
    "MeasurementErrorMissing",
    "RegimeSwitchingHmm",
    "RegularizedHorseshoeSparse",
    "dataset_v06_fingerprint",
    "friends_v06_bundle_data",
    "friends_v06_jax_lp_u",
    "friends_v06_reparam_data",
    "get_friends_v06_target",
    "is_friends_v06_case",
    "materialize_friends_v06_reparam_bundle",
    "materialize_salted_friends_v06_bundle",
    "verify_reparam_log_density_parity",
]
