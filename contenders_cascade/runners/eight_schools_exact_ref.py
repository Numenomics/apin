"""Exact 1D Gauss-Legendre quadrature reference solver for centered Eight Schools.

Model (`apin/models/eight_schools_centered.stan` + `apin/data/eight_schools.json`):
    y = [28, 8, -3, 7, -1, 1, 18, 12]
    sigma = [15, 10, 16, 11, 9, 11, 10, 18]
    tau ~ half-Cauchy(0, 5)
    mu ~ Normal(0, 5)
    theta_j | mu, tau ~ Normal(mu, tau)
    y_j | theta_j, sigma_j ~ Normal(theta_j, sigma_j)

Because (mu, theta) are jointly Gaussian given tau, p(y | tau) and p(theta_1 | y, tau)
have exact closed forms, reducing the full posterior to 1D integration over u = log(tau).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

EIGHT_SCHOOLS_Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
EIGHT_SCHOOLS_SIGMA = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64)
MU_PRIOR_SD = 5.0
TAU_PRIOR_SCALE = 5.0


@dataclass(frozen=True)
class EightSchoolsExactRef:
    """Exact 1D quadrature reference quantities for Eight Schools."""

    u_grid: np.ndarray
    tau_grid: np.ndarray
    quad_weights: np.ndarray
    log_p_u: np.ndarray
    p_u: np.ndarray
    p_tau: np.ndarray
    log_z: float
    prob_tau_lt_1: float
    mean_tau: float
    mean_log_tau: float
    sd_log_tau: float
    mean_theta1: float
    sd_theta1: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "log_z": self.log_z,
            "prob_tau_lt_1": self.prob_tau_lt_1,
            "mean_tau": self.mean_tau,
            "mean_log_tau": self.mean_log_tau,
            "sd_log_tau": self.sd_log_tau,
            "mean_theta1": self.mean_theta1,
            "sd_theta1": self.sd_theta1,
        }


def _conditional_stats(
    tau: np.ndarray,
    y: np.ndarray = EIGHT_SCHOOLS_Y,
    sigma: np.ndarray = EIGHT_SCHOOLS_SIGMA,
    mu_prior_sd: float = MU_PRIOR_SD,
    tau_prior_scale: float = TAU_PRIOR_SCALE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (log_unnorm_p_u, mu_hat, mu_var, theta1_mean, theta1_var) for vector tau > 0."""
    tau2 = tau * tau
    var_y = sigma[None, :] ** 2 + tau2[:, None]  # (N, J)
    w = 1.0 / var_y  # (N, J)

    prior_prec_mu = 1.0 / (mu_prior_sd ** 2)
    lambda_mu = prior_prec_mu + np.sum(w, axis=1)  # (N,)
    mu_var = 1.0 / lambda_mu
    mu_hat = np.sum(w * y[None, :], axis=1) * mu_var

    # Marginal log p(y | tau)
    log_py_given_tau = (
        -0.5 * np.sum(np.log(2.0 * math.pi * var_y) + w * (y[None, :] ** 2), axis=1)
        - 0.5 * np.log((mu_prior_sd ** 2) * lambda_mu)
        + 0.5 * lambda_mu * (mu_hat ** 2)
    )

    # half-Cauchy(0, scale) prior on tau + Jacobian d(tau)/d(log tau) = tau
    log_prior_tau = math.log(2.0 / (math.pi * tau_prior_scale)) - np.log1p((tau / tau_prior_scale) ** 2)
    log_unnorm_p_u = log_py_given_tau + log_prior_tau + np.log(tau)

    # Exact conditional Gaussian moments of theta_1 | y, tau
    s1_sq = sigma[0] ** 2
    denom1 = s1_sq + tau2
    shrink1 = s1_sq / denom1
    theta1_mean = (1.0 - shrink1) * y[0] + shrink1 * mu_hat
    theta1_var = (s1_sq * tau2) / denom1 + (shrink1 ** 2) * mu_var

    return log_unnorm_p_u, mu_hat, mu_var, theta1_mean, theta1_var


def _composite_gauss_legendre(a: float, b: float, n_panels: int, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and weights on [a, b]."""
    xi, wi = leggauss(n_nodes)
    edges = np.linspace(a, b, n_panels + 1, dtype=np.float64)
    half_h = 0.5 * (edges[1:] - edges[:-1])
    mids = 0.5 * (edges[1:] + edges[:-1])
    nodes = mids[:, None] + half_h[:, None] * xi[None, :]
    weights = half_h[:, None] * wi[None, :]
    return nodes.ravel(), weights.ravel()


def solve_eight_schools_exact(
    *,
    u_min: float = -22.0,
    u_max: float = 12.0,
    n_panels: int = 128,
    n_nodes: int = 32,
    y: np.ndarray = EIGHT_SCHOOLS_Y,
    sigma: np.ndarray = EIGHT_SCHOOLS_SIGMA,
) -> EightSchoolsExactRef:
    """Compute exact 1D composite Gauss-Legendre reference moments & marginals.

    Splits the integration interval at u = 0 (tau = 1) so P(tau < 1 | y) has
    no boundary discontinuity error inside a panel.
    """
    if not (u_min < 0.0 < u_max):
        raise ValueError(f"Expected u_min < 0 < u_max, got [{u_min}, {u_max}]")

    n_left = max(16, int(round(n_panels * (0.0 - u_min) / (u_max - u_min))))
    n_right = max(16, n_panels - n_left)
    u_left, w_left = _composite_gauss_legendre(u_min, 0.0, n_left, n_nodes)
    u_right, w_right = _composite_gauss_legendre(0.0, u_max, n_right, n_nodes)

    u_grid = np.concatenate([u_left, u_right])
    quad_w = np.concatenate([w_left, w_right])
    tau_grid = np.exp(u_grid)

    log_unnorm, _mu_hat, _mu_var, th1_mean, th1_var = _conditional_stats(tau_grid, y=y, sigma=sigma)

    # Normalize in log-space for numerical stability
    log_z = float(logsumexp(log_unnorm + np.log(quad_w)))
    log_p_u = log_unnorm - log_z
    p_u = np.exp(log_p_u)
    p_tau = p_u / tau_grid

    prob_tau_lt_1 = float(np.sum(w_left * p_u[: len(u_left)]))
    mean_tau = float(np.sum(quad_w * p_u * tau_grid))
    mean_log_tau = float(np.sum(quad_w * p_u * u_grid))
    var_log_tau = float(np.sum(quad_w * p_u * ((u_grid - mean_log_tau) ** 2)))
    sd_log_tau = math.sqrt(max(0.0, var_log_tau))

    mean_theta1 = float(np.sum(quad_w * p_u * th1_mean))
    var_theta1 = float(np.sum(quad_w * p_u * (th1_var + (th1_mean - mean_theta1) ** 2)))
    sd_theta1 = math.sqrt(max(0.0, var_theta1))

    return EightSchoolsExactRef(
        u_grid=u_grid,
        tau_grid=tau_grid,
        quad_weights=quad_w,
        log_p_u=log_p_u,
        p_u=p_u,
        p_tau=p_tau,
        log_z=log_z,
        prob_tau_lt_1=prob_tau_lt_1,
        mean_tau=mean_tau,
        mean_log_tau=mean_log_tau,
        sd_log_tau=sd_log_tau,
        mean_theta1=mean_theta1,
        sd_theta1=sd_theta1,
    )


def compute_theta1_log_tau_contour_grid(
    ref: EightSchoolsExactRef,
    *,
    theta1_min: float = -25.0,
    theta1_max: float = 45.0,
    n_theta1: int = 200,
    log_tau_min: float = -6.0,
    log_tau_max: float = 4.0,
    n_log_tau: int = 200,
    y: np.ndarray = EIGHT_SCHOOLS_Y,
    sigma: np.ndarray = EIGHT_SCHOOLS_SIGMA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 2D joint log-density log p(theta_1, log tau | y) on a meshgrid.

    Returns (theta1_vec, log_tau_vec, log_density_grid) where `log_density_grid`
    has shape `(n_log_tau, n_theta1)` (suitable for `contour(theta1_vec, log_tau_vec, Z)`).
    """
    theta1_vec = np.linspace(theta1_min, theta1_max, n_theta1, dtype=np.float64)
    log_tau_vec = np.linspace(log_tau_min, log_tau_max, n_log_tau, dtype=np.float64)
    tau_vec = np.exp(log_tau_vec)

    log_unnorm, _mu_hat, _mu_var, th1_mean, th1_var = _conditional_stats(tau_vec, y=y, sigma=sigma)
    log_p_u = log_unnorm - ref.log_z  # (n_log_tau,)

    diff = theta1_vec[None, :] - th1_mean[:, None]  # (n_log_tau, n_theta1)
    log_p_th1_given_u = -0.5 * np.log(2.0 * math.pi * th1_var[:, None]) - 0.5 * (diff ** 2) / th1_var[:, None]
    log_joint = log_p_u[:, None] + log_p_th1_given_u
    return theta1_vec, log_tau_vec, log_joint


if __name__ == "__main__":
    ref = solve_eight_schools_exact()
    print(json.dumps(ref.to_summary_dict(), indent=2))
