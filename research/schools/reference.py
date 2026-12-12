"""Posterior moments in physical coordinates and log-scale CDF checkpoints."""

import itertools

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_legendre

from research.design import SIGMA, Y
from research.peers import N

# log(tau) = -2, -1, 0, 1, 2. Zero also measures P(tau < 1).
CUTS = np.arange(-2, 3, dtype=float)
LIMITS = {"mean": 0.18, "sd": 0.18, "log_tau_cdf": 0.06, "small_tau": 0.05}


def moments(weight, tau, mean, variance):
    # Insert tau between mu and the eight effects.
    m = np.insert(mean, 1, tau)
    return weight * np.r_[1, m, m**2 + np.insert(variance, 1, 0)]


def log_integrand(u, y=Y, historical=False):
    mu_sd = 5.0 if historical else 10.0
    tau = np.exp(u)
    v = SIGMA**2 + tau**2
    mu_var = 1 / (1 / mu_sd**2 + np.sum(1 / v))
    mu = mu_var * np.sum(y / v)
    # Complete the square in mu. Drop constants independent of tau.
    q = np.sum((y - mu) ** 2 / v) + (mu / mu_sd) ** 2
    q += 2 * np.log1p((tau / 5) ** 2) if historical else (tau / 5) ** 2
    weight = tau * np.sqrt(mu_var / np.prod(v)) * np.exp(-q / 2)
    a = SIGMA**2 / v
    theta = a * mu + (1 - a) * y
    theta_var = a * tau**2 + a**2 * mu_var
    return moments(weight, tau, np.r_[mu, theta], np.r_[mu_var, theta_var])


def direct_integrand(tau, y=Y, historical=False):
    # Independent check via joint Gaussian conditioning on all observations.
    prior = (25.0 if historical else 100.0) + np.diag([0.0] + [tau**2] * 8)
    cov = prior[1:, 1:] + np.diag(SIGMA**2)
    gain = np.linalg.solve(cov, prior[1:]).T
    mean = gain @ y
    variance = np.diag(prior - gain @ prior[1:])
    q = y @ np.linalg.solve(cov, y)
    weight = np.exp(-q / 2) / np.sqrt(np.linalg.det(cov))
    weight *= 1 / (1 + (tau / 5) ** 2) if historical else np.exp(-0.5 * (tau / 5) ** 2)
    return moments(weight, tau, mean, variance)


def reference(y=Y, historical=False):
    nodes, weights = roots_legendre(64)
    edges = np.r_[-35, CUTS, 20.0 if historical else np.log(60)]
    bins = []
    for lo, hi in itertools.pairwise(edges):
        half = (hi - lo) / 2
        values = [log_integrand(lo + half * (1 + x), y, historical) for x in nodes]
        bins.append(half * (weights @ values))
    bounds = np.r_[0, np.exp(CUTS), np.inf]
    check = [
        quad_vec(
            direct_integrand, lo, hi, args=(y, historical), epsabs=1e-20, epsrel=1e-10
        )[0]
        for lo, hi in itertools.pairwise(bounds)
    ]
    # The two unnormalized densities differ by the prior SD of mu.
    total = np.sum(bins, axis=0)
    discrepancy = (
        np.max(np.abs(np.asarray(bins) - (5 if historical else 10) * np.asarray(check)))
        / total[0]
    )
    if not np.isfinite(discrepancy) or discrepancy > 1e-7:
        raise ValueError(f"quadrature disagreement {discrepancy}")
    mean = total[1:11] / total[0]
    sd = np.sqrt(total[11:] / total[0] - mean**2)
    cdf = np.cumsum(np.asarray(bins)[:-1, 0]) / total[0]
    return {
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        "log_tau_cdf": cdf.tolist(),
        "small_tau": float(cdf[2]),
        "quadrature_error": float(discrepancy),
    }


def score(x, noncentered, ref):
    if x.shape != (N, 10) or not np.isfinite(x).all():
        raise ValueError("incomplete or nonfinite draws")
    with np.errstate(over="raise", invalid="raise"):
        tau = np.exp(x[:, 1:2])
        theta = x[:, 2:]
        if noncentered:
            theta = x[:, :1] + tau * theta
        physical = np.column_stack((x[:, 0], tau, theta))
        mean = physical.mean(axis=0)
        sd = physical.std(axis=0, ddof=1)
        cdf = (x[:, 1:2] < CUTS).mean(axis=0)
        errors = {
            "mean": float(np.max(abs(mean - ref["mean"]) / ref["sd"])),
            "sd": float(np.max(abs(sd / ref["sd"] - 1))),
            "log_tau_cdf": float(np.max(abs(cdf - ref["log_tau_cdf"]))),
            "small_tau": float(abs(cdf[2] - ref["small_tau"])),
        }
    if not np.isfinite(list(errors.values())).all():
        raise ValueError("nonfinite error")
    return {
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        "log_tau_cdf": cdf.tolist(),
        "small_tau": float(cdf[2]),
        "errors": errors,
        "accurate": all(errors[k] <= v for k, v in LIMITS.items()),
    }
