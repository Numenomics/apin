"""Lane S rewind task, base (BUGGY): C3 transport with wrong inverse formula (multiplies instead of divides by delta)."""

from __future__ import annotations

import numpy as np

requires = ["grad"]


def forward(transport_tuning, z):
    z_arr = np.asarray(z, dtype=np.float64)
    delta = transport_tuning["delta"]
    scale = transport_tuning["scale"]
    u = delta * np.arcsinh(z_arr)
    theta = transport_tuning["loc"] + scale * np.sinh(u)
    ldj = float(np.sum(np.log(scale * delta) + np.log(np.cosh(u)) - 0.5 * np.log1p(z_arr * z_arr)))
    return theta, ldj


def pullback_grad(transport_tuning, z, grad_theta):
    z_arr = np.asarray(z, dtype=np.float64)
    delta = transport_tuning["delta"]
    scale = transport_tuning["scale"]
    u = delta * np.arcsinh(z_arr)
    inv_r = 1.0 / np.sqrt(1.0 + z_arr * z_arr)
    dtheta_dz = scale * delta * np.cosh(u) * inv_r
    dldj_dz = delta * np.tanh(u) * inv_r - z_arr / (1.0 + z_arr * z_arr)
    return dtheta_dz * np.asarray(grad_theta, dtype=np.float64) + dldj_dz


def inverse(transport_tuning, theta):
    y = (np.asarray(theta, dtype=np.float64) - transport_tuning["loc"]) / transport_tuning["scale"]
    # BUG: multiplies by delta instead of dividing by delta
    return np.sinh(np.arcsinh(y) * transport_tuning["delta"])


def adapt_transport(oracle, budget, rng):
    d = int(oracle.dim)
    x0 = np.zeros(d, dtype=np.float64)
    oracle.log_density_gradient(x0)
    return {
        "eps": 0.35,
        "loc": np.zeros(d, dtype=np.float64),
        "scale": np.ones(d, dtype=np.float64),
        "delta": np.full(d, 1.4, dtype=np.float64),
    }, x0
