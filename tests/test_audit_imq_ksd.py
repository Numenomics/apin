"""Parity and adversarial tests for BLAS-3 Gram `_weighted_imq_ksd` in `apin_eval.audit`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from apin_eval.audit import _weighted_imq_ksd


def _reference_weighted_imq_ksd(
    draws: np.ndarray,
    grads: np.ndarray,
    weights: np.ndarray,
    *,
    max_points: int = 180,
) -> float:
    """Exact original 3D-broadcast reference implementation of `_weighted_imq_ksd`."""
    n, d = draws.shape
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        x = draws[idx]
        g = grads[idx]
        w = weights[idx]
        w = w / max(float(np.sum(w)), 1e-300)
    else:
        x = draws
        g = grads
        w = weights

    med = np.median(x, axis=0)
    mad = 1.4826 * np.median(np.abs(x - med[None, :]), axis=0)
    sd = np.std(x, axis=0)
    scale = np.where(mad > 1e-6, mad, np.where(sd > 1e-6, sd, 1.0))
    z = (x - med[None, :]) / scale[None, :]
    s = np.clip(g * scale[None, :], -1e4, 1e4)

    diff = z[:, None, :] - z[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    b = 1.0 + r2
    inv_b_half = b ** (-0.5)
    inv_b_3half = inv_b_half / b
    inv_b_5half = inv_b_3half / b

    s_dot = s @ s.T
    s_diff_dot = np.sum((s[:, None, :] - s[None, :, :]) * diff, axis=2)
    u_mat = inv_b_half * s_dot + inv_b_3half * s_diff_dot + d * inv_b_3half - 3.0 * r2 * inv_b_5half
    ksd2 = float(w @ (u_mat @ w))
    return math.sqrt(max(0.0, ksd2))


@pytest.mark.parametrize("m", [1, 2, 16, 180])
@pytest.mark.parametrize("d", [1, 2, 64])
def test_imq_ksd_parity_grid(m: int, d: int) -> None:
    rng = np.random.default_rng(1000 * m + d)
    x = rng.normal(loc=0.5, scale=2.0, size=(m, d))
    g = rng.normal(loc=-0.2, scale=1.5, size=(m, d))
    w = rng.dirichlet(np.ones(m))

    got = _weighted_imq_ksd(x, g, w, max_points=max(180, m))
    want = _reference_weighted_imq_ksd(x, g, w, max_points=max(180, m))
    assert math.isfinite(got)
    assert abs(got - want) <= 1e-13 * max(1.0, abs(want)), f"m={m}, d={d}: {got} vs {want}"


def test_imq_ksd_duplicate_rows_and_zero_distance() -> None:
    rng = np.random.default_rng(2901)
    base_x = rng.normal(size=(8, 16))
    base_g = rng.normal(size=(8, 16))
    # Repeat every row 4 times so many off-diagonal pairs have exact r2 == 0.
    x = np.repeat(base_x, 4, axis=0)
    g = np.repeat(base_g, 4, axis=0)
    w = rng.dirichlet(np.ones(len(x)))

    got = _weighted_imq_ksd(x, g, w)
    want = _reference_weighted_imq_ksd(x, g, w)
    assert abs(got - want) <= 1e-13 * max(1.0, abs(want))

    # All rows identical -> scale falls back to 1.0, r2 identically 0.
    x_same = np.tile(base_x[0:1], (10, 1))
    g_same = np.tile(base_g[0:1], (10, 1))
    w_same = np.full(10, 0.1)
    got_same = _weighted_imq_ksd(x_same, g_same, w_same)
    want_same = _reference_weighted_imq_ksd(x_same, g_same, w_same)
    assert abs(got_same - want_same) <= 1e-13 * max(1.0, abs(want_same))


def test_imq_ksd_extreme_weights() -> None:
    rng = np.random.default_rng(2902)
    m, d = 32, 16
    x = rng.normal(size=(m, d))
    g = rng.normal(size=(m, d))

    # Uniform weights
    w_unif = np.full(m, 1.0 / m)
    # Mostly zero weights (single point mass + two-point mass)
    w_single = np.zeros(m)
    w_single[7] = 1.0
    w_sparse = np.zeros(m)
    w_sparse[0] = 0.999999
    w_sparse[-1] = 1e-6
    # All-zero weights
    w_zero = np.zeros(m)
    # Heavily skewed weights
    w_skew = np.exp(np.linspace(-20.0, 0.0, m))
    w_skew /= np.sum(w_skew)

    for label, w in [
        ("uniform", w_unif),
        ("single", w_single),
        ("sparse", w_sparse),
        ("zero", w_zero),
        ("skewed", w_skew),
    ]:
        got = _weighted_imq_ksd(x, g, w)
        want = _reference_weighted_imq_ksd(x, g, w)
        assert abs(got - want) <= 1e-13 * max(1.0, abs(want)), f"{label}: {got} vs {want}"
    assert _weighted_imq_ksd(x, g, w_zero) == 0.0


@pytest.mark.parametrize("scale_factor", [1e-6, 1e-3, 1.0, 1e3, 1e6])
def test_imq_ksd_extreme_coordinate_scales(scale_factor: float) -> None:
    rng = np.random.default_rng(2903)
    m, d = 48, 32
    x = rng.normal(loc=3.0, scale=1.0, size=(m, d)) * scale_factor
    # Maintain invariant score scaling grad_x ~ 1 / scale_factor, plus extreme outliers
    g = rng.normal(size=(m, d)) / scale_factor
    g[0, 0] = 1e8
    g[1, 1] = -1e8
    w = rng.dirichlet(np.ones(m))

    got = _weighted_imq_ksd(x, g, w)
    want = _reference_weighted_imq_ksd(x, g, w)
    assert math.isfinite(got)
    assert abs(got - want) <= 1e-13 * max(1.0, abs(want))


def test_imq_ksd_subsampling_max_points() -> None:
    rng = np.random.default_rng(2904)
    x = rng.normal(size=(350, 24))
    g = rng.normal(size=(350, 24))
    w = rng.dirichlet(np.ones(350))

    got = _weighted_imq_ksd(x, g, w, max_points=120)
    want = _reference_weighted_imq_ksd(x, g, w, max_points=120)
    assert abs(got - want) <= 1e-13 * max(1.0, abs(want))


@pytest.mark.parametrize("c", [0.25, 1.0, 4.0])
@pytest.mark.parametrize("beta", [-0.25, -0.5, -0.75])
def test_gram_imq_kernel_general_c_beta_parity(c: float, beta: float) -> None:
    """Verify the general IMQ-KSD Gram polarization identity across (c, beta) parameters."""
    rng = np.random.default_rng(2905)
    m, d = 36, 20
    z = rng.normal(size=(m, d))
    s = rng.normal(size=(m, d))
    w = rng.dirichlet(np.ones(m))

    # Reference 3D broadcast with general (c, beta):
    # k(x, y) = (c^2 + ||x - y||^2)^beta
    # u_q(x, y) = b^beta (s_x . s_y) - 2*beta*b^(beta-1) ((s_x - s_y).(x - y))
    #             - 2*beta*d*b^(beta-1) - 4*beta*(beta-1)*||x - y||^2*b^(beta-2)
    diff = z[:, None, :] - z[None, :, :]
    r2_ref = np.sum(diff * diff, axis=2)
    b_ref = c * c + r2_ref
    s_dot = s @ s.T
    s_diff_ref = np.sum((s[:, None, :] - s[None, :, :]) * diff, axis=2)
    u_ref = (
        (b_ref**beta) * s_dot
        - 2.0 * beta * (b_ref ** (beta - 1.0)) * s_diff_ref
        - 2.0 * beta * d * (b_ref ** (beta - 1.0))
        - 4.0 * beta * (beta - 1.0) * r2_ref * (b_ref ** (beta - 2.0))
    )

    # BLAS-3 Gram formulation
    z_gram = z @ z.T
    z2 = np.diag(z_gram)
    r2_gram = np.maximum(0.0, z2[:, None] + z2[None, :] - 2.0 * z_gram)
    np.fill_diagonal(r2_gram, 0.0)
    b_gram = c * c + r2_gram
    sz = s @ z.T
    sz_diag = np.diag(sz)
    s_diff_gram = sz_diag[:, None] + sz_diag[None, :] - sz - sz.T
    u_gram = (
        (b_gram**beta) * s_dot
        - 2.0 * beta * (b_gram ** (beta - 1.0)) * s_diff_gram
        - 2.0 * beta * d * (b_gram ** (beta - 1.0))
        - 4.0 * beta * (beta - 1.0) * r2_gram * (b_gram ** (beta - 2.0))
    )

    assert np.max(np.abs(u_gram - u_ref)) <= 1e-12 * max(1.0, float(np.max(np.abs(u_ref))))
    assert np.max(np.abs(u_gram - u_gram.T)) <= 1e-13 * max(1.0, float(np.max(np.abs(u_gram))))
    ksd2_ref = float(w @ (u_ref @ w))
    ksd2_gram = float(w @ (u_gram @ w))
    assert abs(ksd2_gram - ksd2_ref) <= 1e-13 * max(1.0, abs(ksd2_ref))
