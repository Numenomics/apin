"""Parity and edge-case tests for fused BLAS-3 MMD replicate evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from apin_eval.mmd import (
    _accumulate_gaussian_kernel,
    _build_ref_replicates,
    _kernel_quadratic_form,
    _kernel_quadratic_forms_batched,
    calibrate_mmd,
)


def test_geometric_kernel_fast_path_matches_three_exp_reference() -> None:
    rng = np.random.default_rng(2026)
    d2 = rng.exponential(2.5, size=(64, 64))
    inv_2s2 = np.array([1.0 / (2.0 * (m * 1.37) ** 2) for m in (0.5, 1.0, 2.0)], dtype=np.float64)
    got = _accumulate_gaussian_kernel(d2, inv_2s2, 1.0 / len(inv_2s2))
    ref = (np.exp(-inv_2s2[0] * d2) + np.exp(-inv_2s2[1] * d2) + np.exp(-inv_2s2[2] * d2)) / 3.0
    assert float(np.max(np.abs(got - ref))) < 1e-14


def _reference_batched(
    z: np.ndarray,
    weights: np.ndarray,
    inv_2s2: np.ndarray,
    block_size: int = 1024,
) -> np.ndarray:
    out = np.empty(weights.shape[0], dtype=np.float64)
    for b in range(weights.shape[0]):
        out[b] = _kernel_quadratic_form(z, weights[b], z, weights[b], inv_2s2, block_size=block_size)
    return out


@pytest.mark.parametrize("n_ref,dim,block_size", [
    (10, 1, 1024),
    (10, 20, 4),      # multi-block even on small N_ref
    (500, 1, 128),    # multi-block 1D
    (500, 20, 1024),  # single-block
    (2000, 20, 1024), # multi-block large N_ref
])
def test_batched_quadratic_form_matches_reference(n_ref: int, dim: int, block_size: int) -> None:
    rng = np.random.default_rng(100 + n_ref + dim)
    z = rng.standard_normal((n_ref, dim))
    inv_2s2 = np.array([1.0 / (2.0 * s * s) for s in (0.5, 1.0, 2.0)], dtype=np.float64)

    # Mix uniform, Dirichlet, skewed/heavy-tailed, and exact-zero weights
    w_uniform = np.full((1, n_ref), 1.0 / n_ref, dtype=np.float64)
    raw = rng.exponential(1.0, size=(8, n_ref))
    w_dirichlet = raw / np.sum(raw, axis=1, keepdims=True)
    w_skewed = np.zeros((2, n_ref), dtype=np.float64)
    w_skewed[0, 0] = 0.99
    w_skewed[0, -1] = 0.01
    w_skewed[1, : max(1, n_ref // 5)] = 1.0
    w_skewed[1] /= np.sum(w_skewed[1])

    weights = np.vstack([w_uniform, w_dirichlet, w_skewed])
    got = _kernel_quadratic_forms_batched(z, weights, inv_2s2, block_size=block_size)
    ref = _reference_batched(z, weights, inv_2s2, block_size=block_size)

    max_diff = float(np.max(np.abs(got - ref)))
    assert max_diff < 1e-14, f"max_diff={max_diff} >= 1e-14 for N={n_ref}, D={dim}, blk={block_size}"


def test_batched_quadratic_form_edge_cases() -> None:
    rng = np.random.default_rng(7)
    z = rng.standard_normal((12, 3))
    inv_2s2 = np.array([0.5, 1.0], dtype=np.float64)

    # M = 0
    empty_w = np.empty((0, 12), dtype=np.float64)
    assert _kernel_quadratic_forms_batched(z, empty_w, inv_2s2).shape == (0,)

    # M = 1 with all-zero weights
    zero_w = np.zeros((1, 12), dtype=np.float64)
    assert _kernel_quadratic_forms_batched(z, zero_w, inv_2s2)[0] == 0.0

    # _build_ref_replicates exact parity with reference loop
    rep_w, rep_self = _build_ref_replicates(z, inv_2s2, n_replicates=16, seed=99)
    ref_self = _reference_batched(z, rep_w, inv_2s2)
    assert float(np.max(np.abs(rep_self - ref_self))) < 1e-14

    # calibrate_mmd end-to-end parity for ref_self_term and ref_rep_self_terms
    ref_calib = rng.standard_normal((120, 4))
    ref_eval = rng.standard_normal((120, 4))
    cal = calibrate_mmd(
        ref_calib,
        ref_eval,
        lambda r, n: r.standard_normal((n, 4)),
        lambda r, n: r.standard_normal((n, 4)) + 1.0,
        defect_description="mean shift",
        eval_n_draws=60,
        n_calib_runs=16,
        seed=123,
    )
    inv_2s2_cal = np.array([1.0 / (2.0 * s * s) for s in cal.bandwidths], dtype=np.float64)
    ref_term_check = _kernel_quadratic_form(
        cal.z_ref_eval, cal.w_ref_eval, cal.z_ref_eval, cal.w_ref_eval, inv_2s2_cal
    )
    assert abs(cal.ref_self_term - ref_term_check) < 1e-14
    assert cal.ref_rep_weights is not None and cal.ref_rep_self_terms is not None
    rep_check = _reference_batched(cal.z_ref_eval, cal.ref_rep_weights, inv_2s2_cal)
    assert float(np.max(np.abs(cal.ref_rep_self_terms - rep_check))) < 1e-14
