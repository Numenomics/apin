"""Split-half dispute test: combined SE, two-sided p-values, BH / Bonferroni at alpha = 0.01."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from harness import reference


def _fake_ref(m0: np.ndarray, m1: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> SimpleNamespace:
    shape = m0.shape
    return SimpleNamespace(
        halves={"mean": [m0.tolist(), m1.tolist()], "mcse": [s0.tolist(), s1.tolist()]},
        targets=lambda: (np.zeros(shape), np.ones(shape), np.ones(shape)),
    )


def test_pvalues_use_combined_se_two_sided() -> None:
    m0 = np.array([[0.0, 0.0]])
    m1 = np.array([[3.0, -3.0]])
    s = np.array([[1.0, 1.0]])
    p = reference.split_half_pvalues(_fake_ref(m0, m1, s, s))
    expected = math.erfc((3.0 / math.sqrt(2.0)) / math.sqrt(2.0))  # z = 3/sqrt(2), two-sided
    np.testing.assert_allclose(p, expected)


def test_zero_se_cells() -> None:
    z = np.zeros((1, 2))
    p = reference.split_half_pvalues(_fake_ref(np.array([[1.0, 1.0]]), np.array([[1.0, 2.0]]), z, z))
    assert p.tolist() == [[1.0, 0.0]]


def test_bh_vs_bonferroni_and_null_calibration() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    m0 = rng.standard_normal((n, 4))
    m1 = rng.standard_normal((n, 4))
    s = np.ones((n, 4))
    ref = _fake_ref(m0, m1, s, s)
    # Under the null (halves iid, SE correct), neither procedure flags more than a handful.
    assert reference.disputed(ref, method="bonferroni").sum() <= 1
    assert reference.disputed(ref).sum() <= 2
    # Plant 40 strong signals: Bonferroni finds them, BH finds at least as many.
    m1[:40, 0] += 14.0  # z ~ 14/sqrt(2) ~ 9.9, far past the Bonferroni cut (~5.0 at m = 16000)
    ref = _fake_ref(m0, m1, s, s)
    bon = reference.disputed(ref, method="bonferroni")
    bh = reference.disputed(ref)
    assert bon[:40, 0].all() and bon.sum() <= 41
    assert bh.sum() >= bon.sum() and bh[:40, 0].all()
    assert bh.sum() <= 40 + 2


def test_validation_and_missing_halves() -> None:
    ref = _fake_ref(np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError):
        reference.disputed(ref, method="holm")
    with pytest.raises(ValueError):
        reference.disputed(ref, alpha=0.0)
    no_halves = SimpleNamespace(halves={}, targets=lambda: (np.zeros((2, 4)),) * 3)
    assert reference.disputed(no_halves).all()
    assert reference.DISPUTE_ALPHA == 0.01 and reference.DISPUTE_METHODS == ("bh", "bonferroni")
