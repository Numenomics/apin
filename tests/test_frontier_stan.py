"""Frontier Stan bundles: mirror parity with the panel targets, salted bundles hold no secrets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from apin_eval.frontier_stan import (
    FRONTIER_STAN_CASE_IDS,
    FRONTIER_STAN_DIR,
    _canonical_target,
    bundle_log_density,
    load_bundle,
    materialize_frontier_bundles,
    materialize_salted_frontier_bundle,
    salt_id,
    salted_affine,
)
from apin_eval.panels import FRONTIER_CASE_IDS

SALT = "frontier-stan-test-salt-0001"


def test_case_ids_cover_the_frontier_panel() -> None:
    assert set(FRONTIER_STAN_CASE_IDS) == set(FRONTIER_CASE_IDS)


def test_checked_in_bundles_are_canonical(tmp_path: Path) -> None:
    out = materialize_frontier_bundles(tmp_path)
    for cid, d in out.items():
        repo = FRONTIER_STAN_DIR / cid
        assert (repo / "model.stan").read_text() == (d / "model.stan").read_text(), cid
        assert json.loads((repo / "data.json").read_text()) == json.loads((d / "data.json").read_text()), cid
        code = (d / "model.stan").read_text()
        assert "log_abs_det_A" in code and "vector[D] z" in code


@pytest.mark.parametrize("case_id", FRONTIER_STAN_CASE_IDS)
def test_salted_mirror_matches_target_density(case_id: str, tmp_path: Path) -> None:
    rec = materialize_salted_frontier_bundle(case_id, SALT, 3, tmp_path / case_id)
    _, data = load_bundle(rec.out_dir)
    t = _canonical_target(case_id)
    rng = np.random.default_rng(0)
    u = t.sample_exact(rng, 64)
    z = np.linalg.solve(rec.A, (u - rec.b[None, :]).T).T
    np.testing.assert_allclose(rec.z_to_u(z), u, atol=1e-9)
    got = bundle_log_density(case_id, data, z)
    want = np.asarray(t.log_density_batch(u)) + rec.log_abs_det_A
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-8)


def test_salted_bundle_holds_no_salt_or_reference(tmp_path: Path) -> None:
    rec = materialize_salted_frontier_bundle("exact_funnel_10d", SALT, 0, tmp_path / "b")
    files = sorted(p.name for p in rec.out_dir.iterdir())
    assert files == ["data.json", "model.stan"]
    for p in rec.out_dir.iterdir():
        blob = p.read_bytes()
        assert SALT.encode() not in blob and rec.salt_id.encode() not in blob
    _, data = load_bundle(rec.out_dir)
    assert set(data) == {"D", "A", "b", "log_abs_det_A", "v_sd"}
    assert rec.salt_id == salt_id(SALT) and len(rec.salt_id) == 16


def test_salted_affine_is_deterministic_and_keyed() -> None:
    a1, b1, l1 = salted_affine("exact_bimodal_2d", 2, SALT, 1)
    a2, b2, l2 = salted_affine("exact_bimodal_2d", 2, SALT, 1)
    a3, _, _ = salted_affine("exact_bimodal_2d", 2, SALT, 2)
    a4, _, _ = salted_affine("exact_bimodal_2d", 2, SALT + "x", 1)
    np.testing.assert_array_equal(a1, a2)
    assert b1.tolist() == b2.tolist() and l1 == l2
    assert not np.allclose(a1, a3) and not np.allclose(a1, a4)
    np.testing.assert_allclose(np.log(abs(np.linalg.det(a1))), l1, atol=1e-12)
    with pytest.raises(ValueError):
        salted_affine("exact_bimodal_2d", 2, "short", 1)
