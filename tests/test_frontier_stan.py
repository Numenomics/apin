"""Frontier Stan bundles: mirror parity with the panel targets, salted bundles hold no secrets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from apin_eval.frontier_stan import (
    FRONTIER_BY_SPLIT,
    FRONTIER_DEV_CASE_IDS,
    FRONTIER_HOLDOUT_CASE_IDS,
    FRONTIER_STAN_CASE_IDS,
    FRONTIER_STAN_DIR,
    FRONTIER_VAL_CASE_IDS,
    STAN_PROGRAMS,
    _canonical_target,
    bundle_log_density,
    load_bundle,
    log_phi_piecewise,
    materialize_frontier_bundles,
    materialize_salted_frontier_bundle,
    salt_id,
    salted_affine,
    split_of_case,
)
from apin_eval.panels import FRONTIER_CASE_IDS, FRONTIER_SEALED_HOLDOUT_CASE_IDS

SALT = "frontier-stan-test-salt-0001"
SPLIT_CASES = FRONTIER_VAL_CASE_IDS + FRONTIER_HOLDOUT_CASE_IDS


def test_case_ids_cover_the_frontier_panel() -> None:
    assert set(FRONTIER_DEV_CASE_IDS) < set(FRONTIER_CASE_IDS)
    from apin_eval.posteriordb_targets import PDB_SPLITS

    assert SPLIT_CASES + PDB_SPLITS["posteriordb_holdout"] == FRONTIER_SEALED_HOLDOUT_CASE_IDS
    assert FRONTIER_STAN_CASE_IDS == FRONTIER_DEV_CASE_IDS + FRONTIER_VAL_CASE_IDS + FRONTIER_HOLDOUT_CASE_IDS
    assert len(set(FRONTIER_STAN_CASE_IDS)) == 12 == len(STAN_PROGRAMS)
    assert {split_of_case(c) for c in FRONTIER_VAL_CASE_IDS} == {"val"}
    assert {split_of_case(c) for c in FRONTIER_HOLDOUT_CASE_IDS} == {"holdout"}
    with pytest.raises(ValueError):
        split_of_case("nope")


def test_split_bundles_are_text_only_and_never_checked_in(tmp_path: Path) -> None:
    for split in ("val", "holdout"):
        out = materialize_frontier_bundles(tmp_path / split, split=split)
        assert tuple(out) == FRONTIER_BY_SPLIT[split]
        for cid, d in out.items():
            assert sorted(p.name for p in d.iterdir()) == ["data.json", "model.stan"], cid
            assert not (FRONTIER_STAN_DIR / cid).exists(), cid
    assert not list(tmp_path.rglob("*.npy"))
    assert set(materialize_frontier_bundles(tmp_path / "all", split=None)) == set(FRONTIER_STAN_CASE_IDS)
    with pytest.raises(ValueError):
        materialize_frontier_bundles(tmp_path / "x", split="train")


@pytest.mark.parametrize("case_id", SPLIT_CASES)
def test_split_target_gradient_and_sampler(case_id: str) -> None:
    """Analytic gradient == central differences; exact draws satisfy Stein's identity E[g x^T] = -I."""
    t = _canonical_target(case_id)
    rng = np.random.default_rng(7)
    x = t.sample_exact(rng, 4)
    _, g = t.log_density_gradient_batch(x)
    h = 1e-6
    for i in range(len(x)):
        fd = np.array([(t.log_density(x[i] + h * e) - t.log_density(x[i] - h * e)) / (2 * h) for e in np.eye(t.dim)])
        np.testing.assert_allclose(fd, g[i], rtol=1e-6, atol=1e-6 * max(1.0, float(np.max(np.abs(g[i])))))
    draws = t.sample_exact(rng, 200_000)
    _, gd = t.log_density_gradient_batch(draws)
    stein = (gd[:, :, None] * draws[:, None, :]).mean(axis=0)
    assert np.max(np.abs(stein + np.eye(t.dim))) < 0.15, case_id


def test_split_target_one_dimensional_factors_are_normalized() -> None:
    from scipy.integrate import quad

    from apin_eval.panels import BetaLogitMultimodal10DTarget, LogisticBimodal8DTarget

    for t in (LogisticBimodal8DTarget(), BetaLogitMultimodal10DTarget()):
        for j in range(t.dim):
            def f(w: float, j: int = j) -> float:
                lf, _ = t._factor(np.full((1, 1, t.dim), w / t.scales[j]))
                return float(np.exp(t._const_j[j] + lf[0, 0, j]))

            assert abs(quad(f, -80, 80, limit=200)[0] - 1.0) < 1e-8, (type(t).__name__, j)


def test_log_phi_piecewise_tracks_log_ndtr() -> None:
    from scipy.special import log_ndtr

    x = np.linspace(-80.0, 12.0, 4001)
    np.testing.assert_allclose(log_phi_piecewise(x), log_ndtr(x), rtol=1e-12, atol=1e-11)
    assert np.all(np.isfinite(log_phi_piecewise(np.array([-1e3, -30.0, -29.999, 40.0]))))


def test_checked_in_bundles_are_canonical(tmp_path: Path) -> None:
    out = materialize_frontier_bundles(tmp_path)
    assert tuple(out) == FRONTIER_DEV_CASE_IDS
    for cid, d in out.items():
        repo = FRONTIER_STAN_DIR / cid
        assert (repo / "model.stan").read_text() == (d / "model.stan").read_text(), cid
        want_data = json.loads((repo / "data.json").read_text())
        got_data = json.loads((d / "data.json").read_text())
        assert set(want_data) == set(got_data), cid
        for k, wv in want_data.items():
            gv = got_data[k]
            if isinstance(wv, str) or isinstance(wv, int) and not isinstance(wv, bool):
                assert gv == wv, (cid, k)
            else:
                np.testing.assert_allclose(np.asarray(gv, dtype=float), np.asarray(wv, dtype=float), rtol=1e-13, atol=1e-13, err_msg=f"{cid}:{k}")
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


@pytest.fixture(scope="module")
def compiled_split_bundles(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple]:
    """All 12 salted bundles compiled with BridgeStan (STAN_THREADS=true), in parallel."""
    bridgestan = pytest.importorskip("bridgestan")
    from concurrent.futures import ThreadPoolExecutor

    root = tmp_path_factory.mktemp("bs12")

    def build(cid: str) -> tuple:
        rec = materialize_salted_frontier_bundle(cid, "bridgestan-parity-salt-01", 5, root / cid)
        so = bridgestan.compile_model(str(rec.out_dir / "model.stan"), make_args=["STAN_THREADS=true"])
        return rec, bridgestan.StanModel(str(so), str(rec.out_dir / "data.json"), warn=False)

    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(zip(FRONTIER_STAN_CASE_IDS, ex.map(build, FRONTIER_STAN_CASE_IDS), strict=True))


@pytest.mark.slow
@pytest.mark.parametrize("case_id", FRONTIER_STAN_CASE_IDS)
def test_bridgestan_matches_panel_target_all_12(case_id: str, compiled_split_bundles: dict[str, tuple]) -> None:
    """Every salted Stan bundle == the analytic panel target (lp and gradient) at the 32 parity points."""
    from apin_eval.baselines import _jax_lane

    rec, model = compiled_split_bundles[case_id]
    t = _canonical_target(case_id)

    def panel(z: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = t.log_density_gradient(rec.z_to_u(z))
        return lp + rec.log_abs_det_A, rec.A.T @ g

    pts = _jax_lane.parity_points(int(model.param_unc_num()), seed=11)
    if case_id == "exact_funnel_10d":  # the panel clips |v| > 60 to -inf; Stan does not
        pts = pts[np.abs(rec.z_to_u(pts)[:, 0]) < 60]
    _jax_lane.require_parity(_jax_lane.bridgestan_lp_grad(model), panel, pts)


@pytest.mark.slow
@pytest.mark.parametrize("case_id", FRONTIER_STAN_CASE_IDS)
def test_bridgestan_jax_require_parity_all_12(case_id: str, compiled_split_bundles: dict[str, tuple]) -> None:
    """The JAX peer lane's gate: BridgeStan vs JAX FP64 within 1e-9 (lp) / 1e-7 (grad) on 32 points."""
    pytest.importorskip("jax")
    from apin_eval.baselines import _jax_lane

    rec, model = compiled_split_bundles[case_id]
    _, data = load_bundle(rec.out_dir)
    pts = _jax_lane.parity_points(int(data["D"]), seed=11)
    rep = _jax_lane.require_parity(_jax_lane.bridgestan_lp_grad(model), _jax_lane.jax_lp_grad(_jax_lane.jax_bundle_logp(case_id, data)), pts)
    assert rep.passed and rep.n_points == 32
