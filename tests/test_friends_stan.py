"""Friends Benchmark (`applied` split): datasets, exact samplers, BNN invariance, Stan/JAX parity, registry & orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apin_eval import colab_orchestrator as co
from apin_eval.baselines._jax_lane import jax_bundle_logp
from apin_eval.friends_data import (
    BREAST_CANCER_SHA256,
    DIGITS_SHA256,
    DetRng,
    load_breast_cancer_raw,
    load_breast_cancer_standardized,
    load_digits_raw,
    load_digits_standardized,
)
from apin_eval.friends_stan import (
    FRIENDS_STAN_PROGRAMS,
    friends_bundle_data,
    friends_bundle_log_density,
    load_bundle,
    materialize_salted_friends_bundle,
    salt_id,
)
from apin_eval.friends_targets import (
    FRIENDS_BNN_CASE_IDS,
    FRIENDS_CASE_IDS,
    FRIENDS_GRADE_A_CASE_IDS,
    FRIENDS_GRADE_B_CASE_IDS,
    Bnn2LayerMoons,
    BreastCancerBnn,
    DigitsBnn,
    FewGroupMultilevel,
    GpLengthscaleFunnel,
    dataset_fingerprint,
    functional_bnn_score_summary,
    get_friends_target,
    load_or_bootstrap_friends_referee,
    verify_split_half_agreement,
)
from apin_eval.referee_v2 import RefereeSecret
from apin_eval.split_registry import SPLITS, assert_zero_leakage, load_split_registry

SALT = "friends-stan-test-salt-0001"

EXPECTED_FINGERPRINTS: dict[str, str] = {
    "friends_few_group_j4": "419188de8fd4bc05",
    "friends_ordinal_j5_k4": "ec32bc323678e0e0",
    "friends_hmetad_sdt": "e94e6d5b001f3dcd",
    "friends_gp_lengthscale_funnel": "bd004a18674af5a9",
    "friends_bnn_xor_moons": "736e470de7ecfb9a",
    "friends_breast_cancer_bnn": "9b8ae395423250c5",
    "friends_digits_bnn": "6ccb84d57a66eb2b",
}

EXPECTED_DIMS: dict[str, int] = {
    "friends_few_group_j4": 6,
    "friends_ordinal_j5_k4": 17,
    "friends_hmetad_sdt": 22,
    "friends_gp_lengthscale_funnel": 27,
    "friends_bnn_xor_moons": 28,
    "friends_breast_cancer_bnn": 259,
    "friends_digits_bnn": 612,
}


# ---------------------------------------------------------------------------
# 1. Deterministic dataset fingerprints & integrity
# ---------------------------------------------------------------------------


def test_embedded_datasets_and_fingerprints() -> None:
    assert len(FRIENDS_CASE_IDS) == 7 == len(FRIENDS_STAN_PROGRAMS)
    assert set(FRIENDS_GRADE_A_CASE_IDS) | set(FRIENDS_GRADE_B_CASE_IDS) == set(FRIENDS_CASE_IDS)
    assert not (set(FRIENDS_GRADE_A_CASE_IDS) & set(FRIENDS_GRADE_B_CASE_IDS))

    for cid in FRIENDS_CASE_IDS:
        t = get_friends_target(cid)
        assert t.case_id == cid
        assert t.dim == EXPECTED_DIMS[cid]
        assert dataset_fingerprint(cid) == EXPECTED_FINGERPRINTS[cid], cid

    # Breast Cancer dataset integrity (mirrors nn_models.rs::verify_dataset_integrity)
    raw_bx, raw_by, raw_bxt, raw_byt = load_breast_cancer_raw()
    assert raw_bx.shape == (455, 30) and raw_bxt.shape == (114, 30)
    assert raw_by.shape == (455,) and raw_byt.shape == (114,)
    assert len(BREAST_CANCER_SHA256) == 64
    bx, by, bxt, byt = load_breast_cancer_standardized()
    assert np.all(np.isfinite(bx)) and np.all(np.isfinite(bxt))
    assert set(by.tolist()) == {0.0, 1.0} and set(byt.tolist()) == {0.0, 1.0}
    np.testing.assert_allclose(bx.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(bx.std(axis=0, ddof=0), 1.0, atol=1e-12)

    # Digits dataset integrity (mirrors nn_models.rs::verify_dataset_integrity)
    raw_dx, raw_dy, raw_dxt, raw_dyt = load_digits_raw()
    assert raw_dx.shape == (500, 64) and raw_dxt.shape == (300, 64)
    assert len(DIGITS_SHA256) == 64
    dx, dy, dxt, dyt = load_digits_standardized()
    assert np.all(np.isfinite(dx)) and np.all(np.isfinite(dxt))
    tr_counts = np.bincount(dy, minlength=10)
    te_counts = np.bincount(dyt, minlength=10)
    assert np.all((tr_counts >= 45) & (tr_counts <= 55))
    assert np.all((te_counts >= 25) & (te_counts <= 35))

    # DetRng determinism check
    r1, r2 = DetRng(2026_02), DetRng(2026_02)
    assert [r1.normal() for _ in range(10)] == [r2.normal() for _ in range(10)]


# ---------------------------------------------------------------------------
# 2. Grade-A exact samplers (FewGroupMultilevel & GpLengthscaleFunnel)
# ---------------------------------------------------------------------------


def test_few_group_sample_exact_matches_exact_moments() -> None:
    fg = FewGroupMultilevel()
    mean_ex, sd_ex = fg.exact_moments()
    draws = fg.sample_exact(np.random.default_rng(123), 40_000)
    assert draws.shape == (40_000, 6)
    assert np.all(np.isfinite(draws))
    np.testing.assert_allclose(draws.mean(axis=0), mean_ex, atol=0.02)
    np.testing.assert_allclose(draws.std(axis=0), sd_ex, atol=0.02)


def test_gp_funnel_sample_exact_and_grid_coverage() -> None:
    gp = GpLengthscaleFunnel()
    la_g, ll_g, ls_g, _, cdf, _ = gp._build_3d_grid()
    w = np.diff(np.concatenate([[0.0], cdf])).reshape(len(la_g), len(ll_g), len(ls_g))
    # All 6 faces of the 3D quadrature box hold negligible mass (< 1e-6)
    assert w[0].sum() < 1e-6 and w[-1].sum() < 1e-6
    assert w[:, 0].sum() < 1e-6 and w[:, -1].sum() < 1e-6
    assert w[:, :, 0].sum() < 1e-6 and w[:, :, -1].sum() < 1e-6

    draws = gp.sample_exact(np.random.default_rng(99), 1000)
    assert draws.shape == (1000, 27)
    assert np.all(np.isfinite(draws))
    # Verify finite log-densities at all exact draws and collapsed marginal consistency
    lps = gp.log_density_batch(draws[:16])
    assert np.all(np.isfinite(lps))
    assert np.isfinite(gp.collapsed_log_density(float(draws[0, 0]), float(draws[0, 1]), float(draws[0, 2])))


# ---------------------------------------------------------------------------
# 3. BNN hyperoctahedral B_H permutation + sign-flip invariance
# ---------------------------------------------------------------------------


def _apply_bnn_symmetry(target: Any, u: np.ndarray, perm: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply hidden-neuron permutation + sign flip `(perm, signs) in B_H` to parameter vector `u`."""
    out = u.copy()
    if isinstance(target, Bnn2LayerMoons):
        w1 = u[0:12].reshape(6, 2)[perm] * signs[:, None]
        b1 = u[12:18][perm] * signs
        w2 = u[18:24][perm] * signs
        out[0:12] = w1.reshape(-1)
        out[12:18] = b1
        out[18:24] = w2
    elif isinstance(target, BreastCancerBnn):
        w1 = u[:240].reshape(8, 30)[perm] * signs[:, None]
        b1 = u[240:248][perm] * signs
        w2 = u[248:256][perm] * signs
        out[:240] = w1.reshape(-1)
        out[240:248] = b1
        out[248:256] = w2
    elif isinstance(target, DigitsBnn):
        w1 = u[:512].reshape(8, 64)[perm] * signs[:, None]
        b1 = u[512:520][perm] * signs
        w2 = u[520:600].reshape(10, 8)[:, perm] * signs[None, :]
        out[:512] = w1.reshape(-1)
        out[512:520] = b1
        out[520:600] = w2.reshape(-1)
    else:
        raise TypeError(type(target))
    return out


@pytest.mark.parametrize("case_id", FRIENDS_BNN_CASE_IDS)
def test_bnn_forward_predictive_and_density_bh_invariant(case_id: str) -> None:
    t = get_friends_target(case_id)
    rng = np.random.default_rng(2026)
    u_batch = rng.normal(0.0, 0.25, size=(12, t.dim))
    p_orig = t.forward_predictive(u_batch)
    f_orig = t.forward_functional(u_batch)
    assert p_orig.shape == (12, 40)
    assert f_orig.shape == (12, 40)
    assert np.all((p_orig >= 0.0) & (p_orig <= 1.0))
    assert np.all(np.isfinite(f_orig))
    if case_id == "friends_digits_bnn":
        np.testing.assert_allclose(np.exp(f_orig), p_orig, rtol=0.0, atol=1e-12)
    else:
        np.testing.assert_allclose(1.0 / (1.0 + np.exp(-f_orig)), p_orig, rtol=0.0, atol=1e-12)

    # Also verify 3D chain-major preservation (C, N, D) -> (C, N, 40)
    assert t.forward_predictive(u_batch.reshape(3, 4, t.dim)).shape == (3, 4, 40)
    assert t.forward_functional(u_batch.reshape(3, 4, t.dim)).shape == (3, 4, 40)

    # Check 5 random elements of B_H = S_H \ltimes {+-1}^H
    for _ in range(5):
        perm = rng.permutation(t.HIDDEN)
        signs = rng.choice(np.array([-1.0, 1.0]), size=t.HIDDEN)
        u_moved = np.stack([_apply_bnn_symmetry(t, row, perm, signs) for row in u_batch], axis=0)
        p_moved = t.forward_predictive(u_moved)
        f_moved = t.forward_functional(u_moved)
        np.testing.assert_allclose(p_moved, p_orig, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(f_moved, f_orig, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(t.log_density(u_moved[0]), t.log_density(u_batch[0]), rtol=1e-12, atol=1e-12)

    summ = t.predictive_summary(u_batch)
    for k in ("elpd", "mean_nll", "brier", "accuracy", "accuracy_pct", "ece"):
        assert k in summ and np.isfinite(summ[k]), (case_id, k, summ)
    assert "nll_gain_per_s" not in summ and "ece_gain_per_s" not in summ
    assert 0.0 <= summ["accuracy"] <= 1.0
    assert 0.0 <= summ["ece"] <= 1.0

    # Null predictive baselines and per-second efficiency metrics
    base = t.null_predictive_baselines()
    expected_nll = float(np.log(10.0)) if case_id == "friends_digits_bnn" else float(np.log(2.0))
    np.testing.assert_allclose(base["null_mean_nll"], expected_nll, rtol=0.0, atol=1e-12)
    assert 0.0 < base["null_ece"] < 1.0

    summ_fast = t.predictive_summary(u_batch, wall_seconds=0.5)
    summ_slow = t.predictive_summary(u_batch, wall_seconds=2.0)
    for k in ("nll_gain_per_s", "ece_gain_per_s", "nll_x_wall_s", "ece_x_wall_s"):
        assert k in summ_fast and np.isfinite(summ_fast[k]), (case_id, k, summ_fast)
    np.testing.assert_allclose(summ_fast["nll_gain_per_s"], (base["null_mean_nll"] - summ_fast["mean_nll"]) / 0.5)
    np.testing.assert_allclose(summ_fast["ece_gain_per_s"], (base["null_ece"] - summ_fast["ece"]) / 0.5)
    np.testing.assert_allclose(summ_fast["nll_x_wall_s"], summ_fast["mean_nll"] * 0.5)
    np.testing.assert_allclose(summ_fast["ece_x_wall_s"], summ_fast["ece"] * 0.5)
    # Time-weighted cost increases linearly with wall time
    np.testing.assert_allclose(summ_slow["nll_x_wall_s"], 4.0 * summ_fast["nll_x_wall_s"])
    np.testing.assert_allclose(summ_slow["ece_x_wall_s"], 4.0 * summ_fast["ece_x_wall_s"])


def test_bnn_exact_nll_without_probability_floor() -> None:
    """Matches `nn_models.rs::verify_exact_nll_without_probability_floor`."""
    bc = BreastCancerBnn()
    u_bc = np.zeros((1, bc.dim), dtype=np.float64)
    u_bc[0, bc.OFF_B2] = 100.0
    # Predict logit=+100 everywhere: points with y=0 have NLL ~ 100, points with y=1 have NLL ~ 0
    expected_nll = 100.0 * float(np.mean(bc.y_test < 0.5))
    summ_bc = bc.predictive_summary(u_bc)
    assert abs(summ_bc["mean_nll"] - expected_nll) < 1e-6

    dg = DigitsBnn()
    u_dg = np.zeros((1, dg.dim), dtype=np.float64)
    u_dg[0, dg.OFF_B2 + 1] = 1000.0
    expected_nll_dg = 1000.0 * float(np.mean(dg.y_test != 1))
    summ_dg = dg.predictive_summary(u_dg)
    assert abs(summ_dg["mean_nll"] - expected_nll_dg) < 1e-6


# ---------------------------------------------------------------------------
# 4. Salted Stan bundles & NumPy vs JAX parity (value + gradient)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", FRIENDS_CASE_IDS)
def test_salted_bundle_and_numpy_vs_jax_parity(case_id: str, tmp_path: Path) -> None:
    """Salted bundle holds no secrets; NumPy log_density == JAX jax_bundle_logp (< 1e-11) + gradient parity."""
    rec = materialize_salted_friends_bundle(case_id, SALT, 3, tmp_path / case_id)
    files = sorted(p.name for p in rec.out_dir.iterdir())
    assert files == ["data.json", "model.stan"]
    for p in rec.out_dir.iterdir():
        blob = p.read_bytes()
        assert SALT.encode() not in blob and rec.salt_id.encode() not in blob
    assert rec.salt_id == salt_id(SALT) and len(rec.salt_id) == 16

    stan_src, data = load_bundle(rec.out_dir)
    assert "log_abs_det_A" in stan_src and "vector[D] z;" in stan_src
    assert data["D"] == EXPECTED_DIMS[case_id]

    t = get_friends_target(case_id)
    jax_np_fn = jax_bundle_logp(case_id, data, jnp=np)
    rng = np.random.default_rng(100 + EXPECTED_DIMS[case_id])

    # Evaluate at 8 deterministic salted points around reasonable unconstrained scale
    u_pts = rng.normal(0.0, 0.3, size=(8, t.dim))
    z_pts = np.linalg.solve(rec.A, (u_pts - rec.b[None, :]).T).T
    u_exact = rec.z_to_u(z_pts)

    want = t.log_density_batch(u_exact) + rec.log_abs_det_A
    want_single = np.array([t.log_density(rec.z_to_u(z)) + rec.log_abs_det_A for z in z_pts], dtype=np.float64)
    got_mirror = friends_bundle_log_density(case_id, data, z_pts)
    got_jax_np = np.array([float(jax_np_fn(z)) for z in z_pts], dtype=np.float64)

    np.testing.assert_allclose(got_mirror, want, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(got_jax_np, want_single, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(got_jax_np, want, rtol=1e-11, atol=1e-11)

    # Verify analytic gradient against central finite differences in salted z-space
    z0 = z_pts[0]
    u0 = rec.z_to_u(z0)
    _, g_u = t.log_density_gradient(u0)
    g_z = rec.A.T @ g_u

    # For GP with ill-conditioned 24x24 Cholesky, use h=1e-5 so FD cancellation stays tiny
    h = 1e-5 if case_id == "friends_gp_lengthscale_funnel" else 1e-6
    coords = list(range(t.dim)) if t.dim <= 30 else rng.choice(t.dim, size=24, replace=False).tolist()
    for i in coords:
        e = np.zeros(t.dim, dtype=np.float64)
        e[i] = h
        fd = (float(jax_np_fn(z0 + e)) - float(jax_np_fn(z0 - e))) / (2.0 * h)
        tol = 5e-4 if case_id == "friends_gp_lengthscale_funnel" else 1e-5
        assert abs(g_z[i] - fd) <= tol * max(1.0, abs(fd)), f"{case_id} z[{i}]: analytic={g_z[i]} fd={fd}"

    # If JAX is installed in the environment, also verify exact float64 autodiff parity (< 1e-11)
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        return
    jax.config.update("jax_enable_x64", True)
    vg = jax.jit(jax.value_and_grad(jax_bundle_logp(case_id, data, jnp=jnp)))
    for z in z_pts[:4]:
        u = rec.z_to_u(z)
        lp_np, g_u_np = t.log_density_gradient(u)
        lp_j, g_j = vg(jnp.asarray(z, dtype=jnp.float64))
        assert abs(float(lp_j) - (lp_np + rec.log_abs_det_A)) <= 1e-11 * max(1.0, abs(lp_np))
        g_z_np = rec.A.T @ g_u_np
        assert float(np.max(np.abs(np.asarray(g_j) - g_z_np))) <= 1e-11 * max(1.0, float(np.max(np.abs(g_z_np))))


# ---------------------------------------------------------------------------
# 5. Split registry & orchestrator integration (`applied` split)
# ---------------------------------------------------------------------------


def test_split_registry_and_applied_plan() -> None:
    assert "applied" in SPLITS
    reg = load_split_registry()
    assert_zero_leakage(reg, frontier=True)
    applied = reg.targets("applied")
    assert set(applied) == set(FRIENDS_CASE_IDS)
    for cid in FRIENDS_GRADE_A_CASE_IDS:
        assert reg.get(cid).reference_grade == "A"
        assert reg.get(cid).bench == "public"
    for cid in FRIENDS_GRADE_B_CASE_IDS:
        assert reg.get(cid).reference_grade == "B"
        assert reg.get(cid).bench == "public"
    # Zero family leakage between applied and dev/val/holdout
    for other in ("dev", "val", "holdout"):
        reg.check_no_leakage(reg.targets(other), applied)

    # plan_for_split("applied", ["numenomics", "nutpie"]) works without explicit n_seeds
    plan = co.plan_for_split("applied", ["numenomics", "nutpie"])
    assert plan["split"] == "applied"
    assert tuple(plan["case_ids"]) == FRIENDS_CASE_IDS
    assert len(plan["cells"]) == 7 * 2

    # Mixed-split plans involving applied must be rejected
    with pytest.raises(ValueError, match="mixed-split"):
        co.make_plan(("exact_funnel_10d", "friends_few_group_j4"), ["nutpie"], n_seeds=1)
    with pytest.raises(ValueError, match="not in split"):
        co.make_plan(("friends_few_group_j4",), ["nutpie"], n_seeds=1, split="dev")


def test_orchestrator_grade_a_and_grade_b_bnn_scoring(tmp_path: Path) -> None:
    # 1. Grade-A Friends case end-to-end through run_worker + collect
    plan_a = co.make_plan(("friends_few_group_j4",), ["exact_mock"], n_seeds=2, n_draws=300, n_null=40)
    shard_a = {
        **{k: v for k, v in plan_a.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan_a, 0)],
    }

    def _grade_a_runner(cell: co.Cell, plan: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
        data = json.loads((bundle_dir / "data.json").read_text())
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        u = get_friends_target(cell.case_id).sample_exact(np.random.default_rng(cell.seed + 5), plan["n_draws"])
        z = np.linalg.solve(a, (u - b).T).T
        return {"status": "ok", "draws": z[None], "wall_seconds": 0.02, "evals": 0}

    res_a = co.run_worker(shard_a, tmp_path / "wa", method_runner=_grade_a_runner, probe=lambda: 1.0, pairs=[(0, None)])
    run_a = co.collect(plan_a, [res_a])
    assert run_a["split"] == "applied"
    assert run_a["per_case"]["friends_few_group_j4"]["exact_mock"]["reliability"] == "ok"

    # 2. Grade-B BNN case with synthetic split-half reference pool in predictive space
    bnn = get_friends_target("friends_bnn_xor_moons")
    rng = np.random.default_rng(321)
    chains_u = rng.normal(0.0, 0.35, size=(4, 150, bnn.dim))
    chains_p = bnn.forward_predictive(chains_u)  # (4, 150, 40)
    pool_a = chains_p[:2].reshape(-1, 40)
    pool_b = chains_p[2:].reshape(-1, 40)
    chk = verify_split_half_agreement(pool_a, pool_b)
    assert chk["agreed"] and chk["n_dims"] == 40

    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    np.savez_compressed(ref_dir / "friends_bnn_xor_moons.npz", chains=chains_p, pool_a=pool_a, pool_b=pool_b)

    # Missing pool raises helpful FileNotFoundError
    with pytest.raises(FileNotFoundError, match="build_friends_reference_pool"):
        load_or_bootstrap_friends_referee("friends_ordinal_j5_k4", 200, RefereeSecret(b"0" * 32), ref_dir=ref_dir)

    plan_b = co.make_plan(("friends_bnn_xor_moons",), ["bnn_mock"], n_seeds=2, n_draws=200, n_null=30)
    plan_b["friends_ref_dir"] = str(ref_dir)
    shard_b = {
        **{k: v for k, v in plan_b.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan_b, 0)],
    }

    def _bnn_runner(cell: co.Cell, plan: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
        data = json.loads((bundle_dir / "data.json").read_text())
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        u = np.random.default_rng(cell.seed + 9).normal(0.0, 0.35, size=(plan["n_draws"], bnn.dim))
        z = np.linalg.solve(a, (u - b).T).T
        return {"status": "ok", "draws": z[None], "wall_seconds": 0.05, "evals": 0}

    res_b = co.run_worker(shard_b, tmp_path / "wb", method_runner=_bnn_runner, probe=lambda: 1.0, pairs=[(0, None)])
    row0 = res_b["rows"][0]
    assert row0["status"] == "ok"
    assert "predictive_summary" in row0["diagnostics"]
    ps = row0["diagnostics"]["predictive_summary"]
    assert all(k in ps and np.isfinite(ps[k]) for k in ("elpd", "brier", "accuracy", "ece"))
    run_b = co.collect(plan_b, [res_b])
    pc_b = run_b["per_case"]["friends_bnn_xor_moons"]["bnn_mock"]
    assert pc_b["reliability"] == "ok"
    assert "predictive_summary" in pc_b and "routing" not in pc_b


def test_bnn_permuted_chains_functional_vs_weight_diagnostics(tmp_path: Path) -> None:
    """Option C: B_H-permuted chains fail weight-space R-hat but pass functional-space R-hat & scoring."""
    bnn = get_friends_target("friends_bnn_xor_moons")
    rng = np.random.default_rng(777)
    mu = rng.normal(0.0, 0.6, size=bnn.dim)
    scale = 0.08

    # Build a synthetic split-half reference pool from the same functional distribution
    ref_u = mu[None, None, :] + scale * rng.normal(size=(4, 150, bnn.dim))
    ref_p = bnn.forward_predictive(ref_u)
    pool_a = ref_p[:2].reshape(-1, 40)
    pool_b = ref_p[2:].reshape(-1, 40)
    assert verify_split_half_agreement(pool_a, pool_b)["agreed"]

    ref_dir = tmp_path / "refs_perm"
    ref_dir.mkdir()
    np.savez_compressed(ref_dir / "friends_bnn_xor_moons.npz", chains=ref_p, pool_a=pool_a, pool_b=pool_b)

    # Distinct B_H symmetry copies assigned to each of the 4 chains
    symmetries = [
        (np.arange(bnn.HIDDEN), np.ones(bnn.HIDDEN)),
        (np.roll(np.arange(bnn.HIDDEN), 1), np.array([1, -1, 1, -1, 1, -1], dtype=np.float64)),
        (np.roll(np.arange(bnn.HIDDEN), 2), np.array([-1, -1, 1, 1, -1, 1], dtype=np.float64)),
        (np.arange(bnn.HIDDEN)[::-1], np.array([-1, 1, -1, 1, -1, 1], dtype=np.float64)),
    ]

    plan = co.make_plan(("friends_bnn_xor_moons",), ["perm_bnn"], n_seeds=2, n_draws=200, n_null=30)
    plan["friends_ref_dir"] = str(ref_dir)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    captured_draws: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _permuted_runner(cell: co.Cell, plan_doc: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
        data = json.loads((bundle_dir / "data.json").read_text())
        a, b = np.asarray(data["A"]), np.asarray(data["b"])
        local_rng = np.random.default_rng(1000 + cell.seed)
        n_chains = 4
        per_chain = plan_doc["n_draws"] // n_chains
        chains_u = np.empty((n_chains, per_chain, bnn.dim), dtype=np.float64)
        for c in range(n_chains):
            perm, signs = symmetries[c]
            raw_c = mu[None, :] + scale * local_rng.normal(size=(per_chain, bnn.dim))
            chains_u[c] = np.stack([_apply_bnn_symmetry(bnn, row, perm, signs) for row in raw_c], axis=0)
        captured_draws[cell.seed] = (chains_u, bnn.forward_predictive(chains_u))
        z = np.linalg.solve(a, (chains_u.reshape(-1, bnn.dim) - b).T).T.reshape(chains_u.shape)
        return {"status": "ok", "draws": z, "wall_seconds": 0.25, "evals": 0}

    from apin_eval.referee_v2 import run_diagnostics

    res = co.run_worker(shard, tmp_path / "wperm", method_runner=_permuted_runner, probe=lambda: 1.0, pairs=[(0, None)])
    for row in res["rows"]:
        assert row["status"] == "ok"
        assert row["weight_max_rhat"] > 1.2
        assert row["weight_diag_clean"] is False
        assert row["functional_max_rhat"] <= 1.05
        assert row["functional_diag_clean"] is True
        assert row["max_rhat"] == row["functional_max_rhat"]
        assert row["diag_clean"] is True
        chains_u, pred = captured_draws[row["seed"]]
        func_d = run_diagnostics(pred)
        weight_d = run_diagnostics(chains_u)
        assert row["min_ess_bulk"] == func_d["min_ess_bulk"]
        assert row["min_ess_tail"] == func_d["min_ess_tail"]
        assert row["min_ess_bulk"] > weight_d["min_ess_bulk"]
        ps = row["diagnostics"]["predictive_summary"]
        for k in ("elpd", "mean_nll", "brier", "accuracy", "ece", "nll_gain_per_s", "ece_gain_per_s", "nll_x_wall_s", "ece_x_wall_s"):
            assert k in ps and np.isfinite(ps[k]), (k, ps)

        row_fb = functional_bnn_score_summary(row, case_id="friends_bnn_xor_moons")
        assert row_fb["functional_diag_clean"] is True
        assert row_fb["weight_diag_clean"] is False
        assert row_fb["weight_max_rhat"] > 1.2
        assert row_fb["functional_max_rhat"] <= 1.05
        assert np.isfinite(row_fb["nll_gain_per_s"]) and np.isfinite(row_fb["ece_gain_per_s"])

    doc = co.collect(plan, [res])
    pc = doc["per_case"]["friends_bnn_xor_moons"]["perm_bnn"]
    assert pc["reliability"] == "ok"
    assert pc["median_weight_max_rhat"] > 1.2
    assert pc["seed_weight_diag_clean"] == [False, False]
    assert pc["median_functional_max_rhat"] <= 1.05
    assert pc["seed_functional_diag_clean"] == [True, True]
    assert pc["seed_min_ess_bulk"] == [r["min_ess_bulk"] for r in sorted(res["rows"], key=lambda r: r["seed"])]
    assert pc["median_min_ess_bulk"] == float(np.median(pc["seed_min_ess_bulk"]))
    assert pc["seed_min_ess_tail"] == [r["min_ess_tail"] for r in sorted(res["rows"], key=lambda r: r["seed"])]
    assert pc["median_min_ess_tail"] == float(np.median(pc["seed_min_ess_tail"]))
    assert all(k in pc["predictive_summary"] and np.isfinite(pc["predictive_summary"][k]) for k in (
        "elpd", "mean_nll", "brier", "accuracy", "ece",
        "nll_gain_per_s", "ece_gain_per_s", "nll_x_wall_s", "ece_x_wall_s",
    ))

    fb = pc["functional_bnn"]
    for k in (
        "functional_bias_ess",
        "functional_bias_ess_per_s",
        "functional_max_rhat",
        "weight_max_rhat",
        "mean_nll",
        "ece",
        "nll_gain_per_s",
        "ece_gain_per_s",
        "wall_s",
    ):
        assert fb[k] is not None and np.isfinite(fb[k]), (k, fb)
    assert fb["functional_diag_clean"] is True
    assert fb["weight_diag_clean"] is False
    assert fb["functional_max_rhat"] <= 1.05
    assert fb["weight_max_rhat"] > 1.2
    np.testing.assert_allclose(fb["functional_bias_ess_per_s"], fb["functional_bias_ess"] / fb["wall_s"])

    with pytest.raises(ValueError, match="Friends BNN"):
        functional_bnn_score_summary(pc, case_id="friends_few_group_j4")
