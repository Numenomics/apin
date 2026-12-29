"""Expanded compute-bound Friends v0.6 textbook targets (`applied_v06` split):
datasets, reparameterized log-density parity, salted bundles, NumPy/JAX/Stan parity,
and split registry integration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from apin_eval.baselines._jax_lane import jax_bundle_logp
from apin_eval.friends_v06 import (
    FRIENDS_V06_CASE_IDS,
    FRIENDS_V06_REPARAM_STAN_PROGRAMS,
    FRIENDS_V06_STAN_PROGRAMS,
    dataset_v06_fingerprint,
    friends_v06_bundle_data,
    get_friends_v06_target,
    materialize_friends_v06_reparam_bundle,
    materialize_salted_friends_v06_bundle,
    verify_reparam_log_density_parity,
)
from apin_eval.frontier_stan import load_bundle, salt_id

SALT = "friends-v06-test-salt-0001"

EXPECTED_V06_DIMS: dict[str, int] = {
    "friends_horseshoe_sparse": 244,
    "friends_pk_ode_hier": 49,
    "friends_meas_error_missing": 199,
    "friends_dyadic_network": 188,
    "friends_weibull_survival": 57,
    "friends_mrp_crossed_logistic": 95,
    "friends_hmm_regime": 42,
}


def test_v06_catalog_and_determinism() -> None:
    assert len(FRIENDS_V06_CASE_IDS) == 7
    assert set(FRIENDS_V06_STAN_PROGRAMS) == set(FRIENDS_V06_CASE_IDS)
    assert set(FRIENDS_V06_REPARAM_STAN_PROGRAMS) == set(FRIENDS_V06_CASE_IDS)

    for cid in FRIENDS_V06_CASE_IDS:
        t = get_friends_v06_target(cid)
        assert t.case_id == cid
        assert t.dim == EXPECTED_V06_DIMS[cid]
        fp1 = dataset_v06_fingerprint(cid)
        fp2 = dataset_v06_fingerprint(cid)
        assert len(fp1) == 16 and fp1 == fp2


@pytest.mark.parametrize("case_id", FRIENDS_V06_CASE_IDS)
def test_v06_reparam_log_density_parity_numpy(case_id: str) -> None:
    """Automated log-density parity: log p_nat(T(v)) + log|det J_T(v)| == log p_reparam(v)."""
    rep = verify_reparam_log_density_parity(case_id, n_points=32, seed=2026, tol=1e-11)
    assert rep["passed"], rep
    assert rep["max_inv_err"] < 1e-11
    assert rep["max_np_err"] < 1e-11


@pytest.mark.parametrize("case_id", FRIENDS_V06_CASE_IDS)
def test_v06_salted_bundle_and_jax_mirror_parity(case_id: str, tmp_path: Path) -> None:
    """Salted bundle holds no secrets; NumPy mirror == JAX/NumPy lane mirror (< 1e-11)."""
    rec = materialize_salted_friends_v06_bundle(case_id, SALT, 2, tmp_path / case_id)
    files = sorted(p.name for p in rec.out_dir.iterdir())
    assert files == ["data.json", "model.stan"]
    for p in rec.out_dir.iterdir():
        blob = p.read_bytes()
        assert SALT.encode() not in blob and rec.salt_id.encode() not in blob
    assert rec.salt_id == salt_id(SALT) and len(rec.salt_id) == 16

    stan_src, data = load_bundle(rec.out_dir)
    assert "log_abs_det_A" in stan_src and "vector[D] z;" in stan_src
    assert data["D"] == EXPECTED_V06_DIMS[case_id]

    rep_dir = materialize_friends_v06_reparam_bundle(case_id, tmp_path / f"{case_id}_reparam")
    assert (rep_dir / "model.stan").is_file() and (rep_dir / "data.json").is_file()

    t = get_friends_v06_target(case_id)
    jax_np_fn = jax_bundle_logp(case_id, data, jnp=np)
    rng = np.random.default_rng(700 + t.dim)
    u_pts = rng.normal(0.0, 0.25, size=(6, t.dim))
    z_pts = np.linalg.solve(rec.A, (u_pts - rec.b[None, :]).T).T
    u_exact = rec.z_to_u(z_pts)

    want = t.log_density_batch(u_exact) + rec.log_abs_det_A
    got = np.array([float(jax_np_fn(z)) for z in z_pts], dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


@pytest.mark.slow
@pytest.mark.parametrize("case_id", FRIENDS_V06_CASE_IDS)
def test_v06_bridgestan_reparam_and_jax_parity(case_id: str, tmp_path: Path) -> None:
    """Full BridgeStan C++ log-density parity between natural, reparameterized, and JAX models."""
    bridgestan = pytest.importorskip("bridgestan")
    t = get_friends_v06_target(case_id)

    nat_dir = tmp_path / f"{case_id}_nat"
    nat_dir.mkdir()
    (nat_dir / "model.stan").write_text(FRIENDS_V06_STAN_PROGRAMS[case_id], encoding="utf-8")
    (nat_dir / "data.json").write_text(
        json.dumps(friends_v06_bundle_data(case_id, np.eye(t.dim), np.zeros(t.dim), 0.0, target=t)),
        encoding="utf-8",
    )
    rep_dir = materialize_friends_v06_reparam_bundle(case_id, tmp_path / f"{case_id}_rep")

    so_nat = bridgestan.compile_model(str(nat_dir / "model.stan"), make_args=["STAN_THREADS=true"])
    so_rep = bridgestan.compile_model(str(rep_dir / "model.stan"), make_args=["STAN_THREADS=true"])
    m_nat = bridgestan.StanModel(so_nat, str(nat_dir / "data.json"), seed=1)
    m_rep = bridgestan.StanModel(so_rep, str(rep_dir / "data.json"), seed=1)

    rep = verify_reparam_log_density_parity(case_id, n_points=32, bs_nat=m_nat, bs_reparam=m_rep, tol=1e-10)
    assert rep["passed"], rep


def test_v06_synthetic_thinned_pool_no_lin_whitener_hotelling_bias(tmp_path: Path) -> None:
    """Self-contained D=200, N=1800 regression test for load_or_bootstrap_friends_referee.

    Exercises both legacy `.npz` pools (only `asinh_cov` precomputed, no `lin_corr`) and
    updated `.npz` pools (both `asinh_cov` and `lin_corr`/`lin_scale`/`lin_radial_thr` saved).
    """
    from apin_eval.friends_targets import load_friends_reference_pool, load_or_bootstrap_friends_referee
    from apin_eval.mmd import AsinhTransform
    from apin_eval.referee_v2 import RefereeSecret, WhitenedAsinhTransform, fit_linear_calib_stats

    rng = np.random.default_rng(202607)
    d = 200
    idx = np.arange(d)
    cov_true = 0.55 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov_true)

    full_a = rng.standard_normal((48_000, d)) @ chol.T
    asinh_fit = AsinhTransform.fit(full_a)
    a_full = asinh_fit.transform(full_a)
    asinh_center = a_full.mean(axis=0)
    asinh_cov = np.atleast_2d(np.cov(a_full, rowvar=False))
    asinh_wh = WhitenedAsinhTransform.fit(
        full_a[:4],
        asinh_stats={
            "medians": asinh_fit.medians,
            "scales": asinh_fit.scales,
            "is_constant": asinh_fit.is_constant,
            "center": asinh_center,
            "cov": asinh_cov,
        },
    )
    z_full = asinh_wh.transform(full_a)
    asinh_radial_thr = np.quantile(np.sqrt(np.sum(z_full * z_full, axis=1)), [0.05, 0.5, 0.95])
    lin_fit = fit_linear_calib_stats(full_a, asinh=asinh_fit)

    # Thinned directly from full_a (8 chains x 225 = 1800, D/N = 0.111) + independent 8-chain pool_b.
    a_chains = full_a.reshape(8, 6000, d)[:, ::26, :][:, :225, :]
    b_chains = (rng.standard_normal((8 * 225, d)) @ chol.T).reshape(8, 225, d)
    chains = np.concatenate([a_chains, b_chains], axis=0)
    pool_b = b_chains.reshape(-1, d)

    # Use a real Grade-B case id so load_or_bootstrap_friends_referee takes the Grade-B path.
    cid = "friends_meas_error_missing"
    secret = RefereeSecret(b"friends-v06-hotelling-regression-key")

    for mode in ("legacy_asinh_only", "full_asinh_and_lin"):
        ref_dir = tmp_path / mode
        ref_dir.mkdir()
        payload = {
            "chains": chains.astype(np.float32),
            "asinh_medians": asinh_fit.medians,
            "asinh_scales": asinh_fit.scales,
            "asinh_is_constant": asinh_fit.is_constant,
            "asinh_center": asinh_center,
            "asinh_cov": asinh_cov.astype(np.float32),
        }
        if mode == "full_asinh_and_lin":
            payload.update(
                asinh_radial_thr=asinh_radial_thr,
                lin_scale=lin_fit["scale"],
                lin_corr=lin_fit["corr"].astype(np.float32),
                lin_radial_thr=lin_fit["radial_thr"],
            )
        np.savez_compressed(ref_dir / f"{cid}.npz", **payload)
        loaded = load_friends_reference_pool(cid, ref_dir=ref_dir)
        assert loaded is not None
        assert ("lin_stats" in loaded) == (mode == "full_asinh_and_lin")

        ref = load_or_bootstrap_friends_referee(
            cid,
            n_draws=1000,
            secret=secret,
            seed=17,
            n_null=120,
            ref_dir=ref_dir,
            shared_reference=False,
        )
        assert ref.null is not None and np.all(np.isfinite(ref.null.thresholds))
        lin95_vals = []
        t5_passes = []
        rungs = []
        for _ in range(10):
            x = pool_b[rng.choice(len(pool_b), size=1000, replace=False)]
            v = ref.evaluate_run(x)
            dom = ref._domain_per_draw(x, ref.transform.transform(x)).mean(axis=0)  # noqa: SLF001
            lin95_vals.append(float(dom[5]))
            t5_passes.append(v.stats["T5_domain"] <= ref.null.thresholds[-1, 4])
            rungs.append(v.rung)
        mean_lin95 = float(np.mean(lin95_vals))
        assert 0.025 <= mean_lin95 <= 0.080, f"{mode}: linear_radial_gt_q95={mean_lin95:.4f} (Hotelling inflation)"
        assert sum(t5_passes) >= 9, f"{mode}: T5_domain passed only {sum(t5_passes)}/10"
        assert all(r in ("Standard", "Precision") for r in rungs), f"{mode}: degraded rungs {rungs}"
        assert sum(r == "Precision" for r in rungs) >= 8, f"{mode}: Precision {sum(r == 'Precision' for r in rungs)}/10"
        assert not ref.evaluate_run(0.85 * pool_b[:1000]).rung_passes["Precision"], f"{mode}: 0.85x defect passed"


@pytest.mark.parametrize("case_id", FRIENDS_V06_CASE_IDS)
def test_v06_real_reference_pool_b_passes_t5_domain(case_id: str) -> None:
    """True out-of-sample pool_b draws pass T5_domain with unbiased linear_radial_gt_q95 (~0.05)."""
    from apin_eval.friends_targets import (
        FRIENDS_REF_DIR,
        load_friends_reference_pool,
        load_or_bootstrap_friends_referee,
    )
    from apin_eval.referee_v2 import RefereeSecret

    if not (FRIENDS_REF_DIR / f"{case_id}.npz").is_file():
        pytest.skip(f"reference pool {case_id}.npz not present")

    pool = load_friends_reference_pool(case_id)
    assert pool is not None
    pool_b = pool["pool_b"]
    n_draws = min(1000, len(pool_b))
    secret = RefereeSecret(b"friends-v06-real-pool-b-check-01")
    ref = load_or_bootstrap_friends_referee(
        case_id,
        n_draws=n_draws,
        secret=secret,
        seed=17,
        n_null=120,
        shared_reference=False,
    )
    assert ref.null is not None and np.all(np.isfinite(ref.null.thresholds))
    rng = np.random.default_rng(1234)
    lin95_vals = []
    t5_passes = []
    rungs = []
    for _ in range(10):
        x = pool_b[rng.choice(len(pool_b), size=n_draws, replace=False)]
        v = ref.evaluate_run(x)
        dom = ref._domain_per_draw(x, ref.transform.transform(x)).mean(axis=0)  # noqa: SLF001
        lin95_vals.append(float(dom[5]))
        t5_passes.append(v.stats["T5_domain"] <= ref.null.thresholds[-1, 4])
        rungs.append(v.rung)

    mean_lin95 = float(np.mean(lin95_vals))
    assert 0.020 <= mean_lin95 <= 0.085, f"{case_id}: pool_b linear_radial_gt_q95={mean_lin95:.4f} (expected ~0.05)"
    assert sum(t5_passes) >= 9, f"{case_id}: pool_b T5_domain passed only {sum(t5_passes)}/10"
    assert all(r in ("Standard", "Precision") for r in rungs), f"{case_id}: pool_b rungs={rungs}"
    assert sum(r == "Precision" for r in rungs) >= 9, f"{case_id}: pool_b Precision={sum(r == 'Precision' for r in rungs)}/10"
