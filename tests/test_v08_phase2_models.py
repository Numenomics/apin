"""Unit tests for v0.8 Eval Suite Refresh (Phase 2 — 7 New Orthogonal Models)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import eval_orchestrator as co, panels
from apin_eval.baselines import _jax_lane
from apin_eval.posteriordb_targets import ALL_PDB_CASE_IDS, PDB_V08_PHASE2_CASE_IDS, get_posteriordb_target
from apin_eval.referee_v2 import RefereeSecret
from apin_eval.split_registry import load_split_registry
from apin_eval.v08_suite import V08_ALL_ACTIVE_CASE_IDS, V08_HEADLINE_SPLITS, V08_ORTHOGONAL_CASE_IDS
from harness import models, reference

EXPECTED_PHASE2 = (
    "pdb_varying_intercepts",
    "pdb_stochastic_volatility",
    "pdb_roaches_zinb",
    "pdb_r2d2m2_multilevel",
    "pdb_gdsem_heteroscedastic",
    "pdb_mv_regression_lkj",
    "pdb_multinomial_hier",
)


def test_v08_phase2_orthogonal_board_and_zero_leakage() -> None:
    assert PDB_V08_PHASE2_CASE_IDS == EXPECTED_PHASE2
    assert V08_ORTHOGONAL_CASE_IDS == EXPECTED_PHASE2
    for cid in EXPECTED_PHASE2:
        assert cid in ALL_PDB_CASE_IDS
        assert cid in V08_ALL_ACTIVE_CASE_IDS
    got, resolved = co.resolve_split_cases((), "v08_orthogonal")
    assert resolved == "v08_orthogonal"
    assert got == EXPECTED_PHASE2

    reg = load_split_registry()
    reg.check_no_leakage(V08_ORTHOGONAL_CASE_IDS, V08_HEADLINE_SPLITS["v08_val"])
    reg.check_no_leakage(V08_ORTHOGONAL_CASE_IDS, V08_HEADLINE_SPLITS["v08_holdout"])
    reg.check_no_leakage(V08_ORTHOGONAL_CASE_IDS, V08_HEADLINE_SPLITS["v08_posteriordb_holdout"])


@pytest.mark.parametrize("cid", EXPECTED_PHASE2)
def test_v08_phase2_model_grade_b_pool_jax_and_sources(cid: str) -> None:
    name = cid.removeprefix("pdb_")
    allm = models.load()
    assert name in allm
    m = allm[name]
    assert m.stan_file.is_file()
    assert m.data_shipped is True
    data_path = m.data_file(fetch=False)
    assert data_path.is_file()

    # Documented in models/data/SOURCES.md
    sources_md = (ROOT / "models" / "data" / "SOURCES.md").read_text(encoding="utf-8")
    assert f"| {name} |" in sources_md

    # Grade B split-half verified reference with 0 BH disputes
    reg = load_split_registry()
    assert reg.get(cid).reference_grade == "B"
    ref = reference.load(name)
    assert ref is not None and ref.halves and not reference.disputed(ref).any()

    # Compact < 1 MiB chain pool loads cleanly
    pool_file = ROOT / "models" / "reference" / "posteriordb" / f"{cid}.npz"
    assert pool_file.is_file() and pool_file.stat().st_size <= 1_048_576
    target = get_posteriordb_target(cid)
    assert target.dim == models.ALL_PDB_DIMENSIONS[cid]
    assert target.chains.shape[2] == len(target.param_names)

    # Verify mean and SD of shipped pool agree closely (< 0.05 SD median, < 0.15 SD max) with full Grade B summary
    flat = target.chains.reshape(-1, len(target.param_names))
    name_to_ref_idx = {n: i for i, n in enumerate(ref.names)}
    mean_drifts = []
    sd_drifts = []
    for j, pname in enumerate(target.param_names):
        ri = name_to_ref_idx[pname]
        ref_loc = float(ref.loc[ri])
        ref_scale = float(ref.scale[ri])
        mean_drifts.append(abs(float(flat[:, j].mean()) - ref_loc) / ref_scale)
        sd_drifts.append(abs(float(flat[:, j].std(ddof=1)) - ref_scale) / ref_scale)
    assert float(np.median(mean_drifts)) < 0.05, f"{cid} median mean drift {np.median(mean_drifts):.4f}"
    assert float(np.max(mean_drifts)) < 0.15, f"{cid} max mean drift {np.max(mean_drifts):.4f}"
    assert float(np.median(sd_drifts)) < 0.05, f"{cid} median sd drift {np.median(sd_drifts):.4f}"

    # Verify Grade B reference JSON certifies thin=1 across 100% of post-warmup transitions.
    ref_doc = json.loads((ROOT / "models" / "reference" / f"{name}.json").read_text(encoding="utf-8"))
    meta = ref_doc["meta"]
    assert meta["settings"]["cmdstan_thin"] == 1
    assert meta["checks"]["divergences"] == 0
    assert meta["checks"]["transitions_checked"] >= 80_000
    assert meta["checks"]["rhat_max"] <= 1.01
    assert meta["checks"]["ess_bulk_min"] >= 1000.0

    # Execute BOTH RefereeV2 construction AND panels._reference_panel_case end-to-end,
    # and assert out-of-sample radial calibration on disjoint evaluation chains!
    secret = RefereeSecret(b"v08-phase2-scoring-test-secret!!")
    referee = target.referee(n_draws=256, secret=secret, n_null=20)
    assert referee.transform.dim == len(target.param_names)
    roles = target._disjoint_role_chains()
    assert roles is not None
    _, _, eval_ch = roles
    ev = np.vstack(eval_ch)
    z_ev = referee.transform.transform(ev)
    r_ev = np.linalg.norm(z_ev, axis=1)
    assert 0.30 <= float(np.mean(r_ev <= referee._radial_thr[1])) <= 0.70, f"{cid} biased asinh radial q50"
    assert 0.85 <= float(np.mean(r_ev <= referee._radial_thr[2])) <= 1.00, f"{cid} biased asinh radial q95"
    y_ev = (ev - referee.transform.asinh.medians[None, :]) / referee._lin_scale[None, :]
    lr_ev = np.linalg.norm(y_ev @ referee._lin_whitener, axis=1)
    assert 0.30 <= float(np.mean(lr_ev <= referee._lin_radial_thr[1])) <= 0.70, f"{cid} biased linear radial q50"
    assert 0.85 <= float(np.mean(lr_ev <= referee._lin_radial_thr[2])) <= 1.00, f"{cid} biased linear radial q95"

    pcase = panels._reference_panel_case(cid, seed=0)
    assert pcase.case_id == cid and len(pcase.case_spec.coord_refs) == len(target.param_names)

    # Exact JAX/NumPy mirror evaluates finite at u=0 and across case_parity_spec seeds 0 and 4
    data = json.loads(data_path.read_text(encoding="utf-8"))
    fn = _jax_lane.jax_bundle_logp(cid, data, jnp=np)
    assert np.isfinite(float(fn(np.zeros(target.dim, dtype=np.float64))))
    for seed in (0, 4):
        pts, lt, gt = _jax_lane.case_parity_spec(cid, target.dim, seed=seed)
        assert lt == _jax_lane.LP_TOL and gt == _jax_lane.GRAD_TOL
        vals = np.array([float(fn(p)) for p in pts], dtype=np.float64)
        assert np.isfinite(vals).all(), f"non-finite JAX/NumPy mirror on {cid} seed={seed}"


def test_v08_orthogonal_default_plan_worker_and_collect(tmp_path: Path) -> None:
    """Default make_plan(..., split='v08_orthogonal') must route via broker + block_split_ref and collect cleanly."""
    plan = co.make_plan((), ["cmdstan_diag_e"], split="v08_orthogonal", n_seeds=2, n_draws=200, n_null=20)
    assert plan["backend"] == "broker"
    assert plan["budget"]["block_split_ref"] is True

    # Build a small 1-case plan on v08_orthogonal and run make_plan -> run_worker -> collect end-to-end.
    small_plan = co.make_plan(
        ["pdb_varying_intercepts"],
        ["cmdstan_diag_e"],
        split="v08_orthogonal",
        n_seeds=2,
        n_draws=200,
        n_null=20,
    )
    assert small_plan["backend"] == "broker"
    assert small_plan["budget"]["block_split_ref"] is True
    target = get_posteriordb_target("pdb_varying_intercepts")

    def fake_runner(cell: co.Cell, shard_doc: dict, out_dir: Path, pair: tuple) -> dict:
        rng = np.random.default_rng(cell.seed + 100)
        pool = target.chains.reshape(-1, target.chains.shape[-1])
        idx = rng.integers(0, len(pool), size=(4, 50))
        return {
            "status": "ok",
            "draws": pool[idx],
            "constrained": True,
            "wall_seconds": 0.25,
            "evals": 1000,
            "divergences": 0,
        }

    shard = {
        **{k: v for k, v in small_plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(small_plan, 0)],
    }
    res = co.run_worker(shard, tmp_path / "work", method_runner=fake_runner, probe=lambda: 0.01)
    collected = co.collect(small_plan, [res], include_quarantined=True)
    cell_out = collected["per_case"]["pdb_varying_intercepts"]["cmdstan_diag_e"]
    assert cell_out["status"] == {"ok": 2}
    assert cell_out["reliability"] == "ok"
    assert cell_out["bias_ess"] is not None and cell_out["bias_ess"]["bias_ess"] > 20.0


def test_v08_phase2_jax_gradients_at_origin_match_bridgestan() -> None:
    """Verify FP64 JAX gradients at u=0 and selective zero predictors match BridgeStan (catches softplus kinks)."""
    jax = pytest.importorskip("jax")
    bs = pytest.importorskip("bridgestan")
    jax.config.update("jax_enable_x64", True)
    from harness import stan_library

    allm = models.load()
    for cid in ("pdb_varying_intercepts", "pdb_stochastic_volatility", "pdb_roaches_zinb"):
        m = allm[cid.removeprefix("pdb_")]
        data_path = m.data_file(fetch=False)
        lib = stan_library.library(m.stan_file, ROOT / "build")
        bsm = bs.StanModel(str(lib), str(data_path), warn=False)
        data = json.loads(data_path.read_text(encoding="utf-8"))
        dim = bsm.param_unc_num()
        ref = _jax_lane.bridgestan_lp_grad(bsm)
        cand = _jax_lane.jax_lp_grad(_jax_lane.jax_bundle_logp(cid, data), jax=jax)
        half_zero = np.zeros((1, dim), dtype=np.float64)
        half_zero[0, ::2] = 0.25
        pts = np.vstack([np.zeros((1, dim), dtype=np.float64), half_zero])
        rep = _jax_lane.require_parity(ref, cand, pts, lp_tol=_jax_lane.LP_TOL, grad_tol=_jax_lane.GRAD_TOL)
        assert rep.passed


def test_gdsem_marker_variable_identification() -> None:
    stan_src = (ROOT / "models" / "gdsem_heteroscedastic.stan").read_text(encoding="utf-8")
    assert "nu_y[1] = 0.0;" in stan_src
    assert "lambda_y[1] = 1.0;" in stan_src
    assert models.ALL_PDB_DIMENSIONS["pdb_gdsem_heteroscedastic"] == 220
    panel = panels.build_frontier_board_panel("v08_orthogonal", seed=3200)
    assert [c.case_id for c in panel] == list(EXPECTED_PHASE2)


def test_v08_phase2_num_twins_and_parity_receipts() -> None:
    receipts_doc = json.loads((ROOT / "models" / "num" / "parity_receipts.json").read_text(encoding="utf-8"))
    by_case = {r["case_id"]: r for r in receipts_doc["receipts"]}
    for cid in EXPECTED_PHASE2:
        name = cid.removeprefix("pdb_")
        assert (ROOT / "models" / "num" / f"{name}.num").is_file()
        assert cid in by_case, f"missing parity receipt for {cid}"
        rec = by_case[cid]
        assert rec["passed"] is True, f"parity receipt failed for {cid}: {rec}"
        assert rec["max_lp_rel_err"] < 1e-10
        assert rec["max_grad_rel_err"] < 1e-10
