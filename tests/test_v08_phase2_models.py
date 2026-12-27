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

    # Verify mean and SD of shipped pool agree closely (< 0.05 SD median) with full Grade B summary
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
    assert float(np.median(sd_drifts)) < 0.05, f"{cid} median sd drift {np.median(sd_drifts):.4f}"

    # Execute BOTH RefereeV2 construction AND panels._reference_panel_case end-to-end!
    secret = RefereeSecret(b"v08-phase2-scoring-test-secret!!")
    referee = target.referee(n_draws=256, secret=secret, n_null=20)
    assert referee.transform.dim == len(target.param_names)
    pcase = panels._reference_panel_case(cid, seed=0)
    assert pcase.case_id == cid and len(pcase.case_spec.coord_refs) == len(target.param_names)

    # Exact JAX/NumPy mirror evaluates finite across case_parity_spec seeds 0 and 4
    data = json.loads(data_path.read_text(encoding="utf-8"))
    fn = _jax_lane.jax_bundle_logp(cid, data, jnp=np)
    for seed in (0, 4):
        pts, lt, gt = _jax_lane.case_parity_spec(cid, target.dim, seed=seed)
        assert lt == _jax_lane.LP_TOL and gt == _jax_lane.GRAD_TOL
        vals = np.array([float(fn(p)) for p in pts], dtype=np.float64)
        assert np.isfinite(vals).all(), f"non-finite JAX/NumPy mirror on {cid} seed={seed}"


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
