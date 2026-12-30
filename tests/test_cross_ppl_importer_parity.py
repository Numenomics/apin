"""Cross-PPL & White-Box Importer Parity CI Gate test suite.

Covers:
1. Offline schema, canonical ordering, and zero-drift cryptographic SHA-256 verification of
   `apin_eval/expected_importer_gaps.json` and `models/num/parity_receipts.json` (including
   unique/complete corpus coverage, required file enforcement, contradictory `ported_*` field
   rejection, and strict ULP `c_trunc_nats` accounting).
2. Exhaustive unit tests of the strict bidirectional ratchet (regressions, stale gaps that
   now pass, parity mismatches > 1e-10, error-signature drift, missing evaluations, and
   independent offline+live ratcheting).
3. Mocked end-to-end importer & backend parity tests (strict requested `tol` enforcement,
   parameter permutation, `extracted_data` flattening, broken optional binding detection,
   absolute-path redaction, and CLI JSON/Markdown report generation).
4. Live white-box importer + cross-PPL parity tests (`import-stan`, `import-pymc`,
   `import-numpyro`, plus `BridgeStan` under `-m slow`) whenever `num_bench` and optional
   PPL / `numenomics` Python bindings are present in the environment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

import apin_eval.importer_parity as ip
from apin_eval.importer_parity import (
    DEFAULT_PARITY_TOL,
    EXPECTED_GAPS_PATH,
    EXPECTED_GAPS_SCHEMA,
    PARITY_REPORT_SCHEMA,
    STAN_PARITY_RECEIPTS_PATH,
    BrokenOptionalBindingError,
    ExpectedImporterGap,
    ImporterCheckRow,
    detect_available_tools,
    discover_numenomics_py_bindings,
    evaluate_imported_v09_num_parity,
    evaluate_importer_ratchet,
    flatten_importer_extracted_data,
    load_expected_importer_gaps,
    redact_tool_summary,
    resolve_runtime_tools,
    run_parity_ci_gate,
    run_stan_corpus_parity,
    run_v09_cross_ppl_and_importer_parity,
    validate_expected_importer_gaps,
    verify_stan_receipts_integrity,
    verify_v09_offline_integrity,
)
from apin_eval.native_ppl_parity import ConstrainedParityReceipt
from apin_eval.v09_pymc_jax import V09_CASE_IDS, reference_constrained_lp_grad

ROOT = Path(__file__).resolve().parent.parent


def _copy_blr_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Copy `pdb_blr` checked-in files into `tmp_path` and return `(receipt_path, blr_receipt)`."""
    (tmp_path / "models" / "num").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "models" / "blr.stan", tmp_path / "models" / "blr.stan")
    shutil.copy2(ROOT / "models" / "num" / "blr.num", tmp_path / "models" / "num" / "blr.num")
    shutil.copy2(ROOT / "models" / "data" / "sblrc.json", tmp_path / "models" / "data" / "sblrc.json")
    shutil.copy2(ROOT / "models" / "manifest.json", tmp_path / "models" / "manifest.json")
    orig = json.loads(STAN_PARITY_RECEIPTS_PATH.read_text(encoding="utf-8"))
    blr_rec = dict(next(r for r in orig["receipts"] if r["case_id"] == "pdb_blr"))
    rec_path = tmp_path / "models" / "num" / "parity_receipts.json"
    return rec_path, blr_rec


# ---------------------------------------------------------------------------
# 1. Offline manifest schema, zero-drift receipt integrity, and v09 sanity
# ---------------------------------------------------------------------------


def test_expected_importer_gaps_manifest_schema_and_canonical_order() -> None:
    doc, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    assert doc["schema"] == EXPECTED_GAPS_SCHEMA
    problems = validate_expected_importer_gaps(doc, gaps)
    assert problems == [], f"manifest validation failed: {problems}"
    by_importer = {imp: [g for g in gaps if g.importer == imp] for imp in ("import-stan", "import-pymc", "import-numpyro")}
    assert len(by_importer["import-stan"]) == 21
    assert len(by_importer["import-pymc"]) == 10
    assert len(by_importer["import-numpyro"]) == 12


def test_validate_expected_importer_gaps_rejects_bad_schema_dups_and_unsorted() -> None:
    bad_doc = {"schema": "wrong.v0", "importers": ["import-stan"]}
    bad_gaps = [
        ExpectedImporterGap("import-stan", "stan", "pdb_garch11", "cat", "reason", "pat"),
        ExpectedImporterGap("import-stan", "stan", "exact_funnel_10d", "cat", "reason", "pat"),
        ExpectedImporterGap("import-stan", "stan", "pdb_garch11", "", "", ""),
        ExpectedImporterGap("import-pymc", "stan", "nonexistent_case", "cat", "reason", "pat"),
    ]
    problems = validate_expected_importer_gaps(
        bad_doc,
        bad_gaps,
        stan_case_ids={"pdb_garch11", "exact_funnel_10d"},
        v09_case_ids=set(V09_CASE_IDS),
    )
    assert any("invalid schema" in p for p in problems)
    assert any("importers list" in p for p in problems)
    assert any("not canonically sorted" in p for p in problems)
    assert any("duplicate gap entry" in p for p in problems)
    assert any("empty category" in p for p in problems)
    assert any("must use corpus 'v09_pymc_jax'" in p for p in problems)


def test_stan_parity_receipts_zero_drift_and_import_stan_ratchet() -> None:
    """Zero-drift check: on-disk + embedded .stan/.num/data SHA-256 + <=1e-10 bounds + exact import-stan ratchet."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    problems, backend_rows, importer_rows = verify_stan_receipts_integrity(
        receipts_path=STAN_PARITY_RECEIPTS_PATH,
        expected_gaps=gaps,
        tol=DEFAULT_PARITY_TOL,
    )
    assert problems == [], f"Stan receipt drift/integrity errors: {problems}"
    assert len(backend_rows) == 31
    assert all(r.passed for r in backend_rows)
    assert len(importer_rows) == 31
    assert sum(1 for r in importer_rows if r.status == "pass") == 10
    assert sum(1 for r in importer_rows if r.status == "unsupported") == 21

    violations = evaluate_importer_ratchet(
        importer_rows,
        gaps,
        full_corpus_importers=("import-stan",),
        source="receipt",
    )
    assert violations == [], f"import-stan ratchet violations: {violations}"


def test_stan_receipts_drift_detected_on_modified_num_or_fudged_c_trunc(tmp_path: Path) -> None:
    """Mutating a `.num` file or fudging `c_trunc_nats` must fail closed."""
    rec_path, blr_rec = _copy_blr_fixture(tmp_path)

    # 1) Mutate .num on disk -> SHA-256 drift caught!
    (tmp_path / "models" / "num" / "blr.num").write_text("// drifted\n", encoding="utf-8")
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [blr_rec]}), encoding="utf-8")
    problems, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path,
        expected_gaps=(),
        root=tmp_path,
        expected_case_ids={"pdb_blr"},
    )
    assert any("native .num SHA-256 drift" in p for p in problems)

    # 2) Restore .num, but fudge c_trunc_nats -> caught!
    shutil.copy2(ROOT / "models" / "num" / "blr.num", tmp_path / "models" / "num" / "blr.num")
    blr_fudged = dict(blr_rec, c_trunc_nats=blr_rec["c_trunc_nats"] + 1e-4)
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [blr_fudged]}), encoding="utf-8")
    problems2, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path,
        expected_gaps=(),
        root=tmp_path,
        expected_case_ids={"pdb_blr"},
    )
    assert any("c_trunc_nats" in p for p in problems2)


def test_stan_receipts_strict_truncation_fields_and_ulp_tolerance(tmp_path: Path) -> None:
    """P2.6 regression: missing c_trunc fields and sub-1e-12 (>4 ULP) perturbations must fail closed."""
    rec_path, blr_rec = _copy_blr_fixture(tmp_path)

    # 1) Missing c_trunc_count and c_trunc_nats must NOT silently default to 0.
    missing = {k: v for k, v in blr_rec.items() if k not in ("c_trunc_count", "c_trunc_nats")}
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [missing]}), encoding="utf-8")
    probs_missing, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("c_trunc_count" in p for p in probs_missing)
    assert any("c_trunc_nats" in p for p in probs_missing)

    # 2) Boolean / negative c_trunc_count or NaN c_trunc_nats must fail.
    bad_types = dict(blr_rec, c_trunc_count=True, c_trunc_nats=float("inf"))
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [bad_types]}), encoding="utf-8")
    probs_types, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("c_trunc_count" in p for p in probs_types)
    assert any("c_trunc_nats" in p for p in probs_types)

    # 3) 1e-13 perturbation (would have passed loose 1e-12 check!) MUST fail under 4-ULP check.
    tiny_fudge = dict(blr_rec, c_trunc_nats=blr_rec["c_trunc_nats"] + 1e-13)
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [tiny_fudge]}), encoding="utf-8")
    probs_ulp, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("ulp_tol" in p for p in probs_ulp)

    # 4) count == 0 MUST require exact 0.0 (reject even 1e-16!).
    zero_fudge = dict(blr_rec, c_trunc_count=0, c_trunc_nats=1e-16)
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [zero_fudge]}), encoding="utf-8")
    probs_zero, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("exact 0.0 required" in p for p in probs_zero)

    # 5) True 4-ULP boundary on count == 1 (unclamped against math.log(2.0)):
    #    4 * ulp(ln(2)) passes, 5 * ulp(ln(2)) fails!
    ln2 = math.log(2.0)
    u = math.ulp(ln2)
    at_4ulp = dict(blr_rec, c_trunc_count=1, c_trunc_nats=ln2 + 4.0 * u)
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [at_4ulp]}), encoding="utf-8")
    probs_4ulp, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert probs_4ulp == [], probs_4ulp

    at_5ulp = dict(blr_rec, c_trunc_count=1, c_trunc_nats=ln2 + 5.0 * u)
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [at_5ulp]}), encoding="utf-8")
    probs_5ulp, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("ulp_tol" in p for p in probs_5ulp)


def test_stan_receipts_reject_swapped_case_ids_and_model_mismatch(tmp_path: Path) -> None:
    """P1 #3 regression: swapping two supported receipt case_ids fails STAN_CORPUS_CASE_TO_MODEL check."""
    rec_path, blr_rec = _copy_blr_fixture(tmp_path)
    shutil.copy2(ROOT / "models" / "eight_schools_centered.stan", tmp_path / "models" / "eight_schools_centered.stan")
    shutil.copy2(ROOT / "models" / "num" / "eight_schools_centered.num", tmp_path / "models" / "num" / "eight_schools_centered.num")
    shutil.copy2(ROOT / "models" / "data" / "eight_schools.json", tmp_path / "models" / "data" / "eight_schools.json")

    orig = json.loads(STAN_PARITY_RECEIPTS_PATH.read_text(encoding="utf-8"))
    es_rec = dict(next(r for r in orig["receipts"] if r["case_id"] == "pdb_eight_schools_centered"))

    swapped_blr = dict(blr_rec, case_id="pdb_eight_schools_centered")
    swapped_es = dict(es_rec, case_id="pdb_blr")
    rec_path.write_text(
        json.dumps({"n_models": 2, "n_passed": 2, "receipts": [swapped_blr, swapped_es]}),
        encoding="utf-8",
    )
    probs, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path,
        expected_gaps=(),
        root=tmp_path,
        expected_case_ids={"pdb_blr", "pdb_eight_schools_centered"},
    )
    assert any("pdb_eight_schools_centered: receipt model mismatch" in p for p in probs), probs
    assert any("pdb_blr: receipt model mismatch" in p for p in probs), probs


def test_malformed_receipt_fields_serialize_with_allow_nan_false(tmp_path: Path) -> None:
    """P2 regression: malformed/non-finite receipt error fields emit null (never math.inf) in strict JSON."""
    rec_path, blr_rec = _copy_blr_fixture(tmp_path)
    malformed = dict(
        blr_rec,
        max_lp_rel_err="not-a-float",
        max_grad_rel_err=None,
        max_theta_err="NaN",
        c_trunc_nats=None,
    )
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [malformed]}), encoding="utf-8")

    report = run_parity_ci_gate(
        mode="offline",
        include_stan=True,
        include_v09=False,
        receipts_path=rec_path,
        root=tmp_path,
    )
    assert not report.passed
    assert report.backend_rows[0].passed is False
    assert report.backend_rows[0].max_lp_rel_err is None
    assert report.backend_rows[0].max_grad_rel_err is None
    assert report.backend_rows[0].max_theta_err is None
    assert report.backend_rows[0].c_trunc_nats is None
    rendered = json.dumps(report.to_json(), allow_nan=False)
    parsed = json.loads(rendered)
    assert parsed["backend_rows"][0]["max_lp_rel_err"] is None
    assert parsed["backend_rows"][0]["max_grad_rel_err"] is None
    assert parsed["backend_rows"][0]["max_theta_err"] is None
    assert parsed["backend_rows"][0]["c_trunc_nats"] is None


def test_failure_reports_redact_absolute_paths_in_json_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 #5 regression: any multi-segment POSIX absolute path is redacted while URLs & repo paths survive."""
    missing_receipts = tmp_path / "secret_workstation_dir" / "parity_receipts.json"
    fake_binding_err = BrokenOptionalBindingError(
        "broken numenomics Python binding (workspace): failed loading /home/alice/private_env/lib/_numenomics.so "
        "and /workspace/alice/private/file (see https://github.com/Numenomics/apin and models/num/blr.num)"
    )
    monkeypatch.setattr(ip, "resolve_runtime_tools", lambda **_kw: (_ for _ in ()).throw(fake_binding_err))

    report = run_parity_ci_gate(
        mode="offline",
        include_stan=True,
        include_v09=False,
        receipts_path=missing_receipts,
    )
    assert not report.passed
    raw_json = json.dumps(report.to_json(), allow_nan=False)
    raw_md = report.to_markdown()

    for rendered in (raw_json, raw_md):
        assert "/home/alice" not in rendered
        assert "/workspace/alice/private/file" not in rendered
        assert "secret_workstation_dir" not in rendered
        assert str(tmp_path) not in rendered
        assert str(Path.home()) not in rendered
        assert "<redacted-path>" in rendered
        assert "https://github.com/Numenomics/apin" in rendered
        assert "models/num/blr.num" in rendered


def test_stan_receipts_reject_contradictory_or_invalid_ported_fields(tmp_path: Path) -> None:
    """P1.2 regression: unsupported cannot mask numeric ported errors; missing/unknown status fails."""
    rec_path, blr_rec = _copy_blr_fixture(tmp_path)

    # 1) ported_status="unsupported" WITH numeric ported_max_lp_rel_err -> contradictory & mismatch!
    bad_unsup_numeric = dict(
        blr_rec,
        ported_status="unsupported",
        ported_max_lp_rel_err=1e-2,
        ported_max_grad_rel_err=1e-2,
        ported_reduced_dim=6,
        ported_error="unsupported construct",
    )
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [bad_unsup_numeric]}), encoding="utf-8")
    probs1, _, imp1 = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("contradictory `ported_status='unsupported'`" in p for p in probs1)
    assert imp1[0].status == "mismatch"

    # 2) ported_status="unsupported" WITHOUT ported_error -> contradictory & mismatch!
    bad_unsup_no_err = dict(
        blr_rec,
        ported_status="unsupported",
        ported_max_lp_rel_err=None,
        ported_max_grad_rel_err=None,
        ported_reduced_dim=None,
        ported_error=None,
    )
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [bad_unsup_no_err]}), encoding="utf-8")
    probs2, _, imp2 = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("contradictory `ported_status='unsupported'`" in p for p in probs2)
    assert imp2[0].status == "mismatch"

    # 3) ported_status="ok" WITH non-null ported_error -> contradictory & mismatch!
    bad_ok = dict(blr_rec, ported_status="ok", ported_error="should not be set")
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [bad_ok]}), encoding="utf-8")
    probs3, _, imp3 = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("ported_status='ok'" in p for p in probs3)
    assert imp3[0].status == "mismatch"

    # 4) Missing / unknown ported_status -> rejected & mismatch!
    bad_status = dict(blr_rec, ported_status="partial")
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [bad_status]}), encoding="utf-8")
    probs4, _, imp4 = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("invalid `ported_status`" in p for p in probs4)
    assert imp4[0].status == "mismatch"


def test_stan_receipts_fail_on_missing_required_files_duplicates_and_incomplete_corpus(tmp_path: Path) -> None:
    """P1.3 regression: missing required .stan/.json files, duplicate IDs, and unreceipted .num fail hard."""
    rec_path, blr_rec = _copy_blr_fixture(tmp_path)
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [blr_rec]}), encoding="utf-8")

    # 1) Missing required checked-in .stan file -> MUST fail (never silently skip SHA-256!)
    (tmp_path / "models" / "blr.stan").unlink()
    probs_no_stan, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("missing required checked-in .stan file" in p for p in probs_no_stan)
    shutil.copy2(ROOT / "models" / "blr.stan", tmp_path / "models" / "blr.stan")

    # 2) Missing required shipped data JSON -> MUST fail (never silently skip SHA-256!)
    (tmp_path / "models" / "data" / "sblrc.json").unlink()
    probs_no_data, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("missing required shipped data JSON" in p for p in probs_no_data)
    shutil.copy2(ROOT / "models" / "data" / "sblrc.json", tmp_path / "models" / "data" / "sblrc.json")

    # 3) Duplicate receipt case_id -> MUST fail!
    rec_path.write_text(json.dumps({"n_models": 2, "n_passed": 2, "receipts": [blr_rec, blr_rec]}), encoding="utf-8")
    probs_dup, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path, expected_gaps=(), root=tmp_path, expected_case_ids={"pdb_blr"}
    )
    assert any("duplicate receipt case_id" in p for p in probs_dup)

    # 4) Missing corpus coverage AND unreceipted .num file on disk -> BOTH caught!
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [blr_rec]}), encoding="utf-8")
    (tmp_path / "models" / "num" / "extra_untracked_model.num").write_text("model extra_untracked_model() {}\n", encoding="utf-8")
    probs_cov, _, _ = verify_stan_receipts_integrity(
        receipts_path=rec_path,
        expected_gaps=(),
        root=tmp_path,
        expected_case_ids={"pdb_blr", "pdb_garch11"},
    )
    assert any("missing required Stan corpus receipt" in p and "pdb_garch11" in p for p in probs_cov)
    assert any("unreceipted Stan model" in p and "extra_untracked_model" in p for p in probs_cov)


def test_v09_offline_integrity_all_13_models() -> None:
    rows = verify_v09_offline_integrity()
    assert len(rows) == 13
    assert {r.case_id for r in rows} == set(V09_CASE_IDS)
    assert all(r.passed for r in rows), [r for r in rows if not r.passed]


# ---------------------------------------------------------------------------
# 2. Strict bidirectional ratchet unit tests (including independent offline+live)
# ---------------------------------------------------------------------------


def _sample_gaps() -> list[ExpectedImporterGap]:
    return [
        ExpectedImporterGap(
            importer="import-pymc",
            corpus="v09_pymc_jax",
            case_id="v09_coal_mining_disasters",
            category="unsupported_potential",
            reason="pm.Potential unsupported",
            error_pattern="pm.Potential",
        ),
        ExpectedImporterGap(
            importer="import-numpyro",
            corpus="v09_pymc_jax",
            case_id="v09_semi_supervised_hmm",
            category="jax_control_flow",
            reason="lax.scan unsupported",
            error_pattern="primitive 'scan'",
        ),
    ]


def test_ratchet_passes_when_pass_and_expected_gaps_match() -> None:
    rows = [
        ImporterCheckRow("import-pymc", "v09_pymc_jax", "v09_pymc_mmm", "pass", 1e-15, 1e-14, n_points=32),
        ImporterCheckRow(
            "import-pymc",
            "v09_pymc_jax",
            "v09_coal_mining_disasters",
            "unsupported",
            error="NotImplementedError: `pm.Potential` terms are not supported",
        ),
        ImporterCheckRow(
            "import-numpyro",
            "v09_pymc_jax",
            "v09_semi_supervised_hmm",
            "unsupported",
            error="UnsupportedNumPyroModelError: JAX primitive 'scan' is not supported",
        ),
    ]
    assert evaluate_importer_ratchet(rows, _sample_gaps(), full_corpus_importers=("import-pymc", "import-numpyro")) == []


def test_ratchet_fails_on_regression_of_passing_model() -> None:
    rows = [
        ImporterCheckRow(
            "import-pymc",
            "v09_pymc_jax",
            "v09_pymc_mmm",
            "unsupported",
            error="NotImplementedError: regression!",
        ),
    ]
    viols = evaluate_importer_ratchet(rows, _sample_gaps())
    assert len(viols) == 1
    assert viols[0].kind == "unexpected_failure"
    assert viols[0].case_id == "v09_pymc_mmm"


def test_ratchet_fails_when_tracked_gap_now_passes() -> None:
    """When a previously tracked gap starts passing, CI MUST fail so we tighten the ratchet."""
    rows = [
        ImporterCheckRow(
            "import-pymc",
            "v09_pymc_jax",
            "v09_coal_mining_disasters",
            "pass",
            max_lp_rel_err=1e-15,
            max_grad_rel_err=2e-15,
            n_points=32,
        ),
    ]
    viols = evaluate_importer_ratchet(rows, _sample_gaps())
    assert len(viols) == 1
    assert viols[0].kind == "stale_gap_now_passes"
    assert "remove it from" in viols[0].message


def test_ratchet_fails_on_parity_mismatch_even_if_tracked_as_gap() -> None:
    """Numerical parity mismatch (>1e-10) can NEVER be masked by a gap allowlist entry."""
    rows = [
        ImporterCheckRow(
            "import-pymc",
            "v09_pymc_jax",
            "v09_coal_mining_disasters",
            "mismatch",
            max_lp_rel_err=1e-4,
            max_grad_rel_err=1e-3,
            error="pm.Potential parity mismatch",
        ),
    ]
    viols = evaluate_importer_ratchet(rows, _sample_gaps())
    assert len(viols) == 1
    assert viols[0].kind == "parity_mismatch"


def test_ratchet_fails_on_error_pattern_drift_or_crash() -> None:
    rows = [
        ImporterCheckRow(
            "import-pymc",
            "v09_pymc_jax",
            "v09_coal_mining_disasters",
            "unsupported",
            error="ValueError: completely unrelated parser failure",
        ),
        ImporterCheckRow(
            "import-numpyro",
            "v09_pymc_jax",
            "v09_semi_supervised_hmm",
            "error",
            error="RuntimeError: segfault in tracer",
        ),
    ]
    viols = evaluate_importer_ratchet(rows, _sample_gaps())
    assert len(viols) == 2
    assert all(v.kind == "gap_error_mismatch" for v in viols)


def test_ratchet_fails_when_full_corpus_gap_not_evaluated() -> None:
    viols = evaluate_importer_ratchet([], _sample_gaps(), full_corpus_importers=("import-pymc",))
    assert len(viols) == 1
    assert viols[0].kind == "missing_gap_evaluation"
    assert viols[0].case_id == "v09_coal_mining_disasters"


def test_gate_ratchets_offline_receipts_and_live_stan_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1.1 regression: a stale/broken ported receipt in parity_receipts.json MUST fail even when live Stan passes."""
    orig = json.loads(STAN_PARITY_RECEIPTS_PATH.read_text(encoding="utf-8"))
    # Mutate receipt for pdb_garch11 (a tracked import-stan gap) to pretend it passed in the receipt file.
    mutated = json.loads(json.dumps(orig))
    for r in mutated["receipts"]:
        if r["case_id"] == "pdb_garch11":
            r["ported_status"] = "ok"
            r["ported_reduced_dim"] = 4
            r["ported_max_lp_rel_err"] = 1e-15
            r["ported_max_grad_rel_err"] = 1e-15
            r["ported_error"] = None
    bad_receipts_path = tmp_path / "parity_receipts.json"
    bad_receipts_path.write_text(json.dumps(mutated), encoding="utf-8")

    fake_bench = tmp_path / "num_bench"
    fake_bench.write_text("#!/bin/sh\n", encoding="utf-8")

    _, real_gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    stan_gap_map = {g.case_id: g for g in real_gaps if g.importer == "import-stan"}

    # Live runner returns 100% clean live rows matching the manifest!
    def _clean_live_stan(*, num_bench: Path, only: Any = None, use_bridgestan: bool = False, tol: float = 1e-10):
        live_rows = []
        for r in orig["receipts"]:
            cid = r["case_id"]
            if cid in stan_gap_map:
                live_rows.append(
                    ImporterCheckRow(
                        "import-stan", "stan", cid, "unsupported", error=stan_gap_map[cid].error_pattern, source="live"
                    )
                )
            else:
                live_rows.append(
                    ImporterCheckRow("import-stan", "stan", cid, "pass", 0.0, 0.0, n_points=8, source="live")
                )
        return [], live_rows

    monkeypatch.setattr(ip, "run_stan_corpus_parity", _clean_live_stan)
    monkeypatch.setattr(
        ip,
        "resolve_runtime_tools",
        lambda **_kw: {
            "num_bench_path": fake_bench,
            "bindings": None,
            "bridgestan": False,
            "pymc": False,
            "jax": False,
            "numpyro": False,
        },
    )

    report = run_parity_ci_gate(
        mode="auto",
        include_stan=True,
        include_v09=False,
        receipts_path=bad_receipts_path,
    )
    assert not report.passed
    assert any(
        v.kind == "stale_gap_now_passes" and v.case_id == "pdb_garch11" and v.source == "receipt"
        for v in report.ratchet_violations
    ), report.ratchet_violations


# ---------------------------------------------------------------------------
# 3. Mocked end-to-end importer parity, strict tol, broken bindings & redaction
# ---------------------------------------------------------------------------


def test_flatten_importer_extracted_data_merges_dims_and_arrays() -> None:
    flat = flatten_importer_extracted_data(
        {
            "dims": {"N": np.int64(10), "P": 3},
            "X": np.ones((2, 3), dtype=np.float64),
            "y": [0, 1],
        }
    )
    assert flat == {"N": 10, "P": 3, "X": [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], "y": [0, 1]}


def test_evaluate_imported_v09_num_parity_with_mock_num_bench_and_permuted_params() -> None:
    """Verify exact constrained pullback, permuted parameter names, and strict tol rejection."""
    case_id = "v09_coal_mining_disasters"  # 2 positive params: early_rate, late_rate
    ref_fn = reference_constrained_lp_grad(case_id)

    def _make_mock_probe(*, lp_bias: float = 0.0, grad_bias: float = 0.0, swap_order: bool = True):
        def _probe(_nf: Path, _data: dict[str, Any], q_pts: np.ndarray) -> dict[str, Any]:
            names = ["late_rate", "early_rate"] if swap_order else ["early_rate", "late_rate"]
            if q_pts.size == 0:
                return {"reduced_param_names": names, "probes": []}
            probes = []
            for q_row in q_pts:
                q_c = np.array([q_row[1], q_row[0]], dtype=np.float64) if swap_order else q_row
                th = np.exp(q_c)
                lp_c, g_c = ref_fn(th)
                log_jac = float(np.sum(q_c))
                g_unc_c = (g_c + grad_bias) * th + 1.0
                g_unc = np.array([g_unc_c[1], g_unc_c[0]], dtype=np.float64) if swap_order else g_unc_c
                probes.append(
                    {
                        "status": "finite",
                        "logp": float(lp_c + log_jac + lp_bias),
                        "log_jac": log_jac,
                        "grad": g_unc.tolist(),
                        "theta": (th[[1, 0]] if swap_order else th).tolist(),
                    }
                )
            return {"reduced_param_names": names, "probes": probes}

        return _probe

    ok_row = evaluate_imported_v09_num_parity(
        case_id,
        "import-pymc",
        "model v09_coal_mining_disasters() {}",
        {},
        probe_fn=_make_mock_probe(lp_bias=0.0, swap_order=True),
        check_native=False,
    )
    assert ok_row.status == "pass"
    assert ok_row.max_lp_rel_err is not None and ok_row.max_lp_rel_err <= 1e-14
    assert ok_row.max_grad_rel_err is not None and ok_row.max_grad_rel_err <= 1e-14

    bad_row = evaluate_imported_v09_num_parity(
        case_id,
        "import-pymc",
        "model v09_coal_mining_disasters() {}",
        {},
        probe_fn=_make_mock_probe(lp_bias=1e-5, swap_order=False),
        check_native=False,
    )
    assert bad_row.status == "mismatch"


def test_v09_backend_and_imported_parity_enforce_strict_requested_tol(monkeypatch: pytest.MonkeyPatch) -> None:
    """P2.4 regression: honor caller `tol` on v09 backends and reject `lp_rel > tol` via additive slack."""
    captured_tols: list[tuple[float, float]] = []

    def _fake_verify(case_id: str, **kwargs: Any) -> dict[str, ConstrainedParityReceipt]:
        captured_tols.append((float(kwargs["rel_tol"]), float(kwargs["abs_tol"])))
        # Simulate a receipt that passed additive slack `abs_tol + rel_tol * |ref|`,
        # yet has reported `max_grad_rel_err = 1.4e-10 > tol = 1e-10`!
        return {
            "jax_blackjax": ConstrainedParityReceipt(
                case_id=case_id,
                reference_ppl="scipy_ref",
                candidate_ppl="jax_blackjax",
                n_points=32,
                seed=0,
                rel_tol=float(kwargs["rel_tol"]),
                abs_tol=float(kwargs["abs_tol"]),
                allow_constant_offset=True,
                lp_offset_nats=0.0,
                lp_offset_spread=0.0,
                max_lp_abs_err=1e-12,
                max_lp_rel_err=1e-12,
                raw_max_lp_abs_err=1e-12,
                raw_max_lp_rel_err=1e-12,
                max_grad_abs_err=1.4e-10,
                max_grad_rel_err=1.4e-10,
                status="pass_exact",
                passed=True,
            )
        }

    import apin_eval._v09_num_native as num_native_mod
    import apin_eval.v09_pymc_jax as v09_mod

    monkeypatch.setattr(num_native_mod, "find_num_bench", lambda: None)
    monkeypatch.setattr(v09_mod, "available_v09_backends", lambda: ("scipy_ref", "jax_blackjax"))
    monkeypatch.setattr(v09_mod, "verify_v09_constrained_parity", _fake_verify)

    backend_rows, _, _ = run_v09_cross_ppl_and_importer_parity(
        case_ids=("v09_coal_mining_disasters",),
        run_backends=True,
        run_importers=False,
        tol=1e-10,
    )
    assert captured_tols == [(1e-10, 1e-10)]
    assert len(backend_rows) == 1
    assert backend_rows[0].tol == 1e-10
    assert backend_rows[0].passed is False
    assert backend_rows[0].status == "mismatch"

    # Also verify imported model check rejects `max_lp_rel_err > tol` even when `check_constrained_parity` passes via additive slack.
    case_id = "v09_coal_mining_disasters"
    ref_fn = reference_constrained_lp_grad(case_id)

    def _slack_probe(_nf: Path, _data: dict[str, Any], q_pts: np.ndarray) -> dict[str, Any]:
        names = ["early_rate", "late_rate"]
        if q_pts.size == 0:
            return {"reduced_param_names": names, "probes": []}
        probes = []
        for q_row in q_pts:
            th = np.exp(q_row)
            lp_c, g_c = ref_fn(th)
            # Pick a bias such that |err| <= tol + tol*|lp_c| (passes additive check),
            # yet |err| / max(1.0, |lp_c|) == 1.005 * tol > tol!
            bias = 1.005 * 1e-10 * max(1.0, abs(lp_c))
            log_jac = float(np.sum(q_row))
            g_unc = g_c * th + 1.0
            probes.append(
                {
                    "status": "finite",
                    "logp": float(lp_c + log_jac + bias),
                    "log_jac": log_jac,
                    "grad": g_unc.tolist(),
                    "theta": th.tolist(),
                }
            )
        return {"reduced_param_names": names, "probes": probes}

    slack_row = evaluate_imported_v09_num_parity(
        case_id,
        "import-pymc",
        "model v09_coal_mining_disasters() {}",
        {},
        tol=1e-10,
        probe_fn=_slack_probe,
        check_native=False,
    )
    assert slack_row.status == "mismatch"


def test_broken_optional_bindings_raise_and_reports_redact_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2.5 regression: broken optional installs raise loudly; reports never leak local absolute paths."""
    # 1) Create a broken `numenomics` package that raises ImportError (missing transitive dep) on import.
    broken_root = tmp_path / "broken_bindings"
    pkg = broken_root / "numenomics"
    pkg.mkdir(parents=True)
    (pkg / "import_pymc.py").write_text("# marker\n", encoding="utf-8")
    (pkg / "__init__.py").write_text("import _nonexistent_transitive_dep_xyz\n", encoding="utf-8")

    # Remove any cached numenomics module and ensure installed/env candidates don't shadow our broken candidate.
    saved_mod = sys.modules.pop("numenomics", None)
    monkeypatch.delenv("APIN_NUMENOMICS_PY_PATH", raising=False)
    orig_import = ip.importlib.import_module

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numenomics" and str(broken_root.resolve()) not in sys.path:
            raise ModuleNotFoundError("No module named 'numenomics'", name="numenomics")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(ip.importlib, "import_module", _guarded_import)
    try:
        with pytest.raises(BrokenOptionalBindingError, match="_nonexistent_transitive_dep_xyz"):
            discover_numenomics_py_bindings(extra_path=broken_root)

        # In run_parity_ci_gate, broken optional binding must fail closed via report.tool_errors (never silently unavailable!).
        report = run_parity_ci_gate(
            mode="offline",
            include_stan=False,
            include_v09=False,
            numenomics_py_path=broken_root,
        )
        assert not report.passed
        assert any("broken numenomics Python binding" in e for e in report.tool_errors)

        # 2) Truly missing optional module returns None cleanly.
        assert discover_numenomics_py_bindings(extra_path=tmp_path / "does_not_exist") is None
    finally:
        sys.modules.pop("numenomics", None)
        if saved_mod is not None:
            sys.modules["numenomics"] = saved_mod

    # 3) _is_module_available distinguishes absent module (False) from broken module spec (raises).
    assert ip._is_module_available("_definitely_missing_optional_pkg_xyz") is False
    monkeypatch.setattr(
        ip.importlib.util,
        "find_spec",
        lambda _name: (_ for _ in ()).throw(OSError("corrupted wheel")),
    )
    with pytest.raises(BrokenOptionalBindingError, match="corrupted wheel"):
        ip._is_module_available("pymc")

    # 4) Absolute paths must NEVER appear in redacted tool summaries or serialized reports!
    fake_runtime = {
        "num_bench_path": Path("/home/secret_user/builds/num_bench"),
        "bindings": {"origin": "workspace", "version": "0.9.0"},
        "bridgestan": True,
        "pymc": False,
        "jax": False,
        "numpyro": False,
    }
    redacted = redact_tool_summary(fake_runtime)
    assert redacted["num_bench"] == "available"
    assert redacted["numenomics_py"] == "available (workspace, v0.9.0)"
    for val in redacted.values():
        if isinstance(val, str):
            assert "/home/" not in val and not val.startswith("/")


def test_run_v09_cross_ppl_and_importer_parity_with_mocked_importers() -> None:
    """Exercise mocked import-pymc / import-numpyro pipeline end-to-end with ratchet."""
    case_id = "v09_german_credit_probit"  # 25 unconstrained real params
    ref_fn = reference_constrained_lp_grad(case_id)

    def _mock_probe(_nf: Path, _data: dict[str, Any], q_pts: np.ndarray) -> dict[str, Any]:
        names = [f"weights.{i + 1}" for i in range(25)]
        if q_pts.size == 0:
            return {"reduced_param_names": names, "probes": []}
        probes = []
        for q_row in q_pts:
            lp, g = ref_fn(q_row)
            probes.append({"status": "finite", "logp": lp, "log_jac": 0.0, "grad": g.tolist(), "theta": q_row.tolist()})
        return {"reduced_param_names": names, "probes": probes}

    def _mock_pymc(_m: Any, cid: str) -> tuple[str, dict[str, Any], None]:
        return f"model {cid}() {{}}", {}, None

    def _mock_numpyro(_fn: Any, cid: str) -> tuple[str, dict[str, Any], None]:
        raise NotImplementedError("unsupported custom_jvp_call in mock")

    _, imp_rows, _ = run_v09_cross_ppl_and_importer_parity(
        case_ids=(case_id,),
        run_backends=False,
        run_importers=True,
        import_pymc_fn=_mock_pymc,
        import_numpyro_fn=_mock_numpyro,
        probe_fn=_mock_probe,
    )
    by_imp = {r.importer: r for r in imp_rows}
    assert by_imp["import-pymc"].status == "pass"
    assert by_imp["import-numpyro"].status == "unsupported"

    # Against the real manifest, import-pymc passing on v09_german_credit_probit MUST trigger stale_gap_now_passes!
    _, real_gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    viols = evaluate_importer_ratchet(imp_rows, real_gaps)
    assert len(viols) == 1
    assert viols[0].kind == "stale_gap_now_passes"
    assert viols[0].importer == "import-pymc"
    assert viols[0].case_id == case_id


def test_cli_check_importer_parity_offline_writes_json_and_markdown_reports(tmp_path: Path) -> None:
    json_out = tmp_path / "importer_parity_report.json"
    md_out = tmp_path / "importer_parity_report.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_importer_parity.py"),
            "--mode",
            "offline",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    doc = json.loads(json_out.read_text(encoding="utf-8"))
    assert doc["schema"] == PARITY_REPORT_SCHEMA
    assert doc["passed"] is True
    assert doc["tool_errors"] == []
    assert doc["manifest_problems"] == []
    assert doc["receipt_problems"] == []
    assert doc["ratchet_violations"] == []
    assert doc["importer_summary"]["import-stan"]["pass"] == 10
    assert doc["importer_summary"]["import-stan"]["unsupported"] == 21
    # Verify absolute local filesystem paths are redacted from both JSON and Markdown reports!
    for v in doc["available_tools"].values():
        if isinstance(v, str):
            assert not v.startswith("/") and str(Path.home()) not in v
    md = md_out.read_text(encoding="utf-8")
    assert "Cross-PPL & White-Box Importer Parity Gate" in md
    assert "`import-stan`" in md and "`import-pymc`" in md and "`import-numpyro`" in md
    assert str(Path.home()) not in md


# ---------------------------------------------------------------------------
# 4. Live importer & cross-PPL parity tests (run whenever tools are installed)
# ---------------------------------------------------------------------------


_RUNTIME = resolve_runtime_tools()


@pytest.mark.skipif(_RUNTIME["num_bench_path"] is None, reason="num_bench binary not installed")
def test_live_stan_import_stan_vs_native_num_and_ratchet() -> None:
    """Live fast check: import-stan(.stan) ≡ native .num (<=1e-10) + bidirectional ratchet across all 31 Stan models."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    _, imp_rows = run_stan_corpus_parity(
        num_bench=Path(_RUNTIME["num_bench_path"]),
        use_bridgestan=False,
        tol=DEFAULT_PARITY_TOL,
    )
    assert len(imp_rows) == 31
    assert sum(1 for r in imp_rows if r.status == "pass") == 10
    viols = evaluate_importer_ratchet(imp_rows, gaps, full_corpus_importers=("import-stan",))
    assert viols == [], f"live import-stan ratchet violations: {viols}"


@pytest.mark.slow
@pytest.mark.skipif(
    _RUNTIME["num_bench_path"] is None or not _RUNTIME["bridgestan"],
    reason="num_bench and bridgestan required for live BridgeStan oracle parity",
)
def test_live_stan_native_and_import_stan_vs_bridgestan_oracle() -> None:
    """Live BridgeStan oracle parity: native .num ≡ import-stan(.stan) ≡ BridgeStan (<=1e-10)."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    backend_rows, imp_rows = run_stan_corpus_parity(
        num_bench=Path(_RUNTIME["num_bench_path"]),
        only=("pdb_eight_schools_centered", "pdb_blr", "pdb_garch11"),
        use_bridgestan=True,
        tol=DEFAULT_PARITY_TOL,
    )
    assert len(backend_rows) == 3 and all(r.passed for r in backend_rows)
    viols = evaluate_importer_ratchet(imp_rows, gaps)
    assert viols == [], f"live BridgeStan import-stan ratchet violations: {viols}"


@pytest.mark.skipif(
    _RUNTIME["num_bench_path"] is None or not _RUNTIME["pymc"] or _RUNTIME["bindings"] is None,
    reason="num_bench, pymc, and numenomics Python bindings required for live import-pymc parity",
)
def test_live_v09_import_pymc_parity_and_ratchet() -> None:
    """Live import-pymc parity across all 13 v09_pymc_jax models against scipy_ref & native .num."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    _, imp_rows, full_imps = run_v09_cross_ppl_and_importer_parity(
        num_bench=Path(_RUNTIME["num_bench_path"]),
        run_backends=False,
        run_importers=True,
        importers=("import-pymc",),
        tol=DEFAULT_PARITY_TOL,
    )
    pymc_rows = [r for r in imp_rows if r.importer == "import-pymc"]
    assert len(pymc_rows) == 13
    assert "import-pymc" in full_imps
    viols = evaluate_importer_ratchet(pymc_rows, gaps, full_corpus_importers=("import-pymc",))
    assert viols == [], f"live import-pymc ratchet violations: {viols}"


@pytest.mark.skipif(
    _RUNTIME["num_bench_path"] is None or not _RUNTIME["numpyro"] or _RUNTIME["bindings"] is None,
    reason="num_bench, numpyro, and numenomics Python bindings required for live import-numpyro parity",
)
def test_live_v09_import_numpyro_parity_and_ratchet() -> None:
    """Live import-numpyro parity across all 13 v09_pymc_jax models against scipy_ref & native .num."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    _, imp_rows, full_imps = run_v09_cross_ppl_and_importer_parity(
        num_bench=Path(_RUNTIME["num_bench_path"]),
        run_backends=False,
        run_importers=True,
        importers=("import-numpyro",),
        tol=DEFAULT_PARITY_TOL,
    )
    np_rows = [r for r in imp_rows if r.importer == "import-numpyro"]
    assert len(np_rows) == 13
    assert "import-numpyro" in full_imps
    viols = evaluate_importer_ratchet(np_rows, gaps, full_corpus_importers=("import-numpyro",))
    assert viols == [], f"live import-numpyro ratchet violations: {viols}"
