"""Cross-PPL & White-Box Importer Parity CI Gate test suite.

Covers:
1. Offline schema, canonical ordering, and zero-drift cryptographic SHA-256 verification of
   `apin_eval/expected_importer_gaps.json` and `models/num/parity_receipts.json`.
2. Exhaustive unit tests of the strict bidirectional ratchet (regressions, stale gaps that
   now pass, parity mismatches > 1e-10, error-signature drift, missing evaluations).
3. Mocked end-to-end importer parity tests (including parameter permutation, `extracted_data`
   flattening, drift injection, and CLI JSON/Markdown report generation).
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
from typing import Any

import numpy as np
import pytest

from apin_eval.importer_parity import (
    DEFAULT_PARITY_TOL,
    EXPECTED_GAPS_PATH,
    EXPECTED_GAPS_SCHEMA,
    PARITY_REPORT_SCHEMA,
    STAN_PARITY_RECEIPTS_PATH,
    ExpectedImporterGap,
    ImporterCheckRow,
    detect_available_tools,
    evaluate_imported_v09_num_parity,
    evaluate_importer_ratchet,
    flatten_importer_extracted_data,
    load_expected_importer_gaps,
    run_parity_ci_gate,
    run_stan_corpus_parity,
    run_v09_cross_ppl_and_importer_parity,
    validate_expected_importer_gaps,
    verify_stan_receipts_integrity,
    verify_v09_offline_integrity,
)
from apin_eval.v09_pymc_jax import V09_CASE_IDS, get_v09_spec, reference_constrained_lp_grad

ROOT = Path(__file__).resolve().parent.parent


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
    """Zero-drift check: on-disk .stan/.num/data SHA-256 + <=1e-10 bounds + exact import-stan ratchet."""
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
    )
    assert violations == [], f"import-stan ratchet violations: {violations}"


def test_stan_receipts_drift_detected_on_modified_num_or_fudged_c_trunc(tmp_path: Path) -> None:
    """Mutating a `.num` file or fudging `c_trunc_nats` must fail closed."""
    (tmp_path / "models" / "num").mkdir(parents=True)
    (tmp_path / "models" / "data").mkdir(parents=True)
    shutil.copy2(ROOT / "models" / "blr.stan", tmp_path / "models" / "blr.stan")
    shutil.copy2(ROOT / "models" / "num" / "blr.num", tmp_path / "models" / "num" / "blr.num")
    shutil.copy2(ROOT / "models" / "data" / "sblrc.json", tmp_path / "models" / "data" / "sblrc.json")
    shutil.copy2(ROOT / "models" / "manifest.json", tmp_path / "models" / "manifest.json")

    orig = json.loads(STAN_PARITY_RECEIPTS_PATH.read_text(encoding="utf-8"))
    blr_rec = dict(next(r for r in orig["receipts"] if r["case_id"] == "pdb_blr"))

    # 1) Mutate .num on disk -> SHA-256 drift caught!
    (tmp_path / "models" / "num" / "blr.num").write_text("// drifted\n", encoding="utf-8")
    rec_path = tmp_path / "models" / "num" / "parity_receipts.json"
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [blr_rec]}), encoding="utf-8")
    problems, _, _ = verify_stan_receipts_integrity(receipts_path=rec_path, expected_gaps=(), root=tmp_path)
    assert any("native .num SHA-256 drift" in p for p in problems)

    # 2) Restore .num, but fudge c_trunc_nats -> caught!
    shutil.copy2(ROOT / "models" / "num" / "blr.num", tmp_path / "models" / "num" / "blr.num")
    blr_fudged = dict(blr_rec, c_trunc_nats=blr_rec["c_trunc_nats"] + 1e-4)
    rec_path.write_text(json.dumps({"n_models": 1, "n_passed": 1, "receipts": [blr_fudged]}), encoding="utf-8")
    problems2, _, _ = verify_stan_receipts_integrity(receipts_path=rec_path, expected_gaps=(), root=tmp_path)
    assert any("c_trunc_nats" in p for p in problems2)


def test_v09_offline_integrity_all_13_models() -> None:
    rows = verify_v09_offline_integrity()
    assert len(rows) == 13
    assert {r.case_id for r in rows} == set(V09_CASE_IDS)
    assert all(r.passed for r in rows), [r for r in rows if not r.passed]


# ---------------------------------------------------------------------------
# 2. Strict bidirectional ratchet unit tests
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


# ---------------------------------------------------------------------------
# 3. Mocked end-to-end importer parity + CLI report tests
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
    """Verify exact constrained pullback, permuted parameter names, and drift rejection."""
    case_id = "v09_coal_mining_disasters"  # 2 positive params: early_rate, late_rate
    ref_fn = reference_constrained_lp_grad(case_id)

    def _make_mock_probe(*, lp_bias: float = 0.0, swap_order: bool = True):
        def _probe(_nf: Path, _data: dict[str, Any], q_pts: np.ndarray) -> dict[str, Any]:
            names = ["late_rate", "early_rate"] if swap_order else ["early_rate", "late_rate"]
            if q_pts.size == 0:
                return {"reduced_param_names": names, "probes": []}
            probes = []
            for q_row in q_pts:
                # Reverse swap back to canonical [early_rate, late_rate]
                q_c = np.array([q_row[1], q_row[0]], dtype=np.float64) if swap_order else q_row
                th = np.exp(q_c)
                lp_c, g_c = ref_fn(th)
                log_jac = float(np.sum(q_c))
                # Unconstrained gradient: d(lp_c + sum(q))/dq = g_c * exp(q) + 1
                g_unc_c = g_c * th + 1.0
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
    assert doc["manifest_problems"] == []
    assert doc["receipt_problems"] == []
    assert doc["ratchet_violations"] == []
    assert doc["importer_summary"]["import-stan"]["pass"] == 10
    assert doc["importer_summary"]["import-stan"]["unsupported"] == 21
    md = md_out.read_text(encoding="utf-8")
    assert "Cross-PPL & White-Box Importer Parity Gate" in md
    assert "`import-stan`" in md and "`import-pymc`" in md and "`import-numpyro`" in md


# ---------------------------------------------------------------------------
# 4. Live importer & cross-PPL parity tests (run whenever tools are installed)
# ---------------------------------------------------------------------------


_TOOLS = detect_available_tools()


@pytest.mark.skipif(_TOOLS["num_bench"] is None, reason="num_bench binary not installed")
def test_live_stan_import_stan_vs_native_num_and_ratchet() -> None:
    """Live fast check: import-stan(.stan) ≡ native .num (<=1e-10) + bidirectional ratchet across all 31 Stan models."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    _, imp_rows = run_stan_corpus_parity(
        num_bench=Path(_TOOLS["num_bench"]),
        use_bridgestan=False,
        tol=DEFAULT_PARITY_TOL,
    )
    assert len(imp_rows) == 31
    assert sum(1 for r in imp_rows if r.status == "pass") == 10
    viols = evaluate_importer_ratchet(imp_rows, gaps, full_corpus_importers=("import-stan",))
    assert viols == [], f"live import-stan ratchet violations: {viols}"


@pytest.mark.slow
@pytest.mark.skipif(
    _TOOLS["num_bench"] is None or not _TOOLS["bridgestan"],
    reason="num_bench and bridgestan required for live BridgeStan oracle parity",
)
def test_live_stan_native_and_import_stan_vs_bridgestan_oracle() -> None:
    """Live BridgeStan oracle parity: native .num ≡ import-stan(.stan) ≡ BridgeStan (<=1e-10)."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    backend_rows, imp_rows = run_stan_corpus_parity(
        num_bench=Path(_TOOLS["num_bench"]),
        only=("pdb_eight_schools_centered", "pdb_blr", "pdb_garch11"),
        use_bridgestan=True,
        tol=DEFAULT_PARITY_TOL,
    )
    assert len(backend_rows) == 3 and all(r.passed for r in backend_rows)
    viols = evaluate_importer_ratchet(imp_rows, gaps)
    assert viols == [], f"live BridgeStan import-stan ratchet violations: {viols}"


@pytest.mark.skipif(
    _TOOLS["num_bench"] is None or not _TOOLS["pymc"] or _TOOLS["numenomics_py"] is None,
    reason="num_bench, pymc, and numenomics Python bindings required for live import-pymc parity",
)
def test_live_v09_import_pymc_parity_and_ratchet() -> None:
    """Live import-pymc parity across all 13 v09_pymc_jax models against scipy_ref & native .num."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    _, imp_rows, full_imps = run_v09_cross_ppl_and_importer_parity(
        num_bench=Path(_TOOLS["num_bench"]),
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
    _TOOLS["num_bench"] is None or not _TOOLS["numpyro"] or _TOOLS["numenomics_py"] is None,
    reason="num_bench, numpyro, and numenomics Python bindings required for live import-numpyro parity",
)
def test_live_v09_import_numpyro_parity_and_ratchet() -> None:
    """Live import-numpyro parity across all 13 v09_pymc_jax models against scipy_ref & native .num."""
    _, gaps = load_expected_importer_gaps(EXPECTED_GAPS_PATH)
    _, imp_rows, full_imps = run_v09_cross_ppl_and_importer_parity(
        num_bench=Path(_TOOLS["num_bench"]),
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
