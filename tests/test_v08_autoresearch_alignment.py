"""Unit tests for v0.8.0 autoresearch alignment across registry, scoring, diagnostics, CLI, and prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_v08_registry_target_counts_and_orthogonal_split_resolution() -> None:
    from apin_eval.v08_suite import (
        V08_ALL_ACTIVE_CASE_IDS,
        V08_BUDGET_DEFAULTS,
        V08_FAST_BUDGET_DEFAULTS,
        V08_FAST_EXCLUDED_CASE_IDS,
        V08_FAST_PUBLIC_CASE_IDS,
        V08_HEADLINE_BOARDS,
        V08_ORTHOGONAL_CASE_IDS,
        V08_PDB_HOLDOUT_CASE_IDS,
        V08_PUBLIC_CASE_IDS,
        V08_SEALED_HOLDOUT_CASE_IDS,
        V08_SNAPSHOT_CASE_IDS,
    )

    assert len(V08_PUBLIC_CASE_IDS) == 30
    assert len(V08_SEALED_HOLDOUT_CASE_IDS) == 8
    assert len(V08_ALL_ACTIVE_CASE_IDS) == 38
    assert len(V08_SNAPSHOT_CASE_IDS) == 32
    assert set(V08_SNAPSHOT_CASE_IDS) == set(V08_PUBLIC_CASE_IDS) | set(V08_PDB_HOLDOUT_CASE_IDS)

    # v08_orthogonal is PUBLIC on frontier_v08 and NOT a sealed holdout.
    assert set(V08_ORTHOGONAL_CASE_IDS).issubset(set(V08_PUBLIC_CASE_IDS))
    assert set(V08_ORTHOGONAL_CASE_IDS).isdisjoint(set(V08_SEALED_HOLDOUT_CASE_IDS))
    assert "pdb_radon_variable_intercept_slope_noncentered" in V08_SEALED_HOLDOUT_CASE_IDS
    assert "pdb_arma11" not in V08_SEALED_HOLDOUT_CASE_IDS

    # frontier_v08_fast excludes heavy BNN/ODE/spatial targets (27 tractable targets on cpu-1).
    assert set(V08_FAST_EXCLUDED_CASE_IDS) == {
        "pdb_bym2_offset_only",
        "friends_breast_cancer_bnn",
        "friends_pk_ode_hier",
    }
    assert len(V08_FAST_PUBLIC_CASE_IDS) == 27
    assert set(V08_FAST_PUBLIC_CASE_IDS).isdisjoint(set(V08_FAST_EXCLUDED_CASE_IDS))
    assert V08_BUDGET_DEFAULTS["hardware_profile"] == "cpu-N"
    assert V08_BUDGET_DEFAULTS["max_seconds"] == 30.0
    assert V08_BUDGET_DEFAULTS["heavy_cap_policy"] == "piloted_before_lock"
    assert V08_FAST_BUDGET_DEFAULTS["hardware_profile"] == "cpu-1"
    assert V08_FAST_BUDGET_DEFAULTS["max_seconds"] == 15.0

    # Canonical #135 boards + aliases exist.
    board_names = {b.suite for b in V08_HEADLINE_BOARDS}
    for req in (
        "frontier_v08",
        "frontier_v08_fast",
        "frontier_v08_dev",
        "frontier_v08_applied",
        "frontier_v08_applied_v06",
        "frontier_v08_bnn",
        "frontier_v08_posteriordb",
        "frontier_v08_orthogonal",
        "v08_frontier",
    ):
        assert req in board_names

    # split_registry.json header contains applied_v06 and applied_bnn.
    split_reg = json.loads((ROOT / "apin_eval" / "split_registry.json").read_text())
    assert "applied_v06" in split_reg["splits"]
    assert "applied_bnn" in split_reg["splits"]

    # v0.8.0.json distinguishes transfer_ood (9 historical OOD) from sealed_holdout (2 in 32-target CPU export).
    v080 = json.loads((ROOT / "eval" / "web" / "data" / "releases" / "v0.8.0.json").read_text())
    targets = v080["paper_evals"]["targets"]
    by_id = {t["target"]: t for t in targets}
    for cid in V08_ORTHOGONAL_CASE_IDS:
        assert by_id[cid]["transfer_ood"] is True
        assert by_id[cid]["sealed_holdout"] is False
    for cid in V08_PDB_HOLDOUT_CASE_IDS:
        assert by_id[cid]["sealed_holdout"] is True
    assert v080["paper_evals"]["n_sealed_holdout_targets"] == 2
    assert v080["paper_evals"]["n_ood_targets"] == 9


def test_open_score_unified_reference_budget_5s() -> None:
    from apin_eval.frontier_eval import FRONTIER_BUDGETS
    from apin_eval.open_ended import (
        DEFAULT_OPEN_ENDED_CONFIG,
        DEFAULT_REFERENCE_BUDGET_S,
        OpenEndedConfig,
        score_open_ended_run,
    )

    assert DEFAULT_REFERENCE_BUDGET_S == 5.0
    assert OpenEndedConfig().reference_budget_s == 5.0
    assert DEFAULT_OPEN_ENDED_CONFIG.reference_budget_s == 5.0
    b_std = next(b for b in FRONTIER_BUDGETS if b.name == "b_std")
    assert b_std.max_seconds == 5.0

    # At error=1.0 and wall_s=5.0, accuracy_bits=0 and speed_bits=0 -> open_score=0.0.
    s_at_ref = score_open_ended_run(
        case_id="c", method_id="m", run_id=0, status="ok", wall_seconds=5.0, normalized_error=1.0
    )
    assert s_at_ref.open_score == pytest.approx(0.0, abs=1e-9)
    # 10x faster than b_ref=5.0 (wall_s=0.5) gives +1.0 speed_bits and +0.5 open_score (speed_weight=0.5) when e <= 1.0.
    s_fast = score_open_ended_run(
        case_id="c", method_id="m", run_id=0, status="ok", wall_seconds=0.5, normalized_error=1.0
    )
    assert s_fast.speed_bits == pytest.approx(1.0, abs=1e-6)
    assert s_fast.open_score == pytest.approx(0.5, abs=1e-6)


def test_informational_ebfmi_never_blocks_clean_or_record_eligibility() -> None:
    from apin_eval.diagnostics import EBFMI_WARNING_THRESHOLD, compute_ebfmi, ebfmi_warning
    from apin_eval.frontier_eval import is_official_record_eligible

    assert EBFMI_WARNING_THRESHOLD == 0.3

    # Non-Hamiltonian / missing energy traces return None (no warning).
    assert compute_ebfmi(None) is None
    assert ebfmi_warning(None) is False

    # Smooth random-walk energy trace produces low E-BFMI (< 0.3) -> warning=True.
    slow_energy = np.cumsum(np.ones(200) * 0.5)
    low_val = compute_ebfmi(slow_energy)
    assert low_val is not None and low_val < 0.3
    assert ebfmi_warning(low_val) is True

    # Well-mixed i.i.d. Gaussian energy trace produces high E-BFMI (~2.0) -> warning=False.
    rng = np.random.default_rng(42)
    iid_energy = rng.normal(size=(4, 500))
    hi_val = compute_ebfmi(iid_energy)
    assert hi_val is not None and hi_val > 1.0
    assert ebfmi_warning(hi_val) is False

    # Official record gate depends strictly on reliability, never E-BFMI.
    assert is_official_record_eligible("ok") is True
    assert is_official_record_eligible("abstain") is True
    assert is_official_record_eligible("flagged") is False
    assert is_official_record_eligible("silent_fail") is False


def test_frontier_eval_emits_referee_v2_diagnostics_and_gates_silent_fail() -> None:
    from apin_eval.frontier_eval import evaluate_frontier_submission, format_frontier_result

    # 1. Well-converged exact sampler on exact_bimodal_2d (fast unit test).
    good_source = b"""
import numpy as np

def approximate(oracle, budget, rng):
    # Sample directly around both modes of exact_bimodal_2d (+/- 2.5, 0) with unit variance.
    n = 400
    signs = rng.choice([-1.0, 1.0], size=n)
    draws = rng.normal(size=(n, oracle.dim))
    draws[:, 0] += 2.5 * signs
    return draws, None
"""
    res = evaluate_frontier_submission(
        good_source,
        suite="frontier_bimodal_2d",
        language="python",
        salted=False,
        n_replicates=1,
        strict_sandbox=False,
        pin_cpus=False,
    )
    assert res["open_ended"]["reference_budget_s"] == 5.0
    for key in (
        "debiased_bias_ess",
        "bias_ess_per_s",
        "min_ess_bulk",
        "min_ess_tail",
        "max_rhat",
        "diag_clean",
        "reliability",
        "reliability_counts",
        "official_record_eligible",
        "compile_s",
        "warmup_s",
        "sample_s",
        "total_s",
        "ebfmi",
        "ebfmi_warning",
    ):
        assert key in res, f"missing panel diagnostic field {key}"
    assert res["ebfmi"] is None
    assert res["ebfmi_warning"] is False
    assert res["compile_s"] == 0.0
    assert res["total_s"] >= res["wall_s_median"]
    case = res["cases"][0]
    for ckey in (
        "debiased_bias_ess",
        "bias_ess_per_s",
        "min_ess_bulk",
        "min_ess_tail",
        "max_rhat",
        "diag_clean",
        "reliability",
        "official_record_eligible",
        "accuracy_cap",
        "mcse_floor_hit",
        "compile_s",
        "sample_s",
        "total_s",
    ):
        assert ckey in case, f"missing per-case diagnostic field {ckey}"
    rendered = format_frontier_result(res)
    assert "reliability=" in rendered
    assert "Bias-ESS=" in rendered
    assert "min_ess_bulk=" in rendered
    assert "max_rhat=" in rendered

    # 2. Collapsed constant-point sampler (mode collapse) MUST trigger silent_fail/flagged
    #    and be blocked from official_record_eligible.
    collapsed_source = b"""
import numpy as np

def approximate(oracle, budget, rng):
    draws = np.zeros((200, oracle.dim), dtype=float)
    draws[:, 0] = 2.5
    return draws, None
"""
    bad = evaluate_frontier_submission(
        collapsed_source,
        suite="frontier_bimodal_2d",
        language="python",
        salted=False,
        n_replicates=1,
        strict_sandbox=False,
        pin_cpus=False,
    )
    assert bad["reliability"] in ("silent_fail", "flagged")
    assert bad["official_record_eligible"] is False


def test_cli_defaults_gate_and_model_bench_deprecation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import apin_eval.frontier_eval as fe
    from harness import cli, model_bench
    from harness.cli_ops import v3_ops

    # Unified defaults: --reps 10 --salt random and canonical frontier_v08 board accepted.
    sub_py = tmp_path / "cand.py"
    sub_py.write_text("def approximate(oracle, budget, rng): pass\n", encoding="utf-8")
    seen_bench: list[dict] = []

    def fake_bench_eval(path, **kw):
        seen_bench.append(dict(kw))
        return {
            "suite": kw["suite"],
            "label": "Cascade v0.8.0",
            "language": "python",
            "salted": kw["salted"],
            "n_replicates": kw["n_replicates"],
            "open_score": 0.5,
            "primary_score": 0.5,
            "s_exploratory": 1.0,
            "s_standard": 1.0,
            "s_precision": 0.5,
            "wall_s_median": 0.2,
            "compile_s": 0.0,
            "total_s": 0.2,
            "reliability": "ok",
            "official_record_eligible": True,
            "n_ok_runs": kw["n_replicates"],
            "n_crashes": 0,
            "cases": [],
        }

    monkeypatch.setattr(fe, "evaluate_frontier_submission", fake_bench_eval)
    rc = cli.main(["bench", str(sub_py), "--board", "frontier_v08", "--json"])
    assert rc == 0
    _ = capsys.readouterr()
    assert len(seen_bench) == 1
    assert seen_bench[0]["suite"] == "frontier_v08"
    assert seen_bench[0]["n_replicates"] == 10
    assert seen_bench[0]["salted"] is True
    assert seen_bench[0]["salt"] is not None and len(bytes.fromhex(seen_bench[0]["salt"])) == 32

    # Official record gate in CLI submit rejects silent_fail and flagged.
    import argparse

    fake_args = argparse.Namespace(force=False, dry_run=False, board="frontier_v08", url="https://example.invalid")
    for bad_rel in ("silent_fail", "flagged"):
        ok, err = v3_ops._check_submission_advancement_gate(
            fake_args,
            {"open_score": 2.5, "reliability": bad_rel, "official_record_eligible": False},
        )
        assert ok is False
        assert bad_rel in err

    # model_bench is cleanly marked deprecated and exposes frontier delegation helper,
    # while keeping UnconstrainedAffineTransform intact.
    assert model_bench.MODEL_BENCH_DEPRECATED is True
    assert hasattr(model_bench, "UnconstrainedAffineTransform")
    called: dict = {}

    def fake_eval(sub, **kw):
        called["sub"] = sub
        called["kw"] = kw
        return {"open_score": 0.42, "suite": kw["suite"]}

    monkeypatch.setattr(fe, "evaluate_frontier_submission", fake_eval)
    out = model_bench.evaluate_posterior_via_frontier(b"def approximate(o, b, r): pass", suite="frontier_v08_fast")
    assert out["open_score"] == 0.42
    assert called["kw"]["suite"] == "frontier_v08_fast"
    assert called["kw"]["n_replicates"] == 10


def test_prompt_role_isolation_and_repo_integrity_checks() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_repo_integrity as cri

    assert cri.check_prompt_role_isolation() == []
    assert cri.check_join_parity() == []
    assert cri.check_v3_release_parity() == []
    assert cri.check_d1_schema_replay() == []


def test_b3_non_vacuous_panel_reliability_and_zero_speed_credit_when_unclean(monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval import frontier_eval as fe
    from apin_eval.contracts import DEFAULT_RUNGS, RunSubmission
    from apin_eval.open_ended import score_open_ended_run
    from apin_eval.panels import build_frontier_board_panel
    from apin_eval.scorer import score_benchmark

    # 1. open_ended awards zero speed credit when diag_clean is False (closes I[e <= 1] speed-cliff exploit).
    clean_fast = score_open_ended_run(
        case_id="c", method_id="m", run_id=0, status="ok", wall_seconds=0.05, normalized_error=0.5, diag_clean=True
    )
    unclean_fast = score_open_ended_run(
        case_id="c", method_id="m", run_id=0, status="ok", wall_seconds=0.05, normalized_error=0.5, diag_clean=False
    )
    assert clean_fast.speed_bits > 0.0
    assert unclean_fast.speed_bits == 0.0
    assert unclean_fast.open_score < clean_fast.open_score

    # Helper to run _summarize on a 2-target panel with controlled per-case RefereeV2 diagnostics.
    c1 = build_frontier_board_panel("frontier_bimodal_2d", seed=10, salted=False, include_holdout=False)[0]
    c2 = build_frontier_board_panel("frontier_funnel_10d", seed=11, salted=False, include_holdout=False)[0]
    rng = np.random.default_rng(123)
    good_draws_1 = rng.normal(size=(400, c1.target.dim))
    good_draws_2 = rng.normal(size=(400, c2.target.dim))
    subs = [
        RunSubmission(case_id=c1.case_id, method_id=fe.METHOD_ID, run_id=0, wall_seconds=0.1, status="ok", draws=good_draws_1),
        RunSubmission(case_id=c2.case_id, method_id=fe.METHOD_ID, run_id=0, wall_seconds=0.1, status="ok", draws=good_draws_2),
    ]
    report = score_benchmark(
        [c1.case_spec, c2.case_spec],
        subs,
        budgets=fe.FRONTIER_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=1,
        fixed_standard_panel=True,
    )

    # 2a. Multi-target panel with 1 passing `flagged` cell (e <= 1 && !diag_clean) MUST block official panel record!
    diag_seq_exploit = iter(
        [
            {
                "min_ess_bulk": 500.0, "min_ess_tail": 450.0, "max_rhat": 1.002, "divergences": 0,
                "diag_clean": True, "reliability": "ok", "cleared_standard": True, "flagged_passing": False,
                "official_record_eligible": True, "warmup_s": 0.02, "sample_s": 0.08, "ebfmi": None, "ebfmi_warning": False,
            },
            {
                "min_ess_bulk": 12.0, "min_ess_tail": 9.0, "max_rhat": 1.38, "divergences": 14,
                "diag_clean": False, "reliability": "flagged", "cleared_standard": True, "flagged_passing": True,
                "official_record_eligible": False, "warmup_s": 0.02, "sample_s": 0.08, "ebfmi": None, "ebfmi_warning": False,
            },
        ]
    )
    monkeypatch.setattr(fe, "_compute_case_referee_diagnostics", lambda *a, **kw: next(diag_seq_exploit))
    res_exploit = fe._summarize(report, [c1, c2], 1, submissions=subs)
    assert res_exploit["total_cells"] == 2
    assert res_exploit["flagged_cells"] == 1
    assert res_exploit["flagged_passing_cells"] == 1
    assert res_exploit["reliability"] == "flagged"
    assert res_exploit["official_record_eligible"] is False

    # 2b. Multi-target panel with 1 unsolved `silent_fail` hard target and 0 passing `flagged` cells
    #     STAYS eligible for official panel records while surfacing `silent_fail_cells / total_cells`!
    diag_seq_bnn_miss = iter(
        [
            {
                "min_ess_bulk": 500.0, "min_ess_tail": 450.0, "max_rhat": 1.002, "divergences": 0,
                "diag_clean": True, "reliability": "ok", "cleared_standard": True, "flagged_passing": False,
                "official_record_eligible": True, "warmup_s": 0.02, "sample_s": 0.08, "ebfmi": None, "ebfmi_warning": False,
            },
            {
                "min_ess_bulk": 420.0, "min_ess_tail": 380.0, "max_rhat": 1.005, "divergences": 0,
                "diag_clean": True, "reliability": "silent_fail", "cleared_standard": False, "flagged_passing": False,
                "official_record_eligible": False, "warmup_s": 0.02, "sample_s": 0.08, "ebfmi": None, "ebfmi_warning": False,
            },
        ]
    )
    monkeypatch.setattr(fe, "_compute_case_referee_diagnostics", lambda *a, **kw: next(diag_seq_bnn_miss))
    res_bnn = fe._summarize(report, [c1, c2], 1, submissions=subs)
    assert res_bnn["total_cells"] == 2
    assert res_bnn["ok_cells"] == 1
    assert res_bnn["silent_fail_cells"] == 1
    assert res_bnn["flagged_cells"] == 0
    assert res_bnn["flagged_passing_cells"] == 0
    assert res_bnn["silent_fail_rate"] == pytest.approx(0.5)
    assert res_bnn["flagged_rate"] == pytest.approx(0.0)
    assert res_bnn["reliability"] == "ok"
    assert res_bnn["official_record_eligible"] is True
    res_bnn.update({"suite": "frontier_v08", "label": "Cascade v0.8.0", "language": "rust", "salted": True})
    rendered = fe.format_frontier_result(res_bnn)
    assert "silent_fail=1/2" in rendered
    assert "flagged=0/2 (passing_flagged=0)" in rendered


def test_b2_b4_colab_verifier_v08_lanes_diagnostics_and_budgets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import colab_verify_worker as cvw
    from apin_eval import frontier_eval as fe
    from harness import cli

    # B4: colab_verify_worker supports frontier_v08 (cpu-N) and frontier_v08_fast (cpu-1).
    assert ("posterior", "cpu-N", "frontier_v08") in cvw.SUPPORTED_LANES
    assert ("posterior", "cpu-1", "frontier_v08_fast") in cvw.SUPPORTED_LANES
    assert ("posterior", "cpu-N", "frontier_v08") in cvw.lanes_for("cpu-N", "all")
    assert ("posterior", "cpu-1", "frontier_v08_fast") in cvw.lanes_for("cpu-1", "all")
    assert ("posterior", "cpu-1", "frontier_v08") not in cvw.SUPPORTED_LANES

    # B4: resolve_suite_budget wires V08_BUDGET_DEFAULTS & V08_FAST_BUDGET_DEFAULTS end-to-end.
    b_v08 = fe.resolve_suite_budget("frontier_v08")
    assert b_v08 == {"hardware_profile": "cpu-N", "threads": 4, "max_seconds": 30.0, "max_evaluations": 200_000}
    b_fast = fe.resolve_suite_budget("frontier_v08_fast")
    assert b_fast == {"hardware_profile": "cpu-1", "threads": 1, "max_seconds": 15.0, "max_evaluations": 100_000}

    # B2 & B4: _evaluate_frontier_sealed passes resolved v08 budget and forwards ALL RefereeV2 diagnostics.
    seen_eval: dict = {}

    def fake_eval(src, **kw):
        seen_eval.update(kw)
        return {
            "primary_score": 1.25,
            "open_score": 1.25,
            "s_exploratory": 1.0,
            "s_standard": 0.95,
            "s_precision": 0.7,
            "wall_s_median": 1.4,
            "n_replicates": kw["n_replicates"],
            "n_ok_runs": 10,
            "n_cases": 38,
            "pinned_cpu": [0, 1, 2, 3],
            "max_rhat": 1.004,
            "min_ess_bulk": 880.0,
            "min_ess_tail": 710.0,
            "divergences": 0,
            "diag_clean": 1.0,
            "reliability": "ok",
            "official_record_eligible": True,
            "total_cells": 38,
            "ok_cells": 37,
            "abstain_cells": 0,
            "flagged_cells": 0,
            "silent_fail_cells": 1,
            "flagged_passing_cells": 0,
            "compile_s": 0.35,
            "warmup_s": 0.4,
            "sample_s": 1.0,
            "total_s": 1.75,
            "ebfmi": 0.85,
            "ebfmi_warning": False,
            "cases": [],
            "open_ended": {"reference_budget_s": 5.0},
            "budget": b_v08,
        }

    monkeypatch.setattr(fe, "evaluate_frontier_submission", fake_eval)
    verdict = cvw._evaluate_frontier_sealed(
        source_code="def approximate(o, b, r): pass\n",
        suite="frontier_v08",
        profile="cpu-N",
        n_replicates=3,
        max_seconds=None,
    )
    assert verdict is not None and verdict["passed"] is True
    assert seen_eval["timeout_s"] == 30.0
    assert seen_eval["max_evaluations"] == 200_000
    assert seen_eval["threads"] == 4
    for fld in ("reliability", "rhat", "ess_bulk", "ess_tail", "divergences", "diag_clean", "compile_s", "warmup_s", "sample_s", "ebfmi"):
        assert fld in verdict, f"colab_verify_worker omitted {fld}"
    assert verdict["reliability"] == "ok"
    assert verdict["metrics"]["flagged_passing_cells"] == 0
    assert verdict["metrics"]["silent_fail_cells"] == 1
    assert "posterior/cpu-N/frontier_v08" in verdict["note"]

    # B4: CLI `apin bench` forwards resolved v08 vs v08_fast budgets cleanly.
    sub_py = tmp_path / "s.py"
    sub_py.write_text("def approximate(o, b, r): pass\n", encoding="utf-8")
    seen_cli: list[dict] = []

    def fake_cli_eval(path, **kw):
        seen_cli.append(dict(kw))
        return {
            "suite": kw["suite"], "label": "v08", "language": "python", "salted": kw["salted"],
            "n_replicates": kw["n_replicates"], "open_score": 0.5, "primary_score": 0.5,
            "s_exploratory": 1.0, "s_standard": 1.0, "s_precision": 0.5, "wall_s_median": 0.2,
            "compile_s": 0.0, "total_s": 0.2, "reliability": "ok", "official_record_eligible": True,
            "n_ok_runs": kw["n_replicates"], "n_crashes": 0, "cases": [],
        }

    monkeypatch.setattr(fe, "evaluate_frontier_submission", fake_cli_eval)
    assert cli.main(["bench", str(sub_py), "--board", "frontier_v08", "--json"]) == 0
    assert cli.main(["bench", str(sub_py), "--board", "frontier_v08_fast", "--json"]) == 0
    _ = capsys.readouterr()
    assert (seen_cli[0]["timeout_s"], seen_cli[0]["max_evaluations"], seen_cli[0]["threads"]) == (30.0, 200_000, 4)
    assert (seen_cli[1]["timeout_s"], seen_cli[1]["max_evaluations"], seen_cli[1]["threads"]) == (15.0, 100_000, 1)


def test_non_posterior_arenas_retain_1s_reference_budget() -> None:
    from apin_eval import genbayes, open_ended, pfn_ppd, queries_arena

    assert open_ended.DEFAULT_OPEN_ENDED_CONFIG.reference_budget_s == 5.0
    assert pfn_ppd.DEFAULT_BUDGETS.open_config.reference_budget_s == 1.0
    assert queries_arena.DEFAULT_QUERY_OPEN_ENDED_CONFIG.reference_budget_s == 1.0
    assert genbayes.DEFAULT_GENBAYES_OPEN_ENDED_CONFIG.reference_budget_s == 1.0

