"""The v2 lane trial loop (harness/autoresearch.py): the static pre-check, the decision rule, the
verifier's rerun, the evaluator JSON and the research brief.

The paired comparison is replaced by a `gate_runner` stub that returns real_gate.verdict() on fake
reports (tests/v2_fakes.py), so these tests run in milliseconds and never start a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from harness import autoresearch, flywheel, real_gate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_fakes import bind_everything, fake_report  # noqa: E402

FAKE_DIGEST = "cd" * 32


def _gate_result(lane: str, cand_cost, monkeypatch, *, outcome="passed", status="passed_0.1sd_gate"):
    bind_everything(monkeypatch)
    gate = real_gate.load()
    panel = real_gate.official_panel(gate)
    base = fake_report(lane, panel, 100.0, sha="b" * 64)
    cand = fake_report(lane, panel, cand_cost, sha="c" * 64, outcome=outcome, status=status, reason="r")
    res = real_gate.verdict(gate, panel, base, cand, digest=FAKE_DIGEST)
    res.update(baseline_source="frozen", work_dir="w")
    return res


def _trial_dir(tmp_path: Path, lane: str, body: str) -> Path:
    ar = tmp_path / "autoresearch"
    (ar / "lanes" / lane).mkdir(parents=True)
    (ar / "lanes" / lane / "submission.py").write_text(body)
    return ar


# --------------------------------------------------------------------------- pure rules

def test_decide_rule():
    m = autoresearch.IMPROVEMENT_MARGIN
    assert autoresearch.decide(1.3, None, False) == "keep_baseline"
    assert autoresearch.decide(m * 2.0, 2.0, False) == "keep"
    assert autoresearch.decide(m * 2.0 - 1e-9, 2.0, False) == "discard_no_gain"
    assert autoresearch.decide(2.0 * (1 - autoresearch.TIE_BAND), 2.0, True) == "keep_simpler"
    assert autoresearch.decide(2.0 * (1 - autoresearch.TIE_BAND), 2.0, False) == "discard_no_gain"
    # A trial under the class floor is never kept, not even as the run's first.
    assert autoresearch.decide(9.0, None, True, class_floor="blr=0.3") == "discard_no_gain"


@pytest.mark.parametrize("outcome,exploratory,expected", [
    ("passed", False, None),
    ("passed", True, "exploratory"),
    ("floor_violation", False, "discard_no_gain"),
    ("invalid", False, "discard_invalid"),
    ("kernel_failed", True, "discard_invalid"),
    ("failed_bias", False, "discard_gate"),
    ("sbc_failed", False, "discard_gate"),
    ("unproven", False, "discard_gate"),
    ("diagnostic_only", False, "discard_gate"),
])
def test_outcome_decision(outcome, exploratory, expected):
    assert autoresearch.outcome_decision(outcome, exploratory=exploratory) == expected


def test_check_lane_source_needs_each_lane_entry_point():
    autoresearch.check_lane_source("def approximate(o, b, rng):\n    return None, None\n", "O")
    autoresearch.check_lane_source("def adapt_metric(o, b, rng):\n    return {}\n", "C1")
    with pytest.raises(ValueError, match="init_kernel"):
        autoresearch.check_lane_source("def transition(t, c, o, rng):\n    return c\n", "C2")
    with pytest.raises(ValueError, match="pullback_grad"):
        autoresearch.check_lane_source("def adapt_transport(o, b, rng): pass\ndef forward(t, z): pass\n"
                                       "def inverse(t, x): pass\n", "C3")
    with pytest.raises(ImportError):
        autoresearch.check_lane_source("import os\ndef approximate(o, b, rng): pass\n", "O")
    with pytest.raises(ValueError, match="unknown posterior lane"):
        autoresearch.check_lane_source("", "A1")


# --------------------------------------------------------------------------- trial loop

def test_kept_at_the_margin_and_not_below_it(tmp_path, monkeypatch):
    monkeypatch.setattr(flywheel, "_resolve_token", lambda token=None: None)
    ar = _trial_dir(tmp_path, "O", "def approximate(o, b, rng):\n    return None, None\n")
    sub = ar / "lanes" / "O" / "submission.py"
    results = iter([_gate_result("O", 50.0, monkeypatch),        # 2.0x: the run's baseline
                    _gate_result("O", 100 / 2.3, monkeypatch),   # 2.3x < 1.2 * 2.0: no gain
                    _gate_result("O", 100 / 2.5, monkeypatch)])  # 2.5x >= 2.4: kept
    runner = lambda *a, **k: next(results)  # noqa: E731
    rows = []
    for i in range(3):
        sub.write_text(f"def approximate(o, b, rng):\n    return None, {i}\n")
        rows.append(autoresearch.evaluate_lane_trial("O", f"h{i}", autoresearch_dir=ar, run_id="r",
                                                     gate_runner=runner))
    assert [r["decision"] for r in rows] == ["keep_baseline", "discard_no_gain", "keep"]
    assert rows[2]["speedup"] == pytest.approx(2.5) and rows[1]["claimed_speedup"] == pytest.approx(2.3)
    run_dir = ar / "lanes" / "O" / "runs" / "r"
    assert len((run_dir / "ledger.jsonl").read_text().splitlines()) == 3
    assert (run_dir / "incumbent.py").read_text().endswith("return None, 2\n")


@pytest.mark.parametrize("outcome,status,decision", [
    ("failed_bias", "failed_bias", "discard_gate"),
    ("sbc_failed", "passed_0.1sd_gate", "discard_gate"),
    ("unproven", "unproven", "discard_gate"),
])
def test_a_trial_that_fails_the_gate_is_never_kept(tmp_path, monkeypatch, outcome, status, decision):
    monkeypatch.setattr(flywheel, "_resolve_token", lambda token=None: None)
    ar = _trial_dir(tmp_path, "C1", "def adapt_metric(o, b, rng):\n    return {}\n")
    res = _gate_result("C1", 10.0, monkeypatch, outcome=outcome, status=status)
    row = autoresearch.evaluate_lane_trial("C1", "h", autoresearch_dir=ar, run_id="r",
                                           gate_runner=lambda *a, **k: res)
    assert row["decision"] == decision and row["claimed_speedup"] is None
    assert any(line.startswith("METRIC speedup=0") for line in autoresearch.trial_report(row, "r"))


def test_rerun_for_verification_owns_the_verdict(tmp_path, monkeypatch):
    src = tmp_path / "s.py"
    src.write_text("def adapt_metric(o, b, rng):\n    return {}\n")
    good = _gate_result("C1", 50.0, monkeypatch)
    out = autoresearch.rerun_for_verification(src, "C1", claimed_speedup=9.0, gate_runner=lambda *a, **k: good)
    assert out["passed"] and out["verdict"]["verified_speedup"] == pytest.approx(2.0)
    assert out["metrics"]["claimed_speedup"] == 9.0 and out["verdict"]["eval_digest"] == FAKE_DIGEST
    assert "passed the 0.1-SD bench gate at this budget" in out["reason"]

    bad = _gate_result("C1", 10.0, monkeypatch, outcome="failed_bias", status="failed_bias")
    out = autoresearch.rerun_for_verification(src, "C1", gate_runner=lambda *a, **k: bad)
    assert not out["passed"] and "verified_speedup" not in out["verdict"]

    with pytest.raises(RuntimeError, match="partial"):
        autoresearch.rerun_for_verification(src, "C1", gate_runner=lambda *a, **k: {**good, "partial": True})
    with pytest.raises(ValueError):
        autoresearch.rerun_for_verification(src, "S", gate_runner=lambda *a, **k: good)


def test_trial_payload_posts_speedup_and_yardstick():
    graded = {"trial_id": "T0002", "lane": "C2", "decision": "keep", "speedup": 1.4, "claimed_speedup": 1.4,
              "yardstick": "v2-real-sbc-v1", "ratio_vs_best": 1.1}
    body = flywheel.trial_payload(graded, run_id="r")
    # The author's speed-up is posted as a claim only: the verified score is the verifier's.
    assert body["claimed_speedup"] == 1.4 and body["yardstick"] == "v2-real-sbc-v1"
    assert "speedup" not in body and "verified_speedup" not in body
    assert body["ratio_vs_incumbent"] == 1.1
    explore = flywheel.trial_payload({**graded, "decision": "exploratory", "yardstick": None, "speedup": None,
                                      "claimed_speedup": None}, run_id="r")
    assert explore["claimed_speedup"] is None and explore["yardstick"] is None


# --------------------------------------------------------------------------- evaluator JSON and brief

def test_evaluator_json_contract_and_research_brief_stall_detection(tmp_path):
    lane_dir = tmp_path / "lanes" / "C1"
    run_dir = lane_dir / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (lane_dir / "NEGATIVE_MEMORY.md").write_text(
        "- Do not shrink step size below 1e-4\n" + "".join(f"- refuted idea {i}\n" for i in range(40)))
    (run_dir / "RESEARCH_HANDOFF.md").write_text("Pinned commit abc123; garch11 still the bottleneck.\n")

    rows = [
        {"trial_id": "T0001", "lane": "C1", "outcome": "passed", "decision": "keep_baseline", "speedup": 1.5,
         "effective_speedup": 1.4, "ci_low": 1.3, "ci_high": 1.7, "yardstick": "v2-real-sbc-v1", "loc": 80,
         "sbc_passed": True, "by_model": {"garch11": 0.71, "blr": 2.4}},
        *[{"trial_id": f"T{i:04d}", "lane": "C1", "outcome": "unproven", "decision": "discard_gate",
           "speedup": None, "hypothesis": f"tweak {i}"} for i in range(2, 7)],
    ]
    (run_dir / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (run_dir / "results.tsv").write_text("trial_id\nT0001\n")

    ev = autoresearch.format_evaluator_json(rows[0], run_id="r1", autoresearch_dir=tmp_path)
    assert ev["valid"] is True and ev["score"] == 1.5 and ev["kept"] is True and ev["yardstick"] == "v2-real-sbc-v1"
    assert list(ev["metrics"])[0] == "speedup"
    assert ev["metrics"]["model_garch11"] == 0.71 and ev["metrics"]["ci_low"] == 1.3
    assert len(ev["evidence"]) >= 2

    ev_fail = autoresearch.format_evaluator_json(rows[1], run_id="r1", autoresearch_dir=tmp_path)
    assert ev_fail["valid"] is False and ev_fail["score"] == 0.0 and ev_fail["kept"] is False
    assert "speedup" not in ev_fail["metrics"]

    brief = autoresearch.build_research_brief("C1", run_id="r1", autoresearch_dir=tmp_path, offline=True)
    assert "STALL DETECTED (5 consecutive non-kept trials)" in brief
    assert "speedup=1.5x" in brief and "garch11=0.71" in brief
    assert "Do not shrink step size below 1e-4" in brief and "refuted idea 39" in brief
    assert "Pinned commit abc123" in brief
    assert "--repeats" not in brief


def test_research_brief_shows_live_frontier_pickup_and_lane_checklists(tmp_path, monkeypatch):
    lane_dir = tmp_path / "lanes" / "C2"
    lane_dir.mkdir(parents=True)
    (lane_dir / "submission.py").write_text("# local start\n")
    yd = real_gate.load()["yardstick"]

    monkeypatch.setattr(flywheel, "get_frontier", lambda **kw: {
        "real_gate": yd,
        "frontier": [{
            "id": "C2:r0:T0004", "lane": "C2", "speedup": 2.35, "yardstick": yd,
            "author": "alice", "code_sha": "deadbeef12345678", "verified": 1,
            "hypothesis": "delayed-rejection HMC with a shrunk metric",
            "metrics_json": json.dumps({"by_model": {"garch11": 0.81, "blr": 3.1}}),
        }]
    })
    monkeypatch.setattr(flywheel, "get_nodes", lambda **kw: {
        "nodes": [
            {"id": "C2:r0:T0004", "decision": "keep", "speedup": 2.35, "yardstick": yd,
             "author": "alice", "has_source": True, "hypothesis": "delayed-rejection HMC"},
            {"id": "C2:r0:T0003", "decision": "discard_gate", "speedup": None, "yardstick": yd,
             "author": "alice", "hypothesis": "skip the accept step"},
        ]
    })
    monkeypatch.setattr(flywheel, "get_claims", lambda **kw: {"claims": []})
    monkeypatch.setattr(flywheel, "list_notes", lambda **kw: {"notes": []})

    brief = autoresearch.build_research_brief("C2", autoresearch_dir=tmp_path, flywheel_url="http://mock")
    assert "Starting Point on C2" in brief
    assert "fetch --node C2:r0:T0004 --out autoresearch/lanes/C2/submission.py --force" in brief
    assert "--fork-of C2:r0:T0004" in brief
    assert "garch11=0.81" in brief
    assert "Top Recent Kept Trials on C2" in brief and "delayed-rejection HMC" in brief
    assert "skip the accept step" in brief
    assert "passed the 0.1-SD bench gate at this budget" in brief

    brief_s = autoresearch.build_research_brief("S", autoresearch_dir=tmp_path, offline=True)
    assert "eval-s engine" in brief_s and "apin autoresearch eval --lane S" not in brief_s
    brief_all = autoresearch.build_research_brief("all", autoresearch_dir=tmp_path, offline=True)
    for lane in ("O", "C1", "C2", "C3"):
        assert lane in brief_all
