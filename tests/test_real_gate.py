"""The real-posterior gate (harness/real_gate.py) and `apin autoresearch gate`, with the run and
score layers stubbed: counting, partial runs, the lane option, the CLI and the wording. The
setup tests at the end run the real grid and score layers over a stubbed build."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from harness import cli, flywheel, real_gate

GATE = {"id": "test-gate-v1", "required": ["m1", "m2", "m3"], "reported": ["m4"], "reps": 3, "reference": "test"}
FORBIDDEN = re.compile(r"\b(correct|exact|unbiased|proven)\b", re.I)


def _rows(statuses: dict[str, str], ess: float = 0.02) -> list[dict]:
    """Per-model rows as score.per_model returns them: ess_per_cost is NaN unless the model passed."""
    return [{"model": m, "status": s, "reason": f"{s}: because", "ess_per_cost": ess if s == "right" else math.nan}
            for m, s in statuses.items()]


def test_the_shipped_gate_file_loads_and_matches_the_owner_decision():
    gate = real_gate.load()
    assert gate["id"] == "v2-real-sbc-v3"
    assert gate["required"] == ["blr", "eight_schools_noncentered", "gp_regr", "garch11", "low_dim_gauss_mix"]
    assert gate["reported"] == ["eight_schools_centered", "lotka_volterra", "lsat_model"]
    assert gate["reps"] == 12 and gate["reported_reps"] == 2
    assert "2026-12-04" in gate["reference"] and "bump" in gate["reference"]
    # The v2 release fields survive load(): the Flywheel's REAL_GATE mirrors them.
    assert gate["yardstick"] == "v2-real-sbc-v3"
    assert gate["lanes"] == ["O", "C1", "C2", "C3", "S"] and gate["algo_lanes"] == ["O", "C1", "C2", "C3"]
    assert gate["sbc_required"] is True and gate["c2_invariance_required"] is True


def test_the_flywheel_worker_names_the_same_release():
    """REAL_GATE in flywheel/src/config.ts (re-exported by index.ts) must equal autoresearch/real_gate.json."""
    gate = real_gate.load()
    fw_src = Path(__file__).resolve().parents[1] / "flywheel" / "src"
    cfg = fw_src / "config.ts"
    src = (cfg if cfg.is_file() else fw_src / "index.ts").read_text(encoding="utf-8")
    block = src[src.index("export const REAL_GATE"):]
    block = block[: block.index("as const")]
    assert f'id: "{gate["id"]}"' in block and f'yardstick: "{gate["yardstick"]}"' in block
    assert f"required: {len(gate['required'])}," in block
    assert "requiredModels: [" + ", ".join(f'"{m}"' for m in gate["required"]) + "]" in block
    assert "algoLanes: [" + ", ".join(f'"{m}"' for m in gate["algo_lanes"]) + "]" in block
    assert "allLanes: [" + ", ".join(f'"{m}"' for m in gate["lanes"]) + "]" in block


@pytest.mark.parametrize("bad", [
    {**GATE, "id": "has space"},
    {**GATE, "id": ""},
    {**GATE, "required": []},
    {**GATE, "reported": ["m1"]},  # listed twice
    {**GATE, "reps": 0},
    {**GATE, "reps": True},
    {**GATE, "yardstick": "has space"},
    {**GATE, "lanes": ["O"], "algo_lanes": ["O", "C1"]},
    {**GATE, "sbc_required": "yes"},
])
def test_load_refuses_a_malformed_gate(tmp_path: Path, bad: dict):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        real_gate.load(path)


def test_every_required_model_passing_is_ok_and_reported_models_do_not_count():
    res = real_gate.summarize(GATE, _rows({"m1": "right", "m2": "right", "m3": "right", "m4": "wrong"}, ess=0.04))
    assert (res["required_passed"], res["required_total"], res["reported_passed"], res["reported_total"]) == (3, 3, 0, 1)
    assert res["ok"] and not res["partial"] and res["gate_id"] == "test-gate-v1"
    assert res["real_ess_per_cost"] == pytest.approx(0.04)
    by = {p["model"]: p for p in res["models"]}
    assert by["m4"]["required"] is False and by["m4"]["passed"] is False and by["m4"]["ess_per_cost"] is None
    assert real_gate.flywheel_fields(res) == {"real_stan_passed": 3, "real_stan_total": 3, "real_gate": "test-gate-v1",
                                              "real_models_passed": ["m1", "m2", "m3"],
                                              "real_ess_per_cost": pytest.approx(0.04)}
    # With the v2 verdict of the same evaluation (the official score, digest, panel, SBC and
    # invariance), the verifier posts all of it; a field not measured is left out, never guessed.
    full = real_gate.flywheel_fields(res, verified_speedup=1.5, eval_digest="v2fp-abc", panel_version="v2-panel-1",
                                     sbc_passed=True, invariance_passed=False)
    assert full == {"real_stan_passed": 3, "real_stan_total": 3, "real_gate": "test-gate-v1",
                    "real_models_passed": ["m1", "m2", "m3"], "real_ess_per_cost": pytest.approx(0.04),
                    "verified_speedup": 1.5, "eval_digest": "v2fp-abc", "panel_version": "v2-panel-1",
                    "sbc_passed": True, "invariance_passed": False}
    from_result = real_gate.flywheel_fields({**res, "verified_speedup": 2.0, "sbc_passed": True})
    assert (from_result["verified_speedup"], from_result["sbc_passed"]) == (2.0, True)
    assert "invariance_passed" not in from_result and "eval_digest" not in from_result
    for bad in ({"verified_speedup": 0.0}, {"verified_speedup": math.inf}, {"sbc_passed": 1}):
        with pytest.raises(ValueError):
            real_gate.flywheel_fields(res, **bad)


def test_a_required_model_that_fails_or_is_unproven_is_not_ok():
    res = real_gate.summarize(GATE, _rows({"m1": "right", "m2": "unproven", "m3": "wrong", "m4": "right"}))
    assert (res["required_passed"], res["required_total"]) == (1, 3)
    assert not res["ok"] and not res["partial"] and res["real_ess_per_cost"] is None
    # The verifier still posts it: k of n tells the Flywheel the trial is not a frontier.
    assert real_gate.flywheel_fields(res) == {"real_stan_passed": 1, "real_stan_total": 3, "real_gate": "test-gate-v1",
                                              "real_models_passed": ["m1"]}
    # A model without a row was not scored. `run` raises before it returns one (the setup tests below).
    unscored = real_gate.summarize(GATE, _rows({"m1": "right", "m2": "right", "m4": "right"}))
    missing = next(p for p in unscored["models"] if p["model"] == "m3")
    assert missing["status"] == "missing" and not missing["passed"] and not unscored["ok"]


def test_the_ess_per_cost_is_the_geometric_mean_over_required_models():
    rows = _rows({"m1": "right", "m2": "right", "m3": "right"})
    for r, v in zip(rows, (0.01, 0.1, 1.0)):
        r["ess_per_cost"] = v
    res = real_gate.summarize(GATE, rows)
    assert res["ok"] and res["real_ess_per_cost"] == pytest.approx(0.1)


def test_a_subset_or_other_reps_is_partial_never_ok_and_never_posted():
    rows = _rows({"m1": "right", "m2": "right"})
    res = real_gate.summarize(GATE, rows, selected=["m1", "m2"])
    assert res["partial"] and not res["ok"]
    # The total stays the gate's: a subset can never report n of n.
    assert (res["required_passed"], res["required_total"], res["required_run"]) == (2, 3, 2)
    assert real_gate.flywheel_fields(res) is None
    line = real_gate.summary_line(res)
    assert line.startswith("2 of 3 required models passed the 0.1-SD bench gate at this budget")
    assert "partial" in line and "cannot qualify a frontier" in line
    full = _rows({"m1": "right", "m2": "right", "m3": "right", "m4": "right"})
    other_reps = real_gate.summarize(GATE, full, reps=1)
    assert other_reps["partial"] and not other_reps["ok"] and other_reps["required_passed"] == 3
    # Models outside the gate (re-measuring a candidate set) make it partial as well.
    extra = real_gate.summarize(GATE, full + _rows({"m5": "right"}), selected=["m1", "m2", "m3", "m4", "m5"])
    assert extra["partial"] and not extra["ok"]


def test_the_wording_never_claims_more_than_the_gate_shows():
    for statuses in ({"m1": "right", "m2": "right", "m3": "right", "m4": "right"}, {"m1": "wrong", "m4": "unproven"}):
        res = real_gate.summarize(GATE, _rows(statuses))
        for text in (real_gate.summary_line(res), real_gate.table(res)):
            # The gate's reasons are its own; the harness's words must not overclaim.
            assert not FORBIDDEN.search(text.replace("because", "")), text
        assert "passed the 0.1-SD bench gate at this budget" in real_gate.summary_line(res)
        assert "[gate test-gate-v1]" in real_gate.summary_line(res)


def _v2_stubs(monkeypatch, tmp_path, cand_cost=50.0, base_kw=None, **cand_kw):
    """real_gate.run with its evaluator and baseline replaced by fake reports (no model runs)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from v2_fakes import bind_everything, fake_report

    bind_everything(monkeypatch)
    calls: dict = {}

    def fake_baseline(lane, panel, **kw):
        calls["baseline"] = (lane, list(panel.models), panel.reps, kw)
        return fake_report(lane, panel, 100.0, sha="b" * 64, **(base_kw or {})), "frozen"

    def fake_evaluate(sub, lane, panel, **kw):
        calls["evaluate"] = (sub, lane, list(panel.models), panel.reps, kw)
        return fake_report(lane, panel, cand_cost, sha="c" * 64, **cand_kw)

    monkeypatch.setattr(real_gate, "baseline_report", fake_baseline)
    monkeypatch.setattr(real_gate, "evaluate", fake_evaluate)
    monkeypatch.setattr(real_gate, "release_digest", lambda panel: "ef" * 32)
    sub = tmp_path / "submission.py"
    sub.write_text("def adapt_metric(o, b, rng):\n    return {}\n")
    return sub, calls


def test_run_evaluates_the_official_panel_against_the_start_baseline(monkeypatch, tmp_path):
    gate = real_gate.load()
    sub, calls = _v2_stubs(monkeypatch, tmp_path)
    res = real_gate.run(sub, "C1", work_dir=tmp_path / "work", use_queue=False, log=lambda *_: None)
    assert calls["evaluate"][1] == "C1" and calls["evaluate"][2] == gate["required"] + gate["reported"]
    assert calls["evaluate"][3] == gate["reps"] and calls["evaluate"][4]["use_queue"] is False
    assert calls["baseline"][0] == "C1" and calls["baseline"][3]["digest"] == "ef" * 32
    assert res["passed"] and res["outcome"] == "passed" and res["verified_speedup"] == pytest.approx(2.0)
    assert res["eval_digest"] == "ef" * 32 and res["baseline_source"] == "frozen" and not res["partial"]
    assert (tmp_path / "work" / "candidate_report.json").is_file() and (tmp_path / "work" / "baseline_report.json").is_file()
    assert re.fullmatch(r"[0-9a-f]{64}", res["submission_sha256"])
    f = real_gate.flywheel_fields(res)
    assert f["real_stan_passed"] == f["real_stan_total"] == len(gate["required"])


def test_run_labels_by_content_and_lane_and_a_subset_is_partial(monkeypatch, tmp_path):
    sub, calls = _v2_stubs(monkeypatch, tmp_path)
    res = real_gate.run(sub, "C1", models=["blr"], reps=3, work_dir=tmp_path / "w", use_queue=False,
                        log=lambda *_: None)
    assert res["label"] == real_gate.default_label(sub, "C1") and res["label"].startswith("gate-C1-")
    assert calls["evaluate"][2] == ["blr"] and res["partial"] and not res["passed"]
    assert res.get("verified_speedup") is None
    sub.write_text("x = 2\n")
    assert real_gate.default_label(sub, "C1") != res["label"]
    with pytest.raises(ValueError):
        real_gate.run(sub, "C1", label="../escape")
    with pytest.raises(ValueError, match="posterior lanes"):
        real_gate.run(sub, "A1", work_dir=tmp_path / "w")


def test_a_candidate_that_fails_the_gate_gets_no_verified_speedup(monkeypatch, tmp_path):
    sub, _ = _v2_stubs(monkeypatch, tmp_path, cand_cost=10.0, outcome="failed_bias", status="failed_bias",
                       reason="blr: lp__ mean")
    res = real_gate.run(sub, "C1", work_dir=tmp_path / "w", use_queue=False, log=lambda *_: None)
    assert not res["passed"] and res["verified_speedup"] is None and res["outcome"] != "passed"


def test_a_start_report_that_did_not_pass_measures_no_speedup(monkeypatch, tmp_path):
    """On the official panel it is a setup error (nothing to post, the trial stays queued); on a
    partial panel the candidate's comparison is `unscorable`, never a verified speed-up."""
    unproven = {"outcome": "unproven", "status": "unproven", "reason": "blr: upper bound >= 0.1 SD"}
    sub, calls = _v2_stubs(monkeypatch, tmp_path, base_kw=unproven)
    with pytest.raises(real_gate.SetupError, match="start.py did not pass"):
        real_gate.run(sub, "C1", work_dir=tmp_path / "w", use_queue=False, log=lambda *_: None)
    assert "evaluate" not in calls  # refused before the candidate ran
    res = real_gate.run(sub, "C1", models=["blr"], reps=3, work_dir=tmp_path / "w", use_queue=False,
                        log=lambda *_: None)
    assert res["outcome"] == "unscorable" and not res["passed"] and res["verified_speedup"] is None


def test_cli_gate_prints_the_verdict_or_one_json_object(monkeypatch, tmp_path, capsys):
    seen: dict = {}
    sub, _ = _v2_stubs(monkeypatch, tmp_path)
    real_run = real_gate.run

    def recording_run(path, lane, **kw):
        seen.update(path=path, lane=lane, **kw)
        kw["log"]("progress line")
        return real_run(path, lane, work_dir=tmp_path / "w", **{k: v for k, v in kw.items() if k != "label"})

    monkeypatch.setattr(real_gate, "run", recording_run)
    assert cli.main(["autoresearch", "gate", "--submission", str(sub), "--lane", "C1"]) == 0
    out = capsys.readouterr().out
    assert "passed the 0.1-SD bench gate at this budget" in out and "outcome=passed" in out
    assert seen["path"] == sub and seen["lane"] == "C1" and seen["models"] is None and seen["reps"] is None
    assert seen["use_queue"] is True

    assert cli.main(["autoresearch", "gate", "--submission", str(sub), "--lane", "C1", "--models", "blr",
                     "--reps", "3", "--json", "--no-queue"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["partial"] is True  # stdout is one JSON object
    assert "progress line" in captured.err
    assert seen["models"] == ["blr"] and seen["reps"] == 3 and seen["use_queue"] is False

    assert cli.main(["autoresearch", "gate", "--submission", str(tmp_path / "none.py"), "--lane", "C1"]) == 2
    monkeypatch.setattr(real_gate, "run", lambda *a, **k: (_ for _ in ()).throw(real_gate.SetupError("no reference")))
    assert cli.main(["autoresearch", "gate", "--submission", str(sub), "--lane", "C1"]) == 2
    monkeypatch.setattr(real_gate, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no bridgestan")))
    assert cli.main(["autoresearch", "gate", "--submission", str(sub), "--lane", "C1"]) == 1
    assert "no bridgestan" in capsys.readouterr().err


def test_verify_result_posts_the_verifier_owned_verdict(monkeypatch):
    sent: list[tuple] = []
    monkeypatch.setattr(flywheel, "_request_json", lambda method, path, payload=None, **kw: sent.append((method, path, payload)) or {})
    models = ["gp_regr", "blr", "garch11", "eight_schools_noncentered"]
    flywheel.verify_result("O:r:T1", "vlease_x", True, metrics={"worst_z": 0.08}, note="passed",
                           source_sha256="a" * 64, verified_speedup=1.5, eval_digest="v2fp-abc", panel_version="v2-panel-1",
                           sbc_passed=True, invariance_passed=True, real_stan_passed=4, real_stan_total=4,
                           real_gate="v2-real-sbc-v1", real_models_passed=models, real_ess_per_cost=0.03)
    flywheel.verify_result("O:r:T1", "vlease_x", False, verified_speedup=1.1, sbc_passed=False)
    flywheel.verify_result("O:r:T1", "vlease_x", False, note="mismatch")
    assert [s[:2] for s in sent] == [("POST", "/api/verify/O%3Ar%3AT1/result")] * 3
    assert sent[0][2] == {"lease_token": "vlease_x", "passed": True, "metrics": {"worst_z": 0.08}, "note": "passed",
                          "source_sha256": "a" * 64, "verified_speedup": 1.5, "eval_digest": "v2fp-abc",
                          "panel_version": "v2-panel-1", "sbc_passed": True, "invariance_passed": True,
                          "real_gate": "v2-real-sbc-v1", "real_stan_passed": 4, "real_stan_total": 4,
                          "real_models_passed": sorted(models), "real_ess_per_cost": 0.03}
    assert sent[1][2] == {"lease_token": "vlease_x", "passed": False, "verified_speedup": 1.1, "sbc_passed": False}
    assert sent[2][2] == {"lease_token": "vlease_x", "passed": False, "note": "mismatch"}
    # The gate fields go together, and nothing else is a verdict field.
    with pytest.raises(ValueError):
        flywheel.verify_result("O:r:T1", "vlease_x", True, real_gate="v2-real-sbc-v1", real_stan_passed=4)
    with pytest.raises(TypeError):
        flywheel.verify_result("O:r:T1", "vlease_x", True, speedup=2.0)
    # The admin route takes the same verdict.
    flywheel.verify_node("O:r:T1", verified=True, verified_speedup=2.0, sbc_passed=True)
    assert sent[-1] == ("POST", "/api/admin/nodes/O%3Ar%3AT1/verify", {"verified": True, "verified_speedup": 2.0, "sbc_passed": True})
    # An explicit None clears that field on the admin route (JSON null).
    flywheel.verify_node("O:r:T1", verified=False, eval_digest=None)
    assert sent[-1][2] == {"verified": False, "eval_digest": None}
    # Types are strict: a string "false" is never sent as true, and bad numbers are refused.
    n_sent = len(sent)
    for bad in ({"sbc_passed": "false"}, {"invariance_passed": 0}, {"verified_speedup": True},
                {"verified_speedup": "2"}, {"verified_speedup": 0}, {"real_ess_per_cost": float("nan")}):
        with pytest.raises(ValueError):
            flywheel.verify_result("O:r:T1", "vlease_x", False, **bad)
        with pytest.raises(ValueError):
            flywheel.verify_node("O:r:T1", **bad)
    with pytest.raises(ValueError):
        flywheel.verify_result("O:r:T1", "vlease_x", True, real_gate="v2-real-sbc-v1", real_stan_passed=True,
                               real_stan_total=4, real_models_passed=models)
    assert len(sent) == n_sent


def test_a_trial_post_never_carries_a_verifier_owned_field():
    """An author posts only its claim (claimed_speedup): the Flywheel refuses verdict fields from authors."""
    row = {"trial_id": "T0002", "lane": "C2", "decision": "keep", "speedup": 1.4, "yardstick": "v2-real-sbc-v1",
           "verified_speedup": 9.0, "sbc_passed": True, "real_gate": "v2-real-sbc-v1"}
    body = flywheel.trial_payload(row, run_id="r")
    assert body["claimed_speedup"] == 1.4 and body["yardstick"] == "v2-real-sbc-v1" and body["lane"] == "C2"
    assert "speedup" not in body
    assert not set(body) & set(flywheel.VERIFIER_OWNED_FIELDS)
    # An explicit claim wins; no yardstick (exploratory) or a bad number posts no claim.
    assert flywheel.trial_payload({**row, "claimed_speedup": 1.6}, run_id="r")["claimed_speedup"] == 1.6
    for bad in ({"yardstick": None}, {"speedup": 0}, {"speedup": float("nan")}, {"speedup": True}):
        assert flywheel.trial_payload({**row, **bad}, run_id="r")["claimed_speedup"] is None
    # The default lane is the open-inference lane O.
    assert flywheel.trial_payload({"trial_id": "T1"}, run_id="r")["lane"] == "O"


def test_only_the_full_release_panel_is_official():
    gate = real_gate.load()
    assert real_gate.is_official(gate, real_gate.official_panel(gate))
    assert real_gate.is_official(gate, real_gate.official_panel(gate, panel_seed=12345))  # any seed
    assert not real_gate.is_official(gate, real_gate.official_panel(gate, models=["blr"]))
    assert not real_gate.is_official(gate, real_gate.official_panel(gate, reps=gate["reps"] + 1))
    # An SBC-only smoke (fewer SBC data sets per family) is partial too.
    assert not real_gate.is_official(gate, real_gate.official_panel(gate, sbc_datasets_per_family=2))


def test_a_failed_baseline_is_never_cached_and_a_cached_failure_is_ignored(monkeypatch, tmp_path):
    """A transient failure of start.py (a timeout) must not disable the lane's official evaluation."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from v2_fakes import bind_everything, fake_report

    bind_everything(monkeypatch)
    panel = real_gate.official_panel()
    start = real_gate.start_file("C1")
    sha = __import__("hashlib").sha256(start.read_bytes()).hexdigest()
    outcomes = iter(["invalid", "passed", "passed"])
    calls = []

    def evaluate(path, lane, pn, **kw):
        calls.append(lane)
        o = next(outcomes)
        return fake_report(lane, pn, 100.0, sha=sha, outcome=o,
                           status="passed_0.1sd_gate" if o == "passed" else "error", reason="timeout")

    monkeypatch.setattr(real_gate, "evaluate", evaluate)
    kw = dict(digest="ab" * 32, frozen=tmp_path / "none.json", cache_dir=tmp_path / "cache", use_queue=False)
    rep, src = real_gate.baseline_report("C1", panel, **kw)
    assert rep.outcome == "invalid" and src == "live" and not list((tmp_path / "cache").glob("*.json"))
    rep, src = real_gate.baseline_report("C1", panel, **kw)
    assert rep.outcome == "passed" and src == "live" and len(calls) == 2
    rep, src = real_gate.baseline_report("C1", panel, **kw)
    assert rep.outcome == "passed" and src == "cached" and len(calls) == 2
    # A failed record planted in the cache is ignored and rescored.
    cache = next((tmp_path / "cache").glob("*.json"))
    bad = json.loads(cache.read_text())
    bad["report"]["outcome"] = "invalid"
    cache.write_text(json.dumps(bad))
    rep, src = real_gate.baseline_report("C1", panel, **kw)
    assert src == "live" and len(calls) == 3


def test_every_panel_model_is_shipped_with_reference_halves_and_cost():
    """Offline Harbor stages only shipped data: every required and reported model must have
    data_shipped, a reference posterior and its halves, and a cost price."""
    root = Path(__file__).resolve().parents[1]
    gate = real_gate.load()
    manifest = {e["model"]: e for e in json.loads((root / "models" / "manifest.json").read_text())}
    costs = json.loads((root / "models" / "costs.json").read_text())
    for m in gate["required"] + gate["reported"]:
        assert manifest[m]["data_shipped"] is True, m
        assert (root / "models" / "reference" / f"{m}.json").is_file(), m
        assert (root / "models" / "reference" / "halves" / f"{m}.json").is_file(), m
        assert m in costs, m


def test_official_panel_carries_the_per_model_curves():
    from harness import v2_panel

    gate = real_gate.load()
    panel = real_gate.official_panel(gate)
    assert panel.required_models == tuple(gate["required"]) == v2_panel.REQUIRED_MODELS
    assert panel.reported_models == tuple(gate["reported"]) == v2_panel.REPORTED_MODELS
    assert panel.curve_for("blr") is v2_panel.CURVE
    assert panel.curve_for("low_dim_gauss_mix") is v2_panel.GAUSS_MIX_CURVE
    assert panel.curve_for("lotka_volterra") is v2_panel.LOTKA_VOLTERRA_CURVE
    assert panel.curve_for("lsat_model") is v2_panel.LSAT_CURVE
    assert panel.curve_for("gp_regr") is v2_panel.CURVE
    assert set(panel.to_dict()["model_curves"]) == {"low_dim_gauss_mix", "lotka_volterra", "lsat_model"}
    assert panel.reps_for("blr") == 12 and panel.reps_for("lsat_model") == 2
    # A partial panel keeps only its own models' curves, and the same budgets for them.
    part = real_gate.official_panel(gate, models=["blr", "low_dim_gauss_mix"])
    assert dict(part.model_curves) == {"low_dim_gauss_mix": v2_panel.GAUSS_MIX_CURVE}
    assert v2_panel.replicate_schedule(part, "blr") == v2_panel.replicate_schedule(panel, "blr")


def test_sbc_suite_has_high_dim_and_bimodal_families():
    import numpy as np

    from harness import v2_sbc

    assert set(v2_sbc.FAMILIES) == {"correlated_logistic", "hierarchical_funnel", "student_t_regression",
                                    "high_dim_logistic", "bimodal_mixture"}
    dims = [v2_sbc.simulate_instance("high_dim_logistic", "v", 3, i).dim for i in range(6)]
    assert all(24 <= d <= 40 for d in dims)
    # The bimodal prior is symmetric: the true theta_0 falls on both sides across datasets.
    t0 = [v2_sbc.simulate_instance("bimodal_mixture", "v", 3, i).theta_true[0] for i in range(24)]
    assert min(t0) < -0.5 and max(t0) > 0.5
    t = v2_sbc.simulate_instance("bimodal_mixture", "v", 3, 0)
    x = np.zeros(t.dim)
    x[0] = t.a
    y = x.copy()
    y[0] = -t.a
    # Two modes of comparable height along theta_0 with a dip between them.
    lp = [t.log_density(v) for v in (x, y)]
    mid = t.log_density(np.zeros(t.dim))
    assert abs(lp[0] - lp[1]) < 3.0 and mid < min(lp)
