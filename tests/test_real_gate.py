"""The real-posterior gate (harness/real_gate.py) and `apin autoresearch gate`, with the run and
score layers stubbed: counting, partial runs, the lane option, the CLI and the wording. The
setup tests at the end run the real grid and score layers over a stubbed build."""

from __future__ import annotations

import contextlib
import json
import math
import re
from pathlib import Path

import pytest

from harness import cli, flywheel, grid, queue, real_gate, reference, sampler, score, stan_library

GATE = {"id": "test-gate-v1", "required": ["m1", "m2", "m3"], "reported": ["m4"], "reps": 3, "reference": "test"}
FORBIDDEN = re.compile(r"\b(correct|exact|unbiased|proven)\b", re.I)


def _rows(statuses: dict[str, str], ess: float = 0.02) -> list[dict]:
    """Per-model rows as score.per_model returns them: ess_per_cost is NaN unless the model passed."""
    return [{"model": m, "status": s, "reason": f"{s}: because", "ess_per_cost": ess if s == "right" else math.nan}
            for m, s in statuses.items()]


def test_the_shipped_gate_file_loads_and_matches_the_owner_decision():
    gate = real_gate.load()
    assert gate["id"] == "v2-real-sbc-v1"
    assert gate["required"] == ["blr", "eight_schools_noncentered", "gp_regr", "garch11"]
    assert gate["reported"] == ["eight_schools_centered"] and gate["reps"] == 3
    assert "2026-11-28" in gate["reference"] and "bump" in gate["reference"]
    # The v2 release fields survive load(): the Flywheel's REAL_GATE mirrors them.
    assert gate["yardstick"] == "v2-real-sbc-v1"
    assert gate["lanes"] == ["O", "C1", "C2", "C3", "S"] and gate["algo_lanes"] == ["O", "C1", "C2", "C3"]
    assert gate["sbc_required"] is True and gate["c2_invariance_required"] is True


def test_the_flywheel_worker_names_the_same_release():
    """REAL_GATE in flywheel/src/index.ts must equal autoresearch/real_gate.json (id, models, lanes)."""
    gate = real_gate.load()
    src = (Path(__file__).resolve().parents[1] / "flywheel" / "src" / "index.ts").read_text(encoding="utf-8")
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


class _Recorder:
    """Stands in for the run and score layers and records what step 8 would have run."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, statuses: dict[str, str]):
        self.calls: dict = {}
        self.statuses = statuses

        def fake_get(name, settings):
            self.calls["sampler"] = (name, dict(settings.options), settings.build_dir)
            return object()

        def fake_grid(s_obj, models, reps, runs_dir, label, **kw):
            self.calls["grid"] = ([m.name for m in models], reps, runs_dir, label, kw)
            return []

        def fake_declared(spec, reps, base_seed, build_dir):
            self.calls["declared"] = (spec, reps, base_seed)
            return "grid"

        def fake_score(runs_dir, out_dir, g, baseline=None, labels=None, **kw):
            self.calls["score"] = (runs_dir, out_dir, g, baseline, labels, kw.get("submissions"))
            return {"per_model": _rows(self.statuses)}

        @contextlib.contextmanager
        def fake_slot(job, *, enabled=True):
            self.calls["queue"] = (job, enabled)
            yield 0.0

        monkeypatch.setattr(sampler, "get", fake_get)
        monkeypatch.setattr(real_gate, "preflight", lambda models, *a, **k: self.calls.update(preflight=[m.name for m in models]))
        monkeypatch.setattr(grid, "run_grid", fake_grid)
        monkeypatch.setattr(score, "declared", fake_declared)
        monkeypatch.setattr(score, "score", fake_score)
        monkeypatch.setattr(queue, "eval_slot", fake_slot)


@pytest.mark.parametrize("lane, lane_opt", [("A1", "A1"), ("A4", "A4"), ("A2", None), (None, None)])
def test_run_is_step_8_with_the_lane_option_for_judge_kernel_lanes(monkeypatch, tmp_path, lane, lane_opt):
    gate = real_gate.load()
    rec = _Recorder(monkeypatch, {m: "right" for m in gate["required"] + gate["reported"]})
    sub = tmp_path / "submission.py"
    sub.write_text("def adapt(): pass\n")
    res = real_gate.run(sub, lane, work_dir=tmp_path / "work")
    name, options, _ = rec.calls["sampler"]
    assert name == "logdensity" and options.get("sampler") == str(sub.resolve())
    assert options.get("lane") == lane_opt
    models, reps, runs_dir, label, kw = rec.calls["grid"]
    assert models == gate["required"] + gate["reported"] and reps == 3
    assert rec.calls["preflight"] == models  # the setup is checked for every model that runs
    assert runs_dir == tmp_path / "work" / "runs" and label == res["label"]
    assert rec.calls["declared"] == (",".join(models), 3, grid.BASE_SEED)
    # The score refuses runs made with a different file (`apin score --submission`).
    assert rec.calls["score"][4] == [label] and rec.calls["score"][5] == {label: sub.resolve()}
    assert rec.calls["queue"][1] is True and label in rec.calls["queue"][0]
    assert res["ok"] and res["lane"] == lane and res["work_dir"] == str(tmp_path / "work")
    assert re.fullmatch(r"[0-9a-f]{64}", res["submission_sha256"])


def test_run_labels_by_content_and_lane_and_honours_models_reps_and_no_queue(monkeypatch, tmp_path):
    rec = _Recorder(monkeypatch, {"blr": "right"})
    sub = tmp_path / "s.py"
    sub.write_text("x = 1\n")
    res = real_gate.run(sub, "A1", models=["blr"], reps=1, use_queue=False)
    assert res["label"] == real_gate.default_label(sub, "A1") and res["label"].startswith("gate-A1-")
    assert real_gate.default_label(sub, "A2").startswith("gate-") and "A2" not in real_gate.default_label(sub, "A2")
    assert Path(res["work_dir"]) == real_gate.DEFAULT_WORK / res["label"]
    assert rec.calls["grid"][0] == ["blr"] and rec.calls["grid"][1] == 1 and rec.calls["queue"][1] is False
    assert res["partial"] and not res["ok"] and res["required_passed"] == 1
    sub.write_text("x = 2\n")
    assert real_gate.default_label(sub, "A1") != res["label"]
    with pytest.raises(ValueError):
        real_gate.run(sub, "A1", label="../escape")


def test_the_run_identity_names_the_lane_so_a_reused_label_reruns_for_another_lane(monkeypatch, tmp_path):
    """grid.run_grid reuses a finished rep whose identity matches. The lane picks the judge's kernel
    (A1, A4), so the same file under the same --label in another lane must not reuse those draws."""
    from harness import stan_library
    from harness.adapters import logdensity as adapter

    monkeypatch.setattr(stan_library, "tree", lambda *_: tmp_path / "bridgestan-x")
    sub = tmp_path / "s.py"
    sub.write_text("x = 1\n")

    def identity(**options):
        return adapter.Adapter(sampler.Settings(options={"sampler": str(sub), **options})).describe()

    assert identity(lane="A1") != identity(lane="A4") and identity(lane="A1") != identity()
    assert identity(lane="A1") == identity(lane="A1")
    # A run without a lane keeps the identity it had, so its finished reps are still reused.
    assert "lane" not in identity()


def _stub_builds(monkeypatch, tmp_path, build=None):
    """The gate with its real grid and score layers, where no model is compiled or loaded."""
    import bridgestan

    monkeypatch.setattr(stan_library, "tree", lambda *_a, **_k: tmp_path / "bridgestan-x")
    monkeypatch.setattr(stan_library, "build", build or (lambda root, stan_file, build_dir, *a: tmp_path / f"{stan_file.stem}_model.so"))
    monkeypatch.setattr(bridgestan, "StanModel", lambda *a, **k: object())
    sub = tmp_path / "submission.py"
    sub.write_text("def adapt():\n    pass\n")
    return sub


def test_a_model_that_does_not_build_here_is_a_setup_error_and_not_a_sampler_failure(monkeypatch, tmp_path):
    """A verifier without a working C++ toolchain: the logdensity adapter builds the model inside
    each rep, so the build error became a FAILED rep, the model `wrong`, and verify-next posted
    0 of 4 for a sampler that never ran."""
    def no_toolchain(root, stan_file, build_dir, *a):
        raise RuntimeError("BridgeStan build failed:\nmake: g++: No such file or directory")

    sub = _stub_builds(monkeypatch, tmp_path, build=no_toolchain)
    with pytest.raises(real_gate.SetupError, match="blr.*BridgeStan build failed"):
        real_gate.run(sub, "A2", work_dir=tmp_path / "work", use_queue=False, log=lambda *_: None)
    # Nothing ran and nothing was scored, so there is no result to post.
    assert not list((tmp_path / "work").rglob("FAILED")) and not (tmp_path / "work" / "scores").exists()


def test_a_missing_reference_posterior_is_a_setup_error_and_not_a_failed_model(monkeypatch, tmp_path):
    sub = _stub_builds(monkeypatch, tmp_path)
    ran: list[str] = []
    monkeypatch.setattr(grid, "run_grid", lambda s_obj, models, *a, **k: ran.extend(m.name for m in models))
    real_path = reference.path
    monkeypatch.setattr(reference, "path", lambda name: tmp_path / "none.json" if name == "gp_regr" else real_path(name))
    with pytest.raises(real_gate.SetupError, match="no reference posterior.*gp_regr"):
        real_gate.run(sub, "A2", work_dir=tmp_path / "work", use_queue=False, log=lambda *_: None)
    assert ran == []  # found before any rep runs
    # A quick check on a subset is held to the same rule: there is nothing to compare its draws with.
    with pytest.raises(real_gate.SetupError, match="gp_regr"):
        real_gate.run(sub, "A2", models=["gp_regr"], reps=1, work_dir=tmp_path / "work", use_queue=False)


def test_a_sampler_that_crashes_on_every_model_is_the_samplers_failure_and_is_posted(monkeypatch, tmp_path):
    """The other side: with a working setup, a rep that dies in the submission is evidence about
    the sampler. It is scored `wrong` and the verifier posts 0 of n."""
    gate = real_gate.load()
    sub = _stub_builds(monkeypatch, tmp_path)

    class Crashes(sampler.Sampler):
        name = "logdensity"

        def run(self, req):
            raise RuntimeError("submission adapt failed (exit 1):\nZeroDivisionError: division by zero")

    monkeypatch.setattr(sampler, "get", lambda name, settings: Crashes(settings))
    res = real_gate.run(sub, "A2", work_dir=tmp_path / "work", use_queue=False, log=lambda *_: None)
    assert len(list((tmp_path / "work" / "runs").rglob("FAILED"))) == gate["reps"] * len(res["models"])
    assert {p["status"] for p in res["models"]} == {"wrong"} and not res["partial"] and not res["ok"]
    assert all("ZeroDivisionError" in p["reason"] for p in res["models"])
    assert real_gate.flywheel_fields(res) == {"real_stan_passed": 0, "real_stan_total": len(gate["required"]),
                                              "real_gate": gate["id"], "real_models_passed": []}


def test_preflight_builds_and_loads_each_model_with_its_data(monkeypatch, tmp_path):
    import bridgestan

    from harness import models as models_mod

    built, loaded = [], []
    monkeypatch.setattr(stan_library, "tree", lambda *_a, **_k: tmp_path / "bridgestan-x")
    monkeypatch.setattr(stan_library, "build", lambda root, stan_file, build_dir, *a: built.append((root, stan_file.stem, build_dir))
                        or tmp_path / f"{stan_file.stem}_model.so")
    monkeypatch.setattr(bridgestan, "StanModel", lambda lib, data, **k: loaded.append((Path(lib).name, Path(data).name)))
    selected = models_mod.select("blr,garch11")
    real_gate.preflight(selected, tmp_path / "build")
    # The same tree, model file and build directory as the logdensity adapter's own build.
    assert built == [(tmp_path / "bridgestan-x", "blr", tmp_path / "build"), (tmp_path / "bridgestan-x", "garch11", tmp_path / "build")]
    assert loaded == [("blr_model.so", selected[0].data_file().name), ("garch11_model.so", selected[1].data_file().name)]
    # A library that builds but does not load (another compiler's runtime, bad data) is a setup error too.
    monkeypatch.setattr(bridgestan, "StanModel", lambda *a, **k: (_ for _ in ()).throw(OSError("libtbb.so.12: cannot open")))
    with pytest.raises(real_gate.SetupError, match="blr.*libtbb"):
        real_gate.preflight(selected, tmp_path / "build")


def test_cli_gate_prints_the_table_and_the_line_or_one_json_object(monkeypatch, tmp_path, capsys):
    seen: dict = {}
    sub = tmp_path / "s.py"
    sub.write_text("x = 1\n")

    def fake_run(path, lane, **kw):
        seen.update(path=path, lane=lane, **kw)
        kw["log"]("progress line")
        return {**real_gate.summarize(GATE, _rows({"m1": "right", "m2": "wrong", "m3": "right", "m4": "unproven"})),
                "work_dir": "/tmp/w", "label": "L"}

    monkeypatch.setattr(real_gate, "run", fake_run)
    assert cli.main(["autoresearch", "gate", "--submission", str(sub), "--lane", "A1"]) == 0
    out = capsys.readouterr().out
    assert "2 of 3 required models passed the 0.1-SD bench gate at this budget" in out
    assert "m2" in out and "failed" in out and "unproven" in out and "/tmp/w" in out
    assert seen["path"] == sub and seen["lane"] == "A1" and seen["models"] is None and seen["reps"] is None
    assert seen["use_queue"] is True and seen["label"] is None

    assert cli.main(["autoresearch", "gate", "--submission", str(sub), "--models", "blr,gp_regr", "--models", "garch11",
                     "--reps", "1", "--label", "quick", "--json", "--no-queue"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["required_passed"] == 2  # stdout is one JSON object
    assert "progress line" in captured.err
    assert seen["models"] == ["blr", "gp_regr", "garch11"] and seen["reps"] == 1 and seen["label"] == "quick"
    assert seen["use_queue"] is False and seen["lane"] is None

    # Errors exit nonzero; a finished run exits 0 whatever it found.
    assert cli.main(["autoresearch", "gate", "--submission", str(tmp_path / "none.py")]) == 2
    assert cli.main(["autoresearch", "gate", "--submission", str(sub), "--label", "a/b"]) == 2
    monkeypatch.setattr(real_gate, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no bridgestan")))
    assert cli.main(["autoresearch", "gate", "--submission", str(sub)]) == 1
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
