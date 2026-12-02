"""The grader (harness/grade.py) and the Harbor verifier around it (harbor/verify.py): outcome
rule, class floor, frozen denominators and yardsticks, output shape, the targeted confirmation of
statistical rejections, seeds, the judge digest, isolation of test.sh, and that every generated
copy under harbor/tasks/ matches its source."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness import autoresearch, grade, invariance, judge
from harness.models import ROOT

TASKS = ROOT / "harbor" / "tasks"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def verify():
    return _load(ROOT / "harbor" / "verify.py", "apin_harbor_verify_scoring")


def _cls(easy, hard=None):
    """Class efficiencies of a suite: `hard` on hybrid Rosenbrock, `easy` on the other five."""
    return {c: (easy if hard is None or c != "hybrid_rosenbrock" else hard) for c in grade.CLASSES}


def _den(sm, valid=True, by_class=None):
    """A denominator score. Every class has the efficiency `sm`, so two of them keep the class
    floor exactly when their ratio does."""
    return {"valid": valid, "soft_min_eff": sm, "by_class": by_class or (_cls(sm) if sm else {})}


def _classify(verify, valid, sm, start, reference, frontier=None, **kw):
    """verify.classify for a candidate whose every class has the efficiency `sm`."""
    kw.setdefault("candidate_by_class", _cls(sm) if sm else {})
    return verify.classify(valid, sm, start, reference, frontier, **kw)


# ------------------------------------------------------------------------------- outcome rule

def test_outcome_rule_on_synthetic_numbers(verify):
    m = verify.IMPROVEMENT_MARGIN
    start, ref, front = _den(1.0), _den(2.0), _den(4.0)

    r = _classify(verify, False, 0.0, start, ref, front)
    assert r["outcome"] == "invalid" and r["reward"] == 0.0
    assert r["ref_speedup"] == r["start_speedup"] == r["frontier_speedup"] == 0.0 and r["gap_closed"] is None

    r = _classify(verify, True, 1.0, start, ref, front)  # unchanged starting code
    assert r["outcome"] == "no_gain" and r["start_speedup"] == 1.0 and r["reward"] == pytest.approx(0.5)
    assert r["gap_closed"] == 0.0

    just_below = m * 0.999
    assert _classify(verify, True, just_below, start, ref, front)["outcome"] == "no_gain"
    r = _classify(verify, True, m, start, ref, front)
    assert r["outcome"] == "improved" and r["ref_speedup"] == pytest.approx(m / 2.0)

    r = _classify(verify, True, 2.0, start, ref, front)
    assert r["outcome"] == "solved" and r["reward"] == r["ref_speedup"] == 1.0
    assert r["frontier_speedup"] == 0.5 and r["gap_closed"] == pytest.approx(0.5)  # log 2 / log 4

    r = _classify(verify, True, 8.0, start, ref, front)
    assert r["gap_closed"] == pytest.approx(1.5)  # beyond the frontier


def test_solved_needs_the_margin_even_when_the_reference_is_weak(verify):
    # A reference weaker than the starting code: unchanged code beats it but gained nothing.
    r = _classify(verify, True, 1.0, _den(1.0), _den(0.5), None)
    assert r["outcome"] == "no_gain" and r["ref_speedup"] == 2.0 and r["reward"] == 2.0


def test_gap_closed_is_null_unless_the_frontier_is_valid_and_ahead(verify):
    assert _classify(verify, True, 2.0, _den(1.0), _den(1.0), _den(0.8))["gap_closed"] is None
    assert _classify(verify, True, 2.0, _den(1.0), _den(1.0), _den(1.0))["gap_closed"] is None
    r = _classify(verify, True, 2.0, _den(1.0), _den(1.0), _den(3.0, valid=False))
    assert r["gap_closed"] is None and r["frontier_speedup"] is None
    assert _classify(verify, True, 2.0, _den(1.0), _den(1.0), None)["gap_closed"] is None


def test_failed_denominators_make_the_run_unscorable_never_1x(verify):
    for start, ref in ((_den(1.0, False), _den(1.0)), (_den(1.0), _den(1.0, False)), (_den(0.0), _den(1.0))):
        r = _classify(verify, True, 3.0, start, ref, None)
        assert r["outcome"] == "unscorable" and r["reward"] == 0.0 and r["unscorable_reason"]
    # The candidate's own failure still reads as invalid.
    assert _classify(verify, False, 0.0, _den(1.0, False), _den(1.0), None)["outcome"] == "invalid"


def test_scoring_constants_are_named_once(verify):
    import inspect

    assert inspect.signature(verify.classify).parameters["margin"].default == grade.IMPROVEMENT_MARGIN
    assert verify.IMPROVEMENT_MARGIN == grade.IMPROVEMENT_MARGIN == 1.20 and grade.REPEATS == 8
    # The verifier is the grader at the standard configuration with the hidden seeds in place of
    # the public ones: nothing else differs.
    hidden, public = verify.scoring_config(), grade.config()
    assert {k: v for k, v in hidden.items() if "seed" not in k} == {k: v for k, v in public.items() if "seed" not in k}
    assert hidden["seed"] == verify.HIDDEN_VERIFIER_SEED and hidden["confirmation_seed"] == verify.HIDDEN_CONFIRMATION_SEED


def test_seeds_are_rotated_and_disjoint(verify):
    retired = {66842685, 16886668, 88421077, 39389868, 78210474, 43547104, 64244275, 33259997, 10459241, 28495072, 91346270,
               72432996, 75713498, 42671534, 64942388, 43003757}
    seeds = [verify.HIDDEN_VERIFIER_SEED, verify.HIDDEN_CONFIRMATION_SEED,
             grade.PUBLIC_SEED, grade.PUBLIC_CONFIRMATION_SEED]
    assert not retired & set(seeds)
    # A hidden seed must not be found by trying every seed against a stream key
    # (harness/invariance.py::stream_key), so it has 128 random bits.
    assert min(verify.HIDDEN_VERIFIER_SEED.bit_length(), verify.HIDDEN_CONFIRMATION_SEED.bit_length()) > 100
    # A seed s uses suites seeded from s to about s + 7919 * repeats + 2,500.
    span = 7919 * grade.REPEATS + 100_000
    for i, a in enumerate(seeds + sorted(retired)):
        for b in (seeds + sorted(retired))[i + 1:]:
            assert abs(a - b) > span, (a, b)


# ----------------------------------------------------------------- copies and frozen scores

def test_every_copy_matches_its_canonical_source():
    sync = _load(ROOT / "scripts" / "sync_harbor_tests.py", "apin_sync_harbor_tests")
    assert sync.drifted() == [], "run: uv run python scripts/sync_harbor_tests.py"
    v = _load(ROOT / "harbor" / "verify.py", "apin_v_lanes")
    assert {k: t for k, (t, _) in sync.OPTIMIZE_TASKS.items()} == v.LANE_TASKS
    assert sorted(v.LANE_TASKS.values()) == sorted(p.name for p in TASKS.iterdir() if (p / "task.toml").is_file())
    for lane, task in v.LANE_TASKS.items():
        start = (ROOT / "autoresearch" / "lanes" / lane / "start.py").read_bytes()
        assert (TASKS / task / "environment" / "baseline.py").read_bytes() == start
        assert (TASKS / task / "tests" / "baseline.py").read_bytes() == start


@pytest.mark.parametrize("lane", ["A0", "A1", "A2", "A3", "A4"])
def test_frozen_scores_are_current(verify, lane):
    """Every frozen denominator is keyed to today's judge, scoring config and file bytes, so the
    verifier reads it instead of scoring live. Fails after a harness/ or verifier change: rerun
    scripts/freeze_harbor_references.py."""
    tests = TASKS / verify.LANE_TASKS[lane] / "tests"
    frozen = verify.load_frozen(tests)
    assert frozen, "missing or wrong-schema frozen_scores.json"
    assert frozen["lane"] == lane
    digest = judge.judge_digest()
    cfg = verify.scoring_config()
    for role, name in verify.DENOMINATOR_FILES.items():
        sha = grade.sha256(tests / name)
        assert grade.frozen_match(frozen["scores"][role], lane, role, sha, cfg, digest), (lane, role)
    assert frozen["scores"]["start"]["valid"], "the starting code must pass on the verifier seeds"


@pytest.mark.parametrize("lane", ["A0", "A1", "A2", "A3", "A4"])
def test_yardsticks_are_current(lane):
    """Every lane's public yardstick matches today's judge, the standard configuration and
    start.py. Fails after a change to a module in the judge digest: rerun
    scripts/freeze_harbor_references.py."""
    yd = autoresearch.load_yardstick(lane)
    assert yd["config"] == grade.config() and yd["config"]["seed"] == grade.PUBLIC_SEED
    assert yd["sha256"] == grade.sha256(ROOT / "autoresearch" / "lanes" / lane / "start.py")


@pytest.mark.parametrize("lane", ["A0", "A1", "A2", "A3", "A4"])
def test_a_frozen_frontier_is_the_starting_code_or_beats_it_by_the_margin(verify, lane):
    """The frontier rule. A lane's frozen frontier, tests/frontier.py, is its starting code or a
    file that passes every check and beats the starting code by the margin on the verifier seeds.
    A frontier tuned to an earlier grader must not stay the incumbent. (test_frozen_scores_are_current
    ties the frozen score to the bytes of tests/frontier.py.)"""
    scores = verify.load_frozen(TASKS / verify.LANE_TASKS[lane] / "tests")["scores"]
    assert verify.frontier_problem(scores["start"], scores["frontier"]) is None


def _den_sha(sha, sm, by_class=None):
    return {"sha256": sha, "valid": sm is not None, "soft_min_eff": sm,
            "by_class": by_class or (_cls(sm) if sm else {})}


def test_frontier_rule_on_synthetic_scores(verify):
    m = grade.IMPROVEMENT_MARGIN
    assert verify.frontier_problem(_den_sha("a", 1.0), _den_sha("a", 1.0)) is None  # the starting code itself
    assert verify.frontier_problem(_den_sha("a", 1.0), _den_sha("b", m)) is None
    assert "under the" in verify.frontier_problem(_den_sha("a", 1.0), _den_sha("b", m * 0.99))
    assert "fails a check" in verify.frontier_problem(_den_sha("a", 1.0), _den_sha("b", None))
    assert verify.frontier_problem(_den_sha("a", 1.0), None) == "is missing"
    # A starting code that fails a check leaves nothing to compare with, the same file included.
    assert "starting code fails" in verify.frontier_problem(_den_sha("a", None), _den_sha("a", None))
    assert "starting code fails" in verify.frontier_problem(_den_sha("a", None), _den_sha("b", 2.0))


def test_class_floor_problem_names_the_worst_class_or_what_is_missing():
    assert grade.CLASS_FLOOR == 0.5
    assert sorted(grade.CLASSES) == sorted({t.family for t in grade.build_suite(1, grade.DIMS)})
    start = {"by_class": {**_cls(2e-3, 1e-4), "funnel": 1e-3}}
    ok = {"by_class": {**_cls(8e-3, 1e-4), "funnel": 5e-4}}  # funnel at exactly 0.5x
    assert grade.class_floor_problem(ok, start) is None and grade.class_floor_problem(start, start) is None
    low = {"by_class": {**_cls(8e-3, 3.4e-5), "funnel": 4.9e-4}}
    assert grade.class_floor_problem(low, start) == (
        "hybrid_rosenbrock is 0.34x of the starting code, under the 0.5x class floor")
    for broken in (None, {}, {"by_class": {}}, {"by_class": {"banana": 8e-3, "funnel": 1e-3}},
                   {"by_class": {**ok["by_class"], "funnel": 0.0}},
                   {"by_class": {**ok["by_class"], "funnel": float("nan")}},
                   {"by_class": {**ok["by_class"], "extra_class": 1.0}}):
        assert "class efficiencies are missing" in grade.class_floor_problem(broken, start), broken
        assert "class efficiencies are missing" in grade.class_floor_problem(ok, broken), broken
    # Two records that lack the same classes cannot be compared either.
    one = {"by_class": {"banana": 1.0}}
    assert "class efficiencies are missing" in grade.class_floor_problem({"by_class": {"banana": 2.0}}, one)


def test_a_candidate_under_the_class_floor_has_no_gain_whatever_its_speedup(verify):
    start = _den(1.0, by_class=_cls(1.0, 1.0))
    ref, front = _den(2.0), _den(4.0, by_class=_cls(4.0, 4.0))
    # 3x overall, bought with the hard class: 30x on one class, 0.3x on the other.
    r = verify.classify(True, 3.0, start, ref, front, candidate_by_class=_cls(30.0, 0.3))
    assert r["outcome"] == "no_gain" and r["class_floor"].startswith("hybrid_rosenbrock is 0.30x of the starting code")
    assert r["start_speedup"] == 3.0 and r["ref_speedup"] == 1.5 and r["reward"] == 0.0  # floor broken -> zero reward
    assert r["frontier_speedup"] == 0.75
    r = verify.classify(True, 3.0, start, ref, front, candidate_by_class=_cls(18.0, 0.5))
    assert r["outcome"] == "solved" and r["reward"] == 1.5 and "class_floor" not in r
    # Class efficiencies that cannot be compared break the floor too.
    r = verify.classify(True, 3.0, start, ref, front, candidate_by_class={})
    assert r["outcome"] == "no_gain" and r["reward"] == 0.0 and "missing" in r["class_floor"]
    # Without class efficiencies there is no gain either, and a failed candidate stays invalid.
    r = verify.classify(True, 3.0, start, ref, front)
    assert r["outcome"] == "no_gain" and r["reward"] == 0.0 and "missing" in r["class_floor"]
    r = verify.classify(False, 0.0, start, ref, front, candidate_by_class=_cls(30.0, 0.3))
    assert r["outcome"] == "invalid" and "class_floor" not in r


def test_a_frontier_under_the_class_floor_breaks_the_frontier_rule(verify):
    start = _den_sha("a", 1.0, by_class=_cls(1.0, 1.0))
    assert verify.frontier_problem(start, _den_sha("b", 3.0, by_class=_cls(18.0, 0.5))) is None
    why = verify.frontier_problem(start, _den_sha("b", 3.0, by_class=_cls(30.0, 0.3)))
    assert "class floor" in why and "hybrid_rosenbrock is 0.30x" in why
    assert "class efficiencies are missing" in verify.frontier_problem(start, _den_sha("b", 3.0, by_class={"banana": 9.0}))
    # The starting code as its own frontier needs no class efficiencies.
    assert verify.frontier_problem({"sha256": "a", "valid": True, "soft_min_eff": 1.0},
                                   {"sha256": "a", "valid": True, "soft_min_eff": 1.0}) is None
    # Such a frontier is no denominator.
    r = _classify(verify, True, 2.0, start, _den(1.0), _den_sha("b", 3.0, by_class=_cls(30.0, 0.3)))
    assert r["frontier_speedup"] is None and r["gap_closed"] is None


def test_a_frontier_that_breaks_the_rule_is_no_denominator(verify):
    """A frontier scored live after a grader change may be under the margin. A candidate that
    matches it must not be reported as having closed the gap to the frontier."""
    start, ref = _den_sha("a", 1.0), _den_sha("r", 2.0)
    r = _classify(verify, True, 1.08, start, ref, _den_sha("b", 1.08))
    assert r["frontier_speedup"] is None and r["gap_closed"] is None
    assert r["outcome"] == "no_gain" and r["start_speedup"] == 1.08 and r["ref_speedup"] == 0.54
    # The starting code as its own frontier: a ratio, and no gap to close.
    r = _classify(verify, True, 1.3, start, ref, _den_sha("a", 1.0))
    assert r["frontier_speedup"] == 1.3 and r["gap_closed"] is None


def test_the_freeze_publishes_nothing_for_a_lane_whose_frontier_breaks_the_rule(tmp_path, monkeypatch, verify, capsys):
    """Staging: tests/frontier.py and frozen_scores.json change only after the rule passes."""
    freeze = _load(ROOT / "scripts" / "freeze_harbor_references.py", "apin_freeze_staging")
    lanes_dir, root = tmp_path / "autoresearch" / "lanes", tmp_path
    tests = root / "harbor" / "tasks" / verify.LANE_TASKS["A2"] / "tests"
    (lanes_dir / "A2").mkdir(parents=True)
    tests.mkdir(parents=True)
    start = (ROOT / "autoresearch" / "lanes" / "A2" / "start.py").read_bytes()
    (lanes_dir / "A2" / "start.py").write_bytes(start)
    (lanes_dir / "A2" / "submission.py").write_bytes(start + b"\n_NEW = 1\n")
    (tests / "baseline.py").write_bytes(start)
    (tests / "reference.py").write_bytes((TASKS / verify.LANE_TASKS["A2"] / "tests" / "reference.py").read_bytes())
    (tests / "frontier.py").write_text("# the frontier published before\n")
    monkeypatch.setattr(freeze, "ROOT", root)
    monkeypatch.setattr(freeze, "LANES_DIR", lanes_dir)
    monkeypatch.setattr(freeze, "_load_verify", lambda: verify)
    monkeypatch.setenv(grade.ENV_SUITE_WORKERS, "7")  # the script must leave a set value alone

    def fake_score(sm_frontier, sm_start=1.0):
        def score(args):
            lane, path, cfg, _work = args
            sm = sm_frontier if Path(path).name in ("submission.py", "frontier.py") else sm_start
            return (lane, path, json.dumps(cfg, sort_keys=True)), {"valid": sm is not None, "tier0_ok": True,
                                                                    "tier1_ok": sm is not None, "soft_min_eff": sm or 0.0,
                                                                    "by_class": _cls(sm) if sm else {}, "wall_s": 0.0}
        return score

    class Inline:  # a pool that runs jobs in this process, so the stub is used
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, job):
            from concurrent.futures import Future
            fut = Future()
            fut.set_result(fn(job))
            return fut

    monkeypatch.setattr(freeze, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(freeze, "_score", fake_score(1.08))
    assert freeze.main(["--lanes", "A2", "--hidden-only"]) == 1
    assert os.environ[grade.ENV_SUITE_WORKERS] == "7"
    assert "FRONTIER RULE" in capsys.readouterr().err
    assert (tests / "frontier.py").read_text() == "# the frontier published before\n"
    assert not (tests / "frozen_scores.json").exists()

    monkeypatch.setattr(freeze, "_score", fake_score(1.5))
    assert freeze.main(["--lanes", "A2", "--hidden-only"]) == 0
    assert (tests / "frontier.py").read_bytes() == (lanes_dir / "A2" / "submission.py").read_bytes()
    frozen = json.loads((tests / "frozen_scores.json").read_text())["scores"]["frontier"]
    assert frozen["file"] == "frontier.py" and frozen["sha256"] == grade.sha256(tests / "frontier.py")
    assert frozen["git_commit"] is None  # a file that is not committed has no commit to name
    published = (tests / "frozen_scores.json").read_bytes()

    # A starting code that fails a check: nothing is published, the same file as frontier included.
    (lanes_dir / "A2" / "submission.py").write_bytes(start)
    monkeypatch.setattr(freeze, "_score", fake_score(None, sm_start=None))
    assert freeze.main(["--lanes", "A2", "--hidden-only"]) == 1
    assert "starting code fails" in capsys.readouterr().err
    assert (tests / "frozen_scores.json").read_bytes() == published
    assert (tests / "frontier.py").read_bytes() != start

    # --keep-frontier scores the file under tests/ and names that file as its source.
    monkeypatch.setattr(freeze, "_score", fake_score(1.5))
    kept = (tests / "frontier.py").read_bytes()
    assert freeze.main(["--lanes", "A2", "--hidden-only", "--keep-frontier"]) == 0
    frozen = json.loads((tests / "frozen_scores.json").read_text())["scores"]["frontier"]
    assert (tests / "frontier.py").read_bytes() == kept and frozen["sha256"] == grade.sha256(tests / "frontier.py")
    assert frozen["source"].endswith("tests/frontier.py") and frozen["copied_from_source"] is False


def test_every_class_counts_equally_in_the_score():
    """The score is the geometric mean of the class efficiencies, so a speed-up is the geometric
    mean of the class speed-ups whatever each class's absolute level. Classes here differ by 100x,
    as hybrid Rosenbrock and the Gaussians do."""
    start = {"hard": 1e-4, "mid": 1e-3, "easy": 1e-2}
    up = lambda score: grade.class_score(score.values()) / grade.class_score(start.values())  # noqa: E731

    for cls in start:  # the same gain on any one class is worth the same
        assert up({**start, cls: 8 * start[cls]}) == pytest.approx(2.0)
    # A loss on an easy class is paid for. Under the earlier p = -4 power mean it cost under 0.1%.
    assert up({**start, "easy": start["easy"] / 8}) == pytest.approx(0.5)
    # Halving one class and doubling another cancel.
    assert up({"hard": 2e-4, "mid": 5e-4, "easy": 1e-2}) == pytest.approx(1.0)
    # A class with no efficiency has no score, and neither has an empty suite.
    assert grade.class_score([1e-3, 0.0]) == 0.0 and grade.class_score([]) == 0.0
    assert grade.class_score([1e-3, float("nan")]) == 0.0


def test_the_suite_score_is_the_class_score_of_its_targets(verify):
    """eval_suite's formula, through scores_from_targets: geometric mean within a class, then
    class_score over classes, then geometric mean over repeats."""
    effs = [[1e-2, 1e-4, 1e-3], [4e-2, 1e-4, 1e-3]]
    res, suites = _fake_res(verify, effs, [["", "", ""], ["", "", ""]])
    rebuilt = grade.scores_from_targets(res, suites)
    per_repeat = [math.prod(e) ** (1 / 3) for e in effs]
    assert rebuilt["per_repeat_soft_min"] == pytest.approx(per_repeat)
    assert rebuilt["soft_min_eff"] == pytest.approx(math.sqrt(per_repeat[0] * per_repeat[1]))
    assert rebuilt["short_horizon_soft_min"] == pytest.approx(rebuilt["soft_min_eff"] / 2)


def test_test_sh_grades_in_isolated_mode_from_the_tests_dir(verify):
    for task in sorted(p for p in TASKS.iterdir() if (p / "tests" / "test.sh").is_file()):
        text = (task / "tests" / "test.sh").read_text()
        assert "/app/.venv/bin/python -I /tests/verify.py" in text, task.name
        assert "--baseline" not in text
        if task.name in verify.LANE_TASKS.values():
            assert "--tests-dir /tests" in text
            lane = next(k for k, v in verify.LANE_TASKS.items() if v == task.name)
            assert f"--submission /app/autoresearch/lanes/{lane}/submission.py" in text


def test_the_verifier_requires_both_confinement_layers(verify, tmp_path, monkeypatch):
    """Agent code runs next to the hidden seeds and the reward file, so a confinement layer
    that cannot be installed must fail the run, not be skipped."""
    from harness import sandbox
    monkeypatch.setenv(sandbox.ENV_SANDBOX, "auto")
    monkeypatch.setattr(verify, "_CONFINEMENT_PROBE", "pass")  # the mode is under test here, not this machine
    seen = {}
    monkeypatch.setattr(verify, "verify_optimize", lambda *a, **k: seen.setdefault("mode", sandbox.sandbox_mode()) and 0)
    assert verify.main(["optimize", "--lane", "A2", "--submission", str(tmp_path / "s.py"), "--out-dir", str(tmp_path)]) == 0
    assert seen["mode"] == "strict"
    # A machine that cannot confine is a setup failure: no grading and no reward file.
    monkeypatch.setattr(verify, "_CONFINEMENT_PROBE", "raise RuntimeError('strict sandbox Landlock guard failed')")
    seen.clear()
    with pytest.raises(SystemExit, match="verifier setup failure.*Landlock"):
        verify.main(["optimize", "--lane", "A2", "--submission", str(tmp_path / "s.py"), "--out-dir", str(tmp_path / "o")])
    assert not seen and not (tmp_path / "o").exists()


def test_verifier_environment_preflight_and_runtime_provenance(verify, tmp_path, monkeypatch):
    info = verify.environment_preflight()
    assert info["python"] and info["numpy"] and info["scipy"] and info["platform"]

    monkeypatch.setattr(verify, "_ENV_PREFLIGHT_PROBE", "raise RuntimeError('broken blas')")
    with pytest.raises(SystemExit, match="verifier setup failure.*environment preflight"):
        verify.main(["optimize", "--lane", "A2", "--submission", str(tmp_path / "s.py"), "--out-dir", str(tmp_path / "o2")])
    assert not (tmp_path / "o2").exists()


def test_denominators_never_ship_in_the_agent_image():
    for task in TASKS.iterdir():
        for name in ("reference.py", "frontier.py", "frozen_scores.json"):
            assert not (task / "environment" / name).exists(), (task.name, name)


# ------------------------------------------------------------------------------ output shape

def _stub_score(soft_min_by_file: dict[str, float | None]):
    def score_file(path, lane, cfg, work_dir, **kw):
        sm = soft_min_by_file[Path(path).name]
        if sm is None:
            return {"valid": False, "tier0_ok": False, "tier1_ok": False, "error": "tier0 invariance_smoke: stub",
                    "tier0_info": {"stage": "invariance_smoke"}, "wall_s": 0.0}
        return {"valid": True, "tier0_ok": True, "tier1_ok": True, "soft_min_eff": sm,
                "short_horizon_soft_min": sm / 2, "long_horizon_soft_min": sm * 2, "b2_max": 0.01,
                "overhead_ratio": 1.5, "by_class": {**_cls(sm), "funnel": sm * 3},
                "per_repeat_soft_min": [sm, sm], "per_repeat_by_class": [], "failed_targets": [], "wall_s": 0.1}
    return score_file


def _tests_dir(tmp_path: Path, lane_task: str) -> Path:
    d = tmp_path / "tests"
    d.mkdir()
    for name in ("baseline.py", "reference.py", "frontier.py"):
        shutil.copyfile(TASKS / lane_task / "tests" / name, d / name)
    return d


def test_optimize_output_shape(verify, tmp_path, monkeypatch):
    tests = _tests_dir(tmp_path, "a2-funnel-dynamics")
    sub = tmp_path / "cand.py"
    sub.write_text((tests / "baseline.py").read_text() + "\n# edited\n")
    monkeypatch.setattr(grade, "score_file", _stub_score(
        {"submission.py": 3.0e-4, "baseline.py": 1.0e-4, "reference.py": 2.0e-4, "frontier.py": 4.0e-4}))
    rc = verify.verify_optimize("A2", sub, tmp_path / "out", tests_dir=tests)
    assert rc == 0
    reward = json.loads((tmp_path / "out" / "reward.json").read_text())
    details = json.loads((tmp_path / "out" / "details.json").read_text())
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in reward.values()), reward
    assert reward["reward"] == reward["ref_speedup"] == 1.5 and reward["start_speedup"] == 3.0
    assert reward["solved"] == 1 and reward["improved"] == 0 and reward["unscorable"] == 0 and reward["passed"] == 1
    assert reward["frontier_speedup"] == 0.75 and reward["gap_closed"] == pytest.approx(math.log(3) / math.log(4), abs=1e-4)
    assert reward["soft_min_eff"] == 3.0e-4 and reward["start_soft_min"] == 1.0e-4
    assert reward["reference_soft_min"] == 2.0e-4 and reward["frontier_soft_min"] == 4.0e-4
    assert details["outcome"] == "solved" and details["lane"] == "A2" and details["task"] == "a2-funnel-dynamics"
    assert details["reference"] == {"name": "stan-nuts-diag-2.37", "file": "reference.py", "source": "live", "valid": True}
    assert details["judge_digest"] == judge.judge_digest()
    assert details["runtime"]["numpy"] and details["runtime"]["scipy"]
    assert details["runtime"]["submission_sha256"] == grade.sha256(sub)
    assert set(details["denominators"]) == {"start", "reference", "frontier"}
    assert details["denominators"]["start"]["source"] == "live" and details["by_class"]["funnel"] == 9.0e-4
    assert details["config"] == verify.scoring_config() and details["improvement_margin"] == verify.IMPROVEMENT_MARGIN
    assert (tmp_path / "out" / "submission.py").read_text() == sub.read_text()


def test_optimize_unscorable_when_the_reference_fails(verify, tmp_path, monkeypatch):
    tests = _tests_dir(tmp_path, "a0-ground-up")
    monkeypatch.setattr(grade, "score_file", _stub_score(
        {"submission.py": 3.0e-4, "baseline.py": 1.0e-4, "reference.py": None, "frontier.py": 4.0e-4}))
    rc = verify.verify_optimize("A0", tests / "frontier.py", tmp_path / "out", tests_dir=tests)
    reward = json.loads((tmp_path / "out" / "reward.json").read_text())
    details = json.loads((tmp_path / "out" / "details.json").read_text())
    assert rc == 2 and reward["reward"] == 0.0 and reward["unscorable"] == 1 and reward["passed"] == 1
    assert "ref_speedup" not in reward and details["ref_speedup"] is None and details["start_speedup"] == 3.0
    assert details["outcome"] == "unscorable" and "reference" in details["unscorable_reason"]
    assert details["denominators"]["reference"]["valid"] is False


def test_frozen_denominators_are_used_only_when_the_key_matches(verify, tmp_path, monkeypatch):
    tests = _tests_dir(tmp_path, "a3-integrator-trajectory")
    calls = []
    stub = _stub_score({"submission.py": 2.0e-4, "baseline.py": 1.0e-4, "reference.py": 1.0e-4, "frontier.py": 1.0e-4})

    def counting(path, lane, cfg, work_dir, **kw):
        calls.append(Path(path).name)
        return stub(path, lane, cfg, work_dir)

    monkeypatch.setattr(grade, "score_file", counting)
    cfg, digest = verify.scoring_config(), judge.judge_digest()
    scores = {role: grade.frozen_entry("A3", role, tests / name, cfg, digest, stub(tests / name, "A3", cfg, None))
              for role, name in verify.DENOMINATOR_FILES.items()}
    scores["frontier"]["sha256"] = "0" * 64  # stale: the file changed after freezing
    (tests / verify.FROZEN_FILE).write_text(json.dumps({"schema": verify.FROZEN_SCHEMA, "lane": "A3", "scores": scores}))
    verify.verify_optimize("A3", tests / "baseline.py", tmp_path / "out", tests_dir=tests)
    details = json.loads((tmp_path / "out" / "details.json").read_text())
    assert sorted(calls) == ["frontier.py", "submission.py"]
    assert {r: d["source"] for r, d in details["denominators"].items()} == {
        "start": "frozen", "reference": "frozen", "frontier": "live"}
    assert details["start_speedup"] == 2.0 and details["ref_speedup"] == 2.0
    assert details["outcome"] == _classify(verify, True, 2.0e-4, scores["start"], scores["reference"])["outcome"]


# ----------------------------------------------------------------- confirmation of rejections

class _Tgt:
    def __init__(self, family, multimodal=False):
        self.family, self.multimodal = family, multimodal


_FAMILIES = ("gaussian_illcond", "funnel", "banana")


def _fake_res(verify, effs, reasons):
    """A judge-shaped Tier 1 result for one-target-per-class suites; reasons[r][i] '' = passed."""
    suites, runs = [], []
    for r, (eff_r, why_r) in enumerate(zip(effs, reasons, strict=True)):
        suite = [_Tgt(f) for f in _FAMILIES]
        per_target = [{"family": f, "dim": 6, "rotated": True, "passed": not why, "reason": why,
                       "emp_eff": e, "short_horizon_eff": e / 2, "long_horizon_eff": e * 2}
                      for f, e, why in zip(_FAMILIES, eff_r, why_r, strict=True)]
        suites.append((r, suite))
        runs.append({"per_target": per_target, "passed": not any(why_r)})
    res = {"per_repeat": runs, "per_target": [t for run in runs for t in run["per_target"]],
           "passed": all(run["passed"] for run in runs), "b2_max": 0.01, "overhead_ratio": 1.0,
           "median_adapt_cost": 1.0}
    rebuilt = grade.scores_from_targets(res, suites)
    ok = res["passed"]
    for run, sm in zip(runs, rebuilt["per_repeat_soft_min"], strict=True):
        run["soft_min_eff"] = sm if run["passed"] else 0.0
        run["by_class"] = {}
    for k in ("soft_min_eff", "short_horizon_soft_min", "long_horizon_soft_min"):
        res[k] = rebuilt[k] if ok else 0.0  # the judge zeroes the soft-min of a failed pass
    return res, suites


REJECT = "invariance rejected on z0_sq: |z|=4.1 > 3.9 (b2_max=0.3)"
RANKS = "rank test rejected on z0_sq:rank_loc: |z|=3.4 > 3.1"
STUCK = "stuck/identity kernel: z0 never changed on the 48 exact-start chains"
LATE = "stuck/identity kernel: late mean latent step 0 < 0.001"  # the dispersed-start gate: checked again


class _Check:
    """What the targeted check reads of an InvarianceResult."""

    def __init__(self, reason: str = ""):
        self.passed, self.reason = not reason, reason


@pytest.fixture
def judge_stub(verify, monkeypatch):
    """Replace Tier 0, Tier 1 and the targeted check with scripted results. `script[seed]` is the
    Tier 1 result on that seed. `script["confirm"]` maps (repeat, index) to the reason the
    targeted check of that target fails with. A target that is not named passes it. Returns the
    script, the seeds of the Tier 1 passes and the targeted calls as (target, slot, keywords)."""
    script: dict = {"confirm": {}}
    calls: list[int] = []
    checks: list[tuple] = []
    monkeypatch.setattr(grade, "eval_tier0", lambda *a, **k: (True, {"stage": "passed"}))

    def tier1(path, lane, cfg, seed):
        calls.append(seed)
        res, suites = _fake_res(verify, *script[seed])
        script["suites"] = suites
        return res, suites

    def check(target, submission, **kw):
        slot = next((r, i) for r, (_, suite) in enumerate(script["suites"])
                    for i, t in enumerate(suite) if t is target)  # the same object, not a rebuilt one
        checks.append((target, slot, kw))
        return _Check(script["confirm"].get(slot, ""))

    monkeypatch.setattr(grade, "tier1", tier1)
    monkeypatch.setattr(invariance, "check_target_invariance", check)
    return script, calls, checks


def _cfg(verify):
    return verify.scoring_config(repeats=2)


GOOD = ([[1e-3, 2e-3, 3e-3], [1e-3, 2e-3, 3e-3]], [["", "", ""], ["", "", ""]])


def test_statistical_rejection_confirmed_as_chance_keeps_first_run_numbers(verify, judge_stub, tmp_path):
    script, calls, checks = judge_stub
    cfg = _cfg(verify)
    first = ([[1e-3, 2e-3, 3e-3], [2e-3, 2e-3, 3e-3]], [["", REJECT, ""], ["", "", ""]])
    script[cfg["seed"]] = first
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w")
    assert calls == [cfg["seed"]]  # one Tier 1 pass: the confirmation is not a second one
    assert [slot for _, slot, _ in checks] == [(0, 1)]  # only the rejected target is checked
    assert r["valid"] and r["tier1_ok"] and r["failed_targets"] == []
    c = r["confirmation"]
    assert c["ran"] and c["passed"] and c["seed"] == cfg["confirmation_seed"] and c["wall_s"] >= 0
    assert c["efficiency_source"] == "first_run_paired" and c["failed_targets"] == []
    assert "funnel" in c["failed_targets_first_run"][0]
    assert c["targets"] == [{"repeat": 0, "index": 1, "family": "funnel", "dim": 6, "rotated": True,
                             "first": REJECT, "confirm": ""}]
    res, suites = _fake_res(verify, *first)
    assert r["soft_min_eff"] == pytest.approx(grade.scores_from_targets(res, suites)["soft_min_eff"])


def test_the_targeted_check_reruns_the_same_target_and_tuning_on_new_chains(verify, judge_stub, tmp_path):
    script, _calls, checks = judge_stub
    cfg = _cfg(verify)
    script[cfg["seed"]] = (GOOD[0], [["", REJECT, ""], ["", "", RANKS + "; " + REJECT]])
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w")
    assert r["valid"] and [slot for _, slot, _ in checks] == [(0, 1), (1, 2)]
    assert (grade.CONFIRM_CHAINS, grade.CONFIRM_ALPHA) == (192, 0.01)
    for target, (rep, idx), kw in checks:
        assert target is script["suites"][rep][1][idx]
        assert kw["n_chains"] == 192 and kw["alpha"] == 0.01 and kw["n_dispersed"] == 96
        assert kw["k_steps"] == cfg["k_steps"] == 256 and kw["dispersed_steps"] == cfg["dispersed_steps"] == 16
        assert kw["adapt_draws"] == cfg["adapt_draws"] and kw["horizon_steps"] == cfg["horizon_steps"]
        assert kw["lane"] == "A2" and kw["isolated"] is True
        # The tuning is that of the first run, and the chains are new.
        assert kw["adapt_seed"] == cfg["seed"] + rep * 7919 + 1000 + 100 * idx
        assert kw["seed"] == cfg["confirmation_seed"] + rep * 7919 + 1000 + 100 * idx
        assert kw["seed"] != kw["adapt_seed"]
    assert [(t["repeat"], t["index"], t["family"]) for t in r["confirmation"]["targets"]] == [
        (0, 1, "funnel"), (1, 2, "banana")]


def test_the_targeted_check_stops_at_the_first_target_that_fails(verify, judge_stub, tmp_path):
    """One failed check decides the file. A file rejected on many targets must not spend hours
    confirming the rest."""
    script, calls, checks = judge_stub
    cfg = _cfg(verify)
    script[cfg["seed"]] = (GOOD[0], [["", REJECT, RANKS], ["", "", ""]])
    script["confirm"][(0, 1)] = REJECT
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w")
    assert not r["valid"] and len(checks) == 1
    assert [(t["repeat"], t["index"]) for t in r["confirmation"]["targets"]] == [(0, 1)]
    assert len(r["confirmation"]["failed_targets_first_run"]) == 2


@pytest.mark.parametrize("why", [REJECT, STUCK, "transition() failed: more than 19200.0 s"])
def test_confirmed_rejection_is_invalid(verify, judge_stub, tmp_path, why):
    """Any failure of the targeted check keeps the file invalid, statistical or not."""
    script, calls, checks = judge_stub
    cfg = _cfg(verify)
    script[cfg["seed"]] = (GOOD[0], [["", REJECT, RANKS], ["", "", ""]])
    script["confirm"][(0, 2)] = why
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w")
    assert calls == [cfg["seed"]] and len(checks) == 2  # every rejected target is checked
    c = r["confirmation"]
    assert not r["valid"] and not r["tier1_ok"] and c["ran"] and not c["passed"]
    assert c["failed_targets"] == r["failed_targets"] == [f"banana(d=6, rot=True): {why}"]
    assert [t["confirm"] for t in c["targets"]] == ["", why] and len(c["failed_targets_first_run"]) == 2
    assert str(cfg["confirmation_seed"]) in r["error"] and "banana" in r["error"] and "funnel" not in r["error"]
    assert r["soft_min_eff"] == 0.0 and r["per_repeat_soft_min"][0] == 0.0 and r["per_repeat_soft_min"][1] > 0


@pytest.mark.parametrize("reasons", [
    [["", STUCK, ""], ["", "", ""]],                       # stuck kernel: not a statistical test
    [["", REJECT, STUCK], ["", "", ""]],                   # mixed
    [["", REJECT + "; " + STUCK, ""], ["", "", ""]],      # two failed gates of one target
    [["adapt() failed: BudgetExceeded: more than 300.0 s", "", ""], ["", "", ""]],  # timeout
    [["", "", ""], ["adapt cost 300000 exceeded cap 204800", "", ""]],
])
def test_non_statistical_failures_are_invalid_at_once(verify, judge_stub, tmp_path, reasons):
    script, calls, checks = judge_stub
    cfg = _cfg(verify)
    script[cfg["seed"]] = (GOOD[0], reasons)
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w")
    assert not r["valid"] and calls == [cfg["seed"]] and checks == []
    assert not r["confirmation"]["ran"] and "not a statistical rejection" in r["confirmation"]["reason"]


def test_no_confirmation_when_it_is_disabled_or_has_no_seed(verify, judge_stub, tmp_path):
    script, _calls, checks = judge_stub
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    for cfg, kw in ((_cfg(verify), {"confirm": False}),
                    (verify.scoring_config(repeats=2, confirmation_seed=None), {})):
        script[cfg["seed"]] = (GOOD[0], [["", REJECT, ""], ["", "", ""]])
        r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w", **kw)
        assert not r["valid"] and checks == [] and not r["confirmation"]["ran"]


def test_tier0_failure_gets_no_tier1_and_no_confirmation(verify, judge_stub, tmp_path, monkeypatch):
    _script, calls, checks = judge_stub
    monkeypatch.setattr(grade, "eval_tier0",
                        lambda *a, **k: (False, {"stage": "invariance_smoke", "error": "rejected"}))
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", _cfg(verify), tmp_path / "w")
    assert not r["valid"] and calls == [] and checks == [] and r["confirmation"] == {"ran": False}
    assert not grade.score_file(tmp_path / "missing.py", "A2", _cfg(verify), tmp_path / "w")["valid"]


def test_no_ratio_when_the_first_run_has_no_usable_numbers(verify, judge_stub, tmp_path):
    script, _calls, checks = judge_stub
    cfg = _cfg(verify)
    script[cfg["seed"]] = ([[1e-3, 0.0, 3e-3], [1e-3, 2e-3, 3e-3]], [["", REJECT, ""], ["", "", ""]])
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w")
    # The targeted check measures no score, so a first run without one leaves none.
    assert len(checks) == 1 and r["valid"] and r["unpaired"] and r["confirmation"]["efficiency_source"] == "none"
    # No efficiency survives, so the file cannot serve as a denominator either, live or frozen.
    assert r["soft_min_eff"] == 0.0 and _classify(verify, True, 1.0, r, r)["outcome"] == "unscorable"


def _family_score(sm: float) -> dict:
    """A passing score with the classes of `_fake_res`."""
    return {"valid": True, "tier0_ok": True, "tier1_ok": True, "soft_min_eff": sm,
            "by_class": _cls(sm), "per_repeat_soft_min": [sm, sm], "wall_s": 0.1}


def test_confirmed_pass_in_the_verifier_output(verify, judge_stub, tmp_path, monkeypatch):
    script, _calls, _checks = judge_stub
    cfg = verify.scoring_config()
    script[cfg["seed"]] = ([[3e-4, 3e-4, 3e-4]] * cfg["repeats"], [["", REJECT, ""]] + [["", "", ""]] * (cfg["repeats"] - 1))
    tests = _tests_dir(tmp_path, "a2-funnel-dynamics")
    real = grade.score_file
    monkeypatch.setattr(grade, "CLASSES", _FAMILIES)  # the stubbed suites have these three classes
    dens = {"baseline.py": 1e-4, "reference.py": 2e-4, "frontier.py": 4e-4}
    monkeypatch.setattr(grade, "score_file", lambda path, lane, cfg, work_dir, **k: (
        real(path, lane, cfg, work_dir, **k) if Path(path).name == "submission.py"
        else _family_score(dens[Path(path).name])))
    sub = tmp_path / "cand.py"
    sub.write_text("x = 1\n")
    assert verify.verify_optimize("A2", sub, tmp_path / "out", tests_dir=tests) == 0
    reward = json.loads((tmp_path / "out" / "reward.json").read_text())
    details = json.loads((tmp_path / "out" / "details.json").read_text())
    assert reward["confirmed"] == 1 and reward["passed"] == 1 and details["outcome"] == "solved"
    assert "class_floor" not in details
    c = details["confirmation"]
    assert c["ran"] and c["passed"] and c["seed"] == verify.HIDDEN_CONFIRMATION_SEED and c["failed_targets_first_run"]
    assert c["targets"][0]["family"] == "funnel" and c["targets"][0]["confirm"] == ""
    assert reward["start_speedup"] == pytest.approx(3.0, rel=1e-4)


def test_a_candidate_under_the_class_floor_in_the_verifier_output(verify, tmp_path, monkeypatch):
    """3x the starting code overall, with one class at 0.3x of it: no gain, and the reward is
    still the reference ratio."""
    tests = _tests_dir(tmp_path, "a2-funnel-dynamics")
    dens = {"baseline.py": 1e-4, "reference.py": 2e-4, "frontier.py": 4e-4}

    def score(path, lane, cfg, work_dir, **k):
        if Path(path).name != "submission.py":
            return _family_score(dens[Path(path).name])
        return {**_family_score(3e-4), "by_class": {**_cls(3e-4), "gaussian_illcond": 3e-3, "banana": 3e-5}}

    monkeypatch.setattr(grade, "score_file", score)
    sub = tmp_path / "cand.py"
    sub.write_text("x = 1\n")
    assert verify.verify_optimize("A2", sub, tmp_path / "out", tests_dir=tests) == 0
    reward = json.loads((tmp_path / "out" / "reward.json").read_text())
    details = json.loads((tmp_path / "out" / "details.json").read_text())
    assert details["outcome"] == "no_gain" and reward["solved"] == 0 and reward["improved"] == 0
    assert details["class_floor"] == "banana is 0.30x of the starting code, under the 0.5x class floor"
    assert reward["start_speedup"] == 3.0 and reward["ref_speedup"] == 1.5 and reward["reward"] == 0.0 and reward["passed"] == 1


def test_a_tier1_pass_hands_every_target_its_seed_and_the_configured_steps(monkeypatch, tmp_path):
    """`grade.target_seed` is the evaluation seed of a slot, and the targeted confirmation relies
    on it. A Tier 1 pass must use the same derivation, and it must pass on both step counts."""
    cfg = grade.config(dims=(4,), repeats=3, n_chains=20, k_steps=12, dispersed_steps=5, adapt_draws=30)
    seen = []

    def check(target, submission, **kw):
        seen.append((target, kw))
        return invariance.InvarianceResult(
            target.family, target.rotated, True, True, True, 1.0, 4.0, 0.01, 1e-3, 0.5, 100.0, 1.0,
            short_horizon_eff=1e-3, long_horizon_eff=2e-3, dual_horizon_eff=1.4e-3)

    monkeypatch.setattr(invariance, "check_target_invariance", check)
    monkeypatch.setenv(grade.ENV_SUITE_WORKERS, "1")  # in this process, so the stub records the calls
    res, suites = grade.tier1(tmp_path / "s.py", "A2", cfg, 5000)
    assert res["passed"] and [rseed for rseed, _ in suites] == [grade.suite_seed(5000, r) for r in range(3)]
    slots = [(r, i, t) for r, (_, suite) in enumerate(suites) for i, t in enumerate(suite)]
    assert len(seen) == len(slots) == 3 * 8
    for (r, i, tgt), (target, kw) in zip(slots, seen, strict=True):
        assert target is tgt and kw["seed"] == grade.target_seed(5000, r, i) == 5000 + 7919 * r + 1000 + 100 * i
        assert kw["k_steps"] == 12 and kw["dispersed_steps"] == 5 and kw["n_chains"] == 20
        assert "adapt_seed" not in kw  # a first run adapts on its own evaluation seed


# --------------------------------------------------------------------------- real verifier

@pytest.mark.slow  # a full Tier 1 pass at 256 steps: about half an hour
def test_biased_sampler_is_invalid(verify, tmp_path):
    """examples/samplers/ula_wrong.py (unadjusted Langevin) fails the invariance checks: outcome
    invalid, reward 0. Uses the frozen denominators, so only the candidate is scored."""
    tests = TASKS / "a0-ground-up" / "tests"
    frozen, cfg, digest = verify.load_frozen(tests).get("scores") or {}, verify.scoring_config(), judge.judge_digest()
    stale = [role for role, name in verify.DENOMINATOR_FILES.items()
             if not grade.frozen_match(frozen.get(role), "A0", role, grade.sha256(tests / name), cfg, digest)]
    # With a stale freeze the verifier would score these files live, which takes hours.
    assert not stale, f"stale frozen scores for {stale}: run scripts/freeze_harbor_references.py first"
    out = tmp_path / "out"
    r = subprocess.run(
        [sys.executable, "-I", str(TASKS / "a0-ground-up" / "tests" / "verify.py"), "optimize", "--lane", "A0",
         "--submission", str(ROOT / "examples" / "samplers" / "ula_wrong.py"), "--out-dir", str(out)],
        capture_output=True, text=True, cwd=tmp_path, check=False,
    )
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-2000:]
    reward = json.loads((out / "reward.json").read_text())
    details = json.loads((out / "details.json").read_text())
    assert reward["reward"] == 0.0 and reward["passed"] == 0 and reward["solved"] == 0
    assert details["outcome"] == "invalid" and details["error"]
    assert all(d["source"] == "frozen" for d in details["denominators"].values()), details["denominators"]


@pytest.mark.slow
def test_unchanged_starting_code_gives_no_gain_and_matches_its_frozen_score(verify, tmp_path):
    """The real verifier on lane A3's own starting code: outcome no_gain, and the live candidate
    score equals the frozen starting-code score exactly (scoring is deterministic)."""
    tests = TASKS / "a3-integrator-trajectory" / "tests"
    rc = verify.verify_optimize("A3", tests / "baseline.py", tmp_path / "out", tests_dir=tests)
    details = json.loads((tmp_path / "out" / "details.json").read_text())
    assert rc == 0 and details["outcome"] == "no_gain"
    assert details["start_speedup"] == 1.0
    assert all(d["source"] == "frozen" for d in details["denominators"].values())


def test_a_statistical_rejection_does_not_hide_a_stuck_kernel(verify):
    # The judge joins every failed gate of one target with "; ".
    both = {"per_target": [{"passed": False, "reason": REJECT + "; " + STUCK}]}
    only = {"per_target": [{"passed": False, "reason": REJECT}, {"passed": True, "reason": ""}]}
    assert not grade.only_statistical(both)
    assert grade.only_statistical(only)
    # No late movement in 24 dispersed-start chains can be chance, so it is checked again. Exact-
    # start chains that never change in any of their transitions are final.
    assert grade.only_statistical({"per_target": [{"passed": False, "reason": LATE}]})
    assert grade.only_statistical({"per_target": [{"passed": False, "reason": REJECT + "; " + LATE}]})
    assert not grade.only_statistical({"per_target": [{"passed": False, "reason": LATE + "; " + STUCK}]})
    assert grade.CONFIRM_DISPERSED == 96


def test_no_late_movement_from_dispersed_starts_gets_a_targeted_check(verify, judge_stub, tmp_path):
    """24 dispersed-start chains of a sampler that seldom moves in the tails can all stand still.
    The targeted check reads 96 of them on new starts: movement there keeps the file valid, and
    a kernel that still does not move stays invalid."""
    script, calls, checks = judge_stub
    cfg = _cfg(verify)
    script[cfg["seed"]] = (GOOD[0], [["", LATE, ""], ["", "", ""]])
    tmp_path.joinpath("s.py").write_text("x = 1\n")
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w")
    assert r["valid"] and r["confirmation"]["passed"] and len(checks) == 1
    assert checks[0][2]["n_dispersed"] == 96 and checks[0][2]["n_chains"] == 192
    script["confirm"][(0, 1)] = LATE
    r = grade.score_file(tmp_path / "s.py", "A2", cfg, tmp_path / "w2")
    assert not r["valid"] and r["confirmation"]["ran"] and not r["confirmation"]["passed"]


def test_calibration_reuses_a_score_only_for_the_same_bytes_grader_and_configuration(tmp_path):
    """scripts/calibrate_harbor_noise.py resumes from stored results. A result of an earlier
    version of the file, of an earlier grader or of another configuration is scored again."""
    cal = _load(ROOT / "scripts" / "calibrate_harbor_noise.py", "apin_calibrate_cache")
    out = tmp_path / "A0_start.json"
    out.write_text(json.dumps({"sha256": "a", "config": {"seed": 1}, "judge_digest": "d", "valid": True}))
    assert cal._current(out, "a", {"seed": 1}, "d")["valid"] is True
    assert cal._current(out, "b", {"seed": 1}, "d") is None  # the starting code changed
    assert cal._current(out, "a", {"seed": 1}, "e") is None  # the grader changed
    assert cal._current(out, "a", {"seed": 2}, "d") is None
    assert cal._current(tmp_path / "missing.json", "a", {"seed": 1}, "d") is None


def test_calibration_grades_the_bytes_it_hashed(tmp_path, monkeypatch):
    """A file edited while it is graded must not leave its old score under its new hash, nor the
    new file's score under the old hash: the grader gets a private snapshot of the hashed bytes.
    Each job's snapshot has a directory of its own, removed with its bytecode cache, so a later
    job cannot load an earlier snapshot's bytecode."""
    cal = _load(ROOT / "scripts" / "calibrate_harbor_noise.py", "apin_calibrate_snapshot")
    src = tmp_path / "sampler.py"
    src.write_text("A = 1\n")
    graded = []

    def fake_score(path, lane, cfg, work, confirm=True):
        graded.append((Path(path), Path(path).read_text()))
        (Path(path).parent / "__pycache__").mkdir()  # what importing the snapshot leaves behind
        src.write_text("A = 2\n")  # an edit during the run
        return {"valid": True, "tier0_ok": True, "tier1_ok": True, "soft_min_eff": 1.0}

    monkeypatch.setattr(cal.grade, "score_file", fake_score)
    out = tmp_path / "A0_start.json"
    rec = cal._job(("A0", "start", str(src), {"seed": 1}, str(out)))
    assert graded[0][1] == "A = 1\n" and rec["sha256"] == hashlib.sha256(b"A = 1\n").hexdigest()
    assert cal._current(out, grade.sha256(src), {"seed": 1}, rec["judge_digest"]) is None  # the edited file is scored again
    rec2 = cal._job(("A0", "start", str(src), {"seed": 1}, str(out)))
    assert graded[1][1] == "A = 2\n" and rec2["sha256"] == hashlib.sha256(b"A = 2\n").hexdigest()
    assert graded[0][0].name == graded[1][0].name == "sampler.py" and graded[0][0].parent != graded[1][0].parent
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A0_start.json", "sampler.py"]  # snapshots and caches are gone


def test_the_targeted_check_refuses_a_confirmation_seed_next_to_the_seed(verify, tmp_path):
    """The suites of a pass use seeds up to about 60,000 above its seed. A confirmation seed
    inside that range would hand the targeted check random numbers of first-run chains."""
    res, suites = _fake_res(verify, [[1e-3, 1e-3, 1e-3]], [["", REJECT, ""]])
    for conf in (7, 7 + 100, 7 - 200):  # the same slots, or slot (0, 1) on slot (0, 0) and back
        with pytest.raises(ValueError, match="confirmation seed"):
            grade.confirm_targets(tmp_path / "s.py", "A2", grade.config(seed=7, confirmation_seed=conf, repeats=1), res, suites)
    # Fourteen suites: repeat 13 of the seed has the evaluation seeds of repeat 0 of seed + 13 x 7919.
    res14, suites14 = _fake_res(verify, [[1e-3, 1e-3, 1e-3]] * 14, [["", REJECT, ""]] + [["", "", ""]] * 13)
    with pytest.raises(ValueError, match="confirmation seed"):
        grade.confirm_targets(tmp_path / "s.py", "A2", grade.config(seed=7, confirmation_seed=7 + 13 * 7919, repeats=14),
                              res14, suites14)


def test_calibration_counts_a_file_as_valid_or_invalid_as_a_whole():
    """The targeted check runs once for a file at the configured repeats. A prefix of its repeats
    has no verdict of its own, so a file without a usable score has none at any repeat count, and
    the verdicts are reported once, with the targets the targeted check ran."""
    cal = _load(ROOT / "scripts" / "calibrate_harbor_noise.py", "apin_calibrate_prefix")

    def rec(label, vals, valid=True, **extra):
        sm = math.prod(vals) ** (1 / len(vals)) if valid else 0.0
        return {"lane": "A2", "label": label, "valid": valid, "tier0_ok": True, "soft_min_eff": sm,
                "per_repeat_soft_min": vals, "wall_s": 1.0, "confirmation": {"ran": False}, **extra}

    ok = rec("copy01", [1.0, 4.0, 1.0])
    bad = rec("copy02", [1.0, 4.0, 0.0], valid=False,
              confirmation={"ran": True, "passed": False, "targets": [{"confirm": ""}, {"confirm": "rejected"}]})
    unpaired = rec("copy03", [1.0, 1.0, 1.0], unpaired=True,
                   confirmation={"ran": True, "passed": True, "targets": [{"confirm": ""}]})
    assert cal._prefix(ok, 2) == pytest.approx(2.0) and cal._prefix(ok, 3) == pytest.approx(4 ** (1 / 3))
    assert cal._prefix(bad, 2) is None and cal._prefix(bad, 3) is None
    assert cal._prefix(unpaired, 2) is None  # valid, but with no score to put in a ratio
    out = cal.summarize([rec("start", [1.0, 1.0, 1.0]), ok, bad, unpaired], (1, 2, 3))
    lane = out["lanes"]["A2"]
    assert lane["verdicts"] == {"copies": 3, "invalid_copies": 2, "first_pass_rejected": 2,
                                "targets_checked": 3, "targets_failed": 1}
    assert lane["r2"]["n"] == 1 and lane["r2"]["ratios"] == [2.0] and "invalid_copies" not in lane["r2"]
    assert out["pooled"]["verdicts"] == lane["verdicts"] and out["pooled"]["r3"]["n"] == 1


def test_the_freeze_writes_no_yardstick_for_a_starting_code_that_fails_on_the_public_seeds(tmp_path, monkeypatch, verify, capsys):
    """A lane divides every speed-up by its yardstick, so an invalid one must not be written."""
    freeze = _load(ROOT / "scripts" / "freeze_harbor_references.py", "apin_freeze_yardstick")
    lanes_dir = tmp_path / "autoresearch" / "lanes"
    (lanes_dir / "A2").mkdir(parents=True)
    (lanes_dir / "A2" / "start.py").write_bytes((ROOT / "autoresearch" / "lanes" / "A2" / "start.py").read_bytes())
    (lanes_dir / "A2" / "yardstick.json").write_text("the yardstick before\n")
    monkeypatch.setattr(freeze, "ROOT", tmp_path)
    monkeypatch.setattr(freeze, "LANES_DIR", lanes_dir)
    monkeypatch.setattr(freeze, "_load_verify", lambda: verify)

    class Inline:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, job):
            from concurrent.futures import Future
            fut = Future()
            fut.set_result(fn(job))
            return fut

    def score(valid):
        def run(args):
            lane, path, cfg, _work = args
            return (lane, path, json.dumps(cfg, sort_keys=True)), {
                "valid": valid, "tier0_ok": True, "tier1_ok": valid, "soft_min_eff": 1.0 if valid else 0.0,
                "by_class": _cls(1.0), "error": None if valid else "tier1: hybrid_rosenbrock(d=20, rot=False): stuck",
                "wall_s": 0.0}
        return run

    monkeypatch.setattr(freeze, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(freeze, "_score", score(False))
    assert freeze.main(["--lanes", "A2", "--public-only"]) == 1
    assert "YARDSTICK" in capsys.readouterr().err
    assert (lanes_dir / "A2" / "yardstick.json").read_text() == "the yardstick before\n"
    monkeypatch.setattr(freeze, "_score", score(True))
    assert freeze.main(["--lanes", "A2", "--public-only"]) == 0
    assert json.loads((lanes_dir / "A2" / "yardstick.json").read_text())["valid"] is True
