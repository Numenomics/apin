#!/usr/bin/env python3
"""Harbor verifier for the apin agent benchmark (v2): the official v2 evaluation on a hidden panel.

harbor/verify.py is the single source. scripts/sync_harbor_tests.py copies it verbatim to every
harbor/tasks/*/tests/verify.py. It writes Harbor-standard reward.txt, reward.json (numbers only)
and details.json to /logs/verifier (or --out-dir).

The candidate (one lane file: O `approximate`, C1 `adapt_metric`, C2 `init_kernel` +
`transition`, C3 transport) runs the gated v2 evaluation (harness/v2_eval.py) on the release's
panel (harness/real_gate.py::official_panel) at a hidden panel seed: every required model in
confined workers against its reference posterior, fresh-data SBC (harness/v2_sbc.py) and, on C2,
the exact-draw invariance gate (harness/v2_lanes.py). Its paired ESS_eff-per-cost speed-up is then
computed against three denominators scored the same way (v2_eval.compare_paired_reports):

    start      tests/baseline.py   the lane's starting code (autoresearch/lanes/<lane>/start.py)
    reference  tests/reference.py  the Stan 2.37 NUTS reference of the lane (the starting code)
    frontier   tests/frontier.py   the lane's verified frontier at freeze time (start.py if none)

A denominator comes from tests/frozen_scores.json when its frozen key (lane, release fingerprint
of the hidden panel (harness/v2_fingerprint.py), panel and file SHA-256) matches, else it is
scored live. A file byte-identical to an earlier role reuses that role's report.

    reward = start_speedup   the raw paired speed-up over the starting code, when the comparison
                             passed and is promotable (SBC, the C2 gate and the baseline bind)
    reward = 0.0             invalid, failed_bias, sbc_failed, unproven, and every floor
                             violation (a required model under 0.5x the starting code:
                             outcome "no_gain", with raw_speedup and the reason kept)

Claim wording: a candidate "passed the 0.1-SD bench gate at this budget" on a model, never more.

Isolation: the candidate file is the only input taken from the agent. It is copied into a private
temporary directory before scoring. The harness is imported from the image (/app), Stan models
load from the image's prebuilt libraries ($APIN_PREBUILT_DIR; harness/stan_library.py::library),
and the denominator files and frozen scores come from the tests directory, which Harbor uploads
only to the verifier container. Run it with `python -I` (tests/test.sh does) so no Python
environment variable or working-directory module can change what is imported. The verifier needs
no network.

A machine that cannot measure (no confinement, a missing prebuilt library, data or reference)
exits without writing a reward: Harbor records an error, not a result.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _find_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "harness" / "v2_eval.py").is_file():
            return parent
    if Path("/app/harness/v2_eval.py").is_file():
        return Path("/app")
    return Path.cwd()


ROOT = _find_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import real_gate, sandbox, v2_eval  # noqa: E402

# The hidden panel seed, rotated every release (63 random bits, `secrets.randbits(63)`). It is
# public once its release ships (it is in this file). During a run the agent cannot read it:
# tests/ reaches only the verifier container, after the agent phase, and this file never enters
# the agent image. It must differ from the public seed in autoresearch/real_gate.json.
# Retired (v1 grader): 88421077, 39389868, 72432996, 56366387930497478340236990709909070363.
HIDDEN_PANEL_SEED = 8225682811629973711

# Lane -> Harbor task directory. Must agree with scripts/sync_harbor_tests.py::TASKS.
LANE_TASKS = {
    "O": "o-open-inference",
    "C1": "c1-warmup-preconditioning",
    "C2": "c2-transition-kernel",
    "C3": "c3-nonlinear-transport",
}
# Denominator role -> file in the task's tests directory.
DENOMINATOR_FILES = {"start": "baseline.py", "reference": "reference.py", "frontier": "frontier.py"}
FROZEN_FILE = "frozen_scores.json"
FROZEN_SCHEMA = "v2-harbor-frozen-1"
PROMOTION_BAR = v2_eval.PROMOTION_BAR

OUTCOMES = ("invalid", "failed_bias", "sbc_failed", "unproven", "unscorable", "no_gain", "improved", "solved")
# A v2 report or comparison outcome that is no pass -> the Harbor outcome (reward 0.0).
_FAILED = {"invalid": "invalid", "kernel_failed": "invalid", "failed_bias": "failed_bias",
           "sbc_failed": "sbc_failed", "unproven": "unproven", "diagnostic_only": "unproven"}


def hidden_panel(*, models: list[str] | None = None, reps: int | None = None,
                 sbc_datasets_per_family: int | None = None, panel_seed: int | None = None):
    """The release panel at the hidden seed. `models`, `reps` and `sbc_datasets_per_family` make a
    partial panel (a smoke run; details.json says `partial`)."""
    return real_gate.official_panel(panel_seed=HIDDEN_PANEL_SEED if panel_seed is None else panel_seed,
                                    models=models, reps=reps, sbc_datasets_per_family=sbc_datasets_per_family)


def _default_out_dir() -> Path:
    harbor_dir = Path("/logs/verifier")
    if harbor_dir.parent.is_dir() and os.access(harbor_dir.parent, os.W_OK):
        return harbor_dir
    return Path.cwd() / "verifier_out"


def _sig(v, digits: int = 6) -> float | None:
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(f"{float(v):.{digits}g}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_TRIVIAL_CONSTS = frozenset({-1, 0, 1, 2})  # equal floats (-1.0 ... 2.0) match too


def _solution_stats(submission: Path) -> dict:
    """Code size and structural complexity of the submitted Python file."""
    if not submission.is_file():
        return {}
    raw = submission.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    loc = sum(1 for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    magic_constants = ast_nodes = 0
    cyclomatic = 1
    try:
        for node in ast.walk(ast.parse(text)):
            ast_nodes += 1
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if node.value not in _TRIVIAL_CONSTS:
                    magic_constants += 1
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)):
                cyclomatic += 1
            elif isinstance(node, ast.BoolOp):
                cyclomatic += max(0, len(node.values) - 1)
            elif isinstance(node, ast.comprehension):
                cyclomatic += 1 + len(node.ifs)
    except SyntaxError:
        pass
    return {"loc": loc, "bytes": len(raw), "magic_constants": magic_constants, "ast_nodes": ast_nodes,
            "cyclomatic_complexity": cyclomatic, "sha256": hashlib.sha256(raw).hexdigest()[:16]}


# reward.json holds numbers only (Harbor's parser rejects anything else); details.json holds all.
_NUMERIC_KEYS = (
    "passed", "improved", "solved", "unscorable", "sbc_passed", "invariance_passed", "floor_violated",
    "raw_speedup", "effective_speedup", "start_speedup", "ref_speedup", "frontier_speedup", "ci_low", "ci_high",
    "required_passed", "required_total", "reps", "promotion_bar", "candidate_wall_s", "partial",
)


def _write_rewards(out_dir: Path, reward: float, payload: dict, *, submission: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = float(reward) if (isinstance(reward, (int, float)) and math.isfinite(reward) and reward > 0.0) else 0.0
    extra = dict(payload)
    if submission is not None and submission.is_file():
        extra.setdefault("solution", _solution_stats(submission))
        dest = out_dir / "submission.py"
        if submission.resolve() != dest.resolve():
            shutil.copy2(submission, dest)
    details = {"reward": round(clean, 6), **extra}
    numeric: dict[str, float | int] = {"reward": round(clean, 6)}
    # The outcome as a number (1-based index into OUTCOMES, 0 = none), so a collector that has
    # only reward.json still classifies the attempt by the verifier's own outcome.
    numeric["outcome_code"] = OUTCOMES.index(extra["outcome"]) + 1 if extra.get("outcome") in OUTCOMES else 0
    for k in _NUMERIC_KEYS:
        v = extra.get(k)
        if isinstance(v, bool):
            numeric[k] = int(v)
        elif isinstance(v, (int, float)) and math.isfinite(v):
            numeric[k] = v if isinstance(v, int) else float(v)
    sol = extra.get("solution") if isinstance(extra.get("solution"), dict) else {}
    for sk, nk in (("loc", "solution_loc"), ("cyclomatic_complexity", "solution_cyclomatic"),
                   ("magic_constants", "solution_magic_constants"), ("ast_nodes", "solution_ast_nodes")):
        sv = sol.get(sk)
        if isinstance(sv, (int, float)) and not isinstance(sv, bool) and math.isfinite(sv):
            numeric[nk] = int(sv)
    (out_dir / "reward.txt").write_text(f"{clean:.6f}\n", encoding="utf-8")
    (out_dir / "reward.json").write_text(json.dumps(numeric, indent=2) + "\n", encoding="utf-8")
    (out_dir / "details.json").write_text(json.dumps(details, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(details, indent=2, default=str))


# ---------------------------------------------------------------------------
# Denominators
# ---------------------------------------------------------------------------

def load_frozen(tests_dir: Path) -> dict:
    """tests/frozen_scores.json, or {} when it is missing or not this schema."""
    p = Path(tests_dir) / FROZEN_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) and d.get("schema") == FROZEN_SCHEMA else {}


def frozen_record(lane: str, panel, digest: str, reports: dict) -> dict:
    """The frozen_scores.json document for `reports` ({role: (sha256, V2EvalReport)})."""
    return {"schema": FROZEN_SCHEMA, "lane": lane, "eval_digest": digest, "panel": panel.to_dict(),
            "scores": {role: {"sha256": sha, "report": rep.to_dict()} for role, (sha, rep) in reports.items()}}


def _frozen_report(frozen: dict, role: str, lane: str, panel, digest: str, sha: str):
    if not (frozen.get("lane") == lane and frozen.get("eval_digest") == digest
            and frozen.get("panel") == panel.to_dict()):
        return None
    entry = (frozen.get("scores") or {}).get(role)
    if not isinstance(entry, dict) or entry.get("sha256") != sha or not isinstance(entry.get("report"), dict):
        return None
    try:
        rep = v2_eval.report_from_dict(entry["report"])
    except (TypeError, ValueError, KeyError):
        return None
    return rep if (rep.source_sha256 == sha and rep.lane == lane and rep.mode == "gated") else None


def denominators(lane: str, files: dict[str, Path], panel, digest: str, frozen: dict, work: Path, *,
                 use_queue: bool = True, evaluate=None) -> dict[str, dict]:
    """{role: {"sha256", "source", "report"}} for start, reference and frontier: frozen when the
    key matches, the report of an earlier byte-identical role, else scored live from a private copy."""
    evaluate = evaluate or real_gate.evaluate
    out: dict[str, dict] = {}
    for role in DENOMINATOR_FILES:
        path = files[role]
        if not path.is_file():
            out[role] = {"sha256": None, "source": "missing", "report": None}
            continue
        sha = _sha256(path)
        same = next((r for r, d in out.items() if d["sha256"] == sha and d["report"] is not None), None)
        if same is not None:
            out[role] = {"sha256": sha, "source": f"same as {same}", "report": out[same]["report"]}
            continue
        rep = _frozen_report(frozen, role, lane, panel, digest, sha)
        source = "frozen"
        if rep is None:
            copy = work / role / "submission.py"
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
            rep, source = evaluate(copy, lane, panel, use_queue=use_queue, job=f"harbor-{role}"), "live"
        out[role] = {"sha256": sha, "source": source, "report": rep}
    return out


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify(candidate, dens: dict[str, dict], *, bar: float = PROMOTION_BAR) -> dict:
    """The Harbor outcome and reward of a gated candidate report against the denominators."""
    out: dict = {"v2_outcome": candidate.outcome, "reason": candidate.reason, "raw_speedup": None,
                 "effective_speedup": 0.0, "start_speedup": None, "ref_speedup": None, "frontier_speedup": None,
                 "ci_low": None, "ci_high": None, "floor_violated": False, "per_model_ratio": {},
                 "sbc_passed": bool(v2_eval.sbc_binds(candidate)),
                 "invariance_passed": (bool(v2_eval.lane_gate_binds(candidate))
                                       if candidate.lane in v2_eval.KERNEL_GATED_LANES else None)}
    if candidate.outcome != "passed":
        return {**out, "outcome": _FAILED.get(candidate.outcome, "invalid"), "reward": 0.0}
    start = dens["start"]["report"]
    if start is None or start.outcome != "passed":
        why = "missing" if start is None else f"{start.outcome}: {start.reason}"
        return {**out, "outcome": "unscorable", "reward": 0.0,
                "reason": f"the starting code did not pass on this panel ({why}); no ratio to report"}
    cmp = v2_eval.compare_paired_reports(start, candidate)
    out.update(v2_outcome=cmp.outcome, reason=cmp.reason, raw_speedup=cmp.raw_speedup, start_speedup=cmp.raw_speedup,
               ci_low=cmp.ci_low, ci_high=cmp.ci_high, floor_violated=bool(cmp.floor_violated),
               per_model_ratio=cmp.per_model_ratio)
    if cmp.outcome == "floor_violation":
        # No gain, whatever the raw speed-up: the leaderboard number is withheld, raw_speedup kept.
        return {**out, "outcome": "no_gain", "reward": 0.0, "start_speedup": None}
    if cmp.outcome != "passed":
        return {**out, "outcome": _FAILED.get(cmp.outcome, "invalid"), "reward": 0.0}
    binds = cmp.sbc_ok and v2_eval.lane_gate_binds(candidate) and v2_eval.baseline_is_lane_start(start)
    if not binds or cmp.raw_speedup is None or not cmp.raw_speedup > 0:
        return {**out, "outcome": "unproven", "reward": 0.0, "reason": cmp.reason or "not promotable"}
    raw = float(cmp.raw_speedup)

    def ratio_cmp(role: str):
        """The candidate's paired comparison against a denominator: the start comparison for a role
        that is byte-identical to start, None for a role that is missing or did not pass."""
        rep = dens[role]["report"]
        if rep is None:
            return None
        if rep is start:
            return cmp
        if rep.outcome != "passed":
            return None
        return v2_eval.compare_paired_reports(rep, candidate)

    ref_cmp = ratio_cmp("reference")
    front_cmp = ratio_cmp("frontier")
    fsp = front_cmp.raw_speedup if front_cmp is not None else None
    f_ci_low = front_cmp.ci_low if front_cmp is not None else None
    out.update(
        effective_speedup=raw,
        ref_speedup=ref_cmp.raw_speedup if ref_cmp is not None else None,
        frontier_speedup=fsp,
        frontier_ci_low=f_ci_low,
    )
    start_ci_ok = cmp.ci_low is not None and math.isfinite(cmp.ci_low) and cmp.ci_low > 1.0
    front_ci_ok = f_ci_low is not None and math.isfinite(f_ci_low) and f_ci_low > 1.0
    solved = fsp is not None and fsp >= bar and front_ci_ok
    improved = raw >= bar and start_ci_ok
    outcome = "solved" if solved else ("improved" if improved else "no_gain")
    return {**out, "outcome": outcome, "reward": raw}


def _tests_dir_for(lane: str, explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    here = Path(__file__).resolve().parent
    if (here / DENOMINATOR_FILES["start"]).is_file():
        return here
    return ROOT / "harbor" / "tasks" / LANE_TASKS[lane] / "tests"


def _runtime_provenance(preflight: dict | None) -> dict:
    if preflight is not None:
        return dict(preflight)
    import numpy as np
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform()}


def _target_summary(rep) -> list[dict]:
    if rep is None:
        return []
    return [{"model": t.model, "required": t.required, "status": t.status, "reason": str(t.reason)[:300],
             "ess_eff_per_cost": _sig(t.ess_eff_per_cost)} for t in rep.targets]


def verify_optimize(lane: str, submission: Path, out_dir: Path, *, tests_dir: Path | None = None,
                    overrides: dict[str, Path | None] | None = None, panel=None, use_queue: bool = True,
                    runtime_info: dict | None = None, evaluate=None) -> int:
    """Grade one candidate and write the reward files. Returns 0 (scored), 1 (invalid) or 2
    (unscorable). Raises real_gate.SetupError (no reward written) when this machine cannot measure."""
    t0 = time.perf_counter()
    lane = lane.upper()
    evaluate = evaluate or real_gate.evaluate
    panel = panel if panel is not None else hidden_panel()
    tests_dir = _tests_dir_for(lane, tests_dir)
    files = {role: tests_dir / name for role, name in DENOMINATOR_FILES.items()}
    files.update({k: Path(v) for k, v in (overrides or {}).items() if v is not None})
    sub = Path(submission)
    digest = real_gate.release_digest(panel)
    gate = real_gate.load()
    base = {"lane": lane, "task": LANE_TASKS.get(lane), "panel_version": panel.panel_version,
            "eval_digest": digest, "reps": panel.reps, "models": list(panel.models),
            "partial": not real_gate.is_official(gate, panel),
            "promotion_bar": PROMOTION_BAR, "runtime": _runtime_provenance(runtime_info)}
    if not sub.is_file():
        _write_rewards(out_dir, 0.0, {**base, "outcome": "invalid", "passed": 0, "improved": 0, "solved": 0,
                                      "unscorable": 0, "reason": f"missing submission: {sub}"})
        return 1
    base["runtime"]["submission_sha256"] = _sha256(sub)
    with tempfile.TemporaryDirectory(prefix="apin_harbor_verify_") as tmp:
        work = Path(tmp)
        cand_path = work / "candidate" / "submission.py"
        cand_path.parent.mkdir()
        shutil.copyfile(sub, cand_path)  # the only bytes taken from the agent
        t_cand = time.perf_counter()
        cand = evaluate(cand_path, lane, panel, use_queue=use_queue, job="harbor-candidate")
        cand_wall = time.perf_counter() - t_cand
        # Denominators are scored only for a candidate that passed: any other outcome is reward 0.
        if cand.outcome == "passed":
            frozen = load_frozen(tests_dir)
            dens = denominators(lane, files, panel, digest, frozen, work, use_queue=use_queue, evaluate=evaluate)
        else:
            dens = {role: {"sha256": None, "source": "not scored", "report": None} for role in DENOMINATOR_FILES}
    cls = classify(cand, dens)
    outcome = cls["outcome"]
    summary = real_gate.summarize(gate, real_gate.rows_from_report(cand), selected=list(panel.models), reps=panel.reps)
    payload = {
        **base,
        **{k: v for k, v in cls.items() if k not in ("reward", "per_model_ratio")},
        "raw_speedup": _sig(cls["raw_speedup"]), "effective_speedup": _sig(cls["effective_speedup"]),
        "start_speedup": _sig(cls["start_speedup"]), "ref_speedup": _sig(cls["ref_speedup"]),
        "frontier_speedup": _sig(cls["frontier_speedup"]), "ci_low": _sig(cls["ci_low"]),
        "ci_high": _sig(cls["ci_high"]),
        "per_model_ratio": {k: _sig(v) for k, v in (cls.get("per_model_ratio") or {}).items()},
        "passed": 1 if cand.outcome == "passed" else 0,
        "improved": 1 if outcome in ("improved", "solved") else 0,
        "solved": 1 if outcome == "solved" else 0,
        "unscorable": 1 if outcome == "unscorable" else 0,
        "required_passed": summary["required_passed"], "required_total": summary["required_total"],
        "gate_summary": real_gate.summary_line(summary),
        "candidate": {"outcome": cand.outcome, "reason": str(cand.reason)[:1000], "targets": _target_summary(cand)},
        "denominators": {role: {"sha256": (d["sha256"] or "")[:16] or None, "source": d["source"],
                                "outcome": d["report"].outcome if d["report"] is not None else None}
                         for role, d in dens.items()},
        "candidate_wall_s": round(cand_wall, 1),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    _write_rewards(out_dir, float(cls["reward"]), payload, submission=sub)
    return {"invalid": 1, "unscorable": 2}.get(outcome, 0)


# ---------------------------------------------------------------------------
# Trusted preflight
# ---------------------------------------------------------------------------

_CONFINEMENT_PROBE = (
    "import sys; from pathlib import Path; from harness import sandbox; "
    "sandbox.confine_worker(Path(sys.argv[1]), mode='strict')"
)

_ENV_PREFLIGHT_PROBE = (
    "import json, platform, numpy as np, scipy; "
    "from scipy.linalg import solve_triangular; "
    "a = np.array([[4.0, 2.0], [2.0, 3.0]]); "
    "l = np.linalg.cholesky(a); "
    "b = np.array([1.0, 2.0]); "
    "x = solve_triangular(l, b, lower=True); "
    "assert np.allclose(l @ l.T, a) and np.allclose(l @ x, b); "
    "print(json.dumps({'python': platform.python_version(), 'numpy': np.__version__, "
    "'scipy': scipy.__version__, 'platform': platform.platform()}))"
)


def environment_preflight() -> dict:
    """Trusted runtime check before any grading (no candidate code is imported): Python, NumPy
    and SciPy linear algebra in an isolated subprocess, so a broken container is a setup failure
    (no reward written), not reward 0."""
    res = subprocess.run([sys.executable, "-I", "-c", _ENV_PREFLIGHT_PROBE],
                         capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    if res.returncode != 0:
        lines = [ln for ln in (res.stderr or res.stdout).strip().splitlines() if ln.strip()]
        raise SystemExit("verifier setup failure, no reward written: environment preflight failed "
                         f"({lines[-1] if lines else f'exit {res.returncode}'})")
    try:
        info = json.loads(res.stdout.strip().splitlines()[-1])
        assert isinstance(info, dict) and info.get("numpy") and info.get("scipy")
        return info
    except Exception as e:
        raise SystemExit(f"verifier setup failure, no reward written: invalid preflight output ({e})") from None


def require_confinement() -> None:
    """Stop before any grading when this machine cannot confine agent code (a setup failure,
    never reward 0)."""
    res = subprocess.run([sys.executable, "-c", _CONFINEMENT_PROBE, str(Path(__file__).resolve())],
                         capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    if res.returncode != 0:
        lines = [ln for ln in res.stderr.strip().splitlines() if ln.strip()]
        raise SystemExit("verifier setup failure, no reward written: agent code cannot be confined here "
                         f"({lines[-1] if lines else f'exit {res.returncode}'})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="harbor/verify.py")
    sub = ap.add_subparsers(dest="mode", required=True)
    op = sub.add_parser("optimize")
    op.add_argument("--lane", required=True, choices=sorted(LANE_TASKS))
    op.add_argument("--submission", type=Path, required=True)
    op.add_argument("--tests-dir", type=Path, default=None,
                    help="directory holding baseline.py, reference.py, frontier.py and frozen_scores.json "
                         "(default: next to this file, else harbor/tasks/<task>/tests)")
    op.add_argument("--baseline", type=Path, default=None, help="override tests/baseline.py")
    op.add_argument("--reference", type=Path, default=None, help="override tests/reference.py")
    op.add_argument("--frontier", type=Path, default=None, help="override tests/frontier.py")
    op.add_argument("--models", help="smoke only: a comma list of panel models (the result is partial)")
    op.add_argument("--reps", type=int, help="smoke only: replicates per model (the result is partial)")
    op.add_argument("--sbc-datasets", type=int, help="smoke only: SBC datasets per family")
    op.add_argument("--out-dir", type=Path, default=None)
    op.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")
    a = ap.parse_args(argv)
    out_dir = a.out_dir if a.out_dir is not None else _default_out_dir()
    models = [m.strip() for m in a.models.split(",") if m.strip()] if a.models else None
    # The verifier holds the hidden seed and the frozen scores, and it writes the reward. Agent
    # code must not run here unless both confinement layers are active.
    os.environ[sandbox.ENV_SANDBOX] = "strict"
    runtime_info = environment_preflight()
    require_confinement()
    try:
        panel = hidden_panel(models=models, reps=a.reps, sbc_datasets_per_family=a.sbc_datasets)
        return verify_optimize(a.lane, a.submission, out_dir, tests_dir=a.tests_dir,
                               overrides={"start": a.baseline, "reference": a.reference, "frontier": a.frontier},
                               panel=panel, use_queue=not a.no_queue, runtime_info=runtime_info)
    except real_gate.SetupError as exc:
        raise SystemExit(f"verifier setup failure, no reward written: {exc}") from None


if __name__ == "__main__":
    sys.exit(main())
