"""Track O / v2 evaluation, screen, calibrate, invariance, and Lane S CLI helpers."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import sys
from pathlib import Path

from .. import real_gate, rewind, screen, systems_lanes, v2_eval


def discard_stream(stream) -> None:
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stream.fileno())
        os.close(devnull)
    except (OSError, ValueError, AttributeError):
        pass


def err(message: str) -> None:
    """A diagnostic line on stderr that can never raise (and so never change the exit code)."""
    try:
        print(message, file=sys.stderr, flush=True)
    except Exception:
        discard_stream(sys.stderr)


def o_budget(a: argparse.Namespace) -> v2_eval.ApproxBudget:
    d = v2_eval.DEFAULT_O_BUDGET
    return v2_eval.ApproxBudget(
        max_draws=a.max_draws if a.max_draws is not None else d.max_draws,
        max_evaluations=a.max_evals if a.max_evals is not None else d.max_evaluations,
        max_seconds=a.max_seconds if a.max_seconds is not None else d.max_seconds,
    )


def given(a: argparse.Namespace, flags: dict[str, str]) -> list[str]:
    """The flags of `flags` that were given (None or False means not given)."""
    return [
        flag
        for dest, flag in flags.items()
        if getattr(a, dest, None) is not None and getattr(a, dest, None) is not False
    ]


def output_alias_error(a: argparse.Namespace) -> str | None:
    """--json-out naming the file stdout already writes to would interleave two documents."""
    if not getattr(a, "json_out", None):
        return None
    try:
        target, out = os.stat(a.json_out), os.fstat(sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        return None
    if (target.st_dev, target.st_ino) == (out.st_dev, out.st_ino):
        return f"--json-out {a.json_out} is the file stdout is redirected to; use one or the other"
    return None


@contextlib.contextmanager
def stdout_to_stderr():
    """While trusted setup runs (BridgeStan downloads, model builds), redirect fd 1 to stderr."""
    try:
        sys.stdout.flush()
        saved = fcntl.fcntl(1, fcntl.F_DUPFD_CLOEXEC, 3)
        try:
            os.fstat(2)
            os.dup2(2, 1)
        except OSError:
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, 1)
            os.close(null)
    except (OSError, ValueError, AttributeError):
        yield
        return
    try:
        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os.dup2(saved, 1)
        os.close(saved)


def track_o_arg_error(a: argparse.Namespace, model_names: list[str]) -> str | None:
    """The first unusable Track O argument, or None. Checked before any setup or lock."""
    b = o_budget(a)
    if not model_names:
        return "--models names no model"
    if a.reps is None:
        a.reps = 2
    if a.reps < 1:
        return f"--reps must be >= 1 (got {a.reps})"
    if not 2 <= b.max_draws < 2**64:
        return f"--max-draws must be in [2, 2**64) (got {b.max_draws})"
    if not 1 <= b.max_evaluations < 2**64:
        return f"--max-evals must be in [1, 2**64) (got {b.max_evaluations})"
    if not (math.isfinite(b.max_seconds) and 0 < b.max_seconds <= v2_eval.MAX_SECONDS):
        return f"--max-seconds must be in (0, {v2_eval.MAX_SECONDS:g}] (got {b.max_seconds})"
    if not (0 <= a.seed < 2**64):
        return f"--seed must be in [0, 2**64) (got {a.seed})"
    return None


def track_o_evaluate(a: argparse.Namespace, sub_path: Path, title: str, model_names: list[str], lane: str = "O"):
    if title.startswith("apin screen "):
        return screen.run_track_o_screen(
            sub_path, models=model_names, reps=a.reps, budget=o_budget(a), seed=a.seed, lane=lane
        )
    return v2_eval.evaluate_lane_v2(lane, sub_path, model_names, reps=a.reps, budget=o_budget(a), panel_seed=a.seed)


def emit_report(a: argparse.Namespace, title: str, data: dict, text, code: int) -> int:
    try:
        doc = json.dumps(screen._clip_strings(data), indent=1, allow_nan=False, default=str)
        if getattr(a, "json_out", None):
            Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json_out).write_text(doc + "\n")
        sys.stdout.write((doc if getattr(a, "json_output", False) else text()) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        discard_stream(sys.stdout)
        err(f"[{title}] OUTPUT ERROR: the report could not be written: {type(exc).__name__}: {exc}")
        return 2
    return code


def run_track_o(a: argparse.Namespace, sub_path: Path, title: str, lane: str = "O") -> int:
    raw = ",".join(v2_eval.DEFAULT_O_MODELS) if a.models is None else a.models
    model_names = [m.strip() for m in raw.split(",") if m.strip()]
    arg_err = track_o_arg_error(a, model_names) or output_alias_error(a)
    if arg_err:
        err(f"[{title}] ARGUMENT ERROR (no candidate verdict): {arg_err}")
        return 2
    try:
        with stdout_to_stderr():
            rep = track_o_evaluate(a, sub_path, title, model_names, lane)
    except real_gate.SetupError as exc:
        err(f"[{title}] SETUP ERROR (no candidate verdict): {exc}")
        return 2
    return emit_report(
        a, title, rep.to_dict(), lambda: v2_eval.format_track_o_report(rep, title=title),
        0 if rep.outcome == "diagnostic_only" else 1,
    )


def run_v2_calibrate(a: argparse.Namespace, *, root: Path) -> int:
    import importlib.util

    path = root / "scripts" / "calibrate_v2_panel.py"
    spec = importlib.util.spec_from_file_location("calibrate_v2_panel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    argv = ["--profile", a.profile]
    if a.report:
        argv += ["--report", str(a.report)]
    if a.json_out:
        argv += ["--json-out", str(a.json_out)]
    if a.no_queue:
        argv.append("--no-queue")
    return mod.main(argv)


def ar_screen(a: argparse.Namespace, *, root: Path) -> int:
    if a.lane not in screen.TRACK_O_LANES:
        err(f"[apin screen] ARGUMENT ERROR (no candidate verdict): lane must be one of {', '.join(screen.TRACK_O_LANES)}")
        return 2
    sub_path = a.submission or (root / "autoresearch" / "lanes" / a.lane / "submission.py")
    return run_track_o(a, Path(sub_path), f"apin screen {a.lane}", a.lane)


def run_v2_invariance(a: argparse.Namespace) -> int:
    from .. import v2_lanes

    try:
        rep = v2_lanes.check_c2_invariance(a.submission, seed=a.seed, dim=a.dim)
    except real_gate.SetupError as exc:
        err(f"[apin v2 invariance] SETUP ERROR (no candidate verdict): {exc}")
        return 2
    if a.json_output:
        print(json.dumps(rep.to_dict(), default=str))
    else:
        for t in rep.targets:
            print(
                f"{'PASS' if t.get('passed') else 'FAIL':4s} {str(t.get('target')):20s} "
                f"per_step={t.get('evals_per_step')} {screen._clip(t.get('reason') or '', 200)}"
            )
        print(f"C2 invariance gate: {'PASSED' if rep.passed else 'FAILED'} {screen._clip(rep.reason, 400)}")
    return 0 if rep.passed else 1


def ar_eval_s(a: argparse.Namespace) -> int:
    if a.s_part == "engine":
        row = systems_lanes.evaluate_engine_trial(
            a.upstream, a.hypothesis, allowed_paths=a.allowed_paths, clean_build_cmd=a.clean_build_cmd,
            test_cmd=a.test_cmd, run_id=a.run_id, dry_run=a.dry_run,
        )
        print(
            f"{row['trial_id']} [S:engine:{a.upstream}] decision={row['decision']} paths_ok={row.get('paths_ok')} "
            f"wall={row['wall_s']}s" + (f" ({row['reason']})" if row.get("reason") else "")
        )
        return 0 if row["decision"] in ("dry_run_ok", "keep") else 1
    custom = dict(x.split("=", 1) for x in a.submission)
    try:
        rep = rewind.evaluate_suite(
            {k: Path(v) for k, v in custom.items()} if custom else None,
            mode=a.mode, tasks_path=a.tasks, run_id=a.run_id, out_dir=a.out,
        )
    except real_gate.SetupError as exc:
        err(f"[apin eval-s rewind] SETUP ERROR (no verdict): {exc}")
        return 2
    print(f"[S:rewind:{a.mode}] passed={rep['passed']}/{rep['total']} pass_rate={rep['pass_rate']} auarc={rep['auarc']}")
    for r in rep["results"]:
        print(f"  {'PASS' if r['passed'] else 'FAIL'} {r['task_id']:32s} ({screen._clip(r['reason'], 200)})")
    return 0 if (rep["passed"] == rep["total"] if a.mode == "reference" else True) else 1


def add_track_o_args(p: argparse.ArgumentParser, models_default: str | None) -> None:
    g = p.add_argument_group("Track O (lane O / v2 eval-o only)")
    g.add_argument(
        "--models", default=models_default,
        help=f"comma-separated Stan models (default: {','.join(v2_eval.DEFAULT_O_MODELS)})",
    )
    g.add_argument("--reps", type=int, help="isolated replicates per model (default: 2)")
    g.add_argument("--max-evals", type=int, dest="max_evals", help="max oracle evaluations per replicate")
    g.add_argument("--max-draws", type=int, dest="max_draws", help="max returned draws per replicate")
    g.add_argument("--max-seconds", type=float, dest="max_seconds", help="wall-clock seconds per replicate")
    g.add_argument("--json-out", type=Path, dest="json_out", help="write the full report as JSON to this path")
