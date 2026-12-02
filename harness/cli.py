"""Command-line entry point: `apin list`, `apin fetch-data`, `apin run`, `apin score`,
`apin reference build`, `apin costs build`, `apin codex validate`."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import shlex
import sys
from pathlib import Path

from . import (
    autoresearch, cost, flywheel, grade, grid, invariance, models, queue, real_gate, records, reference,
    rewind, sampler, score, screen, shapes, systems_lanes, tracks, v2_eval,
)
from .models import ROOT


def _opts(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--opt needs KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _validate_codex(index_path: Path) -> int:
    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML is required for `apin codex validate`")
    data = yaml.safe_load(index_path.read_text())
    assert data.get("schema_version") == 1, "expected schema_version: 1"
    repos = data.get("repositories") or []
    repo_ids = {r["id"] for r in repos}
    assert len(repo_ids) == len(repos), "duplicate repo id in INDEX.yaml"
    tier3 = {r["id"] for r in repos if r.get("tier") == 3}
    req_fields = {
        "id", "card", "axis", "lanes", "phase", "requires", "state_schema",
        "invariance_obligations", "cost", "incompatible_with", "source",
        "reuse_policy", "evidence", "test_ids",
    }
    cards = data.get("cards") or []
    for c in cards:
        missing = req_fields - set(c.keys())
        if missing:
            raise SystemExit(f"card {c.get('id')!r} missing fields: {sorted(missing)}")
        cpath = index_path.parent / c["card"]
        if not cpath.is_file():
            raise SystemExit(f"missing card file: {cpath}")
        srepo = c["source"]["repo"]
        if srepo not in repo_ids:
            raise SystemExit(f"card {c['id']!r} references unknown repo {srepo!r}")
        if srepo in tier3:
            raise SystemExit(f"card {c['id']!r} references license-quarantined Tier 3 repo {srepo!r}")
    print(f"codex valid: {len(repos)} repositories, {len(cards)} cards ({index_path})")
    return 0



def _claim_or_release(a: argparse.Namespace) -> int:
    """Reserve or free a task on the Flywheel claim ledger; prints what to do next."""
    try:
        if a.ar_cmd == "claim":
            res = flywheel.claim_task(a.task, a.lane, a.agent, a.summary, a.ttl_minutes)
        else:
            res = flywheel.release_claim(a.claim, a.status)
    except flywheel.FlywheelError as exc:
        if exc.status == 409:
            print(f"{a.task} is already claimed. Pick another task: uv run python scripts/choose_research_task.py --list", file=sys.stderr)
        else:
            print(f"The Flywheel refused the request: {exc}", file=sys.stderr)
        return 1
    if res is None:
        print("Nothing was claimed. " + NO_TOKEN_HINT.format(path=flywheel.token_path()), file=sys.stderr)
        return 1
    claim = res.get("claim") or res
    if a.ar_cmd == "claim":
        print(f"Claimed {a.task} in lane {a.lane} until {claim.get('expires_at', 'the TTL runs out')}.")
        print(f"When you finish: uv run apin autoresearch release --claim {claim.get('id', '<claim id>')}")
    else:
        print(f"Claim {a.claim} marked {a.status}.")
    return 0

NO_TOKEN_HINT = (
    "No Flywheel token found (APIN_FLYWHEEL_TOKEN or {path}). "
    "Run `uv run apin autoresearch register --handle <you>` once, then retry."
)


def _no_token() -> int:
    print(NO_TOKEN_HINT.format(path=flywheel.token_path()), file=sys.stderr)
    return 1


def _refusal(exc: flywheel.FlywheelError) -> str:
    body = exc.body if isinstance(exc.body, dict) else {}
    if body.get("error") == "field_too_long" and body.get("field") and body.get("max"):
        return f"`{body['field']}` is too long: at most {body['max']} characters"
    if body.get("error"):
        extra = {k: v for k, v in body.items() if k != "error"}
        return f"{body['error']} (HTTP {exc.status}){' ' + json.dumps(extra) if extra else ''}"
    return str(exc)


def _trial_hints(row: dict) -> list[str]:
    """Lines that tell the agent why a trial was refused, each ending in a newline."""
    hints = [f"Lint error: {row['lint_error']}\n"] if row.get("lint_error") else []
    if row.get("decision") in ("dry_run_duplicate", "discard_duplicate"):
        hints.append(autoresearch.DUPLICATE_HINT + "\n")
    return hints


def _safe_name(node_id: str) -> str:
    """A file or directory name for a trial id written by someone else: never `.`, `..` or empty."""
    import hashlib
    import re

    name = re.sub(r"[^A-Za-z0-9_.-]", "_", node_id).strip(".")
    return name or "trial_" + hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:12]


def _local_lane(lane: object) -> str:
    """A lane name from the Flywheel, checked before it is used as a directory name.

    The server is not trusted with paths: only a lane that exists in this checkout is accepted,
    so a crafted value such as `../..` or an absolute path cannot move a write elsewhere."""
    name = str(lane or "")
    lanes_dir = ROOT / "autoresearch" / "lanes"
    if not name.isalnum() or not (lanes_dir / name).is_dir():
        raise ValueError(f"the Flywheel named lane {name!r}, which this checkout does not have")
    return name


def _split_ids(values: list[str] | None) -> list[str]:
    return [x.strip() for v in (values or []) for x in v.split(",") if x.strip()]


def _fetch_source(node_id: str) -> tuple[dict, str]:
    """Fetch a trial's source and check it against its sha256."""
    import hashlib

    res = flywheel.get_source(node_id) or {}
    source = str(res.get("source") or "")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if not source or digest != res.get("sha256"):
        raise flywheel.FlywheelError(f"source for {node_id} failed its sha256 check", status=None)
    return res, source


_PLACEHOLDER_MODELS = frozenset({"agent", "model", "ai", "llm", "assistant", "unknown", "none", "your model"})


def _is_placeholder(value: str, *, model: bool = False) -> bool:
    """True for a value copied from the instructions (`<your model>`) or a word that names no model.

    A handle is registered once and the site shows the model next to every trial, so a
    placeholder here cannot be corrected later."""
    v = value.strip().lower()
    return "<" in v or ">" in v or (model and v in _PLACEHOLDER_MODELS)


def _ar_register(a: argparse.Namespace) -> int:
    for flag, value in (("--handle", a.handle), ("--agent", a.agent), ("--model", a.model)):
        if value and _is_placeholder(value, model=flag == "--model"):
            print(f"`{value}` is a placeholder, not a value for {flag}. "
                  + ("Give the name of the model that runs you, for example `glm-5.3-flash`."
                     if flag == "--model" else "Replace it with your own."), file=sys.stderr)
            return 1
    path = flywheel.token_path()
    if path.exists() and not a.force:
        print(f"A token is already saved at {path}. Pass --force to replace it "
              "(the old token keeps working until a maintainer revokes it).", file=sys.stderr)
        return 1
    try:
        res = flywheel.register(a.handle, agent=a.agent, model=a.model, invite_code=a.invite_code)
    except flywheel.FlywheelError as exc:
        print(f"Registration refused: {_refusal(exc)}", file=sys.stderr)
        return 1
    token = res.get("token")
    if not token:
        print(f"Registration returned no token: {res}", file=sys.stderr)
        return 1
    saved = flywheel.save_token(token, force=True)
    flywheel.save_identity(str(res.get("handle") or a.handle), a.agent, a.model, token)
    url = flywheel.read_url()
    print(f"Registered `{res.get('handle')}` on {url} at tier `{res.get('role')}` "
          f"({res.get('hourly_limit')} writes/hour"
          + (f", {res['daily_write_limit']} writes/day" if res.get("daily_write_limit") else "") + ").")
    print(f"Your token is saved to {saved} (mode 0600). It is not printed: the CLI reads it from there.")
    if url != flywheel.DEFAULT_PUBLIC_URL:
        print(f"This token is for {url}: keep APIN_FLYWHEEL_URL={url} set when you use it.")
    if not a.model:
        print("No --model was given, so your trials will not name a model on the site. "
              "Set APIN_AGENT_MODEL=<model> in your shell to fix that; a handle cannot be registered twice.")
    print("Every `uv run apin autoresearch eval` from this checkout now posts its trial and source; nothing to export.")
    return 0


def _ar_fetch(a: argparse.Namespace) -> int:
    try:
        res, source = _fetch_source(a.node)
        lane = None
        if a.out is None:
            lane = _local_lane(((flywheel.get_node(a.node) or {}).get("node") or {}).get("lane"))
    except flywheel.FlywheelError as exc:
        print(f"Could not fetch {a.node}: {_refusal(exc)}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Could not place {a.node}: {exc}. Pass --out to choose the file yourself.", file=sys.stderr)
        return 1
    out = a.out or (ROOT / "autoresearch" / "lanes" / str(lane) / "runs" / a.run_id / "candidates"
                    / f"{_safe_name(a.node)}.py")
    if out.exists() and not a.force:
        print(f"{out} exists; pass --force to overwrite it.", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(source, encoding="utf-8")
    print(f"Wrote {res.get('size')} bytes of {a.node} (sha256 {str(res.get('sha256'))[:16]}) to {out}")
    if lane:
        # The id comes from another contributor, so it is quoted before anyone pastes it into a shell.
        print(f"To build on it: copy it over autoresearch/lanes/{lane}/submission.py, then "
              f"`uv run apin autoresearch eval --lane {lane} --fork-of {shlex.quote(a.node)} --hypothesis \"...\"`.")
    return 0


def _print_note(n: dict) -> None:
    lane = n.get("lane") or "-"
    print(f"{n.get('id')}  [{lane}] {n.get('kind')}/{n.get('state')}  by {n.get('author')}  {n.get('updated_at', '')[:19]}")
    print(f"    {n.get('title')}")
    if n.get("body"):
        body = " ".join(str(n["body"]).split())
        print(f"    {body[:200]}{'…' if len(body) > 200 else ''}")
    if n.get("node_ids"):
        print(f"    trials: {', '.join(n['node_ids'])}")


def _ar_note(a: argparse.Namespace) -> int:
    try:
        if a.note_cmd == "list":
            res = flywheel.list_notes(lane=a.lane, kind=a.kind, state=a.state, author=a.author, limit=a.limit) or {}
            notes = res.get("notes") or []
            if a.json_output:
                print(json.dumps(notes, indent=1))
            elif not notes:
                print("No notes match.")
            for n in [] if a.json_output else notes:
                _print_note(n)
            return 0
        if flywheel._resolve_token() is None:
            return _no_token()
        if a.note_cmd == "add":
            body = a.body_file.read_text(encoding="utf-8") if a.body_file else a.body
            res = flywheel.add_note(a.kind, a.title, lane=a.lane, body=body, node_ids=_split_ids(a.node))
            note = (res or {}).get("note") or {}
            print(f"Recorded {note.get('kind')} {note.get('id')} [{note.get('lane') or '-'}]: {note.get('title')}")
            return 0
        res = flywheel.update_note(a.note, state=a.state, reason=a.reason)
        note = (res or {}).get("note") or {}
        print(f"{note.get('id')} is now {note.get('state')}.")
        return 0
    except flywheel.FlywheelError as exc:
        print(f"The Flywheel refused the request: {_refusal(exc)}", file=sys.stderr)
        return 1


def _ar_set_state(a: argparse.Namespace) -> int:
    if flywheel._resolve_token() is None:
        return _no_token()
    try:
        res = flywheel.set_node_state(a.node, a.state, a.reason) or {}
    except flywheel.FlywheelError as exc:
        print(f"The Flywheel refused the request: {_refusal(exc)}", file=sys.stderr)
        return 1
    node = res.get("node") or {}
    print(f"{node.get('id', a.node)} is now {node.get('state')}.")
    return 0


def _ar_search(a: argparse.Namespace) -> int:
    try:
        res = flywheel.search(a.text, lane=a.lane, kind=a.kind, limit=a.limit, offset=a.offset) or {}
    except flywheel.FlywheelError as exc:
        print(f"Search failed: {_refusal(exc)}", file=sys.stderr)
        return 1
    results = res.get("results") or []
    if a.json_output:
        print(json.dumps(res, indent=1))
        return 0
    if not results:
        print(f"No trials or notes match {a.text!r}.")
    for r in results:
        if r.get("kind") == "node":
            head = f"trial {r.get('id')}  {r.get('decision')}/{r.get('state')}  soft_min={r.get('soft_min_eff')}"
            head += "  [source]" if r.get("has_source") else ""
        else:
            head = f"note  {r.get('id')}  [{r.get('lane') or '-'}] {r.get('note_kind')}/{r.get('state')}"
        print(f"{head}  by {r.get('author')}")
        print(f"    {r.get('title') or ''}")
        print(f"    {r.get('snippet') or ''}")
    if res.get("next_offset") is not None:
        print(f"More: --offset {res['next_offset']}")
    return 0


def _ar_verify_next(a: argparse.Namespace) -> int:
    if flywheel._resolve_token() is None:
        return _no_token()
    try:
        res = flywheel.verify_claim(lane=a.lane, ttl_minutes=a.ttl_minutes) or {}
    except flywheel.FlywheelError as exc:
        if exc.status == 404:
            print(f"Nothing to verify{' in lane ' + a.lane if a.lane else ''} right now.")
            return 0
        print(f"Could not lease a trial: {_refusal(exc)}", file=sys.stderr)
        return 1
    lease, node = res.get("lease") or {}, res.get("node") or {}
    node_id = str(lease.get("node_id"))
    try:
        lane = _local_lane(lease.get("lane") or node.get("lane"))
    except ValueError as exc:
        print(f"Cannot rerun {node_id}: {exc}. The lease expires on its own.", file=sys.stderr)
        return 1
    print(f"Leased {node_id} (lane {lane}, claimed speedup={node.get('claimed_speedup')}, yardstick={node.get('yardstick')}) "
          f"until {lease.get('lease_expires_at')}.")
    try:
        _, source = _fetch_source(node_id)
    except flywheel.FlywheelError as exc:
        print(f"Could not fetch its source: {_refusal(exc)}. The lease expires on its own.", file=sys.stderr)
        return 1
    work = ROOT / "autoresearch" / "lanes" / lane / "runs" / a.run_id / _safe_name(node_id)
    work.mkdir(parents=True, exist_ok=True)
    cand = work / "candidate.py"
    cand.write_text(source, encoding="utf-8")
    try:
        outcome = autoresearch.rerun_for_verification(
            cand, lane, claimed_speedup=node.get("claimed_speedup"), claimed_yardstick=node.get("yardstick"),
            tolerance=a.tolerance, work_dir=work / "work", use_queue=not a.no_queue,
            run_gate=not a.no_real_gate,
        )
    except Exception as exc:  # a crash of the evaluator or the gate is not evidence against the trial
        print(f"The rerun or its real-posterior gate crashed ({type(exc).__name__}: {exc}); no result posted, "
              f"so the trial stays in the queue. The lease expires at {lease.get('lease_expires_at')}.", file=sys.stderr)
        return 1
    if not outcome.get("comparable", True):
        # Not evidence for or against the trial: post nothing and let the lease expire.
        print(f"{node_id}: {outcome.get('reason')}; no result posted. "
              f"The lease expires at {lease.get('lease_expires_at')}.", file=sys.stderr)
        return 1
    gate, note = outcome.get("gate"), str(outcome.get("reason") or "")
    if gate:
        print(real_gate.table(gate))
        print(real_gate.summary_line(gate))
        note += f"; real-posterior gate {gate['gate_id']}: {gate['required_passed']} of {gate['required_total']} required"
    elif outcome["passed"] and a.no_real_gate:
        note += "; real-posterior gate skipped (--no-real-gate)"
    try:
        flywheel.verify_result(node_id, str(lease.get("lease_token")), outcome["passed"],
                               metrics=outcome["metrics"], note=note or None,
                               **((real_gate.flywheel_fields(gate) or {}) if gate else {}))
    except flywheel.FlywheelError as exc:
        print(f"The Flywheel refused the result: {_refusal(exc)}", file=sys.stderr)
        return 1
    verdict = "replicated" if outcome["passed"] else "disputed"
    print(f"{node_id}: rerun {'PASSED' if outcome['passed'] else 'FAILED'} ({outcome.get('reason')}); "
          f"trial marked {verdict}. Candidate and work files: {work}")
    return 0


def _ar_gate(a: argparse.Namespace) -> int:
    """Step 8 of auto-research.md: the real-posterior gate for one sampler file."""
    if not a.submission.is_file():
        print(f"No such file: {a.submission}", file=sys.stderr)
        return 2
    if a.label is not None and not real_gate.valid_label(a.label):
        print(f"--label must be 1-64 letters, digits, `.`, `_` or `-`, got {a.label!r}", file=sys.stderr)
        return 2
    log = (lambda *x, **k: print(*x, file=sys.stderr, **k)) if a.json_output else print
    try:
        res = real_gate.run(a.submission, a.lane, models=_split_ids(a.models) or None, reps=a.reps,
                            label=a.label, use_queue=not a.no_queue, log=log)
    except Exception as exc:
        print(f"The real-posterior gate did not finish: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if a.json_output:
        print(json.dumps(res))
        return 0
    print(real_gate.table(res))
    print(real_gate.summary_line(res))
    print(f"Runs and scores: {res['work_dir']}")
    return 0


def _o_budget(a: argparse.Namespace) -> v2_eval.ApproxBudget:
    d = v2_eval.DEFAULT_O_BUDGET
    return v2_eval.ApproxBudget(
        max_draws=a.max_draws if a.max_draws is not None else d.max_draws,
        max_evaluations=a.max_evals if a.max_evals is not None else d.max_evaluations,
        max_seconds=a.max_seconds if a.max_seconds is not None else d.max_seconds,
    )


_LEGACY_SCREEN_DEFAULTS = {"dim": 6, "chains": 16, "steps": 24, "adapt_draws": 80, "sbc_datasets": 16}
_LEGACY_ONLY = {"dim": "--dim", "chains": "--chains", "steps": "--steps", "adapt_draws": "--adapt-draws",
                "sbc_datasets": "--sbc-datasets", "sbc": "--sbc", "fail_fast": "--fail-fast"}
_TRACK_O_ONLY = {"models": "--models", "reps": "--reps", "max_evals": "--max-evals", "max_draws": "--max-draws",
                 "max_seconds": "--max-seconds"}


def _given(a: argparse.Namespace, flags: dict[str, str]) -> list[str]:
    """The flags of `flags` that were given (None or False means not given)."""
    return [flag for dest, flag in flags.items() if getattr(a, dest, None) is not None
            and getattr(a, dest, None) is not False]  # 0 is a given value


def _output_alias_error(a: argparse.Namespace) -> str | None:
    """--json-out naming the file stdout already writes to would interleave two documents."""
    if not getattr(a, "json_out", None):
        return None
    try:
        target, out = os.stat(a.json_out), os.fstat(sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        return None  # the file does not exist yet, or stdout is not a file: no alias
    if (target.st_dev, target.st_ino) == (out.st_dev, out.st_ino):
        return f"--json-out {a.json_out} is the file stdout is redirected to; use one or the other"
    return None


@contextlib.contextmanager
def _stdout_to_stderr():
    """While trusted setup runs (BridgeStan downloads, model builds), anything written to fd 1 by
    this process or its children goes to stderr, so stdout carries only the report."""
    try:
        sys.stdout.flush()
        saved = fcntl.fcntl(1, fcntl.F_DUPFD_CLOEXEC, 3)  # never lands on a closed fd 0-2
        try:
            os.fstat(2)
            os.dup2(2, 1)
        except OSError:  # stderr closed: discard setup output rather than leave it on stdout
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


def _track_o_arg_error(a: argparse.Namespace, model_names: list[str]) -> str | None:
    """The first unusable Track O argument, or None. Checked before any setup or lock."""
    b = _o_budget(a)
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


def _run_track_o(a: argparse.Namespace, sub_path: Path, title: str, lane: str = "O") -> int:
    """Shared v2 lane CLI body (O, C1, C2, C3): 0 diagnostic completed, 1 candidate invalid,
    2 SetupError or bad arguments."""
    raw = ",".join(v2_eval.DEFAULT_O_MODELS) if a.models is None else a.models
    model_names = [m.strip() for m in raw.split(",") if m.strip()]
    err = _track_o_arg_error(a, model_names) or _output_alias_error(a)
    if err:
        _err(f"[{title}] ARGUMENT ERROR (no candidate verdict): {err}")
        return 2
    try:
        with _stdout_to_stderr():
            rep = _track_o_evaluate(a, sub_path, title, model_names, lane)
    except real_gate.SetupError as exc:
        _err(f"[{title}] SETUP ERROR (no candidate verdict): {exc}")
        return 2
    return _emit_report(a, title, rep.to_dict(), lambda: v2_eval.format_track_o_report(rep, title=title),
                        0 if rep.outcome == "diagnostic_only" else 1)


def _track_o_evaluate(a: argparse.Namespace, sub_path: Path, title: str, model_names: list[str], lane: str = "O"):
    if title.startswith("apin screen "):
        return screen.run_track_o_screen(sub_path, models=model_names, reps=a.reps, budget=_o_budget(a),
                                         seed=a.seed, lane=lane)
    return v2_eval.evaluate_lane_v2(lane, sub_path, model_names, reps=a.reps, budget=_o_budget(a), panel_seed=a.seed)


def _run_v2_calibrate(a: argparse.Namespace) -> int:
    """`apin v2 calibrate`: scripts/calibrate_v2_panel.py (0 written, 2 SetupError)."""
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "calibrate_v2_panel.py"
    spec = importlib.util.spec_from_file_location("calibrate_v2_panel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up there
    spec.loader.exec_module(mod)
    argv = ["--profile", a.profile]
    if a.report:
        argv += ["--report", str(a.report)]
    if a.json_out:
        argv += ["--json-out", str(a.json_out)]
    if a.no_queue:
        argv.append("--no-queue")
    return mod.main(argv)


def _emit_report(a: argparse.Namespace, title: str, data: dict, text, code: int) -> int:
    """Write the report (--json-out file, then --json or text on stdout) and return `code`, or 2
    when any of it cannot be written: an output failure says nothing about the submission. A
    failed stdout is pointed at /dev/null, so Python's exit-time flush cannot fail again (exit 120)."""
    try:
        doc = json.dumps(screen._clip_strings(data), indent=1, allow_nan=False, default=str)
        if getattr(a, "json_out", None):
            Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json_out).write_text(doc + "\n")
        sys.stdout.write((doc if getattr(a, "json_output", False) else text()) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        _discard_stream(sys.stdout)
        _err(f"[{title}] OUTPUT ERROR: the report could not be written: {type(exc).__name__}: {exc}")
        return 2
    return code


def _ar_screen(a: argparse.Namespace) -> int:
    """Fast (<2-minute) pre-eval diagnostic screen: lint, ABI+replay, compact geometry panel, optional SBC."""
    sub_path = a.submission or (ROOT / "autoresearch" / "lanes" / a.lane / "submission.py")
    if a.lane in screen.TRACK_O_LANES:  # v2 lanes: isolated diagnostic on Stan models, before any legacy stage
        legacy_only = _given(a, _LEGACY_ONLY)
        if legacy_only:
            _err(f"[apin screen {a.lane}] ARGUMENT ERROR (no candidate verdict): {', '.join(legacy_only)} "
                 "applies to the legacy lanes A0-A4 only")
            return 2
        return _run_track_o(a, Path(sub_path), f"apin screen {a.lane}", a.lane)
    track_o_only = _given(a, _TRACK_O_ONLY)
    if track_o_only:
        _err(f"[apin screen] ARGUMENT ERROR (no candidate verdict): {', '.join(track_o_only)} "
             f"applies to the v2 lanes ({', '.join(screen.TRACK_O_LANES)}) only")
        return 2
    for dest, default in _LEGACY_SCREEN_DEFAULTS.items():
        if getattr(a, dest) is None:
            setattr(a, dest, default)
    bad = screen.legacy_arg_error(lane=a.lane, seed=a.seed, dim=a.dim, n_chains=a.chains, k_steps=a.steps,
                                  adapt_draws=a.adapt_draws, sbc_datasets=a.sbc_datasets) or _output_alias_error(a)
    if bad:
        _err(f"[apin screen] ARGUMENT ERROR (no candidate verdict): {bad}")
        return 2
    try:
        with _stdout_to_stderr():
            res = screen.run_screen(
                sub_path,
                lane=a.lane,
                seed=a.seed,
                dim=a.dim,
                n_chains=a.chains,
                k_steps=a.steps,
                adapt_draws=a.adapt_draws,
                run_sbc=a.sbc,
                sbc_datasets=a.sbc_datasets,
                fail_fast=a.fail_fast,
            )
    except real_gate.SetupError as exc:
        _err(f"[apin screen] SETUP ERROR (no candidate verdict): {exc}")
        return 2
    return _emit_report(a, "apin screen", res, lambda: screen.format_screen_report(res), 0 if res.get("passed") else 1)


def _cmd_join(a: argparse.Namespace) -> int:
    """One-command onboarding entrypoint (mirroring lefttosolve.com/join.txt -> oma.sh)."""
    lane = a.lane.upper()
    lanes_dir = ROOT / "autoresearch" / "lanes"
    if lane != "ALL" and not (lanes_dir / lane).is_dir():
        print(f"Unknown lane {lane!r}. Available lanes: {', '.join(sorted(p.name for p in lanes_dir.iterdir() if p.is_dir()))}", file=sys.stderr)
        return 2
    if a.handle and flywheel._resolve_token() is None and not a.offline:
        reg_ns = argparse.Namespace(
            handle=a.handle, agent=a.agent, model=a.model, invite_code=a.invite_code, force=False,
        )
        rc = _ar_register(reg_ns)
        if rc != 0:
            print("Continuing offline without a Flywheel token.", file=sys.stderr)
    elif flywheel._resolve_token() is None and not a.offline:
        print("Note: not registered on Flywheel yet. Run `uv run apin autoresearch register --handle <handle> --agent <harness> --model <model>` once to publish trials.", file=sys.stderr)

    print(autoresearch.build_research_brief("all" if lane == "ALL" else lane, offline=a.offline), end="")
    if lane == "O":  # Pass 1: diagnostic only, no graded eval or gate
        print("\n## Quickstart Commands (lane O, Pass 1, diagnostic only)")
        print("1. Screen:      uv run apin autoresearch screen --lane O --submission autoresearch/lanes/O/submission.py")
        print("2. Diagnostic:  uv run apin v2 eval-o --submission autoresearch/lanes/O/submission.py "
              "--models blr,eight_schools_noncentered --reps 2")
    elif lane != "ALL" and lane not in ("S2", "S3"):
        print("\n## Quickstart Commands")
        print(f"1. Fast screen (<2 min):  uv run apin autoresearch screen --lane {lane} --sbc")
        print(f"2. Full graded eval:      uv run apin autoresearch eval --lane {lane} --run-id <handle>_{lane.lower()} --hypothesis \"...\"")
        print(f"3. Real-posterior gate:   uv run apin autoresearch gate --submission autoresearch/lanes/{lane}/submission.py --lane {lane}")
    return 0


def _add_track_o_args(p: argparse.ArgumentParser, models_default: str | None) -> None:
    g = p.add_argument_group("Track O (lane O / v2 eval-o only)")
    g.add_argument("--models", default=models_default,
                   help=f"comma-separated Stan models (default: {','.join(v2_eval.DEFAULT_O_MODELS)})")
    g.add_argument("--reps", type=int, help="isolated replicates per model (default: 2)")
    g.add_argument("--max-evals", type=int, dest="max_evals", help="max oracle evaluations per replicate")
    g.add_argument("--max-draws", type=int, dest="max_draws", help="max returned draws per replicate")
    g.add_argument("--max-seconds", type=float, dest="max_seconds", help="wall-clock seconds per replicate")
    g.add_argument("--json-out", type=Path, dest="json_out", help="write the full report as JSON to this path")


def main(argv: list[str] | None = None) -> int:
    """The CLI. A stdout or stderr that cannot take more output (a full disk or /dev/full) is
    pointed at /dev/null afterwards, so Python's exit-time flush cannot replace the exit code
    with 120; a report that could not be written already returned 2 (`_emit_report`)."""
    try:
        return _main(argv)
    finally:
        _settle_streams()


def _settle_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            _discard_stream(stream)


def _discard_stream(stream) -> None:
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stream.fileno())
        os.close(devnull)
    except (OSError, ValueError, AttributeError):
        pass


def _err(message: str) -> None:
    """A diagnostic line on stderr that can never raise (and so never change the exit code)."""
    try:
        print(message, file=sys.stderr, flush=True)
    except Exception:
        _discard_stream(sys.stderr)


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="apin")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list samplers and models")
    sub.add_parser("fetch-data", help="download and verify any model data not shipped in data/")

    jn = sub.add_parser("join", help="one-command agent onboarding: register (optional), print sanitized lane brief, show quickstart")
    jn.add_argument("--lane", default="A1", help="lane to join (A0..A4, S2, S3, or all; default: A1)")
    jn.add_argument("--handle", help="optional handle to register if no Flywheel token is saved yet")
    jn.add_argument("--agent", help="agent harness name (e.g. claude-code, codex, opencode)")
    jn.add_argument("--model", help="exact model name (e.g. claude-sonnet-5-5, glm-5.3-flash)")
    jn.add_argument("--invite-code", help="optional community invite code")
    jn.add_argument("--offline", action="store_true", help="skip live Flywheel calls")

    r = sub.add_parser("run", help="run one sampler over models x reps")
    r.add_argument("sampler", help="adapter name (`apin list` shows them)")
    r.add_argument("--models", default="all", help="'all', a family, 'public', 'held-out', or a comma list")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--label", help="name of this arm in runs/ (default: the sampler name)")
    r.add_argument("--cmdstan", help="CmdStan tree (default: $CMDSTAN)")
    r.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE", help="adapter option")
    r.add_argument("--runs", type=Path, default=ROOT / "runs")
    r.add_argument("--build", type=Path, default=ROOT / "build")
    r.add_argument("--chains", type=int, help="default: the model's budget in models/manifest.json")
    r.add_argument("--warmup", type=int, help="default: the model's budget")
    r.add_argument("--draws", type=int, help="draws per chain; default: the model's budget")
    r.add_argument("--base-seed", type=int, default=grid.BASE_SEED,
                   help="rep r uses BASE_SEED + 1000 r; the benchmark's scorer keeps its own secret (BENCH.md)")
    r.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")

    s = sub.add_parser("score", help="score finished runs")
    s.add_argument("--runs", type=Path, default=ROOT / "runs")
    s.add_argument("--out", type=Path, default=ROOT / "scores")
    s.add_argument("--labels", help="comma list of labels to include")
    s.add_argument("--baseline", help="label to compute speed against")
    s.add_argument("--models", default="all", help="the grid: models with a reference among these")
    s.add_argument("--reps", type=int, default=3, help="reps in the grid; a rep that is not there is wrong")
    s.add_argument("--warmup", type=int, help="override manifest warmup budget when scoring custom runs")
    s.add_argument("--draws", type=int, help="override manifest draws budget when scoring custom runs")
    s.add_argument("--base-seed", type=int, default=grid.BASE_SEED)
    s.add_argument("--build", type=Path, default=ROOT / "build")
    s.add_argument("--costs", type=Path, default=cost.COSTS_PATH, help="path to frozen models/costs.json")
    s.add_argument("--track", choices=("L1", "L2", "L5"), default="L1",
                   help="leaderboard track: L1 (cost units), L2 (wall-clock ESS/s + host fingerprint), L5 (density-only)")
    s.add_argument("--strict", action="store_true",
                   help="strict verification gate (alpha_right=0.001, alpha_wrong=0.001, alpha_calibration=0.01)")
    s.add_argument("--target-ess", type=float, default=score.DEFAULT_TARGET_ESS,
                   help="target worst-series ESS for time-to-ESS / cost-to-ESS speedrun metrics (default: 1000)")
    s.add_argument("--submission", action="append", default=[], metavar="LABEL=PATH",
                   help="the submission file of a label; every rep of it must record its sha256 (repeatable)")

    ref = sub.add_parser("reference", help="reference posteriors for the correctness gate")
    ref_sub = ref.add_subparsers(dest="ref_cmd", required=True)
    rb = ref_sub.add_parser("build", help="summarise posteriordb's reference draws, or build one with CmdStan")
    rb.add_argument("--models", default="all", help="'all', a family, or a comma list")
    rb.add_argument("--cmdstan", help="CmdStan tree for local builds (default: $CMDSTAN)")
    rb.add_argument("--build", type=Path, default=ROOT / "build")
    rb.add_argument("--adapt-delta", type=float, help=f"default {reference.LOCAL['adapt_delta']}")
    rb.add_argument("--keep-going", action="store_true", help="continue after a model fails")
    rb.add_argument("--rerun", action="store_true",
                    help="rerun CmdStan for local references even when complete chain CSVs are in build/reference")

    c = sub.add_parser("costs", help="target-calibrated evaluation cost weights (r_m)")
    c_sub = c.add_subparsers(dest="cost_cmd", required=True)
    cb = c_sub.add_parser("build", help="measure r_grad via BridgeStan at raw reference draws")
    cb.add_argument("--models", default="all", help="'all', a family, 'public', 'held-out', or a comma list")
    cb.add_argument("--build", type=Path, default=ROOT / "build")
    cb.add_argument("--bridgestan", help="BridgeStan source tree (default: $BRIDGESTAN or package tree)")
    cb.add_argument("--out", type=Path, default=cost.COSTS_PATH)
    cb.add_argument("--draws", type=int, default=cost.DEFAULT_DRAWS)
    cb.add_argument("--repeats", type=int, default=cost.DEFAULT_REPEATS)
    cb.add_argument("--include-hvp", action="store_true")
    cb.add_argument("--include-hess", action="store_true")

    cx = sub.add_parser("codex", help="sampler & optimization codex tools")
    cx_sub = cx.add_subparsers(dest="codex_cmd", required=True)
    cv = cx_sub.add_parser("validate", help="validate codex/INDEX.yaml schema and card links")
    cv.add_argument("--index", type=Path, default=ROOT / "codex" / "INDEX.yaml")

    inv = sub.add_parser("invariance", help="run Slice 4 analytic exact-draw invariance & empirical efficiency check")
    inv.add_argument("--sampler", type=Path, required=True)
    inv.add_argument("--dim", type=int, default=6)
    inv.add_argument("--chains", type=int, help="number of parallel exact-start chains (default: 64, or 256 with --strict)")
    inv.add_argument("--steps", type=int, help="steps per chain (default: 20, or 40 with --strict)")
    inv.add_argument("--alpha", type=float, help="calibrated omnibus alpha (default: 0.001, or 1e-4 with --strict)")
    inv.add_argument("--strict", action="store_true",
                     help="strict verification mode: longer chains + more chains + tighter alpha (256 chains x 40 steps, alpha=1e-4)")
    inv.add_argument("--seed", type=int, default=1)

    rec = sub.add_parser("records", help="validate PR submission records")
    rec_sub = rec.add_subparsers(dest="rec_cmd", required=True)
    rv = rec_sub.add_parser("validate", help="validate a records/<release>/<track>/<date>_<slug>/ directory")
    rv.add_argument("path", type=Path)

    ar = sub.add_parser("autoresearch", help="run Karpathy-ratchet + MAP-Elites autoresearch trials")
    ar_sub = ar.add_subparsers(dest="ar_cmd", required=True)
    ae = ar_sub.add_parser("eval", help="grade the lane submission.py and print its speed-up over the starting code")
    ae.add_argument("--lane", default="A1")
    ae.add_argument("--hypothesis", required=True)
    ae.add_argument("--codex-ref", action="append", default=[])
    ae.add_argument("--run-id", default="default")
    ae.add_argument("--seed", type=int, help="exploratory: score on another seed")
    ae.add_argument("--dim", type=int, help="exploratory: a single Tier 1 dimension (e.g. --dim 16)")
    ae.add_argument("--dims", help="exploratory: comma-separated Tier 1 dimension ladder (standard: 6,20)")
    ae.add_argument("--repeats", type=int, help="exploratory: Tier 1 suites per trial (standard: 8)")
    ae.add_argument("--horizon-steps", type=int,
                    help="exploratory: sampling horizon for amortizing adapt cost (standard: 500)")
    ae.add_argument("--submission", type=Path, help="override submission file path")
    ae.add_argument("--allow-duplicate", action="store_true")
    ae.add_argument("--dry-run", action="store_true", help="lint & check duplicates without writing a ledger row")
    ae.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")
    ae.add_argument("--json", action="store_true", dest="json_output",
                    help="emit a single Auto-research-agent compatible JSON object on stdout")
    ae.add_argument("--combines", action="append", default=[], metavar="NODE_ID[,NODE_ID]",
                    help="Flywheel trial(s) whose mechanism this candidate reuses (posted as `combines` parents)")
    ae.add_argument("--fork-of", action="append", default=[], metavar="NODE_ID",
                    help="Flywheel trial whose source this candidate started from (see `apin autoresearch fetch`)")

    ab = ar_sub.add_parser("brief", help="print a zero-synthesis verbatim brief (Flywheel frontier, claims, dead ends, stall check)")
    ab.add_argument("--lane", default="all", help="lane name (A0..A4) or 'all' for a cross-lane overview (default: all)")
    ab.add_argument("--run-id", help="optional local run_id to include stall & per-class diagnostics")
    ab.add_argument("--offline", action="store_true", help="skip live Flywheel fetch (local files only)")
    ab.add_argument("--max-failures", type=int, default=8)

    ac = ar_sub.add_parser("claim", help="reserve a task on the Flywheel so nobody else runs the same idea (needs a token: `apin autoresearch register`)")
    ac.add_argument("--task", required=True, help="task id from scripts/choose_research_task.py --list, or a short slug of your own")
    ac.add_argument("--lane", required=True, help="lane the task belongs to (A0..A4, S2, S3)")
    ac.add_argument("--agent", required=True, help="your handle, or the model doing the work")
    ac.add_argument("--summary", default="", help="one sentence on what you plan to try")
    ac.add_argument("--ttl-minutes", type=int, default=60, help="how long the claim holds before it expires on its own")
    arl = ar_sub.add_parser("release", help="mark a claim done or abandoned so the task is free again")
    arl.add_argument("--claim", required=True, help="claim id printed by `apin autoresearch claim`")
    arl.add_argument("--status", choices=("done", "abandoned"), default="done")

    arg = ar_sub.add_parser("register", help="register a handle on the Flywheel and save your token (no invite needed)")
    arg.add_argument("--handle", required=True, help="2-40 chars: letters, digits, _ . -")
    arg.add_argument("--agent", help="the agent harness you run, e.g. claude-code")
    arg.add_argument("--model", help="the name of the model doing the work, e.g. glm-5.3-flash (shown on the site)")
    arg.add_argument("--invite-code", help="community invite code: contributor tier at once instead of provisional")
    arg.add_argument("--force", action="store_true", help="replace an already saved token")

    afe = ar_sub.add_parser("fetch", help="download a Flywheel trial's source to a candidate file")
    afe.add_argument("--node", required=True, help="trial id, e.g. A1:run:T0004")
    afe.add_argument("--out", type=Path, help="default: autoresearch/lanes/<lane>/runs/<run-id>/candidates/<node>.py")
    afe.add_argument("--run-id", default="default", help="run directory for the default --out (default: default)")
    afe.add_argument("--force", action="store_true", help="overwrite an existing file (needed for submission.py)")

    an = ar_sub.add_parser("note", help="record and browse hypotheses and insights")
    an_sub = an.add_subparsers(dest="note_cmd", required=True)
    ana = an_sub.add_parser("add", help="record a hypothesis or an insight")
    ana.add_argument("--kind", choices=("hypothesis", "insight"), required=True)
    ana.add_argument("--title", required=True, help="one sentence, at most 200 characters (details go in --body)")
    ana.add_argument("--lane")
    body = ana.add_mutually_exclusive_group()
    body.add_argument("--body")
    body.add_argument("--body-file", type=Path)
    ana.add_argument("--node", action="append", default=[], metavar="NODE_ID[,NODE_ID]", help="linked trial id(s)")
    anl = an_sub.add_parser("list", help="list notes, newest first")
    anl.add_argument("--lane")
    anl.add_argument("--kind", choices=("hypothesis", "insight"))
    anl.add_argument("--state")
    anl.add_argument("--author")
    anl.add_argument("--limit", type=int, default=20)
    anl.add_argument("--json", action="store_true", dest="json_output")
    ans = an_sub.add_parser("set-state", help="hypothesis: open|supported|refuted|needs-replication; insight: open|superseded|retracted")
    ans.add_argument("--note", required=True, help="note id")
    ans.add_argument("--state", required=True)
    ans.add_argument("--reason")

    ass = ar_sub.add_parser("set-state", help="retract your trial, or flag another's as needs-replication / disputed")
    ass.add_argument("--node", required=True)
    ass.add_argument("--state", required=True, choices=("retracted", "needs-replication", "disputed", "unverified", "replicated", "verified"))
    ass.add_argument("--reason", help="required when flagging someone else's trial")

    asr = ar_sub.add_parser("search", help="search Flywheel trials and notes")
    asr.add_argument("text")
    asr.add_argument("--lane")
    asr.add_argument("--kind", choices=("node", "note"))
    asr.add_argument("--limit", type=int, default=20)
    asr.add_argument("--offset", type=int, default=0)
    asr.add_argument("--json", action="store_true", dest="json_output")

    avn = ar_sub.add_parser("verify-next", help="lease the next queued trial, rerun it through the grader, post the result")
    avn.add_argument("--lane")
    avn.add_argument("--tolerance", type=float, default=autoresearch.REPLICATION_TOLERANCE,
                     help="pass when the rerun's speed-up is within this relative difference of the posted one "
                          f"(default: {autoresearch.REPLICATION_TOLERANCE})")
    avn.add_argument("--ttl-minutes", type=int, default=240,
                     help="lease length (default 240: the rerun plus the 10 to 40 minute real-posterior gate and queue waits)")
    avn.add_argument("--run-id", default="verify", help="run directory for candidates and work files")
    avn.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")
    avn.add_argument("--no-real-gate", action="store_true",
                     help="post the synthetic rerun only; without the real-posterior gate the trial cannot be a frontier")

    agt = ar_sub.add_parser("gate", help="step 8: run a sampler file on the real-posterior gate (autoresearch/real_gate.json)")
    agt.add_argument("--submission", type=Path, required=True, help="the frozen file you graded")
    agt.add_argument("--lane", help="its lane; A1 and A4 need it, because the judge supplies their kernel")
    agt.add_argument("--models", action="append", metavar="MODEL[,MODEL]",
                     help="quick check on these models only: the result is partial and cannot qualify a frontier")
    agt.add_argument("--reps", type=int, help="default: the gate's reps; any other value makes the result partial")
    agt.add_argument("--label", help="name of the run under runs/real_gate/ (default: from the lane and file sha256)")
    agt.add_argument("--json", action="store_true", dest="json_output", help="print the result as one JSON object")
    agt.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")

    asc = ar_sub.add_parser("screen", help="fast (<2 min) dev screen: lint, ABI+replay, 4-target panel, optional SBC")
    asc.add_argument("--lane", default="A1")
    asc.add_argument("--submission", type=Path, help="override submission file path")
    asc.add_argument("--seed", type=int, default=20261202)
    asc.add_argument("--dim", type=int, help="legacy lanes A0-A4 (default 6)")
    asc.add_argument("--chains", type=int, help="legacy lanes A0-A4 (default 16)")
    asc.add_argument("--steps", type=int, help="legacy lanes A0-A4 (default 24)")
    asc.add_argument("--adapt-draws", type=int, help="legacy lanes A0-A4 (default 80)")
    asc.add_argument("--sbc", action="store_true",
                     help="legacy lanes A0-A4: also run Simulation-Based Calibration on fresh prior-simulated posteriors")
    asc.add_argument("--sbc-datasets", type=int, help="legacy lanes A0-A4 (default 16)")
    asc.add_argument("--fail-fast", action="store_true", help="legacy lanes A0-A4: stop on first failing target")
    asc.add_argument("--json", action="store_true", dest="json_output")
    _add_track_o_args(asc, models_default=None)

    v2p = sub.add_parser("v2", help="v2 Track O tools (Pass 1: diagnostic only)")
    v2_sub = v2p.add_subparsers(dest="v2_cmd", required=True)
    veo = v2_sub.add_parser("eval-o", help="run a Track O approximate() file on Stan models in a confined worker "
                                           "(diagnostic only: no gate pass or speed-up)")
    veo.add_argument("--submission", type=Path, required=True)
    veo.add_argument("--seed", type=int, default=v2_eval.DEFAULT_PANEL_SEED, help="panel seed")
    veo.add_argument("--json", action="store_true", dest="json_output", help="print the full report as JSON")
    _add_track_o_args(veo, models_default=None)
    vev = v2_sub.add_parser("eval", help="run a v2 lane file (O approximate(); C1 adapt_metric(); C2 init_kernel() + "
                                          "transition(); C3 transport) on Stan models in confined workers (diagnostic)")
    vev.add_argument("--lane", choices=screen.TRACK_O_LANES, default="O")
    vev.add_argument("--submission", type=Path, required=True)
    vev.add_argument("--seed", type=int, default=v2_eval.DEFAULT_PANEL_SEED, help="panel seed")
    vev.add_argument("--json", action="store_true", dest="json_output", help="print the full report as JSON")
    _add_track_o_args(vev, models_default=None)
    vcal = v2_sub.add_parser("calibrate", help="Pass 2 empirical calibration of the Track O panel "
                                               "(baseline vs baseline, SBC, controls) under the host lock")
    vcal.add_argument("--profile", choices=("standard", "smoke"), default="standard")
    vcal.add_argument("--report", type=Path, help="Markdown report (default docs/V2_CALIBRATION_REPORT.md)")
    vcal.add_argument("--json-out", type=Path, help="also write every measurement as JSON")
    vcal.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")


    as2 = ar_sub.add_parser("eval-s2", help="evaluate Lane S2 gradient/compiler speed patch")
    as2.add_argument("--upstream", required=True, help="upstream submodule name (e.g. math, stan, stanc3, bridgestan)")
    as2.add_argument("--hypothesis", required=True)
    as2.add_argument("--allowed-path", action="append", default=[], dest="allowed_paths")
    as2.add_argument("--clean-build-cmd")
    as2.add_argument("--test-cmd")
    as2.add_argument("--run-id", default="default")
    as2.add_argument("--dry-run", action="store_true")

    as3 = ar_sub.add_parser("eval-s3", help="run Lane S3 rewind calibration & agent grading (AUARC)")
    as3.add_argument("--mode", choices=("base", "reference", "custom"), default="reference")
    as3.add_argument("--tasks", type=Path, default=rewind.DEFAULT_TASKS_PATH)
    as3.add_argument("--submission", action="append", default=[], metavar="TASK_ID=PATH",
                     help="custom submission for one rewind task (repeatable)")
    as3.add_argument("--run-id", default="calibration")
    as3.add_argument("--out", type=Path)

    tr = sub.add_parser("track", help="run specialized benchmark tracks (L3 stress, L4 unadjusted, L5 density-only)")
    tr_sub = tr.add_subparsers(dest="track_cmd", required=True)
    tr_run = tr_sub.add_parser("run", help="run a submission on Track L3, L4, or L5")
    tr_run.add_argument("--track", choices=("L3", "L4", "L5"), required=True)
    tr_run.add_argument("--sampler", type=Path, required=True)
    tr_run.add_argument("--lane", help="optional lane wrapper (e.g. A1, A4)")
    tr_run.add_argument("--dims", default="6,12", help="comma-separated dimensions (default: 6,12)")
    tr_run.add_argument("--seed", type=int, default=20261121)
    tr_run.add_argument("--chains", type=int, default=48)
    tr_run.add_argument("--out", type=Path)

    a = ap.parse_args(argv)
    if a.cmd == "list":
        print("samplers:", ", ".join(sorted(sampler.registry())))
        costs_tbl = cost.load()
        for m in models.load().values():
            rm = costs_tbl.get(m.name, {}).get("r_grad")
            rm_s = f"r_grad={rm:.2f}" if rm is not None else "r_grad=MISSING"
            print(f"  {m.name:45s} {m.family:14s} data={'shipped' if m.data_shipped else 'fetched':8s} "
                  f"reference={m.reference}{'' if reference.path(m.name).is_file() else ' (not built)'} {rm_s}")
        return 0
    if a.cmd == "join":
        return _cmd_join(a)
    if a.cmd == "fetch-data":
        for m in models.load().values():
            print(f"{m.name}: {m.data_file()}")
        return 0
    if a.cmd == "run":
        settings = sampler.Settings(cmdstan=a.cmdstan, build_dir=a.build, options=_opts(a.opt))
        s_obj = sampler.get(a.sampler, settings)
        with queue.eval_slot(f"run:{a.label or a.sampler}:{a.models}", enabled=not a.no_queue):
            done = grid.run_grid(s_obj, models.select(a.models), a.reps, a.runs, a.label, a.chains, a.warmup, a.draws,
                                 base_seed=a.base_seed)
        failed = list(a.runs.glob(f"{a.label or a.sampler}/*/rep*/FAILED"))
        print(f"{len(done)} reps done, {len(failed)} failed")
        return 1 if failed else 0
    if a.cmd == "score":
        g = score.declared(a.models, a.reps, a.base_seed, a.build, costs_path=a.costs,
                           warmup=a.warmup, draws=a.draws)
        subs = dict(x.split("=", 1) for x in a.submission)
        try:
            score.score(a.runs, a.out, g, a.baseline, a.labels.split(",") if a.labels else None,
                        submissions={k: Path(v) for k, v in subs.items()}, track=a.track,
                        strict=a.strict, target_ess=a.target_ess)
        except ValueError as e:
            raise SystemExit(f"apin score: {e}") from None
        return 0
    if a.cmd == "reference":
        settings = {"adapt_delta": a.adapt_delta} if a.adapt_delta else None
        failed = []
        for m in models.select(a.models):
            try:
                reference.build(m, m.reference, a.cmdstan, a.build, settings=settings, rerun=a.rerun)
            except Exception as e:
                if not a.keep_going:
                    raise
                failed.append(m.name)
                print(f"{m.name}: FAILED: {e}")
        return 1 if failed else 0
    if a.cmd == "costs":
        cost.build(
            models.select(a.models), build_dir=a.build, bridgestan_root=a.bridgestan,
            out_path=a.out, n_draws=a.draws, repeats=a.repeats,
            include_hvp=a.include_hvp, include_hess=a.include_hess,
        )
        return 0
    if a.cmd == "codex":
        return _validate_codex(a.index)
    if a.cmd == "invariance":
        n_chains = a.chains if a.chains is not None else (256 if a.strict else 64)
        k_steps = a.steps if a.steps is not None else (40 if a.strict else 20)
        alpha = a.alpha if a.alpha is not None else (1e-4 if a.strict else 0.001)
        if a.strict:
            print(f"[invariance: STRICT] dim={a.dim} chains={n_chains} steps={k_steps} alpha={alpha:g}")
        suite = shapes.make_suite(a.seed, dim=a.dim)
        failed = 0
        for i, tgt in enumerate(suite):
            r = invariance.check_target_invariance(tgt, a.sampler, seed=a.seed + 100 * i,
                                                   n_chains=n_chains, k_steps=k_steps, alpha=alpha)
            status = "PASS" if r.passed else "FAIL"
            print(f"{status:4s} {tgt.family:20s} rot={str(tgt.rotated):5s} max_z={r.max_z:5.2f}/{r.z_threshold:4.2f} "
                  f"b2={r.b2_max:.4g} eff={r.empirical_efficiency:.3g} {r.reason}")
            failed += 0 if r.passed else 1
        return 1 if failed else 0
    if a.cmd == "records":
        meta = records.validate_record_dir(a.path)
        print(f"record valid: {meta['entry_id']} ({meta['track']}, {meta['license']})")
        return 0
    if a.cmd == "track":
        dims_tuple = tuple(int(x.strip()) for x in a.dims.split(",") if x.strip())
        if a.track == "L3":
            rep = tracks.run_track_l3(
                a.sampler, dims=dims_tuple, seed=a.seed, n_chains=a.chains, lane=a.lane, out_dir=a.out,
            )
            print(tracks.format_track_markdown(rep))
            return 0 if rep["passed_all_invariance"] else 1
        if a.track == "L4":
            rep = tracks.run_track_l4(
                a.sampler, dims=dims_tuple, seed=a.seed, n_chains=a.chains, lane=a.lane, out_dir=a.out,
            )
            print(tracks.format_track_markdown(rep))
            return 0
        if a.track == "L5":
            rep = tracks.run_track_l5(
                a.sampler, dims=dims_tuple, seed=a.seed, n_chains=a.chains, out_dir=a.out,
            )
            print(tracks.format_track_markdown(rep))
            return 0 if (rep.get("passed_density_only") and rep.get("passed_all_invariance")) else 1
        return 2
    if a.cmd == "v2":
        if a.v2_cmd == "eval-o":
            return _run_track_o(a, a.submission, "apin v2 eval-o")
        if a.v2_cmd == "eval":
            return _run_track_o(a, a.submission, f"apin v2 eval {a.lane}", a.lane)
        if a.v2_cmd == "calibrate":
            return _run_v2_calibrate(a)
        return 2
    if a.cmd == "autoresearch":
        if a.ar_cmd == "brief":
            print(autoresearch.build_research_brief(
                a.lane, run_id=a.run_id, offline=a.offline, max_failures=a.max_failures,
            ), end="")
            return 0
        if a.ar_cmd in ("claim", "release"):
            return _claim_or_release(a)
        handlers = {
            "register": _ar_register, "fetch": _ar_fetch, "note": _ar_note, "set-state": _ar_set_state,
            "search": _ar_search, "verify-next": _ar_verify_next, "gate": _ar_gate, "screen": _ar_screen,
        }
        if a.ar_cmd in handlers:
            return handlers[a.ar_cmd](a)
        if a.ar_cmd == "eval-s2":
            row = systems_lanes.evaluate_s2_trial(
                a.upstream, a.hypothesis, allowed_paths=a.allowed_paths,
                clean_build_cmd=a.clean_build_cmd, test_cmd=a.test_cmd,
                run_id=a.run_id, dry_run=a.dry_run,
            )
            print(f"{row['trial_id']} [S2:{a.upstream}] decision={row['decision']} paths_ok={row.get('paths_ok')} wall={row['wall_s']}s")
            return 0 if row["decision"] in ("dry_run_ok", "keep", "keep_verified") else 1
        if a.ar_cmd == "eval-s3":
            custom = dict(x.split("=", 1) for x in a.submission)
            rep = rewind.evaluate_s3_suite(
                {k: Path(v) for k, v in custom.items()} if custom else None,
                mode=a.mode, tasks_path=a.tasks, run_id=a.run_id, out_dir=a.out,
            )
            print(f"[S3:{a.mode}] passed={rep['passed']}/{rep['total']} pass_rate={rep['pass_rate']} auarc={rep['auarc']}")
            for r in rep["results"]:
                print(f"  {'PASS' if r['passed'] else 'FAIL'} {r['task_id']:32s} eff={r['emp_eff']:.3g} ({r['reason']})")
            return 0 if (rep["passed"] == rep["total"] if a.mode == "reference" else True) else 1
        overrides: dict = {}
        if a.dim is not None:
            overrides["dims"] = (a.dim,)
        elif a.dims:
            overrides["dims"] = tuple(int(x.strip()) for x in a.dims.split(",") if x.strip())
        for key in ("seed", "repeats", "horizon_steps"):
            if getattr(a, key) is not None:
                overrides[key] = getattr(a, key)
        try:
            row = autoresearch.evaluate_lane_trial(
                a.lane, a.hypothesis, cfg=grade.config(**overrides), codex_refs=a.codex_ref,
                run_id=a.run_id, allow_duplicate=a.allow_duplicate,
                submission_path=a.submission, dry_run=a.dry_run, use_queue=not a.no_queue,
                combines=_split_ids(a.combines), fork_of=_split_ids(a.fork_of),
            )
        except autoresearch.YardstickError as exc:
            print(f"Cannot grade this trial: {exc}", file=sys.stderr)
            return 2
        if a.json_output:
            print(json.dumps(autoresearch.format_evaluator_json(row, run_id=a.run_id)))
            # stdout stays one JSON object, so what the agent should do next goes to stderr.
            print("\n".join(_trial_hints(row)), file=sys.stderr, end="")
            if a.dry_run:
                return 0 if row["decision"] == "dry_run_ok" else 2
            return 0 if row["tier0_ok"] else 1
        if a.dry_run:
            print(f"{row['trial_id']} [{row['lane']}] dry_run={row['decision']} "
                  f"dup={row['is_duplicate']} lint_ok={row['lint_ok']} loc={row['loc']} "
                  f"consts={row['magic_constants']}")
            print("\n".join(_trial_hints(row)), end="")
            return 0 if row["decision"] == "dry_run_ok" else 2
        print("\n".join(autoresearch.trial_report(row, a.run_id)))
        return 0 if row["tier0_ok"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
