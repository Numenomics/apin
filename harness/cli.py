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
import tempfile
from pathlib import Path

from . import (
    autoresearch, cost, flywheel, grid, models, queue, real_gate, records, reference, rewind, sampler, score,
    screen, systems_lanes, v2_eval,
)
from .cli_ops import doctor as _doctor_ops
from .cli_ops import insights as _insights_ops
from .cli_ops import v2_ops as _v2_ops
from .cli_ops import v3_ops as _v3_ops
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
    """Lease the next queued trial, compute the verifier's own v2 verdict on the official panel and
    post it with every verifier-owned field (real_gate.flywheel_fields)."""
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
    raw_node_id = lease.get("node_id")
    if not raw_node_id:
        print(
            "Flywheel returned a v3 submission lease rather than a legacy v2 node lease; "
            "`apin autoresearch verify-next` is retired for Flywheel v3 (see join.txt).",
            file=sys.stderr,
        )
        return 1
    node_id = str(raw_node_id)
    try:
        lane = _local_lane(lease.get("lane") or node.get("lane"))
    except ValueError as exc:
        print(f"Cannot rerun {node_id}: {exc}. The lease expires on its own.", file=sys.stderr)
        return 1
    if lane not in autoresearch.POSTERIOR_LANES:
        print(f"{node_id} is on lane {lane}, which has no verifier rerun; no result posted.", file=sys.stderr)
        return 1
    print(f"Leased {node_id} (lane {lane}, claimed speedup={node.get('claimed_speedup')}, yardstick={node.get('yardstick')}) "
          f"until {lease.get('lease_expires_at')}.")
    try:
        meta, source = _fetch_source(node_id)
    except flywheel.FlywheelError as exc:
        print(f"Could not fetch its source: {_refusal(exc)}. The lease expires on its own.", file=sys.stderr)
        return 1
    # A private directory per lease: two verifiers (or two node ids that sanitize alike) never
    # share a candidate path, so nothing can replace the file between the fetch and the snapshot.
    parent = ROOT / "autoresearch" / "lanes" / lane / "runs" / a.run_id
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{_safe_name(node_id)}-", dir=parent))
    cand = work / "candidate.py"
    cand.write_bytes(source.encode("utf-8"))
    source_sha = str(meta["sha256"])  # checked by _fetch_source; the Flywheel refuses a changed subject (409)
    try:
        outcome = autoresearch.rerun_for_verification(
            cand, lane, claimed_speedup=node.get("claimed_speedup"), work_dir=work / "work",
            use_queue=not a.no_queue)
    except Exception as exc:  # a crash or SetupError of the evaluator is not evidence against the trial
        print(f"The verifier's evaluation did not finish ({type(exc).__name__}: {exc}); no result posted, "
              f"so the trial stays in the queue. The lease expires at {lease.get('lease_expires_at')}.", file=sys.stderr)
        return 1
    gate = outcome["gate"]
    evaluated = gate.get("source_sha256")
    if evaluated != source_sha:
        print(f"The verifier evaluated source sha256={evaluated}, not the fetched {source_sha}; no result posted, "
              f"so the trial stays in the queue. The lease expires at {lease.get('lease_expires_at')}.", file=sys.stderr)
        return 1
    print(real_gate.table(gate))
    print(real_gate.summary_line(gate))
    note = str(outcome.get("reason") or "")[:1000]
    try:
        flywheel.verify_result(node_id, str(lease.get("lease_token")), outcome["passed"],
                               metrics=outcome["metrics"], note=note or None, source_sha256=source_sha,
                               **outcome["verdict"])
    except flywheel.FlywheelError as exc:
        print(f"The Flywheel refused the result: {_refusal(exc)}", file=sys.stderr)
        return 1
    verdict = "replicated" if outcome["passed"] else "disputed"
    print(f"{node_id}: verifier {'PASSED' if outcome['passed'] else 'FAILED'} ({outcome.get('reason')}); "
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
    except real_gate.SetupError as exc:
        print(f"SETUP ERROR (no candidate verdict): {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"The real-posterior gate did not finish: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if a.json_output:
        print(json.dumps(res))
        return 0
    print(real_gate.table(res))
    print(real_gate.summary_line(res))
    sp = res.get("raw_speedup")
    print(f"outcome={res['outcome']} speedup={'n/a' if sp is None else f'{sp:.4g}x'} "
          f"ci=[{res.get('ci_low')}, {res.get('ci_high')}] sbc={res.get('sbc_passed')} "
          f"invariance={res.get('invariance_passed')} baseline={res.get('baseline_source')} "
          f"tier={res.get('capability_tier', 'grad')} yardstick={res.get('yardstick')}")
    print(f"Reports: {res['work_dir']}")
    return 0 if res.get("passed") else 1


_o_budget = _v2_ops.o_budget
_given = _v2_ops.given
_output_alias_error = _v2_ops.output_alias_error
_stdout_to_stderr = _v2_ops.stdout_to_stderr
_track_o_arg_error = _v2_ops.track_o_arg_error
_run_track_o = _v2_ops.run_track_o
_track_o_evaluate = _v2_ops.track_o_evaluate
_emit_report = _v2_ops.emit_report
_run_v2_invariance = _v2_ops.run_v2_invariance
_ar_eval_s = _v2_ops.ar_eval_s
_add_track_o_args = _v2_ops.add_track_o_args
_discard_stream = _v2_ops.discard_stream
_err = _v2_ops.err


def _run_v2_calibrate(a: argparse.Namespace) -> int:
    return _v2_ops.run_v2_calibrate(a, root=ROOT)


def _ar_screen(a: argparse.Namespace) -> int:
    return _v2_ops.ar_screen(a, root=ROOT)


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
    if lane in autoresearch.POSTERIOR_LANES:
        print(f"\n## Quickstart Commands (lane {lane})")
        print(f"1. Diagnostic screen:  uv run apin autoresearch screen --lane {lane}")
        print(f"2. Official eval:      uv run apin autoresearch eval --lane {lane} --run-id <handle>_{lane.lower()} "
              "--hypothesis \"...\"")
        print("3. Verify others:      uv run apin autoresearch verify-next")
    elif lane == "S":
        print("\n## Quickstart Commands (lane S)")
        print("1. Rewind calibration: uv run apin autoresearch eval-s rewind --mode reference")
        print("2. Engine patch:       uv run apin autoresearch eval-s engine --upstream <name> --allowed-path <prefix> "
              "--hypothesis \"...\" --dry-run")
    return 0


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


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="apin")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list samplers and models")
    sub.add_parser("fetch-data", help="download and verify any model data not shipped in data/")

    doc = sub.add_parser("doctor", help="check Python/BridgeStan/sandbox/manifest/Flywheel readiness")
    doc.add_argument("--offline", action="store_true", help="skip live Flywheel health check")
    doc.add_argument("--json", action="store_true", dest="json_output")

    jn = sub.add_parser("join", help="one-command agent onboarding: register (optional), print sanitized lane brief, show quickstart")
    jn.add_argument("--lane", default="O", help="lane to join (O, C1, C2, C3, S, or all; default: O)")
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

    rec = sub.add_parser("records", help="validate PR submission records")
    rec_sub = rec.add_subparsers(dest="rec_cmd", required=True)
    rv = rec_sub.add_parser("validate", help="validate a records/<release>/<track>/<date>_<slug>/ directory")
    rv.add_argument("path", type=Path)

    ar = sub.add_parser("autoresearch", help="run Karpathy-ratchet + MAP-Elites autoresearch trials")
    ar_sub = ar.add_subparsers(dest="ar_cmd", required=True)
    ae = ar_sub.add_parser("eval", help="evaluate the lane submission.py on the official panel and print its speed-up over start.py "
                               "(over start_density_only.py for a requires = [] submission on lane O or C2)")
    ae.add_argument("--lane", default="O", choices=autoresearch.POSTERIOR_LANES)
    ae.add_argument("--hypothesis", required=True)
    ae.add_argument("--codex-ref", action="append", default=[])
    ae.add_argument("--run-id", default="default")
    ae.add_argument("--models", action="append", metavar="MODEL[,MODEL]",
                    help="exploratory: a partial panel of these models (never kept, no speed-up)")
    ae.add_argument("--reps", type=int, help="exploratory: replicates per model (official: the gate's reps)")
    ae.add_argument("--seed", type=int, help="exploratory: another panel seed")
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
    ab.add_argument("--lane", default="all", help="lane name (O, C1, C2, C3, S) or 'all' for a cross-lane overview (default: all)")
    ab.add_argument("--run-id", help="optional local run_id to include stall & per-model diagnostics")
    ab.add_argument("--offline", action="store_true", help="skip live Flywheel fetch (local files only)")
    ab.add_argument("--max-failures", type=int, default=8)

    ac = ar_sub.add_parser("claim", help="reserve a task on the Flywheel so nobody else runs the same idea (needs a token: `apin autoresearch register`)")
    ac.add_argument("--task", required=True, help="task id from scripts/choose_research_task.py --list, or a short slug of your own")
    ac.add_argument("--lane", required=True, help="lane the task belongs to (O, C1, C2, C3, S)")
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
    afe.add_argument("--node", required=True, help="trial id, e.g. C1:run:T0004")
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

    avn = ar_sub.add_parser("verify-next", help="lease the next queued trial, evaluate it on the official panel, post the verdict")
    avn.add_argument("--lane", choices=autoresearch.POSTERIOR_LANES)
    avn.add_argument("--ttl-minutes", type=int, default=240,
                     help="lease length (default 240: the official panel, the baseline and queue waits)")
    avn.add_argument("--run-id", default="verify", help="run directory for candidates and work files")
    avn.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")

    agt = ar_sub.add_parser("gate", help="step 8: a lane file on the official panel against start.py, or start_density_only.py "
                                                  "for a requires = [] file on lane O or C2 (autoresearch/real_gate.json)")
    agt.add_argument("--submission", type=Path, required=True, help="the frozen file you graded")
    agt.add_argument("--lane", required=True, choices=autoresearch.POSTERIOR_LANES, help="its posterior lane")
    agt.add_argument("--models", action="append", metavar="MODEL[,MODEL]",
                     help="quick check on these models only: the result is partial and cannot qualify a frontier")
    agt.add_argument("--reps", type=int, help="default: the gate's reps; any other value makes the result partial")
    agt.add_argument("--label", help="name of the run under runs/real_gate/ (default: from the lane and file sha256)")
    agt.add_argument("--json", action="store_true", dest="json_output", help="print the result as one JSON object")
    agt.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")

    asc = ar_sub.add_parser("screen", help="fast diagnostic screen of a posterior lane file (no gate pass or speed-up)")
    asc.add_argument("--lane", default="O", choices=screen.TRACK_O_LANES)
    asc.add_argument("--submission", type=Path, help="override submission file path")
    asc.add_argument("--seed", type=int, default=v2_eval.DEFAULT_PANEL_SEED, help="panel seed")
    asc.add_argument("--json", action="store_true", dest="json_output")
    _add_track_o_args(asc, models_default=None)

    v2p = sub.add_parser("v2", help="v2 lane tools: diagnostic eval, C2 invariance gate, panel calibration")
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


    vin = v2_sub.add_parser("invariance", help="the C2 exact-draw invariance and dispersed-start mixing gate "
                                               "on analytic targets, in confined workers")
    vin.add_argument("--submission", type=Path, required=True, help="a C2 file (init_kernel + transition)")
    vin.add_argument("--seed", type=int, default=20261202)
    vin.add_argument("--dim", type=int, default=6)
    vin.add_argument("--json", action="store_true", dest="json_output")

    v3p = sub.add_parser("v3", help="apin v3 universal arena tools: slice0, arenas, sciml, optimum, pde, yardstick, publish")
    v3_sub = v3p.add_subparsers(dest="v3_cmd", required=True)
    v3s0 = v3_sub.add_parser("slice0", help="run the Slice 0 acceptance proof and S(b, r) scorecard")
    v3s0.add_argument("--no-stan", action="store_true", help="skip the BridgeStan case (fast offline exact-truth proof)")
    v3s0.add_argument("--runs", type=int, default=6, help="independent runs per case (default: 6)")
    v3s0.add_argument("--seed", type=int, default=20261201, help="base RNG seed")

    v3ar = v3_sub.add_parser("arenas", help="run Slice 3 evidence, repeated(K), and audit arenas")
    v3ar.add_argument("--arena", choices=("evidence", "repeated", "audit", "all"), default="all")
    v3ar.add_argument("--evidence-reps", type=int, default=5, help="replicates per evidence case (default: 5)")
    v3ar.add_argument("--repeated-eval", type=int, default=40, help="held-out datasets per repeated family (default: 40)")
    v3ar.add_argument("--audit-clean", type=int, default=150, help="clean null datasets for audit FPR UCB (default: 150)")

    v3sci = v3_sub.add_parser("sciml", help="run Slice 5 SciML ODE/PDE Frontier suite and multi-fidelity benchmarks")
    v3sci.add_argument("--draws", type=int, default=120, help="posterior draws per contender run (default: 120)")
    v3sci.add_argument("--warmup", type=int, default=40, help="warmup steps per contender run (default: 40)")
    v3sci.add_argument("--straggler-proposals", type=int, default=64, help="proposals for straggler survivorship demo (default: 64)")
    v3sci.add_argument("--no-jax", action="store_true", help="skip optional JAX+Diffrax FP64 parity and JIT/vmap checks")
    v3sci.add_argument("--seed", type=int, default=20260505, help="base RNG seed")
    v3sci.add_argument("--write-report", type=Path, default=None, help="optional markdown report output path")

    v3opt = v3_sub.add_parser("optimum", help="run Slice 6 Global Non-Convex & Certified Optimization arena")
    v3opt.add_argument("--reps", type=int, default=5, help="independent runs per case (default: 5)")
    v3opt.add_argument("--seed", type=int, default=202606, help="base RNG seed")

    v3pde = v3_sub.add_parser("pde", help="run Slice 6 High-D Forward PDE (12D-20D) arena")
    v3pde.add_argument("--reps", type=int, default=4, help="independent runs per case (default: 4)")
    v3pde.add_argument("--interior", type=int, default=48, help="held-out interior verifier points (default: 48)")
    v3pde.add_argument("--boundary", type=int, default=16, help="held-out boundary verifier points (default: 16)")
    v3pde.add_argument("--seed", type=int, default=202660, help="base RNG seed")

    v3yd = v3_sub.add_parser("yardstick", help="compute DuoDiscover noise-filtered Kendall's tau FidelityReport on a JSONL ledger")
    v3yd.add_argument("--file", type=Path, required=True, help="path to JSONL ledger file")
    v3yd.add_argument("--min-resolved-pairs", type=int, default=3)
    v3yd.add_argument("--drift-threshold", type=float, default=0.5)
    v3yd.add_argument("--noise-multiplier", type=float, default=1.0)
    v3yd.add_argument("--json", action="store_true", dest="json_output")

    v3pub = v3_sub.add_parser("publish", help="post a v3 submission JSON payload to Flywheel POST /api/submissions")
    v3pub.add_argument("--file", type=Path, required=True, help="path to v3 submission JSON file")
    v3pub.add_argument("--summary", help="standalone overall elevator-pitch summary of the complete method (<= 600 chars)")
    v3pub.add_argument("--delta", help="elevator-pitch summary of what changed over parent(s) (<= 280 chars)")
    v3pub.add_argument("--parent", help="parent submission id for DAG lineage")
    v3pub.add_argument("--source", type=Path, help="optional source file to attach for independent verification")
    v3pub.add_argument("--artifact-ref", help="optional pinned repo/commit/bundle URI for multi-file or GPU verification")
    v3pub.add_argument("--url", help="override APIN_FLYWHEEL_URL")
    v3pub.add_argument("--token", help="override APIN_FLYWHEEL_TOKEN")
    v3pub.add_argument("--dry-run", action="store_true", help="validate payload locally without sending HTTP")
    v3pub.add_argument("--json", action="store_true", dest="json_output")

    aes = ar_sub.add_parser("eval-s", help="lane S (systems): an engine patch or the rewind suite")
    aes_sub = aes.add_subparsers(dest="s_part", required=True)
    se = aes_sub.add_parser("engine", help="evaluate an upstream gradient/compiler speed patch")
    se.add_argument("--upstream", required=True, help="upstream submodule name (e.g. math, stan, stanc3, bridgestan)")
    se.add_argument("--hypothesis", required=True)
    se.add_argument("--allowed-path", action="append", default=[], dest="allowed_paths")
    se.add_argument("--clean-build-cmd")
    se.add_argument("--test-cmd")
    se.add_argument("--run-id", default="default")
    se.add_argument("--dry-run", action="store_true")
    sr = aes_sub.add_parser("rewind", help="the rewind suite: calibration (base, reference) or a custom fix")
    sr.add_argument("--mode", choices=("base", "reference", "custom"), default="reference")
    sr.add_argument("--tasks", type=Path, default=rewind.DEFAULT_TASKS_PATH)
    sr.add_argument("--submission", action="append", default=[], metavar="TASK_ID=PATH",
                    help="custom submission for one rewind task (repeatable)")
    sr.add_argument("--run-id", default="calibration")
    sr.add_argument("--out", type=Path)

    amem = ar_sub.add_parser("memory", help="structured cross-lane negative memory (Flywheel + local ledgers + lane notes)")
    amem.add_argument("--lane", help="optional lane filter (O, C1, C2, C3, S)")
    amem.add_argument("--failure-mode", dest="failure_mode",
                      choices=("invariance_failed", "sbc_failed", "class_floor_broken", "real_gate_failed", "disputed", "retracted", "discarded"))
    amem.add_argument("--limit", type=int, default=30)
    amem.add_argument("--offline", action="store_true", help="skip Flywheel query and read local records only")
    amem.add_argument("--out", type=Path, help="optional path to write a compact JSONL negative-memory mirror")
    amem.add_argument("--json", action="store_true", dest="json_output")

    apar = ar_sub.add_parser("pareto", help="multi-objective Pareto frontier per lane from Flywheel")
    apar.add_argument("--lane", help="optional lane filter (O, C1, C2, C3)")
    apar.add_argument("--json", action="store_true", dest="json_output")

    acmp = ar_sub.add_parser("compose", help="compose C1 + C2 (+ optional C3) files into a Track O submission")
    acmp.add_argument("--c1", type=Path, help="path to C1 warmup submission (default: C1/start.py)")
    acmp.add_argument("--c2", type=Path, help="path to C2 kernel submission (default: C2/start.py)")
    acmp.add_argument("--c3", type=Path, help="optional path to C3 transport submission")
    acmp.add_argument("--warmup-fraction", type=float, default=0.50, dest="warmup_fraction")
    acmp.add_argument("--out", type=Path, help="output path for composed Track O submission")
    acmp.add_argument("--ablation-dir", type=Path, dest="ablation_dir",
                      help="write full ablation matrix of composed variants into this directory")
    acmp.add_argument("--json", action="store_true", dest="json_output")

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
    if a.cmd == "doctor":
        return _doctor_ops.cmd_doctor(a, root=ROOT)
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
    if a.cmd == "records":
        meta = records.validate_record_dir(a.path)
        print(f"record valid: {meta['entry_id']} ({meta['track']}, {meta['license']})")
        return 0
    if a.cmd == "v2":
        if a.v2_cmd == "eval-o":
            return _run_track_o(a, a.submission, "apin v2 eval-o")
        if a.v2_cmd == "eval":
            return _run_track_o(a, a.submission, f"apin v2 eval {a.lane}", a.lane)
        if a.v2_cmd == "calibrate":
            return _run_v2_calibrate(a)
        if a.v2_cmd == "invariance":
            return _run_v2_invariance(a)
        return 2
    if a.cmd == "v3":
        if a.v3_cmd == "slice0":
            return _v3_ops.cmd_v3_slice0(a)
        if a.v3_cmd == "arenas":
            return _v3_ops.cmd_v3_arenas(a, root=ROOT)
        if a.v3_cmd == "sciml":
            return _v3_ops.cmd_v3_sciml(a, root=ROOT)
        if a.v3_cmd == "optimum":
            return _v3_ops.cmd_v3_optimum(a)
        if a.v3_cmd == "pde":
            return _v3_ops.cmd_v3_pde(a)
        if a.v3_cmd == "yardstick":
            return _v3_ops.cmd_v3_yardstick(a)
        if a.v3_cmd == "publish":
            return _v3_ops.cmd_v3_publish(a)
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
        if a.ar_cmd == "eval-s":
            return _ar_eval_s(a)
        if a.ar_cmd == "memory":
            return _insights_ops.cmd_ar_memory(a, root=ROOT)
        if a.ar_cmd == "pareto":
            return _insights_ops.cmd_ar_pareto(a)
        if a.ar_cmd == "compose":
            return _insights_ops.cmd_ar_compose(a, root=ROOT)
        try:
            row = autoresearch.evaluate_lane_trial(
                a.lane, a.hypothesis, models=_split_ids(a.models) or None, reps=a.reps, panel_seed=a.seed,
                codex_refs=a.codex_ref,
                run_id=a.run_id, allow_duplicate=a.allow_duplicate,
                submission_path=a.submission, dry_run=a.dry_run, use_queue=not a.no_queue,
                combines=_split_ids(a.combines), fork_of=_split_ids(a.fork_of),
            )
        except real_gate.SetupError as exc:
            print(f"SETUP ERROR (no candidate verdict, no row written): {exc}", file=sys.stderr)
            return 2
        if a.json_output:
            print(json.dumps(autoresearch.format_evaluator_json(row, run_id=a.run_id)))
            # stdout stays one JSON object, so what the agent should do next goes to stderr.
            print("\n".join(_trial_hints(row)), file=sys.stderr, end="")
            if a.dry_run:
                return 0 if row["decision"] == "dry_run_ok" else 2
            return 0 if row.get("outcome") == "passed" else 1
        if a.dry_run:
            print(f"{row['trial_id']} [{row['lane']}] dry_run={row['decision']} "
                  f"dup={row['is_duplicate']} lint_ok={row['lint_ok']} loc={row['loc']} "
                  f"consts={row['magic_constants']}")
            print("\n".join(_trial_hints(row)), end="")
            return 0 if row["decision"] == "dry_run_ok" else 2
        print("\n".join(autoresearch.trial_report(row, a.run_id)))
        return 0 if row.get("outcome") == "passed" else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
