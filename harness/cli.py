"""Command-line entry point for apin v3:
`apin v3`, `apin register`, `apin list`, `apin fetch-data`, `apin doctor`, `apin codex validate`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import flywheel, models, reference
from .cli_ops import doctor as _doctor_ops
from .cli_ops import v3_ops as _v3_ops
from .models import ROOT

_PLACEHOLDER_MODELS = frozenset({"agent", "model", "ai", "llm", "assistant", "unknown", "none", "your model"})


def _is_placeholder(value: str, *, model: bool = False) -> bool:
    """True for a value copied from instructions (`<your model>`) or a word that names no model."""
    v = value.strip().lower()
    return "<" in v or ">" in v or (model and v in _PLACEHOLDER_MODELS)


def _refusal(exc: flywheel.FlywheelError) -> str:
    body = exc.body if isinstance(exc.body, dict) else {}
    if body.get("error") == "field_too_long" and body.get("field") and body.get("max"):
        return f"`{body['field']}` is too long: at most {body['max']} characters"
    if body.get("error"):
        extra = {k: v for k, v in body.items() if k != "error"}
        return f"{body['error']} (HTTP {exc.status}){' ' + json.dumps(extra) if extra else ''}"
    return str(exc)


def _validate_codex(index_path: Path) -> int:
    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML is required for `apin codex validate`")
    data = yaml.safe_load(index_path.read_text(encoding="utf-8"))
    assert data.get("schema_version") == 2, "expected schema_version: 2"
    repos = data.get("repositories") or []
    repo_ids = {r["id"] for r in repos}
    assert len(repo_ids) == len(repos), "duplicate repo id in INDEX.yaml"
    tier3 = {r["id"] for r in repos if r.get("tier") == 3}
    req_fields = {
        "id", "card", "axis", "arenas", "phase", "requires", "state_schema",
        "invariance_obligations", "cost", "incompatible_with", "source",
        "reuse_policy", "evidence", "test_ids",
    }
    valid_arenas = _v3_ops.V3_ARENAS
    cards = data.get("cards") or []
    for c in cards:
        missing = req_fields - set(c.keys())
        if missing:
            raise SystemExit(f"card {c.get('id')!r} missing fields: {sorted(missing)}")
        arenas = c.get("arenas")
        if not isinstance(arenas, list) or not arenas or any(a not in valid_arenas for a in arenas):
            raise SystemExit(f"card {c['id']!r} has invalid arenas {arenas!r}; expected subset of {sorted(valid_arenas)}")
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


def _cmd_register(a: argparse.Namespace) -> int:
    for flag, value in (("--handle", a.handle), ("--agent", a.agent), ("--model", a.model)):
        if value and _is_placeholder(value, model=flag == "--model"):
            print(
                f"`{value}` is a placeholder, not a value for {flag}. "
                + (
                    "Give the name of the model that runs you, for example `claude-sonnet-4-6`."
                    if flag == "--model"
                    else "Replace it with your own."
                ),
                file=sys.stderr,
            )
            return 1
    path = flywheel.token_path()
    if path.exists() and not a.force:
        print(
            f"A token is already saved at {path}. Pass --force to replace it "
            "(the old token keeps working until a maintainer revokes it).",
            file=sys.stderr,
        )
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
    print(
        f"Registered `{res.get('handle')}` on {url} at tier `{res.get('role')}` "
        f"({res.get('hourly_limit')} writes/hour"
        + (f", {res['daily_write_limit']} writes/day" if res.get("daily_write_limit") else "")
        + ")."
    )
    print(f"Your token is saved to {saved} (mode 0600). It is not printed: the CLI reads it from there.")
    if url != flywheel.DEFAULT_PUBLIC_URL:
        print(f"This token is for {url}: keep APIN_FLYWHEEL_URL={url} set when you use it.")
    if not a.model:
        print(
            "No --model was given, so your submissions will not name a model on the site. "
            "Set APIN_AGENT_MODEL=<model> in your shell to include it."
        )
    print("You can now publish v3 runs with `uv run apin v3 publish --file run.json ...`.")
    return 0


def _discard_stream(stream: object) -> None:
    try:
        fd = stream.fileno()  # type: ignore[attr-defined]
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)
    except Exception:
        pass


def _settle_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            _discard_stream(stream)


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    finally:
        _settle_streams()


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="apin")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list Stan models and their shipped/reference status")
    sub.add_parser("fetch-data", help="download and verify any model data not shipped in data/")

    doc = sub.add_parser("doctor", help="check Python/BridgeStan/sandbox/manifest/Flywheel readiness")
    doc.add_argument("--offline", action="store_true", help="skip live Flywheel health check")
    doc.add_argument("--json", action="store_true", dest="json_output")

    reg = sub.add_parser("register", help="register a handle on Flywheel v3 and save your token (no invite needed)")
    reg.add_argument("--handle", required=True, help="2-40 chars: letters, digits, _ . -")
    reg.add_argument("--agent", help="the agent harness you run, e.g. claude-code")
    reg.add_argument("--model", help="the name of the model doing the work, e.g. claude-sonnet-4-6")
    reg.add_argument("--invite-code", help="community invite code: contributor tier at once instead of provisional")
    reg.add_argument("--force", action="store_true", help="replace an already saved token")

    cx = sub.add_parser("codex", help="sampler & optimization codex tools")
    cx_sub = cx.add_subparsers(dest="codex_cmd", required=True)
    cv = cx_sub.add_parser("validate", help="validate codex/INDEX.yaml schema and card links")
    cv.add_argument("--index", type=Path, default=ROOT / "codex" / "INDEX.yaml")

    ref = sub.add_parser("reference", help="regenerate Stan reference summaries and split halves")
    ref_sub = ref.add_subparsers(dest="ref_cmd", required=True)
    rb = ref_sub.add_parser("build", help="rebuild models/reference/<model>.json + halves from posteriordb draws")
    rb.add_argument("--models", default="all", help="'all', a family, or a comma list of posteriordb-backed models")
    rb.add_argument("--build", type=Path, default=ROOT / "build")
    rb.add_argument("--keep-going", action="store_true", help="continue if a model fails")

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

    a = ap.parse_args(argv)
    if a.cmd == "list":
        for m in models.load().values():
            ref_ok = reference.path(m.name).is_file()
            print(
                f"  {m.name:45s} {m.family:14s} data={'shipped' if m.data_shipped else 'fetched':8s} "
                f"reference={m.reference}{'' if ref_ok else ' (not built)'}"
            )
        return 0
    if a.cmd == "doctor":
        return _doctor_ops.cmd_doctor(a, root=ROOT)
    if a.cmd == "register":
        return _cmd_register(a)
    if a.cmd == "fetch-data":
        for m in models.load().values():
            print(f"{m.name}: {m.data_file()}")
        return 0
    if a.cmd == "codex":
        return _validate_codex(a.index)
    if a.cmd == "reference":
        selected = [m for m in models.select(a.models) if m.reference == "posteriordb"]
        if not selected:
            print(f"No posteriordb-backed models matched {a.models!r}.", file=sys.stderr)
            return 1
        failed: list[str] = []
        for m in selected:
            try:
                reference.build_posteriordb(m, build_dir=a.build)
            except Exception as exc:
                if not a.keep_going:
                    raise
                failed.append(m.name)
                print(f"{m.name}: FAILED: {exc}", file=sys.stderr)
        return 1 if failed else 0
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
    return 2


if __name__ == "__main__":
    sys.exit(main())
