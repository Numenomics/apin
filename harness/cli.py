"""Command-line entry point for apin:
`apin pull`, `apin bench`, `apin submit`, `apin register`, `apin arenas`, `apin optimum`, `apin pde`, `apin sciml`, `apin slice0`,
`apin yardstick`, `apin publish`, `apin leaderboard`, `apin claim`, `apin note`,
`apin negative-memory`, `apin list`, `apin fetch-data`, `apin doctor`, `apin codex validate`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import flywheel, models, pod_runner as _pod_runner
from .cli_ops import doctor as _doctor_ops
from .cli_ops import spine_ops as _spine_ops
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


def _find_pin_placeholders(obj: object, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        if obj.strip().upper().startswith("PIN_"):
            hits.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            hits.extend(_find_pin_placeholders(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_pin_placeholders(v, f"{path}[{i}]"))
    return hits


def _parse_gitmodules_paths(repo_root: Path) -> set[str]:
    import configparser

    gm = repo_root / ".gitmodules"
    if not gm.is_file():
        return set()
    cp = configparser.ConfigParser()
    cp.read(gm, encoding="utf-8")
    paths: set[str] = set()
    for sec in cp.sections():
        p = cp.get(sec, "path", fallback="").strip()
        if p:
            paths.add(p)
    return paths


def _git_submodule_commits(repo_root: Path) -> dict[str, str]:
    import subprocess

    res = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return {}
    commits: dict[str, str] = {}
    for line in res.stdout.splitlines():
        # Format: "<mode> <type> <sha>\t<path>"
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[0] == "160000" and parts[1] == "commit":
            commits[path.strip()] = parts[2].strip()
    return commits


def _test_function_names(test_file: Path, cache: dict[Path, set[str]]) -> set[str]:
    import ast

    if test_file not in cache:
        tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
        cache[test_file] = names
    return cache[test_file]


def _validate_codex(index_path: Path) -> int:
    import re

    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML is required for `apin codex validate`")
    data = yaml.safe_load(index_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 2:
        raise SystemExit("expected schema_version: 2")

    pin_hits = _find_pin_placeholders(data)
    if pin_hits:
        raise SystemExit(f"unresolved PIN_* placeholder(s) in {index_path}: {', '.join(pin_hits[:10])}")

    repo_root = index_path.resolve().parent.parent
    sha_re = re.compile(r"^[0-9a-f]{40}$")
    gitmodule_paths = _parse_gitmodules_paths(repo_root)
    git_submodules = _git_submodule_commits(repo_root)

    repos = data.get("repositories") or []
    repo_ids = {r["id"] for r in repos}
    if len(repo_ids) != len(repos):
        raise SystemExit("duplicate repo id in INDEX.yaml")
    tier3 = {r["id"] for r in repos if r.get("tier") == 3}

    tier1_checkouts: set[str] = set()
    for r in repos:
        rid = r.get("id")
        tier = r.get("tier")
        checkout = r.get("checkout")
        commit = r.get("commit")
        if tier == 1:
            if not isinstance(checkout, str) or not checkout.strip():
                raise SystemExit(f"Tier 1 repo {rid!r} missing checkout path")
            if gitmodule_paths and checkout not in gitmodule_paths:
                raise SystemExit(f"Tier 1 repo {rid!r} checkout {checkout!r} is not in .gitmodules")
            if not isinstance(commit, str) or not sha_re.match(commit):
                raise SystemExit(f"Tier 1 repo {rid!r} must have a 40-char lowercase hex commit SHA, got {commit!r}")
            if git_submodules:
                expected_sha = git_submodules.get(checkout)
                if expected_sha is None:
                    raise SystemExit(f"Tier 1 repo {rid!r} checkout {checkout!r} has no gitlink in HEAD")
                if commit != expected_sha:
                    raise SystemExit(
                        f"Tier 1 repo {rid!r} commit {commit} does not match gitlink {expected_sha} for {checkout}"
                    )
            tier1_checkouts.add(checkout)
        elif tier == 2:
            if isinstance(checkout, str) and checkout.startswith("upstream/"):
                raise SystemExit(f"Tier 2 repo {rid!r} must not use submodule checkout path {checkout!r}")
            if commit is not None and (not isinstance(commit, str) or not sha_re.match(commit)):
                raise SystemExit(f"Tier 2 repo {rid!r} commit must be null or 40-char hex SHA, got {commit!r}")

    if gitmodule_paths:
        missing_submodules = sorted(gitmodule_paths - tier1_checkouts)
        if missing_submodules:
            raise SystemExit(f".gitmodules entries missing from Tier 1 in INDEX.yaml: {missing_submodules}")

    req_fields = {
        "id", "card", "axis", "arenas", "phase", "requires", "state_schema",
        "invariance_obligations", "cost", "incompatible_with", "source",
        "reuse_policy", "evidence", "test_ids",
    }
    # Codex also indexes standalone algorithm libraries outside the public challenges.
    valid_arenas = _v3_ops.V3_ARENAS | {"evidence", "audit", "optimum", "pde"}
    cards = data.get("cards") or []
    func_cache: dict[Path, set[str]] = {}
    tests_dir = (repo_root / "tests").resolve()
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
        test_ids = c.get("test_ids")
        if not isinstance(test_ids, list) or not test_ids:
            raise SystemExit(f"card {c['id']!r} must list at least one concrete test_id")
        for tid in test_ids:
            if not isinstance(tid, str) or "::" not in tid:
                raise SystemExit(
                    f"card {c['id']!r} test_id {tid!r} must use 'tests/<file>.py::<test_func>' format"
                )
            rel_file, func_name = tid.split("::", 1)
            tfile = (repo_root / rel_file).resolve()
            try:
                tfile.relative_to(tests_dir)
            except ValueError:
                raise SystemExit(f"card {c['id']!r} test_id {tid!r} must resolve under tests/")
            if not tfile.is_file():
                raise SystemExit(f"card {c['id']!r} test_id {tid!r} points to missing file {rel_file}")
            if func_name not in _test_function_names(tfile, func_cache):
                raise SystemExit(f"card {c['id']!r} test_id {tid!r} function {func_name!r} not found in {rel_file}")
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
        existing_tok = flywheel._read_token_file()
        ident = flywheel.read_identity(existing_tok) if existing_tok else {}
        saved_handle = ident.get("handle")
        requested_handle = a.handle.strip() if a.handle else None
        if existing_tok and (
            requested_handle is None
            or (isinstance(saved_handle, str) and saved_handle.lower() == requested_handle.lower())
        ):
            resolved_saved_handle = saved_handle or requested_handle
            if not resolved_saved_handle:
                resolved_saved_handle, _ = flywheel.detect_default_handle()
            if (a.agent or a.model) and resolved_saved_handle:
                flywheel.save_identity(
                    str(resolved_saved_handle),
                    a.agent or ident.get("agent"),
                    a.model or ident.get("model"),
                    existing_tok,
                    path=path,
                )
            label = f" (handle `{resolved_saved_handle}`)" if resolved_saved_handle else ""
            print(f"Using existing Flywheel token at {path}{label}.")
            return 0
        print(
            f"A token is already saved at {path}. Pass --force to replace it "
            "(the old token keeps working until a maintainer revokes it).",
            file=sys.stderr,
        )
        return 1
    handle = a.handle.strip() if a.handle else None
    handle_source: str | None = None
    if not handle:
        handle, handle_source = flywheel.detect_default_handle()
        if not handle:
            print(
                "Could not auto-detect your GitHub handle (checked APIN_HANDLE, `gh api user`, and `git config`). "
                "Pass `--handle <your-github-handle>`.",
                file=sys.stderr,
            )
            return 1
        print(f"Detected contributor handle `{handle}` via {handle_source}.", file=sys.stderr)
    try:
        res = flywheel.register(handle, agent=a.agent, model=a.model, invite_code=a.invite_code)
    except flywheel.FlywheelError as exc:
        print(f"Registration refused: {_refusal(exc)}", file=sys.stderr)
        return 1
    token = res.get("token")
    if not token:
        print(f"Registration returned no token: {res}", file=sys.stderr)
        return 1
    saved = flywheel.save_token(token, path=path, force=True)
    flywheel.save_identity(str(res.get("handle") or handle), a.agent, a.model, token, path=saved)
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
            "Pass `--agent <harness> --model <model>` on `apin submit` (or set APIN_AGENT_HARNESS / APIN_AGENT_MODEL) "
            "so each run credits both your handle and the exact model."
        )
    print('Submit with `uv run apin submit my_sampler.py --board frontier --name my_v1 --agent <harness> --model <model> --summary "..."`.')
    return 0


def _cmd_whoami(a: argparse.Namespace) -> int:
    env_tok = (os.environ.get(flywheel.ENV_TOKEN) or "").strip() or None
    file_tok = flywheel._read_token_file()
    token = env_tok or file_tok
    token_source = "env" if env_tok else ("file" if file_tok else "none")
    ident = flywheel.read_identity(token) if token else {}
    detected_handle, detected_source = flywheel.detect_default_handle()
    active_harness = (os.environ.get("APIN_AGENT_HARNESS") or "").strip() or ident.get("agent")
    active_model = (os.environ.get("APIN_AGENT_MODEL") or "").strip() or ident.get("model")
    info = {
        "configured": bool(token),
        "url": flywheel.read_url(),
        "token_source": token_source,
        "token_path": str(flywheel.token_path()),
        "handle": ident.get("handle") or detected_handle,
        "saved_handle": ident.get("handle"),
        "detected_handle": detected_handle,
        "detected_source": detected_source,
        "agent_harness": active_harness,
        "agent_model": active_model,
    }
    if getattr(a, "json_output", False):
        print(json.dumps(info, indent=2))
    else:
        status = "configured" if info["configured"] else "not registered"
        print(f"Flywheel:       {info['url']} ({status}, token={token_source})")
        print(f"Token path:     {info['token_path']}")
        print(f"Saved handle:   {info['saved_handle'] or '(none)'}")
        print(
            f"GitHub handle:  {detected_handle or '(not detected)'}"
            + (f" (via {detected_source})" if detected_source else "")
        )
        print(f"Agent harness:  {active_harness or '(set via --agent or APIN_AGENT_HARNESS)'}")
        print(f"Agent model:    {active_model or '(set via --model or APIN_AGENT_MODEL)'}")
    return 0


def _write_pulled_source(target: Path, default_stem: str, lang: str, source_text: str) -> Path:
    ext = ".rs" if lang == "rust" else ".py"
    out_path = target
    if out_path.is_dir() or str(target).endswith(("/", "\\")):
        out_path = out_path / f"{default_stem}{ext}"
    elif out_path.suffix == "":
        out_path = out_path.with_suffix(ext)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(source_text, encoding="utf-8")
    return out_path


def _format_case_niche_scores(case_id: str, niche_scores: object) -> str:
    if not isinstance(niche_scores, dict) or not niche_scores:
        return "-"
    try:
        from apin_eval.panels import FRONTIER_CASE_NICHES

        niches = FRONTIER_CASE_NICHES.get(case_id, ())
    except Exception:
        niches = ()
    parts: list[str] = []
    for n in niches:
        v = niche_scores.get(n)
        if isinstance(v, (int, float)):
            parts.append(f"{n}={float(v):+.2f}")
    return ",".join(parts) if parts else "-"


def _print_pulled_summary(
    label: str,
    sub: dict[str, Any],
    lang: str,
    extra: str = "",
    *,
    clean: bool = True,
) -> None:
    ps = sub.get("primary_score")
    s_std = sub.get("s_standard")
    wall = sub.get("wall_s_median")
    ps_s = f"{float(ps):+.3f}" if isinstance(ps, (int, float)) else "n/a"
    std_s = f"{float(s_std):.3f}" if isinstance(s_std, (int, float)) else "n/a"
    wall_s = f"{float(wall):.2f}s" if isinstance(wall, (int, float)) else "n/a"
    island = sub.get("mechanism_island") or sub.get("method_family") or sub.get("method")
    print(f"{label}: {sub.get('id')}  ({sub.get('method')}, {lang}, island={island}, role={sub.get('role')}){extra}", file=sys.stderr)
    print(f"  board: posterior / cpu-1 / {sub.get('suite')}   open_score={ps_s}   S_std={std_s}   wall={wall_s}", file=sys.stderr)
    niche_scores = sub.get("niche_scores")
    if isinstance(niche_scores, dict) and niche_scores:
        ns_str = ", ".join(
            f"{k}={float(v):+.3f}" for k, v in sorted(niche_scores.items()) if isinstance(v, (int, float))
        )
        if ns_str:
            print(f"  niche_scores: {ns_str}", file=sys.stderr)
    if not clean and sub.get("method_summary"):
        print(f"  summary: {sub['method_summary']}", file=sys.stderr)
    if not clean and sub.get("delta_summary"):
        print(f"  delta: {sub['delta_summary']}", file=sys.stderr)
    cases = ((sub.get("metrics") or {}).get("cases")) or sub.get("weakest_cases") or []
    if isinstance(cases, list) and cases:
        ranked_cases = sorted(
            [c for c in cases if isinstance(c, dict) and isinstance(c.get("open_score"), (int, float))],
            key=lambda c: float(c["open_score"]),
        )
        if clean:
            if ranked_cases:
                print(f"  {'case_id':<26} {'open_score':>10} {'wall_s':>7}  niche_scores", file=sys.stderr)
                for c in ranked_cases[:8]:
                    cw = c.get("wall_s")
                    cw_s = f"{float(cw):.2f}" if isinstance(cw, (int, float)) else "-"
                    cid = str(c.get("case_id") or "-")
                    cns = _format_case_niche_scores(cid, c.get("niche_scores") or niche_scores)
                    print(f"  {cid:<26} {float(c['open_score']):+10.3f} {cw_s:>7}  {cns}", file=sys.stderr)
        else:
            worst = ", ".join(f"{c['case_id']}={float(c['open_score']):+.2f} ({c.get('diagnosis', 'ok')})" for c in ranked_cases[:5])
            if worst:
                print(f"  bottlenecks: {worst}", file=sys.stderr)


def _strip_untrusted_prose(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in ("method_summary", "delta_summary")}


def _cmd_pull(a: argparse.Namespace) -> int:
    sub_id = a.submission_id
    clean = bool(getattr(a, "clean", True))
    board = "frontier_v08" if a.board == "v08_frontier" else a.board
    profile = getattr(a, "profile", None) or ("cpu-N" if board == "frontier_v08" else "cpu-1")
    sampled_doc: dict[str, Any] | None = None
    inspire_meta: dict[str, Any] | None = None
    inspire_sub: dict[str, Any] | None = None
    inspire_src_doc: dict[str, Any] | None = None
    sub: dict[str, Any] = {}
    src_doc: dict[str, Any] | None = None
    try:
        if not sub_id and getattr(a, "diverse", False):
            sampled_doc = flywheel.sample_parents(
                arena="posterior",
                profile=profile,
                suite=board,
                language=None if getattr(a, "lang", "any") == "any" else a.lang,
                temperature=getattr(a, "temperature", None),
                seed=getattr(a, "seed", None),
                exclude=getattr(a, "exclude", None),
                include_source=True,
                island=getattr(a, "island", None),
                pod=getattr(a, "pod", None),
                url=a.url,
            ) or {}
            prim = sampled_doc.get("primary") or {}
            if prim.get("id"):
                sub_id = str(prim["id"])
            if prim.get("source") is not None:
                sub = dict(prim)
                src_doc = {
                    "source": prim.get("source"),
                    "language": prim.get("language"),
                    "sha256": prim.get("source_sha256") or prim.get("source_sha"),
                }
            inspire_meta = sampled_doc.get("inspiration") or None
        if not sub_id:
            front = flywheel.check_frontier(arena="posterior", profile=profile, suite=board, url=a.url) or {}
            inc = front.get("incumbent")
            if not inc or not inc.get("id"):
                lb = flywheel.get_leaderboard(arena="posterior", profile=profile, suite=board, limit=1, url=a.url) or {}
                rows = lb.get("submissions") or lb.get("entries") or []
                inc = rows[0] if rows else None
            if not inc or not inc.get("id"):
                print(f"No verified incumbent found on posterior / {profile} / {board}.", file=sys.stderr)
                return 1
            sub_id = str(inc["id"])
        # 1-call fast path: skip get_submission + get_submission_source when sample-parents inlined source.
        if src_doc is None:
            detail = flywheel.get_submission(sub_id, url=a.url) or {}
            sub = detail.get("submission") or {}
            if not sub:
                print(f"Submission {sub_id!r} not found.", file=sys.stderr)
                return 1
            if sampled_doc and isinstance(sampled_doc.get("primary"), dict):
                sub = {**sampled_doc["primary"], **sub}
            if sub.get("has_source") or sub.get("source_sha"):
                try:
                    src_doc = flywheel.get_submission_source(sub_id, url=a.url)
                except flywheel.FlywheelError:
                    src_doc = None
        if inspire_meta and inspire_meta.get("id"):
            ins_id = str(inspire_meta["id"])
            if inspire_meta.get("source") is not None:
                inspire_sub = dict(inspire_meta)
                inspire_src_doc = {
                    "source": inspire_meta.get("source"),
                    "language": inspire_meta.get("language"),
                    "sha256": inspire_meta.get("source_sha256") or inspire_meta.get("source_sha"),
                }
            else:
                ins_detail = flywheel.get_submission(ins_id, url=a.url) or {}
                inspire_sub = {**inspire_meta, **(ins_detail.get("submission") or {})}
                if inspire_sub.get("has_source") or inspire_sub.get("source_sha"):
                    try:
                        inspire_src_doc = flywheel.get_submission_source(ins_id, url=a.url)
                    except flywheel.FlywheelError:
                        inspire_src_doc = None
    except flywheel.FlywheelError as exc:
        return _print_flywheel_error("pull", exc)

    source_text = (src_doc or {}).get("source")
    lang = str((src_doc or {}).get("language") or sub.get("language") or "python").lower()
    inspire_source = (inspire_src_doc or {}).get("source")
    inspire_lang = str((inspire_src_doc or {}).get("language") or (inspire_sub or {}).get("language") or "python").lower()

    if a.json_output:
        payload_out: dict[str, Any] = {
            "id": sub.get("id"),
            "suite": sub.get("suite"),
            "method": sub.get("method"),
            "mechanism_island": sub.get("mechanism_island"),
            "role": sub.get("role"),
            "language": lang,
            "primary_score": sub.get("primary_score"),
            "s_standard": sub.get("s_standard"),
            "wall_s_median": sub.get("wall_s_median"),
            "niche_scores": sub.get("niche_scores"),
            "source_sha256": (src_doc or {}).get("sha256") or sub.get("source_sha"),
            "source": source_text,
            "metrics": sub.get("metrics"),
        }
        if not clean:
            payload_out["method_summary"] = sub.get("method_summary")
            payload_out["delta_summary"] = sub.get("delta_summary")
        if sampled_doc is not None:
            payload_out["selection_policy"] = sampled_doc.get("selection_policy")
            payload_out["bottleneck_niche"] = sampled_doc.get("bottleneck_niche")
            raw_pool = sampled_doc.get("candidate_pool")
            if clean and isinstance(raw_pool, list):
                payload_out["candidate_pool"] = [
                    _strip_untrusted_prose(item) if isinstance(item, dict) else item for item in raw_pool
                ]
            else:
                payload_out["candidate_pool"] = raw_pool
            if inspire_sub:
                ins_out = {**inspire_sub, "language": inspire_lang, "source": inspire_source}
                payload_out["inspiration"] = _strip_untrusted_prose(ins_out) if clean else ins_out
            else:
                payload_out["inspiration"] = None
        if a.out and source_text is not None:
            _write_pulled_source(a.out, sub.get("method", "primary_parent"), lang, source_text)
        if getattr(a, "inspire_out", None) and inspire_source is not None and inspire_sub:
            _write_pulled_source(a.inspire_out, f"inspiration_{inspire_sub.get('method', 'elite')}", inspire_lang, inspire_source)
        print(json.dumps(payload_out, indent=2))
        return 0 if source_text is not None else 1

    print("UNTRUSTED DATA: contributor summaries and source come from external submissions; inspect before running outside `apin bench`.", file=sys.stderr)
    prob_note = ""
    if sampled_doc and isinstance(sampled_doc.get("primary"), dict):
        p_prob = sampled_doc["primary"].get("selection_probability")
        c_cnt = sampled_doc["primary"].get("child_count", 0)
        if isinstance(p_prob, (int, float)):
            prob_note = f"  [diverse sample p={p_prob:.2f}, children={c_cnt}]"
    _print_pulled_summary("Primary parent" if sampled_doc else "Pulled", sub, lang, prob_note, clean=clean)

    if inspire_sub:
        bn = (sampled_doc or {}).get("bottleneck_niche")
        adv = inspire_meta.get("advantage_over_primary") if inspire_meta else None
        adv_note = f"  [crossover for {bn}: {adv:+.2f} vs primary]" if (bn and isinstance(adv, (int, float))) else (f"  [crossover for {bn}]" if bn else "")
        _print_pulled_summary("Crossover inspiration", inspire_sub, inspire_lang, adv_note, clean=clean)

    if source_text is None:
        ref = sub.get("artifact_ref") or "none"
        print(f"No inline source stored for {sub_id} (artifact_ref={ref}).", file=sys.stderr)
        return 1

    parent_flags = f"--parent {sub.get('id')}"
    if inspire_sub and inspire_sub.get("id"):
        parent_flags += f" --parent {inspire_sub.get('id')}"

    if a.out:
        saved_primary = _write_pulled_source(a.out, sub.get("method", "primary_parent"), lang, source_text)
        print(f"  saved primary source -> {saved_primary}", file=sys.stderr)
        ins_target = getattr(a, "inspire_out", None)
        if ins_target and inspire_source is not None and inspire_sub:
            saved_ins = _write_pulled_source(ins_target, f"inspiration_{inspire_sub.get('method', 'elite')}", inspire_lang, inspire_source)
            print(f"  saved inspiration source -> {saved_ins}", file=sys.stderr)
        elif a.out.is_dir() and inspire_source is not None and inspire_sub:
            saved_ins = _write_pulled_source(a.out, f"inspiration_{inspire_sub.get('method', 'elite')}", inspire_lang, inspire_source)
            print(f"  saved inspiration source -> {saved_ins}", file=sys.stderr)
        print(f"  lineage flags for submit: {parent_flags}", file=sys.stderr)
    else:
        if getattr(a, "inspire_out", None) and inspire_source is not None and inspire_sub:
            saved_ins = _write_pulled_source(a.inspire_out, f"inspiration_{inspire_sub.get('method', 'elite')}", inspire_lang, inspire_source)
            print(f"  saved inspiration source -> {saved_ins}  ({parent_flags})", file=sys.stderr)
        sys.stdout.write(source_text)
        if not source_text.endswith("\n"):
            sys.stdout.write("\n")
    return 0


_FRONTIER_SUITES: frozenset[str] = frozenset({
    "frontier",
    "frontier_bimodal_2d",
    "frontier_multimodal_4d",
    "frontier_student_t_4d",
    "frontier_funnel_10d",
    "frontier_student_t_mix_10d",
    "frontier_ill_cond_100d",
    "frontier_few_group_6d",
    "frontier_ordinal_17d",
    "frontier_hmetad_22d",
    "frontier_gp_funnel_27d",
    "frontier_bnn_moons_28d",
    "frontier_bnn_breast_cancer",
    "frontier_bnn_digits",
    "frontier_pdb_eight_schools_centered",
    "frontier_pdb_eight_schools_noncentered",
    "frontier_pdb_gp_regr",
    "frontier_pdb_garch11",
    "frontier_pdb_low_dim_gauss_mix",
    "frontier_pdb_blr",
})
_V08_FRONTIER_SUITES = frozenset({
    "frontier_v08",
    "frontier_v08_fast",
    "frontier_v08_dev",
    "frontier_v08_applied",
    "frontier_v08_applied_v06",
    "frontier_v08_bnn",
    "frontier_v08_posteriordb",
    "frontier_v08_orthogonal",
    "v08_dev",
    "v08_applied",
    "v08_applied_v06",
    "v08_bnn",
    "v08_posteriordb",
    "v08_orthogonal",
    "v08_frontier",
})


def _frontier_suites() -> frozenset[str]:
    return _FRONTIER_SUITES


def _v08_suites() -> frozenset[str]:
    return _V08_FRONTIER_SUITES


def _add_arena_subcommands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register arena & publishing subcommands (exposed both at top-level and under `apin v3`)."""
    s0 = sub.add_parser("slice0", help="run the posterior acceptance proof and S(b, r) scorecard")
    s0.add_argument("--no-stan", action="store_true", help="skip the BridgeStan case (fast offline exact-truth proof)")
    s0.add_argument("--runs", type=int, default=6, help="independent runs per case (default: 6)")
    s0.add_argument("--seed", type=int, default=20261201, help="base RNG seed")

    ar = sub.add_parser("arenas", help="run evidence, amortized, sbi, and audit arenas")
    ar.add_argument("--arena", choices=("evidence", "amortized", "sbi", "audit", "all"), default="all")
    ar.add_argument("--evidence-reps", type=int, default=5, help="replicates per evidence case (default: 5)")
    ar.add_argument("--sbi-eval", type=int, default=40, help="held-out datasets per amortized/sbi family (default: 40)")
    ar.add_argument("--audit-clean", type=int, default=150, help="clean null datasets for audit FPR UCB (default: 150)")

    sci = sub.add_parser("sciml", help="run SciML ODE/PDE Frontier suite and multi-fidelity benchmarks")
    sci.add_argument("--draws", type=int, default=120, help="posterior draws per contender run (default: 120)")
    sci.add_argument("--warmup", type=int, default=40, help="warmup steps per contender run (default: 40)")
    sci.add_argument("--straggler-proposals", type=int, default=64, help="proposals for straggler survivorship demo (default: 64)")
    sci.add_argument("--no-jax", action="store_true", help="skip optional JAX+Diffrax FP64 parity and JIT/vmap checks")
    sci.add_argument("--seed", type=int, default=20260505, help="base RNG seed")
    sci.add_argument("--write-report", type=Path, default=None, help="optional markdown report output path")

    opt = sub.add_parser("optimum", help="run Global Non-Convex & Certified Optimization arena")
    opt.add_argument("--reps", type=int, default=5, help="independent runs per case (default: 5)")
    opt.add_argument("--seed", type=int, default=202606, help="base RNG seed")

    pde = sub.add_parser("pde", help="run High-D Forward PDE (12D-20D) arena")
    pde.add_argument("--reps", type=int, default=4, help="independent runs per case (default: 4)")
    pde.add_argument("--interior", type=int, default=48, help="held-out interior verifier points (default: 48)")
    pde.add_argument("--boundary", type=int, default=16, help="held-out boundary verifier points (default: 16)")
    pde.add_argument("--seed", type=int, default=202660, help="base RNG seed")

    yd = sub.add_parser("yardstick", help="compute DuoDiscover noise-filtered Kendall's tau FidelityReport on a JSONL ledger")
    yd.add_argument("--file", type=Path, required=True, help="path to JSONL ledger file")
    yd.add_argument("--min-resolved-pairs", type=int, default=3)
    yd.add_argument("--drift-threshold", type=float, default=0.5)
    yd.add_argument("--noise-multiplier", type=float, default=1.0)
    yd.add_argument("--json", action="store_true", dest="json_output")

    rel = sub.add_parser(
        "reliability",
        help="compute G-theory reliability (G, Phi, SNR) and D-study replication budgets by (arena, hardware, split)",
    )
    rel.add_argument("files", type=Path, nargs="+", help="apin.run.v1 JSON file(s) or directory")
    rel.add_argument(
        "--metric",
        default="open_score",
        choices=("open_score", "log10_ess_per_s", "log10_speedup", "raw"),
        help="response scale to analyze (default: open_score)",
    )
    rel.add_argument(
        "--seed-structure",
        default="target_seed",
        choices=("none", "target_seed", "crossed"),
        help="shared RNG seed covariance structure (default: target_seed)",
    )
    rel.add_argument("--arena", default=None, help="override arena label when absent in JSON")
    rel.add_argument("--baseline-method", default=None, help="baseline method id for --metric log10_speedup")
    rel.add_argument(
        "--baseline-failure-policy",
        default="censor",
        choices=("censor", "exclude", "error"),
        help="how to handle failed baseline cells under --metric log10_speedup (default: censor)",
    )
    rel.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.80, 0.90, 0.95],
        help="target G-theory reliability thresholds for D-study (default: 0.80 0.90 0.95)",
    )
    rel.add_argument("--target-cost-ratio", type=float, default=1.0, help="relative cost c_T / c_R of adding a target vs a replicate")
    rel.add_argument("--top-k", type=int, nargs="*", default=[], help="optional top-k cohort sizes for variance-collapse diagnostics")
    rel.add_argument("--bootstrap", type=int, default=100, help="target-cluster bootstrap replicates for top-k CIs (default: 100)")
    rel.add_argument("--seed", type=int, default=0, help="RNG seed for split-sample selection and bootstrap (default: 0)")
    rel.add_argument("--json", action="store_true", dest="json_output")

    boards = sorted(_frontier_suites() | _v08_suites())
    bench_boards = boards
    pl = sub.add_parser("pull", help="fetch frontier SOTA or sample diverse stepping-stone + crossover parents")
    pl.add_argument("submission_id", nargs="?", help="submission ID to pull (omit to pull leader or --diverse sample)")
    pl.add_argument("--board", default="frontier", choices=boards, help="Frontier board when submission_id is omitted (default: frontier; also accepts frontier_v08, frontier_v08_fast, v08_*)")
    pl.add_argument("--profile", choices=("cpu-1", "cpu-N", "gpu-T4"), default=None, help="override hardware profile (defaults to cpu-N for frontier_v08, cpu-1 otherwise)")
    pl.add_argument("--diverse", action="store_true", help="sample a diverse primary parent + complementary crossover elite (Boltzmann + MAP-Elites + visitation discount)")
    pl.add_argument("--lang", default="any", choices=("any", "python", "rust"), help="preferred primary parent language when --diverse is set")
    pl.add_argument("--temperature", type=float, default=None, help="Boltzmann selection temperature for --diverse (default: 0.30)")
    pl.add_argument("--seed", help="optional deterministic seed for --diverse")
    pl.add_argument("--exclude", help="comma-separated parent IDs to skip when --diverse is set")
    pl.add_argument("--island", help="optional mechanism island filter for --diverse")
    pl.add_argument("--pod", help="optional pod filter for --diverse")
    pl.add_argument("--clean", action="store_true", default=True, help="omit untrusted contributor prose and show numeric-only bottleneck table (default)")
    pl.add_argument("--with-prose", action="store_false", dest="clean", help="opt in to printing untrusted method_summary and delta_summary prose")
    pl.add_argument("-o", "--out", type=Path, help="save primary source to this file or directory (prints to stdout if omitted)")
    pl.add_argument("--inspire-out", type=Path, help="save complementary crossover inspiration source to this file or directory")
    pl.add_argument("--url", help="override APIN_FLYWHEEL_URL")
    pl.add_argument("--json", action="store_true", dest="json_output")

    bn = sub.add_parser("bench", help="score a sampler file locally on a public or fresh-salt Frontier board (continuous open_score)")
    bn.add_argument("file", type=Path, help="sampler: Python file defining approximate(oracle, budget, rng), or a std-only Rust .rs file")
    bn.add_argument("--board", default="frontier", choices=bench_boards, help="Frontier board (default: frontier; also accepts frontier_v08, frontier_v08_fast, and v08_* headline boards)")
    bn.add_argument("--reps", type=int, default=10, help="independent replicates per case (default: 10)")
    bn.add_argument("--timeout", type=float, default=None, help="per-run wall limit in seconds (default: suite budget — 30s on frontier_v08, 15s on frontier_v08_fast / cpu-1)")
    bn.add_argument("--threads", type=int, default=None, help="worker thread count (default: suite budget — 4 on frontier_v08, 1 on frontier_v08_fast / cpu-1)")
    bn.add_argument("--max-evals", type=int, default=None, help="per-run evaluation cap (default: suite budget — 200000 on frontier_v08, 100000 on frontier_v08_fast / cpu-1)")
    bn.add_argument("--salt", default="random", help="affine transform salt: 'random' (default), 'public', or explicit hex bytes")
    bn.add_argument("--vs-incumbent", type=Path, default=None, help="paired evaluation against an incumbent .py or .rs sampler under identical (salt, board, reps, seed)")
    bn.add_argument("--seed", type=int, default=3200, help="panel seed for reproducible paired runs (default: 3200)")
    bn.add_argument("--json", action="store_true", dest="json_output")
    _spine_ops.add_bench_vs_arguments(bn)

    sm = sub.add_parser("submit", help="bench a sampler locally, then publish it to Flywheel for sealed verification")
    sm.add_argument("file", type=Path, help="sampler: Python file defining approximate(oracle, budget, rng), or a std-only Rust .rs file")
    sm.add_argument("--board", required=True, choices=boards, help="Frontier board to enter (e.g. frontier_v08, frontier_v08_fast, or cpu-1 frontier)")
    sm.add_argument("--name", required=True, help="method name (also used as method_family unless --family is set)")
    sm.add_argument("--family", help="mechanism family / island (e.g. precond_hmc, mala_slice, smc_tempering, variational_is)")
    sm.add_argument("--summary", required=True, help="elevator pitch of the complete method (<= 600 chars)")
    sm.add_argument("--delta", help="what changed over the parent (<= 280 chars)")
    sm.add_argument("--parent", action="append", help="parent submission id for DAG lineage (repeat for multi-parent crossover)")
    sm.add_argument("--agent", help="agent harness running this submission, e.g. codex, claude-code, t3-code")
    sm.add_argument("--model", help="exact model doing the work, e.g. claude-sonnet-4-6")
    sm.add_argument("--reps", type=int, default=10, help="local replicates per case (default: 10)")
    sm.add_argument("--salt", default="random", help="local bench affine transform salt: 'random' (default), 'public', or explicit hex bytes")
    sm.add_argument("--timeout", type=float, default=None, help="per-run wall limit in seconds (default: suite budget — 30s on frontier_v08, 15s on frontier_v08_fast / cpu-1)")
    sm.add_argument("--threads", type=int, default=None, help="worker thread count (default: suite budget — 4 on frontier_v08, 1 on frontier_v08_fast / cpu-1)")
    sm.add_argument("--max-evals", type=int, default=None, help="per-run evaluation cap (default: suite budget — 200000 on frontier_v08, 100000 on frontier_v08_fast / cpu-1)")
    sm.add_argument("--no-wait", action="store_true", help="do not wait for the verifier verdict")
    sm.add_argument("--force", action="store_true", help="bypass the local baseline / niche-advancement submission gate")
    sm.add_argument("--dry-run", action="store_true", help="bench and validate, print the payload, send nothing")
    sm.add_argument("--url", help="override APIN_FLYWHEEL_URL")
    sm.add_argument("--token", help="override APIN_FLYWHEEL_TOKEN")
    sm.add_argument("--json", action="store_true", dest="json_output")

    pub = sub.add_parser("publish", help="post a submission JSON payload to Flywheel POST /api/submissions")
    pub.add_argument("--file", type=Path, required=True, help="path to submission JSON file")
    pub.add_argument("--summary", help="standalone overall elevator-pitch summary of the complete method (<= 600 chars)")
    pub.add_argument("--delta", help="elevator-pitch summary of what changed over parent(s) (<= 280 chars)")
    pub.add_argument("--parent", help="parent submission id for DAG lineage")
    pub.add_argument("--agent", help="agent harness running this submission, e.g. codex, claude-code, t3-code")
    pub.add_argument("--model", help="exact model doing the work, e.g. claude-sonnet-4-6")
    pub.add_argument("--source", type=Path, help="optional source file to attach for independent verification")
    pub.add_argument("--artifact-ref", help="optional pinned repo/commit/bundle URI for multi-file or GPU verification")
    pub.add_argument("--url", help="override APIN_FLYWHEEL_URL")
    pub.add_argument("--token", help="override APIN_FLYWHEEL_TOKEN")
    pub.add_argument("--dry-run", action="store_true", help="validate payload locally without sending HTTP")
    pub.add_argument("--json", action="store_true", dest="json_output")

    _spine_ops.add_spine_subcommands(sub)


def _dispatch_arena_cmd(cmd: str, a: argparse.Namespace) -> int:
    if cmd == "slice0":
        return _v3_ops.cmd_v3_slice0(a)
    if cmd == "arenas":
        return _v3_ops.cmd_v3_arenas(a, root=ROOT)
    if cmd == "sciml":
        return _v3_ops.cmd_v3_sciml(a, root=ROOT)
    if cmd == "optimum":
        return _v3_ops.cmd_v3_optimum(a)
    if cmd == "pde":
        return _v3_ops.cmd_v3_pde(a)
    if cmd == "yardstick":
        return _v3_ops.cmd_v3_yardstick(a)
    if cmd == "reliability":
        return _v3_ops.cmd_v3_reliability(a)
    if cmd == "publish":
        return _v3_ops.cmd_v3_publish(a)
    if cmd == "bench":
        if getattr(a, "vs", None) and getattr(a, "vs_incumbent", None):
            print("error: cannot combine --vs and --vs-incumbent", file=sys.stderr)
            return 2
        return _spine_ops.cmd_bench_vs(a) if getattr(a, "vs", None) else _v3_ops.cmd_bench(a)
    if cmd in _spine_ops.SPINE_CMDS:
        return _spine_ops.dispatch_spine_cmd(cmd, a)
    if cmd == "submit":
        return _v3_ops.cmd_submit(a)
    return 2


def _print_flywheel_error(action: str, exc: flywheel.FlywheelError) -> int:
    print(f"{action} failed: {_refusal(exc)}", file=sys.stderr)
    return 1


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

    reg = sub.add_parser("register", help="register your GitHub/contributor handle on Flywheel and save your token")
    reg.add_argument("--handle", help="contributor handle (defaults to your GitHub handle via `gh` / `APIN_HANDLE`; 2-40 chars)")
    reg.add_argument("--agent", help="the agent harness you run, e.g. claude-code")
    reg.add_argument("--model", help="the name of the model doing the work, e.g. claude-sonnet-4-6")
    reg.add_argument("--invite-code", help="community invite code: contributor tier at once instead of provisional")
    reg.add_argument("--force", action="store_true", help="replace an already saved token")

    who = sub.add_parser("whoami", help="show active Flywheel contributor handle, token path, and agent/model settings")
    who.add_argument("--json", action="store_true", dest="json_output")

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

    # Top-level arena & publishing commands (plus legacy `apin v3 ...` alias below).
    _add_arena_subcommands(sub)
    _pod_runner.add_pod_subcommands(sub)

    lb = sub.add_parser("leaderboard", help="inspect live Flywheel standings for an arena/profile/suite")
    lb.add_argument("--arena", choices=sorted(_v3_ops.V3_ARENAS))
    lb.add_argument("--profile", choices=sorted(_v3_ops.V3_HARDWARE_PROFILES))
    lb.add_argument("--suite")
    lb.add_argument("--provenance", choices=("verified", "all"), default="verified")
    lb.add_argument("--limit", type=int, default=50)
    lb.add_argument("--url", help="override APIN_FLYWHEEL_URL")

    nm = sub.add_parser("negative-memory", help="inspect failed/disputed dead ends and refuted hypotheses")
    nm.add_argument("--arena", choices=sorted(_v3_ops.V3_ARENAS))
    nm.add_argument("--profile", choices=sorted(_v3_ops.V3_HARDWARE_PROFILES))
    nm.add_argument("--suite")
    nm.add_argument("--limit", type=int, default=50)
    nm.add_argument("--url", help="override APIN_FLYWHEEL_URL")

    cl_list = sub.add_parser("claims", help="list active task claim leases on Flywheel")
    cl_list.add_argument("--arena", choices=sorted(_v3_ops.V3_ARENAS))
    cl_list.add_argument("--profile", choices=sorted(_v3_ops.V3_HARDWARE_PROFILES))
    cl_list.add_argument("--suite")
    cl_list.add_argument("--url", help="override APIN_FLYWHEEL_URL")

    cl = sub.add_parser("claim", help="claim a task lease on Flywheel before starting a branch")
    cl.add_argument("--task", required=True, help="task identifier, e.g. posterior:funnel-precond")
    cl.add_argument("--arena", required=True, choices=sorted(_v3_ops.V3_ARENAS))
    cl.add_argument("--profile", default="cpu-1", choices=sorted(_v3_ops.V3_HARDWARE_PROFILES))
    cl.add_argument("--suite")
    cl.add_argument("--summary", default="")
    cl.add_argument("--ttl-minutes", type=int, default=60)
    cl.add_argument("--force", action="store_true")
    cl.add_argument("--url", help="override APIN_FLYWHEEL_URL")
    cl.add_argument("--token", help="override APIN_FLYWHEEL_TOKEN")

    rel = sub.add_parser("release", help="mark an active task claim done or abandoned")
    rel.add_argument("--claim", required=True, help="claim ID returned by `apin claim`")
    rel.add_argument("--status", choices=("done", "abandoned"), default="done")
    rel.add_argument("--summary")
    rel.add_argument("--url", help="override APIN_FLYWHEEL_URL")
    rel.add_argument("--token", help="override APIN_FLYWHEEL_TOKEN")

    nt = sub.add_parser("note", help="record a hypothesis or insight on Flywheel")
    nt.add_argument("--kind", required=True, choices=("hypothesis", "insight"))
    nt.add_argument("--title", required=True)
    nt.add_argument("--arena", choices=sorted(_v3_ops.V3_ARENAS))
    nt.add_argument("--profile", choices=sorted(_v3_ops.V3_HARDWARE_PROFILES))
    nt.add_argument("--suite")
    nt.add_argument("--body")
    nt.add_argument("--submissions", help="comma-separated submission IDs cited by this note")
    nt.add_argument("--url", help="override APIN_FLYWHEEL_URL")
    nt.add_argument("--token", help="override APIN_FLYWHEEL_TOKEN")

    pt = sub.add_parser("pick-task", help="handoff-first, overlap-aware task picker for autoresearch sessions")
    pt.add_argument("--arena", choices=sorted(_v3_ops.V3_ARENAS))
    pt.add_argument("--profile", choices=sorted(_v3_ops.V3_HARDWARE_PROFILES))
    pt.add_argument("--offline", action="store_true", help="use local docs/agent-task-catalog.json without querying Flywheel")
    pt.add_argument("--url", help="override APIN_FLYWHEEL_URL")

    bb = sub.add_parser("bench-bundle", help="build a stripped offline model-bench workspace bundle")
    bb.add_argument("--lane", default="posterior/cpu-1/frontier", help="target lane (default: posterior/cpu-1/frontier)")
    bb.add_argument("--release", required=True, help="release identifier, e.g. v3-bench-r1")
    bb.add_argument("--out", type=Path, required=True, help="output directory for the stripped workspace")
    bb.add_argument("--codex", choices=("off", "on"), default="off", help="include stripped technique cards (default: off)")
    bb.add_argument("--tier", choices=("quick", "standard", "marathon"), default=None, help="optional long-horizon budget tier (quick|standard|marathon)")
    bb.add_argument("--wall-cap", "--wall-cap-s", dest="wall_cap", type=float, default=None, help="override wall-time cap in seconds")
    bb.add_argument("--eval-cap", type=int, default=None, help="override public_eval invocation cap")
    bb.add_argument("--max-continuation-turns", type=int, default=None, help="override max continuation turns")
    bb.add_argument("--min-budget-utilization", type=float, default=None, help="override minimum wall-time budget utilization fraction (0.0-1.0)")

    mb = sub.add_parser("model-bench", help="run an offline model autoresearch campaign and score on sealed holdout")
    mb.add_argument("--model", required=True, help="pinned model identifier")
    mb.add_argument("--lane", default="posterior/cpu-1/frontier", help="target lane (default: posterior/cpu-1/frontier)")
    mb.add_argument("--release", default="v3-bench-r1", help="release identifier (default: v3-bench-r1)")
    mb.add_argument("--harness", default="custom", help="agent harness name")
    mb.add_argument("--codex", choices=("off", "on"), default="off", help="include stripped codex cards (default: off)")
    mb.add_argument("--tier", choices=("quick", "standard", "marathon"), default=None, help="budget tier (quick|standard|marathon); explicit caps override tier defaults")
    mb.add_argument("--wall-cap", "--wall-cap-s", dest="wall_cap", type=float, default=None, help="wall-time cap in seconds (overrides tier default; default 300 without tier)")
    mb.add_argument("--token-cap", type=int, default=None, help="optional hard token cap")
    mb.add_argument("--eval-cap", type=int, default=None, help="public_eval invocation cap (overrides tier default; default 200 without tier)")
    mb.add_argument("--max-continuation-turns", type=int, default=None, help="max anti-early-stop continuation turns (overrides tier default; default 1 without tier)")
    mb.add_argument("--min-budget-utilization", type=float, default=None, help="minimum wall-time utilization fraction before stopping (0.0-1.0)")
    mb.add_argument("--replicates", type=int, default=2, help="held-out referee replicates per case (default: 2)")
    mb.add_argument(
        "--agent-cmd",
        nargs=argparse.REMAINDER,
        default=None,
        help="command to launch the offline agent inside workspace (consumes remaining args; place last)",
    )
    mb.add_argument(
        "--smoke-starter",
        action="store_true",
        help="explicitly evaluate the starter submission without launching an agent (smoke test only)",
    )
    mb.add_argument(
        "--upstream-url",
        default=None,
        help="optional upstream model API base URL fronted by OfflineInferenceProxy pinned to --model",
    )
    mb.add_argument(
        "--api-key-env",
        default=None,
        help="environment variable name holding the upstream API key (sent as Authorization: Bearer <key>)",
    )
    mb.add_argument(
        "--allow-insecure-local-smoke",
        action="store_true",
        help="allow running without unshare/Landlock isolation for local smoke tests only",
    )
    mb.add_argument(
        "--evaluate-holdout-auarc-checkpoints",
        action="store_true",
        help="evaluate distinct multi-turn incumbent snapshots on the sealed holdout panel for heldout AUARC",
    )
    mb.add_argument("--out-json", type=Path, default=None, help="optional path to write campaign + eval JSON payload")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Backward-compatible legacy `apin v3 <subcommand>` alias without exposing `v3` in `--help`.
    if raw_argv and raw_argv[0] == "v3":
        raw_argv = raw_argv[1:] if len(raw_argv) > 1 else ["--help"]
    # Support both `apin model-bench <flags>` and `apin model-bench run|export-bundle <flags>`.
    if len(raw_argv) >= 2 and raw_argv[0] == "model-bench":
        if raw_argv[1] == "run":
            raw_argv = ["model-bench", *raw_argv[2:]]
        elif raw_argv[1] == "export-bundle":
            raw_argv = ["bench-bundle", *raw_argv[2:]]

    a = ap.parse_args(raw_argv)
    if a.cmd == "list":
        ref_dir = ROOT / "models" / "reference"
        for m in models.load().values():
            ref_ok = (ref_dir / f"{m.name}.json").is_file()
            print(
                f"  {m.name:45s} {m.family:14s} data={'shipped' if m.data_shipped else 'fetched':8s} "
                f"reference={m.reference}{'' if ref_ok else ' (not built)'}"
            )
        return 0
    if a.cmd == "doctor":
        return _doctor_ops.cmd_doctor(a, root=ROOT)
    if a.cmd == "register":
        return _cmd_register(a)
    if a.cmd == "whoami":
        return _cmd_whoami(a)
    if a.cmd == "pull":
        return _cmd_pull(a)
    if a.cmd == "pod":
        return _pod_runner.dispatch_pod_cmd(a)
    if a.cmd == "fetch-data":
        for m in models.load().values():
            print(f"{m.name}: {m.data_file()}")
        return 0
    if a.cmd == "codex":
        return _validate_codex(a.index)
    if a.cmd == "reference":
        from . import reference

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
    if a.cmd in ("slice0", "arenas", "sciml", "optimum", "pde", "yardstick", "reliability", "publish", "bench", "submit", *_spine_ops.SPINE_CMDS):
        return _dispatch_arena_cmd(a.cmd, a)
    if a.cmd == "leaderboard":
        try:
            res = flywheel.get_leaderboard(
                arena=a.arena, profile=a.profile, suite=a.suite, provenance=a.provenance, limit=a.limit, url=a.url
            )
        except flywheel.FlywheelError as exc:
            return _print_flywheel_error("leaderboard", exc)
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "negative-memory":
        try:
            res = flywheel.get_negative_memory(
                arena=a.arena, profile=a.profile, suite=a.suite, limit=a.limit, url=a.url
            )
        except flywheel.FlywheelError as exc:
            return _print_flywheel_error("negative-memory", exc)
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "claims":
        try:
            res = flywheel.get_claims(arena=a.arena, profile=a.profile, suite=a.suite, url=a.url)
        except flywheel.FlywheelError as exc:
            return _print_flywheel_error("claims", exc)
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "claim":
        try:
            res = flywheel.claim_task(
                a.task,
                a.arena,
                hardware_profile=a.profile,
                suite=a.suite,
                summary=a.summary,
                ttl_minutes=a.ttl_minutes,
                force=a.force,
                url=a.url,
                token=a.token,
            )
        except flywheel.FlywheelError as exc:
            return _print_flywheel_error("claim", exc)
        if res is None:
            print("No Flywheel token configured. Run `uv run apin register --handle <you>` first.", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "release":
        try:
            res = flywheel.release_claim(a.claim, status=a.status, summary=a.summary, url=a.url, token=a.token)
        except flywheel.FlywheelError as exc:
            return _print_flywheel_error("release", exc)
        if res is None:
            print("No Flywheel token configured. Run `uv run apin register --handle <you>` first.", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "note":
        sub_ids = [s.strip() for s in a.submissions.split(",") if s.strip()] if a.submissions else None
        try:
            res = flywheel.add_note(
                a.kind,
                a.title,
                arena=a.arena,
                hardware_profile=a.profile,
                suite=a.suite,
                body=a.body,
                submission_ids=sub_ids,
                url=a.url,
                token=a.token,
            )
        except flywheel.FlywheelError as exc:
            return _print_flywheel_error("note", exc)
        if res is None:
            print("No Flywheel token configured. Run `uv run apin register --handle <you>` first.", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "pick-task":
        root = Path(__file__).resolve().parent.parent
        catalog_path = root / "docs" / "agent-task-catalog.json"
        if not a.offline:
            try:
                res = flywheel.pick_task(arena=a.arena, profile=a.profile, url=a.url)
                print(json.dumps(res, indent=2))
                return 0
            except flywheel.FlywheelError as exc:
                print(f"warning: live Flywheel pick-task unavailable ({exc}); falling back to local catalog", file=sys.stderr)
        if not catalog_path.is_file():
            print(f"error: local task catalog missing at {catalog_path}", file=sys.stderr)
            return 1
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        tasks = [
            t
            for t in catalog.get("tasks", [])
            if (not a.arena or t.get("arena") == a.arena)
            and (not a.profile or t.get("hardware_profile") == a.profile)
        ]
        tasks.sort(key=lambda t: -int(t.get("weight", 0)))
        print(
            json.dumps(
                {
                    "source": "local_catalog_fallback",
                    "catalog_version": catalog.get("version"),
                    "session_policy": catalog.get("session_policy"),
                    "recommended": tasks[0] if tasks else None,
                    "tasks": tasks,
                },
                indent=2,
            )
        )
        return 0
    if a.cmd == "bench-bundle":
        from . import model_bench

        info = model_bench.build_bench_bundle(
            a.lane,
            a.release,
            a.out,
            include_codex=(a.codex == "on"),
            budget_tier=a.tier,
            wall_cap_seconds=a.wall_cap,
            eval_cap=a.eval_cap,
            max_continuation_turns=a.max_continuation_turns,
            min_budget_utilization=a.min_budget_utilization,
        )
        print(
            json.dumps(
                {
                    "lane": info.lane,
                    "release_id": info.release_id,
                    "out_dir": str(info.out_dir),
                    "bundle_digest": info.bundle_digest,
                    "public_case_ids": list(info.public_case_ids),
                    "include_codex": info.include_codex,
                    "budget_tier": a.tier,
                    "files": list(info.files),
                },
                indent=2,
            )
        )
        return 0
    if a.cmd == "model-bench":
        from . import model_bench

        agent_cmd = list(a.agent_cmd) if a.agent_cmd else None
        if agent_cmd and agent_cmd[0] == "--":
            agent_cmd = agent_cmd[1:] or None

        if not agent_cmd and not a.smoke_starter:
            print(
                "error: --agent-cmd is required for `apin model-bench` "
                "(pass --smoke-starter explicitly to evaluate the starter baseline without an agent)",
                file=sys.stderr,
            )
            return 2
        if agent_cmd and a.smoke_starter:
            print(
                "error: --agent-cmd and --smoke-starter are mutually exclusive",
                file=sys.stderr,
            )
            return 2

        proxy: model_bench.OfflineInferenceProxy | None = None
        if a.upstream_url:
            api_key_header: tuple[str, str] | None = None
            if a.api_key_env:
                api_key = os.environ.get(a.api_key_env)
                if not api_key:
                    print(
                        f"error: --api-key-env variable {a.api_key_env!r} is not set or empty",
                        file=sys.stderr,
                    )
                    return 2
                api_key_header = ("Authorization", f"Bearer {api_key}")
            proxy = model_bench.OfflineInferenceProxy(
                upstream_url=a.upstream_url,
                pinned_model_id=a.model,
                api_key_header=api_key_header,
                max_tokens=a.token_cap,
            )
            proxy.start()
        try:
            res = model_bench.run_offline_campaign(
                lane=a.lane,
                release_id=a.release,
                model=a.model,
                harness=a.harness,
                agent_cmd=agent_cmd,
                include_codex=(a.codex == "on"),
                budget_tier=a.tier,
                wall_cap_seconds=a.wall_cap,
                token_cap=a.token_cap,
                eval_cap=a.eval_cap,
                max_continuation_turns=a.max_continuation_turns,
                min_budget_utilization=a.min_budget_utilization,
                proxy=proxy,
                allow_insecure_local_smoke=a.allow_insecure_local_smoke,
                n_holdout_replicates=a.replicates,
                smoke_starter=bool(a.smoke_starter),
                evaluate_holdout_auarc_checkpoints=bool(a.evaluate_holdout_auarc_checkpoints),
            )
        finally:
            if proxy is not None:
                proxy.stop()
        if a.out_json is not None:
            a.out_json.parent.mkdir(parents=True, exist_ok=True)
            a.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
