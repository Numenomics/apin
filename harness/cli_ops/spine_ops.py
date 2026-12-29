"""CLI ops for the evaluation spine: paired bench, sealed remote verify, plan/shard/collect.

    apin bench FILE --vs nutpie --vs pathfinder    paired Referee v2 bench (Latin-square blocks)
    apin verify-remote FILE --colab --session S    sealed verify on a named Colab VM, scored locally
    apin verify-remote FILE [--crown-only]         same loop locally in scrubbed subprocesses
    apin plan / shard / collect                    distributed paired benchmark bookkeeping
    apin donate-compute --plan P --shard K         run one shard (on your Colab session or locally)
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

SPINE_CMDS: tuple[str, ...] = ("verify-remote", "donate-compute", "plan", "shard", "collect", "private-pack")


def add_bench_vs_arguments(bn: argparse.ArgumentParser) -> None:
    bn.add_argument("--vs", action="append", default=[], metavar="METHOD", help="paired Referee v2 comparison against a baseline (nutpie, walnutpie, pathfinder, numpyro, blackjax_smc); repeatable")
    bn.add_argument("--draws", type=int, default=1000, help="draws per run for --vs (default: 1000)")
    bn.add_argument("--backend", choices=("mirror", "broker", "bridgestan"), default="mirror", help="density backend for the submission under --vs (default: mirror)")
    bn.add_argument("--out", type=Path, default=None, help="write run.json here (--vs only)")


def add_spine_subcommands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    from .. import models as _models

    plan_splits = ("dev", "val", "holdout", "applied", *_models.posteriordb_splits())

    vr = sub.add_parser("verify-remote", help="sealed verification: salted bundles leave the host, scoring stays local")
    vr.add_argument("file", type=Path, help="Python submission defining approximate(oracle, budget, rng)")
    vr.add_argument("--colab", action="store_true", help="run the zero-secret runner on a named Colab session")
    vr.add_argument("--session", default="apin-verify", help="Colab session name (stopped by name afterwards)")
    vr.add_argument("--config", type=Path, default=None, help="Colab CLI session-state file")
    vr.add_argument("--crown-only", action="store_true", help="only the crown tier (sealed holdout salt); default runs community then crown")
    vr.add_argument("--community-only", action="store_true", help="only the community donor tier (never attempts official crown promotion)")
    vr.add_argument("--cases", default=None, help="comma list of Frontier cases (default: crown cases)")
    vr.add_argument("--reps", type=int, default=4)
    vr.add_argument("--draws", type=int, default=1000)
    vr.add_argument("--max-evals", type=int, default=200_000)
    vr.add_argument("--max-seconds", type=float, default=120.0)
    vr.add_argument("--backend", choices=("mirror", "broker", "bridgestan"), default="broker")
    vr.add_argument("--n-null", type=int, default=400)
    vr.add_argument("--out", type=Path, default=None, help="write the verify report JSON here")
    vr.add_argument("--dry-run", action="store_true", help="print the Colab commands, run nothing remote")
    vr.add_argument("--sandbox", choices=("strict", "process"), default=None, help="broker worker confinement; default strict locally, process with --colab (Colab kernels lack Landlock)")

    pl = sub.add_parser("plan", help="write a Latin-square paired benchmark plan")
    pl.add_argument("--methods", required=True, help="comma list: submission:<path>, native:<path>, numenomics:<worker>, and/or peer names")
    pl.add_argument(
        "--split",
        default=None,
        help=(
            f"the one split this plan covers (public: {', '.join(plan_splits)}; "
            "or a private_* split when --pack-dir / APIN_PRIVATE_HOLDOUT_DIR is set; default: dev)"
        ),
    )
    pl.add_argument("--pack-dir", type=Path, default=None, help="optional external private holdout pack directory (or set APIN_PRIVATE_HOLDOUT_DIR)")
    pl.add_argument("--release-batch-id", default=None, help="optional single-session release batch ID for provenance enforcement")
    pl.add_argument("--numenomics-git-sha", default=None, help="optional pinned numenomics git SHA for pre-run private holdout ledger")
    pl.add_argument("--cases", default=None, help="comma list of Frontier cases inside --split (default: every case of --split)")
    pl.add_argument("--seeds", type=int, default=8)
    pl.add_argument("--base-seed", type=int, default=0)
    pl.add_argument("--n-chains", type=int, default=4, help="chains per run for every peer (default: 4)")
    pl.add_argument("--threads", type=int, default=1, help="cores per cell: 1 = cpu-1, N > 1 = cpu-N (default: 1)")
    pl.add_argument("--warmup", type=int, default=None, help="warmup iterations for NUTS-family peers (default: 1000)")
    pl.add_argument("--shards", type=int, default=1)
    pl.add_argument("--draws", type=int, help="draw cap (default 1000, or 4000 with package defaults)")
    pl.add_argument("--package-defaults", action="store_true", help="uncapped bake-off with strict paired block scoring")
    pl.add_argument("--block-split-ref", action="store_true", help="use disjoint evaluation references per seed")
    pl.add_argument("--backend", choices=("mirror", "broker", "bridgestan"), default="mirror")
    pl.add_argument("--max-evals", type=int, default=200_000)
    pl.add_argument("--max-seconds", type=float, default=60.0)
    pl.add_argument("--n-null", type=int, default=200)
    pl.add_argument("--sandbox", choices=("strict", "process"), default="strict")
    pl.add_argument("--out", type=Path, required=True)

    sh = sub.add_parser("shard", help="cut a plan into per-worker shard files")
    sh.add_argument("plan", type=Path)
    sh.add_argument("--shard", type=int, default=None, help="one shard index (default: all)")
    sh.add_argument("--out-dir", type=Path, required=True)

    co = sub.add_parser("collect", help="merge shard results into run.json")
    co.add_argument("plan", type=Path)
    co.add_argument("results", type=Path, nargs="+")
    co.add_argument("--out", type=Path, required=True)
    co.add_argument("--pack-dir", type=Path, default=None, help="optional external private holdout pack directory (or set APIN_PRIVATE_HOLDOUT_DIR)")
    co.add_argument("--require-complete", action="store_true", help="reject runtime failures and missing seeds")
    co.add_argument("--include-quarantined", action="store_true", help="aggregate cells of drift-quarantined shards too (recorded in run.json)")
    co.add_argument("--enforce-release-batch", action="store_true", help="enforce single-session, single-SHA, <=48h window, and anti-stitching checks")
    co.add_argument("--seal-shard-dir", type=Path, default=None, help="write/verify write-once raw_shard_checksums.json in this shard directory (aborts if max_drift > 0.15)")

    pp = sub.add_parser("private-pack", help="inspect and strictly validate an opt-in external private holdout pack")
    pp_sub = pp.add_subparsers(dest="private_pack_cmd", required=True)
    pp_val = pp_sub.add_parser("validate", help="validate pack_manifest.json, SHA-256 digests, split isolation, and optional logz_manifest.json")
    pp_val.add_argument("--pack-dir", type=Path, default=None, help="external private holdout pack directory (or set APIN_PRIVATE_HOLDOUT_DIR)")
    pp_val.add_argument("--json", action="store_true", dest="json_output")

    dc = sub.add_parser("donate-compute", help="run one plan shard on your own Colab session (or locally)")
    dc.add_argument("--plan", type=Path, required=True)
    dc.add_argument("--shard", type=int, required=True)
    dc.add_argument("--session", default=None, help="Colab session name; omit to run locally")
    dc.add_argument("--config", type=Path, default=None)
    dc.add_argument("--out", type=Path, required=True, help="shard result JSON")
    dc.add_argument("--timeout", type=float, default=1800.0)
    dc.add_argument("--dry-run", action="store_true")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_bench_vs(args: argparse.Namespace) -> int:
    from apin_eval import eval_orchestrator as co
    from apin_eval.panels import ALL_BOARD_SPECS
    from apin_eval.v08_suite import V08_HEADLINE_SPLITS

    sub = Path(args.file)
    if not sub.is_file() or sub.suffix != ".py":
        print("--vs needs a Python submission file", file=sys.stderr)
        return 2
    unknown = [m for m in args.vs if m not in co.BASELINE_METHODS]
    if unknown:
        print(f"unknown --vs methods {unknown}; expected {list(co.BASELINE_METHODS)}", file=sys.stderr)
        return 2
    plan = co.make_plan(
        ALL_BOARD_SPECS[args.board].case_ids,
        [f"submission:{sub.resolve()}", *args.vs],
        split=args.board if args.board in V08_HEADLINE_SPLITS else None,
        n_seeds=args.reps,
        n_draws=args.draws,
        backend=args.backend,
        budget={"max_evaluations": 200_000, "max_seconds": float(args.timeout) * 8},
    )
    shard = {**{k: v for k, v in plan.items() if k not in ("cells", "shards")}, "shard": 0, "cells": [c.to_json() for c in co.shard_cells(plan, 0)]}
    res = co.run_worker(shard, Path(tempfile.mkdtemp(prefix="apin-bench-vs-")))
    run = co.collect(plan, [res], include_quarantined=True)
    if res["quarantined"]:
        print(f"warning: calibration drift {res['calibration']['drift']:.1%} > {co.DRIFT_LIMIT:.0%}; timings are noisy (local bench keeps the cells)", file=sys.stderr)
    if args.out:
        Path(args.out).write_bytes(co.dump_run(run))
    if args.json_output:
        print(co.dump_run(run).decode())
    else:
        print(format_run_summary(run))
    return 0


def format_run_summary(run: dict[str, Any]) -> str:
    lines = [f"plan {run['plan_id']}  split {run.get('split') or '-'}  {run.get('hardware_profile') or ''}  N={run['n_draws']}  cells {run['n_cells_collected']}/{run['n_cells_planned']}  quarantined shards {run['quarantined_shards'] or 'none'}"]
    for cid, ms in run["per_case"].items():
        lines.append(f"\n{cid}  ranking: {' > '.join(_short(m) for m in run['rankings'].get(cid, []))}")
        for m, v in ms.items():
            if not v.get("reliability"):
                lines.append(f"  {_short(m):<28} unavailable {v['status']}")
                continue
            be = (v.get("bias_ess") or {}).get("bias_ess")
            lines.append(
                f"  {_short(m):<28} {v['reliability']:<11} rungs {v['rungs']}  n_rel~{v['median_n_rel']:.0f}  "
                f"bias_ess {'-' if be is None else f'{be:.1f}'}  rmst {v['rmst_s']:.2f}s  wall~{v['median_wall_s']:.2f}s"
            )
    return "\n".join(lines)


def _short(method: str) -> str:
    return "submission:" + Path(method.split(":", 1)[1]).name if method.startswith("submission:") else method


def cmd_verify_remote(args: argparse.Namespace) -> int:
    from .. import verify_driver as vd
    from .. import verify_policy

    if getattr(args, "community_only", False) and args.crown_only:
        print("cannot combine --community-only and --crown-only", file=sys.stderr)
        return 2

    cases = tuple(c for c in (args.cases.split(",") if args.cases else vd.CROWN_CASES) if c)
    if getattr(args, "community_only", False):
        tiers: tuple[str, ...] = ("community",)
        verification_tier = "community"
    elif args.crown_only:
        tiers = ("crown",)
        verification_tier = "official"
    else:
        tiers = ("community", "crown")
        verification_tier = "official"
    reports: dict[str, Any] = {}
    for tier in tiers:
        try:
            verify_policy.resolve_tier_salt(tier)
        except verify_policy.PolicyViolation as exc:
            print(f"{tier}: {exc}", file=sys.stderr)
            return 2
        sandbox = args.sandbox or ("process" if args.colab else "strict")
        kw = dict(tier=tier, case_ids=cases, n_reps=args.reps, n_draws=args.draws, max_evals=args.max_evals, max_seconds=args.max_seconds, backend=args.backend, n_null=args.n_null, sandbox=sandbox)
        if args.colab:
            reports[tier] = vd.verify_remote_colab(args.file, session=f"{args.session}-{tier}", config=args.config, dry_run=args.dry_run, **kw)
        else:
            reports[tier] = vd.verify_local(args.file, **kw)
    out = {
        "verification_tier": verification_tier,
        "backend": "colab-remote" if args.colab else args.backend,
        "tiers": reports,
    }
    text = json.dumps(out, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text if args.dry_run else json.dumps({t: r.get("reliability") for t, r in reports.items()}))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    from apin_eval import eval_orchestrator as co

    budget: dict[str, Any] = {"max_evaluations": args.max_evals, "max_seconds": args.max_seconds, "n_chains": args.n_chains, "threads": args.threads}
    if args.package_defaults:
        budget = co.sota_bakeoff_budget(args.threads)
    if args.block_split_ref:
        budget["block_split_ref"] = True
    if args.warmup is not None:
        budget["warmup"] = args.warmup
    cases = [c for c in (args.cases or "").split(",") if c]
    split = args.split
    if split is None and getattr(args, "pack_dir", None) is None and not cases:
        split = "dev"
    plan = co.make_plan(
        cases,
        [m for m in args.methods.split(",") if m],
        n_seeds=args.seeds,
        n_draws=args.draws,
        n_shards=args.shards,
        base_seed=args.base_seed,
        backend=args.backend,
        budget=budget,
        n_null=args.n_null,
        sandbox=args.sandbox,
        split=split,
        pack_dir=getattr(args, "pack_dir", None),
        release_batch_id=getattr(args, "release_batch_id", None),
        numenomics_git_sha=getattr(args, "numenomics_git_sha", None),
    )
    Path(args.out).write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"plan_id": plan["plan_id"], "split": plan["split"], "cells": len(plan["cells"]), "shards": plan["n_shards"], "hardware_profile": co.hardware_profile(args.threads)}))
    return 0


def cmd_shard(args: argparse.Namespace) -> int:
    from apin_eval import eval_orchestrator as co

    plan = _load(args.plan)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx = [args.shard] if args.shard is not None else list(range(int(plan["n_shards"])))
    for k in idx:
        p = co.write_shard(plan, k, args.out_dir / f"shard_{k:03d}.json")
        print(p)
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    from apin_eval import eval_orchestrator as co

    plan = _load(args.plan)
    if getattr(args, "pack_dir", None) is not None:
        plan = {
            **plan,
            "private_pack": {**(plan.get("private_pack") or {}), "pack_dir": str(Path(args.pack_dir).expanduser().resolve())},
        }
    is_private_plan = bool(plan.get("private_pack")) or any(
        str(c).startswith("priv_") for c in plan.get("case_ids") or ()
    )
    seal_dir = getattr(args, "seal_shard_dir", None)
    if seal_dir is not None and not is_private_plan:
        from apin_eval.provenance import compute_raw_shard_checksums

        # Verify that --seal-shard-dir matches the exact collected shard file set.
        compute_raw_shard_checksums(seal_dir, expected_files=args.results)

    run = co.collect(
        plan,
        [_load(p) for p in args.results],
        include_quarantined=args.include_quarantined,
        require_complete=args.require_complete,
        enforce_release_batch=True if is_private_plan else bool(getattr(args, "enforce_release_batch", False)),
        shard_dir=seal_dir,
        seal_shards=bool(seal_dir is not None),
        expected_shard_files=args.results if seal_dir is not None else None,
    )
    data = co.dump_run(run)
    Path(args.out).write_bytes(data)
    print(json.dumps({"plan_id": run["plan_id"], "bytes": len(data), "missing": run["n_missing"], "quarantined_shards": run["quarantined_shards"]}))
    return 0


def cmd_private_pack(args: argparse.Namespace) -> int:
    from apin_eval.private_pack import PRIVATE_PACK_ENV_VAR, PrivatePackError, load_private_pack

    try:
        pack = load_private_pack(getattr(args, "pack_dir", None))
    except PrivatePackError as exc:
        print(f"private-pack validation failed: {exc}", file=sys.stderr)
        return 1
    if pack is None:
        print(
            f"no private pack configured (pass --pack-dir <path> or set {PRIVATE_PACK_ENV_VAR})",
            file=sys.stderr,
        )
        return 2
    summary = pack.summary_dict()
    if getattr(args, "json_output", False):
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"private-pack valid: {pack.pack_id} v{pack.pack_version} "
            f"primary={pack.primary_split} ({len(pack.primary_targets)} targets)"
            + (f" salted={pack.salted_split} ({len(pack.salted_targets)} targets)" if pack.salted_targets else "")
            + (f" logz={len(pack.logz_manifest.models)} models" if pack.logz_manifest else "")
        )
    return 0


def cmd_donate_compute(args: argparse.Namespace) -> int:
    from apin_eval import eval_orchestrator as co

    plan = _load(args.plan)
    wd = Path(tempfile.mkdtemp(prefix="apin-donate-"))
    shard_file = co.write_shard(plan, args.shard, wd / f"shard_{args.shard:03d}.json")
    if args.session is None:
        res = co.run_worker(_load(shard_file), wd / "work")
        Path(args.out).write_bytes(co.dump_run(res))
        print(json.dumps({"shard": args.shard, "rows": len(res["rows"]), "quarantined": res["quarantined"]}))
        return 0
    sess = co.ColabSession(args.session, args.config)
    tgz = co.pack_apin(Path(__file__).resolve().parents[2], wd / "apin.tgz")
    run = co.run_shard_on_colab(sess, shard_file, tgz, Path(args.out), timeout=args.timeout, dry_run=args.dry_run)
    if args.dry_run:
        for c in run.commands:
            print(co.shell_join(c))
    return 0


def dispatch_spine_cmd(cmd: str, args: argparse.Namespace) -> int:
    return {
        "verify-remote": cmd_verify_remote,
        "plan": cmd_plan,
        "shard": cmd_shard,
        "collect": cmd_collect,
        "donate-compute": cmd_donate_compute,
        "private-pack": cmd_private_pack,
    }[cmd](args)


__all__ = ["SPINE_CMDS", "add_bench_vs_arguments", "add_spine_subcommands", "cmd_bench_vs", "dispatch_spine_cmd", "format_run_summary"]
