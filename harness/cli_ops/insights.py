"""CLI handlers for negative memory, multi-objective Pareto frontiers, and cross-lane composition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import compose, flywheel, negative_memory


def cmd_ar_memory(a: argparse.Namespace, *, root: Path) -> int:
    lane = a.lane.upper() if a.lane else None
    payload = negative_memory.collect_negative_memory(
        lane=lane,
        failure_mode=a.failure_mode,
        limit=a.limit,
        include_remote=not a.offline,
        root=root,
    )
    if a.out is not None:
        negative_memory.write_jsonl(payload, Path(a.out))
    if a.json_output:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(negative_memory.format_digest(payload))
        if a.out is not None:
            print(f"\nWrote JSONL mirror to {a.out}")
    return 0


def cmd_ar_pareto(a: argparse.Namespace) -> int:
    lane = a.lane.upper() if a.lane else None
    try:
        resp = flywheel.get_pareto(lane=lane)
    except flywheel.FlywheelError as exc:
        print(f"Flywheel error: {exc}", file=sys.stderr)
        return 1
    if resp is None:
        print("Flywheel unreachable or unconfigured.", file=sys.stderr)
        return 1
    if a.json_output:
        print(json.dumps(resp, indent=2))
        return 0
    print(f"=== Pareto Frontier (release {resp.get('release')}) ===")
    for ln, info in sorted((resp.get("lanes") or {}).items()):
        pts = info.get("frontier") or []
        print(f"\nLane {ln}: {len(pts)} non-dominated / {info.get('total_considered', 0)} considered")
        for p in pts:
            wmr = p.get("worst_model_ratio")
            ws = p.get("wall_speedup")
            wmr_s = f" worst={wmr:.2f}x" if isinstance(wmr, (int, float)) else ""
            ws_s = f" wall={ws:.2f}x" if isinstance(ws, (int, float)) else ""
            ci = p.get("verified_ci_low")
            ci_s = f" ci_low={ci:.2f}x" if isinstance(ci, (int, float)) else ""
            step_s = " [STEP]" if p.get("frontier_step") else ""
            print(
                f"  - {p.get('node_id')}: {p.get('verified_speedup', 0):.2f}x{ci_s}{wmr_s}{ws_s}{step_s} "
                f"({p.get('title') or ''})"
            )
    return 0


def cmd_ar_compose(a: argparse.Namespace, *, root: Path) -> int:
    if a.ablation_dir is not None:
        manifest = compose.write_ablation_matrix(
            c1_path=a.c1,
            c2_path=a.c2,
            c3_path=a.c3,
            out_dir=Path(a.ablation_dir),
            warmup_fraction=a.warmup_fraction,
            root=root,
        )
        if a.json_output:
            print(json.dumps({"variants": manifest}, indent=2))
        else:
            print(f"Wrote {len(manifest)} ablation variants to {a.ablation_dir}:")
            for item in manifest:
                print(f"  - {item['variant']:16s} -> {item['out']} (sha256:{item['sha256'][:12]})")
        return 0

    out_path = a.out or (root / "autoresearch" / "lanes" / "O" / "composed_submission.py")
    spec = compose.ComposeSpec(
        c1_path=a.c1,
        c2_path=a.c2,
        c3_path=a.c3,
        warmup_fraction=a.warmup_fraction,
    )
    _, meta = compose.compose_files(spec, out_path=Path(out_path), root=root)
    if a.json_output:
        print(json.dumps(meta, indent=2))
    else:
        print(f"Composed Track O submission -> {meta['out']} (sha256:{meta['sha256'][:12]})")
        print(f"  C1: {meta['c1']}")
        print(f"  C2: {meta['c2']}")
        if meta["c3"]:
            print(f"  C3: {meta['c3']}")
    return 0
