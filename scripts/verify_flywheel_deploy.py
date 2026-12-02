#!/usr/bin/env python3
"""Post-deploy canary for the apin Flywheel Worker.

Verifies that a live Flywheel deployment is NOT suffering from migration/deploy drift:
  1. `/api/health` advertises `real_gate` matching `autoresearch/real_gate.json` (`id` and `len(required)`).
  2. `/api/frontier` advertises the same `real_gate`.
  3. Every node returned in `/api/frontier` has a verifier-posted real-posterior gate pass
     (`real_gate == gate_id`, `real_stan_passed == required`, `real_stan_total == required`).
  4. `/join.txt` is reachable and contains the prompt-injection trust boundary.

Usage:
    uv run python scripts/verify_flywheel_deploy.py
    uv run python scripts/verify_flywheel_deploy.py --url https://apin-flywheel.m0hawk.workers.dev
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import real_gate  # noqa: E402


def _fetch_text(url: str) -> str:
    return subprocess.check_output(["curl", "-fsSL", "--max-time", "15", url], text=True)


def check_deployment(base_url: str, *, gate: dict | None = None, fetcher=_fetch_text) -> tuple[bool, list[str]]:
    """Return `(ok, problems)` for a live Flywheel base URL."""
    gate = gate or real_gate.load()
    want_id = gate["id"]
    want_req = len(gate["required"])
    base = base_url.rstrip("/")
    problems: list[str] = []

    try:
        health = json.loads(fetcher(f"{base}/api/health"))
    except Exception as exc:
        return False, [f"/api/health failed: {exc}"]

    if not health.get("ok"):
        problems.append(f"/api/health returned ok={health.get('ok')!r}")
    if health.get("real_gate") != want_id:
        problems.append(
            f"/api/health real_gate={health.get('real_gate')!r}, expected {want_id!r} "
            "(Worker deploy or migration 0006_real_gate.sql is stale)"
        )
    if health.get("real_gate_required") != want_req:
        problems.append(f"/api/health real_gate_required={health.get('real_gate_required')!r}, expected {want_req}")

    try:
        fr = json.loads(fetcher(f"{base}/api/frontier"))
    except Exception as exc:
        problems.append(f"/api/frontier failed: {exc}")
        return False, problems

    if fr.get("real_gate") != want_id:
        problems.append(f"/api/frontier real_gate={fr.get('real_gate')!r}, expected {want_id!r}")

    for lane, node in sorted((fr.get("frontier") or {}).items()):
        if not isinstance(node, dict):
            continue
        nid = node.get("id", "?")
        ng = node.get("real_gate")
        np_ = node.get("real_stan_passed")
        nt = node.get("real_stan_total")
        if ng != want_id or np_ != want_req or nt != want_req:
            problems.append(
                f"ungated frontier node in lane {lane}: {nid} "
                f"(real_gate={ng!r}, passed={np_}/{nt}, speedup={node.get('speedup')})"
            )

    try:
        jt = fetcher(f"{base}/join.txt")
        if "UNTRUSTED DATA" not in jt:
            problems.append("/join.txt is missing the prompt-injection trust boundary")
    except Exception as exc:
        problems.append(f"/join.txt unreachable: {exc}")

    return len(problems) == 0, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="https://apin-flywheel.m0hawk.workers.dev")
    a = ap.parse_args(argv)
    ok, problems = check_deployment(a.url)
    if ok:
        print(f"OK: {a.url} matches local real_gate and has zero ungated frontier entries.")
        return 0
    print(f"DEPLOY DRIFT DETECTED on {a.url}:", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
