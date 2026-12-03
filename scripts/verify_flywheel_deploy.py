#!/usr/bin/env python3
"""Post-deploy canary for the apin Flywheel Worker.

Verifies that a live Flywheel deployment is NOT suffering from migration/deploy drift:
  1. `/api/health` advertises the v2 release of `autoresearch/real_gate.json`: `real_gate` (the
     `id`), `real_gate_required` (`len(required)`), `verifier_owned_scoring == true` and
     `v2_lanes == ["O", "C1", "C2", "C3", "S"]` (the `lanes` of the release).
  2. `/api/frontier` advertises the same `real_gate` and only posterior lanes, and each posterior
     lane's chart (`/api/lanes/<lane>/chart`, which reads the columns of migration 0007) answers
     with the release yardstick, even on an empty database.
  3. Every node returned in `/api/frontier` carries an independent verifier's passing v2 verdict:
     `verified_speedup > 0`, `real_gate == id`, every required model passed (counts and the exact
     `real_models_passed` list), `sbc_passed`, and `invariance_passed` on C2.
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
    want_models = sorted(gate["required"])
    want_lanes = list(gate.get("lanes") or ["O", "C1", "C2", "C3", "S"])
    want_algo = set(gate.get("algo_lanes") or ["O", "C1", "C2", "C3"])
    want_yardstick = gate.get("yardstick") or want_id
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
            "(Worker deploy or migration 0007_v2_lanes.sql / 0008_release_v2_real_sbc_v2.sql is stale)"
        )
    if health.get("real_gate_required") != want_req:
        problems.append(f"/api/health real_gate_required={health.get('real_gate_required')!r}, expected {want_req}")
    if health.get("verifier_owned_scoring") is not True:
        problems.append(f"/api/health verifier_owned_scoring={health.get('verifier_owned_scoring')!r}, expected True "
                        "(the Worker still takes the score from authors)")
    if health.get("v2_lanes") != want_lanes:
        problems.append(f"/api/health v2_lanes={health.get('v2_lanes')!r}, expected {want_lanes!r}")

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
        why = []
        if lane not in want_algo:
            why.append("not a posterior lane")
        vs = node.get("verified_speedup")
        if not isinstance(vs, (int, float)) or isinstance(vs, bool) or not vs > 0:
            why.append(f"verified_speedup={vs!r}")
        if node.get("real_gate") != want_id or node.get("real_stan_passed") != want_req or node.get("real_stan_total") != want_req:
            why.append(f"real_gate={node.get('real_gate')!r}, passed={node.get('real_stan_passed')}/{node.get('real_stan_total')}")
        if sorted(node.get("real_models_passed") or []) != want_models:
            why.append(f"real_models_passed={node.get('real_models_passed')!r}")
        if node.get("sbc_passed") not in (1, True) and gate.get("sbc_required", True):
            why.append(f"sbc_passed={node.get('sbc_passed')!r}")
        if lane == "C2" and node.get("invariance_passed") not in (1, True) and gate.get("c2_invariance_required", True):
            why.append(f"invariance_passed={node.get('invariance_passed')!r}")
        if why:
            problems.append(f"ungated frontier node in lane {lane}: {nid} ({'; '.join(why)})")

    # A route that reads the columns of migration 0007 and the release yardstick it stores: a
    # Worker deployed without the migration answers health and an empty frontier, but not this.
    for lane in sorted(want_algo):
        try:
            chart = json.loads(fetcher(f"{base}/api/lanes/{lane}/chart?limit=1"))
        except Exception as exc:
            problems.append(f"/api/lanes/{lane}/chart failed: {exc} (migration 0007_v2_lanes.sql missing?)")
            continue
        if chart.get("yardstick") != want_yardstick or chart.get("posterior_frontier") is not True:
            problems.append(f"/api/lanes/{lane}/chart yardstick={chart.get('yardstick')!r}, "
                            f"posterior_frontier={chart.get('posterior_frontier')!r}; expected {want_yardstick!r}, True "
                            "(migration 0007_v2_lanes.sql or 0008_release_v2_real_sbc_v2.sql missing, or its lane_stats seed lost)")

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
        print(f"OK: {a.url} serves the v2 release of local real_gate.json and has zero ungated frontier entries.")
        return 0
    print(f"DEPLOY DRIFT DETECTED on {a.url}:", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
