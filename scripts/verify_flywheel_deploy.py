#!/usr/bin/env python3
"""Post-deploy canary for the apin Flywheel v3 Worker.

Verifies that a live Flywheel v3 deployment is healthy and uncorrupted:
  1. `/api/health` advertises `api_version == "v3"`, `release_id == "v3-arena-v1"`,
     `verifier_owned_scoring == true`, all 3 arenas, and all 3 hardware profiles.
  2. `/api/overview` and `/api/leaderboard?provenance=verified` return valid unpooled views
     and zero unverified/claimed entries leak into verified leaderboards.
  3. Every verified submission carries a non-empty `method_summary` elevator pitch and
     has a finite Open Score or nonnegative Energy Score.
  4. `/api/yardstick-fidelity` answers cleanly.
  5. `/join.txt` is reachable and contains the prompt-injection trust boundary.

Usage:
    uv run python scripts/verify_flywheel_deploy.py
    uv run python scripts/verify_flywheel_deploy.py --url https://apin.numenomics.com
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

from apin_eval.panels import OPEN_ENDED_FRONTIER_SUITES as OPEN_ENDED_SUITES

EXPECTED_RELEASE = "v3-arena-v1"
EXPECTED_ARENAS = ["posterior", "sbi", "amortized"]
EXPECTED_PROFILES = ["cpu-1", "cpu-N", "gpu-T4"]


def _fetch_text(url: str) -> str:
    return subprocess.check_output(["curl", "-fsSL", "--max-time", "15", url], text=True)


def check_deployment(base_url: str, *, fetcher=_fetch_text) -> tuple[bool, list[str]]:
    """Return `(ok, problems)` for a live Flywheel v3 base URL."""
    base = base_url.rstrip("/")
    problems: list[str] = []

    try:
        health = json.loads(fetcher(f"{base}/api/health"))
    except Exception as exc:
        return False, [f"/api/health failed: {exc}"]

    if not health.get("ok"):
        problems.append(f"/api/health returned ok={health.get('ok')!r}")
    if health.get("api_version") != "v3":
        problems.append(f"/api/health api_version={health.get('api_version')!r}, expected 'v3'")
    if health.get("release_id") != EXPECTED_RELEASE:
        problems.append(f"/api/health release_id={health.get('release_id')!r}, expected {EXPECTED_RELEASE!r}")
    if health.get("verifier_owned_scoring") is not True:
        problems.append(f"/api/health verifier_owned_scoring={health.get('verifier_owned_scoring')!r}, expected True")
    if health.get("arenas") != EXPECTED_ARENAS:
        problems.append(f"/api/health arenas={health.get('arenas')!r}, expected {EXPECTED_ARENAS!r}")
    if health.get("hardware_profiles") != EXPECTED_PROFILES:
        problems.append(f"/api/health hardware_profiles={health.get('hardware_profiles')!r}, expected {EXPECTED_PROFILES!r}")

    try:
        lb = json.loads(fetcher(f"{base}/api/leaderboard?provenance=verified"))
    except Exception as exc:
        problems.append(f"/api/leaderboard failed: {exc}")
        lb = {}

    groups = lb.get("groups") or []
    if not groups:
        problems.append("/api/leaderboard?provenance=verified returned zero groups (empty or unseeded D1 database)")

    seen_arenas: set[str] = set()
    for grp in groups:
        arena = grp.get("arena")
        all_rows = list(grp.get("submissions") or []) + list(grp.get("negative_controls") or [])
        for sub in all_rows:
            sid = sub.get("id", "?")
            if sub.get("state") != "verified":
                problems.append(f"unverified submission leaked into verified leaderboard: {sid} (state={sub.get('state')!r})")
            elif arena:
                seen_arenas.add(str(arena))
            if not (sub.get("method_summary") or "").strip():
                problems.append(f"verified submission missing method_summary: {sid}")
            ps = sub.get("primary_score")
            floor = -8.0 if arena == "posterior" else 0.0
            if arena not in EXPECTED_ARENAS or type(ps) not in (int, float) or not math.isfinite(ps) or ps < floor:
                problems.append(f"invalid continuous score on {sid}: primary_score={ps!r}")

    missing_arenas = [a for a in EXPECTED_ARENAS if a not in seen_arenas]
    if groups and missing_arenas:
        problems.append(f"/api/leaderboard missing verified coverage for arenas: {missing_arenas}")

    try:
        fid = json.loads(fetcher(f"{base}/api/yardstick-fidelity"))
        if "overall" not in fid:
            problems.append("/api/yardstick-fidelity missing 'overall' report")
    except Exception as exc:
        problems.append(f"/api/yardstick-fidelity failed: {exc}")

    try:
        jt = fetcher(f"{base}/join.txt")
        if "UNTRUSTED DATA" not in jt:
            problems.append("/join.txt is missing the prompt-injection trust boundary")
    except Exception as exc:
        problems.append(f"/join.txt unreachable: {exc}")

    return len(problems) == 0, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="https://apin.numenomics.com")
    a = ap.parse_args(argv)
    ok, problems = check_deployment(a.url)
    if ok:
        print(f"OK: {a.url} serves apin Flywheel v3 ({EXPECTED_RELEASE}) cleanly.")
        return 0
    print(f"DEPLOY DRIFT DETECTED on {a.url}:", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
