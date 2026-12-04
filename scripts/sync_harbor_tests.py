#!/usr/bin/env python3
"""Regenerate the generated files under harbor/tasks/ (v2: lanes O, C1, C2, C3) from their sources.

  - autoresearch/lanes/<LANE>/start.py, the lane's starting code, is copied byte for byte to
    harbor/tasks/<task>/environment/baseline.py (the agent's starting file), tests/baseline.py (the
    verifier's starting-code denominator) and tests/reference.py (the lane's Stan 2.37 NUTS
    reference, which is the starting code in v2). The copies must be exact: the verifier's frozen
    scores are keyed by each file's SHA-256, and v2_eval.baseline_is_lane_start compares the
    baseline report's source with start.py.
  - harbor/verify.py is copied verbatim to every harbor/tasks/*/tests/verify.py.
  - tests/frontier.py is written as a copy of start.py only when it is missing: the frontier at
    freeze time is written by scripts/freeze_harbor_references.py (--frontier), not here.

`--check` also fails when harbor/tasks/ holds a task directory that is not one of the four.

    uv run python scripts/sync_harbor_tests.py          # write
    uv run python scripts/sync_harbor_tests.py --check  # exit 1 if any copy drifted
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARBOR = ROOT / "harbor"
TASKS = HARBOR / "tasks"
LANES = ROOT / "autoresearch" / "lanes"

# Lane -> task directory. Must agree with harbor/verify.py::LANE_TASKS.
TASK_DIRS = {
    "O": "o-open-inference",
    "C1": "c1-warmup-preconditioning",
    "C2": "c2-transition-kernel",
    "C3": "c3-nonlinear-transport",
}
# Authored files every task must have (not generated).
AUTHORED = ("task.toml", "instruction.md", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh")


def expected_files() -> dict[Path, bytes]:
    verify = (HARBOR / "verify.py").read_bytes()
    out: dict[Path, bytes] = {}
    for lane, task in sorted(TASK_DIRS.items()):
        start = (LANES / lane / "start.py").read_bytes()
        out[TASKS / task / "environment" / "baseline.py"] = start
        out[TASKS / task / "tests" / "baseline.py"] = start
        out[TASKS / task / "tests" / "reference.py"] = start
        out[TASKS / task / "tests" / "verify.py"] = verify
    return out


def problems() -> list[str]:
    out = [f"drift: {p.relative_to(ROOT)}" for p, data in expected_files().items()
           if not p.is_file() or p.read_bytes() != data]
    for task in TASK_DIRS.values():
        for rel in AUTHORED + ("tests/frontier.py",):
            if not (TASKS / task / rel).is_file():
                out.append(f"missing: harbor/tasks/{task}/{rel}")
    extra = sorted(p.name for p in TASKS.iterdir() if p.is_dir() and p.name not in TASK_DIRS.values())
    out += [f"unknown task: harbor/tasks/{name}" for name in extra]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="report drift instead of writing")
    a = ap.parse_args(argv)
    if a.check:
        bad = problems()
        for line in bad:
            print(line)
        return 1 if bad else 0
    for p, data in expected_files().items():
        if not p.is_file() or p.read_bytes() != data:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            print(f"wrote {p.relative_to(ROOT)}")
    for lane, task in TASK_DIRS.items():
        front = TASKS / task / "tests" / "frontier.py"
        if not front.is_file():
            front.write_bytes((LANES / lane / "start.py").read_bytes())
            print(f"wrote {front.relative_to(ROOT)} (the starting code: no frontier frozen yet)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
