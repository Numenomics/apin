#!/usr/bin/env python3
"""Deterministically partition pytest test files into balanced shards."""

from __future__ import annotations

import pathlib
import sys

# Empirical CI durations (seconds, serial on ubuntu-latest) for the heaviest
# test modules so LPT greedy partitioning balances wall-clock time across shards.
KNOWN_WEIGHTS: dict[str, int] = {
    "test_bnn_suite.py": 130,
    "test_anti_gaming_spine.py": 77,
    "test_frontier_eval.py": 63,
    "test_v3_redesign_upgrades.py": 59,
    "test_open_ended_evals.py": 56,
    "test_referee_v2_redteam.py": 35,
    "test_v3_slice0.py": 20,
    "test_frontier_stan.py": 14,
    "test_v3_slice2.py": 12,
    "test_v3_slice1.py": 12,
    "test_prism_eval.py": 10,
    "test_colab_orchestrator.py": 7,
    "test_v3_slice3.py": 6,
    "test_pfn_ppd.py": 4,
    "test_v3_slice5.py": 4,
    "test_cascade_v06_audit_fixes.py": 4,
}


def select_shard(files: list[pathlib.Path], index: int, total: int) -> list[pathlib.Path]:
    if total < 1 or index < 1 or index > total:
        raise ValueError(f"Invalid shard {index}/{total}: require 1 <= index <= total")
    ordered = sorted(files, key=lambda p: (-KNOWN_WEIGHTS.get(p.name, 2), p.name))
    loads = [0] * total
    buckets: list[list[pathlib.Path]] = [[] for _ in range(total)]
    for path in ordered:
        idx = min(range(total), key=lambda i: (loads[i], len(buckets[i]), i))
        buckets[idx].append(path)
        loads[idx] += KNOWN_WEIGHTS.get(path.name, 2)
    return sorted(buckets[index - 1], key=lambda p: p.name)


def main(argv: list[str]) -> int:
    if len(argv) != 2 or "/" not in argv[1]:
        print("Usage: pytest_shard.py INDEX/TOTAL (e.g. 1/2)", file=sys.stderr)
        return 2
    idx_s, total_s = argv[1].split("/", 1)
    index, total = int(idx_s), int(total_s)
    root = pathlib.Path(__file__).resolve().parent.parent
    files = sorted((root / "tests").glob("test_*.py"))
    if not files:
        print("No test files found under tests/", file=sys.stderr)
        return 1
    chosen = select_shard(files, index, total)
    for path in chosen:
        print(path.relative_to(root).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
