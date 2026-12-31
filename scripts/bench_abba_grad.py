#!/usr/bin/env python3
"""CLI entrypoint for the ABBA interleaved gradient evaluation micro-benchmark.

Examples:
  uv run python scripts/bench_abba_grad.py --synthetic-dim 16 --blocks 8 --iters 500
  uv run python scripts/bench_abba_grad.py --so-a /path/a_model.so --so-b /path/b_model.so --data model_data.json --cpu 0 --json-out abba.json
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.abba_bench import main

if __name__ == "__main__":
    raise SystemExit(main())
