#!/usr/bin/env python3
"""End-to-end live runner for apin v3 Slice 5: SciML ODE/PDE Frontier Suite & Multi-Fidelity Oracle.

Run under pure NumPy/SciPy:
    uv run python scripts/run_slice5_sciml.py --no-jax

Run with live JAX + Diffrax FP64 verification and report generation:
    uv run --with jax --with diffrax python scripts/run_slice5_sciml.py --write-report docs/SLICE5_REPORT.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.sciml_report import run_slice5_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run apin v3 Slice 5 SciML Frontier suite end-to-end.")
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--straggler-proposals", type=int, default=64)
    parser.add_argument("--no-jax", action="store_true")
    parser.add_argument("--seed", type=int, default=20260505)
    parser.add_argument("--write-report", type=Path, default=None)
    args = parser.parse_args()

    md = run_slice5_report(
        n_draws=args.draws,
        n_warmup=args.warmup,
        n_straggler=args.straggler_proposals,
        run_jax=not args.no_jax,
        seed=args.seed,
    )
    print(md)
    if args.write_report is not None:
        args.write_report.write_text(md, encoding="utf-8")
        print(f"\nWrote Slice 5 report to {args.write_report}")


if __name__ == "__main__":
    main()
