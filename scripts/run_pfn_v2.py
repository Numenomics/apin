#!/usr/bin/env python3
"""CLI entry point for `apin.pfn_suite.v2` (Gate 0 baselines & H1-H7 prototypes)."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

APIN_ROOT = Path(__file__).resolve().parents[1]
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))

from apin_eval.pfn_v2 import (
    BayesFlowBaseline,
    CascadeMCMCBaseline,
    DiagonalGaussianControl,
    ExactAnalyticOracle,
    ExactGPBaseline,
    LaplaceBaseline,
    LegacyNumenomicsPFNAutoBaseline,
    PriorOnlyControl,
    RustPFNV2MartingaleSolver,
    RustPFNV2TrackASolver,
    RustPFNV2TrackBSolver,
    RustPFNV2WorkerClient,
    SimpleSetFlowBaseline,
    TabICLBaseline,
    TabPFNV2Baseline,
    format_leaderboard,
    run_suite,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("smoke", "fast-gate", "full-bench"), default="fast-gate")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--include-cascade", action="store_true")
    parser.add_argument("--include-legacy-pfn", action="store_true")
    parser.add_argument("--include-tabpfn", action="store_true")
    parser.add_argument("--include-tabicl", action="store_true")
    parser.add_argument("--include-bayesflow", action="store_true")
    parser.add_argument("--include-rust-pfn-v2", action="store_true")
    parser.add_argument("--rust-pfn-v2-bin", type=Path, default=None)
    parser.add_argument("--rust-pfn-v2-weights-dir", type=Path, default=None)
    parser.add_argument("--no-cascade-tasks", action="store_true")
    parser.add_argument("--setflow-epochs", type=int, default=50)
    args = parser.parse_args()

    solvers = [
        PriorOnlyControl(),
        DiagonalGaussianControl(),
        ExactAnalyticOracle(),
        LaplaceBaseline(),
        ExactGPBaseline(),
    ]
    if importlib.util.find_spec("torch") is not None:
        solvers.append(SimpleSetFlowBaseline(hidden_dim=64, n_layers=4, epochs=args.setflow_epochs))
    if args.include_cascade:
        solvers.append(CascadeMCMCBaseline(chains=4, warmup=250))
    if args.include_legacy_pfn:
        solvers.append(LegacyNumenomicsPFNAutoBaseline())
    if args.include_tabpfn:
        solvers.append(TabPFNV2Baseline(device="cpu"))
    if args.include_tabicl:
        solvers.append(TabICLBaseline(device="cpu"))
    if args.include_bayesflow:
        solvers.append(BayesFlowBaseline())

    rust_client: RustPFNV2WorkerClient | None = None
    if args.include_rust_pfn_v2:
        rust_client = RustPFNV2WorkerClient(args.rust_pfn_v2_bin)
        if args.rust_pfn_v2_weights_dir is not None:
            solvers.append(
                RustPFNV2TrackASolver(
                    weights_dir=args.rust_pfn_v2_weights_dir,
                    client=rust_client,
                )
            )
        solvers.append(RustPFNV2TrackBSolver(client=rust_client))
        solvers.append(RustPFNV2MartingaleSolver(client=rust_client))

    try:
        report = run_suite(
            solvers,
            preset_name=args.preset,
            seed=args.seed,
            out_json=args.out,
            include_cascade_tasks=(False if args.no_cascade_tasks else None),
        )
        print(format_leaderboard(report))
    finally:
        if rust_client is not None:
            rust_client.close()


if __name__ == "__main__":
    main()
