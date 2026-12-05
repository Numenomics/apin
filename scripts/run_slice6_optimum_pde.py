#!/usr/bin/env python3
"""Run Slice 6 (`optimum` + `pde_solution`) benchmarks and optionally write docs/SLICE6_REPORT.md.

Usage:
    uv run python scripts/run_slice6_optimum_pde.py --write-report docs/SLICE6_REPORT.md
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from apin_eval.optimum import (
    build_optimum_panel,
    format_optimum_scorecard,
    run_optimum_method,
    score_optimum_benchmark,
    solve_annealed_tunneling_opt,
    solve_interval_bnb_certified,
    solve_invalid_cert_control,
    solve_multistart_lbfgs,
    solve_single_start_lbfgs,
)
from apin_eval.pde_solution import (
    build_pde_panel,
    format_pde_scorecard,
    run_pde_method,
    score_pde_benchmark,
    solve_controlled_sde_pde,
    solve_low_rank_spectral_pde,
    solve_naive_mc_feynman_kac,
    solve_trivial_zero_pde,
)


def run_slice6_report(
    *,
    opt_reps: int = 5,
    pde_reps: int = 4,
    pde_interior: int = 48,
    pde_boundary: int = 16,
    opt_seed: int = 202606,
    pde_seed: int = 202660,
) -> tuple[str, bool]:
    """Execute both Slice 6 arenas end-to-end and return (markdown_report, all_checks_passed)."""
    t_start = time.perf_counter()

    # 1. Optimum arena
    t0 = time.perf_counter()
    opt_cases = build_optimum_panel()
    opt_methods = [
        ("single_start_lbfgs", solve_single_start_lbfgs),
        ("multistart_lbfgs", solve_multistart_lbfgs),
        ("annealed_tunneling_opt", solve_annealed_tunneling_opt),
        ("interval_bnb_certified", solve_interval_bnb_certified),
        ("invalid_cert_control", solve_invalid_cert_control),
    ]
    opt_subs = []
    for method_id, fn in opt_methods:
        for case in opt_cases:
            opt_subs.extend(run_optimum_method(case, method_id, fn, n_replicates=opt_reps, seed=opt_seed))
    opt_card = score_optimum_benchmark(opt_cases, opt_subs)
    opt_wall = time.perf_counter() - t0

    # 2. PDE Solution arena
    t1 = time.perf_counter()
    pde_cases = build_pde_panel()
    pde_methods = [
        ("naive_mc_feynman_kac", solve_naive_mc_feynman_kac),
        ("controlled_sde_pde", solve_controlled_sde_pde),
        ("low_rank_spectral_pde", solve_low_rank_spectral_pde),
        ("trivial_zero_pde", solve_trivial_zero_pde),
    ]
    pde_subs = []
    for method_id, fn in pde_methods:
        for case in pde_cases:
            pde_subs.extend(
                run_pde_method(
                    case,
                    method_id,
                    fn,
                    n_replicates=pde_reps,
                    n_interior=pde_interior,
                    n_boundary=pde_boundary,
                    seed=pde_seed,
                )
            )
    pde_card = score_pde_benchmark(pde_cases, pde_subs)
    pde_wall = time.perf_counter() - t1

    total_wall = time.perf_counter() - t_start

    neg_opt_zero = (
        all(opt_card.avg_s[("invalid_cert_control", r.name)] == 0.0 for r in opt_card.rungs)
        and opt_card.total_cert_violations_by_method.get("invalid_cert_control", 0) == opt_reps * len(opt_cases)
    )
    bnb_poly = [
        s for s in opt_card.case_summaries
        if s.method_id == "interval_bnb_certified" and s.case_id == "certified_poly_box_4d"
    ]
    bnb_zero_viol = (
        opt_card.total_cert_violations_by_method.get("interval_bnb_certified", 0) == 0
        and len(bnb_poly) == 1
        and bnb_poly[0].n_ok == opt_reps
        and bnb_poly[0].cert_runs == opt_reps
    )
    neg_pde_summaries = [s for s in pde_card.case_summaries if s.method_id == "trivial_zero_pde"]
    neg_pde_zero = (
        all(pde_card.avg_s[("trivial_zero_pde", r.name)] == 0.0 for r in pde_card.rungs)
        and len(neg_pde_summaries) == len(pde_cases)
        and all(s.n_ok == pde_reps for s in neg_pde_summaries)
    )
    all_passed = neg_opt_zero and bnb_zero_viol and neg_pde_zero

    lines = [
        "# Slice 6 Report — Global Non-Convex & Certified Optimization (`optimum`) + High-D Forward PDE (`pde_solution`)",
        "",
        f"Executed end-to-end (`optimum`: `{opt_wall:.2f}s`, `pde_solution`: `{pde_wall:.2f}s`, total: `{total_wall:.2f}s`).",
        "",
        "## Acceptance Checks",
        "",
        f"- **`invalid_cert_control` scores `0.000` on every rung:** `{neg_opt_zero}` (violations: `{opt_card.total_cert_violations_by_method.get('invalid_cert_control', 0)}`)",
        f"- **`interval_bnb_certified` zero certificate violations:** `{bnb_zero_viol}`",
        f"- **`trivial_zero_pde` scores `0.000` on every rung:** `{neg_pde_zero}`",
        "",
        "---",
        "",
        "## 1. `optimum` — Global Non-Convex & Certified Optimization Arena",
        "",
        format_optimum_scorecard(opt_card),
        "",
        "---",
        "",
        "## 2. `pde_solution` — High-Dimensional Forward PDE Arena (12D–20D)",
        "",
        format_pde_scorecard(pde_card),
        "",
    ]
    return "\n".join(lines), all_passed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Slice 6 optimum + pde_solution arenas.")
    ap.add_argument("--opt-reps", type=int, default=5, help="replicates per optimum case (default: 5)")
    ap.add_argument("--pde-reps", type=int, default=4, help="replicates per PDE case (default: 4)")
    ap.add_argument("--pde-interior", type=int, default=48, help="held-out interior points per PDE run (default: 48)")
    ap.add_argument("--pde-boundary", type=int, default=16, help="held-out boundary points per PDE run (default: 16)")
    ap.add_argument("--write-report", type=Path, default=None, help="optional markdown report output path")
    args = ap.parse_args(argv)

    report, all_passed = run_slice6_report(
        opt_reps=args.opt_reps,
        pde_reps=args.pde_reps,
        pde_interior=args.pde_interior,
        pde_boundary=args.pde_boundary,
    )
    print(report)
    if args.write_report is not None:
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text(report, encoding="utf-8")
        print(f"\nWrote Slice 6 report to {args.write_report}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
