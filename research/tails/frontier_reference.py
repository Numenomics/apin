"""Exploratory noise check. Only the evaluator draws from public references."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from apin_eval import frontier_eval as frontier
from apin_eval.contracts import DEFAULT_RUNGS, RunSubmission
from apin_eval.scorer import score_benchmark
from research.run import sha

BLOCKS = 64
SEED = 906272


def components(run, normalized):
    """Explain the referee result. Never substitute this for a pass decision."""
    if run.status != "ok" or run.functionals is None:
        return None
    std = next(r for r in DEFAULT_RUNGS if r.name == "Standard")
    ratios = {}
    for key in ("mean", "spread", "tail", "query"):
        attr = f"max_{key}_err"
        ratios[key] = float(getattr(run.functionals, attr) / getattr(std, attr))
    if run.mmd_gated and std.use_mmd_gate:
        limit = std.max_mmd if std.max_mmd is not None else run.mmd_threshold
        ratios["mmd"] = float(run.mmd / limit)
    if not math.isclose(max(ratios.values()), normalized):
        raise ValueError("diagnostic failed to reproduce the referee error")
    return ratios


def run(output):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    panel = frontier.build_frontier_board_panel("frontier")
    report = {
        "kind": "public-reference-diagnostic",
        "cpu": cpu,
        "blocks": BLOCKS,
        "seed": SEED,
        "draws": frontier.DRAWS_PER_RUN,
        "cases": {},
        "script_sha256": sha(Path(__file__)),
    }
    for i, case in enumerate(panel):
        generate = getattr(case.target, "sample_exact", None)
        if generate is None:
            report["cases"][case.case_id] = {
                "unavailable": "no direct reference generator"
            }
            continue
        submissions = []
        digests = []
        for rep in range(BLOCKS):
            rng = np.random.default_rng([SEED, i, rep])
            start = perf_counter()
            x = generate(rng, frontier.DRAWS_PER_RUN)
            elapsed = perf_counter() - start
            digests.append(
                hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()
            )
            submissions.append(
                RunSubmission(case.case_id, "reference", rep, elapsed, draws=x)
            )
        result = score_benchmark(
            [case.case_spec],
            submissions,
            budgets=frontier.FRONTIER_BUDGETS,
            rungs=DEFAULT_RUNGS,
            expected_replicates=BLOCKS,
        )
        metrics = {r.run_id: r.normalized_error for r in result.open_ended.run_scores}
        rows = []
        for r in result.evaluated_runs:
            err = metrics[r.run_id]
            rows.append(
                {
                    "rep": r.run_id,
                    "draws_sha256": digests[r.run_id],
                    "status": r.status,
                    "error": r.error,
                    "normalized_error": err if math.isfinite(err) else None,
                    "ratios": components(r, err) if math.isfinite(err) else None,
                    "passed": bool(r.passes["b_high", "Standard"]),
                }
            )
        if len(rows) != BLOCKS or {r["rep"] for r in rows} != set(range(BLOCKS)):
            raise ValueError("incomplete reference check")
        report["cases"][case.case_id] = {
            "runs": rows,
            "passed": sum(r["passed"] for r in rows),
        }
        print(case.case_id, report["cases"][case.case_id]["passed"], flush=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
