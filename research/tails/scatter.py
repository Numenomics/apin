"""Public Frontier and paired repeated trials for experiment 011."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
from pathlib import Path

import numpy as np

from contenders_cascade import trial as t
from research.tails.frontier_reference import components
from research.tails.run import generation_seed
from research.tails.study import ROBUST, SCATTER

CASE = "student_t_mix_10d"
REPS = 32


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def run(directory, private, study):
    methods = study.rust[1:]
    directory.mkdir(exist_ok=True, parents=True)
    split = "public" if private is None else "validation"
    key = (
        t.frontier.PUBLIC_KEY
        if private is None
        else str(generation_seed(directory, private, study))
    )
    worker = t.ROOT / "target/cascade/release/numenomics-worker"
    binaries = {m: worker for m in study.rust}
    artifacts = {
        **binaries,
        "broker": t.broker_binary(build_if_missing=False),
        "trial.py": Path(t.__file__),
        "scatter.py": Path(__file__),
        "frontier_reference.py": Path(__file__).with_name("frontier_reference.py"),
    }

    def hashes():
        return {name: t.digest(path) for name, path in artifacts.items()}

    info = {
        "kind": "local-development",
        "hardware": "cpu-1",
        "suite": t.SUITE,
        "split": split,
        "platform": platform.platform(),
        "baseline": t.BASE,
        "sha256": hashes(),
        "max_draws": t.frontier.DRAWS_PER_RUN,
        "max_evaluations": t.frontier.NATIVE_MAX_EVALUATIONS,
        "budgets_s": {b.name: b.max_seconds for b in t.frontier.FRONTIER_BUDGETS},
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
    }
    cases = t.frontier.build_frontier_board_panel(t.SUITE)
    case = next(c for c in cases if c.case_id == CASE)
    start = 0
    inputs = {m: [] for m in methods}
    order = []
    if private is None:
        cpu, initial, all_runs = t.collect(
            binaries, t.schedule(cases, 3, tuple(binaries))
        )
        arms = {m: t.score(cases, runs, 3) for m, runs in all_runs.items()}
        save(
            directory / "frontier.json",
            dict(
                **info,
                cpu=cpu,
                order=initial,
                arms=arms,
                paired_standard=t.paired_standard(arms),
            ),
        )
        start = 3
        order = [r for r in initial if r[0] == CASE and r[-1] in methods]
        for m in methods:
            inputs[m] = [r for r in all_runs[m] if r.case_id == CASE]
    jobs = (
        job
        for job in t.schedule([case], REPS, methods, split=split, key_material=key)
        if job[2] >= start
    )
    cpu, additional, extra = t.collect({m: binaries[m] for m in methods}, jobs)
    order += additional
    arms = {}
    for m in methods:
        runs = inputs[m] + extra[m]
        arm = t.score([case], runs, REPS, breakdown=components)
        digests = {
            s.run_id: hashlib.sha256(
                np.asarray(s.draws, dtype="<f8").tobytes()
            ).hexdigest()
            if s.draws is not None
            else None
            for s in runs
        }
        for row in arm["runs"]:
            row["draws_sha256"] = digests[row["rep"]]
        arms[m] = arm
    if hashes() != info["sha256"]:
        raise RuntimeError("artifacts changed")
    save(
        directory / f"student-{split}.json",
        dict(
            **info,
            cpu=cpu,
            order=order,
            arms=arms,
            transform_key_sha256=hashlib.sha256(key.encode()).hexdigest(),
        ),
    )


def compare(arms, study=SCATTER):
    methods = study.rust[1:]
    if tuple(arms) != methods:
        raise ValueError("unexpected workers")
    stats = {}
    failures = []
    for method, arm in arms.items():
        rows = arm["runs"]
        if len(rows) != REPS or {(r["case"], r["rep"]) for r in rows} != {
            (CASE, i) for i in range(REPS)
        }:
            raise ValueError("incomplete paired repetitions")
        for r in rows:
            if r["status"] == "ok":
                if (
                    not r["draws_sha256"]
                    or r["ratios"] is None
                    or not math.isclose(
                        max(r["ratios"].values()), r["normalized_error"]
                    )
                ):
                    raise ValueError("inconsistent diagnostic")
            else:
                failures.append(f"{method} failed on repetition {r['rep']}")
        errors = [
            r["normalized_error"] if r["status"] == "ok" else math.inf for r in rows
        ]
        median = statistics.median(errors)
        stats[method] = {
            "passes": sum(r["standard"]["b_high"] for r in rows),
            "median_error": median if math.isfinite(median) else None,
        }
    candidate = stats[study.candidate]
    for base in methods[:-1]:
        parent = stats[base]
        if (
            candidate["passes"] <= parent["passes"]
            or candidate["median_error"] is None
            or parent["median_error"] is None
            or candidate["median_error"] >= parent["median_error"]
        ):
            failures.append(f"no joint pass and median improvement over {base}")
    return stats, failures


def repeated_review(directory, front, split, study):
    methods = study.rust[1:]
    record = json.loads((directory / f"student-{split}.json").read_text())
    if (
        record["split"] != split
        or record["sha256"] != front["sha256"]
        or record["hardware"] != "cpu-1"
    ):
        raise ValueError("unmatched repeated study")
    public_hash = hashlib.sha256(t.frontier.PUBLIC_KEY.encode()).hexdigest()
    if (record["transform_key_sha256"] == public_hash) != (split == "public"):
        raise ValueError("wrong transform key")
    jobs = record["order"]
    if len(jobs) != len(methods) * REPS or {(case, i, m) for case, i, _, m in jobs} != {
        (CASE, i, m) for m in methods for i in range(REPS)
    }:
        raise ValueError("bad schedule")
    seeds = {i: {seed for _, rep, seed, _ in jobs if i == rep} for i in range(REPS)}
    if (
        any(len(s) != 1 for s in seeds.values())
        or len(set.union(*seeds.values())) != REPS
    ):
        raise ValueError("missing or reused seed")
    if split == "public":
        for m in methods:
            original = {
                r["rep"]: r for r in front["arms"][m]["runs"] if r["case"] == CASE
            }
            for r in record["arms"][m]["runs"]:
                if r["rep"] < 3 and any(
                    r[k] != v for k, v in original[r["rep"]].items()
                ):
                    raise ValueError("mismatch with main panel")
    return compare(record["arms"], study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--private-seed", type=Path)
    parser.add_argument("--robust", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.private_seed, ROBUST if args.robust else SCATTER)
