"""Measure scalar and block oracle requests on identical development trajectories."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from apin_eval.broker import run_broker_worker
from harness.worker_env import sanitized_worker_env
from research.design import DESIGN, ROOT, cases, metrics
from research.run import artifacts, sha


def trajectory(folder, data, seed, scalar):
    # Both arms use the trusted native launcher and the sanitized environment.
    # A parent process variable would be discarded when the broker starts.
    top = ROOT.parent
    binary = top / "target/cascade/release/numenomics-worker"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.json"
        path.write_text(json.dumps(data))
        out = run_broker_worker(
            worker_cmd=[
                sys.executable,
                str(top / "apin_eval/v3_worker.py"),
                "--exec",
                "{fd}",
                "0",
                "{dim}",
                str(binary),
                "{fd}",
                "{dim}",
                "--arm",
                DESIGN["candidate"],
                *(("--scalar-gradients",) if scalar else ()),
            ],
            so_path=folder / "posterior_model.so",
            data_path=path,
            max_draws=DESIGN["draws"],
            max_evaluations=DESIGN["evaluations_cascade"],
            max_seconds=max(DESIGN["deadlines"]),
            seed=seed,
            require_confinement=False,
            env=sanitized_worker_env(),
        )
    return out.draws, {
        "status": out.status,
        "reason": out.error,
        "oracle": out.oracle_counts,
        "broker_seconds": out.wall_seconds,
    }


def run(folder, output):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    hashes = artifacts(folder)
    if "CASCADE_SCALAR" in os.environ:
        raise ValueError("unset CASCADE_SCALAR before benchmarking")
    report = {
        "cpu": cpu,
        "artifacts": hashes,
        "driver": sha(Path(__file__)),
        "pairs": [],
    }
    with output.open("x") as stream:
        for i, (name, data) in enumerate(cases(DESIGN["generation"])):
            for j, seed in enumerate(DESIGN["seeds"]):
                pair = {"case": name, "seed": seed}
                for scalar in (True, False) if (i + j) % 2 else (False, True):
                    t = time.perf_counter()
                    x, extra = trajectory(folder, data, seed, scalar)
                    extra["seconds"] = time.perf_counter() - t
                    if extra["status"] == "ok":
                        extra["errors"] = metrics(data, x)
                        extra["digest"] = hashlib.sha256(
                            np.ascontiguousarray(x, dtype="<f8").tobytes()
                        ).hexdigest()
                    pair["scalar" if scalar else "batch"] = extra
                a, b = pair["scalar"], pair["batch"]
                pair["equal"] = (
                    a["status"] == b["status"] == "ok"
                    and a["digest"] == b["digest"]
                    and a["errors"] == b["errors"]
                    and a["oracle"]["batch_calls"] == 0
                    and all(
                        a["oracle"][key] == b["oracle"][key]
                        for key in ("n_grad", "n_density", "n_hvp")
                    )
                )
                report["pairs"].append(pair)
                print(
                    name, seed, pair["equal"], b["oracle"], b.get("errors"), flush=True
                )
        if artifacts(folder) != hashes:
            raise RuntimeError("artifacts changed")
        json.dump(report, stream, indent=2, allow_nan=False)
    if not all(p["equal"] for p in report["pairs"]) or not any(
        p["batch"]["oracle"]["batch_calls"] for p in report["pairs"]
    ):
        raise RuntimeError("batch equivalence failed or untested")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.models.resolve(), args.output)
