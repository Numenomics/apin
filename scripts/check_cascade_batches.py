"""Measure scalar and block oracle requests on identical development trajectories."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.design import DESIGN, cases, metrics
from research.peers import rust
from research.run import artifacts, sha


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
                    with patch.dict(
                        os.environ, {"CASCADE_SCALAR": "1"} if scalar else {}
                    ):
                        t = time.perf_counter()
                        x, extra = rust(folder, DESIGN["candidate"], data, seed)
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
