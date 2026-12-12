"""Small conjugate simulation-based calibration and evidence controls on Colab."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from research.design import DESIGN, independent
from research.peers import N, cmdstan, prepare_blackjax, prepare_nutpie, rust
from research.run import artifacts, sha


def evidence(y, draws):
    # Prior importance sampling. Retain the likelihood normalization.
    log_weights = -math.log(2 * math.pi) - np.sum((draws - y) ** 2, axis=1) / 2
    exact = -math.log(4 * math.pi) - float(y @ y) / 4
    estimate = float(logsumexp(log_weights) - math.log(len(draws)))
    return {
        "log_z": exact,
        "prior_is": estimate,
        "absolute_error": abs(estimate - exact),
    }


def run(folder, count):
    # theta and measurement error are independent N(0,I). Given y,
    # theta-y/2 has a fixed N(0,I/2) law for all datasets.
    data = {
        "kind": 0,
        "d": 2,
        "center": [0.0, 0.0],
        "transform": (np.eye(2) * np.sqrt(2)).tolist(),
        "weight": 0.3,
    }
    nutpie = prepare_nutpie(folder)
    blackjax = prepare_blackjax(folder, data)
    result = []
    for i in range(count):
        seed = 8200 + i
        generator = np.random.default_rng(35800 + i)
        truth = generator.normal(size=2)
        y = truth + generator.normal(size=2)
        row = {
            "seed": seed,
            "truth": truth.tolist(),
            "observation": y.tolist(),
            "evidence": evidence(y, generator.normal(size=(4096, 2))),
            "posterior": {},
        }
        for m in (
            "iid",
            "v03",
            DESIGN["candidate"],
            DESIGN["control"],
            "nutpie",
            "cmdstan",
            "blackjax",
        ):
            if m == "iid":
                draws, extra = independent(data, seed, N), {}
            elif m == "blackjax":
                draws, extra = blackjax(data, seed)
            elif m == "cmdstan":
                draws, extra = cmdstan(folder, data, seed)
            elif m == "nutpie":
                draws, extra = nutpie(data, seed)
            else:
                draws, extra = rust(folder, m, data, seed)
            event = {"status": extra.get("status", "ok")}
            if event["status"] == "ok":
                if draws.shape != (N, 2) or not np.isfinite(draws).all():
                    raise ValueError("invalid calibration draws")
                x = draws + y / 2
                lo, hi = np.quantile(x, [0.05, 0.95], axis=0)
                event["rank"] = (x < truth).sum(axis=0).tolist()
                event["covered"] = ((lo <= truth) & (truth <= hi)).tolist()
            else:
                event["reason"] = extra.get("reason")
            row["posterior"][m] = event
        result.append(row)
        print("dataset", i, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--datasets", type=int, default=16)
    args = parser.parse_args()
    if args.datasets <= 0 or args.output.exists():
        parser.error("Choose a positive count and unused output path")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    hashes = artifacts(args.models.resolve())
    records = run(args.models.resolve(), args.datasets)
    if hashes != artifacts(args.models.resolve()):
        raise RuntimeError("artifacts changed")
    payload = {
        "cpu": cpu,
        "draws": N,
        "source_sha256": sha(Path(__file__)),
        "study_artifacts": hashes,
        "datasets": records,
    }
    with args.output.open("x") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write("\n")
