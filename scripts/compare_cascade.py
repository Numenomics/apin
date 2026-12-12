"""Pair two trusted research binaries on known laws and unknown-scale Eight Schools."""

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

from research.design import DESIGN, ROOT, SIGMA, Y, cases, metrics
from research.peers import rust
from research.run import paired, sha
from research.schools import reference


def problems(folder):
    for name, data in cases(DESIGN["generation"]):
        yield folder, name, data, DESIGN["limits"], metrics
    ref = reference.reference()

    def school_errors(data, x):
        return reference.score(x, data["noncentered"], ref)["errors"]

    for i, label in enumerate(["centered", "noncentered"]):
        data = {"d": 10, "noncentered": i, "y": Y.tolist(), "sigma": SIGMA.tolist()}
        yield (
            folder / "schools",
            "schools_" + label,
            data,
            reference.LIMITS,
            school_errors,
        )


def artifacts(folder, arms):
    top = ROOT.parent
    files = [
        Path(__file__),
        ROOT / "protocol.json",
        ROOT / "peers.py",
        ROOT / "design.py",
        ROOT / "run.py",
        ROOT / "schools/reference.py",
        top / "target/release/apin-broker",
        *(top / "target/cascade/release" / m for m in arms),
    ]
    hashes = {p.name: sha(p) for p in files}
    for model in (Path("."), Path("schools")):
        if sha(folder / model / "posterior.stan") != sha(
            ROOT / model / "posterior.stan"
        ):
            raise ValueError("model mismatch")
        for f in ("posterior.stan", "posterior_model.so"):
            hashes[str(model / f)] = sha(folder / model / f)
    return hashes


def summary(rows, names, arms):
    expected = set(itertools.product(names, DESIGN["seeds"], arms))
    if (
        len(rows) != len(expected)
        or {(r["case"], r["seed"], r["method"]) for r in rows} != expected
    ):
        raise ValueError("incomplete or duplicated comparison")
    for r in rows:
        limits = (
            reference.LIMITS if r["case"].startswith("schools_") else DESIGN["limits"]
        )
        r["accurate"] = r["status"] == "ok" and all(
            0 <= r["errors"][k] <= v for k, v in limits.items()
        )
    return {
        label: [
            paired(
                [r for r in rows if r["case"].startswith("schools_") == schools],
                *arms,
                d,
            )
            for d in DESIGN["deadlines"]
        ]
        for label, schools in (("known", False), ("schools", True))
    }


def run(folder, output, arms):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    hashes = artifacts(folder, arms)
    panel = list(problems(folder))
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    records = output / "records.jsonl"
    with records.open("x") as stream:
        for i, (model, name, data, _, score) in enumerate(panel):
            for j, seed in enumerate(DESIGN["seeds"]):
                for method in arms if (i + j) % 2 == 0 else arms[::-1]:
                    row = {"case": name, "seed": seed, "method": method}
                    t = time.perf_counter()
                    try:
                        x, info = rust(model, method, data, seed)
                        row.update(info, seconds=time.perf_counter() - t)
                        if row["status"] == "ok":
                            errors = score(data, x)
                            if not np.isfinite(list(errors.values())).all():
                                raise ValueError("invalid score")
                            row.update(
                                errors=errors,
                                draws_sha256=hashlib.sha256(
                                    np.ascontiguousarray(x, dtype="<f8").tobytes()
                                ).hexdigest(),
                            )
                    except Exception as exc:  # noqa: BLE001 - record failures
                        row.update(
                            status="failed",
                            reason=str(exc)[:240],
                            seconds=time.perf_counter() - t,
                        )
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(
                        name,
                        seed,
                        method,
                        row["status"],
                        round(row["seconds"], 3),
                        flush=True,
                    )
                    rows.append(row)
    if artifacts(folder, arms) != hashes:
        raise ValueError("changed artifacts")
    result = {
        "cpu": cpu,
        "artifacts": hashes,
        "arms": arms,
        "records_sha256": sha(records),
        "limits": {"known": DESIGN["limits"], "schools": reference.LIMITS},
        "paired": summary(rows, [p[1] for p in panel], arms),
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "arms", nargs=2, choices=["mixture", "grid", "transport", "refresh", "v03"]
    )
    args = parser.parse_args()
    if args.arms[0] == args.arms[1]:
        parser.error("choose distinct arms")
    run(args.models.resolve(), args.output, args.arms)
