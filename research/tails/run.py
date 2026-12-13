"""One frozen comparison on translated Student mixtures or Eight Schools."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import secrets
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from apin_eval import broker
from research import peers
from research.design import DESIGN, ROOT, SIGMA, Y
from research.run import paired, sha
from research.schools import reference as schools
from research.tails import reference as tails
from research.tails.study import LOCAL, ROBUST, SCATTER, SEARCH


def artifacts(folder, panel, study):
    top = ROOT.parent
    worker = top / "target/cascade/release/numenomics-worker"
    files = [
        ROOT / path
        for path in (
            "peers.py",
            "run.py",
            "design.py",
            "protocol.json",
            "requirements.txt",
            "tails/run.py",
            "tails/reference.py",
            "tails/study.py",
            "schools/reference.py",
        )
    ]
    files += [
        top / "apin_eval/broker.py",
        top / "target/release/apin-broker",
        worker,
    ]
    if sha(folder / "posterior.stan") != sha(ROOT / panel / "posterior.stan"):
        raise ValueError("model differs from study")
    hashes = {str(f.relative_to(top)): sha(f) for f in files}
    worker_sha = sha(worker)
    for name in study.rust:
        hashes[f"target/cascade/release/{name}"] = worker_sha
    for model in ("posterior.stan", "posterior_model.so", "posterior"):
        hashes[model] = sha(folder / model)
    return hashes


def trial(folder, case, data, method, seed, nutpie, score, study):
    row = {
        "case": case,
        "seed": seed,
        "method": method,
        "status": "ok",
        "accurate": False,
    }
    start = perf_counter()
    try:
        if method in study.rust:
            x, info = peers.rust(folder, method, data, seed)
        elif method == "iid":
            x, info = tails.independent(data, seed), {}
        elif method == "nutpie":
            if isinstance(nutpie, Exception):
                raise RuntimeError(f"nutpie setup failed: {nutpie}")
            x, info = nutpie(data, seed)
        else:
            x, info = peers.cmdstan(folder, data, seed, dense=method == "cmdstan_dense")
        row["seconds"] = perf_counter() - start
        row.update(info)
        if x is not None:
            row.update(
                n_draws=len(x),
                draws_sha256=hashlib.sha256(
                    np.asarray(x, dtype="<f8").tobytes()
                ).hexdigest(),
            )
        if row["status"] == "ok":
            row.update(score(data, x))
    except Exception as exc:  # noqa: BLE001 - all execution and scoring errors stay in the record
        row.setdefault("seconds", perf_counter() - start)
        status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed"
        row.update(status=status, reason=repr(exc)[:500])
    return row


def summarize(rows, cases, methods, limits, study=LOCAL):
    keys = set(itertools.product(cases, DESIGN["seeds"], methods))
    for r in rows:
        key = r["case"], r["seed"], r["method"]
        if key not in keys:
            raise ValueError(f"duplicate or unexpected record {key}")
        keys.remove(key)
        if not np.isfinite(r["seconds"]) or r["seconds"] < 0:
            raise ValueError("invalid time")
        ok = r["status"] == "ok"
        if ok and (
            r["n_draws"] != peers.N
            or set(r["errors"]) != set(limits)
            or not all(np.isfinite(v) and v >= 0 for v in r["errors"].values())
        ):
            raise ValueError("invalid score")
        if r["accurate"] != (
            ok and all(r["errors"][k] <= v for k, v in limits.items())
        ):
            raise ValueError("inconsistent decision")
    if keys or not rows:
        raise ValueError("incomplete study")
    return {
        "failures": dict(Counter(r["method"] for r in rows if r["status"] != "ok")),
        "passes": {
            str(deadline): {
                method: dict(
                    Counter(
                        r["case"]
                        for r in rows
                        if r["method"] == method
                        and r["accurate"]
                        and r["seconds"] <= deadline
                    )
                )
                for method in methods
            }
            for deadline in DESIGN["deadlines"]
        },
        "paired": [
            paired(rows, m, study.candidate, d)
            for m in methods
            if m != study.candidate
            for d in DESIGN["deadlines"]
        ],
    }


def generation_seed(output, private, study=LOCAL):
    if private is None:
        return study.generation
    if private.resolve().is_relative_to(output.resolve()):
        raise ValueError("keep the instance seed outside the report")
    seed = secrets.randbits(128)
    with os.fdopen(
        os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
    ) as stream:
        stream.write(str(seed))
    return seed


def run(folder, output, panel, private=None, study=LOCAL):
    if private is not None and panel != "tails":
        raise ValueError("the fixed observations are development only")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    if (
        broker.broker_binary(build_if_missing=False).stat().st_mtime
        < broker._sources_mtime()
    ):
        raise ValueError("stale broker")
    hashes = artifacts(folder, panel, study)
    ref = {}
    if panel == "tails":
        seed = generation_seed(output, private, study)
        problems = list(study.cases(seed))
        methods = ("iid",) + study.methods
        limits = tails.LIMITS
        score = tails.score
        for _, data in problems:
            tails.check_oracle(folder, data)
        ref["generation_sha256"] = hashlib.sha256(str(seed).encode()).hexdigest()
    else:
        methods = study.methods
        problems = [
            (
                name,
                {"d": 10, "noncentered": i, "y": Y.tolist(), "sigma": SIGMA.tolist()},
            )
            for i, name in enumerate(("centered", "noncentered"))
        ]
        limits = schools.LIMITS
        ref = schools.reference()

        def score(data, x):
            return schools.score(x, data["noncentered"], ref)

    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    try:
        nutpie = peers.prepare_nutpie(folder)
    except Exception as exc:  # noqa: BLE001
        nutpie = exc
    manifest = {
        "panel": panel,
        "split": "validation" if private else "development",
        "cases": [name for name, _ in problems],
        "methods": methods,
        "seeds": DESIGN["seeds"],
        "draws": peers.N,
        "warmup": peers.W,
        "deadlines": DESIGN["deadlines"],
        "evaluations": DESIGN["evaluations_cascade"],
        "limits": limits,
        "cpu": cpu,
        "hardware": "cpu-1",
        "platform": platform.platform(),
        "versions": {k: version(k) for k in ("numpy", "scipy", "bridgestan", "nutpie")},
        "source_sha256": hashes,
        "reference": ref,
        "nutpie_setup_seconds": perf_counter() - start,
    }

    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

    save("manifest.json", manifest)
    rows = []
    with (output / "records.jsonl").open("x") as stream:
        for i, (name, data) in enumerate(problems):
            for j, seed in enumerate(DESIGN["seeds"]):
                offset = (i * len(DESIGN["seeds"]) + j) % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    row = trial(folder, name, data, method, seed, nutpie, score, study)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    rows.append(row)
                    print(
                        name,
                        seed,
                        method,
                        row["status"],
                        row["accurate"],
                        round(row["seconds"], 3),
                        flush=True,
                    )
    if hashes != artifacts(folder, panel, study):
        raise RuntimeError("artifacts changed")
    result = summarize(rows, manifest["cases"], methods, limits, study)
    result["manifest_sha256"] = sha(output / "manifest.json")
    result["records_sha256"] = sha(output / "records.jsonl")
    save("summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["tails", "schools"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--private-seed", type=Path)
    design = parser.add_mutually_exclusive_group()
    design.add_argument("--search", action="store_true")
    design.add_argument("--scatter", action="store_true")
    design.add_argument("--robust", action="store_true")
    args = parser.parse_args()
    study = LOCAL
    if args.scatter:
        study = SCATTER
    elif args.robust:
        study = ROBUST
    elif args.search:
        study = SEARCH
    run(
        args.folder.resolve(),
        args.output,
        args.panel,
        args.private_seed,
        study,
    )
