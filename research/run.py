"""One fixed development or blinded study on a Colab CPU. No submissions."""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import secrets
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from research.design import DESIGN, ROOT, cases, independent, metrics
from research.peers import N, cmdstan, prepare_blackjax, prepare_nutpie, rust


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifacts(folder):
    top = ROOT.parent
    files = [
        *ROOT.glob("*.py"),
        ROOT / "protocol.json",
        ROOT / "posterior.stan",
        folder / "posterior_model.so",
        folder / "posterior",
        top / "target/release/apin-broker",
    ]
    files += [
        top / "target/cascade/release" / m
        for m in ("v03", DESIGN["control"], DESIGN["candidate"])
    ]
    if sha(folder / "posterior.stan") != sha(ROOT / "posterior.stan"):
        raise ValueError("Stan model differs from protocol")
    return {f.name: sha(f) for f in files}


def schedule(panel):
    methods = DESIGN["methods"]
    for i, (name, data) in enumerate(panel):
        for j, seed in enumerate(DESIGN["seeds"]):
            start = (i + j) % len(methods)
            for method in methods[start:] + methods[:start]:
                yield name, data, seed, method


def summarize(rows, names):
    keys = set(itertools.product(names, DESIGN["seeds"], DESIGN["methods"]))
    if not keys:
        raise ValueError("empty study")
    for row in rows:
        key = row["case"], row["seed"], row["method"]
        if key not in keys:
            raise ValueError(f"duplicate or unexpected run {key}")
        keys.remove(key)
        limits = DESIGN["limits"]
        err = row.get("errors", {})
        if row["status"] == "ok" and (
            set(err) != set(limits)
            or not all(
                isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
                for v in err.values()
            )
        ):
            raise ValueError("invalid error record")
        if not math.isfinite(row["seconds"]) or row["seconds"] < 0:
            raise ValueError("invalid time")
        row["accurate"] = row["status"] == "ok" and all(
            err[k] <= v for k, v in limits.items()
        )
    if keys:
        raise ValueError("incomplete study")
    summary = {}
    for deadline in DESIGN["deadlines"]:
        by_method = {}
        for method in DESIGN["methods"]:
            group = [r for r in rows if r["method"] == method]
            passed = [r for r in group if r["accurate"] and r["seconds"] <= deadline]
            # Failure costs the full budget. Keep a separate reliability measure.
            by_method[method] = {
                "pass": len(passed),
                "total": len(group),
                "capped_seconds": (
                    sum(r["seconds"] for r in passed)
                    + (len(group) - len(passed)) * deadline
                )
                / len(group),
                "by_case": {k: sum(r["case"] == k for r in passed) for k in names},
            }
        summary[str(deadline)] = by_method
    return summary


def paired(rows, base, candidate, deadline):
    def passes(m):
        return {
            (r["case"], r["seed"])
            for r in rows
            if r["method"] == m and r["accurate"] and r["seconds"] <= deadline
        }

    a, b = passes(base), passes(candidate)
    return {
        "base": base,
        "candidate": candidate,
        "seconds": deadline,
        "retained": len(a & b),
        "lost": sorted(a - b),
        "gained": sorted(b - a),
    }


def run(folder, output, split, private, cpu):
    if cpu not in os.sched_getaffinity(0):
        raise ValueError("unavailable CPU")
    os.sched_setaffinity(0, {cpu})
    hashes = artifacts(folder)
    generation = DESIGN["generation"]
    if split != "development":
        if private is None or private.resolve().is_relative_to(output.resolve()):
            raise ValueError(
                "choose a new evaluator-only seed path outside the output directory"
            )
        generation = secrets.randbits(128)
        with os.fdopen(
            os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as stream:
            stream.write(str(generation))
    panel = list(cases(generation))
    if split != "development":
        # The fixed cases reveal their parameters. Never count them as unseen.
        panel = [(k, d) for k, d in panel if k not in DESIGN["fixed"]]
    names = [k for k, _ in panel]
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "split": split,
        "source_sha256": hashes,
        "cpu": cpu,
        "platform": platform.platform(),
        "hardware": "cpu-1",
        "generation_sha256": hashlib.sha256(str(generation).encode()).hexdigest(),
        "versions": {
            m: version(m)
            for m in [
                "nutpie",
                "blackjax",
                "bridgestan",
                "jax",
                "jaxlib",
                "numpy",
                "scipy",
            ]
        },
        "cmdstan": subprocess.check_output(
            [str(folder / "posterior"), "info"], text=True
        ).splitlines()[:5],
        "design": DESIGN,
        "cases": names,
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2))
    t = time.perf_counter()
    nutpie = prepare_nutpie(folder)
    setup = {"nutpie": time.perf_counter() - t}
    rows = []
    with (output / "records.jsonl").open("x") as stream:
        for name, data, seed, method in schedule(panel):
            if method == "blackjax" and name not in setup:
                t = time.perf_counter()
                jax_sample = prepare_blackjax(folder, data)
                setup[name] = time.perf_counter() - t
            row = {"case": name, "seed": seed, "method": method, "status": "ok"}
            t = time.perf_counter()
            try:
                if method == "iid":
                    x, extra = independent(data, seed, N), {}
                elif method in ("cmdstan", "cmdstan_dense"):
                    x, extra = cmdstan(
                        folder, data, seed, dense=method == "cmdstan_dense"
                    )
                elif method == "blackjax":
                    x, extra = jax_sample(data, seed)
                elif method == "nutpie":
                    x, extra = nutpie(data, seed)
                else:
                    x, extra = rust(folder, method, data, seed)
                row["seconds"] = time.perf_counter() - t
                row.update(extra)
                if row["status"] == "ok":
                    row["errors"] = metrics(data, x)
                    if not all(math.isfinite(v) for v in row["errors"].values()):
                        raise ValueError("nonfinite metric")
                    row["draws_sha256"] = hashlib.sha256(
                        np.ascontiguousarray(x, dtype="<f8").tobytes()
                    ).hexdigest()
            except subprocess.TimeoutExpired:
                row.update(status="timeout", seconds=time.perf_counter() - t)
            except Exception as exc:  # noqa: BLE001 - preserve every failed peer run
                row.update(
                    status="failed",
                    reason=str(exc)[:240],
                    seconds=time.perf_counter() - t,
                )
                row.pop("errors", None)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(
                name,
                method,
                seed,
                row["status"],
                round(row["seconds"], 3),
                row.get("reason") or "",
                flush=True,
            )
    if artifacts(folder) != hashes:
        raise ValueError("artifacts changed")
    summary = summarize(rows, names)
    comparisons = [
        paired(rows, m, DESIGN["candidate"], d)
        for m in DESIGN["methods"]
        if m not in ("iid", DESIGN["candidate"])
        for d in DESIGN["deadlines"]
    ]
    result = {
        "records_sha256": sha(output / "records.jsonl"),
        "manifest_sha256": sha(output / "manifest.json"),
        "preparation_seconds": setup,
        "summary": summary,
        "paired": comparisons,
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--split",
        choices=["development", "validation", "holdout"],
        default="development",
    )
    parser.add_argument("--private-seed", type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    run(args.models.resolve(), args.output, args.split, args.private_seed, args.cpu)
