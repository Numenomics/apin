"""Standalone HMC study with the frozen development controls from 011."""

import argparse
import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from apin_eval.broker import run_native_executable_via_broker
from harness import reference
from research import peers, transfer
from research.design import DESIGN, ROOT
from research.run import sha
from research.schools import reference as schools

CHAINS = {"pooled": 8, "separate": 8, "four": 4}
BIN = ROOT.parent / "target/cascade/release"
WORKER = BIN / "numenomics-worker"


def digest(draws):
    return hashlib.sha256(np.asarray(draws, dtype="<f8").tobytes()).hexdigest()


def one(folder, data, case, seed, method, scalar, ref, model):
    row = {
        "case": case,
        "seed": seed,
        "method": method,
        "scalar": scalar,
        "status": "failed",
    }
    start = perf_counter()
    try:
        args = ("{fd}", "{dim}", "--arm", method) + (
            ("--scalar-gradients",) if scalar else ()
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            path.write_text(json.dumps(data))
            out = run_native_executable_via_broker(
                WORKER,
                extra_args=args,
                so_path=folder / "posterior_model.so",
                data_path=path,
                max_draws=peers.N,
                max_seconds=peers.LIMIT,
                max_evaluations=DESIGN["evaluations_cascade"],
                seed=seed,
                strict_sandbox=False,
            )
        row.update(
            status=out.status,
            reason=out.error,
            oracle=out.oracle_counts,
            broker_seconds=out.wall_seconds,
        )
        if out.status != "ok":
            return row
        raw = out.draws
        if raw.shape[0] != peers.N or not np.isfinite(raw).all():
            raise ValueError("invalid output")
        if model is None:
            draws = raw
        else:
            draws = np.stack(
                [
                    model.param_constrain(x, include_tp=False, include_gq=False)
                    for x in raw
                ]
            )
        row["seconds"] = perf_counter() - start
        row.update(raw_sha256=digest(raw), draws_sha256=digest(draws))
        if method in CHAINS:
            n = CHAINS[method]
            expected = 19968 + n
            if (
                out.n_grad != expected
                or out.n_density
                or out.n_hvp
                or out.batch_calls != (0 if scalar else expected // n)
            ):
                raise ValueError("incorrect gradient accounting")
            chains = raw.reshape(-1, n, raw.shape[1])
            row["moves_per_chain"] = (
                np.any(np.diff(chains, axis=0) != 0, axis=2).sum(axis=0).tolist()
            )
        if model is None:
            row.update(
                schools.score(
                    draws @ np.asarray(data["rotation"]).T, data["noncentered"], ref
                )
            )
        else:
            row["errors"] = transfer.errors(ref, draws)
            row["worst"] = {k: max(v.values()) for k, v in row["errors"].items()}
    except Exception as exc:  # noqa: BLE001 - preserve every scheduled attempt
        row.update(status="failed", reason=repr(exc)[:600])
    finally:
        row.setdefault("seconds", perf_counter() - start)
    return row


def schedule(cases, methods):
    for i, (case, seed) in enumerate(itertools.product(cases, DESIGN["seeds"])):
        offset = i % len(methods)
        for method in methods[offset:] + methods[:offset]:
            yield case, seed, method, False
        if seed == DESIGN["seeds"][0] and not case.startswith("rotation_"):
            yield case, seed, "pooled", True


def summarize(rows, controls, cases, methods, panel):
    index = {(r["case"], r["seed"], r["method"], r["scalar"]): r for r in rows}
    if set(index) != set(schedule(cases, methods)) or len(index) != len(rows):
        raise ValueError("incomplete or duplicate attempts")
    replay = {}
    for (case, seed, m, scalar), r in index.items():
        if scalar:
            other = index[case, seed, m, False]
            replay[case] = (
                r["status"] == other["status"] == "ok"
                and r["raw_sha256"] == other["raw_sha256"]
            )
    all_rows = controls + [r for r in rows if not r["scalar"]]
    result = {}
    for m in sorted({r["method"] for r in all_rows}):
        result[m] = {}
        for c in cases:
            group = [r for r in all_rows if r["method"] == m and r["case"] == c]
            if sorted(r["seed"] for r in group) != sorted(DESIGN["seeds"]):
                raise ValueError("unpaired controls")
            ok = [r for r in group if r["status"] == "ok"]
            entry = {"failures": len(group) - len(ok)}
            for t in DESIGN["deadlines"]:
                entry[str(t)] = sum(
                    r["seconds"] <= t and r.get("accurate", True) for r in ok
                )
            key = "worst" if panel == "transfer" else "errors"
            if len(ok) == len(group):
                entry["medians"] = {
                    k: median(r[key][k] for r in ok) for k in ok[0][key]
                }
            result[m][c] = entry
    return {
        "scalar_matches": replay,
        "passes" if panel == "rotation" else "completed": result,
    }


def run(base, previous, output, panel):
    import bridgestan

    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    prior = previous / panel
    manifest = json.loads((prior / "manifest.json").read_text())
    summary = json.loads((prior / "summary.json").read_text())
    for name in ("manifest", "records"):
        file = prior / ("manifest.json" if name == "manifest" else "records.jsonl")
        if sha(file) != summary[name + "_sha256"]:
            raise ValueError("control archive changed")
    controls = [
        json.loads(line) for line in (prior / "records.jsonl").read_text().splitlines()
    ]
    cases = {}
    methods = tuple(CHAINS)
    if panel == "rotation":
        for name, data in manifest["cases"].items():
            cases[name] = (base / "rotation", data, manifest["reference"], None)
    else:
        methods += ("quadratic",)
        for name, path in transfer.inputs(base):
            folder = base / name
            model = bridgestan.StanModel(
                str(folder / "posterior_model.so"), data=path.read_text()
            )
            ref = reference.load(name)
            if list(model.param_names(include_tp=False, include_gq=False)) != ref.names:
                raise ValueError("wrong parameter order")
            cases[name] = (folder, json.loads(path.read_text()), ref, model)
    pins = {Path(name): value for name, value in manifest["source_sha256"].items()}
    files = [
        *pins,
        Path(__file__),
        ROOT / "transfer.py",
        ROOT / "schools/reference.py",
        prior / "manifest.json",
        prior / "records.jsonl",
        prior / "summary.json",
    ]

    def hashes():
        result = {str(p): sha(p) for p in files}
        worker_sha = sha(WORKER)
        result[str(WORKER)] = worker_sha
        for m in methods:
            result[str(BIN / m)] = worker_sha
        return result

    frozen = hashes()
    if any(frozen[str(p)] != v for p, v in pins.items()):
        raise ValueError("control source or binary changed")
    out = output / panel
    out.mkdir(parents=True, exist_ok=False)

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

    save(
        "manifest.json",
        {
            "cpu": cpu,
            "methods": methods,
            "chains": CHAINS,
            "seeds": DESIGN["seeds"],
            "cases": list(cases),
            "source_sha256": frozen,
            "draws": peers.N,
            "deadlines": DESIGN["deadlines"],
            "evaluations": DESIGN["evaluations_cascade"],
            "hardware": "cpu-1",
        },
    )
    rows = []
    with (out / "records.jsonl").open("x") as stream:
        for c, seed, m, scalar in schedule(cases, methods):
            folder, data, ref, model = cases[c]
            row = one(folder, data, c, seed, m, scalar, ref, model)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(
                c,
                seed,
                m,
                scalar,
                row["status"],
                round(row["seconds"], 3),
                row.get("reason"),
                flush=True,
            )
    if frozen != hashes():
        raise ValueError("input drift")
    save(
        "summary.json",
        dict(
            **summarize(rows, controls, cases, methods, panel),
            records_sha256=sha(out / "records.jsonl"),
            manifest_sha256=sha(out / "manifest.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("panel", choices=("rotation", "transfer"))
    run(**vars(parser.parse_args()))
