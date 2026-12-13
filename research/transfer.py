"""CPU development diagnostic on two shipped public posteriorDB fixtures."""

import argparse
import hashlib
import itertools
import json
import os
import platform
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from harness import reference
from research import peers
from research.design import DESIGN, ROOT
from research.run import sha
from research.tails.study import SCATTER

CASES = ("garch11", "low_dim_gauss_mix")
TOP = ROOT.parent


def columns(values, names):
    """Align scalar and vector parameters from CmdStanPy or xarray by Stan name."""
    result = []
    for name in names:
        key, _, index = name.partition(".")
        data = np.asarray(values[key]).reshape(peers.N, -1)
        if not index and data.shape[1] != 1:
            raise ValueError(f"expected scalar {key}")
        result.append(data[:, int(index) - 1 if index else 0])
    return np.column_stack(result)


def errors(ref, draws):
    """Only parameters and the stored projections enter this diagnostic."""
    if draws.shape != (peers.N, len(ref.names)) or not np.isfinite(draws).all():
        raise ValueError("invalid constrained draws")
    series = [s for s in ref.series if s != reference.LP]
    short = replace(ref, series=series)
    samples = short.standardise(
        {n: draws[:, i, None] for i, n in enumerate(ref.names)}
    )[:, :, 0]
    if samples.shape != (len(series), peers.N) or not np.isfinite(samples).all():
        raise ValueError("invalid projections")

    def stat(name):
        return ref.stats[name][: len(series)]

    metrics = {
        "mean": np.abs(samples.mean(axis=1) - stat("m1")),
        "spread": np.abs(samples.std(axis=1, ddof=1) / stat("sd1") - 1),
        "lower": np.abs((samples <= stat("q05")[:, None]).mean(axis=1) - stat("p05")),
        "upper": np.abs((samples <= stat("q95")[:, None]).mean(axis=1) - stat("p95")),
    }
    return {
        name: dict(zip(series, v.tolist(), strict=True)) for name, v in metrics.items()
    }


def prepare(folder):
    import cmdstanpy
    import nutpie
    from nutpie import _lib
    from nutpie.compile_stan import CompiledStanModel

    stan = cmdstanpy.CmdStanModel(exe_file=str(folder / "posterior"))
    model = CompiledStanModel(
        code=(folder / "posterior.stan").read_text(),
        library=_lib.StanLibrary(str(folder / "posterior_model.so")),
        dims={},
        _coords={},
        model_name="posterior",
        model=None,
        data=None,
    )

    def sample(method, data, seed, names):
        if method in ("nutpie", "nutpie_four"):
            chains = 4 if method == "nutpie_four" else 1
            fit = nutpie.sample(
                model.with_data(seed=seed, **data),
                chains=chains,
                cores=1,
                tune=750 if chains == 4 else peers.W,
                draws=peers.N // chains,
                seed=seed,
                progress_bar=False,
                save_warmup=False,
                target_accept=0.8,
            )
            stats = fit.sample_stats
            info = {"divergences": int(stats["diverging"].values.sum())}
            if "n_steps" in stats:
                info["sampling_steps"] = int(stats["n_steps"].values.sum())
            return columns(fit.posterior, names), info
        fit = stan.sample(
            data=data,
            seed=seed,
            chains=1,
            parallel_chains=1,
            iter_warmup=peers.W,
            iter_sampling=peers.N,
            show_progress=False,
            metric="dense_e" if method == "cmdstan_dense" else "diag_e",
            adapt_delta=0.8,
            sig_figs=17,
            timeout=peers.LIMIT,
        )
        stats = fit.method_variables()
        return columns(fit.stan_variables(), names), {
            "divergences": int(stats["divergent__"].sum()),
            "sampling_steps": int(stats["n_leapfrog__"].sum()),
        }

    return sample


def run_one(case, folder, ref, data, model, sample, method, seed):
    row = {"case": case, "seed": seed, "method": method, "status": "ok"}
    start = perf_counter()
    try:
        if method in SCATTER.rust:
            raw, info = peers.rust(folder, method, data, seed)
            row.update(info)
            if row["status"] != "ok":
                return row
            draws = np.stack(
                [
                    model.param_constrain(x, include_tp=False, include_gq=False)
                    for x in raw
                ]
            )
        else:
            draws, info = sample(method, data, seed, ref.names)
            row.update(info)
        row["seconds"] = perf_counter() - start
        row["errors"] = errors(ref, draws)
        row["worst"] = {k: max(v.values()) for k, v in row["errors"].items()}
        row["draws_sha256"] = hashlib.sha256(
            np.asarray(draws, dtype="<f8").tobytes()
        ).hexdigest()
    except Exception as exc:  # noqa: BLE001 - record every failure
        row.update(status="failed", reason=repr(exc)[:600])
    finally:
        row.setdefault("seconds", perf_counter() - start)
    return row


def inputs(base):
    manifest = json.loads((TOP / "models/manifest.json").read_text())
    for name in CASES:
        item = next(x for x in manifest if x["model"] == name)
        if item["bench"] != "public" or not item["data_shipped"]:
            raise ValueError("only public shipped fixtures")
        data = TOP / "data" / (item["data"] + ".json")
        if sha(data) != item["data_sha256"] or sha(
            base / name / "posterior.stan"
        ) != sha(TOP / "models" / (name + ".stan")):
            raise ValueError("unexpected data or model")
        yield name, data


def artifacts(base):
    worker = TOP / "target/cascade/release/numenomics-worker"
    files = [
        Path(__file__),
        ROOT / "peers.py",
        ROOT / "protocol.json",
        ROOT / "tails/study.py",
        TOP / "harness/reference.py",
        TOP / "target/release/apin-broker",
        worker,
    ]
    for name, data in inputs(base):
        files.extend(
            [
                data,
                reference.path(name),
                *(
                    base / name / p
                    for p in ("posterior.stan", "posterior_model.so", "posterior")
                ),
            ]
        )
    result = {str(p): sha(p) for p in files}
    worker_sha = sha(worker)
    for m in SCATTER.rust:
        result[f"target/cascade/release/{m}"] = worker_sha
    return result


def summarize(rows):
    expected = set(itertools.product(CASES, DESIGN["seeds"], SCATTER.methods))
    for r in rows:
        expected.remove((r["case"], r["seed"], r["method"]))
        if r["status"] == "ok" and (
            not r.get("draws_sha256")
            or r["worst"] != {k: max(v.values()) for k, v in r["errors"].items()}
        ):
            raise ValueError("inconsistent measures")
    if expected:
        raise ValueError("incomplete diagnostic")
    return {
        "failures": dict(Counter(r["method"] for r in rows if r["status"] != "ok")),
        "completed": {
            str(t): {
                case: dict(
                    Counter(
                        r["method"]
                        for r in rows
                        if r["case"] == case
                        and r["status"] == "ok"
                        and r["seconds"] <= t
                    )
                )
                for case in CASES
            }
            for t in DESIGN["deadlines"]
        },
    }


def run(base, output):
    import bridgestan

    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    hashes = artifacts(base)
    output.mkdir(parents=True, exist_ok=False)
    rows = []

    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

    save(
        "manifest.json",
        {
            "hardware": "cpu-1",
            "cpu": cpu,
            "platform": platform.platform(),
            "cases": CASES,
            "methods": SCATTER.methods,
            "seeds": DESIGN["seeds"],
            "warmup": peers.W,
            "draws": peers.N,
            "evaluations": DESIGN["evaluations_cascade"],
            "deadlines": DESIGN["deadlines"],
            "source_sha256": hashes,
            "versions": {
                k: version(k) for k in ("numpy", "cmdstanpy", "nutpie", "bridgestan")
            },
        },
    )
    with (output / "records.jsonl").open("x") as stream:
        for i, (case, path) in enumerate(inputs(base)):
            folder = base / case
            ref = reference.load(case)
            data = json.loads(path.read_text())
            model = bridgestan.StanModel(
                str(folder / "posterior_model.so"), data=path.read_text()
            )
            if list(model.param_names(include_tp=False, include_gq=False)) != ref.names:
                raise ValueError("parameter order differs from reference")
            sample = prepare(folder)
            for j, seed in enumerate(DESIGN["seeds"]):
                methods = SCATTER.methods
                offset = (i * len(DESIGN["seeds"]) + j) % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    row = run_one(case, folder, ref, data, model, sample, method, seed)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    rows.append(row)
                    print(
                        case,
                        seed,
                        method,
                        row["status"],
                        round(row["seconds"], 3),
                        row.get("reason", ""),
                        flush=True,
                    )
    if hashes != artifacts(base):
        raise RuntimeError("artifacts changed")
    save(
        "summary.json",
        {
            **summarize(rows),
            "records_sha256": sha(output / "records.jsonl"),
            "manifest_sha256": sha(output / "manifest.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.base.resolve(), args.output)
