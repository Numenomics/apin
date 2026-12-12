"""Run the unknown-scale Eight Schools study from a prepared model directory."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from apin_eval import broker
from research import peers
from research.design import DESIGN, ROOT, SIGMA, Y
from research.schools.reference import CUTS, LIMITS, reference, score

HERE = Path(__file__).resolve().parent
RUST = ("v03", DESIGN["control"], DESIGN["candidate"])
METHODS = RUST + ("cmdstan", "cmdstan_dense", "nutpie")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifacts(folder):
    target = ROOT.parent / "target"
    files = [
        HERE / "posterior.stan",
        HERE / "run.py",
        HERE / "reference.py",
        ROOT / "design.py",
        ROOT / "peers.py",
        ROOT / "protocol.json",
        folder / "posterior",
        folder / "posterior_model.so",
        target / "release/apin-broker",
        *(target / "cascade/release" / name for name in RUST),
    ]
    if sha(folder / "posterior.stan") != sha(HERE / "posterior.stan"):
        raise ValueError("working directory needs the unknown-scale Schools source")
    return {path.name: sha(path) for path in files}


def trial(folder, output, case, data, seed, method, nutpie, ref):
    row = {
        "case": case,
        "seed": seed,
        "method": method,
        "status": "ok",
        "accurate": False,
        "divergences": None,
        "n_draws": 0,
    }
    start = perf_counter()
    try:
        if method in RUST:
            x, info = peers.rust(folder, method, data, seed)
        elif method == "nutpie":
            if isinstance(nutpie, Exception):
                raise RuntimeError(f"nutpie setup failed: {nutpie}")
            x, info = nutpie(data, seed)
        else:
            x, info = peers.cmdstan(folder, data, seed, dense=method == "cmdstan_dense")
        row["seconds"] = perf_counter() - start
        row.update(info)
        if x is not None:
            path = output / f"{case}-{seed}-{method}.npy"
            np.save(path, x, allow_pickle=False)
            row.update(draws=path.name, draws_sha256=sha(path), n_draws=len(x))
        if row["status"] == "ok":
            if x is None:
                raise ValueError("missing draws")
            row.update(score(x, data["noncentered"], ref))
    except Exception as exc:  # noqa: BLE001 - retain failures and continue the panel
        row.setdefault("seconds", perf_counter() - start)
        status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed"
        row.update(status=status, reason=repr(exc)[:500])
    return row


def run(output):
    folder = Path.cwd()
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    hashes = artifacts(folder)
    if (
        broker.broker_binary(build_if_missing=False).stat().st_mtime
        < broker._sources_mtime()
    ):
        raise ValueError("prepared release broker is stale, refusing automatic rebuild")
    ref = reference()
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    try:
        nutpie = peers.prepare_nutpie(folder)
    except Exception as exc:  # noqa: BLE001 - retain failures and continue the panel
        nutpie = exc
    manifest = {
        "sha256": hashes,
        "cpu": cpu,
        "nutpie_setup_seconds": perf_counter() - start,
        "methods": METHODS,
        "seeds": DESIGN["seeds"],
        "draws": peers.N,
        "warmup": peers.W,
        "process_limit": peers.LIMIT,
        "evaluations": DESIGN["evaluations_cascade"],
        "y": Y.tolist(),
        "sigma": SIGMA.tolist(),
        "reference": ref,
        "limits": LIMITS,
        "log_tau_cuts": CUTS.tolist(),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False)
    )
    with (output / "records.jsonl").open("x") as stream:
        for i, case in enumerate(("centered", "noncentered")):
            data = {"d": 10, "noncentered": i, "y": Y.tolist(), "sigma": SIGMA.tolist()}
            for j, seed in enumerate(DESIGN["seeds"]):
                offset = (i * len(DESIGN["seeds"]) + j) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    row = trial(folder, output, case, data, seed, method, nutpie, ref)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(
                        case,
                        seed,
                        method,
                        row["status"],
                        row["accurate"],
                        round(row["seconds"], 3),
                        flush=True,
                    )
    if artifacts(folder) != hashes:
        raise RuntimeError("artifacts changed during study")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
