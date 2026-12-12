"""One fixed development comparison of frozen shell proposals."""

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from research import peers
from research.cross import reference as ref
from research.cross import run as cross
from research.cross.run import save
from research.design import DESIGN, ROOT
from research.rotation.run import four_chain
from research.run import sha
from research.schools import reference as schools
from research.slices import run as slices

BIN = ROOT.parent / "target/cascade/release"
NEW = ("affine", "shell", "cloud")
METHODS = cross.METHODS + NEW
FRONTIER = ("v03", "pooled", "oblique", "robust", *NEW)


def files(folder=None, *, binaries=(*FRONTIER, "shell_audit"), extra=()):
    paths = [
        *sorted((ROOT / "shell").glob("*.py")),
        *sorted((ROOT / "cross").glob("*.py")),
        *[
            ROOT / f
            for f in (
                "slices/run.py",
                "schools/reference.py",
                "rotation/run.py",
                "peers.py",
                "run.py",
                "design.py",
                "protocol.json",
            )
        ],
        ROOT.parent / "target/release/apin-broker",
        ROOT.parent / "apin_eval/broker.py",
        *(BIN / m for m in binaries),
        *extra,
        *sorted((ROOT.parent / "contenders_cascade/frontier/src").rglob("*.rs")),
        *(
            ROOT.parent.parent / "numenomics/crates/cascade-next/src" / name
            for name in ("lib.rs", "shell.rs", "hmc.rs")
        ),
    ]
    if folder is not None:
        paths.extend(
            folder / name
            for name in ("posterior.stan", "posterior", "posterior_model.so")
        )
        if sha(folder / "posterior.stan") != sha(ROOT / folder.name / "posterior.stan"):
            raise ValueError("model source drift")
    else:
        paths.extend(
            [
                ROOT.parent / "apin_eval/frontier_eval.py",
                ROOT.parent / "contenders_cascade/trial.py",
                ROOT / "tails/frontier_reference.py",
            ]
        )
    return {str(p): sha(p) for p in paths}


def reference_panel(folder):
    if folder.name == "cross":
        jobs = dict(ref.jobs())
        checks = {case: cross.check_model(folder, data) for case, data in jobs.items()}
        refs = {
            name: ref.reference(y, name == "poisson") for name, y in ref.CASES.items()
        }
        return jobs, ref.SEEDS, {key: refs[key.split("_")[0]] for key in jobs}, checks
    jobs, seeds = slices.jobs()
    refs = {}
    for case, data in jobs.items():
        slices.check_change(folder, data)
        refs[case] = [
            schools.reference(np.asarray(y), old)
            for y, old in zip(data["y"], data["historical"], strict=True)
        ]
    return jobs, seeds, refs, {"rotation_gradients": "passed"}


def one(folder, out, case, data, seed, method, adapters, reference, rust=FRONTIER):
    row = {"case": case, "seed": seed, "method": method, "status": "ok"}
    start = perf_counter()
    try:
        if method in rust:
            draws, info = peers.rust(folder, method, data, seed)
        elif method in adapters:
            draws, info = adapters[method](data, seed)
        else:
            draws, info = peers.cmdstan(
                folder, data, seed, dense=method == "cmdstan_dense"
            )
        row["seconds"] = perf_counter() - start
        row.update(info)
        if draws is not None:
            file = out / f"{case}-{seed}-{method}.npy"
            np.save(file, draws, allow_pickle=False)
            row.update(file=file.name, raw_sha256=sha(file))
        if row["status"] == "ok":
            score = cross.score if folder.name == "cross" else slices.physical_scores
            row.update(score(draws, data, reference))
    except Exception as exc:  # noqa: BLE001 - preserve every scheduled attempt
        row.setdefault("seconds", perf_counter() - start)
        row.update(status="failed", reason=repr(exc)[:800])
    return row


def panel(folder, out, *, methods=METHODS, rust=FRONTIER, artifacts=files):
    out.mkdir(exist_ok=False)
    frozen = artifacts(folder)
    jobs, seeds, refs, checks = reference_panel(folder)
    save(
        out / "manifest.json",
        {
            "panel": folder.name,
            "files": frozen,
            "cases": jobs,
            "seeds": seeds,
            "methods": methods,
            "references": refs,
            "checks": checks,
            "cpu": sorted(os.sched_getaffinity(0)),
            "platform": platform.platform(),
            "deadlines": DESIGN["deadlines"],
            "draws": peers.N,
            "evaluations": DESIGN["evaluations_cascade"],
            "warmup": peers.W,
            "four_chain_warmup": 750,
            "versions": {
                k: version(k)
                for k in ("numpy", "scipy", "bridgestan", "cmdstanpy", "nutpie")
            },
        },
    )
    adapters = {
        "nutpie": peers.prepare_nutpie(folder),
        "nutpie_four": four_chain(folder),
    }
    with (out / "records.jsonl").open("x") as f:
        for i, (case, data) in enumerate(jobs.items()):
            for j, seed in enumerate(seeds):
                k = (i + j) % len(methods)
                for method in methods[k:] + methods[:k]:
                    row = one(
                        folder,
                        out,
                        case,
                        data,
                        seed,
                        method,
                        adapters,
                        refs[case],
                        rust,
                    )
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(case, seed, flush=True)
    if artifacts(folder) != frozen:
        raise ValueError("artifact drift")
    save(
        out / "seal.json", {p: sha(out / p) for p in ("manifest.json", "records.jsonl")}
    )


def frontier(out, *, arms=FRONTIER, artifacts=files):
    from contenders_cascade import trial
    from research.tails.frontier_reference import components

    out.mkdir(exist_ok=False)
    frozen = artifacts()
    cases = trial.frontier.build_frontier_board_panel(trial.SUITE)
    save(
        out / "manifest.json",
        {
            "files": frozen,
            "cpu": sorted(os.sched_getaffinity(0)),
            "methods": arms,
            "split": "public",
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
    )
    cpu, order, submissions = trial.collect(
        {m: BIN / m for m in arms}, trial.schedule(cases, 3, arms)
    )
    hashes = {}
    for method, group in submissions.items():
        for s in group:
            if s.draws is not None:
                path = out / f"{s.case_id}-{s.run_id}-{method}.npy"
                np.save(path, s.draws, allow_pickle=False)
                hashes[path.name] = sha(path)
    scored = {
        m: trial.score(cases, entries, 3, breakdown=components)
        for m, entries in submissions.items()
    }
    if frozen != artifacts():
        raise ValueError("frontier artifact drift")
    save(
        out / "scores.json",
        {"arms": scored, "cpu": cpu, "order": order, "hashes": hashes},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("panel", choices=["cross", "slices", "frontier"])
    args = p.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    dest = args.out / args.panel
    if args.panel == "frontier":
        frontier(dest)
    else:
        panel(args.base / args.panel, dest)
