"""Round 018. Reuse 017 panel definitions and keep both forms of transfer draws."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from harness import reference
from research import peers, transfer
from research.cross.run import METHODS as CONTROLS
from research.cross.run import save
from research.design import DESIGN, ROOT
from research.run import sha
from research.shell import run as study

NEW = ("linear", "warp")
HMC = ("pooled", *NEW)
METHODS = (*CONTROLS, *NEW)
FRONTIER = ("v03", "pooled", "oblique", "robust", *NEW)


def files(folder=None):
    external = folder is not None and folder.name == "transfer"
    extra = [
        *sorted((ROOT / "warp").glob("*.py")),
        ROOT / "transfer.py",
        ROOT.parent / "harness/reference.py",
        ROOT.parent.parent / "numenomics/crates/cascade-next/src/shell/chart.rs",
    ]
    if external:
        for case, data in transfer.inputs(folder.parent):
            extra.extend([data, reference.path(case)])
            extra.extend(
                folder.parent / case / name
                for name in ("posterior.stan", "posterior", "posterior_model.so")
            )
    return study.files(None if external else folder, binaries=FRONTIER, extra=extra)


def constrain(model, raw):
    return np.stack(
        [model.param_constrain(x, include_tp=False, include_gq=False) for x in raw]
    )


def attempt(folder, out, case, data, ref, model, sample, method, seed):
    row = {"case": case, "seed": seed, "method": method, "status": "ok"}
    raw = draws = None
    start = perf_counter()
    try:
        if method in FRONTIER:
            raw, info = peers.rust(folder, method, data, seed)
            row.update(info)
            if row["status"] == "ok":
                draws = constrain(model, raw)
        else:
            draws, info = sample(method, data, seed, ref.names)
            row.update(info)
        row["seconds"] = perf_counter() - start
        if row["status"] == "ok":
            errors = transfer.errors(ref, draws)
            row.update(
                errors=errors, worst={k: max(v.values()) for k, v in errors.items()}
            )
    except Exception as exc:  # noqa: BLE001 - record failed conversions and engine errors
        row.setdefault("seconds", perf_counter() - start)
        row.update(status="failed", reason=repr(exc)[:800])
    for key, array in (("latent", raw), ("physical", draws)):
        if array is not None:
            file = out / f"{case}-{seed}-{method}-{key}.npy"
            np.save(file, array, allow_pickle=False)
            row[key] = file.name
            row[key + "_sha256"] = sha(file)
    return row


def external_panel(base, out):
    import bridgestan

    out.mkdir(exist_ok=False)
    frozen = files(base / "transfer")
    cases = dict(transfer.inputs(base))
    save(
        out / "manifest.json",
        {
            "panel": "transfer",
            "files": frozen,
            "cases": list(cases),
            "methods": METHODS,
            "seeds": DESIGN["seeds"],
            "cpu": sorted(os.sched_getaffinity(0)),
            "deadlines": DESIGN["deadlines"],
            "draws": peers.N,
            "evaluations": DESIGN["evaluations_cascade"],
            "warmup": peers.W,
            "four_chain_warmup": 750,
        },
    )
    with (out / "records.jsonl").open("x") as stream:
        for i, (case, item) in enumerate(cases.items()):
            folder = base / case
            ref = reference.load(case)
            data = json.loads(item.read_text())
            model = bridgestan.StanModel(
                str(folder / "posterior_model.so"), data=item.read_text()
            )
            if list(model.param_names(include_tp=False, include_gq=False)) != ref.names:
                raise ValueError("unexpected parameter order")
            sample = transfer.prepare(folder)
            for j, seed in enumerate(DESIGN["seeds"]):
                offset = (i * len(DESIGN["seeds"]) + j) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    row = attempt(
                        folder, out, case, data, ref, model, sample, method, seed
                    )
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(case, seed, method, row["status"], flush=True)
    if files(base / "transfer") != frozen:
        raise ValueError("transfer artifact drift")
    save(
        out / "seal.json", {p: sha(out / p) for p in ("manifest.json", "records.jsonl")}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("panel", choices=["cross", "slices", "transfer", "frontier"])
    args = p.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    dest = args.out / args.panel
    if args.panel == "frontier":
        study.frontier(dest, arms=FRONTIER, artifacts=files)
    elif args.panel == "transfer":
        external_panel(args.base, dest)
    else:
        study.panel(
            args.base / args.panel,
            dest,
            methods=METHODS,
            rust=FRONTIER,
            artifacts=files,
        )
