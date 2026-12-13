"""Frozen opaque baseline comparison with independent quadrature references."""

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
from research.design import DESIGN, ROOT
from research.rotation.run import four_chain
from research.run import sha

RUST = ("pooled", "oblique", "v03")
METHODS = RUST + ("cmdstan", "cmdstan_dense", "nutpie", "nutpie_four")


def check_model(folder, data):
    import bridgestan

    model = bridgestan.StanModel(
        str(folder / "posterior_model.so"), data=json.dumps(data)
    )
    q = np.asarray(data["rotation"])
    np.testing.assert_allclose(q.T @ q, np.eye(7), atol=2e-14, rtol=0)
    points = np.random.default_rng(8143).normal(size=(16, 7))
    points[:2, 0] = [-3.5, 2.5]
    points[0, 1:] *= 0.03
    offsets, errors, bad = [], [], []
    for z in points:
        x = q.T @ z
        a, grad = ref.analytic(x, data)
        b, g = model.log_density_gradient(x)
        np.testing.assert_allclose(g, grad, rtol=1e-8, atol=1e-8)
        offsets.append(b - a)
        errors.append(np.max(abs(g - grad)))
        bad.append(b - a - 6 * z[0])
    np.testing.assert_allclose(offsets, offsets[0], rtol=1e-8, atol=1e-8)
    if np.ptp(bad) < 30:
        raise ValueError("missed scale normalization defect")
    return {
        "offset_range": np.ptp(offsets),
        "gradient_max": max(errors),
        "omitted_range": np.ptp(bad),
    }


def score(draws, data, reference):
    if draws.shape != (peers.N, 7) or not np.isfinite(draws).all():
        raise ValueError("incomplete or nonfinite draws")
    x = draws @ np.asarray(data["rotation"]).T
    m = reference["marginals"]
    sd = np.sqrt([r["second"] - r["mean"] ** 2 for r in m])
    lo, hi = np.array([r["tails"] for r in m]).T
    w1 = abs(np.sort(x, axis=0).T - [r["quantiles"] for r in m]).mean(axis=1) / sd
    mean = x.mean(axis=0)
    second = (x**2).mean(axis=0)
    values = {
        "w1": w1,
        "lower": abs((x < lo).mean(axis=0) - 0.01),
        "upper": abs((x > hi).mean(axis=0) - 0.01),
        "mean_sq_error": ((mean - [r["mean"] for r in m]) / sd) ** 2,
        "second_sq_error": ((second - [r["second"] for r in m]) / sd**2) ** 2,
    }
    cov_error = (np.cov(x.T) - reference["covariance"]) / np.outer(sd, sd)
    np.fill_diagonal(cov_error, 0)
    if not np.isfinite(list(values.values())).all() or not np.isfinite(cov_error).all():
        raise ValueError("nonfinite metric")
    return {
        "mean": mean.tolist(),
        "second": second.tolist(),
        "components": {k: v.tolist() for k, v in values.items()},
        "errors": {
            **{k: v.mean() for k, v in values.items()},
            "cross": np.max(abs(cov_error)),
        },
    }


def save(path, data):
    with path.open("x") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def prepare(folder, out):
    out.mkdir(exist_ok=False)
    checks = {name: check_model(folder, data) for name, data in ref.jobs()}
    refs = {name: ref.reference(y, name == "poisson") for name, y in ref.CASES.items()}
    save(out / "references.json", {"checks": checks, "families": refs})


def run_one(folder, out, case, data, seed, method, adapters, reference):
    row = {"case": case, "method": method, "seed": seed, "status": "ok"}
    start = perf_counter()
    try:
        if method in RUST:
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
            file = f"{case}-{seed}-{method}.npy"
            np.save(out / file, draws, allow_pickle=False)
            row.update(file=file, raw_sha256=sha(out / file))
        if row["status"] == "ok":
            row.update(score(draws, data, reference))
    except Exception as exc:  # noqa: BLE001 - all scheduled failures are data
        row.setdefault("seconds", perf_counter() - start)
        row.update(status="failed", reason=repr(exc)[:1000])
    return row


def artifacts(folder, out):
    worker = ROOT.parent / "target/cascade/release/numenomics-worker"
    files = [
        *sorted((ROOT / "cross").glob("*.py")),
        ROOT / "cross/posterior.stan",
        ROOT / "rotation/run.py",
        ROOT / "protocol.json",
        ROOT / "peers.py",
        ROOT / "run.py",
        ROOT / "design.py",
        ROOT.parent / "apin_eval/broker.py",
        ROOT.parent / "target/release/apin-broker",
        worker,
        *(
            folder / name
            for name in ("posterior.stan", "posterior", "posterior_model.so")
        ),
        out / "references.json",
    ]
    if sha(folder / "posterior.stan") != sha(ROOT / "cross/posterior.stan"):
        raise ValueError("model differs from source")
    result = {str(p): sha(p) for p in files}
    worker_sha = sha(worker)
    for m in RUST:
        result[str(ROOT.parent / "target/cascade/release" / m)] = worker_sha
    return result


def run(folder, out):
    refs = json.loads((out / "references.json").read_text())
    cases = dict(ref.jobs())
    # Recheck the reference against the exact sources used during sampling.
    for case, data in cases.items():
        if check_model(folder, data) != refs["checks"][case]:
            raise ValueError("oracle check changed")
    for name, y in ref.CASES.items():
        if ref.reference(y, name == "poisson") != refs["families"][name]:
            raise ValueError("reference changed")
    save(
        out / "manifest.json",
        {
            "cases": cases,
            "seeds": ref.SEEDS,
            "methods": METHODS,
            "files": artifacts(folder, out),
            "cpu": sorted(os.sched_getaffinity(0)),
            "platform": platform.platform(),
            "versions": {
                k: version(k)
                for k in ("numpy", "scipy", "bridgestan", "cmdstanpy", "nutpie")
            },
            "deadlines": DESIGN["deadlines"],
            "draws": peers.N,
            "evaluations": DESIGN["evaluations_cascade"],
            "warmup": peers.W,
            "four_chain_warmup": 750,
        },
    )
    adapters = {
        "nutpie": peers.prepare_nutpie(folder),
        "nutpie_four": four_chain(folder),
    }
    with (out / "records.jsonl").open("x") as f:
        for i, (case, data) in enumerate(cases.items()):
            reference = refs["families"][case.split("_")[0]]
            for j, seed in enumerate(ref.SEEDS):
                k = (i + j) % len(METHODS)
                for method in METHODS[k:] + METHODS[:k]:
                    row = run_one(
                        folder, out, case, data, seed, method, adapters, reference
                    )
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(case, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "run"])
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    (prepare if args.stage == "prepare" else run)(args.model, args.out)
