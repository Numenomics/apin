"""One preregistered development panel or a frozen fresh rotation check."""

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from harness import reference
from research import hmc, peers, transfer
from research.design import DESIGN, ROOT, SIGMA, Y
from research.rotation.run import four_chain, rotations
from research.run import sha
from research.schools import reference as schools

RUST = ("v03", "pooled", "coordinate", "oblique")
METHODS = RUST + ("cmdstan", "cmdstan_dense", "nutpie", "nutpie_four")
SECOND = np.array([-12, 24, 16, -7, 11, -18, 2, 31], dtype=float)


def rotation(rng, d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(np.diag(r))


def jobs(key=None):
    if key is None:
        transforms = list(rotations())
        seeds = DESIGN["seeds"]
    else:
        rng = np.random.default_rng(int.from_bytes(key, "big"))
        transforms = [(f"rotation_{i + 1}", rotation(rng, 10)) for i in range(2)]
        seeds = rng.choice(2**30, size=8, replace=False).tolist()
        if set(seeds) & set(DESIGN["seeds"]):
            raise ValueError("overlap with development")
    cases = {}
    for label, q in transforms:
        for mode, noncentered, historical in [
            ("centered", 0, 0),
            ("noncentered", 1, 0),
            ("historical", 0, 1),
        ]:
            cases[label + "_" + mode] = {
                "d": 10,
                "groups": 1,
                "noncentered": [noncentered],
                "historical": [historical],
                "y": [Y.tolist()],
                "sigma": SIGMA.tolist(),
                "rotation": q.tolist(),
            }
    if key is None:
        cases["two_scales"] = {
            "d": 20,
            "groups": 2,
            "noncentered": [0, 1],
            "historical": [0, 0],
            "y": [Y.tolist(), SECOND.tolist()],
            "sigma": SIGMA.tolist(),
            "rotation": rotation(np.random.default_rng(140612), 20).tolist(),
        }
    return cases, seeds


def check_change(folder, data):
    import bridgestan

    def load(values):
        return bridgestan.StanModel(
            str(folder / "posterior_model.so"), data=json.dumps(values)
        )

    q = np.asarray(data["rotation"])
    d = data["d"]
    np.testing.assert_allclose(q.T @ q, np.eye(d), atol=2e-14, rtol=0)
    original = load({**data, "rotation": np.eye(d).tolist()})
    mapped = load(data)
    for z in np.random.default_rng(551).normal(size=(16, d)):
        a, g = original.log_density_gradient(q @ z)
        b, h = mapped.log_density_gradient(z)
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(q.T @ g, h, rtol=1e-10, atol=1e-9)


def physical_scores(raw, data, refs):
    if raw.shape != (peers.N, data["d"]) or not np.isfinite(raw).all():
        raise ValueError("incomplete or nonfinite draws")
    x = raw @ np.asarray(data["rotation"]).T
    blocks = [
        schools.score(x[:, 10 * i : 10 * i + 10], nc, ref)
        for i, (nc, ref) in enumerate(zip(data["noncentered"], refs, strict=True))
    ]
    return {
        "blocks": blocks,
        "accurate": all(b["accurate"] for b in blocks),
        "errors": {k: max(b["errors"][k] for b in blocks) for k in schools.LIMITS},
    }


def one(folder, data, case, seed, method, adapters, refs):
    row = {
        "case": case,
        "method": method,
        "seed": seed,
        "status": "ok",
        "accurate": False,
    }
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
        row.update(info)
        row["seconds"] = perf_counter() - start
        if row["status"] == "ok":
            row["raw_sha256"] = hmc.digest(draws)
            row.update(physical_scores(draws, data, refs))
    except Exception as exc:  # noqa: BLE001 - record each scheduled attempt
        row.update(status="failed", reason=repr(exc)[:600])
        row.setdefault("seconds", perf_counter() - start)
    return row


def artifacts(base, panel):
    files = [
        Path(__file__),
        ROOT / "slices/review.py",
        ROOT / "schools/reference.py",
        ROOT / "rotation/run.py",
        *(
            ROOT / name
            for name in (
                "design.py",
                "hmc.py",
                "run.py",
                "peers.py",
                "transfer.py",
                "protocol.json",
            )
        ),
        ROOT.parent / "target/release/apin-broker",
        ROOT.parent / "apin_eval/broker.py",
        hmc.WORKER,
    ]
    if panel == "transfer":
        files.append(ROOT.parent / "harness/reference.py")
        for name, path in transfer.inputs(base):
            files.extend(
                [
                    path,
                    reference.path(name),
                    *(
                        base / name / p
                        for p in ("posterior.stan", "posterior", "posterior_model.so")
                    ),
                ]
            )
    else:
        files.extend(
            base / "slices" / p
            for p in ("posterior.stan", "posterior", "posterior_model.so")
        )
        if sha(base / "slices/posterior.stan") != sha(ROOT / "slices/posterior.stan"):
            raise ValueError("incorrect source")
    result = {str(p): sha(p) for p in files}
    worker_sha = sha(hmc.WORKER)
    for m in RUST:
        result[str(hmc.BIN / m)] = worker_sha
    return result


def save(path, data):
    with path.open("x") as stream:
        print(json.dumps(data, indent=2, allow_nan=False), file=stream)


def run(base, out, panel, private=None):
    import bridgestan

    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    if (panel == "validation") != (private is not None):
        raise ValueError("a fresh key is required only for validation")
    frozen = artifacts(base, panel)
    key = private.read_bytes() if private else None
    if key is not None and len(key) != 32:
        raise ValueError("use a 32-byte validation key")
    cases, seeds = jobs(key)
    refs = {}
    if panel == "transfer":
        cases = dict(transfer.inputs(base))
    else:
        folder = base / "slices"
        for case, data in cases.items():
            check_change(folder, data)
            refs[case] = [
                schools.reference(np.asarray(obs), old)
                for obs, old in zip(data["y"], data["historical"], strict=True)
            ]
        adapters = {
            "nutpie": peers.prepare_nutpie(folder),
            "nutpie_four": four_chain(folder),
        }
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "manifest.json",
        {
            "panel": panel,
            "cases": list(cases),
            "methods": METHODS,
            "reference": refs,
            "case_sha256": {
                c: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
                for c, v in cases.items()
            }
            if refs
            else {},
            "generation_sha256": hashlib.sha256(key).hexdigest() if key else None,
            "seeds": seeds,
            "draws": peers.N,
            "evaluations": DESIGN["evaluations_cascade"],
            "deadlines": DESIGN["deadlines"],
            "limits": schools.LIMITS if refs else None,
            "warmup": peers.W,
            "nutpie_four_warmup": 750,
            "hardware": "cpu-1",
            "cpu": cpu,
            "platform": platform.platform(),
            "files": frozen,
            "versions": {
                k: version(k)
                for k in ("numpy", "scipy", "bridgestan", "cmdstanpy", "nutpie")
            },
        },
    )
    with (out / "records.jsonl").open("x") as stream:
        for i, (case, item) in enumerate(cases.items()):
            if panel == "transfer":
                folder = base / case
                ref = reference.load(case)
                data = json.loads(item.read_text())
                model = bridgestan.StanModel(
                    str(folder / "posterior_model.so"), data=item.read_text()
                )
                if (
                    list(model.param_names(include_tp=False, include_gq=False))
                    != ref.names
                ):
                    raise ValueError("incorrect parameter order")
                sample = transfer.prepare(folder)
            for j, seed in enumerate(seeds):
                offset = (i * len(seeds) + j) % len(METHODS)
                for m in METHODS[offset:] + METHODS[:offset]:
                    if panel != "transfer":
                        row = one(folder, item, case, seed, m, adapters, refs[case])
                    elif m in RUST:
                        row = hmc.one(folder, data, case, seed, m, False, ref, model)
                    else:
                        row = transfer.run_one(
                            case, folder, ref, data, model, sample, m, seed
                        )
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(
                        case,
                        seed,
                        m,
                        row["status"],
                        round(row["seconds"], 3),
                        row.get("accurate"),
                        row.get("reason", ""),
                        flush=True,
                    )
    if frozen != artifacts(base, panel):
        raise ValueError("source or binary drift")
    save(
        out / "seal.json",
        {file: sha(out / file) for file in ("manifest.json", "records.jsonl")},
    )


def frontier(out):
    from contenders_cascade import trial
    from research.tails.frontier_reference import components

    binaries = {m: hmc.BIN / m for m in trial.SLICES}
    files = [
        *binaries.values(),
        trial.broker_binary(build_if_missing=False),
        Path(trial.__file__),
        Path(__file__),
        ROOT / "tails/frontier_reference.py",
        ROOT.parent / "apin_eval/frontier_eval.py",
    ]

    def hashes():
        return {str(f): sha(f) for f in files}

    frozen = hashes()
    cases = trial.frontier.build_frontier_board_panel(trial.SUITE)
    cpu, order, submissions = trial.collect(
        binaries, trial.schedule(cases, 3, tuple(binaries))
    )
    arms = {
        m: trial.score(cases, entries, 3, breakdown=components)
        for m, entries in submissions.items()
    }
    for m, entries in submissions.items():
        by_key = {
            (s.case_id, s.run_id): hmc.digest(s.draws) if s.draws is not None else None
            for s in entries
        }
        for row in arms[m]["runs"]:
            row["raw_sha256"] = by_key[row["case"], row["rep"]]
    if hashes() != frozen:
        raise ValueError("source or binary drift")
    save(
        out,
        {
            "suite": "frontier",
            "split": "public",
            "hardware": "cpu-1",
            "cpu": cpu,
            "files": frozen,
            "order": order,
            "arms": arms,
            "paired_standard": trial.paired_standard(arms),
            "baseline": trial.BASE,
            "draws": trial.frontier.DRAWS_PER_RUN,
            "evaluations": trial.frontier.NATIVE_MAX_EVALUATIONS,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "panel", choices=("development", "validation", "transfer", "frontier")
    )
    parser.add_argument("--private", type=Path)
    args = parser.parse_args()
    if args.panel == "frontier":
        frontier(args.out)
    else:
        run(**vars(args))
