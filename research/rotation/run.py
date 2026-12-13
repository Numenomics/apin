"""Orthogonal changes of coordinates in the inferred-scale schools model."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from research import peers
from research.design import DESIGN, ROOT, SIGMA, Y
from research.run import sha
from research.schools import reference

RUST = ("v03", "quadratic", "guided", "balanced")
METHODS = RUST + ("cmdstan", "cmdstan_dense", "nutpie", "nutpie_four")
GENERATION = 110812


def rotations():
    yield "identity", np.eye(10)
    rng = np.random.default_rng(GENERATION)
    for i in range(2):
        q, r = np.linalg.qr(rng.normal(size=(10, 10)))
        yield f"rotation_{i + 1}", q * np.sign(np.diag(r))


def check_change(base, folder, data, rotation):
    import bridgestan

    def load(path, values):
        return bridgestan.StanModel(
            str(path / "posterior_model.so"), data=json.dumps(values)
        )

    original = load(base, {k: v for k, v in data.items() if k != "rotation"})
    mapped = load(folder, data)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(10), rtol=0, atol=2e-14)
    rng = np.random.default_rng(551)
    diffs = []
    for z in rng.normal(size=(16, 10)):
        x = rotation @ z
        a, g = original.log_density_gradient(x)
        b, h = mapped.log_density_gradient(z)
        np.testing.assert_allclose(h, rotation.T @ g, rtol=1e-10, atol=1e-9)
        diffs.append(a - b)
    np.testing.assert_allclose(diffs, diffs[0], rtol=0, atol=1e-9)


def four_chain(folder):
    import nutpie
    from nutpie import _lib
    from nutpie.compile_stan import CompiledStanModel

    compiled = CompiledStanModel(
        code=(folder / "posterior.stan").read_text(),
        library=_lib.StanLibrary(str(folder / "posterior_model.so")),
        dims={},
        _coords={},
        model_name="posterior",
        model=None,
        data=None,
    )

    def sample(data, seed):
        trace = nutpie.sample(
            compiled.with_data(seed=seed, **data),
            chains=4,
            cores=1,
            tune=750,
            draws=peers.N // 4,
            seed=seed,
            progress_bar=False,
            save_warmup=False,
            target_accept=0.8,
        )
        draws = np.asarray(trace.posterior["x"].values)
        if draws.shape != (4, peers.N // 4, data["d"]):
            raise ValueError(f"unexpected chain shape {draws.shape}")
        info = {"divergences": int(trace.sample_stats["diverging"].values.sum())}
        if "n_steps" in trace.sample_stats:
            info["sampling_steps"] = int(trace.sample_stats["n_steps"].values.sum())
        return draws.reshape(peers.N, data["d"]), info

    return sample


def one(folder, data, case, method, seed, adapters, ref):
    row = {
        "method": method,
        "case": case,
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
            row["draws_sha256"] = hashlib.sha256(
                np.asarray(draws, dtype="<f8").tobytes()
            ).hexdigest()
            row.update(
                reference.score(
                    draws @ np.asarray(data["rotation"]).T, data["noncentered"], ref
                )
            )
    except Exception as exc:  # noqa: BLE001 - record every failure
        row.update(status="failed", reason=repr(exc)[:600])
        row.setdefault("seconds", perf_counter() - start)
    return row


def summarize(rows):
    cases = [
        f"{label}_{mode}"
        for label, _ in rotations()
        for mode in ("centered", "noncentered")
    ]
    expected = set(itertools.product(cases, METHODS, DESIGN["seeds"]))
    index = {(r["case"], r["method"], r["seed"]): r for r in rows}
    if set(index) != expected or len(index) != len(rows):
        raise ValueError("incomplete or duplicate schedule")
    for r in rows:
        if r["status"] == "ok":
            if not r.get("draws_sha256") or r["accurate"] != all(
                r["errors"][k] <= v for k, v in reference.LIMITS.items()
            ):
                raise ValueError("inconsistent decision")
        elif r["accurate"]:
            raise ValueError("failure counted as accurate")

    def passed(r, t):
        return r["accurate"] and r["seconds"] <= t

    scores = {
        t: {
            m: {
                c: sum(passed(index[c, m, s], t) for s in DESIGN["seeds"])
                for c in cases
            }
            for m in METHODS
        }
        for t in DESIGN["deadlines"]
    }
    effects = {}
    for m in ("guided", "balanced"):
        lost = []
        same = []
        for c in cases[2:]:
            mode = c.split("_")[-1]
            for seed in DESIGN["seeds"]:
                row = index[c, m, seed]
                if passed(index["identity_" + mode, m, seed], 15) and not passed(
                    row, 15
                ):
                    lost.append([c, seed])
                if row.get("draws_sha256") and row["draws_sha256"] == index[
                    c, "quadratic", seed
                ].get("draws_sha256"):
                    same.append([c, seed])
        effects[m] = {
            "lost": lost,
            "same_as_quadratic": same,
            "fallback_priority": len(lost) >= 6 and len(same) >= 9,
        }
    return {"passes": scores, "effects": effects}


def run(base, out):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    original = base / "schools"
    folder = base / "rotation"
    for path in (original, folder):
        if sha(path / "posterior.stan") != sha(ROOT / path.name / "posterior.stan"):
            raise ValueError("model mismatch")
    worker = ROOT.parent / "target/cascade/release/numenomics-worker"
    files = [
        Path(__file__),
        ROOT / "peers.py",
        ROOT / "protocol.json",
        ROOT / "schools/reference.py",
        ROOT / "design.py",
        *(path / "posterior.stan" for path in (original, folder)),
        *(path / "posterior_model.so" for path in (original, folder)),
        folder / "posterior",
        ROOT.parent / "target/release/apin-broker",
        worker,
    ]

    def hashes():
        result = {str(p): sha(p) for p in files}
        worker_sha = sha(worker)
        for m in RUST:
            result[str(ROOT.parent / "target/cascade/release" / m)] = worker_sha
        return result

    frozen = hashes()
    ref = reference.reference()
    jobs = []
    for label, q in rotations():
        for i, mode in enumerate(("centered", "noncentered")):
            data = {
                "d": 10,
                "y": Y.tolist(),
                "sigma": SIGMA.tolist(),
                "noncentered": i,
                "rotation": q.tolist(),
            }
            check_change(original, folder, data, q)
            jobs.append((f"{label}_{mode}", data))
    out.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        (out / name).write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")

    save(
        "manifest.json",
        {
            "generation": GENERATION,
            "hardware": "cpu-1",
            "cpu": cpu,
            "cases": dict(jobs),
            "methods": METHODS,
            "seeds": DESIGN["seeds"],
            "limits": reference.LIMITS,
            "reference": ref,
            "source_sha256": frozen,
            "draws": peers.N,
            "evaluations": DESIGN["evaluations_cascade"],
            "deadlines": DESIGN["deadlines"],
            "warmup": peers.W,
            "nutpie_four": {
                "chains": 4,
                "warmup_per_chain": 750,
                "draws_per_chain": peers.N // 4,
            },
        },
    )
    adapters = {
        "nutpie": peers.prepare_nutpie(folder),
        "nutpie_four": four_chain(folder),
    }
    rows = []
    with (out / "records.jsonl").open("x") as stream:
        for i, (case, data) in enumerate(jobs):
            for j, seed in enumerate(DESIGN["seeds"]):
                offset = (i * len(DESIGN["seeds"]) + j) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    row = one(folder, data, case, method, seed, adapters, ref)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    rows.append(row)
                    print(
                        case,
                        seed,
                        method,
                        row["status"],
                        row["accurate"],
                        row.get("reason", ""),
                        flush=True,
                    )
    if hashes() != frozen:
        raise RuntimeError("artifacts changed")
    save(
        "summary.json",
        {
            **summarize(rows),
            "records_sha256": sha(out / "records.jsonl"),
            "manifest_sha256": sha(out / "manifest.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.base.resolve(), args.output)
