"""Replay a pilot outside the benchmark and score its frozen radial proposal."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from research.design import DESIGN
from research.run import sha
from research.tails import reference
from research.tails.study import LOCAL, SEARCH

PROBES = 1024


def replay(binary, method, seed, model, data, x, lp):
    # The Rust example receives only oracle replies until the radial fit is
    # frozen. Scores on the independent probes never enter a fitting decision.
    cmd = [binary, str(data["d"]), str(seed), method, str(len(x))]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as worker:
        calls = 0
        result = {"components": 0}
        try:
            for line in worker.stdout:
                op, *values = line.split()
                if op in ("grad", "lp"):
                    calls += 1
                    if (
                        calls
                        > DESIGN["evaluations_cascade"]
                        - 4 * DESIGN["draws"]
                        - 258
                        - data["d"]
                    ):
                        raise RuntimeError("pilot exceeded reserved budget")
                    point = np.asarray(values, dtype=float)
                    if op == "grad":
                        value, gradient = model.log_density_gradient(point)
                        print(value, *gradient.tolist(), file=worker.stdin, flush=True)
                    else:
                        print(model.log_density(point), file=worker.stdin, flush=True)
                elif op == "probe":
                    result["components"] = int(values[0])
                    scores = []
                    for point in x:
                        print(*point.tolist(), file=worker.stdin, flush=True)
                        tag, value = worker.stdout.readline().split()
                        if tag != "score":
                            raise ValueError("unexpected probe reply")
                        scores.append(float(value))
                    diff = lp - np.array(scores)
                    lo, hi = np.quantile(diff, [0.05, 0.95])
                    result.update(
                        log_weight_90_span=float(hi - lo),
                        log_weight_range=float(np.ptp(diff)),
                    )
                elif op == "accepted":
                    result.update(accepted=values == ["true"], pilot_calls=calls)
                    break
                else:
                    raise ValueError("unknown audit command")
            if worker.wait(timeout=10) != 0 or "accepted" not in result:
                raise RuntimeError("incomplete audit")
        finally:
            if worker.poll() is None:
                worker.kill()
    return result


def run(folder, binary, output, private=None, validation=None, study=LOCAL):
    if (private is None) != (validation is None):
        raise ValueError(
            "use both the evaluator seed and a completed validation directory"
        )
    generation = study.generation
    if private is not None:
        manifest = json.loads((validation / "manifest.json").read_text())
        summary = json.loads((validation / "summary.json").read_text())
        if (
            manifest["split"] != "validation"
            or tuple(manifest["methods"]) != ("iid",) + study.methods
            or sha(Path(__file__).with_name("study.py"))
            != manifest["source_sha256"]["research/tails/study.py"]
            or sha(validation / "manifest.json") != summary["manifest_sha256"]
            or sha(validation / "records.jsonl") != summary["records_sha256"]
            or sha(private) != manifest["reference"]["generation_sha256"]
            or sha(folder / "posterior_model.so")
            != manifest["source_sha256"]["posterior_model.so"]
            or sha(Path(reference.__file__))
            != manifest["source_sha256"]["research/tails/reference.py"]
        ):
            raise ValueError("validation artifacts do not match")
        generation = int(private.read_text())
    if sha(folder / "posterior.stan") != sha(
        Path(__file__).with_name("posterior.stan")
    ):
        raise ValueError("unexpected model")
    files = [
        Path(__file__),
        Path(reference.__file__),
        Path(__file__).with_name("study.py"),
        binary,
        folder / "posterior_model.so",
        folder / "posterior.stan",
    ]
    hashes = {p.name: sha(p) for p in files}
    rows = []
    for i, (name, data) in enumerate(study.cases(generation)):
        model = reference.check_oracle(folder, data)
        x = reference.independent(data, 370001 + i, PROBES)
        _, lp, _ = reference.components(data, x)
        for seed in DESIGN["seeds"]:
            for method in study.rust[study.rust.index(study.parent) :]:
                row = {"case": name, "seed": seed, "method": method}
                try:
                    row.update(replay(binary, method, seed, model, data, x, lp))
                except Exception as exc:  # noqa: BLE001 - preserve incomplete diagnostics
                    row.update(error=repr(exc)[:500])
                print(row, flush=True)
                rows.append(row)
    if hashes != {p.name: sha(p) for p in files}:
        raise RuntimeError("changed artifacts")
    with output.open("x") as stream:
        json.dump(
            {
                "sha256": hashes,
                "probes": PROBES,
                "records": rows,
                "split": "validation" if private else "development",
                "generation_sha256": hashlib.sha256(
                    str(generation).encode()
                ).hexdigest(),
            },
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--private-seed", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    run(
        args.folder.resolve(),
        args.binary.resolve(),
        args.output,
        args.private_seed,
        args.validation,
        SEARCH if args.search else LOCAL,
    )
