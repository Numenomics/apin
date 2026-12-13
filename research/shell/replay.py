"""Reconstruct retained states and paired control variates after timing."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from research import peers
from research.cross.review import require
from research.run import sha
from research.shell.run import BIN, NEW, WORKER, files

BURN = 32


def plan(pilot, seed, method):
    n, d = pilot.shape
    proc = subprocess.run(
        [WORKER, "shell-audit", method, str(seed), str(d)],
        input=pilot.astype("<f8").tobytes(),
        capture_output=True,
        timeout=15,
        check=True,
    )
    values = np.frombuffer(proc.stdout, dtype="<f8")
    slope, curvature = values[:2]
    mean = values[2 : 2 + d]
    end = 2 + d + d * d
    covariance = values[2 + d : end].reshape(d, d)
    stream = values[end:].reshape(n + BURN + 1, d + 2)
    require(np.isfinite(values).all(), "invalid replay")
    # Independent first and second moment checks. Curvature can only
    # change the regularized covariance by one positive rank-one term.
    np.testing.assert_allclose(mean, pilot.mean(axis=0), atol=1e-10)
    cov = np.cov(pilot.T)
    regular = cov + (np.trace(cov) / d * 0.001 + 1e-8) * np.eye(d)
    if method == "cloud":
        expected = 0.75**2 * regular + (1 - 0.75**2) * (n - 1) / n * cov
        np.testing.assert_allclose(covariance, expected, atol=1e-10)
    elif method == "affine":
        np.testing.assert_allclose(covariance, regular, atol=1e-10)
    else:
        inv = np.linalg.inv(np.linalg.cholesky(regular))
        eig = np.linalg.eigvalsh(inv @ (covariance - regular) @ inv.T)
        np.testing.assert_allclose(
            eig, np.r_[np.zeros(d - 1), 2 * curvature**2], atol=1e-8
        )
    return mean, covariance, slope, curvature, stream


def replay(stream, values):
    scores = values - stream[:, -2]
    require(
        np.isfinite(scores[0]) and (np.isfinite(scores) | np.isneginf(scores)).all(),
        "invalid scores",
    )
    current = 0
    kept = []
    for i in range(1, len(stream)):
        if stream[i, -1] < scores[i] - scores[current]:
            current = i
        if i > BURN:
            kept.append(current)
    return np.array(kept)


def correction(kept, proposals, mean, covariance, reference):
    truth = np.array([r["mean"] for r in reference["marginals"]])
    second = np.array([r["second"] for r in reference["marginals"]])
    variance = second - truth**2
    delta = kept - proposals
    second_delta = kept**2 - proposals**2
    qsecond = np.diag(covariance) + mean**2
    estimate = mean + delta.mean(axis=0)
    square = qsecond + second_delta.mean(axis=0)
    # Verify both equivalent forms, including repeats on rejection.
    np.testing.assert_allclose(
        estimate, kept.mean(axis=0) - (proposals.mean(axis=0) - mean), atol=1e-10
    )
    np.testing.assert_allclose(
        square,
        (kept**2).mean(axis=0) - ((proposals**2).mean(axis=0) - qsecond),
        atol=1e-10,
    )
    return {
        "corrected_mean": estimate.tolist(),
        "corrected_second": square.tolist(),
        "mean_sq_error": np.mean((estimate - truth) ** 2 / variance),
        "second_sq_error": np.mean(((square - second) / variance) ** 2),
        "max_correction_sd": np.max(abs(delta) / np.sqrt(variance)),
        "max_second_correction": np.max(abs(second_delta) / variance),
    }


def raw(out, row):
    path = out / row["file"]
    require(sha(path) == row["raw_sha256"], "draw hash mismatch")
    return np.load(path, allow_pickle=False)


def audit(folder, out):
    import bridgestan

    manifest = json.loads((out / "manifest.json").read_text())
    require(files(folder) == manifest["files"], "source drift")
    rows = [
        json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()
    ]
    index = {(r["case"], r["seed"], r["method"]): r for r in rows}
    with (out / "audit.jsonl").open("x") as f:
        for case, data in manifest["cases"].items():
            model = bridgestan.StanModel(
                str(folder / "posterior_model.so"), data=json.dumps(data)
            )
            rotation = np.array(data["rotation"])
            for seed in manifest["seeds"]:
                for method in NEW:
                    result = {
                        "case": case,
                        "seed": seed,
                        "method": method,
                        "status": "ok",
                        "calls": 0,
                    }
                    try:
                        base = index[case, seed, "pooled"]
                        row = index[case, seed, method]
                        require(
                            base["status"] == row["status"] == "ok",
                            "missing successful pair",
                        )
                        pilot = raw(out, base)
                        observed = raw(out, row)
                        mean, cov, g, c, stream = plan(pilot, seed, method)
                        require(
                            row["oracle"]["n_grad"] == base["oracle"]["n_grad"] == 19976
                            and row["oracle"]["n_density"] == len(stream) == 633,
                            "oracle accounting",
                        )
                        values = []
                        for x in stream[:, :-2]:
                            result["calls"] += 1
                            values.append(model.log_density(x))
                        indices = replay(stream, np.asarray(values))
                        require(
                            np.array_equal(stream[indices, :-2], observed),
                            "MH replay differs",
                        )
                        proposed = stream[-peers.N :, :-2]
                        accepted = indices == np.arange(BURN + 1, len(stream))
                        result.update(
                            slope=g,
                            curvature=c,
                            accepted=int(accepted.sum()),
                            longest_repeat=int(
                                np.unique(indices, return_counts=True)[1].max()
                            ),
                        )
                        if folder.name == "cross":
                            result.update(
                                correction(
                                    observed @ rotation.T,
                                    proposed @ rotation.T,
                                    rotation @ mean,
                                    rotation @ cov @ rotation.T,
                                    manifest["references"][case],
                                )
                            )
                    except Exception as exc:  # noqa: BLE001 - retain invalid pairs
                        result.update(status="failed", reason=repr(exc)[:1000])
                    print(json.dumps(result, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
