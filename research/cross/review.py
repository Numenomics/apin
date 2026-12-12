"""Recompute the paired development report from the archived draws."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

from research.cross import reference as ref
from research.cross.run import METHODS, score
from research.design import DESIGN
from research.run import sha


def require(ok, label):
    if not ok:
        raise ValueError(label)


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    result = {
        "attempts": len(rows),
        "completed": len(ok),
        "deadlines": {
            str(t): sum(r["seconds"] <= t for r in ok) for t in DESIGN["deadlines"]
        },
        "divergences": sum(r["divergences"] for r in ok)
        if ok and all("divergences" in r for r in ok)
        else None,
    }
    for key in ("w1", "lower", "upper", "cross", "mean_sq_error", "second_sq_error"):
        values = [
            r["errors"][key] if r["status"] == "ok" else float("inf") for r in rows
        ]
        m = median(values)
        result[key] = m if np.isfinite(m) else "Infinity"
    return result


def compare(rows):
    paired = []
    for seed in ref.SEEDS:
        a, b = (rows[(seed, m)] for m in ("pooled", "oblique"))
        row = {"seed": seed, "identical": None}
        if a["status"] == b["status"] == "ok":
            row.update(
                identical=a["raw_sha256"] == b["raw_sha256"],
                extra_gradients=b["oracle"]["n_grad"] - a["oracle"]["n_grad"],
                extra_densities=b["oracle"]["n_density"] - a["oracle"]["n_density"],
            )
        paired.append(row)
    return paired


def review(out):
    manifest = json.loads((out / "manifest.json").read_text())
    require(
        manifest["methods"] == list(METHODS) and manifest["seeds"] == list(ref.SEEDS),
        "design",
    )
    require(
        manifest["deadlines"] == DESIGN["deadlines"]
        and manifest["draws"] == DESIGN["draws"],
        "budget",
    )
    require(manifest["cases"] == dict(ref.jobs()), "instances")
    saved = out / "references.json"
    hashes = [v for k, v in manifest["files"].items() if k.endswith("/references.json")]
    require(hashes == [sha(saved)], "reference hash")
    refs = json.loads(saved.read_text())["families"]
    records = [
        json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()
    ]
    result = {}
    for case, data in manifest["cases"].items():
        family = refs[case.split("_")[0]]
        block = [r for r in records if r["case"] == case]
        rows = {(r["seed"], r["method"]): r for r in block}
        require(len(block) == len(rows) == len(ref.SEEDS) * len(METHODS), case)
        for r in block:
            require(np.isfinite(r["seconds"]) and r["seconds"] >= 0, "clock")
            if r["status"] != "ok" and "file" not in r:
                continue
            path = out / f"{case}-{r['seed']}-{r['method']}.npy"
            require(path.name == r["file"] and sha(path) == r["raw_sha256"], path.name)
            if r["status"] == "ok":
                rebuilt = score(np.load(path, allow_pickle=False), data, family)
                for k, v in rebuilt.items():
                    if isinstance(v, dict):
                        for key, vals in v.items():
                            np.testing.assert_allclose(
                                vals, r[k][key], atol=1e-12, rtol=1e-12
                            )
                    else:
                        np.testing.assert_allclose(v, r[k], atol=1e-12, rtol=1e-12)
        result[case] = {
            "methods": {
                m: summarize([rows[(s, m)] for s in ref.SEEDS]) for m in METHODS
            },
            "ablation": compare(rows),
        }
    require(
        len(records) == len(result) * len(ref.SEEDS) * len(METHODS), "extra records"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), indent=2, allow_nan=False))
