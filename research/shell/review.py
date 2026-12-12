"""Recompute both gates on every scheduled seed. No pooling across instances."""

import json
import sys
from pathlib import Path

import numpy as np

from research.cross import reference as ref
from research.cross import run as cross
from research.cross.review import require, summarize
from research.design import DESIGN
from research.run import sha
from research.shell.replay import raw
from research.shell.run import FRONTIER, METHODS, NEW
from research.slices import run as slices


def index(path, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {(r["case"], r["seed"], r["method"]): r for r in rows}
    require(
        len(rows) == len(result) and result.keys() == expected,
        f"missing or duplicate rows in {path}",
    )
    return result


def compare(rows, audits):
    if any(r["status"] != "ok" for r in rows + audits):
        return {"complete": False}
    result = {
        "complete": True,
        "median_acceptance": float(np.median([a["accepted"] / 600 for a in audits])),
        "max_repeats": max(a["longest_repeat"] for a in audits),
        "max_correction_sd": max(a["max_correction_sd"] for a in audits),
        "max_second_correction": max(a["max_second_correction"] for a in audits),
    }
    # Resample whole seed pairs. This interval is descriptive at n=8.
    idx = np.random.default_rng(17017).integers(len(rows), size=(10000, len(rows)))
    for key in ("mean_sq_error", "second_sq_error"):
        before = np.array([r["errors"][key] for r in rows])
        after = np.array([a[key] for a in audits])
        delta = after - before
        result[key] = {
            "raw": before.mean(),
            "corrected": after.mean(),
            "paired_difference_95": np.quantile(
                delta[idx].mean(axis=1), [0.025, 0.975]
            ).tolist(),
            "improved_seeds": int(np.sum(delta < 0)),
        }
    return result


def cross_gate(summary, controls):
    candidate = summary["shell"]
    exploration = []
    estimator = []
    if candidate["deadlines"]["15"] != len(ref.SEEDS):
        exploration.append("missing by deadline")
        estimator.append("missing by deadline")
    if not controls["shell"]["complete"]:
        exploration.append("missing replay")
        estimator.append("missing replay")
    else:
        for name, factor in [("mean_sq_error", 0.8), ("second_sq_error", 1.0)]:
            error = controls["shell"][name]
            if error["corrected"] > factor * error["raw"]:
                estimator.append(name)
    for m in ("pooled", "affine"):
        for key in ("w1", "lower", "upper"):
            a, b = float(candidate[key]), float(summary[m][key])
            if a > b or (key == "w1" and a == b):
                exploration.append(f"{key} vs {m}")
    return {"exploration": exploration, "estimator": estimator}


def passes(rows, budget):
    return {
        r["seed"]
        for r in rows
        if r["status"] == "ok" and r["accurate"] and r["seconds"] <= budget
    }


def review_panel(out):
    manifest = json.loads((out / "manifest.json").read_text())
    seal = json.loads((out / "seal.json").read_text())
    for name in ("manifest.json", "records.jsonl"):
        require(sha(out / name) == seal[name], "broken seal")
    is_cross = out.name == "cross"
    cases, seeds = (dict(ref.jobs()), list(ref.SEEDS)) if is_cross else slices.jobs()
    require(
        manifest["cases"] == cases
        and manifest["seeds"] == seeds
        and manifest["methods"] == list(METHODS),
        "design",
    )
    require(manifest["draws"] == 600 and manifest["deadlines"] == [1, 5, 15], "budgets")

    def expected(methods):
        return {(c, s, m) for c in cases for s in seeds for m in methods}

    rows = index(out / "records.jsonl", expected(METHODS))
    audits = index(out / "audit.jsonl", expected(NEW))
    results = {}
    for case, data in cases.items():
        by_method = {m: [rows[case, s, m] for s in seeds] for m in METHODS}
        checked = {m: [audits[case, s, m] for s in seeds] for m in NEW}
        for m, block in by_method.items():
            for r in block:
                require(0 <= r["seconds"] < np.inf, "clock")
                if "file" in r:
                    require(r["file"] == f"{case}-{r['seed']}-{m}.npy", "draw path")
                    x = raw(out, r)
                if r["status"] != "ok":
                    continue
                require("file" in r, "missing sample")
                scorer = cross.score if is_cross else slices.physical_scores
                metrics = scorer(x, data, manifest["references"][case])
                if not is_cross:
                    require(
                        r["accurate"] == metrics["accurate"], "inconsistent school pass"
                    )
                for key, val in metrics["errors"].items():
                    np.testing.assert_allclose(
                        r["errors"][key], val, atol=1e-11, rtol=1e-11
                    )
        if is_cross:
            summary = {m: summarize(block) for m, block in by_method.items()}
            controls = {m: compare(by_method[m], checked[m]) for m in NEW}
            results[case] = {
                "methods": summary,
                "control": controls,
                **cross_gate(summary, controls),
            }
        else:
            results[case] = {
                "attempts": len(seeds),
                "completed": {
                    m: sum(r["status"] == "ok" for r in block)
                    for m, block in by_method.items()
                },
                "passes": {
                    str(t): {m: len(passes(block, t)) for m, block in by_method.items()}
                    for t in DESIGN["deadlines"]
                },
                "lost": {
                    str(t): sorted(
                        passes(by_method["oblique"], t) - passes(by_method["shell"], t)
                    )
                    for t in DESIGN["deadlines"]
                },
                "replay_failures": {
                    m: [a["seed"] for a in aa if a["status"] != "ok"]
                    for m, aa in checked.items()
                },
            }
    return results


def public(out):
    info = json.loads((out / "scores.json").read_text())
    for file, h in info["hashes"].items():
        require(sha(out / file) == h, "public draw digest")
    require(set(info["arms"]) == set(FRONTIER), "public arms")
    keys = {(c, r) for c, r, _, _ in info["order"]}
    require(
        len(keys) == 18 and len(info["order"]) == 18 * len(FRONTIER), "public schedule"
    )
    result = {}
    for budget in ("b_fast", "b_std", "b_high"):
        success = {}
        for m, arm in info["arms"].items():
            runs = arm["runs"]
            require(
                len(runs) == 18 and {(r["case"], r["rep"]) for r in runs} == keys,
                "public pairing",
            )
            success[m] = {(r["case"], r["rep"]) for r in runs if r["standard"][budget]}
        result[budget] = {
            "passes": {m: len(s) for m, s in success.items()},
            "lost": sorted(success["robust"] - success["shell"]),
            "gained": sorted(success["shell"] - success["robust"]),
        }
    return result


def review(out):
    cross_report = review_panel(out / "cross")
    school = review_panel(out / "slices")
    frontier = public(out / "frontier")
    return {
        "exploration_blocked": any(r["exploration"] for r in cross_report.values()),
        "estimator_blocked": any(r["estimator"] for r in cross_report.values()),
        "regressions": any(any(r["lost"].values()) for r in school.values())
        or any(r["lost"] for r in frontier.values()),
        "cross": cross_report,
        "slices": school,
        "frontier": frontier,
    }


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), indent=2, allow_nan=False))
