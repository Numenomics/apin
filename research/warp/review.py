"""Recompute the development scores and enumerate every blocked comparison."""

import json
import sys
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

from harness import reference
from research import transfer
from research.cross import reference as ref
from research.cross import run as cross
from research.cross.review import require, summarize
from research.design import DESIGN
from research.run import sha
from research.shell.replay import raw
from research.shell.review import index, passes
from research.slices import run as slices
from research.warp.run import FRONTIER, HMC, METHODS, constrain


def cross_gate(summary):
    failed = []
    for parent in ("pooled", "linear"):
        for key in ("w1", "lower", "upper"):
            a, b = (float(summary[m][key]) for m in ("warp", parent))
            if a > b or (key == "w1" and a == b):
                failed.append(f"{key} vs {parent}")
    return failed


def transfer_draws(folder, row, model):
    def load(key):
        name = f"{row['case']}-{row['seed']}-{row['method']}-{key}.npy"
        require(
            row[key] == name and sha(folder / name) == row[key + "_sha256"],
            "transfer digest",
        )
        return np.load(folder / name, allow_pickle=False)

    if "latent" in row:
        latent = load("latent")
    physical = load("physical") if "physical" in row else None
    if row["status"] == "ok":
        require(physical is not None, "missing constrained draws")
        if row["method"] in FRONTIER:
            require("latent" in row, "missing broker draws")
            np.testing.assert_array_equal(constrain(model, latent), physical)
    return physical


def verify_row(out, row, case, data, refs, model):
    require(0 <= row["seconds"] < np.inf, "clock")
    if out.name == "transfer":
        x = transfer_draws(out, row, model)
        if row["status"] != "ok":
            return
        errors = transfer.errors(refs, x)
        for key, values in errors.items():
            require(row["errors"][key].keys() == values.keys(), "projection names")
            np.testing.assert_allclose(
                [row["errors"][key][k] for k in values],
                list(values.values()),
                atol=1e-11,
                rtol=1e-11,
            )
        values = {k: max(v.values()) for k, v in errors.items()}
        saved = row["worst"]
    else:
        if "file" in row:
            require(
                row["file"] == f"{case}-{row['seed']}-{row['method']}.npy",
                "unexpected file",
            )
            x = raw(out, row)
        if row["status"] != "ok":
            return
        require("file" in row, "missing sample")
        score = cross.score if out.name == "cross" else slices.physical_scores
        metrics = score(x, data, refs)
        if out.name == "slices":
            require(row["accurate"] == metrics["accurate"], "inconsistent school pass")
        values = metrics["errors"]
        saved = row["errors"]
    for k, v in values.items():
        np.testing.assert_allclose(saved[k], v, atol=1e-11, rtol=1e-11)
    if row["method"] in HMC:
        oracle = row["oracle"]
        require(
            oracle["n_grad"] == 19976
            and oracle["n_density"] == 0
            and oracle["batch_calls"] == 2497,
            "gradient budget",
        )


def transfer_summary(rows):
    result = {}
    for key in ("mean", "spread", "lower", "upper"):
        score = median(
            r["worst"][key] if r["status"] == "ok" else float("inf") for r in rows
        )
        result[key] = score if np.isfinite(score) else "Infinity"
    return result


def compare(panel, groups):
    methods = {}
    for m, block in groups.items():
        ok = [r for r in block if r["status"] == "ok"]
        stats = {
            "failures": [r["seed"] for r in block if r["status"] != "ok"],
            "median_seconds_all_attempts": median(r["seconds"] for r in block),
            "on_time": {
                str(t): sum(r["seconds"] <= t for r in ok) for t in DESIGN["deadlines"]
            },
            "reported_divergences": sum(r["divergences"] for r in ok)
            if ok and all("divergences" in r for r in ok)
            else None,
        }
        if panel == "cross":
            stats.update(summarize(block))
        elif panel == "slices":
            stats["passes"] = {
                str(t): sorted(passes(block, t)) for t in DESIGN["deadlines"]
            }
        else:
            stats.update(transfer_summary(block))
        methods[m] = stats
    result = {"methods": methods, "blocked": []}
    for m in HMC:
        if methods[m]["on_time"]["15"] != len(groups[m]):
            result["blocked"].append(f"{m} failed or late")
    if panel == "cross":
        result["blocked"].extend(cross_gate(methods))

        def error(r):
            return r["errors"]["w1"] if r["status"] == "ok" else float("inf")

        result["lower_w1_pairs"] = {
            m: sum(
                error(a) < error(b) for a, b in zip(groups["warp"], block, strict=True)
            )
            for m, block in groups.items()
            if m != "warp"
        }
    elif panel == "slices":
        candidate = passes(groups["warp"], 15)
        result["lost"] = {
            m: sorted(passes(groups[m], 15) - candidate) for m in ("pooled", "oblique")
        }
        result["gained"] = sorted(candidate - passes(groups["pooled"], 15))
        if result["lost"]["pooled"]:
            result["blocked"].append("lost pooled pass")
    else:
        for key in ("mean", "spread", "lower", "upper"):
            if float(methods["warp"][key]) > float(methods["pooled"][key]):
                result["blocked"].append(key)
    return result


def review_panel(out, base):
    manifest = json.loads((out / "manifest.json").read_text())
    seal = json.loads((out / "seal.json").read_text())
    for name in ("manifest.json", "records.jsonl"):
        require(sha(out / name) == seal[name], "broken seal")
    require(
        manifest["panel"] == out.name and manifest["methods"] == list(METHODS), "design"
    )
    require(
        manifest["draws"] == 600
        and manifest["deadlines"] == [1, 5, 15]
        and manifest["evaluations"] == 100000,
        "budgets",
    )
    if out.name == "transfer":
        import bridgestan

        cases = dict(transfer.inputs(base))
        seeds = DESIGN["seeds"]
        require(manifest["cases"] == list(cases), "transfer cases")
    else:
        cases, seeds = (
            (dict(ref.jobs()), list(ref.SEEDS))
            if out.name == "cross"
            else slices.jobs()
        )
        require(manifest["cases"] == cases, "cases")
    require(manifest["seeds"] == seeds, "seed set")
    rows = index(out / "records.jsonl", set(product(cases, seeds, METHODS)))
    result = {}
    for case, data in cases.items():
        model = None
        if out.name == "transfer":
            for f in (data, reference.path(case), base / case / "posterior_model.so"):
                require(sha(f) == manifest["files"][str(f)], "transfer input drift")
            model = bridgestan.StanModel(
                str(base / case / "posterior_model.so"), data=data.read_text()
            )
            refs = reference.load(case)
        else:
            refs = manifest["references"][case]
        groups = {m: [rows[case, s, m] for s in seeds] for m in METHODS}
        for block in groups.values():
            for row in block:
                verify_row(out, row, case, data, refs, model)
        result[case] = compare(out.name, groups)
    return result


def review(root, base):
    panels = {p: review_panel(root / p, base) for p in ("cross", "slices", "transfer")}
    frontier = json.loads((root / "frontier/review.json").read_text())
    gain = any(
        r["gained"]
        for case, r in panels["slices"].items()
        if case.endswith(("_centered", "_historical")) or case == "two_scales"
    )
    return {
        "development_blocked": not gain
        or any(r["blocked"] for panel in panels.values() for r in panel.values()),
        "centered_or_two_scale_gain": gain,
        "specialist_losses": any(
            r["lost"]["oblique"] for r in panels["slices"].values()
        )
        or any(r["lost"] for r in frontier.values()),
        **panels,
        "frontier": frontier,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            review(Path(sys.argv[1]), Path(sys.argv[2])), allow_nan=False, indent=2
        )
    )
