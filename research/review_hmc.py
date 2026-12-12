"""Recompute the standalone HMC comparison from both immutable archives."""

import argparse
import json
from pathlib import Path
from statistics import median

from research.design import DESIGN
from research.hmc import CHAINS, summarize
from research.rotation.run import METHODS, rotations
from research.run import sha
from research.schools.reference import LIMITS
from research.tails.study import SCATTER
from research.transfer import CASES


def read(folder):
    summary = json.loads((folder / "summary.json").read_text())
    for name, file in (("records", "records.jsonl"), ("manifest", "manifest.json")):
        if sha(folder / file) != summary[name + "_sha256"]:
            raise ValueError(f"{folder} has changed")
    rows = [
        json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()
    ]
    return rows, summary, json.loads((folder / "manifest.json").read_text())


def verify(previous, current, panel):
    controls, _, _ = read(previous / panel)
    rows, summary, manifest = read(current / panel)
    for name in ("manifest.json", "records.jsonl", "summary.json"):
        if (
            sha(previous / panel / name)
            != manifest["source_sha256"][f"/content/results11/{panel}/{name}"]
        ):
            raise ValueError("unmatched control files")
    rotation = panel == "rotation"
    cases = (
        [
            f"{label}_{mode}"
            for label, _ in rotations()
            for mode in ("centered", "noncentered")
        ]
        if rotation
        else list(CASES)
    )
    methods = tuple(CHAINS) if rotation else (*CHAINS, "quadratic")
    if (
        manifest["cases"] != cases
        or set(manifest["methods"]) != set(methods)
        or manifest["seeds"] != DESIGN["seeds"]
    ):
        raise ValueError("unexpected study design")
    if {r["method"] for r in controls} != set(METHODS if rotation else SCATTER.methods):
        raise ValueError("missing comparator")
    for r in controls + rows:
        if r["status"] != "ok":
            continue
        if rotation:
            if r["accurate"] != all(r["errors"][k] <= v for k, v in LIMITS.items()):
                raise ValueError("incorrect schools decision")
        elif r["worst"] != {k: max(v.values()) for k, v in r["errors"].items()}:
            raise ValueError("incorrect projection maximum")
    recomputed = summarize(rows, controls, cases, methods, panel)
    if any(summary[k] != value for k, value in recomputed.items()):
        raise ValueError("incorrect summary")
    return rows, summary


def assess(rotation, transfer):
    blocks = []
    for panel in (rotation, transfer):
        if not all(panel["scalar_matches"].values()):
            blocks.append("scalar replay")
    schools = rotation["passes"]
    fits = transfer["completed"]
    selected = [
        c
        for c in schools["pooled"]
        if c.startswith("rotation_") and c.endswith("_noncentered")
    ]
    gain = sum(
        schools["pooled"][c]["15"] - schools["quadratic"][c]["15"] for c in selected
    )
    if gain < 4:
        blocks.append("fewer than four net rotated noncentered gains")
    if any(
        x["failures"] for panel in (schools, fits) for x in panel["pooled"].values()
    ):
        blocks.append("execution failure")
    for case in CASES:
        candidate = fits["pooled"][case]
        baseline = fits["nutpie"][case]
        if candidate["15"] != len(DESIGN["seeds"]) or baseline["failures"]:
            blocks.append(case + " incomplete comparison")
            continue
        for metric in ("mean", "spread", "lower", "upper"):
            if candidate["medians"][metric] > 2 * baseline["medians"][metric]:
                blocks.append(case + " " + metric + " exceeds twice nutpie")
    return {"rotated_noncentered_net_gain": gain, "pooled_blockers": blocks}


def movement(rows):
    by_method = {}
    for m in CHAINS:
        group = [
            r
            for r in rows
            if r["method"] == m and r["status"] == "ok" and not r["scalar"]
        ]
        moves = [k for r in group for k in r["moves_per_chain"]]
        by_method[m] = {
            "chains": len(moves),
            "zero_moves": moves.count(0),
            "median_moves": median(moves) if moves else None,
            "runs_with_frozen_chain": sum(0 in r["moves_per_chain"] for r in group),
        }
    return by_method


def review(previous, current):
    rows, rotation = verify(previous, current, "rotation")
    extra, transfer = verify(previous, current, "transfer")
    diagnostics = {
        mode: movement([r for r in rows if r["case"].endswith("_" + mode)])
        for mode in ("centered", "noncentered")
    }
    diagnostics.update(
        {c: movement([r for r in extra if r["case"] == c]) for c in CASES}
    )
    return {**assess(rotation, transfer), "descriptive_movement": diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    print(json.dumps(review(**vars(parser.parse_args())), indent=2, allow_nan=False))
