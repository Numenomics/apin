"""Recompute the evidence in a study before considering another research round."""

import argparse
import json
from pathlib import Path
from statistics import median

from research.design import DESIGN, ROOT
from research.run import paired, sha, summarize


def review(directory):
    manifest, records, summary = [
        directory / f for f in ("manifest.json", "records.jsonl", "summary.json")
    ]
    report = json.loads(manifest.read_text())
    output = json.loads(summary.read_text())
    if (
        sha(manifest) != output["manifest_sha256"]
        or sha(records) != output["records_sha256"]
    ):
        raise ValueError("study hashes do not match")
    if report["design"] != DESIGN or report["hardware"] != DESIGN["hardware"]:
        raise ValueError("protocol mismatch")
    for filename in (
        "design.py",
        "run.py",
        "peers.py",
        "protocol.json",
        "posterior.stan",
    ):
        if sha(ROOT / filename) != report["source_sha256"][filename]:
            raise ValueError(f"{filename} differs from measured revision")
    split = report["split"]
    if split not in ("development", "validation", "holdout"):
        raise ValueError("unknown split")
    cases = list(DESIGN["cases"])
    if split != "development":
        cases = [
            c for c in cases if "funnel" not in c and c != "eight_schools_fixed_tau"
        ]
    if cases != report["cases"]:
        raise ValueError("missing cases")
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    totals = summarize(rows, cases)
    comparisons = [
        paired(rows, m, "refresh", d)
        for m in ("v03", "quadratic")
        for d in DESIGN["deadlines"]
    ]
    # Pairs are tuples in memory and arrays after writing the JSON report.
    if (
        totals != output["summary"]
        or json.loads(json.dumps(comparisons)) != output["paired"]
    ):
        raise ValueError("published summary does not reproduce")
    if any(r["status"] == "ok" and not r.get("draws_sha256") for r in rows):
        raise ValueError("missing draw digest")
    controls = {p["seconds"]: p for p in comparisons if p["base"] == "quadratic"}
    # Require evidence of reduced broker work under matched accuracy. Failures
    # remain in reliability totals. Never use successful-only times for selection.
    costs = {}
    for c in cases:
        for m in ("refresh", "quadratic"):
            group = [r for r in rows if r["case"] == c and r["method"] == m]
            if all(r["accurate"] for r in group):
                costs.setdefault(c, {})[m] = median(
                    r["oracle"]["n_grad"] + r["oracle"]["n_density"] for r in group
                )
    cheaper = [
        c for c, p in costs.items() if len(p) == 2 and p["refresh"] < p["quadratic"]
    ]
    failures = [
        (r["method"], r["case"], r["seed"]) for r in rows if r["status"] != "ok"
    ]
    if any(m != "v03" for m, _, _ in failures):
        decision = "investigate failures"
    elif any(p["lost"] for p in controls.values()):
        decision = "reject regression"
    elif cheaper or any(p["gained"] for p in controls.values()):
        decision = {
            "development": "request independent validation",
            "validation": "review for frozen holdout",
            "holdout": "review evidence",
        }[split]
    else:
        decision = "record no gain"
    return {
        "split": split,
        "decision": decision,
        "fewer_calls_same_passes": cheaper,
        "all_seed_median_calls": costs,
        "failures": failures,
        "paired": comparisons,
        "by_deadline": {
            d: {m: r["pass"] for m, r in summary.items()}
            for d, summary in totals.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(review(parser.parse_args().directory), indent=2))
