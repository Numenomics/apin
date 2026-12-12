"""Recompute the preregistered checks for a local-tails experiment directory."""

import argparse
import json
from pathlib import Path

from contenders_cascade.trial import paired_standard
from research.design import DESIGN, ROOT
from research.run import sha
from research.tails import reference
from research.tails.run import schools, summarize
from research.tails.study import LOCAL, ROBUST, SCATTER, SEARCH


def read_study(folder, panel, split, study):
    manifest = json.loads((folder / "manifest.json").read_text())
    records = folder / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    names = (
        [name for name, _ in study.cases(study.generation)]
        if panel == "tails"
        else ["centered", "noncentered"]
    )
    methods = ("iid",) + study.methods if panel == "tails" else study.methods
    limits = reference.LIMITS if panel == "tails" else schools.LIMITS
    expected = {
        "panel": panel,
        "split": split,
        "cases": names,
        "methods": list(methods),
        "limits": limits,
        "hardware": "cpu-1",
        "seeds": DESIGN["seeds"],
        "deadlines": DESIGN["deadlines"],
        "draws": DESIGN["draws"],
        "warmup": DESIGN["warmup"],
        "evaluations": DESIGN["evaluations_cascade"],
    }
    if any(manifest[k] != v for k, v in expected.items()):
        raise ValueError(f"{folder} has an unexpected design")
    hashes = manifest["source_sha256"]
    if hashes["posterior.stan"] != sha(ROOT / panel / "posterior.stan"):
        raise ValueError("model mismatch")
    for item in (
        "tails/run.py",
        "tails/reference.py",
        "tails/study.py",
        "schools/reference.py",
        "peers.py",
        "run.py",
        "design.py",
        "protocol.json",
    ):
        if hashes["research/" + item] != sha(ROOT / item):
            raise ValueError(f"source mismatch for {item}")
    summary = summarize(rows, names, methods, limits, study)
    summary.update(
        manifest_sha256=sha(folder / "manifest.json"), records_sha256=sha(records)
    )
    if json.loads(json.dumps(summary)) != json.loads(
        (folder / "summary.json").read_text()
    ):
        raise ValueError(f"{folder} summary does not match records")
    if any(r["status"] == "ok" and not r.get("draws_sha256") for r in rows):
        raise ValueError("missing draw digest")
    return manifest, rows, summary


def issues(panel, rows, pairs, study=LOCAL):
    reasons = []
    matched = [
        p
        for p in pairs
        if p["base"] == study.parent and p["candidate"] == study.candidate
    ]
    if sorted(p["seconds"] for p in matched) != DESIGN["deadlines"]:
        raise ValueError("incomplete deadline comparisons")
    if any(p["lost"] for p in matched):
        reasons.append(f"{panel} lost a parent pass")
    if panel == "tails" and study not in (SCATTER, ROBUST):
        final = next(p for p in matched if p["seconds"] == max(DESIGN["deadlines"]))
        if study == SEARCH:
            if not any(not name.startswith("single_") for name, _ in final["gained"]):
                reasons.append("no new separated mixture pass")

            def passes(method):
                return sum(
                    r["accurate"] and r["seconds"] <= final["seconds"]
                    for r in rows
                    if r["method"] == method and not r["case"].startswith("single_")
                )

            if passes(study.candidate) <= passes("random_ray"):
                reasons.append("no separated mixture advantage over random rays")
        elif not any(name.startswith("different_") for name, _ in final["gained"]):
            reasons.append("no gain on different tails at the final deadline")
    if any(r["method"] == "iid" and not r["accurate"] for r in rows):
        reasons.append("direct reference requires investigation")
    if any(r["method"] == study.candidate and r["status"] != "ok" for r in rows):
        reasons.append(f"{panel} candidate execution failure")
    return reasons


def review(directory, validation=False):
    front = json.loads((directory / "frontier.json").read_text())
    study = next(
        (s for s in (SEARCH, SCATTER, ROBUST, LOCAL) if tuple(front["arms"]) == s.rust),
        LOCAL,
    )
    if (front["kind"], front["hardware"], front["suite"], front["split"]) != (
        "local-development",
        "cpu-1",
        "frontier",
        "public",
    ) or tuple(front["arms"]) != study.rust:
        raise ValueError("unexpected Frontier panel")
    if any(a["n_replicates"] != 3 for a in front["arms"].values()):
        raise ValueError("unexpected replicate count")
    pairs = paired_standard(front["arms"])
    if json.loads(json.dumps(pairs)) != front["paired_standard"]:
        raise ValueError("Frontier pairs do not reproduce")
    problems = issues(
        "frontier",
        [dict(r, method=m) for m, a in front["arms"].items() for r in a["runs"]],
        pairs,
        study,
    )
    reports = {}
    for label, panel in [("development", "tails"), ("schools", "schools")] + (
        [("validation", "tails")] if validation else []
    ):
        split = "validation" if label == "validation" else "development"
        manifest, rows, summary = read_study(directory / label, panel, split, study)
        hashes = manifest["source_sha256"]
        if (
            any(
                front["sha256"][m] != hashes["target/cascade/release/" + m]
                for m in study.rust
            )
            or front["sha256"]["broker"] != hashes["target/release/apin-broker"]
        ):
            raise ValueError("worker or broker changed")
        if label == "development":
            original = manifest
        elif label == "validation" and (
            hashes != original["source_sha256"]
            or manifest["reference"] == original["reference"]
        ):
            raise ValueError(
                "validation must freeze the artifacts and change the instances"
            )
        problems.extend(
            f"{label} / {s}" for s in issues(panel, rows, summary["paired"], study)
        )
        reports[label] = {
            d: {m: sum(counts.values()) for m, counts in by_method.items()}
            for d, by_method in summary["passes"].items()
        }
    if study in (SCATTER, ROBUST):
        from research.tails.scatter import repeated_review

        for split in ["public", "validation"] if validation else ["public"]:
            report, failures = repeated_review(directory, front, split, study)
            reports["student_" + split] = report
            problems.extend(f"{split} / {s}" for s in failures)
    return {"passes": reports, "blockers": problems, "validation_checked": validation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    print(json.dumps(review(args.directory, args.validation), indent=2))
