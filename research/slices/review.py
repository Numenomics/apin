"""Audit all pairs for experiment 014. No deployment decision."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median

from research.design import DESIGN
from research.run import sha
from research.schools.reference import LIMITS
from research.slices.run import METHODS, RUST, jobs
from research.transfer import CASES


def read(folder):
    seal = json.loads((folder / "seal.json").read_text())
    for name in ("manifest.json", "records.jsonl"):
        if sha(folder / name) != seal[name]:
            raise ValueError(f"{name} changed after sampling")
    data = json.loads((folder / "manifest.json").read_text())
    rows = [
        json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()
    ]
    if (
        data["panel"] != folder.name
        or tuple(data["methods"]) != METHODS
        or data["deadlines"] != DESIGN["deadlines"]
    ):
        raise ValueError("unexpected study")
    if folder.name == "validation":
        cases = [c for c in jobs()[0] if c.startswith("rotation_")]
        if (
            not data["generation_sha256"]
            or len(set(data["seeds"])) != 8
            or set(data["seeds"]) & set(DESIGN["seeds"])
        ):
            raise ValueError("invalid validation design")
    else:
        cases = list(CASES) if folder.name == "transfer" else list(jobs()[0])
        if data["seeds"] != DESIGN["seeds"]:
            raise ValueError("unexpected seeds")
    if cases != data["cases"]:
        raise ValueError("missing or unexpected case")
    return data, rows


def verify(rows, cases, seeds, transfer=False):
    index = {(r["case"], r["seed"], r["method"]): r for r in rows}
    if set(index) != set(itertools.product(cases, seeds, METHODS)) or len(index) != len(
        rows
    ):
        raise ValueError("incomplete or duplicate schedule")
    for r in rows:
        if r["status"] != "ok":
            if r.get("accurate"):
                raise ValueError("failure counted as a pass")
            continue
        if transfer:
            if r["worst"] != {k: max(v.values()) for k, v in r["errors"].items()}:
                raise ValueError("incorrect projection summary")
        else:
            if len(r["blocks"]) != (2 if r["case"] == "two_scales" else 1):
                raise ValueError("incorrect block count")
            errors = {k: max(b["errors"][k] for b in r["blocks"]) for k in LIMITS}
            if errors != r["errors"] or r["accurate"] != all(
                errors[k] <= v for k, v in LIMITS.items()
            ):
                raise ValueError("incorrect decision")
        if r["method"] in RUST:
            if not r.get("raw_sha256"):
                raise ValueError("missing raw draw digest")
            if r["method"] == "v03":
                continue
            counts = r["oracle"]
            calls = counts["n_grad"] + counts["n_density"]
            fallback = counts["batch_calls"] == 2497
            if r["method"] == "pooled" and (not fallback or calls != 19976):
                raise ValueError("pooled budget changed")
            if fallback:
                if not 19976 <= calls <= 31976:
                    raise ValueError("fallback budget")
                parent = index[r["case"], r["seed"], "pooled"]
                if parent["status"] == "ok" and r["raw_sha256"] != parent.get(
                    "raw_sha256"
                ):
                    raise ValueError("fallback stream mismatch")
            elif counts["batch_calls"] != 10 or not 1201 <= calls <= 13201:
                raise ValueError("grid budget")
    return index


def unverified_fallbacks(index):
    """Keep a missing control as an explicit blocker, separate from unequal draws."""
    return sorted(
        [case, seed, method]
        for (case, seed, method), row in index.items()
        if method in ("coordinate", "oblique")
        and row["status"] == "ok"
        and row["oracle"]["batch_calls"] == 2497
        and index[case, seed, "pooled"]["status"] != "ok"
    )


def passed(row, deadline):
    return (
        row["status"] == "ok"
        and row.get("accurate", True)
        and row["seconds"] <= deadline
    )


def compare(index, pairs, transfer=False):
    results = {}
    for m in METHODS:
        rows = [index[c, s, m] for c, s in pairs]
        ok = [r for r in rows if r["status"] == "ok"]
        entry = {
            "total": len(rows),
            "failures": len(rows) - len(ok),
            "counts": {
                str(t): sum(passed(r, t) for r in ok) for t in DESIGN["deadlines"]
            },
        }
        if m in ("coordinate", "oblique"):
            entry["matching_pooled"] = sum(
                r["raw_sha256"]
                == index[r["case"], r["seed"], "pooled"].get("raw_sha256")
                for r in ok
            )
        if len(ok) == len(rows):
            key = "worst" if transfer else "errors"
            entry["medians"] = {k: median(r[key][k] for r in ok) for k in ok[0][key]}
            if m in RUST:
                entry["median_calls"] = median(
                    r["oracle"]["n_grad"] + r["oracle"]["n_density"] for r in ok
                )
            else:
                entry["divergences"] = sum(r["divergences"] for r in ok)
        results[m] = entry
    return results


def panel(folder):
    spec, rows = read(folder)
    cases, seeds = spec["cases"], spec["seeds"]
    transfer = folder.name == "transfer"
    index = verify(rows, cases, seeds, transfer)
    pairs = list(itertools.product(cases, seeds))
    stats = {c: compare(index, [(c, s) for s in seeds], transfer) for c in cases}
    paired = {}
    for control in METHODS:
        if control == "oblique":
            continue
        paired[control] = {}
        for t in DESIGN["deadlines"]:

            def wins(m, deadline=t):
                return {(c, s) for c, s in pairs if passed(index[c, s, m], deadline)}

            a, b = wins(control), wins("oblique")
            paired[control][str(t)] = {"gained": sorted(b - a), "lost": sorted(a - b)}
    missing = unverified_fallbacks(index)
    report = {"by_case": stats, "paired": paired, "unverified_fallbacks": missing}
    blockers = []
    if missing:
        blockers.append(folder.name + " missing pooled replay control")
    if any(v["oblique"]["failures"] for v in stats.values()):
        blockers.append(folder.name + " execution failure")
    if transfer:
        for c in cases:
            if stats[c]["oblique"]["counts"]["15"] != len(seeds):
                blockers.append(c + " incomplete")
    else:
        for mode in ("centered", "noncentered", "historical"):
            subset = [
                (c, s)
                for c, s in pairs
                if c.startswith("rotation_") and c.endswith("_" + mode)
            ]
            report[mode] = compare(index, subset)
        bar = 12 if folder.name == "validation" else 4
        passes = report["centered"]["oblique"]["counts"]["15"]
        for control in ("pooled", "coordinate"):
            if passes - report["centered"][control]["counts"]["15"] < bar:
                blockers.append(
                    f"{folder.name} insufficient centered gains vs {control}"
                )
            for deadline, r in paired[control].items():
                if r["lost"]:
                    blockers.append(
                        f"{folder.name} lost {control} passes at {deadline}s"
                    )
    return spec, report, blockers


def review(base, validation):
    from contenders_cascade import trial

    dev, report, blockers = panel(base / "development")
    trans, transfer, fail = panel(base / "transfer")
    blockers += fail
    frontier = json.loads((base / "frontier.json").read_text())
    if tuple(frontier["arms"]) != trial.SLICES or any(
        a["n_replicates"] != 3 for a in frontier["arms"].values()
    ):
        raise ValueError("incorrect Frontier schedule")
    pairs = trial.paired_standard(frontier["arms"])
    if trial.archive_metrics(pairs) != frontier["paired_standard"]:
        raise ValueError("Frontier decisions changed")
    if any(r["status"] != "ok" for r in frontier["arms"]["oblique"]["runs"]):
        blockers.append("Frontier execution failure")

    def lost(control):
        return any(
            r["candidate"] == "oblique" and r["base"] == control and r["lost"]
            for r in pairs
        )

    if lost("pooled"):
        blockers.append("Frontier lost pooled passes")
    result = {
        "development": report,
        "transfer": transfer,
        "frontier_lost_robust": lost("robust"),
        "blockers": blockers,
    }
    manifests = [dev["files"], trans["files"], frontier["files"]]
    if validation:
        if blockers:
            raise ValueError("validation ineligible")
        valid, checked, fail = panel(base / "validation")
        if valid["files"] != dev["files"]:
            raise ValueError("validation artifacts differ")
        result["validation"] = checked
        blockers += fail
    if any(
        len(
            {
                hashes[str(trial.ROOT / "target/cascade/release" / m)]
                for hashes in manifests
            }
        )
        != 1
        for m in RUST
    ):
        raise ValueError("worker drift")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--validation", action="store_true")
    print(json.dumps(review(**vars(parser.parse_args())), indent=2, allow_nan=False))
