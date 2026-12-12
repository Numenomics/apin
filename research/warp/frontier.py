"""Rescore each saved public submission under the same APIN environment."""

import json
import sys
from pathlib import Path

import numpy as np

from contenders_cascade import trial
from research.cross.review import require
from research.run import sha
from research.tails.frontier_reference import components
from research.warp.run import FRONTIER


def review(out):
    data = json.loads((out / "scores.json").read_text())
    cases = trial.frontier.build_frontier_board_panel(trial.SUITE)
    order = [
        [case.case_id, rep, seed, m]
        for case, _, rep, seed, m in trial.schedule(cases, 3, FRONTIER)
    ]
    require(
        data["order"] == order and set(data["arms"]) == set(FRONTIER), "public schedule"
    )
    used = set()
    success = {name: {} for name in ("b_fast", "b_std", "b_high")}
    for m, report in data["arms"].items():
        runs = report["runs"]
        require(
            sorted((r["case"], r["rep"]) for r in runs)
            == sorted((c, i) for c, i, _, a in order if a == m),
            "public pairs",
        )
        submissions = []
        for r in runs:
            name = f"{r['case']}-{r['rep']}-{m}.npy"
            draws = None
            if name in data["hashes"]:
                require(sha(out / name) == data["hashes"][name], "public digest")
                draws = np.load(out / name, allow_pickle=False)
                used.add(name)
            require(draws is not None or r["status"] != "ok", "missing public sample")
            submissions.append(
                trial.RunSubmission(
                    r["case"],
                    trial.frontier.METHOD_ID,
                    r["rep"],
                    r["seconds"] if r["seconds"] is not None else float("inf"),
                    r["status"],
                    draws,
                    None,
                    error=r["error"],
                )
            )
        replay = trial.score(cases, submissions, 3, breakdown=components)["runs"]
        require(replay == runs, "referee replay mismatch")
        for budget, by_arm in success.items():
            by_arm[m] = {(r["case"], r["rep"]) for r in replay if r["standard"][budget]}
    require(used == set(data["hashes"]), "unexpected public arrays")
    return {
        t: {
            "passes": {m: len(s) for m, s in a.items()},
            "lost": sorted(a["robust"] - a["warp"]),
            "gained": sorted(a["warp"] - a["robust"]),
        }
        for t, a in success.items()
    }


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), indent=2, allow_nan=False))
