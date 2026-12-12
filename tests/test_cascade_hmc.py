import pytest

from research.hmc import CHAINS, schedule, summarize
from research.review_hmc import assess, movement
from research.transfer import CASES


def test_replay_not_counted_and_failure_preserved():
    cases = ["identity_centered", "rotation_1_centered"]
    methods = tuple(CHAINS)
    rows = [
        {
            "case": c,
            "seed": s,
            "method": m,
            "scalar": scalar,
            "status": "ok",
            "raw_sha256": "a",
            "seconds": 2,
            "accurate": True,
            "errors": {"mean": 0.1},
            "moves_per_chain": [0, 1],
        }
        for c, s, m, scalar in schedule(cases, methods)
    ]
    rows[0]["status"] = "crash"
    summary = summarize(rows, [], cases, methods, "rotation")
    assert summary["scalar_matches"] == {"identity_centered": False}
    result = summary["passes"]["pooled"]["identity_centered"]
    assert result == {"failures": 1, "1": 0, "5": 2, "15": 2}
    assert movement(rows)["pooled"]["zero_moves"] == 5
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[-1]], [], cases, methods, "rotation")


def test_pooled_gate_uses_all_tail_errors_and_strict_boundary():
    schools = {
        "scalar_matches": {"a": True},
        "passes": {
            m: {f"rotation_{i}_noncentered": {"15": k, "failures": 0} for i in (1, 2)}
            for m, k in (("pooled", 2), ("quadratic", 0))
        },
    }
    fits = {
        "scalar_matches": {"a": True},
        "completed": {
            m: {
                c: {
                    "15": 3,
                    "failures": 0,
                    "medians": dict.fromkeys(("mean", "spread", "lower", "upper"), k),
                }
                for c in CASES
            }
            for m, k in (("pooled", 0.2), ("nutpie", 0.1))
        },
    }
    assert not assess(schools, fits)["pooled_blockers"]
    fits["completed"]["pooled"][CASES[0]]["medians"]["upper"] = 0.20001
    fits["completed"]["pooled"][CASES[1]]["15"] = 2
    assert len(assess(schools, fits)["pooled_blockers"]) == 2
