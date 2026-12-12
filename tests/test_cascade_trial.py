"""Research runner checks, independent of the optional sibling Rust checkout."""

import json
from types import SimpleNamespace

import numpy as np

from apin_eval.contracts import RunSubmission
from contenders_cascade import trial
from harness.model_bench import _derive_keyed_u32


def test_paired_seeds_public_transform_and_balanced_order():
    case = SimpleNamespace(case_id="example", target=SimpleNamespace(dim=2))
    rows = list(trial.schedule([case], 3))
    assert len(rows) == 9
    for rep in range(3):
        group = rows[3 * rep : 3 * rep + 3]
        assert {arm for _, _, _, _, arm in group} == set(trial.ARMS)
        assert {seed for _, _, _, seed, _ in group} == {
            _derive_keyed_u32(
                "apin:frontier-worker",
                "frontier",
                "public",
                trial.frontier.PUBLIC_KEY,
                case.case_id,
                rep,
            )
        }
        assert all(t is group[0][1] for _, t, _, _, _ in group)
    for position in range(3):
        assert {arm for _, _, _, _, arm in rows[position::3]} == set(trial.ARMS)


def test_failed_replicate_survives_scoring():
    cases = trial.frontier.build_frontier_board_panel("frontier_bimodal_2d")
    args = cases[0].case_id, trial.frontier.METHOD_ID
    result = trial.score(
        cases,
        [
            RunSubmission(
                *args, 0, 0.1, draws=np.random.default_rng(42).normal(size=(600, 2))
            ),
            RunSubmission(*args, 1, 15.0, "timeout", error="deadline"),
        ],
        2,
    )
    assert result["n_ok_runs"] == 1
    assert len(result["runs"]) == 2
    failed = next(row for row in result["runs"] if row["rep"] == 1)
    assert failed["open_score"] == trial.frontier.FAILURE_FLOOR
    assert failed["normalized_error"] is None
    assert not any(failed["standard"].values())
    json.dumps(result, allow_nan=False)


def test_regressions_survive_equal_pass_counts_and_reordered_runs():
    import pytest

    cases = trial.frontier.FRONTIER_BOARD_SPECS["frontier"].case_ids
    arms = {
        arm: {
            "n_replicates": 1,
            "runs": [
                {
                    "case": case,
                    "rep": 0,
                    "standard": {
                        b.name: case == cases[i]
                        for b in trial.frontier.FRONTIER_BUDGETS
                    },
                }
                for case in reversed(cases)
            ],
        }
        for i, arm in enumerate(trial.ARMS)
    }
    arms["v03"]["runs"].reverse()
    comparison = trial.paired_standard(arms)[0]
    assert comparison["lost"] == [(cases[0], 0)]
    assert comparison["gained"] == [(cases[1], 0)]
    assert comparison["neither"] == len(cases) - 2
    arms["identity"]["runs"].append(arms["identity"]["runs"][0])
    with pytest.raises(ValueError, match="duplicate"):
        trial.paired_standard(arms)


def test_extensions_use_a_frozen_parent_and_paired_seeds():
    cases = trial.frontier.FRONTIER_BOARD_SPECS["frontier"].case_ids
    arms = {
        arm: {
            "n_replicates": 1,
            "runs": [
                {
                    "case": case,
                    "rep": 0,
                    "standard": {
                        b.name: arm != "grid" for b in trial.frontier.FRONTIER_BUDGETS
                    },
                }
                for case in cases
            ],
        }
        for arm in trial.EXTENSIONS
    }
    result = trial.paired_standard(arms)
    assert result[0]["base"] == "transport"
    assert result[0]["candidate"] == "grid"
    assert len(result[0]["lost"]) == len(cases)
    assert result[-1]["candidate"] == "mixture"
