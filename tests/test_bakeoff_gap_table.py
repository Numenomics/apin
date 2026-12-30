"""Unit tests for per-seed silent-failure detection in run_friends_v06_bakeoff.format_gap_table."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_friends_v06_bakeoff import format_gap_table


def _make_doc(cell: dict) -> dict:
    return {
        "case_ids": ["bnn_diabetes_tanh3"],
        "methods": ["numenomics:/w"],
        "per_case": {
            "bnn_diabetes_tanh3": {
                "numenomics:/w": cell,
            }
        },
    }


def test_loud_failing_seed_among_clean_passing_seeds_is_not_flagged_silent_fail() -> None:
    """7 clean passing seeds + 1 loud-failing seed must NOT be flagged as a silent failure."""
    cell = {
        "n": 8,
        "status": {"ok": 8},
        "access_contract": "whitebox",
        "reliability": "silent_fail",
        "bias_ess": {"bias_ess": 1.8},
        "median_wall_s": 5.0,
        "median_evals": 12000.0,
        "median_max_rhat": 1.005,
        "median_divs": 0.0,
        "seed_rung": ["Precision", "none", "Precision", "Precision", "Precision", "Precision", "Precision", "Precision"],
        "seed_max_rhat": [1.004, 1.29, 1.006, 1.005, 1.007, 1.003, 1.008, 1.005],
        "seed_divs": [0, 133, 0, 0, 0, 0, 0, 0],
        "seed_diag_clean": [True, False, True, True, True, True, True, True],
        "seed_bias_ess": [250.0, 1.2, 240.0, 260.0, 220.0, 230.0, 210.0, 245.0],
    }
    _, silent_flags = format_gap_table(_make_doc(cell), cascade_label="cascade_v07")
    assert silent_flags == []


def test_genuinely_silent_failing_seed_is_flagged() -> None:
    """7 clean passing seeds + 1 genuinely silent-failing seed MUST be flagged."""
    cell = {
        "n": 8,
        "status": {"ok": 8},
        "access_contract": "whitebox",
        "reliability": "silent_fail",
        "bias_ess": {"bias_ess": 1.8},
        "median_wall_s": 5.0,
        "median_evals": 12000.0,
        "median_max_rhat": 1.005,
        "median_divs": 0.0,
        "seed_rung": ["Precision", "none", "Precision", "Precision", "Precision", "Precision", "Precision", "Precision"],
        "seed_max_rhat": [1.004, 1.005, 1.006, 1.005, 1.007, 1.003, 1.008, 1.005],
        "seed_divs": [0, 0, 0, 0, 0, 0, 0, 0],
        "seed_diag_clean": [True, True, True, True, True, True, True, True],
        "seed_bias_ess": [250.0, 1.2, 240.0, 260.0, 220.0, 230.0, 210.0, 245.0],
    }
    _, silent_flags = format_gap_table(_make_doc(cell), cascade_label="cascade_v07")
    assert len(silent_flags) == 1
    flag = silent_flags[0]
    assert flag["case_id"] == "bnn_diabetes_tanh3"
    assert flag["method"] == "cascade_v07"
    assert flag["max_rhat"] == 1.005
    assert flag["divs"] == 0
    assert flag["silent_fail_seeds"] == [1]


def test_failing_seed_with_rhat_above_101_or_diag_clean_false_not_flagged() -> None:
    """A failing seed with R-hat > 1.01 or diag_clean=False is not a verified silent failure."""
    cell_high_rhat = {
        "n": 4,
        "status": {"ok": 4},
        "reliability": "silent_fail",
        "bias_ess": {"bias_ess": 2.0},
        "median_max_rhat": 1.005,
        "median_divs": 0.0,
        "seed_rung": ["Precision", "none", "Precision", "Precision"],
        "seed_max_rhat": [1.004, 1.03, 1.005, 1.006],
        "seed_divs": [0, 0, 0, 0],
        "seed_diag_clean": [True, True, True, True],
    }
    _, flags_high_rhat = format_gap_table(_make_doc(cell_high_rhat), cascade_label="cascade_v07")
    assert flags_high_rhat == []

    cell_diag_unclean = {
        "n": 4,
        "status": {"ok": 4},
        "reliability": "silent_fail",
        "bias_ess": {"bias_ess": 2.0},
        "median_max_rhat": 1.005,
        "median_divs": 0.0,
        "seed_rung": ["Precision", "none", "Precision", "Precision"],
        "seed_max_rhat": [1.004, 1.005, 1.005, 1.006],
        "seed_divs": [0, 0, 0, 0],
        "seed_diag_clean": [True, False, True, True],
    }
    _, flags_unclean = format_gap_table(_make_doc(cell_diag_unclean), cascade_label="cascade_v07")
    assert flags_unclean == []


def test_aggregate_fallback_when_per_seed_records_absent() -> None:
    """Falls back to the aggregate check when per-seed records are absent."""
    cell = {
        "n": 4,
        "status": {"ok": 4},
        "access_contract": "blackbox",
        "reliability": "silent_fail",
        "bias_ess": {"bias_ess": 5.0},
        "median_wall_s": 2.0,
        "median_evals": 4000.0,
        "median_max_rhat": 1.005,
        "median_divs": 0.0,
        "diag_clean": True,
    }
    _, silent_flags = format_gap_table(_make_doc(cell), cascade_label="cascade_v07")
    assert len(silent_flags) == 1
    assert silent_flags[0]["case_id"] == "bnn_diabetes_tanh3"
    assert silent_flags[0]["max_rhat"] == 1.005
    assert silent_flags[0]["divs"] == 0
