"""Tests for PEP 562 lazy loading in apin_eval and lightweight harness.cli startup."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_apin_eval_lazy_init_does_not_eagerly_import_scipy() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, apin_eval, apin_eval.contracts; "
                "assert 'scipy' not in sys.modules, 'scipy eagerly imported'; "
                "assert hasattr(apin_eval, 'RunSubmission'); "
                "assert 'RunSubmission' in dir(apin_eval)"
            ),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_harness_cli_import_avoids_numpy_and_scipy() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, harness.cli\n"
                "try:\n"
                "    harness.cli.main(['--help'])\n"
                "except SystemExit:\n"
                "    pass\n"
                "for heavy in ('scipy', 'numpy', 'apin_eval'):\n"
                "    assert heavy not in sys.modules, f'{heavy} eagerly imported by harness.cli --help'\n"
            ),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_frontier_suites_constant_matches_panels() -> None:
    from apin_eval.panels import OPEN_ENDED_FRONTIER_SUITES
    from harness.cli import _frontier_suites

    assert _frontier_suites() == OPEN_ENDED_FRONTIER_SUITES


def test_apin_eval_all_exports_resolve() -> None:
    import apin_eval

    for name in apin_eval.__all__:
        assert getattr(apin_eval, name) is not None, f"missing export {name}"
