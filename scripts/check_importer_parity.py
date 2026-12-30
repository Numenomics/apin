#!/usr/bin/env python3
"""Cross-PPL & White-Box Importer Parity CI Gate CLI.

Verifies:
  1. `apin_eval/expected_importer_gaps.json` schema, canonical order, and bidirectional ratchet.
  2. Zero model drift across `models/num/parity_receipts.json` (`.stan`, `.num`, shipped data
     SHA-256 prefixes, exact `c_trunc_nats`, `<= 1e-10` bounds, and `import-stan` gap alignment).
  3. `v09_pymc_jax` pure-SciPy reference oracle integrity + live cross-PPL parity across any
     installed backends (`num`, `jax_blackjax`, `numpyro`, `pymc_nutpie`).
  4. Live white-box importer parity (`import-stan`, `import-pymc`, `import-numpyro`) whenever
     `num_bench` and optional PPL / `numenomics` Python bindings are installed.

Usage:
    uv run python scripts/check_importer_parity.py --mode auto \\
        --json-out /tmp/importer_parity_report.json \\
        --md-out /tmp/importer_parity_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.importer_parity import (
    DEFAULT_PARITY_TOL,
    EXPECTED_GAPS_PATH,
    STAN_PARITY_RECEIPTS_PATH,
    run_parity_ci_gate,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-PPL & White-Box Importer Parity CI Gate.")
    ap.add_argument(
        "--mode",
        choices=("offline", "live", "auto"),
        default="auto",
        help="offline: receipts + schema + scipy_ref only; live: require live num_bench; auto: run live for installed tools",
    )
    ap.add_argument("--stan-only", action="store_true", help="only run Stan corpus checks")
    ap.add_argument("--v09-only", action="store_true", help="only run v09_pymc_jax checks")
    ap.add_argument(
        "--bridgestan",
        action="store_true",
        help="when running live Stan parity, also compile & verify against BridgeStan C++ oracle",
    )
    ap.add_argument("--only", nargs="+", default=None, help="restrict live checks to specific case_ids")
    ap.add_argument("--num-bench", default=None, help="explicit path to num_bench binary")
    ap.add_argument("--numenomics-py", default=None, help="explicit path to numenomics-py bindings root")
    ap.add_argument("--gaps", default=str(EXPECTED_GAPS_PATH), help="path to expected_importer_gaps.json")
    ap.add_argument("--receipts", default=str(STAN_PARITY_RECEIPTS_PATH), help="path to parity_receipts.json")
    ap.add_argument("--tol", type=float, default=DEFAULT_PARITY_TOL, help="relative/abs parity tolerance")
    ap.add_argument("--json-out", default=None, help="write structured JSON report to this path")
    ap.add_argument("--md-out", default=None, help="write Markdown scorecard summary to this path")
    args = ap.parse_args(argv)

    if args.stan_only and args.v09_only:
        print("ERROR: --stan-only and --v09-only are mutually exclusive", file=sys.stderr)
        return 2

    report = run_parity_ci_gate(
        mode=args.mode,
        include_stan=not args.v09_only,
        include_v09=not args.stan_only,
        use_bridgestan=bool(args.bridgestan),
        only=args.only,
        num_bench=Path(args.num_bench) if args.num_bench else None,
        numenomics_py_path=Path(args.numenomics_py) if args.numenomics_py else None,
        gaps_path=Path(args.gaps),
        receipts_path=Path(args.receipts),
        tol=float(args.tol),
    )

    md = report.to_markdown()
    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report.to_json(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.md_out:
        out_m = Path(args.md_out)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")

    print(md, end="")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
