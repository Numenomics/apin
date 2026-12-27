#!/usr/bin/env python3
"""Build Grade B split-half verified references and compact (< 1 MiB) chain pools for all 7 v0.8 Phase 2 models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v08_promoted_references import rebuild_local_grade_b

PHASE2_SPECS: dict[str, dict] = {
    "varying_intercepts": {
        "chains": 24,
        "warmup": 1500,
        "samples": 4000,
        "thin": 4,
        "adapt_delta": 0.9,
        "seed": 20260901,
        "pool_chains": 10,
        "pool_draws_per_chain": 400,
        "pool_dtype": np.float32,
    },
    "stochastic_volatility": {
        "chains": 24,
        "warmup": 2000,
        "samples": 5000,
        "thin": 5,
        "adapt_delta": 0.999,
        "max_treedepth": 13,
        "seed": 20260902,
        "pool_chains": 10,
        "pool_draws_per_chain": 120,
        "pool_dtype": np.float32,
    },
    "roaches_zinb": {
        "chains": 24,
        "warmup": 2000,
        "samples": 5000,
        "thin": 5,
        "adapt_delta": 0.98,
        "seed": 20260903,
        "pool_chains": 10,
        "pool_draws_per_chain": 600,
        "pool_dtype": np.float32,
    },
    "r2d2m2_multilevel": {
        "chains": 24,
        "warmup": 2000,
        "samples": 5000,
        "thin": 5,
        "adapt_delta": 0.98,
        "seed": 20260904,
        "pool_chains": 10,
        "pool_draws_per_chain": 400,
        "pool_dtype": np.float32,
    },
    "gdsem_heteroscedastic": {
        "chains": 24,
        "warmup": 2000,
        "samples": 5000,
        "thin": 5,
        "adapt_delta": 0.98,
        "seed": 20260905,
        "pool_chains": 10,
        "pool_draws_per_chain": 110,
        "pool_dtype": np.float32,
    },
    "mv_regression_lkj": {
        "chains": 24,
        "warmup": 1500,
        "samples": 4000,
        "thin": 4,
        "adapt_delta": 0.98,
        "seed": 20260906,
        "pool_chains": 10,
        "pool_draws_per_chain": 220,
        "pool_dtype": np.float32,
    },
    "multinomial_hier": {
        "chains": 24,
        "warmup": 1500,
        "samples": 4000,
        "thin": 4,
        "adapt_delta": 0.98,
        "seed": 20260907,
        "pool_chains": 10,
        "pool_draws_per_chain": 320,
        "pool_dtype": np.float32,
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(PHASE2_SPECS))
    ap.add_argument("--parallel-chains", type=int, default=24)
    args = ap.parse_args()
    failed: list[str] = []
    for name in args.models:
        cfg = PHASE2_SPECS[name]
        print(f"=== Building Grade B reference for {name} ===", flush=True)
        try:
            res = rebuild_local_grade_b(name, parallel_chains=args.parallel_chains, **cfg)
            print(json.dumps(res, indent=2), flush=True)
        except Exception as exc:
            print(f"FAILED {name}: {exc}", flush=True)
            failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
