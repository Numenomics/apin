#!/usr/bin/env python3
"""Score samplers on the BNN tasks the way the two papers do: by what the networks predict.

    uv run --with numpyro python scripts/run_bnn_protocol.py --methods numenomics:/path/to/numenomics-worker wiese_nuts --cases bnn_diabetes_tanh3

Per case, seed and method: LPPD, RMSE, calibration and coverage on held-out data, LPPD under input shift, and R-hat of
weights next to R-hat of predictions (Izmailov et al. 2021; Wiese et al. 2023). Where a certified reference exists, also
the total variation and KL divergence to its predictive density.

The papers' own samplers are methods too: `wiese_nuts` (1,274 chains, one draw each), `wiese_single_chain`, `izmailov_hmc` and
`map_ensemble` (deep ensemble). They need `uv run --with numpyro`. See `apin_eval/bnn_paper_methods.py` for the settings.

These are predictive scores, not posterior accuracy. The ranked, referee-scored cases are the split `applied_bnn`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import colab_orchestrator as co
from apin_eval.bnn_metrics import (
    gaussian_scores,
    mixing_summary,
    regression_kl_by_chains,
    regression_total_variation,
    shift_curve,
)
from apin_eval.bnn_paper_methods import is_paper_method, run_paper_method
from apin_eval.bnn_suite import (
    BNN_CASE_IDS,
    BNN_SMALL_CASE_IDS,
    MlpRegressionPosterior,
    get_bnn_target,
    materialize_salted_bnn_bundle,
)
from apin_eval.friends_targets import load_friends_reference_pool

MAX_REFERENCE_DRAWS = 4000
SALT = hashlib.sha256(b"apin-bnn-protocol").hexdigest()


def reference_predictive(case_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    """`(mu, sd)` draws of the certified reference at its scored test points."""
    pool = load_friends_reference_pool(case_id)
    if pool is None:
        return None
    draws = pool["chains"].reshape(-1, pool["chains"].shape[-1])
    draws = draws[:: max(1, len(draws) // MAX_REFERENCE_DRAWS)]
    return draws[:, :-1], np.exp(draws[:, -1:])


def score(t: MlpRegressionPosterior, u: np.ndarray) -> dict[str, Any]:
    """Scores of weight draws `(C, N, D)`; an ensemble has `N = 1`."""
    flat = u.reshape(-1, t.dim)
    out: dict[str, Any] = dict(gaussian_scores(t.y_test, *t.forward(flat)))
    out["lppd_by_shift"] = shift_curve(lambda x: gaussian_scores(t.y_test, *t.forward(flat, x))["lppd"], t.x_test)
    if u.shape[0] >= 2 and u.shape[1] >= 4:
        out |= mixing_summary(u, t.forward_functional(u))
    reference = reference_predictive(t.case_id)
    if reference is not None:
        n = reference[0].shape[1]
        mu, sd = t.forward(u, t.x_test[:n])
        thin = max(1, u.shape[0] * u.shape[1] // MAX_REFERENCE_DRAWS)
        mu, sd = mu[:, ::thin], sd[:, ::thin]
        out["tv_to_reference"] = regression_total_variation(reference, (mu.reshape(-1, n), sd.reshape(-1, sd.shape[-1])))
        counts = [k for k in (1, 2, 4, 8, 16) if k <= len(u)]
        out["kl_to_reference_by_chains"] = regression_kl_by_chains(reference, (mu, sd), counts)
    return out


def _paper_worker(out: Any, case_id: str, method: str, seed: int, threads: int) -> None:
    try:
        out.send(run_paper_method(get_bnn_target(case_id), method, seed, threads))
    except ImportError as exc:
        out.send({"status": "unavailable", "evals": None, "error": str(exc)})


def run_paper_cell(case_id: str, method: str, seed: int, budget: dict[str, Any]) -> dict[str, Any]:
    """`run_paper_method` in a process of its own, since a compiled sampler can only be stopped from outside."""
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_paper_worker, args=(send, case_id, method, seed, budget["threads"]), daemon=True)
    child.start()
    send.close()
    try:
        if not receive.poll(budget["max_seconds"]):
            return {"status": "timeout", "evals": None, "wall_seconds": budget["max_seconds"]}
        return receive.recv()
    except EOFError:
        return {"status": "error", "evals": None, "error": "the sampler's process ended without a result"}
    finally:
        child.kill()
        child.join()


def run(case_id: str, seed: int, method: str, plan: dict[str, Any], work: Path) -> dict[str, Any]:
    t = get_bnn_target(case_id)
    row: dict[str, Any] = {"case_id": case_id, "seed": seed, "method": method}
    if is_paper_method(method):
        out = run_paper_cell(case_id, method, seed, plan["budget"])
        if "draws" not in out:
            return row | out
        draws = out.pop("draws")
        if not np.isfinite(draws).all():
            return row | {"status": "invalid"} | out
        return row | {"status": "ok"} | out | score(t, draws)
    receipt = materialize_salted_bnn_bundle(case_id, SALT, seed, work / f"{case_id}-{seed}")
    cell = co.Cell("bnn", 0, case_id, seed, method, 0)
    raw = co.run_method_cell(cell, plan, receipt.out_dir, (co.cpu_pairs() or [(0, None)])[0])
    row |= {"status": raw.get("status"), "wall_seconds": raw.get("wall_seconds"), "evals": raw.get("evals"), "error": raw.get("error")}
    draws = raw.get("draws")
    if raw.get("status") != "ok" or draws is None or not np.isfinite(draws).all():
        return row
    draws = np.asarray(draws, dtype=np.float64)
    draws = draws if draws.ndim == 3 else draws[None]
    return row | score(t, receipt.z_to_u(draws.reshape(-1, t.dim)).reshape(draws.shape))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--cases", nargs="*", default=list(BNN_SMALL_CASE_IDS), choices=BNN_CASE_IDS)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    budget = co.sota_bakeoff_budget(args.threads) | {"max_seconds": args.timeout, "peer_timeout_seconds": args.timeout}
    plan = {"n_draws": args.draws, "budget": budget}
    rows = []
    with tempfile.TemporaryDirectory(prefix="apin-bnn-") as work:
        for case_id in args.cases:
            for seed in range(args.seeds):
                for method in args.methods:
                    row = run(case_id, seed, method, plan, Path(work))
                    rows.append(row)
                    shown = ("lppd", "rmse", "ece", "tv_to_reference", "function_rhat_max", "weight_rhat_max")
                    numbers = " ".join(f"{k}={row[k]:.3f}" for k in shown if k in row)
                    print(f"{case_id} {seed} {method.split(':')[0]}: {row['status']} {numbers} evals={row['evals']}", flush=True)
                    # Written after every cell, so that a run cut short keeps what it has.
                    doc = {
                        "schema": "apin.bnn_protocol.v1",
                        "hardware_profile": co.hardware_profile(args.threads),
                        "n_draws": args.draws,
                        "budget": budget,
                        "runtime": co._runtime_meta(),
                        "rows": rows,
                    }
                    args.out.write_text(json.dumps(doc, indent=1, default=co._json_default) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
