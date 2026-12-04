"""Synthetic gated v2 reports for verifier, trial-loop and verify-next tests (no model runs).

`fake_report(lane, panel, costs, sha=...)` builds a V2EvalReport that pairs with any other report
of the same panel: the same replicate errors, plans and functionals, so the paired speed-up of a
candidate over a baseline is exactly baseline cost / candidate cost on every model.
"""

from __future__ import annotations

import numpy as np

from harness import v2_eval

N_FUNCTIONALS = 3


def fake_report(lane: str, panel, costs: dict[str, float] | float, *, sha: str, outcome: str = "passed",
                status: str = "passed_0.1sd_gate", reason: str = "",
                requires: list[str] | None = None) -> v2_eval.V2EvalReport:
    models = list(panel.required_models) + list(panel.reported_models)
    targets = []
    for i, model in enumerate(models):
        cost = float(costs[model] if isinstance(costs, dict) else costs)
        n_reps = panel.reps_for(model) if hasattr(panel, "reps_for") else panel.reps
        errs = np.random.default_rng(1000 + i).normal(0.0, 0.05, size=(n_reps, N_FUNCTIONALS))
        recs = [v2_eval.ReplicateRecord(rep_id=r, seed=7000 + r, requested_budget={"max_draws": 10, "max_evaluations": 100,
                                                                                  "max_seconds": 1.0},
                                        stratum=["low", "high"][r % 2], cost=cost, candidate_wall_s=1.0)
                for r in range(n_reps)]
        is_req = model in panel.required_models
        target_mode = "gated" if (is_req or n_reps >= v2_eval.MIN_GATED_REPS) else "diagnostic"
        t = v2_eval.TargetEvalReport(model=model, status=status, reason=reason, setup_wall_s=0.0,
                                     cost_weights=dict(v2_eval.SYNTHETIC_COST_WEIGHTS),
                                     functional_names=[f"f{j}" for j in range(N_FUNCTIONALS)],
                                     replicate_errors=errs.tolist(), ref_mcse_sd=[0.001] * N_FUNCTIONALS,
                                     disputed=[False] * N_FUNCTIONALS, below_reference_resolution=[],
                                     per_replicate=recs, positive_sd=[True] * N_FUNCTIONALS, mode=target_mode,
                                     required=is_req)
        t = v2_eval.finalize_target(t)
        if target_mode == "gated":
            t.status = status
        targets.append(t)
    return v2_eval.V2EvalReport(outcome=outcome, submission="x", panel_seed=panel.panel_seed, reps=panel.reps,
                                budget={}, targets=targets, reason=reason, source_sha256=sha, mode="gated",
                                panel=panel.to_dict(), lane=lane, requires=requires,
                                capability_tier=v2_eval.capability_tier(requires, lane))


def bind_everything(monkeypatch) -> None:
    """Treat every report as carrying a passing SBC, kernel gate and lane-start baseline."""
    monkeypatch.setattr(v2_eval, "sbc_binds", lambda rep: True)
    monkeypatch.setattr(v2_eval, "lane_gate_binds", lambda rep: True)
    monkeypatch.setattr(v2_eval, "baseline_is_lane_start", lambda rep, candidate=None: True)
