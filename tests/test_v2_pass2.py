"""Pass 2 tests: shared panel, gated decision table, resolution-safe ESS_eff, budget strata,
paired comparison and bootstrap, data-dependent multi-family SBC, control approximators.

Default run: unit tests plus short isolated runs on synthetic targets. `-m slow`: full 3-family
SBC on every control, real BridgeStan gated runs and a calibration smoke."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys

import numpy as np
import pytest

from harness import logdensity, v2_eval, v2_panel, v2_sbc
from harness.models import ROOT
from harness.real_gate import SetupError

O_START = ROOT / "autoresearch" / "lanes" / "O" / "start.py"
CONTROLS = ROOT / "examples" / "v2_controls"
W = v2_eval.SYNTHETIC_COST_WEIGHTS


def _names(j):
    return [f"f{k}" for k in range(j)]


def _gate(e, mcse=0.0, disputed=None, positive=None):
    e = np.asarray(e, dtype=float)
    j = e.shape[1]
    mc = np.full(j, mcse) if np.isscalar(mcse) else np.asarray(mcse, dtype=float)
    return v2_eval.gate_decision(e, mc, np.zeros(j, bool) if disputed is None else np.asarray(disputed, bool),
                                 np.ones(j, bool) if positive is None else np.asarray(positive, bool), _names(j))


# ---------------------------------------------------------------------------
# 1. Panel
# ---------------------------------------------------------------------------

def test_schedule_is_a_function_of_panel_model_and_rep_only():
    p = v2_panel.PanelSpec("v2-panel-cal-1", 11, reps=6)
    a = v2_panel.replicate_schedule(p, "blr")
    assert a == v2_panel.replicate_schedule(copy.deepcopy(p), "blr")
    assert [x.rep_id for x in a] == list(range(6))
    assert [x.stratum for x in a] == ["low", "high"] * 3
    assert len({x.seed for x in a}) == 6
    # a longer panel keeps the first replicates' plans (rep r depends on r only)
    assert v2_panel.replicate_schedule(v2_panel.PanelSpec("v2-panel-cal-1", 11, reps=9), "blr")[:6] == a
    # version, seed and model each change the plans
    for other in (v2_panel.replicate_schedule(v2_panel.PanelSpec("v2-panel-cal-2", 11, reps=6), "blr"),
                  v2_panel.replicate_schedule(v2_panel.PanelSpec("v2-panel-cal-1", 12, reps=6), "blr"),
                  v2_panel.replicate_schedule(p, "garch11")):
        assert [x.seed for x in other] != [x.seed for x in a]


def test_strata_overlap_on_one_curve_with_identical_worker_visible_budgets():
    assert v2_panel.overlap(v2_panel.LOW, v2_panel.HIGH)
    curve = v2_panel.CURVE
    p = v2_panel.PanelSpec("v", 3, reps=40)
    plans = v2_panel.replicate_schedule(p, "gp_regr")
    for x in plans:
        b = x.budget
        assert curve.draws[0] <= b.max_draws <= curve.draws[1]
        assert curve.evaluations[0] <= b.max_evaluations <= curve.evaluations[1]
        assert curve.seconds[0] <= b.max_seconds <= curve.seconds[1] + 1e-9
    # every field is a monotone function of u: a budget tuple maps to one u, and in the shared
    # interval both strata hand out exactly the same tuples
    for u in np.linspace(0.36, 0.64, 15):
        assert curve.budget_at(u) == curve.budget_at(float(u))
    d = [x.budget.max_draws for x in plans]
    e = [x.budget.max_evaluations for x in plans]
    assert np.corrcoef(np.log(d), np.log(e))[0, 1] > 0.99
    lo = {x.budget for x in plans if x.stratum == "low"}
    hi = {x.budget for x in plans if x.stratum == "high"}
    in_both = [b for b in lo | hi if curve.budget_at(0.35).max_evaluations <= b.max_evaluations
               <= curve.budget_at(0.65).max_evaluations]
    assert in_both  # budgets from the shared interval exist and say nothing about the stratum


def test_resampling_is_allow_listed_and_refuses_time_series():
    data = json.loads((ROOT / "data" / "sblrc.json").read_text())
    out = v2_panel.resample_exchangeable_rows("blr", data, seed=5)
    assert out["N"] == data["N"] and len(out["X"]) == data["N"] and len(out["y"]) == data["N"]
    rows = {(tuple(x), y) for x, y in zip(data["X"], data["y"])}
    assert all((tuple(x), y) in rows for x, y in zip(out["X"], out["y"]))  # rows kept whole
    assert out["y"] != data["y"]
    assert out == v2_panel.resample_exchangeable_rows("blr", data, seed=5)
    with pytest.raises(ValueError, match="time-series"):
        v2_panel.resample_exchangeable_rows("garch11", {"T": 3, "y": [1, 2, 3]}, seed=1)
    with pytest.raises(ValueError, match="not allow-listed"):
        v2_panel.resample_exchangeable_rows("gp_regr", {"N": 3}, seed=1)
    bad = dict(data, y=data["y"][:-1])
    with pytest.raises(ValueError, match="rows"):
        v2_panel.resample_exchangeable_rows("blr", bad, seed=1)


# ---------------------------------------------------------------------------
# 2. Gated decision table
# ---------------------------------------------------------------------------

def test_exact_tolerance_is_unproven_not_passed_nor_failed():
    g = _gate(np.full((5, 1), 0.1))  # zero variance, zero MCSE: upper == lower == 0.1 exactly
    assert g.worst_upper == 0.1 and g.worst_lower == 0.1
    assert g.status == "unproven"
    assert _gate(np.full((5, 1), 0.0999)).status == "passed_0.1sd_gate"
    g22 = _gate(np.full((22, 1), 0.1))  # np.mean of 22 x 0.1 rounds to 0.10000000000000002
    assert g22.worst_lower == 0.1 and g22.status == "unproven"
    assert _gate(np.full((5, 1), 0.1001)).status == "failed_bias"


def test_zero_empirical_variance_is_handled_without_nan():
    with np.errstate(all="raise"):
        g = _gate(np.zeros((3, 4)), mcse=0.01)
    assert g.status == "passed_0.1sd_gate"
    assert all(math.isfinite(u) for u in g.upper)
    assert g.worst_upper == pytest.approx(g.z_right * 0.01)


def test_shared_reference_mcse_does_not_shrink_with_more_replicates():
    for r in (3, 30, 300):
        g = _gate(np.zeros((r, 1)), mcse=0.055)
        # 1.96 * 0.055 = 0.1078 >= 0.1 at every R: the reference's own error never averages away
        assert g.worst_upper == pytest.approx(float(v2_eval.norm.ppf(1.0 - v2_eval.ALPHA_RIGHT)) * 0.055)
        assert g.status == "unproven"


def test_disputed_functionals_cannot_fail_but_must_still_pass():
    e = np.zeros((6, 3))
    e[:, 1] = 0.5  # far off on functional 1
    g = _gate(e, mcse=0.001, disputed=[False, True, False])
    assert g.status == "unproven" and g.worst_upper_functional == "f1" and "disputed" in g.reason
    assert g.lower[1] is None and g.n_pos_non_disputed == 2
    assert g.alpha_wrong == pytest.approx(0.01 / 4)
    # the same error on a non-disputed functional is a failure
    assert _gate(e, mcse=0.001).status == "failed_bias"


def test_dispute_on_one_functional_does_not_hide_failure_on_another():
    e = np.zeros((6, 3))
    e[:, 0] = 0.6  # disputed and far off
    e[:, 2] = 0.4  # not disputed and far off
    g = _gate(e, mcse=0.001, disputed=[True, False, False])
    assert g.status == "failed_bias" and g.worst_lower_functional == "f2"


def test_zero_sd_functionals_are_not_gated():
    e = np.zeros((4, 2))
    e[:, 1] = 5.0  # a raw difference on an exact (SD 0) value; evaluate_functionals checks those
    g = _gate(e, mcse=0.001, positive=[True, False])
    assert g.status == "passed_0.1sd_gate" and g.upper[1] is None and g.n_positive == 1


def test_wrong_bound_is_multiplicity_adjusted():
    g1, g50 = _gate(np.zeros((4, 1))), _gate(np.zeros((4, 50)))
    assert g1.alpha_wrong == pytest.approx(0.005) and g50.alpha_wrong == pytest.approx(0.0001)
    assert g50.t_wrong > g1.t_wrong


def test_gated_mode_needs_three_replicates():
    with pytest.raises(ValueError, match="at least 3"):
        _gate(np.zeros((2, 3)))


def _target_report(model, status, required=True):
    return v2_eval.TargetEvalReport(model=model, status=status, reason=status, setup_wall_s=0.0, cost_weights={},
                                    functional_names=[], replicate_errors=[], ref_mcse_sd=[], disputed=[],
                                    below_reference_resolution=[], per_replicate=[], required=required, mode="gated")


def test_panel_outcome_precedence():
    t = _target_report
    assert v2_eval.panel_outcome([t("a", "passed_0.1sd_gate"), t("b", "unproven"), t("c", "failed_bias"),
                                  t("d", "error")], "gated")[0] == "invalid"
    assert v2_eval.panel_outcome([t("a", "unproven"), t("c", "failed_bias")], "gated")[0] == "failed_bias"
    assert v2_eval.panel_outcome([t("a", "unproven")], "gated", sbc_passed=False)[0] == "sbc_failed"
    assert v2_eval.panel_outcome([t("a", "passed_0.1sd_gate")], "gated", sbc_passed=False)[0] == "sbc_failed"
    assert v2_eval.panel_outcome([t("a", "passed_0.1sd_gate"), t("b", "unproven")], "gated")[0] == "unproven"
    assert v2_eval.panel_outcome([t("a", "passed_0.1sd_gate"), t("r", "failed_bias", False)], "gated")[0] == "passed"
    assert v2_eval.panel_outcome([t("a", "diagnostic_only")], "diagnostic")[0] == "diagnostic_only"


# ---------------------------------------------------------------------------
# 3. ESS_eff and strata
# ---------------------------------------------------------------------------

def test_resolution_safe_ess_never_explodes():
    e = np.zeros((5, 3))
    out = v2_eval.resolution_safe_ess(e, np.array([0.01, 0.02, 0.0]), np.array([True, True, False]), _names(3))
    assert out.ess_eff == pytest.approx(1.0 / (2 * 0.02 ** 2)) and out.ess_eff < 1e4
    assert out.resolution_limited and out.below_reference_resolution == [True, True, False]
    # a genuinely noisy functional dominates and is not resolution-limited
    e[:, 0] = [0.3, -0.3, 0.3, -0.3, 0.3]
    out = v2_eval.resolution_safe_ess(e, np.array([0.01, 0.02, 0.0]), np.array([True, True, False]), _names(3))
    assert out.ess_eff == pytest.approx(1 / 0.09) and not out.resolution_limited and out.worst_functional == "f0"
    # no usable scale at all: None, never 1e12
    out = v2_eval.resolution_safe_ess(np.zeros((3, 1)), np.zeros(1), np.ones(1, bool), _names(1))
    assert out.ess_eff is None


def test_budget_strata_surface_opposite_biases_that_cancel_when_pooled():
    e = np.zeros((8, 2))
    e[0::2, 1] = +0.3  # low stratum
    e[1::2, 1] = -0.3  # high stratum
    strata = ["low", "high"] * 4
    d = v2_eval.per_stratum_diagnostics(e, strata, [1.0] * 8, np.ones(2, bool), _names(2))
    assert abs(float(np.mean(e[:, 1]))) == 0.0
    assert d["low"]["max_abs_mean_err_sd"] == pytest.approx(0.3) and d["low"]["worst_signed_mean_err_sd"] > 0
    assert d["high"]["worst_signed_mean_err_sd"] == pytest.approx(-0.3) and d["high"]["worst_functional"] == "f1"
    # and the pooled gate cannot pass it either: the replicate spread is large
    assert _gate(e, mcse=0.001).status == "unproven"


# ---------------------------------------------------------------------------
# 4. Paired comparison and bootstrap
# ---------------------------------------------------------------------------

def _report(errors_by_model: dict, cost: float | dict = 100.0, panel=("v2-test", 5), status="passed_0.1sd_gate",
            outcome="passed", seeds=None, wall=1.0, mode="gated") -> v2_eval.V2EvalReport:
    targets = []
    for m, e in errors_by_model.items():
        e = np.asarray(e, dtype=float)
        r, j = e.shape
        c = cost[m] if isinstance(cost, dict) else cost
        recs = [v2_eval.ReplicateRecord(rep_id=i, seed=(seeds or {}).get((m, i), 1000 + i),
                                        requested_budget={"max_draws": 10, "max_evaluations": 100, "max_seconds": 1.0},
                                        stratum=["low", "high"][i % 2], cost=c, candidate_wall_s=wall)
                for i in range(r)]
        t = v2_eval.TargetEvalReport(model=m, status=status, reason="", setup_wall_s=0.0, cost_weights=W,
                                     functional_names=_names(j), replicate_errors=e.tolist(),
                                     ref_mcse_sd=[0.001] * j, disputed=[False] * j, below_reference_resolution=[],
                                     per_replicate=recs, positive_sd=[True] * j, mode=mode)
        targets.append(v2_eval.finalize_target(t))
        targets[-1].status = status
    spec = v2_panel.PanelSpec(panel[0], panel[1], required_models=tuple(errors_by_model), reported_models=(),
                              reps=len(recs))
    return v2_eval.V2EvalReport(outcome=outcome, submission="x", panel_seed=panel[1], reps=len(recs), budget={},
                                targets=targets, mode=mode, panel=spec.to_dict())


def _truncate(rep):
    """A report whose model kept only 5 of its 6 replicates although it did not fail."""
    t = rep.targets[0]
    t.per_replicate, t.replicate_errors = t.per_replicate[:5], t.replicate_errors[:5]
    return rep


def _errs(seed, r=8, j=6, sd=0.05):
    return np.random.default_rng(seed).normal(0.0, sd, size=(r, j))


def test_pairing_is_strict():
    base = _report({"a": _errs(1), "b": _errs(2)})
    v2_eval.check_pairing(base, _report({"a": _errs(3), "b": _errs(4)}))
    with pytest.raises(ValueError, match="different panels"):
        v2_eval.check_pairing(base, _report({"a": _errs(3), "b": _errs(4)}, panel=("v2-test", 6)))
    with pytest.raises(ValueError, match="different panels"):
        v2_eval.check_pairing(base, _report({"a": _errs(3), "b": _errs(4)}, panel=("v2-other", 5)))
    with pytest.raises(ValueError, match="different"):
        v2_eval.check_pairing(base, _report({"b": _errs(3), "a": _errs(4)}))
    short = _report({"a": _errs(3, r=6), "b": _errs(4, r=6)})
    with pytest.raises(ValueError, match="seeds/budgets"):  # a non-failed model must hold every replicate
        v2_eval.check_pairing(_report({"a": _errs(1, r=6), "b": _errs(2, r=6)}), _truncate(short))
    other = _report({"a": _errs(3), "b": _errs(4)})
    other.targets[0].cost_weights = {"r_grad": 3.0}
    with pytest.raises(ValueError, match="cost weights"):
        v2_eval.check_pairing(base, other)
    other = _report({"a": _errs(3), "b": _errs(4)})
    other.targets[1].functional_digest = "x"
    with pytest.raises(ValueError, match="functional definitions"):
        v2_eval.check_pairing(base, other)
    with pytest.raises(ValueError, match="seeds/budgets"):
        v2_eval.check_pairing(base, _report({"a": _errs(3), "b": _errs(4)}, seeds={("a", 2): 7}))
    other = _report({"a": _errs(3), "b": _errs(4)})
    other.targets[0].functional_names = list(reversed(other.targets[0].functional_names))
    with pytest.raises(ValueError, match="functional definitions"):
        v2_eval.check_pairing(base, other)
    with pytest.raises(ValueError):
        v2_eval.compare_paired_reports(base, _report({"a": _errs(3), "b": _errs(4)}, panel=("v2-test", 6)))


def _complete_sbc_dict(sha: str, panel_version: str, panel_seed: int, n_per_family: int) -> dict:
    return {
        "passed": True,
        "failure": None,
        "strict_sandbox": True,
        "source_sha256": sha,
        "panel_version": panel_version,
        "panel_seed": panel_seed,
        "n_datasets_per_family": n_per_family,
        "alpha": v2_sbc.SBC_ALPHA,
        "budget": {
            "max_draws": v2_sbc.SBC_BUDGET.max_draws,
            "max_evaluations": v2_sbc.SBC_BUDGET.max_evaluations,
            "max_seconds": v2_sbc.SBC_BUDGET.max_seconds,
        },
        "n_tests": len(v2_sbc.FAMILIES) * len(v2_sbc.QUANTITIES) * 2,
        "families": {
            fam: {"n_completed": n_per_family, "quantities": {q: {"ks_p_adj": 1.0, "z_p_adj": 1.0} for q in v2_sbc.QUANTITIES}}
            for fam in v2_sbc.FAMILIES
        },
    }


def test_speedup_is_the_geometric_mean_of_ess_per_cost_ratios():
    e = _errs(1)
    base = _report({"a": e, "b": e})
    cand = _report({"a": e, "b": e}, cost={"a": 50.0, "b": 25.0})  # 2x and 4x cheaper, same errors
    cmp = v2_eval.compare_paired_reports(base, cand, n_boot=200)
    assert cmp.per_model_ratio == {"a": pytest.approx(2.0), "b": pytest.approx(4.0)}
    assert cmp.raw_speedup == pytest.approx(math.sqrt(8.0))
    assert cmp.outcome == "passed" and cmp.effective_speedup == cmp.raw_speedup
    assert not cmp.promotes and not cmp.sbc_ok and "SBC" in cmp.reason  # no SBC evidence: never promoted
    cand.source_sha256 = "abc"
    full_sbc = _complete_sbc_dict("abc", "v2-test", 5, cand.panel["sbc_datasets_per_family"])
    cand.sbc = full_sbc
    # Promotion also needs the baseline to be the lane's own starting code (Pass 3).
    assert not v2_eval.compare_paired_reports(base, cand, n_boot=0).promotes
    import hashlib

    base.source_sha256 = hashlib.sha256((ROOT / "autoresearch" / "lanes" / "O" / "start.py").read_bytes()).hexdigest()
    # Promotion requires finite paired bootstrap ci_low > 1.0, so n_boot=0 never promotes.
    assert not v2_eval.compare_paired_reports(base, cand, n_boot=0).promotes
    assert v2_eval.compare_paired_reports(base, cand, n_boot=200).promotes
    # Incomplete or mismatched SBC evidence must never promote:
    for bad in (
        dict(full_sbc, source_sha256="other"),
        dict(full_sbc, strict_sandbox=False),
        dict(full_sbc, alpha=0.05),
        dict(full_sbc, n_tests=1),
        dict(full_sbc, budget={"max_draws": 10, "max_evaluations": 10, "max_seconds": 1.0}),
        dict(full_sbc, families={"correlated_logistic": full_sbc["families"]["correlated_logistic"]}),
    ):
        cand.sbc = bad
        assert not v2_eval.compare_paired_reports(base, cand, n_boot=200).promotes
    assert cmp.ci_low == pytest.approx(cmp.raw_speedup) and cmp.ci_high == pytest.approx(cmp.raw_speedup)


def test_floor_violation_keeps_raw_speedup_and_zeroes_effective():
    e = _errs(1)
    base = _report({"a": e, "b": e})
    cand = _report({"a": e, "b": e}, cost={"a": 10.0, "b": 250.0})  # 10x on a, 0.4x on b
    cmp = v2_eval.compare_paired_reports(base, cand, n_boot=100)
    assert cmp.outcome == "floor_violation" and cmp.floor_violated
    assert cmp.raw_speedup == pytest.approx(math.sqrt(10 * 0.4)) and cmp.raw_speedup > 1.2
    assert cmp.effective_speedup == 0.0 and not cmp.promotes


def test_failed_candidate_gets_zero_effective_speedup():
    e = _errs(1)
    cand = _report({"a": e}, cost=10.0, status="failed_bias", outcome="failed_bias")
    cmp = v2_eval.compare_paired_reports(_report({"a": e}), cand, n_boot=0)
    assert cmp.outcome == "failed_bias" and cmp.effective_speedup == 0.0 and cmp.raw_speedup == pytest.approx(10.0)


def test_paired_bootstrap_is_tighter_than_unpaired_on_matched_replicates():
    rng = np.random.default_rng(9)
    pairs = []
    for m in ("a", "b", "c"):
        shared = rng.normal(0.0, 0.05, size=(8, 10)) * rng.uniform(0.3, 3.0, size=(8, 1))  # replicate difficulty
        base = _report({m: shared})
        cand = _report({m: 0.9 * shared + rng.normal(0.0, 0.003, size=shared.shape)})
        pairs.append((base.targets[0], cand.targets[0]))
    paired = v2_eval.bootstrap_speedup(pairs, n_boot=1000, seed=1, paired=True)
    unpaired = v2_eval.bootstrap_speedup(pairs, n_boot=1000, seed=1, paired=False)
    w_p = np.percentile(paired, 97.5) - np.percentile(paired, 2.5)
    w_u = np.percentile(unpaired, 97.5) - np.percentile(unpaired, 2.5)
    assert w_p < 0.5 * w_u
    # deterministic for a fixed seed
    assert np.array_equal(paired, v2_eval.bootstrap_speedup(pairs, n_boot=1000, seed=1, paired=True))


def test_bias_floor_diagnostic_reads_one_functional_on_one_target():
    rng = np.random.default_rng(4)
    base = _report({"blr": rng.normal(0.0, 0.2, size=(6, 4))}, cost=100.0).targets[0]
    hi_ok = _report({"blr": rng.normal(0.0, 0.1, size=(6, 4))}, cost=400.0).targets[0]
    d = v2_eval.bias_floor_from_reports(base, hi_ok)
    assert d.cost_ratio == pytest.approx(4.0) and d.expected_mc_ratio == pytest.approx(0.25)
    assert d.status == "consistent_with_mc_rate" and d.functional in base.functional_names
    biased = np.full((6, 4), 0.3) + rng.normal(0.0, 0.01, size=(6, 4))
    d2 = v2_eval.bias_floor_from_reports(_report({"blr": biased}, cost=100.0).targets[0],
                                         _report({"blr": biased[::-1]}, cost=400.0).targets[0])
    assert d2.status == "plateau_suspect" and d2.estimated_floor_sd == pytest.approx(0.3, abs=0.02)
    # Fewer than 3 replicates per budget -> inconclusive (never overstates consistent_with_mc_rate)
    d_small = v2_eval.bias_floor_from_reports(
        _report({"blr": np.full((2, 4), 10.0)}, cost=100.0, status="diagnostic_only", mode="diagnostic").targets[0],
        _report({"blr": np.full((2, 4), 6.8)}, cost=400.0, status="diagnostic_only", mode="diagnostic").targets[0],
    )
    assert d_small.status == "inconclusive"
    # Ratio 0.46 exceeds 1.5 * 0.25 with huge high-budget RMSE -> inconclusive, not consistent_with_mc_rate
    d_hi = v2_eval.bias_floor_from_reports(_report({"blr": np.full((6, 4), 10.0)}, cost=100.0).targets[0],
                                           _report({"blr": np.full((6, 4), 6.8)}, cost=400.0).targets[0])
    assert d_hi.status == "inconclusive"


def test_calibration_helpers_preserve_disputed_mask_and_unresolved_sizing():
    import importlib.util

    spec = importlib.util.spec_from_file_location("cal_v2", ROOT / "scripts" / "calibrate_v2_panel.py")
    cal = importlib.util.module_from_spec(spec)
    sys.modules["cal_v2"] = cal
    spec.loader.exec_module(cal)

    # Disputed functional with large mcse must remain in the right bound (0% pass, not 100%)
    s2 = np.array([1.0, 1.0])
    mcse = np.array([0.001, 0.20])
    pos = np.array([True, True])
    disp = np.array([False, True])
    sim = cal.simulate_pair(s2, mcse, pos, disp, cost=10_000.0, reps=6, mult=1.0, sims=20,
                            rng=np.random.default_rng(1))
    assert sim["pass_rate"] == 0.0
    # Unmet criteria -> official sizing remains unresolved (no tied R=3 k=1 recommendation)
    rec_lines = cal.recommendation({
        "extrapolation": {"criterion_met": False, "recommended": None,
                          "best_simulated": {"reps": 12, "budget_multiple": 6.0, "all_pass_rate_product": 0.0,
                                             "false_promotion_rate": 0.15, "false_floor_rate": 0.12, "panel_seconds": 2400.0}},
        "panel": {},
    })
    assert "unresolved" in " ".join(rec_lines).lower()
    # Dataset failure in SBC is separated from Holm rank rejections
    det = cal.detection_rates({
        "sbc": {"laplace_is.py": {"family_rejected": {}, "dataset_failed": True}},
        "controls": {},
    })
    assert "dataset failure" in det[0][1].lower() and det[0][2] == 1 and det[0][3] == 1


# ---------------------------------------------------------------------------
# 5. Isolated gated run on a synthetic target (no BridgeStan)
# ---------------------------------------------------------------------------

class GaussTarget:
    def __init__(self):
        self.dim = 2

    def param_unc_num(self):
        return 2

    def log_density(self, x, propto=False, jacobian=True):
        x = np.asarray(x, dtype=float)
        return -0.5 * float(x @ x)

    def log_density_gradient(self, x, propto=False, jacobian=True):
        x = np.asarray(x, dtype=float)
        return -0.5 * float(x @ x), -x


def _gauss_stan():
    big = np.random.default_rng(0).standard_normal((40_000, 4, 2))
    dref = v2_eval.DrawReference({"x.1": big[:, :, 0], "x.2": big[:, :, 1]}, None, model="gauss")

    class FakeStan:
        name = "gauss"
        ref = dref.ref
        cost_weights = W
        setup_wall_s = 0.0

        def sampling_target(self):
            return GaussTarget()

        def constrain_draws(self, d):
            return {"x.1": d[:, 0].copy(), "x.2": d[:, 1].copy()}

    return FakeStan()


EXACT = """
requires = ["grad"]

def approximate(oracle, budget, rng):
    oracle.log_density_gradient(np.zeros(oracle.dim))
    return rng.standard_normal((budget.max_draws, oracle.dim)), None
"""
SHIFTED = EXACT.replace("rng.standard_normal((budget.max_draws, oracle.dim))",
                        "0.5 + rng.standard_normal((budget.max_draws, oracle.dim))")


def _sub(tmp_path, body, name):
    p = tmp_path / name
    p.write_text("import numpy as np\n" + body)
    return p


def test_isolated_gated_run_and_paired_comparison_on_a_synthetic_target(tmp_path):
    tgt = _gauss_stan()
    curve = v2_panel.BudgetCurve(draws=(15_000, 20_000), evaluations=(10, 10), seconds=(30.0, 30.0))
    panel = v2_panel.PanelSpec("v2-test", 3, required_models=("gauss",), reported_models=(), reps=4,
                               budget_curve=curve)
    plans = v2_panel.replicate_schedule(panel, "gauss")
    reports = {}
    for name, body in (("exact", EXACT), ("shifted", SHIFTED)):
        t = v2_eval.evaluate_target_o(tgt, _sub(tmp_path, body, f"{name}.py"), plans=plans, mode="gated")
        reports[name] = v2_eval.V2EvalReport(
            outcome=v2_eval.panel_outcome([t], "gated")[0], submission=name, panel_seed=panel.panel_seed,
            reps=panel.reps, budget={}, targets=[t], mode="gated", panel=panel.to_dict())
    ex, sh = reports["exact"].targets[0], reports["shifted"].targets[0]
    assert [r.seed for r in ex.per_replicate] == [p.seed for p in plans] == [r.seed for r in sh.per_replicate]
    assert ex.status == "passed_0.1sd_gate", ex.reason
    assert sh.status == "failed_bias" and sh.reason.startswith("bias on ")
    assert ex.ess_eff is not None and ex.ess_eff_per_cost == pytest.approx(ex.ess_eff / 2.0)
    cmp = v2_eval.compare_paired_reports(reports["exact"], reports["shifted"], n_boot=100)
    assert cmp.outcome == "failed_bias" and cmp.effective_speedup == 0.0
    assert ex.per_replicate[0].oracle_roundtrips == 1
    with pytest.raises(ValueError, match="at least 3"):
        v2_eval.evaluate_target_o(tgt, _sub(tmp_path, EXACT, "e2.py"), plans=plans[:2], mode="gated")


def test_stratified_quadrature_gate_and_two_part_floor_and_ci_promotion():
    """v2-real-sbc-v3 rules: quadrature bound, Welch-Satterthwaite stratified df, two-part floor, ci_low > 1.0."""
    import hashlib

    # 1. Quadrature bound is strictly tighter than linear sum when both empirical SE and ref MCSE > 0.
    e = np.array([[-0.03], [-0.03], [0.03], [0.03]] * 3)
    strata = ["low", "high"] * 6
    g = v2_eval.gate_decision(e, np.array([0.02]), np.array([False]), np.array([True]), ["f0"], strata=strata)
    # Equal nonzero stratum variance with n_low = n_high = 6 -> Welch-Satterthwaite df = 10.
    assert g.t_right == pytest.approx(float(v2_eval.student_t.ppf(1.0 - v2_eval.ALPHA_RIGHT, df=10.0)))
    m, se_emp, df = v2_eval._stratified_mean_se(e, strata)
    assert se_emp[0] > 0.0 and df[0] == pytest.approx(10.0)
    expected_upper = float(np.abs(m[0]) + math.hypot(g.t_right * se_emp[0], g.z_right * 0.02))
    assert g.worst_upper == pytest.approx(expected_upper)
    assert g.worst_upper < float(np.abs(m[0]) + g.t_right * se_emp[0] + g.z_right * 0.02)
    assert g.status == "passed_0.1sd_gate"

    # 2. Two-part class floor: noisy r_m < 0.5 with model bootstrap CI upper >= 1.0 is NOT a floor violation.
    # Build 12 replicates where candidate has 1 outlier replicate giving ratio < 0.5 overall, yet resamples
    # without that outlier give ratio > 1.0 (so model_ci_high >= 1.0).
    eb = np.full((12, 2), 0.02)
    ec = np.full((12, 2), 0.02)
    ec[0, 0] = 0.25  # 1/12 outlier raises cand MSE above 2x base MSE -> point ratio < 0.5, yet CI upper >= 1.0
    base = _report({"a": eb, "b": eb}, cost={"a": 100.0, "b": 100.0})
    cand = _report({"a": ec, "b": eb}, cost={"a": 100.0, "b": 20.0})
    # Force statuses to passed so compare_paired_reports evaluates the floor rule directly.
    for rep in (base, cand):
        for t in rep.targets:
            t.status = "passed_0.1sd_gate"
    cmp_noisy = v2_eval.compare_paired_reports(base, cand, n_boot=1000)
    assert cmp_noisy.per_model_ratio["a"] < 0.5
    assert cmp_noisy.per_model_ci["a"][1] >= 1.0
    assert not cmp_noisy.floor_violated and cmp_noisy.outcome == "passed"

    # Consistent regression (r_m < 0.5 and model_ci_high < 1.0) DOES trigger floor_violation.
    cand_bad = _report({"a": eb, "b": eb}, cost={"a": 250.0, "b": 10.0})
    cmp_bad = v2_eval.compare_paired_reports(base, cand_bad, n_boot=500)
    assert cmp_bad.per_model_ratio["a"] == pytest.approx(0.4)
    assert cmp_bad.per_model_ci["a"][1] < 1.0
    assert cmp_bad.floor_violated and cmp_bad.outcome == "floor_violation"

    # 3. Promotion requires BOTH raw_speedup >= 1.20 AND finite ci_low > 1.0 (even when outcome == 'passed').
    # Make cand 1.3x faster on average via a huge gain on one replicate of 'a', while half the replicates are slower.
    eb2 = np.full((12, 2), 0.02)
    ec2 = np.full((12, 2), 0.024)  # slightly worse on most reps
    ec2[0, :] = 0.001
    eb2[0, :] = 0.09  # huge base MSE on rep 0 -> point ratio > 1.3, but bootstrap resamples without rep 0 < 1.0
    base2 = _report({"a": eb2, "b": eb}, cost={"a": 100.0, "b": 100.0})
    cand2 = _report({"a": ec2, "b": eb}, cost={"a": 100.0, "b": 100.0})
    for rep in (base2, cand2):
        for t in rep.targets:
            t.status = "passed_0.1sd_gate"
    base2.source_sha256 = hashlib.sha256((ROOT / "autoresearch" / "lanes" / "O" / "start.py").read_bytes()).hexdigest()
    cand2.source_sha256 = "abc"
    cand2.sbc = _complete_sbc_dict("abc", "v2-test", 5, cand2.panel["sbc_datasets_per_family"])
    cmp_uncertain = v2_eval.compare_paired_reports(base2, cand2, n_boot=1000)
    assert cmp_uncertain.outcome == "passed"
    assert cmp_uncertain.raw_speedup >= 1.2
    assert cmp_uncertain.ci_low is not None and cmp_uncertain.ci_low <= 1.0
    assert not cmp_uncertain.promotes and "not promotable" in cmp_uncertain.reason


# ---------------------------------------------------------------------------
# 6. SBC: families, ranks, SIR, isolation
# ---------------------------------------------------------------------------

def test_sbc_families_randomize_size_and_design_and_have_correct_gradients():
    for fam in v2_sbc.FAMILIES:
        dims = set()
        for i in range(8):
            t = v2_sbc.simulate_instance(fam, "v", 1, i)
            dims.add(t.dim)
            x = t.theta_true + 0.05 * np.random.default_rng(i).standard_normal(t.dim)
            _, g = t.log_density_gradient(x)
            h = 1e-6
            fd = np.array([(t.log_density(x + h * e) - t.log_density(x - h * e)) / (2 * h) for e in np.eye(t.dim)])
            assert np.max(np.abs(fd - g)) < 1e-4 * max(1.0, float(np.max(np.abs(g))))
            q = t.quantities(np.stack([x, t.theta_true]))
            assert set(q) == set(v2_sbc.QUANTITIES) and all(v.shape == (2,) for v in q.values())
        assert len(dims) >= 3
        a = v2_sbc.simulate_instance(fam, "v", 1, 0)
        assert np.array_equal(a.theta_true, v2_sbc.simulate_instance(fam, "v", 1, 0).theta_true)


def test_log_lik_is_data_dependent():
    t = v2_sbc.simulate_instance("correlated_logistic", "v", 2, 0)
    prior = np.random.default_rng(1).standard_normal((2000, t.dim))
    ll_prior = t.quantities(prior)["log_lik"]
    assert float(np.mean(ll_prior < t.quantities(t.theta_true[None, :])["log_lik"][0])) > 0.8


def test_sir_and_kish_guard():
    rng = np.random.default_rng(0)
    draws = rng.standard_normal((500, 2))
    w = np.full(500, 1 / 500)
    pool, meta = v2_sbc.rank_draws(draws, w, True, rng)
    assert meta["m"] == 128 and pool.shape == (128, 2)
    w2 = np.zeros(500)
    w2[:10] = 0.1
    with pytest.raises(v2_sbc.CollapsedWeights):
        v2_sbc.rank_draws(draws, w2, True, rng)
    w3 = np.exp(-0.5 * draws[:, 0] ** 2 / 0.25)
    w3 /= w3.sum()
    pool, meta = v2_sbc.rank_draws(draws, w3, True, rng)
    assert 16 <= meta["m"] <= 128 and abs(np.std(pool[:, 0]) - 0.5) < 0.2  # resampled to N(0, 0.5^2)
    pool, meta = v2_sbc.rank_draws(draws, w, False, rng)
    assert not meta["weighted"] and pool.shape[0] == 128


def test_randomized_ties_are_uniform_over_tied_positions():
    rng = np.random.default_rng(1)
    u = [v2_sbc.randomized_rank(np.zeros(9), 0.0, rng) for _ in range(4000)]
    assert abs(np.mean(u) - 0.5) < 0.02 and v2_sbc.uniformity_pvalues(np.array(u))["ks_p"] > 0.001


def test_holm_adjustment():
    adj, rej = v2_sbc.holm([0.01, 0.04, 0.03, 0.005], 0.05)
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02]) and rej == [True, False, False, True]


COLLAPSED = """
requires = ["grad"]

def approximate(oracle, budget, rng):
    oracle.log_density(np.zeros(oracle.dim))
    lw = np.full(budget.max_draws, -np.inf)
    lw[:3] = 0.0
    return rng.standard_normal((budget.max_draws, oracle.dim)), lw
"""

SWALLOW = """
requires = ["grad"]

def approximate(oracle, budget, rng):
    while True:
        try:
            oracle.log_density_gradient(np.zeros(oracle.dim))
        except Exception:
            break
    return rng.standard_normal((4, oracle.dim)), None
"""

SMALL = v2_eval.ApproxBudget(max_draws=60, max_evaluations=200, max_seconds=30.0)


def test_sbc_rejects_collapsed_importance_weights(tmp_path):
    rep = v2_sbc.run_sbc(_sub(tmp_path, COLLAPSED, "c.py"), n_per_family=2, budget=SMALL)
    assert not rep.passed and rep.failure["index"] == 0 and "Kish ESS" in rep.reason


def test_sbc_catches_a_swallowed_budget_overrun(tmp_path):
    rep = v2_sbc.run_sbc(_sub(tmp_path, SWALLOW, "s.py"), n_per_family=2, budget=SMALL)
    assert not rep.passed and "BudgetExceeded" in rep.reason and "caught the error" in rep.reason


def test_sbc_setup_error_is_not_a_verdict(tmp_path, monkeypatch):
    from harness import v2_ipc

    def unavailable(*a, **k):
        raise SetupError("strict sandbox unavailable (simulated)")

    monkeypatch.setattr(v2_ipc, "check_strict_sandbox_available", unavailable)
    with pytest.raises(SetupError):
        v2_sbc.run_sbc(_sub(tmp_path, EXACT, "e.py"), n_per_family=2, budget=SMALL)


def test_prior_only_fails_sbc_on_data_dependent_quantities():
    rep = v2_sbc.run_sbc(CONTROLS / "prior_only.py", n_per_family=8, families=("correlated_logistic",),
                         budget=v2_eval.ApproxBudget(200, 50, 30.0))
    assert not rep.passed
    q = rep.families["correlated_logistic"]["quantities"]
    assert q["log_lik"]["ks_p_adj"] <= rep.alpha and q["log_joint"]["ks_p_adj"] <= rep.alpha
    assert q["log_lik"]["mean_u"] > 0.85  # the true parameters fit the data better than prior draws
    assert q["coord_mean"]["ks_p_adj"] > rep.alpha  # N(0, I) is this family's prior: coordinates look fine


def test_controls_are_self_contained():
    for f in ("laplace_is.py", "prior_only.py", "biased_ula.py"):
        src = (CONTROLS / f).read_text()
        logdensity.check_imports(src)
        assert "harness" not in src.replace("harness.", "")  # no harness imports


@pytest.mark.slow
def test_stan_nuts_passes_five_family_sbc():
    rep = v2_sbc.run_sbc(O_START, n_per_family=12)
    assert rep.passed, rep.reason
    assert set(rep.families) == set(v2_sbc.FAMILIES)


@pytest.mark.slow
def test_laplace_is_passes_sbc_where_its_proposal_is_valid():
    rep = v2_sbc.run_sbc(CONTROLS / "laplace_is.py", n_per_family=12,
                         families=("correlated_logistic", "student_t_regression"))
    assert rep.passed, rep.reason
    assert all(f["min_kish_ess"] >= v2_sbc.MIN_KISH_ESS for f in rep.families.values())


@pytest.mark.slow
def test_prior_only_fails_full_sbc_on_log_lik_and_log_joint():
    rep = v2_sbc.run_sbc(CONTROLS / "prior_only.py", n_per_family=12)
    assert not rep.passed
    for fam in v2_sbc.FAMILIES:
        q = rep.families[fam]["quantities"]
        assert q["log_lik"]["ks_p_adj"] <= rep.alpha and q["log_joint"]["ks_p_adj"] <= rep.alpha


@pytest.mark.slow
def test_biased_ula_fails_sbc_or_the_gate():
    rep = v2_sbc.run_sbc(CONTROLS / "biased_ula.py", n_per_family=12)
    if rep.passed:
        panel = v2_panel.PanelSpec("v2-test-ula", 1, required_models=("blr",), reported_models=(), reps=4)
        r = v2_eval.evaluate_track_o(CONTROLS / "biased_ula.py", panel=panel, mode="gated", use_queue=False)
        assert r.outcome in ("failed_bias", "unproven", "invalid"), r.outcome


@pytest.mark.slow
def test_real_gated_panel_on_blr_pairs_baseline_and_candidate():
    panel = v2_panel.PanelSpec("v2-test-real", 2, required_models=("blr",), reported_models=(), reps=3)
    base = v2_eval.evaluate_track_o(O_START, panel=panel, mode="gated", use_queue=False)
    cand = v2_eval.evaluate_track_o(CONTROLS / "laplace_is.py", panel=panel, mode="gated", use_queue=False)
    assert base.mode == cand.mode == "gated" and base.outcome != "invalid"
    tb, tc = base.target("blr"), cand.target("blr")
    assert [(r.seed, r.stratum, r.requested_budget) for r in tb.per_replicate] == \
           [(r.seed, r.stratum, r.requested_budget) for r in tc.per_replicate]
    assert tb.gate is not None and len(tb.functional_names) == 52 and tb.ess_eff is not None
    cmp = v2_eval.compare_paired_reports(base, cand, n_boot=200)
    assert cmp.raw_speedup is not None and cmp.ci_low is not None
    prior = v2_eval.evaluate_track_o(CONTROLS / "prior_only.py", panel=panel, mode="gated", use_queue=False)
    assert prior.outcome == "failed_bias"


@pytest.mark.slow
def test_calibration_cli_smoke(tmp_path):
    out = tmp_path / "report.md"
    js = tmp_path / "cal.json"
    r = subprocess.run([sys.executable, "-m", "harness.cli", "v2", "calibrate", "--profile", "smoke",
                        "--report", str(out), "--json-out", str(js), "--no-queue"],
                       cwd=ROOT, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-3000:]
    text = out.read_text()
    assert "passed the 0.1-SD bench gate at this budget" in text
    for banned in ("is correct", "unbiased", "proven"):
        assert banned not in text.replace("unproven", "")
    data = json.loads(js.read_text())
    assert data["baseline"] and data["sbc"] and data["controls"]
