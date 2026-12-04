"""Empirical calibration of the Track O panel (Pass 2): measure before choosing R and budgets.

    uv run apin v2 calibrate [--profile standard|smoke] [--report docs/V2_CALIBRATION_REPORT.md]
                             [--json-out FILE] [--no-queue]

Everything runs in confined workers (harness/v2_ipc.py) under ONE host evaluation lock, with
targets loaded once. Stages:

1. Baseline vs baseline. `autoresearch/lanes/O/start.py` (side A) and a reseeded copy of it (side B:
   the same algorithm, the worker's rng replaced by a fresh stream drawn from it) run the same
   panel plans (same seeds, strata and budgets) on every required model (+ the reported model).
   This is the null: any speed-up between A and B is noise.
   - Per side: gated decision with all K replicates.
   - Subsample panels: every R-subset of the K replicate indices (A and B use the same subset, so
     the pairing holds) gives a gated decision and a paired A-vs-B comparison. The subsets
     overlap, so the rates are dependent estimates and their Wilson intervals are optimistic.
2. Extrapolation. Per functional, the unit-cost error variance s2_j = mean_r(e_rj^2 * cost_r) is
   estimated from the pooled A and B replicates; a simulated panel at (R, budget multiple k) draws
   e_rj ~ N(b_j, s2_j / (k * cost)), with the reference's own error b_j ~ N(0, ref_mcse_j^2) fixed
   per panel, and applies the exact gated decision and ESS_eff. This predicts the baseline pass
   rate, the null false-promotion rate (raw speed-up >= 1.20x between two independent baseline
   panels) and false-floor rate (some model < 0.5x) at official sizes, plus runtime from the
   measured seconds per evaluation. It assumes warmup has converged at the measured budget
   (variance then falls as 1/cost) and ignores correlation between functionals (conservative
   for the max over functionals).
3. SBC: the data-dependent 3-family SBC on start.py and on the three controls.
4. Controls on blr (laplace_is, prior_only, biased_ula) on side A's plans, gated and compared.
5. Diagnostic 4B/B on blr for start.py and biased_ula.py.

Writes a Markdown report and, with --json-out, the full measurements. Claim wording follows
AGENTS.md rule 3.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import v2_eval, v2_panel, v2_sbc, v2_targets  # noqa: E402
from harness.v2_eval import ApproxBudget  # noqa: E402
from harness.v2_panel import BudgetCurve, PanelSpec  # noqa: E402

O_START = ROOT / "autoresearch" / "lanes" / "O" / "start.py"
CONTROLS = ROOT / "examples" / "v2_controls"
DEFAULT_REPORT = ROOT / "docs" / "V2_CALIBRATION_REPORT.md"

RESEED_SUFFIX = '''

# --- calibration: side B of the baseline-vs-baseline null (scripts/calibrate_v2_panel.py) ---
_calibration_side_a = approximate


def approximate(oracle, budget, rng):
    return _calibration_side_a(oracle, budget, np.random.default_rng(int(rng.integers(0, 2**63 - 1))))
'''


@dataclass(frozen=True)
class Profile:
    name: str
    panel: PanelSpec
    k: int  # replicates per side on required models
    k_reported: int
    subsample_r: tuple[int, ...]
    sbc_per_family: int
    sbc_budget: ApproxBudget
    sbc_subs: tuple[str, ...]
    control_reps: int
    bias_floor: tuple[ApproxBudget, ApproxBudget] | None
    bias_floor_reps: int
    extrap_r: tuple[int, ...] = (3, 4, 6, 8, 10, 12)
    extrap_k: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 6.0)
    extrap_sims: int = 400


# Calibration curves: strata are v2_panel.LOW (u in [0, 0.65]) and HIGH (u in [0.35, 1]).
_MID = BudgetCurve(draws=(500, 1100), evaluations=(12_000, 24_000), seconds=(120.0, 200.0))
_GP = BudgetCurve(draws=(500, 1100), evaluations=(6_000, 12_000), seconds=(60.0, 120.0))
_SMOKE = BudgetCurve(draws=(200, 400), evaluations=(3_000, 5_000), seconds=(60.0, 60.0))

PROFILES = {
    "standard": Profile(
        name="standard",
        panel=PanelSpec("v2-panel-cal-1", 20261202, reps=4, budget_curve=_MID,
                        model_curves=(("gp_regr", _GP),), sbc_datasets_per_family=6),
        k=4, k_reported=2, subsample_r=(3,), sbc_per_family=6,
        sbc_budget=ApproxBudget(max_draws=300, max_evaluations=2000, max_seconds=60.0),
        sbc_subs=("start.py", "laplace_is.py", "prior_only.py", "biased_ula.py"),
        control_reps=4,
        bias_floor=(ApproxBudget(600, 6_000, 120.0), ApproxBudget(1200, 24_000, 240.0)), bias_floor_reps=2,
    ),
    "smoke": Profile(
        name="smoke",
        panel=PanelSpec("v2-panel-smoke", 7, required_models=("blr",), reported_models=(), reps=3,
                        budget_curve=_SMOKE, sbc_datasets_per_family=3),
        k=3, k_reported=0, subsample_r=(3,), sbc_per_family=3,
        sbc_budget=ApproxBudget(max_draws=200, max_evaluations=1000, max_seconds=60.0),
        sbc_subs=("start.py", "prior_only.py"), control_reps=3, bias_floor=None, bias_floor_reps=0,
        extrap_r=(3, 6), extrap_k=(1.0, 4.0), extrap_sims=100,
    ),
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _subset(t: v2_eval.TargetEvalReport, idx: list[int], mode: str) -> v2_eval.TargetEvalReport:
    """The replicates `idx` of a report, re-finalized as a panel of len(idx) replicates."""
    ok = t.ok_records()
    # A subsample panel relabels its replicates 0..r-1 (same seeds, strata and budgets, identically
    # on both sides) so the strict pairing check sees a complete panel of size r.
    recs = [replace(ok[i], rep_id=n) for n, i in enumerate(idx)]
    s = replace(t, replicate_errors=[t.replicate_errors[i] for i in idx], per_replicate=recs,
                mode=mode, status="pending" if mode == "gated" else "diagnostic_only", reason="", gate=None)
    return v2_eval.finalize_target(s)


def _panel_report(name: str, panel: PanelSpec, targets: list[v2_eval.TargetEvalReport], mode: str) -> v2_eval.V2EvalReport:
    outcome, reason = v2_eval.panel_outcome(targets, mode)
    return v2_eval.V2EvalReport(outcome=outcome, submission=name, panel_seed=panel.panel_seed,
                                reps=len(targets[0].per_replicate) if targets else 0, budget={}, targets=targets,
                                reason=reason, mode=mode, panel=panel.to_dict())


def _target_summary(t: v2_eval.TargetEvalReport) -> dict:
    recs = t.per_replicate
    return {
        "model": t.model, "required": t.required, "status": t.status, "reason": t.reason,
        "reps": len(recs), "ess_eff": t.ess_eff, "resolution_limited": t.resolution_limited,
        "ess_eff_per_cost": t.ess_eff_per_cost, "ess_eff_per_s": t.ess_eff_per_s, "mean_cost": t.mean_cost,
        "mean_candidate_wall_s": t.mean_candidate_wall_s,
        "worst_upper": (t.gate or {}).get("worst_upper"), "worst_upper_functional": (t.gate or {}).get("worst_upper_functional"),
        "worst_lower": (t.gate or {}).get("worst_lower"),
        "per_stratum": t.per_stratum_diagnostics,
        "replicates": [{"rep": r.rep_id, "stratum": r.stratum, "budget": r.requested_budget, "draws": r.n_draws,
                        "grad": r.gradient_evals, "density": r.density_evals, "cost": r.cost,
                        "candidate_wall_s": r.candidate_wall_s, "scoring_wall_s": r.scoring_wall_s,
                        "max_abs_err_sd": r.max_abs_err_sd, "worst": r.worst_functional, "error": r.error}
                       for r in recs],
    }


# ---------------------------------------------------------------------------
# Extrapolation
# ---------------------------------------------------------------------------

def unit_cost_variance(targets: list[v2_eval.TargetEvalReport]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """(s2 per functional at unit cost, ref_mcse, positive_sd, disputed, mean cost, seconds per cost) pooled over sides."""
    es, cs, ws = [], [], []
    for t in targets:
        ok = t.ok_records()
        es.append(np.asarray(t.replicate_errors))
        cs += [r.cost for r in ok]
        ws += [r.candidate_wall_s for r in ok]
    e = np.vstack(es)
    c = np.asarray(cs, dtype=float)
    s2 = np.mean(e * e * c[:, None], axis=0)
    t0 = targets[0]
    pos = np.asarray(t0.positive_sd, bool)
    disp = np.asarray(t0.disputed, bool)
    return s2, np.asarray(t0.ref_mcse_sd), pos, disp, float(np.mean(c)), float(np.sum(ws) / np.sum(c))


def simulate_pair(s2, mcse, pos, disp, cost, reps, mult, sims, rng) -> dict:
    """Simulated paired A/B gated panels and ESS_eff at `mult` x measured mean cost.

    Preserves separate positive_sd and disputed masks (matching v2_eval.gate_decision) and shares
    each simulated reference error `b` across both arms A and B (they share one reference)."""
    j = s2.size
    names = [str(i) for i in range(j)]
    sd = np.sqrt(s2 / (cost * mult))
    ess_mask = pos & ~disp
    passes_a, ess_a, ess_b = 0, [], []
    for _ in range(sims):
        b = rng.normal(0.0, mcse)
        ea = b[None, :] + rng.normal(0.0, 1.0, size=(reps, j)) * sd[None, :]
        eb = b[None, :] + rng.normal(0.0, 1.0, size=(reps, j)) * sd[None, :]
        ga = v2_eval.gate_decision(ea, mcse, disp, pos, names)
        passes_a += ga.status == "passed_0.1sd_gate"
        ess_a.append(v2_eval.resolution_safe_ess(ea, mcse, ess_mask, names).ess_eff)
        ess_b.append(v2_eval.resolution_safe_ess(eb, mcse, ess_mask, names).ess_eff)
    return {"pass_rate": passes_a / sims, "ess_a": np.asarray(ess_a, dtype=float), "ess_b": np.asarray(ess_b, dtype=float)}


def extrapolate(pools: dict, prof: Profile, required: list[str]) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([prof.panel.panel_seed, 0xCA11]))
    table = []
    for r in prof.extrap_r:
        for k in prof.extrap_k:
            row = {"reps": r, "budget_multiple": k, "models": {}}
            ratios = []
            secs = 0.0
            for m in required:
                s2, mc, pos, disp, cost, spc = pools[m]
                sim = simulate_pair(s2, mc, pos, disp, cost, r, k, prof.extrap_sims, rng)
                row["models"][m] = {"pass_rate": sim["pass_rate"], "mean_evals": cost * k / 2.0,
                                    "replicate_s": spc * cost * k}
                ratios.append(sim["ess_b"] / sim["ess_a"])
                secs += spc * cost * k * r
            rat = np.vstack(ratios)  # (models, sims)
            geo = np.exp(np.mean(np.log(rat), axis=0))
            row["false_promotion_rate"] = float(np.mean(geo >= v2_eval.PROMOTION_BAR))
            row["false_floor_rate"] = float(np.mean(np.any(rat < v2_eval.CLASS_FLOOR, axis=0)))
            row["min_pass_rate"] = min(v["pass_rate"] for v in row["models"].values())
            row["all_pass_rate_product"] = float(np.prod([v["pass_rate"] for v in row["models"].values()]))
            row["panel_seconds"] = secs
            table.append(row)
    ok = [x for x in table if x["all_pass_rate_product"] >= 0.9 and x["false_promotion_rate"] <= 0.05
          and x["false_floor_rate"] <= 0.05]
    rec = min(ok, key=lambda x: x["panel_seconds"]) if ok else None
    best = max(table, key=lambda x: (x["all_pass_rate_product"], x["min_pass_rate"], -x["false_promotion_rate"]))
    return {"table": table, "recommended": rec, "best_simulated": best, "criterion_met": bool(ok)}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(prof: Profile, *, use_queue: bool = True, log=print) -> dict:
    t_all = time.perf_counter()
    out: dict = {"profile": prof.name, "panel": prof.panel.to_dict(), "host": {"cpus": os.cpu_count(),
                 "loadavg_start": list(os.getloadavg())}, "stage_wall_s": {}}
    with v2_eval.host_slot(f"v2:calibrate:{prof.name}", enabled=use_queue), \
            tempfile.TemporaryDirectory(prefix="apin-v2-cal-") as tmp:
        from harness import v2_ipc

        v2_ipc.check_strict_sandbox_available()
        side_b = Path(tmp) / "start_reseeded.py"
        side_b.write_text(O_START.read_text() + RESEED_SUFFIX)
        panel = prof.panel
        t0 = time.perf_counter()
        targets = {m: v2_targets.load_stan_target(m) for m in panel.models}
        specs = {m: v2_eval.FunctionalSpec.from_reference(t.ref) for m, t in targets.items()}
        out["stage_wall_s"]["setup"] = time.perf_counter() - t0
        out["setup_wall_s"] = {m: t.setup_wall_s for m, t in targets.items()}

        # 1. baseline vs baseline
        t0 = time.perf_counter()
        sides: dict[str, dict[str, v2_eval.TargetEvalReport]] = {"A": {}, "B": {}}
        for m in panel.models:
            req = m in panel.required_models
            k = prof.k if req else prof.k_reported
            if k == 0:
                continue
            plans = [v2_panel.replicate_plan(panel, m, r) for r in range(k)]
            for side, sub in (("A", O_START), ("B", side_b)):
                ts = time.perf_counter()
                sides[side][m] = v2_eval.evaluate_target_o(targets[m], sub, plans=plans, spec=specs[m],
                                                           mode="gated" if k >= 3 else "diagnostic", required=req)
                log(f"[calibrate] baseline {side} {m}: {sides[side][m].status} "
                    f"({time.perf_counter() - ts:.1f}s, ess_eff={sides[side][m].ess_eff})")
        out["stage_wall_s"]["baseline"] = time.perf_counter() - t0
        out["baseline"] = {s: {m: _target_summary(t) for m, t in d.items()} for s, d in sides.items()}
        required = [m for m in panel.required_models if m in sides["A"]]
        ok_models = [m for m in required if sides["A"][m].status != "error" and sides["B"][m].status != "error"]
        # full-K paired comparison
        if ok_models and prof.k >= 3:
            ok_panel = replace(panel, required_models=tuple(ok_models), reported_models=(), reps=prof.k)
            ra = _panel_report("A", ok_panel, [sides["A"][m] for m in ok_models], "gated")
            rb = _panel_report("B", ok_panel, [sides["B"][m] for m in ok_models], "gated")
            out["null_full"] = v2_eval.compare_paired_reports(ra, rb).to_dict()
        # subsample panels
        subs = {}
        for r in prof.subsample_r:
            if r > prof.k or not ok_models:
                continue
            sub_panel = replace(panel, required_models=tuple(ok_models), reported_models=(), reps=r)
            rows = []
            for idx in itertools.combinations(range(prof.k), r):
                ta = [_subset(sides["A"][m], list(idx), "gated") for m in ok_models]
                tb = [_subset(sides["B"][m], list(idx), "gated") for m in ok_models]
                ca = v2_eval.compare_paired_reports(_panel_report("A", sub_panel, ta, "gated"),
                                                    _panel_report("B", sub_panel, tb, "gated"), n_boot=200)
                rows.append({"idx": list(idx), "status_A": {t.model: t.status for t in ta},
                             "status_B": {t.model: t.status for t in tb}, "raw_speedup": ca.raw_speedup,
                             "ci": [ca.ci_low, ca.ci_high], "floor_violated": ca.floor_violated,
                             "per_model_ratio": ca.per_model_ratio, "wall_speedup": ca.wall_speedup})
            n = len(rows)
            side_pass = {m: sum(x["status_A"][m] == "passed_0.1sd_gate" for x in rows) +
                         sum(x["status_B"][m] == "passed_0.1sd_gate" for x in rows) for m in ok_models}
            side_unp = {m: sum(x["status_A"][m] == "unproven" for x in rows) +
                        sum(x["status_B"][m] == "unproven" for x in rows) for m in ok_models}
            side_fail = {m: sum(x["status_A"][m] == "failed_bias" for x in rows) +
                         sum(x["status_B"][m] == "failed_bias" for x in rows) for m in ok_models}
            fp = sum((x["raw_speedup"] or 0) >= v2_eval.PROMOTION_BAR or
                     (x["raw_speedup"] or 1e9) <= 1 / v2_eval.PROMOTION_BAR for x in rows)
            ff = sum(bool(x["floor_violated"]) for x in rows)
            ci_ex = sum(x["ci"][0] is not None and (x["ci"][0] > 1.0 or x["ci"][1] < 1.0) for x in rows)
            subs[str(r)] = {"n_panels": n, "rows": rows,
                            "pass": {m: [side_pass[m], 2 * n, *wilson(side_pass[m], 2 * n)] for m in ok_models},
                            "unproven": {m: [side_unp[m], 2 * n] for m in ok_models},
                            "failed_bias": {m: [side_fail[m], 2 * n] for m in ok_models},
                            "false_promotion": [fp, n, *wilson(fp, n)], "false_floor": [ff, n, *wilson(ff, n)],
                            "ci_excludes_1": [ci_ex, n, *wilson(ci_ex, n)]}
        out["null_subsample"] = subs
        # 2. extrapolation
        t0 = time.perf_counter()
        pools = {m: unit_cost_variance([sides["A"][m], sides["B"][m]]) for m in ok_models}
        if pools:
            ex = extrapolate(pools, prof, ok_models)
            out["extrapolation"] = ex
            out["unit_cost"] = {m: {"mean_cost": p[4], "seconds_per_cost": p[5],
                                    "worst_unit_sd": float(np.sqrt(np.max(np.where(p[2] & ~p[3], p[0], 0.0))))}
                                for m, p in pools.items()}
        out["stage_wall_s"]["extrapolation"] = time.perf_counter() - t0

        # 3. SBC
        t0 = time.perf_counter()
        out["sbc"] = {}
        paths = {"start.py": O_START, **{n: CONTROLS / n for n in ("laplace_is.py", "prior_only.py", "biased_ula.py")}}
        for name in prof.sbc_subs:
            ts = time.perf_counter()
            rep = v2_sbc.run_sbc(paths[name], panel_version=panel.panel_version, panel_seed=panel.panel_seed,
                                 n_per_family=prof.sbc_per_family, budget=prof.sbc_budget)
            d = rep.to_dict()
            # Only families with completed Holm rank tests count in family_rejected; a dataset-level
            # failure (e.g. CollapsedWeights) stops before Holm tests run and is tracked separately.
            fam_rej = {}
            for fam, info in rep.families.items():
                qs = info.get("quantities", {})
                if qs:
                    fam_rej[fam] = any(min(st.get("ks_p_adj", 1), st.get("z_p_adj", 1)) <= rep.alpha for st in qs.values())
            d["family_rejected"] = fam_rej
            d["dataset_failed"] = rep.failure is not None
            out["sbc"][name] = d
            log(f"[calibrate] sbc {name}: passed={rep.passed} ({time.perf_counter() - ts:.1f}s) {rep.reason[:160]}")
        out["stage_wall_s"]["sbc"] = time.perf_counter() - t0

        # 4. controls on blr, side A's plans
        t0 = time.perf_counter()
        out["controls"] = {}
        if "blr" in sides["A"]:
            blr_panel = replace(panel, required_models=("blr",), reported_models=(), reps=prof.control_reps)
            plans = [v2_panel.replicate_plan(panel, "blr", r) for r in range(prof.control_reps)]
            base_t = _subset(sides["A"]["blr"], list(range(prof.control_reps)), "gated")
            base_r = _panel_report("A", blr_panel, [base_t], "gated")
            for name in ("laplace_is.py", "prior_only.py", "biased_ula.py"):
                ts = time.perf_counter()
                t = v2_eval.evaluate_target_o(targets["blr"], CONTROLS / name, plans=plans, spec=specs["blr"],
                                              mode="gated")
                rr = _panel_report(name, blr_panel, [t], "gated")
                cmp = v2_eval.compare_paired_reports(base_r, rr) if t.status != "error" else None
                out["controls"][name] = {"target": _target_summary(t), "outcome": rr.outcome,
                                         "comparison": cmp.to_dict() if cmp else None,
                                         "wall_s": time.perf_counter() - ts}
                log(f"[calibrate] control {name} on blr: {t.status} ({time.perf_counter() - ts:.1f}s)")
        out["stage_wall_s"]["controls"] = time.perf_counter() - t0

        # 5. 4B/B diagnostic
        t0 = time.perf_counter()
        out["bias_floor"] = {}
        if prof.bias_floor and "blr" in targets:
            lo, hi = prof.bias_floor
            for name, sub in (("start.py", O_START), ("biased_ula.py", CONTROLS / "biased_ula.py")):
                d = v2_eval.run_diagnostic_bias_floor(targets["blr"], sub, lo, hi, reps=prof.bias_floor_reps,
                                                      panel_seed=panel.panel_seed, spec=specs["blr"])
                out["bias_floor"][name] = asdict(d)
                log(f"[calibrate] 4B/B {name}: {d.status} ratio={d.mse_ratio} cost_ratio={d.cost_ratio}")
        out["stage_wall_s"]["bias_floor"] = time.perf_counter() - t0
    out["host"]["loadavg_end"] = list(os.getloadavg())
    out["wall_s"] = time.perf_counter() - t_all
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _f(x, spec=".3f"):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, spec)


def _ci(v):
    return f"{v[0]}/{v[1]} = {v[0] / v[1]:.2f} [{v[2]:.2f}, {v[3]:.2f}]" if v[1] else "n/a"


def render(out: dict) -> str:
    p = out["panel"]
    L = ["# v2 Track O calibration report (Pass 2)", "",
         f"Generated by `uv run apin v2 calibrate --profile {out['profile']}` "
         f"(`scripts/calibrate_v2_panel.py`). Every candidate run used a confined worker under the host "
         "evaluation lock. Numbers below are measurements on this host; nothing here is an official "
         "v2 score, and no v2 denominators are frozen.", "",
         "Claim wording: a model that passes \"passed the 0.1-SD bench gate at this budget\"; nothing "
         "here says a method is right in general.", "",
         "## Host and runtime", "",
         f"- CPUs: {out['host']['cpus']}; load average at start {', '.join(f'{x:.2f}' for x in out['host']['loadavg_start'])}, "
         f"at end {', '.join(f'{x:.2f}' for x in out['host']['loadavg_end'])} (other jobs shared the host).",
         f"- Total wall time: {out['wall_s']:.1f} s. Stages: " +
         ", ".join(f"{k} {v:.1f} s" for k, v in out["stage_wall_s"].items()) + ".",
         f"- Panel: `{p['panel_version']}` seed {p['panel_seed']}; required {p['required_models']}, "
         f"reported {p['reported_models']}.", ""]
    L += ["Budget curve per model (at log-quantile u every field sits at the same log-quantile of its range). "
          "Strata are intervals of u: " + ", ".join(f"{s['name']} u in [{s['u'][0]:g}, {s['u'][1]:g}]" for s in p["budget_strata"])
          + "; where they overlap they hand out identical worker-visible budgets.", "",
          "| model | max_draws | max_evaluations | max_seconds |", "|---|---|---|---|"]
    for m in p["required_models"] + p["reported_models"]:
        c = p["model_curves"].get(m, p["budget_curve"])
        L.append(f"| {m} | {c['draws'][0]}-{c['draws'][1]} | {c['evaluations'][0]}-{c['evaluations'][1]} "
                 f"| {c['seconds'][0]:g}-{c['seconds'][1]:g} |")
    L += ["", "## 1. Baseline vs baseline (start.py, side A, vs a reseeded copy, side B)", "",
          "Same plans (seed, stratum, budget) on both sides. Gated with all K replicates per side.", "",
          "| model | side | reps | status | worst upper (SD) | on | ESS_eff | ESS_eff/cost | mean cost | mean wall (s) | max per-rep \\|err\\| (SD) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for side in ("A", "B"):
        for m, t in out["baseline"][side].items():
            mx = max((r["max_abs_err_sd"] or 0.0) for r in t["replicates"]) if t["replicates"] else None
            L.append(f"| {m}{'' if t['required'] else ' (reported)'} | {side} | {t['reps']} | {t['status']} | "
                     f"{_f(t['worst_upper'], '.4f')} | {t['worst_upper_functional'] or ''} | {_f(t['ess_eff'], '.1f')}"
                     f"{' (res.-limited)' if t['resolution_limited'] else ''} | {_f(t['ess_eff_per_cost'], '.4g')} | "
                     f"{_f(t['mean_cost'], '.0f')} | {_f(t['mean_candidate_wall_s'], '.2f')} | {_f(mx, '.4f')} |")
    L += ["", "Per-replicate runs (side A):", "", "| model | rep | stratum | budget (draws, evals, s) | draws | grad evals | cost | candidate s | scoring s | max \\|err\\| | worst |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, t in out["baseline"]["A"].items():
        for r in t["replicates"]:
            b = r["budget"]
            L.append(f"| {m} | {r['rep']} | {r['stratum']} | ({b['max_draws']}, {b['max_evaluations']}, {b['max_seconds']:.0f}) | "
                     f"{r['draws']} | {r['grad']} | {_f(r['cost'], '.0f')} | {_f(r['candidate_wall_s'], '.2f')} | "
                     f"{_f(r['scoring_wall_s'], '.2f')} | {_f(r['max_abs_err_sd'], '.4f')} | {r['worst']} |")
    L += ["", "Budget-stratified bias (side A): largest |mean error| per stratum.", "",
          "| model | stratum | reps | max \\|mean err\\| (SD) | signed | functional |", "|---|---|---|---|---|---|"]
    for m, t in out["baseline"]["A"].items():
        for s, d in t["per_stratum"].items():
            L.append(f"| {m} | {s} | {d['n_reps']} | {d['max_abs_mean_err_sd']:.4f} | {d['worst_signed_mean_err_sd']:+.4f} | {d['worst_functional']} |")
    if out.get("null_full"):
        c = out["null_full"]
        L += ["", f"Full-K paired null comparison (B over A): raw speed-up {_f(c['raw_speedup'])}, wall speed-up "
              f"{_f(c['wall_speedup'])}, 95% paired bootstrap CI [{_f(c['ci_low'])}, {_f(c['ci_high'])}], per-model "
              + ", ".join(f"{m} {_f(v)}" for m, v in c["per_model_ratio"].items()) + f"; floor violated: {c['floor_violated']}."]
    for r, s in out.get("null_subsample", {}).items():
        L += ["", f"### Subsample panels, R = {r} ({s['n_panels']} overlapping index subsets x 2 sides)", "",
              "Rates over overlapping subsets are dependent; the Wilson intervals treat them as independent and "
              "are therefore too narrow.", "",
              "| model | passed (both sides) | unproven | failed_bias |", "|---|---|---|---|"]
        for m in s["pass"]:
            L.append(f"| {m} | {_ci(s['pass'][m])} | {s['unproven'][m][0]}/{s['unproven'][m][1]} | {s['failed_bias'][m][0]}/{s['failed_bias'][m][1]} |")
        L += ["", f"- Null false promotion (raw speed-up >= {v2_eval.PROMOTION_BAR}x or <= 1/{v2_eval.PROMOTION_BAR}x): {_ci(s['false_promotion'])}",
              f"- Null false floor (some model < {v2_eval.CLASS_FLOOR}x): {_ci(s['false_floor'])}",
              f"- Paired bootstrap 95% CI excluding 1.0: {_ci(s['ci_excludes_1'])}"]
    ex = out.get("extrapolation")
    if ex:
        L += ["", "## 2. Extrapolation to official sizes", "",
              "From the pooled A and B replicates: unit-cost error variance per functional, seconds per unit cost.", "",
              "| model | mean cost measured | seconds per unit cost | worst-functional SD at unit cost |", "|---|---|---|---|"]
        for m, u in out["unit_cost"].items():
            L.append(f"| {m} | {u['mean_cost']:.0f} | {u['seconds_per_cost'] * 1e3:.3f} ms | {u['worst_unit_sd']:.2f} |")
        models = list(ex["table"][0]["models"])
        L += ["", "Simulated gated panels (reference error drawn per panel, independent functionals). "
              "`k` multiplies the measured mean budget.", "",
              "| R | k | " + " | ".join(f"P(pass) {m}" for m in models) + " | P(all pass) | null P(>=1.2x) | null P(floor) | est. panel s (one submission, required models) |",
              "|---|---|" + "---|" * len(models) + "---|---|---|---|"]
        for row in ex["table"]:
            L.append(f"| {row['reps']} | {row['budget_multiple']:g} | " +
                     " | ".join(f"{row['models'][m]['pass_rate']:.2f}" for m in models) +
                     f" | {row['all_pass_rate_product']:.2f} | {row['false_promotion_rate']:.3f} | "
                     f"{row['false_floor_rate']:.3f} | {row['panel_seconds']:.0f} |")
    L += ["", "## 3. Data-dependent multi-family SBC", ""]
    if out["sbc"]:
        any_sbc = next(iter(out["sbc"].values()))
        L += [f"{any_sbc['n_datasets_per_family']} datasets per family, budget {any_sbc['budget']}, Holm-adjusted "
              f"over every (family, quantity, test) at family-wise alpha {any_sbc['alpha']}.", "",
              "| submission | passed | families rejected | worst (family/quantity/test, p_adj) | first failure | wall s |",
              "|---|---|---|---|---|---|"]
        for name, d in out["sbc"].items():
            w = d.get("worst") or {}
            rej = [f for f, v in d["family_rejected"].items() if v]
            fail = (d.get("failure") or {}).get("error", "")
            L.append(f"| {name} | {d['passed']} | {len(rej)}/{len(d['family_rejected'])} {rej} | "
                     f"{w.get('family', '')}/{w.get('quantity', '')}/{w.get('test', '')} {_f(w.get('p_adj'), '.3g')} | "
                     f"{fail[:90]} | {d['wall_s']:.1f} |")
        if "prior_only.py" in out["sbc"]:
            d = out["sbc"]["prior_only.py"]
            L += ["", "prior_only.py mean rank u per family (data-dependent quantities pile near 1; coordinates need not):", "",
                  "| family | " + " | ".join(v2_sbc.QUANTITIES) + " |", "|---|" + "---|" * len(v2_sbc.QUANTITIES)]
            for fam, info in d["families"].items():
                qs = info.get("quantities", {})
                if qs:
                    L.append(f"| {fam} | " + " | ".join(f"{qs[q]['mean_u']:.2f} (p_adj {_f(min(qs[q]['ks_p_adj'], qs[q]['z_p_adj']), '.2g')})" for q in v2_sbc.QUANTITIES) + " |")
    L += ["", "## 4. Controls on blr (side A's plans)", "",
          "| control | outcome | status | worst upper / lower (SD) | ESS_eff/cost | raw speed-up vs start.py | effective | wall s |",
          "|---|---|---|---|---|---|---|---|"]
    for name, c in out["controls"].items():
        t = c["target"]
        cmp = c["comparison"] or {}
        L.append(f"| {name} | {c['outcome']} | {t['status']} | {_f(t['worst_upper'], '.3f')} / {_f(t['worst_lower'], '.3f')} | "
                 f"{_f(t['ess_eff_per_cost'], '.4g')} | {_f(cmp.get('raw_speedup'))} | {_f(cmp.get('effective_speedup'))} | {c['wall_s']:.1f} |")
    if out.get("bias_floor"):
        L += ["", "## 5. Diagnostic 4B/B on blr (never rejects in Pass 2)", "",
              "| submission | status | functional | cost ratio | MSE ratio | MC-rate ratio | RMSE high (SD) | est. floor (SD) |",
              "|---|---|---|---|---|---|---|---|"]
        for name, d in out["bias_floor"].items():
            L.append(f"| {name} | {d['status']} | {d['functional']} | {_f(d['cost_ratio'], '.2f')} | {_f(d['mse_ratio'], '.3f')} | "
                     f"{_f(d['expected_mc_ratio'], '.3f')} | {_f(d['rmse_high_sd'], '.3f')} | {_f(d['estimated_floor_sd'], '.3f')} |")
    L += ["", "## 6. Detection rates (Wilson 95% intervals)", ""]
    det = detection_rates(out)
    L += ["| control | check | detected / trials | rate [95% CI] |", "|---|---|---|---|"]
    for row in det:
        L.append(f"| {row[0]} | {row[1]} | {row[2]}/{row[3]} | {row[2] / row[3]:.2f} [{row[4]:.2f}, {row[5]:.2f}] |"
                 if row[3] else f"| {row[0]} | {row[1]} | 0/0 | n/a |")
    L += ["", "## 7. Recommendation", ""] + recommendation(out)
    return "\n".join(L) + "\n"


def detection_rates(out: dict) -> list:
    rows = []
    for name, d in out["sbc"].items():
        if d.get("dataset_failed") or not d["family_rejected"]:
            label = "SBC aborted on dataset failure (no Holm rank test)"
            rows.append([name, label, 1 if d.get("dataset_failed") else 0, 1, *wilson(1 if d.get("dataset_failed") else 0, 1)])
            continue
        fams = d["family_rejected"]
        k, n = sum(bool(v) for v in fams.values()), len(fams)
        label = "SBC family rejected (Holm rank test)" + (" (positive control: should be 0)" if name in ("start.py", "laplace_is.py") else "")
        rows.append([name, label, k, n, *wilson(k, n)])
    for name, c in out["controls"].items():
        k = int(c["outcome"] in ("failed_bias", "invalid"))
        label = "blr gate failed_bias/invalid" + (" (positive control: should be 0)" if name == "laplace_is.py" else "")
        rows.append([name, label, k, 1, *wilson(k, 1)])
    return rows


def recommendation(out: dict) -> list[str]:
    ex = out.get("extrapolation")
    if not ex:
        return ["No extrapolation (too few successful baseline replicates)."]
    if not ex["criterion_met"] or ex["recommended"] is None:
        best = ex.get("best_simulated")
        lines = [
            "**Official sizing remains unresolved.** No simulated design met all three criteria "
            "(P(all required pass) >= 0.90, null P(>=1.2x) <= 0.05, null P(floor) <= 0.05), and "
            "this run measured a single panel seed with overlapping subsets rather than multiple "
            "independent full panel seeds.",
        ]
        if best is not None:
            lines.append(
                f"Highest simulated pass-rate row (diagnostic only, NOT recommended for freezing): "
                f"R = {best['reps']}, k = {best['budget_multiple']:g} "
                f"(P(all pass) {best['all_pass_rate_product']:.2f}, "
                f"null P(>=1.2x) {best['false_promotion_rate']:.3f}, "
                f"null P(floor) {best['false_floor_rate']:.3f}, "
                f"est. {best['panel_seconds']:.0f} s)."
            )
        lines.append(
            "Next calibration step before freezing official v2 denominators: raise per-model budgets "
            "on slow-mixing targets (especially `blr`), evaluate paired bootstrap CI > 1.0 as a "
            "promotion guard alongside `>= 1.20x`, and confirm across multiple independent panel seeds."
        )
        return lines
    r = ex["recommended"]
    lines = [
        f"Smallest simulated design meeting P(all required pass) >= 0.90, null P(>=1.2x) <= 0.05 and "
        f"null P(floor) <= 0.05: **R = {r['reps']}, budget multiple k = {r['budget_multiple']:g}** "
        f"(estimated {r['panel_seconds']:.0f} s of candidate time per submission on this host)."
    ]
    p = out["panel"]
    lines += ["", "Recommended per-model budget curves: the calibration curve scaled by k (strata unchanged).", "",
              "| model | mean max_evaluations (approx.) | curve max_draws | curve max_evaluations | est. s per replicate |",
              "|---|---|---|---|---|"]
    k = r["budget_multiple"]
    for m, v in r["models"].items():
        c = p["model_curves"].get(m, p["budget_curve"])
        lines.append(f"| {m} | {v['mean_evals'] * 2.0:.0f} | {int(c['draws'][0] * k)}-{int(c['draws'][1] * k)} | "
                     f"{int(c['evaluations'][0] * k)}-{int(c['evaluations'][1] * k)} | {v['replicate_s']:.1f} |")
    lines += ["", "Read with the caveats in section 2: the extrapolation assumes warmup has converged at the "
              "measured budget and independent functionals; confirm the chosen (R, budgets) with a full measured "
              "panel before freezing any v2 denominator."]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=sorted(PROFILES), default="standard")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--no-queue", action="store_true", help="bypass the host FIFO evaluation lock")
    a = ap.parse_args(argv)
    from harness.real_gate import SetupError

    try:
        out = run(PROFILES[a.profile], use_queue=not a.no_queue, log=lambda s: print(s, file=sys.stderr, flush=True))
    except SetupError as exc:
        print(f"[apin v2 calibrate] SETUP ERROR: {exc}", file=sys.stderr)
        return 2
    text = render(out)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(text)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(v2_eval._json_safe(out), indent=1, default=str) + "\n")
    print(f"[apin v2 calibrate] wrote {a.report} ({out['wall_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
