"""The real-posterior gate: step 8 of auto-research.md as one call.

    load() -> dict                      autoresearch/real_gate.json, checked
    preflight(models) -> None           raise SetupError unless this machine can measure them
    run(submission, lane) -> dict       run and score a sampler file on the gate's models
    summarize(gate, rows, ...) -> dict  the per-model verdicts and counts, from `apin score` rows
    flywheel_fields(result) -> dict     what a verifier posts to the Flywheel, or None

A trial counts as its lane's frontier only when an independent verifier ran this gate on its
source and it passed the 0.1-SD bench gate on every required model, under the current gate `id`
(the Flywheel checks the id and the number of required models: REAL_GATE in
flywheel/src/index.ts). The required models are those the Stan NUTS reference passes at this
budget. The reported models are run and shown, but not required. To change either list, re-measure the reference at the step 8 budget and bump `id`
(the `reference` note in the JSON file says how).

`run` is `apin run logdensity` followed by `apin score --submission`: the same adapter, grid,
budgets, seeds, queue and gate statistics (harness/grid.py, harness/score.py, harness/gate.py).
Before the first rep it checks the machine (`preflight`). A model that cannot be measured here
raises SetupError: it says nothing about the sampler, so a verifier posts nothing and the trial
stays in the queue. A sampler that crashes or misses on a model the machine can measure is the
sampler's failure, and that result is posted.

Claim wording: a model "passed the 0.1-SD bench gate at this budget", never "is correct".
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from . import grid, models as models_mod, queue, reference, sampler, score, stan_library
from .models import ROOT

GATE_PATH = ROOT / "autoresearch" / "real_gate.json"
DEFAULT_WORK = ROOT / "runs" / "real_gate"
# Lanes whose transition kernel the judge supplies (judge.resolve_lane_submission). Their files
# hold only the adapt code, so the adapter must be told the lane (`--opt lane=` in step 8).
JUDGE_KERNEL_LANES = ("A1", "A4")
_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


class SetupError(RuntimeError):
    """This machine cannot measure the gate: a missing reference posterior or data file, or a
    model that does not build or load. It is no evidence about the sampler."""


def preflight(models: list[models_mod.Model], build_dir: Path = ROOT / "build") -> None:
    """Raise SetupError unless every model can be run and scored on this machine.

    Each model needs its reference posterior (models/reference/), and its BridgeStan library must
    build and load with its data: the same tree, model file and build directory the logdensity
    adapter and the scorer's lp__ use, so their builds afterwards are cache hits. Without this
    check the adapter's build error inside a rep is a FAILED rep, which the scorer reads as the
    sampler's failure, and a model without a reference is left out of the scores.
    """
    unreferenced = [m.name for m in models if not reference.path(m.name).is_file()]
    if unreferenced:
        raise SetupError(f"no reference posterior here for {', '.join(unreferenced)} (uv run apin reference build)")
    import bridgestan

    for m in models:
        try:
            lib = stan_library.build(stan_library.tree(), m.stan_file, build_dir)
            bridgestan.StanModel(str(lib), str(m.data_file()), warn=False)
        except Exception as exc:
            raise SetupError(f"{m.name} does not build or load here: {type(exc).__name__}: {exc}") from exc


def load(path: Path = GATE_PATH) -> dict:
    """The gate definition: `id`, `required` and `reported` models, `reps`, the `reference` note
    and the v2 release fields (`yardstick`, `lanes`, `algo_lanes`, `sbc_required`,
    `c2_invariance_required`), which the Flywheel's REAL_GATE mirrors."""
    raw = json.loads(Path(path).read_text())
    gid, reps = raw.get("id"), raw.get("reps")
    required, reported = list(raw.get("required") or []), list(raw.get("reported") or [])
    names = required + reported
    if not isinstance(gid, str) or not _ID.fullmatch(gid):
        raise ValueError(f"{path}: `id` must be 1-64 letters, digits, `.`, `_` or `-`, got {gid!r}")
    if not required or len(set(names)) != len(names) or not all(isinstance(m, str) and m for m in names):
        raise ValueError(f"{path}: `required` must be non-empty and no model may be listed twice")
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
        raise ValueError(f"{path}: `reps` must be a positive integer, got {reps!r}")
    yardstick = raw.get("yardstick", gid)
    if not isinstance(yardstick, str) or not _ID.fullmatch(yardstick):
        raise ValueError(f"{path}: `yardstick` must be 1-64 letters, digits, `.`, `_` or `-`, got {yardstick!r}")
    lanes, algo = list(raw.get("lanes") or []), list(raw.get("algo_lanes") or [])
    if not set(algo) <= set(lanes) or len(set(lanes)) != len(lanes):
        raise ValueError(f"{path}: `algo_lanes` must be a subset of `lanes`, each listed once")
    flags = {}
    for key in ("sbc_required", "c2_invariance_required"):
        val = raw.get(key, False)
        if not isinstance(val, bool):
            raise ValueError(f"{path}: `{key}` must be true or false, got {val!r}")
        flags[key] = val
    return {"id": gid, "required": required, "reported": reported, "reps": reps,
            "reference": str(raw.get("reference") or ""), "yardstick": yardstick, "lanes": lanes,
            "algo_lanes": algo, **flags}


def valid_label(label: str) -> bool:
    """A label is a directory name: 1-64 letters, digits, `.`, `_` or `-`, not `.` or `..`."""
    return bool(_ID.fullmatch(label)) and label.strip(".") != ""


def default_label(submission: Path, lane: str | None) -> str:
    """A label named after the file's content, so a rerun of the same file resumes its reps."""
    sha = hashlib.sha256(Path(submission).read_bytes()).hexdigest()[:12]
    return f"gate-{lane}-{sha}" if lane in JUDGE_KERNEL_LANES else f"gate-{sha}"


def run(
    submission: Path,
    lane: str | None = None,
    *,
    models: list[str] | None = None,
    reps: int | None = None,
    label: str | None = None,
    work_dir: Path | None = None,
    use_queue: bool = True,
    gate: dict | None = None,
    log=print,
) -> dict:
    """Run step 8 for one sampler file and return `summarize`'s result.

    `models` runs a subset (or other models) for a quick check: the result is then partial and
    never `ok`. So is a run with other `reps` than the gate's. Runs and scores go under
    `work_dir` (default runs/real_gate/<label>/), and a finished rep is reused when its file,
    seed and budget match (harness/grid.py). Raises SetupError, before any rep runs, when this
    machine cannot measure a selected model (`preflight`).
    """
    gate = gate or load()
    selected = list(dict.fromkeys(models)) if models else gate["required"] + gate["reported"]
    reps = gate["reps"] if reps is None else int(reps)
    submission = Path(submission).expanduser().resolve()
    label = label or default_label(submission, lane)
    if not valid_label(label):
        raise ValueError(f"label {label!r} is not a plain directory name")
    work =Path(work_dir) if work_dir else DEFAULT_WORK / label
    options = {"sampler": str(submission)}
    if lane in JUDGE_KERNEL_LANES:
        options["lane"] = str(lane)
    spec = ",".join(selected)
    s_obj = sampler.get("logdensity", sampler.Settings(build_dir=ROOT / "build", options=options))
    with queue.eval_slot(f"gate:{label}:{spec}", enabled=use_queue):
        preflight(models_mod.select(spec), ROOT / "build")
        grid.run_grid(s_obj, models_mod.select(spec), reps, work / "runs", label, log=log)
    g = score.declared(spec, reps, grid.BASE_SEED, ROOT / "build")
    scored = score.score(work / "runs", work / "scores", g, labels=[label], submissions={label: submission},
                         log=lambda *_: None)
    unscored = sorted(set(selected) - {r["model"] for r in scored["per_model"]})
    if unscored:  # never a verdict: a model that was not scored says nothing about the sampler
        raise SetupError(f"not scored here: {', '.join(unscored)}")
    result = summarize(gate, scored["per_model"], selected=selected, reps=reps)
    result.update(lane=lane, submission=str(submission), label=label, work_dir=str(work),
                  submission_sha256=hashlib.sha256(submission.read_bytes()).hexdigest())
    return result


def _finite(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 else None


def _geo_mean(vals: list[float | None]) -> float | None:
    if not vals or any(v is None for v in vals):
        return None
    return math.exp(sum(math.log(float(v)) for v in vals) / len(vals))


def summarize(gate: dict, rows: list[dict], *, selected: list[str] | None = None, reps: int | None = None) -> dict:
    """Count the verdicts of `apin score`'s per-model rows (score.per_model) against the gate.

    A model passed when its status is `right`. A selected model without a row was not scored and
    did not pass (`run` raises SetupError before it returns one). `required_total` is always the
    gate's full required count, so a subset can never report n of n. `ok` (every required model
    passed, on the full gate) is what a frontier needs.

    Also surfaces per-model and geometric-mean real-posterior efficiency (`ess_per_cost`,
    `ess_per_eval`, `ess_per_s`, `cost_to_gate`, `cost_to_ess`, and optional `speedup_vs_ref`
    when `gate["reference_ess_per_cost"]` is present) so passing trials are ranked on real
    posterior efficiency rather than synthetic proxy speed-ups alone.
    """
    full = gate["required"] + gate["reported"]
    selected = list(selected or full)
    reps = gate["reps"] if reps is None else reps
    by_model = {r["model"]: r for r in rows}
    ref_costs = gate.get("reference_ess_per_cost") if isinstance(gate.get("reference_ess_per_cost"), dict) else {}
    per_model = []
    for m in selected:
        r = by_model.get(m)
        status = r["status"] if r else "missing"
        passed = status == "right"
        epc = _finite(r.get("ess_per_cost")) if r and passed else None
        ref_epc = _finite(ref_costs.get(m)) if m in ref_costs else None
        per_model.append({
            "model": m,
            "required": m in gate["required"],
            "status": status,
            "passed": passed,
            "reason": (r.get("reason") or "") if r else "not scored",
            "ess_per_cost": epc,
            "ess_per_eval": _finite(r.get("ess_per_eval")) if r and passed else None,
            "ess_per_s": _finite(r.get("ess_per_s")) if r and passed else None,
            "cost_to_gate": _finite(r.get("cost_to_gate")) if r and passed else None,
            "cost_to_ess": _finite(r.get("cost_to_ess")) if r and passed else None,
            "overhead_ratio": _finite(r.get("overhead_ratio")) if r else None,
            "speedup_vs_ref": (epc / ref_epc) if (epc is not None and ref_epc is not None) else None,
        })
    required = [p for p in per_model if p["required"]]
    reported = [p for p in per_model if p["model"] in gate["reported"]]
    partial = set(selected) != set(full) or reps != gate["reps"]
    required_passed = sum(p["passed"] for p in required)
    ok = not partial and required_passed == len(gate["required"])
    ess = _geo_mean([p["ess_per_cost"] for p in required]) if ok else None
    ess_eval = _geo_mean([p["ess_per_eval"] for p in required]) if ok else None
    ess_s = _geo_mean([p["ess_per_s"] for p in required]) if ok else None
    speedup_ref = _geo_mean([p["speedup_vs_ref"] for p in required]) if ok else None
    return {
        "gate_id": gate["id"],
        "models": per_model,
        "required_passed": required_passed,
        "required_total": len(gate["required"]),
        "required_run": len(required),
        "reported_passed": sum(p["passed"] for p in reported),
        "reported_total": len(gate["reported"]),
        "reps": reps,
        "partial": partial,
        "ok": ok,
        # Geometric means over the required models, as the bench ranks: only when all passed.
        "real_ess_per_cost": ess,
        "real_ess_per_eval": ess_eval,
        "real_ess_per_s": ess_s,
        "real_speedup_vs_ref": speedup_ref,
    }


def summary_line(result: dict) -> str:
    """The one sentence to report. It never says correct, exact, unbiased or proven."""
    line = (f"{result['required_passed']} of {result['required_total']} required models passed "
            f"the 0.1-SD bench gate at this budget")
    if result.get("real_ess_per_cost") is not None:
        line += f" (geo ESS/cost={result['real_ess_per_cost']:.3g}"
        if result.get("real_speedup_vs_ref") is not None:
            line += f", {result['real_speedup_vs_ref']:.2f}x Stan ref"
        line += ")"
    if result["partial"]:
        line += (f" (partial run: {result['required_run']} of {result['required_total']} required models, "
                 f"{result['reps']} reps; it cannot qualify a frontier)")
    return line + f" [gate {result['gate_id']}]"


def table(result: dict) -> str:
    """A plain per-model table: model, role, verdict, ESS/cost, ESS/s, cost-to-gate and reason."""
    verdicts = {"right": "passed", "wrong": "failed", "unproven": "unproven", "missing": "not scored"}
    lines = [f"{'model':28s} {'role':9s} {'verdict':11s} {'ess/cost':>10s} {'ess/s':>9s} {'cost/gate':>10s}  reason"]
    for p in result["models"]:
        ess = f"{p['ess_per_cost']:.3g}" if p.get("ess_per_cost") is not None else "-"
        eps = f"{p['ess_per_s']:.3g}" if p.get("ess_per_s") is not None else "-"
        ctg = f"{p['cost_to_gate']:.3g}" if p.get("cost_to_gate") is not None else "-"
        role = "required" if p["required"] else "reported"
        lines.append(f"{p['model']:28s} {role:9s} {verdicts.get(p['status'], p['status']):11s} "
                     f"{ess:>10s} {eps:>9s} {ctg:>10s}  "
                     f"{' '.join(str(p['reason']).split())[:140]}")
    return "\n".join(lines)


def flywheel_fields(
    result: dict,
    *,
    verified_speedup: float | None = None,
    eval_digest: str | None = None,
    panel_version: str | None = None,
    sbc_passed: bool | None = None,
    invariance_passed: bool | None = None,
) -> dict | None:
    """The verifier-owned fields a verifier posts with its result, or None for a partial run
    (never posted).

    The gate fields come from `result` (this module's `summarize`): `real_gate`, the counts and
    the exact list of required models that passed (`real_models_passed`). The v2 verdict fields
    (`verified_speedup`, `eval_digest`, `panel_version`, `sbc_passed`, `invariance_passed`) come
    from the keyword arguments, or else from keys of the same name in `result`. A field that was
    not measured is left out, never guessed. The Flywheel accepts these only from the lease holder
    or a maintainer, and a trial is a frontier step only when all of them pass under the current
    gate id (and invariance on C2): it then passed the 0.1-SD bench gate at this budget.
    """
    if result.get("partial"):
        return None
    passed_models = sorted(p["model"] for p in result.get("models") or [] if p.get("required") and p.get("passed"))
    fields: dict = {"real_stan_passed": int(result["required_passed"]), "real_stan_total": int(result["required_total"]),
                    "real_gate": result["gate_id"], "real_models_passed": passed_models}
    if result.get("real_ess_per_cost") is not None:
        fields["real_ess_per_cost"] = float(result["real_ess_per_cost"])
    given = {"verified_speedup": verified_speedup, "eval_digest": eval_digest, "panel_version": panel_version,
             "sbc_passed": sbc_passed, "invariance_passed": invariance_passed}
    for key, val in given.items():
        val = result.get(key) if val is None else val
        if val is None:
            continue
        if key == "verified_speedup":
            num = float(val)
            if not math.isfinite(num) or num <= 0:
                raise ValueError(f"verified_speedup must be a finite number above 0, got {val!r}")
            fields[key] = num
        elif key in ("sbc_passed", "invariance_passed"):
            if not isinstance(val, bool):
                raise ValueError(f"{key} must be true or false, got {val!r}")
            fields[key] = val
        else:
            fields[key] = str(val)
    return fields


def metrics_summary(result: dict) -> dict:
    """A compact record for the verification result's metrics: the gate id and each model's status."""
    return {
        "id": result["gate_id"],
        "ok": bool(result["ok"]),
        "required_passed": result["required_passed"],
        "required_total": result["required_total"],
        "models": {p["model"]: p["status"] for p in result["models"]},
        "submission_sha256": result.get("submission_sha256"),
    }
