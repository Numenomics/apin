"""The v2 release: the real-posterior gate, its official panel, the baseline and the verdict.

    load() -> dict                                  autoresearch/real_gate.json, checked
    official_panel(gate) -> PanelSpec                the panel every trial and verifier runs
    evaluate(submission, lane, panel) -> report       gated v2 evaluation with SBC (and C2 invariance)
    baseline_report(lane, panel) -> (report, src)     the lane's start.py (or start_density_only.py) on the same panel
    verdict(gate, panel, baseline, candidate) -> dict the gate summary, speed-up and Flywheel fields
    run(submission, lane) -> dict                     all of the above for one file (step 8)
    summarize(gate, rows, ...) -> dict                per-model verdicts and counts
    flywheel_fields(result) -> dict                   what a verifier posts to the Flywheel, or None

A trial on a posterior lane (O, C1, C2, C3) counts as its lane's frontier only when an
independent verifier ran this gate on its source and posted `verified_speedup` with every required
model passed, fresh-data SBC passed and, on C2, exact-draw invariance passed, under the current
gate `id` (REAL_GATE in flywheel/src/index.ts). Every model runs on the official panel
(`official_panel`: the gate's models and reps, seeds and budgets from harness/v2_panel.py) through
the confined workers of harness/v2_eval.py. The speed-up is the paired ESS_eff-per-cost ratio
against the lane's own starting code (autoresearch/lanes/<lane>/start.py) on the same panel
(v2_eval.compare_paired_reports): a frozen `yardstick.json` when its release fingerprint matches,
else a cached or live run of start.py.

A density-only submission (`requires = []`) on lane O or C2 (v2_eval.DENSITY_ONLY_LANES) is
paired instead with the lane's gradient-free baseline `start_density_only.py` (frozen record
`yardstick_density_only.json`, its own cache key) and its trials carry the yardstick id
`<yardstick>.density_only`: a density-only speed-up is never measured against, or ranked with,
gradient-based Stan NUTS.

A model that cannot be measured on this machine (missing data, reference, cost price, build or
strict sandbox) raises SetupError: it says nothing about the submission, so a verifier posts
nothing and the trial stays in the queue.

Claim wording: a model "passed the 0.1-SD bench gate at this budget", never "is correct".
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from .models import ROOT

GATE_PATH = ROOT / "autoresearch" / "real_gate.json"
DEFAULT_WORK = ROOT / "runs" / "real_gate"
BASELINE_CACHE = ROOT / "build" / "v2_baselines"
YARDSTICK_FILE = "yardstick.json"
YARDSTICK_FILE_DENSITY_ONLY = "yardstick_density_only.json"
DENSITY_ONLY_SUFFIX = ".density_only"  # yardstick id suffix of density-only trials (never mixed with grad ones)
YARDSTICK_SCHEMA = "v2-yardstick-1"
DEFAULT_PANEL_SEED = 20261202
DEFAULT_SBC_DATASETS = 24
# v2 per-model status -> the gate's verdict words (summarize, table).
_STATUS = {"passed_0.1sd_gate": "right", "failed_bias": "wrong", "unproven": "unproven", "error": "error",
           "diagnostic_only": "unproven"}
_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


class SetupError(RuntimeError):
    """This machine cannot measure the gate: a missing reference posterior or data file, or a
    model that does not build or load. It is no evidence about the submission."""


def load(path: Path = GATE_PATH) -> dict:
    """The gate definition: `id`, `required` and `reported` models, `reps`, the `reference` note,
    the v2 release fields (`yardstick`, `lanes`, `algo_lanes`, `sbc_required`,
    `c2_invariance_required`), which the Flywheel's REAL_GATE mirrors, and the public panel
    (`panel_seed`, `sbc_datasets_per_family`)."""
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
    reported_reps = raw.get("reported_reps")
    if reported_reps is not None and (not isinstance(reported_reps, int) or isinstance(reported_reps, bool) or reported_reps < 1):
        raise ValueError(f"{path}: `reported_reps` must be a positive integer or null, got {reported_reps!r}")
    yardstick = raw.get("yardstick", gid)
    if not isinstance(yardstick, str) or not _ID.fullmatch(yardstick):
        raise ValueError(f"{path}: `yardstick` must be 1-64 letters, digits, `.`, `_` or `-`, got {yardstick!r}")
    lanes, algo = list(raw.get("lanes") or []), list(raw.get("algo_lanes") or [])
    if not set(algo) <= set(lanes) or len(set(lanes)) != len(lanes):
        raise ValueError(f"{path}: `algo_lanes` must be a subset of `lanes`, each listed once")
    seed = raw.get("panel_seed", DEFAULT_PANEL_SEED)
    sbc_n = raw.get("sbc_datasets_per_family", DEFAULT_SBC_DATASETS)
    for key, val in (("panel_seed", seed), ("sbc_datasets_per_family", sbc_n)):
        if not isinstance(val, int) or isinstance(val, bool) or val < (0 if key == "panel_seed" else 2):
            raise ValueError(f"{path}: `{key}` must be a non-negative integer (at least 2 SBC datasets), got {val!r}")
    flags = {}
    for key in ("sbc_required", "c2_invariance_required"):
        val = raw.get(key, False)
        if not isinstance(val, bool):
            raise ValueError(f"{path}: `{key}` must be true or false, got {val!r}")
        flags[key] = val
    return {"id": gid, "required": required, "reported": reported, "reps": reps,
            "reported_reps": reported_reps,
            "reference": str(raw.get("reference") or ""), "yardstick": yardstick, "lanes": lanes,
            "algo_lanes": algo, "panel_seed": seed, "sbc_datasets_per_family": sbc_n, **flags}


def valid_label(label: str) -> bool:
    """A label is a directory name: 1-64 letters, digits, `.`, `_` or `-`, not `.` or `..`."""
    return bool(_ID.fullmatch(label)) and label.strip(".") != ""


# ---------------------------------------------------------------------------
# The official panel, the evaluation and the baseline
# ---------------------------------------------------------------------------

def official_panel(gate: dict | None = None, *, panel_seed: int | None = None, models: list[str] | None = None,
                   reps: int | None = None, sbc_datasets_per_family: int | None = None):
    """The release's PanelSpec: panel_version = the gate id, the gate's required and reported
    models and reps, budgets, strata and per-model budget curves (v2_panel.MODEL_CURVES) from
    harness/v2_panel.py. `panel_seed` overrides the public
    seed (the Harbor verifier's hidden seed); `models` / `reps` make a partial panel (never a
    frontier: `summarize` marks it partial)."""
    from . import v2_panel

    gate = gate or load()
    required, reported = list(gate["required"]), list(gate["reported"])
    if models:
        sel = list(dict.fromkeys(models))
        required = [m for m in sel if m not in gate["reported"]]
        reported = [m for m in sel if m in gate["reported"]]
        if not required:
            required, reported = reported, []
    rep_count = int(gate["reps"] if reps is None else reps)
    rep_reported = gate.get("reported_reps") if reps is None else None
    return v2_panel.PanelSpec(
        panel_version=str(gate["id"]),
        panel_seed=int(gate.get("panel_seed", DEFAULT_PANEL_SEED) if panel_seed is None else panel_seed),
        required_models=tuple(required), reported_models=tuple(reported),
        reps=rep_count,
        reported_reps=int(rep_reported) if rep_reported is not None else None,
        model_curves=v2_panel.official_model_curves(required + reported),
        sbc_datasets_per_family=int(sbc_datasets_per_family or gate.get("sbc_datasets_per_family",
                                                                         DEFAULT_SBC_DATASETS)))


def is_official(gate: dict, panel) -> bool:
    """True when `panel` is the release's full panel: every required and reported model, the gate's
    reps (and reported_reps) and its SBC datasets per family (any seed: the Harbor verifier uses a
    hidden one). Any other panel is partial: never `ok`, never posted, never a verified speed-up."""
    full = set(gate["required"]) | set(gate["reported"])
    return (set(panel.models) == full and panel.reps == gate["reps"]
            and panel.reported_reps == gate.get("reported_reps")
            and panel.sbc_datasets_per_family == int(gate.get("sbc_datasets_per_family", DEFAULT_SBC_DATASETS)))


def release_digest(panel) -> str:
    """The v2 release fingerprint (harness/v2_fingerprint.py) of `panel` on this checkout: the
    `eval_digest` a verifier posts and the key of every frozen or cached baseline."""
    from . import v2_fingerprint

    return v2_fingerprint.release_fingerprint(panel)["digest"]


def evaluate(submission: Path, lane: str, panel, *, use_queue: bool = True, strict_sandbox: bool = True,
             job: str = "gate"):
    """The gated v2 evaluation of one file on `panel`, with SBC (and, on C2, the invariance gate)."""
    from . import v2_eval

    return v2_eval.evaluate_lane_v2(lane, Path(submission), panel=panel, mode="gated", sbc=True,
                                    use_queue=use_queue, strict_sandbox=strict_sandbox, job=f"{job}:{lane}")


def start_file(lane: str, root: Path = ROOT, *, density_only: bool = False) -> Path:
    """The lane's starting code: start.py, or with `density_only` the gradient-free baseline
    start_density_only.py (lanes O and C2, v2_eval.DENSITY_ONLY_LANES) that density-only
    submissions (requires = []) are measured against."""
    from . import v2_eval

    return Path(root) / "autoresearch" / "lanes" / lane / v2_eval.start_name(
        "density_only" if density_only else "grad")


def yardstick_file(lane: str, root: Path = ROOT, *, density_only: bool = False) -> Path:
    """The frozen baseline record of a lane and capability tier."""
    return (Path(root) / "autoresearch" / "lanes" / lane
            / (YARDSTICK_FILE_DENSITY_ONLY if density_only else YARDSTICK_FILE))


def yardstick_id(gate: dict, tier: str = "grad") -> str:
    """The yardstick a trial's speed-up is measured on: the release's, with DENSITY_ONLY_SUFFIX for
    a density-only trial (paired with start_density_only.py), so the two are never compared."""
    return str(gate["yardstick"]) + (DENSITY_ONLY_SUFFIX if tier == "density_only" else "")


def submission_tier(submission: Path, lane: str) -> str:
    """The capability tier a submission file declares (v2_eval.declared_requires, read statically);
    "grad" when it cannot be read statically (the run's handshake then decides, see run())."""
    from . import v2_eval

    return v2_eval.capability_tier(v2_eval.declared_requires(submission) or ["grad"], lane)


def _role(density_only: bool) -> str:
    return "start_density_only" if density_only else "start"


def yardstick_record(lane: str, panel, digest: str, report) -> dict:
    """A frozen baseline: the lane's start.py (or start_density_only.py) report on `panel`, bound
    to the release digest."""
    from . import v2_eval

    return {"schema": YARDSTICK_SCHEMA, "lane": lane, "role": _role(v2_eval.report_tier(report) == "density_only"),
            "eval_digest": digest, "panel": panel.to_dict(), "start_sha256": report.source_sha256,
            "report": report.to_dict()}


def _usable(rec: Any, lane: str, panel, digest: str, start_sha: str, density_only: bool = False):
    """The report of a frozen or cached baseline record when it binds to this release, else None."""
    from . import v2_eval

    if not (isinstance(rec, dict) and rec.get("schema") == YARDSTICK_SCHEMA and rec.get("lane") == lane
            and rec.get("role", "start") == _role(density_only)
            and rec.get("eval_digest") == digest and rec.get("panel") == panel.to_dict()
            and rec.get("start_sha256") == start_sha and isinstance(rec.get("report"), dict)):
        return None
    try:
        rep = v2_eval.report_from_dict(rec["report"])
    except (TypeError, ValueError, KeyError):
        return None
    if rep.lane != lane or rep.source_sha256 != start_sha or rep.mode != "gated" or rep.outcome != "passed":
        return None  # a start report that did not pass (a timeout, a host problem) is never reused
    if (v2_eval.report_tier(rep) == "density_only") != bool(density_only):
        return None
    return rep


def baseline_report(lane: str, panel, *, digest: str | None = None, frozen: Path | None = None,
                    cache_dir: Path | None = BASELINE_CACHE, use_queue: bool = True, strict_sandbox: bool = True,
                    root: Path = ROOT, density_only: bool = False):
    """(report, source) of the lane's starting code on `panel`; source is "frozen", "cached" or
    "live". A frozen record (default autoresearch/lanes/<lane>/yardstick.json) or a cached one is
    used only when its release digest, panel and start.py SHA-256 all match and its report
    passed; otherwise start.py is scored live on the same panel, and cached only if it passed.

    `density_only` uses the lane's gradient-free baseline instead: start_density_only.py, its
    frozen record yardstick_density_only.json and its own cache key, so the two never mix."""
    start = start_file(lane, root, density_only=density_only)
    if not start.is_file():
        raise SetupError(f"lane {lane} has no {'density-only ' if density_only else ''}starting code at {start}")
    start_sha = hashlib.sha256(start.read_bytes()).hexdigest()
    digest = digest or release_digest(panel)
    frozen = Path(frozen) if frozen is not None else yardstick_file(lane, root, density_only=density_only)
    tag = f"{lane}-density_only" if density_only else lane
    cached = (Path(cache_dir) / f"{tag}-{digest[:16]}-{panel.panel_version}-{panel.panel_seed}.json"
              if cache_dir is not None else None)
    for path, source in ((frozen, "frozen"), (cached, "cached")):
        if path is None or not path.is_file():
            continue
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rep = _usable(rec, lane, panel, digest, start_sha, density_only)
        if rep is not None:
            return rep, source
    rep = evaluate(start, lane, panel, use_queue=use_queue, strict_sandbox=strict_sandbox, job="baseline")
    from . import v2_eval

    if (cached is not None and rep.mode == "gated" and rep.source_sha256 == start_sha and rep.outcome == "passed"
            and (v2_eval.report_tier(rep) == "density_only") == bool(density_only)):
        tmp = None
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(f".{cached.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(yardstick_record(lane, panel, digest, rep)) + "\n", encoding="utf-8")
            os.replace(tmp, cached)  # atomic: a concurrent reader never sees half a record
        except OSError:
            if tmp is not None:
                tmp.unlink(missing_ok=True)  # a cache that cannot be written only costs a rerun
    return rep, "live"


def rows_from_report(report) -> list[dict]:
    """Per-model rows for `summarize` from a V2EvalReport: v2 statuses read as right / wrong /
    unproven / error, with each model's ESS_eff per cost and per second."""
    rows = []
    for t in report.targets:
        rows.append({"model": t.model, "status": _STATUS.get(t.status, t.status), "reason": t.reason or t.status,
                     "ess_per_cost": t.ess_eff_per_cost, "ess_per_s": t.ess_eff_per_s,
                     "cost_to_gate": t.mean_cost})
    return rows


def verdict(gate: dict, panel, baseline, candidate, *, digest: str, selected: list[str] | None = None,
            reps: int | None = None) -> dict:
    """The gate summary of `candidate` with its paired speed-up over `baseline` and every
    verifier-owned field. `passed` is True only when the comparison outcome is `passed`: every
    required model passed the 0.1-SD bench gate at this budget, SBC passed (and C2 invariance), the
    baseline is the lane's start.py and itself passed, and no required model is under the 0.5x
    class floor. A candidate that passed against a start report that did not pass gets outcome
    `unscorable`. `verified_speedup` is the raw paired speed-up, set only when `passed`."""
    from . import v2_eval

    res = summarize(gate, rows_from_report(candidate), selected=selected or list(panel.models),
                    reps=panel.reps if reps is None else reps)
    if not is_official(gate, panel):
        res.update(partial=True, ok=False)
    cmp = v2_eval.compare_paired_reports(baseline, candidate)
    sbc_ok = v2_eval.sbc_binds(candidate)
    inv_ok = v2_eval.lane_gate_binds(candidate) if candidate.lane in v2_eval.KERNEL_GATED_LANES else None
    outcome, reason = cmp.outcome, cmp.reason or candidate.reason
    if outcome == "passed" and baseline.outcome != "passed":
        # A ratio over a start report that did not itself pass the gate measures nothing.
        outcome = "unscorable"
        reason = (f"the starting code's report is {baseline.outcome}, not passed, on this panel: no speed-up "
                  f"is measured ({baseline.reason or 'see the baseline report'})")
    passed = (outcome == "passed" and sbc_ok and inv_ok is not False and res["ok"]
              and v2_eval.baseline_is_lane_start(baseline, candidate=candidate) and cmp.raw_speedup is not None
              and cmp.raw_speedup > 0)
    res.update(
        lane=candidate.lane, outcome=outcome, reason=reason, passed=bool(passed),
        raw_speedup=cmp.raw_speedup, effective_speedup=cmp.effective_speedup, wall_speedup=cmp.wall_speedup,
        ci_low=cmp.ci_low, ci_high=cmp.ci_high, floor_violated=cmp.floor_violated,
        per_model_ratio=cmp.per_model_ratio, per_model_ci=cmp.per_model_ci, promotes=bool(passed and cmp.promotes),
        verified_speedup=cmp.raw_speedup if passed else None,
        verified_ci_low=(cmp.ci_low if (passed and cmp.ci_low is not None and math.isfinite(cmp.ci_low) and cmp.ci_low > 0)
                         else None),
        eval_digest=digest, panel_version=panel.panel_version, sbc_passed=bool(sbc_ok),
        invariance_passed=inv_ok, source_sha256=candidate.source_sha256,
        candidate_outcome=candidate.outcome, baseline_outcome=baseline.outcome,
        capability_tier=v2_eval.report_tier(candidate), requires=candidate.requires,
        yardstick=yardstick_id(gate, v2_eval.report_tier(candidate)),
    )
    return res


def run(
    submission: Path,
    lane: str,
    *,
    models: list[str] | None = None,
    reps: int | None = None,
    label: str | None = None,
    work_dir: Path | None = None,
    use_queue: bool = True,
    gate: dict | None = None,
    panel_seed: int | None = None,
    log=print,
) -> dict:
    """Step 8 for one file: the gated evaluation on the official panel, the baseline and the
    verdict. `models` / `reps` run a partial panel for a quick check (never `ok`, never posted).
    The full candidate and baseline reports go under `work_dir` (default runs/real_gate/<label>/).
    Raises SetupError, before any candidate verdict, when this machine cannot measure the panel."""
    from . import v2_lanes

    if lane not in v2_lanes.LANES:
        raise ValueError(f"the real-posterior gate runs the posterior lanes {', '.join(v2_lanes.LANES)}, not {lane!r}")
    gate = gate or load()
    submission = Path(submission).expanduser().resolve()
    label = label or default_label(submission, lane)
    if not valid_label(label):
        raise ValueError(f"label {label!r} is not a plain directory name")
    work = Path(work_dir) if work_dir else DEFAULT_WORK / label
    panel = official_panel(gate, panel_seed=panel_seed, models=models, reps=reps)
    digest = release_digest(panel)
    log(f"[gate {gate['id']}] lane {lane}: {', '.join(panel.models)} x {panel.reps} reps, SBC "
        f"{panel.sbc_datasets_per_family}/family (release {digest[:16]})")
    from . import v2_eval

    # A density-only submission (requires = [] on lane O or C2) is measured against the lane's
    # gradient-free start_density_only.py, never against Stan NUTS. The tier is read from the file
    # first; the candidate's own handshake (its report's `requires`) is binding, and a baseline of
    # the other tier is replaced before the verdict.
    tier = submission_tier(submission, lane)

    def fetch_baseline(t: str):
        dens = t == "density_only"
        name = v2_eval.start_name(t)
        b, src = baseline_report(lane, panel, digest=digest, use_queue=use_queue, density_only=dens)
        log(f"[gate {gate['id']}] baseline autoresearch/lanes/{lane}/{name}: {src} ({b.outcome})")
        if b.outcome != "passed" and is_official(gate, panel):
            # The official panel: without a passing start report there is no verdict to give or post.
            raise SetupError(f"autoresearch/lanes/{lane}/{name} did not pass on the official panel "
                             f"({b.outcome}: {b.reason}); no speed-up can be measured here")
        return b, src

    base, source = fetch_baseline(tier)
    cand = evaluate(submission, lane, panel, use_queue=use_queue)
    if cand.requires is None:
        # No replicate reached the worker's handshake (the file failed before it): the static
        # declaration stands in, so the failed report pairs with the baseline already chosen.
        cand.requires = v2_eval.declared_requires(submission)
        cand.capability_tier = v2_eval.report_tier(cand)
    if v2_eval.report_tier(cand) != v2_eval.report_tier(base):
        base, source = fetch_baseline(v2_eval.report_tier(cand))
    selected = list(panel.models)
    full = list(gate["required"]) + list(gate["reported"])
    result = verdict(gate, panel, base, cand, digest=digest,
                     selected=selected if set(selected) != set(full) else None, reps=panel.reps)
    work.mkdir(parents=True, exist_ok=True)
    (work / "candidate_report.json").write_text(json.dumps(cand.to_dict()) + "\n", encoding="utf-8")
    (work / "baseline_report.json").write_text(json.dumps(base.to_dict()) + "\n", encoding="utf-8")
    result.update(submission=str(submission), label=label, work_dir=str(work), baseline_source=source,
                  submission_sha256=cand.source_sha256)  # the snapshot every replicate ran
    return result


def default_label(submission: Path, lane: str | None) -> str:
    """A label named after the lane and the file's content."""
    sha = hashlib.sha256(Path(submission).read_bytes()).hexdigest()[:12]
    return f"gate-{lane}-{sha}" if lane else f"gate-{sha}"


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
    verified_ci_low: float | None = None,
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
    given = {"verified_speedup": verified_speedup, "verified_ci_low": verified_ci_low,
             "eval_digest": eval_digest, "panel_version": panel_version,
             "sbc_passed": sbc_passed, "invariance_passed": invariance_passed}
    for key, val in given.items():
        val = result.get(key) if val is None else val
        if val is None:
            continue
        if key in ("verified_speedup", "verified_ci_low"):
            num = float(val)
            if not math.isfinite(num) or num <= 0:
                raise ValueError(f"{key} must be a finite number above 0, got {val!r}")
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
