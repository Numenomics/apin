"""Lane S, rewind part: grade agents on pre-registered bug fixes (pass rate and AUARC).

Each task (autoresearch/lanes/S/rewind/tasks.json) names a base fixture that fails a hidden v2
lane check and a reference fix that passes it:
  - lane C2 kernels (`init_kernel` + `transition`) run the C2 exact-draw invariance gate
    (harness/v2_lanes.py::check_c2_invariance) on the task's synthetic target;
  - lane C3 transports (`adapt_transport`, `forward`, `pullback_grad`, `inverse`) run one C3
    replicate (harness/v2_lanes.py::run_c3) on the task's synthetic target, whose parent-owned
    probes check the Jacobian log-determinant and the pulled-back gradient.
Every submission runs in the same confined workers as a v2 lane trial. AUARC (Area Under the
Accuracy-Resource Curve) ranks configurations that solve the same tasks with fewer resources.
The checks are pass/fail on synthetic shapes: they never produce a posterior score.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import shapes
from .models import ROOT
from .real_gate import SetupError

DEFAULT_TASKS_PATH = ROOT / "autoresearch" / "lanes" / "S" / "rewind" / "tasks.json"
TASKS_SCHEMA = 2
REWIND_LANES = ("C2", "C3")
C3_BUDGET = (400, 20_000, 120.0)  # (max_draws, max_evaluations, max_seconds) of the C3 replicate


@dataclass(frozen=True)
class RewindTask:
    task_id: str
    title: str
    kind: str  # "invariance_fix" (C2) | "transport_fix" (C3)
    lane: str  # "C2" or "C3": the v2 lane check the fixture runs
    base_submission: str
    reference_submission: str | None
    target_family: str
    dim: int
    rotated: bool
    seed: int
    n_chains: int = 48
    k_steps: int = 16
    adapt_draws: int = 100
    target_kwargs: dict[str, Any] | None = None
    resource_budget: float = 1.0


def load_tasks(path: Path = DEFAULT_TASKS_PATH) -> list[RewindTask]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != TASKS_SCHEMA:
        raise ValueError(f"{path}: expected schema_version {TASKS_SCHEMA}")
    out: list[RewindTask] = []
    for t in data.get("tasks", []):
        if t.get("lane") not in REWIND_LANES:
            raise ValueError(f"{path}: task {t.get('id')!r} must name lane C2 or C3, got {t.get('lane')!r}")
        out.append(
            RewindTask(
                task_id=str(t["id"]),
                title=str(t["title"]),
                kind=str(t["kind"]),
                lane=str(t["lane"]),
                base_submission=str(t["base_submission"]),
                reference_submission=t.get("reference_submission"),
                target_family=str(t["target_family"]),
                dim=int(t["dim"]),
                rotated=bool(t.get("rotated", True)),
                seed=int(t.get("seed", 20261121)),
                n_chains=int(t.get("n_chains", 48)),
                k_steps=int(t.get("k_steps", 16)),
                adapt_draws=int(t.get("adapt_draws", 100)),
                target_kwargs=dict(t.get("target_kwargs") or {}),
                resource_budget=float(t.get("resource_budget", 1.0)),
            )
        )
    return out


def _make_target(task: RewindTask) -> shapes.AnalyticTarget:
    kw = dict(task.target_kwargs or {})
    fam = task.target_family
    if fam == "gaussian_illcond":
        return shapes.IllCondGaussian(task.dim, task.seed, rotated=task.rotated, **kw)
    if fam == "funnel":
        return shapes.NealsFunnel(task.dim, task.seed, rotated=task.rotated, **kw)
    if fam == "banana":
        return shapes.Banana(task.dim, task.seed, rotated=task.rotated, **kw)
    if fam == "hybrid_rosenbrock":
        return shapes.HybridRosenbrock(task.dim, task.seed, rotated=task.rotated, **kw)
    if fam == "student_t":
        return shapes.StudentT(task.dim, task.seed, rotated=task.rotated, **kw)
    if fam == "mixture_crossable":
        return shapes.GaussianMixture(task.dim, task.seed, rotated=task.rotated, **kw)
    raise ValueError(f"unknown rewind target_family: {fam!r}")


def _run_check(task: RewindTask, target: shapes.AnalyticTarget, sub: Path, *, strict_sandbox: bool) -> dict:
    """{"passed", "reason", "detail"} of the task's lane check. A candidate failure is a failed
    check; a SetupError (this host cannot confine the worker) propagates."""
    from . import v2_lanes
    from .v2_eval import SYNTHETIC_COST_WEIGHTS, ApproxBudget

    if task.lane == "C2":
        rep = v2_lanes.check_c2_invariance(sub, seed=task.seed + 17, dim=task.dim, n_chains=task.n_chains,
                                           k_steps=task.k_steps, adapt_draws=task.adapt_draws,
                                           strict_sandbox=strict_sandbox, targets=[target])
        return {"passed": bool(rep.passed), "reason": rep.reason or "C2 invariance gate failed",
                "detail": {"targets": rep.targets}}
    draws, evals, seconds = C3_BUDGET
    try:
        res = v2_lanes.run_c3(target, sub, ApproxBudget(draws, evals, seconds), seed=task.seed + 17,
                              cost_weights=SYNTHETIC_COST_WEIGHTS, strict_sandbox=strict_sandbox)
    except SetupError:
        raise
    except Exception as exc:
        return {"passed": False, "reason": f"{type(exc).__name__}: {exc}"}
    return {"passed": True, "reason": "", "detail": {"n_draws": int(res.draws.shape[0])}}


def evaluate_rewind_task(
    task: RewindTask,
    submission_path: Path,
    *,
    resource_used: float = 0.0,
    strict_sandbox: bool = True,
) -> dict[str, Any]:
    """Run one submission file through its task's hidden lane check (C2 invariance or C3 probes)."""
    t0 = time.perf_counter()
    sub = Path(submission_path)
    if not sub.is_absolute():
        sub = (ROOT / sub).resolve()
    tgt = _make_target(task)
    try:
        check = _run_check(task, tgt, sub, strict_sandbox=strict_sandbox)
        return {
            "task_id": task.task_id,
            "title": task.title,
            "kind": task.kind,
            "lane": task.lane,
            "submission": str(sub),
            "passed": bool(check["passed"]),
            "invariance_passed": bool(check["passed"]),
            "emp_eff": 0.0,
            "resource_used": float(resource_used),
            "reason": "passed" if check["passed"] else check["reason"],
            "detail": check.get("detail", {}),
            "wall_s": round(time.perf_counter() - t0, 3),
        }
    except SetupError:
        raise
    except Exception as e:
        return {
            "task_id": task.task_id,
            "title": task.title,
            "kind": task.kind,
            "lane": task.lane,
            "submission": str(sub),
            "passed": False,
            "invariance_passed": False,
            "emp_eff": 0.0,
            "resource_used": float(resource_used),
            "reason": f"{type(e).__name__}: {e}",
            "wall_s": round(time.perf_counter() - t0, 3),
        }


def compute_auarc(results: list[dict[str, Any]], max_resource: float | None = None) -> float:
    """Compute Area Under Accuracy–Resource Curve (AUARC) in [0, 1].

    Each entry needs `passed: bool` and `resource_used: float >= 0`.
    Tasks solved earlier (lower resource) contribute proportionally more area under the
    step-function cumulative solve-rate curve over [0, R_max].
    """
    n = len(results)
    if n == 0:
        return 0.0
    r_max = float(max_resource) if max_resource is not None else max(
        max((float(r.get("resource_used", 0.0)) for r in results), default=1.0), 1.0
    )
    if r_max <= 0.0:
        return float(sum(1 for r in results if r.get("passed")) / n)
    solved_times = sorted(
        min(max(float(r.get("resource_used", 0.0)), 0.0), r_max)
        for r in results if r.get("passed")
    )
    # Exact integral of step function (1/n) * sum_i 1[t >= t_i] over [0, r_max], divided by r_max:
    # = (1/n) * sum_i (r_max - t_i) / r_max
    area = sum((r_max - t) / r_max for t in solved_times) / float(n)
    return round(float(area), 6)


def evaluate_suite(
    submissions_by_task: dict[str, Path] | None = None,
    *,
    mode: str = "reference",
    tasks_path: Path = DEFAULT_TASKS_PATH,
    resources_by_task: dict[str, float] | None = None,
    max_resource: float = 1.0,
    run_id: str = "calibration",
    out_dir: Path | None = None,
    strict_sandbox: bool = True,
) -> dict[str, Any]:
    """Run the lane S rewind suite (`mode='base'`, `'reference'`, or explicit `submissions_by_task`)."""
    tasks = load_tasks(tasks_path)
    results = []
    for task in tasks:
        if submissions_by_task and task.task_id in submissions_by_task:
            sub = Path(submissions_by_task[task.task_id])
        elif mode == "base":
            sub = Path(task.base_submission)
        elif mode == "reference" and task.reference_submission:
            sub = Path(task.reference_submission)
        else:
            continue
        r_used = float((resources_by_task or {}).get(task.task_id, 0.0))
        results.append(evaluate_rewind_task(task, sub, resource_used=r_used, strict_sandbox=strict_sandbox))

    n_passed = sum(1 for r in results if r["passed"])
    auarc = compute_auarc(results, max_resource=max_resource)
    report = {
        "lane": "S",
        "part": "rewind",
        "run_id": run_id,
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "passed": n_passed,
        "total": len(results),
        "pass_rate": round(n_passed / len(results), 4) if results else 0.0,
        "auarc": auarc,
        "results": results,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"rewind_{mode}.json").write_text(json.dumps(report, indent=2))
    return report
