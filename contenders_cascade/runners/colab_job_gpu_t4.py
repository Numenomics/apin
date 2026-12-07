#!/usr/bin/env python3
"""Colab GPU T4 benchmark runner for Numenomics Cascade GPU posterior + amortized/SBI.

Profile labelling (V3_SPEC §4.2) is explicit and honest:

* ``timing_policy="cold_subprocess"`` (default): every scored replicate runs in a fresh
  ``python -m contenders_cascade.gpu_cascade`` worker via ``apin_eval.gpu_t4.run_cold_subprocess``
  (private, empty JAX/CUDA caches; parent wall clock from launch to output in host memory).
* ``timing_policy="warm_in_process_diagnostic"`` (``TIMING_POLICY`` env): one warm-up run, then
  in-process repeats. Never official.
* Before scoring, the exact log-density the cascade evaluates is FP64-parity-validated against
  the target's independent oracle (``apin_eval.gpu_t4.validate_gpu_target_fp64_diff``).

The arena is tagged ``profile="gpu-T4"`` ONLY when the host GPU is a T4, every worker ran on a
CUDA device, timing is cold-subprocess, and every case passed FP64 parity. Otherwise the profile
is ``"cold_subprocess_diagnostic"`` / ``"in_process_diagnostic"`` with ``official=False``, the
actual ``device_name``, ``timing_policy`` and the blocking reasons listed.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

WORK_DIR = Path(os.environ.get("WORK_DIR", "/content/work"))
APIN_ROOT = Path(os.environ.get("APIN_ROOT", str(WORK_DIR / "apin")))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/out.json"))
TIMING_POLICY = os.environ.get("TIMING_POLICY", "cold_subprocess")
TARGET_SCALE = os.environ.get("GPU_T4_SCALE", "t4")
RUN_SBI_ARENAS = os.environ.get("RUN_SBI_ARENAS", "1") != "0"
N_REPS = int(os.environ.get("GPU_T4_REPS", "2"))
COLD_TIMEOUT_S = float(os.environ.get("COLD_TIMEOUT_S", "900"))
if str(APIN_ROOT) not in sys.path:
    sys.path.insert(0, str(APIN_ROOT))

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_enable_x64", True)

from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.gpu_t4 import (
    classify_gpu_run_outcome,
    collect_gpu_telemetry,
    run_cold_subprocess,
    validate_gpu_target_fp64_diff,
)
from apin_eval.gpu_targets import build_gpu_t4_targets, make_jax_log_density
from apin_eval.sbi import (
    build_amortized_families,
    build_sbi_families,
    evaluate_amortized_family,
    evaluate_sbi_family,
    meter_training,
)
from apin_eval.scorer import score_benchmark
from contenders_cascade.gpu_cascade import METHOD_ID, log_weight_error, make_run_submission, run_gpu_cascade
from contenders_cascade.sbi_contender import CascadeRepeatedSolver

TIMING_POLICIES = ("cold_subprocess", "warm_in_process_diagnostic")
OFFICIAL_PROFILE = "gpu-T4"
DTYPE = "float64"

GPU_T4_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=15.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=30.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=60.0, weight=1.0),
)


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"jax_devices": [str(d) for d in jax.devices()]}
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception as exc:
        info["nvidia_smi_error"] = str(exc)
    return info


def _jax_device_names() -> list[str]:
    return [f"{d.platform}:{getattr(d, 'device_kind', d)}" for d in jax.devices()]


def _on_cuda(devices: list[str]) -> bool:
    return any(("cuda" in d.lower() or "gpu" in d.lower()) for d in devices)


def fp64_parity(target: Any, dtype: str = DTYPE) -> dict[str, Any]:
    """FP64 parity of the exact JAX log-density the cascade runs vs the target's FP64 oracle."""
    try:
        vg = jax.jit(jax.value_and_grad(make_jax_log_density(target, dtype=dtype)))

        def lp_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            v, g = vg(np.asarray(x, dtype=np.float64 if dtype == "float64" else np.float32))
            return float(v), np.asarray(g, dtype=np.float64)

        rep = validate_gpu_target_fp64_diff(
            target, lp_and_grad,
            precision_mode="fp64" if dtype == "float64" else "fp32",
            effective_dtype=dtype, accumulation_dtype=dtype,
        )
    except Exception as exc:  # a parity crash is a parity failure, never silently skipped
        return {"status": "error", "passed": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "passed" if rep.passed else "failed",
        "passed": bool(rep.passed),
        "n_probes": len(rep.points),
        "max_abs_lp_diff_err": float(rep.max_abs_lp_diff_err),
        "max_rel_lp_diff_err": float(rep.max_rel_lp_diff_err),
        "max_abs_grad_err": float(rep.max_abs_grad_err),
        "max_rel_grad_err": float(rep.max_rel_grad_err),
        "failed_probes": [p.label for p in rep.points if not p.passed],
    }


def _last_json_line(text: str) -> dict[str, Any] | None:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def run_cold_replicate(
    tgt: Any, seed: int, run_id: int, *, telemetry: Any, require_t4: bool, scale: str = TARGET_SCALE,
) -> tuple[RunSubmission | None, dict[str, Any]]:
    """One scored replicate in a fresh cold-cache worker; parent-metered wall time.

    Returns `(None, info)` for an `infra_miss` (missing T4 / non-CUDA worker), which is excluded
    from scoring rather than penalized.
    """
    with tempfile.TemporaryDirectory(prefix="cascade_cold_") as tmp:
        npz = Path(tmp) / "out.npz"
        env = {
            "PYTHONPATH": os.pathsep.join(filter(None, [str(APIN_ROOT), os.environ.get("PYTHONPATH", "")])),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
        res = run_cold_subprocess(
            [sys.executable, "-m", "contenders_cascade.gpu_cascade", "--case", tgt.case_id,
             "--scale", scale, "--seed", str(seed), "--dtype", DTYPE, "--out", str(npz)],
            timeout_s=COLD_TIMEOUT_S, cwd=APIN_ROOT, extra_env=env,
        )
        wmeta = _last_json_line(res.stdout) or {}
        devices = list(wmeta.get("worker_devices") or [])
        outcome, err = classify_gpu_run_outcome(
            telemetry=telemetry, returncode=res.returncode, stderr=res.stderr, timed_out=res.timed_out,
            require_t4=require_t4, worker_devices=devices if require_t4 else None,
        )
        info = {
            "outcome": outcome,
            "parent_wall_s": float(res.wall_seconds),
            "caches_initially_empty": bool(res.caches_initially_empty),
            "worker_devices": devices,
            "route": wmeta.get("route"),
            "n_charts": (wmeta.get("q0") or {}).get("K") if isinstance(wmeta.get("q0"), dict) else None,
            "diagnostic_status": wmeta.get("diagnostic_status"),
            "worker_wall_s": wmeta.get("wall_seconds"),
            "error": err,
        }
        if outcome == "infra_miss":
            return None, info
        status = outcome
        draws = lw = None
        if outcome == "ok":
            try:
                with np.load(npz) as z:
                    draws = np.asarray(z["draws"], dtype=np.float64)
                    lw = np.asarray(z["log_weights"], dtype=np.float64) if bool(z["has_log_weights"]) else None
            except Exception as exc:
                status, err = "crash", f"worker output unreadable: {type(exc).__name__}: {exc}"
            else:
                err = wmeta.get("output_error") or log_weight_error(lw, len(draws))
                if err is not None or not np.all(np.isfinite(draws)):
                    status, err, draws, lw = "invalid", err or "non-finite draws", None, None
        info.update(status=status, error=err)
        sub = RunSubmission(
            case_id=tgt.case_id, method_id=METHOD_ID, run_id=run_id, wall_seconds=float(res.wall_seconds),
            status=status, draws=draws if status == "ok" else None,  # type: ignore[arg-type]
            log_weights=lw if status == "ok" else None, error=err,
        )
        return sub, info


def resolve_profile(
    *, telemetry_is_t4: bool, timing_policy: str, parity_all_passed: bool, workers_on_cuda: bool,
) -> tuple[str, bool, list[str]]:
    """`(profile, official, blockers)`; official `gpu-T4` requires every condition to hold."""
    blockers: list[str] = []
    if not telemetry_is_t4:
        blockers.append("host GPU is not an NVIDIA T4")
    if timing_policy != "cold_subprocess":
        blockers.append(f"timing policy {timing_policy!r} is not cold_subprocess")
    if not parity_all_passed:
        blockers.append("FP64 parity validation did not pass on every case")
    if not workers_on_cuda:
        blockers.append("scored workers did not all execute on a CUDA device")
    official = not blockers
    if official:
        return OFFICIAL_PROFILE, True, blockers
    diag = "cold_subprocess_diagnostic" if timing_policy == "cold_subprocess" else "in_process_diagnostic"
    return diag, False, blockers


def main() -> int:
    t0 = time.perf_counter()
    if TIMING_POLICY not in TIMING_POLICIES:
        raise SystemExit(f"TIMING_POLICY must be one of {TIMING_POLICIES}, got {TIMING_POLICY!r}")
    telemetry = collect_gpu_telemetry()
    host_devices = _jax_device_names()
    print(f"[gpu_t4] Devices: {_gpu_info()} telemetry_gpu={telemetry.gpu_name} is_t4={telemetry.is_t4}", flush=True)
    out: dict[str, Any] = {
        "schema_version": "v2-colab-gpu-t4-cascade",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_info": _gpu_info(),
        "device_name": telemetry.gpu_name or (host_devices[0] if host_devices else None),
        "jax_devices": host_devices,
        "telemetry": asdict(telemetry),
        "timing_policy": TIMING_POLICY,
        "target_scale": TARGET_SCALE,
    }

    print(f"\n=== posterior (Numenomics Cascade GPU, timing_policy={TIMING_POLICY}) ===", flush=True)
    targets = build_gpu_t4_targets(TARGET_SCALE)  # type: ignore[arg-type]
    case_specs = [t.build_case_spec() for t in targets]

    parity: dict[str, dict[str, Any]] = {}
    for tgt in targets:
        parity[tgt.case_id] = fp64_parity(tgt)
        print(f"  [fp64-parity] {tgt.case_id}: {parity[tgt.case_id]['status']}", flush=True)
    parity_all_passed = all(p["passed"] for p in parity.values())

    # Official eligibility is decided up-front; ineligible hosts still run as labelled diagnostics.
    require_t4 = telemetry.is_t4 and TIMING_POLICY == "cold_subprocess"
    subs = []
    per_case: list[dict[str, Any]] = []
    workers_on_cuda = True
    for c_idx, tgt in enumerate(targets):
        if TIMING_POLICY == "warm_in_process_diagnostic":
            t_w = time.perf_counter()
            _, meta_warm = run_gpu_cascade(tgt, seed=9000 + c_idx, dtype=DTYPE)
            print(f"  [warm-up, diagnostic only] {tgt.case_id}: {time.perf_counter() - t_w:.2f}s "
                  f"route={meta_warm.get('route')}", flush=True)
            workers_on_cuda = workers_on_cuda and _on_cuda(host_devices)
        for rep in range(N_REPS):
            seed = 7000 + c_idx * 100 + rep
            if TIMING_POLICY == "cold_subprocess":
                sub, info = run_cold_replicate(tgt, seed, rep, telemetry=telemetry, require_t4=require_t4)
                workers_on_cuda = workers_on_cuda and _on_cuda(info["worker_devices"])
            else:
                sub, meta = make_run_submission(tgt, seed=seed, run_id=rep, dtype=DTYPE)
                info = {
                    "outcome": sub.status,
                    "route": meta.get("route") if meta else None,
                    "n_charts": meta.get("n_charts") if meta else None,
                    "diagnostic_status": meta.get("diagnostic_status") if meta else None,
                    "worker_devices": host_devices,
                    "error": sub.error,
                }
            row = {"case_id": tgt.case_id, "rep": rep, "seed": seed, "timing_policy": TIMING_POLICY,
                   "status": sub.status if sub is not None else "infra_miss",
                   "wall_s": round(float(sub.wall_seconds), 4) if sub is not None else None,
                   "fp64_parity": parity[tgt.case_id]["status"], **info}
            per_case.append(row)
            if sub is not None:
                subs.append(sub)
            print(f"    rep={rep}: status={row['status']} wall={row['wall_s']} route={row.get('route')} "
                  f"devices={row.get('worker_devices')}", flush=True)

    profile, official, blockers = resolve_profile(
        telemetry_is_t4=telemetry.is_t4, timing_policy=TIMING_POLICY,
        parity_all_passed=parity_all_passed, workers_on_cuda=workers_on_cuda,
    )
    card = score_benchmark(case_specs, subs, budgets=GPU_T4_BUDGETS, rungs=DEFAULT_RUNGS, expected_replicates=N_REPS)
    matrix: dict[str, dict[str, float | None]] = {}
    for rung in DEFAULT_RUNGS:
        matrix[rung.name] = {
            b.name: (None if card.scores.get((METHOD_ID, b.name, rung.name)) is None
                     else round(float(card.scores[(METHOD_ID, b.name, rung.name)]), 6))
            for b in GPU_T4_BUDGETS
        }
    def _avg_rung(rname: str) -> float:
        vals = [v for v in matrix[rname].values() if v is not None]
        return float(np.mean(vals)) if vals else 0.0

    s_exp, s_std, s_pre = _avg_rung("Exploratory"), _avg_rung("Standard"), _avg_rung("Precision")
    print(f"  => posterior/{profile}/gpu (official={official}): S_exp={s_exp:.4f} S_std={s_std:.4f} "
          f"S_pre={s_pre:.4f}", flush=True)
    if blockers:
        print(f"     NOT official gpu-T4: {blockers}", flush=True)
    print(f"     matrix={matrix}", flush=True)
    out["posterior_gpu_t4"] = {
        "arena": "posterior",
        "profile": profile,
        "official": official,
        "official_blockers": blockers,
        "device_name": out["device_name"],
        "timing_policy": TIMING_POLICY,
        "fp64_parity": parity,
        "fp64_parity_all_passed": parity_all_passed,
        "suite": "gpu",
        "method_id": METHOD_ID,
        "s_exploratory": round(s_exp, 6),
        "s_standard": round(s_std, 6),
        "s_precision": round(s_pre, 6),
        "matrix": matrix,
        "per_case": per_case,
        "note": "gpu_hier_500g_20k uses diagonal-Laplace reference in unmodified referee (reported separately).",
    }

    # 2. amortized & sbi arenas (n_sim=10000, n_eval=40 matching v3_baseline)
    for arena_name, build_fn, eval_fn in (
        ("amortized", build_amortized_families, evaluate_amortized_family),
        ("sbi", build_sbi_families, evaluate_sbi_family),
    ) if RUN_SBI_ARENAS else ():
        print(f"\n=== {arena_name} (CascadeRepeatedSolver, n_sim=10000, n_eval=40) ===", flush=True)
        try:
            fams = build_fn()
            fam_rows = []
            for idx, fam in enumerate(fams):
                method_obj, art = meter_training(CascadeRepeatedSolver, fam, train_budget=10000, seed=12000 + idx)
                rep = eval_fn(fam, [(method_obj, art)], n_eval=40, seed=22000 + idx)
                mrep = rep.method_reports[0]
                es = float(mrep.mean_energy_score)
                t_train = float(mrep.train_wall_seconds or 0.0)
                t_infer = float(mrep.mean_infer_wall_seconds)
                fam_rows.append({
                    "family_id": fam.family_id,
                    "mean_energy_score": round(es, 6),
                    "se_energy_score": round(float(mrep.se_energy_score), 6),
                    "train_wall_s": round(t_train, 3),
                    "infer_wall_s": round(t_infer, 5),
                    "total_k1000_s": round(t_train + 1000.0 * t_infer, 2),
                })
                print(
                    f"  {fam.family_id:<24} ES={es:.4f}±{mrep.se_energy_score:.4f} "
                    f"train={t_train:.2f}s infer={t_infer*1000:.2f}ms K1000={t_train+1000*t_infer:.1f}s",
                    flush=True,
                )
            mean_es = float(np.mean([r["mean_energy_score"] for r in fam_rows]))
            print(f"  => {arena_name} mean ES = {mean_es:.4f}", flush=True)
            out[arena_name] = {"mean_energy_score": round(mean_es, 6), "families": fam_rows}
        except Exception as exc:
            traceback.print_exc()
            out[arena_name] = {"error": f"{type(exc).__name__}: {exc}"}

    out["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote GPU-T4 results to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
