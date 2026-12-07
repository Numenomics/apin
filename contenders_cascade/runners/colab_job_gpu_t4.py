#!/usr/bin/env python3
"""Colab GPU T4 benchmark runner for Numenomics Cascade GPU posterior + amortized/SBI.

Profile labelling (V3_SPEC §4.2) is explicit and honest:

* ``timing_policy="cold_subprocess"`` (default): every scored replicate runs in a fresh
  ``python -m contenders_cascade.gpu_cascade`` worker via ``apin_eval.gpu_t4.run_cold_subprocess``
  (private, empty compilation caches; parent wall clock from launch to output in host memory).
  The worker uses the native Rust Vulkan (`wgpu` SHADER_F64) engine through
  ``libnumenomics_ffi.so`` whenever the target has a native form and passes the IS gate, and
  reports its device as ``vulkan:gpu:<adapter>``; otherwise it falls back to JAX/XLA. This runner
  itself never touches a CUDA API.
* ``timing_policy="warm_in_process_diagnostic"`` (``TIMING_POLICY`` env): one warm-up run, then
  in-process repeats. Never official.
* Before scoring, the exact log-density the cascade evaluates is FP64-parity-validated against
  the target's independent oracle (``apin_eval.gpu_t4.validate_gpu_target_fp64_diff``).

The arena is tagged ``profile="gpu-T4"`` ONLY when the host GPU is a T4, every worker ran on a
GPU device (``vulkan:gpu:*`` or an XLA ``gpu`` device), timing is cold-subprocess, and every case passed FP64 parity. Otherwise the profile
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
from contenders_cascade.gpu_cascade import (
    METHOD_ID,
    UnsupportedTargetError,
    _cuda_free_jax,
    classify_native_device,
    get_vulkan_ffi,
    log_weight_error,
    make_run_submission,
    native_vulkan_spec,
    run_gpu_cascade,
    vulkan_probe,
    worker_devices,
)
from contenders_cascade.sbi_contender import CascadeRepeatedSolver

TIMING_POLICIES = ("cold_subprocess", "warm_in_process_diagnostic")
OFFICIAL_PROFILE = "gpu-T4"
DTYPE = "float64"

GPU_T4_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=15.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=30.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=60.0, weight=1.0),
)


def _jax() -> Any:
    """CPU-only JAX (zero-CUDA policy shared with `gpu_cascade`), or None when unavailable."""
    try:
        jax = _cuda_free_jax()
    except (ImportError, UnsupportedTargetError):
        return None
    jax.config.update("jax_enable_x64", True)
    return jax


def _gpu_info() -> dict[str, Any]:
    jax = _jax()
    info: dict[str, Any] = {"jax_devices": [str(d) for d in jax.devices()] if jax is not None else []}
    info["vulkan_probe"] = vulkan_probe()
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception as exc:
        info["nvidia_smi_error"] = str(exc)
    return info


def _host_device_names() -> list[str]:
    """Native Vulkan device label (when probed) followed by any JAX/XLA devices."""
    names: list[str] = []
    probe = vulkan_probe()
    if probe:
        # honest label: a software / CPU Vulkan adapter is never reported as vulkan:gpu:
        usable = bool(probe.get("vulkan_available") and probe.get("shader_f64_supported"))
        label, _ = classify_native_device({"backend_used": "Vulkan" if usable else "CpuReference"}, probe)
        names.append(label)
    jax = _jax()
    if jax is not None:
        names += [f"{d.platform}:{getattr(d, 'device_kind', d)}" for d in jax.devices()]
    return names


def _on_gpu(devices: list[str]) -> bool:
    """True only for a hardware Vulkan GPU label (`gpu_cascade` never runs on CUDA, and its
    honest labels for CpuReference / software Vulkan never start with ``vulkan:gpu:``)."""
    return bool(devices) and all(d.lower().startswith("vulkan:gpu:") for d in devices)


_PARITY_REL_TOL = 1e-9  # FP64 Vulkan vs CPU FP64 log-weight agreement (relative, abs floor 1)
_PARITY_MEAN_TOL = 1e-6  # posterior-mean agreement in posterior-SD units


def vulkan_fp64_parity(target: Any, seed: int = 0) -> dict[str, Any]:
    """Backend-matched FP64 parity for native Vulkan results.

    Runs the exact native spec twice on identical proposals: once on the Vulkan path
    (`prefer_vulkan=True`) and once on the CPU FP64 reference (`prefer_vulkan=False`), then
    compares per-particle log-weights (= log-density differences on identical draws) and the
    posterior means. `device_label` is the honest label of the Vulkan run, so a scored row is
    parity-verified only when it executed on that same device.
    """
    base = {"backend": "native_vulkan", "passed": False}
    ffi = get_vulkan_ffi()
    if ffi is None:
        return {**base, "status": "skipped", "error": "native Vulkan library unavailable"}
    spec = native_vulkan_spec(target, seed)
    if spec is None:
        return {**base, "status": "skipped", "error": "target has no native Vulkan form"}
    try:
        d = int(spec["target"]["BayesianLogisticRegression"]["dim"])
        n = int(spec["config"]["n_particles"])
        x_v, lw_v, s_v = ffi.run(spec, n, d)
        ref = json.loads(json.dumps(spec))
        ref["config"]["prefer_vulkan"] = False
        x_c, lw_c, s_c = ffi.run(ref, n, d)
        device_label, hw_gpu = classify_native_device(s_v, ffi.probe())
    except Exception as exc:  # noqa: BLE001 - a parity crash is a parity failure, never silently skipped
        return {**base, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    ref_label, _ = classify_native_device(s_c, None)
    ref_backend = str(s_c.get("backend_used") or "")
    ref_is_cpu_ref = ref_label == "cpu:fp64" and ref_backend == "CpuReference(FP64)"
    same_draws = x_v.shape == x_c.shape and bool(np.array_equal(x_v, x_c))
    fin_v, fin_c = np.isfinite(lw_v), np.isfinite(lw_c)
    same_support = bool(np.array_equal(fin_v, fin_c))
    both = fin_v & fin_c
    if np.any(both):
        diff = np.abs(lw_v[both] - lw_c[both])
        max_abs = float(np.max(diff))
        max_rel = float(np.max(diff / np.maximum(1.0, np.abs(lw_c[both]))))
    else:
        max_abs = max_rel = float("inf")
    m_v = np.asarray(s_v.get("posterior_mean", []), dtype=np.float64)
    m_c = np.asarray(s_c.get("posterior_mean", []), dtype=np.float64)
    sd_c = np.sqrt(np.maximum(np.asarray(s_c.get("posterior_var", []), dtype=np.float64), 1e-300))
    mean_err = (float(np.max(np.abs(m_v - m_c) / sd_c))
                if m_v.shape == m_c.shape == sd_c.shape and m_v.size else float("inf"))
    passed = bool(
        hw_gpu and device_label.startswith("vulkan:gpu:")
        and ref_is_cpu_ref and same_draws and same_support
        and max_rel <= _PARITY_REL_TOL and mean_err <= _PARITY_MEAN_TOL
    )
    status = "passed" if passed else ("skipped" if not hw_gpu else "failed")
    return {
        **base,
        "status": status,
        "passed": passed,
        "device_label": device_label,
        "vulkan_hardware_gpu": hw_gpu,
        "backend_used": s_v.get("backend_used"),
        "reference_backend_used": s_c.get("backend_used"),
        "same_draws": same_draws,
        "same_support": same_support,
        "max_abs_lw_err": max_abs,
        "max_rel_lw_err": max_rel,
        "max_mean_err_sd": mean_err,
        **({"error": f"no confirmed hardware Vulkan GPU execution ({device_label})"} if not hw_gpu else {}),
    }


def fp64_parity(target: Any, dtype: str = DTYPE) -> dict[str, Any]:
    """FP64 parity of the exact JAX log-density the (CPU-only) JAX path runs vs the target's
    FP64 oracle. Applies only to results whose worker backend is ``jax``."""
    jax = _jax()
    if jax is None:
        return {"status": "skipped", "backend": "jax", "passed": False,
                "error": "CUDA-free JAX unavailable (not installed, or only a CUDA backend)"}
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
        return {"status": "error", "backend": "jax", "passed": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "passed" if rep.passed else "failed",
        "backend": "jax",
        "device_label": "cpu:jax",
        "passed": bool(rep.passed),
        "n_probes": len(rep.points),
        "max_abs_lp_diff_err": float(rep.max_abs_lp_diff_err),
        "max_rel_lp_diff_err": float(rep.max_rel_lp_diff_err),
        "max_abs_grad_err": float(rep.max_abs_grad_err),
        "max_rel_grad_err": float(rep.max_rel_grad_err),
        "failed_probes": [p.label for p in rep.points if not p.passed],
    }


def backend_parity_verified(parity: dict[str, Any], backend: str | None, devices: list[str]) -> bool:
    """A scored row is parity-verified only by the parity check of its own backend: the
    native Vulkan check (same device label) for ``native_vulkan``, the JAX check for ``jax``."""
    if not parity.get("passed") or backend is None or parity.get("backend") != backend:
        return False
    if backend == "native_vulkan":
        return bool(devices) and all(d == parity.get("device_label") for d in devices)
    return True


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

    Returns `(None, info)` for an `infra_miss` (missing T4 / non-GPU worker), which is excluded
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
            "backend": wmeta.get("backend"),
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
    *, telemetry_is_t4: bool, timing_policy: str, parity_all_passed: bool, workers_on_gpu: bool,
) -> tuple[str, bool, list[str]]:
    """`(profile, official, blockers)`; official `gpu-T4` requires every condition to hold."""
    blockers: list[str] = []
    if not telemetry_is_t4:
        blockers.append("host GPU is not an NVIDIA T4")
    if timing_policy != "cold_subprocess":
        blockers.append(f"timing policy {timing_policy!r} is not cold_subprocess")
    if not parity_all_passed:
        blockers.append("backend-matched FP64 parity did not verify every scored result")
    if not workers_on_gpu:
        blockers.append("scored workers did not all execute on a GPU device")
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
    host_devices = _host_device_names()
    print(f"[gpu_t4] Devices: {_gpu_info()} telemetry_gpu={telemetry.gpu_name} is_t4={telemetry.is_t4}", flush=True)
    out: dict[str, Any] = {
        "schema_version": "v2-colab-gpu-t4-cascade",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_info": _gpu_info(),
        "device_name": telemetry.gpu_name or (host_devices[0] if host_devices else None),
        "host_devices": host_devices,
        "telemetry": asdict(telemetry),
        "timing_policy": TIMING_POLICY,
        "target_scale": TARGET_SCALE,
    }

    print(f"\n=== posterior (Numenomics Cascade GPU, timing_policy={TIMING_POLICY}) ===", flush=True)
    targets = build_gpu_t4_targets(TARGET_SCALE)  # type: ignore[arg-type]
    case_specs = [t.build_case_spec() for t in targets]

    # FP64 parity is checked against the backend that actually produced each scored result
    # (native Vulkan vs CPU FP64 reference, or CPU-JAX vs the FP64 oracle), computed lazily.
    parity: dict[str, dict[str, dict[str, Any]]] = {t.case_id: {} for t in targets}

    def _parity_for(tgt: Any, backend: str | None) -> dict[str, Any]:
        if backend is None:
            return {"status": "skipped", "passed": False, "error": "worker backend unknown"}
        cache = parity[tgt.case_id]
        if backend not in cache:
            cache[backend] = vulkan_fp64_parity(tgt) if backend == "native_vulkan" else fp64_parity(tgt)
            print(f"  [fp64-parity:{backend}] {tgt.case_id}: {cache[backend]['status']}", flush=True)
        return cache[backend]

    parity_all_passed = True

    # Official eligibility is decided up-front; ineligible hosts still run as labelled diagnostics.
    require_t4 = telemetry.is_t4 and TIMING_POLICY == "cold_subprocess"
    subs = []
    per_case: list[dict[str, Any]] = []
    workers_on_gpu = True
    for c_idx, tgt in enumerate(targets):
        if TIMING_POLICY == "warm_in_process_diagnostic":
            t_w = time.perf_counter()
            _, meta_warm = run_gpu_cascade(tgt, seed=9000 + c_idx, dtype=DTYPE)
            print(f"  [warm-up, diagnostic only] {tgt.case_id}: {time.perf_counter() - t_w:.2f}s "
                  f"route={meta_warm.get('route')}", flush=True)
            workers_on_gpu = workers_on_gpu and _on_gpu(worker_devices(meta_warm))
        for rep in range(N_REPS):
            seed = 7000 + c_idx * 100 + rep
            if TIMING_POLICY == "cold_subprocess":
                sub, info = run_cold_replicate(tgt, seed, rep, telemetry=telemetry, require_t4=require_t4)
                workers_on_gpu = workers_on_gpu and _on_gpu(info["worker_devices"])
            else:
                sub, meta = make_run_submission(tgt, seed=seed, run_id=rep, dtype=DTYPE)
                info = {
                    "outcome": sub.status,
                    "backend": meta.get("backend") if meta else None,
                    "route": meta.get("route") if meta else None,
                    "n_charts": (meta.get("q0") or {}).get("K") if meta and isinstance(meta.get("q0"), dict) else None,
                    "diagnostic_status": meta.get("diagnostic_status") if meta else None,
                    "worker_devices": worker_devices(meta) if meta else host_devices,
                    "error": sub.error,
                }
            row_parity = _parity_for(tgt, info.get("backend")) if sub is not None else None
            row_verified = (row_parity is not None and backend_parity_verified(
                row_parity, info.get("backend"), list(info.get("worker_devices") or [])))
            if sub is not None:
                parity_all_passed = parity_all_passed and row_verified
            row = {"case_id": tgt.case_id, "rep": rep, "seed": seed, "timing_policy": TIMING_POLICY,
                   "status": sub.status if sub is not None else "infra_miss",
                   "wall_s": round(float(sub.wall_seconds), 4) if sub is not None else None,
                   "fp64_parity": row_parity["status"] if row_parity is not None else None,
                   "fp64_parity_backend_verified": row_verified, **info}
            per_case.append(row)
            if sub is not None:
                subs.append(sub)
            print(f"    rep={rep}: status={row['status']} wall={row['wall_s']} route={row.get('route')} "
                  f"devices={row.get('worker_devices')}", flush=True)

    parity_all_passed = parity_all_passed and bool(subs)
    profile, official, blockers = resolve_profile(
        telemetry_is_t4=telemetry.is_t4, timing_policy=TIMING_POLICY,
        parity_all_passed=parity_all_passed, workers_on_gpu=workers_on_gpu,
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
        "fp64_parity_all_passed": parity_all_passed,  # every scored row, its own backend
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
