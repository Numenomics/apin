"""`gpu-T4` (16 GB Default) evaluation harness enforcing V3_SPEC Section 4.2.

Implements the four mandatory measurement rules:
1. Precision & FP64 diff validation: allows FP32, mixed precision, and FP64 equally;
   records effective & accumulation dtypes; validates log-density *differences*
   `lp(x_a) - lp(x_b)` and gradients against independent FP64 evaluation at
   representative and stiff points (catching FP32 cancellation / overflow).
2. Cold all-in timing: every measured invocation spawns a fresh subprocess with
   private, initially empty JAX/XLA and CUDA cache directories; parent timer
   starts at process launch and stops only when outputs sit in host memory.
3. Balanced A/B ordering & VM telemetry: alternates candidate-first and baseline-first
   per pair, records `nvidia-smi` GPU model/VRAM/clocks/throttle telemetry and
   software versions, distinguishes `infra_miss` (missing T4) from candidate OOM
   (`status="oom"` -> score 0).
4. Home vs. Colab split & external host scoring: local CPU checks (`JAX_PLATFORMS=cpu`)
   cost zero Colab credits and never reject GPU methods on CPU wall time; official
   GPU scores come from actual T4 outputs scored externally on the trusted host.
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from .contracts import RunStatus, RunSubmission
from .gpu_targets import GPUTarget, ProbePair

PrecisionMode = Literal["fp32", "mixed_fp32_fp64", "fp64"]
GPUOutcomeKind = Literal["ok", "infra_miss", "oom", "timeout", "crash", "invalid"]

# OOM signatures across JAX/XLA, CUDA, CuPy, and PyTorch.
OOM_SIGNATURES: tuple[str, ...] = (
    "RESOURCE_EXHAUSTED",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "OutOfMemoryError",
    "out of memory",
    "CUDNN_STATUS_ALLOC_FAILED",
    "XlaRuntimeError: RESOURCE_EXHAUSTED",
)


# ---------------------------------------------------------------------------
# Rule 1: Precision & FP64 log-density difference validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FP64DiffPointReport:
    """Validation result for one `(x_a, x_b)` probe pair."""

    label: str
    kind: str
    ref_lp_diff: float
    cand_lp_diff: float
    abs_lp_diff_err: float
    rel_lp_diff_err: float
    max_abs_grad_err: float
    rel_grad_err: float
    finite: bool
    passed: bool


@dataclass(frozen=True)
class FP64DiffValidationReport:
    """Aggregate FP64 log-density difference & gradient validation report."""

    case_id: str
    precision_mode: str
    effective_dtype: str
    accumulation_dtype: str
    passed: bool
    max_abs_lp_diff_err: float
    max_rel_lp_diff_err: float
    max_abs_grad_err: float
    max_rel_grad_err: float
    lp_diff_rtol: float
    lp_diff_atol: float
    grad_rtol: float
    grad_atol: float
    points: tuple[FP64DiffPointReport, ...]


def validate_fp64_diffs(
    target: GPUTarget,
    candidate_evals: Sequence[Mapping[str, Any]],
    *,
    precision_mode: str = "fp32",
    effective_dtype: str = "float32",
    accumulation_dtype: str = "float32",
    probes: Sequence[ProbePair] | None = None,
    lp_diff_rtol: float = 1e-3,
    lp_diff_atol: float = 1e-2,
    grad_rtol: float = 5e-3,
    grad_atol: float = 1e-2,
) -> FP64DiffValidationReport:
    """Validate pre-computed candidate `(lp_a, lp_b, grad_a)` against independent FP64 truth.

    Checking `lp(x_a) - lp(x_b)` cancels arbitrary additive normalizing constants while
    directly exposing catastrophic FP32 cancellation on large-N likelihood sums.
    """
    probe_list = tuple(probes) if probes is not None else target.probe_pairs()
    if len(candidate_evals) != len(probe_list):
        raise ValueError(f"expected {len(probe_list)} probe evaluations, got {len(candidate_evals)}")

    point_reports: list[FP64DiffPointReport] = []
    max_abs_lp = 0.0
    max_rel_lp = 0.0
    max_abs_g = 0.0
    max_rel_g = 0.0
    all_passed = True

    for probe, ev in zip(probe_list, candidate_evals):
        ref_lp_a, ref_grad_a = target.log_density_gradient(probe.x_a)
        ref_lp_b = target.log_density(probe.x_b)
        ref_diff = float(ref_lp_a - ref_lp_b)

        cand_lp_a = float(ev["lp_a"])
        cand_lp_b = float(ev["lp_b"])
        cand_grad_a = np.asarray(ev["grad_a"], dtype=np.float64)
        cand_diff = cand_lp_a - cand_lp_b

        is_finite = (
            math.isfinite(cand_lp_a)
            and math.isfinite(cand_lp_b)
            and math.isfinite(cand_diff)
            and cand_grad_a.shape == ref_grad_a.shape
            and bool(np.all(np.isfinite(cand_grad_a)))
        )

        if not is_finite:
            abs_lp_err = float("inf")
            rel_lp_err = float("inf")
            abs_g_err = float("inf")
            rel_g_err = float("inf")
            ok = False
        else:
            abs_lp_err = abs(cand_diff - ref_diff)
            rel_lp_err = abs_lp_err / max(abs(ref_diff), 1.0)
            g_diff = np.abs(cand_grad_a - ref_grad_a)
            abs_g_err = float(np.max(g_diff))
            ref_g_norm = float(np.linalg.norm(ref_grad_a))
            rel_g_err = float(np.linalg.norm(cand_grad_a - ref_grad_a)) / max(ref_g_norm, 1.0)

            lp_ok = abs_lp_err <= lp_diff_atol + lp_diff_rtol * abs(ref_diff)
            grad_ok = (abs_g_err <= grad_atol) or (rel_g_err <= grad_rtol)
            ok = bool(lp_ok and grad_ok)

        max_abs_lp = max(max_abs_lp, abs_lp_err)
        max_rel_lp = max(max_rel_lp, rel_lp_err)
        max_abs_g = max(max_abs_g, abs_g_err)
        max_rel_g = max(max_rel_g, rel_g_err)
        all_passed = all_passed and ok

        point_reports.append(
            FP64DiffPointReport(
                label=probe.label,
                kind=probe.kind,
                ref_lp_diff=ref_diff,
                cand_lp_diff=cand_diff,
                abs_lp_diff_err=abs_lp_err,
                rel_lp_diff_err=rel_lp_err,
                max_abs_grad_err=abs_g_err,
                rel_grad_err=rel_g_err,
                finite=is_finite,
                passed=ok,
            )
        )

    return FP64DiffValidationReport(
        case_id=target.case_id,
        precision_mode=precision_mode,
        effective_dtype=effective_dtype,
        accumulation_dtype=accumulation_dtype,
        passed=all_passed,
        max_abs_lp_diff_err=max_abs_lp,
        max_rel_lp_diff_err=max_rel_lp,
        max_abs_grad_err=max_abs_g,
        max_rel_grad_err=max_rel_g,
        lp_diff_rtol=lp_diff_rtol,
        lp_diff_atol=lp_diff_atol,
        grad_rtol=grad_rtol,
        grad_atol=grad_atol,
        points=tuple(point_reports),
    )


def validate_gpu_target_fp64_diff(
    target: GPUTarget,
    lp_and_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    precision_mode: str = "fp32",
    effective_dtype: str = "float32",
    accumulation_dtype: str = "float32",
    probes: Sequence[ProbePair] | None = None,
    lp_diff_rtol: float = 1e-3,
    lp_diff_atol: float = 1e-2,
    grad_rtol: float = 5e-3,
    grad_atol: float = 1e-2,
) -> FP64DiffValidationReport:
    """Evaluate `lp_and_grad_fn` at representative & stiff probe pairs and validate against FP64."""
    probe_list = tuple(probes) if probes is not None else target.probe_pairs()
    evals: list[dict[str, Any]] = []
    for probe in probe_list:
        lp_a, grad_a = lp_and_grad_fn(probe.x_a)
        lp_b, _ = lp_and_grad_fn(probe.x_b)
        evals.append({"lp_a": float(lp_a), "lp_b": float(lp_b), "grad_a": np.asarray(grad_a, dtype=np.float64)})
    return validate_fp64_diffs(
        target,
        evals,
        precision_mode=precision_mode,
        effective_dtype=effective_dtype,
        accumulation_dtype=accumulation_dtype,
        probes=probe_list,
        lp_diff_rtol=lp_diff_rtol,
        lp_diff_atol=lp_diff_atol,
        grad_rtol=grad_rtol,
        grad_atol=grad_atol,
    )


# ---------------------------------------------------------------------------
# Rule 2: Cold all-in subprocess timing with private, initially empty caches
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColdCachePaths:
    """Private, initially empty cache directories created per cold subprocess run."""

    root: Path
    jax_cache: Path
    cuda_cache: Path
    triton_cache: Path
    inductor_cache: Path
    all_initially_empty: bool


def build_cold_cache_env(
    base_env: Mapping[str, str] | None = None,
    *,
    cache_root: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], ColdCachePaths]:
    """Create private, initially empty JAX/XLA/CUDA/Triton cache dirs and return env dict."""
    root = Path(cache_root) if cache_root is not None else Path(tempfile.mkdtemp(prefix="apin_cold_cache_"))
    jax_cache = root / "jax_comp_cache"
    cuda_cache = root / "cuda_cache"
    triton_cache = root / "triton_cache"
    inductor_cache = root / "torch_inductor_cache"
    for d in (jax_cache, cuda_cache, triton_cache, inductor_cache):
        d.mkdir(parents=True, exist_ok=True)
    all_empty = all(not any(d.iterdir()) for d in (jax_cache, cuda_cache, triton_cache, inductor_cache))

    env = dict(os.environ if base_env is None else base_env)
    # Remove any inherited shared compilation cache overrides.
    for key in (
        "JAX_COMPILATION_CACHE_DIR",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
        "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        env.pop(key, None)

    env["JAX_COMPILATION_CACHE_DIR"] = str(jax_cache)
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    env["CUDA_CACHE_DISABLE"] = "0"
    env["CUDA_CACHE_PATH"] = str(cuda_cache)
    env["TRITON_CACHE_DIR"] = str(triton_cache)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache)
    if extra_env:
        env.update(extra_env)

    paths = ColdCachePaths(
        root=root,
        jax_cache=jax_cache,
        cuda_cache=cuda_cache,
        triton_cache=triton_cache,
        inductor_cache=inductor_cache,
        all_initially_empty=all_empty,
    )
    return env, paths


@dataclass(frozen=True)
class ColdSubprocessResult:
    """Result of one cold-cache subprocess invocation with parent-measured wall time."""

    returncode: int | None
    wall_seconds: float
    timed_out: bool
    stdout: str
    stderr: str
    caches_initially_empty: bool
    cache_root: str


def run_cold_subprocess(
    cmd: Sequence[str],
    *,
    timeout_s: float | None = None,
    cwd: str | Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    cleanup_caches: bool = True,
) -> ColdSubprocessResult:
    """Spawn a fresh subprocess with private empty caches and measure parent wall time.

    Parent timer starts immediately before process launch and stops only after
    process exit and output collection in host memory.
    """
    env, caches = build_cold_cache_env(extra_env=extra_env)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall = time.perf_counter() - t0
        return ColdSubprocessResult(
            returncode=proc.returncode,
            wall_seconds=wall,
            timed_out=False,
            stdout=proc.stdout,
            stderr=proc.stderr,
            caches_initially_empty=caches.all_initially_empty,
            cache_root=str(caches.root),
        )
    except subprocess.TimeoutExpired as exc:
        wall = time.perf_counter() - t0
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return ColdSubprocessResult(
            returncode=None,
            wall_seconds=wall,
            timed_out=True,
            stdout=out,
            stderr=err,
            caches_initially_empty=caches.all_initially_empty,
            cache_root=str(caches.root),
        )
    finally:
        if cleanup_caches:
            shutil.rmtree(caches.root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Rule 3: Balanced A/B ordering, VM telemetry, infra_miss vs candidate OOM
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ABRunSlot:
    """One scheduled run in a balanced A/B comparison."""

    pair_index: int
    order_in_pair: int  # 0 = first, 1 = second
    pair_order_label: str  # "baseline_first" or "candidate_first"
    method_id: str
    role: Literal["baseline", "candidate"]
    seed: int


def balanced_ab_schedule(
    *,
    n_pairs: int,
    baseline_id: str,
    candidate_id: str,
    base_seed: int = 202604,
) -> tuple[ABRunSlot, ...]:
    """Generate a balanced A/B schedule alternating baseline-first and candidate-first per pair.

    Pair 0: (baseline, candidate), Pair 1: (candidate, baseline), Pair 2: (baseline, candidate), ...
    Both methods receive identical per-pair seed `base_seed + pair_index`.
    """
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be >= 1, got {n_pairs}")
    slots: list[ABRunSlot] = []
    for p in range(n_pairs):
        seed = base_seed + p
        if p % 2 == 0:
            order = ((baseline_id, "baseline"), (candidate_id, "candidate"))
            label = "baseline_first"
        else:
            order = ((candidate_id, "candidate"), (baseline_id, "baseline"))
            label = "candidate_first"
        for idx, (mid, role) in enumerate(order):
            slots.append(
                ABRunSlot(
                    pair_index=p,
                    order_in_pair=idx,
                    pair_order_label=label,
                    method_id=mid,
                    role=role,  # type: ignore[arg-type]
                    seed=seed,
                )
            )
    return tuple(slots)


@dataclass(frozen=True)
class GPUTelemetry:
    """Device identity, VRAM, clock/throttle telemetry, and software versions."""

    gpu_present: bool
    gpu_name: str | None
    vram_total_mb: float | None
    vram_used_mb: float | None
    sm_clock_mhz: float | None
    throttle_reasons: str | None
    driver_version: str | None
    python_version: str
    platform_str: str
    jax_version: str | None = None
    blackjax_version: str | None = None
    is_t4: bool = False


def collect_gpu_telemetry(
    *,
    nvidia_smi_output: str | None = None,
    allow_local_fallback: bool = True,
) -> GPUTelemetry:
    """Collect GPU device telemetry via `nvidia-smi` (or parse injected output for testing).

    Set `allow_local_fallback=False` when parsing remote worker telemetry so missing
    remote `nvidia-smi` output never silently falls back to the verifier host's GPU.
    """
    jax_ver: str | None = None
    blackjax_ver: str | None = None
    if allow_local_fallback:
        try:
            import importlib.metadata as meta

            for pkg, attr in (("jax", "jax"), ("blackjax", "blackjax")):
                try:
                    v = meta.version(pkg)
                except meta.PackageNotFoundError:
                    v = None
                if attr == "jax":
                    jax_ver = v
                else:
                    blackjax_ver = v
        except Exception:
            pass

    raw = nvidia_smi_output
    if raw is None and allow_local_fallback and shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,clocks.current.sm,clocks_throttle_reasons.active,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = proc.stdout.strip().splitlines()[0]
        except Exception:
            raw = None

    if not raw:
        return GPUTelemetry(
            gpu_present=False,
            gpu_name=None,
            vram_total_mb=None,
            vram_used_mb=None,
            sm_clock_mhz=None,
            throttle_reasons=None,
            driver_version=None,
            python_version=platform.python_version(),
            platform_str=platform.platform(),
            jax_version=jax_ver,
            blackjax_version=blackjax_ver,
            is_t4=False,
        )

    parts = [p.strip() for p in raw.split(",")]
    name = parts[0] if len(parts) > 0 and parts[0] else None

    def _flt(idx: int) -> float | None:
        if idx >= len(parts):
            return None
        try:
            return float(parts[idx])
        except ValueError:
            return None

    vram_total = _flt(1)
    vram_used = _flt(2)
    sm_clock = _flt(3)
    throttle = parts[4] if len(parts) > 4 else None
    driver = parts[5] if len(parts) > 5 else None
    is_t4 = bool(name and "T4" in name.upper())

    return GPUTelemetry(
        gpu_present=True,
        gpu_name=name,
        vram_total_mb=vram_total,
        vram_used_mb=vram_used,
        sm_clock_mhz=sm_clock,
        throttle_reasons=throttle,
        driver_version=driver,
        python_version=platform.python_version(),
        platform_str=platform.platform(),
        jax_version=jax_ver,
        blackjax_version=blackjax_ver,
        is_t4=is_t4,
    )


def classify_gpu_run_outcome(
    *,
    telemetry: GPUTelemetry,
    returncode: int | None,
    stderr: str,
    timed_out: bool,
    require_t4: bool = True,
    reported_oom: bool = False,
    worker_devices: Sequence[str] | None = None,
) -> tuple[GPUOutcomeKind, str | None]:
    """Classify a GPU benchmark run according to V3_SPEC Section 4.2 Rule 3.

    - Missing T4 or missing CUDA worker device when `require_t4=True` -> `infra_miss`
      (NOT a method failure; excluded from scoring).
    - Candidate OOM on an eligible T4 -> `oom` (method failure, scored 0).
    - Timeout -> `timeout` (method failure, scored 0).
    - Non-zero exit -> `crash` (method failure, scored 0).
    """
    if require_t4 and not telemetry.is_t4:
        gpu_desc = telemetry.gpu_name or "none"
        return "infra_miss", f"required T4 GPU unavailable (observed GPU: {gpu_desc})"

    if reported_oom or any(sig in stderr for sig in OOM_SIGNATURES):
        return "oom", "GPU out-of-memory on eligible T4 case (method failure -> score 0)"

    if timed_out:
        return "timeout", "cold subprocess timed out"

    if returncode != 0:
        tail = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit code {returncode}"
        return "crash", f"worker exited with code {returncode}: {tail}"

    if require_t4 and worker_devices is not None:
        has_cuda = any(("cuda" in d.lower() or "gpu" in d.lower()) for d in worker_devices)
        if not has_cuda:
            return "infra_miss", f"worker did not execute on CUDA/GPU device (devices={list(worker_devices)})"

    return "ok", None


# ---------------------------------------------------------------------------
# Rule 4: External host scoring bridge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUWorkerResult:
    """Structured raw output returned by a white-box GPU worker to the trusted host."""

    case_id: str
    method_id: str
    run_id: int
    pair_index: int
    pair_order_label: str
    precision_mode: str
    effective_dtype: str
    accumulation_dtype: str
    parent_wall_seconds: float
    worker_compile_and_run_seconds: float | None
    outcome: GPUOutcomeKind
    telemetry: GPUTelemetry
    draws: np.ndarray | None = None
    log_weights: np.ndarray | None = None
    probe_evals: tuple[dict[str, Any], ...] = ()
    error: str | None = None
    chains: np.ndarray | None = None
    warm_wall_seconds: float | None = None


def worker_result_to_submission(result: GPUWorkerResult) -> RunSubmission | None:
    """Convert a `GPUWorkerResult` into a `RunSubmission` for external `apin_eval.scorer`.

    Returns `None` when `result.outcome == "infra_miss"` so infrastructure misses
    (missing T4 VM) are never penalized as method failures. Candidate OOMs map to
    `RunSubmission(..., status="oom")` which `apin_eval.scorer` scores as `0`.
    """
    if result.outcome == "infra_miss":
        return None
    status_map: dict[GPUOutcomeKind, RunStatus] = {
        "ok": "ok",
        "oom": "oom",
        "timeout": "timeout",
        "crash": "crash",
        "invalid": "invalid",
    }
    status = status_map[result.outcome]
    return RunSubmission(
        case_id=result.case_id,
        method_id=result.method_id,
        run_id=result.run_id,
        wall_seconds=result.parent_wall_seconds,
        status=status,
        draws=result.draws if status == "ok" else None,
        log_weights=result.log_weights if status == "ok" else None,
        error=result.error,
        chains=result.chains if status == "ok" else None,
        warm_wall_seconds=result.warm_wall_seconds,
    )
