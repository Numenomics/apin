"""ABBA interleaved gradient evaluation micro-benchmark harness.

Measures wall-time per `log_density_gradient` evaluation for two implementations `A` and `B`
using A-B-B-A (or alternating ABBA / BAAB) interleaved quartets. Within each quartet
`[A1, B1, B2, A2]`, any linear thermal or background clock drift `d(t) = alpha + beta * t`
has identical midpoint time for A `(t0 + t3) / 2` and B `(t1 + t2) / 2`, canceling linear drift
identically. Alternating `ABBA` and `BAAB` quartets further cancels quadratic curvature.

Supports:
- Python callable evaluators (`CallableGradEvaluator`)
- Direct BridgeStan C-ABI shared libraries (`BridgeStanGradEvaluator`, zero Python wrapper
  overhead inside the timed C-ABI call loop)
- Synthetic test targets (`make_synthetic_grad_evaluators`) for self-checks and CI smoke tests.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable

import numpy as np

from .rusage import current_process_max_rss_mb

ABBA_BENCH_SCHEMA = "apin.abba_grad_bench.v1"
InterleaveMode = Literal["abba", "abba-baab"]


@runtime_checkable
class GradEvaluator(Protocol):
    """Minimal protocol for one gradient evaluator benchmarked by the ABBA harness."""

    name: str
    dim: int

    def eval_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]: ...

    def eval_batch(self, thetas: np.ndarray) -> float:
        """Evaluate every row of `(N, dim)` float64 array `thetas` and return a scalar checksum."""
        ...

    def close(self) -> None: ...


class CallableGradEvaluator:
    """Adapter wrapping a Python `(theta) -> (lp, grad)` callable."""

    def __init__(
        self,
        name: str,
        fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
        dim: int,
    ) -> None:
        if int(dim) < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.name = str(name)
        self._fn = fn
        self.dim = int(dim)

    def eval_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = self._fn(np.asarray(theta, dtype=np.float64))
        return float(lp), np.asarray(g, dtype=np.float64)

    def eval_batch(self, thetas: np.ndarray) -> float:
        acc = 0.0
        fn = self._fn
        for i in range(thetas.shape[0]):
            lp, g = fn(thetas[i])
            acc += float(lp) + float(g[0])
        return acc

    def close(self) -> None:
        return None


class BridgeStanGradEvaluator:
    """Direct `ctypes` BridgeStan 2.9 `bs_log_density_gradient` evaluator (minimal overhead)."""

    def __init__(
        self,
        name: str,
        so_path: str | Path,
        data_path: str | Path | None = None,
        *,
        seed: int = 1,
        propto: bool = True,
        jacobian: bool = True,
    ) -> None:
        self.name = str(name)
        self.so_path = Path(so_path).resolve()
        if not self.so_path.is_file():
            raise FileNotFoundError(f"BridgeStan shared library not found: {self.so_path}")
        self._propto = bool(propto)
        self._jacobian = bool(jacobian)
        self._lib = ctypes.CDLL(str(self.so_path))

        self._lib.bs_model_construct.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self._lib.bs_model_construct.restype = ctypes.c_void_p
        self._lib.bs_model_destruct.argtypes = [ctypes.c_void_p]
        self._lib.bs_model_destruct.restype = None
        self._lib.bs_free_error_msg.argtypes = [ctypes.c_char_p]
        self._lib.bs_free_error_msg.restype = None
        self._lib.bs_param_unc_num.argtypes = [ctypes.c_void_p]
        self._lib.bs_param_unc_num.restype = ctypes.c_int
        self._lib.bs_log_density_gradient.argtypes = [
            ctypes.c_void_p,
            ctypes.c_bool,
            ctypes.c_bool,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self._lib.bs_log_density_gradient.restype = ctypes.c_int

        data_bytes: bytes | None = None
        if data_path is not None:
            dp = Path(data_path).resolve()
            data_bytes = dp.read_bytes() if dp.is_file() else str(data_path).encode("utf-8")

        err = ctypes.c_char_p()
        handle = self._lib.bs_model_construct(data_bytes, ctypes.c_uint(int(seed)), ctypes.byref(err))
        if not handle:
            msg = err.value.decode("utf-8", errors="replace") if err.value else "unknown error"
            if err.value:
                self._lib.bs_free_error_msg(err)
            raise RuntimeError(f"bs_model_construct failed for {self.so_path}: {msg}")
        self._handle: int | None = int(handle)
        self.dim = int(self._lib.bs_param_unc_num(ctypes.c_void_p(self._handle)))
        if self.dim < 1:
            self.close()
            raise RuntimeError(f"invalid BridgeStan unconstrained dim={self.dim} for {self.so_path}")
        self._grad_buf = np.empty(self.dim, dtype=np.float64)
        self._grad_ptr = self._grad_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._lp_box = ctypes.c_double(0.0)
        self._err_box = ctypes.c_char_p()

    def eval_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        if self._handle is None:
            raise RuntimeError("BridgeStanGradEvaluator is closed")
        x = np.ascontiguousarray(theta, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected theta shape ({self.dim},), got {x.shape}")
        x_ptr = x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._err_box.value = None
        rc = self._lib.bs_log_density_gradient(
            ctypes.c_void_p(self._handle),
            self._propto,
            self._jacobian,
            x_ptr,
            ctypes.byref(self._lp_box),
            self._grad_ptr,
            ctypes.byref(self._err_box),
        )
        if self._err_box.value:
            msg = self._err_box.value.decode("utf-8", errors="replace")
            self._lib.bs_free_error_msg(self._err_box)
            if rc != 0:
                raise RuntimeError(f"bs_log_density_gradient failed (rc={rc}): {msg}")
        elif rc != 0:
            raise RuntimeError(f"bs_log_density_gradient failed with rc={rc}")
        return float(self._lp_box.value), self._grad_buf.copy()

    def eval_batch(self, thetas: np.ndarray) -> float:
        if self._handle is None:
            raise RuntimeError("BridgeStanGradEvaluator is closed")
        fn = self._lib.bs_log_density_gradient
        handle = ctypes.c_void_p(self._handle)
        propto = self._propto
        jac = self._jacobian
        lp_ref = ctypes.byref(self._lp_box)
        grad_ptr = self._grad_ptr
        err_ref = ctypes.byref(self._err_box)
        lp_box = self._lp_box
        grad_buf = self._grad_buf
        free_err = self._lib.bs_free_error_msg
        err_box = self._err_box

        acc = 0.0
        for i in range(thetas.shape[0]):
            row = thetas[i]
            x_ptr = row.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            rc = fn(handle, propto, jac, x_ptr, lp_ref, grad_ptr, err_ref)
            if err_box.value:
                free_err(err_box)
                err_box.value = None
            if rc != 0:
                raise RuntimeError(f"bs_log_density_gradient failed at row {i} with rc={rc}")
            acc += float(lp_box.value) + float(grad_buf[0])
        return acc

    def close(self) -> None:
        if self._handle is not None:
            self._lib.bs_model_destruct(ctypes.c_void_p(self._handle))
            self._handle = None


@dataclass(frozen=True)
class ABBAQuartetResult:
    """Single ABBA (or BAAB) quartet measurement."""

    block_idx: int
    order: str
    a_ns_per_eval: float
    b_ns_per_eval: float
    a_runs_ns: tuple[float, float]
    b_runs_ns: tuple[float, float]
    diff_ns_per_eval: float  # a - b (positive => B is faster)
    b_over_a_speedup: float  # a / b (>1 => B is faster)
    a_over_b_speedup: float  # b / a (>1 => A is faster)
    checksum_a: float
    checksum_b: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_idx": self.block_idx,
            "order": self.order,
            "a_ns_per_eval": round(self.a_ns_per_eval, 3),
            "b_ns_per_eval": round(self.b_ns_per_eval, 3),
            "a_runs_ns": [round(x, 3) for x in self.a_runs_ns],
            "b_runs_ns": [round(x, 3) for x in self.b_runs_ns],
            "diff_ns_per_eval": round(self.diff_ns_per_eval, 3),
            "b_over_a_speedup": round(self.b_over_a_speedup, 6),
            "a_over_b_speedup": round(self.a_over_b_speedup, 6),
        }


@dataclass(frozen=True)
class ABBAParityReport:
    """Pre-benchmark numerical parity gate between A and B (including `eval_batch` vs `eval_grad`)."""

    n_probes: int
    max_abs_lp_diff: float
    max_abs_grad_diff: float
    passed: bool
    tolerance: float
    batch_parity_passed: bool = True
    max_abs_batch_diff: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_probes": self.n_probes,
            "max_abs_lp_diff": self.max_abs_lp_diff,
            "max_abs_grad_diff": self.max_abs_grad_diff,
            "batch_parity_passed": self.batch_parity_passed,
            "max_abs_batch_diff": self.max_abs_batch_diff,
            "passed": self.passed,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True)
class ABBABenchResult:
    """Aggregated ABBA interleaved gradient benchmark result."""

    name_a: str
    name_b: str
    dim: int
    mode: InterleaveMode
    n_blocks: int
    iters_per_slot: int
    warmup_iters: int
    seed: int
    median_a_ns: float
    median_b_ns: float
    mean_a_ns: float
    mean_b_ns: float
    median_b_over_a_speedup: float
    geomean_b_over_a_speedup: float
    ci95_b_over_a_speedup: tuple[float, float]
    median_diff_ns: float
    sign_test_p_value: float
    drift_a_pct: float
    drift_b_pct: float
    parity: ABBAParityReport
    max_rss_mb: float | None = None
    pinned_cpu: int | None = None
    quartets: tuple[ABBAQuartetResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": ABBA_BENCH_SCHEMA,
            "name_a": self.name_a,
            "name_b": self.name_b,
            "dim": self.dim,
            "mode": self.mode,
            "n_blocks": self.n_blocks,
            "iters_per_slot": self.iters_per_slot,
            "warmup_iters": self.warmup_iters,
            "seed": self.seed,
            "pinned_cpu": self.pinned_cpu,
            "max_rss_mb": self.max_rss_mb,
            "summary": {
                "median_a_ns_per_eval": round(self.median_a_ns, 3),
                "median_b_ns_per_eval": round(self.median_b_ns, 3),
                "mean_a_ns_per_eval": round(self.mean_a_ns, 3),
                "mean_b_ns_per_eval": round(self.mean_b_ns, 3),
                "median_b_over_a_speedup": round(self.median_b_over_a_speedup, 6),
                "geomean_b_over_a_speedup": round(self.geomean_b_over_a_speedup, 6),
                "ci95_b_over_a_speedup": [round(self.ci95_b_over_a_speedup[0], 6), round(self.ci95_b_over_a_speedup[1], 6)],
                "median_diff_ns_per_eval": round(self.median_diff_ns, 3),
                "sign_test_p_value": round(self.sign_test_p_value, 6),
                "drift_a_pct": round(self.drift_a_pct, 4),
                "drift_b_pct": round(self.drift_b_pct, 4),
            },
            "parity": self.parity.to_dict(),
            "quartets": [q.to_dict() for q in self.quartets],
        }


def _two_sided_sign_test_p(diffs: Sequence[float]) -> float:
    """Exact two-sided binomial sign-test p-value on non-zero paired differences."""
    nonzero = [d for d in diffs if d != 0.0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    k = min(sum(1 for d in nonzero if d > 0.0), sum(1 for d in nonzero if d < 0.0))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def _bootstrap_log_ratio_ci(
    ratios: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile bootstrap CI on geometric mean of positive paired ratios."""
    arr = np.asarray(ratios, dtype=np.float64)
    if arr.size == 0:
        return (math.nan, math.nan)
    if arr.size == 1:
        v = float(arr[0])
        return (v, v)
    logs = np.log(arr)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boot_means = np.mean(logs[idx], axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return (float(math.exp(lo)), float(math.exp(hi)))


def _linear_drift_pct(series: Sequence[float]) -> float:
    """Percent change from first to last fitted point via OLS slope over block index."""
    n = len(series)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    y = np.asarray(series, dtype=np.float64)
    xc = x - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    if denom <= 0.0:
        return 0.0
    slope = float(np.dot(xc, y - float(np.mean(y))) / denom)
    y0 = float(np.mean(y) - slope * np.mean(x))
    if abs(y0) <= 1e-12:
        return 0.0
    return 100.0 * (slope * (n - 1)) / y0


def check_grad_parity(
    eval_a: GradEvaluator,
    eval_b: GradEvaluator,
    *,
    n_probes: int = 8,
    seed: int = 1,
    tolerance: float = 1e-6,
    scale: float = 0.5,
) -> ABBAParityReport:
    """Verify `eval_a` and `eval_b` match on `(lp, grad)` shapes/values AND `eval_batch` checksums."""
    if eval_a.dim != eval_b.dim:
        raise ValueError(f"dimension mismatch: {eval_a.name}.dim={eval_a.dim} != {eval_b.name}.dim={eval_b.dim}")
    dim = eval_a.dim
    rng = np.random.default_rng(int(seed))
    probes = np.ascontiguousarray(rng.normal(0.0, float(scale), size=(max(1, int(n_probes)), dim)), dtype=np.float64)
    max_lp = 0.0
    max_g = 0.0
    ref_chk_a = 0.0
    ref_chk_b = 0.0
    for i in range(probes.shape[0]):
        lp_a, g_a_raw = eval_a.eval_grad(probes[i])
        lp_b, g_b_raw = eval_b.eval_grad(probes[i])
        g_a = np.asarray(g_a_raw, dtype=np.float64)
        g_b = np.asarray(g_b_raw, dtype=np.float64)
        if g_a.shape != (dim,) or g_b.shape != (dim,):
            raise ValueError(
                f"gradient shape mismatch on probe {i}: expected ({dim},), "
                f"got {eval_a.name}={g_a.shape}, {eval_b.name}={g_b.shape}"
            )
        if not (math.isfinite(lp_a) and math.isfinite(lp_b) and np.all(np.isfinite(g_a)) and np.all(np.isfinite(g_b))):
            return ABBAParityReport(
                n_probes=probes.shape[0],
                max_abs_lp_diff=math.inf,
                max_abs_grad_diff=math.inf,
                passed=False,
                tolerance=float(tolerance),
                batch_parity_passed=False,
                max_abs_batch_diff=math.inf,
            )
        max_lp = max(max_lp, abs(lp_a - lp_b))
        max_g = max(max_g, float(np.max(np.abs(g_a - g_b))))
        ref_chk_a += float(lp_a) + float(g_a[0])
        ref_chk_b += float(lp_b) + float(g_b[0])

    # Outside the timed interval, verify `eval_batch` computes the same checksum as `eval_grad`.
    batch_chk_a = float(eval_a.eval_batch(probes))
    batch_chk_b = float(eval_b.eval_batch(probes))
    if not (math.isfinite(batch_chk_a) and math.isfinite(batch_chk_b)):
        batch_diff = math.inf
        batch_ok = False
    else:
        batch_tol = max(float(tolerance), float(tolerance) * probes.shape[0] * 4.0)
        batch_diff = max(abs(batch_chk_a - ref_chk_a), abs(batch_chk_b - ref_chk_b))
        batch_ok = bool(batch_diff <= batch_tol)

    passed = bool(max_lp <= float(tolerance) and max_g <= float(tolerance) and batch_ok)
    return ABBAParityReport(
        n_probes=probes.shape[0],
        max_abs_lp_diff=float(max_lp),
        max_abs_grad_diff=float(max_g),
        passed=passed,
        tolerance=float(tolerance),
        batch_parity_passed=batch_ok,
        max_abs_batch_diff=float(batch_diff),
    )


def run_abba_grad_benchmark(
    eval_a: GradEvaluator,
    eval_b: GradEvaluator,
    *,
    n_blocks: int = 12,
    iters_per_slot: int = 1000,
    warmup_iters: int = 200,
    mode: InterleaveMode = "abba",
    seed: int = 1,
    parity_probes: int = 8,
    parity_tol: float = 1e-6,
    require_parity: bool = True,
    pin_cpu: int | None = None,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> ABBABenchResult:
    """Run an ABBA (or alternating ABBA/BAAB) interleaved gradient evaluation micro-benchmark.

    Each block executes 4 slots (`A, B, B, A` or `B, A, A, B`), each running `iters_per_slot`
    gradient evaluations on identical pre-generated parameter vectors.
    """
    if eval_a.dim != eval_b.dim:
        raise ValueError(f"dimension mismatch: {eval_a.name}.dim={eval_a.dim} != {eval_b.name}.dim={eval_b.dim}")
    if int(n_blocks) < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
    if int(iters_per_slot) < 1:
        raise ValueError(f"iters_per_slot must be >= 1, got {iters_per_slot}")
    if mode not in ("abba", "abba-baab"):
        raise ValueError(f"mode must be 'abba' or 'abba-baab', got {mode!r}")

    saved_affinity: set[int] | None = None
    pinned_actual: int | None = None
    if pin_cpu is not None and hasattr(os, "sched_setaffinity"):
        saved_affinity = set(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {int(pin_cpu)})
        pinned_actual = int(pin_cpu)

    try:
        parity = check_grad_parity(
            eval_a,
            eval_b,
            n_probes=parity_probes,
            seed=seed,
            tolerance=parity_tol,
        )
        if require_parity and not parity.passed:
            raise ValueError(
                f"ABBA parity check failed between {eval_a.name} and {eval_b.name}: "
                f"max_abs_lp_diff={parity.max_abs_lp_diff:.3e}, "
                f"max_abs_grad_diff={parity.max_abs_grad_diff:.3e} (tol={parity_tol:.3e})"
            )

        rng = np.random.default_rng(int(seed) + 17)
        dim = eval_a.dim
        if int(warmup_iters) > 0:
            warm_thetas = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(int(warmup_iters), dim)), dtype=np.float64)
            _ = eval_a.eval_batch(warm_thetas)
            _ = eval_b.eval_batch(warm_thetas)

        quartets: list[ABBAQuartetResult] = []
        n_iters = int(iters_per_slot)
        for blk in range(int(n_blocks)):
            thetas = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(n_iters, dim)), dtype=np.float64)
            order = "BAAB" if (mode == "abba-baab" and blk % 2 == 1) else "ABBA"
            a_times: list[float] = []
            b_times: list[float] = []
            chk_a = 0.0
            chk_b = 0.0
            for slot in order:
                ev = eval_a if slot == "A" else eval_b
                t0 = int(clock_ns())
                chk = float(ev.eval_batch(thetas))
                dt = max(1, int(clock_ns()) - t0)
                if not math.isfinite(chk):
                    raise ValueError(
                        f"ABBA non-finite batch checksum in block {blk} slot {slot} ({ev.name}): {chk!r}"
                    )
                ns_per_eval = float(dt) / float(n_iters)
                if slot == "A":
                    a_times.append(ns_per_eval)
                    chk_a += chk
                else:
                    b_times.append(ns_per_eval)
                    chk_b += chk

            a_mean = 0.5 * (a_times[0] + a_times[1])
            b_mean = 0.5 * (b_times[0] + b_times[1])
            quartets.append(
                ABBAQuartetResult(
                    block_idx=blk,
                    order=order,
                    a_ns_per_eval=a_mean,
                    b_ns_per_eval=b_mean,
                    a_runs_ns=(a_times[0], a_times[1]),
                    b_runs_ns=(b_times[0], b_times[1]),
                    diff_ns_per_eval=a_mean - b_mean,
                    b_over_a_speedup=a_mean / b_mean,
                    a_over_b_speedup=b_mean / a_mean,
                    checksum_a=chk_a,
                    checksum_b=chk_b,
                )
            )

        a_series = [q.a_ns_per_eval for q in quartets]
        b_series = [q.b_ns_per_eval for q in quartets]
        ratios = [q.b_over_a_speedup for q in quartets]
        diffs = [q.diff_ns_per_eval for q in quartets]
        geomean_ratio = float(math.exp(float(np.mean(np.log(np.asarray(ratios, dtype=np.float64))))))
        ci_lo, ci_hi = _bootstrap_log_ratio_ci(ratios, seed=int(seed) + 99)

        return ABBABenchResult(
            name_a=eval_a.name,
            name_b=eval_b.name,
            dim=dim,
            mode=mode,
            n_blocks=int(n_blocks),
            iters_per_slot=n_iters,
            warmup_iters=int(warmup_iters),
            seed=int(seed),
            median_a_ns=float(statistics.median(a_series)),
            median_b_ns=float(statistics.median(b_series)),
            mean_a_ns=float(statistics.fmean(a_series)),
            mean_b_ns=float(statistics.fmean(b_series)),
            median_b_over_a_speedup=float(statistics.median(ratios)),
            geomean_b_over_a_speedup=geomean_ratio,
            ci95_b_over_a_speedup=(ci_lo, ci_hi),
            median_diff_ns=float(statistics.median(diffs)),
            sign_test_p_value=_two_sided_sign_test_p(diffs),
            drift_a_pct=_linear_drift_pct(a_series),
            drift_b_pct=_linear_drift_pct(b_series),
            parity=parity,
            max_rss_mb=current_process_max_rss_mb(),
            pinned_cpu=pinned_actual,
            quartets=tuple(quartets),
        )
    finally:
        if saved_affinity is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, saved_affinity)


def make_synthetic_grad_evaluators(
    dim: int = 16,
    *,
    extra_work_a: int = 3,
    extra_work_b: int = 1,
) -> tuple[CallableGradEvaluator, CallableGradEvaluator]:
    """Create two numerically identical Gaussian-quadratic evaluators for CLI smoke testing."""
    d = max(1, int(dim))
    inv_var = np.linspace(0.5, 2.0, d, dtype=np.float64)

    def _make(reps: int) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
        r = max(1, int(reps))

        def _eval(theta: np.ndarray) -> tuple[float, np.ndarray]:
            lp = 0.0
            grad = np.empty_like(theta)
            for _ in range(r):
                grad = -inv_var * theta
                lp = 0.5 * float(np.dot(theta, grad))
            return lp, grad

        return _eval

    return (
        CallableGradEvaluator(f"synthetic_A(work={extra_work_a})", _make(extra_work_a), d),
        CallableGradEvaluator(f"synthetic_B(work={extra_work_b})", _make(extra_work_b), d),
    )


def format_abba_markdown(res: ABBABenchResult) -> str:
    """Format an `ABBABenchResult` as a compact Markdown report."""
    lines = [
        f"## ABBA Gradient Micro-Benchmark ({res.mode.upper()}, {res.n_blocks} blocks x {res.iters_per_slot} iters, dim={res.dim})",
        "",
        "| Implementation | Median ns/eval | Mean ns/eval | Drift (%) |",
        "| --- | ---: | ---: | ---: |",
        f"| A: `{res.name_a}` | {res.median_a_ns:.1f} | {res.mean_a_ns:.1f} | {res.drift_a_pct:+.2f}% |",
        f"| B: `{res.name_b}` | {res.median_b_ns:.1f} | {res.mean_b_ns:.1f} | {res.drift_b_pct:+.2f}% |",
        "",
        (
            f"- **Paired B/A speedup (A/B ns):** median `{res.median_b_over_a_speedup:.3f}x`, "
            f"geomean `{res.geomean_b_over_a_speedup:.3f}x` "
            f"(95% CI `[{res.ci95_b_over_a_speedup[0]:.3f}x, {res.ci95_b_over_a_speedup[1]:.3f}x]`, "
            f"sign-test p=`{res.sign_test_p_value:.4g}`)"
        ),
        (
            f"- **Parity check:** `{'PASS' if res.parity.passed else 'FAIL'}` "
            f"(max |Δlp|={res.parity.max_abs_lp_diff:.2e}, max |Δgrad|={res.parity.max_abs_grad_diff:.2e})"
        ),
    ]
    if res.max_rss_mb is not None:
        lines.append(f"- **Peak RSS:** `{res.max_rss_mb:.2f} MiB`")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ABBA interleaved gradient evaluation micro-benchmark (cancels linear thermal/clock drift)."
    )
    ap.add_argument("--so-a", type=Path, default=None, help="Path to BridgeStan shared library A (.so)")
    ap.add_argument("--so-b", type=Path, default=None, help="Path to BridgeStan shared library B (.so)")
    ap.add_argument("--data", type=Path, default=None, help="Optional JSON data file for BridgeStan models")
    ap.add_argument("--name-a", type=str, default=None, help="Display label for evaluator A")
    ap.add_argument("--name-b", type=str, default=None, help="Display label for evaluator B")
    ap.add_argument("--synthetic-dim", type=int, default=None, help="Run synthetic quadratic gradient smoke benchmark of dimension D")
    ap.add_argument("--blocks", type=int, default=12, help="Number of ABBA quartets (default: 12)")
    ap.add_argument("--iters", type=int, default=1000, help="Gradient evaluations per A/B slot (default: 1000)")
    ap.add_argument("--warmup", type=int, default=200, help="Warmup evaluations per implementation (default: 200)")
    ap.add_argument("--mode", choices=("abba", "abba-baab"), default="abba", help="Interleaving pattern")
    ap.add_argument("--seed", type=int, default=1, help="Deterministic RNG seed")
    ap.add_argument("--cpu", type=int, default=None, help="Optional CPU core ID to pin via sched_setaffinity")
    ap.add_argument("--parity-tol", type=float, default=1e-6, help="Max allowed |lp|/|grad| parity difference")
    ap.add_argument("--no-parity-gate", action="store_true", help="Report parity without failing on mismatch")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON result to this path")
    args = ap.parse_args(argv)

    eval_a: GradEvaluator
    eval_b: GradEvaluator
    if args.synthetic_dim is not None:
        eval_a, eval_b = make_synthetic_grad_evaluators(dim=args.synthetic_dim)
        if args.name_a:
            eval_a.name = args.name_a
        if args.name_b:
            eval_b.name = args.name_b
    elif args.so_a is not None and args.so_b is not None:
        eval_a = BridgeStanGradEvaluator(args.name_a or args.so_a.stem, args.so_a, args.data, seed=args.seed)
        eval_b = BridgeStanGradEvaluator(args.name_b or args.so_b.stem, args.so_b, args.data, seed=args.seed)
    else:
        ap.error("specify either `--so-a <A.so> --so-b <B.so>` or `--synthetic-dim <D>`")

    try:
        res = run_abba_grad_benchmark(
            eval_a,
            eval_b,
            n_blocks=args.blocks,
            iters_per_slot=args.iters,
            warmup_iters=args.warmup,
            mode=args.mode,
            seed=args.seed,
            parity_tol=args.parity_tol,
            require_parity=not args.no_parity_gate,
            pin_cpu=args.cpu,
        )
    finally:
        eval_a.close()
        eval_b.close()

    print(format_abba_markdown(res))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


__all__ = [
    "ABBA_BENCH_SCHEMA",
    "ABBABenchResult",
    "ABBAParityReport",
    "ABBAQuartetResult",
    "BridgeStanGradEvaluator",
    "CallableGradEvaluator",
    "GradEvaluator",
    "InterleaveMode",
    "check_grad_parity",
    "format_abba_markdown",
    "main",
    "make_synthetic_grad_evaluators",
    "run_abba_grad_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
