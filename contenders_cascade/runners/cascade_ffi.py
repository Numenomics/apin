"""Clean ctypes Python wrapper around `libnumenomics_ffi.so` for Numenomics Cascade.

Exposes:
- `CascadeFFI(lib_path)` registering a `NumenomicsOracleVTable` matching
  `numenomics/bindings/numenomics-ffi/src/lib.rs` and calling `numenomics_run_cascade`.
- `CascadeFFI.run_cascade_stan(library, data_path, ...)` for the zero-Python-callback
  `numenomics_run_cascade_stan` entry point when the shared library exports it.
- `approximate(oracle, budget, rng)` for `apin` posterior arenas
  (`cpu-1`, `cpu-N`, `frontier`, `core`, `stan_core`).
- `estimate_evidence(oracle, rng)` for the `apin` `evidence` arena.

Stan targets (anything exposing `.library`, `.data_path` and `.sampling_target()` but no
`.log_density_gradient`, such as `harness.stan_targets.StanTarget`) route to
`numenomics_run_cascade_stan` when exported, otherwise to a BridgeStan adapter that maps
domain errors (`RuntimeError` / `ValueError`) to an out-of-support evaluation.

Budgets: an explicit `max_draws` is a hard output cap (single run, deterministic thinning).
A pure wall-time budget sizes the request from `max_seconds` and pools independent cascade
runs (fresh seeds, self-normalized weights scaled by each run's evidence estimate, which is
exactly raw-weight pooling for importance-sampling routes) while a soft wall-clock deadline
leaves room for the next run. Extra runs carry an in-callback deadline; a run that hits it is
discarded and the runs already pooled are returned.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from contenders_cascade import _native
from contenders_cascade._native import (
    resolve_default_lib_path as _resolve_default_lib_path,
)

# ABI & capability constants matching `numenomics/bindings/numenomics-ffi/src/lib.rs`
NUMENOMICS_ABI_VERSION = 1

NUMENOMICS_OK = 0
NUMENOMICS_ERR_NULL_POINTER = -1
NUMENOMICS_ERR_MALFORMED_VTABLE = -2
NUMENOMICS_ERR_RETAIN_FAILED = -3
NUMENOMICS_ERR_WRONG_THREAD = -4
NUMENOMICS_ERR_PLAN_VALIDATION = -5
NUMENOMICS_ERR_ORACLE_EVAL = -6
NUMENOMICS_ERR_RESULT_KIND = -7
NUMENOMICS_ERR_PANIC = -8
NUMENOMICS_ERR_INVALID_ARG = -9

NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY = 0
NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED = 1
NUMENOMICS_AFFINITY_CONCURRENT_WORKERS = 2

NUMENOMICS_NORM_EXACT = 0
NUMENOMICS_NORM_UNNORMALIZED = 1
NUMENOMICS_NORM_UNKNOWN = 2

NUMENOMICS_MEASURE_LEBESGUE = 0

NUMENOMICS_CAP_LOG_DENSITY = 1 << 0
NUMENOMICS_CAP_DENSITY = 1 << 1
NUMENOMICS_CAP_GRAD = 1 << 2
NUMENOMICS_CAP_HVP = 1 << 3
NUMENOMICS_CAP_HESSIAN = 1 << 4

NUMENOMICS_EVAL_OK = 0
NUMENOMICS_EVAL_OUTSIDE_SUPPORT = 1
NUMENOMICS_EVAL_DOMAIN_ERROR = -1
NUMENOMICS_EVAL_HOST_EXCEPTION = -2
NUMENOMICS_EVAL_INTERRUPTED = -3

# `numenomics_run_cascade` mode_flags bitmask
MODE_FORCE_NUTS = 1 << 0
MODE_DISABLE_FUNNEL_TRANSFORM = 1 << 1
MODE_REQUEST_EVIDENCE = 1 << 2
# Bit 3 is reserved by the native ABI. Bit 4 asks a native build that supports it to emit
# progress records; builds that do not know the bit ignore it (no flag validation in the ABI).
MODE_PROGRESS = 1 << 4

# Wall-time pacing for pure wall-time budgets (fractions of `max_seconds`).
_POOL_SOFT_FRACTION = 0.55  # start another run only if it is predicted to end before this
_POOL_HARD_FRACTION = 0.85  # extra runs abort (and are discarded) past this point
_POOL_RUN_SAFETY = 1.35  # predicted next-run wall = safety * slowest run so far
_POOL_MAX_RUNS = 12
_POOL_MAX_ROWS = 16_000  # rows returned after pooling (stratified compression above this)
_SAFETY_MAX_RETRIES = 2  # shrink-and-retry attempts when the first run hits the safety cap

# C-ABI callback function pointer types
RETAIN_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
LOG_DENSITY_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
LOG_DENSITY_GRAD_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
LOG_DENSITY_HVP_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
LOG_DENSITY_HESS_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
)
BUFFER_RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class NumenomicsOracleVTable(ctypes.Structure):
    """C-ABI vtable matching `NumenomicsOracleVTable` in `numenomics-ffi`."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("abi_version", ctypes.c_uint32),
        ("affinity", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint64),
        ("dim", ctypes.c_size_t),
        ("normalization", ctypes.c_uint32),
        ("reference_measure", ctypes.c_uint32),
        ("context", ctypes.c_void_p),
        ("retain_context", RETAIN_FN),
        ("release_context", RELEASE_FN),
        ("log_density", LOG_DENSITY_FN),
        ("log_density_grad", LOG_DENSITY_GRAD_FN),
        ("log_density_hvp", LOG_DENSITY_HVP_FN),
        ("log_density_hessian", LOG_DENSITY_HESS_FN),
    ]


class NumenomicsBufferView(ctypes.Structure):
    """Zero-copy read-only buffer view matching `NumenomicsBufferView` in `numenomics-ffi`."""

    _fields_ = [
        ("ptr", ctypes.POINTER(ctypes.c_double)),
        ("shape", ctypes.c_size_t * 3),
        ("strides", ctypes.c_size_t * 3),
        ("owner", ctypes.c_void_p),
        ("release", BUFFER_RELEASE_FN),
    ]


class CascadeFFIError(RuntimeError):
    """Typed error raised when a native `libnumenomics_ffi.so` call returns a non-zero status."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        func_name: str = "",
        budget_exceeded: bool = False,
        interrupted: bool = False,
    ) -> None:
        self.status_code = int(status_code)
        self.interrupted = bool(interrupted)
        self.message = str(message)
        self.func_name = str(func_name)
        self.budget_exceeded = bool(budget_exceeded)
        prefix = f"{func_name} failed ({self.status_code})" if func_name else f"FFI error ({self.status_code})"
        super().__init__(f"{prefix}: {self.message}")


@dataclass(frozen=True)
class CascadeRunResult:
    """Structured output of a single `numenomics_run_cascade` invocation."""

    draws: np.ndarray
    log_weights: np.ndarray | None
    summary: dict[str, Any]
    wall_seconds: float
    diagnostics: dict[str, Any] | None = None


def _cap_draws_and_weights(
    draws: np.ndarray,
    log_weights: np.ndarray | None,
    max_draws: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Deterministically cap total output rows to `<= max_draws`, preserving draw-weight alignment."""
    n_rows = int(draws.shape[0])
    if max_draws <= 0:
        capped_draws = np.array(draws[:0], dtype=np.float64, copy=True, order="C")
        capped_lw = (
            np.array(log_weights[:0], dtype=np.float64, copy=True, order="C")
            if log_weights is not None
            else None
        )
        return capped_draws, capped_lw
    if log_weights is not None:
        if len(log_weights) != n_rows:
            raise ValueError(f"log_weights length {len(log_weights)} does not match draws rows {n_rows}")
        fin_idx = np.flatnonzero(np.isfinite(log_weights))
        if 0 < len(fin_idx) < n_rows:
            if len(fin_idx) > max_draws:
                sel = fin_idx[np.linspace(0, len(fin_idx) - 1, num=max_draws, dtype=np.int64)]
            else:
                sel = fin_idx
            return (
                np.array(draws[sel], dtype=np.float64, copy=True, order="C"),
                np.array(log_weights[sel], dtype=np.float64, copy=True, order="C"),
            )
    if n_rows <= max_draws:
        return draws, log_weights
    sel = np.linspace(0, n_rows - 1, num=max_draws, dtype=np.int64)
    capped_draws = np.array(draws[sel], dtype=np.float64, copy=True, order="C")
    capped_lw = (
        np.array(log_weights[sel], dtype=np.float64, copy=True, order="C")
        if log_weights is not None
        else None
    )
    return capped_draws, capped_lw


_STAN_DOMAIN_ERRORS = (RuntimeError, ValueError, OverflowError, FloatingPointError)


def _is_stan_like(oracle: Any) -> bool:
    """A compiled-Stan target (e.g. `StanTarget`) that has no direct density callbacks."""
    return (
        not hasattr(oracle, "log_density_gradient")
        and hasattr(oracle, "library")
        and hasattr(oracle, "data_path")
        and callable(getattr(oracle, "sampling_target", None))
    )


class _SafeStanOracle:
    """BridgeStan sampling target with domain errors mapped to `(-inf, zeros)`.

    Only Stan's documented domain-error exception types are mapped; `KeyboardInterrupt`,
    `SystemExit` and every other exception propagate to the callback's `BaseException` trap.
    """

    __slots__ = ("_st", "dim")

    def __init__(self, sampling_target: Any, dim: int) -> None:
        self._st = sampling_target
        self.dim = int(dim)

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            lp, g = self._st.log_density_gradient(theta)
        except _STAN_DOMAIN_ERRORS:
            return -math.inf, np.zeros(self.dim, dtype=np.float64)
        lp_f = float(lp)
        g_arr = np.asarray(g, dtype=np.float64)
        if math.isnan(lp_f) or lp_f == math.inf or not np.all(np.isfinite(g_arr)):
            # Stan rejects such a point; report it as outside the support, not a fatal error
            return -math.inf, np.zeros(self.dim, dtype=np.float64)
        return lp_f, g_arr

    def log_density(self, theta: np.ndarray) -> float:
        try:
            lp = float(self._st.log_density(theta))
        except _STAN_DOMAIN_ERRORS:
            return -math.inf
        return -math.inf if math.isnan(lp) or lp == math.inf else lp


def _stan_dim(oracle: Any) -> int:
    dim = getattr(oracle, "dim", None)
    if dim is not None:
        return int(dim)
    return int(oracle.sampling_target().param_unc_num())


def _run_log_evidence(res: CascadeRunResult) -> float | None:
    """Per-run log-evidence: native summary first, raw IS weights second."""
    raw = res.summary.get("log_evidence", res.summary.get("companion_log_evidence"))
    try:
        val = float(raw) if raw is not None else math.nan
    except (TypeError, ValueError):
        val = math.nan
    if math.isfinite(val):
        return val
    lw = res.log_weights
    if lw is not None and lw.size and np.any(np.isfinite(lw)):
        fin = lw[np.isfinite(lw)]
        m = float(np.max(fin))
        return m + math.log(float(np.sum(np.exp(fin - m)))) - math.log(lw.size)
    return None


def _pool_runs(runs: list[CascadeRunResult], max_rows: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Pool independent runs into one weighted sample (Python-owned, C-contiguous copies).

    Run `i` receives total mass proportional to `n_i * Z_i` (its row count times its own
    evidence estimate); inside the run the weights are its own self-normalized weights. For
    importance-sampling runs with raw weights `log p - log q` this is exactly concatenation of
    the raw log-weights. When any run lacks an evidence estimate or weights, every run gets mass
`n_i`.
    """
    runs = [r for r in runs if r.draws.shape[0] > 0]
    if not runs:
        raise ValueError("no non-empty cascade runs to pool")
    if len(runs) == 1:
        r = runs[0]
        draws = np.array(r.draws, dtype=np.float64, copy=True, order="C")
        lw = None if r.log_weights is None else np.array(r.log_weights, dtype=np.float64, copy=True, order="C")
        return _compress_rows(draws, lw, max_rows)
    log_z = [_run_log_evidence(r) for r in runs]
    # evidence reweighting only between weighted (importance-sampling) runs: an unweighted
    # MCMC run's evidence estimate is a noisy companion that must not rescale its mass
    use_z = all(z is not None for z in log_z) and all(r.log_weights is not None for r in runs)
    parts_x: list[np.ndarray] = []
    parts_lw: list[np.ndarray] = []
    for r, lz in zip(runs, log_z):
        n_i = r.draws.shape[0]
        if r.log_weights is not None:
            lw_i = np.asarray(r.log_weights, dtype=np.float64)
            fin = np.isfinite(lw_i)
            if not np.any(fin):
                continue
            m = float(np.max(lw_i[fin]))
            lse = m + math.log(float(np.sum(np.exp(lw_i[fin] - m))))
            lw_norm = np.where(fin, lw_i - lse, -np.inf)
        else:
            lw_norm = np.full(n_i, -math.log(n_i))
        mass = math.log(n_i) + (float(lz) if use_z else 0.0)
        parts_x.append(r.draws)
        parts_lw.append(lw_norm + mass)
    if not parts_x:
        raise ValueError("no cascade run carried finite weights")
    draws = np.ascontiguousarray(np.concatenate(parts_x, axis=0), dtype=np.float64)
    lw_all = np.ascontiguousarray(np.concatenate(parts_lw), dtype=np.float64)
    lw_all -= float(np.max(lw_all[np.isfinite(lw_all)]))
    return _compress_rows(draws, lw_all, max_rows)


def _compress_rows(draws: np.ndarray, lw: np.ndarray | None, max_rows: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Drop zero-mass rows; above `max_rows`, stratified-resample to `max_rows` equal-weight rows."""
    if lw is not None:
        fin = np.isfinite(lw)
        if np.any(fin):
            keep = fin & (lw >= float(np.max(lw[fin])) - 46.0)  # relative weight >= 1e-20
            if not np.all(keep):
                draws, lw = draws[keep], lw[keep]
    n = draws.shape[0]
    if n <= max_rows:
        return np.ascontiguousarray(draws, dtype=np.float64), (
            None if lw is None else np.ascontiguousarray(lw, dtype=np.float64)
        )
    if lw is None:
        sel = np.linspace(0, n - 1, num=max_rows, dtype=np.int64)
        return np.array(draws[sel], dtype=np.float64, copy=True, order="C"), None
    w = np.exp(lw - float(np.max(lw)))
    c = np.cumsum(w)
    c /= c[-1]
    pick = np.minimum(np.searchsorted(c, (np.arange(max_rows) + 0.5) / max_rows), n - 1)
    return np.array(draws[pick], dtype=np.float64, copy=True, order="C"), np.zeros(max_rows, dtype=np.float64)


def _effective_rows(run: CascadeRunResult) -> float:
    """Kish effective sample size of a run's weights (row count when unweighted)."""
    lw = run.log_weights
    if lw is None:
        return float(run.draws.shape[0])
    fin = lw[np.isfinite(lw)]
    if fin.size == 0:
        return 0.0
    w = np.exp(fin - float(np.max(fin)))
    return float(w.sum() ** 2 / float(np.sum(w * w)))


_PILOT_EVALS = 16
_PILOT_EVALS_STAN = 4  # native Stan: a few BridgeStan evaluations are enough to size the run
_PILOT_EVALS_PER_ITER = 10.0  # NUTS gradient evaluations per iteration assumed when sizing
_PILOT_FRACTION = 0.45  # share of max_seconds the first run's iterations may use
_SAFETY_EVAL_FRACTION = 0.80  # share of max_seconds the first run's evaluation cap covers
_SAFETY_MIN_EVALS = 500
_MIN_WARMUP, _MIN_DRAWS = 100, 200


def _pilot_eval_seconds(
    oracle: Any, dim: int, rng: np.random.Generator, n_points: int = _PILOT_EVALS
) -> float | None:
    """Median wall seconds of one gradient evaluation at a few points near the origin.

    A point that raises (e.g. a domain error) is skipped; ``None`` when no point succeeds.
    """
    try:
        target = _SafeStanOracle(oracle.sampling_target(), dim) if _is_stan_like(oracle) else oracle
    except Exception:  # noqa: BLE001 - no sampling target (e.g. BridgeStan missing): no sizing hint
        return None
    pts = 0.5 * rng.standard_normal((n_points, dim))
    walls = []
    for x in pts:
        t0 = time.perf_counter()
        try:
            target.log_density_gradient(x)
        except Exception:  # noqa: BLE001, S112 - a failing pilot point only drops out of the median
            continue
        walls.append(time.perf_counter() - t0)
    return float(np.median(walls)) if walls else None


def _safety_max_evals(eval_s: float, max_seconds: float) -> int:
    """Evaluation cap keeping an otherwise uncapped first run near the wall budget."""
    return max(_SAFETY_MIN_EVALS, int((_SAFETY_EVAL_FRACTION * max_seconds) / max(eval_s, 1e-6)))


def _fit_iterations(n_chains: int, n_warmup: int, n_draws: int, eval_s: float, max_seconds: float) -> tuple[int, int]:
    """Shrink (n_warmup, n_draws) proportionally so iteration-driven routes fit the wall budget."""
    per_chain = (_PILOT_FRACTION * max_seconds) / max(1e-12, n_chains * _PILOT_EVALS_PER_ITER * eval_s)
    total = n_warmup + n_draws
    if per_chain >= total:
        return n_warmup, n_draws
    scale = per_chain / total
    return max(_MIN_WARMUP, int(n_warmup * scale)), max(_MIN_DRAWS, int(n_draws * scale))


def _wall_time_plan(max_seconds: float) -> tuple[int, int, int]:
    """(n_chains, n_warmup, n_draws) for a pure wall-time budget."""
    if max_seconds <= 0.5:
        return 4, 150, 300
    if max_seconds <= 1.5:
        return 4, 250, 600
    if max_seconds <= 5.0:
        return 4, 400, 3000
    return 4, 500, 4000


class CascadeFFI:
    """ctypes wrapper around `libnumenomics_ffi.so` for Numenomics Cascade."""

    def __init__(self, lib_path: str | Path) -> None:
        self.lib_path = Path(lib_path)
        if not self.lib_path.is_file():
            raise FileNotFoundError(f"libnumenomics_ffi.so not found at {self.lib_path}")

        lib = _native.load_cdll(self.lib_path)  # error / string-free signatures already bound
        self.lib = lib

        lib.numenomics_oracle_register.argtypes = [
            ctypes.POINTER(NumenomicsOracleVTable),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.numenomics_oracle_register.restype = ctypes.c_int

        lib.numenomics_oracle_free.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.numenomics_oracle_free.restype = ctypes.c_int

        if hasattr(lib, "numenomics_run_cascade"):
            lib.numenomics_run_cascade.argtypes = [
                ctypes.c_void_p,  # oracle
                ctypes.c_size_t,  # n_chains
                ctypes.c_size_t,  # n_warmup
                ctypes.c_size_t,  # n_draws
                ctypes.c_size_t,  # max_evals
                ctypes.c_uint64,  # seed
                ctypes.c_uint32,  # mode_flags
                ctypes.POINTER(ctypes.c_void_p),  # out_result
                ctypes.POINTER(ctypes.c_void_p),  # out_summary_json
                ctypes.POINTER(ctypes.c_void_p),  # out_err
            ]
            lib.numenomics_run_cascade.restype = ctypes.c_int

        if hasattr(lib, "numenomics_run_cascade_stan"):
            lib.numenomics_run_cascade_stan.argtypes = [
                ctypes.c_char_p,  # library_path (compiled BridgeStan model .so)
                ctypes.c_char_p,  # data_json_path (nullable)
                ctypes.c_size_t,  # n_chains
                ctypes.c_size_t,  # n_warmup
                ctypes.c_size_t,  # n_draws
                ctypes.c_size_t,  # max_evals
                ctypes.c_uint64,  # seed
                ctypes.c_uint32,  # mode_flags
                ctypes.POINTER(ctypes.c_void_p),  # out_result
                ctypes.POINTER(ctypes.c_void_p),  # out_summary_json
                ctypes.POINTER(ctypes.c_void_p),  # out_err
            ]
            lib.numenomics_run_cascade_stan.restype = ctypes.c_int

        lib.numenomics_result_draws_view.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(NumenomicsBufferView),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.numenomics_result_draws_view.restype = ctypes.c_int

        if hasattr(lib, "numenomics_result_weights_view"):
            lib.numenomics_result_weights_view.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(NumenomicsBufferView),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.numenomics_result_weights_view.restype = ctypes.c_int

        if hasattr(lib, "numenomics_result_diagnostics_json"):
            lib.numenomics_result_diagnostics_json.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.numenomics_result_diagnostics_json.restype = ctypes.c_int

        lib.numenomics_buffer_view_release.argtypes = [ctypes.POINTER(NumenomicsBufferView)]
        lib.numenomics_buffer_view_release.restype = None

        lib.numenomics_result_free.argtypes = [ctypes.c_void_p]
        lib.numenomics_result_free.restype = None

    @property
    def has_native_stan(self) -> bool:
        """True when the shared library exports `numenomics_run_cascade_stan`."""
        return hasattr(self.lib, "numenomics_run_cascade_stan")

    def _use_native_stan(self) -> bool:
        """Native Stan path unless ``NUMENOMICS_STAN_BACKEND=python`` (``auto``/``native`` use it)."""
        if os.environ.get("NUMENOMICS_STAN_BACKEND", "auto").strip().lower() == "python":
            return False
        return self.has_native_stan

    def _consume_error(self, err_ptr: ctypes.c_void_p) -> str:
        return _native.consume_error(self.lib, err_ptr)

    def _consume_c_string(self, str_ptr: ctypes.c_void_p) -> str:
        return _native.take_string(self.lib, str_ptr)

    def _register_oracle(
        self,
        oracle: Any,
        *,
        normalization: int = NUMENOMICS_NORM_EXACT,
        max_evals: int = 0,
        deadline: float | None = None,
    ) -> tuple[ctypes.c_void_p, tuple[Any, ...], list[int], list[bool], list[BaseException | None], list[bool]]:
        dim = int(oracle.dim)
        lp_grad_fn = oracle.log_density_gradient
        lp_fn = getattr(oracle, "log_density", None)
        if lp_fn is None:
            def _fallback_lp(arr: np.ndarray) -> float:
                val, _ = lp_grad_fn(arr)
                return float(val)
            lp_fn = _fallback_lp

        eval_cap = int(max_evals) if max_evals and int(max_evals) > 0 else 0
        eval_counter = [0]
        cap_exceeded = [False]
        interrupted = [False]
        callback_exc: list[BaseException | None] = [None]
        clock = time.perf_counter
        # Callback buffers allocated once per registration: theta is memmoved in from the
        # native pointer and the gradient memmoved out, instead of wrapping both native
        # buffers with `np.ctypeslib.as_array` on every evaluation.
        theta_buf = np.empty(dim, dtype=np.float64)
        grad_buf = np.empty(dim, dtype=np.float64)
        theta_addr = theta_buf.ctypes.data
        grad_addr = grad_buf.ctypes.data
        n_bytes = 8 * dim
        memmove = ctypes.memmove

        @RELEASE_FN
        def _release(_ctx: Any) -> None:
            return None

        @LOG_DENSITY_FN
        def _lp(_ctx: Any, theta_ptr: Any, d: int, out_lp: Any, _eb: Any, _ebl: int, _ew: Any) -> int:
            try:
                if eval_cap > 0 and eval_counter[0] >= eval_cap:
                    cap_exceeded[0] = True
                    return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
                if deadline is not None and clock() > deadline:
                    interrupted[0] = True
                    return NUMENOMICS_EVAL_INTERRUPTED
                eval_counter[0] += 1
                if d != dim:
                    raise ValueError(f"native caller passed dim={d}, oracle registered dim={dim}")
                memmove(theta_addr, theta_ptr, n_bytes)
                val = float(lp_fn(theta_buf))
                if val == -math.inf:
                    return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
                if not math.isfinite(val):
                    return NUMENOMICS_EVAL_DOMAIN_ERROR
                out_lp[0] = val
                return NUMENOMICS_EVAL_OK
            except BaseException as exc:
                if callback_exc[0] is None:
                    callback_exc[0] = exc
                return NUMENOMICS_EVAL_HOST_EXCEPTION

        @LOG_DENSITY_GRAD_FN
        def _lpg(
            _ctx: Any,
            theta_ptr: Any,
            d: int,
            out_lp: Any,
            out_grad: Any,
            _eb: Any,
            _ebl: int,
            _ew: Any,
        ) -> int:
            try:
                if eval_cap > 0 and eval_counter[0] >= eval_cap:
                    cap_exceeded[0] = True
                    return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
                if deadline is not None and clock() > deadline:
                    interrupted[0] = True
                    return NUMENOMICS_EVAL_INTERRUPTED
                eval_counter[0] += 1
                if d != dim:
                    raise ValueError(f"native caller passed dim={d}, oracle registered dim={dim}")
                memmove(theta_addr, theta_ptr, n_bytes)
                val, grad = lp_grad_fn(theta_buf)
                val_f = float(val)
                if val_f == -math.inf:
                    return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
                np.copyto(grad_buf, grad)
                if not math.isfinite(val_f) or not np.isfinite(grad_buf).all():
                    return NUMENOMICS_EVAL_DOMAIN_ERROR
                out_lp[0] = val_f
                memmove(out_grad, grad_addr, n_bytes)
                return NUMENOMICS_EVAL_OK
            except BaseException as exc:
                if callback_exc[0] is None:
                    callback_exc[0] = exc
                return NUMENOMICS_EVAL_HOST_EXCEPTION

        vtable = NumenomicsOracleVTable(
            struct_size=ctypes.sizeof(NumenomicsOracleVTable),
            abi_version=NUMENOMICS_ABI_VERSION,
            affinity=NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY,
            capabilities=NUMENOMICS_CAP_LOG_DENSITY | NUMENOMICS_CAP_GRAD,
            dim=dim,
            normalization=normalization,
            reference_measure=NUMENOMICS_MEASURE_LEBESGUE,
            context=None,
            retain_context=RETAIN_FN(0),
            release_context=_release,
            log_density=_lp,
            log_density_grad=_lpg,
            log_density_hvp=LOG_DENSITY_HVP_FN(0),
            log_density_hessian=LOG_DENSITY_HESS_FN(0),
        )
        oracle_ptr = ctypes.c_void_p()
        err_ptr = ctypes.c_void_p()
        rc = self.lib.numenomics_oracle_register(
            ctypes.byref(vtable),
            ctypes.byref(oracle_ptr),
            ctypes.byref(err_ptr),
        )
        if rc != 0:
            raise CascadeFFIError(rc, self._consume_error(err_ptr), func_name="numenomics_oracle_register")

        # Keep callback closures & vtable alive until `numenomics_oracle_free`.
        keepalive = (vtable, _release, _lp, _lpg, theta_buf, grad_buf)
        return oracle_ptr, keepalive, eval_counter, cap_exceeded, callback_exc, interrupted

    def _free_oracle(self, oracle_ptr: ctypes.c_void_p) -> None:
        if not oracle_ptr.value:
            return
        err_ptr = ctypes.c_void_p()
        rc = self.lib.numenomics_oracle_free(oracle_ptr, ctypes.byref(err_ptr))
        if rc != 0:
            self._consume_error(err_ptr)

    def _extract_draws(self, res_ptr: ctypes.c_void_p) -> np.ndarray:
        view = NumenomicsBufferView()
        err_ptr = ctypes.c_void_p()
        try:
            rc = self.lib.numenomics_result_draws_view(res_ptr, ctypes.byref(view), ctypes.byref(err_ptr))
            if rc != 0:
                raise CascadeFFIError(rc, self._consume_error(err_ptr), func_name="numenomics_result_draws_view")
            nd, nc, np_ = int(view.shape[0]), int(view.shape[1]), int(view.shape[2])
            # Column-major [n_draws, n_chains, n_params] with strides [1, n_draws, n_draws * n_chains].
            # Unconditionally copy into Python-owned memory BEFORE releasing the native buffer view.
            raw = np.ctypeslib.as_array(view.ptr, shape=(np_, nc, nd))
            # one owned copy (the transpose is non-contiguous, so this always copies)
            return np.array(raw.transpose(1, 2, 0), dtype=np.float64, copy=True, order="C").reshape(nc * nd, np_)
        finally:
            if view.ptr:
                self.lib.numenomics_buffer_view_release(ctypes.byref(view))

    def _extract_weights(self, res_ptr: ctypes.c_void_p, n_rows: int) -> np.ndarray | None:
        if not hasattr(self.lib, "numenomics_result_weights_view"):
            return None
        view = NumenomicsBufferView()
        err_ptr = ctypes.c_void_p()
        try:
            rc = self.lib.numenomics_result_weights_view(res_ptr, ctypes.byref(view), ctypes.byref(err_ptr))
            if rc != 0:
                self._consume_error(err_ptr)
                return None
            arr = np.ctypeslib.as_array(view.ptr, shape=(n_rows,))
            return np.array(arr, dtype=np.float64, copy=True, order="C")
        finally:
            if view.ptr:
                self.lib.numenomics_buffer_view_release(ctypes.byref(view))

    def _extract_diagnostics(self, res_ptr: ctypes.c_void_p) -> dict[str, Any] | None:
        if not hasattr(self.lib, "numenomics_result_diagnostics_json"):
            return None
        json_ptr = ctypes.c_void_p()
        err_ptr = ctypes.c_void_p()
        rc = self.lib.numenomics_result_diagnostics_json(res_ptr, ctypes.byref(json_ptr), ctypes.byref(err_ptr))
        if rc != 0:
            self._consume_error(err_ptr)
            if json_ptr.value:
                self._consume_c_string(json_ptr)
            return None
        raw = self._consume_c_string(json_ptr)
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def _finish_run(
        self,
        rc: int,
        func_name: str,
        res_ptr: ctypes.c_void_p,
        summary_ptr: ctypes.c_void_p,
        err_ptr: ctypes.c_void_p,
        dim: int,
        t0: float,
        *,
        eval_count: int | None = None,
        cap_exceeded: bool = False,
        interrupted: bool = False,
    ) -> CascadeRunResult:
        """Turn a native run's out-pointers into a `CascadeRunResult` (caller frees pointers)."""
        if rc != 0:
            raise CascadeFFIError(
                rc,
                self._consume_error(err_ptr),
                func_name=func_name,
                budget_exceeded=cap_exceeded,
                interrupted=interrupted,
            )
        summary_str = self._consume_c_string(summary_ptr)
        summary_ptr.value = None
        summary = json.loads(summary_str) if summary_str else {}
        if eval_count is not None:
            summary["callback_eval_count"] = eval_count
        summary["eval_cap_exceeded"] = bool(cap_exceeded)

        draws = np.empty((0, int(dim)), dtype=np.float64)
        log_weights: np.ndarray | None = None
        diagnostics: dict[str, Any] | None = None
        if res_ptr.value:
            draws = self._extract_draws(res_ptr)
            log_weights = self._extract_weights(res_ptr, draws.shape[0])
            diagnostics = self._extract_diagnostics(res_ptr)
            if diagnostics is not None:
                summary["diagnostics"] = diagnostics
                if "n_divergent" in diagnostics:
                    summary.setdefault("n_divergent", int(diagnostics["n_divergent"]))
                    summary.setdefault("n_divergences", int(diagnostics["n_divergent"]))
                rhats = diagnostics.get("split_rank_rhat")
                if isinstance(rhats, list) and rhats:
                    fin_r = [float(x) for x in rhats if x is not None and math.isfinite(float(x))]
                    if fin_r:
                        summary.setdefault("max_rhat", max(fin_r))
                ess_bulk = diagnostics.get("ess_bulk")
                if isinstance(ess_bulk, list) and ess_bulk:
                    fin_e = [float(x) for x in ess_bulk if x is not None and math.isfinite(float(x))]
                    if fin_e:
                        summary.setdefault("min_ess_bulk", min(fin_e))
                if "ess_is" in diagnostics and diagnostics["ess_is"] is not None:
                    summary.setdefault("ess_is", float(diagnostics["ess_is"]))
                if "quality" in diagnostics:
                    summary.setdefault("tail_quality", diagnostics["quality"])

        return CascadeRunResult(
            draws=draws,
            log_weights=log_weights,
            summary=summary,
            wall_seconds=time.perf_counter() - t0,
            diagnostics=diagnostics,
        )

    def run_cascade_stan(
        self,
        library_path: str | Path,
        data_path: str | Path | None,
        *,
        dim: int,
        n_chains: int = 4,
        n_warmup: int = 400,
        n_draws: int = 500,
        max_evals: int = 0,
        seed: int = 0,
        mode_flags: int = 0,
    ) -> CascadeRunResult:
        """Execute `numenomics_run_cascade_stan` (no Python callbacks) on a compiled Stan model.

        The native entry point treats `max_evals` only as a sizing hint, so it cannot honour a
        hard evaluation cap: `max_evals > 0` is rejected here. Hard-capped Stan runs go through
        `run_cascade`, which routes them to the metered `_SafeStanOracle` callback adapter.
        """
        if not self.has_native_stan:
            raise RuntimeError(f"{self.lib_path} does not export `numenomics_run_cascade_stan`")
        if max_evals and int(max_evals) > 0:
            raise ValueError(
                "numenomics_run_cascade_stan cannot enforce a hard evaluation cap "
                f"(max_evals={max_evals}); use run_cascade, which meters a capped Stan run"
            )
        lib_b = os.fsencode(str(library_path))
        data_b = os.fsencode(str(data_path)) if data_path is not None else None
        t0 = time.perf_counter()
        res_ptr = ctypes.c_void_p()
        summary_ptr = ctypes.c_void_p()
        err_ptr = ctypes.c_void_p()
        try:
            rc = self.lib.numenomics_run_cascade_stan(
                lib_b,
                data_b,
                ctypes.c_size_t(n_chains),
                ctypes.c_size_t(n_warmup),
                ctypes.c_size_t(n_draws),
                ctypes.c_size_t(0),  # uncapped: native max_evals is not a hard cap
                ctypes.c_uint64(seed),
                ctypes.c_uint32(mode_flags),
                ctypes.byref(res_ptr),
                ctypes.byref(summary_ptr),
                ctypes.byref(err_ptr),
            )
            out = self._finish_run(
                rc, "numenomics_run_cascade_stan", res_ptr, summary_ptr, err_ptr, dim, t0
            )
            out.summary["stan_backend"] = "native"
            return out
        finally:
            if summary_ptr.value:
                self._consume_c_string(summary_ptr)
            if res_ptr.value:
                self.lib.numenomics_result_free(res_ptr)

    def run_cascade(
        self,
        oracle: Any,
        *,
        n_chains: int = 4,
        n_warmup: int = 400,
        n_draws: int = 500,
        max_evals: int = 0,
        seed: int = 0,
        mode_flags: int = 0,
        normalization: int = NUMENOMICS_NORM_EXACT,
        deadline: float | None = None,
    ) -> CascadeRunResult:
        """Execute the cascade on `oracle` and return draws, weights, and summary.

        Stan-like targets (see `_is_stan_like`) run through `numenomics_run_cascade_stan`
        when exported and the run is uncapped (`max_evals <= 0`); a hard evaluation cap, or a
        library without the native entry point, routes through the metered, domain-error-safe
        BridgeStan adapter, whose callbacks enforce `callback_eval_count <= max_evals` exactly.
        `deadline` (a `time.perf_counter()` value) makes the density callbacks report
        `NUMENOMICS_EVAL_INTERRUPTED` once passed; the run then raises `CascadeFFIError`
        with `interrupted=True`. It does not apply to the native Stan path.
        """
        if _is_stan_like(oracle):
            dim = _stan_dim(oracle)
            native_error: str | None = None
            hard_capped = bool(max_evals) and int(max_evals) > 0
            if self._use_native_stan() and not hard_capped:
                try:
                    return self.run_cascade_stan(
                        oracle.library,
                        oracle.data_path,
                        dim=dim,
                        n_chains=n_chains,
                        n_warmup=n_warmup,
                        n_draws=n_draws,
                        max_evals=max_evals,
                        seed=seed,
                        mode_flags=mode_flags,
                    )
                except CascadeFFIError as exc:
                    # e.g. a Stan domain error the native evaluator treats as fatal: rerun
                    # through the adapter, which maps domain errors to out-of-support points
                    native_error = str(exc)
            out = self.run_cascade(
                _SafeStanOracle(oracle.sampling_target(), dim),
                n_chains=n_chains,
                n_warmup=n_warmup,
                n_draws=n_draws,
                max_evals=max_evals,
                seed=seed,
                mode_flags=mode_flags,
                normalization=normalization,
                deadline=deadline,
            )
            out.summary["stan_backend"] = "bridgestan_adapter"
            if hard_capped:
                out.summary["stan_backend_reason"] = "hard_eval_cap"
            if native_error is not None:
                out.summary["native_stan_error"] = native_error
            return out
        if not hasattr(self.lib, "numenomics_run_cascade"):
            raise RuntimeError(f"{self.lib_path} does not export `numenomics_run_cascade`")

        t0 = time.perf_counter()
        oracle_ptr, _keepalive, eval_counter, cap_exceeded, callback_exc, interrupted = self._register_oracle(
            oracle,
            normalization=normalization,
            max_evals=max_evals,
            deadline=deadline,
        )
        res_ptr = ctypes.c_void_p()
        summary_ptr = ctypes.c_void_p()
        err_ptr = ctypes.c_void_p()
        try:
            rc = self.lib.numenomics_run_cascade(
                oracle_ptr,
                ctypes.c_size_t(n_chains),
                ctypes.c_size_t(n_warmup),
                ctypes.c_size_t(n_draws),
                ctypes.c_size_t(max_evals),
                ctypes.c_uint64(seed),
                ctypes.c_uint32(mode_flags),
                ctypes.byref(res_ptr),
                ctypes.byref(summary_ptr),
                ctypes.byref(err_ptr),
            )
            if callback_exc[0] is not None:
                if err_ptr.value:
                    self._consume_error(err_ptr)
                raise callback_exc[0]
            if rc == 0 and interrupted[0]:
                # The engine tolerated interrupted evaluations as rejections: the run is not
                # a faithful sample of the target, so report it as interrupted.
                raise CascadeFFIError(
                    NUMENOMICS_ERR_ORACLE_EVAL,
                    "evaluation deadline reached",
                    func_name="numenomics_run_cascade",
                    interrupted=True,
                )
            return self._finish_run(
                rc,
                "numenomics_run_cascade",
                res_ptr,
                summary_ptr,
                err_ptr,
                int(oracle.dim),
                t0,
                eval_count=eval_counter[0],
                cap_exceeded=bool(cap_exceeded[0]),
                interrupted=bool(interrupted[0]),
            )
        finally:
            if summary_ptr.value:
                self._consume_c_string(summary_ptr)
            if res_ptr.value:
                self.lib.numenomics_result_free(res_ptr)
            self._free_oracle(oracle_ptr)

    def approximate(
        self,
        oracle: Any,
        budget: Any,
        rng: np.random.Generator,
        *,
        mode_flags: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """`apin` posterior worker entrypoint (`cpu-1`, `cpu-N`, `frontier`, `core`, `stan_core`).

        * `budget.max_draws` present: one run, output strictly capped at `max_draws` rows.
        * Pure wall-time budget: request sized from `max_seconds`, then independent runs are
          pooled while the predicted end of the next run stays inside the soft deadline.
        """
        dim = _stan_dim(oracle) if _is_stan_like(oracle) else int(oracle.dim)
        raw_seconds = getattr(budget, "max_seconds", None)
        try:
            max_seconds = float(raw_seconds) if raw_seconds is not None else 5.0
        except (TypeError, ValueError):
            max_seconds = 5.0
        if not (math.isfinite(max_seconds) and max_seconds > 0.0):
            max_seconds = 5.0
        has_draw_cap = getattr(budget, "max_draws", None) is not None
        raw_max_evals = getattr(budget, "max_evaluations", None)
        if raw_max_evals is None:
            raw_max_evals = getattr(budget, "max_evals", None)
        if raw_max_evals is not None and int(raw_max_evals) <= 0:
            # Explicit zero/negative evaluation budget: do not invoke native API (where 0 means unlimited).
            return np.empty((0, dim), dtype=np.float64), None
        max_evals = int(raw_max_evals) if raw_max_evals is not None else 0

        if has_draw_cap:
            max_draws = int(budget.max_draws)
            if max_draws <= 0:
                return np.empty((0, dim), dtype=np.float64), None
            n_chains = min(4, max(1, max_draws))
            per_chain_cap = max(1, max_draws // n_chains)
            if max_seconds <= 0.4:
                n_warmup, n_draws = 150, min(per_chain_cap, 250)
            elif max_seconds <= 1.5:
                n_warmup, n_draws = 300, min(per_chain_cap, 400)
            else:
                n_warmup, n_draws = 500, min(per_chain_cap, 600)
            if max_evals > 0:
                n_warmup = min(n_warmup, max(10, max_evals // (2 * n_chains)))
            seed = int(rng.integers(0, (1 << 63) - 1))
            out = self.run_cascade(
                oracle,
                n_chains=n_chains,
                n_warmup=n_warmup,
                n_draws=max(1, n_draws),
                max_evals=max_evals,
                seed=seed,
                mode_flags=mode_flags,
            )
            if out.summary.get("eval_cap_exceeded"):
                raise CascadeFFIError(
                    NUMENOMICS_ERR_ORACLE_EVAL,
                    "run exhausted evaluation cap before completion",
                    func_name="numenomics_run_cascade",
                    budget_exceeded=True,
                )
            return _cap_draws_and_weights(out.draws, out.log_weights, max_draws)

        t_start = time.perf_counter()
        soft_deadline = t_start + _POOL_SOFT_FRACTION * max_seconds
        hard_deadline = t_start + _POOL_HARD_FRACTION * max_seconds
        n_chains, n_warmup, n_draws = _wall_time_plan(max_seconds)
        native_stan = _is_stan_like(oracle) and self._use_native_stan()
        first_run_cap = 0
        if max_evals <= 0:
            # NUTS/SMC routes scale with n_warmup + n_draws: size them from a measured
            # per-evaluation cost (no evaluations spent when a cap is published), and cap the
            # first run's evaluations so a deep-treedepth target cannot run unbounded. The
            # native Stan path (serialized chains, no interruptible callbacks) gets a short
            # BridgeStan pilot for the same sizing.
            n_pilot = _PILOT_EVALS_STAN if native_stan else _PILOT_EVALS
            eval_s = _pilot_eval_seconds(oracle, dim, rng, n_pilot)
            if eval_s is not None:
                n_warmup, n_draws = _fit_iterations(n_chains, n_warmup, n_draws, eval_s, max_seconds)
                # native Stan is uncapped (iteration sizing only): a cap would force the adapter
                first_run_cap = 0 if native_stan else _safety_max_evals(eval_s, max_seconds)
        if max_evals > 0:
            n_warmup = min(n_warmup, max(10, max_evals // (2 * n_chains)))
        target_rows = n_chains * n_draws

        runs: list[CascadeRunResult] = []
        evals_used = 0
        slowest = 0.0
        safety_retries = 0
        while True:
            run_evals = 0 if runs else first_run_cap
            if max_evals > 0:
                run_evals = max_evals - evals_used
                if run_evals <= 0:
                    break
            seed = int(rng.integers(0, (1 << 63) - 1))
            t_run = time.perf_counter()
            try:
                out = self.run_cascade(
                    oracle,
                    n_chains=n_chains,
                    n_warmup=n_warmup,
                    n_draws=n_draws,
                    max_evals=run_evals,
                    seed=seed,
                    mode_flags=mode_flags,
                    # the first run is never cut short; extra callback-driven runs must not
                    # overrun the budget (the native Stan path has no callbacks to interrupt)
                    deadline=hard_deadline if runs else None,
                )
            except CascadeFFIError:
                if runs:
                    break  # an extra run failed or hit the deadline: keep the pooled runs
                raise
            slowest = max(slowest, time.perf_counter() - t_run)
            used = out.summary.get("callback_eval_count", out.summary.get("eval_count"))
            evals_used += int(used) if used is not None else 0
            if out.summary.get("eval_cap_exceeded"):
                # Cap exhaustion froze the chains mid-run: an interruption, never pooled.
                if runs:
                    break  # extra run truncated: discard it, keep the completed runs
                if max_evals > 0:
                    raise CascadeFFIError(
                        NUMENOMICS_ERR_ORACLE_EVAL,
                        "first run exhausted the evaluation cap before completion",
                        func_name="numenomics_run_cascade",
                        budget_exceeded=True,
                    )
                # Run 0 hit the internal wall-time safety cap: shrink and retry while the
                # wall budget allows, otherwise report the interruption.
                if safety_retries >= _SAFETY_MAX_RETRIES or time.perf_counter() > soft_deadline:
                    raise CascadeFFIError(
                        NUMENOMICS_ERR_ORACLE_EVAL,
                        "first run exhausted the wall-time safety evaluation cap",
                        func_name="numenomics_run_cascade",
                        budget_exceeded=True,
                    )
                safety_retries += 1
                n_warmup = max(10, n_warmup // 2)
                n_draws = max(10, n_draws // 2)
                target_rows = n_chains * n_draws
                continue
            runs.append(out)
            if len(runs) >= _POOL_MAX_RUNS:
                break
            if sum(_effective_rows(r) for r in runs) >= target_rows:
                break
            if time.perf_counter() + _POOL_RUN_SAFETY * slowest > soft_deadline:
                break
        return _pool_runs(runs, max(_POOL_MAX_ROWS, target_rows))

    def estimate_evidence(
        self,
        oracle: Any,
        rng: np.random.Generator,
        *,
        n_chains: int = 4,
        n_warmup: int = 400,
        n_draws: int = 500,
        max_evals: int = 0,
    ) -> tuple[float, float | None]:
        """`apin` evidence arena entrypoint returning `(log_z_hat, mcse)`.

        One run with the default request. Measured on `evidence/cpu-1/core`, a larger
        `n_draws` leaves the Tier-0 routes unchanged (their particle count is fixed natively)
        and multiplies Tier-1 wall time past the 3 s `b_high` budget, so the default stays.
        """
        seed = int(rng.integers(0, (1 << 63) - 1))
        out = self.run_cascade(
            oracle,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_draws=n_draws,
            max_evals=max_evals,
            seed=seed,
            mode_flags=MODE_REQUEST_EVIDENCE,
            normalization=NUMENOMICS_NORM_EXACT,
        )
        summary = out.summary
        log_z = summary.get(
            "log_evidence",
            summary.get("log_z_hat", summary.get("companion_log_evidence")),
        )
        if log_z is None or not math.isfinite(float(log_z)):
            raise RuntimeError(f"Cascade did not return a finite log_evidence: {summary}")
        mcse_raw = summary.get("mcse", summary.get("log_evidence_mcse"))
        mcse = float(mcse_raw) if mcse_raw is not None and math.isfinite(float(mcse_raw)) else None
        return float(log_z), mcse


_DEFAULT_FFI_CACHE: CascadeFFI | None = None


def get_default_cascade_ffi() -> CascadeFFI:
    """Return a cached `CascadeFFI` instance from `NUMENOMICS_FFI_LIB` or default build paths."""
    global _DEFAULT_FFI_CACHE
    if _DEFAULT_FFI_CACHE is None:
        _DEFAULT_FFI_CACHE = CascadeFFI(_resolve_default_lib_path())
    return _DEFAULT_FFI_CACHE


def approximate(oracle: Any, budget: Any, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None]:
    """Module-level `apin` posterior entrypoint backed by `CascadeFFI`."""
    return get_default_cascade_ffi().approximate(oracle, budget, rng)


def estimate_evidence(oracle: Any, rng: np.random.Generator) -> tuple[float, float | None]:
    """Module-level `apin` evidence entrypoint backed by `CascadeFFI`."""
    return get_default_cascade_ffi().estimate_evidence(oracle, rng)
