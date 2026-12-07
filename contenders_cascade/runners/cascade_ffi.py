"""Clean ctypes Python wrapper around `libnumenomics_ffi.so` for Numenomics Cascade.

Exposes:
- `CascadeFFI(lib_path)` registering a `NumenomicsOracleVTable` matching
  `numenomics/bindings/numenomics-ffi/src/lib.rs` and calling `numenomics_run_cascade`.
- `approximate(oracle, budget, rng)` for `apin` posterior arenas
  (`cpu-1`, `cpu-N`, `frontier`, `core`, `stan_core`).
- `estimate_evidence(oracle, rng)` for the `apin` `evidence` arena.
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
    ) -> None:
        self.status_code = int(status_code)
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


class CascadeFFI:
    """ctypes wrapper around `libnumenomics_ffi.so` for Numenomics Cascade."""

    def __init__(self, lib_path: str | Path) -> None:
        self.lib_path = Path(lib_path)
        if not self.lib_path.is_file():
            raise FileNotFoundError(f"libnumenomics_ffi.so not found at {self.lib_path}")

        lib = ctypes.CDLL(str(self.lib_path))
        self.lib = lib

        lib.numenomics_error_message.argtypes = [ctypes.c_void_p]
        lib.numenomics_error_message.restype = ctypes.c_char_p
        lib.numenomics_error_free.argtypes = [ctypes.c_void_p]
        lib.numenomics_error_free.restype = None
        lib.numenomics_string_free.argtypes = [ctypes.c_void_p]
        lib.numenomics_string_free.restype = None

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

    def _consume_error(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr.value:
            return "unknown error"
        try:
            raw = self.lib.numenomics_error_message(err_ptr)
            return raw.decode("utf-8", errors="replace") if raw else "unknown error"
        finally:
            self.lib.numenomics_error_free(err_ptr)

    def _consume_c_string(self, str_ptr: ctypes.c_void_p) -> str:
        if not str_ptr.value:
            return ""
        try:
            raw = ctypes.cast(str_ptr, ctypes.c_char_p).value
            return raw.decode("utf-8", errors="replace") if raw else ""
        finally:
            self.lib.numenomics_string_free(str_ptr)

    def _register_oracle(
        self,
        oracle: Any,
        *,
        normalization: int = NUMENOMICS_NORM_EXACT,
        max_evals: int = 0,
    ) -> tuple[ctypes.c_void_p, tuple[Any, ...], list[int], list[bool], list[BaseException | None]]:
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
        callback_exc: list[BaseException | None] = [None]

        @RELEASE_FN
        def _release(_ctx: Any) -> None:
            return None

        @LOG_DENSITY_FN
        def _lp(_ctx: Any, theta_ptr: Any, d: int, out_lp: Any, _eb: Any, _ebl: int, _ew: Any) -> int:
            try:
                if eval_cap > 0 and eval_counter[0] >= eval_cap:
                    cap_exceeded[0] = True
                    return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
                eval_counter[0] += 1
                arr = np.ctypeslib.as_array(theta_ptr, shape=(d,))
                val = float(lp_fn(arr))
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
                eval_counter[0] += 1
                arr = np.ctypeslib.as_array(theta_ptr, shape=(d,))
                val, grad = lp_grad_fn(arr)
                val_f = float(val)
                if val_f == -math.inf:
                    return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
                g_arr = np.asarray(grad, dtype=np.float64)
                if not math.isfinite(val_f) or not np.all(np.isfinite(g_arr)):
                    return NUMENOMICS_EVAL_DOMAIN_ERROR
                out_lp[0] = val_f
                dst = np.ctypeslib.as_array(out_grad, shape=(d,))
                dst[:] = g_arr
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
        keepalive = (vtable, _release, _lp, _lpg)
        return oracle_ptr, keepalive, eval_counter, cap_exceeded, callback_exc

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
            return np.array(raw.transpose(1, 2, 0).reshape(nc * nd, np_), dtype=np.float64, copy=True, order="C")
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
    ) -> CascadeRunResult:
        """Execute `numenomics_run_cascade` on `oracle` and return draws, weights, and summary."""
        if not hasattr(self.lib, "numenomics_run_cascade"):
            raise RuntimeError(f"{self.lib_path} does not export `numenomics_run_cascade`")

        t0 = time.perf_counter()
        oracle_ptr, _keepalive, eval_counter, cap_exceeded, callback_exc = self._register_oracle(
            oracle,
            normalization=normalization,
            max_evals=max_evals,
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
            if rc != 0:
                raise CascadeFFIError(
                    rc,
                    self._consume_error(err_ptr),
                    func_name="numenomics_run_cascade",
                    budget_exceeded=bool(cap_exceeded[0]),
                )

            summary_str = self._consume_c_string(summary_ptr)
            summary_ptr = ctypes.c_void_p()
            summary = json.loads(summary_str) if summary_str else {}
            summary["callback_eval_count"] = eval_counter[0]
            summary["eval_cap_exceeded"] = bool(cap_exceeded[0])

            draws = np.empty((0, int(oracle.dim)), dtype=np.float64)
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
        """`apin` posterior worker entrypoint (`cpu-1`, `cpu-N`, `frontier`, `core`, `stan_core`)."""
        max_seconds = float(getattr(budget, "max_seconds", 5.0))
        max_draws = int(getattr(budget, "max_draws", 1200))
        raw_max_evals = getattr(budget, "max_evaluations", None)
        if raw_max_evals is None:
            raw_max_evals = getattr(budget, "max_evals", None)
        if raw_max_evals is not None and int(raw_max_evals) <= 0:
            # Explicit zero/negative evaluation budget: do not invoke native API (where 0 means unlimited).
            return np.empty((0, int(oracle.dim)), dtype=np.float64), None
        if max_draws <= 0:
            return np.empty((0, int(oracle.dim)), dtype=np.float64), None
        max_evals = int(raw_max_evals) if raw_max_evals is not None else 0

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
        return _cap_draws_and_weights(out.draws, out.log_weights, max_draws)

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
        """`apin` evidence arena entrypoint returning `(log_z_hat, mcse)`."""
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


def _resolve_default_lib_path() -> Path:
    env_path = os.environ.get("NUMENOMICS_FFI_LIB")
    if env_path:
        return Path(env_path)
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        repo_root / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
        Path("/content/numenomics_bench/numenomics/target/release/libnumenomics_ffi.so"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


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
