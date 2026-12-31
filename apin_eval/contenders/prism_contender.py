"""Prism amortized & simulation-based inference contender (`sbi` and `amortized` arenas).

Sibling sampler to Cascade:
- **P1 (`SupportTransform`)**: Exact coordinatewise support diffeomorphisms (`bounded` logit,
  `lower` log-shift, `upper` neg-log-shift, `unbounded`) composed with train-split shrinkage
  Cholesky whitening (`theta <-> u in R^d`), guaranteeing 100% in-support draws and exact
  normalized pushforward densities (`log q_theta(theta | y)`).
- **P2 (`ChartMixtureRqs` / `PrismMdn` / `PrismHaarRqs`)**: Multi-chart full-Cholesky + Haar-RQS
  residual spline flows breaking the single-flow homeomorphism bottleneck on disconnected modes.
- **P3 (`PrismEncoder`)**: Structure-aware encoders for `dense` vectors, variable-$N$
  `exchangeable_set`s (`DeepSet++` first + second moment + covariance + count pooling), and
  `sequence_1d` trajectories (differences, autocovariances, segment quantiles).
- **P4 (`3-Way Portfolio Stacking + LocalBankKde`)**: Strictly disjoint Train / Selection /
  Calibration splits; monotone EM proper-log-score stacking of neural heads, normalized
  local-regression shrinkage KDE, and defensive prior floor.
- **P5 (`Multimodal Defensive Oracle Polish`)**: In the `amortized` arena (`oracle is not None`),
  evaluates the exact multimodal `log q_Prism(theta | y)` inside a defensive Student-t mixture
  (never collapsing multimodal posteriors to a unimodal mean/covariance!) and escalates to
  preconditioned MALA rejuvenation when ESS is low.

Backend selection via `NUMENOMICS_PRISM_BACKEND` (`auto` | `rust` | `python`):
- `rust`: Requires `libnumenomics_ffi.so` exporting `numenomics_prism_*` (raises if absent).
- `auto` (default): Uses native Rust `numenomics_prism_*` when built, otherwise runs the
  pure-NumPy/SciPy reference P1-P5 implementation.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import weakref
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial import cKDTree
from scipy.special import expit, logsumexp

from apin_eval.prism_eval import (
    ParamBound,
    SharedSimulationBank,
    SharedSupportBijection,
    StructuredFamily,
    apply_shared_defensive_oracle_polish,
    oracle_proposal_count,
)
from apin_eval.sbi import (
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    RepeatedInferenceOutput,
)
from apin_eval.sbi_contracts import (
    PosteriorCapability,
    SimulationBudgetLedger,
    infer_effective_cpu_cores,
    pin_sbi_threads,
    resolve_hardware_profile,
)
from apin_eval.contenders import _native

PRISM_BACKEND_ENV = "NUMENOMICS_PRISM_BACKEND"

_PRISM_DENSE_SYMBOLS = (
    "numenomics_prism_fit_dense",
    "numenomics_prism_sample_dense",
    "numenomics_prism_log_prob_dense",
    "numenomics_prism_free",
)
_PRISM_SET_SYMBOLS = (
    "numenomics_prism_fit_sets",
    "numenomics_prism_sample_sets",
    "numenomics_prism_log_prob_sets",
)


def _prism_backend_choice() -> str:
    val = os.environ.get(PRISM_BACKEND_ENV, "auto").strip().lower() or "auto"
    if val not in ("auto", "rust", "python"):
        raise ValueError(f"{PRISM_BACKEND_ENV}={val!r}; expected 'auto', 'rust', or 'python'")
    return val


# ---------------------------------------------------------------------------
# Native Rust FFI bindings (`libnumenomics_ffi.so::numenomics_prism_*`)
# ---------------------------------------------------------------------------


class _PrismFFI:
    """ctypes bindings for `numenomics_prism_*` in `libnumenomics_ffi.so`."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        vp = ctypes.c_void_p
        sz = ctypes.c_size_t
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int32)
        szp = ctypes.POINTER(ctypes.c_size_t)
        cp = ctypes.c_char_p
        pvp = ctypes.POINTER(vp)

        self.lib = lib
        self.has_sets = all(hasattr(lib, s) for s in _PRISM_SET_SYMBOLS)

        # numenomics_prism_fit_dense(
        #   train_y, n_train, d_y, train_theta, d_theta,
        #   support_kinds, support_lo, support_hi, config_json, seed,
        #   out_model, out_summary_json, out_err)
        lib.numenomics_prism_fit_dense.argtypes = [
            dp,
            sz,
            sz,
            dp,
            sz,
            ip,
            dp,
            dp,
            cp,
            ctypes.c_uint64,
            pvp,
            pvp,
            pvp,
        ]
        lib.numenomics_prism_fit_dense.restype = ctypes.c_int

        # numenomics_prism_sample_dense(
        #   model, eval_y, n_eval, n_samples_per_eval, seed,
        #   out_samples, out_log_q, out_ood_score, out_err)
        lib.numenomics_prism_sample_dense.argtypes = [vp, dp, sz, sz, ctypes.c_uint64, dp, dp, dp, pvp]
        lib.numenomics_prism_sample_dense.restype = ctypes.c_int

        # numenomics_prism_log_prob_dense(
        #   model, eval_y, n_eval, eval_theta, n_points_per_eval, out_log_q, out_err)
        lib.numenomics_prism_log_prob_dense.argtypes = [vp, dp, sz, dp, sz, dp, pvp]
        lib.numenomics_prism_log_prob_dense.restype = ctypes.c_int

        lib.numenomics_prism_free.argtypes = [vp]
        lib.numenomics_prism_free.restype = None

        self.has_json = hasattr(lib, "numenomics_prism_to_json") and hasattr(lib, "numenomics_prism_from_json")
        if self.has_json:
            lib.numenomics_prism_to_json.argtypes = [vp, pvp, pvp]
            lib.numenomics_prism_to_json.restype = ctypes.c_int
            lib.numenomics_prism_from_json.argtypes = [cp, pvp, pvp]
            lib.numenomics_prism_from_json.restype = ctypes.c_int

        self.has_prior_shift = hasattr(lib, "numenomics_prism_prior_shift_resample")
        if self.has_prior_shift:
            # numenomics_prism_prior_shift_resample(
            #   candidates, log_ratios, n_candidates, d_theta, n_out, seed,
            #   out_draws, out_ess, out_psis_k_hat, out_err)
            lib.numenomics_prism_prior_shift_resample.argtypes = [
                dp,
                dp,
                sz,
                sz,
                sz,
                ctypes.c_uint64,
                dp,
                dp,
                dp,
                pvp,
            ]
            lib.numenomics_prism_prior_shift_resample.restype = ctypes.c_int

        if self.has_sets:
            # numenomics_prism_fit_sets(
            #   schema_kind, items_flat, set_offsets, n_train, item_dim,
            #   train_theta, d_theta, support_kinds, support_lo, support_hi,
            #   config_json, seed, out_model, out_summary_json, out_err)
            lib.numenomics_prism_fit_sets.argtypes = [
                ctypes.c_int32,
                dp,
                szp,
                sz,
                sz,
                dp,
                sz,
                ip,
                dp,
                dp,
                cp,
                ctypes.c_uint64,
                pvp,
                pvp,
                pvp,
            ]
            lib.numenomics_prism_fit_sets.restype = ctypes.c_int

            # numenomics_prism_sample_sets(
            #   model, items_flat, set_offsets, n_eval, n_samples_per_eval, seed,
            #   out_samples, out_log_q, out_ood_score, out_err)
            lib.numenomics_prism_sample_sets.argtypes = [
                vp,
                dp,
                szp,
                sz,
                sz,
                ctypes.c_uint64,
                dp,
                dp,
                dp,
                pvp,
            ]
            lib.numenomics_prism_sample_sets.restype = ctypes.c_int

            # numenomics_prism_log_prob_sets(
            #   model, items_flat, set_offsets, n_eval, eval_theta, n_points_per_eval,
            #   out_log_q, out_err)
            lib.numenomics_prism_log_prob_sets.argtypes = [vp, dp, szp, sz, dp, sz, dp, pvp]
            lib.numenomics_prism_log_prob_sets.restype = ctypes.c_int

    def error(self, err: ctypes.c_void_p, fn: str, rc: int) -> RuntimeError:
        return RuntimeError(f"{fn} failed (rc={rc}): {_native.consume_error(self.lib, err)}")

    def take_string(self, ptr: ctypes.c_void_p) -> str:
        return _native.take_string(self.lib, ptr)

    def prior_shift_resample(
        self,
        candidates: np.ndarray,
        log_ratios: np.ndarray,
        n_out: int,
        seed: int,
    ) -> tuple[np.ndarray, float, float]:
        if not self.has_prior_shift:
            raise RuntimeError("loaded libnumenomics_ffi does not export numenomics_prism_prior_shift_resample")
        cand = np.require(candidates, dtype=np.float64, requirements=("C_CONTIGUOUS", "ALIGNED"))
        lr = np.require(log_ratios, dtype=np.float64, requirements=("C_CONTIGUOUS", "ALIGNED"))
        if cand.ndim != 2 or cand.shape[0] < 2 or cand.shape[1] < 1:
            raise ValueError(f"candidates must have shape (n_candidates>=2, d_theta>=1), got {cand.shape}")
        if lr.ndim != 1 or lr.shape[0] != cand.shape[0]:
            raise ValueError(f"log_ratios shape {lr.shape} mismatches candidates count {cand.shape[0]}")
        n_out_int = int(n_out)
        if n_out_int < 1:
            raise ValueError(f"n_out must be >= 1, got {n_out}")
        n_cand, d_theta = cand.shape
        out_draws = np.empty((n_out_int, d_theta), dtype=np.float64)
        out_ess = np.empty(1, dtype=np.float64)
        out_k_hat = np.empty(1, dtype=np.float64)
        err = ctypes.c_void_p()
        rc = self.lib.numenomics_prism_prior_shift_resample(
            _c_f64(cand),
            _c_f64(lr),
            n_cand,
            d_theta,
            n_out_int,
            ctypes.c_uint64(seed),
            _c_f64(out_draws),
            _c_f64(out_ess),
            _c_f64(out_k_hat),
            ctypes.byref(err),
        )
        if rc != 0:
            raise self.error(err, "numenomics_prism_prior_shift_resample", rc)
        return out_draws, float(out_ess[0]), float(out_k_hat[0])


_PRISM_FFI_CACHE: dict[str, _PrismFFI | None] = {}


def _get_prism_ffi() -> _PrismFFI | None:
    choice = _prism_backend_choice()
    if choice == "python":
        return None
    path = _native.resolve_default_lib_path()
    key = str(path)
    if key not in _PRISM_FFI_CACHE:
        ffi: _PrismFFI | None = None
        if path.is_file():
            try:
                lib = _native.load_cdll(path)
                if all(hasattr(lib, s) for s in _PRISM_DENSE_SYMBOLS):
                    ffi = _PrismFFI(lib)
            except OSError:
                ffi = None
        _PRISM_FFI_CACHE[key] = ffi
    ffi = _PRISM_FFI_CACHE[key]
    if ffi is None and choice == "rust":
        raise RuntimeError(f"{PRISM_BACKEND_ENV}=rust but {path} is missing or lacks {_PRISM_DENSE_SYMBOLS}")
    return ffi


def _c_f64(a: np.ndarray) -> Any:
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _c_i32(a: np.ndarray) -> Any:
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _c_usize(a: np.ndarray) -> Any:
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t))


class _RustPrismHandle:
    """RAII wrapper around opaque `NumenomicsPrismModel`."""

    backend = "rust_ffi"

    def __init__(
        self,
        ffi: _PrismFFI,
        *,
        obs_kind: str,
        item_dim: int,
        ys_list: list[np.ndarray] | np.ndarray,
        thetas: np.ndarray,
        bounds: tuple[ParamBound, ...],
        config_json: str | None,
        seed: int,
    ) -> None:
        self._ffi = ffi
        self.obs_kind = obs_kind if (obs_kind != "dense" and ffi.has_sets) else "dense"
        self.item_dim = item_dim
        th = np.ascontiguousarray(thetas, dtype=np.float64)
        n_train, self.d_theta = th.shape

        kinds = np.array([b.ffi_code() for b in bounds], dtype=np.int32)
        lo = np.array([b.lo if math.isfinite(b.lo) else 0.0 for b in bounds], dtype=np.float64)
        hi = np.array([b.hi if math.isfinite(b.hi) else 0.0 for b in bounds], dtype=np.float64)
        cfg_bytes = config_json.encode("utf-8") if config_json else None

        model, summ, err = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        if self.obs_kind == "dense":
            y_mat = np.ascontiguousarray(ys_list, dtype=np.float64)
            self.d_y = y_mat.shape[1]
            rc = ffi.lib.numenomics_prism_fit_dense(
                _c_f64(y_mat),
                n_train,
                self.d_y,
                _c_f64(th),
                self.d_theta,
                _c_i32(kinds),
                _c_f64(lo),
                _c_f64(hi),
                cfg_bytes,
                ctypes.c_uint64(seed),
                ctypes.byref(model),
                ctypes.byref(summ),
                ctypes.byref(err),
            )
            fn_name = "numenomics_prism_fit_dense"
        else:
            schema_code = 3 if self.obs_kind == "nested_set" else (1 if self.obs_kind == "exchangeable_set" else 2)
            flat, offsets = _pack_csr_sets(ys_list, item_dim)
            self.d_y = 0
            fn_name = "numenomics_prism_fit_sets"

            def _fit_sets(code: int) -> int:
                return ffi.lib.numenomics_prism_fit_sets(
                    ctypes.c_int32(code),
                    _c_f64(flat),
                    _c_usize(offsets),
                    n_train,
                    item_dim,
                    _c_f64(th),
                    self.d_theta,
                    _c_i32(kinds),
                    _c_f64(lo),
                    _c_f64(hi),
                    cfg_bytes,
                    ctypes.c_uint64(seed),
                    ctypes.byref(model),
                    ctypes.byref(summ),
                    ctypes.byref(err),
                )

            rc = _fit_sets(schema_code)
            if (rc != 0 or not model.value) and schema_code == 3:
                if model.value:
                    ffi.lib.numenomics_prism_free(model)
                    model = ctypes.c_void_p()
                if summ.value:
                    ffi.take_string(summ)
                    summ = ctypes.c_void_p()
                msg = _native.consume_error(ffi.lib, err)
                err = ctypes.c_void_p()
                if rc != 0 and re.search(r"\binvalid schema_kind 3\b", msg):
                    # Graceful fallback for older libnumenomics_ffi binaries without NestedSet (schema_kind=3).
                    rc = _fit_sets(1)
                else:
                    raise RuntimeError(f"{fn_name} failed (rc={rc}): {msg}")

        if rc != 0 or not model.value:
            if model.value:
                ffi.lib.numenomics_prism_free(model)
            if summ.value:
                ffi.take_string(summ)
            raise ffi.error(err, fn_name, rc)
        self._ptr = model
        self._finalizer = weakref.finalize(self, ffi.lib.numenomics_prism_free, ctypes.c_void_p(model.value))
        txt = ffi.take_string(summ)
        try:
            self.summary = json.loads(txt) if txt else {}
        except json.JSONDecodeError:
            self.summary = {"raw": txt}

    def sample_batch(
        self, ys: np.ndarray, n_draws: int, seed: int, *, ood=None
    ) -> tuple[np.ndarray, np.ndarray]:
        batch = len(ys)
        if ood is not None and (
            ood.shape != (batch,)
            or ood.dtype != np.float64
            or not ood.flags.c_contiguous
            or not ood.flags.writeable
        ):
            raise ValueError("expected a writable contiguous float64 OOD buffer of length batch")
        out_samples = np.empty((batch, n_draws, self.d_theta), dtype=np.float64)
        out_lq = np.empty((batch, n_draws), dtype=np.float64)
        err = ctypes.c_void_p()
        if self.obs_kind == "dense":
            y_arr = np.ascontiguousarray(np.asarray(ys, dtype=np.float64).reshape(batch, self.d_y))
            rc = self._ffi.lib.numenomics_prism_sample_dense(
                self._ptr,
                _c_f64(y_arr),
                batch,
                n_draws,
                ctypes.c_uint64(seed),
                _c_f64(out_samples),
                _c_f64(out_lq),
                _c_f64(ood) if ood is not None else None,
                ctypes.byref(err),
            )
            if rc != 0:
                raise self._ffi.error(err, "numenomics_prism_sample_dense", rc)
        else:
            flat, offsets = _pack_csr_sets(ys, self.item_dim)
            rc = self._ffi.lib.numenomics_prism_sample_sets(
                self._ptr,
                _c_f64(flat),
                _c_usize(offsets),
                batch,
                n_draws,
                ctypes.c_uint64(seed),
                _c_f64(out_samples),
                _c_f64(out_lq),
                _c_f64(ood) if ood is not None else None,
                ctypes.byref(err),
            )
            if rc != 0:
                raise self._ffi.error(err, "numenomics_prism_sample_sets", rc)
        return out_samples, out_lq

    def log_prob_one(self, y_obs: np.ndarray, thetas: np.ndarray) -> np.ndarray:
        th_arr = np.ascontiguousarray(np.atleast_2d(np.asarray(thetas, dtype=np.float64)))
        n_pts = th_arr.shape[0]
        out_lq = np.empty(n_pts, dtype=np.float64)
        err = ctypes.c_void_p()
        if self.obs_kind == "dense":
            y_arr = np.ascontiguousarray(np.asarray(y_obs, dtype=np.float64).reshape(1, self.d_y))
            rc = self._ffi.lib.numenomics_prism_log_prob_dense(
                self._ptr,
                _c_f64(y_arr),
                1,
                _c_f64(th_arr),
                n_pts,
                _c_f64(out_lq),
                ctypes.byref(err),
            )
            if rc != 0:
                raise self._ffi.error(err, "numenomics_prism_log_prob_dense", rc)
        else:
            flat, offsets = _pack_csr_sets([y_obs], self.item_dim)
            rc = self._ffi.lib.numenomics_prism_log_prob_sets(
                self._ptr,
                _c_f64(flat),
                _c_usize(offsets),
                1,
                _c_f64(th_arr),
                n_pts,
                _c_f64(out_lq),
                ctypes.byref(err),
            )
            if rc != 0:
                raise self._ffi.error(err, "numenomics_prism_log_prob_sets", rc)
        return out_lq

    def to_json(self) -> str | None:
        if not self._ffi.has_json:
            return None
        out_json, err = ctypes.c_void_p(), ctypes.c_void_p()
        rc = self._ffi.lib.numenomics_prism_to_json(self._ptr, ctypes.byref(out_json), ctypes.byref(err))
        if rc != 0:
            raise self._ffi.error(err, "numenomics_prism_to_json", rc)
        return self._ffi.take_string(out_json)

    def log_prob_batch(self, ys: np.ndarray, thetas: np.ndarray) -> np.ndarray:
        batch = len(ys)
        th_arr = np.ascontiguousarray(np.asarray(thetas, dtype=np.float64).reshape(batch, self.d_theta))
        out_lq = np.empty(batch, dtype=np.float64)
        err = ctypes.c_void_p()
        if self.obs_kind == "dense":
            y_arr = np.ascontiguousarray(np.asarray(ys, dtype=np.float64).reshape(batch, self.d_y))
            rc = self._ffi.lib.numenomics_prism_log_prob_dense(
                self._ptr,
                _c_f64(y_arr),
                batch,
                _c_f64(th_arr),
                1,
                _c_f64(out_lq),
                ctypes.byref(err),
            )
            if rc != 0:
                raise self._ffi.error(err, "numenomics_prism_log_prob_dense", rc)
        else:
            flat, offsets = _pack_csr_sets(ys, self.item_dim)
            rc = self._ffi.lib.numenomics_prism_log_prob_sets(
                self._ptr,
                _c_f64(flat),
                _c_usize(offsets),
                batch,
                _c_f64(th_arr),
                1,
                _c_f64(out_lq),
                ctypes.byref(err),
            )
            if rc != 0:
                raise self._ffi.error(err, "numenomics_prism_log_prob_sets", rc)
        return out_lq


def _pack_csr_sets(ys: list[np.ndarray] | np.ndarray, item_dim: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(ys, np.ndarray) and ys.ndim == 2:
        n_rows = ys.shape[0]
        n_items = ys.shape[1] // item_dim
        flat = np.ascontiguousarray(ys.reshape(-1), dtype=np.float64)
        offsets = np.arange(0, (n_rows + 1) * n_items, n_items, dtype=np.uintp)
        return flat, offsets
    chunks: list[np.ndarray] = []
    offs = [0]
    for row in ys:
        arr = np.asarray(row, dtype=np.float64).reshape(-1, item_dim)
        chunks.append(arr.reshape(-1))
        offs.append(offs[-1] + arr.shape[0])
    flat = np.ascontiguousarray(np.concatenate(chunks) if chunks else np.empty(0), dtype=np.float64)
    offsets = np.ascontiguousarray(offs, dtype=np.uintp)
    return flat, offsets


# ---------------------------------------------------------------------------
# Automatic support inference (when StructuredFamily metadata is not attached)
# ---------------------------------------------------------------------------


def _infer_param_bounds(family: GenerativeFamily, train_thetas: np.ndarray) -> tuple[ParamBound, ...]:
    """Detect exact coordinate support from `prior_log_density` via axis bisection (zero name checks!)."""
    d = family.theta_dim
    pld = family.prior_log_density
    if pld is None or family.prior_full_support:
        return tuple(ParamBound("unbounded") for _ in range(d))

    center = np.median(train_thetas, axis=0)
    if float(pld(center)) <= -1e8:
        center = train_thetas[0].copy()

    bounds: list[ParamBound] = []
    for j in range(d):
        th_min = float(np.min(train_thetas[:, j]))
        th_max = float(np.max(train_thetas[:, j]))
        span = max(th_max - th_min, 1e-3)

        # Probe far negative and far positive along coordinate j
        probe_lo = center.copy()
        probe_lo[j] = th_min - 50.0 * span - 100.0
        has_lo = float(pld(probe_lo)) <= -1e8

        probe_hi = center.copy()
        probe_hi[j] = th_max + 50.0 * span + 100.0
        has_hi = float(pld(probe_hi)) <= -1e8

        lo_val = -math.inf
        hi_val = math.inf

        if has_lo:
            # Find exterior bracket just outside th_min
            out_pt = th_min - 2.0 * span - 1.0
            p = center.copy()
            p[j] = out_pt
            while float(pld(p)) > -1e8 and out_pt > -1e7:
                out_pt -= 10.0 * span + 10.0
                p[j] = out_pt
            if float(pld(p)) <= -1e8:
                in_pt = th_min
                for _ in range(44):
                    mid = 0.5 * (out_pt + in_pt)
                    p[j] = mid
                    if float(pld(p)) > -1e8:
                        in_pt = mid
                    else:
                        out_pt = mid
                lo_val = round(0.5 * (out_pt + in_pt), 7)

        if has_hi:
            out_pt = th_max + 2.0 * span + 1.0
            p = center.copy()
            p[j] = out_pt
            while float(pld(p)) > -1e8 and out_pt < 1e7:
                out_pt += 10.0 * span + 10.0
                p[j] = out_pt
            if float(pld(p)) <= -1e8:
                in_pt = th_max
                for _ in range(44):
                    mid = 0.5 * (out_pt + in_pt)
                    p[j] = mid
                    if float(pld(p)) > -1e8:
                        in_pt = mid
                    else:
                        out_pt = mid
                hi_val = round(0.5 * (out_pt + in_pt), 7)

        if math.isfinite(lo_val) and math.isfinite(hi_val) and lo_val < hi_val:
            bounds.append(ParamBound("bounded", lo_val, hi_val))
        elif math.isfinite(lo_val):
            bounds.append(ParamBound("lower", lo=lo_val))
        elif math.isfinite(hi_val):
            bounds.append(ParamBound("upper", hi=hi_val))
        else:
            bounds.append(ParamBound("unbounded"))
    return tuple(bounds)


# ---------------------------------------------------------------------------
# Pure-NumPy/SciPy Reference Prism Implementation (P1 - P5)
# ---------------------------------------------------------------------------


class _SupportWhitener:
    """P1: Exact support diffeomorphism + train-split shrinkage Cholesky whitening (`theta <-> u`)."""

    def __init__(self, bounds: tuple[ParamBound, ...], train_thetas: np.ndarray) -> None:
        self.bounds = bounds
        self.d = len(bounds)
        self.support = SharedSupportBijection(bounds)
        w, _ = self.support.forward(train_thetas)
        self.w_mean = np.mean(w, axis=0)
        wc = w - self.w_mean[None, :]
        n = max(w.shape[0], 2)
        emp_cov = (wc.T @ wc) / (n - 1)
        gamma = (self.d + 2.0) / (n + self.d + 2.0)
        diag_cov = np.diag(np.maximum(np.diag(emp_cov), 1e-6))
        cov = (1.0 - gamma) * emp_cov + gamma * diag_cov + 1e-7 * np.eye(self.d)
        cov = 0.5 * (cov + cov.T)
        self.chol_w = np.linalg.cholesky(cov)
        self.log_det_chol = float(np.sum(np.log(np.diag(self.chol_w))))

    def theta_to_u(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (u, log |det du/dtheta|)."""
        w, ld = self.support.forward(np.atleast_2d(theta))
        u = solve_triangular(self.chol_w, (w - self.w_mean).T, lower=True, check_finite=False).T
        return u, ld - self.log_det_chol

    def u_to_theta(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (theta, log |det dtheta/du|)."""
        w = self.w_mean + np.atleast_2d(u) @ self.chol_w.T
        theta = self.support.inverse(w)
        _, ld = self.support.forward(theta)
        return theta, self.log_det_chol - ld


class _StructuredSummaryEncoder:
    """P3: Structure-aware encoder (`dense`, `exchangeable_set` DeepSet++, `sequence_1d`) + ridge moment head."""

    def __init__(
        self,
        ys_train: list[np.ndarray] | np.ndarray,
        u_train: np.ndarray,
        obs_kind: str,
        item_dim: int,
        rng: np.random.Generator,
    ) -> None:
        self.obs_kind = obs_kind
        self.item_dim = item_dim
        self._rff_w: np.ndarray | None = None
        self._rff_b: np.ndarray | None = None
        if obs_kind in {"exchangeable_set", "nested_set"}:
            self._rff_w = rng.standard_normal((item_dim, 24)) / math.sqrt(max(item_dim, 1))
            self._rff_b = rng.uniform(-1.5, 1.5, size=24)

        raw_feats = self._raw_features(ys_train)
        self.f_med = np.median(raw_feats, axis=0)
        iqr = np.subtract(*np.percentile(raw_feats, [75, 25], axis=0)) / 1.349
        sd = np.std(raw_feats, axis=0)
        self.f_scale = np.where(iqr > 1e-6, iqr, np.where(sd > 1e-6, sd, 1.0))

        z = self._std_raw(raw_feats)
        # Random ReLU expansion + out-of-fold ridge regression onto `[u, u^2, u_i*u_j]`
        d_z = z.shape[1]
        n_rf = min(256, max(96, 4 * d_z))
        self.w_rf = rng.standard_normal((d_z, n_rf)) / math.sqrt(max(d_z, 1))
        self.b_rf = rng.uniform(-1.5, 1.5, size=n_rf)
        phi = self._phi_basis(z)

        d_u = u_train.shape[1]
        targets_list = [u_train, u_train * u_train]
        if d_u <= 6:
            iu0, iu1 = np.triu_indices(d_u, k=1)
            if iu0.size > 0:
                targets_list.append(u_train[:, iu0] * u_train[:, iu1])
        t_mat = np.hstack(targets_list)

        # Choose ridge penalty on internal 80/20 split of train rows
        n_tr = phi.shape[0]
        n_sub = max(8, int(0.8 * n_tr))
        p_a, t_a = phi[:n_sub], t_mat[:n_sub]
        p_b, t_b = phi[n_sub:], t_mat[n_sub:]
        g = p_a.T @ p_a
        rhs = p_a.T @ t_a
        evals, evecs = np.linalg.eigh(g)
        proj = evecs.T @ rhs
        pb_v = p_b @ evecs
        best_err = math.inf
        best_coef = evecs @ (proj / (evals + 1.0)[:, None])
        for lam in np.geomspace(1e-2, 1e3, 11) * (n_sub / 100.0):
            pc = proj / np.maximum(evals + lam, 1e-10)[:, None]
            err = float(np.mean((pb_v @ pc - t_b) ** 2)) if p_b.shape[0] > 0 else 0.0
            if err < best_err:
                best_err = err
                best_coef = evecs @ pc
        self.ridge_coef = best_coef

        s_tr = self._assemble(z, phi @ self.ridge_coef)
        self.s_mean = np.mean(s_tr, axis=0)
        self.s_std = np.where(np.std(s_tr, axis=0) > 1e-6, np.std(s_tr, axis=0), 1.0)

    def _raw_features(self, ys: list[np.ndarray] | np.ndarray) -> np.ndarray:
        if self.obs_kind == "dense":
            arr = np.atleast_2d(np.asarray(ys, dtype=np.float64))
            return arr
        rows: list[np.ndarray] = []
        iterable = (
            [ys[i] for i in range(ys.shape[0])]
            if isinstance(ys, np.ndarray) and ys.ndim >= 2
            else (ys if isinstance(ys, list) else [ys])
        )
        for item in iterable:
            mat = np.asarray(item, dtype=np.float64).reshape(-1, self.item_dim)
            n_it = mat.shape[0]
            mu = np.mean(mat, axis=0)
            centered = mat - mu[None, :]
            sd = np.sqrt(np.mean(centered * centered, axis=0) + 1e-8)
            mn = np.min(mat, axis=0)
            mx = np.max(mat, axis=0)
            cnt = np.array([math.log(max(n_it, 1)), 1.0 / math.sqrt(max(n_it, 1))], dtype=np.float64)
            parts = [mu, sd, mn, mx, cnt]
            if self.obs_kind in {"exchangeable_set", "nested_set"}:
                if self.item_dim <= 8:
                    cov = (centered.T @ centered) / max(n_it, 1)
                    iu = np.triu_indices(self.item_dim)
                    parts.append(cov[iu])
                assert self._rff_w is not None and self._rff_b is not None
                h = np.maximum(mat @ self._rff_w + self._rff_b[None, :], 0.0)
                parts.extend([np.mean(h, axis=0), np.std(h, axis=0)])
            else:
                # sequence_1d: temporal endpoints, differences, lag-1 autocovariance, quartile means
                parts.extend([mat[0], mat[-1]])
                if n_it >= 2:
                    dy = np.diff(mat, axis=0)
                    parts.extend([np.mean(np.abs(dy), axis=0), np.std(dy, axis=0)])
                    lag1 = np.mean(centered[:-1] * centered[1:], axis=0)
                    parts.append(lag1)
                else:
                    parts.extend([np.zeros(self.item_dim), np.zeros(self.item_dim), np.zeros(self.item_dim)])
                splits = np.array_split(mat, 4, axis=0)
                for sp in splits:
                    parts.append(np.mean(sp, axis=0) if sp.shape[0] > 0 else mu)
            rows.append(np.concatenate(parts))
        return np.vstack(rows)

    def _std_raw(self, raw: np.ndarray) -> np.ndarray:
        return np.clip((raw - self.f_med[None, :]) / self.f_scale[None, :], -40.0, 40.0)

    def _phi_basis(self, z: np.ndarray) -> np.ndarray:
        slog = np.sign(z) * np.log1p(np.abs(z))
        rf = np.maximum(z @ self.w_rf + self.b_rf[None, :], 0.0)
        cols = [np.ones((z.shape[0], 1)), z, slog, z * z, rf]
        if z.shape[1] <= 12:
            i0, i1 = np.triu_indices(z.shape[1], k=1)
            if i0.size > 0:
                cols.append(z[:, i0] * z[:, i1])
        return np.hstack(cols)

    def _assemble(self, z: np.ndarray, mom: np.ndarray) -> np.ndarray:
        if z.shape[1] <= 20:
            return np.hstack([z, np.sign(z) * np.log1p(np.abs(z)), mom])
        return mom

    def encode(self, ys: list[np.ndarray] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(standardized_summary, moment_projection)`."""
        raw = self._raw_features(ys)
        z = self._std_raw(raw)
        mom = self._phi_basis(z) @ self.ridge_coef
        s = (self._assemble(z, mom) - self.s_mean[None, :]) / self.s_std[None, :]
        return np.clip(s, -30.0, 30.0), mom


class _WarmChartMdn:
    """Fast batched full-Cholesky $K$-chart conditional density network in whitened $u$-space."""

    def __init__(
        self,
        d_in: int,
        d_u: int,
        k_charts: int,
        hidden: int,
        rng: np.random.Generator,
    ) -> None:
        self.d_in = d_in
        self.d_u = d_u
        self.k = k_charts
        self.hidden = hidden
        self.n_tril = d_u * (d_u - 1) // 2
        self.tril_r, self.tril_c = np.tril_indices(d_u, k=-1)
        out_dim = k_charts * (1 + 2 * d_u + self.n_tril)

        self.w1 = rng.standard_normal((d_in, hidden)) * math.sqrt(2.0 / max(d_in, 1))
        self.b1 = np.zeros(hidden, dtype=np.float64)
        self.w2 = rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / hidden)
        self.b2 = np.zeros(hidden, dtype=np.float64)
        self.w3 = rng.standard_normal((hidden, out_dim)) * 0.01
        self.b3 = np.zeros(out_dim, dtype=np.float64)
        # Disperse initial chart centers slightly so K modes break symmetry at epoch 0
        if k_charts > 1:
            init_centers = rng.standard_normal((k_charts, d_u)) * 0.55
            self.b3[k_charts : k_charts + k_charts * d_u] = init_centers.reshape(-1)

    def _unpack(self, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = out.shape[0]
        k, d, nt = self.k, self.d_u, self.n_tril
        logits = out[:, :k]
        log_pi = logits - logsumexp(logits, axis=1, keepdims=True)
        mu = out[:, k : k + k * d].reshape(m, k, d)
        log_diag = 3.5 * np.tanh(out[:, k + k * d : k + 2 * k * d].reshape(m, k, d) / 3.5)
        L = np.zeros((m, k, d, d), dtype=np.float64)
        idx = np.arange(d)
        L[:, :, idx, idx] = np.exp(log_diag)
        if nt > 0:
            off = out[:, k + 2 * k * d :].reshape(m, k, nt)
            L[:, :, self.tril_r, self.tril_c] = off
        return log_pi, mu, log_diag, L

    def _forward_acts(
        self, s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z1 = s @ self.w1 + self.b1
        s1 = expit(z1)
        h1 = z1 * s1
        z2 = h1 @ self.w2 + self.b2
        s2 = expit(z2)
        h2 = h1 + z2 * s2  # Residual connection!
        out = h2 @ self.w3 + self.b3
        return z1, s1, h1, z2, out

    def log_prob(self, s: np.ndarray, u: np.ndarray) -> np.ndarray:
        _, _, _, _, out = self._forward_acts(s)
        log_pi, mu, log_diag, L = self._unpack(out)
        diff = u[:, None, :] - mu  # (m, k, d)
        v = np.einsum("mkij,mki->mkj", L, diff)  # L^T (u - mu)
        c0 = -0.5 * self.d_u * math.log(2.0 * math.pi)
        comp_lp = log_pi + c0 + np.sum(log_diag, axis=2) - 0.5 * np.sum(v * v, axis=2)
        return logsumexp(comp_lp, axis=1)

    def sample(self, s1: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        _, _, _, _, out = self._forward_acts(s1.reshape(1, -1))
        log_pi, mu, _, L = self._unpack(out)
        pi = np.exp(log_pi[0])
        pi /= np.sum(pi)
        comp = rng.choice(self.k, size=n, p=pi)
        u_draws = np.empty((n, self.d_u), dtype=np.float64)
        for c in np.unique(comp):
            sel = np.flatnonzero(comp == c)
            z = rng.standard_normal((self.d_u, sel.size))
            # v = L_c^T (u - mu_c) = z => u = mu_c + L_c^{-T} z
            u_draws[sel] = mu[0, c] + solve_triangular(L[0, c].T, z, lower=False, check_finite=False).T
        return u_draws

    def fit(
        self,
        s_tr: np.ndarray,
        u_tr: np.ndarray,
        s_val: np.ndarray,
        u_val: np.ndarray,
        rng: np.random.Generator,
        *,
        max_epochs: int = 130,
        batch_size: int = 128,
        lr: float = 3e-3,
        wd: float = 1e-3,
    ) -> float:
        params = [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        best_val = -float(np.mean(self.log_prob(s_val, u_val)))
        best_snap = [p.copy() for p in params]
        step = 0
        stale = 0
        n_tr = s_tr.shape[0]
        bs = min(batch_size, n_tr)
        k, d, nt = self.k, self.d_u, self.n_tril
        idx_d = np.arange(d)

        for ep in range(max_epochs):
            perm = rng.permutation(n_tr)
            cur_lr = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * ep / max(max_epochs, 1))))
            for start in range(0, n_tr, bs):
                b_idx = perm[start : start + bs]
                sb, ub = s_tr[b_idx], u_tr[b_idx]
                m_b = sb.shape[0]

                z1, sig1, h1, z2, out = self._forward_acts(sb)
                sig2 = expit(z2)
                h2 = h1 + z2 * sig2
                log_pi, mu, log_diag, L = self._unpack(out)

                diff = ub[:, None, :] - mu
                v = np.einsum("mkij,mki->mkj", L, diff)
                c0 = -0.5 * d * math.log(2.0 * math.pi)
                comp_lp = log_pi + c0 + np.sum(log_diag, axis=2) - 0.5 * np.sum(v * v, axis=2)
                lse = logsumexp(comp_lp, axis=1, keepdims=True)
                resp = np.exp(comp_lp - lse)  # (m_b, k)

                inv_m = 1.0 / m_b
                d_logits = (np.exp(log_pi) - resp) * inv_m
                # d(-log p)/d(mu) = -resp * (L v)
                lv = np.einsum("mkij,mkj->mki", L, v)
                d_mu = -(resp[:, :, None] * lv) * inv_m
                d_L = (resp[:, :, None, None] * (diff[:, :, :, None] * v[:, :, None, :])) * inv_m

                raw_diag = out[:, k + k * d : k + 2 * k * d].reshape(m_b, k, d)
                dtanh = 1.0 - np.tanh(raw_diag / 3.5) ** 2
                d_log_diag = (
                    d_L[:, :, idx_d, idx_d] * L[:, :, idx_d, idx_d] - resp[:, :, None] * inv_m
                ) * dtanh

                g_parts = [d_logits, d_mu.reshape(m_b, k * d), d_log_diag.reshape(m_b, k * d)]
                if nt > 0:
                    g_parts.append(d_L[:, :, self.tril_r, self.tril_c].reshape(m_b, k * nt))
                g_out = np.hstack(g_parts)

                gw3 = h2.T @ g_out + wd * self.w3
                gb3 = np.sum(g_out, axis=0)
                gh2 = g_out @ self.w3.T
                dsilu2 = sig2 * (1.0 + z2 * (1.0 - sig2))
                gz2 = gh2 * dsilu2
                gw2 = h1.T @ gz2 + wd * self.w2
                gb2 = np.sum(gz2, axis=0)
                gh1 = gh2 + gz2 @ self.w2.T
                dsilu1 = sig1 * (1.0 + z1 * (1.0 - sig1))
                gz1 = gh1 * dsilu1
                gw1 = sb.T @ gz1 + wd * self.w1
                gb1 = np.sum(gz1, axis=0)

                grads = [gw1, gb1, gw2, gb2, gw3, gb3]
                gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                if not math.isfinite(gnorm):
                    continue
                if gnorm > 5.0:
                    scale = 5.0 / gnorm
                    grads = [g * scale for g in grads]

                step += 1
                bc1 = 1.0 - 0.9**step
                bc2 = 1.0 - 0.999**step
                for i_p, (p, g) in enumerate(zip(params, grads)):
                    m_adam[i_p] = 0.9 * m_adam[i_p] + 0.1 * g
                    v_adam[i_p] = 0.999 * v_adam[i_p] + 0.001 * (g * g)
                    p -= cur_lr * (m_adam[i_p] / bc1) / (np.sqrt(v_adam[i_p] / bc2) + 1e-8)

            val_nll = -float(np.mean(self.log_prob(s_val, u_val)))
            if math.isfinite(val_nll) and val_nll < best_val - 1e-4:
                best_val = val_nll
                best_snap = [p.copy() for p in params]
                stale = 0
            else:
                stale += 1
                if stale >= 22:
                    break

        self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = best_snap
        return best_val


class _LocalBankShrinkageKde:
    """P4: Normalized local-linear regression shrinkage-Gaussian KDE in whitened $u$-space."""

    def __init__(
        self,
        mom_tr: np.ndarray,
        u_tr: np.ndarray,
        mom_sel: np.ndarray,
        u_sel: np.ndarray,
    ) -> None:
        self.d_u = u_tr.shape[1]
        self.m_mean = np.mean(mom_tr, axis=0)
        self.m_std = np.where(np.std(mom_tr, axis=0) > 1e-6, np.std(mom_tr, axis=0), 1.0)
        self.x_bank = (mom_tr - self.m_mean[None, :]) / self.m_std[None, :]
        self.u_bank = u_tr.copy()
        self.tree = cKDTree(self.x_bank)

        n_bank = self.x_bank.shape[0]
        k_cands = [k for k in (32, 64, 128, 256) if k < max(n_bank - 2, 8)]
        if not k_cands:
            k_cands = [max(4, n_bank // 2)]

        best_score = -math.inf
        self.k = k_cands[0]
        self.bw_scale = 0.55
        self.use_linear = True

        x_sel = (mom_sel - self.m_mean[None, :]) / self.m_std[None, :]
        max_k = max(k_cands)
        dists_all, idxs_all = self.tree.query(x_sel, k=max_k)

        for k in k_cands:
            for use_lin in (True, False):
                for bw in (0.35, 0.55, 0.85):
                    lps = []
                    for r in range(min(x_sel.shape[0], 48)):
                        centers, w, chol = self._kernel_params_from_query(
                            x_sel[r], dists_all[r, :k], idxs_all[r, :k], use_lin, bw
                        )
                        lps.append(self._eval_kde_logpdf(u_sel[r : r + 1], centers, w, chol)[0])
                    sc = float(np.mean(lps))
                    if math.isfinite(sc) and sc > best_score:
                        best_score = sc
                        self.k = k
                        self.use_linear = use_lin
                        self.bw_scale = bw

    def _kernel_params_from_query(
        self,
        x_q: np.ndarray,
        dist: np.ndarray,
        idx: np.ndarray,
        use_linear: bool,
        bw_scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_d = float(dist[-1]) * 1.001 + 1e-9
        w = np.maximum(1.0 - (dist / h_d) ** 2, 1e-3)
        w /= np.sum(w)
        u_nb = self.u_bank[idx]
        dx = self.x_bank[idx] - x_q[None, :]

        if use_linear and idx.size >= self.x_bank.shape[1] + 4:
            x_aug = np.hstack([np.ones((idx.size, 1)), dx])
            wx = x_aug * w[:, None]
            reg = 5e-2 * np.eye(x_aug.shape[1])
            reg[0, 0] = 0.0
            try:
                beta = cho_solve(cho_factor(x_aug.T @ wx + reg, lower=True), wx.T @ u_nb)
                resid = u_nb - x_aug @ beta
                centers = beta[0][None, :] + resid
            except np.linalg.LinAlgError:
                centers = u_nb
        else:
            centers = u_nb

        mean_c = w @ centers
        dc = centers - mean_c[None, :]
        loc_cov = (dc * w[:, None]).T @ dc
        loc_cov = 0.5 * (loc_cov + loc_cov.T)
        scott = (idx.size ** (-1.0 / (self.d_u + 4.0))) * bw_scale
        ker_cov = (scott * scott) * (
            0.75 * loc_cov + 0.25 * np.diag(np.maximum(np.diag(loc_cov), 1e-4))
        ) + 1e-5 * np.eye(self.d_u)
        chol = np.linalg.cholesky(ker_cov)
        return centers, w, chol

    def _eval_kde_logpdf(
        self, u_pts: np.ndarray, centers: np.ndarray, w: np.ndarray, chol: np.ndarray
    ) -> np.ndarray:
        # u_pts: (n_pts, d), centers: (k, d)
        diff = u_pts[:, None, :] - centers[None, :, :]  # (n_pts, k, d)
        n_pts, k_nb, d = diff.shape
        sol = solve_triangular(chol, diff.reshape(-1, d).T, lower=True, check_finite=False)
        q2 = np.sum(sol * sol, axis=0).reshape(n_pts, k_nb)
        log_det = float(np.sum(np.log(np.diag(chol))))
        c0 = -0.5 * d * math.log(2.0 * math.pi) - log_det
        return logsumexp(np.log(w)[None, :] + c0 - 0.5 * q2, axis=1)

    def _query_one(self, mom_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xq = (mom_1d - self.m_mean) / self.m_std
        dist, idx = self.tree.query(xq, k=self.k)
        return self._kernel_params_from_query(
            xq, np.atleast_1d(dist), np.atleast_1d(idx), self.use_linear, self.bw_scale
        )

    def log_prob(self, mom: np.ndarray, u: np.ndarray) -> np.ndarray:
        if len(mom) and np.all(mom == mom[0]):
            centers, w, chol = self._query_one(mom[0])
            return self._eval_kde_logpdf(u, centers, w, chol)
        out = np.empty(mom.shape[0], dtype=np.float64)
        for r in range(mom.shape[0]):
            centers, w, chol = self._query_one(mom[r])
            out[r] = self._eval_kde_logpdf(u[r : r + 1], centers, w, chol)[0]
        return out

    def sample(self, mom_1d: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        centers, w, chol = self._query_one(mom_1d)
        picks = rng.choice(centers.shape[0], size=n, p=w)
        return centers[picks] + rng.standard_normal((n, self.d_u)) @ chol.T


class _PythonPrismPortfolio:
    """Reference P1-P5 Prism portfolio (strict 3-way split + EM proper-log-score stacking)."""

    backend = "python_fallback"

    def __init__(
        self,
        ys: list[np.ndarray] | np.ndarray,
        thetas: np.ndarray,
        bounds: tuple[ParamBound, ...],
        obs_kind: str,
        item_dim: int,
        rng: np.random.Generator,
    ) -> None:
        n_total = thetas.shape[0]
        perm = rng.permutation(n_total)
        n_cal = max(8, int(0.10 * n_total))
        n_sel = max(12, int(0.15 * n_total))
        n_tr = max(16, n_total - n_sel - n_cal)
        self.budget_ledger = SimulationBudgetLedger(
            train=min(n_tr, n_total),
            selection=max(0, min(n_sel, n_total - min(n_tr, n_total))),
            calibration=max(0, n_total - min(n_tr, n_total) - max(0, min(n_sel, n_total - min(n_tr, n_total)))),
        )

        tr_idx = perm[:n_tr]
        sel_idx = perm[n_tr : n_tr + n_sel]
        cal_idx = perm[n_tr + n_sel :]

        def _sub_y(idxs: np.ndarray) -> list[np.ndarray] | np.ndarray:
            if isinstance(ys, np.ndarray):
                return ys[idxs]
            return [ys[int(i)] for i in idxs]

        y_tr, th_tr = _sub_y(tr_idx), thetas[tr_idx]
        y_sel, th_sel = _sub_y(sel_idx), thetas[sel_idx]
        y_cal, th_cal = _sub_y(cal_idx), thetas[cal_idx]

        # P1: Support transform & Cholesky whitening fit ONLY on Train
        self.whitener = _SupportWhitener(bounds, th_tr)
        u_tr, _ = self.whitener.theta_to_u(th_tr)
        u_sel, _ = self.whitener.theta_to_u(th_sel)
        u_cal, ld_cal = self.whitener.theta_to_u(th_cal)

        # P3: Structured observation encoder fit ONLY on Train
        self.encoder = _StructuredSummaryEncoder(y_tr, u_tr, obs_kind, item_dim, rng)
        s_tr, mom_tr = self.encoder.encode(y_tr)
        s_sel, mom_sel = self.encoder.encode(y_sel)
        s_cal, mom_cal = self.encoder.encode(y_cal)

        d_in, d_u = s_tr.shape[1], u_tr.shape[1]
        hidden = 96 if n_tr >= 1500 else 64
        epochs = 140 if n_tr >= 1000 else 95

        # Candidate 0 & 1: Multi-chart MDNs (K=8 multimodal + K=4 compact)
        m8 = _WarmChartMdn(d_in, d_u, 8, hidden, rng)
        m8.fit(s_tr, u_tr, s_sel, u_sel, rng, max_epochs=epochs)
        m4 = _WarmChartMdn(d_in, d_u, 4, hidden, rng)
        m4.fit(s_tr, u_tr, s_sel, u_sel, rng, max_epochs=epochs)

        # Candidate 2: Normalized local-bank shrinkage KDE
        kde = _LocalBankShrinkageKde(mom_tr, u_tr, mom_sel, u_sel)

        self.members: list[Any] = [m8, m4, kde]  # + implicit defensive N(0, 1.5^2 I) prior anchor
        self.d_u = d_u

        # P4: Monotone EM proper-log-score stacking on disjoint Selection split
        c_def = -0.5 * d_u * math.log(2.0 * math.pi * 2.25)
        lp_mat = np.column_stack(
            [
                m8.log_prob(s_sel, u_sel),
                m4.log_prob(s_sel, u_sel),
                kde.log_prob(mom_sel, u_sel),
                c_def - 0.5 * np.sum(u_sel * u_sel, axis=1) / 2.25,
            ]
        )
        w = np.array([0.33, 0.33, 0.33, 0.01], dtype=np.float64)
        for _ in range(50):
            lw = np.log(np.maximum(w, 1e-12))[None, :] + lp_mat
            resp = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
            w = np.mean(resp, axis=0)
            w[-1] = max(w[-1], 1e-4)  # Defensive full-support prior floor
            w /= np.sum(w)
        self.weights = w

        # Split-conformal calibration on untouched Calibration split
        cal_scores = -self._log_prob_u_encoded(s_cal, mom_cal, u_cal) - ld_cal
        k_rank = min(cal_scores.size, max(1, math.ceil((cal_scores.size + 1) * 0.90)))
        self.conformal_q90 = float(np.sort(cal_scores)[k_rank - 1]) if cal_scores.size > 0 else math.inf

    def _log_prob_u_encoded(self, s: np.ndarray, mom: np.ndarray, u: np.ndarray) -> np.ndarray:
        c_def = -0.5 * self.d_u * math.log(2.0 * math.pi * 2.25)
        terms = []
        for idx, mem in enumerate(self.members):
            if self.weights[idx] > 1e-7:
                lp_m = mem.log_prob(mom, u) if isinstance(mem, _LocalBankShrinkageKde) else mem.log_prob(s, u)
                terms.append(math.log(self.weights[idx]) + lp_m)
        terms.append(math.log(max(self.weights[-1], 1e-6)) + c_def - 0.5 * np.sum(u * u, axis=1) / 2.25)
        return logsumexp(np.vstack(terms), axis=0)

    def sample_one(
        self, y_obs: np.ndarray, n_draws: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        s, mom = self.encoder.encode([y_obs] if self.encoder.obs_kind != "dense" else np.atleast_2d(y_obs))
        which = rng.choice(len(self.weights), size=n_draws, p=self.weights)
        u_out = np.empty((n_draws, self.d_u), dtype=np.float64)
        for idx in np.unique(which):
            sel = np.flatnonzero(which == idx)
            if idx < len(self.members):
                mem = self.members[idx]
                u_out[sel] = (
                    mem.sample(mom[0], sel.size, rng)
                    if isinstance(mem, _LocalBankShrinkageKde)
                    else mem.sample(s[0], sel.size, rng)
                )
            else:
                u_out[sel] = 1.5 * rng.standard_normal((sel.size, self.d_u))
        th, ld_th_u = self.whitener.u_to_theta(u_out)
        s_rep = np.repeat(s, n_draws, axis=0)
        mom_rep = np.repeat(mom, n_draws, axis=0)
        lq = self._log_prob_u_encoded(s_rep, mom_rep, u_out) - ld_th_u
        return th, lq

    def log_prob_one(self, y_obs: np.ndarray, thetas: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
        in_mask = np.ones(th.shape[0], dtype=bool)
        for j, b in enumerate(self.whitener.bounds):
            in_mask &= np.isfinite(th[:, j]) & (th[:, j] > b.lo) & (th[:, j] < b.hi)
        out = np.full(th.shape[0], -math.inf, dtype=np.float64)
        if not np.any(in_mask):
            return out
        th_in = th[in_mask]
        u, ld_u_th = self.whitener.theta_to_u(th_in)
        s, mom = self.encoder.encode([y_obs] if self.encoder.obs_kind != "dense" else np.atleast_2d(y_obs))
        s_rep = np.repeat(s, th_in.shape[0], axis=0)
        mom_rep = np.repeat(mom, th_in.shape[0], axis=0)
        out[in_mask] = self._log_prob_u_encoded(s_rep, mom_rep, u) + ld_u_th
        return out


# ---------------------------------------------------------------------------
# Public `PrismContender` implementing `apin_eval.sbi.RepeatedMethod`
# ---------------------------------------------------------------------------


class PrismContender:
    """Numenomics `Prism` repeated-inference contender for `sbi` and `amortized` arenas."""

    method_id = "prism"

    def __init__(
        self,
        *,
        polish_with_oracle: bool = True,
        config_json: str | None = None,
        enable_oracle_polish: bool | None = None,
        cpu_cores_pinned: int | None = None,
        hardware_profile: str | None = None,
    ) -> None:
        self.polish_with_oracle = polish_with_oracle if enable_oracle_polish is None else enable_oracle_polish
        self.config_json = config_json
        self.cpu_cores_pinned = cpu_cores_pinned
        self.hardware_profile = hardware_profile

    def effective_capability(self, *, has_oracle: bool = False) -> PosteriorCapability:
        if self.polish_with_oracle and has_oracle:
            return "posterior_sampler"
        return "normalized_posterior"

    def serialized_size_bytes(self, artifact: FrozenArtifact) -> int | None:
        p = artifact.payload if isinstance(artifact.payload, dict) else {}
        model = p.get("model")
        if p.get("kind") == "rust" and hasattr(model, "to_json"):
            txt = model.to_json()
            return len(txt.encode("utf-8")) if txt is not None else None
        return None

    def train(
        self,
        family: GenerativeFamily,
        train_budget: int,
        rng: np.random.Generator,
    ) -> tuple[dict[str, Any], int]:
        sf: StructuredFamily | None = getattr(self, "_current_structured_family", None)
        if sf is None:
            sf = getattr(family, "prism_structured", None)

        if sf is not None:
            return self.fit_from_bank(SharedSimulationBank.generate(sf, train_budget, rng), rng)
        thetas = family.sample_prior(train_budget, rng)
        y = family.simulate(thetas, rng)
        return self._fit(y, thetas, _infer_param_bounds(family, thetas), "dense", family.obs_dim, rng)

    def fit_from_bank(
        self, bank: SharedSimulationBank, rng: np.random.Generator
    ) -> tuple[dict[str, Any], int]:
        """Pass the original rows to either backend, excluding all padding from CSR."""
        ys = bank.ys_sets if bank.variable_n else bank.ys_dense
        return self._fit(ys, bank.thetas, bank.param_bounds, bank.obs_kind, bank.item_dim, rng)

    def _fit(self, ys_list, thetas, bounds, obs_kind, item_dim, rng):
        n_sim = len(thetas)
        cores = self.cpu_cores_pinned
        if cores is not None:
            pin_sbi_threads(cores, set_xla=False, set_torch=False)
        eff_cores = infer_effective_cpu_cores(cores)
        hw_profile = resolve_hardware_profile("cpu", cpu_cores_pinned=eff_cores, override=self.hardware_profile)
        ffi = _get_prism_ffi()

        if ffi is not None:
            seed = int(rng.integers(1, 2**63 - 1))
            handle = _RustPrismHandle(
                ffi,
                obs_kind=obs_kind,
                item_dim=item_dim,
                ys_list=ys_list,
                thetas=thetas,
                bounds=bounds,
                config_json=self.config_json,
                seed=seed,
            )
            summ = handle.summary if isinstance(handle.summary, dict) else {}
            n_tr = int(summ.get("n_train", 0) or 0)
            n_sel = int(summ.get("n_selection", 0) or 0)
            n_cal = int(summ.get("n_calibration", 0) or 0)
            if n_tr + n_sel + n_cal == n_sim:
                ledger = SimulationBudgetLedger(train=n_tr, selection=n_sel, calibration=n_cal)
            else:
                ledger = SimulationBudgetLedger(train=n_sim)
            return {
                "kind": "rust",
                "backend": handle.backend,
                "model": handle,
                "bounds": bounds,
                "hardware_used": "cpu",
                "hardware_profile": hw_profile,
                "cpu_cores_pinned": eff_cores,
                "budget_ledger": ledger.to_dict(),
            }, n_sim

        py_model = _PythonPrismPortfolio(ys_list, thetas, bounds, obs_kind, item_dim, rng)
        return {
            "kind": "python",
            "backend": py_model.backend,
            "model": py_model,
            "bounds": bounds,
            "hardware_used": "cpu",
            "hardware_profile": hw_profile,
            "cpu_cores_pinned": eff_cores,
            "budget_ledger": py_model.budget_ledger.to_dict(),
        }, n_sim

    def infer_batch(self, artifact, family, ys, oracles, infer_budget, rng):
        p = artifact.payload
        model = p["model"]
        polish = self.polish_with_oracle and any(o is not None for o in oracles)
        pool = oracle_proposal_count(infer_budget) if polish else infer_budget
        if p["kind"] == "rust":
            ood = np.full(len(ys), np.nan)
            draws, _ = model.sample_batch(ys, pool, int(rng.integers(1, 2**63 - 1)), ood=ood)
        else:
            draws = [model.sample_one(y, pool, rng)[0] for y in ys]
            # Fallback diagnostic in robust training feature standard deviations.
            z = model.encoder._std_raw(model.encoder._raw_features(ys))
            ood = np.sqrt(np.mean(z**2, axis=1))
        outputs = []
        for y, d, oracle, score in zip(ys, draws, oracles, ood, strict=True):

            def log_q_fn(th, y=y):
                return float(model.log_prob_one(y, np.atleast_2d(th))[0])

            out = RepeatedInferenceOutput(
                draws=d if oracle is not None else d[:infer_budget],
                log_q_fn=log_q_fn,
                ood_score=float(score) if np.isfinite(score) else None,
            )
            if oracle is not None and self.polish_with_oracle:
                out = apply_shared_defensive_oracle_polish(
                    out,
                    oracle,
                    infer_budget,
                    rng,
                    param_bounds=p["bounds"],
                    log_q_batch=lambda points, y=y: self.log_prob_batch(artifact, y[None, ...], points),
                )
            outputs.append(out)
        return outputs

    def log_prob_batch(self, artifact: FrozenArtifact, ys: np.ndarray, thetas: np.ndarray) -> np.ndarray:
        p = artifact.payload
        model = p["model"]
        if len(ys) == 1:
            return model.log_prob_one(ys[0], thetas)
        if p["kind"] == "rust":
            return model.log_prob_batch(ys, thetas)
        return np.array(
            [float(model.log_prob_one(y, np.atleast_2d(th))[0]) for y, th in zip(ys, thetas, strict=True)]
        )

    def infer(
        self,
        artifact: FrozenArtifact,
        family: GenerativeFamily,
        y_obs: np.ndarray,
        oracle: ObservationOracle | None,
        infer_budget: int,
        rng: np.random.Generator,
    ) -> RepeatedInferenceOutput:
        return self.infer_batch(artifact, family, np.asarray(y_obs)[None, ...], [oracle], infer_budget, rng)[
            0
        ]


__all__ = ["PRISM_BACKEND_ENV", "PrismContender"]
