"""Thin ctypes glue to the native Rust arenas of `libnumenomics_ffi.so` (audit, PDE, opt).

`native_lib(arena)` returns the loaded library when it exports every symbol the arena needs
and the arena's backend switch allows it, else ``None`` (the contender then runs its Python
implementation). The switch is ``NUMENOMICS_NATIVE_<ARENA>`` (``OPT``, ``AUDIT``, ``PDE``):

* ``auto`` (default): Rust when the symbols are exported, Python otherwise;
* ``rust``: Rust or a ``RuntimeError`` (never a silent fallback);
* ``python``: always the Python implementation.

Every native call goes through `call`, which turns a non-zero status into a `NativeError`
carrying the Rust error message. The shared FFI glue also lives here so every contender
loads the library the same way: `resolve_default_lib_path`, `load_cdll` (one cached,
signature-bound `CDLL` per path), `consume_error` and `take_string` (both free what they read). Callbacks are built by the contenders with the
`CFUNCTYPE` prototypes below; each one must catch every exception itself (ctypes would
otherwise print it and return 0, which Rust reads as success).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

__all__ = [
    "AUDIT_ORACLE_BATCH_FN",
    "AUDIT_ORACLE_FN",
    "OPT_EVAL_FN",
    "OPT_GRAD_FN",
    "OPT_INTERVAL_FN",
    "PDE_BOUNDARY_BATCH_FN",
    "PDE_BOUNDARY_FN",
    "NativeError",
    "backend_choice",
    "call",
    "consume_error",
    "has_symbol",
    "load_cdll",
    "native_lib",
    "resolve_default_lib_path",
    "take_string",
]

_vp, _sz, _dp, _int = ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double), ctypes.c_int
_cp = ctypes.c_char_p

AUDIT_ORACLE_FN = ctypes.CFUNCTYPE(_int, _dp, _sz, _dp, _dp, _vp)
AUDIT_ORACLE_BATCH_FN = ctypes.CFUNCTYPE(_int, _dp, _sz, _sz, _dp, _dp, _vp)
PDE_BOUNDARY_FN = ctypes.CFUNCTYPE(_int, _dp, _sz, _dp, _vp)
PDE_BOUNDARY_BATCH_FN = ctypes.CFUNCTYPE(_int, _dp, _sz, _sz, _dp, _vp)
OPT_EVAL_FN = ctypes.CFUNCTYPE(_int, _dp, _sz, _dp, _vp)
OPT_GRAD_FN = ctypes.CFUNCTYPE(_int, _dp, _sz, _dp, _dp, _vp)
OPT_INTERVAL_FN = ctypes.CFUNCTYPE(_int, _dp, _dp, _sz, _dp, _dp, _vp)

_PVP = ctypes.POINTER(_vp)

# name -> (restype, argtypes), matching `numenomics-ffi/include/numenomics.h`. `load_cdll` binds
# only the symbols the library exports; the batch entry points (`*_batch_json`, `pde_fit_batch`)
# are optional, and callers check `has_symbol` before preferring them over the scalar ones.
_SIGNATURES: dict[str, tuple[Any, list[Any]]] = {
    "numenomics_error_message": (_cp, [_vp]),
    "numenomics_error_free": (None, [_vp]),
    "numenomics_string_free": (None, [_vp]),
    "numenomics_audit_probes_json": (_int, [_dp, _dp, _dp, _sz, _sz, AUDIT_ORACLE_FN, _vp, _cp, _PVP, _PVP]),
    "numenomics_audit_probes_batch_json": (
        _int, [_dp, _dp, _dp, _sz, _sz, AUDIT_ORACLE_BATCH_FN, _vp, _cp, _PVP, _PVP],
    ),
    "numenomics_audit_calibrate_json": (_int, [_cp, ctypes.c_double, _PVP, _PVP]),
    "numenomics_audit_score_json": (_int, [_cp, _cp, _dp, ctypes.POINTER(_int), _PVP]),
    "numenomics_stein_cv_mean": (_int, [_dp, _dp, _dp, _sz, _sz, _dp, _PVP]),
    "numenomics_pde_fit": (_int, [_cp, PDE_BOUNDARY_FN, _vp, _PVP, _PVP, _PVP]),
    "numenomics_pde_fit_batch": (_int, [_cp, PDE_BOUNDARY_BATCH_FN, _vp, _PVP, _PVP, _PVP]),
    "numenomics_pde_eval_batch": (_int, [_vp, _dp, _dp, _sz, _dp, _PVP]),
    "numenomics_pde_solver_free": (None, [_vp]),
    "numenomics_opt_minimize": (_int, [_cp, OPT_EVAL_FN, OPT_GRAD_FN, OPT_INTERVAL_FN, _vp, _dp, _PVP, _PVP]),
}

_ARENA_SYMBOLS: dict[str, tuple[str, ...]] = {
    "audit": ("numenomics_audit_probes_json", "numenomics_audit_calibrate_json", "numenomics_audit_score_json"),
    "pde": ("numenomics_pde_fit", "numenomics_pde_eval_batch", "numenomics_pde_solver_free"),
    "opt": ("numenomics_opt_minimize",),
}
_BASE_SYMBOLS = ("numenomics_error_message", "numenomics_error_free", "numenomics_string_free")

_CDLL_BY_PATH: dict[str, ctypes.CDLL] = {}


class NativeError(RuntimeError):
    """A native call returned a non-zero status."""


def backend_choice(arena: str) -> str:
    """``auto`` | ``rust`` | ``python`` from ``NUMENOMICS_NATIVE_<ARENA>``."""
    env = f"NUMENOMICS_NATIVE_{arena.upper()}"
    choice = os.environ.get(env, "auto").strip().lower() or "auto"
    if choice not in ("auto", "rust", "python"):
        raise ValueError(f"{env}={choice!r}; expected auto, rust or python")
    return choice


def resolve_default_lib_path() -> Path:
    """``$NUMENOMICS_FFI_LIB``, else the first existing release/debug/Colab build path."""
    env_path = os.environ.get("NUMENOMICS_FFI_LIB")
    if env_path:
        return Path(env_path)
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        repo_root / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
        Path("/content/numenomics_bench/numenomics/target/release/libnumenomics_ffi.so"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


_resolve_default_lib_path = resolve_default_lib_path  # historical private name


def load_cdll(path: str | Path | None = None) -> ctypes.CDLL:
    """The cached `CDLL` for ``path`` (default build path) with every known signature bound.

    Raises `FileNotFoundError` when the file is missing and `OSError` when it fails to load.
    """
    p = Path(path) if path is not None else resolve_default_lib_path()
    key = str(p)
    lib = _CDLL_BY_PATH.get(key)
    if lib is None:
        if not p.is_file():
            raise FileNotFoundError(f"libnumenomics_ffi.so not found at {p}")
        lib = ctypes.CDLL(key)
        for name, (restype, argtypes) in _SIGNATURES.items():
            if hasattr(lib, name):
                fn = getattr(lib, name)
                fn.restype = restype
                fn.argtypes = argtypes
        _CDLL_BY_PATH[key] = lib
    return lib


def _load() -> ctypes.CDLL | None:
    try:
        return load_cdll()
    except OSError:  # includes FileNotFoundError; never cache missing/failed loads
        return None


def native_lib(arena: str) -> ctypes.CDLL | None:
    """The library when the arena may and can run natively, else ``None``."""
    choice = backend_choice(arena)
    if choice == "python":
        return None
    lib = _load()
    needed = _BASE_SYMBOLS + _ARENA_SYMBOLS[arena]
    if lib is not None and all(hasattr(lib, s) for s in needed):
        return lib
    if choice == "rust":
        missing = needed if lib is None else tuple(s for s in needed if not hasattr(lib, s))
        raise RuntimeError(f"NUMENOMICS_NATIVE_{arena.upper()}=rust but libnumenomics_ffi.so lacks {missing}")
    return None


def has_symbol(lib: ctypes.CDLL, name: str) -> bool:
    """Whether ``lib`` exports ``name`` (older builds lack the batch entry points)."""
    return hasattr(lib, name)


def take_string(lib: ctypes.CDLL, ptr: ctypes.c_void_p) -> str:
    """Decode and free a Rust-owned C string (empty for NULL)."""
    if not ptr.value:
        return ""
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        return raw.decode("utf-8", "replace") if raw else ""
    finally:
        lib.numenomics_string_free(ptr)


def consume_error(lib: ctypes.CDLL, err: ctypes.c_void_p, default: str = "unknown error") -> str:
    """Decode and free a Rust-owned `NumenomicsError` (``default`` for NULL)."""
    if not err.value:
        return default
    try:
        raw = lib.numenomics_error_message(err)
        return raw.decode("utf-8", "replace") if raw else default
    finally:
        lib.numenomics_error_free(err)


def call(lib: ctypes.CDLL, name: str, *args: Any) -> None:
    """Call ``name(*args, &err)``; raise `NativeError` with the Rust message on failure."""
    err = ctypes.c_void_p()
    rc = getattr(lib, name)(*args, ctypes.byref(err))
    if rc != 0:
        raise NativeError(f"{name} failed (rc={rc}): {consume_error(lib, err)}")
