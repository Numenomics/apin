"""The oracle and its accounting: what every v2 submission's oracle calls reach in the parent.

    Counter(target, max_evaluations, max_seconds, capabilities)   the metered, input-blind oracle
    check_imports(source)                                        the submission import/name lint
    Budget, Chain, Oracle                                        the shapes a kernel sees
    normalize_chain, validate_betas, normalize_aux_spec, validate_aux, canonical_digest
                                                                 the Markov-state contract of lane C2

The parent owns the Counter: every density, gradient (and, when enabled, HVP / Hessian) call a
confined worker makes is billed here, the budget limits are sticky (`counter.exceeded`), and lane
C2's step provenance (a returned position must have been evaluated at that step) is checked
here. Workers never import this module after confinement (harness/v2_ipc.py).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import struct
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

ALLOWED_IMPORTS = {
    "numpy", "scipy", "math", "__future__", "typing", "dataclasses",
    "functools", "itertools", "collections",
}
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "breakpoint",
    "input", "globals", "vars", "locals", "dir", "setattr", "delattr",
    "__builtins__", "__loader__", "__spec__",
}
FORBIDDEN_ATTRS = frozenset({
    "__globals__", "__closure__", "__code__", "__builtins__", "__subclasses__",
    "__bases__", "__mro__", "__dict__", "__class__", "__import__", "__loader__",
    "__spec__", "__file__", "__reduce__", "__reduce_ex__", "__getattribute__",
    "__setattr__", "__delattr__",
})
MAX_SOURCE_BYTES = 256 * 1024  # 256 KiB submission source cap (matches Flywheel)
ALLOWED_AUX_KINDS = ("none", "normal", "unit_sphere", "uniform_discrete", "product")


class BudgetExceeded(RuntimeError):
    pass


class CapabilityError(RuntimeError):
    pass


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Budget:
    """Per-run sampling budget handed to adapt() and visible to the submission."""

    chains: int  # total independent runs in the rep (informational)
    draws: int  # post-warmup transition() calls for this run
    max_evaluations: int  # total oracle calls for this run (adapt + transition combined)
    max_seconds: float  # wall-clock limit for this run (import + adapt + transition)


@dataclass(frozen=True)
class Chain:
    """Evolving Markov state: parameter position(s) plus typed auxiliary state."""

    position: np.ndarray
    aux: Any = None


class Oracle:
    """Input-blind, explicitly metered target oracle.

    Exposes only `dim`, `block_shape` (None unless enabled), and plain bound-free callables
    for `log_density`, `log_density_gradient`, `hvp`, `hess`, `log_density_batch` and
    `log_density_gradient_batch`. Without explicit batch callables, a batch evaluates its rows
    through the scalar callables (so it is billed as B scalar calls).
    """

    __slots__ = ("dim", "block_shape", "log_density", "log_density_gradient", "hvp", "hess",
                 "log_density_batch", "log_density_gradient_batch")

    def __init__(self, dim: int, log_density: Callable, log_density_gradient: Callable,
                 hvp: Callable, hess: Callable, block_shape: tuple[tuple[int, ...], ...] | None = None,
                 log_density_batch: Callable | None = None, log_density_gradient_batch: Callable | None = None):
        d = int(dim)
        if log_density_batch is None:
            def log_density_batch(thetas) -> np.ndarray:
                return np.array([float(log_density(r)) for r in batch_rows(thetas, d)], dtype=np.float64)
        if log_density_gradient_batch is None:
            def log_density_gradient_batch(thetas) -> tuple[np.ndarray, np.ndarray]:
                return _stack_grads([log_density_gradient(r) for r in batch_rows(thetas, d)], d)
        object.__setattr__(self, "dim", d)
        object.__setattr__(self, "block_shape", block_shape)
        object.__setattr__(self, "log_density", log_density)
        object.__setattr__(self, "log_density_gradient", log_density_gradient)
        object.__setattr__(self, "hvp", hvp)
        object.__setattr__(self, "hess", hess)
        object.__setattr__(self, "log_density_batch", log_density_batch)
        object.__setattr__(self, "log_density_gradient_batch", log_density_gradient_batch)

    def __setattr__(self, name, value):
        raise AttributeError("Oracle is immutable")


_now = time.perf_counter  # the harness's clock; tests replace it


def batch_rows(thetas: Any, dim: int) -> np.ndarray:
    """A batch of points as a (B, dim) float64 copy: B >= 1 and every row finite (ValueError otherwise)."""
    x = np.array(thetas, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[1] != dim or x.shape[0] < 1:
        raise ValueError(f"thetas must have shape (B >= 1, {dim}), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("every row of a batch must be finite")
    return x


def _stack_grads(pairs: list, dim: int) -> tuple[np.ndarray, np.ndarray]:
    lps = np.array([float(lp) for lp, _ in pairs], dtype=np.float64)
    grads = np.array([np.asarray(g, dtype=np.float64) for _, g in pairs], dtype=np.float64).reshape(len(pairs), dim)
    return lps, grads


# ---------------------------------------------------------------------------
# Canonical tree validation, hashing, and pickle-free serialization
# ---------------------------------------------------------------------------

def _hash_canonical(obj: Any, h: "hashlib._Hash", arrays: list[np.ndarray] | None = None) -> Any:
    """Walk a canonical tree, feeding exact typed bytes into `h` and optionally encoding a JSON manifest."""
    if obj is None:
        h.update(b"N;")
        return None
    if type(obj) is bool:
        h.update(b"B1;" if obj else b"B0;")
        return obj
    if type(obj) is int:
        raw = str(obj).encode("ascii")
        h.update(b"I" + raw + b";")
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            raise ContractError(f"non-finite float {obj!r} in canonical state")
        # Normalize -0.0 to +0.0 for canonical stability
        val = 0.0 if obj == 0.0 else obj
        h.update(b"F" + struct.pack("<d", val))
        return val
    if type(obj) is str:
        raw = obj.encode("utf-8")
        h.update(b"S" + struct.pack("<Q", len(raw)) + raw)
        return obj
    if isinstance(obj, np.generic):
        return _hash_canonical(obj.item(), h, arrays)
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ContractError("non-finite float array in canonical state")
        if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
            raise ContractError(f"unsupported ndarray dtype {arr.dtype!r} in canonical state")
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.copy()
            arr[arr == 0.0] = 0.0
        dt = arr.dtype.str.encode("ascii")
        shape_b = json.dumps(list(arr.shape)).encode("ascii")
        raw = arr.tobytes()
        h.update(b"A" + struct.pack("<QQQ", len(dt), len(shape_b), len(raw)) + dt + shape_b + raw)
        if arrays is not None:
            idx = len(arrays)
            arrays.append(arr)
            return {"__ndarray__": idx}
        return None
    if type(obj) is list:
        h.update(b"L" + struct.pack("<Q", len(obj)))
        encoded = [_hash_canonical(v, h, arrays) for v in obj]
        return {"__list__": encoded} if arrays is not None else None
    if type(obj) is tuple:
        h.update(b"T" + struct.pack("<Q", len(obj)))
        encoded = [_hash_canonical(v, h, arrays) for v in obj]
        return {"__tuple__": encoded} if arrays is not None else None
    if type(obj) is dict:
        for k in obj:
            if type(k) is not str:
                raise ContractError(f"canonical dict keys must be str, got {type(k).__name__}")
        items = sorted(obj.items(), key=lambda kv: kv[0])
        h.update(b"D" + struct.pack("<Q", len(items)))
        out = {}
        for k, v in items:
            kb = k.encode("utf-8")
            h.update(struct.pack("<Q", len(kb)) + kb)
            out[k] = _hash_canonical(v, h, arrays)
        return {"__dict__": out} if arrays is not None else None
    raise ContractError(f"unsupported type {type(obj).__name__!r} in canonical tuning/aux state")


def canonical_digest(obj: Any) -> str:
    """Deterministic SHA-256 hex digest of a canonical tree."""
    h = hashlib.sha256()
    _hash_canonical(obj, h)
    return h.hexdigest()


def normalize_chain(raw: Any, dim: int, expected_walkers: int | None = None,
                    expected_is_1d: bool | None = None) -> tuple[np.ndarray, Any, bool]:
    """Validate and normalize a Chain or (position, aux) pair -> (pos_2d, aux, is_1d)."""
    if isinstance(raw, Chain):
        pos_raw, aux = raw.position, raw.aux
    elif isinstance(raw, tuple) and len(raw) == 2:
        pos_raw, aux = raw
    else:
        raise ContractError("chain must be a Chain(position, aux) or (position, aux) 2-tuple")
    pos = np.array(pos_raw, dtype=float, copy=True)
    if pos.ndim == 1:
        if pos.shape != (dim,):
            raise ContractError(f"1D chain position must have shape ({dim},), got {pos.shape}")
        is_1d = True
        pos_2d = pos[None, :]
    elif pos.ndim == 2:
        if pos.shape[1] != dim or pos.shape[0] < 1:
            raise ContractError(f"2D chain position must have shape (K>=1, {dim}), got {pos.shape}")
        is_1d = False
        pos_2d = pos
    else:
        raise ContractError(f"chain position must be 1D or 2D, got shape {pos.shape}")
    if not np.all(np.isfinite(pos_2d)):
        raise ContractError("chain position contains non-finite values")
    if expected_walkers is not None and pos_2d.shape[0] != expected_walkers:
        raise ContractError(f"chain walker count changed from {expected_walkers} to {pos_2d.shape[0]}")
    if expected_is_1d is not None and is_1d != expected_is_1d:
        raise ContractError("chain position dimensionality (1D vs 2D) changed between steps")
    # Ensure aux is canonical
    canonical_digest(aux)
    return pos_2d, aux, is_1d


def validate_betas(betas: Any, walkers: int) -> np.ndarray:
    """Validate inverse temperatures: 1D length-K floats in (0, 1] with at least one == 1.0."""
    arr = np.array(betas, dtype=float)
    if arr.ndim != 1 or len(arr) != walkers:
        raise ContractError(f"betas must be 1D of length {walkers}, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or not np.all((arr > 0.0) & (arr <= 1.0)):
        raise ContractError(f"all betas must lie in (0, 1], got {arr.tolist()}")
    if not np.any(arr == 1.0):
        raise ContractError(f"at least one beta must equal 1.0, got {arr.tolist()}")
    return arr


def _to_json_plain(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_json_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_plain(v) for v in obj]
    return obj


def normalize_aux_spec(spec: Any) -> dict:
    """Normalize shorthand aux_spec ('none') to JSON-plain canonical dict and validate vocabulary."""
    if spec is None or spec == "none":
        return {"kind": "none"}
    if not isinstance(spec, dict) or "kind" not in spec:
        raise ContractError(f"aux_spec must be 'none' or a dict with 'kind', got {spec!r}")
    kind = spec["kind"]
    if kind not in ALLOWED_AUX_KINDS:
        raise ContractError(f"unknown aux_spec kind {kind!r}; allowed: {', '.join(ALLOWED_AUX_KINDS)}")
    plain = _to_json_plain(spec)
    # Ensure spec itself is canonical and JSON-serializable
    canonical_digest(plain)
    return plain


def validate_aux_spec(aux_spec: dict, dim: int) -> None:
    """Validate numerical parameters inside `aux_spec` (mean/diag/cov/dim/k/parts)."""
    spec = normalize_aux_spec(aux_spec)
    kind = spec["kind"]
    if kind == "none":
        return
    if kind == "normal":
        if "diag" in spec and "cov" in spec:
            raise ContractError("normal aux_spec cannot specify both 'diag' and 'cov'")
        if "mean" in spec:
            m = np.asarray(spec["mean"], dtype=float)
            if m.ndim not in (0, 1) or (m.ndim == 1 and m.shape != (dim,)) or not np.all(np.isfinite(m)):
                raise ContractError(f"normal aux_spec 'mean' must be finite scalar or shape ({dim},), got {m.shape}")
        if "diag" in spec:
            d = np.asarray(spec["diag"], dtype=float)
            if d.ndim not in (0, 1) or (d.ndim == 1 and d.shape != (dim,)) or not np.all(np.isfinite(d)) or not np.all(d > 0.0):
                raise ContractError(f"normal aux_spec 'diag' must be strictly positive finite scalar or shape ({dim},)")
        if "cov" in spec:
            cov = np.asarray(spec["cov"], dtype=float)
            if cov.shape != (dim, dim) or not np.all(np.isfinite(cov)):
                raise ContractError(f"normal aux_spec 'cov' must be finite array of shape ({dim}, {dim}), got {cov.shape}")
            if not np.allclose(cov, cov.T, atol=1e-8, rtol=1e-6):
                raise ContractError("normal aux_spec 'cov' must be symmetric")
            try:
                np.linalg.cholesky(cov)
            except np.linalg.LinAlgError as e:
                raise ContractError(f"normal aux_spec 'cov' must be strictly positive definite: {e}") from None
        return
    if kind == "unit_sphere":
        raw_d = spec.get("dim", dim)
        if type(raw_d) is bool or not isinstance(raw_d, (int, np.integer)) or int(raw_d) < 2:
            raise ContractError(f"unit_sphere aux_spec 'dim' must be integer >= 2, got {raw_d!r}")
        return
    if kind == "uniform_discrete":
        raw_k = spec.get("k")
        if type(raw_k) is bool or not isinstance(raw_k, (int, np.integer)) or int(raw_k) < 2:
            raise ContractError(f"uniform_discrete aux_spec requires integer k >= 2, got {raw_k!r}")
        return
    if kind == "product":
        parts = spec.get("parts")
        if not isinstance(parts, (list, tuple)) or not parts:
            raise ContractError("product aux_spec requires non-empty 'parts' list")
        for sub_spec in parts:
            validate_aux_spec(normalize_aux_spec(sub_spec), dim)
        return


def validate_aux(aux_spec: dict, aux: Any, walkers: int, dim: int, is_1d: bool) -> None:
    """Verify `aux_spec` parameters and that `aux` value conforms to declared `aux_spec`."""
    validate_aux_spec(aux_spec, dim)
    kind = aux_spec["kind"]
    if kind == "none":
        if aux is not None:
            raise ContractError("aux must be None when aux_spec is 'none'")
        return
    if kind == "normal":
        arr = np.asarray(aux, dtype=float)
        want = (dim,) if is_1d else (walkers, dim)
        if arr.shape != want or not np.all(np.isfinite(arr)):
            raise ContractError(f"normal aux must be finite array of shape {want}, got {arr.shape}")
        return
    if kind == "unit_sphere":
        arr = np.asarray(aux, dtype=float)
        want_d = int(aux_spec.get("dim", dim))
        want = (want_d,) if is_1d else (walkers, want_d)
        if arr.shape != want or not np.all(np.isfinite(arr)):
            raise ContractError(f"unit_sphere aux must have shape {want}, got {arr.shape}")
        norms = np.linalg.norm(arr, axis=-1)
        if not np.allclose(norms, 1.0, atol=1e-5, rtol=1e-5):
            raise ContractError(f"unit_sphere aux must have unit norm, got norms {norms}")
        return
    if kind == "uniform_discrete":
        k = int(aux_spec["k"])
        if type(aux) is not int or not (0 <= aux < k):
            raise ContractError(f"uniform_discrete(k={k}) aux must be int in [0, {k}), got {aux!r}")
        return
    if kind == "product":
        parts = aux_spec["parts"]
        if not isinstance(aux, (list, tuple)) or len(aux) != len(parts):
            raise ContractError(f"product aux must have {len(parts)} elements")
        for sub_spec, sub_aux in zip(parts, aux):
            validate_aux(normalize_aux_spec(sub_spec), sub_aux, walkers, dim, is_1d)
        return


# ---------------------------------------------------------------------------
# Metered Oracle Counter
# ---------------------------------------------------------------------------

def _row_bytes(row: np.ndarray) -> bytes:
    x = np.ascontiguousarray(row, dtype=np.float64).copy()
    x[x == 0.0] = 0.0
    return x.tobytes()


class Counter:
    """Wraps a BridgeStan model, enforces limits & capabilities, tracks per-step finite provenance."""

    def __init__(self, model, max_evaluations: int, max_seconds: float, started: float | None = None,
                 capabilities: set[str] | None = None, block_shape: tuple[tuple[int, ...], ...] | None = None,
                 prior_evaluations: int = 0):
        self._model = model
        self.dim = int(model.param_unc_num())
        self.max_evaluations = int(max_evaluations)
        self.max_seconds = float(max_seconds)
        self.prior_evaluations = int(prior_evaluations)
        self.capabilities = set(capabilities or ())
        self._block_shape = block_shape if "block_shape" in self.capabilities else None
        self.density = self.gradient = self.hvp_calls = self.hess_calls = 0
        self.eval_s = 0.0
        self.exceeded = ""
        self.t0 = _now() if started is None else started
        self.step_seen: set[bytes] = set()
        self._step_start = (0, 0, 0, 0)

    @property
    def total_calls(self) -> int:
        return self.density + self.gradient + self.hvp_calls + self.hess_calls

    def reset_step(self) -> None:
        self.step_seen.clear()
        self._step_start = (self.density, self.gradient, self.hvp_calls, self.hess_calls)

    def step_counts(self) -> list[int]:
        """Per-step oracle call counts `[density, gradient, hvp, hess]` since last `reset_step()`."""
        d0, g0, hvp0, hess0 = self._step_start
        return [self.density - d0, self.gradient - g0, self.hvp_calls - hvp0, self.hess_calls - hess0]

    def oracle(self) -> Oracle:
        """Return an input-blind Oracle whose callables expose no Counter or model attributes."""
        _dens = self.log_density
        _grad = self.log_density_gradient
        _hvp = self.hvp
        _hess = self.hess
        _dens_b = self.log_density_batch
        _grad_b = self.log_density_gradient_batch

        def log_density(theta) -> float:
            return _dens(theta)

        def log_density_gradient(theta) -> tuple[float, np.ndarray]:
            return _grad(theta)

        def hvp(theta, v) -> tuple[float, np.ndarray]:
            return _hvp(theta, v)

        def hess(theta) -> tuple[float, np.ndarray, np.ndarray]:
            return _hess(theta)

        def log_density_batch(thetas) -> np.ndarray:
            return _dens_b(thetas)

        def log_density_gradient_batch(thetas) -> tuple[np.ndarray, np.ndarray]:
            return _grad_b(thetas)

        return Oracle(self.dim, log_density, log_density_gradient, hvp, hess, self._block_shape,
                      log_density_batch=log_density_batch, log_density_gradient_batch=log_density_gradient_batch)

    def _charge(self) -> None:
        if self.exceeded:
            raise BudgetExceeded(self.exceeded)
        if self.prior_evaluations + self.total_calls >= self.max_evaluations:
            self.exceeded = f"more than {self.max_evaluations} evaluations"
        elif _now() - self.t0 > self.max_seconds:
            self.exceeded = f"more than {self.max_seconds} s"
        if self.exceeded:
            raise BudgetExceeded(self.exceeded)

    def _point(self, theta) -> np.ndarray:
        x = np.array(theta, dtype=np.float64, copy=True)
        if x.shape != (self.dim,):
            raise ValueError(f"theta must have shape ({self.dim},), got {x.shape}")
        return x

    def _record(self, x: np.ndarray, lp: float) -> None:
        if math.isfinite(lp):
            self.step_seen.add(_row_bytes(x))

    def log_density(self, theta) -> float:
        self._charge()
        self.density += 1
        x = self._point(theta)
        t_start = _now()
        try:
            lp = float(self._model.log_density(x, propto=False, jacobian=True))
        except (RuntimeError, OverflowError, FloatingPointError):
            self.eval_s += _now() - t_start
            return -math.inf
        self.eval_s += _now() - t_start
        self._record(x, lp)
        return lp

    def log_density_gradient(self, theta) -> tuple[float, np.ndarray]:
        if "density_only" in self.capabilities:
            raise CapabilityError("oracle.log_density_gradient is disabled in Track L5 (density_only)")
        self._charge()
        self.gradient += 1
        x = self._point(theta)
        t_start = _now()
        try:
            lp, grad = self._model.log_density_gradient(x, propto=False, jacobian=True)
        except (RuntimeError, OverflowError, FloatingPointError):
            self.eval_s += _now() - t_start
            return -math.inf, np.full(self.dim, math.nan)
        self.eval_s += _now() - t_start
        lp = float(lp)
        self._record(x, lp)
        return lp, np.array(grad, dtype=np.float64)

    def log_density_batch(self, thetas) -> np.ndarray:
        """`log_density` at every row of `thetas` (B, dim): B billed density calls, each one charged
        and checked before it runs. The first BudgetExceeded ends the batch (earlier rows stay billed)."""
        rows = batch_rows(thetas, self.dim)
        return np.array([self.log_density(r) for r in rows], dtype=np.float64)

    def log_density_gradient_batch(self, thetas) -> tuple[np.ndarray, np.ndarray]:
        """`log_density_gradient` at every row: ((B,), (B, dim)), billed as B gradient calls."""
        if "density_only" in self.capabilities:
            raise CapabilityError("oracle.log_density_gradient is disabled in Track L5 (density_only)")
        rows = batch_rows(thetas, self.dim)
        return _stack_grads([self.log_density_gradient(r) for r in rows], self.dim)

    def hvp(self, theta, v) -> tuple[float, np.ndarray]:
        if "hvp" not in self.capabilities:
            raise CapabilityError("oracle.hvp is disabled; declare and price capability 'hvp' first")
        self._charge()
        self.hvp_calls += 1
        x = self._point(theta)
        vec = self._point(v)
        t_start = _now()
        try:
            lp, hv = self._model.log_density_hessian_vector_product(x, vec, propto=False, jacobian=True)
        except (RuntimeError, OverflowError, FloatingPointError):
            self.eval_s += _now() - t_start
            return -math.inf, np.full(self.dim, math.nan)
        self.eval_s += _now() - t_start
        lp = float(lp)
        self._record(x, lp)
        return lp, np.array(hv, dtype=np.float64)

    def hess(self, theta) -> tuple[float, np.ndarray, np.ndarray]:
        if "hess" not in self.capabilities:
            raise CapabilityError("oracle.hess is disabled; declare and price capability 'hess' first")
        self._charge()
        self.hess_calls += 1
        x = self._point(theta)
        t_start = _now()
        try:
            lp, g, h = self._model.log_density_hessian(x, propto=False, jacobian=True)
        except (RuntimeError, OverflowError, FloatingPointError):
            self.eval_s += _now() - t_start
            return -math.inf, np.full(self.dim, math.nan), np.full((self.dim, self.dim), math.nan)
        self.eval_s += _now() - t_start
        lp = float(lp)
        self._record(x, lp)
        return lp, np.array(g, dtype=np.float64), np.array(h, dtype=np.float64)

    def check_step_provenance(self, prev_pos: np.ndarray, next_pos: np.ndarray) -> None:
        """Every walker position in next_pos not already in prev_pos must have been evaluated finitely in this call."""
        prev_keys = {_row_bytes(prev_pos[w]) for w in range(prev_pos.shape[0])}
        for w in range(next_pos.shape[0]):
            key = _row_bytes(next_pos[w])
            if key not in prev_keys and key not in self.step_seen:
                raise ContractError(
                    f"transition() returned walker {w} position that was neither in chain.position "
                    "nor evaluated with a finite log density during this call"
                )


# ---------------------------------------------------------------------------
# Submission loading & AST lint
# ---------------------------------------------------------------------------

def check_imports(source: str) -> None:
    """Reject oversized files, imports outside ALLOWED_IMPORTS, forbidden builtins, and reflection dunders.

    A static lint, not a sandbox (runtime isolation is enforced by harness.v2_ipc and harness.sandbox).
    """
    nbytes = len(source.encode("utf-8"))
    if nbytes > MAX_SOURCE_BYTES:
        raise ImportError(f"submission is {nbytes} bytes, exceeding cap {MAX_SOURCE_BYTES}")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise ImportError(f"line {node.lineno}: {node.id!r} is not allowed")
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            raise ImportError(f"line {node.lineno}: access to {node.attr!r} is not allowed")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) < 2 or not (
                isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and not node.args[1].value.startswith("__")
            ):
                raise ImportError(
                    f"line {node.lineno}: getattr() requires a plain non-dunder string attribute name"
                )
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]] if node.level == 0 else ["<relative>"]
        else:
            continue
        bad = [r for r in roots if r not in ALLOWED_IMPORTS]
        if bad:
            raise ImportError(f"line {node.lineno}: import of {bad[0]!r} is not allowed "
                              f"(allowed: {', '.join(sorted(ALLOWED_IMPORTS))})")
