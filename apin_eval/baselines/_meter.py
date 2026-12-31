"""`ctypes` wrapper for `libapin_meter.so` (`crates/apin-meter`), the metered BridgeStan proxy.

`libapin_meter.so` exports the 23-symbol BridgeStan 2.9.0 C ABI: the three `bs_*_version` globals
and 20 functions, including `bs_set_print_callback` and `bs_param_initialize` (both forwarded to
the real model), plus a legacy `bs_log_density_hvp` alias of
`bs_log_density_hessian_vector_product` and the R shims `bs_log_density_hessian_R` and
`bs_log_density_hessian_vector_product_R` (26 `bs_*` exports in all). Any caller that `dlopen`s it
as a BridgeStan model library (nutpie's `StanLibrary`, walnutpie, BridgeStan itself,
`numenomics-worker --bridgestan-so`) has every `bs_log_density*` / `bs_param_*` call counted
atomically and refused past the evaluation budget.

Gradient-equivalent cost model (enforced by `libapin_meter.so` and mirrored by `grad_equiv_evals`
/ `total_metered_evals`):

- `bs_log_density`: `1` evaluation
- `bs_log_density_gradient`: `1` gradient-equivalent
- `bs_log_density_hessian_vector_product` (and `_hvp` / `_R`): `HVP_GRAD_EQUIV_COST = 2`
  gradient-equivalents (conservative forward-over-reverse AD / central finite-difference cost
  matching `bridgestan.h`)
- `bs_log_density_hessian` (and `_R`): `dim * HVP_GRAD_EQUIV_COST = 2 * dim` gradient-equivalents,
  where `dim = bs_param_unc_num(model)`
The proxy finds the real model library in one of three ways:

1. `apin_meter_configure(real_so, max_evals)` (this wrapper's `ApinMeter.configure`);
2. the `APIN_METER_REAL_SO` (and `APIN_METER_MAX_EVALS`) environment variables;
3. an envelope passed as the model data string:
   `{"__apin_real_so": "<path>", "__apin_real_data": <data JSON string or object>}`.

Counters live in per-thread 128-byte cache-line-isolated shards inside the shared object
(C-ABI v2, `apin_meter_abi_version() == 2`). `dlopen` of the same file returns the same handle,
so `ApinMeter(path).counts()` / `ledger()` reads the synchronized ground-truth counts of the
sampler that loaded `path` in this process (never read raw `BS_METER_*` statics directly without
calling `apin_meter_sync_counts()` or a getter). A sampler in a child process (`numenomics-worker`)
has its own copy of the statics: configure it with `APIN_METER_REAL_SO` / `APIN_METER_MAX_EVALS`
and pass a per-run `APIN_METER_COUNTS_FILE` in the child's environment so `libapin_meter.so`
atomically flushes ground-truth counters on model destruction and process exit (see
`numenomics_adapter`).
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import dataclasses
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from . import ROOT

METER_LIB_NAME = "libapin_meter.so"
ENVELOPE_SO_KEY = "__apin_real_so"
ENVELOPE_DATA_KEY = "__apin_real_data"

COUNT_FIELDS: tuple[str, ...] = (
    "log_density",
    "log_density_gradient",
    "log_density_hessian",
    "log_density_hvp",
    "param_constrain",
    "param_unconstrain",
    "nan_inf_rejects",
    "budget_rejects",
)

# Conservative forward-over-reverse AD / central finite-difference cost matching `bridgestan.h`:
#   1 HVP = 2 gradient-equivalents
#   1 full Hessian = dim * 1 HVP = dim * 2 gradient-equivalents
HVP_GRAD_EQUIV_COST: int = 2

LEDGER_EXTRA_FIELDS: tuple[str, ...] = (
    "hessian_grad_equiv",
    "grad_equiv_evals",
    "total_evals",
)


def grad_equiv_evals(counts: Mapping[str, int] | None, *, dim: int | None = None) -> int:
    """Convert raw meter counts into gradient-equivalent evaluations.

    Formula: `log_density_gradient + 2 * log_density_hvp + hessian_grad_equiv`, where
    `hessian_grad_equiv = 2 * dim * log_density_hessian` when not already recorded in the ledger.
    Missing `log_density_hvp` / `log_density_hessian` fields default to `0` for backward
    compatibility with legacy ledger snapshots.
    """
    if not counts:
        return 0
    if "grad_equiv_evals" in counts and counts["grad_equiv_evals"] is not None:
        return int(counts["grad_equiv_evals"])
    grad = int(counts.get("log_density_gradient", 0) or 0)
    hvp = int(counts.get("log_density_hvp", 0) or 0)
    hess = int(counts.get("log_density_hessian", 0) or 0)
    if "hessian_grad_equiv" in counts and counts["hessian_grad_equiv"] is not None:
        hess_equiv = int(counts["hessian_grad_equiv"])
    elif hess == 0:
        hess_equiv = 0
    elif dim is not None:
        if int(dim) < 0:
            raise ValueError(f"dim must be non-negative, got {dim}")
        hess_equiv = hess * HVP_GRAD_EQUIV_COST * int(dim)
    else:
        raise ValueError(
            "dim is required to convert log_density_hessian counts to gradient-equivalents "
            "when hessian_grad_equiv is absent from the ledger"
        )
    return grad + hvp * HVP_GRAD_EQUIV_COST + hess_equiv


def total_metered_evals(counts: Mapping[str, int] | None, *, dim: int | None = None) -> int:
    """Total metered evaluations in budget units (`log_density + grad_equiv_evals`)."""
    if not counts:
        return 0
    if "total_evals" in counts and counts["total_evals"] is not None:
        return int(counts["total_evals"])
    return int(counts.get("log_density", 0) or 0) + grad_equiv_evals(counts, dim=dim)


class ApinMeterCounts(ctypes.Structure):
    """Mirror of `#[repr(C)] struct ApinMeterCounts` (eight `u64`)."""

    _fields_ = [(name, ctypes.c_uint64) for name in COUNT_FIELDS]

    def to_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in COUNT_FIELDS}


class MeterUnavailableError(RuntimeError):
    """`libapin_meter.so` is not built or cannot be loaded."""


def default_meter_path() -> Path:
    env = os.environ.get("APIN_METER_SO")
    if env:
        return Path(env)
    for profile in ("release", "debug"):
        cand = ROOT / "target" / profile / METER_LIB_NAME
        if cand.is_file():
            return cand
    return ROOT / "target" / "release" / METER_LIB_NAME


def meter_available(path: Path | str | None = None) -> bool:
    return Path(path or default_meter_path()).is_file()


class ApinMeter:
    """Control API of one loaded `libapin_meter.so`."""

    def __init__(self, path: Path | str | None = None) -> None:
        p = Path(path or default_meter_path()).resolve()
        if not p.is_file():
            raise MeterUnavailableError(f"{p} not found; build it with `cargo build --release -p apin-meter`")
        self.path = p
        self.lib = ctypes.CDLL(str(p))
        self.lib.apin_meter_configure.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
        self.lib.apin_meter_configure.restype = ctypes.c_int
        self.lib.apin_meter_reset_counts.argtypes = []
        self.lib.apin_meter_reset_counts.restype = None
        self.lib.apin_meter_set_budget.argtypes = [ctypes.c_uint64]
        self.lib.apin_meter_set_budget.restype = None
        self.lib.apin_meter_get_counts.argtypes = [ctypes.POINTER(ApinMeterCounts)]
        self.lib.apin_meter_get_counts.restype = None
        # Optional additive ledger getters (absent only on older prebuilt .so binaries).
        for sym in (
            "apin_meter_get_total_evals",
            "apin_meter_get_hessian_grad_equiv",
            "apin_meter_get_grad_equiv_evals",
        ):
            fn = getattr(self.lib, sym, None)
            if fn is not None:
                fn.argtypes = []
                fn.restype = ctypes.c_uint64
            setattr(self, f"_{sym}", fn)

    def configure(self, real_so: Path | str, max_evals: int) -> None:
        rc = self.lib.apin_meter_configure(str(Path(real_so).resolve()).encode("utf-8"), int(max_evals))
        if rc != 0:
            raise MeterUnavailableError(f"apin_meter_configure({real_so}) failed with rc={rc}")

    def reset_counts(self) -> None:
        self.lib.apin_meter_reset_counts()

    def set_budget(self, max_evals: int) -> None:
        self.lib.apin_meter_set_budget(int(max_evals))

    def counts(self) -> dict[str, int]:
        out = ApinMeterCounts()
        self.lib.apin_meter_get_counts(ctypes.byref(out))
        return out.to_dict()

    def ledger(self) -> dict[str, int]:
        """Raw 8-field counts plus gradient-equivalent HVP/Hessian accounting."""
        out = self.counts()
        fn_hess = self._apin_meter_get_hessian_grad_equiv
        fn_grad = self._apin_meter_get_grad_equiv_evals
        fn_tot = self._apin_meter_get_total_evals
        if fn_hess is not None:
            out["hessian_grad_equiv"] = int(fn_hess())
        elif out["log_density_hessian"] == 0:
            out["hessian_grad_equiv"] = 0
        if fn_grad is not None:
            grad_equiv = int(fn_grad())
        else:
            grad_equiv = grad_equiv_evals(out)
        out["grad_equiv_evals"] = grad_equiv
        out["total_evals"] = int(fn_tot()) if fn_tot is not None else int(out["log_density"]) + grad_equiv
        return out

    def bridgestan_version(self) -> tuple[int, int, int]:
        return tuple(int(ctypes.c_int.in_dll(self.lib, f"bs_{k}_version").value) for k in ("major", "minor", "patch"))  # type: ignore[return-value]


def envelope(real_so: Path | str, real_data: str | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Model-data envelope that routes the meter to `real_so` with `real_data`."""
    data: Any = real_data
    if isinstance(real_data, Mapping):
        data = dict(real_data)
    return {ENVELOPE_SO_KEY: str(Path(real_so).resolve()), ENVELOPE_DATA_KEY: data}


def envelope_json(real_so: Path | str, real_data: str | Mapping[str, Any] | None = None) -> str:
    return json.dumps(envelope(real_so, real_data), separators=(",", ":"))


def read_data(data_file: Path | str | None) -> dict[str, Any] | None:
    if data_file is None:
        return None
    return json.loads(Path(data_file).read_text(encoding="utf-8"))


def compile_real_model(stan_file: Path | str, bridgestan_module: Any | None = None) -> Path:
    """Compile `stan_file` with host-tuned BridgeStan and return the real model `.so` path.

    `STAN_THREADS=true` lets nutpie, walnutpie and Cascade share one `.so` (walnutpie needs it).
    """
    if bridgestan_module is None:
        import bridgestan as bridgestan_module  # type: ignore[no-redef]
    from ..stan_toolchain import STANC_ARGS, tuned_tree

    stock = bridgestan_module.compile.get_bridgestan_path()
    previous = os.environ.get("BRIDGESTAN")
    os.environ["BRIDGESTAN"] = str(tuned_tree(Path(stock)))
    try:
        # `compile_model` puts STANCFLAGS on the make command line, which overrides `make/local`.
        so = bridgestan_module.compile_model(
            str(Path(stan_file).resolve()), make_args=["STAN_THREADS=true"], stanc_args=list(STANC_ARGS)
        )
    finally:
        if previous is None:
            del os.environ["BRIDGESTAN"]
        else:
            os.environ["BRIDGESTAN"] = previous
    return Path(so).resolve()


@dataclass(frozen=True)
class MeteredSampleResult:
    """Draws plus metering, timing and identity of one metered peer run."""

    draws: Any  # (C, N, D) constrained draws
    param_names: tuple[str, ...]
    counts: dict[str, int]
    compile_seconds: float
    sample_seconds: float
    divergences: int | None
    warmup_seconds: float | None = None
    sampling_seconds: float | None = None
    warmup_evals: int | None = None
    sampling_evals: int | None = None
    max_treedepth_hits: int | None = None
    max_treedepth_pct: float | None = None


def make_metered_compiled_model(peer: Any, meter_so: Path | str, real_so: Path | str, data: Mapping[str, Any] | None, code: str) -> Any:
    """Build a nutpie-family `CompiledStanModel` whose `StanLibrary` is the meter, not the model.

    The model data passed to `StanModel(...)` is the envelope, so the meter constructs the real
    model inside Rust; sampling never re-enters Python (no GIL on the hot path).
    """
    lib_mod = getattr(peer, "_lib", None)
    if lib_mod is None or not hasattr(lib_mod, "StanLibrary"):
        raise RuntimeError(f"{getattr(peer, '__name__', peer)} exposes no _lib.StanLibrary")
    meter_lib = lib_mod.StanLibrary(str(Path(meter_so).resolve()))
    compile_stan = getattr(peer, "compile_stan", None)
    cls = getattr(compile_stan, "CompiledStanModel", None) or getattr(peer, "CompiledStanModel", None)
    if cls is None or not dataclasses.is_dataclass(cls):
        raise RuntimeError("peer exposes no dataclass CompiledStanModel")
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name == "library":
            kwargs[f.name] = meter_lib
        elif f.name == "code":
            kwargs[f.name] = code
        elif f.name == "model_name":
            kwargs[f.name] = "apin_metered"
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
            kwargs[f.name] = None
    template = cls(**kwargs)
    env = envelope(real_so, dict(data) if data is not None else None)
    return template.with_data(**env)


def _flatten_posterior(post: Any) -> tuple[Any, tuple[str, ...]]:
    """Flatten an xarray/ArviZ `posterior` group into `(C, N, D)` draws and 1-based dotted Stan names.

    Nutpie's Stan backend stores each Stan variable as a C-order `(chain, draw, *shape)` array where
    `arr[c, n, i0, i1, ...]` corresponds to Stan's 1-based `var[i0 + 1, i1 + 1, ...]` (BridgeStan
    name `var.{i0 + 1}.{i1 + 1}...`). Scalar variables (`ndim == 2`, `shape == (C, N)`) keep their
    bare name `var`, while indexed variables (`ndim >= 3`, including length-1 trailing axes such as
    `vector[1]` with shape `(C, N, 1)`) emit dotted 1-based multi-indices matching `arr.reshape(C, N, -1)`.
    """
    import numpy as np

    var_names = post.data_vars if hasattr(post, "data_vars") else post.keys()
    cols: list[Any] = []
    names: list[str] = []
    for var in var_names:
        raw = post[var]
        arr = np.asarray(raw.values if hasattr(raw, "values") else raw, dtype=np.float64)
        if arr.ndim < 2:
            raise ValueError(f"posterior variable {var!r} has shape {arr.shape}; expected at least (chains, draws)")
        c, n = arr.shape[:2]
        extra = arr.shape[2:]
        cols.append(arr.reshape(c, n, -1))
        if not extra:
            names.append(str(var))
        else:
            names.extend(f"{var}." + ".".join(str(idx + 1) for idx in multi_idx) for multi_idx in np.ndindex(*extra))
    if not cols:
        raise ValueError("peer trace `posterior` group has no data variables")
    return np.concatenate(cols, axis=2), tuple(names)


def _select_posterior_draws(post: Any, param_names: Sequence[str]) -> Any:
    """Select `(C * N, len(param_names))` columns by 1-based dotted Stan parameter names."""
    import numpy as np

    draws, names = _flatten_posterior(post)
    flat = draws.reshape(-1, draws.shape[-1])
    col_idx = {name: i for i, name in enumerate(names)}
    selected: list[Any] = []
    missing: list[str] = []
    for name in param_names:
        if name in col_idx:
            selected.append(flat[:, col_idx[name]])
        elif name in post:
            raw = post[name]
            arr = np.asarray(raw.values if hasattr(raw, "values") else raw, dtype=np.float64)
            if arr.ndim >= 2 and int(np.prod(arr.shape[2:], dtype=int)) == 1:
                selected.append(arr.reshape(-1))
            else:
                missing.append(name)
        else:
            missing.append(name)
    if missing:
        raise KeyError(f"parameters {missing} not found in posterior trace {names}")
    if not selected:
        return np.empty((flat.shape[0], 0), dtype=np.float64)
    return np.column_stack(selected)


def _peer_draws(trace: Any, chains: int | None = None) -> tuple[Any, tuple[str, ...], int | None]:
    """`(C, N, D)` draws, flattened parameter names and divergences (`None` if unmeasured) from a nutpie-family trace."""
    del chains
    import numpy as np

    post = getattr(trace, "posterior", None)
    if post is None:
        raise ValueError("peer trace has no `posterior` group")
    draws, names = _flatten_posterior(post)
    div: int | None = None
    stats = getattr(trace, "sample_stats", None)
    if stats is not None and "diverging" in stats:
        div = int(np.sum(np.asarray(stats["diverging"].values) > 0))
    return draws, names, div


def _trace_max_treedepth(trace: Any) -> dict[str, Any]:
    """Extract post-warmup max-treedepth hits and percentage when exposed in `sample_stats`."""
    import numpy as np

    stats = getattr(trace, "sample_stats", None)
    if stats is None:
        return {}
    for key in ("maxdepth_reached", "reached_max_treedepth", "max_treedepth_reached"):
        if key in stats:
            raw = stats[key]
            arr = np.asarray(getattr(raw, "values", raw))
            if arr.size > 0:
                hits = int(np.sum(arr > 0))
                return {
                    "max_treedepth_hits": hits,
                    "max_treedepth_pct": round(100.0 * hits / int(arr.size), 4),
                }
    return {}


def _trace_phase_costs(trace, *, cores=1):
    """Use recorded integrator steps, elapsed timings, and treedepth stats when exposed by nutpie."""
    import numpy as np

    costs = {}
    for phase, group in (("warmup", "warmup_sample_stats"), ("sampling", "sample_stats")):
        stats = getattr(trace, group, None)
        if stats is None:
            continue
        for key in ("n_steps", "num_steps", "n_leapfrog"):
            if key in stats:
                costs[phase + "_evals"] = int(np.sum(np.asarray(getattr(stats[key], "values", stats[key]))))
                break
        for key in ("perf_counter_diff", "elapsed_seconds", "duration_seconds"):
            if key in stats:
                secs = np.asarray(getattr(stats[key], "values", stats[key]))
                if np.all(np.isfinite(secs)):
                    costs[phase + "_seconds"] = float(secs.sum() if cores == 1 else secs.sum(axis=-1).max())
                break
        if phase + "_seconds" not in costs:
            attrs = getattr(stats, "attrs", None)
            if isinstance(attrs, Mapping):
                attr_keys = (
                    ("warmup_seconds", "tuning_time", "warmup_time")
                    if phase == "warmup"
                    else ("sampling_seconds", "sampling_time", "sample_time")
                )
                for key in attr_keys:
                    val = attrs.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(val) and val >= 0.0:
                        costs[phase + "_seconds"] = float(val)
                        break
    costs.update(_trace_max_treedepth(trace))
    return costs


def _nutpie_sample_extra_kwargs(
    sample_fn: Any,
    *,
    low_rank: bool = False,
    target_accept: float | None = None,
    maxdepth: int | None = None,
    init_radius: float | None = None,
) -> dict[str, Any]:
    """Resolve version-safe optional kwargs (`low_rank`, `target_accept`, `maxdepth`, `init_radius`) for `nutpie.sample`."""
    try:
        sig = inspect.signature(sample_fn)
        params = sig.parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = False

    extra: dict[str, Any] = {}
    if low_rank:
        if "low_rank_modified_mass_matrix" in params:
            extra["low_rank_modified_mass_matrix"] = True
        elif "adaptation" in params:
            extra["adaptation"] = "low_rank"
        elif has_var_kw:
            extra["low_rank_modified_mass_matrix"] = True
        else:
            raise RuntimeError(
                "installed `nutpie.sample` supports neither `low_rank_modified_mass_matrix` nor `adaptation='low_rank'`"
            )
    if target_accept is not None:
        if "target_accept" in params or has_var_kw:
            extra["target_accept"] = float(target_accept)
    if maxdepth is not None:
        if "maxdepth" in params or has_var_kw:
            extra["maxdepth"] = int(maxdepth)
        elif "max_treedepth" in params:
            extra["max_treedepth"] = int(maxdepth)
    if init_radius is not None:
        if "init_radius" in params:
            extra["init_radius"] = float(init_radius)
        else:
            raise NotImplementedError(
                "installed `nutpie.sample` does not support `init_radius` tighter-init retry"
            )
    return extra


def run_metered_stan_peer(
    peer: Any,
    *,
    stan_file: Path | str,
    data_file: Path | str | None,
    meter_so: Path | str | None = None,
    max_evals: int | None = 0,
    chains: int | None = 4,
    tune: int | None = 500,
    draws: int | None = 500,
    seed: int = 1,
    cores: int = 1,
    real_so: Path | str | None = None,
    bridgestan_module: Any | None = None,
    low_rank: bool = False,
    target_accept: float | None = None,
    maxdepth: int | None = None,
    init_radius: float | None = None,
) -> MeteredSampleResult:
    """Sample a Stan bundle with a nutpie-family peer whose model library is the meter.

    `max_evals=0` (or `None`) enables passive count-only metering (unlimited evaluations);
    any `max_evals > 0` enforces a hard evaluation cap in `libapin_meter.so`.
    Passing `chains=None`, `tune=None`, or `draws=None` leaves those settings at the
    upstream package's own built-in defaults.
    """
    import time

    budget = 0 if max_evals is None else max(0, int(max_evals))
    meter = ApinMeter(meter_so)
    t0 = time.perf_counter()
    real = Path(real_so) if real_so is not None else compile_real_model(stan_file, bridgestan_module)
    code = Path(stan_file).read_text(encoding="utf-8")
    meter.reset_counts()
    meter.set_budget(budget)
    if hasattr(peer, "walnuts_stan"):
        return _run_walnuts_metered(
            peer,
            meter,
            real,
            read_data(data_file),
            t0,
            chains=chains,
            tune=tune,
            draws=draws,
            seed=seed,
            cores=cores,
            bridgestan_module=bridgestan_module,
        )
    compiled = make_metered_compiled_model(peer, meter.path, real, read_data(data_file), code)
    compile_s = time.perf_counter() - t0
    sample_kw: dict[str, Any] = {"cores": int(cores), "seed": int(seed), "progress_bar": False}
    if chains is not None:
        sample_kw["chains"] = int(chains)
    if tune is not None:
        sample_kw["tune"] = int(tune)
    if draws is not None:
        sample_kw["draws"] = int(draws)
    sample_kw.update(
        _nutpie_sample_extra_kwargs(
            peer.sample,
            low_rank=low_rank,
            target_accept=target_accept,
            maxdepth=maxdepth,
            init_radius=init_radius,
        )
    )
    t1 = time.perf_counter()
    trace = peer.sample(compiled, **sample_kw)
    sample_s = time.perf_counter() - t1
    x, names, div = _peer_draws(trace, chains)
    return MeteredSampleResult(x, names, meter.ledger(), compile_s, sample_s, div, **_trace_phase_costs(trace, cores=cores))


_WALNUTPIE_THREAD_PARAM_NAMES: tuple[str, ...] = ("cores", "num_threads", "n_threads", "max_threads")


def _walnutpie_thread_kwargs(fn: Any, cores: int) -> tuple[dict[str, int], bool]:
    """Resolve the thread-budget kwarg for `walnuts_stan` / `walnuts_pyfunc`, if supported.

    Current upstream `walnutpie` does not accept a `cores`/`num_threads` kwarg on `walnuts_stan`
    (it launches one `std::jthread` per chain and respects `STAN_NUM_THREADS` inside Stan Math).
    Inspect the callable signature so:
    - builds exposing `cores` / `num_threads` / `n_threads` / `max_threads` receive `max(1, cores)`;
    - `**kwargs` wrappers/stubs receive `cores=max(1, cores)` with safe `TypeError` fallback;
    - strict upstream builds without a thread kwarg are called cleanly without raising `TypeError`.
    """
    n_cores = max(1, int(cores))
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}, False
    params = sig.parameters
    for name in _WALNUTPIE_THREAD_PARAM_NAMES:
        if name in params:
            return {name: n_cores}, False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {"cores": n_cores}, True
    return {}, False


@contextmanager
def _scoped_stan_threads(cores: int) -> Iterator[None]:
    """Scope `STAN_NUM_THREADS` to the lane's thread budget for the duration of a call."""
    n_cores = max(1, int(cores))
    prev = os.environ.get("STAN_NUM_THREADS")
    os.environ["STAN_NUM_THREADS"] = str(n_cores)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("STAN_NUM_THREADS", None)
        else:
            os.environ["STAN_NUM_THREADS"] = prev


def _extract_walnutpie_divergences(
    result: Any,
    *,
    expected_chains: int | None = None,
    expected_draws_per_chain: int | None = None,
) -> int | None:
    """Extract divergences from a walnutpie result only when ALL chains expose valid complete counts.

    Never fabricates `0` from missing chains, empty arrays, NaN/Inf entries, or truncated chains.
    """
    import numpy as np

    if result is None:
        return None
    for attr in ("divergences", "num_divergent", "n_divergent"):
        val = getattr(result, attr, None)
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool) and np.isfinite(val) and val >= 0:
            return int(val)
    if isinstance(result, (list, tuple)):
        chain_objs = result
    else:
        maybe_chains = getattr(result, "chains", None)
        chain_objs = maybe_chains if isinstance(maybe_chains, (list, tuple)) else ()
    if chain_objs:
        if expected_chains is not None and len(chain_objs) != int(expected_chains):
            return None
        for attr in ("divergences", "num_divergent", "n_divergent"):
            vals = [getattr(o, attr, None) for o in chain_objs]
            if vals and all(
                isinstance(v, (int, float, np.number)) and not isinstance(v, bool) and np.isfinite(v) and v >= 0
                for v in vals
            ):
                return int(sum(int(v) for v in vals))
        if all(hasattr(o, "get") and hasattr(o, "raw_parameters") for o in chain_objs):
            if all("divergent__" in getattr(o, "raw_parameters", ()) for o in chain_objs):
                per_chain_counts: list[int] = []
                for o in chain_objs:
                    raw_col = o.get("divergent__")
                    if raw_col is None:
                        return None
                    arr = np.asarray(raw_col)
                    if arr.ndim == 0 or arr.size == 0:
                        return None
                    if expected_draws_per_chain is not None and arr.size != int(expected_draws_per_chain):
                        return None
                    arr_f = arr.astype(np.float64, copy=False)
                    if not np.all(np.isfinite(arr_f)) or np.any(arr_f < 0):
                        return None
                    per_chain_counts.append(int(np.sum(arr_f > 0)))
                return int(sum(per_chain_counts))
    return None


def _call_walnutpie_with_thread_budget(fn: Any, *args: Any, cores: int, **kwargs: Any) -> Any:
    """Call `walnuts_stan` / `walnuts_pyfunc` with lane thread budget (`STAN_NUM_THREADS` + kwarg if accepted)."""
    thread_kw, allow_kw_fallback = _walnutpie_thread_kwargs(fn, cores)
    call_kw = {**kwargs, **thread_kw}
    with _scoped_stan_threads(cores):
        try:
            return fn(*args, **call_kw)
        except TypeError as exc:
            if allow_kw_fallback and thread_kw and any(k in str(exc) for k in thread_kw):
                return fn(*args, **kwargs)
            raise


def _run_walnuts_metered(
    walnutpie: Any,
    meter: ApinMeter,
    real_so: Path,
    data: Mapping[str, Any] | None,
    t0: float,
    *,
    chains: int | None,
    tune: int | None,
    draws: int | None,
    seed: int,
    cores: int = 1,
    bridgestan_module: Any | None,
) -> MeteredSampleResult:
    """walnutpie dlopens `model.lib_path` itself: hand it a BridgeStan model whose library is the meter."""
    import time

    import numpy as np

    if bridgestan_module is None:
        import bridgestan as bridgestan_module  # type: ignore[no-redef]
    try:
        model = bridgestan_module.StanModel(str(meter.path), envelope_json(real_so, data), seed=int(seed), capture_stan_prints=False)
    except TypeError:  # older BridgeStan without capture_stan_prints
        model = bridgestan_module.StanModel(str(meter.path), envelope_json(real_so, data), seed=int(seed))
    meter.reset_counts()  # model construction probes are not sampler work
    compile_s = time.perf_counter() - t0
    wp_kw: dict[str, Any] = {"seed": int(seed)}
    if chains is not None:
        wp_kw["num_chains"] = int(chains)
    if tune is not None:
        wp_kw["min_warmup_iter"] = min(50, int(tune))
        wp_kw["max_warmup_iter"] = int(tune)
    if draws is not None:
        wp_kw["min_sampling_iter"] = int(draws)
        wp_kw["max_sampling_iter"] = int(draws)
    else:
        # Experienced-practitioner fairness: keep WALNUTS's adaptive warmup default (50..1000)
        # but prevent adaptive early-stopping from truncating post-warmup sampling at 50 draws.
        wp_kw["min_sampling_iter"] = 1000
        wp_kw["max_sampling_iter"] = 1000
    t1 = time.perf_counter()
    outs = _call_walnutpie_with_thread_budget(walnutpie.walnuts_stan, model, cores=cores, **wp_kw)
    sample_s = time.perf_counter() - t1
    # Walnutpie writes transformed parameters and generated quantities too.
    # Its full header must stay aligned with the data, including vector columns.
    names = tuple(outs[0].raw_parameters)
    per_chain = []
    for o in outs:
        arr = np.asarray(o.data, dtype=np.float64)
        arr = arr.reshape(-1, arr.shape[-1])
        per_chain.append(arr[:, -len(names):] if arr.shape[1] > len(names) else arr)
    n = min(a.shape[0] for a in per_chain)
    x = np.stack([a[:n] for a in per_chain])
    # Report divergences only when ALL chains expose valid complete counts; never hardcode 0.
    divergences = _extract_walnutpie_divergences(
        outs, expected_chains=chains, expected_draws_per_chain=n
    )
    phase_kw: dict[str, Any] = {}
    phase_agg = sum if int(cores) <= 1 else max
    for field_name, attrs in (
        ("warmup_seconds", ("warmup_seconds", "warmup_time", "tuning_time")),
        ("sampling_seconds", ("sampling_seconds", "sampling_time", "sample_time")),
    ):
        for attr in attrs:
            vals = [getattr(o, attr, None) for o in outs]
            if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in vals):
                phase_kw[field_name] = float(phase_agg(float(v) for v in vals))
                break
    expected_ok = (chains is None) or (len(outs) == int(chains))
    if expected_ok and outs and n > 0:
        def _valid_td(v: Any) -> bool:
            if v is None or isinstance(v, bool):
                return False
            if np.ndim(v) == 0:
                return (
                    isinstance(v, (int, float, np.number))
                    and bool(np.isfinite(v))
                    and 0 <= int(v) <= n
                )
            arr = np.asarray(v)
            if arr.size != n:
                return False
            arr_f = arr.astype(np.float64, copy=False)
            return bool(np.all(np.isfinite(arr_f))) and bool(np.all(arr_f >= 0))

        for attr in ("max_treedepth_hits", "maxdepth_reached", "n_max_treedepth"):
            vals = [getattr(o, attr, None) for o in outs]
            if vals and all(_valid_td(v) for v in vals):
                hits = int(
                    sum(
                        int(np.sum(np.asarray(v, dtype=np.float64) > 0)) if np.ndim(v) > 0 else int(v)
                        for v in vals
                    )
                )
                n_post = int(x.shape[0] * x.shape[1])
                phase_kw["max_treedepth_hits"] = hits
                if n_post > 0:
                    phase_kw["max_treedepth_pct"] = round(100.0 * hits / n_post, 4)
                break
    return MeteredSampleResult(x, names, meter.ledger(), compile_s, sample_s, divergences, **phase_kw)
