"""`ctypes` wrapper for `libapin_meter.so` (`crates/apin-meter`), the metered BridgeStan proxy.

`libapin_meter.so` exports the 23-symbol BridgeStan 2.9.0 C ABI: the three `bs_*_version` globals
and 20 functions, including `bs_set_print_callback` and `bs_param_initialize` (both forwarded to
the real model), plus a legacy `bs_log_density_hvp` alias of
`bs_log_density_hessian_vector_product` (24 `bs_*` exports in all). Any caller that `dlopen`s it as a BridgeStan model library (nutpie's
`StanLibrary`, walnutpie, BridgeStan itself, `numenomics-worker --bridgestan-so`) has every
`bs_log_density*` / `bs_param_*` call counted atomically and refused past the evaluation budget.
The proxy finds the real model library in one of three ways:

1. `apin_meter_configure(real_so, max_evals)` (this wrapper's `ApinMeter.configure`);
2. the `APIN_METER_REAL_SO` (and `APIN_METER_MAX_EVALS`) environment variables;
3. an envelope passed as the model data string:
   `{"__apin_real_so": "<path>", "__apin_real_data": <data JSON string or object>}`.

Counters live in the shared object's statics. `dlopen` of the same file returns the same handle,
so `ApinMeter(path).counts()` reads the counts of the sampler that loaded `path` in this process.
A sampler in a child process (`numenomics-worker`) has its own copy of the statics: configure it
with `APIN_METER_REAL_SO` / `APIN_METER_MAX_EVALS` in the child's environment (the budget is then
enforced in the child) and take evaluation counts from the child's own report, because the meter
exports no counts file (see `numenomics_adapter`).
"""

from __future__ import annotations

import ctypes
import dataclasses
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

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


def compile_real_model(
    stan_file: Path | str,
    bridgestan_module: Any | None = None,
    *,
    make_args: Sequence[str] | None = None,
) -> Path:
    """Compile `stan_file` with BridgeStan and return the real model `.so` path.

    Defaults to `make_args=["STAN_THREADS=true"]` so the same `.so` works for both
    nutpie and walnutpie (walnutpie requires STAN_THREADS=true).
    """
    if bridgestan_module is None:
        import bridgestan as bridgestan_module  # type: ignore[no-redef]
    if make_args is None:
        make_args = ["STAN_THREADS=true"]
    compile_model = bridgestan_module.compile_model
    kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(compile_model).parameters
    except (TypeError, ValueError):
        params = {}
    if "make_args" in params:
        kwargs["make_args"] = list(make_args)
    elif "stanc_args" in params and make_args:
        # Older/odd signatures: best-effort; STAN_THREADS is a make arg, not stanc arg.
        # Fall back to calling without if make_args is not supported.
        kwargs = {}
    try:
        so = compile_model(str(Path(stan_file).resolve()), **kwargs)
    except TypeError:
        # BridgeStan version without make_args support.
        so = compile_model(str(Path(stan_file).resolve()))
    return Path(so).resolve()


@dataclass(frozen=True)
class MeteredSampleResult:
    """Draws plus metering, timing and identity of one metered peer run."""

    draws: Any  # (C, N, D) constrained draws
    param_names: tuple[str, ...]
    counts: dict[str, int]
    compile_seconds: float
    sample_seconds: float
    divergences: int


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


def _peer_draws(trace: Any, chains: int) -> tuple[Any, tuple[str, ...], int]:
    """`(C, N, D)` draws, flattened parameter names and divergences from a nutpie-family trace."""
    import numpy as np

    post = getattr(trace, "posterior", None)
    if post is None:
        raise ValueError("peer trace has no `posterior` group")
    cols: list[Any] = []
    names: list[str] = []
    for var in post.data_vars:
        arr = np.asarray(post[var].values, dtype=np.float64)
        c, n = arr.shape[:2]
        flat = arr.reshape(c, n, -1)
        cols.append(flat)
        k = flat.shape[2]
        names.extend([str(var)] if k == 1 else [f"{var}.{i + 1}" for i in range(k)])
    draws = np.concatenate(cols, axis=2)
    div = 0
    stats = getattr(trace, "sample_stats", None)
    if stats is not None and "diverging" in stats:
        div = int(np.sum(np.asarray(stats["diverging"].values) > 0))
    return draws, tuple(names), div


def run_metered_stan_peer(
    peer: Any,
    *,
    stan_file: Path | str,
    data_file: Path | str | None,
    meter_so: Path | str | None = None,
    max_evals: int | None = 0,
    chains: int = 4,
    tune: int = 500,
    draws: int = 500,
    seed: int = 1,
    cores: int = 1,
    real_so: Path | str | None = None,
    bridgestan_module: Any | None = None,
) -> MeteredSampleResult:
    """Sample a Stan bundle with a nutpie-family peer whose model library is the meter.

    `max_evals=0` (or `None`) enables passive count-only metering (unlimited evaluations);
    any `max_evals > 0` enforces a hard evaluation cap in `libapin_meter.so`.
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
            bridgestan_module=bridgestan_module,
        )
    compiled = make_metered_compiled_model(peer, meter.path, real, read_data(data_file), code)
    compile_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    trace = peer.sample(compiled, chains=int(chains), tune=int(tune), draws=int(draws), cores=int(cores), seed=int(seed), progress_bar=False)
    sample_s = time.perf_counter() - t1
    x, names, div = _peer_draws(trace, chains)
    return MeteredSampleResult(x, names, meter.counts(), compile_s, sample_s, div)


def _run_walnuts_metered(
    walnutpie: Any,
    meter: ApinMeter,
    real_so: Path,
    data: Mapping[str, Any] | None,
    t0: float,
    *,
    chains: int,
    tune: int,
    draws: int,
    seed: int,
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
    t1 = time.perf_counter()
    outs = walnutpie.walnuts_stan(
        model,
        num_chains=int(chains),
        seed=int(seed),
        min_warmup_iter=min(50, int(tune)),
        max_warmup_iter=int(tune),
        min_sampling_iter=int(draws),
        max_sampling_iter=int(draws),
    )
    sample_s = time.perf_counter() - t1
    names = tuple(model.param_names())
    per_chain = []
    for o in outs:
        arr = np.asarray(o.data, dtype=np.float64)
        arr = arr.reshape(-1, arr.shape[-1])
        per_chain.append(arr[:, -len(names):] if arr.shape[1] > len(names) else arr)
    n = min(a.shape[0] for a in per_chain)
    x = np.stack([a[:n] for a in per_chain])
    return MeteredSampleResult(x, names, meter.counts(), compile_s, sample_s, 0)
