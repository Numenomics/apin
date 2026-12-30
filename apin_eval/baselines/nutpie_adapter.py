"""Protocol-tagged `nutpie` peer baseline adapter (blackbox callback + whitebox BridgeStan).

Supports two explicitly separated access contracts:
- `access_contract="blackbox"`: wraps a `log_density_gradient(theta)` callback via
  `nutpie.CompiledModel` / `nutpie.sample` (exact-truth / brokered targets).
- `access_contract="whitebox"`: compiles a Stan model via BridgeStan (`nutpie.from_stan_model`).

Supports `cpu-1` (`cores=1`) and `cpu-N` (`cores=cpu_cores_pinned`), plus `cold` and `warm`
timing policies with accurate `BaselineProtocolMetadata`.
"""

from __future__ import annotations

import importlib
import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..contracts import AccessContract, RunSubmission
from . import BaselineProtocolMetadata, TimingPolicy
from ._meter import _flatten_posterior, _nutpie_sample_extra_kwargs, _select_posterior_draws, _trace_phase_costs


class NutpieUnavailableError(RuntimeError):
    """Raised when `nutpie` is not installed in the current Python environment."""


def is_nutpie_available() -> bool:
    try:
        importlib.import_module("nutpie")
        return True
    except ImportError:
        return False


def _import_nutpie() -> Any:
    try:
        return importlib.import_module("nutpie")
    except ImportError as exc:
        raise NutpieUnavailableError(
            "optional peer baseline `nutpie` is not installed; run with `uv run --with nutpie ...`"
        ) from exc


@dataclass(frozen=True)
class NutpieRunMetrics:
    """Timing, diagnostic, and protocol metadata for one `nutpie` NUTS run."""

    case_id: str
    compile_seconds: float
    sample_seconds: float
    total_seconds: float
    n_chains: int
    n_draws: int
    divergences: int | None
    protocol: BaselineProtocolMetadata
    warmup_seconds: float | None = None
    sampling_seconds: float | None = None
    warmup_evals: int | None = None
    sampling_evals: int | None = None
    max_treedepth_hits: int | None = None
    max_treedepth_pct: float | None = None


def _trace_chains(trace: Any, requested: int | None) -> int:
    if isinstance(trace, np.ndarray):
        return int(trace.shape[0]) if trace.ndim == 3 else int(requested or 1)
    post = trace.posterior
    return int(post[next(iter(post))].values.shape[0])


def _extract_draws_from_trace(trace: Any, dim: int, param_names: Sequence[str] | None = None) -> np.ndarray:
    """Extract `(n_total, dim)` float64 draws from a nutpie InferenceData or ndarray."""
    if isinstance(trace, np.ndarray):
        arr = np.asarray(trace, dtype=np.float64)
        return arr.reshape(-1, dim)
    post = getattr(trace, "posterior", None)
    if post is None:
        raise ValueError("nutpie trace missing `posterior` group")
    if param_names is not None:
        return _select_posterior_draws(post, param_names)
    if "x" in post:
        arr = np.asarray(post["x"].values, dtype=np.float64)
        return arr.reshape(-1, dim)
    draws, _ = _flatten_posterior(post)
    return draws.reshape(-1, draws.shape[-1])


def _compile_nutpie_pyfunc(
    nutpie: Any,
    *,
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
) -> Any:
    """Compile a blackbox `logp_grad` callback via real `nutpie.compiled_pyfunc.from_pyfunc`."""
    from_pyfunc = None
    compiled_pyfunc_mod = getattr(nutpie, "compiled_pyfunc", None)
    if compiled_pyfunc_mod is not None and hasattr(compiled_pyfunc_mod, "from_pyfunc"):
        from_pyfunc = compiled_pyfunc_mod.from_pyfunc
    else:
        try:
            mod = importlib.import_module("nutpie.compiled_pyfunc")
            from_pyfunc = getattr(mod, "from_pyfunc", None)
        except ImportError:
            from_pyfunc = None

    if from_pyfunc is None:
        raise RuntimeError(
            "nutpie.compiled_pyfunc.from_pyfunc is unavailable in this nutpie build"
        )

    def _make_logp_func():
        def _logp(x: np.ndarray, **_unused: Any) -> tuple[float, np.ndarray]:
            lp, g = logp_grad(np.asarray(x, dtype=np.float64))
            return float(lp), np.ascontiguousarray(g, dtype=np.float64)

        return _logp

    def _make_expand_func(*_unused: Any, **_unused_kw: Any):
        def _expand(x: np.ndarray, **_kw: Any) -> dict[str, np.ndarray]:
            return {"x": np.ascontiguousarray(x, dtype=np.float64).copy()}

        return _expand

    def _initial_point_fn(seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        pt = rng.normal(0.0, 0.5, size=int(dim)).astype(np.float64)
        if np.all(pt == 0.0):
            pt[0] = 0.25
        return np.ascontiguousarray(pt, dtype=np.float64)

    sig = inspect.signature(from_pyfunc)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "ndim" in params:
        kwargs["ndim"] = int(dim)
    if "make_logp_fn" in params:
        kwargs["make_logp_fn"] = _make_logp_func
    elif "make_logp_func" in params:
        kwargs["make_logp_func"] = _make_logp_func
    if "make_expand_fn" in params:
        kwargs["make_expand_fn"] = _make_expand_func
    elif "make_expand_func" in params:
        kwargs["make_expand_func"] = _make_expand_func
    if "expanded_dtypes" in params:
        kwargs["expanded_dtypes"] = [np.dtype("float64")]
    elif "types" in params:
        kwargs["types"] = [np.dtype("float64")]
    if "expanded_shapes" in params:
        kwargs["expanded_shapes"] = [(int(dim),)]
    elif "shapes" in params:
        kwargs["shapes"] = [(int(dim),)]
    if "expanded_names" in params:
        kwargs["expanded_names"] = ["x"]
    elif "names" in params:
        kwargs["names"] = ["x"]
    if "make_initial_point_fn" in params:
        kwargs["make_initial_point_fn"] = _initial_point_fn
    if "coords" in params:
        kwargs["coords"] = {"d": np.arange(int(dim))}
    if "dims" in params:
        kwargs["dims"] = {"x": ("d",)}
    return from_pyfunc(**kwargs)


def run_nutpie_blackbox(
    *,
    case_id: str,
    dim: int,
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    run_id: int = 0,
    method_id: str = "nutpie_nuts_blackbox",
    chains: int | None = None,
    tune: int | None = None,
    draws: int | None = None,
    seed: int = 1,
    timing_policy: TimingPolicy = "cold",
    cpu_cores_pinned: int = 1,
    nutpie_module: Any | None = None,
) -> tuple[RunSubmission, NutpieRunMetrics]:
    """Run `nutpie` in strictly labeled `access_contract="blackbox"` callback mode."""
    hw_profile = "cpu-1" if cpu_cores_pinned == 1 else "cpu-N"
    t_total_0 = time.perf_counter()
    nutpie = nutpie_module if nutpie_module is not None else _import_nutpie()
    ver = str(getattr(nutpie, "__version__", "unknown"))
    protocol = BaselineProtocolMetadata(
        adapter="nutpie",
        access_contract="blackbox",
        timing_policy=timing_policy,
        package_version=ver,
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        parent_clock_used=True,
        extra=(("mode", "blackbox_callback"),),
    )

    try:
        t_c0 = time.perf_counter()
        compiled = _compile_nutpie_pyfunc(nutpie, dim=int(dim), logp_grad=logp_grad)
        compile_s = time.perf_counter() - t_c0

        t_s0 = time.perf_counter()
        trace = nutpie.sample(
            compiled,
            **{k: int(v) for k, v in (("chains", chains), ("tune", tune), ("draws", draws)) if v is not None},
            cores=int(cpu_cores_pinned),
            seed=int(seed),
            progress_bar=False,
        )
        sample_s = time.perf_counter() - t_s0
        mat = _extract_draws_from_trace(trace, dim=int(dim))
        total_s = time.perf_counter() - t_total_0
        wall_s = total_s if timing_policy == "cold" else (time.perf_counter() - t_s0)

        divergences: int | None = None
        stats = getattr(trace, "sample_stats", None)
        if stats is not None and "diverging" in stats:
            divergences = int(np.sum(np.asarray(stats["diverging"].values) > 0))

        return (
            RunSubmission(
                case_id=case_id,
                method_id=method_id,
                run_id=int(run_id),
                wall_seconds=float(wall_s),
                status="ok",
                draws=mat,
                log_weights=None,
                lp=None,
            ),
            NutpieRunMetrics(
                case_id=case_id,
                compile_seconds=float(compile_s),
                sample_seconds=float(sample_s),
                total_seconds=float(total_s),
                n_chains=_trace_chains(trace, chains),
                n_draws=int(mat.shape[0]),
                divergences=divergences,
                protocol=protocol,
                **_trace_phase_costs(trace, cores=cpu_cores_pinned),
            ),
        )
    except Exception as exc:
        total_s = time.perf_counter() - t_total_0
        return (
            RunSubmission(
                case_id=case_id,
                method_id=method_id,
                run_id=int(run_id),
                wall_seconds=float(total_s),
                status="crash",
                error=f"{type(exc).__name__}: {exc}",
            ),
            NutpieRunMetrics(
                case_id=case_id,
                compile_seconds=0.0,
                sample_seconds=0.0,
                total_seconds=float(total_s),
                n_chains=int(chains or 0),
                n_draws=0,
                divergences=None,
                protocol=protocol,
            ),
        )


def run_nutpie_whitebox_stan(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | None = None,
    param_names: Sequence[str] | None = None,
    run_id: int = 0,
    method_id: str = "nutpie_nuts_whitebox",
    chains: int | None = None,
    tune: int | None = None,
    draws: int | None = None,
    seed: int = 1,
    timing_policy: TimingPolicy = "cold",
    cpu_cores_pinned: int = 1,
    precompiled_model: Any | None = None,
    nutpie_module: Any | None = None,
) -> tuple[RunSubmission, NutpieRunMetrics]:
    """Run `nutpie` in strictly labeled `access_contract="whitebox"` BridgeStan mode."""
    hw_profile = "cpu-1" if cpu_cores_pinned == 1 else "cpu-N"
    t_total_0 = time.perf_counter()
    nutpie = nutpie_module if nutpie_module is not None else _import_nutpie()
    ver = str(getattr(nutpie, "__version__", "unknown"))
    protocol = BaselineProtocolMetadata(
        adapter="nutpie",
        access_contract="whitebox",
        timing_policy=timing_policy,
        package_version=ver,
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        parent_clock_used=True,
        extra=(("mode", "whitebox_bridgestan"),),
    )

    try:
        if precompiled_model is not None and timing_policy == "warm":
            compiled = precompiled_model
            compile_s = 0.0
        else:
            t_c0 = time.perf_counter()
            code = Path(stan_file).read_text(encoding="utf-8")
            compiled = nutpie.compile_stan_model(code=code)
            if data_file is not None:
                data_path = Path(data_file).resolve()
                data_obj = json.loads(data_path.read_text(encoding="utf-8"))
                if isinstance(data_obj, dict):
                    compiled = compiled.with_data(**data_obj)
                else:
                    compiled = compiled.with_data(str(data_path))
            compile_s = time.perf_counter() - t_c0

        t_s0 = time.perf_counter()
        trace = nutpie.sample(
            compiled,
            **{k: int(v) for k, v in (("chains", chains), ("tune", tune), ("draws", draws)) if v is not None},
            cores=int(cpu_cores_pinned),
            seed=int(seed),
            progress_bar=False,
        )
        sample_s = time.perf_counter() - t_s0
        dim_guess = len(param_names) if param_names is not None else 1
        mat = _extract_draws_from_trace(trace, dim=dim_guess, param_names=param_names)
        total_s = time.perf_counter() - t_total_0
        wall_s = total_s if timing_policy == "cold" else (time.perf_counter() - t_s0)

        divergences: int | None = None
        stats = getattr(trace, "sample_stats", None)
        if stats is not None and "diverging" in stats:
            divergences = int(np.sum(np.asarray(stats["diverging"].values) > 0))

        return (
            RunSubmission(
                case_id=case_id,
                method_id=method_id,
                run_id=int(run_id),
                wall_seconds=float(wall_s),
                status="ok",
                draws=mat,
                log_weights=None,
                lp=None,
            ),
            NutpieRunMetrics(
                case_id=case_id,
                compile_seconds=float(compile_s),
                sample_seconds=float(sample_s),
                total_seconds=float(total_s),
                n_chains=_trace_chains(trace, chains),
                n_draws=int(mat.shape[0]),
                divergences=divergences,
                protocol=protocol,
                **_trace_phase_costs(trace, cores=cpu_cores_pinned),
            ),
        )
    except Exception as exc:
        total_s = time.perf_counter() - t_total_0
        return (
            RunSubmission(
                case_id=case_id,
                method_id=method_id,
                run_id=int(run_id),
                wall_seconds=float(total_s),
                status="crash",
                error=f"{type(exc).__name__}: {exc}",
            ),
            NutpieRunMetrics(
                case_id=case_id,
                compile_seconds=0.0,
                sample_seconds=0.0,
                total_seconds=float(total_s),
                n_chains=int(chains or 0),
                n_draws=0,
                divergences=None,
                protocol=protocol,
            ),
        )


@dataclass(frozen=True)
class MeteredPeerRun:
    """One metered peer run: the submission (draws `(C*N, D)`), chains view and meter counts."""

    submission: RunSubmission
    draws_chains: np.ndarray | None
    param_names: tuple[str, ...]
    oracle_counts: dict[str, int]
    compile_seconds: float
    sample_seconds: float
    divergences: int | None
    protocol: BaselineProtocolMetadata
    warmup_seconds: float | None = None
    sampling_seconds: float | None = None
    warmup_evals: int | None = None
    sampling_evals: int | None = None
    max_treedepth_hits: int | None = None
    max_treedepth_pct: float | None = None


def _metered_run(
    adapter: str,
    peer: Any,
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | None,
    meter_so: str | Path | None,
    real_so: str | Path | None,
    max_evals: int | None,
    run_id: int,
    method_id: str,
    chains: int | None,
    tune: int | None,
    draws: int | None,
    seed: int,
    cpu_cores_pinned: int,
    git_sha: str | None,
    bridgestan_module: Any | None,
    low_rank: bool = False,
    target_accept: float | None = None,
    maxdepth: int | None = None,
    init_radius: float | None = None,
) -> MeteredPeerRun:
    from ._meter import ApinMeter, run_metered_stan_peer

    budget_evals = 0 if max_evals is None else max(0, int(max_evals))
    extra_meta: list[tuple[str, str]] = [
        ("mode", "metered_bridgestan_c_abi"),
        ("max_evals", str(budget_evals)),
    ]
    if low_rank:
        extra_meta.append(("adaptation", "low_rank"))
    if target_accept is not None:
        extra_meta.append(("target_accept", f"{float(target_accept):g}"))
    if maxdepth is not None:
        extra_meta.append(("maxdepth", str(int(maxdepth))))
    if init_radius is not None:
        extra_meta.append(("init_radius", f"{float(init_radius):g}"))
    protocol = BaselineProtocolMetadata(
        adapter=adapter,
        access_contract="whitebox",
        timing_policy="cold",
        package_version=str(getattr(peer, "__version__", "unknown")),
        git_sha=git_sha,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile="cpu-1" if int(cpu_cores_pinned) == 1 else "cpu-N",
        parent_clock_used=True,
        extra=tuple(extra_meta),
    )
    t0 = time.perf_counter()
    try:
        res = run_metered_stan_peer(
            peer,
            stan_file=stan_file,
            data_file=data_file,
            meter_so=meter_so,
            max_evals=budget_evals,
            chains=chains,
            tune=tune,
            draws=draws,
            seed=seed,
            cores=cpu_cores_pinned,
            real_so=real_so,
            bridgestan_module=bridgestan_module,
            low_rank=low_rank,
            target_accept=target_accept,
            maxdepth=maxdepth,
            init_radius=init_radius,
        )
    except Exception as exc:
        wall = time.perf_counter() - t0
        counts: dict[str, int] = {}
        try:
            meter = ApinMeter(meter_so)
            counts = meter.ledger() if hasattr(meter, "ledger") else meter.counts()
        except Exception:
            counts = {}
        status = "timeout" if isinstance(exc, TimeoutError) else "crash"
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            float(wall),
            status,
            oracle_counts=dict(counts),
            error=f"{type(exc).__name__}: {exc}",
        )
        return MeteredPeerRun(sub, None, (), dict(counts), 0.0, 0.0, None, protocol)
    # Keep `wall_seconds` strictly non-overlapping with `compile_seconds` (setup/compile):
    # `wall_seconds` is sampling wall time (`res.sample_seconds`), so `total == compile + wall`.
    wall = float(res.sample_seconds)
    x = np.asarray(res.draws, dtype=np.float64)
    over = res.counts.get("budget_rejects", 0) > 0
    sub = RunSubmission(
        case_id=case_id,
        method_id=method_id,
        run_id=int(run_id),
        wall_seconds=wall,
        status="invalid" if over else "ok",
        draws=x.reshape(-1, x.shape[-1]),
        oracle_counts=dict(res.counts),
        error="budget_exceeded: meter refused evaluations past max_evals" if over else None,
        chains=x,
    )
    return MeteredPeerRun(
        sub,
        x,
        res.param_names,
        dict(res.counts),
        res.compile_seconds,
        res.sample_seconds,
        res.divergences,
        protocol,
        res.warmup_seconds,
        res.sampling_seconds,
        res.warmup_evals,
        res.sampling_evals,
        res.max_treedepth_hits,
        res.max_treedepth_pct,
    )


def run_nutpie_metered_stan(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | None = None,
    meter_so: str | Path | None = None,
    real_so: str | Path | None = None,
    max_evals: int | None = 0,
    run_id: int = 0,
    method_id: str = "nutpie_metered",
    chains: int | None = 4,
    tune: int | None = 400,
    draws: int | None = 400,
    seed: int = 1,
    cpu_cores_pinned: int = 1,
    nutpie_module: Any | None = None,
    bridgestan_module: Any | None = None,
    low_rank: bool = False,
    target_accept: float | None = None,
    maxdepth: int | None = None,
    init_radius: float | None = None,
) -> MeteredPeerRun:
    """Run nutpie on a Stan bundle through `libapin_meter.so` (`StanLibrary` = the meter).

    Every density/gradient call is counted in Rust by the meter (`max_evals=0` or `None` for
    passive count-only metering; `max_evals > 0` refuses evaluations past the cap).
    Sampling never calls back into Python, so the GIL is not on the hot path.
    """
    nutpie = nutpie_module if nutpie_module is not None else _import_nutpie()
    return _metered_run(
        "nutpie_low_rank" if low_rank else "nutpie",
        nutpie,
        case_id=case_id,
        stan_file=stan_file,
        data_file=data_file,
        meter_so=meter_so,
        real_so=real_so,
        max_evals=max_evals,
        run_id=run_id,
        method_id=method_id,
        chains=chains,
        tune=tune,
        draws=draws,
        seed=seed,
        cpu_cores_pinned=cpu_cores_pinned,
        git_sha=None,
        bridgestan_module=bridgestan_module,
        low_rank=low_rank,
        target_accept=target_accept,
        maxdepth=maxdepth,
        init_radius=init_radius,
    )


def run_pymc_nutpie(
    *,
    case_id: str,
    model: Any | None = None,
    data: dict[str, Any] | None = None,
    param_names: Sequence[str] | None = None,
    run_id: int = 0,
    method_id: str = "pymc_nutpie",
    chains: int | None = 4,
    tune: int | None = 1000,
    draws: int | None = 1000,
    seed: int = 1,
    cpu_cores_pinned: int = 1,
    nutpie_module: Any | None = None,
    extract_draws_fn: Callable[[Any], np.ndarray] | None = None,
    low_rank: bool = False,
    target_accept: float | None = None,
    maxdepth: int | None = None,
    init_radius: float | None = None,
) -> dict[str, Any]:
    """Compile a PyMC model with `nutpie.compile_pymc_model` and sample via `nutpie.sample`.

    Returns a standard orchestrator raw row with separated `compile_seconds`, `wall_seconds`
    (sampling wall time), `total_seconds`, `draws` `(C, N, D)`, `evals`, `divergences`,
    `max_treedepth_hits`, and `max_treedepth_pct`. Never requires a `.stan` file or BridgeStan.
    """
    del run_id, method_id
    nutpie = nutpie_module if nutpie_module is not None else _import_nutpie()
    t_total_0 = time.perf_counter()
    compile_s = 0.0
    sample_s = 0.0
    try:
        t_c0 = time.perf_counter()
        pm_model = model
        if pm_model is None:
            if not case_id.startswith("v09_"):
                return {
                    "status": "unavailable",
                    "error": f"pymc_nutpie requires a PyMC model (no PyMC model registered for {case_id!r})",
                }
            from ..v09_pymc_jax import build_pymc_model

            pm_model = build_pymc_model(case_id, data, constrained=False)
        compiled = nutpie.compile_pymc_model(pm_model)
        compile_s = time.perf_counter() - t_c0

        sample_kw: dict[str, Any] = {
            "cores": int(cpu_cores_pinned),
            "seed": int(seed),
            "progress_bar": False,
        }
        if chains is not None:
            sample_kw["chains"] = int(chains)
        if tune is not None:
            sample_kw["tune"] = int(tune)
        if draws is not None:
            sample_kw["draws"] = int(draws)
        sample_kw.update(
            _nutpie_sample_extra_kwargs(
                nutpie.sample,
                low_rank=low_rank,
                target_accept=target_accept,
                maxdepth=maxdepth,
                init_radius=init_radius,
            )
        )

        t_s0 = time.perf_counter()
        trace = nutpie.sample(compiled, **sample_kw)
        sample_s = time.perf_counter() - t_s0
        total_s = compile_s + sample_s

        if extract_draws_fn is not None:
            draws_chains = np.asarray(extract_draws_fn(trace), dtype=np.float64)
        elif case_id.startswith("v09_"):
            from ..v09_pymc_jax import pack_v09_posterior_draws

            draws_chains = pack_v09_posterior_draws(case_id, trace.posterior)
        elif param_names is not None:
            flat = _select_posterior_draws(trace.posterior, param_names)
            n_ch = _trace_chains(trace, chains)
            draws_chains = flat.reshape(n_ch, -1, len(param_names))
        else:
            draws_chains, _ = _flatten_posterior(trace.posterior)

        divergences: int | None = None
        stats = getattr(trace, "sample_stats", None)
        if stats is not None and "diverging" in stats:
            raw_div = stats["diverging"]
            divergences = int(np.sum(np.asarray(getattr(raw_div, "values", raw_div)) > 0))

        phase = _trace_phase_costs(trace, cores=cpu_cores_pinned)
        warm_ev = phase.get("warmup_evals")
        samp_ev = phase.get("sampling_evals")
        if warm_ev is not None or samp_ev is not None:
            total_evals: int | None = int(warm_ev or 0) + int(samp_ev or 0)
        else:
            total_evals = None

        out: dict[str, Any] = {
            "status": "ok",
            "draws": draws_chains,
            "constrained": True,
            "wall_seconds": float(sample_s),
            "compile_seconds": float(compile_s),
            "sample_seconds": float(sample_s),
            "total_seconds": float(total_s),
            "evals": total_evals,
            "grad_evals": total_evals,
            "density_evals": 0,
            "divergences": divergences,
            "evals_source": "sampler_steps",
            "access_contract": "whitebox",
            "n_chains": int(draws_chains.shape[0]) if draws_chains.ndim == 3 else int(chains or 1),
            "error": None,
        }
        for key in (
            "warmup_seconds",
            "sampling_seconds",
            "warmup_evals",
            "sampling_evals",
            "max_treedepth_hits",
            "max_treedepth_pct",
        ):
            if phase.get(key) is not None:
                out[key] = phase[key]
        return out
    except (ImportError, ModuleNotFoundError) as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:500]}
    except Exception as exc:
        if type(exc).__name__.endswith("UnavailableError"):
            return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:500]}
        wall_s = time.perf_counter() - t_total_0
        status = "timeout" if isinstance(exc, TimeoutError) else "crash"
        return {
            "status": status,
            "draws": None,
            "constrained": True,
            "wall_seconds": float(wall_s),
            "compile_seconds": float(compile_s),
            "sample_seconds": float(sample_s),
            "total_seconds": float(wall_s),
            "evals": 0,
            "divergences": None,
            "max_treedepth_hits": None,
            "max_treedepth_pct": None,
            "access_contract": "whitebox",
            "error": f"{type(exc).__name__}: {exc}"[:500],
        }


__all__ = [
    "MeteredPeerRun",
    "NutpieRunMetrics",
    "NutpieUnavailableError",
    "is_nutpie_available",
    "run_nutpie_blackbox",
    "run_nutpie_metered_stan",
    "run_nutpie_whitebox_stan",
    "run_pymc_nutpie",
]
