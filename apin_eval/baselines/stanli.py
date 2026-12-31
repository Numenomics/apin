"""Optional `stanli` (Stan Language Interpreter) NUTS peer baseline adapter.

Wraps `seantalts/stanli` to sample `models/*.stan` + `data/*.json` into `RunSubmission`
objects compatible with `apin_eval.scorer`, while keeping `stanli` strictly optional
(zero impact on default CI installs or `uv.lock`).
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..contracts import RunSubmission
from ..rusage import run_with_rusage, valid_rss_mb
from . import BaselineProtocolMetadata, TimingPolicy, cpu_pin_env

_ORIG_SUBPROCESS_RUN = subprocess.run


class StanliUnavailableError(RuntimeError):
    """Raised when `stanli` is not installed in the current Python environment."""


def is_stanli_available() -> bool:
    """Return True if the optional `stanli` package can be imported."""
    try:
        importlib.import_module("stanli")
        return True
    except ImportError:
        return False


def _import_stanli() -> Any:
    try:
        return importlib.import_module("stanli")
    except ImportError as exc:
        raise StanliUnavailableError(
            "optional peer baseline `stanli` is not installed; "
            "install with `pip install stanli` or run with `uv run --with stanli ...`"
        ) from exc


# Column positions in `Fit.sampler_stats`, which follows CmdStan's sampler columns.
_LP, _N_LEAPFROG, _DIVERGENT = 0, 4, 5


def _construct_stanli_model(
    stanli: Any,
    *,
    stan_file: str | Path,
    data_arg: Any,
    seed: int,
) -> Any:
    """Construct `stanli.Model`, pinning single-threaded BLAS/chain execution when supported."""
    kwargs: dict[str, Any] = {
        "stan_file": str(stan_file),
        "data": data_arg,
        "seed": int(seed),
    }
    try:
        sig = inspect.signature(stanli.Model)
        params = sig.parameters
        if "threads_per_chain" in params:
            kwargs["threads_per_chain"] = 1
        if "parallel_blas" in params:
            kwargs["parallel_blas"] = False
    except (TypeError, ValueError):
        pass
    return stanli.Model(**kwargs)


def _extract_stanli_phase_metrics(
    fit: Any,
    *,
    warmup: int,
    parallel_chains: int,
) -> dict[str, Any]:
    """Extract warmup/sampling timings, leapfrog counts, and divergences from a `stanli.Fit`."""
    n_warm = max(0, int(warmup))
    stats_raw = getattr(fit, "sampler_stats", None)
    warmup_evals: int | None = None
    sampling_evals: int | None = None
    total_evals = 0
    divergences = 0
    if stats_raw is not None:
        stats = np.asarray(stats_raw, dtype=np.float64)
        if stats.ndim == 3 and stats.shape[2] > _DIVERGENT:
            if stats.shape[1] >= n_warm and n_warm > 0:
                warmup_evals = int(stats[:, :n_warm, _N_LEAPFROG].sum())
                sampling_evals = int(stats[:, n_warm:, _N_LEAPFROG].sum())
                total_evals = warmup_evals + sampling_evals
                divergences = int(stats[:, n_warm:, _DIVERGENT].sum())
            else:
                sampling_evals = int(stats[:, :, _N_LEAPFROG].sum())
                total_evals = sampling_evals
                divergences = int(stats[:, :, _DIVERGENT].sum())
    if stats_raw is None:
        raw_div = getattr(fit, "divergences", 0)
        divergences = int(np.sum(raw_div)) if raw_div is not None else 0

    phase = np.sum if int(parallel_chains) <= 1 else np.max  # sequential chains add up
    raw_warm_s = getattr(fit, "warmup_seconds", None)
    raw_samp_s = getattr(fit, "sampling_seconds", None)
    warmup_seconds = (
        float(phase(np.asarray(raw_warm_s, dtype=np.float64)))
        if raw_warm_s is not None and np.size(raw_warm_s) > 0
        else None
    )
    sampling_seconds = (
        float(phase(np.asarray(raw_samp_s, dtype=np.float64)))
        if raw_samp_s is not None and np.size(raw_samp_s) > 0
        else None
    )
    raw_td = getattr(fit, "max_treedepth_hits", 0)
    max_td = int(np.sum(raw_td)) if raw_td is not None else 0
    return {
        "warmup_seconds": warmup_seconds,
        "sampling_seconds": sampling_seconds,
        "warmup_evals": warmup_evals,
        "sampling_evals": sampling_evals,
        "total_evals": total_evals,
        "divergences": divergences,
        "max_treedepth_hits": max_td,
    }


@dataclass(frozen=True)
class StanliRunMetrics:
    """Timing and diagnostic breakdown for one `stanli` NUTS run."""

    case_id: str
    compile_seconds: float
    sample_seconds: float
    total_seconds: float
    n_chains: int
    n_draws: int
    divergences: int | None
    max_treedepth_hits: int | None
    stanli_version: str
    protocol: BaselineProtocolMetadata | None = None
    total_evals: int = 0
    warmup_seconds: float | None = None
    sampling_seconds: float | None = None
    warmup_evals: int | None = None
    sampling_evals: int | None = None
    max_treedepth_pct: float | None = None
    max_rss_mb: float | None = None


def extract_aligned_draws(
    fit: Any,
    param_names: Sequence[str] | None = None,
    *,
    saved_warmup: int = 0,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """`(draws, lp, names)` of the post-warmup draws, chain after chain, in CmdStan CSV column order.

    `param_names` selects columns by CmdStan name (`mu`, `theta.1`, `M.2.3`).
    """
    names = tuple(re.sub(r"[\[,]", ".", name).rstrip("]") for name in fit.names)
    draws = np.asarray(fit.draws(), dtype=np.float64)[:, saved_warmup:, :]
    draws = draws.reshape(-1, draws.shape[-1])
    if param_names is not None:
        column = {name: i for i, name in enumerate(names)}
        missing = [name for name in param_names if name not in column]
        if missing:
            raise KeyError(f"parameters {missing} not found in stanli fit columns {names}")
        names = tuple(param_names)
        draws = draws[:, [column[name] for name in names]]
    lp = np.asarray(fit.sampler_stats, dtype=np.float64)[:, saved_warmup:, _LP].reshape(-1)
    return draws, lp, names


def _run_stanli_cold_subprocess(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | Mapping[str, Any] | None,
    param_names: Sequence[str] | None,
    run_id: int,
    method_id: str,
    chains: int,
    warmup: int,
    samples: int,
    seed: int,
    delta: float,
    max_depth: int,
    cpu_cores_pinned: int,
    timeout_seconds: float,
) -> tuple[RunSubmission, StanliRunMetrics]:
    """Launch a fresh Python subprocess so the parent clock starts BEFORE `import stanli`."""
    if importlib.util.find_spec("stanli") is None:
        raise StanliUnavailableError(
            "optional peer baseline `stanli` is not installed; "
            "install with `pip install stanli` or run with `uv run --with stanli ...`"
        )
    hw_profile = "cpu-1" if cpu_cores_pinned == 1 else "cpu-N"
    parallel_chains = min(max(1, int(chains)), max(1, int(cpu_cores_pinned)))
    env = os.environ.copy()
    env.update(cpu_pin_env(cpu_cores_pinned, stan_threads=(cpu_cores_pinned > 1)))
    if parallel_chains > 1:
        # Chains run concurrently via parallel_chains; keep per-chain BLAS/OpenMP single-threaded
        # to match parallel_blas=False / threads_per_chain=1 and prevent N x N oversubscription.
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "1"

    with tempfile.TemporaryDirectory(prefix="apin_stanli_cold_") as tmp:
        tmp_dir = Path(tmp)
        out_npz = tmp_dir / "out.npz"
        out_meta = tmp_dir / "meta.json"
        data_arg_path: str | None = None
        if isinstance(data_file, Mapping):
            df = tmp_dir / "data.json"
            df.write_text(json.dumps(dict(data_file)), encoding="utf-8")
            data_arg_path = str(df)
        elif data_file is not None:
            data_arg_path = str(Path(data_file).resolve())

        cfg = {
            "stan_file": str(Path(stan_file).resolve()),
            "data_file": data_arg_path,
            "param_names": list(param_names) if param_names is not None else None,
            "chains": int(chains),
            "warmup": int(warmup),
            "samples": int(samples),
            "seed": int(seed),
            "delta": float(delta),
            "max_depth": int(max_depth),
            "parallel_chains": int(parallel_chains),
            "out_npz": str(out_npz),
            "out_meta": str(out_meta),
        }
        cfg_path = tmp_dir / "cfg.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        child_code = (
            "import json, time, numpy as np\n"
            "from pathlib import Path\n"
            "from apin_eval.baselines.stanli import (\n"
            "    _construct_stanli_model,\n"
            "    _extract_stanli_phase_metrics,\n"
            "    _import_stanli,\n"
            "    extract_aligned_draws,\n"
            ")\n"
            "cfg = json.loads(Path(__import__('sys').argv[1]).read_text())\n"
            "stanli = _import_stanli()\n"
            "t_c0 = time.perf_counter()\n"
            "model = _construct_stanli_model(\n"
            "    stanli, stan_file=cfg['stan_file'], data_arg=cfg['data_file'], seed=cfg['seed']\n"
            ")\n"
            "compile_s = time.perf_counter() - t_c0\n"
            "t_s0 = time.perf_counter()\n"
            "fit = model.sample(chains=cfg['chains'], warmup=cfg['warmup'], samples=cfg['samples'], "
            "seed=cfg['seed'], delta=cfg['delta'], max_depth=cfg['max_depth'], "
            "save_warmup=True, parallel_chains=cfg['parallel_chains'], refresh=0, show_messages=False)\n"
            "sample_s = time.perf_counter() - t_s0\n"
            "draws, lp, _ = extract_aligned_draws(fit, param_names=cfg['param_names'], saved_warmup=cfg['warmup'])\n"
            "phase = _extract_stanli_phase_metrics(fit, warmup=cfg['warmup'], parallel_chains=cfg['parallel_chains'])\n"
            "save_kw = {'draws': draws}\n"
            "if lp is not None:\n"
            "    save_kw['lp'] = lp\n"
            "np.savez(cfg['out_npz'], **save_kw)\n"
            "Path(cfg['out_meta']).write_text(json.dumps({\n"
            "    'compile_seconds': compile_s,\n"
            "    'sample_seconds': sample_s,\n"
            "    'warmup_seconds': phase['warmup_seconds'],\n"
            "    'sampling_seconds': phase['sampling_seconds'],\n"
            "    'warmup_evals': phase['warmup_evals'],\n"
            "    'sampling_evals': phase['sampling_evals'],\n"
            "    'total_evals': phase['total_evals'],\n"
            "    'divergences': phase['divergences'],\n"
            "    'max_treedepth_hits': phase['max_treedepth_hits'],\n"
            "    'max_rss_mb': __import__('apin_eval.rusage', fromlist=['current_process_max_rss_mb']).current_process_max_rss_mb(include_children=True),\n"
            "    'stanli_version': str(getattr(stanli, '__version__', 'unknown')),\n"
            "}))\n"
        )

        # Parent wall-clock timer starts BEFORE subprocess launch & BEFORE `import stanli`.
        t_parent_0 = time.perf_counter()
        try:
            child_cmd = [sys.executable, "-c", child_code, str(cfg_path)]
            if subprocess.run is _ORIG_SUBPROCESS_RUN:
                res = run_with_rusage(child_cmd, env=env, timeout=timeout_seconds, start_new_session=True)
            else:
                res = subprocess.run(
                    child_cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            parent_wall = time.perf_counter() - t_parent_0
            if res.returncode != 0 or not out_meta.is_file() or not out_npz.is_file():
                proto = BaselineProtocolMetadata(
                    adapter="stanli",
                    access_contract="whitebox",
                    timing_policy="cold",
                    package_version="unknown",
                    git_sha=None,
                    cpu_cores_pinned=int(cpu_cores_pinned),
                    hardware_profile=hw_profile,
                    parent_clock_used=True,
                )
                return (
                    RunSubmission(
                        case_id=case_id,
                        method_id=method_id,
                        run_id=int(run_id),
                        wall_seconds=float(parent_wall),
                        status="crash",
                        error=f"stanli subprocess failed (rc={res.returncode}): {res.stderr[-600:]}",
                    ),
                    StanliRunMetrics(
                        case_id=case_id,
                        compile_seconds=0.0,
                        sample_seconds=0.0,
                        total_seconds=float(parent_wall),
                        n_chains=int(chains),
                        n_draws=0,
                        divergences=None,
                        max_treedepth_hits=None,
                        stanli_version="unknown",
                        protocol=proto,
                    ),
                )
            meta = json.loads(out_meta.read_text(encoding="utf-8"))
            npz = np.load(out_npz)
            draws = np.asarray(npz["draws"], dtype=np.float64)
            lp = np.asarray(npz["lp"], dtype=np.float64) if "lp" in npz else None
            # Stop parent clock only after draws sit in host memory.
            parent_wall = time.perf_counter() - t_parent_0
            ver = str(meta.get("stanli_version", "unknown"))
            proto = BaselineProtocolMetadata(
                adapter="stanli",
                access_contract="whitebox",
                timing_policy="cold",
                package_version=ver,
                git_sha=None,
                cpu_cores_pinned=int(cpu_cores_pinned),
                hardware_profile=hw_profile,
                parent_clock_used=True,
            )
            total_evals = int(meta.get("total_evals") or 0)
            td_hits = int(meta["max_treedepth_hits"]) if meta.get("max_treedepth_hits") is not None else None
            td_pct = (
                round(100.0 * td_hits / int(draws.shape[0]), 4)
                if (td_hits is not None and int(draws.shape[0]) > 0)
                else None
            )
            child_rss = valid_rss_mb(meta.get("max_rss_mb"))
            wait_rss = valid_rss_mb(getattr(res, "max_rss_mb", None))
            rss_vals = [v for v in (child_rss, wait_rss) if v is not None]
            run_rss_mb = max(rss_vals) if rss_vals else None
            return (
                RunSubmission(
                    case_id=case_id,
                    method_id=method_id,
                    run_id=int(run_id),
                    wall_seconds=float(parent_wall),
                    status="ok",
                    draws=draws,
                    log_weights=None,
                    lp=lp,
                    oracle_counts={"log_density_gradient": total_evals} if total_evals > 0 else None,
                    max_rss_mb=run_rss_mb,
                ),
                StanliRunMetrics(
                    case_id=case_id,
                    compile_seconds=float(meta["compile_seconds"]),
                    sample_seconds=float(meta["sample_seconds"]),
                    total_seconds=float(parent_wall),
                    n_chains=int(chains),
                    n_draws=int(draws.shape[0]),
                    divergences=int(meta["divergences"]),
                    max_treedepth_hits=td_hits,
                    stanli_version=ver,
                    protocol=proto,
                    total_evals=total_evals,
                    warmup_seconds=(
                        float(meta["warmup_seconds"]) if meta.get("warmup_seconds") is not None else None
                    ),
                    sampling_seconds=(
                        float(meta["sampling_seconds"]) if meta.get("sampling_seconds") is not None else None
                    ),
                    warmup_evals=(int(meta["warmup_evals"]) if meta.get("warmup_evals") is not None else None),
                    sampling_evals=(int(meta["sampling_evals"]) if meta.get("sampling_evals") is not None else None),
                    max_treedepth_pct=td_pct,
                    max_rss_mb=run_rss_mb,
                ),
            )
        except subprocess.TimeoutExpired:
            parent_wall = time.perf_counter() - t_parent_0
            proto = BaselineProtocolMetadata(
                adapter="stanli",
                access_contract="whitebox",
                timing_policy="cold",
                package_version="unknown",
                git_sha=None,
                cpu_cores_pinned=int(cpu_cores_pinned),
                hardware_profile=hw_profile,
                parent_clock_used=True,
            )
            return (
                RunSubmission(
                    case_id=case_id,
                    method_id=method_id,
                    run_id=int(run_id),
                    wall_seconds=float(parent_wall),
                    status="timeout",
                    error=f"stanli cold subprocess timed out after {timeout_seconds}s",
                ),
                StanliRunMetrics(
                    case_id=case_id,
                    compile_seconds=0.0,
                    sample_seconds=0.0,
                    total_seconds=float(parent_wall),
                    n_chains=int(chains),
                    n_draws=0,
                    divergences=None,
                    max_treedepth_hits=None,
                    stanli_version="unknown",
                    protocol=proto,
                ),
            )


def run_stanli_baseline(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | Mapping[str, Any] | None = None,
    param_names: Sequence[str] | None = None,
    run_id: int = 0,
    method_id: str = "stanli_nuts",
    chains: int = 4,
    warmup: int = 500,
    samples: int = 500,
    seed: int = 1,
    delta: float = 0.8,
    max_depth: int = 10,
    precompiled_model: Any | None = None,
    charge_compile_in_wall: bool = True,
    timing_policy: TimingPolicy | None = None,
    cpu_cores_pinned: int = 1,
    cold_subprocess: bool = False,
    timeout_seconds: float = 180.0,
    stanli_module: Any | None = None,
) -> tuple[RunSubmission, StanliRunMetrics]:
    """Run `stanli` NUTS on a Stan model and return `(RunSubmission, StanliRunMetrics)`.

    - Supports both `timing_policy="cold"` and `timing_policy="warm"` plus `cpu_cores_pinned`
      (`cpu-1` vs `cpu-N`).
    - When `cold_subprocess=True` (and `stanli_module` is None and `precompiled_model` is None),
      launches a fresh subprocess with the parent clock starting BEFORE `import stanli`.
    - For in-process cold runs (`stanli_module` not injected), starts the wall timer BEFORE
      importing `stanli` so import overhead is included in `total_seconds`.
    """
    resolved_policy: TimingPolicy = (
        timing_policy
        if timing_policy is not None
        else ("cold" if (charge_compile_in_wall and precompiled_model is None) else "warm")
    )
    if resolved_policy == "warm":
        charge_compile_in_wall = False

    if cold_subprocess and resolved_policy == "cold" and stanli_module is None and precompiled_model is None:
        return _run_stanli_cold_subprocess(
            case_id=case_id,
            stan_file=stan_file,
            data_file=data_file,
            param_names=param_names,
            run_id=run_id,
            method_id=method_id,
            chains=chains,
            warmup=warmup,
            samples=samples,
            seed=seed,
            delta=delta,
            max_depth=max_depth,
            cpu_cores_pinned=cpu_cores_pinned,
            timeout_seconds=timeout_seconds,
        )

    hw_profile = "cpu-1" if cpu_cores_pinned == 1 else "cpu-N"
    # Start parent wall clock BEFORE importing stanli for cold runs!
    t_total_0 = time.perf_counter()
    stanli = stanli_module if stanli_module is not None else _import_stanli()
    stanli_ver = str(getattr(stanli, "__version__", "unknown"))
    protocol = BaselineProtocolMetadata(
        adapter="stanli",
        access_contract="whitebox",
        timing_policy=resolved_policy,
        package_version=stanli_ver,
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        parent_clock_used=True,
    )

    try:
        if precompiled_model is not None:
            model = precompiled_model
            compile_s = 0.0
        else:
            t_c0 = time.perf_counter()
            data_arg: Any = data_file
            if isinstance(data_file, Path):
                data_arg = str(data_file)
            model = _construct_stanli_model(
                stanli,
                stan_file=stan_file,
                data_arg=data_arg,
                seed=int(seed),
            )
            compile_s = time.perf_counter() - t_c0

        parallel_chains = min(max(1, int(chains)), max(1, int(cpu_cores_pinned)))
        t_s0 = time.perf_counter()
        fit = model.sample(
            chains=int(chains),
            warmup=int(warmup),
            samples=int(samples),
            seed=int(seed),
            delta=float(delta),
            max_depth=int(max_depth),
            save_warmup=True,  # the only source of warmup gradient counts; no measurable cost
            parallel_chains=parallel_chains,
            refresh=0,
            show_messages=False,
        )
        sample_s = time.perf_counter() - t_s0

        draws, lp, _ = extract_aligned_draws(fit, param_names=param_names, saved_warmup=int(warmup))
        phase = _extract_stanli_phase_metrics(fit, warmup=int(warmup), parallel_chains=parallel_chains)
        # Stop scored wall timer only after aligned submission arrays sit in host memory.
        total_s = time.perf_counter() - t_total_0
        extract_plus_sample_s = time.perf_counter() - t_s0

        wall_s = total_s if charge_compile_in_wall else extract_plus_sample_s
        # Non-isolated in-process runs share the host process lifetime high-water mark;
        # leave max_rss_mb unmeasured (None) instead of attributing prior host/child RSS.
        inproc_rss_mb: float | None = None
        sub = RunSubmission(
            case_id=case_id,
            method_id=method_id,
            run_id=int(run_id),
            wall_seconds=float(wall_s),
            status="ok",
            draws=draws,
            log_weights=None,
            lp=lp,
            oracle_counts={"log_density_gradient": phase["total_evals"]} if phase["total_evals"] > 0 else None,
            max_rss_mb=inproc_rss_mb,
        )
        td_hits = phase["max_treedepth_hits"]
        td_pct = (
            round(100.0 * td_hits / int(draws.shape[0]), 4)
            if (td_hits is not None and int(draws.shape[0]) > 0)
            else None
        )
        metrics = StanliRunMetrics(
            case_id=case_id,
            compile_seconds=float(compile_s),
            sample_seconds=float(sample_s),
            total_seconds=float(total_s),
            n_chains=int(chains),
            n_draws=int(draws.shape[0]),
            divergences=phase["divergences"],
            max_treedepth_hits=td_hits,
            stanli_version=stanli_ver,
            protocol=protocol,
            total_evals=phase["total_evals"],
            warmup_seconds=phase["warmup_seconds"],
            sampling_seconds=phase["sampling_seconds"],
            warmup_evals=phase["warmup_evals"],
            sampling_evals=phase["sampling_evals"],
            max_treedepth_pct=td_pct,
            max_rss_mb=inproc_rss_mb,
        )
        return sub, metrics
    except Exception as exc:
        total_s = time.perf_counter() - t_total_0
        sub = RunSubmission(
            case_id=case_id,
            method_id=method_id,
            run_id=int(run_id),
            wall_seconds=float(total_s),
            status="crash",
            error=f"{type(exc).__name__}: {exc}",
        )
        metrics = StanliRunMetrics(
            case_id=case_id,
            compile_seconds=0.0,
            sample_seconds=0.0,
            total_seconds=float(total_s),
            n_chains=int(chains),
            n_draws=0,
            divergences=None,
            max_treedepth_hits=None,
            stanli_version=stanli_ver,
            protocol=protocol,
        )
        return sub, metrics
