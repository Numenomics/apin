"""Optional `stanli` (Stan Language Interpreter) NUTS peer baseline adapter.

Wraps `seantalts/stanli` to sample `models/*.stan` + `data/*.json` into `RunSubmission`
objects compatible with `apin_eval.scorer`, while keeping `stanli` strictly optional
(zero impact on default CI installs or `uv.lock`).
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..contracts import RunSubmission
from . import BaselineProtocolMetadata, TimingPolicy, cpu_pin_env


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
            "optional peer baseline `stanli` is not installed; run with `uv run --with stanli ...`"
        ) from exc


@dataclass(frozen=True)
class StanliRunMetrics:
    """Timing and diagnostic breakdown for one `stanli` NUTS run."""

    case_id: str
    compile_seconds: float
    sample_seconds: float
    total_seconds: float
    n_chains: int
    n_draws: int
    divergences: int
    max_treedepth_hits: int
    stanli_version: str
    protocol: BaselineProtocolMetadata | None = None


def _lookup_stan_param(stan_vars: Mapping[str, np.ndarray], param_name: str) -> np.ndarray:
    """Extract a 1D draw vector for a Stan dot-notation name (e.g. `mu`, `theta.1`, `M.2.3`)."""
    if param_name in stan_vars:
        arr = np.asarray(stan_vars[param_name], dtype=np.float64)
        return arr.reshape(-1)

    parts = param_name.split(".")
    base = parts[0]
    if base not in stan_vars:
        raise KeyError(f"parameter {param_name!r} (base {base!r}) not found in stanli fit variables {sorted(stan_vars)}")

    arr = np.asarray(stan_vars[base], dtype=np.float64)
    if len(parts) == 1:
        return arr.reshape(-1)

    # Stan uses 1-based indices in BridgeStan/CmdStan dot notation.
    idxs = tuple(int(p) - 1 for p in parts[1:])
    if len(idxs) != arr.ndim - 1:
        # Fallback: flatten trailing dimensions in column-major (Stan) order if needed.
        flat_trailing = arr.reshape(arr.shape[0], -1, order="F")
        if len(idxs) == 1:
            return flat_trailing[:, idxs[0]]
        raise ValueError(f"index rank mismatch for {param_name!r} against shape {arr.shape}")
    return arr[(slice(None),) + idxs].reshape(-1)


def extract_aligned_draws(
    fit: Any,
    param_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[str, ...]]:
    """Extract `(draws, lp, names)` from a `stanli.Fit` aligned to `param_names`."""
    stan_vars = fit.stan_variables()

    if param_names is not None:
        names = tuple(param_names)
        cols = [_lookup_stan_param(stan_vars, name) for name in names]
        draws = np.column_stack(cols).astype(np.float64)
    else:
        out_names: list[str] = []
        cols = []
        for var_name, raw_arr in stan_vars.items():
            arr = np.asarray(raw_arr, dtype=np.float64)
            if arr.ndim == 1:
                out_names.append(var_name)
                cols.append(arr)
            else:
                n_draws = arr.shape[0]
                trailing = arr.shape[1:]
                # Enumerate in Stan 1-based dot notation.
                for idx in np.ndindex(trailing):
                    suffix = ".".join(str(i + 1) for i in idx)
                    out_names.append(f"{var_name}.{suffix}")
                    cols.append(arr[(slice(None),) + idx].reshape(n_draws))
        names = tuple(out_names)
        draws = np.column_stack(cols).astype(np.float64) if cols else np.empty((0, 0), dtype=np.float64)

    lp: np.ndarray | None = None
    sampler_stats = getattr(fit, "sampler_stats", None)
    if sampler_stats is not None:
        arr = np.asarray(sampler_stats, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[2] >= 1:
            cand_lp = arr[:, :, 0].reshape(-1)
            if cand_lp.shape[0] == draws.shape[0]:
                lp = cand_lp
    if lp is None:
        try:
            lp_raw = fit.draws("lp__")
            if lp_raw is not None:
                cand_lp = np.asarray(lp_raw, dtype=np.float64).reshape(-1)
                if cand_lp.shape[0] == draws.shape[0]:
                    lp = cand_lp
        except Exception:
            lp = None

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
    hw_profile = "cpu-1" if cpu_cores_pinned == 1 else "cpu-N"
    env = os.environ.copy()
    env.update(cpu_pin_env(cpu_cores_pinned, stan_threads=(cpu_cores_pinned > 1)))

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
            "out_npz": str(out_npz),
            "out_meta": str(out_meta),
        }
        cfg_path = tmp_dir / "cfg.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        child_code = (
            "import json, time, numpy as np\n"
            "from pathlib import Path\n"
            "from apin_eval.baselines.stanli import _import_stanli, extract_aligned_draws\n"
            "cfg = json.loads(Path(__import__('sys').argv[1]).read_text())\n"
            "stanli = _import_stanli()\n"
            "t_c0 = time.perf_counter()\n"
            "model = stanli.Model(stan_file=cfg['stan_file'], data=cfg['data_file'], seed=cfg['seed'])\n"
            "compile_s = time.perf_counter() - t_c0\n"
            "t_s0 = time.perf_counter()\n"
            "fit = model.sample(chains=cfg['chains'], warmup=cfg['warmup'], samples=cfg['samples'], "
            "seed=cfg['seed'], delta=cfg['delta'], max_depth=cfg['max_depth'], show_messages=False)\n"
            "sample_s = time.perf_counter() - t_s0\n"
            "draws, lp, _ = extract_aligned_draws(fit, param_names=cfg['param_names'])\n"
            "raw_div = getattr(fit, 'divergences', 0)\n"
            "raw_td = getattr(fit, 'max_treedepth_hits', 0)\n"
            "save_kw = {'draws': draws}\n"
            "if lp is not None:\n"
            "    save_kw['lp'] = lp\n"
            "np.savez(cfg['out_npz'], **save_kw)\n"
            "Path(cfg['out_meta']).write_text(json.dumps({\n"
            "    'compile_seconds': compile_s,\n"
            "    'sample_seconds': sample_s,\n"
            "    'divergences': int(np.sum(raw_div)) if raw_div is not None else 0,\n"
            "    'max_treedepth_hits': int(np.sum(raw_td)) if raw_td is not None else 0,\n"
            "    'stanli_version': str(getattr(stanli, '__version__', 'unknown')),\n"
            "}))\n"
        )

        # Parent wall-clock timer starts BEFORE subprocess launch & BEFORE `import stanli`.
        t_parent_0 = time.perf_counter()
        try:
            res = subprocess.run(
                [sys.executable, "-c", child_code, str(cfg_path)],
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
                        divergences=0,
                        max_treedepth_hits=0,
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
                ),
                StanliRunMetrics(
                    case_id=case_id,
                    compile_seconds=float(meta["compile_seconds"]),
                    sample_seconds=float(meta["sample_seconds"]),
                    total_seconds=float(parent_wall),
                    n_chains=int(chains),
                    n_draws=int(draws.shape[0]),
                    divergences=int(meta["divergences"]),
                    max_treedepth_hits=int(meta["max_treedepth_hits"]),
                    stanli_version=ver,
                    protocol=proto,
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
                    divergences=0,
                    max_treedepth_hits=0,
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
            model = stanli.Model(stan_file=str(stan_file), data=data_arg, seed=int(seed))
            compile_s = time.perf_counter() - t_c0

        t_s0 = time.perf_counter()
        fit = model.sample(
            chains=int(chains),
            warmup=int(warmup),
            samples=int(samples),
            seed=int(seed),
            delta=float(delta),
            max_depth=int(max_depth),
            show_messages=False,
        )
        sample_s = time.perf_counter() - t_s0

        draws, lp, _ = extract_aligned_draws(fit, param_names=param_names)
        raw_div = getattr(fit, "divergences", 0)
        divergences = int(np.sum(raw_div)) if raw_div is not None else 0
        raw_td = getattr(fit, "max_treedepth_hits", 0)
        max_td = int(np.sum(raw_td)) if raw_td is not None else 0
        # Stop scored wall timer only after aligned submission arrays sit in host memory.
        total_s = time.perf_counter() - t_total_0
        extract_plus_sample_s = time.perf_counter() - t_s0

        wall_s = total_s if charge_compile_in_wall else extract_plus_sample_s
        sub = RunSubmission(
            case_id=case_id,
            method_id=method_id,
            run_id=int(run_id),
            wall_seconds=float(wall_s),
            status="ok",
            draws=draws,
            log_weights=None,
            lp=lp,
        )
        metrics = StanliRunMetrics(
            case_id=case_id,
            compile_seconds=float(compile_s),
            sample_seconds=float(sample_s),
            total_seconds=float(total_s),
            n_chains=int(chains),
            n_draws=int(draws.shape[0]),
            divergences=divergences,
            max_treedepth_hits=max_td,
            stanli_version=stanli_ver,
            protocol=protocol,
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
            divergences=0,
            max_treedepth_hits=0,
            stanli_version=stanli_ver,
            protocol=protocol,
        )
        return sub, metrics
