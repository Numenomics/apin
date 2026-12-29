"""Protocol-tagged `walnutpie` peer baseline adapter promoting `upstream/walnutpie`.

Supports both `cpu-1` and `cpu-N` (with `STAN_THREADS=true` in whitebox Stan/BridgeStan
mode, and multi-core `cores=cpu_cores_pinned` in blackbox callback mode), tagged with
the exact vendored fork SHA from `upstream/walnutpie` and strict `access_contract`.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..contracts import AccessContract, RunSubmission
from . import BaselineProtocolMetadata, ROOT, TimingPolicy, read_git_sha
from ._meter import (
    _call_walnutpie_with_thread_budget,
    _extract_walnutpie_divergences,
    _flatten_posterior,
    _select_posterior_draws,
)

DEFAULT_UPSTREAM_WALNUTPIE = ROOT / "upstream" / "walnutpie"


class WalnutpieUnavailableError(RuntimeError):
    """Raised when `walnutpie` is not installed in the current Python environment."""


def is_walnutpie_available() -> bool:
    try:
        importlib.import_module("walnutpie")
        return True
    except ImportError:
        return False


def _import_walnutpie() -> Any:
    try:
        return importlib.import_module("walnutpie")
    except ImportError as exc:
        raise WalnutpieUnavailableError(
            "optional peer baseline `walnutpie` is not installed; install from `upstream/walnutpie`."
        ) from exc


def walnutpie_fork_sha(repo_dir: Path | None = None) -> str | None:
    """Return exact commit SHA when running a local/VCS walnutpie build, or None for a PyPI wheel."""
    if repo_dir is not None:
        return read_git_sha(repo_dir)
    try:
        import importlib.metadata
        import json
        from urllib.parse import unquote, urlparse

        raw = importlib.metadata.distribution("walnutpie").read_text("direct_url.json")
        if raw is None:
            return None
        info = json.loads(raw)
        if isinstance(info.get("vcs_info"), dict) and info["vcs_info"].get("commit_id"):
            return str(info["vcs_info"]["commit_id"])
        url = str(info.get("url") or "")
        if url.startswith("file://"):
            src = Path(unquote(urlparse(url).path))
            return read_git_sha(src) if src.exists() else None
    except Exception:
        pass
    return read_git_sha(DEFAULT_UPSTREAM_WALNUTPIE)


@dataclass(frozen=True)
class WalnutpieRunMetrics:
    """Timing, diagnostic, and protocol metadata for one `walnutpie` WALNUTS run."""

    case_id: str
    compile_seconds: float
    sample_seconds: float
    total_seconds: float
    n_chains: int
    n_draws: int
    divergences: int | None
    protocol: BaselineProtocolMetadata


def _extract_walnutpie_draws(result: Any, dim: int, param_names: Sequence[str] | None = None) -> np.ndarray:
    """Normalize draws from walnutpie `list[WalnutsOutputArray]` / `list[StanOutput]` / ndarray into `(n_total, dim)` float64."""
    if isinstance(result, np.ndarray):
        return np.asarray(result, dtype=np.float64).reshape(-1, dim)
    if isinstance(result, (list, tuple)) and result:
        first = result[0]
        if isinstance(first, np.ndarray):
            chains = [np.asarray(c, dtype=np.float64).reshape(-1, dim) for c in result]
            return np.vstack(chains)
        if hasattr(first, "data"):
            if param_names is not None and hasattr(first, "get"):
                chain_mats = []
                for chain in result:
                    cols = [np.asarray(chain.get(n), dtype=np.float64).reshape(-1) for n in param_names]
                    chain_mats.append(np.column_stack(cols))
                return np.vstack(chain_mats)
            chains = [np.asarray(c.data, dtype=np.float64).reshape(-1, dim) for c in result]
            return np.vstack(chains)
    if hasattr(result, "draws"):
        raw = result.draws
        arr = np.asarray(raw() if callable(raw) else raw, dtype=np.float64)
        return arr.reshape(-1, dim)
    post = getattr(result, "posterior", None)
    if post is not None:
        if param_names is not None:
            return _select_posterior_draws(post, param_names)
        if "x" in post:
            return np.asarray(post["x"].values, dtype=np.float64).reshape(-1, dim)
        draws, _ = _flatten_posterior(post)
        return draws.reshape(-1, draws.shape[-1])
    raise ValueError(f"unsupported walnutpie result object: {type(result).__name__}")


def run_walnutpie_baseline(
    *,
    case_id: str,
    dim: int,
    access_contract: AccessContract = "blackbox",
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    stan_model: Any | None = None,
    stan_library_path: str | Path | None = None,
    data_file: str | Path | None = None,
    param_names: Sequence[str] | None = None,
    run_id: int = 0,
    method_id: str | None = None,
    chains: int = 4,
    warmup: int = 400,
    samples: int = 400,
    seed: int = 1,
    timing_policy: TimingPolicy = "cold",
    cpu_cores_pinned: int = 1,
    walnutpie_module: Any | None = None,
    upstream_repo: Path | None = None,
) -> tuple[RunSubmission, WalnutpieRunMetrics]:
    """Run `walnutpie` WALNUTS via its real Python API (`walnuts_pyfunc` / `walnuts_stan`).

    Records exact `upstream/walnutpie` fork SHA, `access_contract`, `timing_policy`,
    and `cpu_cores_pinned` (`cpu-1` vs `cpu-N`).
    """
    if access_contract == "blackbox" and logp_grad is None:
        raise ValueError("walnutpie blackbox mode requires `logp_grad`")
    if access_contract == "whitebox" and stan_model is None and stan_library_path is None:
        raise ValueError("walnutpie whitebox mode requires `stan_model` or `stan_library_path`")

    hw_profile = "cpu-1" if cpu_cores_pinned == 1 else "cpu-N"
    resolved_method = method_id or (
        "walnutpie_stan" if access_contract == "whitebox" else "walnutpie_walnuts"
    )
    fork_sha = walnutpie_fork_sha(upstream_repo)

    t_total_0 = time.perf_counter()
    wp = walnutpie_module if walnutpie_module is not None else _import_walnutpie()
    ver = str(getattr(wp, "__version__", "unknown"))
    protocol = BaselineProtocolMetadata(
        adapter="walnutpie",
        access_contract=access_contract,
        timing_policy=timing_policy,
        package_version=ver,
        git_sha=fork_sha,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        parent_clock_used=True,
        extra=(("stan_threads", "true" if (access_contract == "whitebox" and cpu_cores_pinned > 1) else "false"),),
    )

    try:
        t_c0 = time.perf_counter()
        resolved_stan_model = stan_model
        if access_contract == "whitebox" and resolved_stan_model is None:
            bridgestan = importlib.import_module("bridgestan")
            resolved_stan_model = bridgestan.StanModel(
                model_lib=str(Path(stan_library_path).resolve()),  # type: ignore[arg-type]
                data=str(Path(data_file).resolve()) if data_file is not None else None,
            )
        compile_s = time.perf_counter() - t_c0

        t_s0 = time.perf_counter()
        if access_contract == "whitebox":
            res = _call_walnutpie_with_thread_budget(
                wp.walnuts_stan,
                resolved_stan_model,
                cores=int(cpu_cores_pinned),
                num_chains=int(chains),
                seed=int(seed),
                min_warmup_iter=min(50, int(warmup)),
                max_warmup_iter=int(warmup),
                min_sampling_iter=int(samples),
                max_sampling_iter=int(samples),
            )
        else:
            res = _call_walnutpie_with_thread_budget(
                wp.walnuts_pyfunc,
                logp_grad,
                cores=int(cpu_cores_pinned),
                num_params=int(dim),
                num_chains=int(chains),
                seed=int(seed),
                min_warmup_iter=min(50, int(warmup)),
                max_warmup_iter=int(warmup),
                min_sampling_iter=int(samples),
                max_sampling_iter=int(samples),
            )
        sample_s = time.perf_counter() - t_s0
        mat = _extract_walnutpie_draws(res, dim=int(dim), param_names=param_names)
        total_s = time.perf_counter() - t_total_0
        wall_s = total_s if timing_policy == "cold" else (time.perf_counter() - t_s0)

        divergences = _extract_walnutpie_divergences(res)
        return (
            RunSubmission(
                case_id=case_id,
                method_id=resolved_method,
                run_id=int(run_id),
                wall_seconds=float(wall_s),
                status="ok",
                draws=mat,
                log_weights=None,
                lp=None,
            ),
            WalnutpieRunMetrics(
                case_id=case_id,
                compile_seconds=float(compile_s),
                sample_seconds=float(sample_s),
                total_seconds=float(total_s),
                n_chains=int(chains),
                n_draws=int(mat.shape[0]),
                divergences=divergences,
                protocol=protocol,
            ),
        )
    except Exception as exc:
        total_s = time.perf_counter() - t_total_0
        return (
            RunSubmission(
                case_id=case_id,
                method_id=resolved_method,
                run_id=int(run_id),
                wall_seconds=float(total_s),
                status="crash",
                error=f"{type(exc).__name__}: {exc}",
            ),
            WalnutpieRunMetrics(
                case_id=case_id,
                compile_seconds=0.0,
                sample_seconds=0.0,
                total_seconds=float(total_s),
                n_chains=int(chains),
                n_draws=0,
                divergences=None,
                protocol=protocol,
            ),
        )


def run_walnutpie_metered_stan(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | None = None,
    meter_so: str | Path | None = None,
    real_so: str | Path | None = None,
    max_evals: int | None = 0,
    run_id: int = 0,
    method_id: str = "walnutpie_metered",
    chains: int | None = 4,
    tune: int | None = 400,
    draws: int | None = 400,
    seed: int = 1,
    cpu_cores_pinned: int = 1,
    walnutpie_module: Any | None = None,
    bridgestan_module: Any | None = None,
    repo_dir: Path | None = None,
) -> Any:
    """Run walnutpie (WALNUTS) on a Stan bundle through `libapin_meter.so`; see `run_nutpie_metered_stan`."""
    from .nutpie_adapter import _metered_run

    walnutpie = walnutpie_module if walnutpie_module is not None else _import_walnutpie()
    return _metered_run(
        "walnutpie",
        walnutpie,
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
        git_sha=walnutpie_fork_sha(repo_dir),
        bridgestan_module=bridgestan_module,
    )


__all__ = [
    "DEFAULT_UPSTREAM_WALNUTPIE",
    "WalnutpieRunMetrics",
    "WalnutpieUnavailableError",
    "is_walnutpie_available",
    "run_walnutpie_baseline",
    "run_walnutpie_metered_stan",
    "walnutpie_fork_sha",
]
