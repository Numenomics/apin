"""CmdStan whitebox CPU peer baseline adapter (`cpu-1` & `cpu-N` with `STAN_THREADS=true`).

Cleanly discovers CmdStan from:
1. Explicit `cmdstan_path` argument
2. `$CMDSTAN` environment variable
3. Optional `cmdstanpy.cmdstan_path()`
4. The newest `~/.cmdstan/cmdstan-*`

CmdStan is a peer, so the evals run an official release. The submodule `upstream/cmdstan` is our
fork and is used only when 1 or 2 name it.

Records explicit `BaselineProtocolMetadata` (`access_contract="whitebox"`,
`timing_policy="cold"|"warm"`, `git_sha`, `cpu_cores_pinned`, and parent-clock timing
starting at subprocess launch for cold runs).
"""

from __future__ import annotations

import csv
import importlib
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..contracts import RunSubmission
from ..rusage import CompletedProcessWithRusage, run_with_rusage, valid_rss_mb
from ..stan_toolchain import CXX_OPTIM_FLAGS, CXX_OPTIM_LEVEL, STANC_ARGS, tuned_tree
from . import BaselineProtocolMetadata, TimingPolicy, cpu_pin_env, read_git_sha


class CmdStanUnavailableError(RuntimeError):
    """Raised when no CmdStan installation is found."""


def _has_cmdstan_makefile(path: Path) -> bool:
    return (path / "makefile").is_file() or (path / "Makefile").is_file()


def _is_built_cmdstan(path: Path) -> bool:
    return (
        _has_cmdstan_makefile(path)
        and ((path / "bin" / "stanc").is_file() or (path / "bin" / "stanc.exe").is_file())
        and (path / "stan" / "lib" / "stan_math" / "make" / "compiler_flags").is_file()
    )


def run_process_group(
    cmd: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> CompletedProcessWithRusage:
    """Run `cmd` in its own OS process group, `SIGKILL` on timeout, and capture child `max_rss_mb`."""
    return run_with_rusage(cmd, env=env, timeout=timeout, start_new_session=True)


def discover_cmdstan_path(cmdstan_path: str | Path | None = None) -> Path | None:
    """Locate a valid CmdStan installation directory (preferring built ones)."""
    explicit: list[Path] = []
    if cmdstan_path is not None:
        explicit.append(Path(cmdstan_path).expanduser())
    env_p = os.environ.get("CMDSTAN", "").strip()
    if env_p:
        explicit.append(Path(env_p).expanduser())
    for cand in explicit:
        if _has_cmdstan_makefile(cand):
            return cand.resolve()

    auto_candidates: list[Path] = []
    try:
        cmdstanpy = importlib.import_module("cmdstanpy")
        auto_candidates.append(Path(cmdstanpy.cmdstan_path()))
    except Exception:
        pass
    try:
        auto_candidates.extend(sorted(Path.home().glob(".cmdstan/cmdstan-*"), reverse=True))
    except OSError:
        pass

    for cand in auto_candidates:
        if _is_built_cmdstan(cand):
            return cand.resolve()
    for cand in auto_candidates:
        if _has_cmdstan_makefile(cand):
            return cand.resolve()
    return None


def is_cmdstan_available(cmdstan_path: str | Path | None = None) -> bool:
    """Return True if a usable CmdStan tree (with `bin/stanc` or `cmdstanpy`) is found."""
    root = discover_cmdstan_path(cmdstan_path)
    if root is None:
        return False
    return (root / "bin" / "stanc").is_file() or (root / "bin" / "stanc.exe").is_file()


def cmdstan_version_and_sha(cmdstan_path: str | Path | None = None) -> tuple[str, str | None]:
    """Return `(version_str, git_sha)` for the discovered CmdStan installation."""
    root = discover_cmdstan_path(cmdstan_path)
    if root is None:
        return "unavailable", None
    sha = read_git_sha(root)
    ver = "unknown"
    makefile = root / "makefile"
    if not makefile.is_file():
        makefile = root / "Makefile"
    if makefile.is_file():
        try:
            for line in makefile.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("CMDSTAN_VERSION"):
                    parts = line.split(":=")
                    if len(parts) == 2:
                        ver = parts[1].strip()
                        break
        except OSError:
            pass
    return ver, sha


@dataclass(frozen=True)
class CmdStanRunMetrics:
    """Timing, diagnostic, and protocol metadata for one CmdStan NUTS run."""

    case_id: str
    compile_seconds: float
    sample_seconds: float
    total_seconds: float
    n_chains: int
    n_draws: int
    divergences: int | None
    protocol: BaselineProtocolMetadata
    total_evals: int | None = None
    sampling_leapfrog_evals: int | None = None
    evals_scope: str | None = None
    warmup_seconds: float | None = None
    sampling_seconds: float | None = None
    warmup_evals: int | None = None
    sampling_evals: int | None = None
    max_treedepth_hits: int | None = None
    max_treedepth_pct: float | None = None
    max_rss_mb: float | None = None


def _parse_cmdstan_csv(
    csv_paths: Sequence[Path],
    param_names: Sequence[str] | None = None,
    warmup_rows_per_file: int = 0,
    *,
    phase_costs: dict | None = None,
    serial_chains: bool = False,
    expected_chains: int | None = None,
    expected_samples_per_file: int | None = None,
    max_treedepth: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int, int]:
    """Parse CmdStan output CSV files into `(draws, lp, divergences, total_leapfrog_steps)`.

    When `warmup_rows_per_file > 0` (e.g. `save_warmup=1`), `n_leapfrog__` is summed across
    all warmup and sampling rows in each file (CmdStan's CSV leapfrog proxy; initialization
    and step-size search evaluations are not emitted by CmdStan CSV), while only post-warmup
    rows are kept in `draws`, `lp`, and post-warmup `divergences`.
    """
    all_rows: list[list[float]] = []
    header: list[str] | None = None
    divergences = 0
    total_leapfrog_evals = 0
    warmup_evals = 0
    elapsed = {"warmup": [], "sampling": []}

    def data_lines(fh):
        for line in fh:
            if line.startswith("#"):
                match = re.search(r"([0-9.eE+-]+) seconds? \((Warm-up|Warmup|Sampling)\)", line)
                if match:
                    elapsed[match[2].lower().replace("-", "")].append(float(match[1]))
            elif line.strip():
                yield line

    n_warm = max(0, int(warmup_rows_per_file))
    parsed_files = 0

    for path in csv_paths:
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.reader(data_lines(fh))
            file_header = next(reader, None)
            if file_header is None:
                continue
            if header is None:
                header = file_header
            elif file_header != header:
                raise RuntimeError(f"CmdStan CSV header mismatch in {path.name}")
            file_col_idx = {name: i for i, name in enumerate(file_header)}
            n_lf_idx = file_col_idx.get("n_leapfrog__")
            file_rows: list[list[float]] = []
            for row in reader:
                if len(row) != len(file_header):
                    raise RuntimeError(
                        f"CmdStan CSV malformed row in {path.name}: expected {len(file_header)} columns, got {len(row)}"
                    )
                vals = [float(v) for v in row]
                file_rows.append(vals)
                if n_lf_idx is not None:
                    steps = int(round(vals[n_lf_idx]))
                    total_leapfrog_evals += steps
                    if len(file_rows) <= n_warm:
                        warmup_evals += steps
            if n_warm > 0 and len(file_rows) < n_warm:
                raise RuntimeError(
                    f"CmdStan CSV {path.name} truncated inside warmup: got {len(file_rows)} rows, expected >= {n_warm}"
                )
            kept_rows = file_rows[n_warm:] if n_warm > 0 else file_rows
            if expected_samples_per_file is not None and len(kept_rows) != int(expected_samples_per_file):
                raise RuntimeError(
                    f"CmdStan CSV {path.name} produced {len(kept_rows)} post-warmup rows, expected {int(expected_samples_per_file)}"
                )
            parsed_files += 1
            all_rows.extend(kept_rows)

    if expected_chains is not None and parsed_files != int(expected_chains):
        raise RuntimeError(f"CmdStan produced {parsed_files} chain CSV files, expected {int(expected_chains)}")
    if not header or not all_rows:
        raise RuntimeError("CmdStan produced no posterior draw rows")

    mat = np.asarray(all_rows, dtype=np.float64)
    col_idx = {name: i for i, name in enumerate(header)}

    if "divergent__" in col_idx:
        divergences = int(np.sum(mat[:, col_idx["divergent__"]] > 0.5))

    lp = mat[:, col_idx["lp__"]].copy() if "lp__" in col_idx else None

    if param_names is not None:
        missing = [p for p in param_names if p not in col_idx]
        if missing:
            raise KeyError(f"parameters {missing} not found in CmdStan CSV header")
        draws = np.column_stack([mat[:, col_idx[p]] for p in param_names])
    else:
        keep = [i for i, h in enumerate(header) if not h.endswith("__")]
        draws = mat[:, keep]

    if phase_costs is not None:
        if "treedepth__" in col_idx and len(mat) > 0:
            eff_max_depth = 10 if max_treedepth is None else int(max_treedepth)
            td_hits = int(np.sum(np.round(mat[:, col_idx["treedepth__"]]) >= eff_max_depth))
            phase_costs["max_treedepth_hits"] = td_hits
            phase_costs["max_treedepth_pct"] = round(100.0 * td_hits / len(mat), 4)
        if "n_leapfrog__" in col_idx:
            if n_warm > 0:
                phase_costs.update(warmup_evals=warmup_evals, sampling_evals=total_leapfrog_evals - warmup_evals)
            else:
                # `save_warmup=0` omits warmup rows from CSV so CmdStan's timed wall-clock is not
                # penalized by warmup CSV I/O; keep warmup_evals unmeasured (None) instead of 0.
                phase_costs["sampling_evals"] = total_leapfrog_evals
        # Sequential chains add. Concurrent chains use the longest elapsed phase as a proxy.
        for phase, values in elapsed.items():
            if len(values) == parsed_files:
                phase_costs[phase + "_seconds"] = sum(values) if serial_chains else max(values)
    return draws, lp, divergences, total_leapfrog_evals


def run_cmdstan_baseline(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | None = None,
    param_names: Sequence[str] | None = None,
    run_id: int = 0,
    method_id: str | None = None,
    chains: int = 4,
    warmup: int | None = 500,
    samples: int | None = 500,
    seed: int = 1,
    timing_policy: TimingPolicy = "cold",
    cpu_cores_pinned: int = 1,
    metric: str = "diag_e",
    adapt_delta: float | None = None,
    max_treedepth: int | None = None,
    init_radius: float | None = None,
    save_warmup: bool = False,
    cmdstan_path: str | Path | None = None,
    prebuilt_binary: str | Path | None = None,
    timeout_seconds: float = 300.0,
    cpu_affinity: Sequence[int] | None = None,
    use_tuned_tree: bool = True,
) -> tuple[RunSubmission, CmdStanRunMetrics]:
    """Run CmdStan HMC-NUTS as a whitebox CPU baseline (`cpu-1` or `cpu-N` with `STAN_THREADS=true`).

    Parent wall-clock timer starts immediately before subprocess launch for `timing_policy="cold"`.
    Defaults to `save_warmup=False` (`save_warmup=0`) so timed runs do not pay warmup CSV I/O
    overhead; CmdStan still emits `# Elapsed Time` comments for both warmup and sampling phases.
    """
    if metric not in {"diag_e", "dense_e"}:
        raise ValueError(f"metric must be 'diag_e' or 'dense_e', got {metric!r}")
    hw_profile = "cpu-1" if cpu_cores_pinned == 1 else f"cpu-N"
    resolved_method = method_id or f"cmdstan_nuts_{metric}_{timing_policy}"
    ver, sha = cmdstan_version_and_sha(cmdstan_path)
    stan_threads = cpu_cores_pinned > 1
    protocol = BaselineProtocolMetadata(
        adapter="cmdstan",
        access_contract="whitebox",
        timing_policy=timing_policy,
        package_version=ver,
        git_sha=sha,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        parent_clock_used=True,
        extra=(
            ("stan_threads", "true" if stan_threads else "false"),
            ("metric", metric),
            ("adapt_delta", "default(0.8)" if adapt_delta is None else f"{float(adapt_delta):g}"),
            ("max_treedepth", "default(10)" if max_treedepth is None else str(int(max_treedepth))),
            ("init_radius", "default(2)" if init_radius is None else f"{float(init_radius):g}"),
            ("save_warmup", "1" if save_warmup else "0"),
            ("stanc_flags", " ".join(STANC_ARGS) if use_tuned_tree else "stock"),
            ("cxx_optim", f"-O{CXX_OPTIM_LEVEL} {CXX_OPTIM_FLAGS}" if use_tuned_tree else "stock"),
        ),
    )

    root = discover_cmdstan_path(cmdstan_path)
    if root is None and prebuilt_binary is None:
        raise CmdStanUnavailableError(
            "CmdStan not found; install an official release (`install_cmdstan`) or set `$CMDSTAN`."
        )

    env = os.environ.copy()
    env.update(cpu_pin_env(cpu_cores_pinned, stan_threads=stan_threads))
    # CmdStan parallelizes chains via TBB (`num_threads` / `STAN_NUM_THREADS`); keep nested
    # BLAS/OpenMP single-threaded to match peer-cell / stanli and prevent N x N oversubscription.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"

    t_parent_0 = time.perf_counter()
    compile_s = 0.0
    sample_s = 0.0
    try:
        with tempfile.TemporaryDirectory(prefix="apin_cmdstan_") as tmp:
            tmp_dir = Path(tmp)
            if prebuilt_binary is not None and timing_policy == "warm":
                exe_path = Path(prebuilt_binary).resolve()
            else:
                assert root is not None
                build_root = tuned_tree(root) if use_tuned_tree else root
                stan_src = Path(stan_file).resolve()
                local_stan = tmp_dir / stan_src.name
                local_stan.write_bytes(stan_src.read_bytes())
                exe_path = local_stan.with_suffix("")
                t_c0 = time.perf_counter()
                make_cmd = ["make", "-C", str(build_root), str(exe_path)]
                if stan_threads:
                    make_cmd.append("STAN_THREADS=true")
                res_build = run_process_group(
                    make_cmd,
                    env=env,
                    timeout=timeout_seconds,
                )
                compile_s = time.perf_counter() - t_c0
                if res_build.returncode != 0 or not exe_path.is_file():
                    raise RuntimeError(f"CmdStan build failed: {res_build.stderr[-800:]}")

            t_s0 = time.perf_counter()
            out_prefix = tmp_dir / "draws.csv"
            run_cmd = [
                str(exe_path),
                "sample",
                f"num_chains={int(chains)}",
                *( [f"num_warmup={int(warmup)}"] if warmup is not None else [] ),
                *( [f"num_samples={int(samples)}"] if samples is not None else [] ),
                "save_warmup=1" if save_warmup else "save_warmup=0",
                "algorithm=hmc",
                "engine=nuts",
                *( [f"max_depth={int(max_treedepth)}"] if max_treedepth is not None else [] ),
                f"metric={metric}",
                "adapt",
                "engaged=1",
                *( [f"delta={float(adapt_delta)}"] if adapt_delta is not None else [] ),
                "random",
                f"seed={int(seed)}",
                "output",
                f"file={out_prefix}",
            ]
            if init_radius is not None:
                run_cmd.append(f"init={float(init_radius):g}")
            if stan_threads:
                run_cmd.append(f"num_threads={int(cpu_cores_pinned)}")
            if data_file is not None:
                run_cmd.extend(["data", f"file={Path(data_file).resolve()}"])

            launch_cmd = run_cmd
            if cpu_affinity:
                taskset = shutil.which("taskset")
                if taskset:
                    cpu_csv = ",".join(str(int(c)) for c in cpu_affinity)
                    launch_cmd = [taskset, "-c", cpu_csv, *run_cmd]

            res_run = run_process_group(
                launch_cmd,
                env=env,
                timeout=timeout_seconds,
            )
            sample_s = time.perf_counter() - t_s0
            run_rss_mb = valid_rss_mb(getattr(res_run, "max_rss_mb", None))
            if res_run.returncode != 0:
                raise RuntimeError(f"CmdStan sample failed: {res_run.stderr[-800:]}")

            eff_warmup = 1000 if warmup is None else int(warmup)
            eff_samples = 1000 if samples is None else int(samples)
            csv_files = sorted(tmp_dir.glob("draws*.csv"))
            phase_costs = {}
            draws, lp, divergences, total_leapfrog_evals = _parse_cmdstan_csv(
                csv_files,
                param_names=param_names,
                warmup_rows_per_file=eff_warmup if save_warmup else 0,
                phase_costs=phase_costs,
                serial_chains=cpu_cores_pinned == 1,
                expected_chains=int(chains),
                expected_samples_per_file=eff_samples,
                max_treedepth=max_treedepth,
            )
            total_s = time.perf_counter() - t_parent_0
            # Warm wall covers the CmdStan process, CSV output included. Our Python CSV parser is not
            # CmdStan's cost: it took up to half of the recorded wall on small models.
            wall_s = total_s if timing_policy == "cold" else sample_s

            # When save_warmup=False (`save_warmup=0`), CSV n_leapfrog__ covers post-warmup sampling
            # only; never write sampling-only counts into total `oracle_counts` / `total_evals`
            # (which would inflate apparent ESS/1k evals relative to peers counting warmup+sampling).
            evals_scope = "warmup_and_sampling" if save_warmup else "sampling_only"
            total_evals: int | None = total_leapfrog_evals if save_warmup else None
            sampling_lf_evals: int | None = (
                phase_costs.get("sampling_evals")
                if save_warmup
                else total_leapfrog_evals
            )
            sub = RunSubmission(
                case_id=case_id,
                method_id=resolved_method,
                run_id=int(run_id),
                wall_seconds=float(wall_s),
                status="ok",
                draws=draws,
                log_weights=None,
                lp=lp,
                oracle_counts={"log_density_gradient": total_evals} if total_evals is not None else None,
                max_rss_mb=run_rss_mb,
            )
            metrics = CmdStanRunMetrics(
                case_id=case_id,
                compile_seconds=float(compile_s),
                sample_seconds=float(sample_s),
                total_seconds=float(total_s),
                n_chains=int(chains),
                n_draws=int(draws.shape[0]),
                divergences=divergences,
                protocol=protocol,
                total_evals=total_evals,
                sampling_leapfrog_evals=sampling_lf_evals,
                evals_scope=evals_scope,
                max_rss_mb=run_rss_mb,
                **phase_costs,
            )
            return sub, metrics
    except subprocess.TimeoutExpired as exc:
        total_s = time.perf_counter() - t_parent_0
        timeout_rss = valid_rss_mb(getattr(exc, "max_rss_mb", None))
        return (
            RunSubmission(
                case_id=case_id,
                method_id=resolved_method,
                run_id=int(run_id),
                wall_seconds=float(total_s),
                status="timeout",
                error=f"CmdStan timed out after {timeout_seconds}s",
                max_rss_mb=timeout_rss,
            ),
            CmdStanRunMetrics(
                case_id=case_id,
                compile_seconds=float(compile_s),
                sample_seconds=float(sample_s),
                total_seconds=float(total_s),
                n_chains=int(chains),
                n_draws=0,
                divergences=None,
                protocol=protocol,
                max_rss_mb=timeout_rss,
            ),
        )
    except Exception as exc:
        total_s = time.perf_counter() - t_parent_0
        return (
            RunSubmission(
                case_id=case_id,
                method_id=resolved_method,
                run_id=int(run_id),
                wall_seconds=float(total_s),
                status="crash",
                error=f"{type(exc).__name__}: {exc}",
            ),
            CmdStanRunMetrics(
                case_id=case_id,
                compile_seconds=float(compile_s),
                sample_seconds=float(sample_s),
                total_seconds=float(total_s),
                n_chains=int(chains),
                n_draws=0,
                divergences=None,
                protocol=protocol,
            ),
        )


__all__ = [
    "CmdStanRunMetrics",
    "CmdStanUnavailableError",
    "cmdstan_version_and_sha",
    "discover_cmdstan_path",
    "is_cmdstan_available",
    "run_cmdstan_baseline",
]
