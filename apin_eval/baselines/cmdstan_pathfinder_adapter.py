"""CmdStan multi-path Pathfinder peer adapter (`method=pathfinder num_paths=8`).

Compiles the bundle's `model.stan` with CmdStan (`make`), runs
`<exe> pathfinder num_paths=8 ... data file=<data.json> output file=<csv>`, and returns the
PSIS-resampled Pathfinder draws as one equal-weight run. The parent clock starts before the
compile for `timing_policy="cold"`.
"""

from __future__ import annotations

import csv
import io
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..contracts import RunSubmission
from ..rusage import valid_rss_mb
from ..stan_toolchain import CXX_OPTIM_FLAGS, CXX_OPTIM_LEVEL, STANC_ARGS, tuned_tree
from . import BaselineProtocolMetadata, TimingPolicy, cpu_pin_env
from .cmdstan import CmdStanUnavailableError, cmdstan_version_and_sha, discover_cmdstan_path, run_process_group

PATHFINDER_NUM_PATHS = 8
_SKIP_COLUMNS = frozenset({"lp_approx__", "lp__", "path__"})


@dataclass(frozen=True)
class PathfinderRunMetrics:
    case_id: str
    compile_seconds: float
    pathfinder_seconds: float
    total_seconds: float
    num_paths: int
    n_draws: int
    protocol: BaselineProtocolMetadata
    max_rss_mb: float | None = None


def parse_pathfinder_csv(text: str, param_names: Sequence[str] | None = None) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """Parse a CmdStan Pathfinder CSV: `(draws, names, lp__ or None)`; comment lines are skipped."""
    body = "\n".join(line for line in text.splitlines() if line and not line.startswith("#"))
    rows = list(csv.reader(io.StringIO(body)))
    if not rows:
        raise ValueError("pathfinder CSV has no header")
    header = [h.strip() for h in rows[0]]
    data = np.array([[float(v) for v in r] for r in rows[1:] if r], dtype=np.float64)
    if data.size == 0:
        raise ValueError("pathfinder CSV has no draws")
    if param_names is not None:
        idx = [header.index(n) for n in param_names]
    else:
        idx = [i for i, h in enumerate(header) if h not in _SKIP_COLUMNS]
    lp = data[:, header.index("lp__")] if "lp__" in header else None
    return data[:, idx], [header[i] for i in idx], lp


def run_cmdstan_pathfinder(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | None = None,
    param_names: Sequence[str] | None = None,
    run_id: int = 0,
    method_id: str = "cmdstan_pathfinder8",
    num_paths: int | None = PATHFINDER_NUM_PATHS,
    num_draws: int | None = 1000,
    seed: int = 1,
    timing_policy: TimingPolicy = "cold",
    cpu_cores_pinned: int = 1,
    cmdstan_path: str | Path | None = None,
    prebuilt_binary: str | Path | None = None,
    timeout_seconds: float = 300.0,
    use_tuned_tree: bool = True,
) -> tuple[RunSubmission, PathfinderRunMetrics]:
    """Run CmdStan multi-path Pathfinder as a whitebox peer."""
    ver, sha = cmdstan_version_and_sha(cmdstan_path)
    protocol = BaselineProtocolMetadata(
        adapter="cmdstan_pathfinder",
        access_contract="whitebox",
        timing_policy=timing_policy,
        package_version=ver,
        git_sha=sha,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile="cpu-1" if cpu_cores_pinned == 1 else "cpu-N",
        parent_clock_used=True,
        extra=(
            ("num_paths", "default" if num_paths is None else str(int(num_paths))),
            ("stanc_flags", " ".join(STANC_ARGS) if use_tuned_tree else "stock"),
            ("cxx_optim", f"-O{CXX_OPTIM_LEVEL} {CXX_OPTIM_FLAGS}" if use_tuned_tree else "stock"),
        ),
    )
    root = discover_cmdstan_path(cmdstan_path)
    if root is None and prebuilt_binary is None:
        raise CmdStanUnavailableError("CmdStan not found; install an official release (`install_cmdstan`) or set `$CMDSTAN`.")
    env = os.environ.copy()
    env.update(cpu_pin_env(cpu_cores_pinned, stan_threads=cpu_cores_pinned > 1))
    t0 = time.perf_counter()
    compile_s = 0.0
    run_s = 0.0
    try:
        with tempfile.TemporaryDirectory(prefix="apin_pathfinder_") as tmp:
            tdir = Path(tmp)
            if prebuilt_binary is not None:
                exe = Path(prebuilt_binary).resolve()
            else:
                assert root is not None
                build_root = tuned_tree(root) if use_tuned_tree else root
                src = Path(stan_file).resolve()
                local = tdir / src.name
                local.write_bytes(src.read_bytes())
                exe = local.with_suffix("")
                tc = time.perf_counter()
                cmd = ["make", "-C", str(build_root), str(exe)]
                if cpu_cores_pinned > 1:
                    cmd.append("STAN_THREADS=true")
                build = run_process_group(cmd, env=env, timeout=timeout_seconds)
                compile_s = time.perf_counter() - tc
                if build.returncode != 0 or not exe.is_file():
                    raise RuntimeError(f"CmdStan build failed: {build.stderr[-800:]}")
            out = tdir / "pathfinder.csv"
            run_cmd = [
                str(exe),
                "pathfinder",
                *( [f"num_paths={int(num_paths)}"] if num_paths is not None else [] ),
                *( [f"num_psis_draws={int(num_draws)}"] if num_draws is not None else [] ),
                "random",
                f"seed={int(seed)}",
                "output",
                f"file={out}",
            ]
            if cpu_cores_pinned > 1:
                run_cmd.append(f"num_threads={int(cpu_cores_pinned)}")
            if data_file is not None:
                run_cmd.extend(["data", f"file={Path(data_file).resolve()}"])
            tr = time.perf_counter()
            res = run_process_group(run_cmd, env=env, timeout=timeout_seconds)
            run_s = time.perf_counter() - tr
            run_rss_mb = valid_rss_mb(getattr(res, "max_rss_mb", None))
            if res.returncode != 0:
                raise RuntimeError(f"CmdStan pathfinder failed: {res.stderr[-800:]}")
            draws, _, lp = parse_pathfinder_csv(out.read_text(encoding="utf-8"), param_names)
        total = time.perf_counter() - t0
        wall = total if timing_policy == "cold" else run_s
        sub = RunSubmission(case_id, method_id, int(run_id), float(wall), "ok", draws=draws, lp=lp, max_rss_mb=run_rss_mb)
        eff_paths = 4 if num_paths is None else int(num_paths)
        return sub, PathfinderRunMetrics(case_id, compile_s, run_s, total, eff_paths, int(draws.shape[0]), protocol, max_rss_mb=run_rss_mb)
    except subprocess.TimeoutExpired as exc:
        total = time.perf_counter() - t0
        timeout_rss = valid_rss_mb(getattr(exc, "max_rss_mb", None))
        eff_paths = 4 if num_paths is None else int(num_paths)
        sub = RunSubmission(
            case_id,
            method_id,
            int(run_id),
            float(total),
            "timeout",
            error=f"pathfinder timed out after {timeout_seconds}s",
            max_rss_mb=timeout_rss,
        )
        return sub, PathfinderRunMetrics(
            case_id, compile_s, run_s, total, eff_paths, 0, protocol, max_rss_mb=timeout_rss
        )
    except Exception as exc:
        total = time.perf_counter() - t0
        eff_paths = 4 if num_paths is None else int(num_paths)
        sub = RunSubmission(case_id, method_id, int(run_id), float(total), "crash", error=f"{type(exc).__name__}: {exc}")
        return sub, PathfinderRunMetrics(case_id, compile_s, run_s, total, eff_paths, 0, protocol)


__all__ = ["PATHFINDER_NUM_PATHS", "PathfinderRunMetrics", "parse_pathfinder_csv", "run_cmdstan_pathfinder"]
