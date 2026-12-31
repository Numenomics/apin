"""Metered C-ABI `numenomics` peer: `numenomics-worker --bridgestan-so libapin_meter.so` in a subprocess.

The worker `dlopen`s `libapin_meter.so` as its BridgeStan model library. The meter forwards
every call to the real model `.so` named by `APIN_METER_REAL_SO` and refuses evaluations past
`APIN_METER_MAX_EVALS`, so the hard evaluation budget is enforced outside the engine, exactly as
for nutpie and walnutpie.

Counting. The worker runs in a child process and receives a per-run `APIN_METER_COUNTS_FILE`.
`libapin_meter.so` atomically flushes ground-truth counters (`log_density_calls`,
`log_density_grad_calls`, `hvp_calls`, `hessian_calls`, `grad_equiv_evals`, `total_evals`,
`budget_rejects`) on model destruction and process exit. When that ledger is present,
`evals` uses the meter's ground-truth count (`evals_source = "apin_meter"`), and
`worker_reported_evals` + `meter_evals_diff` are recorded alongside it. If the meter library
is not loaded (e.g., a fake worker in unit tests), counting falls back cleanly to the worker's
`SotaDiagnostics.total_evals` (`evals_source = "worker_diagnostics"`).

Timing. The real model `.so` is compiled once per bundle before the clock starts (pass `real_so`,
or let `compile_real_model` run and report it as `compile_seconds`). `wall_seconds` covers only
the worker subprocess, the same boundary the orchestrator gives nutpie/walnutpie (prebuilt
`real_so`) and CmdStan (prebuilt binary, `timing_policy="warm"`).

Threads. `threads == 1` is `cpu-1`: the worker runs its chains serially (`--threads 1`) on one
pinned core. `threads = N > 1` is `cpu-N`: a Rayon pool of N threads on N pinned cores.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from ..rusage import run_with_rusage, valid_rss_mb
from ._meter import compile_real_model, default_meter_path

_ORIG_SUBPROCESS_RUN = subprocess.run

DIAGNOSTIC_SUMMARY_FIELDS: tuple[str, ...] = (
    "cascade_version",
    "output_contract",
    "access_contract",
    "evals_source",
    "worker_reported_evals",
    "meter_evals_diff",
    "kernel",
    "whitebox_active",
    "whitebox_source_ppl",
    "whitebox_lift_level",
    "whitebox_affine_peeled",
    "whitebox_funnel_edges",
    "whitebox_schur_eliminated",
    "whitebox_schur_hvp_colors",
    "whitebox_has_log_sum_exp",
    "whitebox_hoisted_linear_predictors",
    "compiled_density_active",
    "oracle_evals",
    "cgtt_rank",
    "cgtt_attempted",
    "cgtt_declined_at_stage0",
    "cgtt_grad_evals",
    "harmonic_rank",
    "n_basins",
    "n_basins_effective",
    "n_pruned_traps",
    "n_warmup_rescues",
    "constant_hessian",
    "funnel_children",
    "funnel_two_parent_children",
    "subspace_funnel_active",
    "n_basin_explorers",
    "metric_dense",
    "metric_rank",
    "metric_num_blocks",
    "walnuts_active",
    "walnuts_max_halvings",
    "n_walnuts_reversibility_rejects",
    "heavy_tailed",
    "thin",
    "step_size",
    "symmetry_ln_order",
    "symmetry_evals",
    "symmetry_spread",
    "symmetry_rhat",
    "n_divergent",
    "scout_evals",
    "warmup_seconds",
    "kernel_warmup_seconds",
    "sampling_seconds",
    "warmup_evals",
    "kernel_warmup_evals",
    "sampling_evals",
    "total_evals",
    "max_evals",
    "total_seconds",
    "regime",
    "optimize_level",
    "reduced_dim",
    "original_dim",
    "constrained_dim",
    "passes_fired",
    "certificates_verified",
    "model_hash",
    "n_faults",
    "compile_s",
    "reconstruct_s",
    "log_z",
    "log_z_se",
    "normalization_provenance",
    "coordinate_space",
    "compile_seconds_scope",
    "jax_device_count",
    "jax_execution_mode",
    "jax_pmap_fallback",
    "tempering_mode",
    "single_final_wall_s",
    "single_final_sample_wall_s",
    "cumulative_setup_s",
    "cumulative_wall_s",
    "n_attempts",
    "retry_history",
)
THREAD_ENV_VARS: tuple[str, ...] = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class NumenomicsUnavailableError(RuntimeError):
    """`numenomics-worker` or `libapin_meter.so` is not built."""


def compact_diagnostics(diag: Any) -> dict[str, Any] | None:
    """The Stage-A routing fields of a `SotaDiagnostics` document (small enough for every row)."""
    if not isinstance(diag, dict):
        return None
    out = {k: diag[k] for k in DIAGNOSTIC_SUMMARY_FIELDS if k in diag}
    notes = diag.get("notes")
    if isinstance(notes, list) and notes:
        out["notes"] = [str(n)[:120] for n in notes[:4]]
    return out


_WORKER_CPU_AFFINITY_CACHE: dict[tuple[str, int, int], bool] = {}


def _parse_cpu_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"invalid cpu range: {part!r}")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out


def pinned_cpus(
    threads: int,
    *,
    first_cpu: int | None = None,
    allowed: Sequence[int] | None = None,
    sys_cpu: Path | str = "/sys/devices/system/cpu",
) -> list[int]:
    """Select `threads` CPUs from the allowed set, preferring distinct physical cores first.

    Reads Linux sysfs `thread_siblings_list` (under `sys_cpu`) so multi-thread runs map onto
    one logical CPU per physical core before filling SMT sibling threads. Falls back cleanly
    to sorted allowed CPUs when sysfs topology is unavailable.
    """
    if allowed is not None:
        pool = sorted({int(c) for c in allowed})
    elif hasattr(os, "sched_getaffinity"):
        pool = sorted(os.sched_getaffinity(0))
    else:
        pool = list(range(os.cpu_count() or 1))
    if not pool:
        return []
    need = max(1, min(int(threads), len(pool)))

    root = Path(sys_cpu)
    allowed_set = set(pool)
    seen: set[int] = set()
    cores: list[list[int]] = []
    for cpu in pool:
        if cpu in seen:
            continue
        sib: list[int] = [cpu]
        topo_file = root / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        try:
            if topo_file.is_file():
                parsed = _parse_cpu_list(topo_file.read_text(encoding="utf-8"))
                filtered = [c for c in parsed if c in allowed_set and c not in seen]
                if filtered:
                    sib = sorted({cpu, *filtered})
        except (OSError, ValueError):
            sib = [cpu]
        seen.update(sib)
        cores.append(sib)

    if first_cpu is not None and first_cpu in allowed_set:
        for idx, core in enumerate(cores):
            if first_cpu in core:
                pos = core.index(first_cpu)
                rotated_core = core[pos:] + core[:pos]
                cores = [rotated_core, *cores[idx + 1 :], *cores[:idx]]
                break

    ordered: list[int] = []
    max_width = max(len(core) for core in cores)
    for slot in range(max_width):
        for core in cores:
            if slot < len(core):
                ordered.append(core[slot])
    return ordered[:need]


def _worker_supports_cpu_affinity(worker: Path) -> bool:
    """Return True if `worker --help` advertises `--cpu-affinity` (cached by path/mtime/size)."""
    try:
        st = worker.stat()
        key = (str(worker), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return False
    cached = _WORKER_CPU_AFFINITY_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [str(worker), "--help"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        supported = "--cpu-affinity" in f"{proc.stdout or ''}\n{proc.stderr or ''}"
    except (OSError, subprocess.SubprocessError):
        supported = False
    _WORKER_CPU_AFFINITY_CACHE[key] = supported
    return supported


def _prepare_pinned_command(
    cmd: Sequence[str],
    *,
    worker: Path,
    cpus: Sequence[int],
) -> tuple[list[str], Callable[[], None] | None]:
    """Attach CPU affinity pinning to `cmd` while avoiding `preexec_fn` whenever possible.

    Priority:
    1. Worker-native `--cpu-affinity <csv>` (no wrapper process, allows `posix_spawn`).
    2. Linux `taskset -c <csv>` wrapper (allows `posix_spawn`, avoids Python `fork()`).
    3. `preexec_fn` calling `os.sched_setaffinity` (last-resort fallback).
    """
    launch_cmd = list(cmd)
    if not cpus:
        return launch_cmd, None
    cpu_csv = ",".join(str(int(c)) for c in cpus)
    if _worker_supports_cpu_affinity(worker):
        return [*launch_cmd, "--cpu-affinity", cpu_csv], None
    if sys.platform.startswith("linux"):
        taskset = shutil.which("taskset")
        if taskset:
            return [taskset, "-c", cpu_csv, *launch_cmd], None
    if hasattr(os, "sched_setaffinity"):
        cpu_set = {int(c) for c in cpus}

        def _pin() -> None:
            os.sched_setaffinity(0, cpu_set)

        return launch_cmd, _pin
    return launch_cmd, None


def _read_meter_counts_ledger(path: Path) -> dict[str, int] | None:
    """Read ground-truth JSON counter ledger written by `libapin_meter.so` if present and valid."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    if "grad_equiv_evals" not in raw and "total_evals" not in raw and "log_density_grad_calls" not in raw:
        return None
    out: dict[str, int] = {}
    for key in (
        "log_density_calls",
        "log_density_grad_calls",
        "hvp_calls",
        "hessian_calls",
        "hessian_grad_equiv",
        "grad_equiv_evals",
        "total_evals",
        "budget_rejects",
        "nan_inf_rejects",
    ):
        val = raw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            out[key] = max(0, int(val))
    return out


def _resolve_eval_accounting(
    diag: dict[str, Any] | None,
    meter_ledger: dict[str, int] | None,
    access_contract: str,
) -> tuple[int, str, int, int | None, dict[str, Any], dict[str, Any]]:
    """Combine worker diagnostics with ground-truth `libapin_meter.so` counts ledger."""
    worker_evals = int((diag or {}).get("total_evals", 0) or 0)
    compiled_active = bool((diag or {}).get("compiled_density_active", False))
    oracle_evals = int((diag or {}).get("oracle_evals", 0) or 0)
    extra_top: dict[str, Any] = {
        "access_contract": access_contract,
        "worker_reported_evals": worker_evals,
    }
    if meter_ledger is not None:
        ld_calls = int(meter_ledger.get("log_density_calls", 0))
        grad_equiv = int(meter_ledger.get("grad_equiv_evals", meter_ledger.get("log_density_grad_calls", 0)))
        meter_total = int(meter_ledger.get("total_evals", ld_calls + grad_equiv))
        if (compiled_active or (oracle_evals > 0 and worker_evals > oracle_evals)) and worker_evals > meter_total:
            evals_source = "compiled_density+apin_meter"
            total_evals = worker_evals
            meter_diff: int | None = meter_total - oracle_evals
        else:
            evals_source = "apin_meter"
            total_evals = meter_total
            meter_diff = meter_total - worker_evals
        extra_top["evals_source"] = evals_source
        extra_top["meter_evals_diff"] = meter_diff
        extra_top["grad_evals"] = grad_equiv
        extra_top["density_evals"] = ld_calls
        if meter_ledger.get("hvp_calls", 0) > 0:
            extra_top["hvp_evals"] = int(meter_ledger["hvp_calls"])
        if meter_ledger.get("hessian_calls", 0) > 0:
            extra_top["hessian_evals"] = int(meter_ledger["hessian_calls"])
        if "budget_rejects" in meter_ledger:
            extra_top["meter_budget_rejects"] = int(meter_ledger["budget_rejects"])
    else:
        evals_source = "worker_diagnostics"
        total_evals = worker_evals
        meter_diff = None
        extra_top["evals_source"] = evals_source
        extra_top["meter_evals_diff"] = None

    merged_diag: dict[str, Any] = dict(diag or {})
    merged_diag["access_contract"] = access_contract
    merged_diag["evals_source"] = evals_source
    merged_diag["worker_reported_evals"] = worker_evals
    if meter_diff is not None:
        merged_diag["meter_evals_diff"] = meter_diff
    compact = compact_diagnostics(merged_diag) or {}
    return total_evals, evals_source, worker_evals, meter_diff, extra_top, compact


def _row(status: str, wall: float, compile_s: float, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": status,
        "draws": None,
        "log_weights": None,
        "wall_seconds": float(wall),
        "compile_seconds": float(compile_s),
        "evals": 0,
        "evals_source": "worker_diagnostics",
        "worker_reported_evals": 0,
        "meter_evals_diff": None,
        "access_contract": "blackbox",
        "abstain": False,
        "abstain_reason": None,
        "diagnostics": None,
        "error": None,
    }
    base.update(kw)
    return base


def run_numenomics_metered_stan(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path,
    worker_binary: str | Path,
    meter_so: str | Path | None = None,
    real_so: str | Path | None = None,
    max_evals: int = 1_000_000,
    max_seconds: float = 60.0,
    n_chains: int = 4,
    draws_per_chain: int = 250,
    seed: int = 1,
    threads: int = 1,
    worker_cpu: int | None = None,
    config_file: str | Path | None = None,
    bridgestan_module: Any | None = None,
    whitebox: bool | None = None,
    dim: int | None = None,
) -> dict[str, Any]:
    """Run `numenomics-worker` on one bundle through the meter; return an orchestrator raw row.

    Draws are `(C, N, D)` in unconstrained Stan coordinates. The worker sees only
    the model and data, never the case ID used here to decode its result.
    """
    from harness.models import ALL_PDB_DIMENSIONS
    worker = Path(worker_binary).expanduser().resolve()
    meter = Path(meter_so or default_meter_path()).resolve()
    if not worker.is_file():
        raise NumenomicsUnavailableError(f"{worker} not found; build it with `cargo build --release -p numenomics-engine --bin numenomics-worker`")
    if not meter.is_file():
        raise NumenomicsUnavailableError(f"{meter} not found; build it with `cargo build --release -p apin-meter`")
    data_path = Path(data_file).resolve()
    if dim is not None:
        resolved_dim = int(dim)
        if resolved_dim < 1:
            raise ValueError(f"{case_id}: explicit dim must be >= 1, got {dim!r}")
    else:
        pdb_dim = ALL_PDB_DIMENSIONS.get(case_id)
        if pdb_dim is not None:
            resolved_dim = int(pdb_dim)
        else:
            data_doc = json.loads(data_path.read_text(encoding="utf-8"))
            if not isinstance(data_doc, dict) or "D" not in data_doc:
                raise ValueError(
                    f"{case_id}: unconstrained dim unknown (not in ALL_PDB_DIMENSIONS and "
                    f"{data_path.name} has no 'D' field; pass explicit dim=)"
                )
            resolved_dim = int(data_doc["D"])
    dim = resolved_dim
    n_chains = max(1, int(n_chains))
    draws_per_chain = max(2, int(draws_per_chain))
    threads = max(1, int(threads))

    compile_s = 0.0
    if real_so is None:
        t_c = time.perf_counter()
        real = compile_real_model(stan_file, bridgestan_module)
        compile_s = time.perf_counter() - t_c
    else:
        real = Path(real_so).resolve()

    env = os.environ.copy()
    env["APIN_METER_REAL_SO"] = str(real)
    env["APIN_METER_MAX_EVALS"] = str(int(max_evals))
    for k in THREAD_ENV_VARS:
        env[k] = str(threads)
    cpus = pinned_cpus(threads, first_cpu=worker_cpu)

    stan_path = Path(stan_file).resolve()
    if whitebox is None:
        want_whitebox = env.get("NUMENOMICS_V06_WHITEBOX", "1").strip() != "0"
    else:
        want_whitebox = bool(whitebox)
    whitebox_enabled = want_whitebox and stan_path.is_file()
    access_contract = "whitebox" if whitebox_enabled else "blackbox"
    env["NUMENOMICS_V06_WHITEBOX"] = "1" if whitebox_enabled else "0"

    with tempfile.TemporaryDirectory(prefix="apin-numenomics-") as td:
        out_bin = Path(td) / "approx_v2.bin"
        counts_file = Path(td) / "meter_counts.json"
        env["APIN_METER_COUNTS_FILE"] = str(counts_file)
        cmd = [
            str(worker),
            "--bridgestan-so", str(meter),
            "--data", str(data_path),
            "--max-draws", str(draws_per_chain),
            "--max-evals", str(int(max_evals)),
            "--max-seconds", f"{float(max_seconds):g}",
            "--seed", str(int(seed)),
            "--n-chains", str(n_chains),
            "--threads", str(threads),
            "--out", str(out_bin),
        ]
        if whitebox_enabled:
            cmd += ["--stan-file", str(stan_path)]
        if config_file is not None:
            cmd += ["--config", str(Path(config_file).resolve())]
        eff_timeout = (
            float(max_seconds) * 2.0 + 30.0
            if (float(max_seconds) > 0.0 and math.isfinite(float(max_seconds)))
            else None
        )
        launch_cmd, preexec_fn = _prepare_pinned_command(cmd, worker=worker, cpus=cpus)
        run_kwargs: dict[str, Any] = {
            "env": env,
            "capture_output": True,
            "text": True,
            "timeout": eff_timeout,
            "check": False,
        }
        if preexec_fn is not None:
            run_kwargs["preexec_fn"] = preexec_fn
        t0 = time.perf_counter()
        try:
            if subprocess.run is _ORIG_SUBPROCESS_RUN:
                proc = run_with_rusage(
                    launch_cmd,
                    env=env,
                    timeout=eff_timeout,
                    start_new_session=True,
                    preexec_fn=preexec_fn,
                )
            else:
                proc = subprocess.run(launch_cmd, **run_kwargs)
        except subprocess.TimeoutExpired as exc:
            timeout_rss = valid_rss_mb(getattr(exc, "max_rss_mb", None))
            meter_ledger = _read_meter_counts_ledger(counts_file)
            evals, _, _, _, extra_top, compact = _resolve_eval_accounting(None, meter_ledger, access_contract)
            return _row(
                "timeout",
                time.perf_counter() - t0,
                compile_s,
                evals=evals,
                diagnostics=compact,
                error=f"worker exceeded the hard timeout: {exc}"[:500],
                **({"max_rss_mb": timeout_rss} if timeout_rss is not None else {}),
                **extra_top,
            )
        wall = time.perf_counter() - t0
        run_rss_mb = valid_rss_mb(getattr(proc, "max_rss_mb", None))

        meter_ledger = _read_meter_counts_ledger(counts_file)
        sidecar = Path(f"{out_bin}.json")
        diag: dict[str, Any] | None = None
        if sidecar.is_file():
            try:
                diag = json.loads(sidecar.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                diag = None
        evals, _, _, _, extra_top, compact = _resolve_eval_accounting(diag, meter_ledger, access_contract)
        if proc.returncode != 0 or not out_bin.is_file():
            err = (proc.stderr or proc.stdout or f"worker exited with {proc.returncode}")[-800:]
            return _row("crash", wall, compile_s, evals=evals, diagnostics=compact, error=err, **extra_top)

        from harness.v2_ipc import ProtocolError, decode_approx_v2_result

        try:
            res = decode_approx_v2_result(out_bin.read_bytes(), dim, n_chains * draws_per_chain)
        except ProtocolError as exc:
            return _row("crash", wall, compile_s, evals=evals, diagnostics=compact, error=f"ProtocolError: {exc}"[:500], **extra_top)
        # Some worker versions only attach diagnostics to the IPC result.
        if res.diagnostics_json:
            try:
                embedded = json.loads(res.diagnostics_json)
            except (json.JSONDecodeError, TypeError, ValueError):
                embedded = None
            if isinstance(embedded, dict):
                diag = {**embedded, **(diag or {})}
                evals, _, _, _, extra_top, compact = _resolve_eval_accounting(diag, meter_ledger, access_contract)
        if res.abstained:
            return _row(
                "abstain",
                wall,
                compile_s,
                evals=evals,
                diagnostics=compact,
                abstain=True,
                abstain_reason=res.abstain_reason,
                **extra_top,
            )
        return _row(
            "ok",
            wall,
            compile_s,
            total_seconds=float(compile_s + wall),
            **{k: diag[k] for k in ("warmup_seconds", "sampling_seconds", "warmup_evals", "sampling_evals")
               if diag and diag.get(k) is not None},
            **({"max_rss_mb": run_rss_mb} if run_rss_mb is not None else {}),
            draws=res.draws,
            log_weights=res.log_weights,
            evals=evals,
            diagnostics=compact,
            n_chains=int(res.n_chains),
            draws_per_chain=int(res.draws_per_chain),
            **extra_top,
        )


def _is_clean_stan_import_refusal(returncode: int, stderr: str | None) -> bool:
    """Return True iff the worker exited cleanly (rc=1) with an explicit unsupported-construct refusal.

    Importer compile/lowering/parse bugs (`StanImportError::Compile` / `Parse`) must NOT
    be masked as `unsupported`; only `unsupported Stan construct` refusals qualify.
    """
    if int(returncode) != 1 or not stderr:
        return False
    lines = stderr.lstrip().splitlines()
    first_line = lines[0].strip() if lines else ""
    return first_line.startswith(
        (
            "stan-import failed: unsupported Stan construct",
            "numenomics-worker: stan-import failed: unsupported Stan construct",
            "numenomics-worker failed: stan-import failed: unsupported Stan construct",
            "num_bench failed: stan-import failed: unsupported Stan construct",
        )
    )


def run_numenomics_native(
    *,
    case_id: str,
    model_file: str | Path,
    data_file: str | Path | None,
    worker_binary: str | Path,
    regime: str = "native",
    rebase_1based: Sequence[str] = (),
    with_evidence: bool = False,
    max_evals: int = 1_000_000,
    max_seconds: float = 60.0,
    n_chains: int = 4,
    draws_per_chain: int = 250,
    seed: int = 1,
    threads: int = 1,
    worker_cpu: int | None = None,
    config_file: str | Path | None = None,
    subprocess_timeout: float | None = None,
) -> dict[str, Any]:
    """Run `numenomics-worker` natively on a `.num` or `.stan` model (zero BridgeStan / stanc3).

    Timing accounting (`compile_seconds_scope="setup_and_compile"`):
    - `compile_seconds`: pre-sampling setup & compilation reported by the worker (`compile_s`,
      covering `.num`/`.stan` import, IR compilation, data binding, certificate verification,
      and posterior setup — matching `nutpie`/`numpyro` pre-sampling setup separation), clamped
      to `[0.0, raw_wall]` so `compile_seconds` never exceeds actual elapsed subprocess wall time.
    - `wall_seconds`: sampling-only wall time (`raw_wall - compile_seconds`), which includes
      warmup and post-warmup sampling.
    - `total_seconds`: actual end-to-end subprocess wall time (`raw_wall`), preserving the exact
      identity `compile_seconds + wall_seconds == total_seconds == raw_wall`.

    Returns an orchestrator raw row with `(C, N, constrained_dim)` draws and `trace_names`
    so `PosteriorDBTarget.trace_draws(..., bs=None)` scores without loading BridgeStan.
    """
    import struct

    worker = Path(worker_binary).expanduser().resolve()
    if not worker.is_file():
        raise NumenomicsUnavailableError(
            f"{worker} not found; build it with `cargo build --release -p numenomics-engine --bin numenomics-worker`"
        )
    model_path = Path(model_file).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"model file not found: {model_path}")
    data_path = Path(data_file).resolve() if data_file is not None else None
    n_chains = max(1, int(n_chains))
    draws_per_chain = max(2, int(draws_per_chain))
    threads = max(1, int(threads))

    norm_regime = regime.strip().lower()
    if norm_regime in ("native", "full_native", "full-native", "whitebox"):
        access_contract = "whitebox_native"
        model_flag = ["--num-model", str(model_path), "--regime", "native"]
    elif norm_regime in ("blackbox", "black_box", "black-box", "bb"):
        access_contract = "blackbox_native"
        model_flag = ["--num-model", str(model_path), "--regime", "blackbox"]
    elif norm_regime in ("ported", "stan_import", "stan-import"):
        access_contract = "whitebox_ported"
        model_flag = ["--stan-import", str(model_path)]
    else:
        raise ValueError(f"unknown native regime {regime!r} (expected native, ported, or blackbox)")

    env = os.environ.copy()
    for k in THREAD_ENV_VARS:
        env[k] = str(threads)
    cpus = pinned_cpus(threads, first_cpu=worker_cpu)

    with tempfile.TemporaryDirectory(prefix="apin-numenomics-native-") as td:
        out_bin = Path(td) / "approx_v2.bin"
        cmd = [
            str(worker),
            *model_flag,
            "--max-draws", str(draws_per_chain),
            "--max-evals", str(int(max_evals)),
            "--max-seconds", f"{float(max_seconds):g}",
            "--seed", str(int(seed)),
            "--n-chains", str(n_chains),
            "--threads", str(threads),
            "--out", str(out_bin),
        ]
        if data_path is not None:
            cmd += ["--data", str(data_path)]
        if rebase_1based:
            cmd += ["--rebase-1based", ",".join(rebase_1based)]
        if with_evidence:
            cmd += ["--with-evidence"]
        if config_file is not None:
            cmd += ["--config", str(Path(config_file).resolve())]
        if subprocess_timeout is not None:
            eff_timeout = (
                float(subprocess_timeout)
                if (float(subprocess_timeout) > 0.0 and math.isfinite(float(subprocess_timeout)))
                else None
            )
        else:
            eff_timeout = (
                float(max_seconds) * 2.0 + 30.0
                if (float(max_seconds) > 0.0 and math.isfinite(float(max_seconds)))
                else None
            )
        launch_cmd, preexec_fn = _prepare_pinned_command(cmd, worker=worker, cpus=cpus)
        run_kwargs: dict[str, Any] = {
            "env": env,
            "capture_output": True,
            "text": True,
            "timeout": eff_timeout,
            "check": False,
        }
        if preexec_fn is not None:
            run_kwargs["preexec_fn"] = preexec_fn
        t0 = time.perf_counter()
        try:
            if subprocess.run is _ORIG_SUBPROCESS_RUN:
                proc = run_with_rusage(
                    launch_cmd,
                    env=env,
                    timeout=eff_timeout,
                    start_new_session=True,
                    preexec_fn=preexec_fn,
                )
            else:
                proc = subprocess.run(launch_cmd, **run_kwargs)
        except subprocess.TimeoutExpired as exc:
            timeout_rss = valid_rss_mb(getattr(exc, "max_rss_mb", None))
            timeout_wall = max(0.0, time.perf_counter() - t0)
            return _row(
                "timeout",
                timeout_wall,
                0.0,
                total_seconds=float(timeout_wall),
                compile_seconds_scope="setup_and_compile",
                protocol={"extra": {"compile_seconds_scope": "setup_and_compile"}},
                evals=0,
                evals_source="native_engine_counter",
                access_contract=access_contract,
                **({"max_rss_mb": timeout_rss} if timeout_rss is not None else {}),
                error=f"native worker exceeded hard timeout: {exc}"[:500],
            )
        raw_wall = max(0.0, time.perf_counter() - t0)
        run_rss_mb = valid_rss_mb(getattr(proc, "max_rss_mb", None))

        def _split_native_wall(compile_raw: Any) -> tuple[float, float, float]:
            try:
                c_val = float(compile_raw or 0.0)
            except (TypeError, ValueError):
                c_val = 0.0
            raw_compile_s = c_val if (math.isfinite(c_val) and c_val > 0.0) else 0.0
            setup_compile_s = min(raw_compile_s, raw_wall)
            sample_w = raw_wall - setup_compile_s
            return sample_w, setup_compile_s, raw_wall

        sidecar = Path(f"{out_bin}.json")
        diag: dict[str, Any] | None = None
        if sidecar.is_file():
            try:
                diag = json.loads(sidecar.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                diag = None
        sample_wall, compile_s, total_s = _split_native_wall((diag or {}).get("compile_s", 0.0))
        evals_source = str((diag or {}).get("evals_source", "native_engine_counter"))
        total_evals = int((diag or {}).get("total_evals", 0) or 0)
        extra_top: dict[str, Any] = {
            "access_contract": access_contract,
            "compile_seconds_scope": "setup_and_compile",
            "protocol": {"extra": {"compile_seconds_scope": "setup_and_compile"}},
            "evals_source": evals_source,
            "worker_reported_evals": total_evals,
            "meter_evals_diff": None,
        }
        compact = compact_diagnostics({**(diag or {}), "compile_seconds_scope": "setup_and_compile"}) or {}

        if proc.returncode != 0 or not out_bin.is_file():
            err = (proc.stderr or proc.stdout or f"worker exited with {proc.returncode}")[-800:]
            status = (
                "unsupported"
                if access_contract == "whitebox_ported"
                and not out_bin.is_file()
                and _is_clean_stan_import_refusal(proc.returncode, proc.stderr)
                else "crash"
            )
            return _row(
                status,
                sample_wall,
                compile_s,
                total_seconds=total_s,
                evals=total_evals,
                diagnostics=compact,
                error=err,
                **extra_top,
            )

        payload = out_bin.read_bytes()
        if len(payload) < 16:
            return _row(
                "crash",
                sample_wall,
                compile_s,
                total_seconds=total_s,
                evals=total_evals,
                diagnostics=compact,
                error="truncated approx_v2.bin header",
                **extra_top,
            )
        _, _, hdr_dim, _ = struct.unpack_from("<IIII", payload, 0)
        param_names = list((diag or {}).get("param_names") or [])
        expected_dim = len(param_names) if param_names else int(hdr_dim)

        from harness.v2_ipc import ProtocolError, decode_approx_v2_result

        try:
            res = decode_approx_v2_result(payload, expected_dim, n_chains * draws_per_chain)
        except ProtocolError as exc:
            return _row(
                "crash",
                sample_wall,
                compile_s,
                total_seconds=total_s,
                evals=total_evals,
                diagnostics=compact,
                error=f"ProtocolError: {exc}"[:500],
                **extra_top,
            )

        if res.diagnostics_json:
            try:
                embedded = json.loads(res.diagnostics_json)
            except (json.JSONDecodeError, TypeError, ValueError):
                embedded = None
            if isinstance(embedded, dict):
                diag = {**embedded, **(diag or {})}
                param_names = list(diag.get("param_names") or param_names)
                sample_wall, compile_s, total_s = _split_native_wall(diag.get("compile_s", compile_s))
                evals_source = str(diag.get("evals_source", evals_source))
                total_evals = int(diag.get("total_evals", total_evals) or 0)
                extra_top["evals_source"] = evals_source
                extra_top["worker_reported_evals"] = total_evals
                compact = compact_diagnostics({**diag, "compile_seconds_scope": "setup_and_compile"}) or {}

        if res.abstained:
            return _row(
                "abstain",
                sample_wall,
                compile_s,
                total_seconds=total_s,
                evals=total_evals,
                diagnostics=compact,
                abstain=True,
                abstain_reason=res.abstain_reason,
                **extra_top,
            )

        return _row(
            "ok",
            sample_wall,
            compile_s,
            total_seconds=total_s,
            **{
                k: diag[k]
                for k in ("warmup_seconds", "sampling_seconds", "warmup_evals", "sampling_evals")
                if diag and diag.get(k) is not None
            },
            **({"max_rss_mb": run_rss_mb} if run_rss_mb is not None else {}),
            draws=res.draws,
            log_weights=res.log_weights,
            trace_names=param_names,
            coordinate_space=str((diag or {}).get("coordinate_space", "constrained")),
            evals=total_evals,
            diagnostics=compact,
            n_chains=int(res.n_chains),
            draws_per_chain=int(res.draws_per_chain),
            **extra_top,
        )


__all__ = [
    "DIAGNOSTIC_SUMMARY_FIELDS",
    "NumenomicsUnavailableError",
    "compact_diagnostics",
    "pinned_cpus",
    "run_numenomics_metered_stan",
    "run_numenomics_native",
]
