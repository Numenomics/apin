"""Metered C-ABI `numenomics` peer: `numenomics-worker --bridgestan-so libapin_meter.so` in a subprocess.

The worker `dlopen`s `libapin_meter.so` as its BridgeStan model library. The meter forwards
every call to the real model `.so` named by `APIN_METER_REAL_SO` and refuses evaluations past
`APIN_METER_MAX_EVALS`, so the hard evaluation budget is enforced outside the engine, exactly as
for nutpie and walnutpie.

Counting. The meter keeps its counters in the statics of the process that loaded it. nutpie and
walnutpie run in this Python process, so `ApinMeter.counts()` reads them directly. The worker is
a child process, and `libapin_meter.so` has no counts-file export, so the parent cannot read the
child's counters. `evals` is therefore the worker's own `SotaDiagnostics.total_evals` from the
`<out>.json` sidecar, and rows carry `evals_source = "worker_diagnostics"`. The budget itself is
still enforced by the meter, not by the worker.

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
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from ._meter import compile_real_model, default_meter_path

DIAGNOSTIC_SUMMARY_FIELDS: tuple[str, ...] = (
    "cascade_version",
    "output_contract",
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


def pinned_cpus(threads: int, *, first_cpu: int | None = None, allowed: Sequence[int] | None = None) -> list[int]:
    """`threads` CPUs from the allowed set, starting at `first_cpu` (the cell's worker CPU)."""
    pool = sorted(allowed if allowed is not None else (os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)))
    if not pool:
        return []
    start = pool.index(first_cpu) if first_cpu in pool else 0
    rotated = pool[start:] + pool[:start]
    return rotated[: max(1, min(int(threads), len(rotated)))]


def _row(status: str, wall: float, compile_s: float, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": status,
        "draws": None,
        "log_weights": None,
        "wall_seconds": float(wall),
        "compile_seconds": float(compile_s),
        "evals": 0,
        "evals_source": "worker_diagnostics",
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
) -> dict[str, Any]:
    """Run `numenomics-worker` on one bundle through the meter; return an orchestrator raw row.

    Draws are `(C, N, D)` in unconstrained Stan coordinates. The worker sees only
    the model and data, never the case ID used here to decode its result.
    """
    from harness.models import PDB_DIMENSIONS
    worker = Path(worker_binary).expanduser().resolve()
    meter = Path(meter_so or default_meter_path()).resolve()
    if not worker.is_file():
        raise NumenomicsUnavailableError(f"{worker} not found; build it with `cargo build --release -p numenomics-engine --bin numenomics-worker`")
    if not meter.is_file():
        raise NumenomicsUnavailableError(f"{meter} not found; build it with `cargo build --release -p apin-meter`")
    data_path = Path(data_file).resolve()
    dim = PDB_DIMENSIONS.get(case_id) or int(json.loads(data_path.read_text(encoding="utf-8"))["D"])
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

    def _pin() -> None:
        if cpus and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(cpus))

    with tempfile.TemporaryDirectory(prefix="apin-numenomics-") as td:
        out_bin = Path(td) / "approx_v2.bin"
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
        stan_path = Path(stan_file).resolve()
        if stan_path.is_file():
            cmd += ["--stan-file", str(stan_path)]
        if config_file is not None:
            cmd += ["--config", str(Path(config_file).resolve())]
        eff_timeout = (
            float(max_seconds) * 2.0 + 30.0
            if (float(max_seconds) > 0.0 and math.isfinite(float(max_seconds)))
            else None
        )
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
                preexec_fn=_pin if cpus else None,
            )
        except subprocess.TimeoutExpired as exc:
            return _row("timeout", time.perf_counter() - t0, compile_s, error=f"worker exceeded the hard timeout: {exc}"[:500])
        wall = time.perf_counter() - t0

        sidecar = Path(f"{out_bin}.json")
        diag: dict[str, Any] | None = None
        if sidecar.is_file():
            try:
                diag = json.loads(sidecar.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                diag = None
        compact = compact_diagnostics(diag)
        evals = int((diag or {}).get("total_evals", 0) or 0)
        if proc.returncode != 0 or not out_bin.is_file():
            err = (proc.stderr or proc.stdout or f"worker exited with {proc.returncode}")[-800:]
            return _row("crash", wall, compile_s, evals=evals, diagnostics=compact, error=err)

        from harness.v2_ipc import ProtocolError, decode_approx_v2_result

        try:
            res = decode_approx_v2_result(out_bin.read_bytes(), dim, n_chains * draws_per_chain)
        except ProtocolError as exc:
            return _row("crash", wall, compile_s, evals=evals, diagnostics=compact, error=f"ProtocolError: {exc}"[:500])
        # Some worker versions only attach diagnostics to the IPC result.
        if res.diagnostics_json:
            try:
                embedded = json.loads(res.diagnostics_json)
            except (json.JSONDecodeError, TypeError, ValueError):
                embedded = None
            if isinstance(embedded, dict):
                diag = {**embedded, **(diag or {})}
                compact = compact_diagnostics(diag)
                evals = int(diag.get("total_evals") or 0)
        if res.abstained:
            return _row("abstain", wall, compile_s, evals=evals, diagnostics=compact, abstain=True, abstain_reason=res.abstain_reason)
        return _row(
            "ok",
            wall,
            compile_s,
            **{k: diag[k] for k in ("warmup_seconds", "sampling_seconds", "warmup_evals", "sampling_evals")
               if diag and diag.get(k) is not None},
            draws=res.draws,
            log_weights=res.log_weights,
            evals=evals,
            diagnostics=compact,
            n_chains=int(res.n_chains),
            draws_per_chain=int(res.draws_per_chain),
        )


__all__ = [
    "DIAGNOSTIC_SUMMARY_FIELDS",
    "NumenomicsUnavailableError",
    "compact_diagnostics",
    "pinned_cpus",
    "run_numenomics_metered_stan",
]
