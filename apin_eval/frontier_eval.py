"""Continuous open-ended evaluation of a blackbox sampler on the canonical Frontier boards.

One function, `evaluate_frontier_submission`, serves both callers:

- `apin bench` (local, `salted=False`): public fixed affine reparameterizations and deterministic
  seeds, so a contributor gets a reproducible score and a per-case failure diagnosis.
- the verifier (`salted=True, strict_sandbox=True`): every target is wrapped in a secret-salted
  affine reparameterization the submission never sees, so it cannot overfit public coordinates.

A submission is a Python file (`approximate(oracle, budget, rng)`) or a single-file, std-only Rust
program (`.rs`, compiled once with confined `rustc -O`; see `examples/starter_sampler.rs`). Both
run under the OS-confined `apin-broker` AF_UNIX oracle (private namespaces, Landlock, seccomp).
Either way target parameters and transforms stay in this process, the worker only sees z-space,
and the parent alone measures wall time. The primary score is the unbounded continuous
`open_score` (higher is better, failure floor -8.0).
"""

from __future__ import annotations

import contextlib
import hmac
import json
import math
import os
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import DEFAULT_RUNGS, BudgetSpec, RunSubmission
from .diagnostics import (
    EBFMI_WARNING_THRESHOLD,
    compute_bulk_tail_ess,
    compute_ebfmi,
    ebfmi_warning,
)
from .open_ended import DEFAULT_REFERENCE_BUDGET_S
from .panels import (
    ALL_BOARD_SPECS,
    FRONTIER_BOARD_SPECS,
    FRONTIER_SEALED_HOLDOUT_CASE_IDS,
    OPEN_ENDED_FRONTIER_SUITES,
    V08_BOARD_SPECS,
    PanelCase,
    build_frontier_board_panel,
)
from .referee_v2 import RELIABILITY_ORDER, RunVerdict, judge_run, run_diagnostics
from .v08_suite import V08_BUDGET_DEFAULTS, V08_FAST_BUDGET_DEFAULTS, V08_SEALED_HOLDOUT_CASE_IDS
from .scorer import EvaluatedRun, ScorecardReport, score_benchmark

FRONTIER_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec("b_fast", 1.0, 1.0),
    BudgetSpec("b_std", DEFAULT_REFERENCE_BUDGET_S, 1.0),
    BudgetSpec("b_high", 15.0, 1.0),
)
FAILURE_FLOOR = -8.0
PUBLIC_KEY = "public-frontier-v1"
METHOD_ID = "candidate"
LANGUAGES = ("python", "rust")
CRASH_STATUSES = ("timeout", "crash", "oom", "invalid", "missing")
INELIGIBLE_RELIABILITIES: frozenset[str] = frozenset({"silent_fail", "flagged", "error", "timeout"})
RUSTC_TIMEOUT_S = 30.0
MAX_DRAWS_PER_RUN = 8000
DRAWS_PER_RUN = MAX_DRAWS_PER_RUN  # backwards-compatible alias
NATIVE_MAX_EVALUATIONS = 100_000


def resolve_suite_budget(
    suite: str,
    *,
    timeout_s: float | None = None,
    max_evaluations: int | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Resolve canonical `(hardware_profile, threads, max_seconds, max_evaluations)` for a Frontier board.

    Wires ``V08_BUDGET_DEFAULTS`` (cpu-N: 4 threads, 30s cap, 200k evals) on ``frontier_v08`` /
    ``v08_*`` boards and ``V08_FAST_BUDGET_DEFAULTS`` (cpu-1: 1 thread, 15s cap, 100k evals) on
    ``frontier_v08_fast`` while preserving 1-core / 15s / 100k defaults on legacy ``cpu-1`` boards.
    """
    if suite == "frontier_v08_fast":
        base_profile = str(V08_FAST_BUDGET_DEFAULTS["hardware_profile"])
        base_threads = int(V08_FAST_BUDGET_DEFAULTS["threads"])
        base_timeout = float(V08_FAST_BUDGET_DEFAULTS["max_seconds"])
        base_evals = int(V08_FAST_BUDGET_DEFAULTS["max_evaluations"])
    elif suite in V08_BOARD_SPECS:
        base_profile = str(V08_BUDGET_DEFAULTS["hardware_profile"])
        base_threads = int(V08_BUDGET_DEFAULTS["threads"])
        base_timeout = float(V08_BUDGET_DEFAULTS["max_seconds"])
        base_evals = int(V08_BUDGET_DEFAULTS["max_evaluations"])
    else:
        base_profile = "cpu-1"
        base_threads = 1
        base_timeout = 15.0
        base_evals = NATIVE_MAX_EVALUATIONS

    eff_timeout = float(timeout_s) if timeout_s is not None else base_timeout
    eff_evals = int(max_evaluations) if max_evaluations is not None else base_evals
    eff_threads = max(1, int(threads)) if threads is not None else base_threads
    return {
        "hardware_profile": base_profile,
        "threads": eff_threads,
        "max_seconds": eff_timeout,
        "max_evaluations": eff_evals,
    }


def is_official_record_eligible(reliability: str | None) -> bool:
    """Return False for ``silent_fail`` or ``flagged`` runs (official frontier/niche record gate).

    Closes the unconverged ``I[e <= 1]`` speed-cliff exploit: runs that fail self-diagnostics
    (``flagged``) or fail accuracy without warning (``silent_fail``) cannot claim official
    frontier or MAP-Elites niche records.
    """
    return reliability not in INELIGIBLE_RELIABILITIES

# (status, wall_s, scoring-space draws, log_weights, error) for one (case, replicate) run.
RunOutcome = tuple[str, float, "np.ndarray | None", "np.ndarray | None", "str | None"]


def detect_language(submission: str | os.PathLike[str] | bytes, language: str | None = None) -> str:
    """`language` if given, else `rust` for a `.rs` path and `python` otherwise (and for raw bytes)."""
    lang = (language or "").strip().lower()
    if not lang:
        is_rs = not isinstance(submission, bytes) and Path(submission).suffix.lower() == ".rs"
        lang = "rust" if is_rs else "python"
    if lang not in LANGUAGES:
        raise ValueError(f"unsupported submission language {language!r}; expected one of {LANGUAGES}")
    return lang


_RUSTC_SANDBOX_TRAMPOLINE = """
import json, os, sys
cfg = json.loads(sys.argv[1])
if cfg["use_landlock"]:
    sys.path.insert(0, cfg["repo_root"])
    from harness import sandbox
    sandbox.install_landlock(cfg["read_roots"], write_roots=cfg["write_roots"])
os.execv(cfg["rustc"], cfg["argv"])
"""


def _resolve_rustc() -> tuple[str, Path | None] | None:
    """Resolve the direct rustc binary (bypassing rustup wrapper) and its sysroot."""
    which = shutil.which("rustc")
    if which is None:
        return None
    try:
        sr = subprocess.run(
            [which, "--print", "sysroot"],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if sr.returncode == 0:
            sysroot = Path(sr.stdout.strip()).resolve()
            direct = sysroot / "bin" / "rustc"
            if direct.is_file():
                return str(direct), sysroot
    except (OSError, subprocess.SubprocessError):
        pass
    return os.path.realpath(which), None


def _compile_rust(src: Path, out: Path, *, strict_sandbox: bool) -> str | None:
    """Compile a single std-only `.rs` file inside a scrubbed, confined sandbox.

    No `--extern`/`-L` flags are passed, so the file can use `std` only (no crates, no proc
    macros). Secrets are stripped from the environment and Landlock restricts filesystem reads
    to `src`, the rustc sysroot, and standard system libraries; with `strict_sandbox=True`
    this fails closed (raising `RuntimeError`) if Landlock or `unshare -Urn` is unavailable.
    """
    resolved = _resolve_rustc()
    if resolved is None:
        return "rustc not found on PATH"
    rustc_bin, sysroot = resolved
    build_dir = out.parent.resolve()
    src_real = src.resolve()
    repo_root = str(Path(__file__).resolve().parent.parent)

    from harness.model_bench import _can_landlock, _can_unshare_net

    can_unshare = _can_unshare_net()
    can_landlock = _can_landlock()
    if strict_sandbox and not (can_unshare and can_landlock):
        missing = [name for name, ok in (("unshare -Urn", can_unshare), ("Landlock", can_landlock)) if not ok]
        raise RuntimeError(f"strict sandbox unavailable for rustc compilation ({', '.join(missing)})")

    rustc_dir = str(Path(rustc_bin).parent)
    scrubbed_env = {
        "PATH": f"{rustc_dir}:/usr/bin:/bin",
        "HOME": str(build_dir),
        "TMPDIR": str(build_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    rustc_argv = [
        rustc_bin,
        "--edition",
        "2021",
        "-O",
        "-C",
        "opt-level=3",
        "-C",
        "debuginfo=0",
        "-o",
        str(out.resolve()),
        str(src_real),
    ]

    if can_landlock:
        read_roots: list[str] = [str(src_real)]
        if sysroot is not None:
            read_roots.append(str(sysroot))
        else:
            read_roots.append(rustc_dir)
        for p in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d"):
            if os.path.exists(p):
                read_roots.append(p)
        cfg_json = json.dumps(
            {
                "use_landlock": True,
                "repo_root": repo_root,
                "read_roots": read_roots,
                "write_roots": [str(build_dir), "/dev/null"],
                "rustc": rustc_bin,
                "argv": rustc_argv,
            }
        )
        cmd = [sys.executable, "-S", "-c", _RUSTC_SANDBOX_TRAMPOLINE, cfg_json]
    else:
        cmd = rustc_argv

    if can_unshare:
        cmd = ["unshare", "-Urn", "--", *cmd]

    try:
        res = subprocess.run(
            cmd,
            cwd=build_dir,
            env=scrubbed_env,
            capture_output=True,
            text=True,
            timeout=RUSTC_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return f"rustc timed out after {RUSTC_TIMEOUT_S:.0f}s"
    if res.returncode == 0 and out.is_file():
        return None
    lines = [ln.strip() for ln in res.stderr.splitlines() if ln.strip()]
    first_error = next((ln for ln in lines if ln.startswith("error")), None)
    return (first_error or (lines[-1] if lines else f"rustc exited {res.returncode}"))[:200]


def _native_target_json(case: PanelCase) -> dict[str, Any] | None:
    """Export model data, rotations or Gaussian precision required by the native target."""
    if case.is_stan:
        return None
    if case.case_id == "ill_cond_gaussian_100d":
        t = case.target
        return {"mean": t.mean.tolist(), "prec": t.prec.tolist(), "log_norm": float(t.log_norm)}
    if case.case_id.startswith("friends_") or case.case_id in FRONTIER_SEALED_HOLDOUT_CASE_IDS:
        return case.target.export_data()
    return None


def _extract_run_meta(res: Any) -> dict[str, Any]:
    """Extract optional chain, timing, divergence, abstention, and energy metadata from a BrokerResult."""
    meta: dict[str, Any] = {}
    diag = getattr(res, "diagnostics", None)
    if not isinstance(diag, dict):
        diag = {}
    if getattr(res, "abstained", False):
        meta["abstained"] = True
        if getattr(res, "abstain_reason", None):
            meta["abstain_reason"] = str(res.abstain_reason)
    n_chains = int(getattr(res, "n_chains", 1) or 1)
    if n_chains >= 1:
        meta["n_chains"] = n_chains
    oracle_counts = getattr(res, "oracle_counts", None)
    if isinstance(oracle_counts, dict):
        meta["oracle_counts"] = dict(oracle_counts)
    for src_key, dst_key in (
        ("divergences", "divergences"),
        ("n_divergences", "divergences"),
        ("divs", "divergences"),
        ("warmup_s", "warmup_s"),
        ("sample_s", "sample_s"),
        ("sampling_s", "sample_s"),
        ("ebfmi", "ebfmi"),
        ("e_bfmi", "ebfmi"),
    ):
        val = diag.get(src_key)
        if dst_key not in meta and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            meta[dst_key] = float(val) if dst_key != "divergences" else int(val)
    for e_key in ("energies", "energy", "hamiltonian_energy", "energy_trace"):
        raw_e = diag.get(e_key)
        if raw_e is not None and "ebfmi" not in meta:
            eb = compute_ebfmi(raw_e)
            if eb is not None:
                meta["ebfmi"] = eb
            break
    return meta


def _broker_runner(
    target_path_or_bin: Path,
    *,
    lang: str,
    timeout_s: float,
    strict_sandbox: bool,
    workers: int = 1,
    max_evaluations: int = NATIVE_MAX_EVALUATIONS,
    run_meta_out: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> Callable[[PanelCase, Any, int, Path], RunOutcome]:
    """Run a Python or compiled Rust worker under the OS-confined `apin-broker` (PID/net/Landlock/seccomp)."""
    from .broker import run_native_executable_via_broker, run_python_submission_via_broker

    def run(case: PanelCase, transform: Any, rep_seed: int, worker_tmp: Path) -> RunOutcome:
        # Parent-only files: the broker reads them before spawning; Landlock hides them from the worker.
        affine_path = worker_tmp / "affine.json"
        affine_path.write_text(
            json.dumps(
                {"A": transform.A.tolist(), "b": transform.b.tolist(), "log_abs_det_A": float(transform.log_abs_det_A)}
            )
        )
        target_path = None
        params = _native_target_json(case)
        if params is not None:
            target_path = worker_tmp / "target.json"
            target_path.write_text(json.dumps(params))
        if case.is_stan:
            # Resolve the cached library before the broker starts the worker clock.
            stan = case.target.stan
            target_args = dict(so_path=stan.library, data_path=stan.data_path)
        else:
            target_args = dict(synthetic=case.case_id, target_json=target_path)
        common = dict(
            **target_args,
            affine_json=affine_path,
            workers=max(1, int(workers)),
            max_draws=MAX_DRAWS_PER_RUN,
            max_evaluations=int(max_evaluations),
            max_seconds=timeout_s,
            seed=rep_seed,
            strict_sandbox=strict_sandbox,
        )
        if lang == "rust":
            res = run_native_executable_via_broker(target_path_or_bin, **common)
        else:
            res = run_python_submission_via_broker(target_path_or_bin, **common)
        if run_meta_out is not None:
            run_meta_out[(case.case_id, rep_seed)] = _extract_run_meta(res)
        if res.status == "setup_error":
            if strict_sandbox:
                raise RuntimeError(f"strict sandbox unavailable for {lang} worker: {res.error}")
            return "crash", res.wall_seconds, None, None, res.error
        status = res.status if res.status in ("ok", "timeout", "crash", "invalid") else "crash"
        draws_u = transform.z_to_u(res.draws) if res.draws is not None else None
        weights = res.log_weights
        if status == "ok" and draws_u is not None:
            if not np.isfinite(draws_u).all():
                return "invalid", res.wall_seconds, None, None, "nonfinite parameter draws"
            try:
                draws_u, weights, _, _ = case.eval_unconstrained(draws_u, weights, res.oracle_counts)
            except (ValueError, OverflowError, FloatingPointError) as exc:
                return "invalid", res.wall_seconds, None, None, str(exc)
        return status, res.wall_seconds, draws_u, weights, res.error

    return run


def _select_distinct_cpus(ordered: list[int], count: int) -> list[int]:
    """Pick `count` CPUs preferring distinct physical cores on SMT hosts, spread by PID."""
    k = max(1, min(int(count), len(ordered)))
    by_core: dict[tuple[str, str], list[int]] = {}
    for cpu in ordered:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            pkg = (topo / "physical_package_id").read_text(encoding="utf-8").strip()
            core = (topo / "core_id").read_text(encoding="utf-8").strip()
            by_core.setdefault((pkg, core), []).append(cpu)
        except OSError:
            by_core.setdefault(("?", str(cpu)), []).append(cpu)
    # Round-robin first sibling of each physical core, then remaining siblings.
    preferred: list[int] = []
    buckets = [list(v) for v in by_core.values()]
    while any(buckets):
        for b in buckets:
            if b:
                preferred.append(b.pop(0))
    if not preferred:
        preferred = list(ordered)
    offset = os.getpid() % len(preferred)
    rotated = preferred[offset:] + preferred[:offset]
    return rotated[:k]


@contextlib.contextmanager
def _pinned_to_cpus(enabled: bool, n_cpus: int = 1) -> Iterator[int | list[int] | None]:
    """Pin this process (and spawned workers) to `n_cpus` distinct cores; no-op where unsupported."""
    if not enabled or not hasattr(os, "sched_setaffinity"):
        yield None
        return
    try:
        before = os.sched_getaffinity(0)
        ordered = sorted(before)
        if not ordered:
            yield None
            return
        chosen = _select_distinct_cpus(ordered, n_cpus)
        os.sched_setaffinity(0, set(chosen))
    except OSError:
        yield None
        return
    try:
        yield chosen[0] if len(chosen) == 1 else chosen
    finally:
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, before)


@contextlib.contextmanager
def _pinned_to_one_cpu(enabled: bool) -> Iterator[int | None]:
    """Pin this process to one CPU (`cpu-1` lane); backwards-compatible alias."""
    with _pinned_to_cpus(enabled, n_cpus=1) as pinned:
        yield pinned if isinstance(pinned, int) else (pinned[0] if isinstance(pinned, list) and pinned else None)


def _resolve_salt(salt: str | None) -> str:
    return salt or os.environ.get("APIN_SEALED_HOLDOUT_SALT", "") or secrets.token_hex(32)


def resolve_bench_salt(salt_spec: str = "public") -> tuple[bool, str | None, str]:
    """Parse ``--salt <public|random|hex>`` into ``(salted, salt_key, salt_label)``."""
    raw = (salt_spec or "public").strip()
    lower = raw.lower()
    if lower == "public":
        return False, None, "public"
    if lower == "random":
        key = os.urandom(32).hex()
        return True, key, key
    try:
        parsed = bytes.fromhex(raw)
    except ValueError as exc:
        raise ValueError(f"invalid --salt {salt_spec!r}; expected 'public', 'random', or hex bytes") from exc
    if not parsed:
        raise ValueError("invalid --salt: hex salt must be non-empty")
    key = parsed.hex()
    return True, key, key


def _diagnose(case: PanelCase, runs: list[EvaluatedRun]) -> str:
    """Name the first reason a case fails the Standard rung ('ok' when every replicate clears it)."""
    for status in ("timeout", "crash", "oom", "invalid", "missing"):
        bad = [ev for ev in runs if ev.status == status]
        if bad:
            detail = (bad[0].error or "").strip().splitlines()
            return f"{status}: {detail[-1][:160]}" if detail else status
    ok = [ev for ev in runs if ev.functionals is not None]
    if not ok:
        return "error: no scored replicate"
    if all(any(ev.passes.get((b.name, "Standard"), False) for b in FRONTIER_BUDGETS) for ev in ok):
        return "ok"
    if all(ev.wall_seconds > FRONTIER_BUDGETS[-1].max_seconds for ev in ok):
        return "over_budget"
    rung = next(r for r in DEFAULT_RUNGS if r.name == "Standard")
    f = max((ev.functionals for ev in ok), key=lambda fn: fn.max_mean_err / rung.max_mean_err)
    if not all(math.isfinite(v) for v in (f.max_mean_err, f.max_spread_err, f.max_tail_err)):
        return "nan_or_inf"
    query_kinds = {q.name: q.kind for q in case.case_spec.queries}
    bad_queries = {
        query_kinds.get(name, "query") for name, err in f.query_err.items() if err > rung.max_query_err
    }
    if "mode_occupancy" in bad_queries:
        return "mode_drop"
    if bad_queries & {"funnel_neck", "funnel_neck_spread"}:
        return "funnel_neck_bias"
    ratios = {
        "mean_bias": f.max_mean_err / rung.max_mean_err,
        "scale_mismatch": f.max_spread_err / rung.max_spread_err,
        "tail_mismatch": f.max_tail_err / rung.max_tail_err,
    }
    if rung.max_cov_err is not None and case.case_spec.ref_corr is not None:
        ratios["joint_covariance_mismatch"] = f.max_cov_err / rung.max_cov_err
    worst = max(ratios, key=ratios.get)  # type: ignore[arg-type]
    if ratios[worst] > 1.0:
        return worst
    if bad_queries:
        return f"query_error:{min(bad_queries)}"
    return "joint_mismatch (asinh-MMD gate)"


def _compute_case_referee_diagnostics(
    case_submissions: list[RunSubmission],
    runs: list[EvaluatedRun],
    case_rs: list[Any],
    meta_by_rep: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Compute RefereeV2 self-diagnostics, reliability verdict, and informational E-BFMI for one case."""
    by_rep_ev = {ev.run_id: ev for ev in runs}
    by_rep_rs = {rs.run_id: rs for rs in case_rs}

    # Aggregate divergences, split timings, and informational E-BFMI from per-run broker metadata.
    div_vals = [int(m["divergences"]) for m in meta_by_rep.values() if isinstance(m.get("divergences"), int)]
    divergences: int | None = int(sum(div_vals)) if div_vals else None
    warmup_vals = [float(m["warmup_s"]) for m in meta_by_rep.values() if isinstance(m.get("warmup_s"), (int, float))]
    sample_vals = [float(m["sample_s"]) for m in meta_by_rep.values() if isinstance(m.get("sample_s"), (int, float))]
    ebfmi_vals = [
        float(m["ebfmi"])
        for m in meta_by_rep.values()
        if isinstance(m.get("ebfmi"), (int, float)) and math.isfinite(float(m["ebfmi"]))
    ]
    ebfmi: float | None = min(ebfmi_vals) if ebfmi_vals else None

    # Compute bulk/tail ESS and rank-normalized split-Rhat using RefereeV2's `run_diagnostics`.
    # Prefer native 3D chains when provided; otherwise treat >= 2 ok unweighted replicates as chains.
    diag_info: dict[str, Any] = {"converged": None, "diag_clean": None}
    ok_subs = [s for s in case_submissions if s.status == "ok" and s.draws is not None]
    weighted_subs = [
        s for s in ok_subs
        if s.log_weights is not None
        and np.asarray(s.log_weights, dtype=np.float64).size >= 10
        and np.any(np.asarray(s.log_weights, dtype=np.float64) != np.asarray(s.log_weights, dtype=np.float64).ravel()[0])
    ]
    chains_3d: np.ndarray | None = None
    multi_chain_subs = [s for s in ok_subs if s.chains is not None and np.ndim(s.chains) == 3 and s.chains.shape[0] >= 2]
    if multi_chain_subs:
        min_n = min(s.chains.shape[1] for s in multi_chain_subs)
        if min_n >= 4:
            chains_3d = np.concatenate([s.chains[:, :min_n, :] for s in multi_chain_subs], axis=0)
    elif not weighted_subs and len(ok_subs) >= 2:
        dims = {int(s.draws.shape[1]) for s in ok_subs if s.draws is not None and s.draws.ndim == 2}
        if len(dims) == 1:
            min_n = min(int(s.draws.shape[0]) for s in ok_subs if s.draws is not None)
            if min_n >= 4:
                chains_3d = np.stack([s.draws[:min_n, :] for s in ok_subs if s.draws is not None], axis=0)

    if chains_3d is not None:
        diag_info = run_diagnostics(chains_3d, divergences=divergences)
    elif weighted_subs:
        per_rep_diags = [run_diagnostics(None, log_weights=s.log_weights) for s in weighted_subs]
        conv_flags = [d.get("converged") for d in per_rep_diags if isinstance(d.get("converged"), bool)]
        clean_flags = [d.get("diag_clean") for d in per_rep_diags if isinstance(d.get("diag_clean"), bool)]
        pk_vals = [float(d["pareto_k"]) for d in per_rep_diags if isinstance(d.get("pareto_k"), (int, float))]
        diag_info = {
            "converged": all(conv_flags) if conv_flags else None,
            "diag_clean": all(clean_flags) if clean_flags else None,
            "pareto_k": max(pk_vals) if pk_vals else None,
        }
    elif len(ok_subs) == 1 and ok_subs[0].draws is not None and ok_subs[0].draws.ndim == 2 and ok_subs[0].draws.shape[0] >= 4:
        ess = compute_bulk_tail_ess(ok_subs[0].draws)
        diag_info = {
            "min_ess_bulk": round(float(ess.min_ess_bulk), 2) if math.isfinite(ess.min_ess_bulk) else None,
            "min_ess_tail": round(float(ess.min_ess_tail), 2) if math.isfinite(ess.min_ess_tail) else None,
            "max_rhat": None,
            "converged": None,
            "diag_clean": (divergences == 0) if divergences is not None else None,
            **({"divergences": int(divergences)} if divergences is not None else {}),
        }

    # Combine per-replicate accuracy with self-diagnostics via RefereeV2's `judge_run`.
    # Track `flagged_passing` (e <= 1 && !diag_clean -> "flagged" on a passing replicate),
    # which is the exact unconverged speed-cliff exploit gated on multi-target panels.
    rep_reliabilities: list[str] = []
    rep_flagged_passing = False
    rep_any_cleared = False
    for rep_id, ev in sorted(by_rep_ev.items()):
        rmeta = meta_by_rep.get(rep_id, {})
        if rmeta.get("abstained"):
            rep_reliabilities.append("abstain")
            continue
        if ev.status != "ok":
            rep_reliabilities.append("flagged")
            continue
        rs = by_rep_rs.get(rep_id)
        cleared_std = bool(rs.cleared_standard) if rs is not None else any(
            ev.passes.get((b.name, "Standard"), False) for b in FRONTIER_BUDGETS
        )
        if cleared_std:
            rep_any_cleared = True
        base_verdict = RunVerdict(
            status="ok",
            n_draws=0,
            stats={},
            rung_passes={"Standard": cleared_std},
            n_rung=1 if cleared_std else 0,
            n_rel=1 if cleared_std else 0,
            rung="Standard" if cleared_std else None,
            reliability="ok" if cleared_std else "silent_fail",
        )
        judged = judge_run(base_verdict, diag_info)
        rep_reliabilities.append(judged.reliability)
        if cleared_std and judged.reliability == "flagged":
            rep_flagged_passing = True

    if not rep_reliabilities:
        case_reliability = "flagged"
    else:
        case_reliability = max(rep_reliabilities, key=lambda rel: RELIABILITY_ORDER.get(rel, 3))

    return {
        "min_ess_bulk": diag_info.get("min_ess_bulk"),
        "min_ess_tail": diag_info.get("min_ess_tail"),
        "max_rhat": diag_info.get("max_rhat"),
        "divergences": divergences,
        "diag_clean": diag_info.get("diag_clean"),
        "reliability": case_reliability,
        "cleared_standard": rep_any_cleared,
        "flagged_passing": rep_flagged_passing,
        "official_record_eligible": is_official_record_eligible(case_reliability),
        "warmup_s": statistics.median(warmup_vals) if warmup_vals else None,
        "sample_s": statistics.median(sample_vals) if sample_vals else None,
        "ebfmi": ebfmi,
        "ebfmi_warning": ebfmi_warning(ebfmi),
    }


def _summarize(
    report: ScorecardReport,
    cases: list[PanelCase],
    n_replicates: int,
    *,
    submissions: list[RunSubmission] | None = None,
    run_meta: dict[tuple[str, int], dict[str, Any]] | None = None,
    compile_s: float = 0.0,
) -> dict[str, Any]:
    def rung(name: str) -> float:
        val = report.weighted_avg_by_rung.get((METHOD_ID, name))
        return round(float(val), 6) if val is not None else 0.0

    oe = report.open_ended
    open_score = float(oe.method_open_score.get(METHOD_ID, FAILURE_FLOOR)) if oe is not None else FAILURE_FLOOR
    walls = [ev.wall_seconds for ev in report.evaluated_runs if math.isfinite(ev.wall_seconds)]
    oe_by_case: dict[str, list[Any]] = {}
    if oe is not None:
        for rs in oe.run_scores:
            if rs.method_id == METHOD_ID:
                oe_by_case.setdefault(rs.case_id, []).append(rs)

    subs_by_case: dict[str, list[RunSubmission]] = {}
    for s in submissions or ():
        subs_by_case.setdefault(s.case_id, []).append(s)

    def _se(vals: list[float]) -> float | None:
        if len(vals) < 2:
            return None
        return round(float(np.std(vals, ddof=1) / math.sqrt(len(vals))), 6)

    def num(v: float | None) -> float | None:
        return round(float(v), 6) if v is not None and math.isfinite(float(v)) else None

    # Panel-level SE across replicates using all eligible cases (including sealed holdouts when salted).
    panel_open_score_se: float | None = None
    if oe is not None and n_replicates >= 2 and report.cases:
        weight_by_case = {c.case_id: float(c.weight) for c in report.cases}
        elig_ids = [cid for cid in weight_by_case if (METHOD_ID, cid) in oe.case_summaries]
        w_tot = sum(weight_by_case[cid] for cid in elig_ids)
        if elig_ids and w_tot > 0.0:
            rep_panel_scores: list[float] = []
            for rep in range(n_replicates):
                acc = 0.0
                for cid in elig_ids:
                    by_id = {rs.run_id: rs.open_score for rs in oe_by_case.get(cid, ())}
                    acc += weight_by_case[cid] * float(by_id.get(rep, FAILURE_FLOOR))
                rep_panel_scores.append(acc / w_tot)
            panel_open_score_se = _se(rep_panel_scores)

    per_case = []
    all_case_diags: list[dict[str, Any]] = []
    # Compute RefereeV2 diagnostics across ALL evaluated cases (including sealed holdouts)
    # so the panel-level reliability gate never misses a sealed holdout silent_fail/flagged run.
    sealed_diags: list[dict[str, Any]] = []
    public_ids = {c.case_id for c in cases}
    for rep_case in report.cases:
        cid = rep_case.case_id
        c_runs = [ev for ev in report.evaluated_runs if ev.case_id == cid]
        c_rs = sorted(oe_by_case.get(cid, ()), key=lambda rs: rs.run_id)
        c_meta = {rep: m for (mcid, rep), m in (run_meta or {}).items() if mcid == cid}
        c_diag = _compute_case_referee_diagnostics(subs_by_case.get(cid, []), c_runs, c_rs, c_meta)
        all_case_diags.append(c_diag)
        if cid not in public_ids:
            sealed_diags.append(c_diag)

    public_diag_by_id = {
        rep_case.case_id: c_diag
        for rep_case, c_diag in zip(report.cases, all_case_diags)
        if rep_case.case_id in public_ids
    }

    for case in cases:
        runs = [ev for ev in report.evaluated_runs if ev.case_id == case.case_id]
        summary = report.error_summaries.get((METHOD_ID, case.case_id))
        oe_case = oe.case_summaries.get((METHOD_ID, case.case_id)) if oe is not None else None
        case_walls = [ev.wall_seconds for ev in runs if math.isfinite(ev.wall_seconds)]
        case_rs = sorted(oe_by_case.get(case.case_id, ()), key=lambda rs: rs.run_id)
        by_run_id = {rs.run_id: rs for rs in case_rs}
        raw_rep_scores = [
            float(by_run_id[rep].open_score) if rep in by_run_id else float(FAILURE_FLOOR)
            for rep in range(n_replicates)
        ]
        rep_scores = [round(s, 6) for s in raw_rep_scores]
        ref_mcse_ratio = max((float(rs.ref_mcse_ratio) for rs in case_rs), default=0.0)
        err_floor = oe.config.error_floor if oe is not None else 1e-15
        accuracy_cap = (
            round(float(-math.log10(max(err_floor, 2.0 * ref_mcse_ratio))), 6) if ref_mcse_ratio > 0.0 else None
        )
        mcse_floor_hit = any(
            rs.status == "ok"
            and rs.ref_mcse_ratio > 0.0
            and math.isfinite(rs.normalized_error)
            and rs.normalized_error <= 2.0 * rs.ref_mcse_ratio
            for rs in case_rs
        )
        c_diag = public_diag_by_id[case.case_id]
        med_wall = statistics.median(case_walls) if case_walls else None
        case_sample_s = c_diag["sample_s"] if c_diag["sample_s"] is not None else (
            max(0.0, med_wall - c_diag["warmup_s"])
            if (med_wall is not None and c_diag["warmup_s"] is not None)
            else med_wall
        )
        case_total_s = (med_wall + compile_s) if med_wall is not None else None
        deb_bess = num(summary.debiased_bias_ess) if summary else None
        raw_bess = num(summary.bias_ess) if summary else None
        eff_bess = deb_bess if deb_bess is not None else raw_bess
        bess_per_s = (
            num(eff_bess / case_total_s)
            if (eff_bess is not None and case_total_s is not None and case_total_s > 0.0)
            else None
        )

        per_case.append(
            {
                "case_id": case.case_id,
                "open_score": num(oe_case.mean_open_score) if oe_case is not None else FAILURE_FLOOR,
                "open_score_se": _se(raw_rep_scores),
                "rep_scores": rep_scores,
                "n_crashes": sum(1 for ev in runs if ev.status in CRASH_STATUSES),
                "ref_mcse_ratio": round(ref_mcse_ratio, 6),
                "accuracy_cap": accuracy_cap,
                "mcse_floor_hit": mcse_floor_hit,
                "s_standard": round(
                    float(
                        np.mean(
                            [report.case_pass_rates[(METHOD_ID, case.case_id, b.name, "Standard")] for b in FRONTIER_BUDGETS]
                        )
                    ),
                    6,
                ),
                "wall_s": num(med_wall),
                "compile_s": num(compile_s),
                "warmup_s": num(c_diag["warmup_s"]),
                "sample_s": num(case_sample_s),
                "total_s": num(case_total_s),
                "diagnosis": _diagnose(case, runs),
                "mean_err": num(summary.median_mean_err) if summary else None,
                "spread_err": num(summary.median_spread_err) if summary else None,
                "tail_err": num(summary.median_tail_err) if summary else None,
                "cov_err": num(summary.median_cov_err) if summary else None,
                "asinh_mmd": num(summary.median_mmd) if summary else None,
                "debiased_bias_ess": deb_bess,
                "bias_ess": raw_bess,
                "bias_ess_per_s": bess_per_s,
                "min_ess_bulk": num(c_diag["min_ess_bulk"]),
                "min_ess_tail": num(c_diag["min_ess_tail"]),
                "max_rhat": num(c_diag["max_rhat"]),
                "divergences": c_diag["divergences"],
                "diag_clean": c_diag["diag_clean"],
                "reliability": c_diag["reliability"],
                "flagged_passing": bool(c_diag.get("flagged_passing")),
                "official_record_eligible": c_diag["official_record_eligible"],
                "ebfmi": num(c_diag["ebfmi"]),
                "ebfmi_warning": bool(c_diag["ebfmi_warning"]),
            }
        )

    # Panel-level RefereeV2 & timing aggregates
    wall_med = float(statistics.median(walls)) if walls else 0.0
    total_s_med = wall_med + float(compile_s)
    warmup_med_vals = [d["warmup_s"] for d in all_case_diags if d["warmup_s"] is not None]
    sample_med_vals = [d["sample_s"] for d in all_case_diags if d["sample_s"] is not None]
    ess_bulk_vals = [d["min_ess_bulk"] for d in all_case_diags if d["min_ess_bulk"] is not None]
    ess_tail_vals = [d["min_ess_tail"] for d in all_case_diags if d["min_ess_tail"] is not None]
    rhat_vals = [d["max_rhat"] for d in all_case_diags if d["max_rhat"] is not None]
    div_case_vals = [d["divergences"] for d in all_case_diags if d["divergences"] is not None]
    clean_flags = [d["diag_clean"] for d in all_case_diags if isinstance(d["diag_clean"], bool)]
    ebfmi_case_vals = [d["ebfmi"] for d in all_case_diags if d["ebfmi"] is not None]
    panel_ebfmi = min(ebfmi_case_vals) if ebfmi_case_vals else None

    rel_counts = {k: 0 for k in ("ok", "abstain", "flagged", "error", "timeout", "silent_fail")}
    for d in all_case_diags:
        rel_counts[d["reliability"]] = rel_counts.get(d["reliability"], 0) + 1
    total_cells = len(all_case_diags)
    ok_cells = rel_counts["ok"]
    abstain_cells = rel_counts["abstain"]
    flagged_cells = rel_counts["flagged"]
    silent_fail_cells = rel_counts["silent_fail"]
    flagged_passing_cells = sum(1 for d in all_case_diags if d.get("flagged_passing"))

    # Non-vacuous panel vs single-target official record gate:
    # - Single-target / niche board (total_cells == 1): strict per-case gate (`silent_fail` and
    #   `flagged` both block official niche records).
    # - Multi-target panel (total_cells > 1, e.g. `frontier_v08` / `frontier_v08_fast` / `frontier`):
    #   do NOT collapse the whole panel to `silent_fail` because of an unsolved hard target (which
    #   already pays the accuracy penalty in `open_score`); block official panel records iff
    #   `flagged_passing_cells > 0` (`e <= 1 && !diag_clean` speed-cliff exploit) or 0 healthy cells.
    if total_cells == 0:
        panel_reliability = "flagged"
        panel_record_eligible = False
    elif total_cells == 1:
        panel_reliability = all_case_diags[0]["reliability"]
        panel_record_eligible = is_official_record_eligible(panel_reliability)
    elif flagged_passing_cells > 0:
        panel_reliability = "flagged"
        panel_record_eligible = False
    elif ok_cells == 0 and abstain_cells == 0:
        panel_reliability = (
            "flagged"
            if (flagged_cells > 0 or rel_counts["error"] > 0 or rel_counts["timeout"] > 0)
            else "silent_fail"
        )
        panel_record_eligible = False
    else:
        panel_reliability = "ok" if ok_cells > 0 else "abstain"
        panel_record_eligible = True
    panel_deb_bess = report.geomean_debiased_bias_ess.get(METHOD_ID)
    panel_bess = (
        round(float(report.method_bias_ess[METHOD_ID]), 6)
        if METHOD_ID in report.method_bias_ess and math.isfinite(report.method_bias_ess[METHOD_ID])
        else None
    )
    eff_panel_bess = panel_deb_bess if panel_deb_bess is not None else panel_bess
    panel_bess_per_s = (
        round(float(eff_panel_bess / total_s_med), 6)
        if (eff_panel_bess is not None and total_s_med > 0.0 and math.isfinite(eff_panel_bess))
        else None
    )

    return {
        "primary_score": round(open_score, 6),
        "open_score": round(open_score, 6),
        "open_score_se": panel_open_score_se,
        "s_exploratory": rung("Exploratory"),
        "s_standard": rung("Standard"),
        "s_precision": rung("Precision"),
        "debiased_bias_ess": num(panel_deb_bess),
        "bias_ess": panel_bess,
        "bias_ess_per_s": panel_bess_per_s,
        "min_ess_bulk": num(min(ess_bulk_vals)) if ess_bulk_vals else None,
        "min_ess_tail": num(min(ess_tail_vals)) if ess_tail_vals else None,
        "max_rhat": num(max(rhat_vals)) if rhat_vals else None,
        "divergences": int(sum(div_case_vals)) if div_case_vals else None,
        "diag_clean": (round(float(statistics.mean(clean_flags)), 6) if clean_flags else None),
        "reliability": panel_reliability,
        "reliability_counts": rel_counts,
        "total_cells": total_cells,
        "ok_cells": ok_cells,
        "abstain_cells": abstain_cells,
        "flagged_cells": flagged_cells,
        "silent_fail_cells": silent_fail_cells,
        "flagged_passing_cells": flagged_passing_cells,
        "silent_fail_rate": round(silent_fail_cells / total_cells, 6) if total_cells else 0.0,
        "flagged_rate": round(flagged_cells / total_cells, 6) if total_cells else 0.0,
        "official_record_eligible": panel_record_eligible,
        "ebfmi": num(panel_ebfmi),
        "ebfmi_warning": ebfmi_warning(panel_ebfmi),
        "compile_s": round(float(compile_s), 6),
        "warmup_s": num(statistics.median(warmup_med_vals)) if warmup_med_vals else None,
        "sample_s": num(statistics.median(sample_med_vals)) if sample_med_vals else round(wall_med, 6),
        "total_s": round(total_s_med, 6),
        "wall_s_median": round(wall_med, 6),
        "n_replicates": int(n_replicates),
        "n_ok_runs": sum(1 for ev in report.evaluated_runs if ev.status == "ok"),
        "n_crashes": sum(1 for ev in report.evaluated_runs if ev.status in CRASH_STATUSES),
        "cases": per_case,
        "open_ended": {
            "accuracy_bits": round(float(oe.method_accuracy_bits.get(METHOD_ID, 0.0)), 6) if oe else None,
            "speed_bits": round(float(oe.method_speed_bits.get(METHOD_ID, 0.0)), 6) if oe else None,
            "p10_open_score": round(float(oe.method_p10_open_score.get(METHOD_ID, FAILURE_FLOOR)), 6) if oe else None,
            "open_score_se": panel_open_score_se,
            "failure_floor": FAILURE_FLOOR,
            "reference_budget_s": float(oe.config.reference_budget_s) if oe else DEFAULT_REFERENCE_BUDGET_S,
        },
    }


def evaluate_frontier_submission(
    submission: str | os.PathLike[str] | bytes | None = None,
    *,
    precompiled_binary: str | os.PathLike[str] | None = None,
    suite: str = "frontier",
    language: str | None = None,
    salted: bool = False,
    salt: str | None = None,
    include_holdout: bool | None = None,
    n_replicates: int = 3,
    timeout_s: float | None = None,
    max_evaluations: int | None = None,
    threads: int | None = None,
    strict_sandbox: bool = True,
    pin_cpus: bool = True,
    panel_seed: int = 3200,
) -> dict[str, Any]:
    """Score a sampler on one Frontier board.

    `submission` is a path or the source as bytes: a Python file defining
    `approximate(oracle, budget, rng)`, or a std-only Rust program speaking the `apin-broker`
    protocol. `language` (`python`/`rust`) defaults from the file extension (`python` for bytes).
    A Rust file that fails to compile scores the failure floor with a `compile_error:` diagnosis.
    With `strict_sandbox=True` the worker must get network (unshare) and Landlock confinement or
    this raises; with `strict_sandbox=False` it uses whatever the host offers (local `apin bench`).
    """
    from harness.model_bench import (
        UnconstrainedAffineTransform,
        _derive_keyed_u32,
    )

    if suite not in ALL_BOARD_SPECS:
        raise ValueError(f"unknown Frontier board {suite!r}; expected one of {sorted(ALL_BOARD_SPECS)}")
    if n_replicates < 1:
        raise ValueError("n_replicates must be >= 1")
    pre_bin: Path | None = None
    if precompiled_binary is not None:
        pre_bin = Path(precompiled_binary).resolve()
        if not pre_bin.is_file():
            raise FileNotFoundError(f"precompiled_binary not found: {pre_bin}")
        lang = "rust"
        source = b""
    else:
        if submission is None:
            raise ValueError("either submission or precompiled_binary is required")
        lang = detect_language(submission, language)
        source = submission if isinstance(submission, bytes) else Path(submission).read_bytes()
    key = _resolve_salt(salt) if salted else PUBLIC_KEY
    split = "sealed" if salted else "public"
    from .frontier_stan import salted_affine

    def derive(domain: str, *parts: object) -> int:
        if not salted:
            return _derive_keyed_u32(domain, suite, split, key, *parts)
        message = json.dumps([domain, suite, split, *parts], separators=(",", ":")).encode()
        return int.from_bytes(hmac.digest(key.encode(), message, "sha256")[:4], "big")

    use_holdout = bool(salted) if include_holdout is None else bool(include_holdout)
    cases = build_frontier_board_panel(suite, seed=panel_seed, salted=salted, include_holdout=use_holdout)
    budget_cfg = resolve_suite_budget(
        suite, timeout_s=timeout_s, max_evaluations=max_evaluations, threads=threads
    )
    eff_timeout = float(budget_cfg["max_seconds"])
    eff_max_evals = int(budget_cfg["max_evaluations"])
    eff_threads = int(budget_cfg["threads"])

    submissions: list[RunSubmission] = []
    compile_error: str | None = None
    compile_s = 0.0
    raw_run_meta: dict[tuple[str, int], dict[str, Any]] = {}
    rep_run_meta: dict[tuple[str, int], dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="apin_frontier_") as tmp, _pinned_to_cpus(pin_cpus, n_cpus=eff_threads) as cpu:
        if pre_bin is not None:
            run_one = _broker_runner(
                pre_bin,
                lang="rust",
                timeout_s=eff_timeout,
                strict_sandbox=strict_sandbox,
                workers=eff_threads,
                max_evaluations=eff_max_evals,
                run_meta_out=raw_run_meta,
            )
        else:
            sub_file = Path(tmp) / ("submission.rs" if lang == "rust" else "submission.py")
            sub_file.write_bytes(source)

            run_one = _broker_runner(
                sub_file,
                lang="python",
                timeout_s=eff_timeout,
                strict_sandbox=strict_sandbox,
                workers=eff_threads,
                max_evaluations=eff_max_evals,
                run_meta_out=raw_run_meta,
            )
            if lang == "rust":
                build_dir = Path(tmp) / "build"
                build_dir.mkdir()
                bin_path = build_dir / "submission_bin"
                t_c0 = time.perf_counter()
                compile_error = _compile_rust(sub_file, bin_path, strict_sandbox=strict_sandbox)
                compile_s = max(0.0, time.perf_counter() - t_c0)
                if compile_error is None:
                    run_one = _broker_runner(
                        bin_path,
                        lang="rust",
                        timeout_s=eff_timeout,
                        strict_sandbox=strict_sandbox,
                        workers=eff_threads,
                        max_evaluations=eff_max_evals,
                        run_meta_out=raw_run_meta,
                    )

        for case in cases:
            if salted:
                # Use the suite's full HMAC seed for A and b. Worker seeds are independent.
                secret = hmac.digest(key.encode(), f"apin:challenge:{suite}".encode(), "sha256")
                a, b, logdet = salted_affine(case.case_id, case.target.dim, secret, panel_seed)
                transform = UnconstrainedAffineTransform(a, b, log_abs_det_A=logdet)
            else:
                transform = UnconstrainedAffineTransform.from_seed(
                    case.target.dim, derive("apin:frontier-transform", case.case_id)
                )
            for rep in range(n_replicates):
                if compile_error is not None:
                    outcome: RunOutcome = ("invalid", math.inf, None, None, f"compile_error: {compile_error}")
                    rmeta: dict[str, Any] = {}
                else:
                    worker_tmp = Path(tmp) / f"{case.case_id}_{rep}"
                    worker_tmp.mkdir()
                    rep_seed = derive("apin:frontier-worker", case.case_id, rep)
                    outcome = run_one(case, transform, rep_seed, worker_tmp)
                    rmeta = raw_run_meta.get((case.case_id, rep_seed), {})
                rep_run_meta[(case.case_id, rep)] = rmeta
                status, wall_s, draws, log_w, err = outcome
                chains_arr: np.ndarray | None = None
                n_ch = int(rmeta.get("n_chains") or 1)
                if draws is not None and draws.ndim == 2 and n_ch >= 2 and draws.shape[0] % n_ch == 0:
                    chains_arr = draws.reshape(n_ch, draws.shape[0] // n_ch, draws.shape[1])
                submissions.append(
                    RunSubmission(
                        case_id=case.case_id,
                        method_id=METHOD_ID,
                        run_id=rep,
                        wall_seconds=wall_s,
                        status=status,  # type: ignore[arg-type]
                        draws=draws,
                        log_weights=log_w,
                        oracle_counts=dict(rmeta.get("oracle_counts") or {}),
                        chains=chains_arr,
                        error=err,
                    )
                )

    report = score_benchmark(
        [c.case_spec for c in cases],
        submissions,
        budgets=FRONTIER_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=n_replicates,
        fixed_standard_panel=True,
    )
    sealed_ids = V08_SEALED_HOLDOUT_CASE_IDS if suite in V08_BOARD_SPECS else FRONTIER_SEALED_HOLDOUT_CASE_IDS
    public = [c for c in cases if c.case_id not in sealed_ids]
    result = _summarize(
        report,
        public,
        n_replicates,
        submissions=submissions,
        run_meta=rep_run_meta,
        compile_s=compile_s,
    )
    result["n_cases"] = len(cases)
    spec = ALL_BOARD_SPECS[suite]
    if use_holdout and spec.is_generalist:
        # Aggregate unrounded scores. Never pass sealed rows to the result formatter.
        assert report.open_ended is not None
        for split_name, ids in (
            ("public", spec.case_ids),
            ("holdout", sealed_ids),
        ):
            scores = [report.open_ended.case_summaries[(METHOD_ID, cid)].mean_open_score for cid in ids]
            passes = [report.case_pass_rates[(METHOD_ID, cid, b.name, "Standard")] for cid in ids for b in FRONTIER_BUDGETS]
            result["open_ended"][f"{split_name}_open_score"] = round(statistics.mean(scores), 6)
            result["open_ended"][f"{split_name}_s_standard"] = round(statistics.mean(passes), 6)
    if compile_error is not None:
        for c in result["cases"]:
            c["diagnosis"] = f"compile_error: {compile_error}"
    result.update(
        {
            "suite": suite,
            "label": spec.label,
            "language": lang,
            "salted": bool(salted),
            "pinned_cpu": cpu,
            "budget": budget_cfg,
        }
    )
    return result


def _case_crash_count(case: dict[str, Any], n_reps: int) -> int:
    if isinstance(case.get("n_crashes"), int):
        return int(case["n_crashes"])
    diag = str(case.get("diagnosis") or "").lower()
    if diag.startswith(("timeout", "crash", "oom", "invalid", "missing", "compile_error", "error:")):
        return max(1, n_reps)
    return 0


def _total_crash_count(result: dict[str, Any]) -> int:
    if isinstance(result.get("n_crashes"), int):
        return int(result["n_crashes"])
    n_reps = int(result.get("n_replicates") or 1)
    cases = result.get("cases") or []
    return sum(_case_crash_count(c, n_reps) for c in cases if isinstance(c, dict))


def _paired_se(deltas: list[float]) -> float | None:
    if len(deltas) < 2:
        return None
    return round(float(np.std(deltas, ddof=1) / math.sqrt(len(deltas))), 6)


def compare_frontier_paired(
    cand_result: dict[str, Any],
    inc_result: dict[str, Any],
    *,
    salt_label: str = "public",
    panel_seed: int | None = None,
) -> dict[str, Any]:
    """Compute paired per-case and overall replicate deltas between candidate and incumbent.

    **Local screening promotion rule** (distinct from official record confirmation):
      - ``mean_delta > paired_se`` (or ``mean_delta > 0.0`` when ``paired_se`` is ``None``)
      - zero Standard regressions (no case where ``cand s_standard < inc s_standard``)
      - ``candidate_crashes <= incumbent_crashes``
      - clean reliability gate (candidate is not ``silent_fail`` or ``flagged`` when reliability is reported)

    Passing local screening marks ``promoted=True`` / ``screening_promoted=True`` only;
    **official record promotion** additionally requires independent fresh-seed verifier
    confirmation + clean ``RefereeV2`` reliability gate to prevent selection-bias false positives.
    """
    cand_by_id = {c["case_id"]: c for c in cand_result.get("cases") or [] if isinstance(c, dict) and "case_id" in c}
    inc_by_id = {c["case_id"]: c for c in inc_result.get("cases") or [] if isinstance(c, dict) and "case_id" in c}
    shared_ids = [cid for cid in cand_by_id if cid in inc_by_id]
    if not shared_ids:
        raise ValueError("candidate and incumbent results share no comparable cases")

    n_reps = min(
        int(cand_result.get("n_replicates") or 1),
        int(inc_result.get("n_replicates") or 1),
    )

    per_case: list[dict[str, Any]] = []
    rep_deltas_matrix: list[list[float]] = []
    n_regressions = 0
    n_crash_regressions = 0
    n_standard_regressions = 0
    bess_ratios: list[float] = []

    for cid in shared_ids:
        cc = cand_by_id[cid]
        ic = inc_by_id[cid]
        c_scores_raw = cc.get("rep_scores")
        i_scores_raw = ic.get("rep_scores")
        if isinstance(c_scores_raw, list) and isinstance(i_scores_raw, list) and len(c_scores_raw) >= n_reps and len(i_scores_raw) >= n_reps:
            c_reps = [float(c_scores_raw[r]) for r in range(n_reps)]
            i_reps = [float(i_scores_raw[r]) for r in range(n_reps)]
        else:
            c_reps = [float(cc.get("open_score", FAILURE_FLOOR))] * n_reps
            i_reps = [float(ic.get("open_score", FAILURE_FLOOR))] * n_reps
        deltas = [round(c - i, 6) for c, i in zip(c_reps, i_reps)]
        rep_deltas_matrix.append([c - i for c, i in zip(c_reps, i_reps)])
        case_mean_delta = float(statistics.mean(c - i for c, i in zip(c_reps, i_reps)))
        c_crashes = _case_crash_count(cc, n_reps)
        i_crashes = _case_crash_count(ic, n_reps)
        crash_regressed = c_crashes > i_crashes
        c_std = cc.get("s_standard")
        i_std = ic.get("s_standard")
        standard_regressed = bool(
            isinstance(c_std, (int, float))
            and isinstance(i_std, (int, float))
            and float(c_std) < float(i_std) - 1e-9
        )
        regressed = case_mean_delta < 0.0
        if regressed:
            n_regressions += 1
        if crash_regressed:
            n_crash_regressions += 1
        if standard_regressed:
            n_standard_regressions += 1
        c_bess = cc.get("debiased_bias_ess") if cc.get("debiased_bias_ess") is not None else cc.get("bias_ess")
        i_bess = ic.get("debiased_bias_ess") if ic.get("debiased_bias_ess") is not None else ic.get("bias_ess")
        case_bess_ratio = (
            round(float(c_bess) / float(i_bess), 6)
            if (isinstance(c_bess, (int, float)) and isinstance(i_bess, (int, float)) and float(c_bess) > 0 and float(i_bess) > 0)
            else None
        )
        if case_bess_ratio is not None:
            bess_ratios.append(case_bess_ratio)
        per_case.append(
            {
                "case_id": cid,
                "cand_open_score": round(float(cc.get("open_score", FAILURE_FLOOR)), 6),
                "inc_open_score": round(float(ic.get("open_score", FAILURE_FLOOR)), 6),
                "mean_delta": round(case_mean_delta, 6),
                "paired_se": _paired_se([c - i for c, i in zip(c_reps, i_reps)]),
                "rep_deltas": deltas,
                "cand_s_standard": round(float(c_std), 6) if isinstance(c_std, (int, float)) else None,
                "inc_s_standard": round(float(i_std), 6) if isinstance(i_std, (int, float)) else None,
                "paired_bias_ess_ratio": case_bess_ratio,
                "cand_crashes": c_crashes,
                "inc_crashes": i_crashes,
                "regressed": regressed,
                "standard_regressed": standard_regressed,
                "crash_regressed": crash_regressed,
            }
        )

    rep_deltas_raw = [
        float(statistics.mean(rep_deltas_matrix[k][r] for k in range(len(shared_ids))))
        for r in range(n_reps)
    ]
    mean_delta = float(statistics.mean(rep_deltas_raw))
    paired_se = _paired_se(rep_deltas_raw)
    cand_crashes = _total_crash_count(cand_result)
    inc_crashes = _total_crash_count(inc_result)
    cand_open = float(cand_result.get("open_score", FAILURE_FLOOR))
    inc_open = float(inc_result.get("open_score", FAILURE_FLOOR))
    cand_reliability = cand_result.get("reliability")
    cand_flagged_passing = int(cand_result.get("flagged_passing_cells") or 0)
    cand_record_eligible = bool(
        cand_result.get(
            "official_record_eligible",
            cand_flagged_passing == 0 and is_official_record_eligible(cand_reliability),
        )
    )
    beats_se = (mean_delta > float(paired_se)) if paired_se is not None else (mean_delta > 0.0)
    promoted = bool(
        beats_se
        and cand_crashes <= inc_crashes
        and n_standard_regressions == 0
        and cand_record_eligible
    )
    median_bess_ratio = round(float(statistics.median(bess_ratios)), 6) if bess_ratios else None

    return {
        "suite": cand_result.get("suite"),
        "salt": salt_label,
        "salted": bool(cand_result.get("salted")),
        "panel_seed": panel_seed,
        "n_replicates": n_reps,
        "n_cases_compared": len(shared_ids),
        "cand_language": cand_result.get("language"),
        "inc_language": inc_result.get("language"),
        "cand_open_score": round(cand_open, 6),
        "inc_open_score": round(inc_open, 6),
        "panel_delta": round(cand_open - inc_open, 6),
        "mean_delta": round(mean_delta, 6),
        "paired_se": paired_se,
        "paired_bias_ess_ratio": median_bess_ratio,
        "rep_deltas": [round(d, 6) for d in rep_deltas_raw],
        "candidate_crashes": cand_crashes,
        "incumbent_crashes": inc_crashes,
        "n_regressions": n_regressions,
        "n_standard_regressions": n_standard_regressions,
        "n_crash_regressions": n_crash_regressions,
        "cand_reliability": cand_reliability,
        "cand_official_record_eligible": cand_record_eligible,
        "promoted": promoted,
        "screening_promoted": promoted,
        "official_confirmation_required": True,
        "cases": per_case,
    }


def evaluate_paired_frontier(
    candidate: str | os.PathLike[str] | bytes,
    incumbent: str | os.PathLike[str] | bytes,
    *,
    suite: str = "frontier",
    salt_spec: str = "public",
    include_holdout: bool = False,
    n_replicates: int = 3,
    timeout_s: float = 15.0,
    strict_sandbox: bool = False,
    pin_cpus: bool = True,
    panel_seed: int = 3200,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate candidate and incumbent under the exact same ``(salt, suite, reps, seed)``."""
    salted, salt_key, salt_label = resolve_bench_salt(salt_spec)
    common: dict[str, Any] = {
        "suite": suite,
        "salted": salted,
        "salt": salt_key,
        "include_holdout": bool(include_holdout),
        "n_replicates": n_replicates,
        "timeout_s": timeout_s,
        "strict_sandbox": strict_sandbox,
        "pin_cpus": pin_cpus,
        "panel_seed": panel_seed,
    }
    inc_result = evaluate_frontier_submission(incumbent, **common)
    cand_result = evaluate_frontier_submission(candidate, **common)
    paired = compare_frontier_paired(cand_result, inc_result, salt_label=salt_label, panel_seed=panel_seed)
    cand_result["salt"] = salt_label
    cand_result["paired_comparison"] = paired
    return cand_result, inc_result, paired


def format_paired_comparison(paired: dict[str, Any]) -> str:
    """Render a crisp paired candidate-vs-incumbent comparison summary."""
    se = paired.get("paired_se")
    se_str = f" ± {se:.3f}" if se is not None else ""
    salt_disp = str(paired.get("salt") or "public")
    if len(salt_disp) > 16:
        salt_disp = f"{salt_disp[:12]}..."
    verdict = "PROMOTED (local screening; official confirmation required)" if paired.get("promoted") else "NOT PROMOTED"
    std_reg = int(paired.get("n_standard_regressions") or 0)
    ratio = paired.get("paired_bias_ess_ratio")
    ratio_str = f"   Bias-ESS ratio={ratio:.2f}x" if isinstance(ratio, (int, float)) else ""
    lines = [
        (
            f"Paired bench [{paired.get('suite')}]  "
            f"cand={paired.get('cand_language')} vs inc={paired.get('inc_language')}  "
            f"reps={paired.get('n_replicates')}  salt={salt_disp}"
        ),
        (
            f"  cand={paired['cand_open_score']:+.3f}   inc={paired['inc_open_score']:+.3f}   "
            f"mean_delta={paired['mean_delta']:+.3f}{se_str}{ratio_str}   "
            f"crashes={paired['candidate_crashes']}/{paired['incumbent_crashes']}   "
            f"std_reg={std_reg}   regressions={paired['n_regressions']}   => {verdict}"
        ),
        "",
        f"  {'case':<26} {'cand':>8} {'inc':>8} {'delta':>8} {'se':>7} {'crash':>7}  flag",
    ]

    def fmt(v: float | None, spec: str) -> str:
        return format(v, spec) if v is not None else "-"

    for c in paired.get("cases") or []:
        flag = ""
        if c.get("crash_regressed"):
            flag = "CRASH+"
        elif c.get("standard_regressed"):
            flag = "STD_REG"
        elif c.get("regressed"):
            flag = "reg"
        elif c.get("mean_delta", 0.0) > 0.0:
            flag = "+"
        lines.append(
            f"  {c['case_id']:<26} {fmt(c['cand_open_score'], '+8.3f'):>8} {fmt(c['inc_open_score'], '+8.3f'):>8} "
            f"{fmt(c['mean_delta'], '+8.3f'):>8} {fmt(c.get('paired_se'), '7.3f'):>7} "
            f"{c['cand_crashes']}/{c['inc_crashes']:<5} {flag}"
        )
    return "\n".join(lines)


def format_frontier_result(result: dict[str, Any]) -> str:
    """Render a crisp text table of a `evaluate_frontier_submission` result."""
    se = result.get("open_score_se")
    se_str = f" ± {se:.3f}" if se is not None else ""
    rel = result.get("reliability") or "unknown"
    rec_tag = "" if result.get("official_record_eligible", True) else "  [RECORD-INELIGIBLE]"
    bess = result.get("debiased_bias_ess") if result.get("debiased_bias_ess") is not None else result.get("bias_ess")
    bess_s = f"{bess:.1f}" if isinstance(bess, (int, float)) else "-"
    bess_rate = result.get("bias_ess_per_s")
    rate_s = f"{bess_rate:.1f}/s" if isinstance(bess_rate, (int, float)) else "-"
    ebulk = result.get("min_ess_bulk")
    ebulk_s = f"{ebulk:.1f}" if isinstance(ebulk, (int, float)) else "-"
    rhat = result.get("max_rhat")
    rhat_s = f"{rhat:.3f}" if isinstance(rhat, (int, float)) else "-"
    ebfmi = result.get("ebfmi")
    ebfmi_s = (
        f"   E-BFMI={ebfmi:.2f}" + (" [WARN < 0.3]" if result.get("ebfmi_warning") else "")
        if isinstance(ebfmi, (int, float))
        else ""
    )
    comp_s = float(result.get("compile_s") or 0.0)
    tot_s = float(result.get("total_s") or result.get("wall_s_median") or 0.0)
    tot_cells = int(result.get("total_cells") or len(result.get("cases") or []))
    sf_cells = int(result.get("silent_fail_cells") or 0)
    fl_cells = int(result.get("flagged_cells") or 0)
    fp_cells = int(result.get("flagged_passing_cells") or 0)
    cell_rel_s = (
        f"   silent_fail={sf_cells}/{tot_cells}   flagged={fl_cells}/{tot_cells} (passing_flagged={fp_cells})"
        if tot_cells > 1
        else ""
    )
    lines = [
        (
            f"Board {result['suite']} ({result['label']})  {result.get('language', 'python')}  reps={result['n_replicates']}"
            + ("  [salted]" if result.get("salted") else "  [public transforms]")
        ),
        f"  open_score = {result['open_score']:+.3f}{se_str}   reliability={rel}{rec_tag}{cell_rel_s}   (primary, higher is better, floor {FAILURE_FLOOR:+.0f})",
        (
            f"  S(b, Standard) = {result['s_standard']:.3f}   Exploratory = {result['s_exploratory']:.3f}"
            f"   Precision = {result['s_precision']:.3f}   wall={result['wall_s_median']:.2f}s (compile={comp_s:.2f}s, total={tot_s:.2f}s)"
        ),
        f"  Bias-ESS={bess_s} ({rate_s})   min_ess_bulk={ebulk_s}   max_rhat={rhat_s}{ebfmi_s}",
        "",
        f"  {'case':<24} {'open_score':>10} {'S_std':>6} {'wall_s':>7} {'mean_err':>9} {'spread':>7} {'tail':>6}  diagnosis",
    ]

    def fmt(v: float | None, spec: str) -> str:
        return format(v, spec) if v is not None else "-"

    for c in result["cases"]:
        diag = str(c["diagnosis"])
        if c.get("mcse_floor_hit"):
            cap = c.get("accuracy_cap")
            cap_str = f" cap={cap:+.3f}" if cap is not None else ""
            diag = f"{diag} [MCSE-FLOOR{cap_str}]"
        if c.get("ebfmi_warning"):
            diag = f"{diag} [E-BFMI<0.3]"
        lines.append(
            f"  {c['case_id']:<24} {fmt(c['open_score'], '+10.3f'):>10} {c['s_standard']:>6.2f} "
            f"{fmt(c['wall_s'], '7.2f'):>7} {fmt(c['mean_err'], '9.3f'):>9} {fmt(c['spread_err'], '7.3f'):>7} "
            f"{fmt(c['tail_err'], '6.3f'):>6}  {diag}"
        )
    return "\n".join(lines)


__all__ = [
    "CRASH_STATUSES",
    "DRAWS_PER_RUN",
    "EBFMI_WARNING_THRESHOLD",
    "FAILURE_FLOOR",
    "FRONTIER_BUDGETS",
    "INELIGIBLE_RELIABILITIES",
    "LANGUAGES",
    "MAX_DRAWS_PER_RUN",
    "compare_frontier_paired",
    "detect_language",
    "evaluate_frontier_submission",
    "evaluate_paired_frontier",
    "format_frontier_result",
    "format_paired_comparison",
    "is_official_record_eligible",
    "resolve_bench_salt",
    "resolve_suite_budget",
]
