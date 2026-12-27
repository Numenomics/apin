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
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import DEFAULT_RUNGS, BudgetSpec, RunSubmission
from .panels import (
    ALL_BOARD_SPECS,
    FRONTIER_BOARD_SPECS,
    FRONTIER_SEALED_HOLDOUT_CASE_IDS,
    OPEN_ENDED_FRONTIER_SUITES,
    V08_BOARD_SPECS,
    PanelCase,
    build_frontier_board_panel,
)
from .v08_suite import V08_SEALED_HOLDOUT_CASE_IDS
from .scorer import EvaluatedRun, ScorecardReport, score_benchmark

FRONTIER_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec("b_fast", 1.0, 1.0),
    BudgetSpec("b_std", 5.0, 1.0),
    BudgetSpec("b_high", 15.0, 1.0),
)
FAILURE_FLOOR = -8.0
PUBLIC_KEY = "public-frontier-v1"
METHOD_ID = "candidate"
LANGUAGES = ("python", "rust")
CRASH_STATUSES = ("timeout", "crash", "oom", "invalid", "missing")
RUSTC_TIMEOUT_S = 30.0
MAX_DRAWS_PER_RUN = 8000
DRAWS_PER_RUN = MAX_DRAWS_PER_RUN  # backwards-compatible alias
NATIVE_MAX_EVALUATIONS = 100_000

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


def _broker_runner(
    target_path_or_bin: Path, *, lang: str, timeout_s: float, strict_sandbox: bool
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
            workers=1,
            max_draws=MAX_DRAWS_PER_RUN,
            max_evaluations=NATIVE_MAX_EVALUATIONS,
            max_seconds=timeout_s,
            seed=rep_seed,
            strict_sandbox=strict_sandbox,
        )
        if lang == "rust":
            res = run_native_executable_via_broker(target_path_or_bin, **common)
        else:
            res = run_python_submission_via_broker(target_path_or_bin, **common)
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


@contextlib.contextmanager
def _pinned_to_one_cpu(enabled: bool) -> Iterator[int | None]:
    """Pin this process (and so every worker it spawns) to one CPU; no-op where unsupported.

    Spreads concurrent benchmark sessions across available CPUs via PID modulo while
    still confining each session strictly to a single logical core (`cpu-1`).
    """
    if not enabled or not hasattr(os, "sched_setaffinity"):
        yield None
        return
    try:
        before = os.sched_getaffinity(0)
        ordered = sorted(before)
        if not ordered:
            yield None
            return
        cpu = ordered[os.getpid() % len(ordered)]
        os.sched_setaffinity(0, {cpu})
    except OSError:
        yield None
        return
    try:
        yield cpu
    finally:
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, before)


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


def _summarize(report: ScorecardReport, cases: list[PanelCase], n_replicates: int) -> dict[str, Any]:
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

    def _se(vals: list[float]) -> float | None:
        if len(vals) < 2:
            return None
        return round(float(np.std(vals, ddof=1) / math.sqrt(len(vals))), 6)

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

        def num(v: float | None) -> float | None:
            return round(float(v), 6) if v is not None and math.isfinite(float(v)) else None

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
                "wall_s": num(statistics.median(case_walls)) if case_walls else None,
                "diagnosis": _diagnose(case, runs),
                "mean_err": num(summary.median_mean_err) if summary else None,
                "spread_err": num(summary.median_spread_err) if summary else None,
                "tail_err": num(summary.median_tail_err) if summary else None,
                "cov_err": num(summary.median_cov_err) if summary else None,
                "asinh_mmd": num(summary.median_mmd) if summary else None,
                "debiased_bias_ess": num(summary.debiased_bias_ess) if summary else None,
                "bias_ess": num(summary.bias_ess) if summary else None,
            }
        )
    return {
        "primary_score": round(open_score, 6),
        "open_score": round(open_score, 6),
        "open_score_se": panel_open_score_se,
        "s_exploratory": rung("Exploratory"),
        "s_standard": rung("Standard"),
        "s_precision": rung("Precision"),
        "debiased_bias_ess": report.geomean_debiased_bias_ess.get(METHOD_ID),
        "bias_ess": (
            round(float(report.method_bias_ess[METHOD_ID]), 6)
            if METHOD_ID in report.method_bias_ess and math.isfinite(report.method_bias_ess[METHOD_ID])
            else None
        ),
        "wall_s_median": round(float(statistics.median(walls)), 6) if walls else 0.0,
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
    timeout_s: float = 15.0,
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

    submissions: list[RunSubmission] = []
    compile_error: str | None = None
    with tempfile.TemporaryDirectory(prefix="apin_frontier_") as tmp, _pinned_to_one_cpu(pin_cpus) as cpu:
        if pre_bin is not None:
            run_one = _broker_runner(pre_bin, lang="rust", timeout_s=timeout_s, strict_sandbox=strict_sandbox)
        else:
            sub_file = Path(tmp) / ("submission.rs" if lang == "rust" else "submission.py")
            sub_file.write_bytes(source)

            run_one = _broker_runner(sub_file, lang="python", timeout_s=timeout_s, strict_sandbox=strict_sandbox)
            if lang == "rust":
                build_dir = Path(tmp) / "build"
                build_dir.mkdir()
                bin_path = build_dir / "submission_bin"
                compile_error = _compile_rust(sub_file, bin_path, strict_sandbox=strict_sandbox)
                if compile_error is None:
                    run_one = _broker_runner(bin_path, lang="rust", timeout_s=timeout_s, strict_sandbox=strict_sandbox)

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
                else:
                    worker_tmp = Path(tmp) / f"{case.case_id}_{rep}"
                    worker_tmp.mkdir()
                    rep_seed = derive("apin:frontier-worker", case.case_id, rep)
                    outcome = run_one(case, transform, rep_seed, worker_tmp)
                status, wall_s, draws, log_w, err = outcome
                submissions.append(
                    RunSubmission(
                        case_id=case.case_id,
                        method_id=METHOD_ID,
                        run_id=rep,
                        wall_seconds=wall_s,
                        status=status,  # type: ignore[arg-type]
                        draws=draws,
                        log_weights=log_w,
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
    result = _summarize(report, public, n_replicates)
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

    Promotion rule: ``mean_delta > 0.0 and candidate_crashes <= incumbent_crashes``
    (intentionally no static 2-sigma inner commit gate).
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
        regressed = case_mean_delta < 0.0
        if regressed:
            n_regressions += 1
        if crash_regressed:
            n_crash_regressions += 1
        per_case.append(
            {
                "case_id": cid,
                "cand_open_score": round(float(cc.get("open_score", FAILURE_FLOOR)), 6),
                "inc_open_score": round(float(ic.get("open_score", FAILURE_FLOOR)), 6),
                "mean_delta": round(case_mean_delta, 6),
                "paired_se": _paired_se([c - i for c, i in zip(c_reps, i_reps)]),
                "rep_deltas": deltas,
                "cand_crashes": c_crashes,
                "inc_crashes": i_crashes,
                "regressed": regressed,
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
    promoted = bool(mean_delta > 0.0 and cand_crashes <= inc_crashes)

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
        "rep_deltas": [round(d, 6) for d in rep_deltas_raw],
        "candidate_crashes": cand_crashes,
        "incumbent_crashes": inc_crashes,
        "n_regressions": n_regressions,
        "n_crash_regressions": n_crash_regressions,
        "promoted": promoted,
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
    verdict = "PROMOTED" if paired.get("promoted") else "NOT PROMOTED"
    lines = [
        (
            f"Paired bench [{paired.get('suite')}]  "
            f"cand={paired.get('cand_language')} vs inc={paired.get('inc_language')}  "
            f"reps={paired.get('n_replicates')}  salt={salt_disp}"
        ),
        (
            f"  cand={paired['cand_open_score']:+.3f}   inc={paired['inc_open_score']:+.3f}   "
            f"mean_delta={paired['mean_delta']:+.3f}{se_str}   "
            f"crashes={paired['candidate_crashes']}/{paired['incumbent_crashes']}   "
            f"regressions={paired['n_regressions']}   => {verdict}"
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
    lines = [
        (
            f"Board {result['suite']} ({result['label']})  {result.get('language', 'python')}  reps={result['n_replicates']}"
            + ("  [salted]" if result.get("salted") else "  [public transforms]")
        ),
        f"  open_score = {result['open_score']:+.3f}{se_str}   (primary, higher is better, floor {FAILURE_FLOOR:+.0f})",
        (
            f"  S(b, Standard) = {result['s_standard']:.3f}   Exploratory = {result['s_exploratory']:.3f}"
            f"   Precision = {result['s_precision']:.3f}   median wall = {result['wall_s_median']:.2f}s"
        ),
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
        lines.append(
            f"  {c['case_id']:<24} {fmt(c['open_score'], '+10.3f'):>10} {c['s_standard']:>6.2f} "
            f"{fmt(c['wall_s'], '7.2f'):>7} {fmt(c['mean_err'], '9.3f'):>9} {fmt(c['spread_err'], '7.3f'):>7} "
            f"{fmt(c['tail_err'], '6.3f'):>6}  {diag}"
        )
    return "\n".join(lines)


__all__ = [
    "CRASH_STATUSES",
    "DRAWS_PER_RUN",
    "FAILURE_FLOOR",
    "FRONTIER_BUDGETS",
    "LANGUAGES",
    "MAX_DRAWS_PER_RUN",
    "compare_frontier_paired",
    "detect_language",
    "evaluate_frontier_submission",
    "evaluate_paired_frontier",
    "format_frontier_result",
    "format_paired_comparison",
    "resolve_bench_salt",
]
