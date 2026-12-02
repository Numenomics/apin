"""Fast (<2-minute) development screen before committing to a full graded evaluation or real-posterior gate.

Exercises the actual submission file through:
  1. AST import lint & confined child load check,
  2. Isolated 3-process ABI + frozen tuning + 5-step bit-exact replay & call-count parity,
  3. Compact 4-target rotated geometry panel (`16 chains x 24 steps`, fail-fast option),
  4. Optional Simulation-Based Calibration (`--sbc`) on fresh prior-simulated logistic posteriors.

This screen is strictly for rapid developer/agent iteration and never produces an official
speed-up or frontier qualification.

Lane O (Track O) is dispatched first, before any legacy stage: it runs the Pass 1 diagnostic
evaluation (`v2_eval.evaluate_track_o`) on Stan targets through the confined worker
(`harness/v2_ipc.py`) under the host evaluation lock, and returns its V2EvalReport.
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
from typing import Any

from . import grade, invariance, ipc, logdensity, ns, shapes, v2_eval, v2_ipc, worker_env

TRACK_O_LANES = ("O", "C1", "C2", "C3")  # v2 lanes: isolated Stan-panel evaluation (harness/v2_lanes.py)
SBC_BUDGET = v2_eval.ApproxBudget(max_draws=120, max_evaluations=200_000, max_seconds=30.0)


def run_track_o_screen(
    submission: Path,
    *,
    models: list[str] | tuple[str, ...] = v2_eval.DEFAULT_O_MODELS,
    reps: int = 2,
    budget: v2_eval.ApproxBudget = v2_eval.DEFAULT_O_BUDGET,
    seed: int = v2_eval.DEFAULT_PANEL_SEED,
    use_queue: bool = True,
    lane: str = "O",
) -> v2_eval.V2EvalReport:
    """v2 lane screen (O, C1, C2, C3): the diagnostic evaluation, isolated, under the host lock once.

    Raises SetupError when this machine cannot measure the models (no candidate verdict)."""
    return v2_eval.evaluate_lane_v2(lane, submission, models, reps=reps, budget=budget, panel_seed=seed,
                                    use_queue=use_queue, job=f"screen:{lane}")


def run_screen(
    submission: Path,
    *,
    lane: str | None = None,
    seed: int = 20261202,
    dim: int = 6,
    n_chains: int = 16,
    k_steps: int = 24,
    adapt_draws: int = 80,
    run_sbc: bool = False,
    sbc_datasets: int = 16,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Run a fast multi-stage diagnostic screen on a submission file.

    Lane O returns `run_track_o_screen(...).to_dict()` instead (see the module docstring).
    Every other lane runs in a supervisor process (`run_legacy_screen_supervised`)."""
    from .real_gate import SetupError

    if lane in TRACK_O_LANES:
        return run_track_o_screen(Path(submission), seed=seed, lane=lane).to_dict()
    bad = legacy_arg_error(lane=lane, seed=seed, dim=dim, n_chains=n_chains, k_steps=k_steps,
                           adapt_draws=adapt_draws, sbc_datasets=sbc_datasets)
    if bad:
        raise SetupError(f"unusable screen argument: {bad}")
    try:
        sub = Path(submission).expanduser().resolve()
        found = sub.is_file()
    except (OSError, RuntimeError) as exc:
        raise SetupError(f"submission path unusable: {submission}: {exc}") from exc
    if not found:
        raise SetupError(f"submission file not found: {sub}")
    try:
        snap_dir = tempfile.TemporaryDirectory(prefix="apin-screen-src-")
    except OSError as exc:
        raise SetupError(f"cannot create a snapshot directory: {exc}") from exc
    with snap_dir as tmp:
        # every stage runs one snapshot of the file (v2_ipc.snapshot_source), even if it is edited meanwhile
        snap, digest = v2_ipc.snapshot_source(sub, Path(tmp))
        args = {"submission": str(snap), "lane": lane, "seed": seed, "dim": dim,
                "n_chains": n_chains, "k_steps": k_steps, "adapt_draws": adapt_draws, "run_sbc": run_sbc,
                "sbc_datasets": sbc_datasets, "fail_fast": fail_fast}
        with v2_eval.host_slot(f"screen:{lane or 'legacy'}:{sub.name}"):
            res = run_legacy_screen_supervised(args)
    res["submission"], res["source_sha256"] = str(sub), digest
    return res


LEGACY_LANES = ("A0", "A1", "A2", "A3", "A4")
# Ranges the legacy stages accept: their trusted targets and seed sequences need these.
_LEGACY_RANGES = {"seed": (0, 2**31 - 1000), "dim": (2, 512), "n_chains": (2, 4096), "k_steps": (1, 100_000),
                  "adapt_draws": (0, 1_000_000), "sbc_datasets": (2, 10_000)}


def legacy_arg_error(*, lane: str | None, **values: int) -> str | None:
    """The first unusable legacy screen argument, or None. Checked before any lock or process."""
    if lane is not None and lane not in LEGACY_LANES:
        return f"lane {lane!r} has no legacy screen (lanes: {', '.join(LEGACY_LANES + TRACK_O_LANES)})"
    for name, v in values.items():
        lo, hi = _LEGACY_RANGES[name]
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            return f"{name} must be an integer in [{lo}, {hi}] (got {v!r})"
    return None


LEGACY_SCREEN_TIMEOUT_S = 1800.0
_RESULT_MARK = "APIN_SCREEN_RESULT "


def _supervisor_command(args: dict) -> list[str]:
    return [sys.executable, "-m", "harness.screen", json.dumps(args)]


def _supervisor_env() -> dict[str, str]:
    return worker_env.sanitized_worker_env(extra={"APIN_SANDBOX": "strict"})


def run_legacy_screen_supervised(args: dict, timeout_s: float = LEGACY_SCREEN_TIMEOUT_S) -> dict[str, Any]:
    """Run the legacy stages in a supervisor process; this process never runs candidate code.

    The legacy stages (grade.load_check, harness/ipc.py workers) start children that inherit their
    parent's environment and confine themselves per APIN_SANDBOX; those modules are in the judge
    digest and stay unchanged. So they run inside a supervisor started with an explicit sanitized
    environment and APIN_SANDBOX=strict (after the strict preflight), as pid 1 of its own user +
    PID namespace (v2_ipc.enter_private_pid_namespace): no candidate child can name or signal a
    process outside it, and when the supervisor ends the kernel kills and reaps every descendant.
    This process's own environment is never changed."""
    from .real_gate import SetupError

    v2_ipc.check_strict_sandbox_available()
    try:
        timed_out, survivors, returncode, lines, err_tail = _run_supervisor(args, timeout_s)
    except SetupError:
        raise
    except Exception as exc:  # capture files, process handling: this host, not the submission
        raise SetupError(f"screen supervisor handling failed: {type(exc).__name__}: {exc}") from exc
    if timed_out:
        return {"submission": args["submission"], "lane": args["lane"], "passed": False, "stages": {},
                "first_failure": f"screen exceeded {timeout_s:g} s", "wall_s": float(timeout_s)}
    if not lines:
        raise SetupError(f"screen supervisor exited {returncode} without a result: {err_tail[-1500:]}")
    try:
        res = json.loads(lines[-1][len(_RESULT_MARK):])
    except ValueError as exc:
        raise SetupError(f"screen supervisor wrote an unreadable result: {exc}") from exc
    if not isinstance(res, dict):
        raise SetupError("screen supervisor wrote a result that is not an object")
    if "setup_error" in res:
        raise SetupError(str(res["setup_error"]))
    if not isinstance(res.get("passed"), bool) or not isinstance(res.get("stages"), dict):
        raise SetupError("screen supervisor wrote an incomplete result")
    if survivors:
        raise SetupError(f"screen supervisor left processes {survivors}")
    return res


def _run_supervisor(args: dict, timeout_s: float):
    from .real_gate import SetupError

    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(_supervisor_command(args), cwd=v2_ipc.ROOT, env=_supervisor_env(),
                                    start_new_session=True, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SetupError(f"cannot start the screen supervisor: {exc}") from exc
        end = time.monotonic() + float(timeout_s)
        timed_out = False
        try:
            while not v2_ipc._leader_exited(proc.pid):
                if time.monotonic() >= end:
                    timed_out = True
                    break
                time.sleep(0.05)
        finally:
            survivors = v2_ipc.reap_process_group(proc, grace_s=0.0)
        out.seek(0, os.SEEK_END)
        out.seek(max(0, out.tell() - (4 << 20)))  # the result line is small and last
        lines = [ln for ln in out.read().decode("utf-8", errors="replace").splitlines() if ln.startswith(_RESULT_MARK)]
        err.seek(0, os.SEEK_END)
        err.seek(max(0, err.tell() - 2000))
        err_tail = err.read().decode("utf-8", errors="replace")
    return timed_out, survivors, proc.returncode, lines, err_tail


MAX_DIAGNOSTIC_CHARS = 2000  # candidate-derived text kept in a screen result


def _clip(text: object, limit: int = MAX_DIAGNOSTIC_CHARS) -> str:
    t = str(text)
    return t if len(t) <= limit else t[:limit] + f"... [{len(t) - limit} chars clipped]"


def _round(v: float | None, nd: int) -> float | None:
    return None if v is None else round(v, nd)


def _num(v: Any, fmt: str = "") -> str:
    """A metric for the text report; 'n/a' when it is missing or was not finite (None in JSON)."""
    if v is None:
        return "n/a"
    try:
        return format(v, fmt)
    except (TypeError, ValueError):
        return str(v)


def _clip_strings(obj: Any) -> Any:
    """The result with every string clipped, so its JSON stays small whatever the candidate said,
    and every non-finite float as None, so the JSON is strict (no Infinity or NaN tokens)."""
    if isinstance(obj, str):
        return _clip(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {_clip(k, 200): _clip_strings(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):  # every element kept: report arrays are data
        return [_clip_strings(v) for v in obj]
    return obj


def _supervisor_main(argv: list[str]) -> int:
    """`python -m harness.screen <json args>`: the supervisor side of run_legacy_screen_supervised."""
    from .real_gate import SetupError

    args = json.loads(argv[0])
    v2_ipc.enter_private_pid_namespace()
    real_python = sys.executable
    launch_dir = None
    try:
        res = None
        try:
            # Trusted setup. The frozen legacy modules start their workers with sys.executable:
            # point it at a launcher that gives each worker its own user, PID, IPC and network
            # namespaces, the worker guard and the limits (harness/ns.py). Then start the real
            # launcher once, so that one that cannot start here is a setup error, not a failed
            # load of the submission. Every failure in this block is a setup error.
            launch_dir = tempfile.mkdtemp(prefix="apin-screen-launch-")
            sys.executable = str(ns.write_launcher(Path(launch_dir), real_python))
            ns.REAL_EXECUTABLE = real_python  # the v2 SBC worker makes its own namespaces
            probe = subprocess.run([sys.executable, "-c", "import numpy"], cwd=v2_ipc.ROOT, capture_output=True,
                                   timeout=120)
            if probe.returncode != 0:
                raise SetupError(f"the worker launcher does not start here (exit {probe.returncode}): "
                                 f"{probe.stderr.decode('utf-8', 'replace')[-500:]}")
            ns.limit_address_space()  # a huge legacy reply fails here with MemoryError, not on the host
        except SetupError as exc:
            res = {"setup_error": str(exc)}
        except BaseException as exc:
            res = {"setup_error": f"screen supervisor setup failed: {type(exc).__name__}: {exc}"}
        if res is None:
            try:
                res = _run_legacy_screen(**args)
            except SetupError as exc:
                res = {"setup_error": str(exc)}
            except BaseException as exc:  # candidate code reached through a frozen stage
                res = {"submission": args.get("submission"), "lane": args.get("lane"), "passed": False,
                       "stages": {}, "first_failure": f"screen: {type(exc).__name__}: {_clip(exc)}"}
    finally:
        sys.executable = real_python
        ns.REAL_EXECUTABLE = None
        if launch_dir:
            shutil.rmtree(launch_dir, ignore_errors=True)
    try:
        line = json.dumps(_clip_strings(res), default=str, allow_nan=False)
    except MemoryError:
        line = json.dumps({"submission": args.get("submission"), "lane": args.get("lane"), "passed": False,
                           "stages": {}, "first_failure": "screen: the result was too large to report"})
    sys.stdout.write(_RESULT_MARK + line + "\n")
    sys.stdout.flush()
    return 0


from .real_gate import SetupError  # noqa: E402  (after the supervisor helpers that import it lazily)


def _run_legacy_screen(
    submission: Path,
    *,
    lane: str | None,
    seed: int,
    dim: int,
    n_chains: int,
    k_steps: int,
    adapt_draws: int,
    run_sbc: bool,
    sbc_datasets: int,
    fail_fast: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sub = Path(submission).expanduser().resolve()
    out: dict[str, Any] = {
        "submission": str(sub),
        "lane": lane,
        "passed": False,
        "first_failure": None,
        "stages": {},
    }
    if not sub.is_file():  # it was there before the lock: a host change, not the submission
        raise SetupError(f"submission file not found: {sub}")

    # Stage 1: AST lint & confined load
    t1 = time.perf_counter()
    try:
        logdensity.check_imports(v2_ipc.read_source_bounded(sub))
        try:
            grade.load_check(sub, lane)
        except OSError as exc:  # the trusted side could not start the load-check child
            raise SetupError(f"cannot start the load check: {type(exc).__name__}: {exc}") from exc
    except SetupError:
        raise
    except Exception as exc:
        err = f"load_lint: {_clip(exc)}"
        out["stages"]["load_lint"] = {"passed": False, "error": _clip(exc), "wall_s": round(time.perf_counter() - t1, 3)}
        out["first_failure"] = err
        out["wall_s"] = round(time.perf_counter() - t0, 3)
        return out
    out["stages"]["load_lint"] = {"passed": True, "wall_s": round(time.perf_counter() - t1, 3)}

    # Stage 2: Isolated ABI + 5-step bit-exact replay + call-count parity
    t2 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="apin_screen_") as tmp:
        work = Path(tmp)
        g4 = shapes.IllCondGaussian(dim=4, seed=seed + 11, rotated=True, kappa=25.0)
        try:
            _, summary = ipc.execute_run_isolated(
                g4, sub, logdensity.Budget(1, 20, 200_000, 30.0),
                run_seed=seed + 13, work_dir=work / "abi", replay_count=5, lane=lane,
            )
            out["stages"]["abi_replay"] = {
                "passed": True,
                "tuning_bytes": summary["adapt"]["tuning_bytes"],
                "wall_s": round(time.perf_counter() - t2, 3),
            }
        except (ConnectionError, TimeoutError) as exc:  # the worker's socket: the candidate's
            err = f"abi_replay: {_clip(exc)}"
            out["stages"]["abi_replay"] = {"passed": False, "error": _clip(exc), "wall_s": round(time.perf_counter() - t2, 3)}
            out["first_failure"] = err
            out["wall_s"] = round(time.perf_counter() - t0, 3)
            return out
        except OSError as exc:  # work files, process start: this host, not the submission
            raise SetupError(f"abi_replay could not run here: {type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            err = f"abi_replay: {_clip(exc)}"
            out["stages"]["abi_replay"] = {"passed": False, "error": _clip(exc), "wall_s": round(time.perf_counter() - t2, 3)}
            out["first_failure"] = err
            out["wall_s"] = round(time.perf_counter() - t0, 3)
            return out

    # Stage 3: Compact 4-target rotated geometry panel
    t3 = time.perf_counter()
    panel = [
        shapes.IllCondGaussian(dim, seed + 101, rotated=True, kappa=50.0),
        shapes.NealsFunnel(dim, seed + 102, rotated=True, v_sd=2.0),
        shapes.Banana(dim, seed + 103, rotated=True),
        shapes.StudentT(dim, seed + 104, rotated=True, nu=3.0),
    ]
    rows: list[dict[str, Any]] = []
    panel_ok = True
    for idx, tgt in enumerate(panel):
        res = invariance.check_target_invariance(
            tgt, sub, seed=seed + 200 + 37 * idx, n_chains=n_chains, k_steps=k_steps,
            dispersed_steps=min(12, k_steps), adapt_draws=adapt_draws, alpha=0.001,
            lane=lane, isolated=True,
        )
        eff = res.dual_horizon_eff if res.dual_horizon_eff > 0 else res.empirical_efficiency
        rows.append({
            "family": tgt.family,
            "dim": tgt.dim,
            "passed": res.passed,
            "eff": round(float(eff), 7),
            "ess_gain": round(float(res.ess_gain), 3),
            "adapt_cost": round(float(res.adapt_cost), 1),
            "overhead_ratio": round(float(res.overhead_ratio), 2),
            "max_z": round(float(res.max_z), 2),
            "z_thresh": round(float(res.z_threshold), 2),
            "reason": _clip(res.reason),
        })
        if not res.passed:
            panel_ok = False
            if out["first_failure"] is None:
                out["first_failure"] = f"geometry_panel({tgt.family}): {_clip(res.reason)}"
            if fail_fast:
                break

    effs = [r["eff"] for r in rows if r["eff"] > 0]
    geo_eff = math.exp(sum(math.log(e) for e in effs) / len(effs)) if (panel_ok and len(effs) == len(panel)) else 0.0
    out["stages"]["geometry_panel"] = {
        "passed": panel_ok,
        "geo_eff": round(geo_eff, 7),
        "targets": rows,
        "wall_s": round(time.perf_counter() - t3, 3),
    }

    # Stage 4 (optional): Quick SBC on prior-simulated Bayesian logistic regressions
    sbc_ok = True
    if run_sbc and (not fail_fast or panel_ok):
        t4 = time.perf_counter()
        try:
            sbc = v2_eval.check_sbc(
                isolated_sbc_runner(sub, lane),
                SBC_BUDGET,
                dim=min(4, dim),
                n_datasets=sbc_datasets,
                seed=seed + 500,
            )
            sbc_ok = sbc.passed
            out["stages"]["sbc"] = {
                "passed": sbc.passed,
                "n_datasets": sbc.n_datasets,
                "n_completed": sbc.n_completed,
                "min_ks_p": _round(sbc.min_ks_p, 4),
                "max_rank_z": _round(sbc.max_rank_z, 2),
                "z_threshold": _round(sbc.z_threshold, 2),
                "mean_cost": _round(sbc.mean_cost, 1),
                "reason": _clip(sbc.reason),
                "wall_s": round(time.perf_counter() - t4, 3),
            }
            if not sbc.passed and out["first_failure"] is None:
                out["first_failure"] = f"sbc: {_clip(sbc.reason)}"
        except SetupError:
            raise  # e.g. nested strict confinement unavailable: no verdict on the submission
        except Exception as exc:
            sbc_ok = False
            out["stages"]["sbc"] = {"passed": False, "error": _clip(exc), "wall_s": round(time.perf_counter() - t4, 3)}
            if out["first_failure"] is None:
                out["first_failure"] = f"sbc: {_clip(exc)}"

    out["passed"] = panel_ok and sbc_ok
    out["wall_s"] = round(time.perf_counter() - t0, 3)
    return out


def isolated_sbc_runner(submission: Path, lane: str | None):
    """SBC runner that wraps and runs a legacy lane file in a confined worker per dataset.

    The parent never imports the submission; the synthetic SBC targets are priced with the
    explicit synthetic weights."""

    def run(target, budget, run_seed: int):
        res = v2_ipc.run_isolated_markov_approximate(
            target, submission, budget, seed=run_seed, lane=lane,
            cost_weights=v2_eval.SYNTHETIC_COST_WEIGHTS, strict_sandbox=True,
        )
        return res.draws, res.weights, res.cost

    return run


def format_screen_report(report: dict[str, Any]) -> str:
    """Format a screen result as concise, actionable terminal lines."""
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"[apin screen] {verdict} ({report.get('wall_s', 0):.1f}s) submission={v2_eval.safe_text(report.get('submission'))} "
        f"sha256={str(report.get('source_sha256') or '?')[:16]} lane={v2_eval.safe_text(report.get('lane') or 'full')}"
    ]
    if report.get("first_failure"):
        lines.append(f"  first_failure: {v2_eval.safe_text(report['first_failure'])}")
    panel = (report.get("stages") or {}).get("geometry_panel")
    if panel:
        lines.append(f"  geometry_panel: geo_eff={_num(panel.get('geo_eff'))} ({panel.get('wall_s')}s)")
        for r in panel.get("targets") or []:
            st = "PASS" if r.get("passed") else "FAIL"
            lines.append(
                f"    {st:4s} {str(r.get('family')):18s} eff={_num(r.get('eff'), '.4g')} "
                f"gain={_num(r.get('ess_gain'), '5.1f')} adapt={_num(r.get('adapt_cost'), '6.0f')} "
                f"oh={_num(r.get('overhead_ratio'), '4.1f')}x z={_num(r.get('max_z'))}/{_num(r.get('z_thresh'))} "
                f"{v2_eval.safe_text(r.get('reason') or '')}"
            )
    sbc = (report.get("stages") or {}).get("sbc")
    if sbc:
        st = "PASS" if sbc.get("passed") else "FAIL"
        lines.append(
            f"  sbc: {st} n={sbc.get('n_completed', sbc.get('n_datasets'))}/{sbc.get('n_datasets')} max_z={_num(sbc.get('max_rank_z'))}/{_num(sbc.get('z_threshold'))} "
            f"min_ks_p={_num(sbc.get('min_ks_p'))} ({sbc.get('wall_s')}s) {v2_eval.safe_text(sbc.get('reason') or sbc.get('error') or '')}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(_supervisor_main(sys.argv[1:]))
