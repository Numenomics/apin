#!/usr/bin/env python3
"""Automated Flywheel verification worker for Google Colab (Ultra CPU) or any trusted Linux host.

Polls ``POST /api/verify/claim`` on Flywheel for supported OS-confined broker lanes
(currently ``posterior / cpu-1 / stan_core`` and ``posterior / cpu-N / stan_core``),
downloads the submission's content-addressed source, verifies its SHA-256 against the lease,
runs ONLY the untrusted submission inside the OS-confined Rust ``apin-broker`` (Landlock +
seccomp + stripped worker environment), scores the returned draws in this trusted parent
process via ``apin_eval.scorer.score_benchmark``, and posts the verdict to
``POST /api/verify/:id/result``.

Typical usage on a Google Colab Ultra CPU runtime:

    export APIN_FLYWHEEL_TOKEN="apfw_..."   # contributor or admin token (never commit)
    uv run python scripts/colab_verify_worker.py --profile cpu-1 --max-jobs 20

    # Dry-run queue inspection without claiming a lease:
    uv run python scripts/colab_verify_worker.py --profile cpu-1 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
import urllib.error
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import flywheel  # noqa: E402

EVAL_DIGEST = "v3-arena-v1"
SUPPORTED_LANES: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("posterior", "cpu-1", "stan_core"),
        ("posterior", "cpu-N", "stan_core"),
    }
)


def _detect_runtime_meta(profile: str) -> dict[str, Any]:
    return {
        "profile": profile,
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "colab": bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU")),
        "colab_release": os.environ.get("COLAB_RELEASE_TAG") or None,
    }


def _evaluate_stan_core_via_broker(
    *,
    source_code: str,
    method_id: str,
    profile: str,
    n_replicates: int = 3,
    max_seconds: float = 16.0,
) -> dict[str, Any] | None:
    """Run untrusted Python submission strictly inside the OS-confined Rust apin-broker,
    then score returned draws in this trusted parent process using apin_eval.scorer.

    Returns ``None`` on broker infrastructure/confinement ``setup_error`` so the caller
    leaves the lease available for another verifier rather than posting a false dispute.
    """
    from apin_eval.broker import run_python_submission_via_broker
    from apin_eval.contracts import DEFAULT_RUNGS, BudgetSpec, RunSubmission
    from apin_eval.panels import build_core_panel
    from apin_eval.scorer import score_benchmark

    # Match established stan_core standings budgets (scripts/colab_bench_cpu_baselines.py).
    cpu_budgets: tuple[BudgetSpec, ...] = (
        BudgetSpec(name="b_fast", max_seconds=1.0, weight=1.0),
        BudgetSpec(name="b_std", max_seconds=5.0, weight=1.0),
        BudgetSpec(name="b_high", max_seconds=15.0, weight=1.0),
    )

    workers = 1 if profile == "cpu-1" else max(1, min(8, os.cpu_count() or 1))
    panel = build_core_panel(include_exact=False, include_stan=True)
    stan_cases: list[tuple[Any, Path]] = []
    for pc in panel:
        so_path = Path(pc.target.library)
        stan_cases.append((pc, so_path))

    subs: list[RunSubmission] = []
    wall_times: list[float] = []
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="apin-verify-") as tmp:
        sub_file = Path(tmp) / "submission.py"
        sub_file.write_text(source_code, encoding="utf-8")

        for r in range(n_replicates):
            for ci, (pc, so_path) in enumerate(stan_cases):
                res = run_python_submission_via_broker(
                    sub_file,
                    so_path=so_path,
                    data_path=pc.target.data_path,
                    workers=workers,
                    max_draws=800,
                    max_evaluations=100_000,
                    max_seconds=max_seconds,
                    seed=9100 + r * 100 + ci * 10,
                    strict_sandbox=True,
                )
                if res.status == "setup_error":
                    print(
                        f"[verify] broker setup_error on {pc.case_id}: {res.error} (skipping verdict)",
                        file=sys.stderr,
                        flush=True,
                    )
                    return None
                wall_times.append(float(res.wall_seconds))
                if res.status == "ok" and res.draws is not None:
                    try:
                        c_mat, lw, lp_vals, counts = pc.eval_unconstrained(
                            res.draws, res.log_weights, res.oracle_counts
                        )
                        subs.append(
                            RunSubmission(
                                case_id=pc.case_id,
                                method_id=method_id,
                                run_id=r,
                                wall_seconds=res.wall_seconds,
                                status="ok",
                                draws=c_mat,
                                log_weights=lw,
                                lp=lp_vals,
                                oracle_counts=counts,
                            )
                        )
                    except Exception as exc:
                        failures.append(f"{pc.case_id}: {exc}")
                        subs.append(
                            RunSubmission(
                                case_id=pc.case_id,
                                method_id=method_id,
                                run_id=r,
                                wall_seconds=res.wall_seconds,
                                status="invalid",
                                error=str(exc),
                            )
                        )
                else:
                    st_map = res.status if res.status in ("timeout", "crash", "oom", "invalid") else "crash"
                    failures.append(f"{pc.case_id}: {st_map} ({res.error or 'no error'})")
                    subs.append(
                        RunSubmission(
                            case_id=pc.case_id,
                            method_id=method_id,
                            run_id=r,
                            wall_seconds=res.wall_seconds,
                            status=st_map,
                            error=res.error,
                        )
                    )

    report = score_benchmark(
        [pc.case_spec for pc, _ in stan_cases],
        subs,
        budgets=cpu_budgets,
        rungs=DEFAULT_RUNGS,
    )
    ok_runs = [s for s in subs if s.status == "ok"]
    if not ok_runs:
        mode = "timeout" if any(s.status == "timeout" for s in subs) else "invalid"
        return {
            "passed": False,
            "failure_mode": mode,
            "note": f"All brokered runs failed ({'; '.join(failures[:3])}).",
        }

    def _rung(name: str) -> float:
        val = report.weighted_avg_by_rung.get((method_id, name))
        return round(float(val), 6) if val is not None else 0.0

    s_exp = _rung("Exploratory")
    s_std = _rung("Standard")
    s_prec = _rung("Precision")
    wall_med = round(float(statistics.median(wall_times)), 6) if wall_times else 0.0
    return {
        "passed": True,
        "primary_score": s_std,
        "s_exploratory": s_exp,
        "s_standard": s_std,
        "s_precision": s_prec,
        "wall_s_median": wall_med,
        "n_replicates": n_replicates,
        "note": f"Verified via OS-confined apin-broker on {profile}/stan_core ({len(stan_cases)} Stan models x {n_replicates} reps).",
    }


def process_one_lease(
    *,
    arena: str,
    profile: str,
    suite: str,
    n_replicates: int,
    max_seconds: float,
    url: str | None,
    token: str | None,
    dry_run: bool,
) -> bool:
    """Attempt to claim and verify one queued submission on a supported lane.

    Returns True if a verdict was posted, False if queue was empty or skipped due to
    unsupported/infrastructure condition (leaving the lease to expire without false dispute).
    """
    if (arena, profile, suite) not in SUPPORTED_LANES:
        raise ValueError(
            f"Unsupported automated verification lane {(arena, profile, suite)!r}; "
            f"supported lanes: {sorted(SUPPORTED_LANES)}"
        )

    if dry_run:
        queue = flywheel.verify_queue(
            arena=arena,
            profile=profile,
            suite=suite,
            status="queued",
            limit=5,
            url=url,
        )
        items = (queue or {}).get("items", [])
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "lane": f"{arena}/{profile}/{suite}",
                    "runtime": _detect_runtime_meta(profile),
                    "queued_count": len(items),
                    "next": items[:3],
                },
                indent=2,
            )
        )
        return False

    # Pre-select eligible inline-Python queued items BEFORE leasing so artifact-only or
    # non-Python jobs are never leased and stranded until expiry. Try candidates in order,
    # skipping self-verification (403) and concurrent claim conflicts (409).
    queue = flywheel.verify_queue(
        arena=arena,
        profile=profile,
        suite=suite,
        status="open",
        limit=100,
        url=url,
    )
    items = (queue or {}).get("items", [])
    eligible_ids: list[str] = []
    for item in items:
        if not item.get("available"):
            continue
        sub_meta = item.get("submission") or {}
        if not sub_meta.get("source_sha"):
            continue
        lang = str(sub_meta.get("language") or "python").strip().lower()
        if lang != "python":
            continue
        eligible_ids.append(str(item["submission_id"]))

    if not eligible_ids:
        return False

    claimed: dict[str, Any] | None = None
    ttl_minutes = max(20, int((max_seconds * n_replicates * 6) // 60) + 15)
    for candidate_id in eligible_ids:
        try:
            resp = flywheel.verify_v3_claim(
                submission_id=candidate_id,
                ttl_minutes=ttl_minutes,
                url=url,
                token=token,
            )
        except flywheel.FlywheelError as exc:
            err_code = exc.body.get("error") if isinstance(exc.body, dict) else None
            if (exc.status == 403 and err_code == "forbidden_self_verification") or exc.status in (404, 409):
                continue
            raise
        if resp and resp.get("ok") and resp.get("lease"):
            claimed = resp
            break

    if not claimed:
        return False

    lease = claimed["lease"]
    sub = claimed.get("submission") or {}
    sub_id = str(lease["submission_id"])
    lease_token = str(lease["lease_token"])
    expected_sha = lease.get("source_sha256")
    sub_arena = str(lease.get("arena") or arena)
    sub_profile = str(lease.get("hardware_profile") or profile)
    sub_suite = str(lease.get("suite") or suite)
    method_id = str(sub.get("method") or sub_id)

    if (sub_arena, sub_profile, sub_suite) not in SUPPORTED_LANES:
        print(
            f"[verify] skipping unsupported lane {sub_arena}/{sub_profile}/{sub_suite} for {sub_id} (lease left untouched)",
            file=sys.stderr,
            flush=True,
        )
        return False

    if not expected_sha:
        print(
            f"[verify] skipping artifact-only submission {sub_id} (no inline source_sha256; lease left for manual/artifact verifier)",
            file=sys.stderr,
            flush=True,
        )
        return False

    print(f"[verify] leased {sub_id} ({sub_arena}/{sub_profile}/{sub_suite})", flush=True)

    try:
        src_resp = flywheel.get_submission_source(sub_id, url=url)
    except (flywheel.FlywheelError, urllib.error.URLError) as exc:
        print(
            f"[verify] transient source fetch error for {sub_id}: {exc} (leaving lease for retry)",
            file=sys.stderr,
            flush=True,
        )
        return False

    source_body = str((src_resp or {}).get("source") or "")
    if not source_body.strip():
        print(
            f"[verify] empty source payload for {sub_id} (leaving lease for retry)",
            file=sys.stderr,
            flush=True,
        )
        return False

    actual_sha = hashlib.sha256(source_body.encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        print(
            f"[verify] source SHA-256 mismatch for {sub_id}: expected {expected_sha}, got {actual_sha} (skipping)",
            file=sys.stderr,
            flush=True,
        )
        return False

    verdict = _evaluate_stan_core_via_broker(
        source_code=source_body,
        method_id=method_id,
        profile=sub_profile,
        n_replicates=n_replicates,
        max_seconds=max_seconds,
    )
    if verdict is None:
        return False

    extra: dict[str, Any] = {
        "eval_digest": EVAL_DIGEST,
        "source_sha256": actual_sha,
        "note": verdict.get("note") or f"Verified on {sub_profile}/{sub_suite}.",
    }
    if verdict.get("passed"):
        for key in ("primary_score", "s_exploratory", "s_standard", "s_precision", "wall_s_median", "n_replicates"):
            if verdict.get(key) is not None:
                extra[key] = verdict[key]
    else:
        extra["failure_mode"] = verdict.get("failure_mode") or "invalid"

    posted = flywheel.verify_v3_result(
        sub_id,
        lease_token,
        bool(verdict.get("passed")),
        url=url,
        token=token,
        **extra,
    )
    print(f"[verify] posted verdict for {sub_id}: passed={bool(verdict.get('passed'))} resp={json.dumps(posted)}", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Automated OS-confined apin Flywheel verification worker (Colab CPU or Linux host)."
    )
    ap.add_argument("--arena", default="posterior", choices=("posterior",), help="Arena to verify (default: posterior)")
    ap.add_argument("--profile", default="cpu-1", choices=("cpu-1", "cpu-N"), help="Hardware profile (default: cpu-1)")
    ap.add_argument("--suite", default="stan_core", choices=("stan_core",), help="Suite to verify (default: stan_core)")
    ap.add_argument("--replicates", type=int, default=3, help="Replicates per Stan model (default: 3)")
    ap.add_argument("--max-seconds", type=float, default=16.0, help="Per-run broker wall limit in seconds (default: 16.0 to cover 15s b_high budget)")
    ap.add_argument("--poll-seconds", type=int, default=30, help="Sleep interval when queue is empty (default: 30)")
    ap.add_argument("--max-jobs", type=int, default=0, help="Stop after processing N jobs (0 = run until interrupted)")
    ap.add_argument("--once", action="store_true", help="Check queue once and exit")
    ap.add_argument("--dry-run", action="store_true", help="Inspect queue without claiming leases")
    ap.add_argument("--url", help="Override APIN_FLYWHEEL_URL")
    ap.add_argument("--token", help="Override APIN_FLYWHEEL_TOKEN (must be contributor or admin)")
    args = ap.parse_args(argv)

    if args.dry_run:
        process_one_lease(
            arena=args.arena,
            profile=args.profile,
            suite=args.suite,
            n_replicates=args.replicates,
            max_seconds=args.max_seconds,
            url=args.url,
            token=args.token,
            dry_run=True,
        )
        return 0

    processed = 0
    while True:
        try:
            did_work = process_one_lease(
                arena=args.arena,
                profile=args.profile,
                suite=args.suite,
                n_replicates=args.replicates,
                max_seconds=args.max_seconds,
                url=args.url,
                token=args.token,
                dry_run=False,
            )
        except flywheel.FlywheelError as exc:
            print(f"[verify] Flywheel API error: {exc}", file=sys.stderr, flush=True)
            did_work = False

        if did_work:
            processed += 1
            if args.max_jobs > 0 and processed >= args.max_jobs:
                print(f"[verify] reached max-jobs={args.max_jobs}, exiting.", flush=True)
                return 0
        if args.once:
            return 0
        if not did_work:
            time.sleep(max(5, args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
