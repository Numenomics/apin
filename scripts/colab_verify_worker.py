#!/usr/bin/env python3
"""Automated Flywheel verification worker for Google Colab (Ultra CPU) or any trusted Linux host.

Polls ``POST /api/verify/claim`` on Flywheel for supported lanes, downloads the submission's
content-addressed source, verifies its SHA-256 against the lease, scores it, and posts the
verdict to ``POST /api/verify/:id/result``:

- ``posterior / cpu-1 / frontier*`` (19 individual boards and the combined ``frontier``
  board with eight additional sealed cases): ``apin_eval.frontier_eval`` runs the submission in the sealed pipe-oracle
  worker (network + Landlock confinement, one pinned CPU) against secret-salted affine
  reparameterizations (``APIN_SEALED_HOLDOUT_SALT``), and posts the continuous ``open_score``
  as ``primary_score``.

Typical usage on a Google Colab Ultra CPU runtime:

    export APIN_FLYWHEEL_TOKEN="apfw_..."   # contributor or admin token (never commit)
    uv run python scripts/colab_verify_worker.py --profile cpu-1 --max-jobs 20 --max-runtime-seconds 1800

    # VPS daemon: drain every Frontier board, forever:
    uv run python scripts/colab_verify_worker.py --profile cpu-1 --suite all

    # Dry-run queue inspection without claiming a lease:
    uv run python scripts/colab_verify_worker.py --profile cpu-1 --dry-run

Air-gapped mode (sealed verification split, see ``harness/verify_driver.py``): the VM receives
only salted Stan bundles and a submission, never a salt, token or reference. It refuses to run
when any secret-like variable (``APIN_*``, ``GOOGLE_*``, ``*TOKEN*``, ...) is present, never
contacts Flywheel, and writes ``draws.bin`` + ``manifest.json`` per job for host-side scoring:

    python scripts/colab_verify_worker.py --air-gapped --jobs jobs.json --bundle-root bundles \
        --submission submission.py --out out/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.panels import OPEN_ENDED_FRONTIER_SUITES  # noqa: E402
from harness import flywheel  # noqa: E402

EVAL_DIGEST = "v3-arena-v1"
FRONTIER_EVAL_DIGEST = "v3-suite-open"
V08_VERIFIER_LANES: tuple[tuple[str, str, str], ...] = (
    ("posterior", "cpu-N", "frontier_v08"),
    ("posterior", "cpu-1", "frontier_v08_fast"),
)
FRONTIER_LANES: tuple[tuple[str, str, str], ...] = tuple(
    sorted(
        {
            *(("posterior", "cpu-1", suite) for suite in OPEN_ENDED_FRONTIER_SUITES),
            *V08_VERIFIER_LANES,
        }
    )
)
SUPPORTED_LANES = frozenset(FRONTIER_LANES)
SUPPORTED_SUITES: tuple[str, ...] = tuple(sorted({lane[2] for lane in FRONTIER_LANES}))
SUPPORTED_PROFILES: tuple[str, ...] = ("cpu-1", "cpu-N")

LEASE_MINUTES_MIN = 20
LEASE_MINUTES_MAX = 480  # Matches LIMITS.leaseMinutesMax in flywheel/src/config.ts
LEASE_OVERHEAD_MINUTES = 15


def sealed_target_count(suite: str) -> int:
    """Return the number of targets evaluated during sealed verification for ``suite``."""
    from apin_eval.panels import ALL_BOARD_SPECS, FRONTIER_SEALED_HOLDOUT_CASE_IDS, V08_BOARD_SPECS
    from apin_eval.v08_suite import V08_SEALED_HOLDOUT_CASE_IDS

    spec = ALL_BOARD_SPECS.get(suite)
    if spec is None:
        raise ValueError(f"Unknown Frontier suite {suite!r}")
    count = len(spec.case_ids)
    if spec.is_generalist:
        holdout = V08_SEALED_HOLDOUT_CASE_IDS if suite in V08_BOARD_SPECS else FRONTIER_SEALED_HOLDOUT_CASE_IDS
        count += len(holdout)
    return count


def compute_lease_ttl_minutes(
    suite: str,
    *,
    n_replicates: int,
    max_seconds: float | None = None,
    target_count: int | None = None,
    overhead_minutes: int = LEASE_OVERHEAD_MINUTES,
    min_minutes: int = LEASE_MINUTES_MIN,
    max_minutes: int = LEASE_MINUTES_MAX,
) -> int:
    """Compute verifier lease TTL (minutes) from target count, replicates, and timeout budget.

    Adds an overhead margin for compilation, sandbox setup, reference loading, and scoring,
    clamped to ``[min_minutes, max_minutes]`` (matching Flywheel's ``LIMITS.leaseMinutesMax``).
    """
    from apin_eval.frontier_eval import resolve_suite_budget

    eff_max_seconds = float(resolve_suite_budget(suite, timeout_s=max_seconds)["max_seconds"])
    n_targets = sealed_target_count(suite) if target_count is None else int(target_count)
    n_reps = max(1, int(n_replicates))
    if n_targets < 1:
        raise ValueError(f"target_count must be >= 1, got {n_targets}")
    if eff_max_seconds <= 0:
        raise ValueError(f"max_seconds must be > 0, got {eff_max_seconds}")
    worst_case_seconds = n_targets * n_reps * eff_max_seconds
    raw_minutes = math.ceil(worst_case_seconds / 60.0) + max(0, int(overhead_minutes))
    return max(int(min_minutes), min(int(max_minutes), raw_minutes))


def lanes_for(profile: str, suite: str) -> list[tuple[str, str, str]]:
    """Return canonical sealed Frontier boards matching `(profile, suite)`."""
    return [lane for lane in FRONTIER_LANES if lane[1] == profile and suite in ("all", lane[2])]


def _detect_runtime_meta(profile: str) -> dict[str, Any]:
    return {
        "profile": profile,
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "colab": bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU")),
        "colab_release": os.environ.get("COLAB_RELEASE_TAG") or None,
    }


def _paired_frontier_payload(res: dict[str, Any], sub: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build Worker-compatible paired RefereeV2 / incumbent comparison fields from a Frontier result."""
    out: dict[str, Any] = {}
    sub = sub or {}
    inc_id = sub.get("incumbent_id") or sub.get("claimed_incumbent_id")
    inc_sha = sub.get("incumbent_sha256") or sub.get("claimed_incumbent_sha256")
    if isinstance(inc_id, str) and inc_id.strip():
        out["incumbent_id"] = inc_id.strip()
    if isinstance(inc_sha, str) and len(inc_sha.strip()) == 64:
        out["incumbent_sha256"] = inc_sha.strip().lower()

    if all(
        isinstance(res.get(k), (int, float)) and math.isfinite(float(res[k]))
        for k in ("paired_log_ratio_median", "paired_log_ratio_ci_lo", "paired_log_ratio_ci_hi")
    ):
        med = float(res["paired_log_ratio_median"])
        lo = min(float(res["paired_log_ratio_ci_lo"]), med)
        hi = max(float(res["paired_log_ratio_ci_hi"]), med)
        out["paired_log_ratio_median"] = round(med, 6)
        out["paired_log_ratio_ci_lo"] = round(lo, 6)
        out["paired_log_ratio_ci_hi"] = round(hi, 6)
    # A lone candidate score is not a paired comparison against an incumbent.
    if isinstance(res.get("bias_ess_per_1k_evals"), (int, float)) and math.isfinite(float(res["bias_ess_per_1k_evals"])):
        out["bias_ess_per_1k_evals"] = max(0.0, round(float(res["bias_ess_per_1k_evals"]), 6))
    return out


def _evaluate_frontier_sealed(
    *,
    source_code: str,
    suite: str,
    profile: str = "cpu-1",
    n_replicates: int,
    max_seconds: float | None,
    language: str = "python",
    sub: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Score a Frontier submission on secret-salted targets in the strict sealed worker.

    Returns ``None`` when the host cannot provide network + Landlock confinement, so the lease is
    left for a verifier that can rather than posting a false dispute.
    """
    from apin_eval.frontier_eval import evaluate_frontier_submission, resolve_suite_budget

    budget_cfg = resolve_suite_budget(suite, timeout_s=max_seconds)
    try:
        res = evaluate_frontier_submission(
            source_code.encode("utf-8"),
            suite=suite,
            language=language,
            salted=True,
            n_replicates=n_replicates,
            timeout_s=float(budget_cfg["max_seconds"]),
            max_evaluations=int(budget_cfg["max_evaluations"]),
            threads=int(budget_cfg["threads"]),
            strict_sandbox=True,
            pin_cpus=True,
        )
    except RuntimeError as exc:
        print(f"[verify] sealed sandbox unavailable: {exc} (skipping verdict)", file=sys.stderr, flush=True)
        return None
    if res["n_ok_runs"] == 0:
        mode = "timeout" if any(str(c["diagnosis"]).startswith("timeout") for c in res["cases"]) else "invalid"
        return {"passed": False, "failure_mode": mode, "note": f"All sealed runs failed: {res['cases'][0]['diagnosis']}"}
    paired = _paired_frontier_payload(res, sub)
    diag_fields: dict[str, Any] = {
        "rhat": res.get("max_rhat"),
        "ess_bulk": res.get("min_ess_bulk"),
        "ess_tail": res.get("min_ess_tail"),
        "divergences": res.get("divergences"),
        "diag_clean": res.get("diag_clean"),
        "reliability": res.get("reliability"),
        "compile_s": res.get("compile_s"),
        "warmup_s": res.get("warmup_s"),
        "sample_s": res.get("sample_s"),
        "ebfmi": res.get("ebfmi"),
    }
    return {
        "passed": True,
        **{k: res[k] for k in ("primary_score", "s_exploratory", "s_standard", "s_precision", "wall_s_median", "n_replicates")},
        **{k: v for k, v in diag_fields.items() if v is not None},
        **paired,
        "metrics": {
            k: res[k]
            for k in (
                "cases",
                "open_ended",
                "n_cases",
                "debiased_bias_ess",
                "bias_ess",
                "bias_ess_per_s",
                "open_score",
                "reliability",
                "reliability_counts",
                "official_record_eligible",
                "total_cells",
                "ok_cells",
                "abstain_cells",
                "flagged_cells",
                "silent_fail_cells",
                "flagged_passing_cells",
                "silent_fail_rate",
                "flagged_rate",
                "min_ess_bulk",
                "min_ess_tail",
                "max_rhat",
                "divergences",
                "diag_clean",
                "compile_s",
                "warmup_s",
                "sample_s",
                "total_s",
                "ebfmi",
                "ebfmi_warning",
                "budget",
            )
            if k in res
        },
        "eval_digest": FRONTIER_EVAL_DIGEST,
        "note": (
            f"Verified on salted posterior/{profile}/{suite} in the sealed pipe-oracle worker "
            f"({res['n_cases']} cases x {n_replicates} reps, threads={budget_cfg['threads']}, "
            f"pinned cpu={res['pinned_cpu']}, reliability={res.get('reliability')}); "
            f"primary_score = continuous open_score."
        ),
    }


def process_one_lease(
    *,
    arena: str,
    profile: str,
    suite: str,
    n_replicates: int,
    max_seconds: float | None,
    url: str | None,
    token: str | None,
    dry_run: bool,
    community_only: bool = False,
    crown_only: bool = False,
    prefetched_items: list[dict[str, Any]] | None = None,
) -> bool:
    """Attempt to claim and verify one queued submission on a supported lane.

    Returns True if a verdict was posted, False if queue was empty or skipped due to
    unsupported/infrastructure condition (leaving the lease to expire without false dispute).
    """
    if community_only and crown_only:
        raise ValueError("community_only and crown_only are mutually exclusive")
    if (arena, profile, suite) not in SUPPORTED_LANES:
        raise ValueError(
            f"Unsupported automated verification lane {(arena, profile, suite)!r}; "
            f"supported lanes: {sorted(SUPPORTED_LANES)}"
        )

    if dry_run:
        if prefetched_items is None:
            queue = flywheel.verify_queue(
                arena=arena,
                profile=profile,
                suite=suite,
                status="queued",
                limit=5,
                url=url,
            )
            items = (queue or {}).get("items", [])
        else:
            items = prefetched_items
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

    # Pre-select eligible inline-source queued items BEFORE leasing so artifact-only or
    # unsupported-language jobs are never leased and stranded until expiry (Frontier boards take
    # Python or single-file Rust). Try candidates in order, skipping
    # self-verification (403) and concurrent claim conflicts (409).
    languages = ("python", "rust")
    if prefetched_items is None:
        queue = flywheel.verify_queue(
            arena=arena,
            profile=profile,
            suite=suite,
            status="open",
            limit=100,
            url=url,
        )
        items = (queue or {}).get("items", [])
    else:
        items = prefetched_items
    eligible_ids: list[str] = []
    language_of: dict[str, str] = {}
    for item in items:
        if not item.get("available"):
            continue
        sub_meta = item.get("submission") or {}
        if not sub_meta.get("source_sha"):
            continue
        lang = str(sub_meta.get("language") or "python").strip().lower()
        if lang not in languages:
            continue
        eligible_ids.append(str(item["submission_id"]))
        language_of[str(item["submission_id"])] = lang

    if not eligible_ids:
        return False

    runtime_meta = _detect_runtime_meta(profile)
    claim_tier: str | None = "community" if community_only else ("official" if crown_only else None)
    claim_backend: str | None = (
        ("colab-remote" if runtime_meta["colab"] else "donate")
        if community_only
        else ("local" if crown_only else None)
    )
    claim_crown_only: bool | None = True if crown_only else None

    claimed: dict[str, Any] | None = None
    ttl_minutes = compute_lease_ttl_minutes(
        suite,
        n_replicates=n_replicates,
        max_seconds=max_seconds,
    )
    for candidate_id in eligible_ids:
        try:
            resp = flywheel.verify_v3_claim(
                submission_id=candidate_id,
                ttl_minutes=ttl_minutes,
                tier=claim_tier,
                backend=claim_backend,
                crown_only=claim_crown_only,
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

    verdict = _evaluate_frontier_sealed(
        source_code=source_body,
        suite=sub_suite,
        profile=sub_profile,
        n_replicates=n_replicates,
        max_seconds=max_seconds,
        language=language_of.get(sub_id, "python"),
        sub=sub,
    )
    if verdict is None:
        return False

    extra: dict[str, Any] = {
        "eval_digest": verdict.get("eval_digest") or EVAL_DIGEST,
        "source_sha256": actual_sha,
        "note": verdict.get("note") or f"Verified on {sub_profile}/{sub_suite}.",
    }
    if verdict.get("passed"):
        for key in (
            "primary_score",
            "s_exploratory",
            "s_standard",
            "s_precision",
            "wall_s_median",
            "n_replicates",
            "rhat",
            "ess_bulk",
            "ess_tail",
            "divergences",
            "diag_clean",
            "reliability",
            "compile_s",
            "warmup_s",
            "sample_s",
            "ebfmi",
            "metrics",
            "paired_log_ratio_median",
            "paired_log_ratio_ci_lo",
            "paired_log_ratio_ci_hi",
            "bias_ess_per_1k_evals",
            "incumbent_id",
            "incumbent_sha256",
        ):
            if verdict.get(key) is not None:
                extra[key] = verdict[key]
    else:
        extra["failure_mode"] = verdict.get("failure_mode") or "invalid"

    posted = flywheel.verify_v3_result(
        sub_id,
        lease_token,
        bool(verdict.get("passed")),
        verification_tier=claim_tier,
        backend=claim_backend or ("colab-remote" if runtime_meta["colab"] else "local"),
        verifier_meta=runtime_meta,
        url=url,
        token=token,
        **extra,
    )
    print(f"[verify] posted verdict for {sub_id}: passed={bool(verdict.get('passed'))} resp={json.dumps(posted)}", flush=True)
    return True


def run_air_gapped(args: argparse.Namespace, env: dict[str, str] | None = None) -> int:
    """Run every job with `harness.verify_runner`; refuse if the environment carries secrets."""
    from harness import verify_policy
    from harness.verify_runner import RunnerBudget, run_bundle

    source_env = dict(os.environ) if env is None else env
    try:
        verify_policy.assert_env_scrubbed(source_env)
    except verify_policy.PolicyViolation as exc:
        print(f"[verify] air-gapped mode refuses to run: {exc}", file=sys.stderr, flush=True)
        return 3
    if args.url or args.token:
        print("[verify] air-gapped mode takes no --url/--token", file=sys.stderr, flush=True)
        return 3
    missing = [n for n in ("jobs", "bundle_root", "submission", "out") if getattr(args, n) is None]
    if missing:
        print(f"[verify] air-gapped mode needs --{', --'.join(m.replace('_', '-') for m in missing)}", file=sys.stderr, flush=True)
        return 2
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    failed = 0
    for j in jobs:
        man = run_bundle(
            Path(args.bundle_root) / j["bundle"],
            args.submission,
            Path(args.out) / j["out"],
            case_id=j["case_id"],
            budget=RunnerBudget(int(j["n_draws"]), int(j["max_evals"]), float(j["max_seconds"]), int(j.get("n_chains", 1))),
            seed=int(j["seed"]),
            backend=args.backend,
            env=source_env,
            sandbox=getattr(args, "sandbox", "strict"),
        )
        failed += man["status"] not in ("ok", "abstain")
        print(f"[verify] {j['out']}: {man['status']} {man['n_chains']}x{man['draws_per_chain']}x{man['dim']} {man['wall_seconds']:.2f}s", flush=True)
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Automated OS-confined apin Flywheel verification worker (Colab CPU or Linux host)."
    )
    ap.add_argument("--arena", default="posterior", choices=("posterior",), help="Arena to verify (default: posterior)")
    ap.add_argument("--profile", default="cpu-1", choices=SUPPORTED_PROFILES, help="Hardware profile (default: cpu-1; cpu-N for frontier_v08)")
    ap.add_argument(
        "--suite",
        default="all",
        choices=("all", *SUPPORTED_SUITES),
        help="Suite to verify; 'all' drains every supported Frontier board for the selected profile (default: all)",
    )
    ap.add_argument("--replicates", type=int, default=3, help="Replicates per case (default: 3)")
    ap.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Per-run wall limit in seconds (default: suite budget — 30s on frontier_v08, 15s on frontier_v08_fast / cpu-1 frontier)",
    )
    ap.add_argument("--poll-seconds", type=int, default=60, help="Base sleep interval when queue is empty (default: 60)")
    ap.add_argument(
        "--max-poll-seconds",
        type=int,
        default=300,
        help="Upper bound for exponential idle/error backoff in seconds (default: 300)",
    )
    ap.add_argument("--max-jobs", type=int, default=0, help="Stop after processing N jobs (0 = run until interrupted)")
    ap.add_argument(
        "--max-runtime-seconds",
        type=float,
        default=0.0,
        help="Exit cleanly once this much wall time has passed (0 = unlimited, e.g. 1800 for a Colab batch)",
    )
    ap.add_argument("--once", action="store_true", help="Check queue once and exit")
    ap.add_argument("--dry-run", action="store_true", help="Inspect queue without claiming leases")
    ap.add_argument(
        "--community-only",
        action="store_true",
        help="Claim and submit community-tier paired verdicts (never attempt official crown promotion)",
    )
    ap.add_argument(
        "--crown-only",
        action="store_true",
        help="Admin-only: claim community-tier contenders for official crown promotion",
    )
    ap.add_argument("--url", help="Override APIN_FLYWHEEL_URL")
    ap.add_argument("--token", help="Override APIN_FLYWHEEL_TOKEN (must be contributor or admin)")
    ap.add_argument("--air-gapped", action="store_true", help="zero-secret runner mode: bundles in, draws out; no Flywheel")
    ap.add_argument("--jobs", type=Path, help="air-gapped: JSON list of {bundle, out, case_id, seed, n_draws, max_evals, max_seconds}")
    ap.add_argument("--bundle-root", type=Path, help="air-gapped: directory the job bundle paths are relative to")
    ap.add_argument("--submission", type=Path, help="air-gapped: submission file")
    ap.add_argument("--out", type=Path, help="air-gapped: output root")
    ap.add_argument("--backend", default="broker", choices=("broker", "bridgestan", "mirror"), help="air-gapped density backend")
    ap.add_argument("--sandbox", default="strict", choices=("strict", "process"), help="air-gapped broker confinement (process: no Landlock, e.g. Colab)")
    args = ap.parse_args(argv)
    if args.air_gapped:
        return run_air_gapped(args)
    if args.community_only and args.crown_only:
        ap.error("--community-only and --crown-only are mutually exclusive")

    lanes = [lane for lane in lanes_for(args.profile, args.suite) if lane in SUPPORTED_LANES]
    if not lanes:
        ap.error(f"no supported lane for --profile {args.profile} --suite {args.suite}")

    def _lane_of(item: dict[str, Any]) -> tuple[str, str, str]:
        sub = item.get("submission") or {}
        return (
            str(item.get("arena") or sub.get("arena") or args.arena),
            str(item.get("hardware_profile") or sub.get("hardware_profile") or args.profile),
            str(item.get("suite") or sub.get("suite") or ""),
        )

    def one_pass(dry_run: bool) -> bool:
        """Fetch open items across all requested lanes in a single request and try lanes in order."""
        if len(lanes) == 1:
            arena, profile, suite = lanes[0]
            try:
                return process_one_lease(
                    arena=arena,
                    profile=profile,
                    suite=suite,
                    n_replicates=args.replicates,
                    max_seconds=args.max_seconds,
                    url=args.url,
                    token=args.token,
                    dry_run=dry_run,
                    community_only=args.community_only,
                    crown_only=args.crown_only,
                )
            except flywheel.FlywheelError as exc:
                print(f"[verify] Flywheel API error on {arena}/{profile}/{suite}: {exc}", file=sys.stderr, flush=True)
                return False

        try:
            queue = flywheel.verify_queue(
                arena=args.arena,
                profile=args.profile,
                status="queued" if dry_run else "open",
                limit=100,
                url=args.url,
            )
        except flywheel.FlywheelError as exc:
            print(f"[verify] Flywheel API error on {args.arena}/{args.profile}/all: {exc}", file=sys.stderr, flush=True)
            return False

        by_lane: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for item in (queue or {}).get("items", []):
            key = _lane_of(item)
            if key in SUPPORTED_LANES:
                by_lane.setdefault(key, []).append(item)

        if dry_run:
            supported_items = [item for lane in lanes for item in by_lane.get(lane, [])]
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "lane": f"{args.arena}/{args.profile}/all",
                        "runtime": _detect_runtime_meta(args.profile),
                        "queued_count": len(supported_items),
                        "by_lane": {
                            f"{a}/{p}/{s}": len(by_lane[(a, p, s)])
                            for (a, p, s) in lanes
                            if (a, p, s) in by_lane
                        },
                        "next": supported_items[:3],
                    },
                    indent=2,
                )
            )
            return False

        for arena, profile, suite in lanes:
            lane_items = by_lane.get((arena, profile, suite))
            if not lane_items:
                continue
            try:
                if process_one_lease(
                    arena=arena,
                    profile=profile,
                    suite=suite,
                    n_replicates=args.replicates,
                    max_seconds=args.max_seconds,
                    url=args.url,
                    token=args.token,
                    dry_run=False,
                    community_only=args.community_only,
                    crown_only=args.crown_only,
                    prefetched_items=lane_items,
                ):
                    return True
            except flywheel.FlywheelError as exc:
                print(f"[verify] Flywheel API error on {arena}/{profile}/{suite}: {exc}", file=sys.stderr, flush=True)
        return False

    if args.dry_run:
        one_pass(dry_run=True)
        return 0

    base_poll = max(5, args.poll_seconds)
    max_poll = max(base_poll, args.max_poll_seconds)
    idle_sleep = base_poll

    started = time.monotonic()
    processed = 0
    while True:
        did_work = one_pass(dry_run=False)
        if did_work:
            processed += 1
            idle_sleep = base_poll
            if args.max_jobs > 0 and processed >= args.max_jobs:
                print(f"[verify] reached max-jobs={args.max_jobs}, exiting.", flush=True)
                return 0
        if args.once:
            return 0
        if args.max_runtime_seconds > 0 and time.monotonic() - started >= args.max_runtime_seconds:
            print(f"[verify] reached max-runtime-seconds={args.max_runtime_seconds:.0f} ({processed} jobs), exiting.", flush=True)
            return 0
        if not did_work:
            time.sleep(idle_sleep)
            idle_sleep = min(max_poll, idle_sleep * 2)


if __name__ == "__main__":
    raise SystemExit(main())
