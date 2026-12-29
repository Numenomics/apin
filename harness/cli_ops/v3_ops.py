"""CLI operations for `apin v3` (slice0, arenas, sciml, optimum, pde, yardstick, publish)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import flywheel

V3_ARENAS = frozenset({"posterior", "sbi", "amortized"})
V3_OUTPUT_CONTRACTS = frozenset({"distribution", "queries"})
V3_ACCESS_CONTRACTS = frozenset({"blackbox", "whitebox", "simulator", "multifidelity"})
V3_HARDWARE_PROFILES = frozenset({"cpu-1", "cpu-N", "gpu-T4"})
V3_WORKLOAD_RE = re.compile(r"^(?:single|repeated\([1-9]\d{0,6}\))$")
V3_MAX_METRICS_BYTES = 16 * 1024


def cmd_v3_slice0(args: argparse.Namespace) -> int:
    """Run the apin v3 Slice 0 acceptance proof and print the S(b, r) scorecard."""
    from apin_eval.scorer import compare_methods_paired, format_scorecard
    from apin_eval.slice0 import run_slice0

    report, proof = run_slice0(
        include_stan=not args.no_stan,
        n_runs=args.runs,
        seed=args.seed,
    )
    print(format_scorecard(report))
    print()
    print("### Mandatory Acceptance Test: Mode-Hopping Solver (Pooled vs Per-Run)")
    pf = proof.pooled_functionals
    print(
        f"Pooled across {proof.n_runs} runs: mean_err={pf.max_mean_err:.4f}, "
        f"spread_err={pf.max_spread_err:.4f}, tail_err={pf.max_tail_err:.4f}, "
        f"query_err={pf.max_query_err:.4f}, mmd={proof.pooled_mmd:.4f} "
        f"(passes Standard={proof.pooled_passes_standard}, Precision={proof.pooled_passes_precision})"
    )
    per_run = {f"{b}/{r}": round(v, 3) for (b, r), v in proof.per_run_scores.items()}
    print("Per-run S(b, r):", per_run)
    print()
    print("### Paired Comparison: tempered_smc vs single_chain_hmc")
    for cell in compare_methods_paired(report, "tempered_smc", "single_chain_hmc"):
        print(
            f"  {cell.budget:6s} | {cell.rung:11s} | "
            f"A={cell.score_a:.3f} B={cell.score_b:.3f} delta={cell.delta:+.3f} "
            f"(run_se={cell.run_se:.3f}, ref_se={cell.ref_se:.3f}, total_se={cell.total_se:.3f})"
        )
    all_zero = all(v == 0.0 for v in proof.per_run_scores.values())
    return 0 if all_zero else 1


def _load_slice3_module(root: Path) -> Any:
    script_path = root / "scripts" / "run_slice3_arenas.py"
    spec = importlib.util.spec_from_file_location("_apin_slice3_arenas", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cmd_v3_sciml(args: argparse.Namespace, *, root: Path) -> int:
    """Run the Slice 5 SciML ODE/PDE Frontier suite and multi-fidelity benchmarks."""
    del root
    from apin_eval.sciml_report import run_slice5_report

    report = run_slice5_report(
        n_draws=args.draws,
        n_warmup=args.warmup,
        n_straggler=args.straggler_proposals,
        run_jax=not args.no_jax,
        seed=args.seed,
    )
    print(report)
    if args.write_report is not None:
        args.write_report.write_text(report, encoding="utf-8")
        print(f"\nWrote Slice 5 report to {args.write_report}")
    return 0


def cmd_v3_optimum(args: argparse.Namespace) -> int:
    """Run the Slice 6 Global Non-Convex & Certified Optimization (`optimum`) arena."""
    if args.reps < 1:
        print(f"error: --reps must be >= 1, got {args.reps}", file=sys.stderr)
        return 2
    from apin_eval.optimum import (
        build_optimum_panel,
        format_optimum_scorecard,
        run_optimum_method,
        score_optimum_benchmark,
        solve_annealed_tunneling_opt,
        solve_interval_bnb_certified,
        solve_invalid_cert_control,
        solve_multistart_lbfgs,
        solve_single_start_lbfgs,
    )

    cases = build_optimum_panel()
    methods = [
        ("single_start_lbfgs", solve_single_start_lbfgs),
        ("multistart_lbfgs", solve_multistart_lbfgs),
        ("annealed_tunneling_opt", solve_annealed_tunneling_opt),
        ("interval_bnb_certified", solve_interval_bnb_certified),
        ("invalid_cert_control", solve_invalid_cert_control),
    ]
    subs = []
    for method_id, fn in methods:
        for case in cases:
            subs.extend(run_optimum_method(case, method_id, fn, n_replicates=args.reps, seed=args.seed))
    card = score_optimum_benchmark(cases, subs)
    print(format_optimum_scorecard(card))
    # Mandatory acceptance checks (require genuine evaluations, not crashes):
    neg_ok = (
        all(card.avg_s[("invalid_cert_control", r.name)] == 0.0 for r in card.rungs)
        and card.total_cert_violations_by_method.get("invalid_cert_control", 0) == args.reps * len(cases)
    )
    bnb_poly = [
        s for s in card.case_summaries
        if s.method_id == "interval_bnb_certified" and s.case_id == "certified_poly_box_4d"
    ]
    cert_ok = (
        card.total_cert_violations_by_method.get("interval_bnb_certified", 0) == 0
        and len(bnb_poly) == 1
        and bnb_poly[0].n_ok == args.reps
        and bnb_poly[0].cert_runs == args.reps
    )
    return 0 if (neg_ok and cert_ok) else 1


def cmd_v3_pde(args: argparse.Namespace) -> int:
    """Run the Slice 6 High-D Forward PDE (`pde_solution`) arena."""
    if args.reps < 1:
        print(f"error: --reps must be >= 1, got {args.reps}", file=sys.stderr)
        return 2
    if args.interior < 1:
        print(f"error: --interior must be >= 1, got {args.interior}", file=sys.stderr)
        return 2
    if args.boundary < 1:
        print(f"error: --boundary must be >= 1, got {args.boundary}", file=sys.stderr)
        return 2
    from apin_eval.pde_solution import (
        build_pde_panel,
        format_pde_scorecard,
        run_pde_method,
        score_pde_benchmark,
        solve_controlled_sde_pde,
        solve_low_rank_spectral_pde,
        solve_naive_mc_feynman_kac,
        solve_trivial_zero_pde,
    )

    cases = build_pde_panel()
    methods = [
        ("naive_mc_feynman_kac", solve_naive_mc_feynman_kac),
        ("controlled_sde_pde", solve_controlled_sde_pde),
        ("low_rank_spectral_pde", solve_low_rank_spectral_pde),
        ("trivial_zero_pde", solve_trivial_zero_pde),
    ]
    subs = []
    for method_id, fn in methods:
        for case in cases:
            subs.extend(
                run_pde_method(
                    case,
                    method_id,
                    fn,
                    n_replicates=args.reps,
                    n_interior=args.interior,
                    n_boundary=args.boundary,
                    seed=args.seed,
                )
            )
    card = score_pde_benchmark(cases, subs)
    print(format_pde_scorecard(card))
    neg_summaries = [s for s in card.case_summaries if s.method_id == "trivial_zero_pde"]
    neg_ok = (
        all(card.avg_s[("trivial_zero_pde", r.name)] == 0.0 for r in card.rungs)
        and len(neg_summaries) == len(cases)
        and all(s.n_ok == args.reps for s in neg_summaries)
    )
    return 0 if neg_ok else 1


def cmd_v3_arenas(args: argparse.Namespace, *, root: Path) -> int:
    """Run Slice 3 evidence / amortized / sbi / audit arenas."""
    mod = _load_slice3_module(root)
    sections: list[str] = []
    arena = args.arena
    n_eval = getattr(args, "sbi_eval", 40)
    if arena in ("evidence", "all"):
        sections.append("## `evidence` Arena\n\n" + mod.run_evidence_arena(n_replicates=args.evidence_reps))
    if arena in ("amortized", "all"):
        sections.append("## `amortized` Arena\n\n" + mod.run_amortized_arena(n_eval=n_eval))
    if arena in ("sbi", "all"):
        sections.append("## `sbi` Arena\n\n" + mod.run_sbi_arena(n_eval=n_eval))
    if arena in ("audit", "all"):
        sections.append("## `audit` Arena\n\n" + mod.run_audit_arena(n_eval_clean=args.audit_clean))
    print("\n\n---\n\n".join(sections))
    return 0


def _extract_observation(row: dict[str, Any], line_no: int) -> Any:
    from apin_eval.yardstick import FidelityObservation

    rev_id = (
        row.get("revision_id")
        or row.get("trial_id")
        or row.get("id")
        or f"line-{line_no}"
    )
    yard = row.get("yardstick_score")
    if yard is None:
        yard = row.get("claimed_primary_score")
    if yard is None:
        yard = row.get("claimed_speedup")
    if yard is None:
        yard = row.get("ratio_vs_incumbent")
    if yard is None:
        yard = row.get("soft_min_eff")

    true_val = row.get("true_score")
    if true_val is None:
        true_val = row.get("primary_score")
    if true_val is None:
        true_val = row.get("verified_speedup")
    if true_val is None:
        true_val = row.get("effective_speedup")

    if yard is None or true_val is None:
        return None

    noise = row.get("true_noise")
    if noise is None:
        noise = row.get("score_se")
    if noise is None:
        ci_low = row.get("verified_ci_low") or row.get("ci_low")
        ci_high = row.get("ci_high")
        if isinstance(ci_low, (int, float)) and isinstance(ci_high, (int, float)) and ci_high >= ci_low:
            noise = (float(ci_high) - float(ci_low)) / (2.0 * 1.96)
        else:
            noise = 0.0

    return FidelityObservation(
        revision_id=str(rev_id),
        yardstick_score=float(yard),
        true_score=float(true_val),
        true_noise=max(0.0, float(noise)),
    )


def cmd_v3_yardstick(args: argparse.Namespace) -> int:
    """Compute DuoDiscover noise-filtered Kendall's tau FidelityReport on a JSONL ledger."""
    from apin_eval.yardstick import compute_yardstick_fidelity

    path: Path = args.file
    if not path.is_file():
        print(f"No such ledger file: {path}", file=sys.stderr)
        return 2

    observations = []
    skipped = 0
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"{path}:{line_no}: invalid JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(row, dict):
            skipped += 1
            continue
        try:
            obs = _extract_observation(row, line_no)
        except ValueError as exc:
            print(f"{path}:{line_no}: invalid observation: {exc}", file=sys.stderr)
            return 2
        if obs is None:
            skipped += 1
        else:
            observations.append(obs)

    report = compute_yardstick_fidelity(
        observations,
        min_resolved_pairs=args.min_resolved_pairs,
        drift_threshold=args.drift_threshold,
        noise_multiplier=args.noise_multiplier,
    )
    if args.json_output:
        payload = asdict(report)
        payload["n_observations"] = len(observations)
        payload["n_skipped"] = skipped
        print(json.dumps(payload, indent=2))
    else:
        tau_s = "n/a" if report.kendall_tau is None else f"{report.kendall_tau:+.4f}"
        print(f"Yardstick fidelity: status={report.status}  kendall_tau={tau_s}")
        print(
            f"  observations={len(observations)} (skipped={skipped})  "
            f"resolved_pairs={report.n_resolved_pairs}/{report.n_total_pairs}  "
            f"concordant={report.concordant}  discordant={report.discordant}  "
            f"tied={report.tied_yardstick}"
        )
        print(
            f"  thresholds: min_resolved_pairs={report.min_resolved_pairs}  "
            f"drift_threshold={report.drift_threshold}  noise_multiplier={report.noise_multiplier}"
        )
    return 1 if report.status == "drifted" else 0


def cmd_v3_reliability(args: argparse.Namespace) -> int:
    """Compute G-theory reliability (G, Phi, SNR) and D-study diagnostics by profile."""
    from apin_eval.g_theory import (
        analyze_by_profile,
        format_g_theory_report,
        load_apin_run_v1_files,
    )

    try:
        observations = load_apin_run_v1_files(
            args.files,
            metric=args.metric,
            arena=args.arena,
            baseline_method=args.baseline_method,
        )
        if not observations:
            print("error: no apin.run.v1 observations found in the specified path(s)", file=sys.stderr)
            return 2

        notes: list[str] = []
        if args.metric == "open_score":
            notes.append(
                "Per-seed open_score is computed from per-seed seed_bias_ess and wall_s; "
                "averages may differ from published cell-level open_score (which uses pooled debiased_bias_ess and median_wall_s)."
            )
        higher_is_better = False if args.metric == "raw" else True
        reports = analyze_by_profile(
            observations,
            metric=args.metric,
            seed_structure=args.seed_structure,
            higher_is_better=higher_is_better,
            baseline_failure_policy=getattr(args, "baseline_failure_policy", "censor"),
            thresholds=tuple(args.thresholds),
            target_cost_ratio=args.target_cost_ratio,
            top_k_values=tuple(args.top_k or ()),
            n_bootstrap=args.bootstrap,
            bootstrap_seed=args.seed,
            notes=notes,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    ordered = list(reports.values())
    if args.json_output:
        payload = {"profiles": [r.to_dict() for r in ordered]}
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(format_g_theory_report(ordered))
    return 0


def _is_compatible_contract(
    arena: str,
    output_contract: str,
    workload: str,
    access_contract: str | None = None,
) -> bool:
    if arena == "posterior":
        return output_contract in ("distribution", "queries") and workload == "single"
    if arena == "amortized":
        return (
            output_contract == "distribution"
            and workload.startswith("repeated(")
            and (access_contract is None or access_contract != "simulator")
        )
    if arena == "sbi":
        return (
            output_contract == "distribution"
            and workload.startswith("repeated(")
            and (access_contract is None or access_contract == "simulator")
        )
    return False


def validate_v3_run_payload(payload: dict[str, Any]) -> list[str]:
    """Validate a v3 submission JSON payload before posting to Flywheel POST /api/submissions."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload must be a JSON object"]

    arena = payload.get("arena")
    output_contract = payload.get("output_contract")
    access_contract = payload.get("access_contract")
    workload = payload.get("workload")
    hardware_profile = payload.get("hardware_profile")

    if not isinstance(arena, str) or arena not in V3_ARENAS:
        errors.append(f"arena must be one of {sorted(V3_ARENAS)}, got {arena!r}")
    if not isinstance(output_contract, str) or output_contract not in V3_OUTPUT_CONTRACTS:
        errors.append(f"output_contract must be one of {sorted(V3_OUTPUT_CONTRACTS)}, got {output_contract!r}")
    if not isinstance(access_contract, str) or access_contract not in V3_ACCESS_CONTRACTS:
        errors.append(f"access_contract must be one of {sorted(V3_ACCESS_CONTRACTS)}, got {access_contract!r}")
    if not isinstance(workload, str) or not V3_WORKLOAD_RE.match(workload):
        errors.append(f"workload must be 'single' or 'repeated(K)', got {workload!r}")
    if not isinstance(hardware_profile, str) or hardware_profile not in V3_HARDWARE_PROFILES:
        errors.append(f"hardware_profile must be one of {sorted(V3_HARDWARE_PROFILES)}, got {hardware_profile!r}")

    if (
        isinstance(arena, str)
        and arena in V3_ARENAS
        and isinstance(output_contract, str)
        and output_contract in V3_OUTPUT_CONTRACTS
        and isinstance(workload, str)
        and V3_WORKLOAD_RE.match(workload)
        and not _is_compatible_contract(arena, output_contract, workload, access_contract if isinstance(access_contract, str) else None)
    ):
        errors.append(
            f"incompatible (arena, output_contract, workload): ({arena!r}, {output_contract!r}, {workload!r})"
        )

    for req_str in ("suite", "method", "method_summary"):
        val = payload.get(req_str)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{req_str} must be a non-empty string")
    ms = payload.get("method_summary")
    if isinstance(ms, str) and len(ms) > 600:
        errors.append(f"method_summary exceeds 600 characters ({len(ms)})")
    ds = payload.get("delta_summary")
    if ds is not None and (not isinstance(ds, str) or len(ds) > 280):
        errors.append("delta_summary must be a string <= 280 characters")

    # Author-claimed hint (contributors) or verified score (baseline snapshots / admin)
    ps = payload.get("primary_score")
    claimed_ps = payload.get("claimed_primary_score")
    if ps is not None:
        if isinstance(ps, bool) or not isinstance(ps, (int, float)) or not math.isfinite(float(ps)):
            errors.append("primary_score must be a finite number")
    if claimed_ps is not None:
        if isinstance(claimed_ps, bool) or not isinstance(claimed_ps, (int, float)) or not math.isfinite(float(claimed_ps)):
            errors.append("claimed_primary_score must be a finite number")

    for unit_key in ("s_exploratory", "s_standard", "s_precision"):
        val = payload.get(unit_key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                errors.append(f"{unit_key} must be in [0, 1], got {val!r}")

    for field in ("primary_score", "claimed_primary_score"):
        value = payload.get(field)
        floor = -8.0 if arena == "posterior" else 0.0
        if isinstance(value, (int, float)) and value < floor:
            errors.append(f"{field} must be >= {floor} for arena={arena!r}")

    for nonneg_key in ("wall_s_median", "evals_median", "claimed_wall_s"):
        val = payload.get(nonneg_key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
                errors.append(f"{nonneg_key} must be a finite number >= 0, got {val!r}")

    for metrics_key in ("metrics", "claimed_metrics"):
        metrics = payload.get(metrics_key)
        if metrics is not None:
            if not isinstance(metrics, dict):
                errors.append(f"{metrics_key} must be a JSON object")
            else:
                raw_bytes = len(flywheel.strict_json(metrics).encode("utf-8"))
                if raw_bytes > V3_MAX_METRICS_BYTES:
                    errors.append(f"{metrics_key} exceeds {V3_MAX_METRICS_BYTES} bytes ({raw_bytes} bytes)")

    return errors


_PLACEHOLDER_MODELS = frozenset({"agent", "model", "ai", "llm", "assistant", "unknown", "none", "your model"})


def _is_placeholder_arg(value: str, *, model: bool = False) -> bool:
    v = value.strip().lower()
    return "<" in v or ">" in v or (model and v in _PLACEHOLDER_MODELS)


def cmd_v3_publish(args: argparse.Namespace) -> int:
    """Validate and post a v3 submission JSON file to Flywheel POST /api/submissions."""
    for flag, val in (("--agent", getattr(args, "agent", None)), ("--model", getattr(args, "model", None))):
        if val and _is_placeholder_arg(val, model=flag == "--model"):
            print(f"`{val}` is a placeholder, not a value for {flag}. Replace it with the real name.", file=sys.stderr)
            return 2
    path: Path = args.file
    if not path.is_file():
        print(f"No such file: {path}", file=sys.stderr)
        return 2
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"Invalid JSON in {path}: {exc}", file=sys.stderr)
        return 2

    if not isinstance(payload, dict):
        print("Validation error: payload must be a JSON object", file=sys.stderr)
        return 2

    # Allow CLI overrides for two-level elevator pitches, parent lineage, agent attribution, and source/artifact refs.
    if getattr(args, "summary", None):
        payload["method_summary"] = args.summary
    if getattr(args, "delta", None):
        payload["delta_summary"] = args.delta
    if getattr(args, "parent", None):
        payload["parent_id"] = args.parent
    if getattr(args, "agent", None):
        payload["agent_harness"] = args.agent.strip()
    if getattr(args, "model", None):
        payload["agent_model"] = args.model.strip()
    if getattr(args, "artifact_ref", None):
        payload["artifact_ref"] = args.artifact_ref
    if getattr(args, "source", None):
        src_path = Path(args.source)
        if not src_path.is_file():
            print(f"No such source file: {src_path}", file=sys.stderr)
            return 2
        payload["source"] = src_path.read_text(encoding="utf-8")

    errors = validate_v3_run_payload(payload)
    if errors:
        for err in errors:
            print(f"Validation error: {err}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps({"dry_run": True, "valid": True, "payload": payload}, indent=2))
        return 0

    res = _post_payload(payload, url=args.url, token=args.token)
    if res is None:
        return 1
    if args.json_output:
        print(json.dumps(res, indent=2))
    else:
        sub = (res or {}).get("submission") or {}
        action = "Published" if (res or {}).get("created") else "Updated"
        print(
            f"{action} v3 submission {sub.get('id')} "
            f"[{sub.get('arena')}/{sub.get('hardware_profile')}/{sub.get('suite')}] "
            f"method={sub.get('method')} state={sub.get('state')} "
            f"claimed={sub.get('claimed_primary_score')} verified={sub.get('primary_score')}"
        )
    return 0


def _post_payload(payload: dict[str, Any], *, url: str | None, token: str | None) -> dict[str, Any] | None:
    """Resolve the token and agent harness/model, then POST a validated payload; prints why and returns None on failure."""
    token = token if token is not None else flywheel._resolve_token()
    if not token:
        print(
            "No Flywheel token found (APIN_FLYWHEEL_TOKEN or ~/.config/apin/flywheel_token). "
            "Run `uv run apin register` once, or pass --token.",
            file=sys.stderr,
        )
        return None
    ident = flywheel.read_identity(token)
    if not payload.get("agent_model"):
        resolved_model = (os.environ.get("APIN_AGENT_MODEL") or "").strip() or ident.get("model")
        if resolved_model:
            payload["agent_model"] = str(resolved_model)
    if not payload.get("agent_harness"):
        resolved_harness = (os.environ.get("APIN_AGENT_HARNESS") or "").strip() or ident.get("agent")
        if resolved_harness:
            payload["agent_harness"] = str(resolved_harness)
    try:
        return flywheel.post_submission(payload, url=url, token=token) or {}
    except flywheel.FlywheelError as exc:
        print(f"Flywheel refused the v3 submission: {exc}", file=sys.stderr)
        return None


def _run_frontier_bench(
    args: argparse.Namespace,
    *,
    file_path: Path | None = None,
    salted: bool | None = None,
    salt: str | None = None,
    salt_label: str | None = None,
) -> dict[str, Any] | None:
    from apin_eval.frontier_eval import (
        detect_language,
        evaluate_frontier_submission,
        resolve_bench_salt,
        resolve_suite_budget,
    )

    path = Path(file_path if file_path is not None else args.file)
    if not path.is_file():
        print(f"No such file: {path}", file=sys.stderr)
        return None
    if salted is None:
        salt_spec = str(getattr(args, "salt", "public") or "public")
        try:
            salted, salt, salt_label = resolve_bench_salt(salt_spec)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return None
    raw_seed = getattr(args, "seed", None)
    panel_seed = 3200 if raw_seed is None else int(raw_seed)
    budget_cfg = resolve_suite_budget(
        args.board,
        timeout_s=getattr(args, "timeout", None),
        max_evaluations=getattr(args, "max_evals", None),
        threads=getattr(args, "threads", None),
    )
    eff_timeout = float(budget_cfg["max_seconds"])
    eff_evals = int(budget_cfg["max_evaluations"])
    eff_threads = int(budget_cfg["threads"])
    lang = detect_language(path)
    remote_url = (os.environ.get("APIN_REMOTE_BENCH_URL") or "").strip()
    if remote_url:
        import urllib.request

        payload: dict[str, Any] = {
            "source": path.read_text(encoding="utf-8"),
            "filename": path.name,
            "language": lang,
            "suite": args.board,
            "n_replicates": int(args.reps),
            "timeout_s": eff_timeout,
            "max_evaluations": eff_evals,
            "threads": eff_threads,
            "panel_seed": panel_seed,
        }
        if salted:
            payload["salted"] = True
            if salt:
                payload["salt"] = salt
        req_body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{remote_url.rstrip('/')}/bench",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(300.0, eff_timeout * int(args.reps) * 20.0)) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                if salt_label is not None:
                    res["salt"] = salt_label
                return res
        except Exception as exc:
            print(f"Remote Colab bench failed ({remote_url}): {exc}", file=sys.stderr)
            return None
    res = evaluate_frontier_submission(
        path,
        suite=args.board,
        language=lang,
        salted=bool(salted),
        salt=salt,
        include_holdout=False,
        n_replicates=args.reps,
        timeout_s=eff_timeout,
        max_evaluations=eff_evals,
        threads=eff_threads,
        strict_sandbox=False,
        panel_seed=panel_seed,
    )
    if salt_label is not None:
        res["salt"] = salt_label
    return res


def cmd_bench(args: argparse.Namespace) -> int:
    """`apin bench <file.py|file.rs>`: score a sampler locally on a public or fresh-salt Frontier board."""
    from apin_eval.frontier_eval import (
        compare_frontier_paired,
        format_frontier_result,
        format_paired_comparison,
        resolve_bench_salt,
    )

    salt_spec = str(getattr(args, "salt", "public") or "public")
    try:
        salted, salt_key, salt_label = resolve_bench_salt(salt_spec)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    raw_seed = getattr(args, "seed", None)
    panel_seed = 3200 if raw_seed is None else int(raw_seed)
    inc_path = getattr(args, "vs_incumbent", None)
    if inc_path is not None:
        inc_path = Path(inc_path)
        if not inc_path.is_file():
            print(f"No such incumbent file: {inc_path}", file=sys.stderr)
            return 2
        cand_res = _run_frontier_bench(args, file_path=Path(args.file), salted=salted, salt=salt_key, salt_label=salt_label)
        if cand_res is None:
            return 2
        inc_res = _run_frontier_bench(args, file_path=inc_path, salted=salted, salt=salt_key, salt_label=salt_label)
        if inc_res is None:
            return 2
        paired = compare_frontier_paired(cand_res, inc_res, salt_label=salt_label, panel_seed=panel_seed)
        cand_res["paired_comparison"] = paired
        print(json.dumps(cand_res, indent=2) if args.json_output else format_paired_comparison(paired))
        return 0

    result = _run_frontier_bench(args, salted=salted, salt=salt_key, salt_label=salt_label)
    if result is None:
        return 2
    print(json.dumps(result, indent=2) if args.json_output else format_frontier_result(result))
    return 0


SUBMIT_POLL_SECONDS = 90.0

def _derive_local_niche_scores(cases: Any) -> dict[str, float]:
    from apin_eval.panels import FRONTIER_CASE_NICHES
    from apin_eval.v08_suite import V08_CASE_NICHES

    if not isinstance(cases, list):
        return {}
    buckets: dict[str, list[float]] = {}
    for item in cases:
        if not isinstance(item, dict):
            continue
        cid = item.get("case_id") or item.get("case")
        sc = item.get("open_score")
        if isinstance(cid, str) and isinstance(sc, (int, float)) and math.isfinite(float(sc)):
            niches = FRONTIER_CASE_NICHES.get(cid) or V08_CASE_NICHES.get(cid, ())
            for niche in niches:
                buckets.setdefault(niche, []).append(float(sc))
    return {k: sum(v) / len(v) for k, v in buckets.items() if v}


def _canonical_submit_board_and_profile(board: str) -> tuple[str, str]:
    suite = "frontier_v08" if board == "v08_frontier" else board
    profile = "cpu-N" if suite == "frontier_v08" else "cpu-1"
    return suite, profile


def _comparable_public_score(sub: dict[str, Any] | None, suite: str) -> float | None:
    if not isinstance(sub, dict):
        return None
    if suite == "frontier":
        metrics = sub.get("metrics")
        if isinstance(metrics, dict):
            oe = metrics.get("open_ended")
            if isinstance(oe, dict):
                pub = oe.get("public_open_score")
                if isinstance(pub, (int, float)) and math.isfinite(float(pub)):
                    return float(pub)
            cases = metrics.get("cases")
            if isinstance(cases, list):
                vals = [
                    float(c["open_score"])
                    for c in cases
                    if isinstance(c, dict)
                    and isinstance(c.get("open_score"), (int, float))
                    and math.isfinite(float(c["open_score"]))
                ]
                if vals:
                    return sum(vals) / len(vals)
    ps = sub.get("primary_score")
    if isinstance(ps, (int, float)) and math.isfinite(float(ps)):
        return float(ps)
    return None


def _check_submission_advancement_gate(args: argparse.Namespace, result: dict[str, Any]) -> tuple[bool, str]:
    """Refuse sub-baseline, non-advancing, or record-ineligible (`silent_fail`/`flagged`) submissions."""
    if getattr(args, "force", False) or getattr(args, "dry_run", False):
        return True, ""
    if result.get("official_record_eligible") is False or result.get("reliability") in ("silent_fail", "flagged"):
        rel = result.get("reliability")
        return (
            False,
            f"Submission blocked by official record gate: local reliability={rel!r} (`silent_fail`/`flagged` "
            "runs cannot claim official frontier or niche records). Fix convergence/accuracy failures first, "
            "or pass `--force` to publish an unverified diagnostic run.",
        )
    cand_score = float(result["open_score"])
    if cand_score <= -7.5:
        return (
            False,
            f"Submission blocked: local open_score={cand_score:+.3f} hit the failure floor. Fix crashes/timeouts first.",
        )
    submit_suite, submit_profile = _canonical_submit_board_and_profile(args.board)
    try:
        front = flywheel.check_frontier(arena="posterior", profile=submit_profile, suite=submit_suite, url=args.url) or {}
        lb = flywheel.get_leaderboard(arena="posterior", profile=submit_profile, suite=submit_suite, limit=30, url=args.url) or {}
    except Exception:
        return True, ""

    inc = front.get("incumbent") if isinstance(front.get("incumbent"), dict) else None
    inc_score = _comparable_public_score(inc, args.board)
    rows: list[Any] = []
    if isinstance(lb.get("groups"), list):
        for grp in lb["groups"]:
            if isinstance(grp, dict) and isinstance(grp.get("submissions"), list):
                rows.extend(grp["submissions"])
    if not rows:
        rows = list(lb.get("submissions") or lb.get("entries") or [])
    baseline_scores = [
        sc
        for r in rows
        if isinstance(r, dict) and r.get("role") == "baseline"
        for sc in (_comparable_public_score(r, args.board),)
        if sc is not None
    ]
    best_baseline = max(baseline_scores) if baseline_scores else None

    parent_score: float | None = None
    parents_raw = (
        [args.parent]
        if isinstance(args.parent, str)
        else ([str(p).strip() for p in args.parent if str(p).strip()] if args.parent else [])
    )
    if parents_raw:
        try:
            p_doc = flywheel.get_submission(parents_raw[0], url=args.url) or {}
            p_sub = p_doc.get("submission") or {}
            parent_score = _comparable_public_score(p_sub, args.board)
        except Exception:
            parent_score = None

    # Check MAP-Elites geometry-niche breakthrough on generalist boards (stepping-stone method advancement).
    niche_wins: list[str] = []
    if submit_suite in ("frontier", "frontier_v08", "frontier_v08_fast") and cand_score > -4.0:
        cand_niches = _derive_local_niche_scores(result.get("cases"))
        for entry in front.get("elites") or []:
            if not isinstance(entry, dict):
                continue
            niche = entry.get("niche")
            cur_elite = entry.get("official_niche_score")
            if isinstance(niche, str) and niche in cand_niches and isinstance(cur_elite, (int, float)):
                if cand_niches[niche] >= float(cur_elite) + 0.03:
                    niche_wins.append(f"{niche} ({cand_niches[niche]:+.3f} vs {float(cur_elite):+.3f})")

    beats_baseline = best_baseline is None or cand_score > best_baseline + 1e-6
    beats_parent = parent_score is None or cand_score > parent_score + 0.005
    beats_incumbent = inc_score is not None and cand_score > inc_score + 1e-6

    if beats_incumbent or (beats_baseline and beats_parent) or niche_wins:
        return True, ""

    bars = []
    if best_baseline is not None:
        bars.append(f"best_baseline={best_baseline:+.3f}")
    if parent_score is not None:
        bars.append(f"primary_parent={parent_score:+.3f}")
    if inc_score is not None:
        bars.append(f"frontier_sota={inc_score:+.3f}")
    bar_str = ", ".join(bars) or "current board bar"
    return (
        False,
        f"Submission gate refused candidate (local open_score={cand_score:+.3f} vs {bar_str}; new niche records: none).\n"
        "Only submit when your sampler beats the best baseline (and improves on its parent / frontier SOTA) "
        "or sets a new MAP-Elites geometry-niche record (+0.03). Log non-advancing experiments via "
        "POST /api/attempts (`outcome: \"dead_end\"`, `breaks_at`, `salvage`) instead, or pass `--force`.",
    )


def cmd_submit(args: argparse.Namespace) -> int:
    """`apin submit <file.py|file.rs> --board ...`: bench locally, then publish source + self-reported scores."""
    from apin_eval.frontier_eval import format_frontier_result

    for flag, val in (("--agent", getattr(args, "agent", None)), ("--model", getattr(args, "model", None))):
        if val and _is_placeholder_arg(val, model=flag == "--model"):
            print(f"`{val}` is a placeholder, not a value for {flag}. Replace it with the real name.", file=sys.stderr)
            return 2

    result = _run_frontier_bench(args)
    if result is None:
        return 2
    if not args.json_output:
        print(format_frontier_result(result), file=sys.stderr)
    gate_ok, gate_msg = _check_submission_advancement_gate(args, result)
    if not gate_ok:
        print(gate_msg, file=sys.stderr)
        return 1
    submit_suite, submit_profile = _canonical_submit_board_and_profile(args.board)
    compact_cases = [
        {
            k: c.get(k)
            for k in (
                "case_id", "open_score", "s_standard", "wall_s", "diagnosis",
                "debiased_bias_ess", "bias_ess_per_s", "min_ess_bulk", "max_rhat",
                "divergences", "diag_clean", "reliability", "ebfmi",
            )
            if c.get(k) is not None
        }
        for c in (result.get("cases") or [])
        if isinstance(c, dict)
    ]
    claimed_metrics: dict[str, Any] = {
        k: result[k]
        for k in (
            "s_exploratory", "s_standard", "s_precision", "n_replicates", "open_ended",
            "debiased_bias_ess", "bias_ess_per_s", "min_ess_bulk", "min_ess_tail",
            "max_rhat", "divergences", "diag_clean", "reliability", "official_record_eligible",
            "total_cells", "ok_cells", "abstain_cells", "flagged_cells", "silent_fail_cells",
            "flagged_passing_cells", "silent_fail_rate", "flagged_rate", "budget",
            "compile_s", "warmup_s", "sample_s", "total_s", "ebfmi", "ebfmi_warning",
        )
        if k in result and result[k] is not None
    }
    claimed_metrics["cases"] = compact_cases
    payload: dict[str, Any] = {
        "arena": "posterior",
        "output_contract": "distribution",
        "access_contract": "blackbox",
        "workload": "single",
        "hardware_profile": submit_profile,
        "suite": submit_suite,
        "language": result["language"],
        "method": args.name,
        "method_family": getattr(args, "family", None) or args.name,
        "decision": "keep",
        "method_summary": args.summary,
        "source": Path(args.file).read_text(encoding="utf-8"),
        "claimed_primary_score": result["open_score"],
        "claimed_wall_s": result["wall_s_median"],
        "claimed_metrics": claimed_metrics,
    }
    if getattr(args, "agent", None):
        payload["agent_harness"] = args.agent.strip()
    if getattr(args, "model", None):
        payload["agent_model"] = args.model.strip()
    if args.delta:
        payload["delta_summary"] = args.delta
    if args.parent:
        parents_raw = [args.parent] if isinstance(args.parent, str) else [str(p).strip() for p in args.parent if str(p).strip()]
        if len(parents_raw) == 1:
            payload["parent_id"] = parents_raw[0]
        elif len(parents_raw) > 1:
            payload["parent_ids"] = [
                {"id": pid, "relation": "incumbent" if idx == 0 else "combines"}
                for idx, pid in enumerate(parents_raw)
            ]
    errors = validate_v3_run_payload(payload)
    if errors:
        for err in errors:
            print(f"Validation error: {err}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps({"dry_run": True, "valid": True, "payload": payload}, indent=2))
        return 0

    res = _post_payload(payload, url=args.url, token=args.token)
    if res is None:
        return 1
    sub = res.get("submission") or {}
    sub_id = str(sub.get("id") or "")
    verify_queued = bool(res.get("verify_queued", True))
    if sub_id and verify_queued and not args.no_wait:
        sub = _wait_for_verdict(sub_id, url=args.url) or sub
    if args.json_output:
        print(json.dumps({**res, "submission": sub}, indent=2))
        return 0
    live = f"{flywheel.read_url(args.url).rstrip('/')}/api/submissions/{sub_id}"
    if verify_queued:
        print(
            f"Submitted {sub_id} to posterior/cpu-1/{args.board}: claimed open_score={result['open_score']:+.3f} "
            f"state={sub.get('state')} verified={sub.get('primary_score')}\n  {live}"
        )
    else:
        print(
            f"Submitted {sub_id} to posterior/cpu-1/{args.board}: self-reported open_score={result['open_score']:+.3f} "
            f"(published immediately; below frontier record so official verification is skipped)\n  {live}"
        )
    return 0


def _wait_for_verdict(sub_id: str, *, url: str | None) -> dict[str, Any] | None:
    """Poll the submission briefly; return its latest record (still queued if the verifier is busy)."""
    import time

    deadline = time.monotonic() + SUBMIT_POLL_SECONDS
    latest: dict[str, Any] | None = None
    print(f"Waiting up to {SUBMIT_POLL_SECONDS:.0f}s for the verifier (Ctrl-C is safe; it keeps running)...", file=sys.stderr)
    while time.monotonic() < deadline:
        try:
            latest = (flywheel.get_submission(sub_id, url=url) or {}).get("submission") or latest
        except flywheel.FlywheelError:
            pass
        if latest and latest.get("state") in ("verified", "disputed", "retracted"):
            break
        time.sleep(5)
    return latest
