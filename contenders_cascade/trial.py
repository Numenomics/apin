"""Paired local development trials on the public APIN Frontier panel."""

import argparse
import hashlib
import itertools
import json
import math
import platform
import subprocess
import tempfile
from pathlib import Path

from apin_eval import frontier_eval as frontier
from apin_eval.broker import broker_binary
from apin_eval.contracts import DEFAULT_RUNGS, RunSubmission
from apin_eval.scorer import score_benchmark
from harness.model_bench import UnconstrainedAffineTransform, _derive_keyed_u32

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT.parent / "numenomics"
BASE = "5fbf5ffc6074a918881d050a51b5faf7e1d9ce2d"
ARMS = ("v03", "identity", "quadratic")
TRANSPORT_ARMS = ("v03", "refresh", "transport")
EXTENSIONS = ("transport", "grid", "mixture")
GUARDED = ("transport", "mixture", "guarded")
ENSEMBLE = ("transport", "guarded", "ensemble")
CONTROL = ("guarded", "uncoupled", "ensemble")
RANKED = ("guarded", "ensemble", "ranked")
LOCAL_TAILS = ("v03", "guarded", "ensemble", "local_tails")
SEARCH = ("v03", "local_tails", "random_ray", "guided")
SCATTER = ("v03", "guided", "radii", "balanced")
ROBUST = ("v03", "guided", "radii", "robust")
SLICES = ("v03", "robust", "pooled", "coordinate", "oblique")
SUITE = "frontier"


def revision(repo):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    if git("status", "--porcelain", "--ignore-submodules=all"):
        raise ValueError(f"Commit changes in {repo.name} before measuring")
    return git("rev-parse", "HEAD")


def sources():
    commits = {"engine": revision(ENGINE), "apin": revision(ROOT)}
    # The compatibility crate still carries the old vNext name.
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "--quiet",
            BASE,
            "HEAD",
            "--",
            "crates/numenomics-vnext",
            "crates/numenomics-core",
            "crates/numenomics-ir",
            "crates/numenomics-algo",
            "crates/numenomics-diag",
            "crates/numenomics-sbi",
            "crates/numenomics-cert-pdmp",
        ],
        cwd=ENGINE,
        check=True,
    )
    return commits


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(arms):
    target = ROOT / "target" / "cascade"
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--manifest-path",
            str(ENGINE / "crates/numenomics-engine/Cargo.toml"),
            "-p",
            "numenomics-engine",
            "--bin",
            "numenomics-worker",
            "--target-dir",
            str(target),
        ],
        cwd=ENGINE,
        check=True,
    )
    worker = target / "release" / "numenomics-worker"
    return {arm: worker for arm in arms}


def schedule(
    cases, reps, arms=ARMS, *, split="public", key_material=frontier.PUBLIC_KEY
):
    for index, case in enumerate(cases):
        key = (SUITE, split, key_material, case.case_id)
        transform = UnconstrainedAffineTransform.from_seed(
            case.target.dim, _derive_keyed_u32("apin:frontier-transform", *key)
        )
        for rep in range(reps):
            seed = _derive_keyed_u32("apin:frontier-worker", *key, rep)
            offset = (index + rep) % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                yield case, transform, rep, seed, arm


def archive_metrics(value):
    """Retain infinite diagnostics on degenerate draws in strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: archive_metrics(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [archive_metrics(v) for v in value]
    return value


def score(cases, submissions, reps, *, breakdown=None):
    report = score_benchmark(
        [case.case_spec for case in cases],
        submissions,
        budgets=frontier.FRONTIER_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=reps,
    )
    runs = []
    metrics = {(s.case_id, s.run_id): s for s in report.open_ended.run_scores}
    for run in report.evaluated_runs:
        entry = metrics[run.case_id, run.run_id]
        runs.append(
            {
                "case": run.case_id,
                "rep": run.run_id,
                "status": run.status,
                "error": run.error,
                "seconds": run.wall_seconds
                if math.isfinite(run.wall_seconds)
                else None,
                "normalized_error": entry.normalized_error
                if math.isfinite(entry.normalized_error)
                else None,
                "open_score": entry.open_score,
                **(
                    {"ratios": breakdown(run, entry.normalized_error)}
                    if breakdown
                    else {}
                ),
                "standard": {
                    b.name: bool(run.passes[b.name, "Standard"])
                    for b in frontier.FRONTIER_BUDGETS
                },
            }
        )
    return archive_metrics({**frontier._summarize(report, cases, reps), "runs": runs})


def paired_standard(arms):
    """Report each pass gained or lost on the same case, seed and deadline."""
    if tuple(arms) not in (
        ARMS,
        TRANSPORT_ARMS,
        EXTENSIONS,
        GUARDED,
        ENSEMBLE,
        CONTROL,
        RANKED,
        LOCAL_TAILS,
        SEARCH,
        SCATTER,
        ROBUST,
        SLICES,
    ):
        raise ValueError("unexpected study arms or comparison order")
    expected = {
        (case, rep)
        for case in frontier.FRONTIER_BOARD_SPECS[SUITE].case_ids
        for rep in range(next(iter(arms.values()))["n_replicates"])
    }
    by_arm = {}
    for arm in arms:
        runs = arms[arm]["runs"]
        index = {(r["case"], r["rep"]): r["standard"] for r in runs}
        if not expected or index.keys() != expected or len(runs) != len(expected):
            raise ValueError(f"{arm} has missing, duplicate or unexpected runs")
        by_arm[arm] = index
    comparisons = []
    for base, new in itertools.combinations(arms, 2):
        for budget in frontier.FRONTIER_BUDGETS:

            def passes(arm, name=budget.name):
                return {pair for pair, checks in by_arm[arm].items() if checks[name]}

            old, current = passes(base), passes(new)
            comparisons.append(
                {
                    "base": base,
                    "candidate": new,
                    "seconds": budget.max_seconds,
                    "retained": len(old & current),
                    "gained": sorted(current - old),
                    "lost": sorted(old - current),
                    "neither": len(expected - old - current),
                }
            )
    return comparisons


def collect(binaries, jobs):
    timeout = max(b.max_seconds for b in frontier.FRONTIER_BUDGETS)
    from apin_eval.broker import run_native_executable_via_broker

    submissions = {arm: [] for arm in binaries}
    order = []
    with frontier._pinned_to_one_cpu(True) as cpu:
        if cpu is None:
            raise RuntimeError("cpu-1 requires CPU affinity")
        for case, transform, rep, seed, arm in jobs:
            with tempfile.TemporaryDirectory(prefix="apin_trial_") as tmp:
                affine_path = Path(tmp) / "affine.json"
                affine_path.write_text(
                    json.dumps(
                        {
                            "A": transform.A.tolist(),
                            "b": transform.b.tolist(),
                            "log_abs_det_A": float(transform.log_abs_det_A),
                        }
                    )
                )
                target_path = None
                params = frontier._native_target_json(case)
                if params is not None:
                    target_path = Path(tmp) / "target.json"
                    target_path.write_text(json.dumps(params))
                res = run_native_executable_via_broker(
                    binaries[arm],
                    extra_args=("{fd}", "{dim}", "--arm", arm),
                    synthetic=case.case_id,
                    affine_json=affine_path,
                    target_json=target_path,
                    workers=1,
                    max_draws=frontier.MAX_DRAWS_PER_RUN,
                    max_evaluations=frontier.NATIVE_MAX_EVALUATIONS,
                    max_seconds=timeout,
                    seed=seed,
                    strict_sandbox=False,
                )
            if res.status == "setup_error":
                raise RuntimeError(f"strict sandbox unavailable for rust worker: {res.error}")
            status = (
                res.status
                if res.status in ("ok", "timeout", "crash", "invalid")
                else "crash"
            )
            draws = transform.z_to_u(res.draws) if res.draws is not None else None
            wall, log_w, error = res.wall_seconds, res.log_weights, res.error
            order.append([case.case_id, rep, seed, arm])
            submissions[arm].append(
                RunSubmission(
                    case.case_id,
                    frontier.METHOD_ID,
                    rep,
                    wall,
                    status,
                    draws,
                    log_w,
                    error=error,
                )
            )
            print(case.case_id, rep, arm, status, error or "", flush=True)
    return cpu, order, submissions


def trial(binaries, reps):
    cases = frontier.build_frontier_board_panel(SUITE)
    cpu, order, submissions = collect(binaries, schedule(cases, reps, tuple(binaries)))
    return {
        "cpu": cpu,
        "order": order,
        "arms": {arm: score(cases, submissions[arm], reps) for arm in binaries},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reps", type=int, default=3)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--search",
        action="store_true",
        help="compare random and guided searches against local tails",
    )
    group.add_argument(
        "--local-tails",
        action="store_true",
        help="compare shared and local radial powers",
    )
    group.add_argument(
        "--ranked", action="store_true", help="compare guarded, ensemble and ranked"
    )
    group.add_argument(
        "--control",
        action="store_true",
        help="compare guarded and both final-move variants",
    )
    group.add_argument(
        "--ensemble",
        action="store_true",
        help="compare transport, guarded and ensemble",
    )
    group.add_argument(
        "--guarded", action="store_true", help="compare transport, mixture and guarded"
    )
    group.add_argument(
        "--extensions", action="store_true", help="compare transport, grid and mixture"
    )
    group.add_argument(
        "--transport", action="store_true", help="compare v0.3, refresh and transport"
    )
    args = parser.parse_args()
    if args.reps < 1 or args.output.exists():
        parser.error("Choose positive repetitions and a new output file")
    commits = sources()
    arms = TRANSPORT_ARMS if args.transport else ARMS
    if args.guarded:
        arms = GUARDED
    if args.ensemble:
        arms = ENSEMBLE
    if args.control:
        arms = CONTROL
    if args.ranked:
        arms = RANKED
    if args.local_tails:
        arms = LOCAL_TAILS
    if args.search:
        arms = SEARCH
    binaries = build(EXTENSIONS if args.extensions else arms)
    artifacts = {**binaries, "broker": broker_binary()}
    hashes = {k: digest(v) for k, v in artifacts.items()}
    result = trial(binaries, args.reps)
    result["paired_standard"] = paired_standard(result["arms"])
    for row in result["paired_standard"]:
        print(
            f"{row['candidate']} vs {row['base']} at {row['seconds']:g}s "
            f"retained {row['retained']}, gained {len(row['gained'])}, "
            f"lost {len(row['lost'])}, neither passed {row['neither']}"
        )
    if sources() != commits or hashes != {k: digest(v) for k, v in artifacts.items()}:
        raise RuntimeError("Sources or binaries changed during the trial")
    result.update(
        {
            "kind": "local-development",
            "suite": SUITE,
            "hardware": "cpu-1",
            "split": "public",
            "platform": platform.platform(),
            "revisions": commits,
            "baseline": BASE,
            "sha256": hashes,
            "max_draws": frontier.DRAWS_PER_RUN,
            "max_evaluations": frontier.NATIVE_MAX_EVALUATIONS,
            "budgets_s": {b.name: b.max_seconds for b in frontier.FRONTIER_BUDGETS},
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        }
    )
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        f.write(payload + "\n")


if __name__ == "__main__":
    main()
