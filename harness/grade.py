"""The grader: one score for one sampler file, used by every caller that ranks a sampler.

A trial's result is its speed-up: the file's score at the standard configuration (`soft_min_eff`,
the geometric mean of its class efficiencies, see `class_score`) divided by the frozen score of
the lane's starting code at the same configuration. Three callers use this module and differ only
in the seed:

  1. the lane loop (`apin autoresearch eval`, harness/autoresearch.py), on the public seed,
  2. an agent's own check inside a benchmark container, which is the same command,
  3. the benchmark verifier (harbor/verify.py), on a hidden seed, after the agent has finished.

`score_file` runs Tier 0 (lint, lane seam, isolated replay, invariance smoke test), then Tier 1
(`repeats` separately seeded suites at `dims`), then, only after a purely statistical Tier 1
rejection, a targeted check of each rejected target on the configuration's confirmation seed
(`confirm_targets`). For a given file and configuration the result is deterministic. The suites of
a Tier 1 pass may run in parallel processes (`suite_workers`), which changes wall time only.

The hidden verifier seeds are not in this module. They live in harbor/verify.py, which never
reaches an agent container. Every constant here can change a score, so this file is part of the
judge digest (harness/judge.py::judge_digest).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import invariance, ipc, logdensity, shapes
from .models import ROOT

# Public seeds. The lane loop and an agent's own check score on these. They are disjoint from
# every hidden verifier seed (harbor/verify.py), so tuning a sampler to them does not carry over to
# the final grade. A seed s uses suites seeded up to about s + 60,000.
PUBLIC_SEED = 15800004
PUBLIC_CONFIRMATION_SEED = 60352169

# The standard configuration. REPEATS comes from an A/A calibration (scripts/calibrate_harbor_noise.py):
# harbor/README.md lists how far copies of one sampler that differ only in their random numbers
# score apart at 2, 4 and 8 repeats.
REPEATS = 8
DIMS = (6, 20)
N_CHAINS = 48
# Transitions per exact-start chain. Efficiency is the ESS gained over these steps, and a speed-up
# measured over 16 steps differed from its value over 1,024 steps by up to 29%, over 256 steps by
# up to 12% (harbor/README.md).
K_STEPS = 256
# Transitions per dispersed-start chain. Those chains only gate late movement and are not scored,
# so they stay short.
DISPERSED_STEPS = 16
ADAPT_DRAWS = 100
HORIZON_STEPS = 500

# A speed-up counts as a gain only when it beats the comparison by this factor. It is the smallest
# multiple of 0.05 that no copy of a lane's starting code reached in the A/A calibration (copies
# differ only in their random numbers), and at which the spread measured there gives a copy
# about one chance in twenty or less of counting as a gain, in every lane (harbor/README.md).
# flywheel/src/index.ts holds the same number as STEP_MARGIN.
IMPROVEMENT_MARGIN = 1.20

# Some Tier 1 gates can fail a valid sampler by chance, and across the many targets of a pass they
# do now and then. A file whose only Tier 1 failures are of these kinds is not invalid yet. Each
# such target is checked once more (`confirm_targets`): the same target and the same tuning, new
# chains on the confirmation seed, CONFIRM_CHAINS exact-start chains tested at level
# CONFIRM_ALPHA and CONFIRM_DISPERSED dispersed-start chains. The file is valid when every such
# check passes. harbor/README.md gives the rule and its reasons.
#
# The kinds, by the start of the failure reason: the two families of stationarity tests, and the
# movement gate of the dispersed-start chains. That gate reads the late steps of 24 chains
# started far in the tails. A sampler that seldom moves out there shows no movement at all in
# some batches of 24: the A1 starting code did on one hybrid Rosenbrock target (late movement 0
# with 24 chains, 0.30 with 96 chains and the same tuning). A kernel that never moves fails the
# larger batch too. A scored functional with zero measured gain on the exact-start chains stays a
# final failure at this budget: the file gained nothing in 48 x K_STEPS transitions, so it has no
# efficiency to report, whatever the reason.
STATISTICAL_REJECTIONS = ("invariance rejected on", "rank test rejected on",
                          "stuck/identity kernel: late mean latent step")
CONFIRM_CHAINS = 192
CONFIRM_ALPHA = 0.01
CONFIRM_DISPERSED = 96

# A speed-up must not be bought with one class. A file whose efficiency on any class is under
# CLASS_FLOOR times the starting code's is never a gain, whatever its overall speed-up
# (`class_floor_problem`).
CLASS_FLOOR = 0.5
# The target classes of every suite (`build_suite`), which the class floor needs all of.
CLASSES = ("banana", "funnel", "gaussian_illcond", "hybrid_rosenbrock", "mixture_crossable", "student_t")


# Suites of one Tier 1 pass evaluated at once, unless this environment variable says otherwise.
# The count changes wall time only, so it is in no configuration and no frozen key.
ENV_SUITE_WORKERS = "APIN_SUITE_WORKERS"
DEFAULT_SUITE_WORKERS = 2


def config(*, seed: int = PUBLIC_SEED, confirmation_seed: int | None = PUBLIC_CONFIRMATION_SEED,
           dims: tuple[int, ...] = DIMS, repeats: int = REPEATS, n_chains: int = N_CHAINS,
           k_steps: int = K_STEPS, adapt_draws: int = ADAPT_DRAWS,
           horizon_steps: int = HORIZON_STEPS, dispersed_steps: int = DISPERSED_STEPS) -> dict:
    """A full scoring configuration. With no arguments it is the standard public one. It is part
    of every frozen key, so two scores are comparable only when their configurations are equal."""
    return {
        "seed": int(seed), "dims": [int(d) for d in dims], "repeats": int(max(1, repeats)),
        "n_chains": int(n_chains), "k_steps": int(k_steps), "dispersed_steps": int(dispersed_steps),
        "adapt_draws": int(adapt_draws), "horizon_steps": int(horizon_steps),
        "confirmation_seed": None if confirmation_seed is None else int(confirmation_seed),
    }


def is_standard(cfg: dict) -> bool:
    """True for the standard public configuration, the only one whose trials get a speed-up."""
    return cfg == config()


# ---------------------------------------------------------------------------------------------
# Tier 0
# ---------------------------------------------------------------------------------------------

_LOAD_CHECK = (
    "import sys; from pathlib import Path; from harness import judge, sandbox; "
    "p = Path(sys.argv[1]); sandbox.confine_worker(p); judge.resolve_lane_submission(p, sys.argv[2] or None)"
)


def load_check(sub_path: Path, lane: str | None) -> None:
    """Check that a submission imports and exposes its lane's seam, in a confined child process.

    A submission is untrusted code: a benchmark candidate, or another contributor's trial being
    rerun. It must never be imported in this process, which computes the statistics and writes
    the verdict, so the import happens in a child confined like the sampling workers."""
    try:
        res = subprocess.run(
            [sys.executable, "-c", _LOAD_CHECK, str(Path(sub_path).resolve()), lane or ""],
            capture_output=True, text=True, timeout=120, cwd=str(ROOT),
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("submission did not finish importing within 120 s") from e
    if res.returncode != 0:
        lines = [ln for ln in res.stderr.strip().splitlines() if ln.strip()]
        raise RuntimeError(lines[-1] if lines else f"submission failed to load (exit {res.returncode})")


def eval_tier0(sub_path: Path, seed: int, work_dir: Path, *, lane: str | None = None,
               horizon_steps: int = HORIZON_STEPS) -> tuple[bool, dict]:
    """Tier 0 fast reject: AST lint, lane seam, isolated ABI + replay, calibrated invariance smoke."""
    try:
        logdensity.check_imports(Path(sub_path).read_text())
        load_check(sub_path, lane)
    except Exception as e:
        return False, {"stage": "load_lint", "error": str(e)}

    # 1. Isolated 3-process ABI + frozen tuning + 5-step replay on a fresh rotated Gaussian (d=4)
    g4 = shapes.IllCondGaussian(dim=4, seed=seed + 11, rotated=True, kappa=25.0)
    try:
        _, summary = ipc.execute_run_isolated(
            g4, sub_path, logdensity.Budget(1, 20, 200_000, 30.0),
            run_seed=seed + 13, work_dir=work_dir / "t0_abi", replay_count=5, lane=lane,
        )
    except Exception as e:
        return False, {"stage": "abi_replay", "error": str(e)}

    # 2. Isolated exact-draw invariance + dispersed-start mixing smoke on rotated Gaussian & small funnel
    smoke_targets = [
        shapes.IllCondGaussian(dim=6, seed=seed + 17, rotated=True, kappa=25.0),
        shapes.NealsFunnel(dim=4, seed=seed + 19, rotated=False, v_sd=2.0),
    ]
    checks = []
    for tgt in smoke_targets:
        res = invariance.check_target_invariance(
            tgt, sub_path, seed=seed + 23, n_chains=48, k_steps=12, adapt_draws=80,
            alpha=0.0005, lane=lane, isolated=True, horizon_steps=horizon_steps,
        )
        checks.append({
            "target": tgt.family, "passed": res.passed, "max_z": round(res.max_z, 3),
            "z_thresh": round(res.z_threshold, 3), "b2_max": round(res.b2_max, 5),
            "move": round(res.mean_movement_sd, 4), "adapt_cost": round(res.adapt_cost, 1),
            "reason": res.reason,
        })
        if not res.passed:
            return False, {"stage": "invariance_smoke", "checks": checks, "error": res.reason}

    return True, {"stage": "passed", "tuning_bytes": summary["adapt"]["tuning_bytes"], "checks": checks}


# ---------------------------------------------------------------------------------------------
# Tier 1
# ---------------------------------------------------------------------------------------------

def build_suite(seed: int, dims: tuple[int, ...]) -> list[shapes.AnalyticTarget]:
    """Fresh aligned + rotated Tier 1 suite at dims[0], plus a scaling ladder for later dims."""
    ladder = tuple(int(d) for d in dims)
    d0 = ladder[0]
    targets: list[shapes.AnalyticTarget] = [
        shapes.IllCondGaussian(d0, seed + 1, rotated=False, kappa=50.0),
        shapes.IllCondGaussian(d0, seed + 2, rotated=True, kappa=50.0),
        shapes.NealsFunnel(d0, seed + 3, rotated=True, v_sd=2.0),
        shapes.Banana(d0, seed + 4, rotated=True),
        shapes.HybridRosenbrock(d0, seed + 5, rotated=False, b=5.0),
        shapes.StudentT(d0, seed + 6, rotated=False, nu=1.5),
        shapes.StudentT(d0, seed + 7, rotated=True, nu=3.0),
        shapes.GaussianMixture(d0, seed + 8, rotated=True, separation=2.5),
    ]
    for idx, d_hi in enumerate(ladder[1:], start=1):
        off = 20 * idx
        targets.extend([
            shapes.IllCondGaussian(d_hi, seed + off + 1, rotated=True, kappa=50.0),
            shapes.NealsFunnel(d_hi, seed + off + 2, rotated=True, v_sd=2.0),
            shapes.Banana(d_hi, seed + off + 3, rotated=True),
            shapes.HybridRosenbrock(d_hi, seed + off + 4, rotated=False, b=5.0),
            shapes.StudentT(d_hi, seed + off + 5, rotated=True, nu=3.0),
        ])
    return targets


def _geo(vals) -> float:
    return float(np.exp(np.mean(np.log(np.maximum(np.asarray(vals, dtype=float), 1e-18)))))


def class_score(class_values) -> float:
    """The score of one suite from its class efficiencies: their geometric mean, or 0 when a class
    has none. Every class has the same weight in log efficiency, so a speed-up is the geometric
    mean of the class speed-ups and does not depend on how hard each class is. The result keeps
    the name `soft_min_eff` in every output. Before this rule it was a power mean with p = -4,
    which followed the class of lowest absolute efficiency alone (hybrid Rosenbrock for every
    sampler measured), so a loss on any other class cost nothing."""
    vals = np.asarray(list(class_values), dtype=float)
    if len(vals) == 0 or np.any(vals <= 0.0) or not np.all(np.isfinite(vals)):
        return 0.0
    return _geo(vals)


def eval_suite(sub_path: Path, suite: list[shapes.AnalyticTarget], seed: int, *, n_chains: int,
               k_steps: int, adapt_draws: int, lane: str | None, horizon_steps: int,
               dispersed_steps: int | None = None) -> dict:
    """Evaluate a submission on one suite via isolated workers. A failed check zeroes the scores.
    Target i is evaluated on seed + 100 * i (`target_seed`)."""
    if k_steps < 2:
        raise ValueError("k_steps must be at least 2: efficiency is the ESS gained between the draws of a chain")
    per_target = []
    by_class: dict[str, list[float]] = {}
    by_class_short: dict[str, list[float]] = {}
    by_class_long: dict[str, list[float]] = {}
    all_ok = True
    b2_worst = 0.0
    oh_vals = []
    adapt_vals = []
    for i, tgt in enumerate(suite):
        res = invariance.check_target_invariance(
            tgt, sub_path, seed=seed + 100 * i, n_chains=n_chains, k_steps=k_steps,
            adapt_draws=adapt_draws, lane=lane, isolated=True, horizon_steps=horizon_steps,
            dispersed_steps=dispersed_steps,
        )
        # Dual-horizon geometric mean (H_short=150 & H_long=1000) rewards genuine fast warmup
        # without letting warmup starvation hijack steady-state sampling quality.
        eff_val = res.dual_horizon_eff if res.dual_horizon_eff > 0 else res.empirical_efficiency
        per_target.append({
            "family": tgt.family, "dim": tgt.dim, "rotated": tgt.rotated, "passed": res.passed,
            "emp_eff": eff_val, "ess_gain": res.ess_gain, "short_horizon_eff": res.short_horizon_eff,
            "long_horizon_eff": res.long_horizon_eff, "b2_max": res.b2_max,
            "max_z": res.max_z, "z_threshold": res.z_threshold,
            "adapt_cost": res.adapt_cost, "adapt_cost_amortized": res.adapt_cost_amortized,
            "cost_per_chain": res.cost_per_chain, "overhead_ratio": res.overhead_ratio,
            "reason": res.reason,
        })
        if not res.passed:
            all_ok = False
        b2_worst = max(b2_worst, res.b2_max)
        oh_vals.append(res.overhead_ratio)
        adapt_vals.append(res.adapt_cost)
        if not tgt.multimodal:
            by_class.setdefault(tgt.family, []).append(eff_val)
            by_class_short.setdefault(tgt.family, []).append(res.short_horizon_eff)
            by_class_long.setdefault(tgt.family, []).append(res.long_horizon_eff)

    class_geo = {c: _geo(vs) for c, vs in by_class.items()}
    class_short = {c: _geo(vs) for c, vs in by_class_short.items()}
    class_long = {c: _geo(vs) for c, vs in by_class_long.items()}
    soft_min = class_score(class_geo.values()) if all_ok else 0.0
    short_sm = class_score(class_short.values()) if all_ok else 0.0
    long_sm = class_score(class_long.values()) if all_ok else 0.0
    return {
        "passed": all_ok,
        "soft_min_eff": soft_min,
        "short_horizon_soft_min": short_sm,
        "long_horizon_soft_min": long_sm,
        "median_adapt_cost": float(np.median(adapt_vals)) if adapt_vals else 0.0,
        "b2_max": b2_worst,
        "overhead_ratio": float(np.median(oh_vals)) if oh_vals else 0.0,
        "by_class": class_geo,
        "per_target": per_target,
    }


def suite_seed(seed: int, repeat: int) -> int:
    """The seed of suite `repeat` of a Tier 1 pass on `seed`. It builds the suite's targets."""
    return int(seed) + 7919 * int(repeat)


def target_seed(seed: int, repeat: int, index: int) -> int:
    """The evaluation seed of target `index` of suite `repeat` of a Tier 1 pass on `seed`: the
    `seed` that `eval_tier1` and `eval_suite` hand to `check_target_invariance` for that slot."""
    return suite_seed(seed, repeat) + 1000 + 100 * int(index)


def suite_workers(n_suites: int) -> int:
    """How many suites `eval_tier1` evaluates at once: APIN_SUITE_WORKERS when set (an integer
    of at least 1), else DEFAULT_SUITE_WORKERS, and never more than there are suites. A caller
    that already grades several files at once sets the variable to 1."""
    raw = os.environ.get(ENV_SUITE_WORKERS, "").strip()
    if not raw:
        want = DEFAULT_SUITE_WORKERS
    else:
        try:
            want = int(raw)
        except ValueError:
            want = 0
        if want < 1:
            raise ValueError(f"{ENV_SUITE_WORKERS} must be an integer of at least 1, got {raw!r}")
    return max(1, min(want, int(n_suites)))


def _eval_suite_job(job: tuple) -> dict:
    sub_path, suite, seed, kw = job
    return eval_suite(Path(sub_path), suite, seed=seed, **kw)


def eval_tier1(sub_path: Path, suites: list[tuple[int, list[shapes.AnalyticTarget]]], *, n_chains: int,
               k_steps: int, adapt_draws: int, lane: str | None, horizon_steps: int,
               dispersed_steps: int | None = None) -> dict:
    """Evaluate on one or more separately seeded suites and aggregate by geometric mean.

    With several suites and several workers (`suite_workers`) the suites run in a process pool.
    Each suite is evaluated by the same code on the same seeds either way and the results are
    collected in suite order, so only wall time and the numbers measured from it
    (`overhead_ratio`) depend on the worker count."""
    kw = {"n_chains": n_chains, "k_steps": k_steps, "adapt_draws": adapt_draws, "lane": lane,
          "horizon_steps": horizon_steps, "dispersed_steps": dispersed_steps}
    if len(suites) == 1:
        rseed, suite = suites[0]
        return eval_suite(sub_path, suite, seed=rseed + 1000, **kw)
    workers = suite_workers(len(suites))
    if workers > 1:
        jobs = [(str(sub_path), suite, rseed + 1000, kw) for rseed, suite in suites]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(_eval_suite_job, jobs))
    else:
        runs = [eval_suite(sub_path, suite, seed=rseed + 1000, **kw) for rseed, suite in suites]
    all_ok = all(r["passed"] for r in runs)
    classes = sorted({c for r in runs for c in r["by_class"]})
    by_class = {c: _geo([r["by_class"][c] for r in runs if c in r["by_class"]]) for c in classes}
    return {
        "passed": all_ok,
        "soft_min_eff": _geo([r["soft_min_eff"] for r in runs]) if all_ok else 0.0,
        "short_horizon_soft_min": _geo([r["short_horizon_soft_min"] for r in runs]) if all_ok else 0.0,
        "long_horizon_soft_min": _geo([r["long_horizon_soft_min"] for r in runs]) if all_ok else 0.0,
        "median_adapt_cost": float(np.median([r["median_adapt_cost"] for r in runs])),
        "b2_max": max(r["b2_max"] for r in runs),
        "overhead_ratio": float(np.median([r["overhead_ratio"] for r in runs])),
        "by_class": by_class,
        "per_repeat": runs,
        "per_target": [t for r in runs for t in r["per_target"]],
    }


def tier1(path: Path, lane: str, cfg: dict, seed: int) -> tuple[dict, list]:
    """One Tier 1 pass: cfg["repeats"] suites seeded seed, seed + 7919, ... (`suite_seed`)."""
    dims = tuple(cfg["dims"])
    suites = [(suite_seed(seed, r), build_suite(suite_seed(seed, r), dims)) for r in range(cfg["repeats"])]
    res = eval_tier1(path, suites, n_chains=cfg["n_chains"], k_steps=cfg["k_steps"],
                     adapt_draws=cfg["adapt_draws"], lane=lane, horizon_steps=cfg["horizon_steps"],
                     dispersed_steps=cfg["dispersed_steps"])
    return res, suites


def scores_from_targets(res: dict, suites: list) -> dict:
    """Score, horizon scores and class scores rebuilt from the per-target efficiencies with
    the formulas of `eval_suite` and `eval_tier1`, but without zeroing a suite that has a failed
    check. For a run whose checks all pass this equals the judge's numbers (score_file checks that
    on every such run)."""
    runs = res.get("per_repeat") or [res]
    reps = []
    complete = True
    for run, (_, suite) in zip(runs, suites, strict=True):
        cls: dict[str, list[float]] = {}
        short: dict[str, list[float]] = {}
        long_: dict[str, list[float]] = {}
        for tgt, p in zip(suite, run["per_target"], strict=True):
            if tgt.multimodal:
                continue
            effs = (p["emp_eff"], p["short_horizon_eff"], p["long_horizon_eff"])
            complete = complete and all(isinstance(e, (int, float)) and math.isfinite(e) and e > 0 for e in effs)
            cls.setdefault(tgt.family, []).append(p["emp_eff"])
            short.setdefault(tgt.family, []).append(p["short_horizon_eff"])
            long_.setdefault(tgt.family, []).append(p["long_horizon_eff"])
        by_class = {c: _geo(v) for c, v in cls.items()}
        reps.append({
            "soft_min_eff": class_score(by_class.values()),
            "short_horizon_soft_min": class_score(_geo(v) for v in short.values()),
            "long_horizon_soft_min": class_score(_geo(v) for v in long_.values()),
            "by_class": by_class,
        })
    if len(reps) == 1:
        agg = dict(reps[0])
    else:
        agg = {k: _geo([r[k] for r in reps])
               for k in ("soft_min_eff", "short_horizon_soft_min", "long_horizon_soft_min")}
        classes = sorted({c for r in reps for c in r["by_class"]})
        agg["by_class"] = {c: _geo([r["by_class"][c] for r in reps if c in r["by_class"]]) for c in classes}
    agg["per_repeat_soft_min"] = [float(r["soft_min_eff"]) for r in reps]
    agg["per_repeat_by_class"] = [{k: float(v) for k, v in r["by_class"].items()} for r in reps]
    agg["complete"] = complete  # every target reported a finite, positive efficiency
    return agg


def _failure(family, dim, rotated, reason) -> str:
    return f"{family}(d={dim}, rot={rotated}): {reason}"


def _failures(res: dict) -> list[str]:
    return [_failure(p["family"], p.get("dim"), p.get("rotated"), p.get("reason"))
            for p in (res.get("per_target") or []) if not p.get("passed")]


def only_statistical(res: dict) -> bool:
    """True when every failed check of a Tier 1 result is a statistical rejection."""
    # The judge joins every failed gate of a target with "; ": all of them must be statistical.
    reasons = [part for p in (res.get("per_target") or []) if not p.get("passed")
               for part in (str(p.get("reason") or "").split("; ") or [""])]
    return bool(reasons) and all(r.startswith(STATISTICAL_REJECTIONS) for r in reasons)


def confirm_targets(path: Path, lane: str, cfg: dict, res: dict, suites: list) -> list[dict]:
    """The targeted check of every failed target of the Tier 1 result `res` on cfg["seed"].

    A rejected target (suite `repeat`, position `index`) is run again as the same target object.
    `adapt_seed` is its evaluation seed of the first run, so adapt() repeats its first run and
    the tuning under test is the tuning that was rejected. `seed` is the evaluation seed that
    cfg["confirmation_seed"] gives the same slot, so the starts and every transition are new.
    The check uses CONFIRM_CHAINS chains at level CONFIRM_ALPHA per family of tests: with four
    times the chains a bias that made the first rejection is twice as many standard errors wide.
    2 * CONFIRM_ALPHA is the nominal combined level of the two families (omnibus, ranks) per
    checked target. The check also reruns the movement gate and the limits, and its thresholds
    are simulated, so the rate at which a valid sampler fails it is measured by the A/A
    calibration and not given by that number.

    The checks stop at the first one that fails: the file is invalid then, and a file rejected
    on many targets would otherwise spend hours confirming it.

    Returns one row per checked target: repeat, index, family, dim, rotated, `first` (the reason
    of the first run) and `confirm` (the reason of the targeted check, "" when it passed)."""
    conf_seed = int(cfg["confirmation_seed"])
    slots = [(r, i) for r, (_, suite) in enumerate(suites) for i in range(len(suite))]
    if {target_seed(cfg["seed"], r, i) for r, i in slots} & {target_seed(conf_seed, r, i) for r, i in slots}:
        raise ValueError(f"the confirmation seed {conf_seed} gives a target an evaluation seed that the seed "
                         f"{cfg['seed']} also uses: the targeted check would reuse random numbers of the first run")
    rows = []
    runs = res.get("per_repeat") or [res]
    for r, (run, (_, suite)) in enumerate(zip(runs, suites, strict=True)):
        for i, (tgt, p) in enumerate(zip(suite, run["per_target"], strict=True)):
            if p.get("passed"):
                continue
            chk = invariance.check_target_invariance(
                tgt, path, seed=target_seed(conf_seed, r, i), adapt_seed=target_seed(cfg["seed"], r, i),
                n_chains=CONFIRM_CHAINS, alpha=CONFIRM_ALPHA, n_dispersed=CONFIRM_DISPERSED,
                k_steps=cfg["k_steps"], dispersed_steps=cfg["dispersed_steps"],
                adapt_draws=cfg["adapt_draws"], lane=lane, isolated=True, horizon_steps=cfg["horizon_steps"],
            )
            rows.append({"repeat": r, "index": i, "family": p["family"], "dim": p.get("dim"),
                         "rotated": p.get("rotated"), "first": str(p.get("reason") or ""),
                         "confirm": "" if chk.passed else (chk.reason or "failed")})
            if not chk.passed:
                return rows
    return rows


def class_floor_problem(score: dict | None, start: dict | None) -> str | None:
    """What is wrong with a score's class efficiencies next to the starting code's, or None.

    None needs both to have `by_class` with exactly the classes of a suite (CLASSES), every
    value finite and positive, and every class of `score` at CLASS_FLOOR times the starting
    code's or more. Otherwise the result is a sentence that names the worst class and its ratio,
    or says that class efficiencies are missing."""
    def usable(d) -> bool:
        return isinstance(d, dict) and bool(d) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
            for v in d.values())

    mine, theirs = (score or {}).get("by_class"), (start or {}).get("by_class")
    if not usable(mine) or not usable(theirs) or set(mine) != set(CLASSES) or set(theirs) != set(CLASSES):
        return f"class efficiencies are missing, so the {CLASS_FLOOR}x class floor cannot be checked"
    ratio, worst = min((float(mine[c]) / float(theirs[c]), c) for c in sorted(mine))
    if ratio < CLASS_FLOOR:
        return f"{worst} is {ratio:.2f}x of the starting code, under the {CLASS_FLOOR}x class floor"
    return None


def _check_rebuild(res: dict, rebuilt: dict) -> None:
    for k in ("soft_min_eff", "short_horizon_soft_min", "long_horizon_soft_min"):
        a, b = float(res[k]), float(rebuilt[k])
        if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-300):
            raise RuntimeError(f"rebuilt {k} {b!r} differs from the judge's {a!r}; scores_from_targets is stale")


def score_file(path: Path, lane: str, cfg: dict, work_dir: Path, *, confirm: bool = True) -> dict:
    """Grade one file: Tier 0, then Tier 1 on cfg["seed"], then (only after a purely statistical
    Tier 1 rejection) the targeted check of each rejected target on cfg["confirmation_seed"]
    (`confirm_targets`). Returns a plain dict. `valid` is the pass flag and `confirmation` says
    whether a confirmation ran and how it ended, with one row per checked target in `targets`.

    Tier 0 failures, the Tier 1 failures that are final (zero gain on the exact-start chains,
    adapt-cost cap, exceptions, timeouts inside adapt() or transition()) and a missing file are
    invalid at once. A file whose Tier 1 failures are all of the kinds in STATISTICAL_REJECTIONS
    (stationarity rejections, no late movement of the dispersed-start chains) is valid when
    every such target passes its targeted check. Any failure of that check leaves the file
    invalid. After a confirmed
    pass the efficiency numbers are the first run's, rebuilt from the per-target efficiencies
    (`scores_from_targets`), so they stay comparable with frozen scores on cfg["seed"]. If the
    first run left no usable efficiency, the file is valid but `unpaired`, with no score."""
    t0 = time.perf_counter()
    path = Path(path)
    out: dict = {"valid": False, "tier0_ok": False, "tier1_ok": False, "confirmation": {"ran": False}}
    if not path.is_file():
        out.update(error=f"missing file: {path}", wall_s=0.0)
        return out
    seed = cfg["seed"]
    work_dir.mkdir(parents=True, exist_ok=True)
    t0_ok, t0_info = eval_tier0(path, seed=seed, work_dir=work_dir / "t0", lane=lane,
                                horizon_steps=cfg["horizon_steps"])
    out["tier0_info"] = t0_info
    if not t0_ok:
        out.update(error=f"tier0 {t0_info.get('stage')}: {t0_info.get('error')}",
                   wall_s=round(time.perf_counter() - t0, 1))
        return out
    out["tier0_ok"] = True

    res, suites = tier1(path, lane, cfg, seed)
    first = scores_from_targets(res, suites)
    if res["passed"]:
        _check_rebuild(res, first)
    failed = _failures(res)
    out.update(
        tier1_ok=bool(res["passed"]),
        valid=bool(res["passed"]),
        b2_max=float(res["b2_max"]),
        overhead_ratio=float(res["overhead_ratio"]),
        median_adapt_cost=float(res["median_adapt_cost"]),
        failed_targets=failed[:8],
        per_target=res.get("per_target") or [],
        **{k: v for k, v in first.items() if k != "complete"},
    )
    if not res["passed"]:
        conf_seed = cfg.get("confirmation_seed")
        if confirm and conf_seed is not None and only_statistical(res):
            t_conf = time.perf_counter()
            rows = confirm_targets(path, lane, cfg, res, suites)
            still = [_failure(t["family"], t["dim"], t["rotated"], t["confirm"]) for t in rows if t["confirm"]]
            conf = {"ran": True, "passed": not still, "seed": int(conf_seed),
                    "failed_targets_first_run": failed[:8], "failed_targets": still[:8],
                    "targets": rows, "wall_s": round(time.perf_counter() - t_conf, 1)}
            if conf["passed"]:
                if first["complete"] and first["soft_min_eff"] > 0.0 and math.isfinite(first["soft_min_eff"]):
                    conf["efficiency_source"] = "first_run_paired"
                else:
                    # The first run left no usable efficiency, and the targeted check measures
                    # none that is comparable with frozen scores on the primary seed.
                    conf["efficiency_source"] = "none"
                    out.update(unpaired=True, soft_min_eff=0.0, short_horizon_soft_min=0.0, long_horizon_soft_min=0.0)
                out.update(valid=True, tier1_ok=True, failed_targets=[])
            else:
                out["failed_targets"] = conf["failed_targets"]
            out["confirmation"] = conf
        else:
            out["confirmation"] = {"ran": False, "reason": (
                "a Tier 1 failure that is not a statistical rejection" if confirm else "confirmation disabled")}
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    if not out["valid"]:
        # A pass with a failed check has no score, and a failed repeat scores 0
        # (scripts/calibrate_harbor_noise.py reads failed repeats this way).
        runs = res.get("per_repeat") or [res]
        out["per_repeat_soft_min"] = [v if run["passed"] else 0.0
                                      for v, run in zip(out["per_repeat_soft_min"], runs, strict=True)]
        out.update(soft_min_eff=0.0, short_horizon_soft_min=0.0, long_horizon_soft_min=0.0)
        where = (f" on seed {seed} and the confirmation seed {out['confirmation']['seed']}"
                 if out["confirmation"].get("ran") else "")
        out["error"] = f"tier1{where}: " + ("; ".join(out["failed_targets"]) or "failed")
    return out


# ---------------------------------------------------------------------------------------------
# Frozen scores and speed-up
# ---------------------------------------------------------------------------------------------

FROZEN_KEYS = ("valid", "tier0_ok", "tier1_ok", "unpaired", "soft_min_eff", "short_horizon_soft_min",
               "long_horizon_soft_min", "median_adapt_cost", "b2_max", "overhead_ratio", "by_class",
               "per_repeat_soft_min", "per_repeat_by_class", "failed_targets", "error", "confirmation", "wall_s")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_entry(lane: str, role: str, path: Path, cfg: dict, digest: str, score: dict) -> dict:
    """The frozen record of one file's score. Its key is (lane, role, sha256, judge_digest, config)."""
    entry = {"lane": lane, "role": role, "file": Path(path).name, "sha256": sha256(path),
             "judge_digest": digest, "config": cfg}
    entry.update({k: score[k] for k in FROZEN_KEYS if k in score})
    return entry


def frozen_match(entry: dict | None, lane: str, role: str, sha: str, cfg: dict, digest: str) -> bool:
    """A frozen score stands in for a live one only when every part of its key matches."""
    return bool(entry) and (
        entry.get("lane") == lane and entry.get("role") == role and entry.get("sha256") == sha
        and entry.get("judge_digest") == digest and entry.get("config") == cfg
    )


def soft_min(score: dict | None) -> float | None:
    """The usable `soft_min_eff` of a score or frozen entry, or None when it failed a check."""
    if not score or not score.get("valid") or score.get("unpaired"):
        return None
    v = score.get("soft_min_eff")
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 else None


def speedup(score: dict | None, start: dict | None) -> float | None:
    """Speed-up of a scored file over the frozen starting-code score of its lane, on the same
    configuration: candidate score / start score. None when either failed a check."""
    c, s = soft_min(score), soft_min(start)
    return c / s if c is not None and s is not None else None


# A yardstick is the frozen score of a lane's starting code (role "start") at the standard public
# configuration. It carries a short id that changes whenever its key or its score changes, so a
# speed-up names the yardstick it was measured against.
YARDSTICK_SCHEMA = 1
_YARDSTICK_ID_FIELDS = ("lane", "sha256", "judge_digest", "config", "valid", "soft_min_eff",
                        "short_horizon_soft_min", "long_horizon_soft_min", "by_class")


def yardstick_id(entry: dict) -> str:
    body = json.dumps({k: entry.get(k) for k in _YARDSTICK_ID_FIELDS}, sort_keys=True, separators=(",", ":"))
    return f"{entry.get('lane')}-{hashlib.sha256(body.encode()).hexdigest()[:12]}"


def yardstick_entry(lane: str, path: Path, cfg: dict, digest: str, score: dict) -> dict:
    entry = {"schema": YARDSTICK_SCHEMA, **frozen_entry(lane, "start", path, cfg, digest, score)}
    entry["id"] = yardstick_id(entry)
    return entry
