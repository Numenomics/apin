"""Experimental joint posterior predictive benchmark, outside official APIN rungs.

Example (small pilot)::

    run_repeated(PfnReference, ("pfn_nig_v1",), WorkloadSpec.repeated(10),
                 Budgets(train_tasks=32), seed=42)

For one paired pass over the prospective raw tables, use::

    reports, _ = benchmark(
        (NumenomicsPFNAuto, EpICLRegressorAdapter, PriorLabsTabPFNV2Native,
         PriorLabsTabPFNBalanced, NGBoostNormal),
        BLIND_TARGETS, Budgets(timeout=180), seed=42, workloads=(4,),
    )

These reports provide realized losses and calibration only. The blind cases
have no registered reference, open score or reference-qualified frontier.
EpICLCopulaAdapter uses TabPFN v2 quantiles with EpICL dependence. For the
worker, NumenomicsPFN prefers its continuous law when present and
NumenomicsPFNDyadic scores the finite table with its declared cell shapes.

Only visible fixed-design requests cross the solver boundary. Scores operate on
referee-owned laws. A draw table never supplies a continuous density. The
optional standalone sampler is identified as NumPyHMC throughout.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace

import numpy as np

from . import open_ended
from ._pfn_blind import BLIND_TARGETS, as_blind_tabular, generate_blind_task
from ._pfn_external import (
    EXTERNAL_METHODS,
    EpICLCopulaAdapter,
    EpICLLaw,
    EpICLRegressorAdapter,
    NativeHalfNormalBarLaw,
    NGBoostNormal,
    PriorLabsTabPFNBalanced,
    PriorLabsTabPFNV2Native,
)
from ._pfn_laws import (
    BERNOULLI,
    TV_INVALID,
    AnalyticLaw,
    Grid,
    JointPredictiveLaw,
    M,
    ParticleLaw,
    PredictiveLaw,
    anchor,
    conformal_rank,
    context_key,
    empirical_crps,
    mass_delta,
    owns_ticket,
    positive_endpoint,
    prefix_step,
    quantize,
    tv_accept,
    tv_term,
    verify_tv,
    verify_tv_status,
)
from ._pfn_methods import (
    BalancedCoupling,
    CollapsedMode,
    ConjugateRidge,
    DiagonalPFN,
    EmpiricalBayes,
    ExactBayesOracle,
    MarginalShuffleControl,
    PfnReference,
    PriorOnlyNegativeControl,
    balanced_transport,
    logit_loss,
)
from ._pfn_sampling import Laplace, NumPyHMC
from ._pfn_tasks import (
    DEV,
    TARGETS,
    Design,
    HiddenTruth,
    PredictInput,
    generate_task,
    media_features,
    oracle,
)
from ._pfn_worker import (
    NumenomicsPFN,
    NumenomicsPFNAuto,
    NumenomicsPFNDyadic,
    WorkerUnavailable,
    decode_prediction,
    visible_request,
    worker_path,
)
from .contracts import WorkloadSpec
from .sbi import (
    DEFAULT_K_GRID,
    FrozenArtifact,
    weighted_energy_score,
    wrap_supplied_artifact,
)
from .split_registry import assert_zero_leakage, load_split_registry

__all__ = [
    "BERNOULLI",
    "BLIND_TARGETS",
    "DEFAULT_K_GRID",
    "DEV",
    "LEVELS",
    "METHODS",
    "SUITE_ID",
    "TARGETS",
    "TV_INVALID",
    "AnalyticLaw",
    "Attempt",
    "BalancedCoupling",
    "Budgets",
    "CollapsedMode",
    "ConjugateRidge",
    "Design",
    "DiagonalPFN",
    "EmpiricalBayes",
    "EpICLCopulaAdapter",
    "EpICLLaw",
    "EpICLRegressorAdapter",
    "ExactBayesOracle",
    "FrozenArtifact",
    "Grid",
    "HiddenTruth",
    "JointPredictiveLaw",
    "Laplace",
    "M",
    "MarginalShuffleControl",
    "NGBoostNormal",
    "NativeHalfNormalBarLaw",
    "NumPyHMC",
    "NumenomicsPFN",
    "NumenomicsPFNAuto",
    "NumenomicsPFNDyadic",
    "ParticleLaw",
    "PfnReference",
    "PpdReport",
    "PpdRun",
    "PredictInput",
    "PredictiveLaw",
    "PriorLabsTabPFNBalanced",
    "PriorLabsTabPFNV2Native",
    "PriorOnlyNegativeControl",
    "WorkerUnavailable",
    "WorkloadSpec",
    "anchor",
    "artifact_digest",
    "as_blind_tabular",
    "balanced_transport",
    "benchmark",
    "calibration_summary",
    "certificate_binding",
    "conformal_rank",
    "conformal_threshold",
    "context_key",
    "decode_prediction",
    "empirical_crps",
    "generate_blind_task",
    "generate_task",
    "logit_loss",
    "mass_delta",
    "media_features",
    "oracle",
    "owns_ticket",
    "paired_interval",
    "pareto_frontier",
    "positive_endpoint",
    "prefix_step",
    "quantize",
    "request_digest",
    "retained_tv_bound",
    "run_repeated",
    "score_run",
    "trajectory_score",
    "tv_accept",
    "tv_term",
    "verify_finite_certificate",
    "verify_tv",
    "verify_tv_status",
    "visible_request",
    "worker_path",
]

SUITE_ID = "apin.pfn_ppd.v1"
LEVELS = (0.50, 0.80, 0.90, 0.95)
METHODS = (
    ExactBayesOracle,
    ConjugateRidge,
    EmpiricalBayes,
    CollapsedMode,
    Laplace,
    PfnReference,
    DiagonalPFN,
    BalancedCoupling,
    NumenomicsPFN,
    NumenomicsPFNAuto,
    NumenomicsPFNDyadic,
    *EXTERNAL_METHODS,
    NumPyHMC,
)
_DECODED_LAWS = (ParticleLaw, JointPredictiveLaw, AnalyticLaw, NativeHalfNormalBarLaw, EpICLLaw)


@dataclass(frozen=True)
class Budgets:
    draws: int = 512
    train_tasks: int = 0
    batch_size: int = 16
    train_families: tuple[str, ...] = ("pfn_nig_v1",)
    timeout: float = 30.0
    tau: float = 0.05
    alpha: float = 0.1
    hardware_profile: str = "cpu"
    open_config: open_ended.OpenEndedConfig = open_ended.OpenEndedConfig(reference_budget_s=1.0)

    def __post_init__(self):
        if (
            self.draws < 2
            or self.batch_size < 1
            or self.train_tasks < 0
            or not self.tau > 0
            or not self.timeout > 0
            or not 0 <= self.alpha < 1
        ):
            raise ValueError("invalid budgets")
        if not self.train_families or not set(self.train_families) <= set(DEV):
            raise ValueError("training requires registered dev families")


DEFAULT_BUDGETS = Budgets()
DEFAULT_WORKLOAD = WorkloadSpec.repeated(10)


def request_digest(request):
    """Bind the visible request, including the response order and prior."""
    r = request.canonical()
    data = visible_request(r)
    data.update(
        model=r.model,
        kernel=r.kernel,
        length_scale=r.length_scale,
        nu=r.nu,
        spend=r.spend,
        latent=r.latent,
        raw_columns=r.raw_columns,
        deltas=[None if d.delta is None else d.delta.tolist() for d in r.bank],
    )
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def certificate_binding(request, released_law=None, *, query_index=0, artifact=None):
    """Bind request, optional frozen-model digest, query index, grid partition, and dyadic table."""
    req_hash = request_digest(request)
    if released_law is None and artifact is None:
        return req_hash
    if released_law is not None:
        if type(released_law) is not JointPredictiveLaw or not (
            0 <= query_index < released_law.m == request.m
        ):
            raise ValueError("certificate binding requires a matching JointPredictiveLaw")
        table_payload = {
            "query_index": int(query_index),
            "grid_edges": released_law.grid.edges.tolist(),
            "grid_lam": list(released_law.grid.lam),
            "grid_nu": list(released_law.grid.nu),
            "affine_shift": float(released_law.affine_shift[query_index]),
            "affine_scale": float(released_law.affine_scale[query_index]),
            "unit_fallback": bool(released_law.unit_fallback),
            "gate_counts": released_law.gate_counts.tolist(),
            "query_state_cell_counts": released_law.state_cell_counts[:, query_index].tolist(),
        }
    else:
        table_payload = None
    payload = {
        "request": req_hash,
        "artifact": None if artifact is None else artifact_digest(artifact),
        "table": table_payload,
    }
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def verify_finite_certificate(
    request,
    binding,
    target,
    cells,
    a,
    b,
    *,
    released_law=None,
    query_index=0,
    artifact=None,
    evidence_bounds=None,
    return_status=False,
):
    """Validate a claimed *finite table* TV bound, never a density certificate.

    The verifier supplies the target counts in canonical cell order. Each released
    (index, mass) must occur exactly once in that order. When `released_law` is supplied,
    the released counts are independently recomputed from the decoded `JointPredictiveLaw`
    and bound together with the grid partition, query index, and optional frozen artifact.
    No open-score bonus.
    """

    def finish(status):
        return status if return_status else (status == "verified_finite_events")

    if not isinstance(binding, str) or not binding or len(cells) != len(target):
        return finish("invalid_witness")
    try:
        expected_binding = certificate_binding(
            request, released_law, query_index=query_index, artifact=artifact
        )
    except ValueError:
        return finish("invalid_witness")
    if binding != expected_binding:
        return finish("invalid_witness")
    if any(i != index for i, (index, _) in enumerate(cells)):
        return finish("invalid_witness")
    released = [mass for _, mass in cells]
    if released_law is not None:
        expected_counts = released_law.marginal_counts[query_index].tolist()
        if [int(v) for v in released] != expected_counts:
            return finish("invalid_witness")
    return finish(verify_tv_status(target, released, a, b, evidence_bounds=evidence_bounds))


def retained_tv_bound(retained_lower, omitted_upper, epsilon):
    """Conservative full-law error given independently checked evidence bounds."""
    if (
        not 0 <= epsilon <= 1
        or not retained_lower > 0
        or not omitted_upper >= 0
        or not math.isfinite(retained_lower + omitted_upper)
    ):
        raise ValueError("need finite positive retained evidence and a nonnegative remainder")
    return epsilon + (1 - epsilon) * omitted_upper / (retained_lower + omitted_upper)


def calibration_summary(pits):
    """KS, exact one-dimensional Wasserstein distance, and a descriptive histogram."""
    z = np.sort(np.asarray(pits, float))
    if z.ndim != 1 or not len(z) or not np.all((0 <= z) & (z <= 1)):
        raise ValueError("invalid PIT sample")
    ends = np.arange(len(z) + 1) / len(z)
    l, h = ends[:-1], ends[1:]
    ks = max(np.max(z - l), np.max(h - z))
    w1 = 0.5 * np.sum((h - z) * abs(h - z) - (l - z) * abs(l - z))
    return {
        "ks": float(ks),
        "w1": float(w1),
        "histogram": tuple(np.histogram(z, bins=10, range=(0, 1))[0]),
    }


def conformal_threshold(scores, alpha):
    """One finite score per independent calibration trajectory. Ties are accepted."""
    scores = np.asarray(scores, float)
    if (
        scores.ndim != 1
        or not 0 < len(scores) < 2**32
        or not np.isfinite(scores).all()
        or not 0 <= alpha < 1
    ):
        raise ValueError("invalid calibration sample or level")
    a = math.floor(alpha * M)
    k = conformal_rank(len(scores), a)
    return math.inf if a == 0 or k > len(scores) else float(np.partition(scores, k - 1)[k - 1])


def trajectory_score(law, outcomes, alpha=0.1):
    if not 0 <= alpha < 1:
        raise ValueError("invalid level")
    if math.floor(alpha * M) == 0:
        return 0.0  # accept-all branch
    return max(
        max(law.quantile(j, alpha / 2) - v, v - law.quantile(j, 1 - alpha / 2))
        for j, v in enumerate(outcomes)
    )


def _projection_error(table, reference, decision, rng, tau):
    """Sampled contender CDFs vs independent exact reference quantiles and CDFs."""
    m = table.m
    signs = np.where(np.arange(m) % 2, -1.0, 1.0)
    directions = rng.normal(size=(3, m))
    panels = [
        np.eye(m),
        np.ones((1, m)) / math.sqrt(m),
        signs[None] / math.sqrt(m),
        directions / np.linalg.norm(directions, axis=1)[:, None],
    ]
    if decision is not None:
        panels.append(decision[0][None])
    errors = []
    for panel in panels:
        squared = []
        for a in panel:
            target = reference.project(a)
            x = table.draws @ a
            for p in (0.05, 0.25, 0.50, 0.75, 0.95):
                t = target.quantile(0, p)
                squared.append((table.weights @ (x <= t) - target.cdf(0, t)) ** 2)
        errors.append(math.sqrt(np.mean(squared)) / tau)
    return max(errors)


def _energy_score(draws, y, log_weights=None, *, iid_sample=False):
    v_stat = weighted_energy_score(draws, y, log_weights)
    if not iid_sample:
        return v_stat
    if log_weights is not None or len(draws) < 2:
        raise ValueError("unbiased referee energy estimation requires >= 2 unweighted draws")
    s = len(draws)
    term1 = float(np.linalg.norm(draws - np.asarray(y, float), axis=1).mean())
    return float(term1 - (s / (s - 1)) * (term1 - v_stat))


def _sample_crps(x, y, log_weights=None, *, iid_sample=False):
    v_stat = empirical_crps(x, y, log_weights)
    if not iid_sample:
        return v_stat
    if log_weights is not None or len(x) < 2:
        raise ValueError("unbiased referee CRPS estimation requires >= 2 unweighted draws")
    s = len(x)
    term1 = float(np.mean(np.abs(np.asarray(x, float) - y)))
    return float(term1 - (s / (s - 1)) * (term1 - v_stat))


def _product_draws(law, table, rng):
    s = len(table.draws)
    if isinstance(law, JointPredictiveLaw):
        return law.product().sample_joint(s, rng)
    if isinstance(law, (AnalyticLaw, NativeHalfNormalBarLaw, EpICLLaw)):
        return law.sample_product(s, rng)
    return MarginalShuffleControl.predict(table, rng, s).draws


@dataclass(frozen=True)
class PpdRun:
    family: str
    marginal_nll: float | None
    block_nll: float | None
    joint_nll_per_response: float | None
    excess_nll: float | None
    marginal_crps: float
    energy: float
    decision_crps: float | None
    pits: tuple[float, ...]
    coverage: dict[float, float]
    width: dict[float, float]
    trajectory_score: float
    normalized_error: float | None
    support_error: float | None
    shuffle_energy: float
    prior_energy: float | None = None
    decision_energy: float | None = None
    contrast_path_energy: float | None = None

    @property
    def brier(self):
        return self.marginal_crps if self.family == "pfn_glmm_v1" else None

    @property
    def dependence_gain(self):
        """Nats per response gained over the predictive law's own product."""
        if self.block_nll is None:
            return None
        return self.marginal_nll - self.joint_nll_per_response


def score_run(
    law: PredictiveLaw,
    truth: HiddenTruth,
    reference: AnalyticLaw | None,
    scoring_rng,
    protocol=DEFAULT_BUDGETS,
    *,
    table=None,
):
    """Realized losses are never clipped. Grade C does not receive reference credit."""
    if not any(type(law) is cls for cls in _DECODED_LAWS):
        raise TypeError("expected a referee-decoded law")
    if reference is not None and (
        type(reference) is not AnalyticLaw
        or truth.family in BLIND_TARGETS
        or load_split_registry().get(truth.family).quarantined
    ):
        raise ValueError("unavailable reference")
    y = truth.outcomes
    if y.shape != (law.m,) or not np.isfinite(y).all():
        raise ValueError("response shape or finiteness")
    draws_rng, pit_rng, proj_rng, shuffle_rng = scoring_rng.spawn(4)
    if table is None:
        table = (
            law
            if isinstance(law, ParticleLaw)
            else ParticleLaw(law.sample_joint(protocol.draws, draws_rng))
        )
    if type(table) is not ParticleLaw or table.m != law.m:
        raise ValueError("invalid scoring particles")
    particles = isinstance(law, ParticleLaw)
    binary = truth.family == "pfn_glmm_v1"
    if binary and not np.isin(table.draws, [0.0, 1.0]).all():
        raise ValueError("expected Bernoulli draws")
    if not particles and binary != (type(law) is JointPredictiveLaw and law.grid.binary):
        raise ValueError("predictive base measure does not match the target")
    marginal = block = joint = excess = None
    if not particles and not truth.latent:
        marginal = -float(np.mean([law.marginal_log_prob(j, v) for j, v in enumerate(y)]))
        block = -law.joint_log_prob(y)
        joint = block / law.m
        if reference is not None:
            excess = (block + reference.joint_log_prob(y)) / law.m
    crps, pits = [], []
    for j, v in enumerate(y):
        crps.append(law.crps(j, v))
        if particles and law.log_weights is None:
            x = law.draws[:, j]
            pit = (np.sum(x < v) + pit_rng.random() * (1 + np.sum(x == v))) / (1 + len(x))
        elif particles or (isinstance(law, JointPredictiveLaw) and law.grid.binary):
            lo = law.cdf(j, np.nextafter(v, -np.inf))
            pit = lo + pit_rng.random() * (law.cdf(j, v) - lo)
        else:
            pit = law.cdf(j, v)
        pits.append(float(pit))
    coverage, width = {}, {}
    for level in LEVELS:
        left = np.array([law.quantile(j, (1 - level) / 2) for j in range(law.m)])
        right = np.array([law.quantile(j, (1 + level) / 2) for j in range(law.m)])
        coverage[level] = float(np.mean((left <= y) & (y <= right)))
        width[level] = float(np.mean(right - left))
    decision = decision_energy = support_error = None
    if truth.decision is not None:
        a, offset = truth.decision
        value = offset + a @ y
        decision_energy = _sample_crps(
            offset + table.draws @ a, value, table.log_weights, iid_sample=not particles
        )
        decision = (
            law.project(a, offset).crps(0, value) if type(law) is AnalyticLaw else decision_energy
        )
        if truth.family == "pfn_mmm_v1":
            support_error = float(table.weights @ (table.draws @ a < 0))
    error = (
        None
        if reference is None
        else _projection_error(table, reference, truth.decision, proj_rng, protocol.tau)
    )
    energy = _energy_score(table.draws, y, table.log_weights, iid_sample=not particles)
    product_draws = _product_draws(law, table, shuffle_rng)
    return PpdRun(
        truth.family,
        marginal,
        block,
        joint,
        excess,
        float(np.mean(crps)),
        energy,
        decision,
        tuple(pits),
        coverage,
        width,
        trajectory_score(law, y, protocol.alpha),
        error,
        support_error,
        _energy_score(product_draws, y, iid_sample=not particles),
        decision_energy=decision_energy,
    )


@dataclass(frozen=True)
class Attempt:
    family: str
    index: int
    status: str
    seconds: float
    scores: PpdRun | None
    detail: str = ""
    divergences: int | None = None


@dataclass(frozen=True)
class PpdReport:
    method_id: str
    suite: tuple[str, ...]
    artifact: FrozenArtifact | None
    setup_seconds: float
    attempts: tuple[Attempt, ...]
    referee_seconds: float
    budgets: Budgets
    seed: int
    binary_sha256: str | None = None
    calibration_threshold: float | None = None
    calibration_families: tuple[str, ...] | None = None

    @property
    def failures(self):
        return sum(a.status != "ok" for a in self.attempts)

    @property
    def conformal_guaranteed(self):
        return bool(
            self.calibration_threshold is not None
            and self.calibration_families is not None
            and len(set(self.suite)) == 1
            and set(self.suite) == set(self.calibration_families)
        )

    @property
    def calibration(self):
        # One prespecified observation per task avoids treating a path as iid.
        runs = [a.scores for a in self.attempts if a.scores is not None]
        if not runs:
            return None
        result = calibration_summary([s.pits[0] for s in runs])
        result["raw_trajectory_coverage"] = float(np.mean([s.trajectory_score <= 0 for s in runs]))
        if self.calibration_threshold is not None:
            coverage = float(
                np.mean([s.trajectory_score <= self.calibration_threshold for s in runs])
            )
            key = (
                "calibrated_trajectory_coverage"
                if self.conformal_guaranteed
                else "transfer_trajectory_coverage"
            )
            result[key] = coverage
            result["conformal_guarantee"] = self.conformal_guaranteed
        return result

    @property
    def eligible(self):
        return bool(
            self.attempts
            and not self.failures
            and all(a.scores.normalized_error is not None for a in self.attempts)
            and np.mean([a.scores.energy - a.scores.prior_energy for a in self.attempts]) < 0
        )

    def cost(self, k):
        if not 1 <= k <= len(self.attempts):
            raise ValueError("workload exceeds measured cases")
        training = self.artifact.train_wall_seconds if self.artifact is not None else None
        total = self.setup_seconds + (training or 0.0) + sum(a.seconds for a in self.attempts[:k])
        return total, total / k

    def workloads(self):
        return {k: self.cost(k) for k in DEFAULT_K_GRID if k <= len(self.attempts)}

    def summary(self, k=None):
        """Retain censored attempts and report coverage alongside conditional losses."""
        k = len(self.attempts) if k is None else k
        total, average = self.cost(k)
        successful = [a.scores for a in self.attempts[:k] if a.scores is not None]
        result = {
            "total_seconds": total,
            "seconds_per_task": average,
            "successes": len(successful),
            "failures": k - len(successful),
        }
        for key in (
            "marginal_nll",
            "joint_nll_per_response",
            "excess_nll",
            "marginal_crps",
            "energy",
            "decision_crps",
            "decision_energy",
            "contrast_path_energy",
            "prior_energy",
            "shuffle_energy",
            "dependence_gain",
        ):
            values = [v for s in successful if (v := getattr(s, key)) is not None]
            result[key] = float(np.mean(values)) if values else None
        return result

    def open_scores(self, k=None):
        k = len(self.attempts) if k is None else k
        fixed = self.cost(k)[0] - sum(a.seconds for a in self.attempts[:k])
        runs = []
        for attempt in self.attempts[:k]:
            if (
                attempt.family in BLIND_TARGETS
                or load_split_registry().get(attempt.family).quarantined
            ):
                continue
            scores = attempt.scores
            runs.append(
                open_ended.score_open_ended_run(
                    method_id=self.method_id,
                    case_id=attempt.family,
                    run_id=attempt.index,
                    status=attempt.status,
                    wall_seconds=attempt.seconds + fixed / k,
                    warm_wall_seconds=attempt.seconds,
                    normalized_error=None if scores is None else scores.normalized_error,
                    ref_mcse_ratio=0.0,
                    cert_valid=None,
                    config=self.budgets.open_config,
                )
            )
        if not runs:
            return None
        return open_ended.aggregate_open_ended(
            [self.method_id], {s.case_id: 1.0 for s in runs}, runs, config=self.budgets.open_config
        )

    def floor_saturation(self, k=None):
        scores = self.open_scores(k)
        return () if scores is None else open_ended.check_floor_saturation(scores)


def pareto_frontier(reports, k, loss="energy"):
    """Keep provenance, hardware, workload and suite separate. Failures stay in reports."""
    groups = {}
    for report in reports:
        if len(report.attempts) < k or report.artifact is None:
            continue
        subset = report.attempts[:k]
        if any(a.scores is None or a.scores.normalized_error is None for a in subset):
            continue
        losses = [getattr(a.scores, loss) for a in subset]
        if None in losses:
            continue
        key = (report.suite, report.budgets.hardware_profile, report.artifact.provenance, k)
        groups.setdefault(key, []).append(
            (report.method_id, report.cost(k)[1], float(np.mean(losses)))
        )
    return {
        key: [
            p
            for p in points
            if not any(t <= p[1] and l <= p[2] and (t < p[1] or l < p[2]) for _, t, l in points)
        ]
        for key, points in groups.items()
    }


def paired_interval(first, second, loss="energy", *, rng, replicates=2000):
    """Paired task bootstrap for a single artifact seed, conditional on that artifact."""
    if (first.seed, first.suite, len(first.attempts)) != (
        second.seed,
        second.suite,
        len(second.attempts),
    ):
        raise ValueError("unpaired evaluation tasks")
    if first.failures or second.failures:
        raise ValueError("incomplete paired comparison")
    diff = np.array(
        [
            getattr(a.scores, loss) - getattr(b.scores, loss)
            for a, b in zip(first.attempts, second.attempts)
        ]
    )
    means = rng.choice(diff, (replicates, len(diff))).mean(axis=1)
    return float(diff.mean()), tuple(np.quantile(means, [0.025, 0.975]))


def _training_stream(budgets, rng, blind=False):
    for i, stream in enumerate(rng.spawn(budgets.train_tasks)):
        family = budgets.train_families[i % len(budgets.train_families)]
        request, truth = generate_task(family, stream)
        if blind:
            request = as_blind_tabular(request)
        elif request.spend is not None and (i // len(budgets.train_families)) % 2:
            request, truth = request.contrast(), truth.contrast()
        yield request, truth.outcomes


def _meter(method, budgets, rng, blind=False):
    start = time.perf_counter()
    tasks = 0
    payload = None
    if isinstance(method, (PfnReference, NumenomicsPFN)):
        batch = []
        for example in _training_stream(budgets, rng, blind):
            batch.append(example)
            tasks += 1
            if len(batch) == budgets.batch_size or tasks == budgets.train_tasks:
                method.train_batch(batch)
                batch.clear()
        payload = method.freeze()
    return FrozenArtifact(
        method.method_id,
        SUITE_ID,
        "trained_under_meter",
        time.perf_counter() - start,
        tasks,
        payload,
    )


def artifact_digest(artifact):
    payload = artifact.payload
    if payload is None:
        return None
    if isinstance(payload, bytes):
        return hashlib.sha256(payload).hexdigest()
    h = hashlib.sha256(str((payload.n_states, payload.grid.lam, payload.grid.nu)).encode())
    for matrix in (payload.grid.edges, *payload.params):
        h.update(str(matrix.shape).encode())
        h.update(matrix.tobytes())
    return h.hexdigest()


def _infer(solver, r, rng, budgets):
    start = time.perf_counter()
    law = solver.predict(r, rng, budgets.draws)
    if not any(type(law) is cls for cls in _DECODED_LAWS) or law.m != r.m:
        raise ValueError("invalid predictive response")
    table = law if type(law) is ParticleLaw else ParticleLaw(law.sample_joint(budgets.draws, rng))
    if time.perf_counter() - start > budgets.timeout:
        raise TimeoutError("prediction exceeded inference budget")
    return law, table


def _status(exc):
    if isinstance(exc, (WorkerUnavailable, NotImplementedError)):
        return "unavailable"
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "failed"


def run_repeated(
    method,
    suite,
    workload=DEFAULT_WORKLOAD,
    budgets=DEFAULT_BUDGETS,
    seed=0,
    *,
    supplied=None,
    calibration_tasks=0,
):
    """Meter one fresh method, then evaluate independent paired tasks in round-robin order.

    Supplied artifacts are always reclassified as inference-only. Training and
    calibration use separate dev streams. Transfer panels never supply labels
    to training. Registered controls cannot be replaced by a participant.
    """
    if not any(method is cls for cls in METHODS):
        raise ValueError("expected a registered contender class, controls are verifier-owned")
    suite = (suite,) if isinstance(suite, str) else tuple(suite)
    blind = set(suite) <= set(BLIND_TARGETS)
    if not suite or (not blind and not set(suite) <= set(TARGETS)):
        raise ValueError("unknown predictive suite")
    reg = load_split_registry()
    assert_zero_leakage(reg)
    reg.check_no_leakage(budgets.train_families + reg.targets("val"), reg.targets("holdout"))
    if supplied is not None and (
        supplied.method_id != method.method_id
        or supplied.family_id != SUITE_ID
        or not issubclass(method, (PfnReference, NumenomicsPFN))
    ):
        raise ValueError("wrong supplied artifact")
    if calibration_tasks < 0:
        raise ValueError("invalid calibration task count")
    init, train, calibration, evaluation = np.random.default_rng(seed).spawn(4)
    families = [suite[i % len(suite)] for i in range(workload.k)]
    attempts = []
    artifact = solver = threshold = cal_families = None
    start = time.perf_counter()
    setup = referee = 0.0
    try:
        try:
            if issubclass(method, NumenomicsPFN):
                solver = method(timeout=budgets.timeout, seed=int(init.integers(2**32)))
                solver.__enter__()
            elif issubclass(method, PfnReference):
                solver = method(seed=int(init.integers(2**32)))
            else:
                solver = method()
            setup = time.perf_counter() - start
            if method in EXTERNAL_METHODS:
                artifact = wrap_supplied_artifact(method.method_id, SUITE_ID, method.provenance())
                setup = time.perf_counter() - start
            elif supplied is None:
                artifact = _meter(solver, budgets, train, blind)
            else:
                artifact = wrap_supplied_artifact(method.method_id, SUITE_ID, supplied.payload)
            if artifact.payload is not None and method not in EXTERNAL_METHODS:
                load_start = time.perf_counter()
                solver.load(artifact.payload)
                setup += time.perf_counter() - load_start
            if calibration_tasks:
                scores = []
                cal_start = time.perf_counter()
                cal_families = (
                    (suite[0],)
                    if len(set(suite)) == 1 and set(suite) <= set(DEV)
                    else budgets.train_families
                )
                for i, stream in enumerate(calibration.spawn(calibration_tasks)):
                    data, predict = stream.spawn(2)
                    family = cal_families[i % len(cal_families)]
                    r, truth = generate_task(family, data)
                    if blind:
                        r = as_blind_tabular(r)
                    law, _ = _infer(solver, r, predict, budgets)
                    scores.append(trajectory_score(law, truth.outcomes, budgets.alpha))
                threshold = conformal_threshold(scores, budgets.alpha)
                setup += time.perf_counter() - cal_start
        except (
            RuntimeError,
            ValueError,
            ArithmeticError,
            OSError,
            KeyError,
            TypeError,
            IndexError,
        ) as exc:
            setup = (
                time.perf_counter()
                - start
                - (artifact.train_wall_seconds or 0.0 if artifact else 0.0)
            )
            attempts = [
                Attempt(f, i, _status(exc), 0.0, None, str(exc)) for i, f in enumerate(families)
            ]
        if not attempts:
            for i, (family, stream) in enumerate(zip(families, evaluation.spawn(workload.k))):
                data, predict, scoring, prior, scenario = stream.spawn(5)
                r, truth = (
                    generate_blind_task(family, data) if blind else generate_task(family, data)
                )
                t0 = time.perf_counter()
                try:
                    law, table = _infer(solver, r, predict, budgets)
                    if r.spend is not None:
                        contrast = r.contrast()
                        alt, paths = _infer(solver, contrast, scenario, budgets)
                    elapsed = time.perf_counter() - t0
                    scoring_start = time.perf_counter()
                    reference = None if blind else oracle(family, r)
                    scores = score_run(law, truth, reference, scoring, budgets, table=table)
                    if not blind:
                        control = PriorOnlyNegativeControl().predict(r, prior, budgets.draws)
                        scores = replace(
                            scores,
                            prior_energy=_energy_score(
                                control.draws, truth.outcomes, iid_sample=True
                            ),
                        )
                    if r.spend is not None:
                        decision = score_run(
                            alt,
                            truth.contrast(),
                            oracle(family, contrast),
                            scoring.spawn(1)[0],
                            budgets,
                            table=paths,
                        )
                        scores = replace(
                            scores,
                            decision_crps=decision.decision_crps,
                            decision_energy=decision.decision_energy,
                            contrast_path_energy=decision.energy,
                            support_error=decision.support_error,
                            normalized_error=None
                            if decision.normalized_error is None
                            else max(scores.normalized_error, decision.normalized_error),
                        )
                    referee += time.perf_counter() - scoring_start
                    attempts.append(
                        Attempt(
                            family,
                            i,
                            "ok",
                            elapsed,
                            scores,
                            detail=getattr(solver, "contrast_label", "")
                            if r.spend is not None
                            else "",
                            divergences=getattr(solver, "divergences", None),
                        )
                    )
                except (
                    RuntimeError,
                    ValueError,
                    ArithmeticError,
                    OSError,
                    KeyError,
                    TypeError,
                    IndexError,
                ) as exc:
                    attempts.append(
                        Attempt(family, i, _status(exc), time.perf_counter() - t0, None, str(exc))
                    )
    finally:
        if isinstance(solver, NumenomicsPFN):
            solver.close()
    return PpdReport(
        method.method_id,
        suite,
        artifact,
        setup,
        tuple(attempts),
        referee,
        budgets,
        seed,
        getattr(solver, "binary_sha256", None),
        threshold,
        cal_families,
    )


def benchmark(methods, suite, budgets=DEFAULT_BUDGETS, seed=0, *, workloads=DEFAULT_K_GRID):
    """Run one paired stream per method and report every measured prefix workload.

    A prefix includes setup, training and each inference so far. The first
    dataset is cold. Each solver is timed separately from the referee.
    """
    reports = tuple(
        run_repeated(method, suite, WorkloadSpec.repeated(max(workloads)), budgets, seed)
        for method in methods
    )
    frontiers = {k: pareto_frontier(reports, k) for k in workloads}
    return reports, frontiers
