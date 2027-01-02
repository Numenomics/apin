"""Unified contracts, zero-asymmetry boundaries, and capability gates for `apin.pfn_suite.v2`.

Strict two-track design:
- Track A (`PFN-Param` / `PosteriorTask`): In-context joint multivariate posterior inference
  `q(theta | D_{1:N})`, theta in R^d (d = 2..32). Amortized/PFN solvers receive ONLY
  `VisiblePosteriorContext` (raw context arrays, optional missingness mask, optional group IDs,
  optional prior token). Oracle/MCMC baselines are explicitly tagged `analytic_oracle` or
  `likelihood_oracle`.
- Track B (`PFN-Raw` / `PredictiveTask`): In-context joint posterior predictive
  `q(y*_{1:m} | X_ctx, y_ctx, X_query)`. Every contender receives ONLY `VisiblePredictiveRequest`
  (strictly raw numeric tables + optional missingness masks — zero kernel specs, design banks,
  or target IDs).

Capability separation (`normalized_posterior` vs `posterior_sampler`) is enforced fail-closed
via `apin_eval.sbi_contracts`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, Sequence

import numpy as np

from apin_eval.sbi_contracts import (
    PosteriorCapability,
    VALID_CAPABILITIES,
    enforce_capability_output,
)

SUITE_SCHEMA_VERSION = "apin.pfn_suite.v2"

PillarId = Literal[
    "P1_joint_multivariate",
    "P2_context_scaling_bvm",
    "P3_real_hier_missing_ood",
]

RegimeId = Literal[
    "R1_joint_multivariate",
    "R2_context_scaling_bvm",
    "R3_misspec_ood",
    "R4_real_world_applied",
]

AccessContract = Literal[
    "amortized_in_context",
    "pretrained_foundation",
    "classical_nonparametric",
    "likelihood_oracle",
    "analytic_oracle",
    "negative_control",
]

ReferenceGrade = Literal["A", "B", "C"]
SplitName = Literal["dev", "val", "test", "ood"]


def frozen_array(x: Any, dtype: Any = np.float64) -> np.ndarray:
    arr = np.array(x, dtype=dtype, copy=True)
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise ValueError("non-finite floating-point array in benchmark contract")
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class VisiblePosteriorContext:
    """Zero-leakage input object passed to amortized / PFN Track-A solvers."""

    family_id: str
    context_x: np.ndarray  # (N, p_x), missing entries zero-filled when context_mask is set
    context_y: np.ndarray  # (N,) or (N, d_y)
    theta_dim: int
    context_mask: np.ndarray | None = None  # (N, p_x) 1.0 = observed, 0.0 = missing
    group_ids: np.ndarray | None = None  # (N,) int group indicators
    prior_token: dict[str, Any] | None = None  # optional tokenized prior spec for H3/DistTrans

    @property
    def n_context(self) -> int:
        return int(self.context_x.shape[0])

    @property
    def x_dim(self) -> int:
        return int(self.context_x.shape[1])


@dataclass(frozen=True)
class PosteriorTask:
    """One Track-A (`PFN-Param`) in-context multivariate posterior inference task."""

    task_id: str
    family_id: str
    pillar: PillarId
    regime: RegimeId
    split: SplitName
    reference_grade: ReferenceGrade
    context_x: np.ndarray
    context_y: np.ndarray
    theta_dim: int
    theta_names: tuple[str, ...]
    context_mask: np.ndarray | None = None
    group_ids: np.ndarray | None = None
    prior_token: dict[str, Any] | None = None
    # Referee-only ground truth & references (NEVER visible to amortized/PFN solvers)
    theta_true: np.ndarray | None = None
    reference_draws: np.ndarray | None = None  # (S_ref, d)
    reference_mean: np.ndarray | None = None  # (d,)
    reference_cov: np.ndarray | None = None  # (d, d)
    reference_log_prob: Callable[[np.ndarray], np.ndarray] | None = None
    prior_draws: np.ndarray | None = None  # (S_prior, d)
    mode_centers: np.ndarray | None = None  # (K, d)
    is_ood: bool = False
    shift_level: float = 0.0
    nominal_family_id: str | None = None
    oracle_spec: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cx = frozen_array(self.context_x, np.float64)
        cy = frozen_array(self.context_y, np.float64)
        if cx.ndim != 2:
            raise ValueError(f"context_x must be 2D, got {cx.shape}")
        if cy.shape[0] != cx.shape[0]:
            raise ValueError(f"context_y len {cy.shape[0]} != context_x len {cx.shape[0]}")
        if len(self.theta_names) != self.theta_dim:
            raise ValueError("theta_names length must equal theta_dim")
        object.__setattr__(self, "context_x", cx)
        object.__setattr__(self, "context_y", cy)
        if self.context_mask is not None:
            cm = frozen_array(self.context_mask, np.float64)
            if cm.shape != cx.shape:
                raise ValueError("context_mask shape mismatch")
            object.__setattr__(self, "context_mask", cm)
        if self.group_ids is not None:
            gi = frozen_array(self.group_ids, np.int64)
            if gi.shape != (cx.shape[0],):
                raise ValueError("group_ids shape mismatch")
            object.__setattr__(self, "group_ids", gi)
        if self.theta_true is not None:
            tt = frozen_array(self.theta_true, np.float64)
            if tt.shape != (self.theta_dim,):
                raise ValueError("theta_true shape mismatch")
            object.__setattr__(self, "theta_true", tt)
        if self.reference_draws is not None:
            rd = frozen_array(self.reference_draws, np.float64)
            if rd.ndim != 2 or rd.shape[1] != self.theta_dim:
                raise ValueError("reference_draws shape mismatch")
            object.__setattr__(self, "reference_draws", rd)
        if self.reference_mean is not None:
            object.__setattr__(self, "reference_mean", frozen_array(self.reference_mean, np.float64))
        if self.reference_cov is not None:
            object.__setattr__(self, "reference_cov", frozen_array(self.reference_cov, np.float64))
        if self.prior_draws is not None:
            pd = frozen_array(self.prior_draws, np.float64)
            if pd.ndim != 2 or pd.shape[1] != self.theta_dim:
                raise ValueError("prior_draws shape mismatch")
            object.__setattr__(self, "prior_draws", pd)
        if self.mode_centers is not None:
            mc = frozen_array(self.mode_centers, np.float64)
            if mc.ndim != 2 or mc.shape[1] != self.theta_dim:
                raise ValueError("mode_centers shape mismatch")
            object.__setattr__(self, "mode_centers", mc)

    @property
    def n_context(self) -> int:
        return int(self.context_x.shape[0])

    @property
    def x_dim(self) -> int:
        return int(self.context_x.shape[1])

    def visible_context(self) -> VisiblePosteriorContext:
        """Strip all truth, reference, and oracle fields before handing to amortized/PFN solvers."""
        return VisiblePosteriorContext(
            family_id=self.nominal_family_id or self.family_id,
            context_x=self.context_x,
            context_y=self.context_y,
            theta_dim=self.theta_dim,
            context_mask=self.context_mask,
            group_ids=self.group_ids,
            prior_token=copy.deepcopy(self.prior_token),
        )

    def stripped_for_solver(self, *, keep_prior_draws: bool = False) -> PosteriorTask:
        """Structurally strip all referee-only & oracle fields before handing to non-oracle solvers."""
        return PosteriorTask(
            task_id=self.task_id,
            family_id=self.nominal_family_id or self.family_id,
            pillar=self.pillar,
            regime=self.regime,
            split="test",
            reference_grade=self.reference_grade,
            context_x=self.context_x,
            context_y=self.context_y,
            theta_dim=self.theta_dim,
            theta_names=self.theta_names,
            context_mask=self.context_mask,
            group_ids=self.group_ids,
            prior_token=copy.deepcopy(self.prior_token),
            theta_true=None,
            reference_draws=None,
            reference_mean=None,
            reference_cov=None,
            reference_log_prob=None,
            prior_draws=(self.prior_draws if keep_prior_draws else None),
            mode_centers=None,
            is_ood=False,
            shift_level=0.0,
            nominal_family_id=None,
            oracle_spec={},
        )

    def stripped_for_oracle(self) -> PosteriorTask:
        """Keep likelihood/prior `oracle_spec` while stripping ground truth & reference draws/densities."""
        return PosteriorTask(
            task_id=self.task_id,
            family_id=self.family_id,
            pillar=self.pillar,
            regime=self.regime,
            split="test",
            reference_grade=self.reference_grade,
            context_x=self.context_x,
            context_y=self.context_y,
            theta_dim=self.theta_dim,
            theta_names=self.theta_names,
            context_mask=self.context_mask,
            group_ids=self.group_ids,
            prior_token=copy.deepcopy(self.prior_token),
            theta_true=None,
            reference_draws=None,
            reference_mean=None,
            reference_cov=None,
            reference_log_prob=None,
            prior_draws=None,
            mode_centers=None,
            is_ood=False,
            shift_level=0.0,
            nominal_family_id=self.nominal_family_id,
            oracle_spec=copy.deepcopy(self.oracle_spec),
        )


@dataclass(frozen=True)
class VisiblePredictiveRequest:
    """Strictly raw numeric tabular input for Track-B (`PFN-Raw`) joint PPD solvers.

    By contract, NEVER contains oracle priors, kernel hyperparameters, design banks, or family IDs.
    """

    x_ctx: np.ndarray  # (N, p)
    y_ctx: np.ndarray  # (N,)
    x_query: np.ndarray  # (m, p)
    binary: bool = False
    x_ctx_mask: np.ndarray | None = None
    x_query_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        xc = frozen_array(self.x_ctx, np.float64)
        yc = frozen_array(self.y_ctx, np.float64)
        xq = frozen_array(self.x_query, np.float64)
        if xc.ndim != 2 or xq.ndim != 2 or xc.shape[1] != xq.shape[1]:
            raise ValueError("incompatible raw tabular shapes")
        if yc.shape != (xc.shape[0],):
            raise ValueError("y_ctx length mismatch")
        object.__setattr__(self, "x_ctx", xc)
        object.__setattr__(self, "y_ctx", yc)
        object.__setattr__(self, "x_query", xq)
        if self.x_ctx_mask is not None:
            object.__setattr__(self, "x_ctx_mask", frozen_array(self.x_ctx_mask, np.float64))
        if self.x_query_mask is not None:
            object.__setattr__(self, "x_query_mask", frozen_array(self.x_query_mask, np.float64))

    @property
    def n_context(self) -> int:
        return int(self.x_ctx.shape[0])

    @property
    def n_queries(self) -> int:
        return int(self.x_query.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.x_ctx.shape[1])


@dataclass(frozen=True)
class PredictiveTask:
    """One Track-B (`PFN-Raw`) raw-tabular joint posterior predictive task."""

    task_id: str
    family_id: str
    pillar: PillarId
    regime: RegimeId
    split: SplitName
    reference_grade: ReferenceGrade
    x_ctx: np.ndarray
    y_ctx: np.ndarray
    x_query: np.ndarray
    y_query_true: np.ndarray | None = None
    binary: bool = False
    x_ctx_mask: np.ndarray | None = None
    x_query_mask: np.ndarray | None = None
    reference_pred_draws: np.ndarray | None = None
    prior_pred_draws: np.ndarray | None = None
    is_ood: bool = False
    shift_level: float = 0.0
    oracle_spec: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xc = frozen_array(self.x_ctx, np.float64)
        yc = frozen_array(self.y_ctx, np.float64)
        xq = frozen_array(self.x_query, np.float64)
        if xc.ndim != 2 or xq.ndim != 2 or xc.shape[1] != xq.shape[1]:
            raise ValueError("incompatible x_ctx / x_query shapes")
        if yc.shape != (xc.shape[0],):
            raise ValueError("incompatible y_ctx shape")
        object.__setattr__(self, "x_ctx", xc)
        object.__setattr__(self, "y_ctx", yc)
        object.__setattr__(self, "x_query", xq)
        if self.y_query_true is not None:
            yq = frozen_array(self.y_query_true, np.float64)
            if yq.shape != (xq.shape[0],):
                raise ValueError("incompatible y_query_true shape")
            object.__setattr__(self, "y_query_true", yq)
        if self.x_ctx_mask is not None:
            object.__setattr__(self, "x_ctx_mask", frozen_array(self.x_ctx_mask, np.float64))
        if self.x_query_mask is not None:
            object.__setattr__(self, "x_query_mask", frozen_array(self.x_query_mask, np.float64))
        if self.reference_pred_draws is not None:
            object.__setattr__(
                self, "reference_pred_draws", frozen_array(self.reference_pred_draws, np.float64)
            )
        if self.prior_pred_draws is not None:
            object.__setattr__(
                self, "prior_pred_draws", frozen_array(self.prior_pred_draws, np.float64)
            )

    @property
    def n_context(self) -> int:
        return int(self.x_ctx.shape[0])

    @property
    def n_queries(self) -> int:
        return int(self.x_query.shape[0])

    def visible_request(self) -> VisiblePredictiveRequest:
        return VisiblePredictiveRequest(
            x_ctx=self.x_ctx,
            y_ctx=self.y_ctx,
            x_query=self.x_query,
            binary=self.binary,
            x_ctx_mask=self.x_ctx_mask,
            x_query_mask=self.x_query_mask,
        )

    def stripped_for_solver(self) -> PredictiveTask:
        """Structurally strip ground-truth queries, family IDs, shift levels, and oracle specs."""
        return PredictiveTask(
            task_id="raw_tabular_task",
            family_id="raw_tabular",
            pillar=self.pillar,
            regime=self.regime,
            split="test",
            reference_grade=self.reference_grade,
            x_ctx=self.x_ctx,
            y_ctx=self.y_ctx,
            x_query=self.x_query,
            y_query_true=None,
            binary=self.binary,
            x_ctx_mask=self.x_ctx_mask,
            x_query_mask=self.x_query_mask,
            reference_pred_draws=None,
            prior_pred_draws=None,
            is_ood=False,
            shift_level=0.0,
            oracle_spec={},
        )


@dataclass(frozen=True)
class PosteriorEstimate:
    """Output of a Track-A solver for one context dataset."""

    draws: np.ndarray  # (S, d)
    capability: PosteriorCapability
    log_q_fn: Callable[[np.ndarray], np.ndarray] | None = None
    ood_score: float | None = None
    loop_residuals: tuple[float, ...] | None = None  # H2 fixed-point residual trace across loops
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.capability not in VALID_CAPABILITIES:
            raise ValueError(f"invalid capability: {self.capability!r}")
        arr = frozen_array(self.draws, np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"draws must be (S>=2, d), got {arr.shape}")
        object.__setattr__(self, "draws", arr)
        enforce_capability_output(self.capability, self, method_id=self.metadata.get("method_id", ""))
        if self.capability == "normalized_posterior" and self.log_q_fn is None:
            raise ValueError("normalized_posterior must provide a callable log_q_fn")


@dataclass(frozen=True)
class PredictiveEstimate:
    """Output of a Track-B raw-tabular joint PPD solver for one query block."""

    draws: np.ndarray  # (S, m)
    capability: PosteriorCapability
    joint_log_prob_fn: Callable[[np.ndarray], float] | None = None  # y (m,) -> log p(y)
    marginal_log_prob_fn: Callable[[int, float], float] | None = None  # (j, y_j) -> log p(y_j)
    joint_log_prob_batch_fn: Callable[[np.ndarray], np.ndarray] | None = None  # (B, m) -> (B,)
    ood_score: float | None = None
    loop_residuals: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.capability not in VALID_CAPABILITIES:
            raise ValueError(f"invalid capability: {self.capability!r}")
        arr = frozen_array(self.draws, np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"draws must be (S>=2, m), got {arr.shape}")
        object.__setattr__(self, "draws", arr)
        if self.capability == "posterior_sampler" and (
            self.joint_log_prob_fn is not None
            or self.marginal_log_prob_fn is not None
            or self.joint_log_prob_batch_fn is not None
        ):
            raise ValueError(
                "posterior_sampler cannot emit joint_log_prob_fn, joint_log_prob_batch_fn, or marginal_log_prob_fn"
            )
        if self.capability == "normalized_posterior" and self.joint_log_prob_fn is None:
            raise ValueError("normalized_posterior must provide joint_log_prob_fn")


class PFNSolver(Protocol):
    """Unified solver interface shared by H1-H7 prototypes, classical oracles, and external PFNs."""

    method_id: str
    capability: PosteriorCapability
    access_contract: AccessContract
    supports_param: bool
    supports_raw_ppd: bool
    supports_log_prob: bool
    supports_prior_token: bool
    supports_loop_budget: bool
    supports_missing_mask: bool
    supports_ood_score: bool

    def prepare(
        self,
        family_id: str,
        train_tasks: Sequence[PosteriorTask] | Sequence[PredictiveTask],
        *,
        seed: int,
    ) -> dict[str, Any]:
        """Amortize / fit on nominal training tasks (no-op for stateless oracles & pretrained PFNs)."""
        ...

    def infer_posterior(
        self,
        task: PosteriorTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PosteriorEstimate:
        """Track-A inference. Amortized/PFN solvers must read ONLY `task.visible_context()`."""
        ...

    def infer_predictive(
        self,
        task: PredictiveTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PredictiveEstimate:
        """Track-B inference. Every non-oracle solver must read ONLY `task.visible_request()`."""
        ...


class BasePFNSolver:
    """Convenient base class with honest default capability flags."""

    method_id: str = "BasePFNSolver"
    capability: PosteriorCapability = "posterior_sampler"
    access_contract: AccessContract = "amortized_in_context"
    supports_param: bool = False
    supports_raw_ppd: bool = False
    supports_log_prob: bool = False
    supports_prior_token: bool = False
    supports_loop_budget: bool = False
    supports_missing_mask: bool = False
    supports_ood_score: bool = False

    def prepare(
        self,
        family_id: str,
        train_tasks: Sequence[Any],
        *,
        seed: int,
    ) -> dict[str, Any]:
        return {"train_tasks": 0, "train_wall_s": 0.0}

    def infer_posterior(
        self,
        task: PosteriorTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PosteriorEstimate:
        raise NotImplementedError(f"{self.method_id} does not support Track A (PFN-Param)")

    def infer_predictive(
        self,
        task: PredictiveTask,
        *,
        n_draws: int,
        rng: np.random.Generator,
        loop_budget: int | None = None,
    ) -> PredictiveEstimate:
        raise NotImplementedError(f"{self.method_id} does not support Track B (PFN-Raw)")
