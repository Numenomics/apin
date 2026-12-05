"""Typed task contracts, budgets, accuracy rungs, and run results for apin v3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

OutputContract = Literal["distribution", "queries", "evidence", "audit"]
AccessContract = Literal["blackbox", "whitebox", "simulator"]
WorkloadKind = Literal["single", "repeated"]
LeaderboardView = Literal["posterior", "evidence", "repeated", "audit"]
RunStatus = Literal["ok", "timeout", "crash", "oom", "invalid"]

VALID_OUTPUTS: tuple[OutputContract, ...] = ("distribution", "queries", "evidence", "audit")
VALID_ACCESS: tuple[AccessContract, ...] = ("blackbox", "whitebox", "simulator")


@dataclass(frozen=True)
class WorkloadSpec:
    """How costs amortize across datasets: single dataset or repeated(K) stream."""

    kind: WorkloadKind = "single"
    k: int = 1

    def __post_init__(self) -> None:
        if self.kind == "single":
            if self.k != 1:
                raise ValueError(f"single workload requires k=1, got {self.k}")
        elif self.kind == "repeated":
            if self.k < 1:
                raise ValueError(f"repeated workload requires k>=1, got {self.k}")
        else:
            raise ValueError(f"unknown workload kind: {self.kind!r}")

    @classmethod
    def single(cls) -> WorkloadSpec:
        return cls(kind="single", k=1)

    @classmethod
    def repeated(cls, k: int) -> WorkloadSpec:
        return cls(kind="repeated", k=int(k))

    @property
    def label(self) -> str:
        return "single" if self.kind == "single" else f"repeated({self.k})"


@dataclass(frozen=True)
class TaskContract:
    """Clean-slate (Output, Access, Workload) task contract (V3_SPEC Section 2)."""

    output: OutputContract
    access: AccessContract
    workload: WorkloadSpec = field(default_factory=WorkloadSpec.single)

    def __post_init__(self) -> None:
        if self.output not in VALID_OUTPUTS:
            raise ValueError(f"invalid output contract: {self.output!r}")
        if self.access not in VALID_ACCESS:
            raise ValueError(f"invalid access contract: {self.access!r}")

    @property
    def leaderboard_view(self) -> LeaderboardView:
        if self.output == "evidence":
            return "evidence"
        if self.output == "audit":
            return "audit"
        if self.workload.kind == "repeated":
            return "repeated"
        return "posterior"

    @property
    def earns_joint_score(self) -> bool:
        """Only `distribution` outputs earn joint-distribution scores (e.g. asinh-MMD)."""
        return self.output == "distribution"


@dataclass(frozen=True)
class BudgetSpec:
    """Pre-registered wall-time budget b for per-run reliability scoring S(b, r)."""

    name: str
    max_seconds: float
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.max_seconds <= 0 or not np.isfinite(self.max_seconds):
            raise ValueError(f"budget max_seconds must be positive finite, got {self.max_seconds}")
        if self.weight <= 0 or not np.isfinite(self.weight):
            raise ValueError(f"budget weight must be positive finite, got {self.weight}")


@dataclass(frozen=True)
class RungSpec:
    """Pre-registered accuracy rung r (Exploratory, Standard, Precision)."""

    name: str
    max_mean_err: float
    max_spread_err: float
    max_tail_err: float
    max_query_err: float
    max_mmd: float | None = None
    use_mmd_gate: bool = True
    min_ref_resolution_ratio: float = 4.0

    def __post_init__(self) -> None:
        for attr in ("max_mean_err", "max_spread_err", "max_tail_err", "max_query_err", "min_ref_resolution_ratio"):
            val = getattr(self, attr)
            if val <= 0 or not np.isfinite(val):
                raise ValueError(f"{attr} must be positive finite, got {val}")
        if self.max_mmd is not None and (self.max_mmd <= 0 or not np.isfinite(self.max_mmd)):
            raise ValueError(f"max_mmd must be positive finite or None, got {self.max_mmd}")


DEFAULT_RUNGS: tuple[RungSpec, ...] = (
    RungSpec(
        name="Exploratory",
        max_mean_err=0.25,
        max_spread_err=0.25,
        max_tail_err=0.05,
        max_query_err=0.10,
        use_mmd_gate=True,
        min_ref_resolution_ratio=4.0,
    ),
    RungSpec(
        name="Standard",
        max_mean_err=0.10,
        max_spread_err=0.12,
        max_tail_err=0.025,
        max_query_err=0.05,
        use_mmd_gate=True,
        min_ref_resolution_ratio=4.0,
    ),
    RungSpec(
        name="Precision",
        max_mean_err=0.03,
        max_spread_err=0.04,
        max_tail_err=0.01,
        max_query_err=0.02,
        use_mmd_gate=True,
        min_ref_resolution_ratio=4.0,
    ),
)

DEFAULT_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=0.25, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=1.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=5.0, weight=1.0),
)


@dataclass
class RunSubmission:
    """Output of a single independent run of a solver on a benchmark case."""

    case_id: str
    method_id: str
    run_id: int
    wall_seconds: float
    status: RunStatus = "ok"
    draws: np.ndarray | None = None
    log_weights: np.ndarray | None = None
    lp: np.ndarray | None = None
    queries: dict[str, float] | None = None
    oracle_counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class CaseRungExclusion:
    """Explicit record when a case's reference cannot resolve an accuracy rung."""

    case_id: str
    rung: str
    reason: str
    details: dict[str, float] = field(default_factory=dict)
