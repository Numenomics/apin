"""Typed task contracts, budgets, accuracy rungs, and run results for apin v3."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import time
from typing import Literal, Protocol, runtime_checkable

import numpy as np


class Output(StrEnum):
    """Typed output contract enum for (Output, Access, Workload)."""

    DISTRIBUTION = "distribution"
    QUERIES = "queries"
    EVIDENCE = "evidence"
    AUDIT = "audit"
    OPTIMUM = "optimum"
    PDE_SOLUTION = "pde_solution"


class Access(StrEnum):
    """Typed access contract enum extending (Output, Access, Workload)."""

    BLACKBOX = "blackbox"
    WHITEBOX = "whitebox"
    SIMULATOR = "simulator"
    MULTIFIDELITY = "multifidelity"


OutputContract = Literal["distribution", "queries", "evidence", "audit", "optimum", "pde_solution"]
AccessContract = Literal["blackbox", "whitebox", "simulator", "multifidelity"]
WorkloadKind = Literal["single", "repeated"]
LeaderboardView = Literal["posterior", "evidence", "amortized", "sbi", "audit", "optimum", "pde"]
RunStatus = Literal["ok", "timeout", "crash", "oom", "invalid"]

VALID_OUTPUTS: tuple[OutputContract, ...] = (
    Output.DISTRIBUTION.value,
    Output.QUERIES.value,
    Output.EVIDENCE.value,
    Output.AUDIT.value,
    Output.OPTIMUM.value,
    Output.PDE_SOLUTION.value,
)
VALID_ACCESS: tuple[AccessContract, ...] = (
    Access.BLACKBOX.value,
    Access.WHITEBOX.value,
    Access.SIMULATOR.value,
    Access.MULTIFIDELITY.value,
)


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
        if self.output == "optimum":
            return "optimum"
        if self.output == "pde_solution":
            return "pde"
        if self.workload.kind == "repeated":
            if self.access == "simulator":
                return "sbi"
            return "amortized"
        if self.access == "simulator":
            return "sbi"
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
    max_cov_err: float | None = None

    def __post_init__(self) -> None:
        for attr in ("max_mean_err", "max_spread_err", "max_tail_err", "max_query_err", "min_ref_resolution_ratio"):
            val = getattr(self, attr)
            if val <= 0 or not np.isfinite(val):
                raise ValueError(f"{attr} must be positive finite, got {val}")
        if self.max_mmd is not None and (self.max_mmd <= 0 or not np.isfinite(self.max_mmd)):
            raise ValueError(f"max_mmd must be positive finite or None, got {self.max_mmd}")
        if self.max_cov_err is not None and (self.max_cov_err <= 0 or not np.isfinite(self.max_cov_err)):
            raise ValueError(f"max_cov_err must be positive finite or None, got {self.max_cov_err}")


DEFAULT_RUNGS: tuple[RungSpec, ...] = (
    RungSpec(
        name="Exploratory",
        max_mean_err=0.25,
        max_spread_err=0.25,
        max_tail_err=0.05,
        max_query_err=0.10,
        use_mmd_gate=True,
        min_ref_resolution_ratio=4.0,
        max_cov_err=0.35,
    ),
    RungSpec(
        name="Standard",
        max_mean_err=0.10,
        max_spread_err=0.12,
        max_tail_err=0.025,
        max_query_err=0.05,
        use_mmd_gate=True,
        min_ref_resolution_ratio=4.0,
        max_cov_err=0.15,
    ),
    RungSpec(
        name="Precision",
        max_mean_err=0.03,
        max_spread_err=0.04,
        max_tail_err=0.01,
        max_query_err=0.02,
        use_mmd_gate=True,
        min_ref_resolution_ratio=4.0,
        max_cov_err=0.06,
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
    warm_wall_seconds: float | None = None
    chains: np.ndarray | None = None
    stationarity_report: Any = None
    max_rss_mb: float | None = None


@dataclass(frozen=True)
class CaseRungExclusion:
    """Explicit record when a case's reference cannot resolve an accuracy rung."""

    case_id: str
    rung: str
    reason: str
    details: dict[str, float] = field(default_factory=dict)


@dataclass
class LevelTelemetry:
    """Per-level diagnostic call counts and real measured wall time."""

    level: int
    label: str
    density_calls: int = 0
    grad_calls: int = 0
    wall_seconds: float = 0.0

    @property
    def total_calls(self) -> int:
        return self.density_calls + self.grad_calls

    @property
    def mean_wall_ms(self) -> float:
        return (1000.0 * self.wall_seconds / self.total_calls) if self.total_calls > 0 else 0.0


@runtime_checkable
class MultiFidelityTargetProtocol(Protocol):
    """Protocol for targets exposing a hierarchy of fidelity levels `0 .. n_levels - 1`."""

    case_id: str
    dim: int
    n_levels: int
    level_labels: tuple[str, ...]

    def log_density(self, theta: np.ndarray, level: int = -1) -> float: ...

    def log_density_gradient(self, theta: np.ndarray, level: int = -1) -> tuple[float, np.ndarray]: ...


class MeteredMultiFidelityOracle:
    """Parent-owned metered `Access.MULTIFIDELITY` oracle.

    Exposes per-level `log_density(theta, level)` and `log_density_gradient(theta, level)`
    while tracking per-level call counts and **real end-to-end wall time** (never hardcoded
    cost multipliers for primary scoring).
    """

    def __init__(self, target: MultiFidelityTargetProtocol) -> None:
        self._target = target
        self.case_id = target.case_id
        self.dim = int(target.dim)
        self.n_levels = int(target.n_levels)
        self.level_labels = tuple(target.level_labels)
        if self.n_levels < 2:
            raise ValueError(f"multifidelity target requires n_levels >= 2, got {self.n_levels}")
        if len(self.level_labels) != self.n_levels:
            raise ValueError("level_labels length must match n_levels")
        self.contract = TaskContract(output="distribution", access=Access.MULTIFIDELITY)
        self._stats: list[LevelTelemetry] = [
            LevelTelemetry(level=i, label=self.level_labels[i]) for i in range(self.n_levels)
        ]

    def _resolve_level(self, level: int) -> int:
        idx = self.n_levels + level if level < 0 else level
        if not (0 <= idx < self.n_levels):
            raise ValueError(f"level {level} out of range for {self.n_levels} levels")
        return idx

    def log_density(self, theta: np.ndarray, level: int = -1) -> float:
        idx = self._resolve_level(level)
        t0 = time.perf_counter()
        val = float(self._target.log_density(theta, level=idx))
        dt = time.perf_counter() - t0
        st = self._stats[idx]
        st.density_calls += 1
        st.wall_seconds += dt
        return val

    def log_density_gradient(self, theta: np.ndarray, level: int = -1) -> tuple[float, np.ndarray]:
        idx = self._resolve_level(level)
        t0 = time.perf_counter()
        raw_val, raw_grad = self._target.log_density_gradient(theta, level=idx)
        val = float(raw_val)
        grad = np.asarray(raw_grad, dtype=np.float64)
        dt = time.perf_counter() - t0
        st = self._stats[idx]
        st.grad_calls += 1
        st.wall_seconds += dt
        return val, grad

    @property
    def level_stats(self) -> tuple[LevelTelemetry, ...]:
        return tuple(self._stats)

    @property
    def total_wall_seconds(self) -> float:
        return sum(st.wall_seconds for st in self._stats)

    @property
    def fine_calls(self) -> int:
        return self._stats[-1].total_calls

    def oracle_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for st in self._stats:
            counts[f"l{st.level}_density"] = st.density_calls
            counts[f"l{st.level}_grad"] = st.grad_calls
        return counts

    def wall_seconds_by_level(self) -> dict[int, float]:
        return {st.level: st.wall_seconds for st in self._stats}

    def reset_telemetry(self) -> None:
        self._stats = [
            LevelTelemetry(level=i, label=self.level_labels[i]) for i in range(self.n_levels)
        ]
