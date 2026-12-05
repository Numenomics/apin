"""DuoDiscover Two-Loop Yardstick-Fidelity Tracker.

Tracks whether a fast inner-loop local yardstick stays rank-aligned with noisy
outer-loop official evaluations, catching proxy drift before Goodhart collapse.

Statistical rule (quadrature noise floor):
  For every unordered revision pair (i, j), let
      delta_true = true_i - true_j
      noise_floor = sqrt(noise_i^2 + noise_j^2)
  A pair is *resolved* iff `abs(delta_true) > noise_multiplier * noise_floor`
  (default `noise_multiplier = 1.0`, i.e., > 1 combined SE). Unresolved pairs lie
  within outer-loop measurement noise and are excluded so random noise flips never
  trigger false drift alarms.

  On the resolved pairs, exact Kendall's tau is:
      tau = (concordant - discordant) / n_resolved_pairs
  where ties in `yardstick_score` on a resolved pair count as neither concordant
  nor discordant (0 in numerator, included in denominator `n_resolved_pairs`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

FidelityStatus = Literal["healthy", "insufficient_pairs", "drifted"]


@dataclass(frozen=True)
class FidelityObservation:
    """One paired (inner-loop yardstick, outer-loop official eval) observation."""

    revision_id: str
    yardstick_score: float
    true_score: float
    true_noise: float = 0.0

    def __post_init__(self) -> None:
        if not self.revision_id:
            raise ValueError("revision_id must be non-empty")
        for attr in ("yardstick_score", "true_score", "true_noise"):
            val = getattr(self, attr)
            if not math.isfinite(val):
                raise ValueError(f"{attr} must be finite, got {val}")
        if self.true_noise < 0.0:
            raise ValueError(f"true_noise must be >= 0, got {self.true_noise}")


@dataclass(frozen=True)
class FidelityReport:
    """Structured yardstick-fidelity diagnostic report."""

    status: FidelityStatus
    kendall_tau: float | None
    n_resolved_pairs: int
    n_total_pairs: int
    concordant: int
    discordant: int
    tied_yardstick: int
    min_resolved_pairs: int
    drift_threshold: float
    noise_multiplier: float


def compute_yardstick_fidelity(
    observations: Sequence[FidelityObservation],
    *,
    min_resolved_pairs: int = 3,
    drift_threshold: float = 0.5,
    noise_multiplier: float = 1.0,
) -> FidelityReport:
    """Compute noise-filtered exact Kendall's tau on resolved outer-loop pairs."""
    if min_resolved_pairs < 1:
        raise ValueError(f"min_resolved_pairs must be >= 1, got {min_resolved_pairs}")
    if not (-1.0 <= drift_threshold <= 1.0):
        raise ValueError(f"drift_threshold must lie in [-1, 1], got {drift_threshold}")
    if noise_multiplier < 0.0 or not math.isfinite(noise_multiplier):
        raise ValueError(f"noise_multiplier must be finite >= 0, got {noise_multiplier}")

    n = len(observations)
    n_total = n * (n - 1) // 2
    concordant = 0
    discordant = 0
    tied_yardstick = 0
    n_resolved = 0

    for i in range(n):
        oi = observations[i]
        for j in range(i + 1, n):
            oj = observations[j]
            d_true = oi.true_score - oj.true_score
            floor = noise_multiplier * math.hypot(oi.true_noise, oj.true_noise)
            if abs(d_true) <= floor:
                continue

            n_resolved += 1
            d_yard = oi.yardstick_score - oj.yardstick_score
            if d_yard == 0.0:
                tied_yardstick += 1
            elif (d_yard > 0.0 and d_true > 0.0) or (d_yard < 0.0 and d_true < 0.0):
                concordant += 1
            else:
                discordant += 1

    if n_resolved < min_resolved_pairs:
        return FidelityReport(
            status="insufficient_pairs",
            kendall_tau=None,
            n_resolved_pairs=n_resolved,
            n_total_pairs=n_total,
            concordant=concordant,
            discordant=discordant,
            tied_yardstick=tied_yardstick,
            min_resolved_pairs=min_resolved_pairs,
            drift_threshold=drift_threshold,
            noise_multiplier=noise_multiplier,
        )

    tau = (concordant - discordant) / float(n_resolved)
    status: FidelityStatus = "healthy" if tau >= drift_threshold else "drifted"
    return FidelityReport(
        status=status,
        kendall_tau=tau,
        n_resolved_pairs=n_resolved,
        n_total_pairs=n_total,
        concordant=concordant,
        discordant=discordant,
        tied_yardstick=tied_yardstick,
        min_resolved_pairs=min_resolved_pairs,
        drift_threshold=drift_threshold,
        noise_multiplier=noise_multiplier,
    )


class YardstickFidelityTracker:
    """Stateful tracker for recording revisions and checking yardstick fidelity."""

    def __init__(
        self,
        *,
        min_resolved_pairs: int = 3,
        drift_threshold: float = 0.5,
        noise_multiplier: float = 1.0,
    ) -> None:
        self.min_resolved_pairs = int(min_resolved_pairs)
        self.drift_threshold = float(drift_threshold)
        self.noise_multiplier = float(noise_multiplier)
        self._observations: list[FidelityObservation] = []

    @property
    def observations(self) -> tuple[FidelityObservation, ...]:
        return tuple(self._observations)

    def record(
        self,
        revision_id: str,
        yardstick_score: float,
        true_score: float,
        true_noise: float = 0.0,
    ) -> FidelityObservation:
        obs = FidelityObservation(
            revision_id=revision_id,
            yardstick_score=float(yardstick_score),
            true_score=float(true_score),
            true_noise=float(true_noise),
        )
        self._observations.append(obs)
        return obs

    def report(self) -> FidelityReport:
        return compute_yardstick_fidelity(
            self._observations,
            min_resolved_pairs=self.min_resolved_pairs,
            drift_threshold=self.drift_threshold,
            noise_multiplier=self.noise_multiplier,
        )
