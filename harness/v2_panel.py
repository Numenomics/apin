"""Shared verifier-owned evaluation panel for Track O (Pass 2).

A `PanelSpec` fixes everything that decides how a submission is measured: the models, the
number of replicates, the budget strata, and the seed. `replicate_schedule(panel, model)` turns
it into one `ReplicatePlan` per replicate. Each plan (seed, stratum, budget) is a function of
`(panel_version, panel_seed, model, rep)` only: never of the submission, its id or its source
bytes. Baseline and candidate therefore run under identical seeds, budgets and functional lists,
and their replicate errors can be compared pair by pair (`v2_eval.compare_paired_reports`).

Budget strata overlap on purpose. A model has one budget curve: at log-quantile u every field of
(max_draws, max_evaluations, max_seconds) sits at the same log-quantile of its range. A stratum is
an interval of u, and neighbouring strata share an interval, where they hand out exactly the same
worker-visible tuples, so the budget a worker sees does not say which stratum it is in. Strata alternate over replicates (rep % n_strata), so every
stratum gets replicates in every panel with at least as many replicates as strata.

`resample_exchangeable_rows()` row-bootstraps a data set, for building fresh instances of a model
whose rows are exchangeable. It is allow-listed per model and refuses everything else: a
time-series model such as garch11 has ordered, dependent observations and must never be
row-bootstrapped.
"""

from __future__ import annotations

import json
import math
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .v2_eval import ApproxBudget

REQUIRED_MODELS = ("blr", "eight_schools_noncentered", "gp_regr", "garch11", "low_dim_gauss_mix")
REPORTED_MODELS = ("eight_schools_centered", "lotka_volterra", "lsat_model")


@dataclass(frozen=True)
class BudgetCurve:
    """One monotone curve of budgets: at log-quantile u in [0, 1] every field sits at the same
    log-quantile of its range. All strata of a model are intervals of this one curve, so two
    strata that overlap in u hand out exactly the same worker-visible (max_draws,
    max_evaluations, max_seconds) tuples there."""

    draws: tuple[int, int]  # inclusive (lo, hi)
    evaluations: tuple[int, int]
    seconds: tuple[float, float]

    def __post_init__(self):
        for label, (lo, hi) in (("draws", self.draws), ("evaluations", self.evaluations),
                                ("seconds", self.seconds)):
            if not (0 < lo <= hi) or not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"budget curve: {label} range must satisfy 0 < lo <= hi, got {(lo, hi)}")
        if self.draws[0] < 2:
            raise ValueError("budget curve: max_draws must be >= 2")

    def budget_at(self, u: float) -> ApproxBudget:
        if not 0.0 <= u <= 1.0:
            raise ValueError(f"u must lie in [0, 1], got {u}")

        def at(lo: float, hi: float) -> float:
            return math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))

        return ApproxBudget(
            max_draws=int(round(at(*self.draws))),
            max_evaluations=int(round(at(*self.evaluations))),
            max_seconds=float(at(*self.seconds)),
        )

    def scaled(self, k: float) -> "BudgetCurve":
        """The same curve with draws, evaluations and seconds multiplied by k."""
        return BudgetCurve((max(2, int(round(self.draws[0] * k))), max(2, int(round(self.draws[1] * k)))),
                           (max(1, int(round(self.evaluations[0] * k))), max(1, int(round(self.evaluations[1] * k)))),
                           (self.seconds[0] * k, self.seconds[1] * k))


@dataclass(frozen=True)
class BudgetStratum:
    """An interval [u_lo, u_hi] of the panel's budget curve."""

    name: str
    u_lo: float
    u_hi: float

    def __post_init__(self):
        if not 0.0 <= self.u_lo < self.u_hi <= 1.0:
            raise ValueError(f"stratum {self.name}: need 0 <= u_lo < u_hi <= 1, got {(self.u_lo, self.u_hi)}")


def overlap(a: BudgetStratum, b: BudgetStratum) -> bool:
    """True when the strata share an interval of the curve, so they share worker-visible budgets."""
    return max(a.u_lo, b.u_lo) < min(a.u_hi, b.u_hi)


# Calibration curve and strata (Pass 2). "high" reaches about 2x "low"; they share u in [0.35, 0.65].
# Official values are chosen from docs/V2_CALIBRATION_REPORT.md.
CURVE = BudgetCurve(draws=(500, 1600), evaluations=(16_000, 52_000), seconds=(60.0, 120.0))
LOW = BudgetStratum("low", 0.0, 0.65)
HIGH = BudgetStratum("high", 0.35, 1.0)

# Per-model curves of the official panel (real_gate.official_panel). A model not listed uses CURVE.
# Measured with autoresearch/lanes/O/start.py (Stan NUTS) under the host lock, 2026-12-03, on the
# 2-core host; parent-counted wall per oracle call includes the worker IPC:
#   - blr: the variance bottleneck of docs/V2_CALIBRATION_REPORT.md (worst unit SD 58 vs 8-15 on
#     the other required models), so twice the draws and evaluations of CURVE.
#   - low_dim_gauss_mix (5D, N = 1000 mixture likelihood, about 2.6 ms per gradient call): at
#     CURVE's top (1600 draws) NUTS stops at the draw cap after 21k gradients, ESS_eff 375, max
#     error 0.052 SD in 56 s; more draws, and seconds for 100k gradients.
#   - lotka_volterra (8D ODE, about 2.2 ms per gradient call): ESS_eff 44 per 49k gradients, max
#     error 0.151 SD in 108 s at CURVE's top; reported only, on a curve that bounds its wall time.
#   - lsat_model (1006D IRT, about 3.9 ms per gradient call): ESS_eff 62 per 50k gradients, max
#     error 0.127 SD over 4060 functionals in 196 s; reported only, on a smaller, bounded curve.
BLR_CURVE = BudgetCurve(draws=(1000, 3200), evaluations=(32_000, 104_000), seconds=(120.0, 240.0))
GAUSS_MIX_CURVE = BudgetCurve(draws=(1600, 4000), evaluations=(40_000, 100_000), seconds=(240.0, 480.0))
LOTKA_VOLTERRA_CURVE = BudgetCurve(draws=(1000, 1600), evaluations=(32_000, 52_000), seconds=(180.0, 300.0))
LSAT_CURVE = BudgetCurve(draws=(800, 1200), evaluations=(20_000, 32_000), seconds=(180.0, 300.0))
MODEL_CURVES: tuple[tuple[str, BudgetCurve], ...] = (
    ("blr", BLR_CURVE),
    ("low_dim_gauss_mix", GAUSS_MIX_CURVE),
    ("lotka_volterra", LOTKA_VOLTERRA_CURVE),
    ("lsat_model", LSAT_CURVE),
)


def official_model_curves(models) -> tuple[tuple[str, BudgetCurve], ...]:
    """MODEL_CURVES restricted to `models` (in MODEL_CURVES order), for a panel of those models."""
    keep = set(models)
    return tuple((m, c) for m, c in MODEL_CURVES if m in keep)


@dataclass(frozen=True)
class PanelSpec:
    panel_version: str
    panel_seed: int
    required_models: tuple[str, ...] = REQUIRED_MODELS
    reported_models: tuple[str, ...] = REPORTED_MODELS
    reps: int = 6
    budget_curve: BudgetCurve = CURVE
    budget_strata: tuple[BudgetStratum, ...] = (LOW, HIGH)
    bias_floor_models: tuple[str, ...] = ("blr",)
    sbc_datasets_per_family: int = 24
    # Optional per-model curves: ((model, curve), ...). A model not listed uses budget_curve. The
    # strata (intervals of u) are the same for every model.
    model_curves: tuple[tuple[str, BudgetCurve], ...] = field(default=())

    def __post_init__(self):
        if not isinstance(self.panel_version, str) or not self.panel_version:
            raise ValueError("panel_version must be a non-empty string")
        if not 0 <= int(self.panel_seed) < 2**64:
            raise ValueError("panel_seed must be in [0, 2**64)")
        if self.reps < 1:
            raise ValueError("reps must be >= 1")
        if not self.required_models:
            raise ValueError("a panel needs at least one required model")
        models = list(self.required_models) + list(self.reported_models)
        if len(set(models)) != len(models):
            raise ValueError("a model is listed twice in required/reported models")
        if not self.budget_strata:
            raise ValueError("a panel needs at least one budget stratum")
        names = [s.name for s in self.budget_strata]
        if len(set(names)) != len(names):
            raise ValueError(f"stratum names repeat: {names}")
        cm = [m for m, _ in self.model_curves]
        if len(set(cm)) != len(cm):
            raise ValueError("a model has two budget curves")

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(self.required_models) + tuple(self.reported_models)

    def curve_for(self, model: str) -> BudgetCurve:
        for name, curve in self.model_curves:
            if name == model:
                return curve
        return self.budget_curve

    def to_dict(self) -> dict:
        def s(x: BudgetStratum) -> dict:
            return {"name": x.name, "u": [x.u_lo, x.u_hi]}

        def c(x: BudgetCurve) -> dict:
            return {"draws": list(x.draws), "evaluations": list(x.evaluations), "seconds": list(x.seconds)}

        return {"panel_version": self.panel_version, "panel_seed": int(self.panel_seed),
                "required_models": list(self.required_models), "reported_models": list(self.reported_models),
                "reps": int(self.reps), "budget_curve": c(self.budget_curve),
                "budget_strata": [s(x) for x in self.budget_strata],
                "bias_floor_models": list(self.bias_floor_models),
                "sbc_datasets_per_family": int(self.sbc_datasets_per_family),
                "model_curves": {m: c(x) for m, x in self.model_curves}}


@dataclass(frozen=True)
class ReplicatePlan:
    rep_id: int
    seed: int
    stratum: str
    budget: ApproxBudget


def _seed_sequence(panel: PanelSpec, model: str, rep: int, purpose: int) -> np.random.SeedSequence:
    # crc32 keeps the key stable across processes (str hash() is salted per process).
    return np.random.SeedSequence([int(panel.panel_seed), zlib.crc32(panel.panel_version.encode("utf-8")),
                                   zlib.crc32(model.encode("utf-8")), int(rep), int(purpose)])


def replicate_plan(panel: PanelSpec, model: str, rep: int) -> ReplicatePlan:
    """The plan of one replicate: a pure function of (panel_version, panel_seed, model, rep)."""
    if not 0 <= rep:
        raise ValueError("rep must be >= 0")
    strata = panel.budget_strata
    stratum = strata[rep % len(strata)]
    seed = int(_seed_sequence(panel, model, rep, 0).generate_state(1, np.uint64)[0])
    v = float(np.random.default_rng(_seed_sequence(panel, model, rep, 1)).uniform())
    u = stratum.u_lo + v * (stratum.u_hi - stratum.u_lo)
    return ReplicatePlan(rep_id=int(rep), seed=seed, stratum=stratum.name, budget=panel.curve_for(model).budget_at(u))


def replicate_schedule(panel: PanelSpec, model: str) -> list[ReplicatePlan]:
    """One plan per replicate. It never takes a submission: baseline and candidate share it."""
    return [replicate_plan(panel, model, r) for r in range(panel.reps)]


def max_budget(panel: PanelSpec, model: str) -> ApproxBudget:
    """The largest budget any replicate of `model` can get (for sizing runs)."""
    c = panel.curve_for(model)
    return c.budget_at(max(s.u_hi for s in panel.budget_strata))


# ---------------------------------------------------------------------------
# Exchangeable row resampling (allow-listed)
# ---------------------------------------------------------------------------

# model -> (row-count key, keys whose first axis is the row axis). Only models whose likelihood is
# a product over independent, exchangeable rows belong here.
EXCHANGEABLE_ROWS: dict[str, tuple[str, tuple[str, ...]]] = {
    "blr": ("N", ("X", "y")),
}
# Models whose observations are ordered and dependent; listed so the refusal names the reason.
TIME_SERIES_MODELS = frozenset({"garch11", "arma11", "hmm_example", "lotka_volterra"})


def resample_exchangeable_rows(model: str, data: dict[str, Any], seed: int) -> dict[str, Any]:
    """A row bootstrap of `data` for an allow-listed exchangeable model; ValueError otherwise.

    Validates that every row key has exactly N rows before resampling, keeps every other key
    unchanged, and returns a new dict (the input is not modified)."""
    if model in TIME_SERIES_MODELS:
        raise ValueError(f"{model} is a time-series model: its observations are ordered and dependent, "
                         "so a row bootstrap would destroy the likelihood; refusing")
    if model not in EXCHANGEABLE_ROWS:
        raise ValueError(f"{model} is not allow-listed for exchangeable row resampling "
                         f"(allowed: {sorted(EXCHANGEABLE_ROWS)})")
    n_key, row_keys = EXCHANGEABLE_ROWS[model]
    if n_key not in data:
        raise ValueError(f"{model} data lacks the row count {n_key!r}")
    n = int(data[n_key])
    if n < 2:
        raise ValueError(f"{model}: need at least 2 rows to resample, have {n}")
    arrays = {}
    for k in row_keys:
        if k not in data:
            raise ValueError(f"{model} data lacks row key {k!r}")
        a = np.asarray(data[k])
        if a.ndim < 1 or a.shape[0] != n:
            raise ValueError(f"{model}: {k} has {a.shape[0] if a.ndim else 0} rows, expected {n_key}={n}")
        arrays[k] = a
    idx = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(model.encode("utf-8"))])).integers(0, n, n)
    out = dict(data)
    for k, a in arrays.items():
        out[k] = a[idx].tolist()
    return out


def build_resampled_instance(model: str, data_path: Path, seed: int, out_dir: Path) -> Path:
    """Write a row-bootstrapped copy of `data_path` for `model` into `out_dir` and return its path."""
    data = json.loads(Path(data_path).read_text())
    out = resample_exchangeable_rows(model, data, seed)
    dest = Path(out_dir) / f"{model}-resampled-{int(seed) & 0xFFFFFFFF:08x}.json"
    dest.write_text(json.dumps(out))
    return dest
