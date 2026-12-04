"""v2 Track O evaluator: weighted functionals, gated decision table, paired comparison.

Official path: `evaluate_track_o()` runs a submission file through the confined worker
(`harness/v2_ipc.py`) on Stan targets (`harness/v2_targets.py`) and scores every replicate
against `SummaryReference` / `DrawReference` functionals. With a `PanelSpec`
(`harness/v2_panel.py`) every replicate's seed, budget stratum and budget come from the panel
alone, so a baseline and a candidate run on identical conditions.

Two modes:
  - `mode="diagnostic"` (reps >= 1): measures cost and error; no gate decision.
  - `mode="gated"` (reps >= 3): the decision table in `gate_decision()`:
      error > failed_bias > unproven > passed_0.1sd_gate (strict precedence).
    The reference MCSE is shared by every replicate, so it is never divided by sqrt(R).

`ess_eff = 1 / max_j max(raw_mse_j, 2 * ref_mcse_j**2)` is bounded by the reference's
resolution (no 1e-12 floor turning into 1e12). `compare_paired_reports()` turns two reports of
the same panel into a speed-up with a paired within-model replicate-block bootstrap CI and the
0.5x class floor. `run_diagnostic_bias_floor()` is the 4B/B audit, diagnostic only.

`PriorSimulatedLogisticTarget` is a synthetic logistic posterior for tests; the official SBC is the
data-dependent multi-family SBC in `harness/v2_sbc.py`.

Claim wording: a model that passes says "passed the 0.1-SD bench gate at this budget", never
"is correct", "exact", "unbiased" or "proven".
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from scipy.stats import t as student_t

from .logdensity import ContractError
from .real_gate import SetupError


@dataclass(frozen=True)
class ApproxBudget:
    """Budget passed to `approximate(oracle, budget, rng)`: exactly the three fields a worker sees.

    Cost weights are never part of it; the parent prices a run with `cost.compute_cost()`."""

    max_draws: int
    max_evaluations: int
    max_seconds: float


# Explicit cost weights for synthetic fixtures (shapes, prior-simulated SBC targets) only. A Stan
# target is priced with cost.weights_for(model); a missing Stan price is a SetupError.
SYNTHETIC_COST_WEIGHTS: dict[str, float] = {"r_grad": 2.0, "r_hvp": 4.0}


def normalize_weighted_draws(
    raw: Any,
    dim: int,
    max_draws: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate `(draws, log_weights)` returned by `approximate()` and return `(draws[N, d], weights[N])`."""
    if isinstance(raw, tuple) and len(raw) == 2:
        draws_raw, lw_raw = raw
    else:
        draws_raw, lw_raw = raw, None

    draws = np.asarray(draws_raw, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != dim:
        raise ContractError(f"draws must have shape (N, {dim}), got {draws.shape}")
    n = draws.shape[0]
    if n < 2 or n > max_draws:
        raise ContractError(f"draw count N={n} outside [2, {max_draws}]")
    if not np.all(np.isfinite(draws)):
        raise ContractError("draws contain non-finite values")

    if lw_raw is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        lw = np.asarray(lw_raw, dtype=np.float64)
        if lw.shape != (n,):
            raise ContractError(f"log_weights must have shape ({n},), got {lw.shape}")
        if np.any(np.isnan(lw)):
            raise ContractError("log_weights contain NaN")
        if np.any(lw == math.inf):
            raise ContractError("log_weights contain +inf")
        # -inf is an exact zero weight; at least one entry must be finite.
        if not np.any(np.isfinite(lw)):
            raise ContractError("log_weights are all -inf")
        finite_mask = np.isfinite(lw)
        lse = float(logsumexp(lw[finite_mask]))
        w = np.zeros(n, dtype=np.float64)
        w[finite_mask] = np.exp(lw[finite_mask] - lse)
        s = float(np.sum(w))
        if not math.isfinite(s) or s <= 0.0:
            raise ContractError("normalized weights collapsed to zero")
        w /= s
    return draws, w



# ---------------------------------------------------------------------------
# Simulation-Based Calibration (SBC) on fresh prior-simulated Bayesian models
# ---------------------------------------------------------------------------

class PriorSimulatedLogisticTarget:
    """Fresh prior-simulated Bayesian logistic regression posterior with correlated predictors.

    Generates `(theta_true, y)` from the exact joint prior-data model:
      beta ~ N(0, tau^2 I_d),  y_i ~ Bernoulli(sigmoid(X_i @ beta))
    where X has a fresh random correlated covariance and sample size N. Every instance is
    a genuine non-Gaussian Bayesian posterior with no closed-form shape family to classify.
    """

    def __init__(self, dim: int, seed: int, *, n_obs: int | None = None, prior_sd: float = 1.5):
        self.dim = int(dim)
        self.seed = int(seed)
        self.prior_sd = float(prior_sd)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 314159]))
        self.n_obs = int(n_obs if n_obs is not None else rng.integers(max(12, 3 * dim), max(24, 8 * dim)))
        # Random correlated design matrix (Toeplitz-like + random orthogonal rotation)
        rho = float(rng.uniform(0.2, 0.85))
        idx = np.arange(dim)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        chol = np.linalg.cholesky(cov)
        self.X = (rng.standard_normal((self.n_obs, dim)) @ chol.T) / math.sqrt(dim)
        self.theta_true = rng.normal(0.0, self.prior_sd, size=dim)
        logits = self.X @ self.theta_true
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        self.y = (rng.uniform(size=self.n_obs) < probs).astype(np.float64)

    def param_unc_num(self) -> int:
        return self.dim

    def log_density(self, theta: np.ndarray, propto: bool = False, jacobian: bool = True) -> float:
        lp, _ = self.log_density_gradient(theta)
        return lp

    def log_density_gradient(self, theta: np.ndarray, propto: bool = False, jacobian: bool = True) -> tuple[float, np.ndarray]:
        x = np.asarray(theta, dtype=np.float64)
        if x.shape != (self.dim,) or not np.all(np.isfinite(x)) or float(np.max(np.abs(x))) > 1e6:
            return -math.inf, np.full(self.dim, math.nan)
        eta = self.X @ x
        # Stable log-likelihood: sum(y*eta - log1p(exp(eta)))
        log_lik = float(np.sum(self.y * eta - np.logaddexp(0.0, eta)))
        inv_var = 1.0 / (self.prior_sd ** 2)
        log_prior = -0.5 * inv_var * float(np.dot(x, x))
        probs = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        grad = self.X.T @ (self.y - probs) - inv_var * x
        return log_lik + log_prior, grad


# ---------------------------------------------------------------------------
# Track O, Pass 1: diagnostic-only evaluation on real Stan posteriors
# ---------------------------------------------------------------------------
#
# Pass 1 measures plumbing, cost and error. It never declares a gate pass, a speed-up or a floor
# violation: a clean run is `diagnostic_only`, a candidate failure is `error` / `invalid`, and a
# trusted setup failure raises SetupError (no verdict at all).

DEFAULT_PANEL_SEED = 20261202
DEFAULT_O_MODELS = ("blr", "eight_schools_noncentered")
MAX_SECONDS = 1e6  # longest replicate budget: socket timeouts overflow far beyond this (about 11.6 days)
DEFAULT_O_BUDGET = ApproxBudget(max_draws=1000, max_evaluations=100_000, max_seconds=120.0)


def check_halves_present(ref: Any, model_name: str) -> None:
    """A halves file that exists but loads empty would mark every functional disputed; refuse it.
    (An absent file is the documented 'no halves' case: everything disputed, nothing scored.)"""
    from . import reference

    if not ref.halves and reference.halves_path(model_name).is_file():
        raise ValueError(f"halves file {reference.halves_path(model_name)} is present but empty")


def validate_reference(ref: Any) -> None:
    """Raise ValueError unless every number the scoring uses from `ref` is usable.

    A NaN cut-off, a zero scale or a non-finite projection would otherwise turn into a verdict
    (every indicator false, every error NaN-free but meaningless), so they are setup errors."""
    from .reference import SERIES_STATS

    d, n = len(ref.names), len(ref.series)
    loc, scale = np.asarray(ref.loc, dtype=float), np.asarray(ref.scale, dtype=float)
    if loc.ndim != 1 or scale.ndim != 1 or len(loc) < d or len(scale) < d:  # only [:d] is used
        raise ValueError(f"loc/scale have shapes {loc.shape}/{scale.shape}, need at least ({d},)")
    if not (np.all(np.isfinite(loc[:d])) and np.all(np.isfinite(scale[:d])) and np.all(scale[:d] > 0)):
        raise ValueError("variable loc must be finite and scale finite and > 0")
    dirs = np.asarray(ref.directions, dtype=float)
    k = len(dirs)
    if k and (dirs.ndim != 2 or dirs.shape[1] != d or not np.all(np.isfinite(dirs))):
        raise ValueError(f"directions must be a finite (K, {d}) array, got {dirs.shape}")
    expected = list(ref.names) + [f"proj.{i + 1}" for i in range(k)] + (["lp__"] if ref.has_lp else [])
    if list(ref.series) != expected:
        raise ValueError(f"series are not names, proj.1..proj.{k}, lp__ in that order")
    st = {}
    for key in SERIES_STATS:
        v = np.asarray(ref.stats.get(key), dtype=float)
        if v.shape != (n,) or not np.all(np.isfinite(v)):
            raise ValueError(f"stat {key!r} must be a finite ({n},) array")
        st[key] = v
    if not np.all(st["scale"][d:] > 0):
        raise ValueError("projection and lp__ scales must be > 0")
    for key in ("sd1", "sd2", "mcse1", "mcse2", "mcse_p05", "mcse_p95"):
        if np.any(st[key] < 0):
            raise ValueError(f"stat {key!r} has negative entries")
    for key in ("p05", "p95"):
        if np.any((st[key] < 0) | (st[key] > 1)):
            raise ValueError(f"stat {key!r} must lie in [0, 1]")
    for name, v in (ref.constants or {}).items():
        if not math.isfinite(float(v)):
            raise ValueError(f"constant {name!r} is not finite")
    if ref.halves:
        from .reference import FUNCTIONS

        if set(ref.halves) != {"mean", "mcse"}:
            raise ValueError(f"halves must hold exactly mean and mcse, got {sorted(ref.halves)}")
        for key in ("mean", "mcse"):
            h = np.asarray(ref.halves[key], dtype=float)
            if h.shape != (2, n, len(FUNCTIONS)) or not np.all(np.isfinite(h)):
                raise ValueError(f"halves[{key!r}] must be a finite (2, {n}, {len(FUNCTIONS)}) array")
        if np.any(np.asarray(ref.halves["mcse"], dtype=float) < 0):
            raise ValueError("halves['mcse'] has negative entries")


@dataclass
class FunctionalSpec:
    """The ordered functionals of a Reference: series x FUNCTIONS, named `<series>:<function>`."""

    ref: Any  # reference.Reference
    names: list[str]
    target: np.ndarray  # (J,) reference value
    sd: np.ndarray  # (J,) reference SD of the function (0 where the value is exact)
    mcse: np.ndarray  # (J,) reference MCSE
    disputed: np.ndarray  # (J,) gate.disputed(): the reference's halves disagree

    @classmethod
    def from_reference(cls, ref: Any) -> "FunctionalSpec":
        from . import gate, reference

        validate_reference(ref)
        mean, sd, mcse = ref.targets()
        split = gate.disputed(ref)
        names = [f"{s}:{f}" for s in ref.series for f in reference.FUNCTIONS]
        return cls(ref, names, mean.ravel().astype(float), sd.ravel().astype(float),
                   mcse.ravel().astype(float), split.ravel().astype(bool))

    @property
    def ref_mcse_sd(self) -> np.ndarray:
        """Reference MCSE in reference SDs of the function (0 where the SD is 0)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.sd > 0, self.mcse / np.where(self.sd > 0, self.sd, 1.0), 0.0)


class SummaryReference:
    """The stored summary reference of a model (models/reference/<model>.json + halves)."""

    def __init__(self, model_name: str):
        from . import reference

        try:
            ref = reference.load(model_name)
        except Exception as exc:
            raise SetupError(f"{model_name}: reference posterior unreadable ({type(exc).__name__}: {exc})") from exc
        if ref is None:
            raise SetupError(f"{model_name}: no reference posterior at {reference.path(model_name)}")
        self.ref = ref
        try:
            check_halves_present(ref, model_name)
            self.spec = FunctionalSpec.from_reference(ref)
        except Exception as exc:
            raise SetupError(f"{model_name}: reference posterior is malformed ({type(exc).__name__}: {exc})") from exc


class DrawReference:
    """A reference built from chain-preserved draws with the same arithmetic as the stored ones.

    `draws_by_chain` maps a constrained name to a (draws, chains) array; `lp` is lp__ at the same
    draws ((draws, chains), CmdStan convention) or None. `reference.summarise()` turns them into a
    Reference: same half-split projections, rounding, quantile cut-offs, indicator SDs, MCSEs and
    halves, so the functional list and `gate.disputed()` mask match a stored summary of the same
    draws."""

    def __init__(self, draws_by_chain: dict[str, np.ndarray], lp: np.ndarray | None = None,
                 names: list[str] | None = None, model: str = ""):
        from . import reference

        keep = list(draws_by_chain) if names is None else list(names)
        missing = [n for n in keep if n not in draws_by_chain]
        if missing:
            raise SetupError(f"draw reference lacks {missing[:5]}")
        selected = {}
        for n in keep:
            x = np.asarray(draws_by_chain[n], dtype=float)
            if x.ndim != 2:
                raise SetupError(f"draw reference {n} must be (draws, chains), got {x.shape}")
            selected[n] = x
        self.ref = reference.summarise(selected, None if lp is None else np.asarray(lp, dtype=float),
                                       model=model, source="draws")
        # The stored halves are rounded to 4 significant digits (Reference.halves_json); round the
        # same way so the dispute mask matches a stored summary of these draws.
        self.ref.halves = {k: reference._round(v, 4) for k, v in self.ref.halves.items()}
        self.spec = FunctionalSpec.from_reference(self.ref)

    @classmethod
    def from_array(cls, draws: np.ndarray, names: list[str], lp: np.ndarray | None = None,
                   model: str = "") -> "DrawReference":
        """draws: (draws_per_chain, chains, d) with `names` for the last axis."""
        x = np.asarray(draws, dtype=float)
        if x.ndim != 3 or x.shape[2] != len(names):
            raise SetupError(f"draws must be (draws, chains, {len(names)}), got {x.shape}")
        return cls({n: x[:, :, k] for k, n in enumerate(names)}, lp, model=model)


def evaluate_functionals(spec: FunctionalSpec, constrained: dict[str, np.ndarray], lp: np.ndarray | None,
                         weights: np.ndarray) -> np.ndarray:
    """Standardized error of every functional (J,) for one weighted run; ContractError on a
    candidate failure.

    Errors are (estimate - reference) / reference SD. Where the reference SD is 0 the value is
    exact: the estimate must match within gate.EXACT (scaled as in gate.check), else the run fails
    unless the halves dispute it; the raw difference is stored."""
    from . import gate, reference

    ref = spec.ref
    w = np.asarray(weights, dtype=np.float64)
    n = w.shape[0]
    need = list(ref.names) + list(ref.constants)
    for name in need:
        if name not in constrained:
            raise ContractError(f"run lacks constrained value {name}")
        v = np.asarray(constrained[name], dtype=np.float64)
        if v.shape != (n,):
            raise ContractError(f"{name} has shape {v.shape}, expected ({n},)")
        if not np.all(np.isfinite(v)):
            raise ContractError(f"{name} is non-finite")
    if ref.has_lp:
        if lp is None:
            raise ContractError("run lacks lp__")
        lp = np.asarray(lp, dtype=np.float64)
        if lp.shape != (n,) or not np.all(np.isfinite(lp)):
            raise ContractError("lp__ is missing or non-finite")
    pos = w > 0
    for name, value in ref.constants.items():
        dev = float(np.max(np.abs(np.asarray(constrained[name], dtype=np.float64)[pos] - value)))
        if dev > gate.EXACT * max(1.0, abs(value)):
            raise ContractError(f"constant {name} = {value} not reproduced (max row error {dev:.3g})")

    cols = {name: np.asarray(constrained[name], dtype=np.float64)[:, None] for name in ref.names}
    if ref.has_lp:
        cols[reference.LP] = lp[:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        s = ref.standardise(cols)[:, :, 0]  # (series, N)
    errors = np.empty(len(spec.names), dtype=np.float64)
    n_fun = len(reference.FUNCTIONS)
    for i in range(s.shape[0]):
        with np.errstate(over="ignore", invalid="ignore"):
            fs = ref.functions(s[i], i)
        for j, f in enumerate(fs):
            k = i * n_fun + j
            if not np.all(np.isfinite(f)):
                raise ContractError(f"functional {spec.names[k]} is non-finite on some draw")
            with np.errstate(over="ignore", invalid="ignore"):
                est = float(np.dot(w, f))
            if not math.isfinite(est):
                raise ContractError(f"functional {spec.names[k]} has a non-finite estimate")
            if spec.sd[k] == 0.0:
                diff = est - float(spec.target[k])
                if abs(diff) > gate.EXACT * max(1.0, abs(float(spec.target[k]))) and not spec.disputed[k]:
                    raise ContractError(f"exact functional {spec.names[k]} missed by {diff:.3g}")
                errors[k] = diff
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    errors[k] = (est - float(spec.target[k])) / float(spec.sd[k])
            if not math.isfinite(errors[k]):
                raise ContractError(f"functional {spec.names[k]} has a non-finite standardized error")
    return errors


def worst_functional(spec: FunctionalSpec, errors: np.ndarray) -> tuple[float, str]:
    """Largest |error| in SDs over the functionals the reference does not dispute (SD > 0)."""
    usable = (~spec.disputed) & (spec.sd > 0)
    if not np.any(usable):
        return math.nan, ""
    absval = np.where(usable, np.abs(errors), -1.0)
    k = int(np.argmax(absval))
    return float(absval[k]), spec.names[k]


# ---------------------------------------------------------------------------
# Pass 2: gated decision table, resolution-safe ESS_eff, budget strata
# ---------------------------------------------------------------------------

TOLERANCE_SD = 0.10  # the 0.1-SD bench gate; strict: an upper bound of exactly 0.10 is unproven
ALPHA_RIGHT = 0.025  # one-sided level of the equivalence ("right") bound, per functional (intersection-union)
ALPHA_WRONG_FAMILY = 0.01  # family-wise level of the failure ("wrong") bound, split over functionals
MIN_GATED_REPS = 3
CLASS_FLOOR = 0.50  # a required model below 0.5x of the baseline (and model CI upper < 1.0) breaks the class floor
PROMOTION_BAR = 1.20  # AGENTS.md rule 7: a gain under 20% is noise (and paired bootstrap ci_low must exceed 1.0)
N_BOOT = 10_000

MODEL_STATUSES = ("passed_0.1sd_gate", "failed_bias", "unproven", "error", "diagnostic_only")
OUTCOMES = ("passed", "floor_violation", "unproven", "failed_bias", "kernel_failed", "sbc_failed", "invalid",
            "diagnostic_only")
# Lanes whose gated verdict also needs a kernel gate: C2's exact-draw global-balance invariance on the
# analytic shapes targets plus its own fresh-process replay (v2_lanes.check_c2_invariance).
KERNEL_GATED_LANES = ("C2",)
# Lanes with a density-only starting baseline (autoresearch/lanes/<lane>/start_density_only.py). A
# submission of these lanes that declares `requires = []` is paired with that file, never with the
# gradient-based start.py. On C1 and C3 the parent's own kernel uses gradients whatever the
# submission declares, so every C1 / C3 submission is in the "grad" tier.
DENSITY_ONLY_LANES = ("O", "C2")
CAPABILITY_TIERS = ("grad", "density_only")


def capability_tier(requires: list[str] | None, lane: str) -> str:
    """"density_only" for a submission of a DENSITY_ONLY_LANES lane that declared no derivatives
    (requires == []), else "grad". `requires` None (a report from before tiers were recorded, or a
    submission whose handshake never ran) is "grad"."""
    if requires is None or lane not in DENSITY_ONLY_LANES:
        return "grad"
    return "density_only" if len(requires) == 0 else "grad"


def report_tier(rep: "V2EvalReport") -> str:
    return capability_tier(rep.requires, rep.lane)


def declared_requires(path: Path | str) -> list[str] | None:
    """The `requires` a submission file declares, read statically (no code runs): the literal of a
    top-level `requires = [...]` assignment, ["grad"] when there is none (v2_ipc._read_requires'
    default), None when it is not a plain list or tuple of strings. The worker's handshake is the
    binding declaration; this only lets a caller pick a baseline before the run."""
    import ast

    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return None
    found: Any = ["grad"]
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else [])
        if any(isinstance(t, ast.Name) and t.id == "requires" for t in targets):
            try:
                found = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                return None
    if isinstance(found, tuple):
        found = list(found)
    if not (isinstance(found, list) and all(isinstance(x, str) for x in found)):
        return None
    return found


def requires_from_records(records: list["ReplicateRecord"]) -> list[str] | None:
    """The one `requires` every replicate that got as far as the worker's handshake declared
    (sorted), None when none did. ContractError when two replicates declared different lists."""
    seen = {tuple(sorted(r.requires)) for r in records if r.requires is not None}
    if len(seen) > 1:
        raise ContractError(f"replicates declared different `requires`: {sorted(list(x) for x in seen)}")
    return list(next(iter(seen))) if seen else None


@dataclass
class GateDecision:
    """The gated verdict of one model from its (R, J) replicate errors.

    Bounds are listed per functional (None where the functional is not gated: a zero-SD exact
    value, checked row by row in `evaluate_functionals`)."""

    status: str  # passed_0.1sd_gate | failed_bias | unproven
    reason: str
    reps: int
    tolerance_sd: float
    alpha_right: float
    alpha_wrong: float
    n_positive: int  # functionals with reference SD > 0
    n_pos_non_disputed: int
    t_right: float
    z_right: float
    t_wrong: float
    z_wrong: float
    upper: list  # (J,) float | None
    lower: list  # (J,) float | None (None also for disputed: excluded from the wrong bound)
    worst_upper: float | None = None
    worst_upper_functional: str = ""
    worst_lower: float | None = None
    worst_lower_functional: str = ""


def _stratified_mean_se(e: np.ndarray, strata: list[str] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean error, empirical SE, and Welch-Satterthwaite t-df across replicates.

    When `strata` defines H >= 2 distinct budget strata each with at least 3 replicates, returns
    the equal-weight mean of stratum means, the stratified SE sqrt(sum_h (1/H)^2 s_h^2 / n_h),
    and per-functional Welch-Satterthwaite df in [min_h(n_h - 1), sum_h(n_h - 1)]. Otherwise
    returns pooled mean, SE and df = R - 1 (broadcast to J)."""
    r, j = e.shape
    if strata is not None and len(strata) == r:
        groups: dict[str, list[int]] = {}
        for i, s in enumerate(strata):
            groups.setdefault(str(s), []).append(i)
        if len(groups) >= 2 and all(len(idx) >= 3 for idx in groups.values()):
            h = len(groups)
            means = []
            var_terms = []
            dfs = []
            for idx in groups.values():
                sub = e[idx]
                const_h = np.ptp(sub, axis=0) == 0.0
                mh = np.where(const_h, sub[0], np.mean(sub, axis=0))
                vh = np.where(const_h, 0.0, np.var(sub, axis=0, ddof=1))
                means.append(mh)
                var_terms.append(vh / len(idx))
                dfs.append(len(idx) - 1)
            const_all = np.ptp(e, axis=0) == 0.0
            m = np.where(const_all, e[0], np.mean(np.stack(means, axis=0), axis=0))
            v_stack = np.stack(var_terms, axis=0)  # (H, J)
            v_sum = np.sum(v_stack, axis=0)
            se_emp = np.where(const_all, 0.0, np.sqrt(v_sum) / float(h))
            df_arr = np.asarray(dfs, dtype=np.float64)[:, None]
            denom = np.sum((v_stack * v_stack) / df_arr, axis=0)
            df_min = float(min(dfs))
            df_max = float(sum(dfs))
            with np.errstate(divide="ignore", invalid="ignore"):
                ws = np.where(denom > 0.0, (v_sum * v_sum) / np.where(denom > 0.0, denom, 1.0), df_max)
            df_vec = np.clip(ws, df_min, df_max)
            return m, se_emp, df_vec
    # A constant column takes its stored value as the mean and exactly zero spread: np.mean of R
    # equal floats can round (0.1 x 22 -> 0.10000000000000002) and flip a verdict at the boundary.
    const = np.ptp(e, axis=0) == 0.0
    m = np.where(const, e[0], np.mean(e, axis=0))
    se_emp = np.where(const, 0.0, np.std(e, axis=0, ddof=1) / math.sqrt(r))
    return m, se_emp, np.full(j, float(r - 1), dtype=np.float64)


def gate_decision(errors: np.ndarray, ref_mcse_sd: np.ndarray, disputed: np.ndarray, positive_sd: np.ndarray,
                  names: list[str], *, tolerance_sd: float = TOLERANCE_SD, alpha_right: float = ALPHA_RIGHT,
                  alpha_wrong_family: float = ALPHA_WRONG_FAMILY, strata: list[str] | None = None) -> GateDecision:
    """failed_bias > unproven > passed_0.1sd_gate for one model (errors are decided by the caller).

    For each functional j with reference SD > 0, over R replicates:
        m_j, se_emp_j, df_j from _stratified_mean_se(errors, strata) (equal-weight stratum mean,
        stratified SE and Welch-Satterthwaite df in [min(n_h - 1), sum(n_h - 1)] when H >= 2 strata
        each have n_h >= 3, else pooled mean/SE with df = R - 1); mcse_j = ref_mcse_sd[j] (shared
        once, not / sqrt(R)).
        upper_j = |m_j| + sqrt((t(1 - a_r, df_j) * se_emp_j)^2 + (z(1 - a_r) * mcse_j)^2)
        lower_j = |m_j| - sqrt((t(1 - a_w, df_j) * se_emp_j)^2 + (z(1 - a_w) * mcse_j)^2)
    with a_w = alpha_wrong_family / (2 * max(1, n_pos_non_disputed)). A disputed functional (the
    reference's halves disagree) cannot fail the run, so it is left out of the wrong bound, but it
    must still be inside the tolerance to pass (it is in the right bound). failed_bias iff some
    non-disputed lower_j > tol; else passed iff every upper_j < tol (strict); else unproven."""
    e = np.asarray(errors, dtype=np.float64)
    if e.ndim != 2:
        raise ValueError(f"errors must be (R, J), got {e.shape}")
    r, j = e.shape
    if r < MIN_GATED_REPS:
        raise ValueError(f"the gated decision needs at least {MIN_GATED_REPS} replicates, got {r}")
    mc = np.asarray(ref_mcse_sd, dtype=np.float64)
    disp = np.asarray(disputed, dtype=bool)
    pos = np.asarray(positive_sd, dtype=bool)
    if not (mc.shape == disp.shape == pos.shape == (j,)) or len(names) != j:
        raise ValueError("ref_mcse_sd, disputed, positive_sd and names must all have length J")
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(mc)) and np.all(mc >= 0)):
        raise ValueError("errors and reference MCSEs must be finite (MCSEs >= 0)")
    n_pos = int(pos.sum())
    wrong_mask = pos & ~disp
    n_wrong = int(wrong_mask.sum())
    a_w = alpha_wrong_family / (2.0 * max(1, n_wrong))
    m, se_emp, df = _stratified_mean_se(e, strata)
    t_r_vec = np.asarray(student_t.ppf(1.0 - alpha_right, df=df), dtype=np.float64)
    z_r = float(norm.ppf(1.0 - alpha_right))
    t_w_vec = np.asarray(student_t.ppf(1.0 - a_w, df=df), dtype=np.float64)
    z_w = float(norm.ppf(1.0 - a_w))
    upper = np.abs(m) + np.hypot(t_r_vec * se_emp, z_r * mc)
    lower = np.abs(m) - np.hypot(t_w_vec * se_emp, z_w * mc)
    t_r = float(np.max(t_r_vec[pos])) if n_pos else (float(np.max(t_r_vec)) if j else float("nan"))
    t_w = float(np.max(t_w_vec[wrong_mask])) if n_wrong else (float(np.max(t_w_vec)) if j else float("nan"))
    up_list = [float(upper[k]) if pos[k] else None for k in range(j)]
    lo_list = [float(lower[k]) if wrong_mask[k] else None for k in range(j)]
    out = GateDecision(status="unproven", reason="", reps=r, tolerance_sd=float(tolerance_sd),
                       alpha_right=float(alpha_right), alpha_wrong=float(a_w), n_positive=n_pos,
                       n_pos_non_disputed=n_wrong, t_right=t_r, z_right=z_r, t_wrong=t_w, z_wrong=z_w,
                       upper=up_list, lower=lo_list)
    if n_wrong:
        k = int(np.argmax(np.where(wrong_mask, lower, -np.inf)))
        out.worst_lower, out.worst_lower_functional = float(lower[k]), names[k]
    if n_pos:
        k = int(np.argmax(np.where(pos, upper, -np.inf)))
        out.worst_upper, out.worst_upper_functional = float(upper[k]), names[k]
    if n_wrong and out.worst_lower > tolerance_sd:
        k = names.index(out.worst_lower_functional)
        out.status = "failed_bias"
        out.reason = (f"bias on {names[k]}: mean error {m[k]:+.4f} SD, lower bound {lower[k]:.4f} > "
                      f"{tolerance_sd} SD")
        return out
    if n_pos == 0:
        out.reason = "no functional with a positive reference SD"
        return out
    if out.worst_upper < tolerance_sd:
        out.status, out.reason = "passed_0.1sd_gate", ""
        return out
    k = names.index(out.worst_upper_functional)
    tag = " (disputed by the reference halves)" if disp[k] else ""
    out.reason = (f"unproven on {names[k]}{tag}: upper bound {upper[k]:.4f} >= {tolerance_sd} SD "
                  f"(mean {m[k]:+.4f}, se_emp {se_emp[k]:.4f}, ref mcse {mc[k]:.4f})")
    return out


@dataclass
class EssEff:
    ess_eff: float | None
    worst_functional: str
    raw_mse: float | None  # at the worst functional
    floor_var: float | None
    resolution_limited: bool
    below_reference_resolution: list  # (J,) bool


def resolution_safe_ess(errors: np.ndarray, ref_mcse_sd: np.ndarray, mask: np.ndarray,
                        names: list[str]) -> EssEff:
    """ESS_eff = 1 / max_j max(raw_mse_j, 2 * mcse_j**2) over the functionals in `mask`
    (non-disputed, reference SD > 0).

    raw_mse_j = mean_r(e_rj**2). Below 2 * mcse_j**2 the reference cannot resolve the error, so the
    MSE is capped there instead of being netted down to ~0 (which would explode ESS_eff).
    `resolution_limited` is True when every functional attaining the maximum is at its floor."""
    e = np.asarray(errors, dtype=np.float64)
    mc = np.asarray(ref_mcse_sd, dtype=np.float64)
    msk = np.asarray(mask, dtype=bool)
    j = mc.shape[0]
    if e.ndim != 2 or e.shape[0] == 0:
        return EssEff(None, "", None, None, False, [False] * j)
    raw = np.mean(e * e, axis=0)
    floor = 2.0 * mc * mc
    below = (raw <= floor) & msk
    if not np.any(msk):
        return EssEff(None, "", None, None, False, below.tolist())
    capped = np.where(msk, np.maximum(raw, floor), -np.inf)
    worst = float(np.max(capped))
    if not (worst > 0.0 and math.isfinite(worst)):
        return EssEff(None, "", None, None, False, below.tolist())
    at_max = msk & (capped == worst)
    k = int(np.argmax(capped))
    limited = bool(np.all(raw[at_max] <= floor[at_max]))
    return EssEff(1.0 / worst, names[k], float(raw[k]), float(floor[k]), limited, below.tolist())


@dataclass
class ReplicateRecord:
    rep_id: int
    seed: int
    requested_budget: dict
    stratum: str = "fixed"
    n_draws: int = 0
    density_evals: int = 0
    gradient_evals: int = 0
    cost: float | None = None
    candidate_wall_s: float | None = None
    scoring_wall_s: float | None = None
    overhead_ratio: float | None = None
    max_abs_err_sd: float | None = None
    worst_functional: str = ""
    error: str | None = None
    diagnostics: dict = field(default_factory=dict)  # lane-specific parent observations (C1-C3)
    requires: list[str] | None = None  # what the worker declared at its handshake (None: never reached)
    oracle_roundtrips: int = 0  # IPC oracle frames served (1 per scalar or batch request)


@dataclass
class TargetEvalReport:
    model: str
    status: str  # diagnostic_only | error, or in gated mode passed_0.1sd_gate | failed_bias | unproven | error
    reason: str
    setup_wall_s: float
    cost_weights: dict
    functional_names: list[str]
    replicate_errors: list[list[float]]  # (R_ok, J) unrounded standardized errors
    ref_mcse_sd: list[float]
    disputed: list[bool]
    below_reference_resolution: list[bool]
    per_replicate: list[ReplicateRecord]
    positive_sd: list[bool] = field(default_factory=list)  # (J,) reference SD > 0 (gated functionals)
    mode: str = "diagnostic"
    required: bool = True
    functional_digest: str = ""  # sha256 of the functional definitions (names, targets, SDs, MCSEs, disputes)
    gate: dict | None = None  # GateDecision as a dict (gated mode)
    ess_eff: float | None = None
    ess_worst_functional: str = ""
    resolution_limited: bool = False
    mean_cost: float | None = None
    mean_candidate_wall_s: float | None = None
    ess_eff_per_cost: float | None = None
    ess_eff_per_s: float | None = None
    per_stratum_diagnostics: dict = field(default_factory=dict)
    speedup: float | None = None  # a single report has no speed-up; see compare_paired_reports

    @property
    def n_functionals(self) -> int:
        return len(self.functional_names)

    @property
    def n_disputed(self) -> int:
        return int(sum(self.disputed))

    def ok_records(self) -> list[ReplicateRecord]:
        """The replicates whose errors are in replicate_errors, in the same order."""
        return [r for r in self.per_replicate if r.error is None][: len(self.replicate_errors)]


def per_stratum_diagnostics(errors: np.ndarray, strata: list[str], costs: list[float], mask: np.ndarray,
                            names: list[str]) -> dict:
    """Per budget stratum: the largest |mean error| and its signed value over the masked functionals.

    Pooling replicates across strata can cancel a positive bias at small budgets against a
    negative one at large budgets; reporting each stratum separately shows it."""
    e = np.asarray(errors, dtype=np.float64)
    msk = np.asarray(mask, dtype=bool)
    out: dict[str, dict] = {}
    if e.ndim != 2 or e.shape[0] == 0 or not np.any(msk):
        return out
    for s in sorted(set(strata), key=strata.index):
        idx = [i for i, x in enumerate(strata) if x == s]
        m = np.mean(e[idx], axis=0)
        a = np.where(msk, np.abs(m), -1.0)
        k = int(np.argmax(a))
        out[s] = {"n_reps": len(idx), "max_abs_mean_err_sd": float(a[k]), "worst_signed_mean_err_sd": float(m[k]),
                  "worst_functional": names[k], "mean_cost": float(np.mean([costs[i] for i in idx]))}
    return out


def finalize_target(rep: TargetEvalReport, *, tolerance_sd: float = TOLERANCE_SD, alpha_right: float = ALPHA_RIGHT,
                    alpha_wrong_family: float = ALPHA_WRONG_FAMILY) -> TargetEvalReport:
    """Fill ESS_eff, cost rates, strata and (gated mode) the gate decision from the stored arrays."""
    names = rep.functional_names
    mc = np.asarray(rep.ref_mcse_sd, dtype=np.float64)
    disp = np.asarray(rep.disputed, dtype=bool)
    pos = np.asarray(rep.positive_sd, dtype=bool) if rep.positive_sd else np.ones(len(names), dtype=bool)
    mask = pos & ~disp
    ok = rep.ok_records()
    if rep.replicate_errors:
        e = np.asarray(rep.replicate_errors, dtype=np.float64)
        ess = resolution_safe_ess(e, mc, mask, names)
        rep.below_reference_resolution = [bool(x) for x in ess.below_reference_resolution]
        rep.ess_eff, rep.ess_worst_functional, rep.resolution_limited = ess.ess_eff, ess.worst_functional, ess.resolution_limited
        costs = [float(r.cost) for r in ok]
        walls = [float(r.candidate_wall_s) for r in ok]
        rep.mean_cost = float(np.mean(costs)) if costs else None
        rep.mean_candidate_wall_s = float(np.mean(walls)) if walls else None
        if rep.ess_eff is not None and rep.mean_cost and rep.mean_cost > 0:
            rep.ess_eff_per_cost = rep.ess_eff / rep.mean_cost
        if rep.ess_eff is not None and rep.mean_candidate_wall_s and rep.mean_candidate_wall_s > 0:
            rep.ess_eff_per_s = rep.ess_eff / rep.mean_candidate_wall_s
        rep.per_stratum_diagnostics = per_stratum_diagnostics(e, [r.stratum for r in ok], costs, mask, names)
    else:
        rep.below_reference_resolution = [False] * len(names)
    if rep.mode == "gated" and rep.status != "error":
        g = gate_decision(np.asarray(rep.replicate_errors, dtype=np.float64), mc, disp, pos, names,
                          tolerance_sd=tolerance_sd, alpha_right=alpha_right, alpha_wrong_family=alpha_wrong_family,
                          strata=[r.stratum for r in ok])
        from dataclasses import asdict

        rep.gate = asdict(g)
        rep.status, rep.reason = g.status, g.reason
    return rep


@dataclass
class V2EvalReport:
    outcome: str  # one of OUTCOMES
    submission: str
    panel_seed: int
    reps: int
    budget: dict  # the fixed per-replicate budget, or {} when a panel sets budgets per replicate
    targets: list[TargetEvalReport]
    reason: str = ""
    source_sha256: str = ""  # of the snapshot every replicate ran (v2_ipc.snapshot_source)
    mode: str = "diagnostic"
    panel: dict | None = None  # PanelSpec.to_dict() when a panel was used
    sbc: dict | None = None  # v2_sbc.SBCReport as a dict, when run
    lane: str = "O"  # O, C1, C2 or C3 (harness/v2_lanes.py); every lane is scored the same way
    lane_gate: dict | None = None  # C2: v2_lanes.C2InvarianceReport as a dict (gated mode only)
    # The submission's declared `requires` (the same on every replicate, requires_from_records) and
    # its capability tier (capability_tier): "density_only" reports pair only with density-only ones.
    requires: list[str] | None = None
    capability_tier: str = "grad"
    note: str = ("Diagnostic mode: replicates measure cost and error. No gate pass, speed-up or floor "
                 "decision is made.")

    def to_dict(self) -> dict:
        from dataclasses import asdict

        out = asdict(self)
        for t, d in zip(self.targets, out["targets"]):
            d["n_functionals"] = t.n_functionals
            d["n_disputed"] = t.n_disputed
        return _json_safe(out)

    def target(self, model: str) -> TargetEvalReport:
        for t in self.targets:
            if t.model == model:
                return t
        raise KeyError(model)


def report_from_dict(d: dict) -> V2EvalReport:
    """A V2EvalReport from its to_dict() form (a frozen baseline, a cached report). JSON keeps every
    finite float exactly, so a reloaded report pairs and compares like the original."""
    from dataclasses import fields

    def pick(cls, raw: dict) -> dict:
        names = {f.name for f in fields(cls)}
        return {k: v for k, v in raw.items() if k in names}

    targets = []
    for t in d.get("targets") or []:
        kw = pick(TargetEvalReport, t)
        kw["per_replicate"] = [ReplicateRecord(**pick(ReplicateRecord, r)) for r in t.get("per_replicate") or []]
        targets.append(TargetEvalReport(**kw))
    kw = pick(V2EvalReport, d)
    kw["targets"] = targets
    return V2EvalReport(**kw)


GATED_NOTE = ("Gated mode: a model passes when every functional's upper bound is under 0.1 SD; that is "
              "'passed the 0.1-SD bench gate at this budget', nothing more.")


def panel_outcome(targets: list[TargetEvalReport], mode: str, sbc_passed: bool | None = None,
                  kernel_passed: bool | None = None) -> tuple[str, str]:
    """invalid > failed_bias > kernel_failed > sbc_failed > unproven > passed over the required models.
    `kernel_passed` is the lane gate (C2 invariance), None when the lane has none."""
    req = [t for t in targets if t.required]
    bad = [t for t in req if t.status == "error"]
    if bad:
        return "invalid", "; ".join(f"{t.model}: {t.reason}" for t in bad)
    if mode != "gated":
        return "diagnostic_only", ""
    fb = [t for t in req if t.status == "failed_bias"]
    if fb:
        return "failed_bias", "; ".join(f"{t.model}: {t.reason}" for t in fb)
    if kernel_passed is False:
        return "kernel_failed", "kernel gate failed"
    if sbc_passed is False:
        return "sbc_failed", "SBC failed"
    un = [t for t in req if t.status != "passed_0.1sd_gate"]
    if un:
        return "unproven", "; ".join(f"{t.model}: {t.reason}" for t in un)
    return "passed", ""


def _json_safe(obj: Any) -> Any:
    """Non-finite floats become None so the report is strict JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def replicate_seed(panel_seed: int, model: str, rep: int) -> int:
    """Seed of one replicate without a panel: a function of the seed and the model only, never of
    the submission. (With a PanelSpec, v2_panel.replicate_plan also folds in panel_version.)"""
    import zlib

    ss = np.random.SeedSequence([int(panel_seed), zlib.crc32(model.encode("utf-8")), int(rep)])
    return int(ss.generate_state(1, np.uint64)[0])


def _budget_dict(budget: ApproxBudget) -> dict:
    return {"max_draws": int(budget.max_draws), "max_evaluations": int(budget.max_evaluations),
            "max_seconds": float(budget.max_seconds)}


def functional_digest(spec: FunctionalSpec) -> str:
    """Binds a report to the exact functional definitions it was scored against."""
    import hashlib

    h = hashlib.sha256()
    h.update(json.dumps(list(spec.names)).encode("utf-8"))
    for arr in (spec.target, spec.sd, spec.mcse, spec.disputed.astype(np.float64)):
        h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


def fixed_plans(model: str, budget: ApproxBudget, reps: int, panel_seed: int) -> list:
    """Plans for a run without a panel: one budget, seeds from replicate_seed()."""
    from .v2_panel import ReplicatePlan

    return [ReplicatePlan(r, replicate_seed(panel_seed, model, r), "fixed", budget) for r in range(reps)]


_PROC_TARGET_CACHE: dict[tuple[str, str, str], tuple[Any, FunctionalSpec]] = {}


def _run_stan_replicate_proc(args: tuple) -> tuple[ReplicateRecord, np.ndarray | None]:
    """Top-level picklable worker for process-isolated parallel StanTarget replicates.

    BridgeStan libraries compiled without STAN_THREADS share a process-global autodiff arena, so
    parallel replicates must run in separate OS processes (never threads)."""
    from . import v2_lanes, v2_targets

    (model_name, library_str, data_str, cost_weights, setup_wall_s, constrained_names,
     submission_str, lane, plan_rep_id, plan_seed, plan_stratum, budget_dict, strict_sandbox) = args
    key = (model_name, library_str, data_str)
    cached = _PROC_TARGET_CACHE.get(key)
    if cached is None:
        # Use load_stan_target so APIN_PREBUILT_DIR and bundled libtbb preloading work identically.
        build_dir = Path(library_str).parent.parent
        tgt = v2_targets.load_stan_target(model_name, build_dir=build_dir, fetch=False)
        spec = FunctionalSpec.from_reference(tgt.ref)
        cached = (tgt, spec)
        _PROC_TARGET_CACHE[key] = cached
    tgt, spec = cached
    b = ApproxBudget(max_draws=int(budget_dict["max_draws"]), max_evaluations=int(budget_dict["max_evaluations"]),
                     max_seconds=float(budget_dict["max_seconds"]))
    rec = ReplicateRecord(rep_id=int(plan_rep_id), seed=int(plan_seed),
                          requested_budget=dict(budget_dict), stratum=str(plan_stratum))
    try:
        res = v2_lanes.run_lane(lane, tgt.sampling_target(), Path(submission_str), b, seed=int(plan_seed),
                                cost_weights=tgt.cost_weights, strict_sandbox=bool(strict_sandbox))
        rec.diagnostics = dict(res.diagnostics)
        rec.requires = sorted(str(x) for x in res.requires)
        rec.n_draws, rec.density_evals, rec.gradient_evals = res.n_draws, res.density_evals, res.gradient_evals
        rec.oracle_roundtrips = int(getattr(res, "oracle_roundtrips", 0))
        rec.cost, rec.candidate_wall_s, rec.overhead_ratio = res.cost, res.candidate_wall_s, res.overhead_ratio
        t0 = time.perf_counter()
        constrained = tgt.constrain_draws(res.draws)
        lp = tgt.scoring_lp(res.draws) if spec.ref.has_lp else None
        err = evaluate_functionals(spec, constrained, lp, res.weights)
        rec.scoring_wall_s = time.perf_counter() - t0
        rec.max_abs_err_sd, rec.worst_functional = worst_functional(spec, err)
        return rec, err
    except SetupError:
        raise
    except Exception as exc:
        partial = getattr(exc, "v2_partial", None) or {}
        rec.density_evals = int(partial.get("density_evals", rec.density_evals))
        rec.gradient_evals = int(partial.get("gradient_evals", rec.gradient_evals))
        if rec.candidate_wall_s is None and "candidate_wall_s" in partial:
            rec.candidate_wall_s = float(partial["candidate_wall_s"])
        if partial.get("diagnostics"):
            rec.diagnostics = dict(partial["diagnostics"])
        if isinstance(partial.get("requires"), list):
            rec.requires = sorted(str(x) for x in partial["requires"])
        rec.error = f"{type(exc).__name__}: {exc}"
        return rec, None


def _eval_workers(n_plans: int, target: Any) -> int:
    """Replicate concurrency for real StanTarget runs (separate spawned processes).
    Controlled by APIN_EVAL_WORKERS; defaults to min(2, cpu_count) for real StanTargets."""
    import os
    import sys

    from . import v2_targets

    if (n_plans < 2 or not isinstance(target, v2_targets.StanTarget)
            or target.library is None or target.data_path is None):
        return 1
    # Under `python -I` (isolated mode), spawned children ignore PYTHONPATH and cannot import a
    # checkout's `harness` unless it is installed in site-packages; stay single-process there.
    if sys.flags.isolated:
        return 1
    raw = os.environ.get("APIN_EVAL_WORKERS")
    if raw is not None and raw.strip():
        try:
            return max(1, min(n_plans, int(raw)))
        except ValueError:
            return 1
    return max(1, min(2, n_plans, os.cpu_count() or 1))


def evaluate_target_o(target: Any, submission: Path | str, budget: ApproxBudget | None = None, *,
                      reps: int | None = None, panel_seed: int = DEFAULT_PANEL_SEED, strict_sandbox: bool = True,
                      spec: FunctionalSpec | None = None, plans: list | None = None, mode: str = "diagnostic",
                      required: bool = True, lane: str = "O") -> TargetEvalReport:
    """Isolated replicates of a submission of `lane` (O, C1, C2, C3) on one loaded StanTarget.

    Either `plans` (from v2_panel.replicate_schedule) or `budget` + `reps`. The first failing
    replicate stops the model with status "error" (its partial diagnostics are kept). The plans,
    functionals and scoring never depend on the lane."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from . import v2_lanes

    if lane not in v2_lanes.LANES:
        raise ValueError(f"unknown v2 lane {lane!r} (lanes: {', '.join(v2_lanes.LANES)})")

    if mode not in ("diagnostic", "gated"):
        raise ValueError(f"mode must be 'diagnostic' or 'gated', got {mode!r}")
    if plans is None:
        if budget is None or reps is None:
            raise ValueError("pass plans, or budget and reps")
        if reps < 1:
            raise ValueError("reps must be >= 1")
        plans = fixed_plans(target.name, budget, reps, panel_seed)
    if not plans:
        raise ValueError("reps must be >= 1")
    if mode == "gated" and len(plans) < MIN_GATED_REPS:
        raise ValueError(f"gated mode needs at least {MIN_GATED_REPS} replicates")
    spec = spec or FunctionalSpec.from_reference(target.ref)
    records: list[ReplicateRecord] = []
    errors_ok: list[np.ndarray] = []
    status, reason = ("diagnostic_only" if mode == "diagnostic" else "pending"), ""

    def _run_one(plan, tgt) -> tuple[ReplicateRecord, np.ndarray | None]:
        b = plan.budget
        rec = ReplicateRecord(rep_id=plan.rep_id, seed=plan.seed, requested_budget=_budget_dict(b), stratum=plan.stratum)
        try:
            res = v2_lanes.run_lane(lane, tgt.sampling_target(), submission, b, seed=plan.seed,
                                    cost_weights=tgt.cost_weights, strict_sandbox=strict_sandbox)
            rec.diagnostics = dict(res.diagnostics)
            rec.requires = sorted(str(x) for x in res.requires)
            rec.n_draws, rec.density_evals, rec.gradient_evals = res.n_draws, res.density_evals, res.gradient_evals
            rec.oracle_roundtrips = int(getattr(res, "oracle_roundtrips", 0))
            rec.cost, rec.candidate_wall_s, rec.overhead_ratio = res.cost, res.candidate_wall_s, res.overhead_ratio
            t0 = time.perf_counter()
            constrained = tgt.constrain_draws(res.draws)
            lp = tgt.scoring_lp(res.draws) if spec.ref.has_lp else None
            err = evaluate_functionals(spec, constrained, lp, res.weights)
            rec.scoring_wall_s = time.perf_counter() - t0
            rec.max_abs_err_sd, rec.worst_functional = worst_functional(spec, err)
            return rec, err
        except SetupError:
            raise
        except Exception as exc:
            partial = getattr(exc, "v2_partial", None) or {}
            rec.density_evals = int(partial.get("density_evals", rec.density_evals))
            rec.gradient_evals = int(partial.get("gradient_evals", rec.gradient_evals))
            if rec.candidate_wall_s is None and "candidate_wall_s" in partial:
                rec.candidate_wall_s = float(partial["candidate_wall_s"])
            if partial.get("diagnostics"):
                rec.diagnostics = dict(partial["diagnostics"])
            if isinstance(partial.get("requires"), list):
                rec.requires = sorted(str(x) for x in partial["requires"])
            rec.error = f"{type(exc).__name__}: {exc}"
            return rec, None

    workers = _eval_workers(len(plans), target)
    if workers <= 1:
        for plan in plans:
            rec, err = _run_one(plan, target)
            records.append(rec)
            if rec.error is not None:
                status, reason = "error", f"replicate {plan.rep_id}: {rec.error}"
                break
            errors_ok.append(err)
    else:
        import os

        sub_str = str(Path(submission).resolve())
        lib_str = str(Path(target.library).resolve())
        data_str = str(Path(target.data_path).resolve())
        root_str = str(Path(__file__).resolve().parent.parent)
        old_pp = os.environ.get("PYTHONPATH")
        pp_parts = [p for p in (old_pp or "").split(os.pathsep) if p]
        if root_str not in pp_parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([root_str, *pp_parts])
        try:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                for start in range(0, len(plans), workers):
                    batch = plans[start : start + workers]
                    payloads = [
                        (target.name, lib_str, data_str, target.cost_weights, target.setup_wall_s,
                         target.constrained_names, sub_str, lane, p.rep_id, p.seed, p.stratum,
                         _budget_dict(p.budget), strict_sandbox)
                        for p in batch
                    ]
                    results = list(pool.map(_run_stan_replicate_proc, payloads))
                    failed = False
                    for plan, (rec, err) in zip(batch, results):
                        records.append(rec)
                        if rec.error is not None:
                            status, reason = "error", f"replicate {plan.rep_id}: {rec.error}"
                            failed = True
                            break
                        errors_ok.append(err)
                    if failed:
                        break
        finally:
            if old_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pp

    rep = TargetEvalReport(
        model=target.name, status=status, reason=reason, setup_wall_s=float(target.setup_wall_s),
        cost_weights=dict(target.cost_weights), functional_names=list(spec.names),
        replicate_errors=[[float(x) for x in e] for e in errors_ok],
        ref_mcse_sd=[float(x) for x in spec.ref_mcse_sd], disputed=[bool(x) for x in spec.disputed],
        below_reference_resolution=[], per_replicate=records, positive_sd=[bool(x) for x in (spec.sd > 0)],
        mode=mode, required=required, functional_digest=functional_digest(spec),
    )
    return finalize_target(rep)


# ---------------------------------------------------------------------------
# Paired comparison and replicate-block bootstrap
# ---------------------------------------------------------------------------

@dataclass
class PairedComparison:
    outcome: str  # one of OUTCOMES
    reason: str
    raw_speedup: float | None  # geometric mean over required models of ess_eff_per_cost ratios
    effective_speedup: float | None  # raw_speedup when passed, 0.0 on a floor violation or failure
    wall_speedup: float | None
    per_model_ratio: dict
    per_model_wall_ratio: dict
    floor_violated: bool
    class_floor: float
    ci_low: float | None
    ci_high: float | None
    n_boot: int
    promotes: bool  # passed, SBC+gate+baseline bound, raw_speedup >= PROMOTION_BAR and finite ci_low > 1.0
    baseline_outcome: str
    candidate_outcome: str
    sbc_ok: bool = False  # the candidate carries a passing SBC report bound to its source and panel
    per_model_ci: dict = field(default_factory=dict)  # {model: [ci_low, ci_high]} from paired bootstrap

    def to_dict(self) -> dict:
        from dataclasses import asdict

        return _json_safe(asdict(self))


def _plan_key(r: ReplicateRecord) -> tuple:
    return (int(r.rep_id), int(r.seed), r.stratum, tuple(sorted(r.requested_budget.items())))


def check_pairing(baseline: V2EvalReport, candidate: V2EvalReport) -> None:
    """ValueError unless both reports ran the same panel: version, seed, models, functional
    definitions, cost weights and per-replicate (rep, seed, stratum, budget).

    A model where either side failed may hold a prefix of the plans (the failing replicate ends
    it); every other model must hold the panel's full, unique replicate list on both sides."""
    if baseline.lane != candidate.lane:
        raise ValueError(f"reports come from different lanes ({baseline.lane} vs {candidate.lane}): a speed-up is "
                         "measured against the candidate's own lane")
    tb_, tc_ = report_tier(baseline), report_tier(candidate)
    if tb_ != tc_:
        raise ValueError(f"reports come from different capability tiers ({tb_} baseline vs {tc_} candidate): a "
                         "density-only submission is measured only against a density-only baseline "
                         "(start_density_only.py), a gradient one only against start.py")
    pb, pc = baseline.panel or {}, candidate.panel or {}
    if not pb or pb != pc:
        raise ValueError("reports come from different panels (panel spec, panel_version or panel_seed differ)")
    if baseline.panel_seed != candidate.panel_seed:
        raise ValueError("reports come from different panels (panel_seed)")
    if baseline.reps != candidate.reps or baseline.mode != candidate.mode:
        raise ValueError("reports differ in reps or mode")
    mb = [(t.model, t.required) for t in baseline.targets]
    mcand = [(t.model, t.required) for t in candidate.targets]
    if mb != mcand:
        raise ValueError(f"reports cover different models: {mb} vs {mcand}")
    panel_models = list(pb.get("required_models", [])) + list(pb.get("reported_models", []))
    if panel_models and [m for m, _ in mb] != [m for m in panel_models if m in dict(mb)]:
        raise ValueError("report models are not the panel's models")
    req = set(pb.get("required_models", []))
    if req and {m for m, r in mb if r} != req:
        raise ValueError("required models differ from the panel's")
    for tb, tc in zip(baseline.targets, candidate.targets):
        if tb.functional_names != tc.functional_names or tb.functional_digest != tc.functional_digest:
            raise ValueError(f"{tb.model}: functional definitions differ")
        if (tb.ref_mcse_sd != tc.ref_mcse_sd or tb.disputed != tc.disputed or tb.positive_sd != tc.positive_sd):
            raise ValueError(f"{tb.model}: reference MCSEs, dispute or positive-SD masks differ")
        if tb.cost_weights != tc.cost_weights:
            raise ValueError(f"{tb.model}: cost weights differ")
        kb = [_plan_key(r) for r in tb.per_replicate]
        kc = [_plan_key(r) for r in tc.per_replicate]
        for k in (kb, kc):
            if len({x[0] for x in k}) != len(k):
                raise ValueError(f"{tb.model}: a replicate id repeats")
        if tb.status == "error" or tc.status == "error":
            n = min(len(kb), len(kc))
            if kb[:n] != kc[:n]:
                raise ValueError(f"{tb.model}: per-replicate seeds/budgets/strata differ")
            continue
        if kb != kc:
            raise ValueError(f"{tb.model}: per-replicate seeds/budgets/strata differ")
        expected_reps = (int(pb["reported_reps"])
                         if (not tb.required and pb.get("reported_reps") is not None) else baseline.reps)
        if len(kb) != expected_reps or [x[0] for x in kb] != list(range(expected_reps)):
            raise ValueError(f"{tb.model}: replicates are not the panel's full list 0..{expected_reps - 1}")
        if len(tb.replicate_errors) != len(kb) or len(tc.replicate_errors) != len(kc):
            raise ValueError(f"{tb.model}: replicate errors do not cover every replicate")


def _ess_batch(e: np.ndarray, floor: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """ESS_eff for a batch of resampled error blocks e: (B, R, J) -> (B,)."""
    raw = np.mean(e * e, axis=1)
    capped = np.where(mask[None, :], np.maximum(raw, floor[None, :]), -np.inf)
    worst = np.max(capped, axis=1)
    with np.errstate(divide="ignore"):
        return np.where(worst > 0, 1.0 / worst, np.nan)


def _model_arrays(t: TargetEvalReport) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    e = np.asarray(t.replicate_errors, dtype=np.float64)
    mc = np.asarray(t.ref_mcse_sd, dtype=np.float64)
    pos = np.asarray(t.positive_sd, dtype=bool) if t.positive_sd else np.ones(mc.shape, dtype=bool)
    mask = pos & ~np.asarray(t.disputed, dtype=bool)
    costs = np.asarray([r.cost for r in t.ok_records()], dtype=np.float64)
    return e, 2.0 * mc * mc, mask, costs


def _stratified_boot_indices(rng: np.random.Generator, strata: list[str], n_boot: int, r: int) -> np.ndarray:
    """Stratified bootstrap indices (n_boot, r): resample within each stratum when >= 2 strata exist."""
    if len(strata) == r:
        groups: dict[str, list[int]] = {}
        for i, s in enumerate(strata):
            groups.setdefault(str(s), []).append(i)
        if len(groups) >= 2:
            parts = []
            for idx_list in groups.values():
                arr = np.asarray(idx_list, dtype=np.intp)
                parts.append(arr[rng.integers(0, arr.size, size=(n_boot, arr.size))])
            return np.concatenate(parts, axis=1)
    return rng.integers(0, r, size=(n_boot, r))


def bootstrap_model_ratios(pairs: list[tuple[TargetEvalReport, TargetEvalReport]], *, n_boot: int = N_BOOT,
                           seed: int = 0, paired: bool = True) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Stratified paired within-model replicate-block bootstrap.

    Returns (geomean_speedup[n_boot], {model: model_ratio[n_boot]}). Within each model and budget
    stratum, replicate indices are drawn with replacement and shared across baseline and candidate
    when `paired=True`, recomputing worst-functional ESS_eff, mean cost and the ratio."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xB0075]))
    logs = np.zeros(n_boot)
    per_model: dict[str, np.ndarray] = {}
    for tb, tc in pairs:
        eb, fb, mb, cb = _model_arrays(tb)
        ec, fc, mcand, cc = _model_arrays(tc)
        r = eb.shape[0]
        if r == 0 or ec.shape != eb.shape or cb.shape != (r,) or cc.shape != (r,):
            raise ValueError(f"{tb.model}: baseline and candidate replicate arrays do not match")
        strata = [rec.stratum for rec in tb.ok_records()]
        ib = _stratified_boot_indices(rng, strata, n_boot, r)
        ic = ib if paired else _stratified_boot_indices(rng, strata, n_boot, r)
        sb = _ess_batch(eb[ib], fb, mb) / np.mean(cb[ib], axis=1)
        sc = _ess_batch(ec[ic], fc, mcand) / np.mean(cc[ic], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = sc / sb
            per_model[tb.model] = ratio
            logs += np.log(ratio)
    return np.exp(logs / max(1, len(pairs))), per_model


def bootstrap_speedup(pairs: list[tuple[TargetEvalReport, TargetEvalReport]], *, n_boot: int = N_BOOT,
                      seed: int = 0, paired: bool = True) -> np.ndarray:
    """Bootstrap distribution of the geometric-mean ESS_eff-per-cost ratio."""
    dist, _ = bootstrap_model_ratios(pairs, n_boot=n_boot, seed=seed, paired=paired)
    return dist


def compare_paired_reports(baseline: V2EvalReport, candidate: V2EvalReport, *, n_boot: int = N_BOOT,
                           class_floor: float = CLASS_FLOOR, promotion_bar: float = PROMOTION_BAR,
                           boot_seed: int | None = None) -> PairedComparison:
    """Speed-up of `candidate` over `baseline` on the same panel (check_pairing first).

    r_m = cand.ess_eff_per_cost / base.ess_eff_per_cost per required model; raw_speedup is their
    geometric mean. Two-part class floor: a required model violates the floor when r_m < class_floor
    and its paired bootstrap 97.5% upper bound is below 1.0 (or when bootstrap is disabled).
    Promotion requires outcome == 'passed', bound SBC/gate/baseline, raw_speedup >= promotion_bar,
    and a finite unrounded 2.5th percentile ci_low > 1.0."""
    check_pairing(baseline, candidate)
    req = [(tb, tc) for tb, tc in zip(baseline.targets, candidate.targets) if tb.required]
    if not req:
        raise ValueError("no required models to compare")
    ratios, wall = {}, {}
    usable = True
    for tb, tc in req:
        if tb.ess_eff_per_cost and tc.ess_eff_per_cost is not None and tb.status != "error" and tc.status != "error":
            ratios[tb.model] = tc.ess_eff_per_cost / tb.ess_eff_per_cost
        else:
            ratios[tb.model] = None
            usable = False
        if tb.ess_eff_per_s and tc.ess_eff_per_s is not None:
            wall[tb.model] = tc.ess_eff_per_s / tb.ess_eff_per_s
        else:
            wall[tb.model] = None
    raw = wall_sp = ci_lo = ci_hi = None
    per_model_ci: dict[str, list[float] | None] = {}
    floor = False
    floor_bad: list[str] = []
    if usable:
        vals = list(ratios.values())
        raw = math.exp(sum(math.log(v) if v > 0 else -math.inf for v in vals) / len(vals)) if all(v > 0 for v in vals) else 0.0
        if all(v is not None and v > 0 for v in wall.values()):
            wall_sp = math.exp(sum(math.log(v) for v in wall.values()) / len(wall))
        if n_boot > 0:
            import zlib

            seed = boot_seed if boot_seed is not None else (int(baseline.panel_seed) ^ zlib.crc32(
                str((baseline.panel or {}).get("panel_version", "")).encode("utf-8")))
            dist, model_dists = bootstrap_model_ratios(req, n_boot=n_boot, seed=seed, paired=True)
            dist = dist[np.isfinite(dist)]
            if dist.size:
                ci_lo, ci_hi = float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))
            for m, md in model_dists.items():
                md = md[np.isfinite(md)]
                per_model_ci[m] = ([float(np.percentile(md, 2.5)), float(np.percentile(md, 97.5))]
                                   if md.size else None)
        for m, v in ratios.items():
            mci = per_model_ci.get(m)
            if v < class_floor and (mci is None or mci[1] < 1.0):
                floor_bad.append(m)
        floor = bool(floor_bad)
    cand_out = candidate.outcome
    if baseline.outcome == "invalid":
        outcome, reason, eff = "invalid", f"baseline invalid: {baseline.reason}", 0.0
    elif cand_out == "diagnostic_only":
        outcome, reason, eff = "diagnostic_only", "diagnostic mode: no promotion decision", None
    elif cand_out != "passed":
        outcome, reason, eff = cand_out, candidate.reason, 0.0
    elif not usable:
        outcome, reason, eff = "invalid", "a required model has no ESS_eff per cost", 0.0
    elif floor:
        outcome, reason, eff = "floor_violation", f"below the {class_floor}x class floor on {floor_bad}", 0.0
    else:
        outcome, reason, eff = "passed", "", raw
    sbc_ok = sbc_binds(candidate)
    gate_ok = lane_gate_binds(candidate)
    base_ok = baseline_is_lane_start(baseline, candidate=candidate)
    ci_ok = ci_lo is not None and math.isfinite(ci_lo) and ci_lo > 1.0
    if outcome == "passed" and not sbc_ok:
        reason = "no passing SBC report bound to this source and panel: not promotable"
    elif outcome == "passed" and not gate_ok:
        reason = f"no passing {candidate.lane} kernel gate for this source and panel: not promotable"
    elif outcome == "passed" and not base_ok:
        reason = (f"the baseline is not autoresearch/lanes/{baseline.lane}/{start_name(report_tier(candidate))}: "
                  "the speed-up is reported but not promotable")
    elif outcome == "passed" and raw is not None and raw >= promotion_bar and not ci_ok:
        reason = f"paired bootstrap 95% lower bound {ci_lo} is not above 1.0: not promotable"
    return PairedComparison(
        outcome=outcome, reason=reason, raw_speedup=raw, effective_speedup=eff, wall_speedup=wall_sp,
        per_model_ratio=ratios, per_model_wall_ratio=wall, floor_violated=floor, class_floor=class_floor,
        ci_low=ci_lo, ci_high=ci_hi, n_boot=int(n_boot),
        promotes=bool(outcome == "passed" and sbc_ok and gate_ok and base_ok and raw is not None
                      and raw >= promotion_bar and ci_ok),
        baseline_outcome=baseline.outcome, candidate_outcome=cand_out, sbc_ok=sbc_ok,
        per_model_ci=per_model_ci,
    )


def start_name(tier: str = "grad") -> str:
    """The starting-code file of a capability tier: start.py, or start_density_only.py."""
    if tier not in CAPABILITY_TIERS:
        raise ValueError(f"unknown capability tier {tier!r}")
    return "start_density_only.py" if tier == "density_only" else "start.py"


def baseline_is_lane_start(rep: V2EvalReport, candidate: V2EvalReport | None = None) -> bool:
    """True when `rep` scored the lane's own starting code of its capability tier, read by the
    verifier now: autoresearch/lanes/<lane>/start.py for a gradient report, start_density_only.py
    for a density-only one (report_tier). With `candidate`, the candidate's tier must also be the
    baseline's: the denominator of a promotable speed-up."""
    import hashlib

    from .models import ROOT

    tier = report_tier(rep)
    if candidate is not None and report_tier(candidate) != tier:
        return False
    try:
        sha = hashlib.sha256((ROOT / "autoresearch" / "lanes" / rep.lane / start_name(tier)).read_bytes()).hexdigest()
    except OSError:
        return False
    return bool(rep.source_sha256) and rep.source_sha256 == sha


def scored_evals_per_step(rep: V2EvalReport) -> list[int]:
    """The C2 evals_per_step values the scored replicates handed init_kernel."""
    vals = set()
    for t in rep.targets:
        for r in t.per_replicate:
            v = (r.diagnostics or {}).get("evals_per_step")
            if v is not None:
                vals.add(int(v))
    return sorted(vals)


def lane_gate_binds(rep: V2EvalReport) -> bool:
    """True when `rep`'s lane needs no kernel gate, or carries a passing one bound to it: the same
    source bytes, strict confinement, the default gate settings at the panel seed, every analytic
    family (v2_lanes.INVARIANCE_FAMILIES) for every evals_per_step value the scored replicates
    used, and each entry's own fresh-worker replay (10 random + 5 consecutive steps). The one entry
    that may carry no run is a `skipped` student_t whose recorded ladder makes pi^beta improper
    and equals the gaussian_illcond entry's ladder (v2_lanes.improper_student_t_skip_ok)."""
    if rep.lane not in KERNEL_GATED_LANES:
        return True
    from . import v2_lanes

    g = rep.lane_gate or {}
    if not (g.get("passed") is True and g.get("strict_sandbox") is True and rep.source_sha256
            and g.get("source_sha256") == rep.source_sha256):
        return False
    cfg = dict(g.get("config") or {})
    values = cfg.get("per_step_values") or []
    scored = scored_evals_per_step(rep)
    if not scored or not set(scored) <= set(values):
        return False
    if cfg != v2_lanes.gate_config(rep.panel_seed, values):
        return False
    want = {(f, v) for f in v2_lanes.INVARIANCE_FAMILIES for v in values}
    entries = g.get("targets") or []
    got = {(e.get("target"), e.get("evals_per_step")) for e in entries}
    if got != want or len(entries) != len(want):
        return False
    refs = {e.get("evals_per_step"): e for e in entries if e.get("target") == "gaussian_illcond"}
    for e in entries:
        if e.get("passed") is not True:
            return False
        if e.get("skipped") is True:
            ref = refs.get(e.get("evals_per_step"))
            if ref is None or ref.get("skipped") is True or not v2_lanes.improper_student_t_skip_ok(e, ref):
                return False
        elif not _replay_plan_ok(e.get("replay") or {}):
            return False
    return True


def _replay_plan_ok(r: dict) -> bool:
    """A passing replay of C2_REPLAY_RANDOM_STEPS distinct in-range steps and C2_REPLAY_WINDOW
    consecutive in-range steps, out of the `steps` the run recorded."""
    from . import v2_lanes

    n, rand, win = r.get("steps"), r.get("random_steps"), r.get("window")
    if r.get("passed") is not True or type(n) is not int or not isinstance(rand, list) or not isinstance(win, list):
        return False
    if not all(type(i) is int and 0 <= i < n for i in rand + win):
        return False
    return (len(set(rand)) == len(rand) == v2_lanes.C2_REPLAY_RANDOM_STEPS and len(win) == v2_lanes.C2_REPLAY_WINDOW
            and win == list(range(win[0], win[0] + len(win))))


def sbc_binds(rep: V2EvalReport) -> bool:
    """True when `rep` carries a completed, strictly confined, passing SBC report of the same
    source bytes, panel, expected families/quantities, test count, budget and alpha."""
    from . import v2_sbc

    s = rep.sbc or {}
    p = rep.panel or {}
    want_n = p.get("sbc_datasets_per_family")
    if not (s.get("passed") is True and s.get("failure") is None and s.get("strict_sandbox") is True
            and s.get("lane", "O") == rep.lane and rep.source_sha256 and s.get("source_sha256") == rep.source_sha256
            and s.get("panel_version") == p.get("panel_version") and s.get("panel_seed") == rep.panel_seed
            and isinstance(want_n, int) and want_n >= 2 and s.get("n_datasets_per_family") == want_n):
        return False
    expected_budget = p.get("sbc_budget") or _budget_dict(v2_sbc.SBC_BUDGET)
    expected_alpha = p.get("sbc_alpha", v2_sbc.SBC_ALPHA)
    if s.get("budget") != expected_budget or s.get("alpha") != expected_alpha:
        return False
    expected_fams = tuple(p.get("sbc_families") or v2_sbc.FAMILIES)
    fams = s.get("families")
    if not isinstance(fams, dict) or set(fams.keys()) != set(expected_fams):
        return False
    expected_tests = len(expected_fams) * len(v2_sbc.QUANTITIES) * 2
    if s.get("n_tests") != expected_tests:
        return False
    for fam in expected_fams:
        info = fams.get(fam) or {}
        if info.get("n_completed") != want_n:
            return False
        qs = info.get("quantities")
        if not isinstance(qs, dict) or set(qs.keys()) != set(v2_sbc.QUANTITIES):
            return False
    return True


# ---------------------------------------------------------------------------
# Diagnostic 4B/B bias-floor audit
# ---------------------------------------------------------------------------

@dataclass
class BiasFloorDiagnostic:
    """MSE at a ~4x budget over MSE at the base budget, on ONE functional j* and ONE target.

    Diagnostic only (Pass 2): it never rejects a candidate. Under Monte Carlo scaling the ratio is
    about 1 / cost_ratio; a biased method plateaus near 1. j* is the worst functional of the base
    run, so mse_base[j*] is biased upward by the selection and the ratio downward (lenient)."""

    model: str
    status: str  # consistent_with_mc_rate | plateau_suspect | inconclusive | error
    reason: str
    functional: str
    mse_base: float | None
    mse_high: float | None
    mse_ratio: float | None
    cost_base: float | None
    cost_high: float | None
    cost_ratio: float | None
    expected_mc_ratio: float | None
    rmse_high_sd: float | None
    estimated_floor_sd: float | None
    base: dict = field(default_factory=dict)
    high: dict = field(default_factory=dict)


def bias_floor_from_reports(base: TargetEvalReport, high: TargetEvalReport, *, plateau_ratio: float = 0.6,
                            min_rmse_sd: float = 0.05) -> BiasFloorDiagnostic:
    """The 4B/B numbers from two reports of the same target and functional list."""
    if base.functional_names != high.functional_names or base.model != high.model:
        raise ValueError("the two runs must be on the same target with the same functionals")
    out = BiasFloorDiagnostic(model=base.model, status="inconclusive", reason="", functional="", mse_base=None,
                              mse_high=None, mse_ratio=None, cost_base=base.mean_cost, cost_high=high.mean_cost,
                              cost_ratio=None, expected_mc_ratio=None, rmse_high_sd=None, estimated_floor_sd=None)
    if base.status == "error" or high.status == "error" or not base.replicate_errors or not high.replicate_errors:
        out.status, out.reason = "error", base.reason or high.reason or "no replicates"
        return out
    eb = np.asarray(base.replicate_errors)
    eh = np.asarray(high.replicate_errors)
    mask = np.asarray(base.positive_sd or [True] * eb.shape[1], dtype=bool) & ~np.asarray(base.disputed, dtype=bool)
    mse_b = np.mean(eb * eb, axis=0)
    mse_h = np.mean(eh * eh, axis=0)
    k = int(np.argmax(np.where(mask, mse_b, -np.inf)))
    out.functional = base.functional_names[k]
    out.mse_base, out.mse_high = float(mse_b[k]), float(mse_h[k])
    out.rmse_high_sd = math.sqrt(out.mse_high)
    if not (base.mean_cost and high.mean_cost):
        out.reason = "no cost"
        return out
    out.cost_ratio = high.mean_cost / base.mean_cost
    out.expected_mc_ratio = 1.0 / out.cost_ratio
    out.mse_ratio = out.mse_high / out.mse_base if out.mse_base > 0 else None
    if out.cost_ratio > 1.0:
        b2 = (out.cost_ratio * out.mse_high - out.mse_base) / (out.cost_ratio - 1.0)
        out.estimated_floor_sd = math.sqrt(max(0.0, b2))
    if out.mse_ratio is None or out.cost_ratio < 2.0:
        out.reason = f"realized cost ratio {out.cost_ratio:.2f} is too small to read a rate"
        return out
    if out.mse_ratio > plateau_ratio and out.rmse_high_sd > min_rmse_sd:
        out.status = "plateau_suspect"
        out.reason = (f"MSE ratio {out.mse_ratio:.2f} at cost ratio {out.cost_ratio:.2f} (MC rate ~{out.expected_mc_ratio:.2f}); "
                      f"RMSE at the high budget {out.rmse_high_sd:.3f} SD on {out.functional}")
    elif len(base.replicate_errors) < 3 or len(high.replicate_errors) < 3:
        out.status = "inconclusive"
        out.reason = (f"fewer than 3 replicates per budget (base={len(base.replicate_errors)}, "
                      f"high={len(high.replicate_errors)}); MSE ratio {out.mse_ratio:.2f} vs MC rate "
                      f"~{out.expected_mc_ratio:.2f}, high-budget RMSE {out.rmse_high_sd:.3f} SD on {out.functional}")
    elif out.rmse_high_sd > min_rmse_sd and out.mse_ratio > 1.5 * out.expected_mc_ratio:
        out.status = "inconclusive"
        out.reason = (f"MSE ratio {out.mse_ratio:.2f} exceeds 1.5x MC rate (~{out.expected_mc_ratio:.2f}) "
                      f"with high-budget RMSE {out.rmse_high_sd:.3f} SD on {out.functional}")
    else:
        out.status = "consistent_with_mc_rate"
    return out


def run_diagnostic_bias_floor(target: Any, submission: Path | str, base_budget: ApproxBudget,
                              high_budget: ApproxBudget, *, reps: int = 4, panel_seed: int = DEFAULT_PANEL_SEED,
                              strict_sandbox: bool = True, spec: FunctionalSpec | None = None) -> BiasFloorDiagnostic:
    """Run `reps` isolated replicates at each budget on the same target and compare one functional.

    The high-budget replicates use seeds independent of the base ones. Diagnostic only."""
    spec = spec or FunctionalSpec.from_reference(target.ref)
    base = evaluate_target_o(target, submission, base_budget, reps=reps, panel_seed=panel_seed,
                             strict_sandbox=strict_sandbox, spec=spec)
    high_seed = int(np.random.SeedSequence([int(panel_seed), 0x4B4B]).generate_state(1, np.uint64)[0])
    high = evaluate_target_o(target, submission, high_budget, reps=reps, panel_seed=high_seed,
                             strict_sandbox=strict_sandbox, spec=spec)
    out = bias_floor_from_reports(base, high)
    out.base = {"budget": _budget_dict(base_budget), "status": base.status, "mean_cost": base.mean_cost}
    out.high = {"budget": _budget_dict(high_budget), "status": high.status, "mean_cost": high.mean_cost}
    return out


@contextlib.contextmanager
def host_slot(job: str, *, enabled: bool = True):
    """The host FIFO evaluation lock (harness/queue.py), with a failure to take or release it
    (an unusable lock path, say) reported as a SetupError. Errors from the body pass unchanged."""
    from . import queue

    cm = queue.eval_slot(job, enabled=enabled)
    try:
        waited = cm.__enter__()
    except Exception as exc:
        raise SetupError(f"cannot take the host evaluation lock: {type(exc).__name__}: {exc}") from exc
    try:
        yield waited
    except BaseException:
        if not cm.__exit__(*sys.exc_info()):
            raise
    else:
        try:
            cm.__exit__(None, None, None)
        except Exception as exc:
            raise SetupError(f"cannot release the host evaluation lock: {type(exc).__name__}: {exc}") from exc


def evaluate_track_o(submission: Path | str, models: list[str] | tuple[str, ...] | None = DEFAULT_O_MODELS, *,
                     reps: int = 2, budget: ApproxBudget = DEFAULT_O_BUDGET,
                     panel_seed: int = DEFAULT_PANEL_SEED, strict_sandbox: bool = True,
                     build_dir: Path | None = None, fetch: bool = False, use_queue: bool = True,
                     job: str = "v2:eval-o", panel: Any = None, mode: str = "diagnostic",
                     sbc: bool = False, lane: str = "O") -> V2EvalReport:
    """Run a submission file of `lane` (O, C1, C2 or C3; harness/v2_lanes.py) on Stan models in
    confined workers, under the host lock. Every lane gets the same panel, functionals and SBC.

    With `panel` (v2_panel.PanelSpec) the models, replicate count, seeds and budgets come from the
    panel and `models`, `reps`, `budget` and `panel_seed` are ignored. `sbc=True` (panel only) also
    runs the data-dependent multi-family SBC (harness/v2_sbc.py).

    Every target is loaded and checked before the first candidate run, so a SetupError (missing
    data, reference, cost price, build or strict sandbox) never follows a candidate verdict."""
    try:
        sub = Path(submission).expanduser().resolve()
        found = sub.is_file()
    except (OSError, RuntimeError) as exc:
        raise SetupError(f"submission path unusable: {submission}: {exc}") from exc
    if not found:
        raise SetupError(f"submission file not found: {sub}")
    if mode not in ("diagnostic", "gated"):
        raise ValueError(f"mode must be 'diagnostic' or 'gated', got {mode!r}")
    from . import v2_lanes

    if lane not in v2_lanes.LANES:
        raise ValueError(f"unknown v2 lane {lane!r} (lanes: {', '.join(v2_lanes.LANES)})")
    if panel is not None:
        names = list(panel.models)
    else:
        if sbc:
            raise ValueError("SBC runs only with a panel")
        names = [m.strip() for m in (models or ()) if m.strip()]
    if not names:
        raise SetupError("no models selected")
    if mode == "gated" and (panel.reps if panel is not None else reps) < MIN_GATED_REPS:
        raise ValueError(f"gated mode needs at least {MIN_GATED_REPS} replicates")
    try:
        snap_dir = tempfile.TemporaryDirectory(prefix="apin-o-src-")
    except OSError as exc:
        raise SetupError(f"cannot create a snapshot directory: {exc}") from exc
    from . import v2_ipc

    with snap_dir as tmp:
        snap, digest = v2_ipc.snapshot_source(sub, Path(tmp))
        rep = _evaluate_track_o_snapshot(snap, names, reps=reps, budget=budget, panel_seed=panel_seed,
                                         strict_sandbox=strict_sandbox, build_dir=build_dir, fetch=fetch,
                                         use_queue=use_queue, job=f"{job}:{sub.name}", panel=panel, mode=mode,
                                         sbc=sbc, lane=lane)
    rep.submission, rep.source_sha256 = str(sub), digest
    return rep


def _evaluate_track_o_snapshot(sub: Path, names: list[str], *, reps: int, budget: ApproxBudget, panel_seed: int,
                               strict_sandbox: bool, build_dir: Path | None, fetch: bool, use_queue: bool,
                               job: str, panel: Any = None, mode: str = "diagnostic",
                               sbc: bool = False, lane: str = "O") -> V2EvalReport:
    from . import v2_ipc, v2_targets

    with host_slot(f"{job}:{','.join(names)}", enabled=use_queue):
        if strict_sandbox:
            v2_ipc.check_strict_sandbox_available()
        kw = {"fetch": fetch} if build_dir is None else {"fetch": fetch, "build_dir": Path(build_dir)}
        targets = [v2_targets.load_stan_target(n, **kw) for n in names]
        specs = []
        for t in targets:  # every functional list is built before the first candidate run
            try:
                specs.append(FunctionalSpec.from_reference(t.ref))
            except Exception as exc:
                raise SetupError(f"{t.name}: reference cannot define its functionals ({type(exc).__name__}: {exc})") from exc
        reports = []
        for t, sp in zip(targets, specs):
            if panel is not None:
                from .v2_panel import replicate_schedule

                is_req = t.name in panel.required_models
                plans = replicate_schedule(panel, t.name)
                rep_mode = mode if (is_req or len(plans) >= MIN_GATED_REPS) else "diagnostic"
                reports.append(evaluate_target_o(t, sub, plans=plans,
                                                 strict_sandbox=strict_sandbox, spec=sp, mode=rep_mode,
                                                 required=is_req, lane=lane))
            else:
                reports.append(evaluate_target_o(t, sub, budget, reps=reps, panel_seed=panel_seed,
                                                 strict_sandbox=strict_sandbox, spec=sp, mode=mode, lane=lane))
        sbc_report = None
        if sbc:
            from . import v2_sbc

            sbc_report = v2_sbc.run_sbc_panel(sub, panel, strict_sandbox=strict_sandbox, lane=lane)
        lane_gate = None
        if mode == "gated" and lane in KERNEL_GATED_LANES:
            from . import v2_lanes

            # Every evals_per_step value a scored replicate used, so the gate runs the kernel as scored.
            # (A required replicate that failed already makes the outcome invalid; the gate itself
            # records candidate failures as failed entries, never as exceptions.)
            scored = {int(r.diagnostics["evals_per_step"]) for t in reports for r in t.per_replicate
                      if (r.diagnostics or {}).get("evals_per_step") is not None}
            lane_gate = v2_lanes.check_c2_invariance(
                sub, seed=int(panel.panel_seed if panel is not None else panel_seed), strict_sandbox=strict_sandbox,
                per_step_values=sorted(scored | set(v2_lanes.INVARIANCE_PER_STEP)))
    requires = requires_from_records([r for t in reports for r in t.per_replicate])
    outcome, reason = panel_outcome(reports, mode, None if sbc_report is None else sbc_report.passed,
                                    None if lane_gate is None else bool(lane_gate.passed))
    if outcome == "kernel_failed" and lane_gate is not None:
        reason = f"C2 invariance gate: {lane_gate.reason}"
    if outcome == "sbc_failed" and sbc_report is not None:
        reason = f"SBC: {sbc_report.reason}"
    return V2EvalReport(
        outcome=outcome, submission=str(sub), panel_seed=int(panel.panel_seed if panel is not None else panel_seed),
        reps=int(panel.reps if panel is not None else reps), budget={} if panel is not None else _budget_dict(budget),
        targets=reports, reason=reason, mode=mode, panel=panel.to_dict() if panel is not None else None,
        sbc=sbc_report.to_dict() if sbc_report is not None else None, lane=lane,
        lane_gate=lane_gate.to_dict() if lane_gate is not None else None,
        requires=requires, capability_tier=capability_tier(requires, lane),
        **({"note": GATED_NOTE} if mode == "gated" else {}),
    )


def evaluate_lane_v2(lane: str, submission: Path | str, models: list[str] | tuple[str, ...] | None = DEFAULT_O_MODELS,
                     **kw: Any) -> V2EvalReport:
    """`evaluate_track_o` for any v2 lane: O, C1, C2 or C3, on the same panel, functionals and SBC."""
    kw.setdefault("job", f"v2:eval-{lane}")
    return evaluate_track_o(submission, models, lane=lane, **kw)


def _fmt(x: float | None, spec: str) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, spec)


def safe_text(value: Any, limit: int = 2000) -> str:
    """Candidate-derived text for a terminal report: one line, every control character escaped
    (newlines, carriage returns, ANSI escapes), so it cannot fake or hide a verdict line."""
    t = str(value)
    if len(t) > limit:
        t = t[:limit] + f"... [{len(t) - limit} chars clipped]"
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in t)


def lane_summary(d: dict) -> str:
    """One line of a component lane's parent observations for the text report."""
    parts = []
    for k in ("adapt_evals", "warmup_evals", "metric_kind", "eps", "n_sample", "n_steps", "sample_depth",
              "window_closed", "walkers", "aux_kind", "transform_calls"):
        if k in d:
            v = d[k]
            parts.append(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}")
    for k in ("pre_probes", "post_probes"):
        if isinstance(d.get(k), dict):
            p = d[k]
            parts.append(f"{k}={p.get('n_probes')} (full {sum((p.get('full_checks') or {}).values())})")
    if isinstance(d.get("replay"), dict):
        r = d["replay"]
        parts.append(f"replay={len(r.get('random_steps', []))} random + {len(r.get('window', []))}-step window "
                     f"ok ({r.get('wall_s', 0):.2f}s)")
    return " ".join(parts)


def format_track_o_report(rep: V2EvalReport, title: str = "apin v2 eval-o") -> str:
    lines = [f"[{title}] lane={rep.lane} outcome={rep.outcome} mode={rep.mode} submission={safe_text(rep.submission)} "
             f"sha256={rep.source_sha256[:16] or '?'}",
             f"  {rep.note}"]
    if rep.panel:
        lines.append(f"  panel={rep.panel.get('panel_version')} panel_seed={rep.panel_seed} reps={rep.reps} "
                     f"strata={[s['name'] for s in rep.panel.get('budget_strata', [])]} (budgets per replicate below)")
    else:
        lines.append(f"  panel_seed={rep.panel_seed} reps={rep.reps} requested budget per replicate: "
                     f"max_draws={rep.budget['max_draws']} max_evaluations={rep.budget['max_evaluations']} "
                     f"max_seconds={rep.budget['max_seconds']:g}")
    for t in rep.targets:
        lines.append(f"  {t.model}{'' if t.required else ' (reported)'}: status={t.status} setup={t.setup_wall_s:.2f}s "
                     f"functionals={t.n_functionals} disputed={t.n_disputed} r_grad={t.cost_weights.get('r_grad')} "
                     f"ess_eff={_fmt(t.ess_eff, '.1f')}{' (resolution-limited)' if t.resolution_limited else ''} "
                     f"ess_eff/cost={_fmt(t.ess_eff_per_cost, '.3g')} ess_eff/s={_fmt(t.ess_eff_per_s, '.3g')}")
        for r in t.per_replicate:
            b = r.requested_budget
            line = (f"    rep {r.rep_id} [{r.stratum}] seed={r.seed} budget=({b.get('max_draws')}, "
                    f"{b.get('max_evaluations')}, {_fmt(b.get('max_seconds'), '.1f')}s) draws={r.n_draws} "
                    f"density={r.density_evals} grad={r.gradient_evals} cost={_fmt(r.cost, '.1f')} "
                    f"candidate={_fmt(r.candidate_wall_s, '.2f')}s scoring={_fmt(r.scoring_wall_s, '.3f')}s "
                    f"overhead={_fmt(r.overhead_ratio, '.2f')}x max|err|={_fmt(r.max_abs_err_sd, '.4f')} SD "
                    f"worst={r.worst_functional or 'n/a'}")
            if r.error:
                line += f" ERROR {safe_text(r.error)}"
            lines.append(line)
            if r.diagnostics:
                lines.append(f"      {rep.lane}: {safe_text(lane_summary(r.diagnostics))}")
        if t.gate:
            g = t.gate
            lines.append(f"    gate: worst upper {_fmt(g.get('worst_upper'), '.4f')} on {g.get('worst_upper_functional')}, "
                         f"worst lower {_fmt(g.get('worst_lower'), '.4f')} on {g.get('worst_lower_functional')}, "
                         f"alpha_wrong={g.get('alpha_wrong'):.2e}")
        for s_name, d in t.per_stratum_diagnostics.items():
            lines.append(f"    stratum {s_name}: reps={d['n_reps']} max|mean err|={d['max_abs_mean_err_sd']:.4f} SD "
                         f"(signed {d['worst_signed_mean_err_sd']:+.4f}) on {d['worst_functional']}")
        if t.reason:
            lines.append(f"    reason: {safe_text(t.reason)}")
    if rep.sbc:
        lines.append(f"  sbc: passed={rep.sbc.get('passed')} {safe_text(rep.sbc.get('reason') or '')}")
    if rep.reason and rep.outcome not in ("passed", "diagnostic_only"):
        lines.append(f"  reason: {safe_text(rep.reason)}")
    return "\n".join(lines)
