"""Stan targets for Track O: one BridgeStan model, two density conventions, one named mapping.

    load_stan_target(name) -> StanTarget     SetupError on missing data, reference, cost or build

A StanTarget hands the parent Counter a sampling adapter (`sampling_target()`) whose only
methods are `param_unc_num()`, `log_density(theta, propto=False, jacobian=True)`,
`log_density_gradient(theta, propto=False, jacobian=True)` and
`log_density_hessian_vector_product(theta, v, propto=False, jacobian=True)`. BridgeStan's own default is
propto=True, so the adapter passes the flags explicitly; the Counter calls it with
propto=False, jacobian=True (harness/logdensity.py, Counter.log_density).

Scoring uses the other convention: `scoring_lp()` is BridgeStan log_density with propto=True,
jacobian=True on the benchmark model, which is CmdStan's lp__ and what the reference stores
(harness/reference.py, `LP_CONVENTION`).

`constrain_draws()` maps unconstrained draws to named constrained values with
param_names(include_tp=True, include_gq=False) and param_constrain(..., include_tp=True,
include_gq=False): the same flags on both calls, so the names and values line up.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import cost, models as models_mod, reference, stan_library
from .logdensity import ContractError
from .models import ROOT
from .real_gate import SetupError

DEFAULT_BUILD_DIR = ROOT / "build"


class StanSamplingTarget:
    """What the parent Counter sees: dimension, log density, gradient and Hessian-vector product."""

    __slots__ = ("_bs",)

    def __init__(self, bs_model: Any):
        self._bs = bs_model

    def param_unc_num(self) -> int:
        return int(self._bs.param_unc_num())

    def log_density(self, theta, propto: bool = False, jacobian: bool = True) -> float:
        return float(self._bs.log_density(np.asarray(theta, dtype=np.float64), propto=propto, jacobian=jacobian))

    def log_density_gradient(self, theta, propto: bool = False, jacobian: bool = True):
        lp, g = self._bs.log_density_gradient(np.asarray(theta, dtype=np.float64), propto=propto, jacobian=jacobian)
        return float(lp), np.asarray(g, dtype=np.float64)

    def log_density_hessian_vector_product(self, theta, v, propto: bool = False, jacobian: bool = True):
        lp, hv = self._bs.log_density_hessian_vector_product(np.asarray(theta, dtype=np.float64),
                                                             np.asarray(v, dtype=np.float64),
                                                             propto=propto, jacobian=jacobian)
        return float(lp), np.asarray(hv, dtype=np.float64)


@dataclass
class StanTarget:
    name: str
    model: models_mod.Model
    bs: Any  # bridgestan.StanModel
    ref: reference.Reference
    cost_weights: dict[str, float]
    library: Path
    setup_wall_s: float
    constrained_names: list[str] = field(default_factory=list)
    data_path: Path | None = None

    def clone(self) -> "StanTarget":
        """Fresh BridgeStan handle on the same compiled library (thread-safe per-replicate copy)."""
        import bridgestan

        dp = self.data_path if self.data_path is not None else self.model.data_file(fetch=False)
        bs = bridgestan.StanModel(str(self.library), str(dp), warn=False, capture_stan_prints=True)
        return StanTarget(name=self.name, model=self.model, bs=bs, ref=self.ref, cost_weights=self.cost_weights,
                          library=self.library, setup_wall_s=self.setup_wall_s,
                          constrained_names=self.constrained_names, data_path=dp)

    @property
    def dim(self) -> int:
        return int(self.bs.param_unc_num())

    def sampling_target(self) -> StanSamplingTarget:
        return StanSamplingTarget(self.bs)

    def scoring_lp(self, unconstrained: np.ndarray) -> np.ndarray:
        """lp__ in CmdStan's convention (propto=True, jacobian=True) at each draw; non-finite is a
        candidate error."""
        x = np.asarray(unconstrained, dtype=np.float64)
        out = np.empty(x.shape[0], dtype=np.float64)
        for i, row in enumerate(x):
            try:
                out[i] = float(self.bs.log_density(row, propto=True, jacobian=True))
            except (RuntimeError, ValueError, OverflowError) as exc:
                raise ContractError(f"draw {i}: lp__ cannot be evaluated ({exc})") from exc
        bad = np.flatnonzero(~np.isfinite(out))
        if bad.size:
            raise ContractError(f"draw {int(bad[0])} has non-finite lp__ (outside the target's support)")
        return out

    def constrain_draws(self, unconstrained: np.ndarray, names: list[str] | None = None) -> dict[str, np.ndarray]:
        """{name: (N,) constrained values} for `names` (default: every name the reference needs)."""
        want = list(names) if names is not None else list(self.ref.names) + list(self.ref.constants)
        index = {n: i for i, n in enumerate(self.constrained_names)}
        missing = [n for n in want if n not in index]
        if missing:
            raise SetupError(f"{self.name}: the model has no constrained values named {missing[:5]}")
        x = np.asarray(unconstrained, dtype=np.float64)
        cols = np.empty((x.shape[0], len(self.constrained_names)), dtype=np.float64)
        for i, row in enumerate(x):
            try:
                vals = np.asarray(self.bs.param_constrain(row, include_tp=True, include_gq=False), dtype=np.float64)
            except (RuntimeError, ValueError, OverflowError) as exc:
                raise ContractError(f"draw {i}: cannot be constrained ({exc})") from exc
            if vals.shape != (len(self.constrained_names),):
                raise SetupError(f"{self.name}: param_constrain returned {vals.shape}, "
                                 f"expected ({len(self.constrained_names)},)")
            if not np.all(np.isfinite(vals)):
                bad = self.constrained_names[int(np.flatnonzero(~np.isfinite(vals))[0])]
                raise ContractError(f"draw {i}: constrained value {bad} is non-finite")
            cols[i] = vals
        out = {n: cols[:, index[n]].copy() for n in want}
        for n, v in out.items():
            if not np.all(np.isfinite(v)):
                raise ContractError(f"constrained value {n} is non-finite at draw {int(np.flatnonzero(~np.isfinite(v))[0])}")
        return out


def load_stan_target(name: str, *, build_dir: Path = DEFAULT_BUILD_DIR, fetch: bool = False,
                     costs_path: Path = cost.COSTS_PATH) -> StanTarget:
    """Load, check and build one Stan target. Every failure here is a SetupError."""
    t0 = time.perf_counter()
    try:
        manifest = models_mod.load()
    except Exception as exc:
        raise SetupError(f"model manifest unreadable ({type(exc).__name__}: {exc})") from exc
    try:
        model = manifest[name]
    except KeyError as exc:
        raise SetupError(f"unknown model {name!r}; `apin list` shows the set") from exc
    try:
        data_path = model.data_file(fetch=fetch)
    except Exception as exc:
        raise SetupError(f"{name}: data file unavailable ({type(exc).__name__}: {exc})") from exc
    if not data_path.is_file():
        raise SetupError(f"{name}: data file missing at {data_path}")
    if model.data_sha256:  # a cached (or edited) data file must still be the pinned one
        import hashlib

        try:
            got = hashlib.sha256(data_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise SetupError(f"{name}: data file unreadable ({exc})") from exc
        if got != model.data_sha256:
            raise SetupError(f"{name}: data file {data_path} has SHA-256 {got[:16]}..., not the pinned "
                             f"{model.data_sha256[:16]}...; delete it and run `apin fetch-data`")
    if not reference.path(name).is_file():
        raise SetupError(f"{name}: no reference posterior at {reference.path(name)}")
    try:
        weights = cost.weights_for(name, path=costs_path)
        cost.compute_cost(0, 0, weights)
    except Exception as exc:
        raise SetupError(f"{name}: no usable Stan cost price ({type(exc).__name__}: {exc})") from exc
    try:
        ref = reference.load(name)
    except Exception as exc:
        raise SetupError(f"{name}: reference posterior unreadable ({type(exc).__name__}: {exc})") from exc
    if ref is None:
        raise SetupError(f"{name}: no reference posterior")
    try:
        from . import gate

        n_series = len(ref.series)
        from .v2_eval import check_halves_present, validate_reference

        check_halves_present(ref, name)
        validate_reference(ref)
        mean, sd, mcse = ref.targets()
        split = gate.disputed(ref)
        if mean.shape != (n_series, len(reference.FUNCTIONS)) or split.shape != mean.shape:
            raise ValueError(f"targets {mean.shape} / dispute mask {split.shape} do not match {n_series} series")
    except Exception as exc:
        raise SetupError(f"{name}: reference posterior is malformed ({type(exc).__name__}: {exc})") from exc
    try:
        import bridgestan

        lib = stan_library.library(model.stan_file, Path(build_dir))
        bs = bridgestan.StanModel(str(lib), str(data_path), warn=False, capture_stan_prints=True)
        constrained_names = list(bs.param_names(include_tp=True, include_gq=False))
    except Exception as exc:
        raise SetupError(f"{name} does not build or load here: {type(exc).__name__}: {exc}") from exc
    missing = [n for n in list(ref.names) + list(ref.constants) if n not in constrained_names]
    if missing:
        raise SetupError(f"{name}: the reference names {missing[:5]}, which the model does not output")
    return StanTarget(name=name, model=model, bs=bs, ref=ref, cost_weights=weights, library=lib,
                      setup_wall_s=time.perf_counter() - t0, constrained_names=constrained_names,
                      data_path=data_path)
