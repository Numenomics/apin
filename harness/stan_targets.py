"""BridgeStan target loader for apin v3: builds/loads one Stan model + validated reference."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import models as models_mod
from . import reference, stan_library
from .models import ROOT

DEFAULT_BUILD_DIR = ROOT / "build"


class SetupError(RuntimeError):
    """Host, model, data, or reference setup failure (never blamed on a candidate)."""


class ContractError(ValueError):
    """Candidate returned invalid draws or violated target support."""


class StanSamplingTarget:
    """Adapter exposing BridgeStan log_density, gradient, and Hessian-vector products."""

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
        lp, hv = self._bs.log_density_hessian_vector_product(
            np.asarray(theta, dtype=np.float64),
            np.asarray(v, dtype=np.float64),
            propto=propto,
            jacobian=jacobian,
        )
        return float(lp), np.asarray(hv, dtype=np.float64)


@dataclass
class StanTarget:
    name: str
    model: models_mod.Model
    bs: Any
    ref: reference.Reference
    library: Path
    setup_wall_s: float
    constrained_names: list[str] = field(default_factory=list)
    data_path: Path | None = None

    @property
    def dim(self) -> int:
        return int(self.bs.param_unc_num())

    def sampling_target(self) -> StanSamplingTarget:
        return StanSamplingTarget(self.bs)

    def scoring_lp(self, unconstrained: np.ndarray) -> np.ndarray:
        """lp__ in CmdStan's convention (propto=True, jacobian=True) at each draw."""
        x = np.asarray(unconstrained, dtype=np.float64)
        out = np.empty(x.shape[0], dtype=np.float64)
        for i, row in enumerate(x):
            try:
                out[i] = float(self.bs.log_density(row, propto=True, jacobian=True))
            except (RuntimeError, ValueError, OverflowError) as exc:
                raise ContractError(f"draw {i}: lp__ cannot be evaluated ({exc})") from exc
        bad = np.flatnonzero(~np.isfinite(out))
        if bad.size:
            raise ContractError(f"draw {int(bad[0])} has non-finite lp__ (outside target support)")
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
                raise SetupError(
                    f"{self.name}: param_constrain returned {vals.shape}, expected ({len(self.constrained_names)},)"
                )
            if not np.all(np.isfinite(vals)):
                bad = self.constrained_names[int(np.flatnonzero(~np.isfinite(vals))[0])]
                raise ContractError(f"draw {i}: constrained value {bad} is non-finite")
            cols[i] = vals
        out = {n: cols[:, index[n]].copy() for n in want}
        for n, v in out.items():
            if not np.all(np.isfinite(v)):
                raise ContractError(
                    f"constrained value {n} is non-finite at draw {int(np.flatnonzero(~np.isfinite(v))[0])}"
                )
        return out


def load_stan_target(
    name: str,
    *,
    build_dir: Path = DEFAULT_BUILD_DIR,
    fetch: bool = False,
) -> StanTarget:
    """Load, validate, and build one Stan target for v3 evaluation."""
    t0 = time.perf_counter()
    try:
        manifest = models_mod.load()
    except Exception as exc:
        raise SetupError(f"model manifest unreadable ({type(exc).__name__}: {exc})") from exc
    try:
        model = manifest[name]
    except KeyError as exc:
        raise SetupError(f"unknown model {name!r}; `apin list` shows available models") from exc
    try:
        data_path = model.data_file(fetch=fetch)
    except Exception as exc:
        raise SetupError(f"{name}: data file unavailable ({type(exc).__name__}: {exc})") from exc
    if not data_path.is_file():
        raise SetupError(f"{name}: data file missing at {data_path}")
    if model.data_sha256:
        try:
            got = hashlib.sha256(data_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise SetupError(f"{name}: data file unreadable ({exc})") from exc
        if got != model.data_sha256:
            raise SetupError(
                f"{name}: data file {data_path} has SHA-256 {got[:16]}..., not pinned "
                f"{model.data_sha256[:16]}...; delete it and run `apin fetch-data`"
            )
    if not reference.path(name).is_file():
        raise SetupError(f"{name}: no reference posterior at {reference.path(name)}")
    try:
        ref = reference.load(name)
    except Exception as exc:
        raise SetupError(f"{name}: reference posterior unreadable ({type(exc).__name__}: {exc})") from exc
    if ref is None:
        raise SetupError(f"{name}: no reference posterior")
    try:
        n_series = len(ref.series)
        reference.check_halves_present(ref, name)
        reference.validate_reference(ref)
        mean, _, _ = ref.targets()
        split = reference.disputed(ref)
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
    return StanTarget(
        name=name,
        model=model,
        bs=bs,
        ref=ref,
        library=lib,
        setup_wall_s=time.perf_counter() - t0,
        constrained_names=constrained_names,
        data_path=data_path,
    )
