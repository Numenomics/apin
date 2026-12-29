"""Misspecified Generalized-Bayes calibration benchmark (Paper 13).

Standard `apin` posterior targets are well-specified (`y ~ p(y | theta*)`). Under model
misspecification (heavy-tailed outliers, heteroscedasticity, or serial correlation),
standard Bayes (`eta = 1`) suffers catastrophic frequentist under-coverage (0-5% joint
coverage). This module evaluates generalized-Bayes calibration methods across fresh
misspecified datasets on:
  - 95% joint and marginal frequentist coverage calibration error `|cov - 0.95|`,
  - normalized credible-set volume / width efficiency (penalizing trivial infinite-width
    intervals that hit 100% coverage without information), and
  - open-ended unbounded log-precision score.
"""

from __future__ import annotations

import hashlib
import math
import secrets
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .open_ended import (
    DEFAULT_OPEN_ENDED_CONFIG,
    OpenEndedBenchmarkSummary,
    OpenEndedConfig,
    OpenEndedRunScore,
    aggregate_open_ended,
    score_open_ended_run,
)


@dataclass(frozen=True)
class GenBayesInput:
    """Method-visible dataset passed to generalized-Bayes methods (no ground-truth `theta_star`)."""

    regime_id: str
    X: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class MisspecifiedDataset:
    """One synthetic misspecified regression dataset with known pseudo-true parameter."""

    regime_id: str
    X: np.ndarray
    y: np.ndarray
    theta_star: np.ndarray

    def to_public_input(self) -> GenBayesInput:
        """Return a stripped copy hiding `theta_star` and isolating arrays from method mutation."""
        return GenBayesInput(
            regime_id=self.regime_id,
            X=self.X.copy(),
            y=self.y.copy(),
        )


@dataclass(frozen=True)
class GenBayesRegime:
    """Data-generating regime where the working Gaussian likelihood is misspecified."""

    regime_id: str
    dim: int
    n_obs: int
    description: str
    generate: Callable[[np.random.Generator], MisspecifiedDataset]
    weight: float = 1.0


@dataclass(frozen=True)
class GenBayesFit:
    """Calibrated posterior summary returned by a generalized-Bayes method on one dataset."""

    theta_mean: np.ndarray
    theta_cov: np.ndarray
    eta_hat: float
    wall_seconds: float = 0.0
    status: str = "ok"


@dataclass(frozen=True)
class GenBayesRegimeReport:
    method_id: str
    regime_id: str
    n_datasets: int
    marginal_coverage_95: float
    joint_coverage_95: float
    coverage_err: float
    mean_log_det_cov: float
    median_eta: float
    mean_wall_s: float


@dataclass(frozen=True)
class GenBayesScorecard:
    methods: tuple[str, ...]
    regimes: tuple[str, ...]
    reports: tuple[GenBayesRegimeReport, ...]
    open_ended: OpenEndedBenchmarkSummary


def make_outlier_t_regime(dim: int = 6, n_obs: int = 200) -> GenBayesRegime:
    """R1: heavy-tailed Student-t(df=2.5) + 10% 8-sigma outlier contamination."""

    def _gen(rng: np.random.Generator) -> MisspecifiedDataset:
        X = rng.standard_normal((n_obs, dim))
        theta_star = rng.normal(0.0, 1.0, size=dim)
        noise = rng.standard_t(df=2.5, size=n_obs) * 1.2
        outlier = rng.random(n_obs) < 0.10
        noise = np.where(outlier, noise + rng.choice([-1.0, 1.0], size=n_obs) * 8.0, noise)
        y = X @ theta_star + noise
        return MisspecifiedDataset("r1_heavy_outliers", X, y, theta_star)

    return GenBayesRegime(
        regime_id="r1_heavy_outliers",
        dim=dim,
        n_obs=n_obs,
        description="Working unit-variance Gaussian regression under t(2.5) + 10% 8-sigma outliers.",
        generate=_gen,
    )


def make_heteroscedastic_regime(dim: int = 6, n_obs: int = 200) -> GenBayesRegime:
    """R2: covariate-dependent variance sigma(x)^2 = 0.5 + 3.0 * x_0^2."""

    def _gen(rng: np.random.Generator) -> MisspecifiedDataset:
        X = rng.standard_normal((n_obs, dim))
        theta_star = rng.normal(0.0, 1.0, size=dim)
        sd = np.sqrt(0.5 + 3.0 * (X[:, 0] ** 2))
        y = X @ theta_star + rng.standard_normal(n_obs) * sd
        return MisspecifiedDataset("r2_heteroscedastic", X, y, theta_star)

    return GenBayesRegime(
        regime_id="r2_heteroscedastic",
        dim=dim,
        n_obs=n_obs,
        description="Working homoscedastic Gaussian regression under strong covariate-dependent variance.",
        generate=_gen,
    )


def make_ar1_correlated_regime(dim: int = 6, n_obs: int = 240, rho: float = 0.75) -> GenBayesRegime:
    """R3: AR(1) serially correlated errors (effective sample size collapses vs i.i.d. Bayes)."""

    def _gen(rng: np.random.Generator) -> MisspecifiedDataset:
        # Serially correlated covariates + AR(1) errors so sandwich inflation is substantial
        X = np.empty((n_obs, dim), dtype=np.float64)
        X[0] = rng.standard_normal(dim)
        innov_x = math.sqrt(1.0 - 0.6**2)
        for t in range(1, n_obs):
            X[t] = 0.6 * X[t - 1] + innov_x * rng.standard_normal(dim)
        e = np.empty(n_obs, dtype=np.float64)
        e[0] = rng.standard_normal()
        innov_e = math.sqrt(1.0 - rho**2)
        for t in range(1, n_obs):
            e[t] = rho * e[t - 1] + innov_e * rng.standard_normal()
        theta_star = rng.normal(0.0, 1.0, size=dim)
        y = X @ theta_star + 1.5 * e
        return MisspecifiedDataset("r3_ar1_correlated", X, y, theta_star)

    return GenBayesRegime(
        regime_id="r3_ar1_correlated",
        dim=dim,
        n_obs=n_obs,
        description="Working i.i.d. regression under AR(1) correlated covariates and residuals (rho=0.75).",
        generate=_gen,
    )


def build_genbayes_panel() -> tuple[GenBayesRegime, ...]:
    return (
        make_outlier_t_regime(),
        make_heteroscedastic_regime(),
        make_ar1_correlated_regime(),
    )


DEFAULT_GENBAYES_OPEN_ENDED_CONFIG = OpenEndedConfig(reference_budget_s=1.0)


def evaluate_genbayes_methods(
    regimes: Sequence[GenBayesRegime],
    methods: Sequence[tuple[str, Callable[[GenBayesInput, np.random.Generator], GenBayesFit]]],
    *,
    n_datasets: int = 24,
    seed: int | None = None,
    method_seed: int | None = None,
    open_ended_config: OpenEndedConfig = DEFAULT_GENBAYES_OPEN_ENDED_CONFIG,
) -> GenBayesScorecard:
    """Evaluate generalized-Bayes calibration methods across fresh misspecified datasets."""
    from scipy.stats import chi2

    # Always keep verifier data RNG completely decoupled from method RNGs: even when a fixed
    # reproducibility `seed` is passed for verifier data generation, method RNGs draw fresh
    # independent CSPRNG seeds unless `method_seed` is explicitly supplied separately.
    data_seed = int(seed) if seed is not None else secrets.randbits(128)
    if method_seed is None:
        method_seeds = [secrets.randbits(128) for _ in methods]
    else:
        method_seeds = [
            int.from_bytes(
                hashlib.sha256(f"apin:genbayes:method:{int(method_seed)}:{m_idx}".encode("utf-8")).digest()[:16],
                "little",
            )
            for m_idx in range(len(methods))
        ]
    data_rng = np.random.default_rng(data_seed)
    datasets_by_regime: dict[str, list[MisspecifiedDataset]] = {
        reg.regime_id: [reg.generate(data_rng) for _ in range(n_datasets)]
        for reg in regimes
    }

    reports: list[GenBayesRegimeReport] = []
    open_runs: list[OpenEndedRunScore] = []
    method_ids = tuple(m_id for m_id, _ in methods)

    for m_idx, (m_id, fn) in enumerate(methods):
        m_rng = np.random.default_rng(method_seeds[m_idx])
        for reg in regimes:
            dsets = datasets_by_regime[reg.regime_id]
            marg_hits: list[float] = []
            joint_hits: list[float] = []
            logdets: list[float] = []
            etas: list[float] = []
            walls: list[float] = []
            chi2_thr = float(chi2.ppf(0.95, df=reg.dim))
            n_ok = 0

            for ds in dsets:
                pub_in = ds.to_public_input()
                t0 = time.perf_counter()
                fit = fn(pub_in, m_rng)
                wall_s = time.perf_counter() - t0
                walls.append(float(wall_s))
                if fit.status != "ok":
                    continue
                mean = np.asarray(fit.theta_mean, dtype=np.float64)
                cov = np.asarray(fit.theta_cov, dtype=np.float64)
                if mean.shape != (reg.dim,) or cov.shape != (reg.dim, reg.dim):
                    continue
                if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))):
                    continue
                cov_sym = 0.5 * (cov + cov.T)
                eigvals = np.linalg.eigvalsh(cov_sym)
                if float(eigvals[0]) <= 1e-12:
                    continue
                n_ok += 1
                sd = np.sqrt(np.diag(cov_sym))
                diff = ds.theta_star - mean
                marg_hits.append(float(np.mean(np.abs(diff) <= 1.959963984540054 * sd)))
                maha2 = float(diff @ np.linalg.solve(cov_sym, diff))
                joint_hits.append(float(maha2 <= chi2_thr))
                logdets.append(float(np.sum(np.log(eigvals))))
                etas.append(float(fit.eta_hat))

            if n_ok == 0:
                marg_cov = joint_cov = 0.0
                cov_err = math.inf
                mean_ld = math.inf
                med_eta = float("nan")
                norm_err: float | None = None
            else:
                marg_cov = float(np.mean(marg_hits))
                joint_cov = float(np.mean(joint_hits))
                # Penalize both marginal and joint miscalibration equally; 0.05 tolerance = Standard
                cov_err = max(abs(marg_cov - 0.95), abs(joint_cov - 0.95))
                mean_ld = float(np.mean(logdets))
                med_eta = float(np.median(etas))
                # Also guard against trivial infinite-width intervals hitting 100% coverage
                width_penalty = max(0.0, (mean_ld / reg.dim) - 2.0)
                norm_err = (cov_err + 0.1 * width_penalty) / 0.05

            reports.append(
                GenBayesRegimeReport(
                    method_id=m_id,
                    regime_id=reg.regime_id,
                    n_datasets=n_datasets,
                    marginal_coverage_95=marg_cov,
                    joint_coverage_95=joint_cov,
                    coverage_err=cov_err,
                    mean_log_det_cov=mean_ld,
                    median_eta=med_eta,
                    mean_wall_s=float(np.mean(walls)) if walls else math.inf,
                )
            )
            open_runs.append(
                score_open_ended_run(
                    case_id=reg.regime_id,
                    method_id=m_id,
                    run_id=0,
                    status="ok" if n_ok == n_datasets else "invalid",
                    wall_seconds=float(np.mean(walls)) if walls else math.inf,
                    normalized_error=norm_err,
                    config=open_ended_config,
                )
            )

    oe = aggregate_open_ended(
        method_ids,
        {r.regime_id: r.weight for r in regimes},
        open_runs,
        config=open_ended_config,
    )
    return GenBayesScorecard(
        methods=method_ids,
        regimes=tuple(r.regime_id for r in regimes),
        reports=tuple(reports),
        open_ended=oe,
    )
