"""Generative-family Simulation-Based Calibration (SBC) validation for apin v3.

Per V3_SPEC Section 3.3.3:
- SBC runs as **generative-family validation** on fresh draws (theta*, y*) from actual
  generative models—explicitly separated from single-dataset pass gates, and never
  using invalid row-bootstraps on time-series or hierarchical models.
- Provides 5 generative families and Modrak data-dependent test quantities (`log_lik`,
  `log_joint`, plus parameter summaries).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.special import gammaln
from scipy.stats import kstest, norm

from .metrics import normalize_weights

QUANTITIES = ("log_lik", "log_joint", "radius", "coord0", "coord_mean", "coord_var")
DATA_DEPENDENT = ("log_lik", "log_joint")
MAX_RANK_DRAWS = 128
MIN_KISH_ESS = 16.0
SBC_ALPHA = 0.01
_LOG2PI = math.log(2.0 * math.pi)


def _correlated_design(rng: np.random.Generator, n: int, d: int, scale: float) -> np.ndarray:
    rho = float(rng.uniform(0.2, 0.8))
    idx = np.arange(d)
    chol = np.linalg.cholesky(rho ** np.abs(idx[:, None] - idx[None, :]))
    return (rng.standard_normal((n, d)) @ chol.T) * scale


class SBCTargetInstance:
    """One simulated generative posterior with exact log density, gradient, and HVP."""

    family = "base"

    def __init__(self, name: str, dim: int, theta_true: np.ndarray, design: dict):
        self.name = name
        self.dim = int(dim)
        self.theta_true = np.asarray(theta_true, dtype=np.float64)
        self.design = design

    def param_unc_num(self) -> int:
        return self.dim

    def log_likelihood(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _grad(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _hvp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _usable(self, x: np.ndarray) -> bool:
        return x.shape == (self.dim,) and bool(np.all(np.isfinite(x))) and float(np.max(np.abs(x))) < 1e6

    def log_density(self, theta, propto: bool = False, jacobian: bool = True) -> float:
        x = np.asarray(theta, dtype=np.float64)
        if not self._usable(x):
            return -math.inf
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            v = float(self.log_prior(x[None, :])[0] + self.log_likelihood(x[None, :])[0])
        return v if math.isfinite(v) else -math.inf

    def log_density_gradient(self, theta, propto: bool = False, jacobian: bool = True):
        x = np.asarray(theta, dtype=np.float64)
        lp = self.log_density(x)
        if not math.isfinite(lp):
            return -math.inf, np.full(self.dim, math.nan)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            g = self._grad(x)
        return lp, g

    def log_density_hessian_vector_product(self, theta, v, propto: bool = False, jacobian: bool = True):
        x = np.asarray(theta, dtype=np.float64)
        w = np.asarray(v, dtype=np.float64)
        lp = self.log_density(x)
        if not math.isfinite(lp):
            return -math.inf, np.full(self.dim, math.nan)
        if w.shape != (self.dim,) or not np.all(np.isfinite(w)):
            return lp, np.full(self.dim, math.nan)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            hv = np.asarray(self._hvp(x, w), dtype=np.float64)
        return lp, hv

    def quantities(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        x = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ll = self.log_likelihood(x)
            lj = ll + self.log_prior(x)
        return {
            "log_lik": ll,
            "log_joint": lj,
            "radius": np.sqrt(np.sum(x * x, axis=1)),
            "coord0": x[:, 0],
            "coord_mean": np.mean(x, axis=1),
            "coord_var": np.var(x, axis=1),
        }


class CorrelatedLogisticSBC(SBCTargetInstance):
    family = "correlated_logistic"

    def __init__(self, rng: np.random.Generator, name: str):
        d = int(rng.integers(4, 11))
        n = int(rng.integers(40, 101))
        self.X = _correlated_design(rng, n, d, 1.5 / math.sqrt(d))
        beta = rng.standard_normal(d)
        eta = self.X @ beta
        self.y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
        super().__init__(name, d, beta, {"dim": d, "n_obs": n})

    def log_likelihood(self, theta):
        eta = theta @ self.X.T
        return np.sum(self.y[None, :] * eta - np.logaddexp(0.0, eta), axis=1)

    def log_prior(self, theta):
        return -0.5 * np.sum(theta * theta, axis=1) - 0.5 * self.dim * _LOG2PI

    def _grad(self, x):
        p = 0.5 * (1.0 + np.tanh(0.5 * (self.X @ x)))
        return self.X.T @ (self.y - p) - x

    def _hvp(self, x, v):
        p = 0.5 * (1.0 + np.tanh(0.5 * (self.X @ x)))
        return -(self.X.T @ (p * (1.0 - p) * (self.X @ v))) - v


class HierarchicalFunnelSBC(SBCTargetInstance):
    family = "hierarchical_funnel"
    MU_SD, LT_SD = 2.0, 0.8

    def __init__(self, rng: np.random.Generator, name: str):
        j = int(rng.integers(5, 11))
        self.sigma = rng.uniform(0.4, 1.2, size=j)
        mu = rng.normal(0.0, self.MU_SD)
        lt = rng.normal(0.0, self.LT_SD)
        th = rng.normal(mu, math.exp(lt), size=j)
        self.y = rng.normal(th, self.sigma)
        super().__init__(name, j + 2, np.concatenate([[mu, lt], th]), {"dim": j + 2, "n_obs": j})

    def log_likelihood(self, theta):
        r = (self.y[None, :] - theta[:, 2:]) / self.sigma[None, :]
        return np.sum(-0.5 * r * r - np.log(self.sigma)[None, :], axis=1) - 0.5 * len(self.y) * _LOG2PI

    def log_prior(self, theta):
        mu, lt, th = theta[:, 0], theta[:, 1], theta[:, 2:]
        j = th.shape[1]
        out = -0.5 * (mu / self.MU_SD) ** 2 - math.log(self.MU_SD) - 0.5 * _LOG2PI
        out += -0.5 * (lt / self.LT_SD) ** 2 - math.log(self.LT_SD) - 0.5 * _LOG2PI
        z = (th - mu[:, None]) * np.exp(-lt)[:, None]
        out += np.sum(-0.5 * z * z, axis=1) - j * lt - 0.5 * j * _LOG2PI
        return out

    def _grad(self, x):
        mu, lt, th = x[0], x[1], x[2:]
        inv_t2 = math.exp(-2.0 * lt)
        dev = th - mu
        g = np.empty(self.dim)
        g[0] = -mu / self.MU_SD ** 2 + float(np.sum(dev)) * inv_t2
        g[1] = -lt / self.LT_SD ** 2 - len(th) + float(np.sum(dev * dev)) * inv_t2
        g[2:] = -dev * inv_t2 + (self.y - th) / self.sigma ** 2
        return g

    def _hvp(self, x, v):
        mu, lt, th = x[0], x[1], x[2:]
        vm, vl, vt = v[0], v[1], v[2:]
        c = math.exp(-2.0 * lt)
        dev = th - mu
        s1, s2, j = float(np.sum(dev)), float(np.sum(dev * dev)), len(th)
        out = np.empty(self.dim)
        out[0] = (-1.0 / self.MU_SD ** 2 - j * c) * vm - 2.0 * s1 * c * vl + c * float(np.sum(vt))
        out[1] = -2.0 * s1 * c * vm + (-1.0 / self.LT_SD ** 2 - 2.0 * s2 * c) * vl + 2.0 * c * float(dev @ vt)
        out[2:] = c * vm + 2.0 * c * dev * vl - (c + 1.0 / self.sigma ** 2) * vt
        return out


class StudentTRegressionSBC(SBCTargetInstance):
    family = "student_t_regression"
    BETA_SD, LS_SD = 1.5, 0.5

    def __init__(self, rng: np.random.Generator, name: str):
        p = int(rng.integers(2, 7))
        n = int(rng.integers(30, 81))
        self.nu = float(rng.uniform(2.5, 5.0))
        self.X = _correlated_design(rng, n, p, 1.0)
        beta = rng.normal(0.0, self.BETA_SD, size=p)
        ls = rng.normal(0.0, self.LS_SD)
        self.y = self.X @ beta + math.exp(ls) * rng.standard_t(self.nu, size=n)
        self._const = n * (gammaln(0.5 * (self.nu + 1)) - gammaln(0.5 * self.nu) - 0.5 * math.log(self.nu * math.pi))
        super().__init__(name, p + 1, np.concatenate([beta, [ls]]), {"dim": p + 1, "n_obs": n, "nu": self.nu})

    def log_likelihood(self, theta):
        beta, ls = theta[:, :-1], theta[:, -1]
        res = self.y[None, :] - beta @ self.X.T
        s2 = np.exp(2.0 * ls)[:, None]
        n = len(self.y)
        return self._const - n * ls - 0.5 * (self.nu + 1) * np.sum(np.log1p(res * res / (self.nu * s2)), axis=1)

    def log_prior(self, theta):
        beta, ls = theta[:, :-1], theta[:, -1]
        p = beta.shape[1]
        return (
            -0.5 * np.sum((beta / self.BETA_SD) ** 2, axis=1)
            - p * (math.log(self.BETA_SD) + 0.5 * _LOG2PI)
            - 0.5 * (ls / self.LS_SD) ** 2
            - math.log(self.LS_SD)
            - 0.5 * _LOG2PI
        )

    def _grad(self, x):
        beta, ls = x[:-1], x[-1]
        res = self.y - self.X @ beta
        s2 = math.exp(2.0 * ls)
        k = (self.nu + 1) / (self.nu * s2 + res * res)
        g = np.empty(self.dim)
        g[:-1] = self.X.T @ (k * res) - beta / self.BETA_SD ** 2
        g[-1] = -len(self.y) + float(np.sum(k * res * res)) - ls / self.LS_SD ** 2
        return g

    def _hvp(self, x, v):
        beta, ls = x[:-1], x[-1]
        vb, vl = v[:-1], v[-1]
        a = self.nu + 1.0
        res = self.y - self.X @ beta
        ns2 = self.nu * math.exp(2.0 * ls)
        d = ns2 + res * res
        u = self.X @ vb
        cross = -2.0 * a * ns2 * res / (d * d)
        out = np.empty(self.dim)
        out[:-1] = (
            -(self.X.T @ (a * (d - 2.0 * res * res) / (d * d) * u))
            - vb / self.BETA_SD ** 2
            + (self.X.T @ cross) * vl
        )
        out[-1] = float(cross @ u) + (-2.0 * a * ns2 * float(np.sum(res * res / (d * d))) - 1.0 / self.LS_SD ** 2) * vl
        return out


class HighDimLogisticSBC(CorrelatedLogisticSBC):
    family = "high_dim_logistic"

    def __init__(self, rng: np.random.Generator, name: str):
        d = int(rng.integers(24, 41))
        n = int(rng.integers(2 * d, 4 * d + 1))
        rho = float(rng.uniform(0.5, 0.9))
        idx = np.arange(d)
        chol = np.linalg.cholesky(rho ** np.abs(idx[:, None] - idx[None, :]))
        self.X = (rng.standard_normal((n, d)) @ chol.T) * (2.0 / math.sqrt(d))
        beta = rng.standard_normal(d)
        eta = self.X @ beta
        self.y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
        SBCTargetInstance.__init__(self, name, d, beta, {"dim": d, "n_obs": n, "rho": rho})


def _log_cosh(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - math.log(2.0)


class BimodalMixtureSBC(SBCTargetInstance):
    family = "bimodal_mixture"

    def __init__(self, rng: np.random.Generator, name: str):
        p = int(rng.integers(2, 6))
        n = int(rng.integers(20, 41))
        self.a = float(rng.uniform(1.8, 2.3))
        self.sigma = float(rng.uniform(0.6, 1.2))
        kappa = float(rng.uniform(0.05, 0.2))
        z = rng.standard_normal(n)
        z *= math.sqrt(kappa * self.sigma ** 2 / float(np.sum(z * z)))
        self.X = np.column_stack([z, _correlated_design(rng, n, p, 1.0)])
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        t0 = rng.normal(sign * self.a, 1.0)
        beta = rng.standard_normal(p)
        theta = np.concatenate([[t0], beta])
        self.y = self.X @ theta + self.sigma * rng.standard_normal(n)
        super().__init__(name, p + 1, theta, {"dim": p + 1, "n_obs": n, "a": self.a, "kappa": kappa})

    def log_likelihood(self, theta):
        r = (self.y[None, :] - theta @ self.X.T) / self.sigma
        n = len(self.y)
        return -0.5 * np.sum(r * r, axis=1) - n * (math.log(self.sigma) + 0.5 * _LOG2PI)

    def log_prior(self, theta):
        t0, beta = theta[:, 0], theta[:, 1:]
        lp0 = -0.5 * (t0 * t0 + self.a ** 2) + _log_cosh(self.a * t0) - 0.5 * _LOG2PI
        return lp0 - 0.5 * np.sum(beta * beta, axis=1) - 0.5 * beta.shape[1] * _LOG2PI

    def _grad(self, x):
        r = (self.y - self.X @ x) / self.sigma ** 2
        g = self.X.T @ r
        g[0] += -x[0] + self.a * math.tanh(self.a * x[0])
        g[1:] -= x[1:]
        return g

    def _hvp(self, x, v):
        out = -(self.X.T @ (self.X @ v)) / (self.sigma ** 2) - v
        t = math.tanh(self.a * float(x[0]))
        out[0] += (self.a * self.a) * (1.0 - t * t) * float(v[0])
        return out


FAMILIES: dict[str, type[SBCTargetInstance]] = {
    CorrelatedLogisticSBC.family: CorrelatedLogisticSBC,
    HierarchicalFunnelSBC.family: HierarchicalFunnelSBC,
    StudentTRegressionSBC.family: StudentTRegressionSBC,
    HighDimLogisticSBC.family: HighDimLogisticSBC,
    BimodalMixtureSBC.family: BimodalMixtureSBC,
}


SolverFn = Callable[
    [SBCTargetInstance, np.random.Generator],
    tuple[np.ndarray, np.ndarray | None],
]


@dataclass(frozen=True)
class SBCQuantityResult:
    family: str
    quantity: str
    is_data_dependent: bool
    n_datasets: int
    ks_stat: float
    ks_p: float
    z_stat: float
    z_p: float
    ks_p_holm: float
    z_p_holm: float
    passed: bool


@dataclass(frozen=True)
class SBCValidationReport:
    """Generative-family SBC validation report (separate from single-dataset S(b, r))."""

    method_id: str
    alpha: float
    families: tuple[str, ...]
    datasets_per_family: int
    n_failed_datasets: int
    results: tuple[SBCQuantityResult, ...]
    passed: bool
    is_generative_validation: bool = True
    notes: str = "Fresh (theta*, y*) generative draws; Modrak log_lik/log_joint + parameter summaries; Holm-adjusted."
    failures: tuple[str, ...] = field(default_factory=tuple)


def _rank_draws(
    draws: np.ndarray,
    log_weights: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Thin unweighted draws or SIR-resample weighted draws to <= MAX_RANK_DRAWS."""
    x = np.asarray(draws, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or not np.all(np.isfinite(x)):
        raise ValueError("draws must be a finite 2D array with >= 2 rows")
    n = x.shape[0]
    if log_weights is None:
        if n <= MAX_RANK_DRAWS:
            return x
        idx = np.linspace(0, n - 1, MAX_RANK_DRAWS, dtype=int)
        return x[idx]

    w = normalize_weights(n, log_weights)
    # Merge identical rows before computing Kish ESS (invariant to particle splitting).
    _, inv = np.unique(x, axis=0, return_inverse=True)
    merged_w = np.bincount(inv, weights=w)
    kish_ess = 1.0 / float(np.sum(merged_w * merged_w))
    if kish_ess < MIN_KISH_ESS:
        raise ValueError(f"collapsed importance weights: Kish ESS={kish_ess:.2f} < {MIN_KISH_ESS}")
    m = min(MAX_RANK_DRAWS, max(int(MIN_KISH_ESS), int(math.floor(kish_ess))))
    perm = rng.permutation(n)
    x_perm = x[perm]
    w_perm = w[perm]
    u = (rng.random() + np.arange(m)) / m
    cdf = np.cumsum(w_perm)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, u)
    return x_perm[idx]


def _randomized_uniform_rank(q_draws: np.ndarray, q_true: float, rng: np.random.Generator) -> float:
    m = len(q_draws)
    below = int(np.sum(q_draws < q_true))
    ties = int(np.sum(q_draws == q_true))
    r = below + (int(rng.integers(0, ties + 1)) if ties > 0 else 0)
    return (r + float(rng.random())) / (m + 1.0)


def _holm_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(v) for v in adj]


def run_generative_sbc(
    method_id: str,
    solver: SolverFn,
    *,
    families: Sequence[str] | None = None,
    datasets_per_family: int = 12,
    alpha: float = SBC_ALPHA,
    seed: int = 202604,
) -> SBCValidationReport:
    """Run fresh-data generative SBC validation across selected generative families."""
    family_map = dict(FAMILIES)
    chosen = tuple(families) if families is not None else tuple(family_map.keys())
    unknown = [f for f in chosen if f not in family_map]
    if unknown:
        raise ValueError(f"unknown SBC families: {unknown}; valid: {sorted(family_map)}")
    if datasets_per_family < 4:
        raise ValueError("datasets_per_family must be >= 4")

    data_rng = np.random.default_rng(seed)
    rank_rng = np.random.default_rng(seed + 1_000_003)

    ranks: dict[tuple[str, str], list[float]] = {
        (fam, q): [] for fam in chosen for q in QUANTITIES
    }
    failures: list[str] = []

    for fam in chosen:
        cls = family_map[fam]
        for k in range(datasets_per_family):
            target = cls(data_rng, f"{fam}_{k}")
            solver_rng = np.random.default_rng(int(data_rng.integers(0, 2**32 - 1)))
            try:
                draws, lw = solver(target, solver_rng)
                thinned = _rank_draws(draws, lw, rank_rng)
                q_draws = target.quantities(thinned)
                q_true = target.quantities(target.theta_true[None, :])
                for qname in QUANTITIES:
                    u = _randomized_uniform_rank(q_draws[qname], float(q_true[qname][0]), rank_rng)
                    ranks[(fam, qname)].append(u)
            except Exception as exc:
                failures.append(f"{fam}[{k}]: {type(exc).__name__}: {exc}")

    # Compute KS + rank-mean z-test per (family, quantity), then Holm-adjust all p-values together
    raw_entries: list[tuple[str, str, int, float, float, float, float]] = []
    all_pvals: list[float] = []
    for fam in chosen:
        for qname in QUANTITIES:
            us = np.asarray(ranks[(fam, qname)], dtype=np.float64)
            n = len(us)
            if n < 2:
                ks_stat, ks_p, z_stat, z_p = 1.0, 0.0, math.inf, 0.0
            else:
                ks_res = kstest(us, "uniform")
                ks_stat = float(ks_res.statistic)
                ks_p = float(ks_res.pvalue)
                # Under Uniform(0,1), mean=0.5, var=1/12
                z_stat = float((np.mean(us) - 0.5) / math.sqrt((1.0 / 12.0) / n))
                z_p = float(2.0 * norm.sf(abs(z_stat)))
            raw_entries.append((fam, qname, n, ks_stat, ks_p, z_stat, z_p))
            all_pvals.extend([ks_p, z_p])

    holm_pvals = _holm_adjust(all_pvals)
    results: list[SBCQuantityResult] = []
    for i, (fam, qname, n, ks_stat, ks_p, z_stat, z_p) in enumerate(raw_entries):
        ks_h = holm_pvals[2 * i]
        z_h = holm_pvals[2 * i + 1]
        passed_q = (ks_h >= alpha) and (z_h >= alpha) and (n == datasets_per_family)
        results.append(
            SBCQuantityResult(
                family=fam,
                quantity=qname,
                is_data_dependent=(qname in DATA_DEPENDENT),
                n_datasets=n,
                ks_stat=ks_stat,
                ks_p=ks_p,
                z_stat=z_stat,
                z_p=z_p,
                ks_p_holm=ks_h,
                z_p_holm=z_h,
                passed=passed_q,
            )
        )

    all_passed = (len(failures) == 0) and all(r.passed for r in results)
    return SBCValidationReport(
        method_id=method_id,
        alpha=alpha,
        families=chosen,
        datasets_per_family=datasets_per_family,
        n_failed_datasets=len(failures),
        results=tuple(results),
        passed=all_passed,
        failures=tuple(failures),
    )


__all__ = [
    "DATA_DEPENDENT",
    "QUANTITIES",
    "SBCQuantityResult",
    "SBCValidationReport",
    "run_generative_sbc",
]
