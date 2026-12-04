"""Data-dependent multi-family Simulation-Based Calibration for Track O (Pass 2).

Each dataset is a fresh draw from a Bayesian model's joint prior: theta* ~ p(theta), y ~ p(y | theta*).
The submission approximates p(theta | y) in a confined worker (`v2_ipc.run_isolated_approximate`,
strict sandbox, parent-owned Counter, synthetic cost weights). If the approximation is the
posterior, the rank of q(theta*) among q(draws) is uniform for every test quantity q.

Five families, each with a randomized size and design per dataset:
  - CorrelatedLogisticSBC: logistic regression, dim in [4, 10], n_obs in [40, 100], correlated X.
  - HierarchicalFunnelSBC: centered hierarchical normal, (mu, log_tau, theta_1..J), J in [5, 10].
  - StudentTRegressionSBC: heavy-tailed Student-t regression, (beta_1..p, log_sigma), nu in [2.5, 5].
  - HighDimLogisticSBC: logistic regression, dim in [24, 40], n_obs in [2 dim, 4 dim], rho in [0.5, 0.9].
  - BimodalMixtureSBC: two-component location-mixture prior on theta_0 with weak data on it, so the
    posterior is an exact, moderately separated two-mode Gaussian mixture (dim in [3, 6]).

Test quantities (Modrak et al. 2023): `log_lik` = log p(y | theta) and `log_joint` = log p(theta, y)
depend on the data, so a method that ignores the data (draws from the prior) fails on them even
though its coordinate ranks are uniform. `radius`, `coord0`, `coord_mean` and `coord_var` are
dimension-invariant summaries of theta.

Ranks:
  - Unweighted draws are thinned to at most 128 evenly spaced draws (less autocorrelation).
  - Weighted draws (`log_weights` returned): Kish ESS = 1 / sum(w**2) after merging identical rows;
    under 16 the dataset is a candidate failure (collapsed weights). Otherwise systematic importance
    resampling (SIR, over a random order of the draws) to M = min(128, max(16, floor(kish_ess)))
    draws. The parent RNG for resampling and ties is not derived from the worker's seed.
  - Calibration status: resampled and MCMC draws are dependent, so the rank p-values are only
    approximately valid; the false-rejection rate is measured on the positive controls in
    docs/V2_CALIBRATION_REPORT.md (NUTS: unweighted, correlated; Laplace+IS: weighted).
  - Ties are randomized: r = #(q < q*) + uniform integer in [0, #(q == q*)], and
    u = (r + U) / (M + 1) with U ~ Uniform(0, 1), which is exactly Uniform(0, 1) under the null.
    (The plan text says Binomial(#ties, 0.5); a uniform position among the tied values is the
    exchangeable rank, so that is what is implemented.)
Uniformity per (family, quantity): Kolmogorov-Smirnov and a rank-mean z-test. All p-values
(families x quantities x 2 tests) are Holm-adjusted together at family-wise `alpha`.
"""

from __future__ import annotations

import math
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import gammaln
from scipy.stats import kstest, norm

from .real_gate import SetupError
from .v2_eval import SYNTHETIC_COST_WEIGHTS, ApproxBudget, _json_safe

QUANTITIES = ("log_lik", "log_joint", "radius", "coord0", "coord_mean", "coord_var")
DATA_DEPENDENT = ("log_lik", "log_joint")
MAX_RANK_DRAWS = 128
MIN_KISH_ESS = 16.0
SBC_ALPHA = 0.01
SBC_BUDGET = ApproxBudget(max_draws=400, max_evaluations=3000, max_seconds=60.0)
_LOG2PI = math.log(2.0 * math.pi)


def _correlated_design(rng: np.random.Generator, n: int, d: int, scale: float) -> np.ndarray:
    rho = float(rng.uniform(0.2, 0.8))
    idx = np.arange(d)
    chol = np.linalg.cholesky(rho ** np.abs(idx[:, None] - idx[None, :]))
    return (rng.standard_normal((n, d)) @ chol.T) * scale


class SBCTargetInstance:
    """One simulated posterior. The parent's Counter calls log_density / log_density_gradient /
    log_density_hessian_vector_product (unnormalized log posterior = log prior + log likelihood,
    both normalized densities). Each family implements the gradient and the Hessian-vector
    product analytically."""

    family = "base"

    def __init__(self, name: str, dim: int, theta_true: np.ndarray, design: dict):
        self.name = name
        self.dim = int(dim)
        self.theta_true = np.asarray(theta_true, dtype=np.float64)
        self.design = design

    def param_unc_num(self) -> int:
        return self.dim

    # Batched (N, d) -> (N,) and per-point gradient, implemented by each family.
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
        """(log density, H v) with H the Hessian of the log density at theta. Outside the support
        (or at an unusable point) it is (-inf, NaN); a non-finite v gives a NaN product."""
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
        """Every test quantity at each row of theta (N, d)."""
        x = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ll = self.log_likelihood(x)
            lj = ll + self.log_prior(x)
        return {"log_lik": ll, "log_joint": lj, "radius": np.sqrt(np.sum(x * x, axis=1)),
                "coord0": x[:, 0], "coord_mean": np.mean(x, axis=1), "coord_var": np.var(x, axis=1)}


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
        # H = -X^T diag(p (1 - p)) X - I
        p = 0.5 * (1.0 + np.tanh(0.5 * (self.X @ x)))
        return -(self.X.T @ (p * (1.0 - p) * (self.X @ v))) - v


class HierarchicalFunnelSBC(SBCTargetInstance):
    """Centered: theta = (mu, log_tau, theta_1..J); mu ~ N(0, 2^2), log_tau ~ N(0, 0.8^2),
    theta_j ~ N(mu, tau^2), y_j ~ N(theta_j, sigma_j^2) with known sigma_j ~ U(0.4, 1.2)."""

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
    """theta = (beta_1..p, log_sigma); beta ~ N(0, 1.5^2), log_sigma ~ N(0, 0.5^2),
    y_i = x_i beta + sigma * t_nu with known nu ~ U(2.5, 5) and correlated X."""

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
        return (-0.5 * np.sum((beta / self.BETA_SD) ** 2, axis=1) - p * (math.log(self.BETA_SD) + 0.5 * _LOG2PI)
                - 0.5 * (ls / self.LS_SD) ** 2 - math.log(self.LS_SD) - 0.5 * _LOG2PI)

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
        cross = -2.0 * a * ns2 * res / (d * d)  # d^2 lp / (d beta-direction d log_sigma), per row
        out = np.empty(self.dim)
        out[:-1] = (-(self.X.T @ (a * (d - 2.0 * res * res) / (d * d) * u)) - vb / self.BETA_SD ** 2
                    + (self.X.T @ cross) * vl)
        out[-1] = float(cross @ u) + (-2.0 * a * ns2 * float(np.sum(res * res / (d * d))) - 1.0 / self.LS_SD ** 2) * vl
        return out


class HighDimLogisticSBC(CorrelatedLogisticSBC):
    """Logistic regression in dim in [24, 40] with n_obs in [2 dim, 4 dim] and a strongly correlated
    design (rho in [0.5, 0.9]); beta ~ N(0, I). Where the data dominate the prior the posterior is
    correlated, so diagonal preconditioning, unadjusted integrators and particle methods whose
    spread shrinks with dimension (SVGD) are checked at a dimension the small families never reach."""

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
    """theta = (theta_0, beta_1..p), p in [2, 5]. Prior: theta_0 ~ 0.5 N(-a, 1) + 0.5 N(a, 1) with
    known a ~ U(1.8, 2.3), beta ~ N(0, I). Data: y_i = w z_i theta_0 + x_i beta + sigma eps_i with
    known sigma ~ U(0.6, 1.2), z_i ~ N(0, 1), correlated x_i, and w set so the data carry only
    kappa ~ U(0.05, 0.2) units of precision about theta_0. The posterior is an exact two-component
    Gaussian mixture (conjugate per component) whose modes sit about 2a / (1 + kappa) apart along
    theta_0 with a barrier of roughly 0.9 to 1.9 nats: a well-tuned sampler crosses it, while a
    single-mode method (Laplace, mean-field VI, an IS proposal at one mode) misses the other mode
    whenever it holds real mass, and the ranks of coord0 / radius show it."""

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


def simulate_instance(family: str, panel_version: str, panel_seed: int, index: int) -> SBCTargetInstance:
    """Dataset `index` of a family: a function of (panel_version, panel_seed, family, index) only."""
    ss = np.random.SeedSequence([int(panel_seed), zlib.crc32(panel_version.encode("utf-8")),
                                 zlib.crc32(family.encode("utf-8")), int(index), 0])
    return FAMILIES[family](np.random.default_rng(ss), f"{family}[{index}]")


def run_seed(family: str, panel_version: str, panel_seed: int, index: int) -> int:
    ss = np.random.SeedSequence([int(panel_seed), zlib.crc32(panel_version.encode("utf-8")),
                                 zlib.crc32(family.encode("utf-8")), int(index), 1])
    return int(ss.generate_state(1, np.uint64)[0])


def verifier_rng(family: str, panel_version: str, panel_seed: int, index: int) -> np.random.Generator:
    """The parent's stream for resampling and tie-breaking. It is not derived from the seed the
    worker receives, so a submission cannot predict which of its draws will be kept."""
    return np.random.default_rng(np.random.SeedSequence([int(panel_seed), zlib.crc32(panel_version.encode("utf-8")),
                                                         zlib.crc32(family.encode("utf-8")), int(index), 2]))


# ---------------------------------------------------------------------------
# Ranks
# ---------------------------------------------------------------------------

class CollapsedWeights(ValueError):
    """Importance weights too concentrated to rank (Kish ESS < MIN_KISH_ESS): a candidate failure."""


def kish_ess(weights: np.ndarray, draws: np.ndarray | None = None) -> float:
    """1 / sum(w**2) of the normalized weights. With `draws`, identical rows are merged first (their
    weights summed), so repeating one point does not count as many distinct draws."""
    w = np.asarray(weights, dtype=np.float64)
    if draws is not None:
        _, inv = np.unique(np.ascontiguousarray(draws), axis=0, return_inverse=True)
        w = np.bincount(inv.ravel(), weights=w)
    w = w / float(np.sum(w))
    return 1.0 / float(np.sum(w * w))


def systematic_resample(weights: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a systematic resample of size m (one uniform offset, m evenly spaced points).

    The draws are visited in a random order (parent RNG), so the result does not depend on the
    order the submission returned them in."""
    w = np.asarray(weights, dtype=np.float64)
    perm = rng.permutation(len(w))
    c = np.cumsum(w[perm] / np.sum(w))
    c[-1] = 1.0
    pts = (rng.uniform() + np.arange(m)) / m
    return perm[np.searchsorted(c, pts, side="right").clip(0, len(w) - 1)]


def rank_draws(draws: np.ndarray, weights: np.ndarray, weighted: bool, rng: np.random.Generator
               ) -> tuple[np.ndarray, dict]:
    """The draws to rank against: SIR-resampled (weighted) or thinned (unweighted)."""
    n = draws.shape[0]
    if weighted:
        ess = kish_ess(weights, draws)
        if not ess >= MIN_KISH_ESS:
            raise CollapsedWeights(f"importance weights collapsed: Kish ESS {ess:.1f} < {MIN_KISH_ESS:g}")
        m = int(min(MAX_RANK_DRAWS, max(16, math.floor(ess))))
        idx = systematic_resample(weights, m, rng)
        return draws[idx], {"kish_ess": ess, "m": m, "weighted": True}
    m = min(n, MAX_RANK_DRAWS)
    idx = np.unique(np.round(np.linspace(0, n - 1, m)).astype(int))
    return draws[idx], {"kish_ess": None, "m": int(idx.size), "weighted": False}


def randomized_rank(q: np.ndarray, q_true: float, rng: np.random.Generator) -> float:
    """u = (r + U) / (M + 1) with r uniform over the tied positions; Uniform(0, 1) under the null."""
    q = np.asarray(q, dtype=np.float64)
    m = q.shape[0]
    less = int(np.sum(q < q_true))
    ties = int(np.sum(q == q_true))
    r = less + int(rng.integers(0, ties + 1))
    return (r + float(rng.uniform())) / (m + 1)


def uniformity_pvalues(u: np.ndarray) -> dict:
    u = np.asarray(u, dtype=np.float64)
    n = u.size
    ks_p = float(kstest(u, "uniform").pvalue)
    z = (float(np.mean(u)) - 0.5) / math.sqrt(1.0 / (12.0 * n))
    return {"n": int(n), "ks_p": ks_p, "z": z, "z_p": float(2.0 * norm.sf(abs(z))), "mean_u": float(np.mean(u))}


def holm(pvalues: list[float], alpha: float) -> tuple[list[float], list[bool]]:
    """Holm step-down adjusted p-values and rejections at family-wise level alpha."""
    p = np.asarray(pvalues, dtype=np.float64)
    k = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(k)
    running = 0.0
    for i, o in enumerate(order):
        running = max(running, min(1.0, (k - i) * p[o]))
        adj[o] = running
    return adj.tolist(), (adj <= alpha).tolist()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

@dataclass
class SBCReport:
    passed: bool
    reason: str
    submission: str
    panel_version: str
    panel_seed: int
    alpha: float
    n_datasets_per_family: int
    budget: dict
    families: dict  # family -> {n_completed, dims, n_obs, mean_cost, wall_s, quantities: {q: stats}}
    n_tests: int = 0
    worst: dict = field(default_factory=dict)  # family, quantity, test, p, p_adj
    failure: dict | None = None  # the first dataset that failed: family, index, error
    source_sha256: str = ""  # of the snapshotted file every dataset ran
    strict_sandbox: bool = True
    lane: str = "O"  # every v2 lane (O, C1, C2, C3) runs the same families, datasets and tests
    total_cost: float = 0.0
    wall_s: float = 0.0

    def to_dict(self) -> dict:
        return _json_safe(asdict(self))


def run_sbc(submission: Path | str, *, panel_version: str = "v2-sbc-cal-1", panel_seed: int = 20261202,
            n_per_family: int = 12, families: tuple[str, ...] = tuple(FAMILIES), budget: ApproxBudget = SBC_BUDGET,
            alpha: float = SBC_ALPHA, strict_sandbox: bool = True, lane: str = "O") -> SBCReport:
    """Run the submission on `n_per_family` fresh datasets of each family, each in a confined worker.

    `lane` (O, C1, C2, C3; harness/v2_lanes.py) picks how one dataset is run; the datasets, seeds,
    budget and rank tests are the same for every lane.

    Snapshots the submission file once into a private temporary directory before running any dataset
    so `source_sha256` binds every dataset to the exact same source bytes. A candidate failure on
    any dataset (contract, budget, deadline, worker error, collapsed weights, or a swallowed
    BudgetExceeded caught by the sticky counter.exceeded check inside run_isolated_approximate)
    stops the run and fails SBC. A SetupError propagates (no verdict)."""
    import tempfile
    from . import v2_ipc

    from . import v2_lanes

    if lane not in v2_lanes.LANES:
        raise ValueError(f"unknown v2 lane {lane!r} (lanes: {', '.join(v2_lanes.LANES)})")
    if n_per_family < 2:
        raise ValueError("SBC needs at least 2 datasets per family")
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown SBC families {unknown}")
    sub = Path(submission).expanduser().resolve()
    if not sub.is_file():
        raise SetupError(f"submission file not found: {sub}")
    if strict_sandbox:
        v2_ipc.check_strict_sandbox_available()
    try:
        snap_dir = tempfile.TemporaryDirectory(prefix="apin-sbc-src-")
    except OSError as exc:
        raise SetupError(f"cannot create a snapshot directory: {exc}") from exc
    with snap_dir as tmp:
        snap, digest = v2_ipc.snapshot_source(sub, Path(tmp))
        return _run_sbc_snapshot(snap, str(sub), digest, panel_version=panel_version, panel_seed=panel_seed,
                                 n_per_family=n_per_family, families=families, budget=budget, alpha=alpha,
                                 strict_sandbox=strict_sandbox, lane=lane)


def _run_sbc_snapshot(snap: Path, display_sub: str, digest: str, *, panel_version: str, panel_seed: int,
                      n_per_family: int, families: tuple[str, ...], budget: ApproxBudget, alpha: float,
                      strict_sandbox: bool, lane: str = "O") -> SBCReport:
    from . import v2_lanes

    t_start = time.perf_counter()
    rep = SBCReport(passed=False, reason="", submission=display_sub, panel_version=panel_version,
                    panel_seed=int(panel_seed), alpha=float(alpha), n_datasets_per_family=int(n_per_family),
                    budget={"max_draws": budget.max_draws, "max_evaluations": budget.max_evaluations,
                            "max_seconds": budget.max_seconds}, families={}, source_sha256=digest,
                    strict_sandbox=bool(strict_sandbox), lane=lane)
    us: dict[str, dict[str, list[float]]] = {}
    for fam in families:
        info = {"n_completed": 0, "dims": [], "n_obs": [], "costs": [], "wall_s": 0.0, "kish_ess": [], "quantities": {}}
        rep.families[fam] = info
        us[fam] = {q: [] for q in QUANTITIES}
        for i in range(n_per_family):
            inst = simulate_instance(fam, panel_version, panel_seed, i)
            seed = run_seed(fam, panel_version, panel_seed, i)
            t0 = time.perf_counter()
            try:
                res = v2_lanes.run_lane(lane, inst, snap, budget, seed=seed, cost_weights=SYNTHETIC_COST_WEIGHTS,
                                        strict_sandbox=strict_sandbox)
                rng = verifier_rng(fam, panel_version, panel_seed, i)
                pool, meta = rank_draws(res.draws, res.weights, res.log_weights is not None, rng)
                q_draws = inst.quantities(pool)
                q_true = inst.quantities(inst.theta_true[None, :])
                for q in QUANTITIES:
                    if not (np.all(np.isfinite(q_draws[q])) and math.isfinite(float(q_true[q][0]))):
                        raise ValueError(f"test quantity {q} is non-finite on the returned draws")
                    us[fam][q].append(randomized_rank(q_draws[q], float(q_true[q][0]), rng))
            except SetupError:
                raise
            except Exception as exc:
                info["wall_s"] += time.perf_counter() - t0
                rep.failure = {"family": fam, "index": i, "error": f"{type(exc).__name__}: {exc}"}
                rep.reason = f"SBC dataset {fam}[{i}] failed: {type(exc).__name__}: {exc}"
                rep.wall_s = time.perf_counter() - t_start
                _finish_family(info)
                return rep
            info["wall_s"] += time.perf_counter() - t0
            info["n_completed"] += 1
            info["dims"].append(inst.dim)
            info["n_obs"].append(inst.design["n_obs"])
            info["costs"].append(float(res.cost))
            if meta["kish_ess"] is not None:
                info["kish_ess"].append(float(meta["kish_ess"]))
            rep.total_cost += float(res.cost)
        _finish_family(info)
    # Uniformity, Holm-adjusted over every (family, quantity, test).
    keys, ps = [], []
    for fam in families:
        for q in QUANTITIES:
            st = uniformity_pvalues(np.asarray(us[fam][q]))
            rep.families[fam]["quantities"][q] = st
            keys += [(fam, q, "ks"), (fam, q, "z")]
            ps += [st["ks_p"], st["z_p"]]
    adj, rej = holm(ps, alpha)
    rep.n_tests = len(ps)
    for (fam, q, test), pa in zip(keys, adj):
        rep.families[fam]["quantities"][q][f"{test}_p_adj"] = pa
    k = int(np.argmin(adj))
    rep.worst = {"family": keys[k][0], "quantity": keys[k][1], "test": keys[k][2], "p": ps[k], "p_adj": adj[k]}
    rep.passed = not any(rej)
    if not rep.passed:
        bad = [f"{f}/{q}/{t}" for (f, q, t), r in zip(keys, rej) if r]
        rep.reason = (f"rank uniformity rejected (Holm, family-wise alpha={alpha}) on {', '.join(bad[:6])}"
                      f"{' ...' if len(bad) > 6 else ''}; worst {rep.worst['family']}/{rep.worst['quantity']} "
                      f"{rep.worst['test']} p_adj={rep.worst['p_adj']:.3g}")
    rep.wall_s = time.perf_counter() - t_start
    return rep


def _finish_family(info: dict) -> None:
    costs = info.pop("costs")
    info["mean_cost"] = float(np.mean(costs)) if costs else None
    kish = info.pop("kish_ess")
    info["min_kish_ess"] = float(min(kish)) if kish else None


def run_sbc_panel(submission: Path | str, panel: Any, *, strict_sandbox: bool = True,
                  budget: ApproxBudget = SBC_BUDGET, lane: str = "O") -> SBCReport:
    """SBC with the panel's version, seed and datasets per family."""
    return run_sbc(submission, panel_version=panel.panel_version, panel_seed=panel.panel_seed,
                   n_per_family=panel.sbc_datasets_per_family, budget=budget, strict_sandbox=strict_sandbox,
                   lane=lane)
