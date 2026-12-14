"""Local Gaussian and small, standalone HMC posterior predictive baselines.

The sampler uses a fixed leapfrog count, not a no-U-turn stopping rule. Both
methods use the same transformed parameterizations and draw fresh response noise.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, softmax

from ._pfn_laws import ParticleLaw
from ._pfn_methods import ExactBayesOracle, ridge
from ._pfn_tasks import media_features


def _jacobian(fun, x):
    steps = 1e-5 * (1 + abs(x))
    return np.array([(fun(x + dx) - fun(x - dx)) / (2 * h) for dx, h in zip(np.diag(steps), steps)])


def _problem(r, d):
    """Return initial point, negative log density with gradient, and a path draw."""
    if r.model == "gp":
        # Gaussian whitening is exact for the declared fixed kernel.
        law = ExactBayesOracle().predict(r)
        return np.zeros(r.m), lambda z: (0.5 * z @ z, z), lambda z, rng: law.means[0] + law.factors[0] @ z

    if r.model == "linear":
        # Conditional Gaussian whitening factorizes the NIG posterior into
        # independent standard-normal coordinates and log variance.
        fit = ridge(d, r.y, r.w)
        unknown = d.noise is None
        x0 = np.zeros(len(d.mean) + unknown)
        q = fit.project(d.q)
        if unknown:
            x0[-1] = math.log(fit.b / fit.a)

        def value(z):
            if not unknown:
                return 0.5 * z @ z, z
            inv = fit.b * math.exp(-z[-1])
            return (0.5 * z[:-1] @ z[:-1] + fit.a * z[-1] + inv, np.r_[z[:-1], fit.a - inv])

        def path(z, rng):
            sd = math.exp(0.5 * z[-1]) if unknown else d.noise
            noise = 0 if r.latent else rng.normal(size=r.m) / np.sqrt(r.wq)
            return d.q @ fit.coef + sd * (q @ z[: len(d.mean)] + noise)

        return x0, value, path

    if r.model == "student":

        def value(z):
            e = d.x @ z - r.y
            a = r.w * e**2
            val = 0.5 * (z @ z + (r.nu + 1) * np.log1p(a / r.nu).sum())
            return val, z + d.x.T @ ((r.nu + 1) * r.w * e / (r.nu + a))

        def path(z, rng):
            return d.q @ z + rng.standard_t(r.nu, r.m) / np.sqrt(r.wq)

        return np.zeros(3), value, path

    if r.binary:

        def coef(z):
            return np.r_[z[:2], (z[2:-2].reshape(-1, 2) * np.exp(z[-2:])).ravel()]

        def value(z):
            b = coef(z)
            eta = d.x @ b
            tau = np.exp(z[-2:])
            val = (
                0.5 * (z[:-2] @ z[:-2] + (tau @ tau) / 0.7**2)
                - z[-2:].sum()
                + np.logaddexp(0, eta).sum()
                - r.y @ eta
            )
            g = d.x.T @ (expit(eta) - r.y)
            random = g[2:].reshape(-1, 2) * tau
            return val, np.r_[
                z[:-2] + np.r_[g[:2], random.ravel()],
                (tau / 0.7) ** 2 - 1 + (random * z[2:-2].reshape(-1, 2)).sum(axis=0),
            ]

        def path(z, rng):
            return rng.binomial(1, expit(d.q @ coef(z)))

        return np.zeros(len(d.mean) + 2), value, path

    if r.model == "positive_media":

        def decode(z):
            return np.r_[z[:4], np.exp(0.4 * z[4:6])], (
                expit(z[6:8]),
                np.exp(0.4 * z[8:10]),
                np.exp(0.3 * z[10:]),
            )

        def objective(z):
            b, warp = decode(z)
            e = (media_features(r.times, r.lags, *warp) @ b - r.y) / 0.4
            # Beta(2,2) prior and the logit Jacobian.
            return (
                0.5 * (e @ e + z @ z - z[6:8] @ z[6:8])
                + 2 * (np.logaddexp(0, z[6:8]) + np.logaddexp(0, -z[6:8])).sum()
            )

        def path(z, rng):
            b, warp = decode(z)
            q = media_features(r.query_times, r.query_lags, *warp)
            if r.latent:
                return (media_features(r.query_times, r.policy_lags, *warp) - q) @ b
            return q @ b + 0.4 * rng.normal(size=r.m)

        return np.zeros(12), lambda z: (objective(z), _jacobian(objective, z)), path

    if r.model != "simplex_ar":
        raise ValueError("unsupported likelihood")

    def decode(z):
        return np.r_[z[0], softmax(np.r_[z[1:4], 0.0])], 0.2 + 0.65 * expit(z[4])

    def objective(z):
        b, rho = decode(z)
        e = r.y - d.x @ b
        innov = np.r_[math.sqrt(1 - rho * rho) * e[0], e[1:] - rho * e[:-1]]
        # Stationary first residual, simplex and interval Jacobians.
        return (
            0.5 * (z[0] ** 2 + innov @ innov / 0.09 - math.log1p(-rho * rho))
            - np.log(b[1:]).sum()
            + np.logaddexp(0, z[4])
            + np.logaddexp(0, -z[4])
        )

    def path(z, rng):
        b, rho = decode(z)
        last = r.y[-1] - d.x[-1] @ b
        leads = (r.query_times - r.times[-1]).astype(int)
        e = rng.normal(scale=0.3, size=leads.max() + 1)
        e[0] = last
        for t in range(1, len(e)):
            e[t] += rho * e[t - 1]
        return d.q @ b + e[leads]

    return np.zeros(5), lambda z: (objective(z), _jacobian(objective, z)), path


def _mode(x, value):
    fit = minimize(value, x, jac=True, method="BFGS")
    if not fit.success and np.linalg.norm(fit.jac) > 1e-4:
        raise ArithmeticError(f"mode optimization failed: {fit.message}")
    h = _jacobian(lambda z: value(z)[1], fit.x)
    l = np.linalg.cholesky((h + h.T) / 2)
    return fit.x, solve_triangular(l.T, np.eye(len(x)))


class Laplace:
    method_id = "Laplace"

    def _sample(self, x, value, size, rng):
        mu, factor = _mode(x, value)
        return mu + rng.normal(size=(size, len(mu))) @ factor.T

    def predict(self, request, rng, size=512):
        r = request.canonical()
        self.divergences = self.accepted = 0
        if len(r.bank) == 1:
            model = np.zeros(size, dtype=int)
        else:
            logits = [math.log(d.weight) + ridge(d, r.y, r.w).evidence for d in r.bank]
            model = rng.choice(len(r.bank), size, p=softmax(logits))
        draws = np.empty((size, r.m))
        for h in np.unique(model):
            idx = np.flatnonzero(model == h)
            x, value, path = _problem(r, r.bank[h])
            for i, z in zip(idx, self._sample(x, value, len(idx), rng), strict=True):
                draws[i] = path(z, rng)
        return ParticleLaw(draws)


class NumPyHMC(Laplace):
    """Mode-preconditioned HMC. Each occupied discrete model gets its own warmup."""

    method_id = "NumPyHMC"

    def __init__(self, warmup=40, leapfrog=6):
        self.warmup, self.leapfrog = warmup, leapfrog

    def _sample(self, x, value, size, rng):
        mu, factor = _mode(x, value)

        def energy(q):
            v, grad = value(mu + factor @ q)
            return v, factor.T @ grad

        q = np.zeros_like(mu)
        eps = 0.18
        for i in range(size + self.warmup):
            p = rng.normal(size=len(q))
            prop = q.copy()
            v, g = energy(q)
            h = v + 0.5 * p @ p
            step = eps * rng.uniform(0.8, 1.2)
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    for _ in range(self.leapfrog):
                        p -= 0.5 * step * g
                        prop += step * p
                        v, g = energy(prop)
                        p -= 0.5 * step * g
                    delta = v + 0.5 * p @ p - h
            except (ArithmeticError, ValueError):
                delta = math.inf
            if not np.isfinite(delta) or abs(delta) > 1000:
                self.divergences += 1
                delta = math.inf
            prob = math.exp(min(0.0, -delta))
            if rng.random() < prob:
                q = prop
                self.accepted += int(i >= self.warmup)
            if i < self.warmup:
                eps = np.clip(eps * math.exp((prob - 0.8) / math.sqrt(i + 1)), 0.005, 0.6)
            else:
                yield mu + factor @ q
