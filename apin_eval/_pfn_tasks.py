"""Versioned fixed-design simulation and independent observation-space references."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit

from ._pfn_laws import AnalyticLaw, elliptical_logpdf, frozen
from .split_registry import load_split_registry

TARGETS = tuple(
    e.target_id for e in load_split_registry().entries if e.source == "apin_eval/pfn_ppd.py"
)
DEV = tuple(t for t in TARGETS if load_split_registry().split_of(t) == "dev")


@dataclass(frozen=True)
class Design:
    x: np.ndarray
    q: np.ndarray
    mean: np.ndarray
    precision: np.ndarray  # diagonal, relative to variance
    a0: float = 2.0
    b0: float = 1.0
    noise: float | None = None
    weight: float = 1.0
    warp: tuple = ()
    delta: np.ndarray | None = None

    def __post_init__(self):
        for key in ("x", "q", "mean", "precision", "delta"):
            if getattr(self, key) is not None:
                object.__setattr__(self, key, frozen(getattr(self, key)))
        if (
            self.x.ndim != 2
            or self.q.ndim != 2
            or self.x.shape[1] != self.q.shape[1]
            or self.mean.shape != (self.x.shape[1],)
            or self.precision.shape != self.mean.shape
            or np.any(self.precision <= 0)
            or not min(self.a0, self.b0, self.weight) > 0
            or (self.noise is not None and not self.noise > 0)
            or (self.delta is not None and self.delta.shape != self.q.shape)
        ):
            raise ValueError("invalid design or prior")


@dataclass(frozen=True)
class PredictInput:
    """Visible fixed designs only. Lag windows travel with their request row."""

    bank: tuple[Design, ...]
    y: np.ndarray
    w: np.ndarray
    wq: np.ndarray
    groups: np.ndarray
    query_groups: np.ndarray
    times: np.ndarray
    query_times: np.ndarray
    event_ids: np.ndarray
    model: str = "linear"
    kernel: str = ""
    length_scale: float = 1.0
    nu: float | None = None
    spend: float | None = None
    lags: np.ndarray | None = None
    query_lags: np.ndarray | None = None
    policy_lags: np.ndarray | None = None
    latent: bool = False
    auto_discover: bool = False
    raw_columns: tuple[int, ...] | None = None  # subset before adding engineered features

    def __post_init__(self):
        for key in (
            "y",
            "w",
            "wq",
            "groups",
            "query_groups",
            "times",
            "query_times",
            "event_ids",
            "lags",
            "query_lags",
            "policy_lags",
        ):
            v = getattr(self, key)
            if v is not None:
                dtype = int if key in ("groups", "query_groups", "event_ids") else float
                object.__setattr__(self, key, frozen(v, dtype))
        if (
            not self.bank
            or not self.m
            or len(set(self.event_ids)) != self.m
            or any(
                v is not None and (v.ndim != 3 or len(v) != count)
                for v, count in (
                    (self.lags, self.n),
                    (self.query_lags, self.m),
                    (self.policy_lags, self.m),
                )
            )
            or any(d.x.shape[0] != self.n or d.q.shape[0] != self.m for d in self.bank)
            or any(x.shape != (self.n,) for x in (self.y, self.w, self.groups, self.times))
            or any(
                x.shape != (self.m,)
                for x in (self.wq, self.query_groups, self.query_times, self.event_ids)
            )
            or np.any(self.w <= 0)
            or np.any(self.wq <= 0)
            or not math.isclose(sum(d.weight for d in self.bank), 1.0)
        ):
            raise ValueError("inconsistent design, precision or duplicate event ID")
        if self.spend is not None and not (math.isfinite(self.spend) and self.spend > 0):
            raise ValueError("ROAS requires strictly positive incremental spend")

    @property
    def n(self):
        return len(self.y)

    @property
    def m(self):
        return len(self.wq)

    @property
    def binary(self):
        return self.model == "logistic"

    def take(self, queries=None, context=None):
        i = np.arange(self.n) if context is None else np.asarray(context, dtype=int)
        j = np.arange(self.m) if queries is None else np.asarray(queries, dtype=int)
        bank = tuple(
            replace(d, x=d.x[i], q=d.q[j], delta=None if d.delta is None else d.delta[j])
            for d in self.bank
        )
        return replace(
            self,
            bank=bank,
            y=self.y[i],
            w=self.w[i],
            wq=self.wq[j],
            groups=self.groups[i],
            query_groups=self.query_groups[j],
            times=self.times[i],
            query_times=self.query_times[j],
            event_ids=self.event_ids[j],
            lags=None if self.lags is None else self.lags[i],
            query_lags=None if self.query_lags is None else self.query_lags[j],
            policy_lags=None if self.policy_lags is None else self.policy_lags[j],
        )

    def canonical(self):
        # Reordering storage must leave every solve, including the gate, unchanged.
        # A tie in the first design must not leave the order of other visible rows arbitrary.
        ties = [column for d in self.bank[1:] for column in d.x.T]
        if self.lags is not None and self.n:
            ties.extend(self.lags.reshape(self.n, -1).T)
        order = np.lexsort((*ties, self.y, self.w, *self.bank[0].x.T, self.groups, self.times))
        return self.take(context=order)

    def contrast(self):
        if self.spend is None or any(d.delta is None for d in self.bank):
            raise ValueError("no paired media scenario")
        return replace(self, bank=tuple(replace(d, q=d.delta) for d in self.bank), latent=True)


@dataclass(frozen=True)
class HiddenTruth:
    family: str
    outcomes: np.ndarray
    observed: np.ndarray | None = None
    difference: np.ndarray | None = None
    spend: float | None = None
    latent: bool = False

    @property
    def decision(self):
        if self.observed is not None:
            return -np.ones(len(self.outcomes)), float(self.observed.sum())
        if self.latent and (self.spend is not None or self.difference is not None):
            if self.spend is None or not self.spend > 0:
                raise ValueError("invalid ROAS denominator")
            return np.ones(len(self.outcomes)) / self.spend, 0.0
        return None

    def contrast(self):
        if self.difference is None:
            raise ValueError("missing paired response")
        return replace(self, outcomes=self.difference, latent=True)


def kernel(x, y, kind, length):
    distance = np.abs(x[:, None] - y) / length
    if kind == "rbf":
        return np.exp(-0.5 * distance**2)
    if kind == "matern32":
        r = math.sqrt(3) * distance
        return (1 + r) * np.exp(-r)
    raise ValueError("unknown GP kernel")


def media_features(t, windows, decay, half, slope=1.0):
    """Nine entries per channel, current week first. No convolution over queries."""
    power = np.asarray(decay)[:, None] ** np.arange(9)
    adstock = np.sum(windows * power, axis=2) / power.sum(axis=1)
    with np.errstate(divide="ignore"):
        hill = expit(slope * (np.log(adstock) - np.log(half)))
    angle = 2 * np.pi * t / 52
    return np.column_stack((np.ones(len(t)), t / 52, np.sin(angle), np.cos(angle), hill))


def _media(t, n, rng, grid):
    dates = np.arange(-8, len(t))
    x = np.exp(
        0.3 * np.sin(2 * np.pi * dates[:, None] / 52) + 0.4 * rng.normal(size=(len(dates), 2))
    )
    policy = x.copy()
    policy[n + 8 : n + 12, 0] *= 1.2
    windows = np.lib.stride_tricks.sliding_window_view(x, 9, axis=0)[:, :, ::-1]
    alt = np.lib.stride_tricks.sliding_window_view(policy, 9, axis=0)[n:, :, ::-1]
    warps = list(product((0.25, 0.75), (0.6, 1.4), repeat=2)) if grid else [(0.5, 1.0, 0.5, 1.0)]
    bank = []
    for warp in warps:

        def features(dates, lags, warp=warp):
            return media_features(dates, lags, warp[::2], warp[1::2])

        f = features(t, windows)
        delta = features(t[n:], alt) - f[n:]
        noise = None if grid else 0.4
        bank.append(
            Design(
                f[:n],
                f[n:],
                [0, 0, 0, 0, 1, 1],
                np.ones(6) if grid else np.full(6, 0.16),
                3,
                0.5,
                noise,
                1 / len(warps),
                warp,
                delta,
            )
        )
    return bank, {
        "lags": windows[:n],
        "query_lags": windows[n:],
        "policy_lags": alt,
        "spend": float((policy - x).sum()),
        "model": "linear" if grid else "positive_media",
    }


def _layout(family, rng, options):
    n, m = options.get("n", 16), options.get("m", 4)
    extra = {}
    if family == "pfn_nig_v1":
        p = options.get("p", 3)
        x = rng.normal(size=(n + m, p))
        if options.get("collinear") and p > 1:
            x[:, -1] = x[:, 0]
        if m > 1:
            x[n + 1] = -x[n]
        if m > 2:
            x[n + 2] = x[n]
        if m > 3:
            x[n + 3] *= 4
        f = np.column_stack((np.ones(n + m), x))
        sd = options.get("known_noise_sd")
        bank = [Design(f[:n], f[n:], np.zeros(p + 1), np.ones(p + 1), noise=sd)]
        extra.update(raw_columns=tuple(range(1, p + 1)))
    elif family == "pfn_bma_v1":
        extra.update(raw_columns=(1,))
        m = 4
        x = np.r_[rng.uniform(-0.2, 0.2, n), -2.0, -1.5, 1.5, 2.0]
        bank = []
        for sign in (-1, 1):
            f = np.column_stack((np.ones(n + m), x, sign * x * x))
            bank.append(
                Design(f[:n], f[n:], [0, 0, 1], [1, 1, 25], 3, 0.5, weight=0.5, warp=(sign,))
            )
    elif family == "pfn_gp_v1":
        n = options.get("n", 32)
        kind = options.get("kernel", "rbf")
        length = options.get("length_scale", 0.3)
        sites = rng.uniform(-2, 2, n + m)
        if m > 1:
            sites[n + 1] = sites[n]
        if options.get("extrapolate"):
            sites[-1] = 3.0
        # Fixed inducing features are visible to the approximate solvers.
        knots = np.linspace(-2, 2, 8)
        chol = np.linalg.cholesky(kernel(knots, knots, kind, length))
        f = np.linalg.solve(chol, kernel(knots, sites, kind, length)).T
        bank = [Design(f[:n], f[n:], np.zeros(8), np.full(8, 0.01), noise=0.1)]
        extra.update(
            times=sites[:n], query_times=sites[n:], model="gp", kernel=kind, length_scale=length
        )
    elif family in ("pfn_pool_v1", "pfn_glmm_v1"):
        g = options.get("groups", 6)
        if g < 3:
            raise ValueError("need sparse and dense groups")
        while True:
            sizes = rng.choice([1, 2, 8, 24], size=g)
            sparse, dense = np.flatnonzero(sizes <= 2), np.flatnonzero(sizes >= 8)
            if len(sparse) >= 2 and len(dense):
                break
        ids = rng.permutation(g + 2)
        groups = np.repeat(ids[:g], sizes)
        query = np.repeat(ids[[*sparse[:2], dense[0], g, g + 1]], 2)
        n, m = len(groups), len(query)
        x = np.column_stack((np.ones(n + m), rng.normal(size=n + m)))
        z = np.eye(g + 2)[np.r_[groups, query]]
        f = np.column_stack((x, (x[:, None, :] * z[:, :, None]).reshape(n + m, -1)))
        logistic = family == "pfn_glmm_v1"
        sd = 1.0 if logistic else 0.5
        tau = [0.7, 0.7] if logistic else [0.6, 0.3]
        prec = (sd / np.r_[1.0, 1.0, np.tile(tau, g + 2)]) ** 2
        bank = [Design(f[:n], f[n:], np.zeros(f.shape[1]), prec, noise=sd)]
        extra.update(groups=groups, query_groups=query, model="logistic" if logistic else "linear")
    elif family in ("pfn_mmm_grid_v1", "pfn_mmm_v1"):
        n, m = 104, 12
        bank, extra = _media(np.arange(n + m), n, rng, family == "pfn_mmm_grid_v1")
    elif family in ("pfn_its_v1", "pfn_synth_v1"):
        n, m = 64, options.get("m", 12)
        t = np.arange(1, n + m + 1)
        z = rng.normal(size=(n + m, 4))
        for i in range(1, n + m):
            z[i] += 0.6 * z[i - 1]
        its = family == "pfn_its_v1"
        sd = 0.4 if its else 0.3
        f = (
            np.column_stack(
                (np.ones(n + m), t / n, np.sin(np.pi * t / 6), np.cos(np.pi * t / 6), z)
            )
            if its
            else np.column_stack((np.ones(n + m), z))
        )
        bank = [Design(f[:n], f[n:], np.zeros(f.shape[1]), np.full(f.shape[1], sd**2), noise=sd)]
        extra.update(
            model="linear" if its else "simplex_ar",
            raw_columns=(1, 4, 5, 6, 7) if its else (1, 2, 3, 4),
        )
    elif family == "pfn_robust_v1":
        x = rng.uniform(-2, 2, n + m)
        if m > 1:
            x[-1] = x[-2] + 1e-6
        f = np.column_stack((np.ones(n + m), x, np.sin(2 * x)))
        bank = [Design(f[:n], f[n:], np.zeros(3), np.ones(3), noise=1.0)]
        nu = options.get("nu", 3.0)
        if nu not in (1.5, 2.2, 3.0, 5.0):
            raise ValueError("undeclared Student tail power")
        extra.update(model="student", nu=nu, raw_columns=(1,))
    else:
        raise KeyError(family)
    w = np.ones(n + m)
    if family == "pfn_nig_v1" and options.get("weighted"):
        w = rng.choice([0.25, 1.0, 4.0], n + m)
    if family == "pfn_robust_v1":
        w = (0.2 + 0.3 * np.abs(x)) ** -2
    fields = {
        "groups": np.zeros(n),
        "query_groups": np.zeros(m),
        "times": np.arange(n),
        "query_times": np.arange(n, n + m),
    }
    return PredictInput(
        tuple(bank), np.zeros(n), w[:n], w[n:], event_ids=np.arange(m), **(fields | extra)
    )


def simulate(r, latent_rng, noise_rng):
    """Draw a whole task prior to splitting. Never reads the context responses."""
    n, m = r.n, r.m
    d = r.bank[latent_rng.choice(len(r.bank), p=[d.weight for d in r.bank])]
    x = np.vstack((d.x, d.q))
    w = np.r_[r.w, r.wq]
    if r.model == "gp":
        sites = np.r_[r.times, r.query_times]
        cov = kernel(sites, sites, r.kernel, r.length_scale) + 0.01 * np.eye(n + m)
        return np.linalg.cholesky(cov) @ noise_rng.normal(size=n + m), None
    if r.model == "simplex_ar":
        coef = np.r_[latent_rng.normal(), latent_rng.dirichlet(np.ones(4))]
        rho = latent_rng.uniform(0.2, 0.85)
        times = np.r_[r.times, r.query_times].astype(int)
        e = noise_rng.normal(scale=0.3, size=times.max() + 1)
        e[0] /= math.sqrt(1 - rho * rho)
        for i in range(1, len(e)):
            e[i] += rho * e[i - 1]
        return x @ coef + e[times], None
    if r.model == "logistic":
        tau = np.abs(latent_rng.normal(scale=0.7, size=2))
        beta = latent_rng.normal(size=x.shape[1])
        beta[2:] *= np.tile(tau, len(beta) // 2 - 1)
        return noise_rng.binomial(1, expit(x @ beta)).astype(float), None
    if r.model == "student":
        return x @ latent_rng.normal(size=3) + noise_rng.standard_t(r.nu, n + m) / np.sqrt(w), None
    if r.model == "positive_media":
        warp = (
            latent_rng.beta(2, 2, 2),
            np.exp(0.4 * latent_rng.normal(size=2)),
            np.exp(0.3 * latent_rng.normal(size=2)),
        )
        f = media_features(r.times, r.lags, *warp)
        q = media_features(r.query_times, r.query_lags, *warp)
        alt = media_features(r.query_times, r.policy_lags, *warp)
        beta = np.r_[latent_rng.normal(size=4), np.exp(0.4 * latent_rng.normal(size=2))]
        return np.vstack((f, q)) @ beta + 0.4 * noise_rng.normal(size=n + m), (alt - q) @ beta
    sd = d.noise if d.noise is not None else math.sqrt(d.b0 / latent_rng.gamma(d.a0))
    beta = d.mean + sd * latent_rng.normal(size=len(d.mean)) / np.sqrt(d.precision)
    response = x @ beta + sd * noise_rng.normal(size=n + m) / np.sqrt(w)
    return response, None if d.delta is None else d.delta @ beta


def generate_task(family, rng, protocol=None):
    if family not in TARGETS:
        raise KeyError(family)
    rng = np.random.default_rng(rng)
    design, param, noise = rng.spawn(3)
    options = protocol or {}
    r = _layout(family, design, options)
    values, difference = simulate(r, param, noise)
    y = frozen(values[r.n :])
    observed = None
    if family in ("pfn_its_v1", "pfn_synth_v1"):
        effect = 0.0 if options.get("placebo") else 0.5 + 0.02 * np.arange(1, r.m + 1)
        observed = frozen(y + effect)
    hidden = HiddenTruth(
        family, y, observed, None if difference is None else frozen(difference), r.spend
    )
    r = replace(r, y=values[: r.n])
    return (r.contrast(), hidden.contrast()) if options.get("contrast") else (r, hidden)


def _condition(cov, mean, y, a, b, gaussian):
    """Dual Schur complement with the observation-space marginal likelihood."""
    n = len(y)
    chol = np.linalg.cholesky(cov[:n, :n])
    residual = y - mean[:n]
    z = solve_triangular(chol, residual, lower=True)
    v = solve_triangular(chol, cov[:n, n:], lower=True)
    loc = mean[n:] + v.T @ z
    scale = cov[n:, n:] - v.T @ v
    if gaussian:
        return loc, scale, math.inf, elliptical_logpdf(residual, chol, math.inf)
    log_ev = elliptical_logpdf(residual, chol * math.sqrt(b / a), 2 * a)
    return loc, scale * ((2 * b + z @ z) / (2 * a + n)), 2 * a + n, log_ev


def oracle(family, request, reference_rng=None):
    """Grade C has a simulated outcome but no trusted posterior reference."""
    if family not in TARGETS:
        raise KeyError(family)
    if load_split_registry().get(family).quarantined:
        return None
    r = request.canonical()
    logw, means, factors = [], [], []
    for d in r.bank:
        if r.model == "gp":
            x = np.r_[r.times, r.query_times]
            cov = kernel(x, x, r.kernel, r.length_scale) + 0.01 * np.eye(len(x))
            mean = np.zeros(len(x))
        elif r.model == "linear":
            f = np.vstack((d.x, d.q))
            mean = f @ d.mean
            variance = np.r_[1 / r.w, np.zeros(r.m) if r.latent else 1 / r.wq]
            cov = (f / d.precision) @ f.T + np.diag(variance)
            if d.noise is not None:
                cov *= d.noise**2
        else:
            raise ValueError("no analytic reference")
        loc, scale, df, evidence = _condition(cov, mean, r.y, d.a0, d.b0, d.noise is not None)
        if r.latent:
            # Singular by construction. Retain the range of the PSD factor.
            val, vec = np.linalg.eigh(scale)
            if val.min() < -1e-10:
                raise ArithmeticError("indefinite conditional covariance")
            factor = vec * np.sqrt(np.maximum(val, 0))
        else:
            factor = np.linalg.cholesky(scale)
        logw.append(math.log(d.weight) + evidence)
        means.append(loc)
        factors.append(factor)
    return AnalyticLaw(np.array(logw), means, factors, df, r.latent)
