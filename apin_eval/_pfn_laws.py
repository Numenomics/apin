"""Referee-owned probability laws for the experimental PPD suite."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np
from scipy.integrate import quad
from scipy.linalg import qr, solve_triangular
from scipy.optimize import brentq
from scipy.special import betaln, gammaln, logsumexp, ndtr, stdtr, stdtrit

from .metrics import normalize_weights

M = 1 << 24
TV_INVALID = 2 * M**2 + 1


def _unsigned(*values):
    return all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) and 0 <= v < 2**64
        for v in values
    )


def context_key(row, key, c, n):
    return _unsigned(row, key, c, n) and 0 <= row < n and 0 <= key < c < n


def prefix_step(i, k, lo, hi):
    return (
        _unsigned(i, k, lo, hi)
        and 0 <= i < k <= M
        and 0 <= lo <= hi <= M
        and (i != 0 or lo == 0)
        and (i + 1 != k or hi == M)
    )


def positive_endpoint(i, k, c):
    if not (_unsigned(i, k, c) and 1 <= k <= M and 0 <= i <= k and 0 <= c <= M):
        return M + 1
    return int(i) + (((M - int(k)) * int(c)) >> 24)


def mass_delta(lo, hi):
    return int(hi) - int(lo) if _unsigned(lo, hi) and 0 <= lo < hi <= M else 0


def owns_ticket(lo, hi, t):
    return _unsigned(lo, hi, t) and 0 <= lo <= t < hi <= M


def conformal_rank(n, a):
    if not (_unsigned(n, a) and 0 < n < 2**32 and 0 < a < M):
        return 0
    return int(n) + 1 - (((int(n) + 1) * int(a)) >> 24)


def tv_term(n, q, z, s):
    if not (_unsigned(n, q, z, s) and 0 < z <= M and 0 < s <= M and 0 <= n <= z and 0 <= q <= s):
        return TV_INVALID
    return abs(int(s) * int(n) - int(q) * int(z))


def tv_accept(d, z, s, a, b):
    return (
        _unsigned(d, z, s, a, b)
        and 0 < z <= M
        and 0 < s <= M
        and 0 < b <= 32767
        and 0 <= a <= b
        and 0 <= d < TV_INVALID
        and int(b) * int(d) <= 2 * int(a) * int(s) * int(z)
    )


def verify_tv_status(target, released, a, b, *, evidence_bounds=None):
    """Classify a finite-table TV witness using Rust's exact GCD reduction and integer slack."""
    if len(target) != len(released) or any(
        np.asarray(v).dtype.kind not in "iu" for v in (target, released)
    ):
        return "invalid_witness"
    t = [int(v) for v in target]
    r = [int(v) for v in released]
    if not t or any(v < 0 for v in (*t, *r)):
        return "invalid_witness"
    z_raw, s_raw = sum(t), sum(r)
    if (
        z_raw <= 0
        or s_raw <= 0
        or not _unsigned(a, b)
        or b == 0
        or a > b
        or (
            evidence_bounds is not None
            and (
                len(evidence_bounds) != 2
                or not _unsigned(*evidence_bounds)
                or int(evidence_bounds[0]) == 0
            )
        )
    ):
        return "invalid_witness"
    g = math.gcd(z_raw, *t)
    h = math.gcd(s_raw, *r)
    z, s = z_raw // g, s_raw // h
    if z > M or s > M or b > 32767:
        return "unsupported_scale"
    cap = 2 * z * s
    d = 0
    for n, q in zip(t, r, strict=True):
        term = tv_term(n // g, q // h, z, s)
        if term > cap or d + term > cap:
            return "invalid_witness"
        d += term
    if not tv_accept(d, z, s, a, b):
        return "insufficient_bound"
    if evidence_bounds is not None:
        retained_lower, omitted_upper = map(int, evidence_bounds)
        slack = int(a) * cap - int(b) * d
        if slack * retained_lower < (int(b) - int(a)) * cap * omitted_upper:
            return "insufficient_bound"
    return "verified_finite_events"


def verify_tv(target, released, a, b, *, evidence_bounds=None):
    """Check complete, ordered finite tables. Accumulate in unbounded integers."""
    return (
        verify_tv_status(target, released, a, b, evidence_bounds=evidence_bounds)
        == "verified_finite_events"
    )


def frozen(x, dtype=float):
    a = np.array(x, dtype=dtype, copy=True)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite array")
    a.flags.writeable = False
    return a


def counts(x):
    a = np.asarray(x)
    if (
        a.ndim < 1
        or a.dtype.kind not in "ui"
        or not 1 <= a.shape[-1] <= M
        or np.any(a < 1)
        or np.any(a > M)
        or np.any(a.sum(axis=-1, dtype=np.int64) != M)
    ):
        raise ValueError("expected positive integer counts summing to M")
    return frozen(a, np.int64)


def anchor(raw):
    c = np.asarray(raw)
    k = c.shape[-1] - 1 if c.ndim else 0
    if (
        not 1 <= k <= M
        or c.dtype.kind not in "iu"
        or np.any(c[..., 0] != 0)
        or np.any(c[..., -1] != M)
        or np.any(c[..., :-1] > c[..., 1:])
    ):
        raise ValueError("invalid dyadic prefix table")
    return np.diff(np.arange(k + 1) + (((M - k) * c.astype(np.int64)) >> 24), axis=-1)


def quantize(p):
    p = np.asarray(p, float)
    if (
        not p.ndim
        or np.any(p < 0)
        or not np.isfinite(p).all()
        or np.any(np.abs(p.sum(axis=-1) - 1) > 1e-12)
    ):
        raise ValueError("invalid probabilities")
    # Use the floored softmax prefixes directly and set both sentinels.
    raw = np.floor(M * p.cumsum(axis=-1)).astype(np.int64)
    raw[..., -1] = M
    return anchor(np.concatenate((np.zeros_like(raw[..., :1]), raw), axis=-1))


def _p(p):
    if not 0 <= p <= 1:
        raise ValueError("invalid probability")
    return p


class PredictiveLaw(Protocol):
    m: int

    def cdf(self, j, y) -> float: ...
    def quantile(self, j, p) -> float: ...
    def crps(self, j, y) -> float: ...
    def sample_joint(self, size, rng) -> np.ndarray: ...
    def linear_moments(self, a) -> tuple[float, float] | None: ...


def _wing(p, lam, nu, x):
    bracket = -math.expm1((1 - nu) * math.log1p(x / lam))
    return p * p * lam / (2 * nu - 1) + x - 2 * p * lam * bracket / (nu - 1)


@dataclass(frozen=True)
class Grid:
    """An empty edge vector denotes counting measure on {0, 1}."""

    edges: np.ndarray = field(default_factory=lambda: np.linspace(-4, 4, 33))
    lam: tuple[float, float] = (1.0, 1.0)
    nu: tuple[float, float] = (3.0, 3.0)

    def __post_init__(self):
        edges = frozen(self.edges)
        if (
            edges.ndim != 1
            or edges.size == 1
            or np.any(np.diff(edges) <= 0)
            or len(self.lam) != 2
            or len(self.nu) != 2
            or min(self.lam) <= 0
            or min(self.nu) <= 1
            or not np.isfinite([self.lam, self.nu]).all()
        ):
            raise ValueError("invalid edges or Lomax parameters")
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "lam", tuple(self.lam))
        object.__setattr__(self, "nu", tuple(self.nu))

    @property
    def binary(self):
        return not self.edges.size

    @property
    def k(self):
        return 2 if self.binary else self.edges.size + 1

    def cell(self, u):
        if self.binary:
            if u not in (0, 1):
                raise ValueError("invalid Bernoulli outcome")
            return int(u), 0.0
        i = int(self.edges.searchsorted(u, side="right"))
        if i in (0, self.k - 1):
            side = 0 if i == 0 else -1
            lam, nu = self.lam[side], self.nu[side]
            d = abs(u - self.edges[side])
            return i, math.log(nu) - math.log(lam) - (nu + 1) * math.log1p(d / lam)
        return i, -math.log(self.edges[i] - self.edges[i - 1])

    def moments(self):
        if self.binary:
            return np.array([0.0, 1.0]), np.zeros(2)
        b = self.edges
        lam, nu = np.asarray(self.lam), np.asarray(self.nu)
        distance = lam / (nu - 1)
        means = np.r_[b[0] - distance[0], (b[:-1] + b[1:]) / 2, b[-1] + distance[1]]
        if min(nu) <= 2:
            return means, None
        var = distance**2 * nu / (nu - 2)
        return means, np.r_[var[0], np.diff(b) ** 2 / 12, var[1]]


BERNOULLI = Grid([])


@dataclass(frozen=True)
class JointPredictiveLaw:
    gate_counts: np.ndarray
    state_cell_counts: np.ndarray
    grid: Grid = field(default_factory=Grid)
    affine_shift: np.ndarray | float = 0.0
    affine_scale: np.ndarray | float = 1.0
    independent: bool = False
    unit_fallback: bool = False

    def __post_init__(self):
        a, d = counts(self.gate_counts), counts(self.state_cell_counts)
        if (
            a.ndim != 1
            or d.ndim != 3
            or d.shape[0] != len(a)
            or not d.shape[1]
            or d.shape[2] != self.grid.k
        ):
            raise ValueError("inconsistent prediction dimensions")
        m = d.shape[1]
        shift = frozen(np.broadcast_to(self.affine_shift, (m,)))
        scale = frozen(np.broadcast_to(self.affine_scale, (m,)))
        if np.any(scale <= 0) or (self.grid.binary and (np.any(shift) or np.any(scale != 1))):
            raise ValueError("invalid response scale")
        # M^2 fits exactly in binary64, even when counts have no common factor.
        n = frozen(np.einsum("r,rji->ji", a, d), np.int64)
        for key, value in {
            "gate_counts": a,
            "state_cell_counts": d,
            "m": m,
            "affine_shift": shift,
            "affine_scale": scale,
            "marginal_counts": n,
            "weights": frozen(n / M**2),
            "prefixes": frozen(n.cumsum(axis=1) / M**2),
        }.items():
            object.__setattr__(self, key, value)
        mu, var = self.grid.moments()
        loc = d @ mu / M
        object.__setattr__(self, "_mu", frozen(shift + scale * loc))
        if var is not None:
            var = scale**2 * np.sum(d * (var + (mu - loc[..., None]) ** 2), axis=-1) / M
            var = frozen(var)
        object.__setattr__(self, "_var", var)

    def product(self):
        """Independent observations with the *same* M²-denominator marginals."""
        return replace(self, independent=True)

    def _u(self, j, y):
        return (y - self.affine_shift[j]) / self.affine_scale[j]

    def marginal_log_prob(self, j, y):
        i, shape = self.grid.cell(self._u(j, y))
        return math.log(self.weights[j, i]) + shape - math.log(self.affine_scale[j])

    def joint_log_prob(self, y):
        y = frozen(y)
        if y.shape != (self.m,):
            raise ValueError("expected one response per query")
        if self.independent:
            return sum(self.marginal_log_prob(j, v) for j, v in enumerate(y))
        cells, shapes = zip(*(self.grid.cell(self._u(j, v)) for j, v in enumerate(y)))
        mass = self.state_cell_counts[:, np.arange(self.m), cells] / M
        return float(
            logsumexp(np.log(self.gate_counts / M) + np.log(mass).sum(axis=1))
            + sum(shapes)
            - np.log(self.affine_scale).sum()
        )

    def cdf(self, j, y):
        u, g = self._u(j, y), self.grid
        w = self.weights[j]
        if g.binary:
            return 0.0 if u < 0 else float(w[0]) if u < 1 else 1.0
        b = g.edges
        if u < b[0]:
            return w[0] * (1 + (b[0] - u) / g.lam[0]) ** -g.nu[0]
        if u >= b[-1]:
            return 1 - w[-1] * (1 + (u - b[-1]) / g.lam[1]) ** -g.nu[1]
        i = b.searchsorted(u, side="right")
        return self.prefixes[j, i - 1] + w[i] * (u - b[i - 1]) / (b[i] - b[i - 1])

    def quantile(self, j, p):
        g, w, c = self.grid, self.weights[j], self.prefixes[j]
        _p(p)
        if g.binary:
            return float(p > w[0])
        if p in (0, 1):
            return -math.inf if p == 0 else math.inf
        b = g.edges
        if p < w[0]:
            u = b[0] - g.lam[0] * math.expm1((math.log(w[0]) - math.log(p)) / g.nu[0])
        elif p >= c[-2]:
            u = b[-1] + g.lam[1] * math.expm1((math.log(w[-1]) - math.log1p(-p)) / g.nu[1])
        else:
            i = c.searchsorted(p, side="right")
            u = b[i - 1] + (b[i] - b[i - 1]) * (p - c[i - 1]) / w[i]
        y = self.affine_shift[j] + self.affine_scale[j] * u
        if not math.isfinite(y):
            raise ArithmeticError("quantile outside binary64 range")
        return y

    def crps(self, j, y):
        g, u, w = self.grid, self._u(j, y), self.weights[j]
        if g.binary:
            g.cell(u)
            return (w[1] - u) ** 2
        b, c = g.edges, self.prefixes[j]
        score = _wing(w[0], g.lam[0], g.nu[0], max(b[0] - u, 0.0))
        score += _wing(w[-1], g.lam[1], g.nu[1], max(u - b[-1], 0.0))
        left, right = b[:-1], b[1:]
        split = np.clip(u, left, right)
        v, z = c[:-2], c[1:-1]
        mid = v + (z - v) * (split - left) / (right - left)

        def piece(length, x, y):
            return length * (x * x + x * y + y * y) / 3

        score += np.sum(piece(split - left, v, mid) + piece(right - split, mid - 1, z - 1))
        return score * self.affine_scale[j]

    def linear_moments(self, a):
        if self._var is None:
            return None
        a, alpha = frozen(a), self.gate_counts / M
        mu = alpha @ self._mu
        delta = self._mu - mu
        between = (delta**2 @ (a * a)) if self.independent else (delta @ a) ** 2
        return float(mu @ a), float(alpha @ (self._var @ (a * a) + between))

    def sample_joint(self, size, rng):
        m, g = self.m, self.grid
        gate = rng.integers(M, size=(size, m if self.independent else 1))
        state = self.gate_counts.cumsum().searchsorted(gate, side="right")
        prefix = self.state_cell_counts.cumsum(axis=2)
        tickets = rng.integers(M, size=(size, m))
        cells = (prefix[state, np.arange(m)] <= tickets[..., None]).sum(axis=2)
        if g.binary:
            return cells.astype(float)
        # 52 random bits plus a half-step give an open binary64 uniform.
        jitter = (rng.integers(1 << 52, size=cells.shape) + 0.5) * 2.0**-52
        b = g.edges
        i = np.clip(cells, 1, len(b) - 1)
        u = b[i - 1] + jitter * (b[i] - b[i - 1])
        for side, sign, cell in [(0, -1, 0), (-1, 1, g.k - 1)]:
            mask = cells == cell
            u[mask] = b[side] + sign * g.lam[side] * np.expm1(-np.log(jitter[mask]) / g.nu[side])
        return self.affine_shift + self.affine_scale * u


def empirical_crps(x, y, log_weights=None):
    """Weighted pair distance via sorted prefix sums."""
    x = frozen(x)
    order = x.argsort()
    w = normalize_weights(len(x), log_weights)[order]
    x = x[order]
    return float(w @ (np.abs(x - y) - x * w.cumsum() + (x * w).cumsum()))


@dataclass(frozen=True)
class ParticleLaw:
    draws: np.ndarray
    log_weights: np.ndarray | None = None

    def __post_init__(self):
        x = frozen(self.draws)
        if x.ndim != 2 or not min(x.shape):
            raise ValueError("expected a non-empty S by m particle table")
        w = frozen(normalize_weights(len(x), self.log_weights))
        if w.shape != (len(x),):
            raise ValueError("invalid particle weights")
        if self.log_weights is not None:
            with np.errstate(divide="ignore"):
                logw = np.log(w)
            logw.flags.writeable = False
            object.__setattr__(self, "log_weights", logw)
        object.__setattr__(self, "draws", x)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "m", x.shape[1])

    def cdf(self, j, y):
        return float(self.weights @ (self.draws[:, j] <= y))

    def quantile(self, j, p):
        x = self.draws[:, j]
        i = np.argsort(x)
        return x[i[min(len(i) - 1, self.weights[i].cumsum().searchsorted(_p(p)))]]

    def crps(self, j, y):
        return empirical_crps(self.draws[:, j], y, self.log_weights)

    def sample_joint(self, size, rng):
        return self.draws[rng.choice(len(self.draws), size, p=self.weights)]

    def linear_moments(self, a):
        x = self.draws @ a
        mu = self.weights @ x
        return float(mu), float(self.weights @ (x - mu) ** 2)


def elliptical_logpdf(residual, chol, df):
    """Gaussian or Student log density, with a Cholesky factor of *scale*."""
    d = len(residual)
    z = solve_triangular(chol, residual, lower=True)
    log_det = np.log(chol.diagonal()).sum()
    if math.isinf(df):
        return -0.5 * (d * math.log(2 * math.pi) + z @ z) - log_det
    return (
        gammaln((df + d) / 2)
        - gammaln(df / 2)
        - d * 0.5 * math.log(math.pi * df)
        - (df + d) * 0.5 * math.log1p(z @ z / df)
        - log_det
    )


class _CommonDF(tuple):
    """Keep dataclasses.replace(law, df=...) working for the original scalar API."""


@dataclass(frozen=True)
class AnalyticLaw:
    """Mixture with scatter F Fᵀ + diag(diag_var) per component (∞ or None for Gaussian).

    A latent contrast can have singular scale. Its factor is retained for
    simulation and projections, with no ambient trajectory density.
    """

    log_weights: np.ndarray
    means: np.ndarray
    factors: np.ndarray | tuple[np.ndarray, ...]
    df: float = math.inf
    latent: bool = False
    dfs: tuple[float | None, ...] | None = None
    diag_var: np.ndarray | None = None

    def __post_init__(self):
        mu, logw = frozen(self.means), frozen(self.log_weights)
        if mu.ndim != 2 or not min(mu.shape) or logw.shape != mu.shape[:1]:
            raise ValueError("invalid analytic mixture")
        h, m = mu.shape
        factors = tuple(frozen(f) for f in self.factors)
        diag = frozen(np.zeros_like(mu) if self.diag_var is None else self.diag_var)
        if self.dfs is None or isinstance(self.dfs, _CommonDF):
            dfs = _CommonDF([float(self.df)] * h)
        else:
            dfs = tuple(math.inf if v is None else float(v) for v in self.dfs)
        if (
            len(factors) != h
            or any(f.ndim != 2 or len(f) != m for f in factors)
            or diag.shape != mu.shape
            or np.any(diag < 0)
            or len(dfs) != h
            or not all(v > 0 for v in dfs)
        ):
            raise ValueError("invalid analytic mixture")
        logw = frozen(logw - logsumexp(logw))
        # Preserve ndarray indexing for the common-rank case, without padding ragged factors.
        if len({f.shape for f in factors}) == 1:
            factors = frozen(factors)
        for key, value in {
            "means": mu,
            "m": m,
            "log_weights": logw,
            "weights": frozen(np.exp(logw)),
            "factors": factors,
            "dfs": dfs,
            "diag_var": diag,
            "scales": frozen(np.sqrt(diag + [np.sum(f * f, axis=1) for f in factors])),
        }.items():
            object.__setattr__(self, key, value)

    def project(self, a, offset=0.0):
        a = frozen(a)
        scale = np.sqrt(self.diag_var @ (a * a) + [np.sum((a @ f) ** 2) for f in self.factors])
        return AnalyticLaw(
            self.log_weights,
            (self.means @ a + offset)[:, None],
            scale[:, None, None],
            self.df,
            dfs=self.dfs,
        )

    def linear_moments(self, a):
        p = self.project(a)
        d = np.asarray(self.dfs)
        if np.any((d <= 2) & (p.scales[:, 0] > 0)):
            return None
        mu = p.weights @ p.means[:, 0]
        inflation = 1 + np.divide(2, d - 2, out=np.zeros_like(d), where=d > 2)
        return float(mu), float(
            p.weights @ ((p.means[:, 0] - mu) ** 2 + inflation * p.scales[:, 0] ** 2)
        )

    def joint_log_prob(self, y):
        if self.latent:
            raise ValueError("no ambient density for a structural path")
        y = frozen(y)
        if y.shape != (self.m,):
            raise ValueError("expected one response per query")
        ll = []
        for loc, factor, diag, df in zip(
            self.means, self.factors, self.diag_var, self.dfs, strict=True
        ):
            aug = np.vstack((factor.T, np.diag(np.sqrt(diag))[diag > 0]))
            col_norms = np.linalg.norm(aug, axis=0)
            if np.any(col_norms == 0):
                raise ValueError("no ambient density for singular scatter")
            eq = aug / col_norms
            row_norms = np.linalg.norm(eq, axis=1)
            eq = eq[row_norms > 0]
            row_norms = row_norms[row_norms > 0]
            if len(eq) < self.m:
                raise ValueError("no ambient density for singular scatter")
            unit = eq / row_norms[:, None]
            sv = np.linalg.svd(unit, compute_uv=False)
            if sv[-1] <= 8 * max(unit.shape) * np.finfo(float).eps * sv[0]:
                raise ValueError("no ambient density for singular scatter")
            r, piv = qr(eq, mode="r", pivoting=True)
            r = r[: self.m]
            r_diag = np.diag(r)
            if not np.all(np.isfinite(r_diag)) or np.any(r_diag == 0):
                raise ValueError("no ambient density for singular scatter")
            chol = r.T * np.where(r_diag < 0, -1.0, 1.0)
            scaled_res = ((y - loc) / col_norms)[piv]
            ll.append(elliptical_logpdf(scaled_res, chol, df) - float(np.log(col_norms).sum()))
        return float(logsumexp(self.log_weights + ll))

    def marginal_log_prob(self, j, y):
        s = self.scales[:, j]
        r = y - self.means[:, j]
        hit = (s == 0) & (r == 0)
        if hit.any():
            return float(logsumexp(self.log_weights[hit]))
        live = s > 0
        z = r[live] / s[live]
        d = np.asarray(self.dfs)[live]
        ll = -0.5 * (math.log(2 * math.pi) + z * z)
        t = np.isfinite(d)
        nu = d[t]
        ll[t] = -0.5 * np.log(nu) - betaln(0.5, nu / 2) - (nu + 1) / 2 * np.log1p(z[t] ** 2 / nu)
        return float(logsumexp(self.log_weights[live] + ll - np.log(s[live])))

    def cdf(self, j, y):
        s = self.scales[:, j]
        r = y - self.means[:, j]
        z = r / np.where(s == 0, 1, s)
        f = stdtr(self.dfs, z)
        return float(np.clip(self.weights @ np.where(s == 0, r >= 0, f), 0.0, 1.0))

    def quantile(self, j, p):
        _p(p)
        mu, s = self.means[:, j], self.scales[:, j]
        if not np.any(s):
            order = np.argsort(mu)
            i = min(len(order) - 1, self.weights[order].cumsum().searchsorted(p))
            return float(mu[order[i]])
        if p in (0, 1):
            return -math.inf if p == 0 else math.inf
        for atom in np.unique(mu[s == 0]):
            if self.cdf(j, np.nextafter(atom, -np.inf)) < p <= self.cdf(j, atom):
                return float(atom)
        x = mu.copy()
        live = s > 0
        x[live] += s[live] * stdtrit(np.asarray(self.dfs)[live], p)
        lo, hi = x.min(), x.max()
        if lo == hi or self.cdf(j, lo) >= p:
            return lo
        if self.cdf(j, hi) <= p:
            return hi
        return brentq(lambda y: self.cdf(j, y) - p, lo, hi)

    def crps(self, j, y):
        mu, s, w, d = self.means[:, j], self.scales[:, j], self.weights, np.asarray(self.dfs)
        if np.any((d <= 0.5) & (s > 0)):
            return math.inf  # the squared tail is not integrable
        if len(w) > 1 or d[0] <= 1:
            # Mixture CRPS is not the average of component CRPSs.
            if np.all(s == 0):
                return empirical_crps(mu, y, self.log_weights)
            if np.isinf(d).all():

                def _folded(diff, var):
                    sd = np.sqrt(var)
                    z = np.divide(diff, sd, out=np.zeros_like(sd), where=sd > 0)
                    return np.where(
                        sd > 0,
                        diff * (2 * ndtr(z) - 1)
                        + 2 * sd * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi),
                        np.abs(diff),
                    )

                pair = _folded(mu[:, None] - mu[None, :], s[:, None] ** 2 + s[None, :] ** 2)
                return float(w @ _folded(mu - y, s**2) - 0.5 * (w @ pair @ w))
            u = float(max(s.max(), np.ptp(mu)))
            lo = min(float(y), float((mu - 4 * s).min()))
            hi = max(float(y), float((mu + 4 * s).max()))

            def tail(x, sign):
                r = sign * (mu - x)
                z = np.divide(r, s, out=np.zeros_like(s), where=s > 0)
                atom = (r >= 0) if sign < 0 else (r > 0)
                return float(np.clip(w @ np.where(s == 0, atom, stdtr(d, z)), 0.0, 1.0))

            def wing(edge, sign):
                return (
                    u
                    * quad(
                        lambda t: (
                            0.0
                            if t >= 1.0
                            else (tail(edge + sign * u * t / (1.0 - t), sign) / (1.0 - t)) ** 2
                        ),
                        0.0,
                        1.0,
                    )[0]
                )

            top = np.argsort(w)[-16:]
            knots = np.r_[mu[s == 0], mu[top] - 2 * s[top], mu[top], mu[top] + 2 * s[top]]
            pts_l = sorted({float(v) for v in knots if lo < v < y})
            pts_r = sorted({float(v) for v in knots if y < v < hi})
            mid_l = (
                quad(
                    lambda x: tail(x, -1.0) ** 2,
                    lo,
                    y,
                    points=pts_l,
                    limit=max(50, 2 * len(pts_l) + 10),
                )[0]
                if lo < y
                else 0.0
            )
            mid_r = (
                quad(
                    lambda x: tail(x, 1.0) ** 2,
                    y,
                    hi,
                    points=pts_r,
                    limit=max(50, 2 * len(pts_r) + 10),
                )[0]
                if y < hi
                else 0.0
            )
            return float(wing(lo, -1.0) + mid_l + mid_r + wing(hi, 1.0))
        s, d = s[0], d[0]
        if s == 0:
            return abs(y - mu[0])
        v = (y - mu[0]) / s
        pdf = s * math.exp(self.marginal_log_prob(j, y))
        if math.isinf(d):
            return s * (v * (2 * ndtr(v) - 1) + 2 * pdf - 1 / math.sqrt(math.pi))
        c = 2 * math.sqrt(d) / (d - 1) * math.exp(betaln(0.5, d - 0.5) - 2 * betaln(0.5, d / 2))
        return s * (v * (2 * stdtr(d, v) - 1) + 2 * pdf * (d + v * v) / (d - 1) - c)

    def sample_joint(self, size, rng):
        h = rng.choice(len(self.weights), size, p=self.weights)
        draws = np.empty((size, self.m))
        for i in np.unique(h):
            mask = h == i
            n, f, d = int(mask.sum()), self.factors[i], self.dfs[i]
            live = self.scales[i] > 0
            draws[mask] = self.means[i]
            if not live.any():
                continue
            residual = rng.normal(size=(n, f.shape[1])) @ f[live].T
            if self.diag_var[i, live].any():
                residual += rng.normal(size=residual.shape) * np.sqrt(self.diag_var[i, live])
            if math.isfinite(d):
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    scale = np.sqrt(d / rng.chisquare(d, n))[:, None]
                    residual = np.where(residual == 0, 0.0, residual * scale)
            draws[np.ix_(mask, live)] += residual
        return draws

    def sample_product(self, size, rng):
        h = rng.choice(len(self.weights), (size, self.m), p=self.weights)
        j = np.broadcast_to(np.arange(self.m), h.shape)
        out = self.means[h, j].copy()
        scale = self.scales[h, j]
        live = scale > 0
        if not live.any():
            return out
        z = rng.normal(size=int(live.sum()))
        d = np.asarray(self.dfs)[h[live]]
        t = np.isfinite(d)
        if t.any():
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                mult = np.sqrt(d[t] / rng.chisquare(d[t]))
                z[t] = np.where(z[t] == 0, 0.0, z[t] * mult)
        out[live] += scale[live] * z
        return out
