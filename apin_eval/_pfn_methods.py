"""Predictors for fixed visible designs. No target IDs or private labels at inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, gammaln, log_softmax, logsumexp, ndtr, softmax, stdtr

from ._pfn_laws import (
    BERNOULLI,
    AnalyticLaw,
    Grid,
    JointPredictiveLaw,
    M,
    ParticleLaw,
    counts,
    frozen,
    quantize,
)
from ._pfn_tasks import kernel, simulate


@dataclass
class Fit:
    coef: np.ndarray
    chol: np.ndarray
    a: float
    b: float
    evidence: float
    variance: float
    df: float
    logdet: float

    def project(self, f):
        # A fixed one-row reduction is invariant to query deletion and chunking.
        return np.array([solve_triangular(self.chol, row, lower=True) for row in f]).reshape(f.shape)


def ridge(d, y, w):
    """Primal weighted solve. Use the residual form of the posterior scale."""
    p = np.diag(d.precision) + (d.x.T * w) @ d.x
    l = np.linalg.cholesky(p)
    rhs = d.x.T @ (w * (y - d.x @ d.mean))
    m = d.mean + solve_triangular(l.T, solve_triangular(l, rhs, lower=True))
    rss = w @ (y - d.x @ m) ** 2 + d.precision @ (m - d.mean) ** 2
    ld = 2 * np.log(l.diagonal()).sum() - np.log(d.precision).sum()
    a, b = d.a0 + len(y) / 2, d.b0 + rss / 2
    ev = 0.5 * (np.log(w).sum() - ld - len(y) * math.log(2 * math.pi))
    if d.noise is None:
        ev += gammaln(a) - gammaln(d.a0) + d.a0 * math.log(d.b0) - a * math.log(b)
        return Fit(m, l, a, b, ev, b / (a - 1), 2 * a, ld)
    ev -= len(y) * math.log(d.noise) + rss / (2 * d.noise**2)
    return Fit(m, l, a, b, ev, d.noise**2, math.inf, ld)


def _fit(d, r):
    fit = ridge(d, r.y, r.w)
    if r.binary:
        # Fixed damped IRLS. The Hessian is conditional on the declared pooling scales.
        for _ in range(6):
            eta = d.x @ fit.coef
            p = expit(eta)
            w = np.maximum(1e-8, p * (1 - p))
            old = fit.coef
            fit = ridge(d, eta + (r.y - p) / w, w)
            fit.coef = 0.25 * old + 0.75 * fit.coef
    if r.model == "student":
        for _ in range(2):
            w = r.w * (r.nu + 1) / (r.nu + r.w * (r.y - d.x @ fit.coef) ** 2)
            fit = ridge(d, r.y, w)
    return fit


def _analytic(r, bank, *, empirical=False, collapse=False):
    means, factors, logw = [], [], []
    for d in bank:
        fit = ridge(d, r.y, r.w)
        u = fit.project(d.q)
        scale = fit.variance if math.isinf(fit.df) else fit.b / fit.a
        if empirical:
            scale = fit.variance
        factor = math.sqrt(scale) * u
        if not r.latent:
            factor = np.linalg.cholesky(factor @ factor.T + np.diag(scale / r.wq))
        means.append(d.q @ fit.coef)
        factors.append(factor)
        logw.append(math.log(d.weight) + fit.evidence)
    idx = [np.argmax(logw)] if collapse else slice(None)
    return AnalyticLaw(
        np.array(logw)[idx],
        np.array(means)[idx],
        np.array(factors)[idx],
        math.inf if empirical else fit.df,
        r.latent,
    )


class ExactBayesOracle:
    method_id = "ExactBayesOracle"

    def predict(self, request, rng=None, size=512):
        r = request.canonical()
        if r.model == "gp":
            # A separate solve from the referee's whitened joint covariance.
            def k(x, y):
                return kernel(x, y, r.kernel, r.length_scale)

            c = k(r.times, r.times) + 0.01 * np.eye(r.n)
            cross = k(r.query_times, r.times)
            gain = np.linalg.solve(c, cross.T).T
            cov = k(r.query_times, r.query_times) + 0.01 * np.eye(r.m) - gain @ cross.T
            return AnalyticLaw(np.zeros(1), [gain @ r.y], [np.linalg.cholesky(cov)])
        if r.model != "linear":
            raise NotImplementedError("no Grade A solver for this likelihood")
        return _analytic(r, r.bank)


class ConjugateRidge:
    method_id = "ConjugateRidge"
    empirical = collapse = False

    def predict(self, request, rng=None, size=512):
        r = request.canonical()
        if r.binary:
            d = r.bank[0]
            fit = _fit(d, r)
            p = expit(d.q @ fit.coef)
            return JointPredictiveLaw([M], quantize(np.column_stack((1 - p, p)))[None], BERNOULLI)
        return _analytic(r, r.bank, empirical=self.empirical, collapse=self.collapse)


class EmpiricalBayes(ConjugateRidge):
    """Plug in the posterior mean noise variance, or fit a common pooling multiplier."""

    method_id = "EmpiricalBayes"
    empirical = True

    def predict(self, request, rng=None, size=512):
        r = request.canonical()
        if np.any(r.query_groups):
            d = r.bank[0]

            def candidate(s):
                design = replace(d, precision=np.r_[d.precision[:2], d.precision[2:] / s**2])
                fit = _fit(design, r)
                score = fit.evidence
                if r.binary:
                    eta = d.x @ fit.coef
                    score = (
                        r.y @ eta
                        - np.logaddexp(0, eta).sum()
                        - 0.5 * (design.precision @ fit.coef**2 + fit.logdet)
                    )
                return score, design

            _, design = max((candidate(s) for s in (0.25, 0.5, 1.0, 2.0, 4.0)), key=lambda a: a[0])
            r = replace(r, bank=(design,))
        return super().predict(r, rng, size)


class CollapsedMode(ConjugateRidge):
    method_id = "CollapsedMode"
    collapse = True


class PriorOnlyNegativeControl:
    method_id = "PriorOnlyNegativeControl"

    def predict(self, request, rng, size=512):
        r = request
        # The prior draw has a single latent path, even for AR errors and GP sites.
        latent, noise = rng.spawn(2)
        if r.model == "gp":
            # Marginalize all context sites before drawing the prior path.
            k = kernel(r.query_times, r.query_times, r.kernel, r.length_scale)
            l = np.linalg.cholesky(k + 0.01 * np.eye(r.m))
            return ParticleLaw(noise.normal(size=(size, r.m)) @ l.T)

        def one():
            values, delta = simulate(r, latent, noise)
            return delta if r.latent else values[r.n :]

        return ParticleLaw([one() for _ in range(size)])


class MarginalShuffleControl:
    method_id = "MarginalShuffleControl"

    @staticmethod
    def predict(law, rng, size=512):
        if isinstance(law, ParticleLaw) and np.ptp(law.weights) == 0:
            samples = law.draws
        else:
            samples = law.sample_joint(size, rng)
        return ParticleLaw(np.column_stack([rng.permutation(x) for x in samples.T]))


def balanced_transport(marginal, scores, rho):
    """Exact overlap lengths for one query. No second positivity transform."""
    d = counts(marginal)
    scores = frozen(scores)
    if d.ndim != 1 or scores.ndim != 1 or not len(scores) or M % len(scores) or not 0 <= rho <= 1:
        raise ValueError("invalid transport inputs")
    r = len(scores)
    w = np.floor(rho * (d - 1)).astype(np.int64)
    boundary = r * np.r_[0, w.cumsum()]
    start = np.arange(r)[:, None] * w.sum()
    mass = np.maximum(0, np.minimum(start + w.sum(), boundary[1:]) - np.maximum(start, boundary[:-1]))
    rows = np.empty_like(mass)
    rows[np.argsort(scores, kind="stable")] = d - w + mass
    return rows


def _directions(fit, d, r, k):
    dim = len(d.mean)
    if dim <= k:
        return np.eye(dim, k)
    v = fit.project(d.x)
    vals, vecs = np.linalg.eigh((v.T * r.w) @ v)
    v = vecs[:, np.argsort(-vals, kind="stable")[:k]]
    return v * np.where(v[np.argmax(abs(v), axis=0), np.arange(k)] < 0, -1, 1)


def _nodes(r, d, fit, n_states):
    """Antipodal cubature with unused variance returned to the emission."""
    u = fit.project(d.q)
    if n_states == 1:
        shift = np.zeros((1, r.m))
        discarded = (u * u).sum(axis=1)
    else:
        k = n_states // 2
        v = _directions(fit, d, r, k)
        proj = np.einsum("md,dk->mk", u, v)
        shift = np.vstack((-proj.T, proj.T)) * math.sqrt(k * fit.variance)
        discarded = np.sum((u - np.einsum("mk,dk->md", proj, v)) ** 2, axis=1)
    base = np.einsum("ij,j->i", d.q, fit.coef)
    noise = 0.0 if r.latent or r.binary else 1 / r.wq
    return base, shift, fit.variance * (noise + discarded), u, discarded


def _scale(weights, base, variance):
    center = np.array([weights @ row.copy() for row in base.T])
    sd = np.sqrt([weights @ row.copy() for row in (variance + (base - center) ** 2).T])
    if np.any(sd <= 0):
        raise ValueError("degenerate response requires an atom")
    return center, sd


def _cells(cdf):
    return np.diff(
        np.concatenate((np.zeros_like(cdf[..., :1]), cdf, np.ones_like(cdf[..., :1])), axis=-1), axis=-1
    )


class BalancedCoupling:
    method_id = "BalancedCoupling"

    def __init__(self, n_states=8, rho=None, grid=None):
        if n_states < 2 or M % n_states:
            raise ValueError("uniform gate must divide M")
        self.n_states, self.rho, self.grid = n_states, rho, grid or Grid()

    def predict(self, request, rng=None, size=512):
        r = request.canonical()
        grid = BERNOULLI if r.binary else self.grid
        fits = [_fit(d, r) for d in r.bank]
        h = softmax([math.log(d.weight) + f.evidence for d, f in zip(r.bank, fits)])
        nodes = [_nodes(r, d, f, self.n_states) for d, f in zip(r.bank, fits)]
        base, shift, noise = (np.array([row[k] for row in nodes]) for k in range(3))
        var = noise + (shift**2).mean(axis=1)
        if r.binary:
            p = expit(base / np.sqrt(1 + np.pi * var / 8))
            marginals = quantize(np.column_stack((1 - h @ p, h @ p)))
            center, sd = np.zeros(r.m), np.ones(r.m)
            shift = expit(base[:, None] + shift)
        else:
            center, sd = _scale(h, base, var)
            edges = center[:, None] + sd[:, None] * grid.edges
            cdfs = []
            for loc, v, fit in zip(base, var, fits):
                z = (edges - loc[:, None]) / np.sqrt(v[:, None])
                cdfs.append(
                    ndtr(z) if math.isinf(fit.df) else stdtr(fit.df, z * math.sqrt(fit.df / (fit.df - 2)))
                )
            marginals = quantize(_cells(np.einsum("h,hmi->mi", h, cdfs)))
        scores = np.einsum("h,hrm->rm", h, shift)
        means, _ = grid.moments()
        tables = []
        for j, d in enumerate(marginals):
            target = np.var(scores[:, j]) / sd[j] ** 2
            levels = [self.rho] if self.rho is not None else np.arange(9) / 8
            if target == 0:
                levels = [0.0]
            candidates = (balanced_transport(d, scores[:, j], rho) for rho in levels)
            tables.append(min(candidates, key=lambda a: abs(np.var(a @ means / M) - target)))
        return JointPredictiveLaw(
            np.full(self.n_states, M // self.n_states), np.stack(tables, axis=1), grid, center, sd
        )


def _tokens(r, d, fit, node, center, sd):
    base, shift, noise, u, discarded = node
    v = fit.project(d.x)
    leverage = r.w * (v * v).sum(axis=1)
    residual = r.y - (expit(d.x @ fit.coef) if r.binary else d.x @ fit.coef)
    err = residual * np.sqrt(r.w / fit.variance)
    n = len(shift)
    warp = (*d.warp, 0.0, 0.0)
    token = [
        math.log1p(r.n),
        len(d.mean),
        fit.logdet,
        fit.evidence / max(1, r.n),
        math.log(fit.a),
        math.log(fit.b),
        np.mean(abs(err)) if r.n else 0.0,
        math.sqrt(err @ err / max(1, r.n)),
        leverage.max(initial=0),
        np.mean(abs(err) > 2) if r.n else 0.0,
        math.log(d.weight),
        *warp[:2],
    ]
    gate = np.array(
        [
            token + [i % max(1, n // 2), 0 if n == 1 else (-1 if i < n // 2 else 1), float(not d.warp)]
            for i in range(n)
        ]
    )
    inputs = np.empty((n, r.m, 32))
    inputs[:, :, :16] = gate[:, None]
    for j in range(r.m):
        group = r.groups == r.query_groups[j]
        attn, signed = np.zeros(4), 0.0
        if r.n:
            logits = (
                -0.5 * np.sum((u[j] - v) ** 2, axis=1)
                + 0.5 * np.log(r.w)
                + group
                - 0.01 * abs(r.times - r.query_times[j])
            )
            attn = softmax(logits) @ np.column_stack((err, abs(err), err**2, leverage))
            signed = (r.w * (v @ u[j])) @ residual
        inputs[:, j, 16:] = [
            (base[j] - center[j]) / sd[j],
            0.0,
            0.5 * math.log(max(noise[j], 1e-30) / sd[j] ** 2),
            u[j] @ u[j],
            discarded[j],
            *attn,
            math.log1p(group.sum()),
            signed / sd[j],
            np.mean(residual[group]) if group.any() else 0.0,
            (r.query_times[j] - r.times.max()) / 52 if r.n else 0.0,
            *(d.q[j, -2:] if d.delta is not None else (0.0, 0.0)),
            float(r.latent),
        ]
        inputs[:, j, 17] = shift[:, j] / sd[j]
    return gate, inputs


def _features(r, grid, n):
    fits = [_fit(d, r) for d in r.bank]
    nodes = [_nodes(r, d, f, n) for d, f in zip(r.bank, fits)]
    evidence = np.array([f.evidence + math.log(d.weight) for f, d in zip(fits, r.bank)])
    if grid.binary:
        center, sd = np.zeros(r.m), np.ones(r.m)
    else:
        center, sd = _scale(
            softmax(evidence),
            np.array([x[0] for x in nodes]),
            np.array([x[2] + np.mean(x[1] ** 2, axis=0) for x in nodes]),
        )
    gates, queries, offsets = [], [], []
    for d, fit, node in zip(r.bank, fits, nodes):
        gate, query = _tokens(r, d, fit, node, center, sd)
        gates.append(gate)
        queries.append(query)
        base, shift, var = node[:3]
        loc = base + shift
        if grid.binary:
            p = expit(loc / np.sqrt(1 + np.pi * var / 8))
            masses = np.stack((1 - p, p), axis=-1)
        else:
            edge = center[:, None] + sd[:, None] * grid.edges
            diff = edge - loc[..., None]
            sigma = np.sqrt(var[:, None])
            # A fully represented latent contrast has no measurement noise.
            cdf = ndtr(diff / np.where(sigma > 0, sigma, 1))
            masses = _cells(np.where(sigma > 0, cdf, diff > 0))
        offsets.append(np.log(np.maximum(1e-12, masses)))
    return (
        np.vstack(gates),
        np.concatenate(queries),
        np.repeat(evidence, n),
        np.concatenate(offsets),
        center,
        sd,
    )


def logit_loss(gate, cells, observed, diagonal=False):
    """NLL and gradients for a complete block, before the fixed shape term."""
    m = len(observed)
    loga = log_softmax(gate)
    logw = log_softmax(cells, axis=-1)
    hit = logw[:, np.arange(m), observed]
    if diagonal:
        joint = loga[:, None] + hit
        resp = softmax(joint, axis=0)
        loss = -logsumexp(joint, axis=0).mean()
        dg = np.exp(loga) - resp.mean(axis=1)
    else:
        joint = loga + hit.sum(axis=1)
        resp = softmax(joint)[:, None]
        loss = -logsumexp(joint) / m
        dg = (np.exp(loga) - resp[:, 0]) / m
    dw = np.exp(logw)
    dw[:, np.arange(m), observed] -= 1
    dw *= resp[..., None] / m
    return loss, dg, dw


def _mlp(x, weights):
    hidden = [x.reshape(-1, x.shape[-1])]
    for w in weights[:-1]:
        hidden.append(np.tanh(hidden[-1] @ w[:-1] + w[-1]))
    out = hidden[-1] @ weights[-1][:-1] + weights[-1][-1]

    def backward(grad):
        g = grad.reshape(out.shape)
        result = []
        for h, w in reversed(list(zip(hidden, weights))):
            result.append(np.vstack((h.T @ g, g.sum(axis=0))))
            g = (g @ w[:-1].T) * (1 - h * h)
        return result[::-1]

    return out.reshape(*x.shape[:-1], -1), backward


@dataclass(frozen=True)
class ReferenceWeights:
    n_states: int
    grid: Grid
    params: tuple[np.ndarray, ...]
    steps: int
    tasks: int


class PfnReference:
    """Fixed signed analytic features and two learned residual MLPs.

    n_states is per candidate. The two-logit Bernoulli head shares its hidden
    layers with the continuous head. Quantization occurs only at inference.
    """

    method_id = "PfnReference"
    diagonal = False

    def __init__(
        self, seed=0, n_states=8, grid=None, hidden_dim=16, lr=0.003, weight_decay=0.0001, max_grad_norm=1.0
    ):
        if n_states < 1 or (n_states > 1 and n_states % 2):
            raise ValueError("use one state or antipodal pairs")
        self.grid = grid or Grid()
        self.n_states, self.lr = n_states, lr
        self.weight_decay, self.clip = weight_decay, max_grad_norm
        self.steps = self.tasks = 0
        rng = np.random.default_rng(seed)

        def mlp(d, k):
            h = hidden_dim
            return [
                rng.normal(size=(d + 1, h)) / math.sqrt(d),
                rng.normal(size=(h + 1, h)) / math.sqrt(h),
                np.zeros((h + 1, k)),
            ]

        self.params = mlp(16, 1) + mlp(32, self.grid.k + 2)
        self.first = [np.zeros_like(p) for p in self.params]
        self.second = [np.zeros_like(p) for p in self.params]

    def _forward(self, request):
        r = request.canonical()
        grid = BERNOULLI if r.binary else self.grid
        t, z, gate, cells, center, sd = _features(r, grid, self.n_states)
        g, bg = _mlp(t, self.params[:3])
        h, bh = _mlp(z, self.params[3:])
        head = slice(-2, None) if r.binary else slice(None, -2)

        def backward(dg, dw):
            full = np.zeros_like(h)
            full[..., head] = dw
            return bg(dg) + bh(full)

        return gate + g[:, 0], cells + h[..., head], grid, center, sd, backward

    def predict(self, request, rng=None, size=512):
        gate, cells, grid, center, sd, _ = self._forward(request)
        return JointPredictiveLaw(
            quantize(softmax(gate)), quantize(softmax(cells, axis=-1)), grid, center, sd, self.diagonal
        )

    def train_batch(self, tasks):
        grads = [np.zeros_like(p) for p in self.params]
        losses = []
        for request, y in tasks:
            gate, cells, grid, center, sd, backward = self._forward(request)
            y = frozen(y)
            if y.shape != (request.m,):
                raise ValueError("incorrect response shape")
            hits, shape = zip(*(grid.cell(u) for u in (y - center) / sd))
            loss, dg, dw = logit_loss(gate, cells, hits, self.diagonal)
            if not request.latent:
                loss += np.mean(np.log(sd) - shape)
            losses.append(loss)
            for dst, src in zip(grads, backward(dg, dw)):
                dst += src
        if not losses or not np.isfinite(losses).all():
            raise ValueError("empty or nonfinite batch")
        norm = math.sqrt(sum(np.sum(g * g) for g in grads))
        if not math.isfinite(norm):
            raise ArithmeticError("nonfinite gradients")
        self.steps += 1
        self.tasks += len(losses)
        for p, g, first, second in zip(self.params, grads, self.first, self.second):
            g /= max(len(losses), norm / self.clip)
            first *= 0.9
            first += 0.1 * g
            second *= 0.999
            second += 0.001 * g * g
            p *= 1 - self.lr * self.weight_decay
            p -= (
                self.lr * (first / (1 - 0.9**self.steps)) / (np.sqrt(second / (1 - 0.999**self.steps)) + 1e-8)
            )
        return float(np.mean(losses))

    def freeze(self):
        return ReferenceWeights(
            self.n_states, self.grid, tuple(map(frozen, self.params)), self.steps, self.tasks
        )

    def load(self, artifact):
        if not isinstance(artifact, ReferenceWeights):
            raise TypeError("invalid PFN artifact")
        self.__init__(n_states=artifact.n_states, grid=artifact.grid, hidden_dim=artifact.params[0].shape[1])
        for p, src in zip(self.params, artifact.params, strict=True):
            if p.shape != src.shape or not np.isfinite(src).all():
                raise ValueError("incompatible PFN parameters")
            p[:] = src
        self.steps, self.tasks = artifact.steps, artifact.tasks


class DiagonalPFN(PfnReference):
    method_id = "DiagonalPFN"
    diagonal = True
