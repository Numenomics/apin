"""Referee adapters for optional CPU packages. Importing the benchmark needs none of them."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from importlib import import_module, metadata

import numpy as np
from scipy.special import erfc, logsumexp, ndtri, roots_legendre, softmax

from ._pfn_blind import media_tables
from ._pfn_laws import (
    BERNOULLI,
    AnalyticLaw,
    JointPredictiveLaw,
    M,
    ParticleLaw,
    _p,
    frozen,
    quantize,
)
from ._pfn_methods import _fit, _nodes
from ._pfn_worker import WorkerUnavailable

_HALF_MEAN = math.sqrt(2 / math.pi)


def _half_wing(w, sigma, x):
    # The zero-distance score integrates w² erfc² over the whole half-line.
    # Moving the observation x into this wing adds ∫[0,x] (1 - 2 w erfc).
    z = x / sigma
    integral = x * erfc(z / math.sqrt(2)) - sigma * _HALF_MEAN * math.expm1(-0.5 * z * z)
    return 2 * (math.sqrt(2) - 1) / math.sqrt(math.pi) * sigma * w**2 + x - 2 * w * integral


@dataclass(frozen=True)
class NativeHalfNormalBarLaw:
    """FullSupportBarDistribution in response units, with optional rank coupling.

    Each column of scores assigns the R equally likely states to the R equal
    probability strata. With probability lam[j] sample inside the assigned
    stratum, otherwise use the whole marginal. Every stratum occurs once.
    Automatic matching takes scores in predictive standard deviation units.
    """

    borders: np.ndarray
    weights: np.ndarray
    scores: np.ndarray | None = None
    lam: np.ndarray | None = None

    def __post_init__(self):
        b, w = frozen(self.borders), frozen(self.weights)
        if (
            b.ndim != 1
            or len(b) < 3
            or np.any(np.diff(b) <= 0)
            or w.ndim != 2
            or not len(w)
            or w.shape[1] != len(b) - 1
            or np.any(w < 0)
            or not np.allclose(w.sum(axis=1), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("invalid native bar margins")
        m = len(w)
        scores = frozen(np.zeros((1, m)) if self.scores is None else self.scores)
        if scores.ndim != 2 or not len(scores) or scores.shape[1] != m:
            raise ValueError("invalid rank scores")
        ranks = scores.argsort(axis=0, kind="stable").argsort(axis=0)
        sigma = np.diff(b)[[0, -1]] / ndtri(0.75)
        w = frozen(w / w.sum(axis=1, keepdims=True))
        prefix = w.cumsum(axis=1)
        prefix[:, -1] = 1
        for key, value in {
            "m": m,
            "borders": b,
            "weights": w,
            "scores": scores,
            "ranks": frozen(ranks, int),
            "sigma": frozen(sigma),
            "prefix": frozen(prefix),
        }.items():
            object.__setattr__(self, key, value)

        loc = (b[1:] + b[:-1]) / 2
        loc[[0, -1]] = b[[1, -2]] + np.array([-1, 1]) * sigma * _HALF_MEAN
        var = np.diff(b) ** 2 / 12
        var[[0, -1]] = sigma**2 * (1 - 2 / math.pi)
        mean = w @ loc
        variance = np.sum(w * (var + (loc - mean[:, None]) ** 2), axis=1)
        means = np.column_stack([self._stratum_means(j, loc) for j in range(m)])
        if self.lam is None:
            levels = np.arange(9)[:, None] / 8
            error = np.abs(levels**2 * means.var(axis=0) - variance * scores.var(axis=0))
            lam = error.argmin(axis=0) / 8
        else:
            lam = np.broadcast_to(self.lam, (m,))
        if np.any((lam < 0) | (lam > 1)):
            raise ValueError("invalid coupling strength")
        between = lam * (means[ranks, np.arange(m)] - mean)
        object.__setattr__(self, "lam", frozen(lam))
        object.__setattr__(self, "_mean", frozen(mean))
        object.__setattr__(self, "_var", frozen(variance))
        object.__setattr__(self, "_between", frozen(between))

    def _stratum_means(self, j, loc):
        """Integrate the quantile up to each cut, including truncated half-normals."""
        r, w, b = len(self.ranks), self.weights[j], self.borders
        cuts = np.arange(1, r) / r
        moments = np.r_[0, (loc * w).cumsum()]
        partial = []
        for p, q in zip(cuts, self._quantiles(j, cuts), strict=True):
            i = self.prefix[j].searchsorted(p)
            if i == 0:
                z = (q - b[1]) / self.sigma[0]
                v = p * b[1] - w[0] * self.sigma[0] * _HALF_MEAN * math.exp(-z * z / 2)
            elif i == len(w) - 1:
                z = (q - b[-2]) / self.sigma[1]
                v = (
                    moments[-1]
                    - (1 - p) * b[-2]
                    - w[-1] * self.sigma[1] * _HALF_MEAN * math.exp(-z * z / 2)
                )
            else:
                v = moments[i] + (p - self.prefix[j, i - 1]) * (b[i] + q) / 2
            partial.append(v)
        return r * np.diff([0, *partial, moments[-1]])

    def marginal_log_prob(self, j, y):
        b = self.borders
        i = b[1:-1].searchsorted(y)
        w = self.weights[j, i]
        if w == 0:
            return -math.inf
        if i in (0, len(b) - 2):
            side = 0 if i == 0 else 1
            z = (y - (b[1] if i == 0 else b[-2])) / self.sigma[side]
            return math.log(w) + math.log(_HALF_MEAN / self.sigma[side]) - z * z / 2
        return math.log(w) - math.log(b[i + 1] - b[i])

    def cdf(self, j, y):
        w, b = self.weights[j], self.borders
        if y < b[1]:
            return float(w[0] * erfc((b[1] - y) / (math.sqrt(2) * self.sigma[0])))
        if y >= b[-2]:
            return float(1 - w[-1] * erfc((y - b[-2]) / (math.sqrt(2) * self.sigma[1])))
        i = b.searchsorted(y, side="right") - 1
        return float(self.prefix[j, i - 1] + w[i] * (y - b[i]) / (b[i + 1] - b[i]))

    def _quantiles(self, j, p):
        b, w, c = self.borders, self.weights[j], self.prefix[j]
        i = c.searchsorted(p)
        out = np.empty_like(p, dtype=float)
        left, right = i == 0, i == len(w) - 1
        mid = ~(left | right)
        k = i[mid]
        out[mid] = b[k] + (b[k + 1] - b[k]) * (p[mid] - c[k - 1]) / w[k]
        if left.any():
            out[left] = b[1] + self.sigma[0] * ndtri(0.5 * p[left] / w[0])
        if right.any():
            out[right] = b[-2] - self.sigma[1] * ndtri(0.5 * (1 - p[right]) / w[-1])
        return out

    def quantile(self, j, p):
        if _p(p) in (0, 1):
            return -math.inf if p == 0 else math.inf
        return float(self._quantiles(j, np.array([p]))[0])

    def crps(self, j, y):
        b, w, c = self.borders, self.weights[j], self.prefix[j]
        result = _half_wing(w[0], self.sigma[0], max(0, b[1] - y))
        result += _half_wing(w[-1], self.sigma[1], max(0, y - b[-2]))
        left, right = b[1:-2], b[2:-1]
        cut = np.clip(y, left, right)
        lo, hi = c[:-2], c[1:-1]
        f = lo + (hi - lo) * (cut - left) / (right - left)
        # Exact integral of a squared linear function on each side of the observation.
        result += np.sum((cut - left) * (lo**2 + lo * f + f**2)) / 3
        result += np.sum((right - cut) * ((1 - hi) ** 2 + (1 - hi) * (1 - f) + (1 - f) ** 2)) / 3
        return float(result)

    def joint_log_prob(self, y):
        y = frozen(y)
        if y.shape != (self.m,):
            raise ValueError("expected one response per query")
        lp = sum(self.marginal_log_prob(j, v) for j, v in enumerate(y))
        r = len(self.ranks)
        u = np.array([self.cdf(j, v) for j, v in enumerate(y)])
        strata = np.minimum((r * u).astype(int), r - 1)
        g = 1 - self.lam + self.lam * r * (self.ranks == strata)
        with np.errstate(divide="ignore"):
            return float(lp + logsumexp(np.log(g).sum(axis=1)) - math.log(r))

    def linear_moments(self, a):
        a = frozen(a)
        within = self._var - np.mean(self._between**2, axis=0)
        return float(self._mean @ a), float(within @ (a * a) + np.mean((self._between @ a) ** 2))

    def _sample(self, size, rng, coupled):
        u = (rng.integers(1 << 52, size=(size, self.m)) + 0.5) * 2.0**-52
        if coupled and np.any(self.lam):
            r = len(self.ranks)
            ranks = self.ranks[rng.integers(r, size=size)]
            u = np.where(rng.random(u.shape) < self.lam, (ranks + u) / r, u)
            u = np.minimum(u, np.nextafter(1.0, 0.0))
        return np.column_stack([self._quantiles(j, p) for j, p in enumerate(u.T)])

    def sample_joint(self, size, rng):
        return self._sample(size, rng, True)

    def sample_product(self, size, rng):
        return self._sample(size, rng, False)


def _package(name):
    try:
        return import_module(name)
    except ImportError as exc:
        raise WorkerUnavailable(f"{name} unavailable: {exc}") from exc


class _External:
    """Describe the installed inference implementation without accepting external callables."""

    checkpoints = ()
    contrast_label = ""

    @classmethod
    def provenance(cls):
        try:
            versions = {name: metadata.version(name) for name in cls.packages}
        except metadata.PackageNotFoundError as exc:
            raise WorkerUnavailable(str(exc)) from exc
        return json.dumps(
            {"packages": versions, "checkpoints": cls.checkpoints, "contrast": cls.contrast_label},
            sort_keys=True,
        ).encode()


def _tables(r):
    if r.lags is not None:
        return media_tables(r)
    return r.bank[0].x.copy(), r.bank[0].q.copy()


def _bernoulli(model, x, y, q):
    """Align columns explicitly even for reversed or single-class training labels."""
    classes = np.unique(y)
    if not len(classes) or not np.isin(classes, [0, 1]).all():
        raise ValueError("invalid binary labels")
    probs = np.zeros((len(q), 2))
    if len(classes) == 1:
        probs[:, int(classes[0])] = 1
    else:
        model.fit(x, y.astype(int))
        if not np.array_equal(np.sort(model.classes_), [0, 1]):
            raise ValueError("unexpected binary classes")
        probs[:, np.asarray(model.classes_, int)] = model.predict_proba(q)
    return JointPredictiveLaw(
        [M], quantize(probs / probs.sum(axis=1, keepdims=True))[None], BERNOULLI
    )


def _pfn_device() -> str:
    dev = (os.environ.get("APIN_PFN_DEVICE") or "auto").strip().lower()
    if dev in ("cpu", "cuda"):
        return dev
    try:
        torch = _package("torch")
        return "cuda" if bool(torch.cuda.is_available()) else "cpu"
    except Exception:
        return "cpu"


def _tabpfn_model(binary):
    package = _package("tabpfn")
    version = _package("tabpfn.constants").ModelVersion.V2
    cls = package.TabPFNClassifier if binary else package.TabPFNRegressor
    return cls.create_default_for_version(version, device=_pfn_device(), random_state=0)


def _bar_arrays(model, q):
    result = model.predict(q, output_type="full")
    borders = result["criterion"].borders.detach().cpu().double().numpy()
    logits = result["logits"].detach().cpu().double().numpy()
    return borders, softmax(logits, axis=-1)


class _TabPFNMarginals:
    """Fixed marginal provider for EpiCopulaRegressor."""

    def fit(self, x, y):
        self.model = _tabpfn_model(False).fit(x, y)
        return self

    def predict_quantiles(self, x, alphas):
        law = NativeHalfNormalBarLaw(*_bar_arrays(self.model, x))
        return np.stack([law._quantiles(j, alphas) for j in range(law.m)])


def _seed(rng):
    return int(rng.integers(2**32)) if rng is not None else 0


@dataclass(frozen=True, slots=True, init=False)
class EpICLLaw:
    """Only the referee constructs and fits the native model, from numerical inputs.

    Native densities and CDFs describe observations. A noise-free function or a
    paired difference is returned separately as particles, never scored by those
    observation densities. Marginal CRPS uses quantile-loss quadrature.
    """

    _model: object
    _q: np.ndarray
    _quantiles: dict
    m: int

    def __init__(self, x, y, q, *, copula=False):
        epicl = _package("epicl")
        dev = _pfn_device()
        if copula:
            model = epicl.EpiCopulaRegressor(
                marginals=_TabPFNMarginals(), device=dev, random_state=0
            )
        else:
            model = epicl.EpICLRegressor(device=dev, random_state=0)
        try:
            model.fit(frozen(x).copy(), frozen(y).copy())
        except (ImportError, OSError) as exc:
            raise WorkerUnavailable(f"EpICL checkpoint unavailable: {exc}") from exc
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_q", frozen(q))
        object.__setattr__(self, "_quantiles", {})
        object.__setattr__(self, "m", len(q))

    def joint_log_prob(self, y):
        y = frozen(y)
        if y.shape != (self.m,):
            raise ValueError("expected one response per query")
        return float(self._model.joint_logpdf(self._q, y))

    def marginal_log_prob(self, j, y):
        return float(self._model.predict_logpdf(self._q, np.full(self.m, y))[j])

    def cdf(self, j, y):
        return float(self._model.predict_cdf(self._q, np.full(self.m, y))[j])

    def quantile(self, j, p):
        if _p(p) in (0, 1):
            return -math.inf if p == 0 else math.inf
        if p not in self._quantiles:
            self._quantiles[p] = frozen(self._model.predict_quantiles(self._q, [p])[:, 0])
        return float(self._quantiles[p][j])

    def crps(self, j, y):
        if "crps" not in self._quantiles:
            nodes, weights = roots_legendre(256)
            levels = (nodes + 1) / 2
            q = self._model.predict_quantiles(self._q, levels)
            self._quantiles["crps"] = levels, weights, frozen(q)
        levels, weights, q = self._quantiles["crps"]
        error = y - q[j]
        return float(weights @ (error * (levels - (error < 0))))

    def sample_joint(self, size, rng, *, noise=True):
        return self._model.sample_joint(
            self._q, n_samples=size, noise=noise, random_state=_seed(rng)
        )

    def sample_product(self, size, rng):
        # Take each coordinate from a distinct native joint draw.
        return (
            self.sample_joint(size * self.m, rng)
            .reshape(size, self.m, self.m)
            .diagonal(axis1=1, axis2=2)
        )

    def linear_moments(self, a):
        a = frozen(a)
        return float(self._model.predict(self._q) @ a), float(
            a @ self._model.predict_cov(self._q) @ a
        )


class EpICLRegressorAdapter(_External):
    method_id = "EpICL"
    packages = ("epicl",)
    checkpoints = ("PotoSacho/epicl@v1.0.0/epicl-large",)
    copula = False
    contrast_label = "paired native epistemic function draws (noise=False)"

    def predict(self, request, rng=None, size=512):
        if request.binary:
            raise NotImplementedError("EpICL supports continuous regression only")
        r = request.canonical()
        x, q = _tables(r)
        law = EpICLLaw(x, r.y, q, copula=self.copula)
        if not r.latent:
            return law
        # The estimator's 'latent' constructor option selects a different checkpoint.
        # noise=False is the native conditional mean function under this checkpoint.
        draws = law.sample_joint(size, rng, noise=False)
        # Reuse one value at identical sites, eliminating numerical Cholesky jitter.
        _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
        draws = draws[:, first[inverse]]
        if r.policy_lags is not None:
            draws = draws[:, : r.m] - draws[:, r.m :]
        return ParticleLaw(draws)


class EpICLCopulaAdapter(EpICLRegressorAdapter):
    method_id = "EpiCopula"
    packages = ("epicl", "tabpfn")
    checkpoints = (*EpICLRegressorAdapter.checkpoints, "tabpfn-v2-regressor.ckpt")
    copula = True


class PriorLabsTabPFNV2Native(_External):
    """Native v2 margins. Paired contrasts use common quantile ranks as a proxy
    for a shared function draw because TabPFN has no latent noise-free head.
    """

    method_id = "PriorLabsTabPFNV2"
    packages = ("tabpfn",)
    checkpoints = ("tabpfn-v2-regressor.ckpt", "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt")
    contrast_label = "comonotonic quantile-difference particle fallback (no latent head)"
    balanced = False

    def predict(self, request, rng=None, size=512):
        r = request.canonical()
        x, q = _tables(r)
        model = _tabpfn_model(r.binary)
        if r.binary:
            return _bernoulli(model, x, r.y, q)
        borders, weights = _bar_arrays(model.fit(x, r.y.copy()), q)
        if r.latent and r.policy_lags is not None:
            law = NativeHalfNormalBarLaw(borders, weights)
            rng = np.random.default_rng(0) if rng is None else rng
            ranks = (rng.integers(1 << 52, size=(size, r.m)) + 0.5) * 2.0**-52
            return ParticleLaw(
                np.column_stack(
                    [
                        law._quantiles(j, u) - law._quantiles(j + r.m, u)
                        for j, u in enumerate(ranks.T)
                    ]
                )
            )
        scores = None
        if self.balanced:
            d = r.bank[0]
            _, shift, noise, _, _ = _nodes(r, d, _fit(d, r), 8)
            # Transfer the ridge fraction of variance explained by shared
            # states. Its absolute residual scale can differ from TabPFN's.
            sd = np.sqrt(shift.var(axis=0) + noise)
            scores = np.divide(shift, sd, out=np.zeros_like(shift), where=sd > 0)
        return NativeHalfNormalBarLaw(borders, weights, scores)


class PriorLabsTabPFNBalanced(PriorLabsTabPFNV2Native):
    method_id = "PriorLabsTabPFNBalanced"
    balanced = True


class NGBoostNormal(_External):
    method_id = "NGBoost"
    packages = ("ngboost",)
    contrast_label = "comonotonic normal quantile difference (no latent head)"

    def predict(self, request, rng=None, size=512):
        ngb = _package("ngboost")
        r = request.canonical()
        x, q = _tables(r)
        if r.binary:
            model = ngb.NGBClassifier(random_state=0, verbose=False)
            return _bernoulli(model, x, r.y, q)
        model = ngb.NGBRegressor(random_state=0, verbose=False).fit(x, r.y.copy())
        dist = model.pred_dist(q)
        mu, scale = dist.loc, dist.scale
        if r.latent and r.policy_lags is not None:
            mu = mu[: r.m] - mu[r.m :]
            scale = scale[: r.m] - scale[r.m :]
        return AnalyticLaw([0], [mu], np.empty((1, r.m, 0)), latent=r.latent, diag_var=[scale**2])


EXTERNAL_METHODS = (
    EpICLRegressorAdapter,
    EpICLCopulaAdapter,
    PriorLabsTabPFNV2Native,
    PriorLabsTabPFNBalanced,
    NGBoostNormal,
)
