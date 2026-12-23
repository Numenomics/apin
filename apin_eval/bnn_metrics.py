"""Function-space scores for Bayesian neural networks.

Taken from Izmailov et al. (2021): agreement, total variation, calibration, behaviour under
input shift, out-of-distribution detection, and R-hat of predictions next to R-hat of weights.
Taken from Wiese et al. (2023): LPPD, KL convergence of the predictive density with the number
of chains, and the number of chains needed to visit every functional mode.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.special import logsumexp, ndtr

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_LEVELS = np.arange(0.1, 0.95, 0.1)


# -- regression ----------------------------------------------------------------------------


def lppd(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Pointwise `log mean_s N(y_i | mu_si, sd_si)`, in log space: an underflowing density stays a large loss."""
    lp = -0.5 * ((y - mu) / sd) ** 2 - np.log(sd) - _HALF_LOG_2PI
    return logsumexp(lp, axis=0) - math.log(len(mu))


def gaussian_scores(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> dict[str, float]:
    """Scores of the mixture `mean_s N(mu_s, sd_s)` for draws `(S, n)`. `ece` is the mean gap between nominal and
    observed central-interval coverage at 10%..90%."""
    point = lppd(y, mu, sd)
    pit = ndtr((y - mu) / sd).mean(axis=0)
    central = np.abs(2.0 * pit - 1.0)  # smallest central interval that contains y
    observed = (central[:, None] <= _LEVELS).mean(axis=0)
    return {
        "elpd": float(point.sum()),
        "lppd": float(point.mean()),
        "mean_nll": float(-point.mean()),
        "rmse": float(np.sqrt(np.mean((y - mu.mean(axis=0)) ** 2))),
        "ece": float(np.abs(observed - _LEVELS).mean()),
        "coverage90": float((central <= 0.9).mean()),
    }


def _mixture_on_grid(mu: np.ndarray, sd: np.ndarray, grid: np.ndarray, block: int = 256) -> np.ndarray:
    """Predictive density `(n, G)` on per-point grids `(n, G)`."""
    out = np.zeros_like(grid)
    for at in range(0, len(mu), block):
        m, s = mu[at : at + block, :, None], sd[at : at + block, :, None]
        out += (np.exp(-0.5 * ((grid - m) / s) ** 2) / s).sum(axis=0)
    return out / (len(mu) * math.sqrt(2.0 * math.pi))


def _shared_grid(preds: Sequence[tuple[np.ndarray, np.ndarray]], size: int) -> np.ndarray:
    lo = np.min([(m - 6.0 * s).min(axis=0) for m, s in preds], axis=0)
    hi = np.max([(m + 6.0 * s).max(axis=0) for m, s in preds], axis=0)
    return lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, size)


def regression_total_variation(p: tuple[np.ndarray, np.ndarray], q: tuple[np.ndarray, np.ndarray], grid_size: int = 1024) -> float:
    """Mean over test points of `TV(p(y|x), q(y|x))`; `p`, `q` are `(mu, sd)` draws."""
    grid = _shared_grid([p, q], grid_size)
    gap = np.abs(_mixture_on_grid(*p, grid) - _mixture_on_grid(*q, grid))
    return float(0.5 * np.mean(np.trapezoid(gap, grid, axis=1)))


def regression_kl_by_chains(
    reference: tuple[np.ndarray, np.ndarray], chains: tuple[np.ndarray, np.ndarray], counts: Sequence[int], grid_size: int = 512
) -> dict[int, float]:
    """`KL(reference || first k chains)` of the predictive density, averaged over test points. `chains` is `(C, S, n)`."""
    mu, sd = chains
    flat = (mu.reshape(-1, mu.shape[-1]), sd.reshape(-1, sd.shape[-1]))
    grid = _shared_grid([reference, flat], grid_size)
    p = _mixture_on_grid(*reference, grid)
    out = {}
    for k in counts:
        q = _mixture_on_grid(mu[:k].reshape(-1, mu.shape[-1]), sd[:k].reshape(-1, sd.shape[-1]), grid)
        ratio = np.where(p > 0.0, np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)), 0.0)
        out[int(k)] = float(np.mean(np.trapezoid(p * ratio, grid, axis=1)))
    return out


# -- classification ------------------------------------------------------------------------


def agreement(p: np.ndarray, q: np.ndarray) -> float:
    """Share of points where two predictives `(n, K)` name the same class."""
    return float(np.mean(np.argmax(p, axis=-1) == np.argmax(q, axis=-1)))


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Mean total variation between two class predictives `(n, K)`."""
    return float(0.5 * np.mean(np.abs(np.asarray(p) - np.asarray(q)).sum(axis=-1)))


def ood_auroc(p_in: np.ndarray, p_out: np.ndarray) -> float:
    """AUROC of `1 - max_k p_k` as a detector of the second set. 0.5 is chance."""
    from scipy.stats import rankdata

    a, b = 1.0 - np.max(p_in, axis=-1), 1.0 - np.max(p_out, axis=-1)
    ranks = rankdata(np.concatenate([a, b]))
    return float((ranks[len(a) :].sum() - len(b) * (len(b) + 1) / 2.0) / (len(a) * len(b)))


def shift_curve(score: Callable[[np.ndarray], Any], x: np.ndarray, severities: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0), seed: int = 0) -> dict[float, Any]:
    """`score` at test inputs with Gaussian noise of each severity (in training standard deviations) added."""
    noise = np.random.default_rng(seed).normal(size=np.shape(x))
    return {float(s): score(np.asarray(x) + s * noise) for s in severities}


# -- mixing --------------------------------------------------------------------------------


def mixing_summary(weights: np.ndarray, functional: np.ndarray, threshold: float = 1.1) -> dict[str, float]:
    """R-hat of weights and of predictions `(C, N, D)`, with the share below `threshold`.

    Relabelled or sign-flipped hidden units give large weight R-hats for the same function, so only the
    functional numbers say whether the predictions converged."""
    from .diagnostics import rank_normalized_split_rhat

    out = {}
    for name, x in (("weight", weights), ("function", functional)):
        r = np.asarray(rank_normalized_split_rhat(x).rhat_per_dim)
        out |= {f"{name}_rhat_max": float(np.max(r)), f"{name}_rhat_ok": float(np.mean(r < threshold))}
    return out


def mode_coverage(probs: Sequence[float], n_chains: int) -> float:
    """Exact probability that `n_chains` independent chains visit every mode, mode `j` with probability `probs[j]`."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or not 1 <= len(p) <= 20 or np.any(p <= 0.0) or p.sum() > 1.0 + 1e-9:
        raise ValueError("probs must be 1 to 20 positive numbers with sum at most 1")
    total = 0.0
    for r in range(len(p) + 1):
        for missed in itertools.combinations(p, r):
            total += (-1.0) ** r * max(0.0, 1.0 - math.fsum(missed)) ** n_chains
    return float(min(1.0, max(0.0, total)))


def chains_to_visit_modes(probs: Sequence[float], confidence: float = 0.99) -> int:
    """Fewest independent chains that visit every mode with probability `confidence`.

    Wiese et al. bound this with Markov's inequality on the mean collection time. For their example
    `(0.57, 0.35, 0.08)` that asks for over 1200 chains; the exact count here is 56."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    hi = 1
    while mode_coverage(probs, hi) < confidence:
        hi *= 2
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if mode_coverage(probs, mid) >= confidence else (mid, hi)
    return hi
