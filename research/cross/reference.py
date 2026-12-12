"""Factorized integration for two development models. No posterior draws used."""

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, log_expit, roots_legendre

from research.peers import N

CASES = {"logistic": [0, 2, 4, 8, 11, 12], "poisson": [0, 1, 2, 5, 11, 30]}
SEEDS = (147, 258, 369, 481, 592, 603, 714, 825)
MU, SD = -0.3, 0.65
TOL = 2e-5


def jobs():
    q, r = np.linalg.qr(np.random.default_rng(16016).normal(size=(7, 7)))
    q *= np.sign(np.diag(r))
    for name, y in CASES.items():
        for label, rotation in [("native", np.eye(7)), ("rotated", q)]:
            yield (
                f"{name}_{label}",
                {
                    "d": 7,
                    "counts": int(name == "poisson"),
                    "y": y,
                    "rotation": rotation.tolist(),
                },
            )


def normal(z):
    return np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)


def likelihood(theta, y, counts):
    if counts:
        return theta * y - 4 * np.exp(theta)
    return theta * y - 12 * np.logaddexp(0, theta)


def simpson_grid(bound, intervals):
    x = np.linspace(-bound, bound, intervals + 1)
    weights = np.full_like(x, 2.0)
    weights[1::2] = 4
    weights[[0, -1]] = 1
    return x, weights * (2 * bound / intervals / 3)


def marginal(grid, x, density, weights):
    # density includes the change of variables from x to the uniform grid.
    cdf = cumulative_simpson(density, x=grid, initial=0)
    np.testing.assert_allclose(cdf[-1], 1, rtol=0, atol=1e-10)
    if np.min(np.diff(cdf)) < -1e-12 or not np.isfinite(cdf).all():
        raise ValueError("nonmonotone CDF")
    p = np.r_[0.01, 0.99, (np.arange(N) + 0.5) / N]
    interior = (cdf > 1e-6) & (cdf < 1 - 1e-6)
    quantile = PchipInterpolator(cdf[interior], x[interior], extrapolate=False)(p)
    return {
        "mean": float((weights * density) @ x),
        "second": float((weights * density) @ (x**2)),
        "tails": quantile[:2].tolist(),
        "quantiles": quantile[2:].tolist(),
    }


def physical(y, counts, fine):
    # Use sinh for resolution near the neck, with tails on both sides.
    z, wz = simpson_grid(9 if fine else 7.5, 2400 if fine else 1200)
    s = MU + SD * z
    w, ww = simpson_grid(
        np.arcsinh((192 if fine else 96) / 0.04), 16384 if fine else 8192
    )
    x, dx = 0.04 * np.sinh(w), 0.04 * np.cosh(w)
    like = np.exp(likelihood(x[:, None], np.asarray(y), counts))
    inv = np.exp(-s[:, None])
    kernel = normal(inv * x) * inv
    factors = kernel @ (like * (ww * dx)[:, None])
    joint = normal(z) * factors.prod(axis=1)
    norm = wz @ joint
    density = joint / norm
    marginals = [marginal(z, s, density, wz)]
    mix = kernel.T @ ((wz * density)[:, None] / factors)
    for pdf in (mix * like * dx[:, None]).T:
        marginals.append(marginal(w, x, pdf, ww))
    conditional = (kernel @ (like * (ww * dx * x)[:, None])) / factors
    means = np.column_stack((s, conditional))
    cross = means.T @ (means * (wz * density)[:, None])
    np.fill_diagonal(cross, [m["second"] for m in marginals])
    return float(np.log(norm)), marginals, cross


def noise_moments(y, counts):
    # Independent quadrature in standard normal noise z, theta = exp(s) z.
    # Split near zero so a large scale still resolves the likelihood peak.
    a, ws = roots_legendre(256)
    s = MU + SD * 9 * a
    b, wb = roots_legendre(48)
    ends = np.exp2(np.arange(-13, 4, dtype=float))
    left = np.r_[0, ends[:-1]]
    width = (ends - left)[:, None]
    pos = (left[:, None] + width * (b + 1) / 2).ravel()
    weight = (width * wb / 2).ravel()
    z = np.r_[-pos, pos]
    weights = normal(z) * np.tile(weight, 2)
    theta = np.exp(s[:, None]) * z
    joint = ws * 9 * normal(9 * a)
    moments = [[s, s**2]]
    for k in y:
        if counts:
            # At huge positive theta the Poisson probability rounds to zero.
            with np.errstate(over="ignore"):
                logp = k * theta - np.exp(theta + np.log(4))
        else:
            logp = k * log_expit(theta) + (12 - k) * log_expit(-theta)
        mass = weights * np.exp(logp)
        den = mass.sum(axis=1)
        joint *= den
        moments.append([(mass * theta**p).sum(axis=1) / den for p in (1, 2)])
    weights = joint / joint.sum()
    moments = np.asarray(moments)
    raw = moments @ weights
    cross = (moments[:, 0] * weights) @ moments[:, 0].T
    np.fill_diagonal(cross, raw[:, 1])
    return np.log(joint.sum()), raw, cross


def reference(y, counts):
    rough, coarse, rough_cross = physical(y, counts, False)
    norm, fine, cross = physical(y, counts, True)
    alternate, moments, alt_cross = noise_moments(y, counts)
    errors = {
        "log_norm": max(abs(norm - rough), abs(norm - alternate)),
        "cross": max(np.max(abs(cross - rough_cross)), np.max(abs(cross - alt_cross))),
        "noise_moments": np.max(
            abs(moments - [[m["mean"], m["second"]] for m in fine])
        ),
    }
    for key in ("mean", "second", "tails", "quantiles"):
        errors[key] = np.max(
            abs(np.asarray([m[key] for m in coarse]) - [m[key] for m in fine])
        )
    if not all(np.isfinite(e) and e <= TOL for e in errors.values()):
        raise ValueError(f"unresolved reference: {errors}")
    mean = [m["mean"] for m in fine]
    return {
        "log_norm": norm,
        "errors": errors,
        "marginals": fine,
        "covariance": (cross - np.outer(mean, mean)).tolist(),
    }


def analytic(x, data):
    q = np.asarray(data["rotation"])
    s, *effects = q @ x
    t, y = np.asarray(effects), np.asarray(data["y"])
    sq = np.exp(-2 * s) * (t @ t)
    val = (
        -0.5 * (((s - MU) / SD) ** 2 + sq)
        - 6 * s
        + likelihood(t, y, data["counts"]).sum()
    )
    rates = 4 * np.exp(t) if data["counts"] else 12 * expit(t)
    grad = np.r_[-(s - MU) / SD**2 - 6 + sq, y - rates - np.exp(-2 * s) * t]
    return val, q.T @ grad
