"""Generate heavy-tailed mixtures and score them without hard assignments."""

import itertools
import json

import numpy as np
from scipy.special import fdtr, logsumexp
from scipy.stats import multivariate_t

from research.peers import N

GENERATION = 906271
LIMITS = {"mass": 0.08, "radial": 0.14, "sign": 0.16}
QUANTILES = np.array([0.1, 0.5, 0.9])


def cases(generation):
    d = 8
    rng = np.random.default_rng(generation)
    # Share coordinates inside a factorial block to isolate the three factors.
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    transform = np.diag(np.geomspace(0.65, 1.65, d)) @ rotation
    origin = 2 * rng.normal(size=d)
    for distance, weight, second in itertools.product((6, 12), (0.2, 0.5), (2.5, 12.0)):
        kind = "shared" if second == 2.5 else "different"
        yield (
            f"{kind}_gap{distance}_mass{weight}",
            {
                "d": d,
                "distance": distance,
                "weight": weight,
                "nu": [2.5, second],
                "transform": transform.tolist(),
                "center": origin.tolist(),
            },
        )


def independent(data, seed, n=N):
    rng = np.random.default_rng(seed)
    k = (rng.random(n) >= data["weight"]).astype(int)
    nu = np.asarray(data["nu"])[k]
    z = rng.normal(size=(n, data["d"])) * np.sqrt(nu / rng.chisquare(nu))[:, None]
    z[:, 0] += (k - 0.5) * data["distance"]
    return np.linalg.solve(data["transform"], z.T).T + data["center"]


def components(data, x):
    z = (x - data["center"]) @ np.asarray(data["transform"]).T
    delta = np.repeat(z[:, None, :], 2, axis=1)
    delta[:, :, 0] -= np.array([-0.5, 0.5]) * data["distance"]
    lp = np.stack(
        [
            multivariate_t.logpdf(delta[:, i], shape=np.eye(data["d"]), df=df)
            for i, df in enumerate(data["nu"])
        ],
        axis=-1,
    ).reshape(-1, 2)
    p = data["weight"]
    joint = lp + np.log([p, 1 - p])
    marginal = logsumexp(joint, axis=1)
    return delta, marginal, np.exp(joint - marginal[:, None])


def score(data, x):
    d = data["d"]
    if x.shape != (N, d) or not np.isfinite(x).all():
        raise ValueError("incomplete or nonfinite draws")
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        delta, _, r = components(data, x)
        mass = r.mean(axis=0)
        if np.any(mass <= 0):
            raise ValueError("no represented mass for a component")
        w = r / r.sum(axis=0)
        u = fdtr(d, data["nu"], np.sum(delta**2, axis=2) / d)
        radial = np.sum(w[:, :, None] * (u[:, :, None] <= QUANTILES), axis=0)
        signs = np.sum(w[:, :, None] * (delta > 0), axis=0)
        errors = {
            "mass": float(abs(mass[0] - data["weight"])),
            "radial": float(np.max(abs(radial - QUANTILES))),
            "sign": float(np.max(abs(signs - 0.5))),
        }
    if not np.isfinite(list(errors.values())).all():
        raise ValueError("nonfinite error")
    return {
        "mass": mass.tolist(),
        "radial": radial.tolist(),
        "sign_errors": np.max(abs(signs - 0.5), axis=1).tolist(),
        "errors": errors,
        "accurate": all(errors[k] <= v for k, v in LIMITS.items()),
    }


def check_oracle(folder, data):
    """Check Stan against SciPy log ratios and analytic mixture gradients."""
    import bridgestan

    model = bridgestan.StanModel(
        str(folder / "posterior_model.so"), data=json.dumps(data)
    )
    x = independent(data, 491, 32)
    delta, lp, r = components(data, x)
    nu = np.array(data["nu"])
    factor = -(nu + data["d"]) / (nu + np.sum(delta**2, axis=2))
    grad = np.sum((r * factor)[:, :, None] * delta, axis=1) @ data["transform"]
    values = [model.log_density_gradient(np.ascontiguousarray(v)) for v in x]
    other = np.array([v[0] for v in values])
    np.testing.assert_allclose(other - other[0], lp - lp[0], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose([v[1] for v in values], grad, atol=1e-9, rtol=1e-9)
    return model
