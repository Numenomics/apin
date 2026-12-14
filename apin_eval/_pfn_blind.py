"""Prospective raw-table stress cases, separate from the registered PPD splits.

Only one neutral design carries X and Q. Identifiers preserve query order and
the latent flag specifies the estimand. Neither identifies the data generator.
"""

from __future__ import annotations

import numpy as np

from ._pfn_laws import frozen
from ._pfn_tasks import Design, HiddenTruth, PredictInput, kernel

BLIND_TARGETS = (
    "blind_gp_matern",
    "blind_duplicate_latent",
    "blind_hetero_heavy",
    "blind_ar_shift",
)


def _table(x, y, q, latent=False):
    n, m, p = len(y), len(q), x.shape[1]
    return PredictInput(
        (Design(x, q, np.zeros(p), np.ones(p)),),
        y,
        np.ones(n),
        np.ones(m),
        np.zeros(n),
        np.zeros(m),
        np.zeros(n),
        np.zeros(m),
        np.arange(m),
        model="tabular",
        latent=latent,
        auto_discover=True,
    )


def media_tables(r):
    """Return raw time and channel histories, stacking policy before base for a contrast."""

    def rows(times, windows):
        return np.column_stack((times, windows.reshape(len(times), -1)))

    x = rows(r.times, r.lags)
    q = rows(r.query_times, r.query_lags)
    if r.latent and r.policy_lags is not None:
        q = np.vstack((rows(r.query_times, r.policy_lags), q))
    return x, q


def as_blind_tabular(request):
    """Strip priors, engineered features, precision, group and likelihood declarations."""
    r, d = request, request.bank[0]
    if r.binary or (r.latent and r.policy_lags is not None):
        raise ValueError("the blind track requires a single continuous raw-table estimand")
    x, q = d.x, d.q
    if r.lags is not None:
        x, q = media_tables(r)
    elif r.model == "gp":
        x, q = r.times[:, None], r.query_times[:, None]
    elif r.raw_columns is not None:
        x, q = x[:, r.raw_columns], q[:, r.raw_columns]
    elif np.any(r.groups) or np.any(r.query_groups):
        x = np.column_stack((x[:, 1], r.groups))
        q = np.column_stack((q[:, 1], r.query_groups))
    return _table(x, r.y, q, r.latent)


def generate_blind_task(family, rng, *, n=48, m=8):
    """Generate an independent prospective task with no v1 reference or training split."""
    if family not in BLIND_TARGETS:
        raise KeyError(family)
    if n < 2 or m < 2:
        raise ValueError("need at least two context and two query rows")
    design, param, noise = np.random.default_rng(rng).spawn(3)
    size = n + m
    latent = family == "blind_duplicate_latent"
    if family == "blind_gp_matern":
        x = design.uniform(-2, 2, size)
        cov = kernel(x, x, "matern32", param.uniform(0.2, 0.8))
        y = np.linalg.cholesky(cov + 0.01 * np.eye(size)) @ noise.normal(size=size)
        x = x[:, None]
    elif latent:
        x = design.normal(size=(size, 2))
        x[n + 1 :: 2] = x[n::2][: m // 2]
        y = np.sin(x @ param.normal(size=2)) + param.normal() * x[:, 0] * x[:, 1]
        y[:n] += noise.normal(scale=0.3, size=n)
    elif family == "blind_hetero_heavy":
        x = design.uniform(-2, 2, (size, 2))
        scale = 0.05 + 0.25 * (x[:, 0] + 1) ** 2
        y = x @ param.normal(size=2) + scale * noise.standard_t(2.5, size)
    else:
        z = design.normal(size=size)
        z[n:] += 1.5
        x = np.column_stack((np.arange(size) / n, z))
        rho = param.uniform(0.65, 0.95)
        residual = noise.normal(scale=0.25, size=size)
        for i in range(1, size):
            residual[i] += rho * residual[i - 1]
        y = x @ param.normal(size=2) + residual
    return _table(x[:n], y[:n], x[n:], latent), HiddenTruth(family, frozen(y[n:]), latent=latent)
