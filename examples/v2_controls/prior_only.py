"""Negative control for Track O (Pass 2): returns N(0, I) draws and ignores the data.

It calls the oracle once (so its cost is not zero) and never uses the answer. On a prior-simulated
model whose prior is N(0, I) its coordinate ranks are uniform, which is exactly why SBC must use
data-dependent test quantities (log p(y | theta), log p(theta, y)): on those it fails. It must also
fail the 0.1-SD bench gate on every real posterior. Self-contained: NumPy only.
"""

from __future__ import annotations

import numpy as np

requires: list = []  # density only


def approximate(oracle, budget, rng):
    oracle.log_density(np.zeros(oracle.dim))
    n = int(max(2, budget.max_draws))
    return rng.standard_normal((n, oracle.dim)), None
