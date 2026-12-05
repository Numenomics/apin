"""C1 adversarial control: degenerate non-positive inverse mass matrix.

Returns zero/negative entries in `inv_m`, which must be rejected by the C1 metric validation gate.
"""

from __future__ import annotations

import numpy as np

requires = ["grad"]


def adapt_metric(oracle, budget, rng):
    d = int(oracle.dim)
    x0 = np.zeros(d, dtype=np.float64)
    oracle.log_density_gradient(x0)
    bad_inv_m = np.ones(d, dtype=np.float64)
    bad_inv_m[0] = -1.0
    return {"eps": 0.25, "inv_m": bad_inv_m}, x0
