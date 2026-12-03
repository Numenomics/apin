"""Lane C2 density-only baseline: preconditioned random-walk Metropolis as a transition kernel.

The lane's entry points are
    init_kernel(warmup_state, rng) -> (kernel_tuning, chain0, betas, aux_spec)    (no oracle)
    transition(tuning, chain, oracle, rng) -> next chain   (a (position, aux) pair or Chain)

This file declares `requires = []`, so it calls only `oracle.log_density`, and the parent runs
its density-only warmup (harness/v2_lanes.py::parent_density_warmup: adaptive random-walk
Metropolis, no gradient anywhere in the run, replay and invariance gate included). That warmup
hands init_kernel the usual warmup_state keys ("x0", "eps", "inv_m", "mean", "sd",
"window_closed", "adapt_evals", "evals_per_step"), with `eps` the tuned random-walk scale in
units of sd = sqrt(inv_m). It is the starting code that density-only C2 kernels are paired with
(start_density_only.py, yardstick `<release>.density_only`), never Stan NUTS.

Each transition keeps no state between steps: it evaluates its start point once and then makes
evals_per_step - 1 random-walk Metropolis proposals x' = x + eps * sd * z, z ~ N(0, I), so a
step uses exactly evals_per_step evaluations (the parent's per-step allowance). Every proposal is
a Metropolis step that leaves the target invariant, so their composition does too; the kernel
has no auxiliary variable (aux_spec "none") and its tuning never changes after init_kernel.

The file uses NumPy and the standard library only and passes `logdensity.check_imports()`.
"""

from __future__ import annotations

import math

import numpy as np

requires = []


def init_kernel(warmup_state, rng):
    per_step = int(warmup_state["evals_per_step"])  # a power of two the parent chose, >= 8
    sd = np.asarray(warmup_state["sd"], dtype=np.float64)
    eps = float(warmup_state["eps"])
    if not (math.isfinite(eps) and eps > 0.0):
        eps = 2.38 / math.sqrt(max(1, sd.size))
    tuning = {"eps": eps, "sd": sd, "n_proposals": max(1, per_step - 1)}
    return tuning, (np.asarray(warmup_state["x0"], dtype=np.float64).copy(), None), [1.0], "none"


def transition(tuning, chain, oracle, rng):
    q = np.asarray(chain.position, dtype=np.float64)
    lp = float(oracle.log_density(q))
    if not math.isfinite(lp):
        return q, None
    scale = tuning["eps"] * np.asarray(tuning["sd"], dtype=np.float64)
    for _ in range(int(tuning["n_proposals"])):
        y = q + scale * rng.standard_normal(q.size)
        lpy = float(oracle.log_density(y))
        accept = math.exp(min(0.0, lpy - lp)) if math.isfinite(lpy) else 0.0
        if rng.uniform() < accept:
            q, lp = y, lpy
    return q, None
