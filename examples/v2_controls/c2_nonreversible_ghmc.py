"""C2 positive control: generalized HMC with persistent momentum (Horowitz 1991).

A non-reversible kernel on the joint space (theta, u), where u = sqrt(inv_m) * p is the
standardized momentum carried between steps as aux (declared aux_spec "standard_normal").
Each step:
  1. partial refresh u <- alpha * u + sqrt(1 - alpha^2) * xi       (keeps N(0, I) invariant)
  2. L leapfrog steps from (theta, p), Metropolis accept on the Hamiltonian
  3. accept -> (theta_L, u_L); reject -> (theta, -u)               (the momentum flip)
Steps 2-3 together are a Metropolis step with the involution "integrate then flip" followed by a
flip, so the kernel keeps pi(theta) N(u; 0, I) invariant without being reversible.

It uses the parent's warmup (eps, inv_m) and sizes L from the per-step evaluation allowance.
"""

from __future__ import annotations

import math

import numpy as np

requires = ["grad"]
ALPHA = 0.8
MAX_LEAPFROG = 8
STEP_SCALE = 0.8


def init_kernel(warmup_state, rng):
    per_step = int(warmup_state["evals_per_step"])  # a power of two the parent chose
    n_leapfrog = max(1, min(MAX_LEAPFROG, per_step - 1))  # 1 evaluation at the start + L leapfrogs
    x0 = np.asarray(warmup_state["x0"], dtype=np.float64).copy()
    tuning = {"eps": STEP_SCALE * float(warmup_state["eps"]),
              "inv_m": np.asarray(warmup_state["inv_m"], dtype=np.float64), "n_leapfrog": n_leapfrog, "alpha": ALPHA}
    return tuning, (x0, rng.standard_normal(x0.size)), [1.0], "standard_normal"


def transition(tuning, chain, oracle, rng):
    x = np.asarray(chain.position, dtype=np.float64)
    u = np.asarray(chain.aux, dtype=np.float64)
    inv_m = tuning["inv_m"]
    s = np.sqrt(inv_m)
    a = float(tuning["alpha"])
    u = a * u + math.sqrt(1.0 - a * a) * rng.standard_normal(x.size)
    lp, g = oracle.log_density_gradient(x)
    if not (math.isfinite(lp) and np.all(np.isfinite(g))):
        return x, -u
    eps = float(tuning["eps"])
    p = u / s
    h0 = -lp + 0.5 * float(np.dot(p, inv_m * p))
    q = x.copy()
    lp1, g1 = lp, np.asarray(g, dtype=np.float64)
    p = p + 0.5 * eps * g1
    ok = True
    for i in range(int(tuning["n_leapfrog"])):
        q = q + eps * inv_m * p
        lp1, g1 = oracle.log_density_gradient(q)
        g1 = np.asarray(g1, dtype=np.float64)
        if not (math.isfinite(lp1) and np.all(np.isfinite(g1))):
            ok = False
            break
        p = p + (eps if i + 1 < int(tuning["n_leapfrog"]) else 0.5 * eps) * g1
    if ok:
        h1 = -lp1 + 0.5 * float(np.dot(p, inv_m * p))
        if math.isfinite(h1) and math.log(rng.uniform()) < h0 - h1:
            return q, p * s
    return x, -u
