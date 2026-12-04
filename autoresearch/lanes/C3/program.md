# Lane C3: nonlinear transport

Lane C3 changes one seam: a diffeomorphism `theta = T(z)` under which the parent's sampler runs
in a latent space. The submission defines only:

```python
requires = ["grad"]            # or [], ["grad", "hvp"], ["hvp"]; see "The oracle" below

def adapt_transport(oracle, budget, rng):     # budget.max_evaluations is the adaptation share
    return transport_tuning, z0               # z0 is a LATENT point

def forward(tuning, z):        return theta, log_abs_det_J
def pullback_grad(tuning, z, grad_theta):     return grad_z   # J^T grad_theta + grad_z log|det J|
def inverse(tuning, theta):    return z
```

**The oracle** (rulings R-003 and R-005). In `adapt_transport()`, every method below is billed by the parent, from the
first call:

| call | returns | cost per call |
|---|---|---|
| `oracle.log_density(theta)` | `lp` | 1 |
| `oracle.log_density_gradient(theta)` | `(lp, grad)`, `grad` of shape `(dim,)` | `r_grad` |
| `oracle.hvp(theta, v)` | `(lp, H v)`, `H` the Hessian of the log density | `r_hvp` |
| `oracle.log_density_batch(thetas)` | `lps` of shape `(B,)` | `B` |
| `oracle.log_density_gradient_batch(thetas)` | `(lps, grads)` of shapes `(B,)`, `(B, dim)` | `B * r_grad` |

- `requires` declares what you use: `[]` (density only), `["grad"]` (the default), `["grad", "hvp"]`
  or `["hvp"]` (HVP without gradients). A call you did not declare raises a capability error.
  `oracle.hess` is unpriced and always refused.
- `thetas` is a finite `(B, dim)` array, `1 <= B <= 16384` and at most 1 MiB. A batch is
  evaluated row by row, so it costs exactly what `B` scalar calls cost and gives bit-identical
  values; it only saves round trips to the parent. When the budget runs out in the middle of a
  batch, the call raises at that row and the rows before it stay billed.
- C3: only `adapt_transport()` gets the oracle. `forward`, `inverse` and `pullback_grad` run in a
  worker with no oracle.

`transport_tuning` must be a dict with a step size `"eps"` in `[1e-8, 10]` for the latent NUTS.
Defining `approximate`, `adapt`, `transition`, `adapt_metric` or `init_kernel` is refused.

## What the parent does

1. Runs `adapt_transport` in a confined worker against the replicate's counter (adaptation share:
   `max_evaluations - max(8, max_evaluations // 2)`).
2. Starts a new confined worker that holds only the frozen tuning and has no oracle. It answers
   `forward`, `inverse` and `pullback_grad` requests, one at a time.
3. Checks the transport at >= 32 points it picks with an RNG seeded from OS entropy, 3/4 in the bulk
   (`z ~ N(0, 0.7^2)`) and 1/4 in the tails (`z ~ N(0, 2.2^2)`), plus `z0`: round trips, the
   finite-difference Jacobian's log-determinant against `log_abs_det_J`, and `pullback_grad`
   against `J^T v + grad log|det J|`. Above 12 dimensions the full Jacobian runs on probes from
   every stratum (bulk, tail, visited) and the rest get a directional check. Any non-finite value
   is refused.
4. Runs unit-metric NUTS in z space on the same counter (`log p(T(z)) + log|det J(z)|`).
5. Starts one more fresh transform worker with the same frozen tuning. For every accepted latent
   state it must reproduce, bit for bit, the scored `T(z)`, the chain's `log p + log|det J|` and
   its pulled-back gradient (so the map may not change while it serves the chain). That worker
   then gets the probe checks again, at the visited latent states.

Draws (`T(z)`) are scored like Track O's: the same real-posterior panel and the same SBC.

## Starting code

`start.py` (copied to `submission.py`) is a diagonal affine whitening from Stan's warmup. Its
warmup core is a byte-for-byte copy of `harness/stan_warmup.py`.
`examples/v2_controls/c3_tail_defect.py` is a transport with a wrong log-determinant in its tails
only; the parent's probes reject it.

## Running it

Iterate with a fast screen, then the official evaluation:

```bash
uv run apin autoresearch screen --lane C3
uv run apin autoresearch eval --lane C3 --run-id <handle>_c3 --hypothesis "<one falsifiable sentence>"
```

`screen` runs `submission.py` (or `--submission FILE`) in the same confined worker on a few models
(default blr and eight_schools_noncentered, 2 replicates) at a small budget. It prints, for each
model and replicate, the budget, the oracle counts, the cost, the times and the largest functional
error in reference SDs. It gives no gate pass and no speed-up. Exit code 0: the diagnostic
completed; 1: the submission failed (`invalid`); 2: setup error (this machine cannot measure; no
verdict).

`uv run apin v2 eval --lane C3 --submission autoresearch/lanes/C3/submission.py --models blr --reps 2`
runs the same diagnostic with your choice of models and replicates.

`eval` runs the official panel of `autoresearch/real_gate.json` (blr, eight_schools_noncentered,
gp_regr, garch11 and low_dim_gauss_mix required at 12 replicates; eight_schools_centered,
lotka_volterra and lsat_model reported at 2 diagnostic replicates), fresh-data SBC
and the paired comparison with this lane's `start.py` on the same panel. Only outcome `passed`
has a speed-up: every required model passed the 0.1-SD bench gate at this budget, SBC passed
and no required model breaks the two-part 0.5x class floor. Frontier promotion requires at least
1.20x speed-up and a paired 95% lower CI bound `ci_low > 1.0`. `--models`,
`--reps` and `--seed` make a run exploratory: never kept, no speed-up. The speed-up `eval`
prints is your claim; an independent verifier (`apin autoresearch verify-next`) posts the
official `verified_speedup`. See `auto-research.md` for the whole loop.

A result is at most "passed the 0.1-SD bench gate at this budget"; never describe it as correct,
exact, unbiased or proven.
