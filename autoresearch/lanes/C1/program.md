# Lane C1: warmup and preconditioning

Lane C1 changes one seam: how the sampler adapts its metric and step size. The submission defines
only this function (and optionally `requires`):

```python
requires = ["grad"]            # or [], ["grad", "hvp"], ["hvp"]; see "The oracle" below

def adapt_metric(oracle, budget, rng):
    # oracle.dim, oracle.log_density(theta), oracle.log_density_gradient(theta), oracle.hvp(theta, v),
    # oracle.log_density_batch(thetas), oracle.log_density_gradient_batch(thetas)
    # budget.max_draws, budget.max_evaluations (the adaptation share), budget.max_seconds
    return metric_tuning, x0
```

**The oracle** (rulings R-003 and R-005). Every method below is billed by the parent, from the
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

`metric_tuning` is one of:

| kind | keys |
|---|---|
| diagonal | `{"eps": e, "inv_m": (d,)}`, all entries > 0 |
| dense Cholesky | `{"eps": e, "inv_m_chol": (d, d)}`, lower-triangular, positive diagonal, `M^{-1} = L L^T` |
| low rank + diagonal | `{"eps": e, "inv_m_diag": (d,), "low_rank_u": (d, k), "low_rank_eigs": (k,)}`, `U^T U = I`, eigs > 0 |

with `eps` finite in `[1e-8, 10]`, and `x0` a finite start point of shape `(d,)` in the model's
unconstrained space. Defining `approximate`, `adapt`, `transition`, `init_kernel` or
`adapt_transport` is refused.

## What the parent does

1. Runs `adapt_metric` in a confined worker. Every oracle call is charged to the replicate's
   counter, which allows the adaptation share: `max_evaluations - max(8, max_evaluations // 2)`.
   Going past it is the submission's failure, even if it catches the exception.
2. Revalidates the metric (schema, shapes, finiteness, triangularity, `eps`; a low-rank `U` must
   be orthonormal to 1e-8 and is then replaced by an exactly orthonormal basis of its span, and
   its eigenvalues must lie in [1e-8, 1e8], the range the sampler resolves) and
   `x0` (shape, finiteness), and evaluates `x0` itself on the same counter: a start point is
   never unbilled, and a non-finite one is refused.
3. Samples with trusted Stan 2.37 multinomial NUTS under the metric, in the parent, on the same
   counter, with Track O's budget-safe schedule (no draw is padded and no trajectory is cut).

The draws are scored exactly like Track O's: the same real-posterior panel, the same functionals
and the same data-dependent 5-family SBC.

## Starting code

`start.py` (copied to `submission.py`) is Stan's windowed diagonal warmup. Its warmup core is a
byte-for-byte copy of `harness/stan_warmup.py`.

## Running it

Iterate with a fast screen, then the official evaluation:

```bash
uv run apin autoresearch screen --lane C1
uv run apin autoresearch eval --lane C1 --run-id <handle>_c1 --hypothesis "<one falsifiable sentence>"
```

`screen` runs `submission.py` (or `--submission FILE`) in the same confined worker on a few models
(default blr and eight_schools_noncentered, 2 replicates) at a small budget. It prints, for each
model and replicate, the budget, the oracle counts, the cost, the times and the largest functional
error in reference SDs. It gives no gate pass and no speed-up. Exit code 0: the diagnostic
completed; 1: the submission failed (`invalid`); 2: setup error (this machine cannot measure; no
verdict).

`uv run apin v2 eval --lane C1 --submission autoresearch/lanes/C1/submission.py --models blr --reps 2`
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
