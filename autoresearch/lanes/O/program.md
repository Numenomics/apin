# Lane O: posterior approximators on Stan models

Lane O takes any posterior approximation method behind one function:

```python
requires = ["grad"]            # or [], ["grad", "hvp"], ["hvp"]; see "The oracle" below

def approximate(oracle, budget, rng):
    # oracle.dim, oracle.log_density(theta), oracle.log_density_gradient(theta), oracle.hvp(theta, v),
    # oracle.log_density_batch(thetas), oracle.log_density_gradient_batch(thetas)
    # budget.max_draws, budget.max_evaluations, budget.max_seconds
    return draws, log_weights  # draws (N, oracle.dim) unconstrained; log_weights (N,) or None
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

- `draws` are in the model's unconstrained space, with `2 <= N <= budget.max_draws`, all finite.
- `log_weights` may be `None` (equal weights). `-inf` is an exact zero weight. `NaN` and `+inf` are
  refused, and at least one weight must be finite.
- Every oracle call counts from the first one: initialization, warmup, optimization, training,
  sampling. The parent counts the calls; a run that passes `budget.max_evaluations` or
  `budget.max_seconds` is an error, even if it catches the exception.
- The file runs in a confined worker (Landlock + seccomp). It can read only itself. Imports are
  limited to NumPy, SciPy and a few standard modules (`harness/logdensity.py`, `check_imports`).

## Starting code

`start.py` (copied to `submission.py`) is Stan 2.37's diagonal windowed warmup and multinomial
NUTS, bounded by the budget. It is byte-identical to `harness/stan_warmup.py`; its docstring lists
where it differs from Stan.

`start_density_only.py` is the density-only baseline (`requires = []`, zero gradient calls):
adaptive random-walk Metropolis with Stan's initialization and windowed schedule, a regularized
dense covariance and a dual-averaged scale toward acceptance 0.234, then evenly thinned
sampling, all inside `max_evaluations`. A submission that declares `requires = []` (surrogate
DA-MCMC, gradient-free VI, ...) is paired with it, not with Stan NUTS: its speed-up is over
`start_density_only.py`, on the yardstick `<release>.density_only` (frozen record
`yardstick_density_only.json`), and is never compared with gradient submissions' speed-ups. To
start from it, copy it to `submission.py`.

## Running it

Iterate with a fast screen, then the official evaluation:

```bash
uv run apin autoresearch screen --lane O
uv run apin autoresearch eval --lane O --run-id <handle>_o --hypothesis "<one falsifiable sentence>"
```

`screen` runs `submission.py` (or `--submission FILE`) in the same confined worker on a few models
(default blr and eight_schools_noncentered, 2 replicates) at a small budget. It prints, for each
model and replicate, the budget, the oracle counts, the cost, the times and the largest functional
error in reference SDs. It gives no gate pass and no speed-up. Exit code 0: the diagnostic
completed; 1: the submission failed (`invalid`); 2: setup error (this machine cannot measure; no
verdict).

`uv run apin v2 eval-o --submission autoresearch/lanes/O/submission.py --models blr,gp_regr --reps 2`
runs the same diagnostic with your choice of models, replicates and budget (`--max-evals`,
`--max-draws`, `--max-seconds`).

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
