# Lane O: posterior approximators on Stan models (Pass 1, diagnostic only)

Lane O takes any posterior approximation method behind one function:

```python
requires = ["grad"]            # or [] for density-only; nothing else in Pass 1

def approximate(oracle, budget, rng):
    # oracle.dim, oracle.log_density(theta), oracle.log_density_gradient(theta)
    # budget.max_draws, budget.max_evaluations, budget.max_seconds
    return draws, log_weights  # draws (N, oracle.dim) unconstrained; log_weights (N,) or None
```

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

## Running it

```bash
uv run apin autoresearch screen --lane O --submission autoresearch/lanes/O/submission.py
uv run apin v2 eval-o --submission autoresearch/lanes/O/submission.py --models blr,eight_schools_noncentered --reps 2
```

Both take the host evaluation lock and print, for each model and replicate, the requested budget,
the oracle counts, the cost, the setup, candidate and scoring times, the largest functional
error in reference SDs and the functional it came from. Exit code 0 means the diagnostic
completed, 1 means the submission failed (`invalid`), 2 means this machine cannot measure the
models (a setup error, which says nothing about the submission).

## What Pass 1 does not do

Pass 1 is diagnostic only. Two replicates measure plumbing and runtime, not panel pass rates. It
does not declare a gate pass, a speed-up or a class-floor violation, and it freezes no score.
Those come in Pass 2, after the budgets and thresholds are calibrated. Do not describe a result
as correct, exact, unbiased or proven.
