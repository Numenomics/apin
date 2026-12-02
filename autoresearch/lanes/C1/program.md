# Lane C1: warmup and preconditioning (Pass 3)

Lane C1 changes one seam: how the sampler adapts its metric and step size. The submission defines
only this function (and optionally `requires`):

```python
requires = ["grad"]            # or [] for density-only adaptation

def adapt_metric(oracle, budget, rng):
    # oracle.dim, oracle.log_density(theta), oracle.log_density_gradient(theta)
    # budget.max_draws, budget.max_evaluations (the adaptation share), budget.max_seconds
    return metric_tuning, x0
```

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
and the same data-dependent 3-family SBC.

## Starting code

`start.py` (copied to `submission.py`) is Stan's windowed diagonal warmup. Its warmup core is a
byte-for-byte copy of `harness/stan_warmup.py`.

## Running it

```bash
uv run apin autoresearch screen --lane C1 --submission autoresearch/lanes/C1/submission.py
uv run apin v2 eval --lane C1 --submission autoresearch/lanes/C1/submission.py --models blr --reps 2
```

Exit code 0: the diagnostic completed; 1: the submission failed; 2: setup error (no verdict).
Pass 3 is diagnostic: it freezes no score. A result is at most "passed the 0.1-SD bench gate at
this budget"; never describe it as correct, exact, unbiased or proven.
