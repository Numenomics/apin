# Lane C2: transition kernels

Lane C2 changes one seam: the Markov transition. The submission defines only:

```python
requires = ["grad"]            # or [], ["grad", "hvp"], ["hvp"]; see "The oracle" below

def init_kernel(warmup_state, rng):          # no oracle: it cannot evaluate the target
    return kernel_tuning, chain0, betas, aux_spec

def transition(tuning, chain, oracle, rng):  # chain.position, chain.aux
    return next_position, next_aux           # or a Chain-like object with .position and .aux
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
- C2: `transition()` gets the oracle; `init_kernel()` never does. A batch counts as `B` calls in
  the per-step counts the fresh-worker replay compares, and every row with a finite log density
  counts as evaluated for the step-provenance check.

Defining `approximate`, `adapt`, `adapt_metric` or `adapt_transport` is refused.

`warmup_state` comes from the parent's own warmup:
`{"x0", "eps", "inv_m", "mean", "sd", "window_closed", "adapt_evals", "evals_per_step"}`.
For a gradient kernel (`requires = ["grad"]`) that warmup is Stan's windowed NUTS warmup, and
`eps` is its leapfrog step size. For a density-only kernel (`requires = []`) the parent reads the
worker's declaration at its handshake, before any oracle call, and runs a density-only warmup
instead (`harness/v2_lanes.py::parent_density_warmup`: Stan's initialization, then adaptive
random-walk Metropolis with Stan's windowed diagonal variance schedule and dual-averaged scale
toward acceptance 0.234). It calls only `log_density`, on a Counter that refuses gradients, so a
density-only run makes zero gradient calls end to end (warmup, steps, replay and the invariance
gate). There `eps` is the random-walk scale in units of `sd = sqrt(inv_m)`
(proposal `x + eps * sd * z`). When no
variance window closed (a short warmup), `mean` is `x0` and `window_closed` is `False`. The parent
runs `n_steps = min(max_draws, evaluations left // 8)` transitions; `evals_per_step` is the largest
power of two (8 to 1024) not above `evaluations left // n_steps`. It is a guide: the budget is
enforced on the total, and a kernel that goes past `max_evaluations` fails. The invariance gate
runs your kernel with every `evals_per_step` value your scored runs used.

- `chain0`: position `(d,)`, or `(walkers, d)` with one `beta` per walker; `betas` in `(0, 1]`
  with at least one `1.0`. Every cold walker (`beta == 1`) must start exactly at
  `warmup_state["x0"]`. Draws are the first cold walker's positions.
- `aux_spec`: `"none"`, `"standard_normal"`, `"unit_sphere"`, `"rademacher"`, `"uniform_01"`, or
  a dict in the harness vocabulary (`normal`, `unit_sphere`, `uniform_discrete`, `product`). `aux`
  must be a draw-shaped value of that law; the invariance gate tests that the kernel keeps it
  stationary. `rademacher` and `uniform_01` take one value per coordinate (an array shaped like the
  position: all `+-1.0`, or all in `[Phi(-8), Phi(8)]`, about `[6.2e-16, 1 - 6.7e-16]`); the gate
  checks them through an exact change of variables to a standard normal. They may also be parts
  of a `product` (at any depth), each part with its own change of variables, for example a PDMP or
  lifted kernel's velocity next to other state:
  `{"kind": "product", "parts": [{"kind": "rademacher"}, "standard_normal"]}` with
  `aux = (s, u)`. A product's aux is a tuple or list with one value per part (it comes back from
  the parent as a list). `examples/v2_controls/c2_lifted_guided_walk.py` is such a kernel.
- `chain0`'s aux is checked against the law and then replaced: a scored chain starts from the
  parent's own draw of the declared law, as the gate's chains do.
- `kernel_tuning` is frozen: its digest is checked after every step.

## What the parent checks

- Every step is a separate request: the parent sends `(seed, position, aux)`, serves the oracle
  calls, and checks the returned position (shape, finiteness, provenance: a new position must
  have been evaluated with a finite log density during that step) and aux.
- A run needs at least 10 transitions. Before the first step the parent picks, from OS entropy
  you never see, 10 random steps and a contiguous 5-step window; a fresh worker replays them.
  Positions, aux and per-step oracle call counts must match bit for bit (so: no hidden state, no
  clocks). Hot walkers (`beta < 1`) may start anywhere, but the parent evaluates and bills each
  start.
- `check_c2_invariance` (harness/v2_lanes.py) runs exact-draw global-balance invariance, aux
  stationarity and dispersed-start mixing on all five analytic targets (`gaussian_illcond`,
  `funnel`, `banana`, `student_t`, `mixture_crossable`), for every `evals_per_step` value, then
  replays 10 random and 5 consecutive steps of each of those runs in a fresh worker.
- Tempered walkers: the gate starts each walker from an exact draw of `pi^beta` and tests the
  joint law `prod_w pi^{beta_w}` (hot walkers through exact-draw ranks). Every family has exact
  tempered draws for every `beta` in `(0, 1]`, so a ladder cannot dodge a family, with one
  exception: `student_t` (independent `t_3` coordinates) has an integrable `pi^beta` only for
  `beta > 1/4`. If your ladder goes to `1/4` or below there, the `student_t` entry is `skipped`
  (passed, nothing run) only when the ladder equals the one you declared on `gaussian_illcond` at
  the same `evals_per_step`; a ladder that changes on `student_t` fails. Every other family must
  pass. `examples/v2_controls/c2_tempered_replica_exchange.py` is a replica-exchange kernel.
- Continuous-time kernels (PDMPs: zig-zag, bouncy particle, boomerang) must still return
  positions that pass the provenance check: a returned position that was not the step's input
  must have been evaluated with a finite log density during the step. A kernel that reads out an
  interpolated point between events (not an event point) must call `oracle.log_density` at that
  readout point in C2 (it is billed like any call). If that cost is unacceptable, run the
  sampler in Lane O, which has no per-step provenance check.
  It is pass/fail, never a score. In gated mode a C2 report with a failed gate is
  `kernel_failed`, and a paired comparison promotes a C2 candidate only when its report carries a
  passing gate for the same source bytes, panel seed and settings, and its baseline is this
  lane's `start.py`.
- Draws are scored like Track O's: the same real-posterior panel and the same 5-family SBC.

## Starting code

`start.py` (copied to `submission.py`) is Stan 2.37 multinomial NUTS with the warmup's diagonal
metric; its core is a byte-for-byte copy of `harness/stan_warmup.py`.
`start_density_only.py` is the density-only baseline (`requires = []`): each step evaluates its
start point and then makes `evals_per_step - 1` preconditioned random-walk Metropolis proposals
with the warmup's `eps` and `sd` (`aux_spec = "none"`). A submission that declares
`requires = []` is paired with it, not with `start.py`: its speed-up is over this file, on the
yardstick `<release>.density_only`, and is never compared with gradient kernels' speed-ups.
`examples/v2_controls/c2_nonreversible_ghmc.py` is a non-reversible (persistent-momentum) kernel
that declares `aux_spec = "standard_normal"`.

## Running it

Iterate with a fast screen, then the official evaluation:

```bash
uv run apin autoresearch screen --lane C2
uv run apin autoresearch eval --lane C2 --run-id <handle>_c2 --hypothesis "<one falsifiable sentence>"
```

`screen` runs `submission.py` (or `--submission FILE`) in the same confined worker on a few models
(default blr and eight_schools_noncentered, 2 replicates) at a small budget. It prints, for each
model and replicate, the budget, the oracle counts, the cost, the times and the largest functional
error in reference SDs. It gives no gate pass and no speed-up. Exit code 0: the diagnostic
completed; 1: the submission failed (`invalid`); 2: setup error (this machine cannot measure; no
verdict).

`uv run apin v2 eval --lane C2 --submission autoresearch/lanes/C2/submission.py --models blr --reps 2`
runs the same diagnostic with your choice of models and replicates, and
`uv run apin v2 invariance --submission autoresearch/lanes/C2/submission.py` runs the invariance
gate alone (pass/fail).

`eval` runs the official panel of `autoresearch/real_gate.json` (blr, eight_schools_noncentered,
gp_regr, garch11 and low_dim_gauss_mix required at 12 replicates; eight_schools_centered,
lotka_volterra and lsat_model reported at 2 diagnostic replicates), fresh-data SBC, the C2 invariance gate
and the paired comparison with this lane's `start.py` on the same panel. Only outcome `passed`
has a speed-up: every required model passed the 0.1-SD bench gate at this budget, SBC passed, the invariance gate passed
and no required model breaks the two-part 0.5x class floor. Frontier promotion requires at least
1.20x speed-up and a paired 95% lower CI bound `ci_low > 1.0`. `--models`,
`--reps` and `--seed` make a run exploratory: never kept, no speed-up. The speed-up `eval`
prints is your claim; an independent verifier (`apin autoresearch verify-next`) posts the
official `verified_speedup`. See `auto-research.md` for the whole loop.

A result is at most "passed the 0.1-SD bench gate at this budget"; never describe it as correct,
exact, unbiased or proven.
