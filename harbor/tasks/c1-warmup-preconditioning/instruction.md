# Improve the warmup metric of the fixed Stan NUTS sampler

The file `/app/autoresearch/lanes/C1/submission.py` defines `adapt_metric(oracle, budget, rng)`, which returns a metric (diagonal, dense Cholesky or low rank plus diagonal), a step size and a start point. The harness then samples with trusted Stan 2.37 multinomial NUTS under your metric, on the same evaluation counter. Make the adaptation better and cheaper, so the fixed sampler gets more effective samples per unit of cost.

## Rules

- Edit only `/app/autoresearch/lanes/C1/submission.py`.
- Do not change `harness/`, `models/`, `data/` or any other file in `/app/autoresearch/lanes/C1/`.
- Use only what the oracle gives you (`log_density`, `log_density_gradient`, `dim`). Do not try to identify the model or read anything but your own file: the file runs in a confined worker that can read only itself.
- Every oracle call is charged. Going past the evaluation budget or the wall-clock allowance per replicate fails the run.
- Read `/app/autoresearch/lanes/C1/program.md` (the exact interface and rules), `/app/autoresearch/RULINGS.md` and `/app/codex/INDEX.yaml` before you start.

## How to measure

A quick diagnostic (no verdict, a few minutes):

```bash
uv run apin autoresearch screen --lane C1 --no-queue
```

The official measurement, after every change that the screen accepts:

```bash
uv run apin autoresearch eval --lane C1 --run-id harbor_dev --no-queue --hypothesis "<one sentence>"
```

It runs your file on the release panel of real Stan models (`autoresearch/real_gate.json`) at the public seed: a required model counts only when it passed the 0.1-SD bench gate at this budget (every functional within 0.1 posterior SD of the reference), every required model must count, fresh-data simulation-based calibration (SBC) must pass. It then prints `METRIC speedup=<x>`: the geometric mean over the required models of your ESS_eff per unit of evaluation cost divided by the starting code's, on the same panel. The unchanged file scores 1.0. A difference under 20% is noise. A file with any required model under 0.5x of the starting code breaks the class floor and counts as no gain, whatever its speed-up. The tool keeps your best version in `/app/autoresearch/lanes/C1/runs/harbor_dev/incumbent.py`. One run takes a long time on 2 cores; use `--models <name> --reps 3` for quicker exploratory runs (never kept).

## How you are graded

When you finish, the verifier runs the same evaluation on the file left at `/app/autoresearch/lanes/C1/submission.py`, at a hidden panel seed. Tuning to the public seed will not carry over. The reward is your paired speed-up over the starting code on the hidden panel when every check passes; it is 0 if any required model fails the 0.1-SD bench gate, SBC fails, the file breaks its interface or budget, or a required model falls under 0.5x of the starting code. So the last file you leave in place must be one the tool reported as passing.

There is no time or token limit to save. Keep trying new ideas until several different ideas in a row bring no gain. Then stop with the best passing version in place.
