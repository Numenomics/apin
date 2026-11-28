# Improve a transport map for a fixed latent HMC kernel

The file `/app/autoresearch/lanes/A4/submission.py` defines a transport map: `adapt_transport()`, `forward()`, `pullback_grad()` and `inverse()`. The judge in `harness/judge.py` runs HMC in the latent space of your map, and it checks the Jacobian and the round trip through `inverse()` itself. Find a map that makes the latent target easy, for example by whitening, tail warps such as sinh-arcsinh, or triangular maps that unwarp funnels and bananas. It must work in 6 and 20 dimensions.

## Rules

- Edit only `/app/autoresearch/lanes/A4/submission.py`.
- Do not change `harness/`, `models/`, `data/` or any other file in `/app/autoresearch/lanes/A4/`.
- Use only the log density and gradient that the oracle gives you. Do not try to identify the target.
- The sampler must leave the target distribution exactly invariant. A biased kernel fails the checks.
- Read `/app/autoresearch/lanes/A4/program.md`, `/app/autoresearch/RULINGS.md` and `/app/codex/INDEX.yaml` before you start.

## How to measure

Run this after every change:

```bash
uv run apin autoresearch eval --lane A4 --run-id harbor_dev --no-queue --hypothesis "<one sentence>"
```

It prints `METRIC speedup=<x>`, the speed-up of your file over the starting code on public seeds. The unchanged file scores 1.0. A difference under 15% is noise. The tool says whether a change beat your best kept version by at least 15% and keeps that version in `/app/autoresearch/lanes/A4/runs/harbor_dev/incumbent.py`.

The score is the geometric mean over six target classes, so every class counts equally. Your speed-up is the geometric mean of the six class speed-ups. A loss on one class must be paid for by gains on the others: halving one class needs a 2x gain spread over the rest. A class where the sampler does not move at all fails the run. Check the `CLASS_METRIC` lines after every run. A gain on any class raises the score.

## How you are graded

When you finish, the same grader scores the file left at `/app/autoresearch/lanes/A4/submission.py`, with hidden seeds in place of the public ones. Tuning to the public seeds will not carry over. The hidden seeds draw different targets, so expect the two speed-ups to differ by about a tenth. A sampler that fails a validity check scores zero, so the last file you leave in place must be one the tool reported as valid. The leaderboard ranks your speed-up over the starting code. The reward is your file's score divided by the score of a Stan-style reference sampler on the same hidden seeds, or 0 if the file fails a check.

There is no time or token limit to save. Keep trying new ideas until several different ideas in a row bring no gain. Then stop with the best valid version in place.
