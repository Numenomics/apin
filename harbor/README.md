# apin agent benchmark (Harbor suite)

This is a standardised, containerised benchmark for LLMs and coding agents, built on the [Harbor](https://harborframework.com) task format (`laude-institute/harbor`). Every model or agent gets the same frozen starting code, sealed container, network policy and hidden verifier seeds, so results within a release are comparable.

> Agent benchmark vs. open-ended autoresearch:
> - Agent benchmark (here, `harbor/`): evaluates LLMs and agent harnesses under fixed conditions (one model or agent, frozen starting code, a sealed container that can reach only the model provider). It is ranked by speed-up over the starting code.
> - Open-ended autoresearch (`autoresearch/` and [apin Flywheel](https://apin-flywheel.m0hawk.workers.dev)): evaluates the best posterior approximator produced by any process (multi-LLM councils, custom harnesses, human-in-the-loop), with strict rules only on the final artefact.

## Tasks

The benchmark is five speed-up tasks, one per lane `A0` to `A4`. The agent starts from frozen starting code and makes it faster. The grader (`harness/grade.py`) scores the final file at the standard configuration (dimensions 6 and 20, both budgets `H=150` and `H=1000`, 8 repeats) on hidden seeds. A file that fails an invariance, mixing or replay check is `invalid` and scores `0.0`. A purely statistical rejection counts only after the rejected target fails a targeted check on a second seed. A file whose efficiency on any class is under 0.5x of the starting code's is never a gain. See [Scoring](#scoring) for the rules.

> How `soft_min_eff` works in A0 to A4: the grader takes the geometric mean of the class efficiencies over the six scored classes (`gaussian_illcond`, `funnel`, `banana`, `hybrid_rosenbrock`, `student_t`, `mixture_crossable`). The field keeps its old name for compatibility. Every class counts equally, and the speed-up over the starting code is the geometric mean of the six class speed-ups. A loss on one class must be paid for by gains on the others: halving one class needs a 2x gain spread over the rest. A class where the sampler does not move at all still fails the trial. Before this rule the score was a power mean with $p = -4$, which followed the class with the lowest absolute efficiency alone (hybrid Rosenbrock for every sampler measured), so the other classes had no influence and the score was noisy. Check `by_class` / `CLASS_METRIC` after every edit: a gain on any class raises the score, and a loss on one must be made up elsewhere. The efficiency of a target is the ESS gained per cost unit by chains that start from exact draws and run 256 transitions (`harness/invariance.py::ess_gain`), so a chain that does not move scores nothing however cheap its steps are. See [What one target runs](#what-one-target-runs).

| Task | Lane | Starting code (`autoresearch/lanes/<LANE>/start.py`) | Stan-style reference (`tests/reference.py`) | Frontier (`tests/frontier.py`) |
|---|---|---|---|---|
| `a0-ground-up` | `A0` | A 43-line random-walk Metropolis stub | Stan 2.37 NUTS, diagonal metric (`stan-nuts-diag-2.37`) | A0 incumbent: windowed dense-whitened HMC + RWM |
| `a1-preconditioning` | `A1` | Low-rank Fisher geometric-mean metric (`adapt_metric`) | Stan's warmup, its step size and windowed diagonal variance handed to the judge's HMC (`stan-windowed-diag-metric-2.37`) | The starting code (no frontier under this measure yet) |
| `a2-funnel-dynamics` | `A2` | Diagonal HMC | Stan 2.37 NUTS (same file as A0) | The starting code (no frontier under this measure yet) |
| `a3-integrator-trajectory` | `A3` | Diagonal HMC (same code as A2) | Stan 2.37 NUTS (same file as A0) | The starting code (no frontier under this measure yet) |
| `a4-nonlinear-transport` | `A4` | Diagonal affine transport, median/MAD fit | Diagonal affine map fitted by Stan's warmup (`stan-windowed-diag-affine-2.37`) | The starting code (no frontier under this measure yet) |

## Scoring

One grader scores every sampler file: `harness/grade.py::score_file`. Three callers use it and differ only in the seed.

| Caller | Seeds | Divides by |
|---|---|---|
| The lane loop, `apin autoresearch eval` | public (`PUBLIC_SEED`, `PUBLIC_CONFIRMATION_SEED` in `harness/grade.py`) | the lane's yardstick, `autoresearch/lanes/<LANE>/yardstick.json` |
| The agent's own check inside a benchmark container | public, the same command | the same yardstick, shipped in the image |
| The verifier, `harbor/verify.py`, after the agent has finished | hidden (`HIDDEN_VERIFIER_SEED`, `HIDDEN_CONFIRMATION_SEED` in `harbor/verify.py`) | `tests/frozen_scores.json` |

The speed-up is the candidate's `soft_min_eff` divided by the frozen `soft_min_eff` of the starting code at the same configuration and seeds. It is deterministic for a given file. On the public seeds it is what the agent sees while it works. On the hidden seeds it is the leaderboard number. Tuning a sampler to the public seeds does not carry over.

The verifier scores only the candidate at run time. It divides the candidate's `soft_min_eff` by three denominators, each scored once on the hidden seeds and frozen in `tests/frozen_scores.json`:

| Field | Meaning |
|---|---|
| `reward` = `ref_speedup` | candidate / Stan-style reference. `0` if the candidate fails a check |
| `start_speedup` | candidate / starting code. The leaderboard ranks by this |
| `frontier_speedup` | candidate / the lane's frontier at freeze time (`null` if the frontier fails a check on the hidden seeds). The frontier is the lane's `submission.py`: the starting code until a file beats it by the margin on the hidden seeds |
| `gap_closed` | `log(candidate/start) / log(frontier/start)`: 0 = no better than the start, 1 = as good as the frontier. `null` unless the frontier is valid and ahead of the start |
| `outcome` | `invalid` (candidate failed Tier 0, a non-statistical Tier 1 check, or a statistical Tier 1 check and then the targeted check of the same target on the confirmation seed, see [Confirmation](#confirmation-of-failures-that-can-be-chance)), `unscorable` (candidate valid, but the starting code or the reference failed a check, so there is no ratio, reward 0, never a substituted 1x), `no_gain` (`start_speedup < 1.20`, or the candidate breaks the [class floor](#the-class-floor) whatever its speed-up), `improved` (`start_speedup >= 1.20`, `ref_speedup < 1`), `solved` (`start_speedup >= 1.20`, `ref_speedup >= 1`) |

`reward.json` (numbers only, for Harbor) holds `reward`, `passed`, `solved`, `improved`, `unscorable`, the three speed-ups, `gap_closed` (left out when null), `soft_min_eff`, `start_soft_min`, `reference_soft_min`, `frontier_soft_min`, `short_horizon_soft_min`, `long_horizon_soft_min`, `b2_max`, `overhead_ratio`, `confirmed` (1 when a confirmation run ran and passed), `improvement_margin`, `repeats`, `candidate_wall_s` and the `solution_*` code statistics. `details.json` adds `outcome`, `lane`, `task`, `config`, `judge_digest`, `confirmation` (`ran`, `passed`, `seed`, `failed_targets_first_run`, `failed_targets`, `targets`, `wall_s`, `efficiency_source`), `class_floor` (the reason, only when the candidate breaks the class floor), `reference` (`name`, `file`, `source`: `frozen` or `live`, `valid`), `denominators` (per denominator: `valid`, `source`, `sha256`, soft-mins, `by_class`, `per_repeat_soft_min`, `confirmation`, `error`), the candidate's `by_class` and `per_repeat_soft_min`, and `error` / `failed_targets` / `tier0_info` for an invalid candidate. Scores are rounded to 6 significant digits.

**Frozen scores.** `scripts/freeze_harbor_references.py` writes both kinds in one command. It scores each lane's `start.py` on the public seeds into `autoresearch/lanes/<LANE>/yardstick.json`, copies `autoresearch/lanes/<LANE>/submission.py` to `tests/frontier.py`, and scores `tests/baseline.py`, `tests/reference.py` and `tests/frontier.py` on the hidden seeds into `tests/frozen_scores.json`. Every score is keyed by lane, `judge_digest` (`harness.judge.judge_digest()`), the scoring config and the file's SHA-256. A yardstick also carries an id that changes when its key or its score changes, and every lane trial records that id. The verifier uses a frozen score only when the whole key matches and scores the file live otherwise (`source: "live"` in `details.json`), so a stale freeze only adds run time. The lane loop refuses to grade against a stale yardstick. Refreeze after any change to a module in the judge digest, to a `start.py`, to a reference or to a seed. `tests/test_harbor_scoring.py` fails until you do. The digest covers the modules that can change a score (`logdensity`, `ipc`, `sandbox`, `shapes`, `invariance`, `judge`, `grade`) and leaves out the lane loop's bookkeeping.

**Single source.** `autoresearch/lanes/<LANE>/start.py` is the starting code. `harbor/verify.py` is the verifier. `harbor/references/stan_core.py` plus one lane tail is the reference. `uv run python scripts/sync_harbor_tests.py` regenerates every `environment/baseline.py`, `tests/baseline.py`, `tests/verify.py` and `tests/reference.py` (`--check` reports drift, the scoring tests run it).

**Seeds.** The hidden seeds rotate with every release and are listed with the retired ones in `harbor/verify.py`. They are public once a release ships, because they are in that file. During a run the agent cannot read them: `harbor/` and `tests/` never enter the agent image, `tests/` reaches only the verifier container after the agent phase, and the agent's network is sealed. The public seeds are disjoint from every hidden one. A hidden seed has 128 random bits: a sampler is handed random generators seeded with hashes of the evaluation seed, the chain and the step, and a short seed could be found from such a hash by trying every seed.

**Isolation.** `tests/test.sh` runs `/app/.venv/bin/python -I /tests/verify.py` in the separate verifier container. It reads the candidate from the path in `--submission` (the task's `artifacts` entry, e.g. `/app/autoresearch/lanes/A0/submission.py`), copies it into a private temporary directory and scores it from there. The harness and interpreter come from the image. The denominators and frozen scores come from `/tests`.

### What one target runs

A Tier 1 pass is 8 separately seeded suites of 13 targets. For each target the grader (`harness/invariance.py::check_target_invariance`) runs `adapt()` once, freezes the tuning, and then runs two sets of chains.

| Chains | Start | Transitions | Used for |
|---|---|---|---|
| 48 | exact draws from the target | 256 (`K_STEPS`) | the stationarity tests and the efficiency |
| 24 | dispersed starts in the tails | 16 (`DISPERSED_STEPS`) | a gate only: the kernel must still move in the second half of these chains |

**Efficiency** is the ESS the 48 exact-start chains gain over their 256 transitions, divided by the cost of those transitions plus the amortised cost of `adapt()`. The dispersed chains are not scored and their cost is not in the efficiency.

**Why 256 transitions.** Up to this change the chains ran 16 transitions. A speed-up measured over 16 transitions differed from the same speed-up measured over 1,024 transitions by up to 29%. Over 128 transitions the difference was up to 20%, and over 256 it was up to 12%, which is inside the 20% margin. On the curved targets the efficiency per step is several times lower over long chains than over 16 steps, so 16 steps overstate what a longer run gains there.

**Stationarity reads.** The tests read every exact-start chain twice: after its last step, and after one odd earlier step. The earlier reads are spread over all odd steps of the chain with a random offset: chain c of n reads the odd step at position floor((c + u_c) * m / n) of the m odd steps, with u_c uniform on [0, 1) and drawn for each chain from a stream that is not handed to the sampler. Every part of the chain is read, and every odd step can be. Each read is tested at half the level.

**Random streams.** One seed per target sets the exact starts, the dispersed starts and every transition's random numbers. `adapt()` draws from a stream of its own. The generators handed to `adapt()` and `transition()` are seeded with a hash of the seed, phase, chain and step (`stream_key`), so their seed metadata does not show a sampler where it is. That holds on the hidden seeds. On the public seeds a sampler could work the keys out, and `RULINGS.md` R-003 bans that.

**Limits.** Each phase has a wall limit of 300 s per 48 x 16 exact-start or 24 x 16 dispersed transitions, so the 48 x 256 exact-start transitions of one target may take 4,800 s and the dispersed phase 300 s. `adapt()` has 300 s. A phase over its limit fails the target, and a timeout is not a statistical rejection.

**Parallel suites.** The 8 suites of a pass run in a pool of processes, 2 at a time by default. `APIN_SUITE_WORKERS` sets the number (1 runs them one by one). The count changes wall time only: the score of a file does not depend on it, and it is in no frozen key.

### The class floor

A speed-up is a geometric mean over classes, so a large gain on one class can pay for a large loss on another. The class floor limits that: a file whose efficiency on any class is under 0.5x of the starting code's efficiency on that class (`CLASS_FLOOR` in `harness/grade.py`) is never a gain, whatever its overall speed-up. `grade.class_floor_problem` names the worst class and its ratio, for example "hybrid_rosenbrock is 0.34x of the starting code, under the 0.5x class floor". The rule applies in three places.

- The lane loop never keeps such a trial (`discard_no_gain`, or `archive_only` when it sets a class record). The reason is in the trial row as `class_floor` and in the printed report.
- The verifier reports `no_gain` and puts the reason in `details.json` as `class_floor`. The reward is still the reference ratio.
- A frontier that is not the starting code must keep the floor against the starting code on the hidden seeds (the frontier rule below).

A file whose class efficiencies are missing or do not match the starting code's classes breaks the floor too, because the floor cannot be checked.

### Frozen scores of bench-v0.4.0

bench-v0.4.0 changes what efficiency measures, in three steps. Up to bench-v0.3.0 it was the error of late-window chain means from fixed dispersed starts. A chain that stayed at its start kept an ESS of about 0.14 on the banana and on hybrid Rosenbrock, so the score rewarded cheap steps over mixing. It is now the ESS gained by chains that start from exact draws. Up to bench-v0.3.0 the classes were also combined with a power mean ($p = -4$), which followed hybrid Rosenbrock alone. They are now combined with a geometric mean. And a chain is scored over 256 transitions, where it was 16. Speed-ups of the two releases are not comparable.

**Why 256 steps.** Thirteen samplers were run for 1,024 steps per chain and each chain was cut into windows of 16 to 1,024 steps, which gives the grader's quantity at every horizon from one run. The efficiency per step falls as the horizon grows and has not levelled off at 1,024 steps: on hybrid Rosenbrock the 1,024-step value is 7% to 29% of the 16-step value, on the funnel 12% to 48%, on the banana 22% to 79%. On Gaussians, mixtures and Student-t it is 0.6 to 1.5 times the 16-step value, with no common direction. The speed-up over the starting code moves less: it differed from its 1,024-step value by a factor of up to 1.29 at 16 steps, 1.20 at 128 steps, 1.12 at 256 steps and 1.12 at 512 steps. 256 is the shortest of these horizons at which every measured speed-up was within the margin of its 1,024-step value. The measurement ends at 1,024 steps and says nothing beyond. The score remains a measure over a finite horizon, and on the hardest targets no affordable horizon reaches the long-run rate.

Scores (`soft_min_eff`) at the standard configuration (dimensions 6 and 20, 8 repeats, 256 steps). The public yardstick is what `apin autoresearch eval` divides by. The other columns are the verifier's denominators on the hidden seeds.

| Lane | Public yardstick (id) | Starting code, hidden | Stan-style reference | reference / start | Frontier | frontier / start |
|---|---|---|---|---|---|---|
| A0 | 7.707e-4 (`A0-dd1f0555e6aa`) | 7.429e-4 | 1.493e-3 | 2.01 | 1.423e-3 | 1.91 |
| A1 | 2.119e-3 (`A1-1a782887727b`) | 1.910e-3 | 1.646e-3 | 0.86 | the starting code | - |
| A2 | 2.107e-3 (`A2-37fef6db4718`) | 2.323e-3 | 1.493e-3 | 0.64 | the starting code | - |
| A3 | 2.107e-3 (`A3-5d263206244d`) | 2.323e-3 | 1.493e-3 | 0.64 | the starting code | - |
| A4 | 2.431e-3 (`A4-54e400934683`) | 2.229e-3 | 1.659e-3 | 0.74 | the starting code | - |

**The frontier rule.** A lane's frontier (`autoresearch/lanes/<LANE>/submission.py`, frozen as `tests/frontier.py`) is its starting code, or a file that passes every check, beats the starting code by `IMPROVEMENT_MARGIN` on the hidden seeds and keeps the [class floor](#the-class-floor) there. `scripts/freeze_harbor_references.py` publishes nothing for a lane whose frontier breaks the rule and exits with status 1. The earlier frontiers of A1 to A4 were tuned to the measure of bench-v0.3.0 and fell behind their starting code under this one, so these four lanes start again from their starting code. The A0 frontier scores 1.91x of its starting code here. Its weakest class is the funnel at 0.70x, above the floor.

**The reference is below the starting code in A1 to A4.** The Stan-style reference scores 0.64x to 0.86x of the starting code there, so every file that passes every check, keeps the class floor and beats the starting code by the margin is `solved`, and `improved` cannot occur. In A0 the reference is 2.01x the random-walk starting code and above the A0 frontier. Class by class the A2 reference is 0.56x (hybrid Rosenbrock, Student-t) to 0.81x (mixture) of the starting code. The longer horizon did not change this picture: at 16 steps the four ratios were 0.65x to 0.89x.

**The starting codes pass on both seed sets.** Four of the eight distinct starting-code runs (four codes, since A2 and A3 share theirs, on the public and the hidden seeds) had one failure of a kind that can be chance, and the [targeted check](#confirmation-of-failures-that-can-be-chance) cleared each: a rank test for A0 on the public seeds and for A1 and A2 on the hidden seeds, and on the public seeds the dispersed-start movement gate for A1 on one hybrid Rosenbrock target in 20 dimensions. The A0 random-walk starting code draws one proposal in four at a tenth of its tuned step, so that it does not stand still on a narrow ridge.

**Run times.** One grader run of a single file on the hidden seeds (`wall_s` in `tests/frozen_scores.json`), as one process on a 24-core machine that ran about 23 such processes: 16 minutes for the A0 starting code, 44 to 52 minutes for the starting codes of A1 to A4, 35 minutes for the A0 frontier, 52 and 61 minutes for the references of A1 and A4, and 106 minutes for the NUTS reference. A lane trial or a verifier run takes the same work. With `APIN_SUITE_WORKERS=2`, the default, it takes about half that time on two free cores, and less with more workers on a larger host.

### A/A calibration of repeats and margin

`scripts/calibrate_harbor_noise.py` scored each lane's starting code and 8 copies of it at 8 repeats, with the grader's own rule, targeted check included. Each copy differs only in its random numbers (drawing k extra uniforms at the top of its adapt entry point and, in A0 and A2, of `transition()`). The score at R repeats is the geometric mean of the first R per-repeat scores. Ratio = copy score / starting-code score. A3 has the code of A2 and is not scored again. Results: `harbor/calibration/summary.json` and one JSON per file, each keyed to the judge digest and to the SHA-256 of the scored file.

| Repeats | A0 min to max | A1 min to max | A2 min to max | A4 min to max | Pooled p95 | Pooled max |
|---|---|---|---|---|---|---|
| 2 | 1.02 to 1.16 | 0.93 to 1.61 | 0.87 to 1.18 | 0.90 to 1.21 | 1.30 | 1.61 |
| 4 | 1.00 to 1.06 | 0.87 to 1.25 | 0.92 to 1.12 | 0.80 to 1.16 | 1.20 | 1.25 |
| 8 | 0.97 to 1.05 | 0.87 to 1.15 | 0.88 to 1.08 | 0.83 to 0.99 | 1.07 | 1.15 |

All eight ratios of a lane share one denominator, so the spread between two files is better read from the scores themselves. At 8 repeats the standard deviation of the log score over a starting code and its copies is 0.028 (A0), 0.081 (A1), 0.063 (A2) and 0.068 (A4). If two files vary independently, their log ratio has that figure times √2: 0.040, 0.115, 0.089 and 0.096. The widest pair of copies of one file is 1.32x apart (A1).

**The spread is wider than at 16 steps.** There the four figures per file were 0.035, 0.042, 0.028 and 0.017. Most of the spread now comes from two classes: the standard deviation of the log class efficiency over a starting code and its eight copies is 0.19 to 0.26 on the banana in A1, A2 and A4 (0.07 in A0) and 0.07 to 0.19 on hybrid Rosenbrock, against 0.04 to 0.11 on the other four. A chain that has not mixed in 256 steps gives a heavy-tailed estimate of how far its mean is off. In A1 and A4 a copy changes only the random numbers of `adapt()`, so their spread is the effect of the tuning that adaptation happened to find.

**`IMPROVEMENT_MARGIN = 1.20`, `REPEATS = 8`.** The margin is the smallest multiple of 0.05 that no copy reached and at which the measured spread gives a copy about one chance in twenty or less of counting as a gain, in every lane. Observed: of the 32 copies one scored 1.154x of its starting code, the next 1.083x, and none reached 1.20x. Projected, for a normal log ratio between two files that both pass: a copy clears 1.15 in 0% (A0), 11% (A1), 6% (A2) and 7% (A4) of comparisons, and 1.20 in 0%, 6%, 2% and 3%. In the same model a real gain of 20% clears the margin half the time. Whether the lane loop then keeps the file also depends on the class floor and on the best kept so far, and a simpler file is kept from 0.98x of the best. The lane loop and the verifier use the same number, and so does the Flywheel (`STEP_MARGIN`). The lane loop's tie band for the simplicity rule (2%, `TIE_BAND` in `harness/autoresearch.py`) sits inside the spread: two files within 2% of each other are indistinguishable, so the simpler one is kept. These rates are per comparison. A run that tries many variants on the same public seeds can still keep a lucky one, and the hidden seeds are the check on that.

**No copy is invalid.** 11 of the 32 copies had a failure of a kind that can be chance in their first pass, on 13 targets, and the targeted check cleared all 13: every one was a rejection by a stationarity test. Seven of the eleven are A4 copies rejected by the same rank test on the same target (the axis-aligned Gaussian of suite 6), which the starting codes of A1 and A2 also failed at first pass. The copies and those starting codes share the exact starting draws and the rank-reference draws of that target, so this is one unlucky batch counted many times. In the 16-step calibration before this one 9 of 32 copies were rejected at first pass. That calibration ran no confirmation.

**The class floor can veto a copy.** One of the 32 copies had a class under half of its starting code's: an A1 copy at 0.497x on the banana. Its score was 0.87x of the starting code, so the floor took no gain away here. The floor reads single classes, whose efficiencies spread far more than the score (see above), so it can fall on a file whose true efficiency on a class equals the starting code's. 32 copies with shared denominators do not give that rate. The floor stays at 0.5.

### Confirmation of failures that can be chance

The Tier 1 tests are statistical. A pass tests 104 targets at level 0.001 per target and test family, so a sampler that keeps the target is rejected by chance on some target now and then. The movement gate of the dispersed-start chains can fail by chance too: it reads the late steps of 24 chains started far in the tails, and a sampler that seldom moves out there shows no movement at all in some batches of 24. The A1 starting code did so on one hybrid Rosenbrock target in 20 dimensions (late movement 0 with 24 chains, 0.30 with 96 chains and the same tuning). When the candidate passes Tier 0 and every Tier 1 failure is of one of these kinds (`invariance rejected on …`, `rank test rejected on …`, or `stuck/identity kernel: late mean latent step …`), the grader checks each such target once more (`harness/grade.py::confirm_targets`).

| | First run | Targeted check |
|---|---|---|
| Target | suite r, position i | the same target object |
| `adapt()` | on the target's evaluation seed | on the same seed (`adapt_seed`), so the tuning is the one that was rejected |
| Starts and transitions | the target's evaluation seed | the seed the confirmation seed gives the same slot (`HIDDEN_CONFIRMATION_SEED` in the verifier, `PUBLIC_CONFIRMATION_SEED` in the lane loop) |
| Exact-start chains | 48 | 192 (`CONFIRM_CHAINS`) |
| Test level | 0.001 | 0.01 (`CONFIRM_ALPHA`) |
| Transitions | 256 | 256 |
| Dispersed-start chains | 24 x 16 transitions | 96 x 16 (`CONFIRM_DISPERSED`) |

The candidate is valid when every rejected target passes its targeted check. Any failure of that check, statistical or not, leaves it `invalid`. Tier 0 failures (lint, replay and the invariance smoke test), the other Tier 1 failures (zero measured gain on the exact-start chains, the adapt-cost cap, exceptions and timeouts in `adapt()` or `transition()`) and a missing file are `invalid` at once, with no check. A scored functional with zero measured gain on the exact-start chains is final at this budget: the file gained nothing in 48 x 256 transitions, so it has no efficiency to report.

The reasons for this form. A rejection is either chance in the 48 chains or a bias of that tuning on that target. New chains on the same tuning separate the two, and a second pass over other targets and other tunings would not. With four times the chains a bias of a given size is twice as many standard errors wide. The check tests one target where a pass tests 104, so the looser level of 0.01 keeps the nominal chance of a second false rejection by the stationarity tests near 2 in 100 per checked target (two test families, each at level 0.01; the movement gate and the limits are not in that figure) and makes the check more sensitive to a bias. The check costs four times the exact-start chains of one target. The earlier rule cost a second Tier 1 pass.

`details.json` lists every checked target under `confirmation.targets`: `repeat`, `index`, `family`, `dim`, `rotated`, the reason of the first run (`first`) and the reason of the targeted check (`confirm`, empty when it passed).

After a confirmed pass, the grader keeps the first run's efficiency numbers. The judge reports every target's efficiency even when a check fails (zeroing only the suite's score), so the grader rebuilds the score from those target efficiencies with the judge's formulas (`scores_from_targets`, checked against the judge on every passing run). Those numbers stay paired with the frozen denominators (`efficiency_source: first_run_paired`). If a target reported no positive efficiency in the first run, there is nothing paired to report: the result is `unscorable` (`efficiency_source: none`), because the targeted check measures no score that could be divided by denominators scored on the verifier seed. The same rule applies to a denominator scored live or frozen.

In the A/A calibration above the targeted check ran on 13 targets of 11 copies, and none failed it. That is the only measurement of it so far. Up to this change the confirmation was a second full Tier 1 pass on the confirmation seed. The table below was measured for that earlier rule at bench-v0.3.0 and is kept as a record.

| | Single pass | With the earlier confirmation (a second Tier 1 pass) |
|---|---|---|
| A/A copies `invalid` at 8 repeats (32 copies) | 6 (4 chance rejections, 2 stuck A0 stubs) | 3 (all the A0 RWM stub getting stuck: 2 at once, 1 in its confirmation run) |
| Chance rejections still `invalid` | 4 of 4 | 0 of 4 on their own account. The 4th copy then got stuck |
| False `invalid` rate of a valid sampler that does not get stuck | ≈ 12.5% per file (4/32), ≈ 49% chance of one per 5-task sweep | ≈ 1.6% per file (two independent rejections, 0.125², 8% at the 95% upper bound), ≈ 8% per sweep |

Data: `harbor/calibration/confirmation_rerun.json`. A sampler that gets stuck on some seeds, like the A0 RWM stub on hybrid Rosenbrock d=20, is still marked `invalid` because getting stuck is a real defect at that seed.

### How the reference compares with CmdStan

`scripts/compare_stan_reference.py` samples an ill-conditioned diagonal Gaussian (D=10, standard deviations 0.1 to 10) and Neal's funnel (D=10), written as Stan programs, with CmdStan 2.37.0 (on m0pad) and with the reference. Each run uses 64 chains × 1000 draws under three warmup settings: 100 warmup draws with the windows CmdStan prints for that budget passed explicitly (`windows`), plain `num_warmup=100` (`default`, where CmdStan never updates the metric) and 1000 warmup draws (`long`). Data: `harbor/calibration/cmdstan_comparison.json`.

| Target | Warmup | Sampler | Step size | Mean tree depth | Gradients / draw | ESS / gradient |
|---|---|---|---|---|---|---|
| Gaussian | windows | CmdStan (seed 2) | 0.659 (0.653) | 2.83 (2.83) | 6.7 (6.6) | 0.236 (0.254) |
| Gaussian | windows | reference | 0.635 | 2.87 | 6.8 | 0.205 |
| Gaussian | default | CmdStan (seed 2) | 0.114 (0.114) | 6.28 (6.26) | 132.1 (131.3) | 1.49e-3 (1.65e-3) |
| Gaussian | default | reference | 0.113 | 6.28 | 132.5 | 1.56e-3 |
| Gaussian | long | CmdStan (seed 2) | 0.710 (0.714) | 2.82 (2.81) | 6.5 (6.4) | 0.295 (0.293) |
| Gaussian | long | reference | 0.699 | 2.82 | 6.5 | 0.291 |
| Funnel | windows | CmdStan (seed 2) | 0.185 (0.161) | 4.09 (4.17) | 48.9 (55.3) | 1.38e-4 (1.04e-4) |
| Funnel | windows | reference | 0.170 | 3.99 | 45.2 | 9.6e-5 |
| Funnel | default | CmdStan (seed 2) | 0.364 (0.368) | 3.95 (3.96) | 38.2 (38.4) | 1.63e-4 (1.62e-4) |
| Funnel | default | reference | 0.371 | 3.99 | 39.3 | 2.92e-4 |
| Funnel | long | CmdStan (seed 2) | 0.114 (0.113) | 3.71 (3.84) | 30.7 (37.1) | 2.08e-4 (1.52e-4) |
| Funnel | long | reference | 0.121 | 3.81 | 33.9 | 1.69e-4 |

Step size, tree depth and gradients per draw agree within 4% on the Gaussian and within the spread of CmdStan's two seeds on the funnel. ESS per gradient on the Gaussian lies within CmdStan's seed spread with the default warmup and within 1.4% with the long one. With the 100-draw windows the reference is 13 to 19% below CmdStan's two seeds (which differ from each other by 8%). Funnel ESS (a few hundred effective draws from 64,000) varies by up to 1.8x between runs of either sampler. ESS per gradient is the min over parameters of bulk ESS divided by all sampling gradients.

**What is and is not Stan** (full list in the docstring of `harbor/references/stan_core.py`). Identical: multinomial NUTS with the generalised no-U-turn criterion and Stan's extra subtree checks, biased progressive sampling, max depth 10, divergence at ΔH > 1000, diagonal metric, `init_stepsize`, dual averaging (δ 0.8, γ 0.05, κ 0.75, t0 10), Welford variance with Stan's regularisation, window doubling, the 15%/75%/10% rescaling for short warmup, uniform(-2, 2) inits, jitter 0. Different: (1) CmdStan 2.37 and 2.39 never apply the rescaled short-warmup windows (`windowed_adaptation::set_window_params` returns before `restart()`), so real CmdStan at 100 warmup draws keeps a unit metric. The reference uses the windows Stan prints, which is what CmdStan does when they are passed explicitly (`SHORT_WARMUP_RESTART = False` reproduces the bug, the `default` rows above). (2) `adapt()` reuses the gradient it holds instead of recomputing it each warmup draw. (3) Uses `numpy` random numbers. (4) One chain per target. (5) In A1 and A4 only the warmup is Stan's. The judge's fixed-path HMC kernel samples.

## Running with Harbor

Install the Harbor CLI once (0.27.0 or later, it has the per-phase network policies the tasks use), build the images from repo root, then run any task or the full suite:

```bash
# 1. Install Harbor CLI (requires Docker daemon for containerized runs)
uv tool install harbor==0.27.0

# 2. Build the sealed base image apin-harbor-base:bench-v0.4.0 (--tasks also builds the 5 task images as a check)
uv run python scripts/build_harbor_base.py

# 3. Run one task or the full suite via Harbor CLI (e.g. OpenCode V2 with effort variant)
eval "$(grep -E '^export ZAI_API_KEY=' ~/.bashrc)"   # or export ZAI_API_KEY yourself
harbor run -p harbor/tasks/a1-preconditioning -a opencode-v2 -m zai-coding-plan/glm-5.3-flash \
  --ak reasoning_effort=high --api-key-name ZAI_API_KEY --allow-agent-host api.z.ai
harbor run -p harbor/tasks -a claude-code -m anthropic/claude-sonnet-4-5
```

### What the agent container holds

`scripts/build_harbor_base.py` stages a build context from an allowlist and builds the base image from it: `harness/` (with the grader and its public seeds), `models/`, `data/`, `codex/`, `autoresearch/RULINGS.md`, and of lanes A0 to A4 the files `program.md`, `NEGATIVE_MEMORY.md`, `start.py` and `yardstick.json`, plus `pyproject.toml`, `uv.lock` and `LICENSE`. Every lane's `submission.py` is a copy of its `start.py`, so `apin autoresearch eval` works offline and reports a speed-up of 1.0 for the unchanged file. Each task image then copies its own starting code. Evolved submissions, `examples/`, `tests/`, `results/`, `scripts/`, `harbor/` (the verifier, its hidden seeds and every `frozen_scores.json`), `autoresearch/lanes/S3` (fixtures and reference fixes), `runs/` and `.git` are not in the image. The image includes a complete virtual environment with `UV_OFFLINE=1` and `UV_NO_SYNC=1` set, so `uv run` never syncs or downloads. `tests/test_harbor_seal.py` checks the staged context and the task files: the public yardsticks are there, and no staged file contains a hidden seed, a `frozen_scores.json` or the verifier. `-m slow` also inspects built task images.

### Time limits and network

| Phase | Time limit | Network |
|---|---|---|
| Agent setup (Harbor installs the agent) | Harbor default | public (`[environment] network_mode`) |
| Agent | 86400 s (24 h) for all tasks | `allowlist`: only the model provider's API host |
| Verifier (separate container) | 21600 s | `no-network` |

Harbor enforces the allowlist with its Docker egress-control sidecar, which filters by hostname (TLS SNI) and connects to the named host itself, so a forged SNI or `Host` header does not reach another site. Harbor adds the inference host it can infer from `-m`. For `zai-coding-plan/...` it infers neither the host nor the key, so pass `--allow-agent-host api.z.ai` and `--api-key-name ZAI_API_KEY` as above. Without them the agent cannot reach the model. An explicit `--allow-agent-host` replaces the inferred host, so list every host the agent needs. Because the agent phase is restricted, Harbor also turns off the agents' own web tools (`disable_web_search`): for `opencode-v2` it writes deny policies for `websearch` and `webfetch` into `opencode.json` (and refuses OpenCode older than 2.0.29). For `claude-code` it passes `--disallowedTools WebSearch,WebFetch`. Those are the tools a host allowlist cannot stop, because the provider runs the search on its side.

The verifier runs in a separate container built from the same task image (`[verifier] environment_mode = "separate"`). Harbor carries over only the task's `artifacts` entry, the submission file, to the same path, so changes the agent makes to `harness/`, `.venv/` or anything else in its container never reach the verifier. A Docker host without nftables support cannot change policy between phases. Harbor then fails the trial instead of running it with an open network.

## Running the verifier locally (no Docker or Harbor CLI required)

Every `tests/test.sh` calls [harbor/verify.py](verify.py), which you can run directly on your host machine. `--out-dir` defaults to `./verifier_out` outside Docker (gitignored). A run scores only your candidate, on the hidden seeds at the standard configuration. It reads the denominators from `harbor/tasks/<task>/tests/frozen_scores.json` unless their key no longer matches, in which case it scores them live too.

```bash
# The starting code itself: outcome no_gain, start_speedup 1.0
uv run python harbor/verify.py optimize --lane A1 \
  --submission autoresearch/lanes/A1/start.py --out-dir /tmp/harbor-opt-check
```

Compare its `start_speedup` with the speed-up `apin autoresearch eval` printed for the same file. The two use different seeds, so they are close but not equal.

The verifier writes Harbor-standard `reward.txt` (scalar reward), `reward.json` (numbers only) and `details.json` (full breakdown), with the fields listed under [Scoring](#scoring), and archives `submission.py`.

## Publishing results to the leaderboard

The leaderboard is a page of the project website: [apin-flywheel.m0hawk.workers.dev/benchmark/](https://apin-flywheel.m0hawk.workers.dev/benchmark/). It reads one data file, `flywheel/public/data/benchmark.json`. Collect Harbor job directories into that file, then deploy the site:

```bash
uv run python scripts/collect_harbor_results.py --jobs jobs/
cd flywheel && npx wrangler deploy
```

A job counts toward the release its directory name starts with, for example `bench-v0.4.0-glm-5.3-flash-low`. The collector skips a job without that prefix unless you pass `--release`.

The collector reads each task's title, lane, difficulty and time limit from its `task.toml`, so the page never restates them by hand. It records any run cut off by the model provider or infrastructure as `interrupted`, whatever the run produced, and any valid result the verifier could not score as `unscorable`. Neither counts as a result. The leaderboard covers the five speed-up tasks. Each row is ranked by the geometric mean of its speed-ups over the starting code, and a task with no valid attempt enters that mean at 0.1×. Attempts at bug-fix tasks of earlier releases stay in the data file as a record and appear in no row. Preview the page locally with `python3 -m http.server 8788 --directory flywheel/public` and open `http://localhost:8788/benchmark/`.
