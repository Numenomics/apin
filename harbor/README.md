# apin agent benchmark (Harbor suite)

This is a standardised, containerised benchmark for LLMs and coding agents, built on the [Harbor](https://harborframework.com) task format (`laude-institute/harbor`). Every model or agent gets the same frozen starting code, sealed container, network policy and hidden verifier panel seed, so results within a release are comparable.

> Agent benchmark vs. open-ended autoresearch:
> - Agent benchmark (here, `harbor/`): evaluates LLMs and agent harnesses under fixed conditions (one model or agent, frozen starting code, a sealed container that can reach only the model provider). It is ranked by speed-up over the starting code.
> - Open-ended autoresearch (`autoresearch/` and [apin Flywheel](https://apin-flywheel.m0hawk.workers.dev)): evaluates the best posterior approximator produced by any process (multi-LLM councils, custom harnesses, human-in-the-loop), with strict rules only on the final artefact.
>
> Both use the same v2 evaluation (`harness/real_gate.py`, `harness/v2_eval.py`); only the panel seed differs.

## Tasks

Release `bench-v2.0.0` has four speed-up tasks, one per posterior lane. The agent edits one lane file, `/app/autoresearch/lanes/<LANE>/submission.py`, starting from the lane's starting code, and makes it faster on real Stan posteriors without failing a check.

| Task | Lane | The agent writes | Starting code (`autoresearch/lanes/<LANE>/start.py`) | Difficulty |
|---|---|---|---|---|
| `o-open-inference` | `O` | `approximate(oracle, budget, rng)`: any posterior approximation | Stan 2.37 windowed warmup and multinomial NUTS | medium |
| `c1-warmup-preconditioning` | `C1` | `adapt_metric()`: metric, step size and start point for the harness's NUTS | Stan's windowed diagonal warmup | medium |
| `c2-transition-kernel` | `C2` | `init_kernel()` + `transition()`: a kernel that keeps the target invariant | Stan 2.37 multinomial NUTS with the warmup's diagonal metric | hard |
| `c3-nonlinear-transport` | `C3` | `adapt_transport()`, `forward()`, `pullback_grad()`, `inverse()` | Diagonal affine whitening from Stan's warmup | hard |

Each task's `instruction.md` tells the agent how to measure (`apin autoresearch screen` and `apin autoresearch eval --no-queue` inside the container) and how it is graded. `task.toml` holds the title, lane, difficulty, time limits and network policy; the collector reads them from there.

## Scoring

The verifier, `harbor/verify.py optimize --lane <LANE>`, runs the official v2 evaluation on the release panel (`autoresearch/real_gate.json`: blr, eight_schools_noncentered, gp_regr, garch11 and low_dim_gauss_mix required at 12 replicates, eight_schools_centered, lotka_volterra and lsat_model reported at 2 diagnostic replicates, 24 SBC data sets per family across 5 families) at the hidden panel seed `HIDDEN_PANEL_SEED` in `harbor/verify.py`:

1. The candidate runs the gated evaluation: every panel model in confined workers against its reference posterior, fresh-data SBC and, on C2, the invariance gate. Its outcome is `passed`, `failed_bias`, `unproven`, `sbc_failed`, `kernel_failed` or `invalid` (BENCH.md, "v2: how the lanes and the benchmark are scored").
2. Only a candidate that passed is compared. Its paired ESS_eff-per-cost speed-up is computed against three denominators scored the same way on the same panel:

| Role | File | What it is |
|---|---|---|
| `start` | `tests/baseline.py` | The lane's starting code. The reward is the speed-up over this one |
| `reference` | `tests/reference.py` | The lane's Stan 2.37 NUTS reference. In v2 it is the starting code, so `ref_speedup` equals `start_speedup` |
| `frontier` | `tests/frontier.py` | The lane's verified frontier at freeze time, or the starting code when there is none |

A denominator comes from `tests/frozen_scores.json` when its key (lane, release fingerprint of the hidden panel, panel and file SHA-256) matches, and is scored live otherwise. A file byte-identical to an earlier role reuses that role's report.

| Harbor outcome | When | Reward |
|---|---|---|
| `invalid` | The candidate broke its interface, budget or sandbox (v2 `invalid` or `kernel_failed`), or the file is missing | 0 |
| `failed_bias`, `sbc_failed`, `unproven` | The candidate's v2 outcome, or a comparison that is not promotable | 0 |
| `unscorable` | The candidate passed, but the starting code did not pass on this panel, so there is no ratio | 0 |
| `no_gain` | Passed, but the speed-up is under the promotion bar (1.2x with paired bootstrap `ci_low > 1.0`), or a required model breaks the two-part 0.5x class floor (`floor_violated` is 1 and the raw speed-up is kept in `details.json`) | the raw speed-up when under the bar, 0 on a floor violation |
| `improved` | Passed, speed-up at least 1.2x the starting code, below 1.2x the frontier | the raw speed-up |
| `solved` | Passed and at least 1.2x the frontier | the raw speed-up |

So the reward is the raw speed-up over the starting code whenever the candidate passed and kept the class floor, and 0 otherwise. A machine that cannot measure (no confinement, a missing prebuilt library, data or reference) writes no reward at all: Harbor records an error, not a result.

`reward.json` (numbers only, for Harbor) holds `reward`, `passed`, `improved`, `solved`, `unscorable`, `sbc_passed`, `invariance_passed`, `floor_violated`, `raw_speedup`, `effective_speedup`, `start_speedup`, `ref_speedup`, `frontier_speedup`, `ci_low`, `ci_high`, `required_passed`, `required_total`, `reps`, `promotion_bar`, `candidate_wall_s` and the `solution_*` code statistics. `details.json` adds `outcome`, `v2_outcome`, `reason`, `lane`, `task`, `panel_version`, `eval_digest`, `models`, `partial`, `per_model_ratio`, `gate_summary`, the candidate's per-model results, the `denominators` (`sha256`, `source`: frozen, live or same as another role, and `outcome`), the runtime provenance and `wall_s`. Scores are rounded to 6 significant digits.

**Frozen scores.** `scripts/freeze_harbor_references.py` scores each lane's `start.py` (and the frontier when `--frontier` names one) on the hidden panel into `tests/frozen_scores.json`, and with `--public` on the public panel into `autoresearch/lanes/<LANE>/yardstick.json`, which `apin autoresearch eval` and `verify-next` use. Every record is keyed by the release fingerprint (`harness/v2_fingerprint.py::release_fingerprint`), the panel and the file's SHA-256, so it goes stale on its own after any change to a fingerprinted module, model, reference, cost weight, the panel or a starting code. A stale record is not trusted: the denominator is then scored live, which costs hours. `--check` lists stale or missing records. See [MAINTAINING.md](../MAINTAINING.md), "Refreezing the scores".

**Single source.** `autoresearch/lanes/<LANE>/start.py` is the starting code. `harbor/verify.py` is the verifier. `uv run python scripts/sync_harbor_tests.py` copies `start.py` byte for byte to `environment/baseline.py`, `tests/baseline.py` and `tests/reference.py` of the task, copies `verify.py` to every `tests/verify.py`, and writes `tests/frontier.py` as a copy of `start.py` only when it is missing. `--check` reports drift, and fails when `harbor/tasks/` holds a directory that is not one of the four tasks.

**Seeds.** The hidden panel seed rotates with every release and is listed with the retired ones in `harbor/verify.py`. It is public once a release ships, because it is in that file. During a run the agent cannot read it: `harbor/` never enters the agent image, `tests/` reaches only the verifier container after the agent phase, and the agent's network is sealed. It differs from the public panel seed (20261202). Because seeds and budgets are a function of the panel seed, the model and the replicate, tuning to the public panel does not carry over.

**Isolation.** `tests/test.sh` runs `/app/.venv/bin/python -I /tests/verify.py optimize --lane <LANE>` in the separate verifier container. It reads the candidate from the path in `--submission` (the task's `artifacts` entry, e.g. `/app/autoresearch/lanes/C1/submission.py`), copies it into a private temporary directory and scores it from there. Before scoring it checks that the container can confine a worker (Landlock and seccomp) and that NumPy and SciPy work. The harness, the interpreter and the prebuilt Stan libraries come from the image. The denominators and frozen scores come from `/tests`.

### How the reference compares with CmdStan

`scripts/compare_stan_reference.py` samples an ill-conditioned diagonal Gaussian (D=10, standard deviations 0.1 to 10) and Neal's funnel (D=10), written as Stan programs, with CmdStan 2.37.0 (on m0pad) and with the Stan port in `harbor/references/stan_core.py`, which `harness/stan_warmup.py` and every lane's starting code are taken from. Each run uses 64 chains × 1000 draws under three warmup settings: 100 warmup draws with the windows CmdStan prints for that budget passed explicitly (`windows`), plain `num_warmup=100` (`default`, where CmdStan never updates the metric) and 1000 warmup draws (`long`). Data: `harbor/references/cmdstan_comparison.json`.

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

**What is and is not Stan** (full list in the docstrings of `harbor/references/stan_core.py` and `harness/stan_warmup.py`). Identical: multinomial NUTS with the generalised no-U-turn criterion and Stan's extra subtree checks, biased progressive sampling, max depth 10, divergence at ΔH > 1000, diagonal metric, `init_stepsize`, dual averaging (δ 0.8, γ 0.05, κ 0.75, t0 10), Welford variance with Stan's regularisation, window doubling, the 15%/75%/10% rescaling for short warmup, uniform(-2, 2) inits, jitter 0. Different: (1) CmdStan 2.37 and 2.39 never apply the rescaled short-warmup windows (`windowed_adaptation::set_window_params` returns before `restart()`), so real CmdStan at 100 warmup draws keeps a unit metric. The port uses the windows Stan prints, which is what CmdStan does when they are passed explicitly (`SHORT_WARMUP_RESTART = False` reproduces the bug, the `default` rows above). (2) The port reuses the gradient it holds instead of recomputing it at the start of each trajectory. (3) Uses `numpy` random numbers. (4) The measurement above ran one chain per target. (5) `harness/stan_warmup.py` adds a budget rule: warmup stops early enough to leave at least half the evaluations for sampling, and the tree depth is capped so that every trajectory fits the evaluations left; no trajectory is cut short and no draw is padded.

## Running with Harbor

Install the Harbor CLI once (0.27.0 or later, it has the per-phase network policies the tasks use), build the images from repo root, then run any task or the full suite:

```bash
# 1. Install Harbor CLI (requires Docker daemon for containerized runs)
uv tool install harbor==0.27.0

# 2. Build the sealed base image apin-harbor-base:bench-v2.0.0 (--tasks also builds the 4 task images)
uv run python scripts/build_harbor_base.py

# 3. Run one task or the full suite via Harbor CLI (e.g. OpenCode V2 with effort variant)
eval "$(grep -E '^export ZAI_API_KEY=' ~/.bashrc)"   # or export ZAI_API_KEY yourself
harbor run -p harbor/tasks/c1-warmup-preconditioning -a opencode-v2 -m zai-coding-plan/glm-5.3-flash \
  --ak reasoning_effort=high --api-key-name ZAI_API_KEY --allow-agent-host api.z.ai
harbor run -p harbor/tasks -a claude-code -m anthropic/claude-sonnet-4-5 --job-name bench-v2.0.0-claude-sonnet-4-5
```

### What the agent container holds

`scripts/build_harbor_base.py` stages a build context from an allowlist and builds the base image (`harbor/base.Dockerfile`) from it:

- the `harness/` package, `pyproject.toml`, `uv.lock`, `LICENSE` and `codex/`;
- `autoresearch/RULINGS.md` and `autoresearch/real_gate.json` (the release: panel, replicates, public seed);
- for lanes O, C1, C2 and C3: `program.md`, `NEGATIVE_MEMORY.md` when there is one, `start.py`, a frozen `yardstick.json` when there is one, and `submission.py` as a copy of `start.py`, so `apin autoresearch eval` works offline and reports about 1.0 for the unchanged file;
- for the panel models only: the `.stan` file (and a reference `.stan`, if any), the reference summary and its halves file, `models/manifest.json` and `models/costs.json`. No draws and no other models;
- the data of the panel models, and only data that `data/SOURCES.md` marks `shipped`. A panel model whose data is fetch-only is refused, so the image never carries or downloads a data set apin does not redistribute.

**Prebuilt models.** A builder stage of `harbor/base.Dockerfile` runs `scripts/build_harbor_base.py --prebuild-only` to compile the panel models into BridgeStan libraries with the image's own toolchain; a manifest records each `.stan` file's SHA-256, each library's SHA-256 and the builder's BridgeStan identity. The final image keeps only the libraries and the TBB runtime, at `/opt/apin/prebuilt`, sets `APIN_PREBUILT_DIR`, and smoke-tests loading and evaluating every panel model from there (`--smoke-prebuilt`). `harness/stan_library.py::library()` resolves a model from that directory (manifest-checked, TBB loaded first), so the agent and the verifier need no BridgeStan source tree, compiler or network.

Each task image then copies its own starting code. Evolved submissions, `examples/`, `tests/`, `results/`, `scripts/` (the build script is used during the build and then removed), `harbor/` (the verifier, its hidden seed and every `frozen_scores.json`), lane S, `upstream/`, `runs/` and `.git` are not in the image. The image includes a complete virtual environment with `UV_OFFLINE=1` and `UV_NO_SYNC=1` set, so `uv run` never syncs or downloads. `tests/test_harbor_seal.py` checks the staged context and the task files: no staged file contains the hidden seed, a `frozen_scores.json` or the verifier. `-m slow` also inspects built task images.

### Time limits and network

| Phase | Time limit | Network |
|---|---|---|
| Agent setup (Harbor installs the agent) | Harbor default | public (`[environment] network_mode`) |
| Agent | 86400 s (24 h) for all tasks | `allowlist`: only the model provider's API host |
| Verifier (separate container, 2 CPUs) | 43200 s | `no-network` |

Harbor enforces the allowlist with its Docker egress-control sidecar, which filters by hostname (TLS SNI) and connects to the named host itself, so a forged SNI or `Host` header does not reach another site. Harbor adds the inference host it can infer from `-m`. For `zai-coding-plan/...` it infers neither the host nor the key, so pass `--allow-agent-host api.z.ai` and `--api-key-name ZAI_API_KEY` as above. Without them the agent cannot reach the model. An explicit `--allow-agent-host` replaces the inferred host, so list every host the agent needs. Because the agent phase is restricted, Harbor also turns off the agents' own web tools (`disable_web_search`): for `opencode-v2` it writes deny policies for `websearch` and `webfetch` into `opencode.json` (and refuses OpenCode older than 2.0.29). For `claude-code` it passes `--disallowedTools WebSearch,WebFetch`. Those are the tools a host allowlist cannot stop, because the provider runs the search on its side.

The verifier runs in a separate container built from the same task image (`[verifier] environment_mode = "separate"`). Harbor carries over only the task's `artifacts` entry, the submission file, to the same path, so changes the agent makes to `harness/`, `.venv/` or anything else in its container never reach the verifier. A Docker host without nftables support cannot change policy between phases. Harbor then fails the trial instead of running it with an open network.

## Running the verifier locally (no Docker or Harbor CLI required)

Every `tests/test.sh` calls [harbor/verify.py](verify.py), which you can run directly on your host machine. `--out-dir` defaults to `./verifier_out` outside Docker (gitignored). A run evaluates your candidate on the hidden panel. It reads the denominators from `harbor/tasks/<task>/tests/frozen_scores.json` when their key matches, and scores them live otherwise.

```bash
# The starting code itself: outcome no_gain, start_speedup about 1.0
uv run python harbor/verify.py optimize --lane C1 \
  --submission autoresearch/lanes/C1/start.py --out-dir /tmp/harbor-opt-check

# A quick partial smoke run (marked partial in details.json, not a result)
uv run python harbor/verify.py optimize --lane C1 --submission autoresearch/lanes/C1/submission.py \
  --models blr --reps 3 --sbc-datasets 4 --out-dir /tmp/harbor-smoke
```

Compare its `start_speedup` with the speed-up `apin autoresearch eval` printed for the same file. The two use different panel seeds, so they are close but not equal.

The verifier writes Harbor-standard `reward.txt` (scalar reward), `reward.json` (numbers only) and `details.json` (full breakdown), with the fields listed under [Scoring](#scoring), and archives `submission.py`.

## Publishing results to the leaderboard

The leaderboard is a page of the project website: [apin-flywheel.m0hawk.workers.dev/benchmark/](https://apin-flywheel.m0hawk.workers.dev/benchmark/). It reads one data file, `flywheel/public/data/benchmark.json`. Collect Harbor job directories into that file, then deploy the site:

```bash
uv run python scripts/collect_harbor_results.py --jobs jobs/
cd flywheel && npx wrangler deploy
```

A job counts toward the release its directory name starts with, for example `bench-v2.0.0-glm-5.3-flash-low`. The collector skips a job without that prefix unless you pass `--release`.

The collector reads each task's title, lane, difficulty and time limit from its `task.toml`, so the page never restates them by hand. It records any run cut off by the model provider or infrastructure as `interrupted`, whatever the run produced, and any passing result the verifier could not score as `unscorable`. Neither counts as a result. Each row is ranked by the geometric mean over the four tasks of its speed-ups over the starting code; an invalid attempt, a floor violation, or a task with no valid attempt enters that mean at 0.1x. Attempts at tasks of earlier releases stay in the data file as a record and appear in no row of the current release. Preview the page locally with `python3 -m http.server 8788 --directory flywheel/public` and open `http://localhost:8788/benchmark/`.
