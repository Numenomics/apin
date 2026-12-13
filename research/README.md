# Cascade v0.3 research protocol 3

For the Cascade v0.5 SOTA bake-off, see the `sota_bakeoff_*.json` files in [Colab results](../data/colab_runs/) and the [paired evaluation protocol](../docs/V3_SPEC.md). The development studies below follow protocol 3. The large `draws.tar.gz` archives for `planning/research/cascade-next/016`, `017` and `018` are untracked in Git. A checkout alone cannot replay those draws.

Use this study to decide which changes deserve independent validation. The public APIN competition has its own verifier and scoring rules. A development record never awards a leaderboard position.

Protocol 3 compares ensemble against guarded. It keeps all cases, metrics, seeds and thresholds of [protocol 2](https://github.com/Numenomics/apin/tree/48af1de/research), which compared transport against refresh, added four stress cases and included dense-metric CmdStan. To replay the first batch comparison use [the corrected driver](https://github.com/Numenomics/apin/tree/64c683f). To replay experiment 002, check out [protocol 1](https://github.com/Numenomics/apin/tree/b7f794f). The current review tool deliberately rejects a different protocol.

## What counts as a win?

The unit is one problem, one seed and one deadline. [The design](protocol.json) fixes the three seeds, 600 retained draws, 1, 5 and 15 second deadlines, methods and tolerances. An independent draw generator serves as a reference check. It uses knowledge unavailable to competitors. Count a pass when a worker returns all 600 finite draws in time and every required error is within tolerance. Crashes, partial results and timeouts remain in the denominator. The capped time charges the deadline for every failure. This estimates the cost of the fixed sampling procedure. It cannot infer the earliest instant a chain reached an accuracy threshold.

Match by problem and seed. Report the passes gained and lost at each deadline, together with error magnitudes, divergences when available and evaluation counts. Investigate execution failures before interpreting gains. A candidate that loses a control pass stays experimental. A candidate that keeps every pass and gains a pass or uses fewer oracle calls on a jointly successful problem can proceed to validation. A change to a component still needs comparison against v0.3 and external methods before deployment. The review reports that component decision separately from comparison losses and execution failures. An aggregate score never authorizes promotion.

## Targets and estimands

[The evaluator](design.py) knows how to transform the intended law to independent standard normal coordinates. It checks maximum absolute coordinate mean, standard deviation error, both tail probabilities beyond 1.5, absolute off-diagonal covariance and, for mixtures, mass on the negative side of the separating plane. Limits are 0.18, 0.18, 0.06, 0.21 and 0.08 respectively. These are development tolerances. Passing them cannot exclude every distributional error. Three seeds have little power to distinguish similar methods.

- The Gaussian cases rotate and rescale 8 and 100 coordinates. The largest precision condition number is 10,000.
- The Student law has five degrees of freedom. Conditional Student CDFs remove the shared random scale before the marginal and dependence checks.
- The mixture has weights 0.3 and 0.7 with means eight standard deviations apart. The scorer also checks mode mass directly.
- The funnel uses a centered model and an analytically noncentered representation. The reduction is supplied. The paired cases measure sensitivity to parameterization. Count the geometry once in generalization claims.
- The banana bends a Gaussian by a quadratic shear. The reference map undoes it.
- Eight Schools uses the published observations with a normal population prior and group scale fixed at five. Its analytic posterior follows from a precision solve. The original unknown-scale hierarchical problem remains outside this comparison.

- The four stress cases translate and stretch the Student and banana problems across seven dimensions, displace a six-dimensional mixture with 18% mass on the smaller component, and rotate and translate an eight-dimensional hierarchy. They test sensitivity to coordinates and parameters within the same families.

CmdStan runs its own NUTS executable with both diagonal and dense metric adaptation. nutpie uses its Stan adapter. The Rust workers see the same [Stan density](posterior.stan) through APIN's BridgeStan broker. BlackJAX uses its own NUTS and window adaptation. Before each BlackJAX case, four reference points must match BridgeStan in gradient and log density up to a constant. The external engines run one chain with 400 warmup iterations. Cascade has a 100,000-call ceiling. v0.3 must complete its internal claims. The prototypes return finite trajectories with no such assurance.

This is a single-core, precompiled development comparison. The clock includes sampling, adaptation, result extraction and, for Rust, broker calls and process startup. CmdStan starts a process per run. nutpie and BlackJAX are resident. Per-case BlackJAX compilation and checking are recorded separately. Shared compilation, package installation and independent scoring are excluded. Deadlines classify finished runs, with process timeouts for CmdStan and the broker. Sampling integration steps exclude warmup and are recorded when available. They do not measure total gradient calls. Divergences are diagnostics, outside the fixed pass definition. These costs differ materially. Do not equate this comparison with a pure algorithm speedup.

## Reproduce on Colab

From a trusted checkout use full published APIN and engine commit IDs. The driver installs the [Python environment](requirements.txt), builds CmdStan 2.40.0 and BridgeStan 2.9.0 from the same model, checks the v0.3 sources against the pinned commit, builds the workers, runs the panel and recomputes its summary. Only run trusted code. Colab may lack the kernel isolation required for official verification.

```bash
colab run --keep --timeout 1800 --session cascade-study scripts/colab_cascade.py "$APIN_COMMIT" "$ENGINE_COMMIT"
colab download -s cascade-study /content/result.tar.gz result.tar.gz
colab stop -s cascade-study
```

If the connection drops, check the session and result before retrying. Release the session on failure as well. In a prepared runtime the individual commands are:

```bash
python -m research.run /content runs/development
python -m scripts.review_cascade runs/development
python -m scripts.check_cascade_batches /content runs/batches.json
python -m scripts.cascade_calibration /content runs/development/calibration.json
```

The [batch comparison](../scripts/check_cascade_batches.py) alternates serial and batched oracle requests for each public case and seed. Both runs use the same executable and full fitting procedure. A discrepancy in draw hashes, error measures or per-row charges fails the check. The [public Frontier trial](../docs/cascade-trials.md) measures accuracy on a separate panel.

The [calibration check](../scripts/cascade_calibration.py) generates 16 independent two-dimensional normal prior and observation pairs. It records posterior ranks and central 90% interval coverage with the known conditional mean removed and restored. A separate prior importance sampler estimates the log marginal likelihood using 4,096 draws against the analytic answer. This is a check on the evidence measurement pipeline. Posterior-only methods earn no evidence credit.

## Keep the splits independent

Tune on development only. A separate evaluator reruns the locked artifacts with `--split validation` on new rotations and shifts. Reserve `--split holdout` for one frozen release. Both omit the three fixed problems. The evaluator generates a private seed, records its digest and saves the seed outside the report. Retain the seed separately on the evaluator side before releasing the runtime if replay is needed. The nine variable cases test transfer to new instances of familiar problems. New model families require additional independent work. The runner provides split separation and record validation, not a secure boundary against an untrusted host.

For each experiment keep the parent revision, mechanism, prediction, control, result, failure modes and next question. For mathematical changes, state assumptions and construct a counterexample before relying on them. For implementation work, check the output against a reference with matched random streams. Keep promising components even if their full sampler loses. After two failed rounds on one mechanism, record the result and change direction. Only reproducible improvements with a distinct contribution and independent evidence merit a paper.

## Unknown-scale hierarchy

The [separate Eight Schools test](schools/README.md) includes uncertainty in the population scale. It compares centered and noncentered fits on the same observations against two numerical integrations of the posterior. Its thresholds and results are separate from the known-law study.

## Different tails at different peaks

The [mixture study](tails/README.md) varies separation, component mass and the degrees of freedom of one component. It scores overlapping populations using their conditional probabilities and tests radial quantiles separately within each population. The study also checks inferred-scale Eight Schools and public Frontier before drawing fresh mixture instances.

[The peak search comparison](tails/README.md#finding-missed-peaks) moves the starting region and increases separation. It includes a random-direction control and single-peak targets so the extra search work and its cost can be evaluated separately.

[The repeated spread comparison](tails/README.md#repeated-spread-comparison) measures whether coupling the directions of radial draws helps beyond stratifying their lengths. It reuses the ordinary public Student mixture submissions in a longer paired study and checks that every repeated run is present.

## Transfer to estimated models

[The transfer diagnostic](transfer.py) fits two public posteriorDB examples on shipped simulated observations. GARCH estimates a time-dependent conditional variance. The Gaussian mixture estimates an ordered pair of means, two scales and a mixing weight. Neither study passes the simulation law or a reference draw to the sampling workers. The worker contract is the same as in the paired tail studies. These are development diagnostics with 600 draws, separate from APIN's official model benchmark.

Build the four experiment 011 workers and broker as in [the spread study](tails/README.md#repeated-spread-comparison). For each of `garch11` and `low_dim_gauss_mix`, copy the corresponding public Stan file from `models/` to `/content/<model>/posterior.stan` and use the same CmdStan and BridgeStan compilation commands. In the prepared Colab runtime run

```bash
export CMDSTAN=/content/stan/bin/cmdstan
/content/peers/bin/python -m research.transfer /content /content/study/transfer
```

The evaluator verifies the public manifest, data hashes, model source and constrained parameter order. Rust workers return unconstrained draws through the broker. BridgeStan maps them to the same constrained quantities as CmdStanPy and nutpie. Timings include this conversion, warmup for the external chains and draw extraction. Precompilation, loading shared libraries and computing reference errors are outside the clock. Report completion at 1, 5 and 15 seconds separately from accuracy.

Each public reference summarizes 10,000 retained draws. On the named parameters and fixed linear projections the evaluator records absolute differences in standardized means, relative standard deviations and CDF values at the reference 5th and 95th percentiles. It excludes the separate log-density statistic. Per-run maxima retain the worst coordinate or projection for each metric. The finite reference has sampling error. Three seeds and one chain per run give limited evidence about reliability. No aggregate ranking or new pass threshold is defined.

## Rotated Eight Schools

[The rotation diagnostic](rotation/run.py) tests whether the useful structure in [the hierarchy](schools/README.md) survives a change of basis. Two dense orthogonal matrices and the identity apply to all ten parameters in each parameterization. Before sampling, BridgeStan checks the log ratios and chain rule against the original model at 16 points per case. Scoring takes place after mapping the draws back. Exact agreement of a worker's draw hash with the standalone quadratic chain tests whether the pilot supplied any change to the eventual draws.

Use the experiment 011 runtime. Build `quadratic` alongside the four frozen workers. Compile [the rotated model](rotation/posterior.stan) in `/content/rotation` like the original in `/content/schools`. Then run `/content/peers/bin/python -m research.rotation.run /content /content/study/rotation`. The comparison includes CmdStan with both mass matrices and two nutpie configurations. The single chain uses 400 warmup iterations and 600 retained draws. Four chains on one core use 750 warmup iterations and 150 retained draws each, with the extra warmup included in the clock. Both use the same draws per scored run. These experiments reuse the observations and are development checks only.

## Standalone HMC and shared adaptation

[Experiment 013](hmc.py) uses the same opaque models and paired seeds as the rotation and transfer studies. The new workers run Hamiltonian trajectories with eight chains and a common metric (`pooled`), eight chains tuning individually (`separate`) or four longer chains with a common metric (`four`). No pilot or specialized fit runs first. The transfer panel also adds the standalone quadratic random walk. The 100,000-call broker ceiling remains fixed. For 600 draws the HMC designs actually spend 19,976 or 19,972 gradients including all warmup, rejected lanes and padding. Cost comparisons with external workers require a separate study.

Build the three release binaries in the same target directory as the experiment 011 workers. Keep those controls intact. The runner checks the archived control hashes before scoring. The original Colab run used the 011 version of `research/tails/study.py` from commit ab8dd24 for both sampling and review. Restore that file in the disposable evaluation copy to use those original controls. For a fresh replication generate controls and HMC results with the same model binaries and sources. From the prepared runtime with APIN on PYTHONPATH and one BLAS thread, use

```bash
peers/bin/python -m research.hmc /content /content/results11 /content/results13 rotation
peers/bin/python -m research.hmc /content /content/results11 /content/results13 transfer
peers/bin/python -m research.review_hmc /content/results11 /content/results13
```

Each panel pins one available CPU. [The review](review_hmc.py) reads the original control files and the new records. It verifies pairing, decisions, scalar replays and per-model maxima. A scalar replay on the first seed of each original parameterization must match the batched unconstrained output bit for bit. Replays are excluded from the comparison. The movement diagnostic counts changes between successive retained positions of each chain. It cannot detect all mixing failures or measure effective sample size. A passed review permits further research only.

## Discovering conditional structure from gradients

[Experiment 014](slices/run.py) tests two new workers against the pooled HMC control. The coordinate worker looks for a scalar coordinate with Gaussian conditionals. The oblique worker can also propose directions from projected gradient differences. Both workers use the same guarded grid, Metropolis correction and HMC fallback. Every Rust worker sees only the oracle, including on the version with historical priors. All school effects are sampled and their reconstruction is charged inside the clock.

The [Stan model](slices/posterior.stan) takes the same observations and two choices of priors. The usual μ and τ priors are Normal(0, 10) and half-Normal(5). The historical priors are Normal(0, 5) and half-Cauchy(5). The latter version asks whether the worker can rediscover the structure of the original ten-variable problem without a supplied reduction. This is a different task from executing a manually marginalized factor graph. The orthogonal maps hide the original parameterization. The two-scale development case combines the centered observations with a synthetic noncentered group under a separate scale and population mean. Its score requires both sets of marginal tests to pass. That test cannot verify independence between groups.

Use the 013 Colab environment and the same prebuilt posteriorDB fixtures. Compile the new Stan source as both CmdStan and BridgeStan under `/content/slices`. Build the broker and release workers v03, robust, pooled, coordinate and oblique as in the other studies. Pin each command to one available CPU, with one BLAS thread, the active CmdStan directory and APIN on PYTHONPATH. From /content run

```bash
mkdir results14
peers/bin/python -m research.slices.run /content results14/development development
apin/.venv/bin/python -m research.slices.run /content results14/frontier.json frontier
peers/bin/python -m research.slices.run /content results14/transfer transfer
peers/bin/python -m research.slices.review results14 > results14/review.json
```

[The review](slices/review.py) checks complete pairing, raw draw hashes on HMC fallback, the pilot budget and every deadline against the preregistered rules. It retains all crashes. Marginal comparisons with nutpie and CmdStan use different warmup and execution paths. External divergences are recorded separately. Frontier uses the unchanged public referee and no private contest data.

Only after an empty development blocker list, freeze sources and executables and generate an independent 32-byte key outside the results tree. Run `peers/bin/python -m research.slices.run /content results14/validation validation --private /content/secret14.bin` and repeat the review with `--validation`. Retain the key privately. The public output contains its digest, the case hashes and paired sampler seeds. Fresh transformations of familiar data are a check on coordinate sensitivity.

## Cross-family references and controls

[Experiment 016](https://github.com/Numenomics/planning/tree/main/research/cascade-next/016) adds two synthetic hierarchies. Both have six random effects with one uncertain scale. The [Stan density](cross/posterior.stan) uses binomial logistic or Poisson log likelihoods. Compare samplers in the original coordinates and under a fixed dense rotation. Every worker must infer all seven coordinates. The [reference integration](cross/reference.py) and [truncation bounds](cross/truncation.py) use structure available only to the evaluator.

For a replay use the 014 CPU environment with python-flint 0.9.0 added to the peers environment. Build v03, pooled and oblique from the 016 frozen sources, plus the release broker. Compile the new Stan source as both CmdStan and BridgeStan under /content/cross. Set PYTHONPATH to /content/apin and use one BLAS thread. From /content run

```bash
peers/bin/python -m unittest -v research.cross.test_cross
peers/bin/python -m research.cross.truncation > bounds.json
peers/bin/python -m research.cross.run prepare /content/cross /content/results16
peers/bin/python -m research.cross.run run /content/cross /content/results16
peers/bin/python -m research.cross.review /content/results16 > review.json
```

Stop on failure of either numerical reference or the independent box bound. The run stage recomputes the references and checks the BridgeStan gradients before timing. The [review](cross/review.py) checks complete pairing, draw hashes and all saved errors against the raw arrays. It requires the same versions of the numerical libraries for rotation regeneration. An infinite median is stored as the string `Infinity`. The tail entries measure absolute frequency error, so a chain that misses an entire 1% region has error 0.01 there. A mean over coordinates can mask a bad direction. Retain the component errors and inspect the covariance diagnostic too.

The [tests](cross/test_cross.py) include a pathological sample with perfect marginal quantiles but almost identical marginal ranks. Neither the marginal score nor marginal tail frequencies alone establish joint accuracy. The box check covers probability and raw moments omitted by truncation, leaving the interior quadrature and interpolation under numerical checks only.

## Frozen proposals and proposal controls

[Experiment 017](https://github.com/Numenomics/planning/tree/main/research/cascade-next/017) uses the 016 logistic and Poisson families, 014 hierarchy development cases and public Frontier. All comparisons are development runs. The [runner](shell/run.py) interleaves workers on one core. The sampler sees only the broker. The [replay](shell/replay.py) and [review](shell/review.py) use the saved arrays after timing. No controls are applied to scored draws.

For reproduction use the archived 017 setup with APIN 1138e7d and engine 2228861 as siblings under /content. Build the unchanged broker and `numenomics-worker` first. Prepare the Frontier environment with Python 3.13 and the two Stan models with the 016 environment. Overlay engine ee3525b and the APIN 017 worker and research sources, then build the worker from /content/numenomics.

```bash
cargo build --locked --release -p numenomics-engine --bin numenomics-worker \
  --manifest-path /content/numenomics/Cargo.toml --target-dir /content/apin/target/cascade
```

Run a legacy arm as `numenomics-worker --arm <arm> {fd} {dim}` (for example `--arm affine` or `--arm shell`), and use `numenomics-worker shell-audit <affine|shell|cloud> <seed> <dim>` for replay audits.

Use the environment in the [measurement script](https://github.com/Numenomics/planning/blob/main/research/cascade-next/017/provenance/measure.sh). From /content with a new output directory run

```bash
mkdir results17
peers/bin/python -m unittest -v research.shell.test_shell research.cross.test_cross
peers/bin/python -m research.cross.truncation > results17/bounds.json
peers/bin/python -m research.shell.run /content /content/results17 cross
peers/bin/python -m research.shell.run /content /content/results17 slices
apin/.venv/bin/python -m research.shell.run /content /content/results17 frontier
peers/bin/python -m research.shell.replay /content/cross /content/results17/cross
peers/bin/python -m research.shell.replay /content/slices /content/results17/slices
peers/bin/python -m research.shell.review /content/results17 > results17/review.json
```

For a score audit of the published records, verify `sha256sum -c SHA256SUMS` inside the 017 directory and unpack `tar xzf draws.tar.gz` there. Run the final review command with that directory as input, writing the report elsewhere. Use the original numerical versions to regenerate rotations. The review checks hashes, pairing and continuous scores for the two hierarchy panels. It reads the saved public referee decisions and checks their pairing and draw hashes. Reconstructing the proposal decisions separately requires the matching pilot, binaries, model libraries and source hashes at the recorded paths. Each replay makes 633 additional evaluator calls outside the timed trial. Report incomplete replays as failures. The stationary [finite-run identity](https://github.com/Numenomics/pudding/blob/a918d0c/CASCADE.md) explains why unit proposal subtraction can hurt even with matched marginal variances.

## Frozen coordinates inside HMC

[Experiment 018](https://github.com/Numenomics/planning/tree/main/research/cascade-next/018) compares a conditional warp, a linear coordinate change and pooled HMC. Each worker uses the same warmup history up to iteration 192 and spends 19,976 gradients. The broker supplies values and gradients only. The evaluator handles the reference distributions, Stan parameter constraints and rotations.

Use the 017 environment on a standard Colab CPU, with APIN 1e5c47f and engine ee3525b for the unchanged binaries. Prepare both hierarchy models and the two public [transfer fixtures](transfer.py) under /content. Keep the broker. Overlay engine f710385 and the APIN 018 sources. From /content/numenomics build the worker

```bash
cargo build --locked --release -p numenomics-engine --bin numenomics-worker \
  --manifest-path /content/numenomics/Cargo.toml --target-dir /content/apin/target/cascade
```

With the same single-threaded numerical environment as 017, run from /content

```bash
export MPLBACKEND=Agg
mkdir results18
peers/bin/python -m unittest -v research.warp.test_warp research.shell.test_shell research.cross.test_cross
peers/bin/python -m research.cross.truncation > results18/bounds.json
peers/bin/python -u -m research.warp.run /content /content/results18 cross
peers/bin/python -u -m research.warp.run /content /content/results18 slices
peers/bin/python -u -m research.warp.run /content /content/results18 transfer
apin/.venv/bin/python -u -m research.warp.run /content /content/results18 frontier
apin/.venv/bin/python -m research.warp.frontier /content/results18/frontier > results18/frontier/review.json
peers/bin/python -m research.warp.review /content/results18 /content > results18/review.json
```

The [runner](warp/run.py) retains both unconstrained and constrained Rust draws on the transfer panel. [Review](warp/review.py) replays the constraint transform using the original compiled model, verifies the gradient counts and recomputes all moment and projection scores. It requires the same versions of the numerical libraries and transfer binaries. [Frontier replay](warp/frontier.py) reconstructs unweighted submissions using the recorded times and public schedule, then reruns the original referee on the saved arrays. Use the APIN environment for both Frontier stages. Missing results count against the scheduled worker. Compare the development decisions to the preregistration before considering any independent run.
