# Can a sampler find the peaks and fit their tails?

The default design reproduces the cases in [experiment 009](https://github.com/Numenomics/planning/tree/main/research/cascade-next/009). It tests a failure mode of the frozen radial mixture in Cascade vNext. It is separate from the public APIN competition and from the protocol 3 known-law score.

## What is measured

Each instance has two Student components in eight dimensions. The components share a scale matrix and differ in location. Distance is 6 or 12, mass on the first peak is 0.2 or 0.5 and degrees of freedom are either (2.5, 2.5) or (2.5, 12). All eight combinations in a block share a random rotation, translation and rescaling. The first peak always has heavy tails. The design does not isolate a label swap, varying dimension or different scale matrices. The three seeds repeat within each block.

The runner checks the [Stan density](posterior.stan) and gradient at 32 direct draws per case against independent SciPy log ratios and an analytic gradient. All inference methods see the same Stan model. Rust receives only log-density and gradient evaluations. The independent reference draws from the generative law using information withheld from workers. Each evaluation checks 600 draws at 1, 5 and 15 seconds. The record includes timeouts and crashes. Integration steps and divergences are diagnostics where available. See the [common cost conventions](../README.md) for what the different clocks include.

Hard assignment to the nearest peak counts some points from the other component. Instead, let fₖ be a normalized component density with weight wₖ and let f be their mixture. Define rₖ(x) = wₖ fₖ(x) / f(x). Then for bounded g,

    E_f[rₖ(X) g(X)] = wₖ E_{fₖ}[g(X)].

Integrating both sides of f rₖ = wₖ fₖ gives the identity, even with overlapping peaks. The [finite Lean calculation](https://github.com/Numenomics/pudding/blob/75777d3/lean/CascadeVNext/LocalTails.lean) checks its weighted-sum form. The scorer averages rₖ to measure mass. For within-component checks it divides the weighted sum by the observed sum of responsibilities. This finite ratio can have bias.

After undoing the affine map and subtracting the component center, a direct Student draw has the form Z √(ν/V) for independent standard normal Z and chi-square V with ν degrees of freedom. Its squared radius divided by dimension follows an F(d,ν) law. Coordinate signs each have probability one half. Neither check requires a finite fourth moment.

| Maximum absolute error | Limit |
| --- | ---: |
| Component mass | 0.08 |
| Within-component radial CDF at 0.1, 0.5 and 0.9 quantiles | 0.14 |
| Within-component positive sign frequency across all axes | 0.16 |

The separate Eight Schools panel uses [the original quadrature reference and thresholds](../schools/README.md) with an unknown population scale. The two parameterizations use identical observations. BlackJAX's existing density adapter covers neither new model and is omitted here. The upstream comparators are CmdStan NUTS with diagonal and dense adaptation and nutpie. Each runs one chain with 400 warmup iterations. These settings cannot establish convergence or a runtime ranking.

## Finding missed peaks

[Experiment 010](https://github.com/Numenomics/planning/tree/main/research/cascade-next/010) compares the local-tail worker with two searches after a single peak is fitted. The guided worker uses gradients to estimate a second direction. The control spends the same probe budget but scans a random line. Both can quit early. The pilot has no access to the true centers, labels or number of components.

[The new block](study.py) crosses distances 12 and 24, masses 0.2 and 0.5 and two translations for the unequal-tail pair. One translation places the midpoint near the initial cloud and the other places the first peak there. Two more cases keep both degrees of freedom at 2.5. Two controls coincide the centers and use identical components. Their mass check is automatic, so inspect the within-component scores and compare draw digests with the parent. All twelve cases share one transformation per split. This tests a particular geometry. It cannot establish performance on unrelated model families.

For this study replace the four build targets below with `v03`, `local_tails`, `random_ray` and `guided`. Replace `--local-tails` with `--search` in the Frontier command and append `--search` to both panel commands and any diagnostic replay. The review infers the design from the recorded arms. It requires a new separated-mixture pass at 15 seconds, a lead over the random control on those cases, no paired loss against the parent at any deadline, no candidate execution failure and accurate direct draws. Use the original revisions in each report for byte-level source checks.

## Reproduction on a Colab CPU

Use sibling APIN and engine checkouts pinned to the study revisions. Prepare the environments from [the Colab driver](../../scripts/colab_cascade.py) through dependency installation. Use the same CmdStan and BridgeStan build commands on the two model sources in separate directories. Run the following in a fresh runtime with the repository roots under /content. Keep the existing worker source checks and use committed checkouts for the Frontier trial.

```bash
cd /content/apin
export PYTHONPATH=/content/apin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="/content/stan/lib:${LD_LIBRARY_PATH:-}"
export PATH="$HOME/.cargo/bin:$PATH"
uv sync --frozen --group dev
for model in tails schools; do
  mkdir -p "/content/$model"
  cp "research/$model/posterior.stan" "/content/$model/posterior.stan"
  /content/bin/micromamba run -p /content/stan make -C /content/stan/bin/cmdstan O=1 "/content/$model/posterior"
  /content/peers/bin/python -c 'from bridgestan.compile import compile_model; import sys; compile_model(sys.argv[1], make_args=["STAN_THREADS=true","O=1"])' "/content/$model/posterior.stan"
done
cargo build --locked --release -p apin-broker
cargo build --locked --release -p numenomics-engine --bin numenomics-worker --manifest-path /content/numenomics/Cargo.toml --target-dir target/cascade
uv run --frozen pytest -q tests/test_cascade*.py
mkdir -p /content/study
uv run --frozen python -m contenders_cascade.trial /content/study/frontier.json --local-tails
/content/peers/bin/python -m research.tails.run tails /content/tails /content/study/development
/content/peers/bin/python -m research.tails.run schools /content/schools /content/study/schools
uv run --frozen python -m research.tails.review /content/study
```

The worker runs each arm as `numenomics-worker --arm <arm> {fd} {dim}` (for example `--arm local_tails`).

Only after development clears the preregistered checks, repeat the tails command with a new output directory `/content/study/validation` and `--private-seed /content/valid.seed`. Review again with `--validation`. Retain the seed separately with the evaluator. Neither split uses the release holdout.

## Diagnostic replay

The optional replay fits each pilot against an opaque BridgeStan oracle. It measures the 95th minus 5th percentile and range of log target minus log proposal at 1,024 held-out target draws per case. Additive normalization constants cancel. A large spread indicates mismatch even when the production pilot rejects the proposal. Small empirical spread cannot certify coverage of rare events. A missing radial fit yields no spread. This separate debug build and its oracle calls are outside the timing comparison.

```bash
cd /content/numenomics
cargo build --locked -p cascade-next --features proposal-audit --example radial_audit
/content/peers/bin/python -m research.tails.audit /content/tails target/debug/examples/radial_audit /content/study/audit.json
```

## Exploratory Frontier reference check

After freezing the methods and decision rule, estimate how much the public discrepancy can vary even for direct reference draws. Run `uv run --frozen python -m research.tails.frontier_reference /content/study/frontier-reference.json` from APIN. The evaluator generates 64 independent blocks of 600 samples using each available public reference generator. It scores them in the original coordinates with the same Standard criteria. No reference point is passed to any inference worker. The generator is privileged, so these counts are diagnostics only. They are excluded from the paired decision and from runtime comparisons.

For a post-run diagnosis of an already scored validation split, use a distinct output file and add `--validation /content/study/validation --private-seed /content/valid.seed` to the audit command on the evaluator. The diagnostic checks the model, reference, seed and archived record hashes. Use no information from this replay to change a scored worker.

## Repeated spread comparison

[Experiment 011](https://github.com/Numenomics/planning/tree/main/research/cascade-next/011) compares guided search with two ways of coupling the final radial moves. Both new workers rank complete radii within each fitted component. One also tries to balance the directions. They use the same pilot, radii, random rotations and acceptance uniforms. The mixture design uses a new development transformation. The separate public Student mixture study collects 32 paired repetitions under one transformation to measure variation in spread, without changing any official scoring function.

On a prepared Colab CPU runtime, build the broker and the two models as above. Use the parent revisions to build v0.3 and guided, then the candidate revisions for radii and balanced. Use a fresh study directory. Check binary timestamps when transferring source archives. These commands use the prebuilt workers and reuse the three ordinary public repetitions in the extended comparison.

```bash
cd /content/apin
cargo build --locked --release -p numenomics-engine --bin numenomics-worker --manifest-path /content/numenomics/Cargo.toml --target-dir target/cascade
# The same worker serves every arm (for example --arm v03 / --arm guided / --arm radii / --arm balanced).
uv run --frozen python -m research.tails.scatter /content/study
/content/peers/bin/python -m research.tails.run tails /content/tails /content/study/development --scatter
/content/peers/bin/python -m research.tails.run schools /content/schools /content/study/schools --scatter
uv run --frozen python -m research.tails.review /content/study
```

Only after a clear review, rerun the scatter command with `--private-seed /content/repetitions.seed`. Repeat the tails panel with `--scatter`, a new output directory `/content/study/validation` and a separate `--private-seed /content/mixtures.seed`. Review again with `--validation`. Retain both seeds outside the artifacts. The transformed public problem remains a familiar target. The repeated trials are research diagnostics only.

For [experiment 012](https://github.com/Numenomics/planning/tree/main/research/cascade-next/012), build the `robust` worker in place of `balanced`, using the frozen v0.3, guided and radii controls from 011. Append `--robust` to the repeated scatter command and replace `--scatter` with `--robust` on both ordinary panels. The review identifies the study from the arm list. Use fresh output directories and new private seeds only after a clear review.
