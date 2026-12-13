# Local Cascade trials

Run a full Rust sampler against APIN’s public single-core Frontier panel. The public competition still accepts self-contained source files. This command builds trusted local checkouts, uses the local broker settings and writes a development record. It has no Flywheel submission or sealed evaluation step.

## Reproduce experiment 001

Use sibling Git checkouts called `apin` and `numenomics` on Linux. Use [the engine experiment](https://github.com/Numenomics/numenomics/blob/09e2cb2/docs/CASCADE-NEXT.md) or a descendant that keeps the v0.3 crates intact. The comparison needs the history containing the [v0.3 baseline](https://github.com/Numenomics/numenomics/tree/cascade-v0.3). Run from a clean APIN checkout with uv and Rust.

```bash
uv run --frozen apin doctor
uv run --frozen python -m contenders_cascade.trial runs/coordinates.json --reps 3
```

The runner builds the single `numenomics-worker` binary from the pinned `numenomics` engine checkout (`cargo build --locked --release -p numenomics-engine --bin numenomics-worker`). It runs each arm as `numenomics-worker --arm <arm>` through the same brokered oracle contract (dimension, seed, budget, transformed coordinates only). The runner uses APIN’s public Generalist transforms and seeds, rotates execution order and pins workers to one CPU. It records both Git revisions, binary hashes, execution order, per-run errors, Standard passes and open scores. The file is written only after scoring. Choose a new output path on each run.

| Worker | What it measures |
| --- | --- |
| v03 | The v0.3 engine’s opaque target route with its default accuracy and APIN’s evaluation limit. Reject partial output. Select at most 600 evenly spaced draws. |
| identity | A fixed-length vNext Metropolis chain in the supplied coordinates. |
| quadratic | The same chain in coordinates estimated from gradients, including the cost of fitting the transform. |

The `paired_standard` section matches runs by geometry and replicate. For each deadline it lists Standard passes gained and lost. Inspect both lists even if pass counts are unchanged. A higher open score alone cannot justify promotion.

Only the identity and quadratic pair isolates the method change. Both provide exploratory trajectories. v0.3 also enforces its own completion conditions. A worker error appears as a crash in APIN, with the original reason in the record. A successful worker exit says nothing about accuracy. Check Standard separately at 1, 5 and 15 seconds. The 100,000-call ceiling and the single-core socket overhead can dominate these small synthetic problems. This protocol cannot measure graph simplification or predict native production throughput.

## Run the next experiment

1. Write down the hypothesis, expected failure cases, paired control and criterion for keeping the change. Use a parent commit and a new trial name. Keep the case definitions, scoring rules and v0.3 reference fixed.
2. For a method, state the mathematical assumptions and give a counterexample or limiting case. For a speed change, check agreement with the reference on the same random streams before timing. Use the same binary on all six geometries.
3. Inspect each case and seed. Record regressions, timeouts and failed ideas alongside the gains. After two failed attempts at one mechanism, switch hypotheses.
4. Confirm promising results on independent models and external baselines at matched accuracy before changing production or writing up a result. Track method contributions and implementation gains separately.

## Check the adapter

```bash
uv run --frozen python -m pytest -q tests/test_cascade_trial.py tests/test_frontier_eval.py
cargo test --locked --release -p numenomics-engine --bin numenomics-worker --manifest-path ../numenomics/Cargo.toml
```

## Compare transport on the public panel

Use the same sibling checkouts and public seeds as above. The following command compares v0.3, refresh and transport in three rotating positions. The saved report includes each pair in the same order. No public leaderboard submission occurs.

```bash
uv run --frozen python -m contenders_cascade.trial runs/transport.json --transport --reps 3
```

This panel uses the existing APIN Standard criteria. Its results cannot be pooled with [the known-law study](../research/README.md), which has different error definitions and reference distributions.

## Follow-up candidates

The Frontier runner also accepts `--extensions` for transport, grid and mixture, `--guarded` for transport, mixture and guarded, and `--ensemble` for transport, guarded and ensemble. The three workers run in rotating order with common seeds. Use one option at a time.

For a faster paired check on a prepared Colab CPU, compile the two named executables in the sibling workspace and prepare both the [known-law](../research/README.md) and [unknown-scale](../research/schools/README.md) models. Keep the latter in the `schools` subdirectory of the model directory. Use untouched cases for validation and keep the evaluator seed separate.

```bash
python -m scripts.compare_cascade /content runs/guarded transport guarded
python -m scripts.compare_cascade /content runs/guarded-fresh transport guarded --private-seed /content/evaluator.seed
```

The [paired checker](../scripts/compare_cascade.py) includes hashes of the measured artifacts and per-run errors. The fresh run omits all fixed cases and both schools parameterizations. It tests different instances drawn from the existing problem families. The checker supplies a research comparison only. Re-run the full external panel on a frozen candidate before considering production use.
