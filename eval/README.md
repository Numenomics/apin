# Numenomics evaluation viewer (`eval.numenomics.com`)

Static release comparison viewer served at [eval.numenomics.com](https://eval.numenomics.com) from `eval/web/`. The browser loads [`web/data/releases.json`](web/data/releases.json) and can also inspect local `apin.run.v1` JSON files directly in the browser.

## Releases

**Numenomics v0.7.2 (`v0.7.2.json`)** reads measured 8-block dual-mode (`numenomics` white-box hero + `cascade_v06_blackbox` peer) evaluation studies from `flywheel/baselines/` (recording ordinary bulk/tail ESS alongside Bias-ESS), with `v0.7.1`, `v0.7.0`, `v0.6.2`, `v0.6.0`, `v0.5.3`, and `v0.5.2` archived:
- **Cascade**: `cpu-1` (20 targets), `cpu-4` (37 targets including 4 applied hierarchical/GP models, 7 textbook applied models from `sota_bakeoff_friends_v06_v072.json`, 3 classification BNN models, 3 regression BNN models from `sota_bakeoff_bnn.json` plus `bnn_protocol.json`, and 8 `posteriordb` models), and GPU workloads (`gpu-T4` lane on RTX 5090).
- **Cascade versions (`v0.7.2_cascade_versions.json`)**: Paired comparison of Cascade `v0.2.0` through `v0.5.3`, `v0.6.0`, `v0.6.2`, `v0.7.0`, `v0.7.1`, `v0.7.2-blackbox`, and `v0.7.2` against `nutpie`.
- **Prism (`v0.7.2_prism_sbi.json`)**: Simulation-based inference and amortized posterior tasks.
- **Epistemic PFN (`v0.7.2_pfn_ppd.json`)**: Joint posterior predictive distributions on declared and blind-discovery families.

Use `--require-complete` on the release exporter to require all four `posteriordb` studies and both BNN documents below, and to check seed coverage before publication.

### The BNN benchmarks of two papers

From the next release on, the BNN tab also covers the regression networks of Wiese et al. (2023) and Izmailov et al. (2021). Two documents in `flywheel/baselines/` feed it:

```bash
# Ranked by the referee: the three networks with a certified reference (split `applied_bnn`).
uv run python scripts/run_friends_v06_bakeoff.py --split applied_bnn --dual-mode --worker "$WORKER" --n-seeds 8 \
  --out-json flywheel/baselines/sota_bakeoff_bnn.json --out-md flywheel/baselines/sota_bakeoff_bnn_table.md
# All of them, by the papers' predictive scores and against the papers' samplers.
uv run --with numpyro python scripts/run_bnn_protocol.py --methods "numenomics_whitebox:$WORKER" nutpie \
  wiese_nuts wiese_single_chain map_ensemble --out flywheel/baselines/bnn_protocol.json
```

Use the seeds, draws, threads and timeout of the other `cpu-4` studies: the exporter rejects a lane with two budgets. `wiese_nuts` at the paper's 1,274 chains takes 50 to 120 million gradients per run on the smallest networks, a few minutes on four threads, and did not finish in 40 minutes on `bnn_yacht_tanh3`, so it times out there. `wiese_nuts:100` runs fewer chains, and the row then says that it is not at the paper's setting. `izmailov_hmc` takes five million gradients per run and is meant for the `relu50` networks (`--cases bnn_concrete_relu50 bnn_energy_relu50 bnn_yacht_relu50`).

## The page

`tokens.css` (colours and fonts), `chrome.css` (header and footer) and `theme.js` match numenomics.com. Keep them identical to the copies in `flywheel/public/assets/`.

`web/` is plain HTML, CSS and JavaScript with no build step.

- `results.js` reads releases and uploads and turns them into rows. It decides which tab a row belongs to (`sectionOf`), which methods are ours (`ownMethods`) and what counts as a clean run (`cleanRuns`).
- `charts.js` draws marks on one shared scale per measure.
- `app.js` holds the page state and renders one tab at a time.

Every tab has the same order: tabs, one bar with the measure and the scope, Results, then Diagnostics. A measure or thread count that a tab lacks is disabled in place, so nothing moves. The page starts on Bias-ESS per second with four threads. If a tab lacks the selected measure or thread count, it selects the first available option.

| Tab | Main measure | Also shown |
| --- | --- | --- |
| Overview, Synthetic, PosteriorDB, Applied & Textbook, BNN | Bias-ESS per second, per 1,000 evaluations, or per run | clean runs; predictions for BNN |
| GPU | Bias-ESS per second or per run | moment errors, time, R̂, ESS |
| SBI & PFN | energy skill (SBI), energy score (PFN) | C2ST, log density, NLL, CRPS, time, 90% coverage |
| Versions | Bias-ESS as a multiple of `nutpie` | clean runs |

Rules the page keeps:

- White-box Cascade is always the light box and black-box the dark one, in both themes. A release that did not record its access contract shows plain “Cascade”.
- A diagnostic that was not recorded shows a dash. It is never counted as a pass or a failure.
- Ordinary ESS appears once a run records `median_min_ess_bulk` (and optionally `median_min_ess_tail`) per case and method in `apin.run.v1`. The exporter passes both through.
- A paired risk contrast is shown only if it agrees with the Cascade result of the same release. Peers carried over from an older release keep contrasts against the older Cascade.
- Versions are summarised within one suite and thread count, and a failed run counts as zero.
- Development splits (dev, val, holdout) are not shown as groups.

## Verify and test

Run from the `apin` repository root:

```bash
python3 eval/scripts/export_v05_apin_release.py --check
node --test eval/tests/results.test.js
python3 -m unittest discover -s eval/tests
```

[`wrangler.toml`](wrangler.toml) deploys `eval/web/` to Cloudflare Workers (`eval.numenomics.com`).
