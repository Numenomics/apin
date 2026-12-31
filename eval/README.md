# Numenomics evaluation viewer (`eval.numenomics.com`)

Static release comparison viewer served at [eval.numenomics.com](https://eval.numenomics.com) from `eval/web/`. The browser loads [`web/data/releases.json`](web/data/releases.json) and can also inspect local `apin.run.v1` JSON files directly in the browser.

## Releases

**Numenomics v0.8.0 ([`v0.8.0.json`](https://eval.numenomics.com/data/releases/v0.8.0.json))** exports the verified 32-model (`bcc1771`) 7-split dual-mode (`numenomics` white-box + `cascade_v06_blackbox` black-box) CPU evaluation suite alongside 7 peers (`nutpie`, `walnutpie`, `cmdstan_diag_e`, `cmdstan_dense_e`, `stanli`, `numpyro`, `blackjax_smc`) and 26-model zero-C++ `.num` `full_native` benchmarks from `flywheel/baselines/sota_bakeoff_v08_*.json`, with `v0.7.2`, `v0.7.1`, `v0.7.0`, `v0.6.2`, `v0.6.0`, `v0.5.3`, and `v0.5.2` archived:
- **Cascade**: `cpu-4` (32 models across `v08_dev` 5, `v08_posteriordb` 6, `v08_posteriordb_holdout` 2, `v08_orthogonal` 7, `v08_applied` 3, `v08_applied_v06` 7, `v08_bnn` 2; 4 seeds × 4,000 draws; 30 public models and 2 private holdouts), 26 `.num` `full_native` models + `radon_varying_slopes` structural showcase, and GPU workloads (`gpu-T4` lane on RTX 5090).
- **Cascade versions (`v0.8.0_cascade_versions.json`)**: Paired comparison of Cascade `v0.2.0` through `v0.7.2`, `v0.8.0-blackbox`, and `v0.8.0` against `nutpie`.
- **Prism (`v0.8.0_prism_sbi.json`)**: Simulation-based inference and amortized posterior tasks.
- **Epistemic PFN (`v0.8.0_pfn_ppd.json`)**: Joint posterior predictive distributions on declared and blind-discovery families.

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

- `results.js` reads releases and uploads and turns them into rows. It decides which tab a row belongs to (`sectionOf`), which methods are ours (`ownMethods`) and what each run says about itself (`runsOf`, `breakdown`).
- `charts.js` draws marks on one shared scale per measure.
- `source.js` says where a model comes from: its provenance badge, how each sampler reaches it, its `.num` and `.stan` source, and the playground link. It decides that a target is held out before it looks at any source.
- `app.js` holds the page state and renders one tab at a time.

Every tab has the same order: tabs, one bar with the measure and the scope, Results, then Diagnostics. A measure or thread count that a tab lacks is disabled in place, so nothing moves. The page starts on Bias-ESS per second with four threads. If a tab lacks the selected measure or thread count, it selects the first available option.

| Tab | Main measure | Also shown |
| --- | --- | --- |
| Overview, Synthetic, PosteriorDB, Applied & Textbook, BNN | Bias-ESS per second, per 1,000 evaluations, or per run; from v0.10.0 also the time to 400 ESS (warm, cold) or 400 Bias-ESS, and peak memory | convergence, divergences and accuracy as separate columns; predictions for BNN |
| GPU | Bias-ESS per second or per run | moment errors, time, R̂, ESS |
| SBI & PFN | energy skill (SBI), energy score (PFN) | C2ST, log density, NLL, CRPS, time, 90% coverage |
| Versions | Bias-ESS as a multiple of `nutpie` | clean runs |

Select a model to open its drawer. **Detailed diagnostics** compares every sampler, then lists every seed of one sampler. **Model source** shows the public `.num` and `.stan` files with a link that opens the model in the playground.

Rules the page keeps:

- Every score shows its fraction of clean runs (`4/4 clean`, `3/4 clean`, `0/4 clean`). Clean means R̂ ≤ 1.05 and no divergences. `0/4 clean` is amber where all runs converged and red where some did not. A cell where no run finished reads `0/4 finished`. `walnutpie` reports no divergences, so its clean rate is N/A and its cells count converged runs instead. An unfinished run counts against every column.
- The page links to the docs for the compiler passes, the certificates and Cascade (`docs` in `web/source.js`). It keeps one line on each.
- The Versions tab uses the same verdicts. It stores medians, so there `0/4 clean` is amber where every run finished, the median R̂ is at most 1.05 and the median divergence count is above zero. The legend says so.
- `walnutpie` emits no divergence flags, so its divergences and clean rate are “N/A †” in every release, including older ones that stored zeros.
- White-box Cascade is always the light box and black-box the dark one, in both themes. A release that did not record its access contract shows plain “Cascade”.
- A diagnostic that was not recorded shows a dash. It is never counted as a pass or a failure.
- Ordinary ESS appears once a run records `median_min_ess_bulk` (and optionally `median_min_ess_tail`) per case and method in `apin.run.v1`. The exporter passes both through.
- A paired risk contrast is shown only if it agrees with the Cascade result of the same release. Peers carried over from an older release keep contrasts against the older Cascade.
- Versions are summarised within one suite and thread count, and a failed run counts as zero.
- Development splits (dev, val, holdout) are not shown as groups.
- Lower is better for the costs (`costs` in `results.js`): the three times to 400 and peak memory. They are never zero. A cell without one shows a dash, and its tooltip says why: not recorded before v0.10.0, not converged, or not finished. The memory of a sampler that did not converge is shown without colour or as a faint mark, sorts last and cannot be the best. The Versions tab does not compare costs.

### Costs, from v0.10.0 on

| Field | Meaning |
| --- | --- |
| `time_to_400_min_ess_warm_s` | Warmup, and sampling scaled to 400 ESS. ESS is the smaller of bulk and tail. |
| `time_to_400_min_ess_cold_s` | The same with compiling. |
| `time_to_400_bias_ess_s` | Warmup, and sampling scaled to a Bias-ESS of 400. |
| `max_rss_mb` | Peak resident memory in MiB. The release stores the median seed (`median_max_rss_mb` of the run document). |

A time is null unless every seed converged. `seed_converged` is exported too: one explicit `false` makes the sampler not converged for the costs, whatever its R̂ says. `cost_context` in the exporter keeps that null and leaves an unrecorded field out, because the page explains the two differently. The drawer also lists `seed_*` values of the warm time, the cold time and the memory.

### Fields that light up on their own

The v0.8.0 documents do not record these. The exporter and the drawer pass them through as soon as a run document has them: `seed_ebfmi`, `seed_compile_s`, `seed_referee` (each entry a `RunVerdict.to_json()`, whose `stats` hold T1 to T5), and `thermal_audit` (the output of `compute_thermal_audit`).

### The three kinds of model

The page and this file use these names, and no others, for where a CPU model comes from:

| Kind | In v0.8.0 | Splits |
| --- | --- | --- |
| **Untransformed public Stan models** | 13 | `v08_posteriordb`, `v08_orthogonal` (seven more PosteriorDB models; the name does not mean a rotation) |
| **Affine-rotated public benchmarks** | 17 | `v08_dev`, `v08_applied`, `v08_applied_v06`, `v08_bnn` |
| **Private holdout models** | 2 | `v08_posteriordb_holdout` |

Affine-rotated benchmarks are public: anyone can read their programs, and only the rotation is drawn at random. Do not call them hidden or held out. `source.js` picks the kind of each row and counts the kinds above each table.

### Model sources and held-out targets

`web/data/model_sources.json` comes from `eval/scripts/export_public_model_sources.py`. It holds only the models that the script lists by name in `PUBLIC_MODELS`, read from files that git tracks. Data goes along when it is at most 24 KB, with 1-based Stan indexes changed to the 0-based ones of `.num`. A parity receipt is shown only while its hashes match both files.

Held-out targets have scores on the page, but no source. The export fails if a private id, a held-out id or the text of a held-out file turns up in the bundle, or if a held-out result row in any file under `web/data` carries source or data. Held-out rows are checked to any depth against a list of allowed fields and value types (`_ROW_FIELDS`), and only fields declared as lists may hold one. So a new field stops the export until it is added there. The exporters check all files in memory first and write none of them if one fails. `export_v08_apin_release.py` (with and without `--check`), `scripts/check_repo_integrity.py` and `tests/test_public_model_sources.py` all run that check. To add a public model, add it to `PUBLIC_MODELS` and run:

```bash
python3 eval/scripts/export_public_model_sources.py
```

## Auditability & independent verification

- **Papers & methodology:** [papers.numenomics.com](https://papers.numenomics.com/) (Paper 18 Split-Reference Evaluation, Paper 23 Cascade, Paper 24 Methodology Report)
- **Lean 4 proofs & `--paranoid` independent kernel replay:** [`Numenomics/pudding/TRUSTED.md`](https://github.com/Numenomics/pudding/blob/main/TRUSTED.md)
- **BridgeStan FP64 parity receipts & 3-regime native eval:** [`models/num/parity_receipts.json`](../models/num/parity_receipts.json) · [`results/native_3regime_eval.md`](../results/native_3regime_eval.md) · [`scripts/verify_num_bridgestan_parity.py`](../scripts/verify_num_bridgestan_parity.py)
- **1-command arbitrary `.stan` verifier & CmdStan comparison:** [`scripts/check_stan_model.py`](../scripts/check_stan_model.py) (`python3 scripts/check_stan_model.py --stan my_model.stan --data my_data.json`)

## Verify and test

Run from the `apin` repository root:

```bash
python3 eval/scripts/export_v08_apin_release.py --check
python3 eval/scripts/export_v05_apin_release.py --check
node --test eval/tests/results.test.js
python3 -m unittest discover -s eval/tests
```

[`wrangler.toml`](wrangler.toml) deploys `eval/web/` to Cloudflare Workers (`eval.numenomics.com`).
