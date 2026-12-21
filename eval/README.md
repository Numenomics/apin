# Numenomics evaluation viewer (`eval.numenomics.com`)

Static release comparison viewer served at [eval.numenomics.com](https://eval.numenomics.com) from `eval/web/`. The browser loads [`web/data/releases.json`](web/data/releases.json) and can also inspect local `apin.run.v1` JSON files directly in the browser.

## Releases

**Numenomics v0.6.2 (`v0.6.2.json`)** reads measured 8-block dual-mode (`numenomics` white-box hero + `cascade_v06_blackbox` peer) evaluation studies from `flywheel/baselines/`, with `v0.6.0`, `v0.5.3`, and `v0.5.2` archived:
- **Cascade**: `cpu-1` (20 targets), `cpu-4` (27 targets including 7 applied & BNN models and 8 `posteriordb` models), and GPU workloads (`gpu-T4` lane on RTX 5090), plus the standalone v0.6 applied textbook suite (`flywheel/baselines/sota_bakeoff_friends_v06_v062.json`).
- **Cascade versions (`v0.6.2_cascade_versions.json`)**: Paired 8-block comparison of Cascade `v0.2.0` through `v0.5.3`, `v0.6.0-blackbox`, `v0.6.0-whitebox`, `v0.6.2-blackbox`, and `v0.6.2` against `nutpie`.
- **Prism (`v0.6.2_prism_sbi.json`)**: Simulation-based inference and amortized posterior tasks.
- **Epistemic PFN (`v0.6.2_pfn_ppd.json`)**: Joint posterior predictive distributions on declared and blind-discovery families.

Use `--require-complete` on the release exporter to require all four `posteriordb` studies and check seed coverage before publication.

## Verify and test

Run from the `apin` repository root:

```bash
python3 eval/scripts/export_v05_apin_release.py --check
node --test eval/tests/results.test.js
python3 -m unittest discover -s eval/tests
```

[`wrangler.toml`](wrangler.toml) deploys `eval/web/` to Cloudflare Workers (`eval.numenomics.com`).
