# Cascade & APIN release viewer (`eval.numenomics.com`)

Static release comparison viewer served at [eval.numenomics.com](https://eval.numenomics.com) from `eval/web/`. The browser loads [`web/data/releases.json`](web/data/releases.json) and can also inspect local `apin.run.v1` JSON files directly in the browser.

## Releases

**Cascade v0.5.2** reads measured CPU studies from `flywheel/baselines/`. The `posteriordb` split covers six public Stan models. The `posteriordb_holdout` split adds two locked cases. Each study has a `sota_bakeoff_cpu1_<split>.json` and a `sota_bakeoff_cpun_<split>.json` file. The multicore lane comes from the hardware profile in the file. The viewer omits unavailable peers from comparisons.

Use `--require-complete` on the release exporter to require all four files and check seed coverage before publication. The archived release can still be checked without those measurements.

- **Cascade v0.5 (`v05_sota.json`)**: Three-lane Referee v2 paired bake-off (`cpu-1`, `cpu-8`, `gpu-T4` across `dev`, `val`, `holdout`, and `applied` Friends models), paired with `Prism` SBI (`v05_prism_sbi.json`) and Epistemic PFN (`v05_pfn_ppd.json`) benchmarks exported from [`flywheel/baselines/`](../flywheel/baselines/).
- **Historical archives (`4527f33` – `9ed045a`)**: Frozen pre-`apin` Cascade v0.3 progression snapshots retained as immutable records.

## Verify and test

Run from the `apin` repository root:

```bash
python3 eval/scripts/export_v05_apin_release.py --check
node --test eval/tests/results.test.js
python3 -m unittest discover -s eval/tests
```

[`wrangler.toml`](wrangler.toml) deploys `eval/web/` to Cloudflare Workers (`eval.numenomics.com`).
