# Self-Hosted Native Cascade 3-Regime Evaluation

> **Reconciliation with [`models/num/parity_receipts.json`](../models/num/parity_receipts.json) (v0.8.0):**
> The table below preserves the historical 14-model (`posteriordb` 8 + `frontier_dev` 6) single-seed (`seed=1`) v0.7 3-regime snapshot.
> Authoritative v0.8.0 native `.num` lowering & gradient parity receipts live in `models/num/parity_receipts.json` (`bridgestan_version: "2.9.0"`):
> - **Total verified `.num` models:** `31 / 31` passed (`tol = 1e-10`, relative lp & gradient errors `< 1e-10`; covers `v08_dev`, `v08_posteriordb`, `v08_posteriordb_holdout`, `v08_orthogonal`, `v08_applied_v06`, and `radon_varying_slopes` showcase).
> - **Updated structural Pass 4 reductions (vs. historical table below):** `pdb_eight_schools_noncentered` now also lowers `10 -> 2` (matching `pdb_eight_schools_centered`), `pdb_radon_variable_intercept_slope_noncentered` lowers `175 -> 5`, and `radon_varying_slopes` lowers `176 -> 6`.
> - **Updated `ported` (Stan-importer) coverage on `posteriordb`:** `6 / 8` (`pdb_garch11` is `ported_status: "unsupported"` due to improper flat prior on `mu`, and `pdb_lotka_volterra` is `ported_status: "unsupported"` due to vector literal; the historical `7 / 8` figure below predated the stricter flat-prior import check).
> - **Compile-inclusive timing:** All v0.8.0 `full_native` and `whitebox` release tables in `eval/web/data/releases/v0.8.0.json` report compile-inclusive `total_s` alongside `compile_s` and `wall_s`.

- **Zero BridgeStan at eval time:** verified (`bridgestan` never imported)
- **Historical v0.7 snapshot config:** single-seed run (`seed=1`), `n_chains=4`, `draws_per_chain=500`, `max_evals=500000`, `threads=4`
- **Disclosure:** Among the 14 standard benchmark models, structural elimination (Pass 4) fires on `pdb_eight_schools_centered` (`10 -> 2`); the remaining 13 models exercise identical reduced dimensions in `full_native` and `blackbox` (confirming lowering parity). On `frontier_dev`, 4/6 reach `Precision` and 2/6 (`exact_multimodal_4d`, `exact_funnel_10d`) reach `Standard`. Showcase rows report runtime, evals, and divergences (no external reference ESS/accuracy).

## Summary by Regime

| Regime | Suite | Coverage | Pass Rate | Median Wall (s) | Median Evals | Total Divs |
|---|---|---:|---:|---:|---:|---:|
| `full_native` | `posteriordb` | 8/8 | 8/8 | 0.036 | 28,780 | 0 |
| `full_native` | `frontier_dev` | 6/6 | 6/6 | 0.017 | 2,961 | 0 |
| `ported` | `posteriordb` | 7/8 | 7/7 | 0.036 | 25,720 | 0 |
| `ported` | `frontier_dev` | 0/6 | 0/0 | — | — | 0 |
| `blackbox` | `posteriordb` | 8/8 | 8/8 | 0.037 | 34,673 | 0 |
| `blackbox` | `frontier_dev` | 6/6 | 6/6 | 0.017 | 2,961 | 0 |

## Per-Model Comparison (`posteriordb` + `frontier_dev`)

| Case | Regime | Dim | Route | Reliability | Rung | MinESS | MaxRhat | Evals | Wall(s) | Divs |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `pdb_eight_schools_centered` | `full_native` | 10->2 | `AdaptiveWalnuts` | ok | Precision | 1221 | 1.004 | 18,441 | 0.015 | 0 |
| `pdb_eight_schools_centered` | `ported` | 10->2 | `AdaptiveWalnuts` | ok | Precision | 899 | 1.004 | 18,948 | 0.020 | 0 |
| `pdb_eight_schools_centered` | `blackbox` | 10->10 | `AdaptiveWalnuts` | ok | Precision | 1421 | 1.001 | 61,065 | 0.033 | 0 |
| `pdb_eight_schools_noncentered` | `full_native` | 10->10 | `AdaptiveWalnuts` | ok | Precision | 1205 | 1.006 | 38,624 | 0.036 | 0 |
| `pdb_eight_schools_noncentered` | `ported` | 10->10 | `AdaptiveWalnuts` | ok | Precision | 1094 | 1.003 | 49,104 | 0.036 | 0 |
| `pdb_eight_schools_noncentered` | `blackbox` | 10->10 | `AdaptiveWalnuts` | ok | Precision | 1205 | 1.006 | 38,624 | 0.037 | 0 |
| `pdb_blr` | `full_native` | 6->6 | `AdaptiveWalnuts` | ok | Precision | 2182 | 1.004 | 31,841 | 0.033 | 0 |
| `pdb_blr` | `ported` | 6->6 | `AdaptiveWalnuts` | ok | Precision | 2182 | 1.004 | 31,841 | 0.027 | 0 |
| `pdb_blr` | `blackbox` | 6->6 | `AdaptiveWalnuts` | ok | Precision | 2182 | 1.004 | 31,841 | 0.023 | 0 |
| `pdb_gp_regr` | `full_native` | 3->3 | `AdaptiveWalnuts` | ok | Precision | 2119 | 1.002 | 25,720 | 0.031 | 0 |
| `pdb_gp_regr` | `ported` | 3->3 | `AdaptiveWalnuts` | ok | Precision | 2119 | 1.002 | 25,720 | 0.031 | 0 |
| `pdb_gp_regr` | `blackbox` | 3->3 | `AdaptiveWalnuts` | ok | Precision | 2119 | 1.002 | 25,720 | 0.031 | 0 |
| `pdb_garch11` | `full_native` | 4->4 | `AdaptiveWalnuts` | ok | Precision | 1016 | 1.006 | 37,506 | 0.387 | 0 |
| `pdb_garch11` | `ported` | 4->4 | `AdaptiveWalnuts` | ok | Precision | 1016 | 1.006 | 37,506 | 0.394 | 0 |
| `pdb_garch11` | `blackbox` | 4->4 | `AdaptiveWalnuts` | ok | Precision | 1016 | 1.006 | 37,506 | 0.387 | 0 |
| `pdb_low_dim_gauss_mix` | `full_native` | 5->5 | `AdaptiveWalnuts` | ok | Precision | 2688 | 1.004 | 22,343 | 0.130 | 0 |
| `pdb_low_dim_gauss_mix` | `ported` | 5->5 | `AdaptiveWalnuts` | ok | Precision | 2520 | 1.004 | 21,067 | 0.124 | 0 |
| `pdb_low_dim_gauss_mix` | `blackbox` | 5->5 | `AdaptiveWalnuts` | ok | Precision | 2688 | 1.004 | 22,343 | 0.125 | 0 |
| `pdb_arma11` | `full_native` | 4->4 | `AdaptiveWalnuts` | ok | Precision | 2917 | 1.002 | 21,647 | 0.035 | 0 |
| `pdb_arma11` | `ported` | 4->4 | `AdaptiveWalnuts` | ok | Precision | 2917 | 1.002 | 21,647 | 0.051 | 0 |
| `pdb_arma11` | `blackbox` | 4->4 | `AdaptiveWalnuts` | ok | Precision | 2917 | 1.002 | 21,647 | 0.037 | 0 |
| `pdb_lotka_volterra` | `full_native` | 8->8 | `AdaptiveWalnuts` | ok | Precision | 1709 | 1.004 | 46,809 | 7.420 | 0 |
| `pdb_lotka_volterra` | `ported` | 8->None | `—` | unsupported | — | — | — | 0 | 0.013 | 0 |
| `pdb_lotka_volterra` | `blackbox` | 8->8 | `AdaptiveWalnuts` | ok | Precision | 1709 | 1.004 | 46,809 | 7.442 | 0 |
| `exact_bimodal_2d` | `full_native` | 2->2 | `FrozenStudentImh` | ok | Precision | 1555 | 0.999 | 2,500 | 0.015 | 0 |
| `exact_bimodal_2d` | `ported` | 2->None | `—` | unsupported | — | — | — | 0 | 0.009 | 0 |
| `exact_bimodal_2d` | `blackbox` | 2->2 | `FrozenStudentImh` | ok | Precision | 1555 | 0.999 | 2,500 | 0.013 | 0 |
| `exact_multimodal_4d` | `full_native` | 4->4 | `FrozenStudentImh` | ok | Standard | 1439 | 1.002 | 2,778 | 0.015 | 0 |
| `exact_multimodal_4d` | `ported` | 4->None | `—` | unsupported | — | — | — | 0 | 0.009 | 0 |
| `exact_multimodal_4d` | `blackbox` | 4->4 | `FrozenStudentImh` | ok | Standard | 1439 | 1.002 | 2,778 | 0.016 | 0 |
| `exact_student_t_4d` | `full_native` | 4->4 | `FrozenStudentImh` | ok | Precision | 1709 | 1.001 | 2,681 | 0.013 | 0 |
| `exact_student_t_4d` | `ported` | 4->None | `—` | unsupported | — | — | — | 0 | 0.010 | 0 |
| `exact_student_t_4d` | `blackbox` | 4->4 | `FrozenStudentImh` | ok | Precision | 1709 | 1.001 | 2,681 | 0.015 | 0 |
| `exact_funnel_10d` | `full_native` | 10->10 | `AdaptiveWalnuts` | ok | Standard | 1534 | 1.003 | 40,520 | 0.031 | 0 |
| `exact_funnel_10d` | `ported` | 10->None | `—` | unsupported | — | — | — | 0 | 0.012 | 0 |
| `exact_funnel_10d` | `blackbox` | 10->10 | `AdaptiveWalnuts` | ok | Standard | 1534 | 1.003 | 40,520 | 0.030 | 0 |
| `ill_cond_gaussian_100d` | `full_native` | 100->100 | `RowMhmc` | ok | Precision | 1460 | 1.005 | 34,802 | 0.169 | 0 |
| `ill_cond_gaussian_100d` | `ported` | 100->None | `—` | unsupported | — | — | — | 0 | 0.014 | 0 |
| `ill_cond_gaussian_100d` | `blackbox` | 100->100 | `RowMhmc` | ok | Precision | 1460 | 1.005 | 34,802 | 0.171 | 0 |
| `student_t_mix_10d` | `full_native` | 10->10 | `FrozenStudentImh` | ok | Precision | 1126 | 1.008 | 3,145 | 0.018 | 0 |
| `student_t_mix_10d` | `ported` | 10->None | `—` | unsupported | — | — | — | 0 | 0.013 | 0 |
| `student_t_mix_10d` | `blackbox` | 10->10 | `FrozenStudentImh` | ok | Precision | 1126 | 1.008 | 3,145 | 0.018 | 0 |

## Structural Pass Showcase & Matched-Sampler Ablation

| Showcase | Regime | Dim | Certs | Route | Completed | Evals | Wall(s) | Reconstruct(s) | Divs |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `radon_varying_slopes_50g` | `native` | 106->6 | 1 | `AdaptiveWalnuts` | True | 26,144 | 0.157 | 0.0322 | 0 |
| `radon_varying_slopes_50g` | `blackbox` | 106->106 | 0 | `AdaptiveWalnuts` | True | 50,583 | 0.160 | 0.0077 | 0 |
| `matched_walnuts_eight_schools_centered` | `native` | 10->2 | 1 | `AdaptiveWalnuts` | True | 18,417 | 0.008 | 0.0026 | 0 |
| `matched_walnuts_eight_schools_centered` | `blackbox` | 10->10 | 0 | `AdaptiveWalnuts` | True | 61,065 | 0.020 | 0.0016 | 0 |
