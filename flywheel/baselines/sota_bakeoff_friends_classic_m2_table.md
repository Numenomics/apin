# Friends v0.6 Metered Baseline Bake-Off

| Target | Method | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean | R-hat | Divs | Wall (s) | Evals |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `friends_few_group_j4` | `cascade_v06` | 216.2 | 391.51 | 0.480 | 4/4 | 1.012 | 0 | 0.55 | 450694 |
| `friends_few_group_j4` | `nutpie` | 18.1 | 101.49 | 0.255 | 0/4 | 1.066 | 207 | 0.18 | 70883 |
| `friends_few_group_j4` | `cmdstan_diag_e` | 13.3 | 58.77 | 0.124 | 0/4 | 1.016 | 132 | 0.23 | 107624 |
| `friends_ordinal_j5_k4` | `cascade_v06` | 385.5 | 396.88 | 2.067 | 3/4 | 1.007 | 0 | 0.97 | 186525 |
| `friends_ordinal_j5_k4` | `nutpie` | 153.5 | 236.76 | 1.370 | 0/4 | 1.005 | 8 | 0.65 | 112076 |
| `friends_ordinal_j5_k4` | `cmdstan_diag_e` | 67.9 | 83.37 | 0.429 | 0/4 | 1.008 | 10 | 0.81 | 158098 |
| `friends_hmetad_sdt` | `cascade_v06` | 352.0 | 311.66 | 1.989 | 2/4 | 1.006 | 1 | 1.13 | 176940 |
| `friends_hmetad_sdt` | `nutpie` | 88.7 | 82.25 | 0.457 | 0/4 | 1.019 | 90 | 1.08 | 193989 |
| `friends_hmetad_sdt` | `cmdstan_diag_e` | 62.7 | 56.43 | 0.218 | 0/4 | 1.010 | 65 | 1.11 | 287257 |
| `friends_gp_lengthscale_funnel` | `cascade_v06` | 395.2 | 375.24 | 1.843 | 4/4 | 1.007 | 0 | 1.05 | 214373 |
| `friends_gp_lengthscale_funnel` | `nutpie` | 1182.3 | 198.82 | 1.092 | 0/4 | 1.003 | 3 | 5.95 | 1083213 |
| `friends_gp_lengthscale_funnel` | `cmdstan_diag_e` | 935.4 | 137.07 | 0.634 | 3/4 | 1.003 | 0 | 6.82 | 1475550 |
| `friends_bnn_xor_moons` | `cascade_v06` | 200.2 | 45.80 | 0.262 | 4/4 | 1.003 | 0 | 4.37 | 764316 |
| `friends_bnn_xor_moons` | `nutpie` | 322.2 | 55.82 | 0.339 | 0/4 | 1.002 | 17 | 5.77 | 950830 |
| `friends_bnn_xor_moons` | `cmdstan_diag_e` | 234.7 | 43.05 | 0.202 | 0/4 | 1.002 | 4 | 5.45 | 1162555 |
