# Friends v0.6 Metered Baseline Bake-Off

| Target | Method | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean | R-hat | Divs | Wall (s) | Evals |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `friends_few_group_j4` | `cascade_v06` | 413.3 | 3535.75 | 4.394 | 4/4 | 1.005 | 0 | 0.12 | 94062 |
| `friends_few_group_j4` | `nutpie` | — | — | — | 0/4 | — | — | — | — |
| `friends_few_group_j4` | `cmdstan_diag_e` | 17.2 | 208.82 | 0.172 | 0/4 | 1.025 | 194 | 0.08 | 99836 |
| `friends_ordinal_j5_k4` | `cascade_v06` | 188.3 | 372.28 | 1.767 | 4/4 | 1.005 | 0 | 0.51 | 106549 |
| `friends_ordinal_j5_k4` | `nutpie` | — | — | — | 0/4 | — | — | — | — |
| `friends_ordinal_j5_k4` | `cmdstan_diag_e` | 140.1 | 235.38 | 0.876 | 0/4 | 1.006 | 8 | 0.60 | 159981 |
| `friends_hmetad_sdt` | `cascade_v06` | 169.2 | 128.94 | 0.734 | 4/4 | 1.009 | 0 | 1.31 | 230370 |
| `friends_hmetad_sdt` | `nutpie` | — | — | — | 0/4 | — | — | — | — |
| `friends_hmetad_sdt` | `cmdstan_diag_e` | 12.6 | 13.12 | 0.046 | 0/4 | 1.045 | 174 | 0.96 | 274383 |
| `friends_gp_lengthscale_funnel` | `cascade_v06` | 616.0 | 687.59 | 3.723 | 4/4 | 1.009 | 0 | 0.90 | 165456 |
| `friends_gp_lengthscale_funnel` | `nutpie` | — | — | — | 0/4 | — | — | — | — |
| `friends_gp_lengthscale_funnel` | `cmdstan_diag_e` | 1044.1 | 146.48 | 0.692 | 3/4 | 1.003 | 0 | 7.13 | 1508512 |
| `friends_bnn_xor_moons` | `cascade_v06` | 201.9 | 43.07 | 0.247 | 4/4 | 1.002 | 0 | 4.69 | 816374 |
| `friends_bnn_xor_moons` | `nutpie` | — | — | — | 0/4 | — | — | — | — |
| `friends_bnn_xor_moons` | `cmdstan_diag_e` | 234.8 | 45.02 | 0.203 | 0/4 | 1.002 | 8 | 5.22 | 1155644 |
