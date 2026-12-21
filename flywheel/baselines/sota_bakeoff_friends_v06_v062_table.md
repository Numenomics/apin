# cascade_v062 Metered Baseline Bake-Off (`applied_v06`)

- **plan_id:** `026b8728304a120e`
- **split:** `applied_v06`
- **hardware_profile:** `cpu-4`
- **numenomics_git_sha:** `4dfd93a81a1fa6eadee9c306528498aa2eadb5a5`
- **worker_sha256:** `a29ce408eac8088ff09d1b4659d7981c6129a73d99244ab76cb8405ffa951337`
- **quarantined_shards:** `[0, 1, 5, 6]` (`included`)
- **access_contract:** `blackbox, whitebox`
| Target | Method | Contract | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean (R̂≤1.05) | R̂≤1.01 | R-hat | Divs | Wall (s) | Evals |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `friends_horseshoe_sparse` | `cascade_v062_whitebox` | `whitebox` | 184.6 | 15.83 | 0.413 | 4/4 | 0/4 | 1.015 | 0 | 11.66 | 447408 |
| `friends_horseshoe_sparse` | `cascade_v062_blackbox` | `blackbox` | 6.9 | 0.03 | 0.001 | 0/4 | 0/4 | 1.802 | 40 | 246.55 | 9162276 |
| `friends_horseshoe_sparse` | `nutpie` | `—` | 8.7 | 0.10 | 0.002 | 0/4 | 0/4 | 1.753 | 2730 | 85.05 | 5520180 |
| `friends_horseshoe_sparse` | `cmdstan_diag_e` | `—` | 5.9 | 0.07 | 0.001 | 0/4 | 0/4 | 1.410 | 752 | 88.12 | 7075788 |
| `friends_horseshoe_sparse` | `cmdstan_dense_e` | `—` | 21.1 | 0.15 | 0.003 | 0/4 | 0/4 | 1.290 | 1534 | 137.65 | 6555880 |
| `friends_horseshoe_sparse` | `walnutpie` | `—` | 0.0 | 0.00 | 0.000 | 0/4 | 0/4 | 3.563 | — | 14.34 | 598426 |
| `friends_horseshoe_sparse` | `numpyro` | `—` | 20.2 | 0.14 | 0.003 | 0/4 | 0/4 | 1.421 | 676 | 143.94 | 7103194 |
| `friends_horseshoe_sparse` | `blackjax_nuts` | `—` | 13.7 | 0.09 | 0.002 | 0/4 | 0/4 | 1.283 | 1045 | 144.74 | 6787952 |
| `friends_pk_ode_hier` | `cascade_v062_whitebox` | `whitebox` | 175.4 | 7.40 | 0.514 | 4/4 | 0/4 | 1.013 | 0 | 23.70 | 341180 |
| `friends_pk_ode_hier` | `cascade_v062_blackbox` | `blackbox` | 182.8 | 4.35 | 0.344 | 0/4 | 0/4 | 1.071 | 1 | 42.00 | 530750 |
| `friends_pk_ode_hier` | `nutpie` | `—` | 2.3 | 0.03 | 0.002 | 0/4 | 0/4 | 1.036 | 125 | 70.12 | 997192 |
| `friends_pk_ode_hier` | `cmdstan_diag_e` | `—` | 86.3 | 0.95 | 0.053 | 0/4 | 0/4 | 1.031 | 166 | 90.44 | 1624858 |
| `friends_pk_ode_hier` | `cmdstan_dense_e` | `—` | 133.3 | 2.52 | 0.171 | 0/4 | 0/4 | 1.024 | 83 | 52.83 | 777472 |
| `friends_pk_ode_hier` | `walnutpie` | `—` | 0.1 | 0.01 | 0.000 | 0/4 | 0/4 | 2.561 | — | 24.50 | 267790 |
| `friends_pk_ode_hier` | `numpyro` | `—` | 48.6 | 0.52 | 0.028 | 0/4 | 0/4 | 1.038 | 206 | 93.18 | 1719024 |
| `friends_pk_ode_hier` | `blackjax_nuts` | `—` | 0.6 | 0.01 | 0.000 | 0/4 | 0/4 | 1.319 | 133 | 82.33 | 1514626 |
| `friends_meas_error_missing` | `cascade_v062_whitebox` | `whitebox` | 186.2 | 104.58 | 1.642 | 4/4 | 4/4 | 1.004 | 0 | 1.78 | 113370 |
| `friends_meas_error_missing` | `cascade_v062_blackbox` | `blackbox` | 182.0 | 158.62 | 1.395 | 4/4 | 4/4 | 1.005 | 0 | 1.15 | 130459 |
| `friends_meas_error_missing` | `nutpie` | `—` | 231.5 | 67.77 | 0.701 | 1/4 | 4/4 | 1.005 | 2 | 3.42 | 330076 |
| `friends_meas_error_missing` | `cmdstan_diag_e` | `—` | 157.9 | 28.06 | 0.335 | 4/4 | 1/4 | 1.011 | 0 | 5.63 | 471490 |
| `friends_meas_error_missing` | `cmdstan_dense_e` | `—` | 228.5 | 4.80 | 0.108 | 4/4 | 3/4 | 1.008 | 0 | 47.57 | 2106606 |
| `friends_meas_error_missing` | `walnutpie` | `—` | 0.1 | 0.04 | 0.001 | 0/4 | 0/4 | 1.789 | — | 3.15 | 190992 |
| `friends_meas_error_missing` | `numpyro` | `—` | 205.2 | 9.57 | 0.437 | 4/4 | 2/4 | 1.010 | 0 | 21.44 | 469800 |
| `friends_meas_error_missing` | `blackjax_nuts` | `—` | 209.7 | 11.85 | 0.448 | 4/4 | 4/4 | 1.006 | 0 | 17.69 | 467581 |
| `friends_dyadic_network` | `cascade_v062_whitebox` | `whitebox` | 242.3 | 109.81 | 2.117 | 4/4 | 4/4 | 1.006 | 0 | 2.21 | 114492 |
| `friends_dyadic_network` | `cascade_v062_blackbox` | `blackbox` | 169.1 | 97.70 | 1.090 | 4/4 | 1/4 | 1.014 | 0 | 1.73 | 155120 |
| `friends_dyadic_network` | `nutpie` | `—` | 278.6 | 68.47 | 0.881 | 4/4 | 0/4 | 1.015 | 0 | 4.07 | 316200 |
| `friends_dyadic_network` | `cmdstan_diag_e` | `—` | 208.2 | 43.93 | 0.460 | 4/4 | 1/4 | 1.017 | 0 | 4.74 | 453101 |
| `friends_dyadic_network` | `cmdstan_dense_e` | `—` | 212.0 | 7.33 | 0.104 | 1/4 | 3/4 | 1.007 | 1 | 28.91 | 2034688 |
| `friends_dyadic_network` | `walnutpie` | `—` | 43.5 | 19.78 | 0.240 | 0/4 | 0/4 | 1.162 | — | 2.20 | 181016 |
| `friends_dyadic_network` | `numpyro` | `—` | 192.6 | 13.66 | 0.434 | 4/4 | 1/4 | 1.014 | 0 | 14.10 | 443478 |
| `friends_dyadic_network` | `blackjax_nuts` | `—` | 151.3 | 10.47 | 0.342 | 4/4 | 0/4 | 1.014 | 0 | 14.46 | 442846 |
| `friends_weibull_survival` | `cascade_v062_whitebox` | `whitebox` | 151.8 | 40.95 | 1.650 | 4/4 | 4/4 | 1.005 | 0 | 3.71 | 92014 |
| `friends_weibull_survival` | `cascade_v062_blackbox` | `blackbox` | 141.7 | 39.77 | 1.356 | 4/4 | 1/4 | 1.022 | 0 | 3.56 | 104480 |
| `friends_weibull_survival` | `nutpie` | `—` | 275.4 | 48.85 | 1.109 | 3/4 | 1/4 | 1.018 | 0 | 5.64 | 248347 |
| `friends_weibull_survival` | `cmdstan_diag_e` | `—` | 176.4 | 29.29 | 0.560 | 3/4 | 1/4 | 1.011 | 0 | 6.02 | 314654 |
| `friends_weibull_survival` | `cmdstan_dense_e` | `—` | 229.0 | 38.45 | 0.776 | 0/4 | 2/4 | 1.010 | 3 | 5.95 | 295147 |
| `friends_weibull_survival` | `walnutpie` | `—` | 0.1 | 0.02 | 0.000 | 0/4 | 0/4 | 5.250 | — | 4.98 | 210740 |
| `friends_weibull_survival` | `numpyro` | `—` | 180.2 | 15.55 | 0.599 | 4/4 | 1/4 | 1.010 | 0 | 11.59 | 300878 |
| `friends_weibull_survival` | `blackjax_nuts` | `—` | 192.6 | 16.53 | 0.652 | 4/4 | 0/4 | 1.024 | 0 | 11.66 | 295544 |
| `friends_mrp_crossed_logistic` | `cascade_v062_whitebox` | `whitebox` | 242.1 | 24.43 | 1.471 | 4/4 | 0/4 | 1.014 | 0 | 9.91 | 164576 |
| `friends_mrp_crossed_logistic` | `cascade_v062_blackbox` | `blackbox` | 337.3 | 24.39 | 1.728 | 3/4 | 0/4 | 1.025 | 0 | 13.83 | 195153 |
| `friends_mrp_crossed_logistic` | `nutpie` | `—` | 28.5 | 1.14 | 0.077 | 2/4 | 1/4 | 1.018 | 0 | 24.99 | 368714 |
| `friends_mrp_crossed_logistic` | `cmdstan_diag_e` | `—` | 321.9 | 10.64 | 0.610 | 4/4 | 1/4 | 1.018 | 0 | 30.25 | 527609 |
| `friends_mrp_crossed_logistic` | `cmdstan_dense_e` | `—` | 192.2 | 3.99 | 0.238 | 0/4 | 1/4 | 1.015 | 24 | 48.20 | 806068 |
| `friends_mrp_crossed_logistic` | `walnutpie` | `—` | 15.0 | 1.37 | 0.109 | 0/4 | 0/4 | 1.451 | — | 10.92 | 137278 |
| `friends_mrp_crossed_logistic` | `numpyro` | `—` | 141.8 | 2.70 | 0.281 | 4/4 | 1/4 | 1.018 | 0 | 52.46 | 504168 |
| `friends_mrp_crossed_logistic` | `blackjax_nuts` | `—` | 296.2 | 4.86 | 0.531 | 3/4 | 2/4 | 1.010 | 0 | 60.90 | 558266 |
| `friends_hmm_regime` | `cascade_v062_whitebox` | `whitebox` | 211.2 | 8.15 | 1.325 | 4/4 | 4/4 | 1.004 | 0 | 25.91 | 159458 |
| `friends_hmm_regime` | `cascade_v062_blackbox` | `blackbox` | 0.2 | 0.00 | 0.001 | 2/4 | 0/4 | 1.055 | 0 | 68.54 | 320248 |
| `friends_hmm_regime` | `nutpie` | `—` | 0.1 | 0.00 | 0.000 | 0/4 | 0/4 | 2.059 | 4 | 118.44 | 910080 |
| `friends_hmm_regime` | `cmdstan_diag_e` | `—` | 0.3 | 0.00 | 0.000 | 0/4 | 0/4 | 1.530 | 4 | 138.09 | 1318853 |
| `friends_hmm_regime` | `cmdstan_dense_e` | `—` | 0.3 | 0.01 | 0.001 | 0/4 | 0/4 | 1.534 | 6 | 63.71 | 606534 |
| `friends_hmm_regime` | `walnutpie` | `—` | 0.1 | 0.00 | 0.001 | 0/4 | 0/4 | 2.083 | — | 40.17 | 236458 |
| `friends_hmm_regime` | `numpyro` | `—` | 0.1 | 0.00 | 0.000 | 0/4 | 0/4 | 1.666 | 1 | 268.82 | 2105430 |
| `friends_hmm_regime` | `blackjax_nuts` | `—` | 0.2 | 0.00 | 0.000 | 0/4 | 0/4 | 1.815 | 4 | 117.14 | 1212222 |
