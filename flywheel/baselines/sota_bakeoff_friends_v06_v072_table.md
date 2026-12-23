# cascade_v072 Metered Baseline Bake-Off (`applied_v06`)

- **plan_id:** `026b8728304a120e`
- **split:** `applied_v06`
- **hardware_profile:** `cpu-4`
- **numenomics_git_sha:** `58d46c22afe58be4c7e769a235185ab42ddaa42f`
- **worker_sha256:** `623f47ff48564640e11a069fcfb691f4d0f3dc7277d103a25a0714b90c71e641`
- **quarantined_shards:** `[]` (`excluded`)
- **access_contract:** `blackbox, whitebox`
| Target | Method | Contract | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean (R̂≤1.05) | R̂≤1.01 | R-hat | Divs | Wall (s) | Evals |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `friends_horseshoe_sparse` | `cascade_v072_whitebox` | `whitebox` | 148.8 | 21.50 | 0.354 | 4/4 | 0/4 | 1.013 | 0 | 6.92 | 420763 |
| `friends_horseshoe_sparse` | `cascade_v072_blackbox` | `blackbox` | 11.2 | 0.06 | 0.001 | 0/4 | 0/4 | 1.634 | 74 | 195.26 | 10291161 |
| `friends_horseshoe_sparse` | `nutpie` | `—` | 8.8 | 0.09 | 0.002 | 0/4 | 0/4 | 1.640 | 2506 | 95.47 | 5707878 |
| `friends_horseshoe_sparse` | `cmdstan_diag_e` | `—` | 5.9 | 0.07 | 0.001 | 0/4 | 0/4 | 1.410 | 752 | 85.37 | 7075788 |
| `friends_horseshoe_sparse` | `cmdstan_dense_e` | `—` | 21.1 | 0.17 | 0.003 | 0/4 | 0/4 | 1.290 | 1534 | 125.78 | 6555880 |
| `friends_horseshoe_sparse` | `walnutpie` | `—` | 0.0 | 0.00 | 0.000 | 0/4 | 0/4 | 3.125 | — | 14.42 | 710710 |
| `friends_horseshoe_sparse` | `numpyro` | `—` | 13.6 | 0.09 | 0.002 | 0/4 | 0/4 | 1.392 | 588 | 145.17 | 7178750 |
| `friends_horseshoe_sparse` | `blackjax_nuts` | `—` | 11.6 | 0.08 | 0.002 | 0/4 | 0/4 | 1.435 | 627 | 145.04 | 7142906 |
| `friends_horseshoe_sparse` | `pathfinder` | `—` | 0.0 | 0.02 | — | 0/4 | — | — | — | 0.61 | 0 |
| `friends_horseshoe_sparse` | `blackjax_smc` | `—` | 0.1 | 0.00 | 0.000 | 4/4 | — | — | — | 32.43 | 10209000 |
| `friends_pk_ode_hier` | `cascade_v072_whitebox` | `whitebox` | 147.2 | 5.71 | 0.355 | 4/4 | 1/4 | 1.018 | 0 | 25.80 | 414112 |
| `friends_pk_ode_hier` | `cascade_v072_blackbox` | `blackbox` | 167.9 | 4.33 | 0.387 | 2/4 | 0/4 | 1.067 | 0 | 38.79 | 433794 |
| `friends_pk_ode_hier` | `nutpie` | `—` | 3.4 | 0.05 | 0.004 | 0/4 | 0/4 | 1.392 | 364 | 61.98 | 884150 |
| `friends_pk_ode_hier` | `cmdstan_diag_e` | `—` | 86.3 | 1.04 | 0.053 | 0/4 | 0/4 | 1.031 | 166 | 83.20 | 1624858 |
| `friends_pk_ode_hier` | `cmdstan_dense_e` | `—` | 133.3 | 2.48 | 0.171 | 0/4 | 0/4 | 1.024 | 83 | 53.65 | 777472 |
| `friends_pk_ode_hier` | `walnutpie` | `—` | 0.1 | 0.00 | 0.000 | 0/4 | 0/4 | 2.303 | — | 27.12 | 291428 |
| `friends_pk_ode_hier` | `numpyro` | `—` | 73.0 | 0.85 | 0.042 | 0/4 | 0/4 | 1.024 | 130 | 85.85 | 1719360 |
| `friends_pk_ode_hier` | `blackjax_nuts` | `—` | 1.8 | 0.02 | 0.001 | 0/4 | 0/4 | 1.538 | 332 | 73.42 | 1388438 |
| `friends_pk_ode_hier` | `pathfinder` | `—` | 0.3 | 0.36 | — | 0/4 | — | — | — | 0.74 | 0 |
| `friends_pk_ode_hier` | `blackjax_smc` | `—` | 7.5 | 0.04 | 0.001 | 4/4 | — | — | — | 203.38 | 7553000 |
| `friends_meas_error_missing` | `cascade_v072_whitebox` | `whitebox` | 188.4 | 156.81 | 1.145 | 4/4 | 4/4 | 1.006 | 0 | 1.20 | 164472 |
| `friends_meas_error_missing` | `cascade_v072_blackbox` | `blackbox` | 242.8 | 236.83 | 1.863 | 4/4 | 4/4 | 1.005 | 0 | 1.03 | 130294 |
| `friends_meas_error_missing` | `nutpie` | `—` | 231.9 | 78.47 | 0.693 | 4/4 | 4/4 | 1.008 | 0 | 2.96 | 334702 |
| `friends_meas_error_missing` | `cmdstan_diag_e` | `—` | 157.9 | 45.39 | 0.335 | 4/4 | 1/4 | 1.011 | 0 | 3.48 | 471490 |
| `friends_meas_error_missing` | `cmdstan_dense_e` | `—` | 228.5 | 9.49 | 0.108 | 4/4 | 3/4 | 1.008 | 0 | 24.08 | 2106606 |
| `friends_meas_error_missing` | `walnutpie` | `—` | 0.1 | 0.08 | 0.001 | 0/4 | 0/4 | 1.789 | — | 1.69 | 190992 |
| `friends_meas_error_missing` | `numpyro` | `—` | 245.0 | 19.39 | 0.519 | 4/4 | 2/4 | 1.012 | 0 | 12.64 | 472276 |
| `friends_meas_error_missing` | `blackjax_nuts` | `—` | 227.7 | 17.68 | 0.483 | 4/4 | 3/4 | 1.005 | 0 | 12.88 | 471277 |
| `friends_meas_error_missing` | `pathfinder` | `—` | 0.1 | 0.21 | — | 0/4 | — | — | — | 0.37 | 0 |
| `friends_meas_error_missing` | `blackjax_smc` | `—` | 165.8 | 4.76 | 0.014 | 4/4 | — | — | — | 34.84 | 12118000 |
| `friends_dyadic_network` | `cascade_v072_whitebox` | `whitebox` | 211.0 | 149.71 | 1.804 | 4/4 | 3/4 | 1.008 | 0 | 1.41 | 116928 |
| `friends_dyadic_network` | `cascade_v072_blackbox` | `blackbox` | 151.5 | 95.85 | 1.019 | 4/4 | 1/4 | 1.013 | 0 | 1.58 | 148632 |
| `friends_dyadic_network` | `nutpie` | `—` | 209.1 | 55.19 | 0.654 | 3/4 | 0/4 | 1.020 | 0 | 3.79 | 319492 |
| `friends_dyadic_network` | `cmdstan_diag_e` | `—` | 208.2 | 51.31 | 0.460 | 4/4 | 1/4 | 1.017 | 0 | 4.06 | 453101 |
| `friends_dyadic_network` | `cmdstan_dense_e` | `—` | 212.0 | 8.51 | 0.104 | 1/4 | 3/4 | 1.007 | 1 | 24.90 | 2034688 |
| `friends_dyadic_network` | `walnutpie` | `—` | 42.2 | 18.93 | 0.233 | 0/4 | 0/4 | 1.163 | — | 2.23 | 181016 |
| `friends_dyadic_network` | `numpyro` | `—` | 171.6 | 13.85 | 0.389 | 4/4 | 0/4 | 1.016 | 0 | 12.40 | 441030 |
| `friends_dyadic_network` | `blackjax_nuts` | `—` | 137.8 | 10.72 | 0.310 | 4/4 | 1/4 | 1.021 | 0 | 12.84 | 444434 |
| `friends_dyadic_network` | `pathfinder` | `—` | 0.1 | 0.26 | — | 0/4 | — | — | — | 0.33 | 0 |
| `friends_dyadic_network` | `blackjax_smc` | `—` | 133.4 | 4.83 | 0.011 | 4/4 | — | — | — | 27.59 | 12367000 |
| `friends_weibull_survival` | `cascade_v072_whitebox` | `whitebox` | 175.9 | 282.43 | 2.065 | 3/4 | 4/4 | 1.007 | 0 | 0.62 | 85189 |
| `friends_weibull_survival` | `cascade_v072_blackbox` | `blackbox` | 177.7 | 97.11 | 1.920 | 3/4 | 4/4 | 1.005 | 0 | 1.83 | 92548 |
| `friends_weibull_survival` | `nutpie` | `—` | 171.5 | 33.34 | 0.687 | 4/4 | 2/4 | 1.010 | 0 | 5.15 | 249563 |
| `friends_weibull_survival` | `cmdstan_diag_e` | `—` | 176.4 | 34.02 | 0.560 | 3/4 | 1/4 | 1.011 | 0 | 5.18 | 314654 |
| `friends_weibull_survival` | `cmdstan_dense_e` | `—` | 229.0 | 43.05 | 0.776 | 0/4 | 2/4 | 1.010 | 3 | 5.32 | 295147 |
| `friends_weibull_survival` | `walnutpie` | `—` | 0.1 | 0.02 | 0.000 | 0/4 | 0/4 | 5.250 | — | 4.55 | 210740 |
| `friends_weibull_survival` | `numpyro` | `—` | 206.2 | 21.69 | 0.689 | 4/4 | 2/4 | 1.010 | 0 | 9.51 | 299347 |
| `friends_weibull_survival` | `blackjax_nuts` | `—` | 220.7 | 22.94 | 0.750 | 3/4 | 0/4 | 1.040 | 0 | 9.62 | 294176 |
| `friends_weibull_survival` | `pathfinder` | `—` | 0.3 | 2.15 | — | 0/4 | — | — | — | 0.13 | 0 |
| `friends_weibull_survival` | `blackjax_smc` | `—` | 166.9 | 0.87 | 0.022 | 4/4 | — | — | — | 192.02 | 7636000 |
| `friends_mrp_crossed_logistic` | `cascade_v072_whitebox` | `whitebox` | 172.2 | 55.27 | 1.038 | 4/4 | 1/4 | 1.011 | 0 | 3.12 | 165801 |
| `friends_mrp_crossed_logistic` | `cascade_v072_blackbox` | `blackbox` | 175.8 | 17.96 | 1.077 | 4/4 | 1/4 | 1.018 | 0 | 9.78 | 163246 |
| `friends_mrp_crossed_logistic` | `nutpie` | `—` | 40.7 | 1.76 | 0.112 | 3/4 | 0/4 | 1.016 | 0 | 23.17 | 364006 |
| `friends_mrp_crossed_logistic` | `cmdstan_diag_e` | `—` | 321.9 | 11.34 | 0.610 | 4/4 | 1/4 | 1.018 | 0 | 28.38 | 527609 |
| `friends_mrp_crossed_logistic` | `cmdstan_dense_e` | `—` | 192.2 | 4.16 | 0.238 | 0/4 | 1/4 | 1.015 | 24 | 46.16 | 806068 |
| `friends_mrp_crossed_logistic` | `walnutpie` | `—` | 16.1 | 1.56 | 0.105 | 0/4 | 0/4 | 1.405 | — | 10.31 | 153422 |
| `friends_mrp_crossed_logistic` | `numpyro` | `—` | 124.4 | 3.38 | 0.248 | 4/4 | 0/4 | 1.014 | 0 | 36.78 | 500596 |
| `friends_mrp_crossed_logistic` | `blackjax_nuts` | `—` | 253.1 | 6.36 | 0.477 | 3/4 | 2/4 | 1.010 | 0 | 39.81 | 530159 |
| `friends_mrp_crossed_logistic` | `pathfinder` | `—` | 0.4 | 0.21 | — | 0/4 | — | — | — | 1.82 | 0 |
| `friends_mrp_crossed_logistic` | `blackjax_smc` | `—` | 65.1 | 0.03 | 0.006 | 4/4 | — | — | — | 2270.03 | 10458000 |
| `friends_hmm_regime` | `cascade_v072_whitebox` | `whitebox` | 277.2 | 75.07 | 1.618 | 3/4 | 3/4 | 1.006 | 0 | 3.69 | 171252 |
| `friends_hmm_regime` | `cascade_v072_blackbox` | `blackbox` | 153.5 | 4.17 | 0.497 | 3/4 | 3/4 | 1.006 | 0 | 36.85 | 309025 |
| `friends_hmm_regime` | `nutpie` | `—` | 0.1 | 0.00 | 0.000 | 0/4 | 0/4 | 1.955 | 4 | 110.34 | 874096 |
| `friends_hmm_regime` | `cmdstan_diag_e` | `—` | 0.3 | 0.00 | 0.000 | 0/4 | 0/4 | 1.530 | 4 | 132.38 | 1318853 |
| `friends_hmm_regime` | `cmdstan_dense_e` | `—` | 0.3 | 0.01 | 0.001 | 0/4 | 0/4 | 1.534 | 6 | 63.70 | 606534 |
| `friends_hmm_regime` | `walnutpie` | `—` | 0.2 | 0.00 | 0.001 | 0/4 | 0/4 | 2.079 | — | 34.63 | 221223 |
| `friends_hmm_regime` | `numpyro` | `—` | 0.1 | 0.00 | 0.000 | 0/4 | 0/4 | 1.743 | 3 | 380.15 | 2072993 |
| `friends_hmm_regime` | `blackjax_nuts` | `—` | 0.2 | 0.00 | 0.000 | 0/4 | 0/4 | 1.853 | 10 | 163.04 | 1268992 |
| `friends_hmm_regime` | `pathfinder` | `—` | 0.1 | 0.03 | — | 0/4 | — | — | — | 2.96 | 0 |
| `friends_hmm_regime` | `blackjax_smc` | `—` | 3.8 | 0.01 | 0.001 | 4/4 | — | — | — | 446.48 | 5644000 |

## Potential Verified Silent Failures

```json
[
  {
    "case_id": "friends_horseshoe_sparse",
    "method": "blackjax_smc",
    "access_contract": "\u2014",
    "bias_ess": 0.14,
    "max_rhat": null,
    "divs": 0,
    "reliability": "silent_fail",
    "silent_fail_seeds": [
      0,
      1,
      2,
      3
    ]
  },
  {
    "case_id": "friends_pk_ode_hier",
    "method": "blackjax_smc",
    "access_contract": "\u2014",
    "bias_ess": 7.47,
    "max_rhat": null,
    "divs": 0,
    "reliability": "silent_fail",
    "silent_fail_seeds": [
      0,
      1,
      2
    ]
  },
  {
    "case_id": "friends_hmm_regime",
    "method": "blackjax_smc",
    "access_contract": "\u2014",
    "bias_ess": 3.85,
    "max_rhat": null,
    "divs": 0,
    "reliability": "silent_fail",
    "silent_fail_seeds": [
      0,
      1,
      2,
      3
    ]
  }
]
```
