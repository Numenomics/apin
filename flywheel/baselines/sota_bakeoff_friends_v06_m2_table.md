# Friends v0.6 Metered Baseline Bake-Off

| Target | Method | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean | R-hat | Divs | Wall (s) | Evals |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `friends_horseshoe_sparse` | `cascade_v06` | 4.9 | 0.02 | 0.001 | 0/4 | 1.409 | 6 | 312.24 | 7384758 |
| `friends_horseshoe_sparse` | `nutpie` | 6.0 | 0.05 | 0.001 | 0/4 | 1.507 | 2198 | 118.72 | 6053363 |
| `friends_horseshoe_sparse` | `cmdstan_diag_e` | 6.4 | 0.05 | 0.001 | 0/4 | 1.752 | 598 | 136.98 | 7175240 |
| `friends_horseshoe_sparse` | `numpyro` | 12.8 | 0.08 | 0.002 | 0/4 | 1.415 | 315 | 161.13 | 7347625 |
| `friends_horseshoe_sparse` | `blackjax_nuts` | 3.9 | 0.03 | 0.001 | 0/4 | 1.775 | 1560 | 149.22 | 6191424 |
| `friends_horseshoe_sparse` | `walnutpie` | 0.1 | 0.01 | 0.000 | 0/4 | 4.419 | 0 | 11.72 | 514134 |
| `friends_pk_ode_hier` | `cascade_v06` | 105.5 | 2.44 | 0.195 | 3/4 | 1.041 | 0 | 43.28 | 540663 |
| `friends_pk_ode_hier` | `nutpie` | 5.0 | 0.07 | 0.005 | 0/4 | 1.394 | 138 | 73.58 | 912347 |
| `friends_pk_ode_hier` | `cmdstan_diag_e` | 125.1 | 1.32 | 0.083 | 0/4 | 1.037 | 170 | 94.88 | 1508375 |
| `friends_pk_ode_hier` | `numpyro` | 77.7 | 0.89 | 0.050 | 0/4 | 1.036 | 177 | 87.04 | 1543654 |
| `friends_pk_ode_hier` | `blackjax_nuts` | 3.8 | 0.05 | 0.003 | 0/4 | 1.290 | 140 | 83.95 | 1429117 |
| `friends_pk_ode_hier` | `walnutpie` | 0.2 | 0.01 | 0.001 | 0/4 | 2.980 | 0 | 22.65 | 252478 |
| `friends_meas_error_missing` | `cascade_v06` | 38.2 | 14.37 | 0.287 | 4/4 | 1.005 | 0 | 2.66 | 132831 |
| `friends_meas_error_missing` | `nutpie` | 35.9 | 7.38 | 0.108 | 3/4 | 1.007 | 0 | 4.87 | 331655 |
| `friends_meas_error_missing` | `cmdstan_diag_e` | 46.1 | 7.93 | 0.099 | 4/4 | 1.007 | 0 | 5.81 | 467611 |
| `friends_meas_error_missing` | `numpyro` | 46.4 | 2.63 | 0.100 | 3/4 | 1.008 | 0 | 17.61 | 465756 |
| `friends_meas_error_missing` | `blackjax_nuts` | 38.9 | 1.70 | 0.083 | 4/4 | 1.009 | 0 | 22.87 | 468072 |
| `friends_meas_error_missing` | `walnutpie` | 5.3 | 1.98 | 0.033 | 0/4 | 1.327 | 0 | 2.68 | 160486 |
| `friends_dyadic_network` | `cascade_v06` | 28.7 | 5.61 | 0.178 | 4/4 | 1.013 | 0 | 5.11 | 161338 |
| `friends_dyadic_network` | `nutpie` | 21.9 | 3.40 | 0.069 | 4/4 | 1.009 | 0 | 6.43 | 317759 |
| `friends_dyadic_network` | `cmdstan_diag_e` | 26.6 | 4.58 | 0.060 | 4/4 | 1.017 | 0 | 5.81 | 441566 |
| `friends_dyadic_network` | `numpyro` | 31.2 | 1.56 | 0.072 | 4/4 | 1.010 | 0 | 19.99 | 434142 |
| `friends_dyadic_network` | `blackjax_nuts` | 29.6 | 1.26 | 0.066 | 4/4 | 1.010 | 0 | 23.43 | 447218 |
| `friends_dyadic_network` | `walnutpie` | 4.9 | 1.23 | 0.027 | 0/4 | 1.205 | 0 | 4.02 | 181930 |
| `friends_weibull_survival` | `cascade_v06` | 142.0 | 48.88 | 1.376 | 4/4 | 1.029 | 0 | 2.91 | 103232 |
| `friends_weibull_survival` | `nutpie` | 149.0 | 17.56 | 0.619 | 4/4 | 1.015 | 0 | 8.48 | 240514 |
| `friends_weibull_survival` | `cmdstan_diag_e` | 113.1 | 8.59 | 0.369 | 4/4 | 1.013 | 0 | 13.16 | 306616 |
| `friends_weibull_survival` | `numpyro` | 130.9 | 5.23 | 0.452 | 4/4 | 1.012 | 0 | 25.03 | 289416 |
| `friends_weibull_survival` | `blackjax_nuts` | 140.3 | 7.76 | 0.468 | 4/4 | 1.009 | 0 | 18.07 | 299458 |
| `friends_weibull_survival` | `walnutpie` | 0.0 | 0.00 | 0.000 | 0/4 | 9.413 | 0 | 8.25 | 241599 |
| `friends_mrp_crossed_logistic` | `cascade_v06` | 101.2 | 3.60 | 0.471 | 2/4 | 1.043 | 0 | 28.11 | 214704 |
| `friends_mrp_crossed_logistic` | `nutpie` | 89.9 | 2.71 | 0.241 | 3/4 | 1.011 | 0 | 33.19 | 373564 |
| `friends_mrp_crossed_logistic` | `cmdstan_diag_e` | 97.9 | 3.04 | 0.191 | 4/4 | 1.008 | 0 | 32.24 | 512357 |
| `friends_mrp_crossed_logistic` | `numpyro` | 82.6 | 1.48 | 0.163 | 4/4 | 1.016 | 0 | 55.72 | 505688 |
| `friends_mrp_crossed_logistic` | `blackjax_nuts` | 85.9 | 1.49 | 0.170 | 3/4 | 1.008 | 0 | 57.80 | 506562 |
| `friends_mrp_crossed_logistic` | `walnutpie` | 13.6 | 1.11 | 0.101 | 0/4 | 1.462 | 0 | 12.31 | 134212 |
| `friends_hmm_regime` | `cascade_v06` | 142.5 | 1.81 | 0.365 | 4/4 | 1.032 | 0 | 78.67 | 390060 |
| `friends_hmm_regime` | `nutpie` | 0.1 | 0.00 | 0.000 | 0/4 | 1.499 | 10 | 138.62 | 865362 |
| `friends_hmm_regime` | `cmdstan_diag_e` | 0.1 | 0.00 | 0.000 | 0/4 | 1.972 | 1 | 212.47 | 1366334 |
| `friends_hmm_regime` | `numpyro` | 0.2 | 0.00 | 0.000 | 0/4 | 1.734 | 1 | 165.29 | 1367894 |
| `friends_hmm_regime` | `blackjax_nuts` | 0.1 | 0.00 | 0.000 | 0/4 | 1.735 | 3 | 136.37 | 1312165 |
| `friends_hmm_regime` | `walnutpie` | 0.1 | 0.00 | 0.000 | 0/4 | 1.771 | 0 | 40.10 | 205580 |

## Potential Verified Silent Failures

```json
[
  {
    "case_id": "friends_meas_error_missing",
    "method": "cascade_v06",
    "bias_ess": 38.17,
    "max_rhat": 1.0053,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_meas_error_missing",
    "method": "nutpie",
    "bias_ess": 35.93,
    "max_rhat": 1.007,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_meas_error_missing",
    "method": "cmdstan_diag_e",
    "bias_ess": 46.06,
    "max_rhat": 1.0074,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_meas_error_missing",
    "method": "numpyro",
    "bias_ess": 46.38,
    "max_rhat": 1.0076,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_meas_error_missing",
    "method": "blackjax_nuts",
    "bias_ess": 38.88,
    "max_rhat": 1.0094,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_dyadic_network",
    "method": "nutpie",
    "bias_ess": 21.87,
    "max_rhat": 1.0091,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_dyadic_network",
    "method": "numpyro",
    "bias_ess": 31.22,
    "max_rhat": 1.0097,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_dyadic_network",
    "method": "blackjax_nuts",
    "bias_ess": 29.64,
    "max_rhat": 1.0098,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_mrp_crossed_logistic",
    "method": "cmdstan_diag_e",
    "bias_ess": 97.87,
    "max_rhat": 1.0078,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_mrp_crossed_logistic",
    "method": "blackjax_nuts",
    "bias_ess": 85.94,
    "max_rhat": 1.0076,
    "divs": 0,
    "reliability": "silent_fail"
  }
]
```
