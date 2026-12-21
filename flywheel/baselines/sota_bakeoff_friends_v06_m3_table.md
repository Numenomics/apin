# Friends v0.6 Metered Baseline Bake-Off

| Target | Method | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean | R-hat | Divs | Wall (s) | Evals |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `friends_horseshoe_sparse` | `cascade_v06` | 22.4 | 0.96 | 0.050 | 4/4 | 1.017 | 0 | 23.33 | 450884 |
| `friends_horseshoe_sparse` | `cmdstan_diag_e` | 3.7 | 0.04 | 0.001 | 0/4 | 1.833 | 873 | 102.02 | 6773423 |
| `friends_pk_ode_hier` | `cascade_v06` | 120.6 | 3.60 | 0.321 | 3/4 | 1.020 | 0 | 33.52 | 376116 |
| `friends_pk_ode_hier` | `cmdstan_diag_e` | 55.8 | 0.41 | 0.034 | 0/4 | 1.035 | 134 | 135.97 | 1661632 |
| `friends_meas_error_missing` | `cascade_v06` | 34.5 | 11.79 | 0.308 | 4/4 | 1.004 | 0 | 2.92 | 112064 |
| `friends_meas_error_missing` | `cmdstan_diag_e` | 37.8 | 8.14 | 0.081 | 4/4 | 1.009 | 0 | 4.65 | 469544 |
| `friends_dyadic_network` | `cascade_v06` | 41.2 | 3.73 | 0.341 | 4/4 | 1.006 | 0 | 11.05 | 120661 |
| `friends_dyadic_network` | `cmdstan_diag_e` | 39.6 | 5.59 | 0.089 | 4/4 | 1.015 | 0 | 7.09 | 443607 |
| `friends_weibull_survival` | `cascade_v06` | 107.0 | 20.11 | 1.166 | 4/4 | 1.004 | 0 | 5.32 | 91780 |
| `friends_weibull_survival` | `cmdstan_diag_e` | 116.0 | 13.03 | 0.378 | 4/4 | 1.015 | 0 | 8.90 | 306503 |
| `friends_mrp_crossed_logistic` | `cascade_v06` | 88.2 | 7.21 | 0.526 | 4/4 | 1.010 | 0 | 12.23 | 167740 |
| `friends_mrp_crossed_logistic` | `cmdstan_diag_e` | 119.7 | 3.72 | 0.220 | 3/4 | 1.026 | 0 | 32.16 | 545184 |
| `friends_hmm_regime` | `cascade_v06` | 337.4 | 21.31 | 2.318 | 4/4 | 1.007 | 0 | 15.84 | 145598 |
| `friends_hmm_regime` | `cmdstan_diag_e` | 0.2 | 0.00 | 0.000 | 0/4 | 1.735 | 2 | 154.70 | 1417149 |

## Potential Verified Silent Failures

```json
[
  {
    "case_id": "friends_meas_error_missing",
    "method": "cascade_v06",
    "bias_ess": 34.49,
    "max_rhat": 1.0041,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_meas_error_missing",
    "method": "cmdstan_diag_e",
    "bias_ess": 37.84,
    "max_rhat": 1.0086,
    "divs": 0,
    "reliability": "silent_fail"
  },
  {
    "case_id": "friends_dyadic_network",
    "method": "cascade_v06",
    "bias_ess": 41.18,
    "max_rhat": 1.0061,
    "divs": 0,
    "reliability": "silent_fail"
  }
]
```
