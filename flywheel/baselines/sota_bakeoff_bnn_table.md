# cascade_v072 Metered Baseline Bake-Off (`applied_bnn`)

- **plan_id:** `1390cb34dc2a6f59`
- **split:** `applied_bnn`
- **hardware_profile:** `cpu-4`
- **numenomics_git_sha:** `58d46c22afe58be4c7e769a235185ab42ddaa42f`
- **worker_sha256:** `623f47ff48564640e11a069fcfb691f4d0f3dc7277d103a25a0714b90c71e641`
- **quarantined_shards:** `[]` (`excluded`)
- **access_contract:** `blackbox, whitebox`
| Target | Method | Contract | Bias-ESS | Bias-ESS/s | Bias-ESS/1k evals | diag_clean (R̂≤1.05) | R̂≤1.01 | R-hat | Divs | Wall (s) | Evals |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `bnn_sinusoidal_tanh3` | `cascade_v072_whitebox` | `whitebox` | 96.9 | 205.45 | 0.561 | 8/8 | 8/8 | 1.002 | 0 | 0.47 | 172686 |
| `bnn_sinusoidal_tanh3` | `cascade_v072_blackbox` | `blackbox` | 126.6 | 28.47 | 0.143 | 8/8 | 8/8 | 1.002 | 0 | 4.45 | 885682 |
| `bnn_sinusoidal_tanh3` | `nutpie` | `—` | 113.5 | 39.20 | 0.231 | 7/8 | 8/8 | 1.002 | 0 | 2.90 | 491397 |
| `bnn_sinusoidal_tanh3` | `walnutpie` | `—` | 36.6 | 48.56 | 0.290 | 5/8 | 0/8 | 1.045 | — | 0.75 | 126330 |
| `bnn_sinusoidal_tanh3` | `cmdstan_diag_e` | `—` | 101.3 | 30.73 | 0.141 | 8/8 | 8/8 | 1.001 | 0 | 3.30 | 717745 |
| `bnn_sinusoidal_tanh3` | `cmdstan_dense_e` | `—` | 97.2 | 110.25 | 0.562 | 0/8 | 7/8 | 1.003 | 17 | 0.88 | 172968 |
| `bnn_sinusoidal_tanh3` | `pathfinder` | `—` | 1.4 | 34.43 | — | 0/8 | — | — | — | 0.04 | 0 |
| `bnn_sinusoidal_tanh3` | `numpyro` | `—` | 102.9 | 13.57 | 0.146 | 7/8 | 8/8 | 1.002 | 0 | 7.58 | 706387 |
| `bnn_sinusoidal_tanh3` | `blackjax_nuts` | `—` | 104.0 | 13.91 | 0.151 | 8/8 | 8/8 | 1.002 | 0 | 7.48 | 689816 |
| `bnn_sinusoidal_tanh3` | `blackjax_smc` | `—` | 34.5 | 4.15 | 0.010 | 8/8 | — | — | — | 8.31 | 3486000 |
| `bnn_forest_fire_tanh3` | `cascade_v072_whitebox` | `whitebox` | 193.6 | 60.42 | 0.786 | 8/8 | 8/8 | 1.004 | 0 | 3.20 | 246428 |
| `bnn_forest_fire_tanh3` | `cascade_v072_blackbox` | `blackbox` | 288.9 | 63.08 | 1.104 | 8/8 | 8/8 | 1.003 | 0 | 4.58 | 261738 |
| `bnn_forest_fire_tanh3` | `nutpie` | `—` | 239.0 | 15.11 | 0.313 | 8/8 | 8/8 | 1.002 | 0 | 15.82 | 764607 |
| `bnn_forest_fire_tanh3` | `walnutpie` | `—` | 5.6 | 1.56 | 0.035 | 0/8 | 0/8 | 1.102 | — | 3.59 | 159768 |
| `bnn_forest_fire_tanh3` | `cmdstan_diag_e` | `—` | 261.8 | 16.64 | 0.257 | 8/8 | 8/8 | 1.003 | 0 | 15.73 | 1018981 |
| `bnn_forest_fire_tanh3` | `cmdstan_dense_e` | `—` | 295.6 | 24.18 | 0.405 | 8/8 | 8/8 | 1.002 | 0 | 12.22 | 729190 |
| `bnn_forest_fire_tanh3` | `pathfinder` | `—` | 0.2 | 1.26 | — | 0/8 | — | — | — | 0.17 | 0 |
| `bnn_forest_fire_tanh3` | `numpyro` | `—` | 299.0 | 15.18 | 0.293 | 8/8 | 8/8 | 1.002 | 0 | 19.69 | 1020715 |
| `bnn_forest_fire_tanh3` | `blackjax_nuts` | `—` | 232.4 | 12.15 | 0.228 | 8/8 | 8/8 | 1.002 | 0 | 19.12 | 1018617 |
| `bnn_forest_fire_tanh3` | `blackjax_smc` | `—` | 212.9 | 4.43 | 0.043 | 8/8 | — | — | — | 48.04 | 4980000 |
| `bnn_diabetes_tanh3` | `cascade_v072_whitebox` | `whitebox` | 39.2 | 10.31 | 0.114 | 7/8 | 5/8 | 1.010 | 0 | 3.80 | 342740 |
| `bnn_diabetes_tanh3` | `cascade_v072_blackbox` | `blackbox` | 226.3 | 30.29 | 0.450 | 5/8 | 2/8 | 1.014 | 0 | 7.47 | 502516 |
| `bnn_diabetes_tanh3` | `nutpie` | `—` | 237.7 | 16.89 | 0.287 | 6/8 | 7/8 | 1.007 | 0 | 14.08 | 828274 |
| `bnn_diabetes_tanh3` | `walnutpie` | `—` | 2.7 | 0.90 | 0.015 | 0/8 | 0/8 | 1.404 | — | 3.05 | 183095 |
| `bnn_diabetes_tanh3` | `cmdstan_diag_e` | `—` | 183.9 | 12.79 | 0.166 | 8/8 | 7/8 | 1.007 | 0 | 14.38 | 1104776 |
| `bnn_diabetes_tanh3` | `cmdstan_dense_e` | `—` | 218.4 | 14.25 | 0.195 | 4/8 | 6/8 | 1.009 | 0 | 15.32 | 1116965 |
| `bnn_diabetes_tanh3` | `pathfinder` | `—` | 0.8 | 4.46 | — | 0/8 | — | — | — | 0.18 | 0 |
| `bnn_diabetes_tanh3` | `numpyro` | `—` | 228.6 | 11.39 | 0.217 | 8/8 | 8/8 | 1.005 | 0 | 20.07 | 1053090 |
| `bnn_diabetes_tanh3` | `blackjax_nuts` | `—` | 212.1 | 10.64 | 0.200 | 8/8 | 6/8 | 1.007 | 0 | 19.93 | 1058701 |
| `bnn_diabetes_tanh3` | `blackjax_smc` | `—` | 233.5 | 5.64 | 0.044 | 8/8 | — | — | — | 41.37 | 5312000 |

## Potential Verified Silent Failures

```json
[
  {
    "case_id": "bnn_sinusoidal_tanh3",
    "method": "blackjax_smc",
    "access_contract": "\u2014",
    "bias_ess": 34.48,
    "max_rhat": null,
    "divs": 0,
    "reliability": "ok",
    "silent_fail_seeds": [
      5,
      6
    ]
  }
]
```
