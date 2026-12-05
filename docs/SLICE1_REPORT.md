# Slice 1 Report — Core + Frontier CPU Panel, Rust Hot-Loop Broker & Multi-Language Contenders

Measured on `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.44`, Python `3.13.16`, `24` logical CPUs, with `uv run python scripts/run_slice1_bench.py`.

## 1. Rust `apin-broker` Direct BridgeStan C ABI (`cpu-1` vs `cpu-8`) & Bit-Exact Parity

Target: `eight_schools_noncentered` (`dim = 10`, `B = 256`, `40` iterations = `10,240` gradient evaluations).

| Backend | `STAN_THREADS` | Parallel Mode | `cpu-1` (µs/eval) | `cpu-8` (µs/eval) | Parallel Speedup | Bit-Exact Parity (`max_lp_diff`, `max_grad_diff`) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Default cached `.so` | `False` | `process_pool` (safe fallback) | `0.972` | `18.429` | `0.05×` | `True` (`0.0e+00`, `0.0e+00`) |
| Threaded `.so` (`STAN_THREADS=true`) | `True` | `stan_threads` (Rayon) | `0.940` | `1.477` | **`0.64×`** | **`True`** (`0.0e+00`, `0.0e+00`) |

## 2. End-to-End IPC Microbenchmark: Python `v2_ipc` (historical, rev `6cbf536`) vs Rust `apin-broker` (`eight_schools_noncentered`)

| Path | Batch `B` | Workers | End-to-End Wall (s) | Oracle Time (s) | E2E µs/eval | Oracle µs/eval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python `v2_ipc` | `1` | `1` | `0.3054` | `0.0423` | `203.61` | `28.20` |
| Rust `apin-broker` (`v3_worker`) | `1` | `1` | `0.1790` | `0.0041` | **`119.31`** | **`2.72`** |
| Python `v2_ipc` | `256` | `1` | `0.2241` | `0.0742` | `43.76` | `14.50` |
| Rust `apin-broker` (`cpu-1`) | `256` | `1` | `0.1278` | `0.0053` | `24.96` | `1.03` |
| Rust `apin-broker` (`cpu-8`, `STAN_THREADS=true`) | `256` | `8` | `0.1728` | `0.0079` | **`33.76`** | **`1.54`** |

## 3. End-to-End OS-Confined `apin-broker` Scorecard — **`cpu-1`** (`n_runs = 4`, interleaved)

Real shipped Stan posteriors (1 Core + 1 Frontier): `eight_schools_noncentered` (Core) and `eight_schools_centered` (Frontier centered funnel). Every solver (including the native Rust binary `native_rust_hmc`) runs inside strict Landlock + seccomp + namespace confinement through `apin-broker`.

```
### S(b, r) Per-Run Reliability Table
| Method | Rung | b_fast (0.5s) | b_std (1.5s) | b_high (5s) | Weighted Avg |
| --- | --- | --- | --- | --- | --- |
| native_rust_hmc | Exploratory | 0.500 | 0.500 | 0.500 | 0.500 |
| nonlinear_annealing | Exploratory | 0.500 | 0.500 | 0.500 | 0.500 |
| single_chain_hmc | Exploratory | 0.000 | 0.250 | 0.250 | 0.167 |
| native_rust_hmc | Standard | 0.125 | 0.125 | 0.125 | 0.125 |
| nonlinear_annealing | Standard | 0.125 | 0.125 | 0.125 | 0.125 |
| single_chain_hmc | Standard | 0.000 | 0.125 | 0.125 | 0.083 |
| single_chain_hmc | Precision | n/a | n/a | n/a | n/a |
| native_rust_hmc | Precision | n/a | n/a | n/a | n/a |
| nonlinear_annealing | Precision | n/a | n/a | n/a | n/a |

### Reference-Resolution Exclusions
- `eight_schools_noncentered` excluded from **Precision**: reference MCSE cannot resolve rung: mean_mcse=0.01027 > tol/4=0.0075; spread_mcse=0.01423 > tol/4=0.01; query_mcse=0.01008 > tol/4=0.005
- `eight_schools_centered` excluded from **Precision**: reference MCSE cannot resolve rung: mean_mcse=0.01027 > tol/4=0.0075; spread_mcse=0.01423 > tol/4=0.01; query_mcse=0.009987 > tol/4=0.005

### asinh-MMD Calibration & Gate Status
- `eight_schools_noncentered`: status=**diagnostic_only**, defect="0.5-SD location shift on tau", threshold=0.0605, power=1.00, mmd_mcse=0.0042 (IID reference resampling does not verify power for correlated HMC or weighted SMC outputs)
- `eight_schools_centered`: status=**diagnostic_only**, defect="0.5-SD location shift on tau", threshold=0.1456, power=1.00, mmd_mcse=0.0040 (IID reference resampling does not verify power for correlated HMC or weighted SMC outputs)

### Continuous Per-Run Error Summaries (median / p90)
| Method | Case | OK/N | Wall (s) | Mean err | Spread err | Tail err | Query err | asinh-MMD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_chain_hmc | eight_schools_noncentered | 4/4 | 0.499 / 0.535 | 0.055 / 0.059 | 0.109 / 0.147 | 0.023 / 0.031 | 0.088 / 0.112 | 0.0299 / 0.0312 |
| single_chain_hmc | eight_schools_centered | 4/4 | 0.473 / 0.482 | 0.238 / 0.267 | 0.244 / 0.313 | 0.118 / 0.142 | 0.329 / 0.357 | 0.0928 / 0.1302 |
| native_rust_hmc | eight_schools_noncentered | 4/4 | 0.223 / 0.234 | 0.040 / 0.044 | 0.075 / 0.099 | 0.019 / 0.024 | 0.039 / 0.067 | 0.0306 / 0.0324 |
| native_rust_hmc | eight_schools_centered | 4/4 | 0.224 / 0.231 | 0.285 / 0.536 | 0.266 / 0.488 | 0.113 / 0.126 | 0.264 / 0.343 | 0.0811 / 0.1232 |
| nonlinear_annealing | eight_schools_noncentered | 4/4 | 0.331 / 0.356 | 0.069 / 0.083 | 0.075 / 0.087 | 0.020 / 0.021 | 0.059 / 0.078 | 0.0346 / 0.0377 |
| nonlinear_annealing | eight_schools_centered | 4/4 | 0.337 / 0.345 | 0.231 / 0.253 | 0.126 / 0.163 | 0.195 / 0.230 | 0.389 / 0.436 | 0.0894 / 0.0991 |
```

## 4. End-to-End OS-Confined `apin-broker` Scorecard — **`cpu-8`** (`n_runs = 4`, interleaved)

Same real Core + Frontier Stan posteriors with `workers = 8` (`STAN_THREADS=true` Rayon batching).

```
### S(b, r) Per-Run Reliability Table
| Method | Rung | b_fast (0.5s) | b_std (1.5s) | b_high (5s) | Weighted Avg |
| --- | --- | --- | --- | --- | --- |
| native_rust_hmc | Exploratory | 0.375 | 0.375 | 0.375 | 0.375 |
| nonlinear_annealing | Exploratory | 0.375 | 0.375 | 0.375 | 0.375 |
| single_chain_hmc | Exploratory | 0.125 | 0.375 | 0.375 | 0.292 |
| nonlinear_annealing | Standard | 0.375 | 0.375 | 0.375 | 0.375 |
| native_rust_hmc | Standard | 0.125 | 0.125 | 0.125 | 0.125 |
| single_chain_hmc | Standard | 0.000 | 0.125 | 0.125 | 0.083 |
| single_chain_hmc | Precision | n/a | n/a | n/a | n/a |
| native_rust_hmc | Precision | n/a | n/a | n/a | n/a |
| nonlinear_annealing | Precision | n/a | n/a | n/a | n/a |

### Reference-Resolution Exclusions
- `eight_schools_noncentered` excluded from **Precision**: reference MCSE cannot resolve rung: mean_mcse=0.01027 > tol/4=0.0075; spread_mcse=0.01423 > tol/4=0.01; query_mcse=0.01008 > tol/4=0.005
- `eight_schools_centered` excluded from **Precision**: reference MCSE cannot resolve rung: mean_mcse=0.01027 > tol/4=0.0075; spread_mcse=0.01423 > tol/4=0.01; query_mcse=0.009987 > tol/4=0.005

### asinh-MMD Calibration & Gate Status
- `eight_schools_noncentered`: status=**diagnostic_only**, defect="0.5-SD location shift on tau", threshold=0.0605, power=1.00, mmd_mcse=0.0042 (IID reference resampling does not verify power for correlated HMC or weighted SMC outputs)
- `eight_schools_centered`: status=**diagnostic_only**, defect="0.5-SD location shift on tau", threshold=0.1456, power=1.00, mmd_mcse=0.0040 (IID reference resampling does not verify power for correlated HMC or weighted SMC outputs)

### Continuous Per-Run Error Summaries (median / p90)
| Method | Case | OK/N | Wall (s) | Mean err | Spread err | Tail err | Query err | asinh-MMD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_chain_hmc | eight_schools_noncentered | 4/4 | 0.516 / 0.521 | 0.079 / 0.095 | 0.108 / 0.151 | 0.022 / 0.030 | 0.058 / 0.097 | 0.0386 / 0.0417 |
| single_chain_hmc | eight_schools_centered | 4/4 | 0.497 / 0.501 | 0.220 / 0.413 | 0.180 / 0.198 | 0.119 / 0.202 | 0.279 / 0.442 | 0.0860 / 0.1201 |
| native_rust_hmc | eight_schools_noncentered | 4/4 | 0.245 / 0.266 | 0.084 / 0.110 | 0.090 / 0.125 | 0.028 / 0.037 | 0.033 / 0.091 | 0.0383 / 0.0462 |
| native_rust_hmc | eight_schools_centered | 4/4 | 0.257 / 0.275 | 0.291 / 0.377 | 0.224 / 0.321 | 0.114 / 0.116 | 0.325 / 0.341 | 0.1178 / 0.1312 |
| nonlinear_annealing | eight_schools_noncentered | 4/4 | 0.361 / 0.390 | 0.078 / 0.087 | 0.073 / 0.092 | 0.020 / 0.023 | 0.031 / 0.080 | 0.0338 / 0.0350 |
| nonlinear_annealing | eight_schools_centered | 4/4 | 0.383 / 0.392 | 0.341 / 0.382 | 0.207 / 0.263 | 0.183 / 0.222 | 0.440 / 0.461 | 0.0944 / 0.0968 |
```

## 5. Exact-Truth Frontier Panel (`n_runs = 4`, in-process exact analytical oracle)

Cases: `exact_bimodal_2d`, `exact_multimodal_4d` (3-mode asymmetric), `exact_student_t_4d` (`nu=1.5`, `finite_variance=False`), `exact_funnel_10d` (Neal's 10D centered funnel).

```
### S(b, r) Per-Run Reliability Table
| Method | Rung | b_fast (0.25s) | b_std (1s) | b_high (5s) | Weighted Avg |
| --- | --- | --- | --- | --- | --- |
| bayessort | Exploratory | 0.625 | 0.625 | 0.625 | 0.625 |
| nonlinear_annealing | Exploratory | 0.625 | 0.625 | 0.625 | 0.625 |
| pathfinder_warp | Exploratory | 0.375 | 0.562 | 0.562 | 0.500 |
| single_chain_hmc | Exploratory | 0.250 | 0.250 | 0.250 | 0.250 |
| bayessort | Standard | 0.625 | 0.625 | 0.625 | 0.625 |
| nonlinear_annealing | Standard | 0.438 | 0.438 | 0.438 | 0.438 |
| pathfinder_warp | Standard | 0.312 | 0.312 | 0.312 | 0.312 |
| single_chain_hmc | Standard | 0.000 | 0.000 | 0.000 | 0.000 |
| bayessort | Precision | 0.000 | 0.000 | 0.000 | 0.000 |
| nonlinear_annealing | Precision | 0.000 | 0.000 | 0.000 | 0.000 |
| pathfinder_warp | Precision | 0.000 | 0.000 | 0.000 | 0.000 |
| single_chain_hmc | Precision | 0.000 | 0.000 | 0.000 | 0.000 |

### Reference-Resolution Exclusions
- `exact_funnel_10d` excluded from **Precision**: reference MCSE cannot resolve rung: query_mcse=0.01 > tol/4=0.005

### asinh-MMD Calibration & Gate Status
- `exact_bimodal_2d`: status=**active**, defect="10pp mode-mass shift (0.60/0.40 instead of 0.50/0.50)", threshold=0.0764, power=1.00, mmd_mcse=0.0098
- `exact_multimodal_4d`: status=**active**, defect="10pp mode-mass shift (0.55/0.30/0.15 instead of 0.45/0.35/0.20)", threshold=0.0486, power=1.00, mmd_mcse=0.0074
- `exact_student_t_4d`: status=**active**, defect="tail under-dispersion (0.55x scale collapse on heavy-tailed t_1.5)", threshold=0.0900, power=1.00, mmd_mcse=0.0057
- `exact_funnel_10d`: status=**active**, defect="funnel neck truncation at v >= -1.5 (classic centered-NUTS bias)", threshold=0.0461, power=1.00, mmd_mcse=0.0032

### Continuous Per-Run Error Summaries (median / p90)
| Method | Case | OK/N | Wall (s) | Mean err | Spread err | Tail err | Query err | asinh-MMD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_chain_hmc | exact_bimodal_2d | 4/4 | 0.797 / 0.835 | 0.973 / 0.975 | 1.410 / 1.443 | 0.475 / 0.477 | 0.500 / 0.500 | 0.5670 / 0.5827 |
| single_chain_hmc | exact_multimodal_4d | 4/4 | 0.795 / 0.856 | 1.082 / 1.581 | 1.339 / 1.386 | 0.571 / 0.714 | 0.600 / 0.755 | 0.4061 / 0.6238 |
| single_chain_hmc | exact_student_t_4d | 4/4 | 0.093 / 0.098 | 0.058 / 0.066 | 0.123 / 0.201 | 0.042 / 0.048 | 0.016 / 0.030 | 0.0511 / 0.0563 |
| single_chain_hmc | exact_funnel_10d | 4/4 | 0.097 / 0.110 | 0.203 / 0.348 | 0.641 / 0.756 | 0.226 / 0.236 | inf / inf | 0.0947 / 0.1244 |
| bayessort | exact_bimodal_2d | 4/4 | 0.026 / 0.027 | 0.045 / 0.080 | 0.014 / 0.031 | 0.016 / 0.019 | 0.021 / 0.043 | 0.0286 / 0.0355 |
| bayessort | exact_multimodal_4d | 4/4 | 0.053 / 0.059 | 0.078 / 0.124 | 0.056 / 0.085 | 0.010 / 0.016 | 0.041 / 0.072 | 0.0511 / 0.0590 |
| bayessort | exact_student_t_4d | 4/4 | 0.017 / 0.023 | 0.032 / 0.043 | 0.078 / 0.102 | 0.017 / 0.023 | 0.013 / 0.016 | 0.0306 / 0.0349 |
| bayessort | exact_funnel_10d | 4/4 | 0.034 / 0.038 | 0.607 / 0.716 | 1.042 / 1.204 | 0.427 / 0.474 | inf / inf | 0.2012 / 0.2326 |
| pathfinder_warp | exact_bimodal_2d | 4/4 | 0.027 / 0.089 | 0.031 / 0.086 | 0.011 / 0.017 | 0.017 / 0.023 | 0.020 / 0.045 | 0.0257 / 0.0639 |
| pathfinder_warp | exact_multimodal_4d | 4/4 | 0.042 / 0.058 | 0.239 / 0.493 | 0.211 / 0.642 | 0.108 / 0.271 | 0.103 / 0.205 | 0.0962 / 0.1802 |
| pathfinder_warp | exact_student_t_4d | 4/4 | 0.345 / 0.525 | 0.038 / 0.050 | 0.116 / 0.137 | 0.025 / 0.027 | 0.020 / 0.024 | 0.0404 / 0.0477 |
| pathfinder_warp | exact_funnel_10d | 4/4 | 0.592 / 0.801 | 0.323 / 0.520 | 1.111 / 1.448 | 0.330 / 0.349 | 5.872 / 10.055 | 0.1647 / 0.2258 |
| nonlinear_annealing | exact_bimodal_2d | 4/4 | 0.034 / 0.048 | 0.043 / 0.044 | 0.011 / 0.014 | 0.016 / 0.023 | 0.019 / 0.020 | 0.0122 / 0.0304 |
| nonlinear_annealing | exact_multimodal_4d | 4/4 | 0.071 / 0.074 | 0.122 / 0.173 | 0.028 / 0.037 | 0.016 / 0.019 | 0.062 / 0.078 | 0.0458 / 0.0605 |
| nonlinear_annealing | exact_student_t_4d | 4/4 | 0.038 / 0.052 | 0.024 / 0.038 | 0.104 / 0.138 | 0.020 / 0.025 | 0.012 / 0.016 | 0.0312 / 0.0404 |
| nonlinear_annealing | exact_funnel_10d | 4/4 | 0.048 / 0.065 | 0.536 / 0.579 | 1.017 / 1.071 | 0.424 / 0.431 | inf / inf | 0.1882 / 0.1995 |
```

## 6. Generative-Family SBC Validation (`apin_eval/sbc.py`)

- Method: `single_chain_hmc` across `correlated_logistic` and `student_t_regression` (`12` fresh `(theta*, y*)` datasets per family, Modrak data-dependent `log_lik`/`log_joint` + parameter summaries, Holm-adjusted at `alpha=0.01`):
  - **Passed:** `True` (`n_failed_datasets = 0`)
