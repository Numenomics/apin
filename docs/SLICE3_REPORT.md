# Slice 3 Report — `evidence`, `repeated(K)` (Amortized & SBI), and `audit` Arenas

Executed end-to-end via `uv run python scripts/run_slice3_arenas.py` (evidence: `1.31s`, repeated: `4.11s`, audit: `24.86s`, total: `30.28s`).

---

## 1. `evidence` Arena (`log Z` on Fully Normalized Targets)

### Evidence S(b, r) Per-Run Reliability Table
| Method | Rung (nats) | b_fast (0.15s) | b_std (0.75s) | b_high (3s) | Weighted Avg |
| --- | --- | ---: | ---: | ---: | ---: |
| laplace_evidence | Exploratory (≤1) | 0.833 | 0.833 | 0.833 | 0.833 |
| defensive_is_bridge | Exploratory (≤1) | 1.000 | 1.000 | 1.000 | 1.000 |
| tempered_smc | Exploratory (≤1) | 0.967 | 0.967 | 0.967 | 0.967 |
| neg_control_shifted | Exploratory (≤1) | 0.000 | 0.000 | 0.000 | 0.000 |
| laplace_evidence | Standard (≤0.2) | 0.667 | 0.667 | 0.667 | 0.667 |
| defensive_is_bridge | Standard (≤0.2) | 0.933 | 0.933 | 0.933 | 0.933 |
| tempered_smc | Standard (≤0.2) | 0.867 | 0.867 | 0.867 | 0.867 |
| neg_control_shifted | Standard (≤0.2) | 0.000 | 0.000 | 0.000 | 0.000 |
| laplace_evidence | Precision (≤0.05) | 0.333 | 0.333 | 0.333 | 0.333 |
| defensive_is_bridge | Precision (≤0.05) | 0.767 | 0.767 | 0.767 | 0.767 |
| tempered_smc | Precision (≤0.05) | 0.433 | 0.433 | 0.433 | 0.433 |
| neg_control_shifted | Precision (≤0.05) | 0.000 | 0.000 | 0.000 | 0.000 |

### Evidence Replicate RMSE vs. Budget & Wall Time by Case
| Method | Case | Ref Source | True log Z | Mean Hat | Med Abs Err | p90 Abs Err | RMSE @ b_fast (ok/N) | RMSE @ b_std (ok/N) | RMSE @ b_high (ok/N) | Med Wall (s) | Mean Grads |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| laplace_evidence | conjugate_blr_6d | analytical | -59.531 | -59.531 | 0.0000 | 0.0000 | 0.0000 (5/5) | 0.0000 (5/5) | 0.0000 (5/5) | 0.0022 | 43 |
| laplace_evidence | separated_gmm_4d | analytical | 1.750 | 1.319 | 0.4308 | 0.4308 | 0.4308 (5/5) | 0.4308 (5/5) | 0.4308 (5/5) | 0.0009 | 18 |
| laplace_evidence | student_t_5d | analytical | -3.250 | -4.668 | 1.4184 | 1.4184 | 1.4184 (5/5) | 1.4184 (5/5) | 1.4184 (5/5) | 0.0021 | 50 |
| laplace_evidence | coupled_rosenbrock_4d | analytical | 0.850 | 0.850 | 0.0000 | 0.0000 | 0.0000 (5/5) | 0.0000 (5/5) | 0.0000 (5/5) | 0.0028 | 66 |
| laplace_evidence | log_gamma_jacobian_3d | analytical | -1.400 | -1.468 | 0.0678 | 0.0678 | 0.0678 (5/5) | 0.0678 (5/5) | 0.0678 (5/5) | 0.0018 | 40 |
| laplace_evidence | logistic_consensus_3d | consensus (±0.011) | -21.617 | -21.696 | 0.0791 | 0.0791 | 0.0791 (5/5) | 0.0791 (5/5) | 0.0791 (5/5) | 0.0018 | 33 |
| defensive_is_bridge | conjugate_blr_6d | analytical | -59.531 | -59.538 | 0.0213 | 0.0279 | 0.0206 (5/5) | 0.0206 (5/5) | 0.0206 (5/5) | 0.0063 | 1676 |
| defensive_is_bridge | separated_gmm_4d | analytical | 1.750 | 1.711 | 0.0180 | 0.1830 | 0.1233 (5/5) | 0.1233 (5/5) | 0.1233 (5/5) | 0.0037 | 1636 |
| defensive_is_bridge | student_t_5d | analytical | -3.250 | -3.259 | 0.0133 | 0.0261 | 0.0178 (5/5) | 0.0178 (5/5) | 0.0178 (5/5) | 0.0063 | 1705 |
| defensive_is_bridge | coupled_rosenbrock_4d | analytical | 0.850 | 0.779 | 0.1426 | 0.2121 | 0.1691 (5/5) | 0.1691 (5/5) | 0.1691 (5/5) | 0.0125 | 1751 |
| defensive_is_bridge | log_gamma_jacobian_3d | analytical | -1.400 | -1.398 | 0.0077 | 0.0184 | 0.0120 (5/5) | 0.0120 (5/5) | 0.0120 (5/5) | 0.0057 | 1686 |
| defensive_is_bridge | logistic_consensus_3d | consensus (±0.011) | -21.617 | -21.615 | 0.0050 | 0.0204 | 0.0130 (5/5) | 0.0130 (5/5) | 0.0130 (5/5) | 0.0064 | 1663 |
| tempered_smc | conjugate_blr_6d | analytical | -59.531 | -59.875 | 0.3034 | 1.5309 | 1.0662 (5/5) | 1.0662 (5/5) | 1.0662 (5/5) | 0.0329 | 45568 |
| tempered_smc | separated_gmm_4d | analytical | 1.750 | 1.804 | 0.0646 | 0.1049 | 0.0727 (5/5) | 0.0727 (5/5) | 0.0727 (5/5) | 0.0195 | 25088 |
| tempered_smc | student_t_5d | analytical | -3.250 | -3.271 | 0.0301 | 0.0836 | 0.0549 (5/5) | 0.0549 (5/5) | 0.0549 (5/5) | 0.0134 | 18534 |
| tempered_smc | coupled_rosenbrock_4d | analytical | 0.850 | 0.790 | 0.0469 | 0.1388 | 0.0947 (5/5) | 0.0947 (5/5) | 0.0947 (5/5) | 0.0174 | 26726 |
| tempered_smc | log_gamma_jacobian_3d | analytical | -1.400 | -1.396 | 0.0332 | 0.0892 | 0.0581 (5/5) | 0.0581 (5/5) | 0.0581 (5/5) | 0.0182 | 27546 |
| tempered_smc | logistic_consensus_3d | consensus (±0.011) | -21.617 | -21.619 | 0.0664 | 0.1531 | 0.0996 (5/5) | 0.0996 (5/5) | 0.0996 (5/5) | 0.0497 | 29184 |
| neg_control_shifted | conjugate_blr_6d | analytical | -59.531 | -57.031 | 2.5000 | 2.5000 | 2.5000 (5/5) | 2.5000 (5/5) | 2.5000 (5/5) | 0.0008 | 22 |
| neg_control_shifted | separated_gmm_4d | analytical | 1.750 | 3.819 | 2.0692 | 2.0692 | 2.0692 (5/5) | 2.0692 (5/5) | 2.0692 (5/5) | 0.0008 | 12 |
| neg_control_shifted | student_t_5d | analytical | -3.250 | -2.168 | 1.0816 | 1.0816 | 1.0816 (5/5) | 1.0816 (5/5) | 1.0816 (5/5) | 0.0006 | 17 |
| neg_control_shifted | coupled_rosenbrock_4d | analytical | 0.850 | 3.350 | 2.5000 | 2.5000 | 2.5000 (5/5) | 2.5000 (5/5) | 2.5000 (5/5) | 0.0006 | 13 |
| neg_control_shifted | log_gamma_jacobian_3d | analytical | -1.400 | 1.032 | 2.4322 | 2.4322 | 2.4322 (5/5) | 2.4322 (5/5) | 2.4322 (5/5) | 0.0008 | 16 |
| neg_control_shifted | logistic_consensus_3d | consensus (±0.011) | -21.617 | -19.196 | 2.4209 | 2.4209 | 2.4209 (5/5) | 2.4209 (5/5) | 2.4209 (5/5) | 0.0008 | 14 |

### Reference-Certifying Cross-Algorithm Consensus (`logistic_consensus_3d`)
- Qualifying runs (`tempered_smc` vs. `defensive_is_bridge`): `-21.666 ± 0.024` vs. `-21.605 ± 0.012` (Abs Diff `0.0615`, z-score `2.26`, pooled ref `-21.617 ± 0.0108`, status `PASS`).

### Independent Cross-Algorithm Consensus Check on Benchmark Runs (`tempered_smc` vs. `defensive_is_bridge`)
| Case | Ref Source | Ref log Z | SMC Mean ± SE | Bridge Mean ± SE | Abs Diff | z-score | Agreed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `conjugate_blr_6d` | analytical | -59.531 | -59.875 ± 0.505 | -59.538 ± 0.010 | 0.3378 | 0.67 | PASS |
| `separated_gmm_4d` | analytical | 1.750 | 1.804 ± 0.024 | 1.711 ± 0.058 | 0.0928 | 1.47 | PASS |
| `student_t_5d` | analytical | -3.250 | -3.271 ± 0.025 | -3.259 ± 0.008 | 0.0112 | 0.42 | PASS |
| `coupled_rosenbrock_4d` | analytical | 0.850 | 0.790 ± 0.037 | 0.779 ± 0.077 | 0.0117 | 0.14 | PASS |
| `log_gamma_jacobian_3d` | analytical | -1.400 | -1.396 ± 0.029 | -1.398 ± 0.006 | 0.0017 | 0.06 | PASS |
| `logistic_consensus_3d` | cross_algorithm_consensus | -21.617 | -21.619 ± 0.050 | -21.615 ± 0.006 | 0.0034 | 0.07 | PASS |

---

## 2. `repeated(K)` Arena (Amortized Posterior Inference & Simulator-Only SBI)

### Repeated(K) Arena — `amortized_linear_4d` (`access=blackbox`, `n_eval=40`)
| Method | Provenance | Energy Score (↓) | Held-out log q (↑) | T_train (s) | T_infer (ms) | T(K=1) | T(K=10) | T(K=100) | T(K=1000) | [Diag] Cov50 / Cov90 | [Diag] SBC KS (p) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| prior_only_control | trained_under_meter | 1.4370 ± 0.0749 | -5.954 ± 0.214 | 0.0000 | 0.02 | 0.000s | 0.000s | 0.002s | 0.018s | 0.47 / 0.87 | 0.985 (0.000) |
| per_dataset_solver | trained_under_meter | 0.1526 ± 0.0084 | n/a | 0.0000 | 0.84 | 0.001s | 0.009s | 0.084s | 0.835s | 0.51 / 0.86 | 0.145 (0.334) |
| amortized_npe | trained_under_meter | 0.1565 ± 0.0085 | 2.541 ± 0.380 | 0.0010 | 0.07 | 0.001s | 0.002s | 0.008s | 0.065s | 0.47 / 0.85 | 0.074 (0.969) |

### Repeated(K) Arena — `amortized_harmonic_3d` (`access=blackbox`, `n_eval=40`)
| Method | Provenance | Energy Score (↓) | Held-out log q (↑) | T_train (s) | T_infer (ms) | T(K=1) | T(K=10) | T(K=100) | T(K=1000) | [Diag] Cov50 / Cov90 | [Diag] SBC KS (p) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| prior_only_control | trained_under_meter | 1.2265 ± 0.0724 | -4.522 ± 0.191 | 0.0000 | 0.01 | 0.000s | 0.000s | 0.001s | 0.015s | 0.45 / 0.87 | 0.979 (0.000) |
| per_dataset_solver | trained_under_meter | 0.1093 ± 0.0081 | n/a | 0.0000 | 0.64 | 0.001s | 0.007s | 0.064s | 0.634s | 0.51 / 0.91 | 0.076 (0.962) |
| amortized_npe | trained_under_meter | 0.1537 ± 0.0223 | 1.790 ± 0.438 | 0.0012 | 0.06 | 0.001s | 0.002s | 0.008s | 0.065s | 0.50 / 0.86 | 0.392 (0.000) |

### Repeated(K) Arena — `sbi_nonlinear_summary_3d` (`access=simulator`, `n_eval=40`)
| Method | Provenance | Energy Score (↓) | Held-out log q (↑) | T_train (s) | T_infer (ms) | T(K=1) | T(K=10) | T(K=100) | T(K=1000) | [Diag] Cov50 / Cov90 | [Diag] SBC KS (p) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| prior_only_control | trained_under_meter | 1.0966 ± 0.0616 | -4.168 ± 0.165 | 0.0000 | 0.02 | 0.000s | 0.000s | 0.002s | 0.015s | 0.50 / 0.92 | 0.063 (0.994) |
| per_dataset_solver | trained_under_meter | 0.5019 ± 0.0506 | n/a | 0.0000 | 20.62 | 0.021s | 0.207s | 2.069s | 20.695s | 0.39 / 0.81 | 0.188 (0.104) |
| amortized_npe | trained_under_meter | 0.4977 ± 0.0499 | -0.388 ± 0.705 | 0.0404 | 0.08 | 0.041s | 0.041s | 0.048s | 0.119s | 0.30 / 0.77 | 0.216 (0.041) |

### Repeated(K) Arena — `sbi_ar1_trajectory_2d` (`access=simulator`, `n_eval=40`)
| Method | Provenance | Energy Score (↓) | Held-out log q (↑) | T_train (s) | T_infer (ms) | T(K=1) | T(K=10) | T(K=100) | T(K=1000) | [Diag] Cov50 / Cov90 | [Diag] SBC KS (p) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| prior_only_control | trained_under_meter | 0.7424 ± 0.0608 | -2.485 ± 0.176 | 0.0000 | 0.01 | 0.000s | 0.000s | 0.001s | 0.011s | 0.47 / 0.90 | 0.125 (0.517) |
| per_dataset_solver | trained_under_meter | 0.2201 ± 0.0381 | n/a | 0.0000 | 70.48 | 0.071s | 0.706s | 7.061s | 70.605s | 0.46 / 0.89 | 0.169 (0.179) |
| amortized_npe | trained_under_meter | 0.2608 ± 0.0620 | 0.130 ± 0.300 | 0.1580 | 0.07 | 0.158s | 0.159s | 0.165s | 0.231s | 0.42 / 0.81 | 0.154 (0.270) |

---

## 3. `audit` Arena (Posterior Diagnostics & Failure Detection)

### Audit Arena — Clean-Null FPR & Sensitivity (Sampler totals: `exact_iid=42, nuts=41, preconditioned_hmc=27, tempered_smc=40`, total `N_clean=150`)
- Realized joint `(sampler @ target)` mixture: `exact_iid@audit_bimodal_3d=18, exact_iid@audit_corr_student_t_4d=12, exact_iid@audit_skewed_gamma_3d=12, nuts@audit_bimodal_3d=18, nuts@audit_corr_student_t_4d=13, nuts@audit_skewed_gamma_3d=10, preconditioned_hmc@audit_bimodal_3d=8, preconditioned_hmc@audit_corr_student_t_4d=6, preconditioned_hmc@audit_skewed_gamma_3d=13, tempered_smc@audit_bimodal_3d=13, tempered_smc@audit_corr_student_t_4d=10, tempered_smc@audit_skewed_gamma_3d=17`

| Auditor | FPR (k/N) | 95% CP UCB | TPR Overall | TPR Seen | TPR Held-Out | Mild / Mod / Sev | Mean Wall (ms) | Mean Grads |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| nuts_mmd_baseline | 0.007 (1/150) | 0.0312 | 0.460 | 0.519 | 0.417 | 0.33 / 0.38 / 0.67 | 66.05 | 1711 |
| bayes_afl_auditor | 0.060 (9/150) | 0.1024 | 0.635 | 0.815 | 0.500 | 0.57 / 0.62 / 0.71 | 6.54 | 400 |

### Audit Sensitivity (TPR) by Fault Family (Seen vs. Held-Out)
| Fault Family | Split | nuts_mmd_baseline | bayes_afl_auditor |
| --- | --- | ---: | ---: |
| `correlated_marginal_shuffle` | held-out | 0.000 | 0.000 |
| `missing_mode` | seen (cal) | 0.556 | 0.889 |
| `stalled_chain` | held-out | 0.222 | 1.000 |
| `step_size_bias` | seen (cal) | 0.778 | 0.556 |
| `tail_truncation` | seen (cal) | 0.222 | 1.000 |
| `weight_collapse` | held-out | 1.000 | 1.000 |
| `wrong_jacobian` | held-out | 0.444 | 0.000 |
