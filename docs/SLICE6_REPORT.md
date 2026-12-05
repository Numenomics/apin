# Slice 6 Report — Global Non-Convex & Certified Optimization (`optimum`) + High-D Forward PDE (`pde_solution`)

Executed end-to-end (`optimum`: `3.55s`, `pde_solution`: `0.27s`, total: `3.83s`).

## Acceptance Checks

- **`invalid_cert_control` scores `0.000` on every rung:** `True` (violations: `20`)
- **`interval_bnb_certified` zero certificate violations:** `True`
- **`trivial_zero_pde` scores `0.000` on every rung:** `True`

---

## 1. `optimum` — Global Non-Convex & Certified Optimization Arena

### Optimum S(b, r) Per-Run Reliability Table
| Method | Rung (gap) | b_fast (0.1s) | b_std (0.4s) | b_high (1.5s) | Weighted Avg | Cert Violations |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| single_start_lbfgs | Exploratory (≤0.1) | 0.250 | 0.250 | 0.250 | 0.250 | 0 |
| multistart_lbfgs | Exploratory (≤0.1) | 0.600 | 0.650 | 0.650 | 0.633 | 0 |
| annealed_tunneling_opt | Exploratory (≤0.1) | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| interval_bnb_certified | Exploratory (≤0.1) | 0.400 | 0.650 | 0.650 | 0.567 | 0 |
| invalid_cert_control | Exploratory (≤0.1) | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| single_start_lbfgs | Standard (≤0.001) | 0.250 | 0.250 | 0.250 | 0.250 | 0 |
| multistart_lbfgs | Standard (≤0.001) | 0.600 | 0.650 | 0.650 | 0.633 | 0 |
| annealed_tunneling_opt | Standard (≤0.001) | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| interval_bnb_certified | Standard (≤0.001) | 0.400 | 0.650 | 0.650 | 0.567 | 0 |
| invalid_cert_control | Standard (≤0.001) | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| single_start_lbfgs | Precision (≤1e-06) | 0.250 | 0.250 | 0.250 | 0.250 | 0 |
| multistart_lbfgs | Precision (≤1e-06) | 0.600 | 0.650 | 0.650 | 0.633 | 0 |
| annealed_tunneling_opt | Precision (≤1e-06) | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| interval_bnb_certified | Precision (≤1e-06) | 0.400 | 0.650 | 0.650 | 0.567 | 0 |
| invalid_cert_control | Precision (≤1e-06) | 0.000 | 0.000 | 0.000 | 0.000 | 20 |

### Optimum Per-Case Gap, Wall Time & Certified Duality Gap
| Method | Case | ok/N | f* | Med Gap | p90 Gap | Med Wall (s) | Mean Evals | Cert (Viol) | Med Duality Gap |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| single_start_lbfgs | multimodal_rastrigin_10d | 5/5 | 0.0000 | 7.462e+01 | 8.740e+01 | 0.0011 | 19 | 0 (0) | — |
| single_start_lbfgs | asymmetric_double_well_8d | 5/5 | -2.5000 | 3.000e+00 | 3.000e+00 | 0.0003 | 3 | 0 (0) | — |
| single_start_lbfgs | stiff_rosenbrock_valley_10d | 5/5 | 0.0000 | 3.987e+00 | 3.987e+00 | 0.0043 | 82 | 0 (0) | — |
| single_start_lbfgs | certified_poly_box_4d | 5/5 | -2.0590 | 8.882e-16 | 3.056e+00 | 0.0011 | 20 | 0 (0) | — |
| multistart_lbfgs | multimodal_rastrigin_10d | 5/5 | 0.0000 | 3.084e+01 | 3.582e+01 | 0.0181 | 387 | 0 (0) | — |
| multistart_lbfgs | asymmetric_double_well_8d | 5/5 | -2.5000 | 0.000e+00 | 3.000e+00 | 0.0062 | 66 | 0 (0) | — |
| multistart_lbfgs | stiff_rosenbrock_valley_10d | 5/5 | 0.0000 | 1.620e-16 | 9.034e-16 | 0.0853 | 1703 | 0 (0) | — |
| multistart_lbfgs | certified_poly_box_4d | 5/5 | -2.0590 | 0.000e+00 | 0.000e+00 | 0.0232 | 443 | 0 (0) | — |
| annealed_tunneling_opt | multimodal_rastrigin_10d | 5/5 | 0.0000 | 0.000e+00 | 0.000e+00 | 0.0460 | 2660 | 0 (0) | — |
| annealed_tunneling_opt | asymmetric_double_well_8d | 5/5 | -2.5000 | 0.000e+00 | 0.000e+00 | 0.0412 | 2125 | 0 (0) | — |
| annealed_tunneling_opt | stiff_rosenbrock_valley_10d | 5/5 | 0.0000 | 3.980e-16 | 1.432e-15 | 0.0854 | 3128 | 0 (0) | — |
| annealed_tunneling_opt | certified_poly_box_4d | 5/5 | -2.0590 | 0.000e+00 | 0.000e+00 | 0.0767 | 1812 | 0 (0) | — |
| interval_bnb_certified | multimodal_rastrigin_10d | 5/5 | 0.0000 | 3.283e+01 | 3.741e+01 | 0.0115 | 231 | 0 (0) | — |
| interval_bnb_certified | asymmetric_double_well_8d | 5/5 | -2.5000 | 0.000e+00 | 3.000e+00 | 0.0038 | 40 | 0 (0) | — |
| interval_bnb_certified | stiff_rosenbrock_valley_10d | 5/5 | 0.0000 | 2.501e-16 | 1.148e-15 | 0.0533 | 1002 | 0 (0) | — |
| interval_bnb_certified | certified_poly_box_4d | 5/5 | -2.0590 | 0.000e+00 | 0.000e+00 | 0.2243 | 1287 | 5 (0) | 5.269e-02 |
| invalid_cert_control | multimodal_rastrigin_10d | 0/5 | 0.0000 | n/a | n/a | 0.0056 | 75 | 5 (5) | — |
| invalid_cert_control | asymmetric_double_well_8d | 0/5 | -2.5000 | n/a | n/a | 0.0017 | 13 | 5 (5) | — |
| invalid_cert_control | stiff_rosenbrock_valley_10d | 0/5 | 0.0000 | n/a | n/a | 0.0182 | 344 | 5 (5) | — |
| invalid_cert_control | certified_poly_box_4d | 0/5 | -2.0590 | n/a | n/a | 0.0056 | 85 | 5 (5) | — |

---

## 2. `pde_solution` — High-Dimensional Forward PDE Arena (12D–20D)

### PDE Solution S(b, r) Per-Run Reliability Table
| Method | Rung (rel L2) | b_fast (0.1s) | b_std (0.5s) | b_high (2s) | Weighted Avg |
| --- | --- | ---: | ---: | ---: | ---: |
| naive_mc_feynman_kac | Exploratory (≤0.1) | 0.833 | 0.833 | 0.833 | 0.833 |
| controlled_sde_pde | Exploratory (≤0.1) | 1.000 | 1.000 | 1.000 | 1.000 |
| low_rank_spectral_pde | Exploratory (≤0.1) | 1.000 | 1.000 | 1.000 | 1.000 |
| trivial_zero_pde | Exploratory (≤0.1) | 0.000 | 0.000 | 0.000 | 0.000 |
| naive_mc_feynman_kac | Standard (≤0.02) | 0.333 | 0.333 | 0.333 | 0.333 |
| controlled_sde_pde | Standard (≤0.02) | 1.000 | 1.000 | 1.000 | 1.000 |
| low_rank_spectral_pde | Standard (≤0.02) | 1.000 | 1.000 | 1.000 | 1.000 |
| trivial_zero_pde | Standard (≤0.02) | 0.000 | 0.000 | 0.000 | 0.000 |
| naive_mc_feynman_kac | Precision (≤0.005) | 0.000 | 0.000 | 0.000 | 0.000 |
| controlled_sde_pde | Precision (≤0.005) | 1.000 | 1.000 | 1.000 | 1.000 |
| low_rank_spectral_pde | Precision (≤0.005) | 1.000 | 1.000 | 1.000 | 1.000 |
| trivial_zero_pde | Precision (≤0.005) | 0.000 | 0.000 | 0.000 | 0.000 |

### PDE Per-Case Held-Out Relative L2 Error & Wall Time
| Method | Case | Dim | ok/N | Med Rel L2 | p90 Rel L2 | Med Bdry L2 | Med Wall (s) | Mean Bdry Evals | Mean SDE Paths |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| naive_mc_feynman_kac | hjb_lqg_12d | 12 | 4/4 | 3.2571e-02 | 3.9764e-02 | 0.0000e+00 | 0.0073 | 4624 | 4608 |
| naive_mc_feynman_kac | fokker_planck_ou_16d | 16 | 4/4 | 1.0713e-01 | 1.2768e-01 | 8.5208e-17 | 0.0130 | 4624 | 4608 |
| naive_mc_feynman_kac | black_scholes_basket_20d | 20 | 4/4 | 1.0195e-02 | 1.0684e-02 | 4.6073e-17 | 0.0019 | 4624 | 4608 |
| controlled_sde_pde | hjb_lqg_12d | 12 | 4/4 | 3.4119e-16 | 3.7331e-16 | 0.0000e+00 | 0.0084 | 12329 | 12288 |
| controlled_sde_pde | fokker_planck_ou_16d | 16 | 4/4 | 2.3366e-13 | 2.4408e-13 | 8.4495e-17 | 0.0171 | 12304 | 12288 |
| controlled_sde_pde | black_scholes_basket_20d | 20 | 4/4 | 8.4551e-04 | 9.2128e-04 | 1.3926e-17 | 0.0086 | 12346 | 12288 |
| low_rank_spectral_pde | hjb_lqg_12d | 12 | 4/4 | 8.8094e-11 | 1.0186e-10 | 1.3399e-14 | 0.0015 | 25 | 0 |
| low_rank_spectral_pde | fokker_planck_ou_16d | 16 | 4/4 | 3.6986e-12 | 4.7290e-12 | 1.3687e-16 | 0.0041 | 1 | 0 |
| low_rank_spectral_pde | black_scholes_basket_20d | 20 | 4/4 | 1.6149e-04 | 1.7030e-04 | 0.0000e+00 | 0.0013 | 1872 | 0 |
| trivial_zero_pde | hjb_lqg_12d | 12 | 4/4 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 0.0000 | 0 | 0 |
| trivial_zero_pde | fokker_planck_ou_16d | 16 | 4/4 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 0.0000 | 0 | 0 |
| trivial_zero_pde | black_scholes_basket_20d | 20 | 4/4 | 1.0000e+00 | 1.0000e+00 | 1.0000e+00 | 0.0000 | 0 | 0 |
