# Slice 2 Report — `gpu-T4` (16 GB Default) Colab Proof, `stanli` Peer Baseline & Yardstick Fidelity

## 1. Live Ephemeral Colab `T4` (16 GB Default) End-to-End Proof

Executed via `uv run python scripts/run_slice2_gpu.py --mode colab-t4 --pairs 2 --timeout 300`, running a white-box JAX worker on a fresh ephemeral Colab T4 VM and scoring raw transferred draws **externally on the trusted host** via `apin_eval.scorer` (references and scores never entered the GPU worker).

### 1.1 VM Telemetry (`nvidia-smi` + Environment)
- **GPU:** `Tesla T4`, `15360 MB` VRAM (`is_t4 = True`), NVIDIA Driver `580.82.07`
- **Clocks & Throttling:** Idle before run `300 MHz` (`throttle_reasons = 0x0000000000000001`, `GpuIdle`); active after run `1590 MHz` (`throttle_reasons = 0x0000000000000000`, no thermal/power throttling)
- **Runtime:** Python `3.13.16`, `Linux-6.6.159+-x86_64-with-glibc2.39`
- **Cold-cache discipline:** Every measured run spawned a fresh child process with private, initially empty `JAX_COMPILATION_CACHE_DIR` and `CUDA_CACHE_PATH`; parent wall time started at child launch and stopped only after `jax.block_until_ready(...)`, host transfer, and child exit.

### 1.2 Independent FP64 Log-Density Difference & Gradient Validation (Rule 1)
Validated on the trusted host against independent pure-NumPy/SciPy FP64 targets across representative, dispersed, and stiff probe pairs:

| Target | Precision Mode | Passed | Max `|Δlp|` err | Max rel `Δlp` err | Max `|∇lp|` err | Max rel `∇lp` err |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `gpu_blr_50k_64d` | `fp32` | **PASS** | `1.90e-03` | `5.76e-05` | `8.00e-05` | `1.72e-07` |
| `gpu_blr_50k_64d` | `fp64` | **PASS** | `1.46e-11` | `2.25e-15` | `4.21e-12` | `3.53e-15` |
| `gpu_highd_bimodal_64d` | `fp32` | **PASS** | `3.55e-06` | `8.06e-07` | `4.82e-06` | `1.07e-06` |

### 1.3 Balanced A/B Cold-Cache Timings & FP32 vs FP64 Hardware Behavior (Rules 2 & 3)

| Target | Method | Precision | Pair 0 (`baseline_first`) Parent / Worker (s) | Pair 1 (`candidate_first`) Parent / Worker (s) |
| --- | --- | --- | ---: | ---: |
| `gpu_blr_50k_64d` | `jax_hmc_baseline` | `fp32` | `20.99` / `14.88` | `8.08` / `5.71` |
| `gpu_blr_50k_64d` | `jax_parallel_hmc_contender` (128 chains) | `fp32` | `6.87` / `4.59` | `8.21` / `4.72` |
| `gpu_blr_50k_64d` | `jax_hmc_baseline` | `fp64` | `27.04` / `24.70` | `26.76` / `23.90` |
| `gpu_blr_50k_64d` | `jax_parallel_hmc_contender` (128 chains) | `fp64` | `16.77` / `14.51` | `18.11` / `15.71` |
| `gpu_highd_bimodal_64d` | `jax_hmc_baseline` | `fp32` | `5.88` / `3.61` | `6.12` / `3.77` |
| `gpu_highd_bimodal_64d` | `jax_parallel_hmc_contender` (128 chains) | `fp32` | `6.66` / `4.29` | `5.61` / `3.31` |

**Key empirical observations on T4:**
1. **FP32 vs FP64 on T4:** Switching `gpu_blr_50k_64d` from `fp32` to `fp64` slows in-worker execution by **~3.2×** for the 128-chain vectorized contender (`4.66s` → `15.11s`) and **~4.2×** for the baseline (`5.71s` → `24.30s`), confirming that precision choice is a first-class algorithmic lever on T4 (1:32 FP64:FP32 hardware rate).
2. **Balanced A/B ordering caught a real VM cold-start artifact:** On Pair 0 (`baseline_first`), the very first JAX/CUDA subprocess on the fresh VM paid an extra ~9s driver/JIT initialization overhead (`20.99s` vs `8.08s` on Pair 1). Alternating `baseline_first` and `candidate_first` per pair is essential.
3. **External host $S(b, r)$ scoring:** All raw draws were transferred back to the host and scored via `apin_eval.scorer`:

```
### S(b, r) Per-Run Reliability Table
| Method | Rung | b_fast (15s) | b_std (30s) | b_high (60s) | Weighted Avg |
| --- | --- | --- | --- | --- | --- |
| jax_hmc_baseline_fp32 | Exploratory | 0.500 | 0.500 | 0.500 | 0.500 |
| jax_parallel_hmc_contender_fp32 | Exploratory | 0.250 | 0.250 | 0.250 | 0.250 |
| jax_hmc_baseline_fp64 | Exploratory | 0.000 | 0.000 | 0.000 | 0.000 |
| jax_parallel_hmc_contender_fp64 | Exploratory | 0.000 | 0.000 | 0.000 | 0.000 |

### Continuous Per-Run Error Summaries (median / p90)
| Method | Case | OK/N | Wall (s) | Mean err | Spread err | Tail err | Query err | asinh-MMD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jax_hmc_baseline_fp32 | gpu_blr_50k_64d | 2/2 | 14.533 / 19.696 | 0.269 / 0.291 | 0.291 / 0.299 | 0.043 / 0.045 | 0.000 / 0.000 | n/a |
| jax_hmc_baseline_fp32 | gpu_highd_bimodal_64d | 2/2 | 6.000 / 6.097 | 0.120 / 0.127 | 0.074 / 0.084 | 0.027 / 0.028 | 0.054 / 0.058 | n/a |
| jax_parallel_hmc_contender_fp32 | gpu_blr_50k_64d | 2/2 | 7.543 / 8.079 | 7.007 / 7.206 | 1.278 / 1.290 | 0.781 / 0.822 | 0.000 / 0.000 | n/a |
| jax_parallel_hmc_contender_fp32 | gpu_highd_bimodal_64d | 2/2 | 6.134 / 6.555 | 0.089 / 0.097 | 0.253 / 0.277 | 0.036 / 0.037 | 0.038 / 0.045 | n/a |
| jax_hmc_baseline_fp64 | gpu_blr_50k_64d | 2/2 | 26.900 / 27.013 | 0.179 / 0.190 | 0.389 / 0.424 | 0.044 / 0.045 | 0.000 / 0.000 | n/a |
| jax_parallel_hmc_contender_fp64 | gpu_blr_50k_64d | 2/2 | 17.440 / 17.974 | 6.089 / 6.116 | 1.305 / 1.363 | 0.731 / 0.731 | 0.000 / 0.000 | n/a |
```

*(Note: on `gpu_blr_50k_64d`, the 128-chain contender ran only 60 warmup steps from an unpreconditioned zero-centered init and did not finish burn-in, yielding high mean error `7.01 SD` despite finishing 2× faster in wall time — exactly the kind of speed-without-accuracy failure that per-run $S(b, r)$ catches cleanly!)*

### 1.4 Scope Note & Follow-ups for Full Official GPU Leaderboard Runs
- This Slice 2 proof-of-life intentionally stayed within a single ~2.8-minute ephemeral T4 session (minimal Colab compute-unit spend) using pure-JAX HMC (default Colab T4 images ship JAX without `blackjax`).
- The updated `scripts/run_slice2_gpu.py` now also wires in `gpu_hier_500g_20k`, `mixed_fp32_fp64`, automatic `blackjax.hmc` when `blackjax` is installed, `--session-index` counterbalancing across independent sessions, and untimed FP64 probe validation.
- For official `Precision`-rung GPU leaderboard certification, `gpu_blr_50k_64d` and `gpu_hier_500g_20k` currently exclude `Precision` via their Laplace approximation MCSE floors (`0.024` and `0.030`); freezing high-ESS gold MCMC/IS references + calibrated `asinh`-MMD across multi-session T4 runs is tracked as a follow-up.

---

## 2. Optional `stanli` Peer Baseline vs. BridgeStan (`models/*.stan`)

Tested via `uv run --with stanli` (`stanli 0.34.0` installed cleanly on Linux x86_64 / Python `3.13.16` with zero changes to `pyproject.toml` or `uv.lock`). Measured 3 independent replicates per model (`4 chains × 500 warmup + 500 samples = 2,000 draws`) and scored externally via `apin_eval.scorer`:

| Model | Dim | `stanli` Cold Compile (s) | `stanli` Cold Sample (s) | `stanli` Cold Total (s) | `stanli` Warm Sample (s) | BridgeStan Cold/Cached Load (s) | BridgeStan Grad (µs/eval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eight_schools_noncentered` | `10` | **`0.0019`** | `0.0162` | **`0.0180`** | `0.0156` | `10.4505` | `33.88` |
| `blr` | `6` | **`0.0023`** | `0.0349` | **`0.0365`** | `0.0308` | `8.5129` | `25.19` |

### `stanli` External Host $S(b, r)$ Scorecard (`n_runs = 3`)

```
### S(b, r) Per-Run Reliability Table
| Method | Rung | b_fast (0.25s) | b_std (1s) | b_high (5s) | Weighted Avg |
| --- | --- | --- | --- | --- | --- |
| stanli_nuts_cold | Exploratory | 1.000 | 1.000 | 1.000 | 1.000 |
| stanli_nuts_warm | Exploratory | 1.000 | 1.000 | 1.000 | 1.000 |
| stanli_nuts_cold | Standard | 1.000 | 1.000 | 1.000 | 1.000 |
| stanli_nuts_warm | Standard | 0.833 | 0.833 | 0.833 | 0.833 |
| stanli_nuts_cold | Precision | n/a | n/a | n/a | n/a |
| stanli_nuts_warm | Precision | n/a | n/a | n/a | n/a |

### Continuous Per-Run Error Summaries (median / p90)
| Method | Case | OK/N | Wall (s) | Mean err | Spread err | Tail err | Query err | asinh-MMD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stanli_nuts_cold | eight_schools_noncentered | 3/3 | 0.018 / 0.021 | 0.029 / 0.036 | 0.044 / 0.052 | 0.015 / 0.017 | 0.025 / 0.026 | 0.0206 / 0.0223 |
| stanli_nuts_cold | blr | 3/3 | 0.036 / 0.051 | 0.035 / 0.040 | 0.029 / 0.033 | 0.009 / 0.011 | 0.021 / 0.031 | 0.0244 / 0.0276 |
| stanli_nuts_warm | eight_schools_noncentered | 3/3 | 0.016 / 0.020 | 0.040 / 0.064 | 0.037 / 0.044 | 0.010 / 0.013 | 0.033 / 0.041 | 0.0215 / 0.0223 |
| stanli_nuts_warm | blr | 3/3 | 0.031 / 0.034 | 0.062 / 0.072 | 0.030 / 0.041 | 0.013 / 0.014 | 0.030 / 0.055 | 0.0297 / 0.0320 |
```

**Takeaway:** Eliminating C++ compilation cuts cold end-to-end time from `~8.5–10.5 s` (BridgeStan `.so` build/load alone) down to **`18–37 ms`** total (compile + 2,000 NUTS draws) while hitting **`S(0.25s, Standard) = 1.000`** on both shipped Stan models.

---

## 3. DuoDiscover Two-Loop Yardstick-Fidelity (`apin_eval/yardstick.py`)

- Implements quadrature noise-floor pair filtering (`|true_i - true_j| <= noise_multiplier * sqrt(noise_i^2 + noise_j^2)`) and exact Kendall's $\tau$ over resolved pairs, returning `FidelityReport(status=healthy | insufficient_pairs | drifted, ...)`.
- Documented concise Two-Loop Co-Discovery & Yardstick Fidelity instructions in `auto-research.md`, `join.txt` (`flywheel/public/join.txt` kept byte-identical), and `docs/V3_SPEC.md`.
- Unit-tested in `tests/test_v3_slice2.py` (8/8 passing on CPU with zero GPU/JAX/stanli dependencies).
