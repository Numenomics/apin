# Slice 5 Report — SciML ODE/PDE Frontier Suite & `Access.MULTIFIDELITY` Oracle

Executed end-to-end (JAX+Diffrax parity: `15.18s`, `darcy_1d_nested` scaling: `0.40s`, multi-fidelity DA: `14.32s`, straggler survivorship: `8.46s`, total: `38.36s`).

---

## 1. Live JAX + Diffrax FP64 Verification & SciPy Parity

- **Runtime:** `jax==0.12.1`, `diffrax==0.7.2`, `jax_enable_x64=True`
- **Safe failure (`jit` + `vmap`, `max_steps=2` & OOB):** `all(-inf)=True`, `all(grad==0.0)=True`, `any(NaN)=False`
- **`darcy_1d_nested_128` adjoint vs. `jax.grad` max abs diff:** `1.416e-12`

| Target | Level | Max abs(lp_jax - lp_scipy) | Max abs(Delta lp) Diff | Tolerance | JAX Steps | SciPy Steps | Status |
| --- | --- | ---: | ---: | ---: | --- | --- | :---: |
| `stiff_robertson` | `fine` | `6.643e-05` | `4.150e-05` | `1.0e-02` | `[492, 524, 446]` | `[178, 204, 164]` | `PASS` |
| `stiff_fhn_neuron` | `fine` | `5.966e-03` | `6.590e-03` | `1.0e-02` | `[4271, 4438, 3742]` | `[1271, 1323, 1144]` | `PASS` |
| `darcy_1d_nested_32` | `fine` | `4.320e-12` | `4.320e-12` | `1.0e-10` | `[1, 1, 1]` | `[1, 1, 1]` | `PASS` |
| `darcy_1d_nested_128` | `fine` | `7.174e-11` | `7.174e-11` | `1.0e-10` | `[1, 1, 1]` | `[1, 1, 1]` | `PASS` |
| `darcy_1d_nested_512` | `fine` | `4.102e-10` | `4.102e-10` | `1.3e-09` | `[1, 1, 1]` | `[1, 1, 1]` | `PASS` |
| `darcy_2d_mf` | `8x8` | `2.506e-03` | `2.775e-03` | `2.0e-02` | `[4, 15, 11]` | `[5, 13, 11]` | `PASS` |
| `darcy_2d_mf` | `16x16` | `1.601e-03` | `1.191e-03` | `2.0e-02` | `[10, 55, 40]` | `[8, 47, 34]` | `PASS` |
| `darcy_2d_mf` | `32x32` | `1.149e-03` | `1.382e-03` | `2.0e-02` | `[97, 231, 161]` | `[77, 192, 136]` | `PASS` |
| `robertson_mf` | `kvaerno3_loose` | `1.234e-01` | `1.474e-01` | `2.0e-01` | `[39, 42, 40]` | `[38, 56, 31]` | `PASS` |
| `robertson_mf` | `kvaerno3_mid` | `3.092e-03` | `8.515e-04` | `5.0e-02` | `[68, 69, 59]` | `[83, 93, 77]` | `PASS` |
| `robertson_mf` | `kvaerno5_tight` | `6.643e-05` | `4.150e-05` | `5.0e-03` | `[492, 524, 446]` | `[178, 204, 164]` | `PASS` |

---

## 2. `darcy_1d_nested` Cross-Resolution Scaling (`d = 32 -> 128 -> 512`): `pcn_function_space` vs. `euclidean_hmc_fine`

- **Cross-resolution sensor convergence (`u_d` vs `u_512`):** `||u_32 - u_512||_2 = 5.8978e-04` -> `||u_128 - u_512||_2 = 3.5641e-05` (monotone convergence: `True`)

| Resolution `d` | Method | Accept Rate | Sensor RMSE vs Obs | Wall (s) | Fine Calls |
| ---: | --- | ---: | ---: | ---: | ---: |
| `32` | `euclidean_rwm_fine` | `0.042` | `0.00496` | `0.012` | `161` |
| `32` | `euclidean_hmc_fine` | `0.833` | `0.00538` | `0.063` | `481` |
| `32` | `pcn_function_space` | `0.467` | `0.00475` | `0.008` | `161` |
| `128` | `euclidean_rwm_fine` | `0.008` | `0.00510` | `0.010` | `161` |
| `128` | `euclidean_hmc_fine` | `0.742` | `0.00500` | `0.052` | `481` |
| `128` | `pcn_function_space` | `0.492` | `0.00508` | `0.009` | `161` |
| `512` | `euclidean_rwm_fine` | `0.000` | `0.00566` | `0.023` | `161` |
| `512` | `euclidean_hmc_fine` | `0.758` | `0.00507` | `0.129` | `481` |
| `512` | `pcn_function_space` | `0.508` | `0.00501` | `0.021` | `161` |

---

## 3. Real Wall-Time Multi-Fidelity Delayed Acceptance (`darcy_2d_mf` & `robertson_mf`)

| Target | Method | Real Wall (s) | Speedup vs Fine | Fine Calls | Coarse Calls | Accept Rate | Stage1 / Stage2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `darcy_2d_mf` | `pcn_function_space` | `5.225` | `1.00x` | `161` | `0` | `0.550` | `n/a` |
| `darcy_2d_mf` | `multifidelity_delayed_acceptance` | `2.967` | `1.76x` | `88` | `161` | `0.217` | `0.550` / `0.394` |
| `robertson_mf` | `euclidean_rwm_fine` | `3.603` | `1.00x` | `161` | `0` | `0.475` | `n/a` |
| `robertson_mf` | `multifidelity_delayed_acceptance` | `2.241` | `1.61x` | `83` | `161` | `0.517` | `0.517` / `1.000` |

### Measured Real Wall Time per Fidelity Level (`Access.MULTIFIDELITY`)

| Target | Level | Label | Mean Wall (ms/call) |
| --- | ---: | --- | ---: |
| `darcy_2d_mf` | `0` | `8x8` | `1.242` |
| `darcy_2d_mf` | `1` | `16x16` | `3.486` |
| `darcy_2d_mf` | `2` | `32x32` | `20.885` |
| `robertson_mf` | `0` | `kvaerno3_loose` | `7.920` |
| `robertson_mf` | `1` | `kvaerno3_mid` | `12.948` |
| `robertson_mf` | `2` | `kvaerno5_tight` | `20.716` |

---

## 4. Stiff ODE Straggler Survivorship-Bias Proof (`stiff_robertson` & `stiff_fhn_neuron`)

| Target | Backend | Proposals (Finite) | Steps `min / med / p90 / max` | `max/med` | Cutoff (Dropped) | Full ESS | Dropped Mass | L2 Bias |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| `stiff_robertson` | `scipy_fp64` | `64 (64)` | `171 / 183 / 197 / 203` | `1.11x` | `187 (21)` | `9.84` | `0.486` | `0.2627` |
| `stiff_fhn_neuron` | `scipy_fp64` | `32 (32)` | `1184 / 1261 / 1294 / 1301` | `1.03x` | `1273 (11)` | `3.22` | `0.028` | `0.0025` |
| `stiff_robertson` | `jax_diffrax_fp64` | `64 (64)` | `448 / 488 / 509 / 541` | `1.11x` | `497 (21)` | `9.84` | `0.499` | `0.2810` |
