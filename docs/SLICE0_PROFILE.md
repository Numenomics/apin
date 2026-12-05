# Slice 0 CPU Execution Profile (`eight_schools_noncentered`)

> **Historical baseline note:** Measured at pre-cleanup revision `6cbf536` (before the legacy Python `v2_ipc` harness and `scripts/profile_slice0.py` were retired in favor of Rust `crates/apin-broker`). Preserved as the empirical motivation for Slice 1.

Measured with `uv run python scripts/profile_slice0.py` on `eight_schools_noncentered` (`dim = 10`, cached BridgeStan `.so`, `setup_wall_s = 0.043s`), comparing matched in-process execution against real end-to-end worker runs through `harness.v2_ipc.run_isolated_approximate` (worker launch -> handshake -> framed oracle calls -> draw receipt).

- **Environment:** Python `3.13.16`, `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.44`, `24` logical CPUs, `bridgestan==2.9.0`, `numpy==2.5.5`, `scipy==1.18.1`.

## 1. In-Process Oracle & Real `v2_ipc` Framed Handler Microbenchmarks

| Path | Cost (µs / eval) | Ratio vs. raw BridgeStan grad | Notes |
| --- | ---: | ---: | --- |
| Raw BridgeStan `log_density` | `4.515` | — | Direct C++ ABI call via `bridgestan` |
| Raw BridgeStan `log_density_gradient` | `8.555` | `1.00×` | Direct C++ reverse-mode autodiff |
| Raw BridgeStan `log_density_hessian_vector_product` | `11.978` | `1.40×` | Forward-over-reverse HVP |
| `StanSamplingTarget.log_density_gradient` | `8.532` | `1.00×` | Python adapter |
| Metered `harness.logdensity.Counter` | `12.333` | `1.44×` | `+3.78 µs/eval` Python budget/deadline accounting |
| Real `v2_ipc` worker (`B=1` scalar, net of `0.154s` launch) | `142.211` | **16.6×** | `~130 µs/eval` pure socket roundtrip + framing |
| Real `v2_ipc` worker (`B=16` batch, net) | `25.256` | **2.95×** | Amortizes syscall/context-switch overhead |
| Real `v2_ipc` worker (`B=64` batch, net) | `22.564` | **2.64×** | Parent evaluates batch rows serially in Python |
| Real `v2_ipc` worker (`B=256` batch, net) | `14.237` | **1.66×** | `~1.9 µs/eval` net IPC overhead above Python `Counter` |

- **Worker launch + handshake + 1 eval (`v2_ipc`):** `0.154s` end-to-end.

## 2. Matched End-to-End Solver Breakdown (`eight_schools_noncentered`)

Both solvers use identical hyperparameters, initialization scales, and oracle APIs (scalar for `single_chain_hmc`, batched `B=600` for `tempered_smc`) in-process and inside the `v2_ipc` worker:

| Solver | `n_grad` | In-process Wall (s) | BridgeStan (s / %) | Real `v2_ipc` End-to-End Wall (s) | IPC Slowdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single_chain_hmc` (300w + 800d, scalar) | `6,601` | `0.1122` | `0.0638` (`56.9%`) | **`1.2378`** | **11.03×** |
| `tempered_smc` (600p × 6t × 2r, batched `B=600`) | `29,400` | `0.2717` | `0.2434` (`89.6%`) | **`0.6227`** | **2.29×** |

Over the real `harness.v2_ipc` framed handler, `tempered_smc` finishes **2.0× faster end-to-end** (`0.623s` vs `1.238s`) than `single_chain_hmc` despite performing **4.45× more gradient evaluations** (`29,400` vs `6,601`), because batched oracle frames amortize the `~130 µs` per-roundtrip IPC tax.

## 3. Data-Driven Conclusion for Slice 1 (`crates/apin-broker`)

Per `docs/V3_SPEC.md` Section 4.1 (*"Profile before writing Rust"*), these end-to-end measurements establish three concrete facts:

1. **Statistical referee (`apin_eval/`) stays in Python.** Scoring and calibration run once per submission outside the oracle hot loop.
2. **Scalar `B=1` IPC is the dominant bottleneck for single-chain solvers (`142.2 µs/eval` vs `8.6 µs/eval` raw C++ grad — 11.0× end-to-end slowdown on `single_chain_hmc`).** Batching collapses IPC overhead to `2.29×` end-to-end (`14.2 µs/eval` net at `B=256`).
3. **A small Rust broker (`crates/apin-broker`) is justified specifically for `cpu-N` parallel batching and zero-Python parent serving:**
   - Calling BridgeStan's C ABI directly from Rust eliminates the `~3.8 µs/eval` Python `Counter` wrapper overhead and reduces `B=1` parent-side framing latency.
   - More importantly, on `cpu-N` (`N = 8..24`), the Python `v2_ipc` parent currently evaluates `TAG_OP_GRAD_BATCH` rows **serially** (`14.2 µs/eval` net at `B=256`). A Rust broker dispatching batched frames across worker threads (`STAN_THREADS=true` or per-thread `bs_model_rng` instances) can drive effective per-eval oracle latency well below `3 µs/eval` on multi-core hosts—directly unlocking `cpu-N` while keeping the referee in Python.
