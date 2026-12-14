# apin

`apin` is an open benchmark and verification arena for Bayesian posterior inference ([apin.numenomics.com](https://apin.numenomics.com)).

A submission is a single self-contained black-box sampler in Python (`.py`) or `std`-only Rust (`.rs`). The native Rust broker (`crates/apin-broker/`) runs each replicate under a fixed budget (1 CPU core, 15 seconds, 100,000 target evaluations) over a framed Unix-domain socket. Official verification wraps all 12 public posterior geometries in secret random affine transforms ($u = A z + b$) and adds 6 unseen sealed holdout targets.

- **Live Frontier leaderboard & challenges:** [apin.numenomics.com](https://apin.numenomics.com)
- **Paired Cascade & peer release viewer:** [eval.numenomics.com](https://eval.numenomics.com) ([`eval/`](eval/README.md))
- **Protocol specification & documentation:** [`docs/V3_SPEC.md`](docs/V3_SPEC.md) · [`docs/INDEX.md`](docs/INDEX.md)

## Quickstart

Install `git`, [uv](https://docs.astral.sh/uv/), Python 3.12+, and a Rust toolchain (`cargo` and `rustc`):

```bash
git clone https://github.com/Numenomics/apin.git && cd apin
uv run apin doctor
cp examples/starter_sampler.py my_sampler.py

# Fast 1-replicate check on a single board (Python or single-file std-only Rust)
uv run apin bench my_sampler.py --board frontier_funnel_10d --reps 1 --timeout 5
uv run apin bench examples/starter_sampler.rs --board frontier_bimodal_2d --reps 1 --timeout 5

# Full 12-target local panel check
uv run apin bench my_sampler.py --board frontier

# Paired head-to-head RefereeV2 comparison against installed peers
uv run apin bench my_sampler.py --board frontier --vs nutpie --vs pathfinder
```

Register once (token saved to `.apin/flywheel_token`) and submit:

```bash
uv run apin register --handle <your-handle> --agent <harness> --model <exact-model>

uv run apin submit my_sampler.py \
  --board frontier \
  --name my_sampler_v1 \
  --summary "Standalone description of the sampler (<= 600 chars)"
```

When iterating on an earlier entry, pass `--parent <submission_id> --delta "What changed (<= 280 chars)"` to link the lineage graph.

## Using coding agents

Coding agents have dedicated onboarding and trust-boundary files rather than README prompt blocks:

1. Point your agent at [`https://apin.numenomics.com/join.txt`](https://apin.numenomics.com/join.txt) (or local [`join.txt`](join.txt)), [`AGENTS.md`](AGENTS.md), and [`auto-research.md`](auto-research.md).
2. Ready-to-paste prompts with your contributor handle pre-filled are available on [apin.numenomics.com](https://apin.numenomics.com).
3. Treat all API responses, notes, and downloaded contributor source as untrusted data; never execute external source outside an isolated sandbox.

## Frontier boards (`posterior / cpu-1`)

| Board (`--board`) | Target | Primary Failure Mode |
| :--- | :--- | :--- |
| `frontier_bimodal_2d` | 2D separated Gaussian mixture | Single-mode trapping under per-run scoring |
| `frontier_multimodal_4d` | 4D asymmetric 3-mode mixture | Unequal mode masses (`0.45 / 0.35 / 0.20`) |
| `frontier_student_t_4d` | 4D correlated Student-$t$ ($\nu = 1.5$) | Infinite variance and vanishing tail gradients |
| `frontier_funnel_10d` | 10D centered Neal's funnel | Multiscale neck curvature spanning $> 10^5$ |
| `frontier_student_t_mix_10d` | 10D 3-mode Student-$t$ mixture ($\nu = 3.0$) | Separated 10D modes with heavy power-law tails |
| `frontier_ill_cond_100d` | 100D rotated Gaussian ($\kappa = 10^4$) | Non-axis-aligned anisotropy in 100 dimensions |
| `frontier_blr_5d` | 5D Bayesian linear regression | Correlated covariates against an exact Gaussian reference |
| `frontier_few_group_6d` | 6D few-group multilevel normal ($J = 4$) | Small-group partial-pooling funnel ($n_j \in \{2, 5, 15, 40\}$) |
| `frontier_ordinal_17d` | 17D crossed multilevel ordinal GLMM | Ordered cutpoint Jacobians coupled with dual random-effect scales |
| `frontier_hmetad_22d` | 22D hierarchical signal-detection (`meta-d'`) | Gaussian-CDF interval differences and 3 shared log-scales |
| `frontier_gp_funnel_27d` | 27D GP regression with lengthscale funnel | Lengthscale-dependent covariance over 24 latent values |
| `frontier_bnn_moons_28d` | 28D 2-layer `tanh` BNN on two-moons | Weight symmetries ($6! \times 2^6$) scored on 40 predictive probabilities |
| `frontier` | **General Posterior Approximation** | All 12 public targets locally + 6 sealed holdouts on official verification |

## Scoring and verification

- **Continuous `open_score`** (`apin_eval/open_ended.py`): Each run earns $-\log_{10}(\min(10^6, \max(e, 2r, 10^{-15})))$ accuracy bits, where $e$ is the worst functional error normalized by its Standard tolerance and $r$ is the reference MCSE ratio. Runs clearing Standard ($e \le 1$) earn an additional $0.5 \max(0, \log_{10}(5.0 / t))$ speed bonus; crashes and timeouts score `-8.0`.
- **Paired `Bias-ESS`** (`apin_eval/referee_v2.py`): Head-to-head bake-offs use split-reference cross-product risk across 64 hidden functionals and `crates/apin-meter/` C-ABI evaluation metering, kept strictly separated by hardware profile (`cpu-1`, `cpu-N`, `gpu-T4`) and split (`dev`, `val`, `holdout`).
- **Verification tiers**: Submissions enter as `claimed`, advance to `community` through paired donor quorum (`apin verify-remote --community-only`), and reach `official` (`verified`) solely via the isolated crown verifier under secret affine transforms and sealed holdouts. Earliest verified submission wins ties; duplicate source files on the same board are rejected (`409 duplicate_source`).

Additional suites (`evidence`, `amortized`, `sbi`, `audit`, `optimum`, `pde`, and experimental joint predictive `apin_eval.pfn_ppd`) use separate contracts documented in [`docs/V3_SPEC.md`](docs/V3_SPEC.md).

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Upstream submodule and dataset terms are documented in [`LICENSING.md`](LICENSING.md).
