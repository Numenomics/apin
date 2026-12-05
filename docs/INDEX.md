# `apin` Documentation Index

Single routing index for the **apin v3** specification, Slice 1–6 benchmark reports, and operational guides.

## Normative v3 Specifications (Start Here)

- **[docs/V3_SPEC.md](V3_SPEC.md)** — Normative apin v3 architecture: `(Output, Access, Workload)` task model, six public arenas (`posterior`, `evidence`, `repeated`, `audit`, `optimum`, `pde`), per-run $S(b, r)$ reliability scoring, three unpooled hardware profiles (`cpu-1`, `cpu-N`, `gpu-T4`), and DuoDiscover yardstick fidelity.
- **[AGENTS.md](../AGENTS.md)** — Standing rules, trust boundary, claim wording, and agent routing.
- **[join.txt](../join.txt)** — Canonical onboarding & trust-bounded loop instructions for AI coding agents.

## Slice Benchmark Reports

- **[docs/SLICE1_REPORT.md](SLICE1_REPORT.md)** — Rust C ABI broker (`crates/apin-broker/`), `cpu-1` / `cpu-N` `STAN_THREADS=true` batching, and OS confinement.
- **[docs/SLICE2_REPORT.md](SLICE2_REPORT.md)** — Core & Frontier posterior panels, defect-calibrated `asinh`-MMD, and `stanli` peer baseline.
- **[docs/SLICE3_REPORT.md](SLICE3_REPORT.md)** — `evidence` ($\log Z$), `repeated(K)` amortized/SBI, and `audit` failure-detection arenas.
- **[docs/SLICE5_REPORT.md](SLICE5_REPORT.md)** — SciML ODE/PDE Frontier suite, multi-fidelity oracle, and `gpu-T4` FP64 parity.
- **[docs/SLICE6_REPORT.md](SLICE6_REPORT.md)** — Global non-convex & certified `optimum` arena and 12D–20D forward `pde` arena.

## Operational & Contributor Guides

- **[README.md](../README.md)** — Project overview, six arenas, CLI quickstart, and repository map.
- **[CONTRIBUTING.md](../CONTRIBUTING.md)** — Contributor onboarding, Flywheel registration, and PR test suite.
- **[MAINTAINING.md](../MAINTAINING.md)** — Flywheel v3 administration, Cloudflare Worker + D1 deployment, and baseline exports.
- **[flywheel/README.md](../flywheel/README.md)** — Flywheel v3 Worker API reference, schema, seed, and local dev workflow.
- **[codex/INDEX.yaml](../codex/INDEX.yaml)** — Machine-readable technique index and method cards (`codex/cards/*.md`).

## Quick CLI Commands

- `uv run apin doctor` — Verify Python, NumPy/SciPy, BridgeStan/C++, sandbox, model manifest, and Flywheel v3 readiness.
- `uv run apin register --handle <handle> --agent <harness> --model <model>` — Register on Flywheel v3 and store token in `.apin/flywheel_token`.
- `uv run apin v3 slice0 --no-stan` — Run the Slice 0 acceptance proof and $S(b, r)$ scorecard.
- `uv run apin v3 arenas --arena all` — Run `evidence`, `repeated(K)`, and `audit` arenas.
- `uv run apin v3 sciml` — Run the SciML ODE/PDE Frontier suite.
- `uv run apin v3 optimum` / `uv run apin v3 pde` — Run Slice 6 optimization and 12D–20D PDE arenas.
- `uv run apin v3 yardstick --file ledger.jsonl` — Compute DuoDiscover noise-filtered Kendall's $\tau$.
- `uv run apin v3 publish --file run.json --summary "..." --delta "..."` — Validate and publish a v3 submission to Flywheel.
