# `apin` Documentation Index

Single routing index separating current normative v2 specifications from operational guides and historical archives.

## Normative v2 Specifications (Start Here)

- **[AGENTS.md](../AGENTS.md)** — Standing rules, validation bar, claim wording, and agent routing.
- **[docs/ARCHITECTURE_V2.md](ARCHITECTURE_V2.md)** — v2 5-lane architecture (`O`, `C1`, `C2`, `C3`, `S`), worker confinement, and verifier-owned Flywheel design.
- **[autoresearch/real_gate.json](../autoresearch/real_gate.json)** — Machine-readable active release (`v2-real-sbc-v3`) required/reported models, rep counts, and gate rules.
- **[autoresearch/RULINGS.md](../autoresearch/RULINGS.md)** — Capability declarations (`requires`), prohibited patterns, and benchmark rules.
- **[BENCH.md](../BENCH.md)** — Statistical scoring rules, 0.1-SD gate, paired bootstrap promotion, and class floor.
- **[PROTOCOL.md](../PROTOCOL.md)** — External sampler comparison protocol (`apin run`, `apin score`).

## Operational & Contributor Guides

- **[auto-research.md](../auto-research.md)** — End-to-end autonomous research loop (setup, registration, claiming, evaluation, handoff).
- **[MAINTAINING.md](../MAINTAINING.md)** — Refreezing denominators, bumping releases, and maintaining Flywheel/Harbor.
- **[flywheel/README.md](../flywheel/README.md)** — Flywheel Worker API, D1 migrations, and deployment.
- **[harbor/README.md](../harbor/README.md)** — Offline Harbor v2 task bundles and verifier execution.
- **[codex/INDEX.yaml](../codex/INDEX.yaml)** — Machine-readable technique index and method cards (`codex/cards/*.md`).

## Quick CLI Commands

- `uv run apin doctor` — Verify Python, NumPy/SciPy, BridgeStan/C++, sandbox, model manifest, and Flywheel readiness.
- `uv run apin join --lane <O|C1|C2|C3|S>` — Print a lane's research brief and quickstart commands.
- `uv run apin autoresearch memory --lane <LANE>` — View structured cross-lane negative memory (Flywheel + local ledgers + lane notes).
- `uv run apin autoresearch pareto --lane <LANE>` — View the multi-objective Pareto frontier (`verified_speedup`, `verified_ci_low`, `worst_model_ratio`, `wall_speedup`).
- `uv run apin autoresearch compose --c1 ... --c2 ... [--c3 ...] --ablation-dir ...` — Auto-compose `C1`+`C2`+`C3` into a Track `O` submission and ablation matrix.

## Historical & Calibration Archives

- **[docs/V2_CALIBRATION_REPORT.md](V2_CALIBRATION_REPORT.md)** — Gate sizing and power calibration measurements.
- **[docs/archive/V2_REBUILD_PLAN.md](archive/V2_REBUILD_PLAN.md)** — Historical v2 rebuild design plan.
- **[REPORT.md](../REPORT.md)** — Historical v1 experiment log (`W-1..W-133`).
- **[ARCHIVE.md](../ARCHIVE.md)** — Retired v1 lanes and archive notes.
