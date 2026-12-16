# Licensing

## `apin` source files

The `apin` harness, evaluation suite (`apin_eval`), Rust crates (`apin-broker`, `apin-meter`, `apin-native-example`), Flywheel Worker (`flywheel/`), release viewer (`eval/`), tests, and documentation are licensed under the [Apache License, Version 2.0](LICENSE) (Copyright 2026 Maximilian Scholz).

## Upstream submodules

Each Git submodule under `upstream/` retains its own upstream license; `apin` does not relicense any upstream repository:

| Upstream | License |
| :--- | :--- |
| `stan-dev/math` | BSD-3-Clause (bundles Eigen under MPL-2.0, Boost under BSL-1.0, SUNDIALS under BSD-3-Clause, TBB under Apache-2.0) |
| `stan-dev/stan` | BSD-3-Clause |
| `stan-dev/stanc3` | BSD-3-Clause |
| `stan-dev/cmdstan` | BSD-3-Clause |
| `roualdes/bridgestan` | BSD-3-Clause (code); CC BY 4.0 (documentation) |
| `flatironinstitute/walnutpie` | MIT |
| `stan-dev/posteriordb` | BSD-3-Clause (database code; per-model licenses recorded in `posterior_database/models/info/*.info.json`) |

Patches contributed upstream to Stan, BridgeStan, or `walnutpie` are offered under that upstream project's license.

## Models and datasets

The eight compressed reference pools under [models/reference/posteriordb](models/reference/posteriordb/) contain the original ten chains per posterior from the pinned posteriordb submodule. The [upstream license](models/reference/posteriordb/LICENCE.md) accompanies them. Rebuild them with `uv run python scripts/build_posteriordb_pools.py` after initializing that submodule. The two eight-schools models share the noncentered reference over school effects, population mean and scale.

The 21 Stan model entries listed in [`models/manifest.json`](models/manifest.json) come from `posteriordb`, where each model's info record specifies `"licence": "BSD3"`. [`models/data/SOURCES.md`](models/data/SOURCES.md) documents the provenance of the nine shipped JSON datasets in `models/data/`; the remaining eleven datasets are fetched at a pinned commit and verified by SHA-256 digest.
