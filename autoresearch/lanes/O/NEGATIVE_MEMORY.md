# Lane O Negative Memory (`NEGATIVE_MEMORY.md`)

> Baseline traps for open posterior inference. Run `uv run apin autoresearch memory --lane O` for live Flywheel failure records.

- **NM-O-001 (Laplace / Gaussian variational approximation without correction):** Fast on near-Gaussian targets (`blr`), but fails the 0.1-SD gate and SBC on skewed/multimodal posteriors (`garch11`, `low_dim_gauss_mix`, bimodal SBC). Even importance-weighted Laplace collapses when tails are heavier than the proposal (`examples/v2_controls/laplace_is.py`).
- **NM-O-002 (Data-dependent trajectory depth or stopping rules during sampling):** Changing max tree depth dynamically based on earlier evaluation counts breaks stationarity; fix the sampling schedule before the first post-warmup draw.
- **NM-O-003 (Single-model over-specialization / class-floor collapse):** Heuristics that gain 3x on `blr` while dropping below 0.5x on `garch11` or `gp_regr` (with model bootstrap upper bound < 1.0) are automatically rejected by the class floor.
- **NM-O-004 (Unabated cross-lane interference):** When combining wins from `C1`, `C2`, and `C3`, generate ablations (`uv run apin autoresearch compose --ablation-dir ...`) to verify that warmup preconditioning and transport do not conflict with kernel tuning.
