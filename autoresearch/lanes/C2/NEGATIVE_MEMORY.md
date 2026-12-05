# Lane C2 Negative Memory (`NEGATIVE_MEMORY.md`)

> Baseline traps for transition kernels. Run `uv run apin autoresearch memory --lane C2` for live Flywheel failure records.

- **NM-C2-001 (Unadjusted dynamics / ULA / unadjusted MCLMC):** Skipping Metropolis-Hastings correction fails the exact-draw global-balance invariance gate even when within-mode ESS looks high.
- **NM-C2-002 (Post-warmup adaptation leaks):** Updating step size, metric, or trajectory parameters as a function of chain history inside `transition()` violates Markov invariance and fails exact-draw stationarity + bit-exact replay.
- **NM-C2-003 (Lifted / nonreversible momentum without declared `aux_spec`):** Partial momentum refresh (DRGHMC, lifted guided walk, MAMS) MUST declare matching `aux_spec` (`normal`, `unit_sphere`, etc.) and negate momentum on rejection; undeclared or unreversed momentum fails joint stationarity on $\pi \otimes \nu$.
- **NM-C2-004 (Higher-order integrators inside WALNUTS without re-derived reverse check):** Swapping leapfrog leaves for McLachlan/Omelyan inside within-orbit step refinement invalidates the standard backward refinement condition (`codex/cards/walnuts-drghmc.md`).
- **NM-C2-005 (Mode-dropping on `low_dim_gauss_mix`):** Local-only kernels that trap in one mode produce high within-mode ESS yet fail the 0.1-SD posterior gate and bimodal SBC family.
