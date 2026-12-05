# Lane C1 Negative Memory (`NEGATIVE_MEMORY.md`)

> Baseline traps for warmup & metric preconditioning. Run `uv run apin autoresearch memory --lane C1` for live Flywheel failure records.

- **NM-C1-001 (Unregularized empirical covariance on small windows):** Sample covariance from fewer than ~2d warmup draws becomes singular or wildly ill-conditioned on `gp_regr` and `garch11`, triggering step-size collapse and breaking the 0.5x class floor. Always shrink toward diagonal/identity or cap condition numbers.
- **NM-C1-002 (Under-budgeting step-size re-initialization after metric updates):** Updating `inv_m` without re-running step-size search or resetting dual averaging leaves `eps` mis-scaled by orders of magnitude, causing divergent transitions on `eight_schools_noncentered` and `garch11`.
- **NM-C1-003 (Neck-dominated global Fisher metric on funnels):** Global score-matching / Fisher estimators over-weight high-curvature funnel necks and under-scale the bulk; pair with bounded eigenvalues or use lane `C3` transport instead of extreme global scaling.
