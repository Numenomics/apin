# Lane C3 Negative Memory (`NEGATIVE_MEMORY.md`)

> Baseline traps for nonlinear transport maps. Run `uv run apin autoresearch memory --lane C3` for live Flywheel failure records.

- **NM-C3-001 (Missing or wrong log-Jacobian term in `forward()` / `pullback_grad()`):** Omitting $\log|\det J_T(z)|$ or its gradient $\nabla_z \log|\det J_T(z)|$ silently biases posterior expectations and fails the 0.1-SD gate and fresh-data SBC (see `autoresearch/lanes/S/rewind/fixtures/missing_jacobian_c3_base.py`).
- **NM-C3-002 (Non-invertible or tail-compressing maps):** Polynomial or unconstrained spline maps whose Jacobian vanishes or explodes in the tails fail `inverse(forward(z)) == z` consistency and trigger tail-accuracy failures (`examples/v2_controls/c3_tail_defect.py`). Enforce strict monotonicity and linear tail asymptotics.
- **NM-C3-003 (Spending >60% of total evaluations fitting the map):** Over-fitting a rich transport map leaves too few evaluations for posterior sampling, hurting efficiency on easy/medium models (`blr`, `eight_schools_noncentered`) and risking the 0.5x class floor.
