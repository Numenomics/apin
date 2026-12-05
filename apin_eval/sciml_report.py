"""Packaged report generator for apin v3 Slice 5 (SciML ODE/PDE Frontier Suite).

Shared by both `apin v3 sciml` (wheel-safe) and `scripts/run_slice5_sciml.py`.
"""

from __future__ import annotations

import importlib.util
import time

import numpy as np

from .contenders.sciml_contenders import (
    demonstrate_straggler_survivorship_bias,
    run_euclidean_hmc_fine,
    run_multifidelity_delayed_acceptance,
    run_pcn_function_space,
)
from .sciml_targets import (
    Darcy1DNestedTarget,
    Darcy2DMultiFidelityTarget,
    RobertsonMultiFidelityTarget,
    StiffFHNNeuronTarget,
    StiffRobertsonTarget,
    check_sciml_jax_scipy_parity,
    make_jax_sciml_target,
)


def _has_jax_diffrax() -> bool:
    return (
        importlib.util.find_spec("jax") is not None
        and importlib.util.find_spec("diffrax") is not None
    )


def _run_jax_section() -> str:
    if not _has_jax_diffrax():
        return (
            "_Skipped: `jax` / `diffrax` not installed in this environment. "
            "Run with `uv run --with jax --with diffrax python scripts/run_slice5_sciml.py`._"
        )

    import diffrax
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    assert jax.config.jax_enable_x64, "FP64 must be active"

    parity_points = check_sciml_jax_scipy_parity()
    assert all(p.passed for p in parity_points), f"Parity check failed: {parity_points}"

    rob = StiffRobertsonTarget()
    fail_bundle = make_jax_sciml_target(rob, max_steps_override=2)
    vg_vmap = jax.jit(jax.vmap(fail_bundle.value_and_grad))
    batch_fail = jnp.stack(
        [
            jnp.zeros(4, dtype=jnp.float64),
            jnp.array([0.2, -0.3, 0.1, 0.0], dtype=jnp.float64),
            jnp.array([50.0, 50.0, 50.0, 0.0], dtype=jnp.float64),
        ]
    )
    vals, grads = vg_vmap(batch_fail)
    all_neg_inf = bool(jnp.all(jnp.isneginf(vals)))
    all_zero_grad = bool(jnp.all(grads == 0.0))
    any_nan_grad = bool(jnp.any(jnp.isnan(grads)))
    assert all_neg_inf and all_zero_grad and not any_nan_grad

    d1 = Darcy1DNestedTarget(dim=128)
    d1_bundle = make_jax_sciml_target(d1)
    th = d1.probe_points()[1]
    _, s_grad = d1.log_density_gradient(th)
    _, j_grad = jax.jit(d1_bundle.value_and_grad)(jnp.asarray(th, dtype=jnp.float64))
    darcy_grad_err = float(np.max(np.abs(s_grad - np.asarray(j_grad))))

    lines = [
        f"- **Runtime:** `jax=={jax.__version__}`, `diffrax=={diffrax.__version__}`, `jax_enable_x64={jax.config.jax_enable_x64}`",
        f"- **Safe failure (`jit` + `vmap`, `max_steps=2` & OOB):** `all(-inf)={all_neg_inf}`, `all(grad==0.0)={all_zero_grad}`, `any(NaN)={any_nan_grad}`",
        f"- **`darcy_1d_nested_128` adjoint vs. `jax.grad` max abs diff:** `{darcy_grad_err:.3e}`",
        "",
        "| Target | Level | Max abs(lp_jax - lp_scipy) | Max abs(Delta lp) Diff | Tolerance | JAX Steps | SciPy Steps | Status |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | :---: |",
    ]
    for p in parity_points:
        lines.append(
            f"| `{p.case_id}` | `{p.level_label}` | `{p.max_abs_lp_diff:.3e}` | `{p.max_abs_delta_lp_diff:.3e}` | "
            f"`{p.tolerance:.1e}` | `{list(p.jax_steps)}` | `{list(p.scipy_steps)}` | `{'PASS' if p.passed else 'FAIL'}` |"
        )
    return "\n".join(lines)


def _run_darcy_1d_scaling_section(n_draws: int, n_warmup: int, seed: int) -> str:
    dims = (32, 128, 512)
    targets = {d: Darcy1DNestedTarget(dim=d) for d in dims}

    common_modes = targets[32].theta_true_modes
    u_sensors = {d: targets[d].sensor_predictions(targets[d].embed_modes(common_modes)) for d in dims}
    err_32_512 = float(np.linalg.norm(u_sensors[32] - u_sensors[512]))
    err_128_512 = float(np.linalg.norm(u_sensors[128] - u_sensors[512]))

    lines = [
        f"- **Cross-resolution sensor convergence (`u_d` vs `u_512`):** "
        f"`||u_32 - u_512||_2 = {err_32_512:.4e}` -> `||u_128 - u_512||_2 = {err_128_512:.4e}` "
        f"(monotone convergence: `{err_128_512 < err_32_512}`)",
        "",
        "| Resolution `d` | Method | Accept Rate | Sensor RMSE vs Obs | Wall (s) | Fine Calls |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]

    for idx, d in enumerate(dims):
        t = targets[d]
        init = t.embed_modes(t.theta_true_modes)
        res_rwm = run_euclidean_hmc_fine(
            t,
            n_draws=n_draws,
            n_warmup=n_warmup,
            step_size=0.35,
            n_leapfrog=0,
            init=init,
            seed=seed + 10 * idx + 1,
        )
        res_hmc = run_euclidean_hmc_fine(
            t,
            n_draws=n_draws,
            n_warmup=n_warmup,
            step_size=0.16,
            n_leapfrog=3,
            init=init,
            seed=seed + 10 * idx + 2,
        )
        res_pcn = run_pcn_function_space(
            t,
            n_draws=n_draws,
            n_warmup=n_warmup,
            beta=0.18,
            init=init,
            seed=seed + 10 * idx + 3,
        )
        for res in (res_rwm, res_hmc, res_pcn):
            mean_theta = np.mean(res.draws, axis=0)
            rmse = float(np.sqrt(np.mean((t.sensor_predictions(mean_theta) - t.y_obs) ** 2)))
            lines.append(
                f"| `{d}` | `{res.method_id}` | `{res.accept_rate:.3f}` | `{rmse:.5f}` | "
                f"`{res.wall_seconds:.3f}` | `{res.fine_calls}` |"
            )
    return "\n".join(lines)


def _run_multifidelity_section(n_draws: int, n_warmup: int, seed: int) -> str:
    mf_configs = [
        (Darcy2DMultiFidelityTarget(), 0.22, True),
        (RobertsonMultiFidelityTarget(), 0.08, False),
    ]
    lines = [
        "| Target | Method | Real Wall (s) | Speedup vs Fine | Fine Calls | Coarse Calls | Accept Rate | Stage1 / Stage2 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    level_rows: list[str] = [
        "",
        "### Measured Real Wall Time per Fidelity Level (`Access.MULTIFIDELITY`)",
        "",
        "| Target | Level | Label | Mean Wall (ms/call) |",
        "| --- | ---: | --- | ---: |",
    ]

    for idx, (target, step_size, use_pcn) in enumerate(mf_configs):
        oracle_fine = target.make_oracle()
        oracle_da = target.make_oracle()
        init = target.theta_true if hasattr(target, "theta_true") else target.base.theta_true

        for lvl_idx, label in enumerate(target.level_labels):
            probe_oracle = target.make_oracle()
            for p in target.probe_points():
                probe_oracle.log_density(p, level=lvl_idx)
            st = probe_oracle.level_stats[lvl_idx]
            level_rows.append(
                f"| `{target.case_id}` | `{lvl_idx}` | `{label}` | `{st.mean_wall_ms:.3f}` |"
            )

        # Match proposal family exactly between fine-only baseline and delayed acceptance (S11)
        if use_pcn:
            res_fine = run_pcn_function_space(
                oracle_fine,
                n_draws=n_draws,
                n_warmup=n_warmup,
                beta=step_size,
                fine_level=-1,
                init=init,
                seed=seed + 100 + idx * 10 + 1,
            )
        else:
            res_fine = run_euclidean_hmc_fine(
                oracle_fine,
                n_draws=n_draws,
                n_warmup=n_warmup,
                step_size=step_size,
                n_leapfrog=0,
                init=init,
                seed=seed + 100 + idx * 10 + 1,
            )
        res_da = run_multifidelity_delayed_acceptance(
            oracle_da,
            n_draws=n_draws,
            n_warmup=n_warmup,
            step_size=step_size,
            coarse_level=0,
            fine_level=-1,
            use_pcn_proposal=use_pcn,
            init=init,
            seed=seed + 100 + idx * 10 + 2,
        )
        speedup = res_fine.wall_seconds / max(res_da.wall_seconds, 1e-9)
        lines.append(
            f"| `{target.case_id}` | `{res_fine.method_id}` | `{res_fine.wall_seconds:.3f}` | `1.00x` | "
            f"`{res_fine.fine_calls}` | `0` | `{res_fine.accept_rate:.3f}` | `n/a` |"
        )
        s12 = f"`{res_da.stage1_accept_rate:.3f}` / `{res_da.stage2_accept_rate:.3f}`"
        lines.append(
            f"| `{target.case_id}` | `{res_da.method_id}` | `{res_da.wall_seconds:.3f}` | `{speedup:.2f}x` | "
            f"`{res_da.fine_calls}` | `{res_da.coarse_calls}` | `{res_da.accept_rate:.3f}` | {s12} |"
        )

    return "\n".join(lines + level_rows)


def _run_straggler_section(n_proposals: int, run_jax: bool, seed: int) -> str:
    rob = StiffRobertsonTarget()
    fhn = StiffFHNNeuronTarget()
    reports = [
        demonstrate_straggler_survivorship_bias(
            rob, n_proposals=n_proposals, proposal_scale=0.20, drop_quantile=0.65, backend="scipy_fp64", seed=seed
        ),
        demonstrate_straggler_survivorship_bias(
            fhn, n_proposals=max(32, n_proposals // 2), proposal_scale=0.05, drop_quantile=0.65, backend="scipy_fp64", seed=seed + 1
        ),
    ]

    if run_jax and _has_jax_diffrax():
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        rob_bundle = make_jax_sciml_target(rob)
        jit_fn = jax.jit(rob_bundle.log_prob_and_steps)

        def _jax_eval(th: np.ndarray) -> tuple[float, int]:
            lp, st = jit_fn(jnp.asarray(th, dtype=jnp.float64))
            return float(lp), int(st)

        reports.append(
            demonstrate_straggler_survivorship_bias(
                rob,
                n_proposals=n_proposals,
                proposal_scale=0.20,
                drop_quantile=0.65,
                eval_fn=_jax_eval,
                backend="jax_diffrax_fp64",
                seed=seed,
            )
        )

    lines = [
        "| Target | Backend | Proposals (Finite) | Steps `min / med / p90 / max` | `max/med` | Cutoff (Dropped) | Full ESS | Dropped Mass | L2 Bias |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.case_id}` | `{r.backend}` | `{r.n_proposals} ({r.n_finite})` | "
            f"`{r.min_steps} / {r.median_steps:.0f} / {r.p90_steps:.0f} / {r.max_steps}` | "
            f"`{r.max_to_median_ratio:.2f}x` | `{r.step_cutoff} ({r.n_dropped})` | "
            f"`{r.complete_ess:.2f}` | `{r.dropped_posterior_mass:.3f}` | `{r.l2_bias:.4f}` |"
        )
    return "\n".join(lines)


def run_slice5_report(
    *,
    n_draws: int = 120,
    n_warmup: int = 40,
    n_straggler: int = 64,
    run_jax: bool = True,
    seed: int = 20260505,
) -> str:
    t0 = time.perf_counter()
    jax_md = _run_jax_section() if run_jax else "_Skipped via `--no-jax`._"
    t1 = time.perf_counter()
    darcy_md = _run_darcy_1d_scaling_section(n_draws=n_draws, n_warmup=n_warmup, seed=seed)
    t2 = time.perf_counter()
    mf_md = _run_multifidelity_section(n_draws=n_draws, n_warmup=n_warmup, seed=seed)
    t3 = time.perf_counter()
    strag_md = _run_straggler_section(n_proposals=n_straggler, run_jax=run_jax, seed=seed)
    t4 = time.perf_counter()

    return "\n".join(
        [
            "# Slice 5 Report — SciML ODE/PDE Frontier Suite & `Access.MULTIFIDELITY` Oracle",
            "",
            f"Executed end-to-end (JAX+Diffrax parity: `{t1 - t0:.2f}s`, `darcy_1d_nested` scaling: `{t2 - t1:.2f}s`, "
            f"multi-fidelity DA: `{t3 - t2:.2f}s`, straggler survivorship: `{t4 - t3:.2f}s`, total: `{t4 - t0:.2f}s`).",
            "",
            "---",
            "",
            "## 1. Live JAX + Diffrax FP64 Verification & SciPy Parity",
            "",
            jax_md,
            "",
            "---",
            "",
            "## 2. `darcy_1d_nested` Cross-Resolution Scaling (`d = 32 -> 128 -> 512`): `pcn_function_space` vs. `euclidean_hmc_fine`",
            "",
            darcy_md,
            "",
            "---",
            "",
            "## 3. Real Wall-Time Multi-Fidelity Delayed Acceptance (`darcy_2d_mf` & `robertson_mf`)",
            "",
            mf_md,
            "",
            "---",
            "",
            "## 4. Stiff ODE Straggler Survivorship-Bias Proof (`stiff_robertson` & `stiff_fhn_neuron`)",
            "",
            strag_md,
            "",
        ]
    )
