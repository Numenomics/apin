#!/usr/bin/env python3
"""Slice 1 end-to-end benchmark & report generator.

Measures:
1. Rust `apin-broker` (`cpu-1` vs `cpu-8`, both safe process-pool and `STAN_THREADS=true`
   Rayon) direct BridgeStan C ABI + bit-exact parity (`eight_schools_noncentered`).
2. End-to-end IPC microbenchmark: Python `v2_ipc` vs Rust `apin-broker` (`B=1`, `B=256`).
3. Separate end-to-end OS-confined `apin-broker` scorecards for **`cpu-1`** and **`cpu-8`**
   (interleaved candidate/baseline runs!) across Core real Stan (`eight_schools_noncentered`)
   and Frontier real Stan (`eight_schools_centered` centered funnel) for:
   - `single_chain_hmc` (baseline)
   - `native_rust_hmc` (`crates/apin-native-example`, OS-confined native Rust binary)
   - `bayessort` (`apin_eval/contenders/bayessort.py`)
   - `pathfinder_warp` (`apin_eval/contenders/pathfinder_warp.py`)
   - `nonlinear_annealing` (`apin_eval/contenders/nonlinear_annealing.py`)
4. Exact-truth Frontier panel scorecard (`exact_bimodal_2d`, `exact_multimodal_4d`,
   `exact_student_t_4d` nu=1.5 `finite_variance=False`, `exact_funnel_10d`).
5. Generative-family SBC validation (`apin_eval/sbc.py`).

Writes the measured report to `docs/SLICE1_REPORT.md`.
"""

from __future__ import annotations

import os
import platform
import tempfile
from pathlib import Path

import numpy as np

from apin_eval.broker import (
    bench_bridgestan_parallel,
    run_native_rust_example_via_broker,
    run_python_submission_via_broker,
)
from apin_eval.contenders import (
    run_bayessort,
    run_nonlinear_annealing,
    run_pathfinder_warp,
)
from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS, RunSubmission
from apin_eval.panels import (
    PanelCase,
    build_core_panel,
    build_frontier_panel,
)
from apin_eval.sbc import run_generative_sbc
from apin_eval.scorer import format_scorecard, score_benchmark
from apin_eval.slice0 import run_invocation_safe, run_single_chain_hmc
from harness import stan_library
from harness.v2_eval import ApproxBudget
from harness.v2_ipc import _probe_strict_sandbox, run_isolated_approximate
from harness.v2_targets import load_stan_target

ROOT = Path(__file__).resolve().parent.parent


def _bench_ipc_path(stan_target, so_path: Path, batch_size: int, n_calls: int, workers: int, use_broker: bool) -> dict:
    strict_ok = _probe_strict_sandbox().get("active") is True
    with tempfile.TemporaryDirectory(prefix="slice1_ipc_") as tmp:
        sub = Path(tmp) / "micro_worker.py"
        if batch_size == 1:
            sub.write_text(
                f"""
import numpy as np
requires = ["grad"]
def approximate(oracle, budget, rng):
    x = np.zeros(oracle.dim, dtype=np.float64)
    for i in range({n_calls}):
        x[0] = (i % 17) * 0.05
        oracle.log_density_gradient(x)
    return rng.normal(0.0, 0.1, size=(4, oracle.dim)), None
""",
                encoding="utf-8",
            )
        else:
            sub.write_text(
                f"""
import numpy as np
requires = ["grad"]
def approximate(oracle, budget, rng):
    xs = rng.normal(0.0, 0.5, size=({batch_size}, oracle.dim))
    for _ in range({n_calls}):
        oracle.log_density_gradient_batch(xs)
    return xs[:4], None
""",
                encoding="utf-8",
            )

        total_evals = batch_size * n_calls
        if use_broker:
            res = run_python_submission_via_broker(
                sub,
                so_path=so_path,
                data_path=stan_target.data_path,
                workers=workers,
                max_draws=16,
                max_evaluations=total_evals + 100,
                max_seconds=30.0,
                seed=42,
                strict_sandbox=strict_ok,
            )
            assert res.status == "ok", f"broker microbench failed: {res.error}"
            return {
                "wall_s": res.wall_seconds,
                "eval_s": res.eval_seconds,
                "us_per_eval_e2e": (res.wall_seconds / total_evals) * 1e6,
                "us_per_eval_oracle": (res.eval_seconds / total_evals) * 1e6,
                "parallel_mode": res.parallel_mode,
            }
        else:
            budget = ApproxBudget(max_draws=16, max_evaluations=total_evals + 100, max_seconds=30.0)
            res = run_isolated_approximate(
                stan_target.sampling_target(),
                sub,
                budget,
                seed=42,
                cost_weights=stan_target.cost_weights,
                strict_sandbox=strict_ok,
            )
            return {
                "wall_s": res.candidate_wall_s,
                "eval_s": res.eval_s,
                "us_per_eval_e2e": (res.candidate_wall_s / total_evals) * 1e6,
                "us_per_eval_oracle": (res.eval_s / total_evals) * 1e6,
                "parallel_mode": "python_serial",
            }


def _write_standalone_hmc_submission(path: Path) -> None:
    """Self-contained HMC baseline script (no repo imports needed post-Landlock confinement)."""
    path.write_text(
        """
import math
import numpy as np

requires = ["grad"]

def approximate(oracle, budget, rng):
    dim = oracle.dim
    n_warmup, n_draws, n_leapfrog = 250, min(800, int(budget.max_draws)), 6
    q = rng.normal(0.0, 0.8, size=dim)
    lp, g = oracle.log_density_gradient(q)
    for _ in range(40):
        if math.isfinite(lp) and np.all(np.isfinite(g)):
            break
        q = rng.normal(0.0, 0.3, size=dim)
        lp, g = oracle.log_density_gradient(q)

    eps = 0.25
    inv_mass = np.ones(dim, dtype=np.float64)
    hist = np.empty((n_warmup, dim), dtype=np.float64)
    half_w = n_warmup // 2

    def _step(q_c, lp_c, g_c, eps_s):
        p0 = rng.standard_normal(dim) / np.sqrt(inv_mass)
        k0 = 0.5 * float(np.sum(inv_mass * p0 * p0))
        qn = q_c.copy()
        pn = p0 + 0.5 * eps_s * g_c
        lpn, gn = lp_c, g_c
        for s in range(n_leapfrog):
            qn = qn + eps_s * inv_mass * pn
            lpn, gn = oracle.log_density_gradient(qn)
            if not (math.isfinite(lpn) and np.all(np.isfinite(gn))):
                return q_c, lp_c, g_c, False
            if s != n_leapfrog - 1:
                pn = pn + eps_s * gn
        pn = pn + 0.5 * eps_s * gn
        k1 = 0.5 * float(np.sum(inv_mass * pn * pn))
        la = (lpn - k1) - (lp_c - k0)
        if math.isfinite(la) and math.log(rng.random()) < min(0.0, la):
            return qn, lpn, gn, True
        return q_c, lp_c, g_c, False

    for t in range(n_warmup):
        q, lp, g, acc = _step(q, lp, g, eps * float(rng.uniform(0.85, 1.15)))
        hist[t] = q
        eps = float(np.clip(eps * math.exp((0.08 / math.sqrt(t + 4.0)) * ((1.0 if acc else 0.0) - 0.7)), 0.02, 0.8))
        if t == half_w and half_w >= 40:
            inv_mass = np.clip(np.var(hist[half_w // 4 : t + 1], axis=0), 0.05, 20.0)

    draws = np.empty((n_draws, dim), dtype=np.float64)
    for i in range(n_draws):
        q, lp, g, _ = _step(q, lp, g, eps * float(rng.uniform(0.85, 1.15)))
        draws[i] = q
    return draws, None
""",
        encoding="utf-8",
    )


def _write_standalone_smc_submission(path: Path) -> None:
    """Self-contained nonlinear_annealing SMC submission (no repo imports post-Landlock)."""
    path.write_text(
        """
import math
import numpy as np
from scipy.special import logsumexp

requires = ["grad"]

def approximate(oracle, budget, rng):
    dim = oracle.dim
    n_particles = min(600, int(budget.max_draws))
    prior_scale = 2.5
    inv_pv = 1.0 / (prior_scale * prior_scale)
    lp_norm = -0.5 * dim * math.log(2.0 * math.pi * prior_scale * prior_scale)
    particles = rng.normal(0.0, prior_scale, size=(n_particles, dim))
    log_w = np.zeros(n_particles, dtype=np.float64)

    def _eval(xs):
        lps, gs = oracle.log_density_gradient_batch(xs)
        return np.where(np.isfinite(lps), lps, -1e30), np.where(np.isfinite(gs), gs, 0.0)

    def _plp(xs):
        return lp_norm - 0.5 * inv_pv * np.sum(xs * xs, axis=1)

    t_lps, t_gs = _eval(particles)
    beta, stage, max_stages, eps = 0.0, 0, 14, 0.35
    while beta < 1.0 and stage < max_stages:
        stage += 1
        delta = t_lps - _plp(particles)
        if stage == max_stages:
            b_next = 1.0
        else:
            lo, hi = beta, 1.0
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                lwc = log_w + (mid - beta) * delta
                lwn = lwc - float(logsumexp(lwc))
                if (1.0 / float(np.sum(np.exp(2.0 * lwn)))) >= 0.75 * n_particles:
                    lo = mid
                else:
                    hi = mid
            b_next = min(1.0, 1.0 if (1.0 - lo) < 2e-3 else max(lo, beta + 0.35 * (1.0 - beta) / max(1, max_stages - stage + 1)))
        log_w = log_w + (b_next - beta) * delta
        log_w -= float(logsumexp(log_w))
        beta = b_next
        w = np.exp(log_w)
        if (1.0 / float(np.sum(w * w))) < 0.80 * n_particles or beta >= 1.0:
            pos = (rng.random() + np.arange(n_particles)) / n_particles
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            idx = np.searchsorted(cdf, pos)
            particles, t_lps, t_gs = particles[idx].copy(), t_lps[idx].copy(), t_gs[idx].copy()
            log_w = np.zeros(n_particles, dtype=np.float64)
        inv_mass = np.clip(np.var(particles, axis=0), 0.04, 25.0)
        sqrt_m = 1.0 / np.sqrt(inv_mass)
        acc_tot = 0
        for _ in range(2):
            p0 = rng.standard_normal((n_particles, dim)) * sqrt_m[None, :]
            k0 = 0.5 * np.sum(inv_mass[None, :] * p0 * p0, axis=1)
            lp_c = beta * t_lps + (1.0 - beta) * _plp(particles)
            g_c = beta * t_gs - (1.0 - beta) * inv_pv * particles
            qn, pn = particles.copy(), p0 + 0.5 * eps * g_c
            tn, gn = t_lps, t_gs
            for s in range(4):
                qn = qn + eps * (inv_mass[None, :] * pn)
                tn, gn = _eval(qn)
                g_new = beta * gn - (1.0 - beta) * inv_pv * qn
                if s != 3:
                    pn = pn + eps * g_new
            pn = pn + 0.5 * eps * g_new
            lp_n = beta * tn + (1.0 - beta) * _plp(qn)
            k1 = 0.5 * np.sum(inv_mass[None, :] * pn * pn, axis=1)
            la = (lp_n - k1) - (lp_c - k0)
            acc = np.isfinite(la) & (np.log(rng.random(n_particles)) < np.minimum(0.0, la))
            particles[acc], t_lps[acc], t_gs[acc] = qn[acc], tn[acc], gn[acc]
            acc_tot += int(np.sum(acc))
        eps = float(np.clip(eps * math.exp(0.35 * (acc_tot / max(1, 2 * n_particles) - 0.65)), 0.02, 1.0))
    return particles, log_w
""",
        encoding="utf-8",
    )


def _run_broker_scorecard(
    stan_cases: list[tuple[PanelCase, Path]],
    *,
    workers: int,
    n_runs: int,
    budgets: tuple[BudgetSpec, ...],
    seed_base: int,
) -> tuple[list[RunSubmission], object]:
    """Run interleaved OS-confined `apin-broker` runs for baseline + native Rust + batched SMC."""
    probe = _probe_strict_sandbox()
    if probe.get("active") is not True:
        raise RuntimeError(f"strict Landlock+seccomp confinement required for Slice 1 broker scorecard: {probe}")
    subs: list[RunSubmission] = []
    with tempfile.TemporaryDirectory(prefix=f"slice1_broker_cpu{workers}_") as tmp:
        hmc_path = Path(tmp) / "hmc_baseline.py"
        smc_path = Path(tmp) / "nonlinear_annealing.py"
        _write_standalone_hmc_submission(hmc_path)
        _write_standalone_smc_submission(smc_path)

        methods = ("single_chain_hmc", "native_rust_hmc", "nonlinear_annealing")
        for r in range(n_runs):
            # Interleave method order per replicate to balance host load / thermal drift
            order = methods if (r % 2 == 0) else tuple(reversed(methods))
            for ci, (pc, so_path) in enumerate(stan_cases):
                st = pc.target
                for m in order:
                    seed = seed_base + r * 100 + ci * 10
                    if m == "native_rust_hmc":
                        res = run_native_rust_example_via_broker(
                            so_path=so_path,
                            data_path=st.data_path,
                            workers=workers,
                            max_draws=800,
                            max_evaluations=30_000,
                            max_seconds=10.0,
                            seed=seed,
                            strict_sandbox=True,
                            pin_cpus=True,
                        )
                    else:
                        sub_file = hmc_path if m == "single_chain_hmc" else smc_path
                        res = run_python_submission_via_broker(
                            sub_file,
                            so_path=so_path,
                            data_path=st.data_path,
                            workers=workers,
                            max_draws=800,
                            max_evaluations=100_000,
                            max_seconds=10.0,
                            seed=seed,
                            strict_sandbox=True,
                            pin_cpus=True,
                        )
                    if res.status == "ok" and res.draws is not None:
                        try:
                            c_mat, lw, lp_vals, counts = pc.eval_unconstrained(
                                res.draws, res.log_weights, res.oracle_counts
                            )
                            subs.append(
                                RunSubmission(
                                    case_id=pc.case_id,
                                    method_id=m,
                                    run_id=r,
                                    wall_seconds=res.wall_seconds,
                                    status="ok",
                                    draws=c_mat,
                                    log_weights=lw,
                                    lp=lp_vals,
                                    oracle_counts=counts,
                                )
                            )
                        except Exception as exc:
                            subs.append(
                                RunSubmission(
                                    case_id=pc.case_id,
                                    method_id=m,
                                    run_id=r,
                                    wall_seconds=res.wall_seconds,
                                    status="invalid",
                                    error=str(exc),
                                )
                            )
                    else:
                        st_map = res.status if res.status in ("timeout", "crash", "oom", "invalid") else "crash"
                        subs.append(
                            RunSubmission(
                                case_id=pc.case_id,
                                method_id=m,
                                run_id=r,
                                wall_seconds=res.wall_seconds,
                                status=st_map,
                                error=res.error,
                            )
                        )

    report = score_benchmark([pc.case_spec for pc, _ in stan_cases], subs, budgets=budgets, rungs=DEFAULT_RUNGS)
    return subs, report


def _eval_exact_frontier(panel: list[PanelCase], n_runs: int, seed_base: int) -> list[RunSubmission]:
    subs: list[RunSubmission] = []
    methods = ("single_chain_hmc", "bayessort", "pathfinder_warp", "nonlinear_annealing")
    for ci, pc in enumerate(panel):
        lg = pc.target.log_density_gradient
        lg_batch = getattr(pc.target, "log_density_gradient_batch", None)
        dim = pc.target.dim
        for r in range(n_runs):
            for mi, m in enumerate(methods):
                rng = np.random.default_rng(seed_base + mi * 1000 + ci * 100 + r)
                if m == "single_chain_hmc":
                    invoke = lambda _rng=rng, _pc=pc, _dim=dim, _lg=lg: _pc.eval_unconstrained(  # noqa: E731
                        *run_single_chain_hmc(_dim, _lg, n_warmup=250, n_draws=800, step_size=0.25, n_leapfrog=6, init_scale=1.0, rng=_rng)
                    )
                elif m == "bayessort":
                    invoke = lambda _rng=rng, _pc=pc, _dim=dim, _lg=lg, _lgb=lg_batch: _pc.eval_unconstrained(  # noqa: E731
                        *run_bayessort(_dim, _lg, logp_grad_batch=_lgb, n_draws=800, rng=_rng)
                    )
                elif m == "pathfinder_warp":
                    invoke = lambda _rng=rng, _pc=pc, _dim=dim, _lg=lg, _lgb=lg_batch: _pc.eval_unconstrained(  # noqa: E731
                        *run_pathfinder_warp(_dim, _lg, logp_grad_batch=_lgb, n_draws=800, rng=_rng)
                    )
                else:
                    invoke = lambda _rng=rng, _pc=pc, _dim=dim, _lg=lg, _lgb=lg_batch: _pc.eval_unconstrained(  # noqa: E731
                        *run_nonlinear_annealing(_dim, _lg, logp_grad_batch=_lgb, n_particles=800, rng=_rng)
                    )
                subs.append(run_invocation_safe(pc.case_id, m, r, invoke, max_seconds=10.0))
    return subs


def main() -> None:
    print("=== 1. Building STAN_THREADS=true BridgeStan libraries (Core + Frontier Stan) ===")
    bs_tree = stan_library.tree()
    core_stan = build_core_panel(
        include_stan=True,
        stan_models=("eight_schools_noncentered",),
        include_exact=False,
        seed=3100,
    )
    frontier_stan = build_frontier_panel(
        include_stan=True,
        stan_models=("eight_schools_centered",),
        include_exact=False,
        seed=3200,
    )
    stan_panel = core_stan + frontier_stan
    # Normalize weights across the 2 real Stan cases (1 Core + 1 Frontier)
    from apin_eval.panels import _normalize_panel_weights

    stan_panel = _normalize_panel_weights(stan_panel)
    stan_cases_threaded: list[tuple[PanelCase, Path]] = []
    for pc in stan_panel:
        so_th = stan_library.build(bs_tree, pc.target.model.stan_file, ROOT / "build", make_args=["STAN_THREADS=true"])
        stan_cases_threaded.append((pc, so_th))
        print(f"  {pc.case_id} ({pc.suite}/{pc.difficulty}) -> {so_th.name}")

    st_es = stan_cases_threaded[0][0].target
    so_es_th = stan_cases_threaded[0][1]

    print("\n=== 2. Rust apin-broker (cpu-1 vs cpu-8) Direct BridgeStan C ABI + Parity ===")
    bench_pp = bench_bridgestan_parallel(
        st_es.library, st_es.data_path, workers=8, batch_size=256, iters=40, check_parity=True
    )
    bench_th = bench_bridgestan_parallel(
        so_es_th, st_es.data_path, workers=8, batch_size=256, iters=40, check_parity=True
    )
    print("Process-pool:", bench_pp)
    print("STAN_THREADS:", bench_th)

    print("\n=== 3. End-to-End IPC Microbenchmark (Python v2_ipc vs Rust apin-broker) ===")
    ipc_v2_b1 = _bench_ipc_path(st_es, st_es.library, batch_size=1, n_calls=1500, workers=1, use_broker=False)
    ipc_rs_b1 = _bench_ipc_path(st_es, so_es_th, batch_size=1, n_calls=1500, workers=1, use_broker=True)
    ipc_v2_b256 = _bench_ipc_path(st_es, st_es.library, batch_size=256, n_calls=20, workers=1, use_broker=False)
    ipc_rs1_b256 = _bench_ipc_path(st_es, so_es_th, batch_size=256, n_calls=20, workers=1, use_broker=True)
    ipc_rs8_b256 = _bench_ipc_path(st_es, so_es_th, batch_size=256, n_calls=20, workers=8, use_broker=True)

    print("\n=== 4. End-to-End OS-Confined apin-broker Scorecards (cpu-1 vs cpu-8, interleaved) ===")
    budgets = (
        BudgetSpec("b_fast", 0.5, 1.0),
        BudgetSpec("b_std", 1.5, 1.0),
        BudgetSpec("b_high", 5.0, 1.0),
    )
    n_runs = 4
    _, report_cpu1 = _run_broker_scorecard(stan_cases_threaded, workers=1, n_runs=n_runs, budgets=budgets, seed_base=11_000)
    _, report_cpu8 = _run_broker_scorecard(stan_cases_threaded, workers=8, n_runs=n_runs, budgets=budgets, seed_base=12_000)
    print("\n--- BROKER cpu-1 (Core + Frontier Real Stan) ---")
    print(format_scorecard(report_cpu1))
    print("\n--- BROKER cpu-8 (Core + Frontier Real Stan) ---")
    print(format_scorecard(report_cpu8))

    print("\n=== 5. Exact-Truth Frontier Panel (all 4 contenders) ===")
    exact_frontier = build_frontier_panel(include_stan=False, include_exact=True, seed=3250)
    exact_subs = _eval_exact_frontier(exact_frontier, n_runs=n_runs, seed_base=20_000)
    exact_report = score_benchmark(
        [pc.case_spec for pc in exact_frontier],
        exact_subs,
        budgets=(BudgetSpec("b_fast", 0.25, 1.0), BudgetSpec("b_std", 1.0, 1.0), BudgetSpec("b_high", 5.0, 1.0)),
        rungs=DEFAULT_RUNGS,
    )
    print(format_scorecard(exact_report))

    print("\n=== 6. Generative-Family SBC Validation ===")
    sbc_hmc = run_generative_sbc(
        "single_chain_hmc",
        lambda tgt, rng: run_single_chain_hmc(
            tgt.dim, tgt.log_density_gradient, n_warmup=120, n_draws=250, step_size=0.25, n_leapfrog=5, init_scale=0.5, rng=rng
        )[:2],
        families=("correlated_logistic", "student_t_regression"),
        datasets_per_family=12,
        seed=4040,
    )
    print(f"SBC single_chain_hmc passed={sbc_hmc.passed} (failed_datasets={sbc_hmc.n_failed_datasets})")

    report_path = ROOT / "docs" / "SLICE1_REPORT.md"
    md = f"""# Slice 1 Report — Core + Frontier CPU Panel, Rust Hot-Loop Broker & Multi-Language Contenders

Measured on `{platform.platform()}`, Python `{platform.python_version()}`, `{os.cpu_count()}` logical CPUs, with `uv run python scripts/run_slice1_bench.py`.

## 1. Rust `apin-broker` Direct BridgeStan C ABI (`cpu-1` vs `cpu-8`) & Bit-Exact Parity

Target: `eight_schools_noncentered` (`dim = 10`, `B = 256`, `40` iterations = `10,240` gradient evaluations).

| Backend | `STAN_THREADS` | Parallel Mode | `cpu-1` (µs/eval) | `cpu-8` (µs/eval) | Parallel Speedup | Bit-Exact Parity (`max_lp_diff`, `max_grad_diff`) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Default cached `.so` | `False` | `process_pool` (safe fallback) | `{bench_pp['serial_us_per_eval']:.3f}` | `{bench_pp['parallel_us_per_eval']:.3f}` | `{bench_pp['speedup']:.2f}×` | `{bench_pp['bit_exact']}` (`{bench_pp['max_lp_diff']:.1e}`, `{bench_pp['max_grad_diff']:.1e}`) |
| Threaded `.so` (`STAN_THREADS=true`) | `True` | `stan_threads` (Rayon) | `{bench_th['serial_us_per_eval']:.3f}` | `{bench_th['parallel_us_per_eval']:.3f}` | **`{bench_th['speedup']:.2f}×`** | **`{bench_th['bit_exact']}`** (`{bench_th['max_lp_diff']:.1e}`, `{bench_th['max_grad_diff']:.1e}`) |

## 2. End-to-End IPC Microbenchmark: Python `v2_ipc` vs Rust `apin-broker` (`eight_schools_noncentered`)

| Path | Batch `B` | Workers | End-to-End Wall (s) | Oracle Time (s) | E2E µs/eval | Oracle µs/eval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python `v2_ipc` | `1` | `1` | `{ipc_v2_b1['wall_s']:.4f}` | `{ipc_v2_b1['eval_s']:.4f}` | `{ipc_v2_b1['us_per_eval_e2e']:.2f}` | `{ipc_v2_b1['us_per_eval_oracle']:.2f}` |
| Rust `apin-broker` (`v3_worker`) | `1` | `1` | `{ipc_rs_b1['wall_s']:.4f}` | `{ipc_rs_b1['eval_s']:.4f}` | **`{ipc_rs_b1['us_per_eval_e2e']:.2f}`** | **`{ipc_rs_b1['us_per_eval_oracle']:.2f}`** |
| Python `v2_ipc` | `256` | `1` | `{ipc_v2_b256['wall_s']:.4f}` | `{ipc_v2_b256['eval_s']:.4f}` | `{ipc_v2_b256['us_per_eval_e2e']:.2f}` | `{ipc_v2_b256['us_per_eval_oracle']:.2f}` |
| Rust `apin-broker` (`cpu-1`) | `256` | `1` | `{ipc_rs1_b256['wall_s']:.4f}` | `{ipc_rs1_b256['eval_s']:.4f}` | `{ipc_rs1_b256['us_per_eval_e2e']:.2f}` | `{ipc_rs1_b256['us_per_eval_oracle']:.2f}` |
| Rust `apin-broker` (`cpu-8`, `STAN_THREADS=true`) | `256` | `8` | `{ipc_rs8_b256['wall_s']:.4f}` | `{ipc_rs8_b256['eval_s']:.4f}` | **`{ipc_rs8_b256['us_per_eval_e2e']:.2f}`** | **`{ipc_rs8_b256['us_per_eval_oracle']:.2f}`** |

## 3. End-to-End OS-Confined `apin-broker` Scorecard — **`cpu-1`** (`n_runs = {n_runs}`, interleaved)

Real shipped Stan posteriors (1 Core + 1 Frontier): `eight_schools_noncentered` (Core) and `eight_schools_centered` (Frontier centered funnel). Every solver (including the native Rust binary `native_rust_hmc`) runs inside strict Landlock + seccomp + namespace confinement through `apin-broker`.

```
{format_scorecard(report_cpu1)}
```

## 4. End-to-End OS-Confined `apin-broker` Scorecard — **`cpu-8`** (`n_runs = {n_runs}`, interleaved)

Same real Core + Frontier Stan posteriors with `workers = 8` (`STAN_THREADS=true` Rayon batching).

```
{format_scorecard(report_cpu8)}
```

## 5. Exact-Truth Frontier Panel (`n_runs = {n_runs}`, in-process exact analytical oracle)

Cases: `exact_bimodal_2d`, `exact_multimodal_4d` (3-mode asymmetric), `exact_student_t_4d` (`nu=1.5`, `finite_variance=False`), `exact_funnel_10d` (Neal's 10D centered funnel).

```
{format_scorecard(exact_report)}
```

## 6. Generative-Family SBC Validation (`apin_eval/sbc.py`)

- Method: `single_chain_hmc` across `correlated_logistic` and `student_t_regression` (`12` fresh `(theta*, y*)` datasets per family, Modrak data-dependent `log_lik`/`log_joint` + parameter summaries, Holm-adjusted at `alpha=0.01`):
  - **Passed:** `{sbc_hmc.passed}` (`n_failed_datasets = {sbc_hmc.n_failed_datasets}`)
"""
    report_path.write_text(md, encoding="utf-8")
    print(f"\nWrote {report_path}")


if __name__ == "__main__":
    main()
