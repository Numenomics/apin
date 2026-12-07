#!/usr/bin/env python3
"""Slice 2 `gpu-T4` (16 GB Default) evaluation runner: local-smoke & ephemeral Colab T4.

Implements V3_SPEC Section 4.2:
- `--mode local-smoke`: Home CPU smoke/sanity check (zero Colab credits; never rejects
  GPU methods on CPU wall time). Spawns cold-cache subprocesses in balanced A/B order
  and scores externally on the host.
- `--mode colab-t4`: Executes paired white-box JAX benchmarks on a fresh ephemeral
  Colab T4 VM via `colab run --gpu T4`, enforcing:
  - Separate untimed FP64-diff validation pass per (target, precision); failed or
    missing validation withholds scores (`status="invalid"`).
  - Cold-cache subprocess timing (private, initially empty JAX/XLA & CUDA caches).
  - Balanced A/B ordering + `--session-index` counterbalancing across sessions.
  - All three precision modes (`fp32`, `mixed_fp32_fp64`, `fp64`).
  - Remote-only `nvidia-smi` + worker CUDA device verification (never falls back to
    host `nvidia-smi`; missing T4 or CPU worker -> `infra_miss`).
  - Per-invocation `TimeoutExpired` handling and full-dtype draw transfer.

Usage:
    uv run python scripts/run_slice2_gpu.py --mode local-smoke
    uv run python scripts/run_slice2_gpu.py --mode colab-t4 --out /tmp/slice2_t4.json
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS
from apin_eval.gpu_t4 import (
    GPUWorkerResult,
    balanced_ab_schedule,
    classify_gpu_run_outcome,
    collect_gpu_telemetry,
    run_cold_subprocess,
    validate_fp64_diffs,
    worker_result_to_submission,
)
from apin_eval.gpu_targets import (
    GPUHighDBimodalTarget,
    GPUHierarchicalRegressionTarget,
    GPULogisticRegressionTarget,
    GPUTarget,
    build_gpu_t4_targets,
)
from apin_eval.scorer import format_scorecard, score_benchmark

RESULT_BEGIN = "===APIN_SLICE2_RESULT_BEGIN==="
RESULT_END = "===APIN_SLICE2_RESULT_END==="

GPU_T4_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=15.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=30.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=60.0, weight=1.0),
)

LOCAL_SMOKE_BUDGETS: tuple[BudgetSpec, ...] = (
    BudgetSpec(name="b_fast", max_seconds=2.0, weight=1.0),
    BudgetSpec(name="b_std", max_seconds=5.0, weight=1.0),
    BudgetSpec(name="b_high", max_seconds=15.0, weight=1.0),
)


# ---------------------------------------------------------------------------
# Local CPU smoke worker (pure NumPy/SciPy, zero JAX/Colab dependency)
# ---------------------------------------------------------------------------

_LOCAL_WORKER_CODE = textwrap.dedent(
    """
    import json, math, sys, time
    from pathlib import Path
    import numpy as np

    sys.path.insert(0, sys.argv[1])
    req = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_path = Path(sys.argv[3])

    from apin_eval.gpu_targets import build_gpu_t4_targets

    targets = {t.case_id: t for t in build_gpu_t4_targets(scale=req["scale"])}
    target = targets[req["case_id"]]
    rng = np.random.default_rng(int(req["seed"]))
    dim = target.dim
    method = req["method_id"]
    dtype_str = req.get("dtype", "float64")
    dt = np.float32 if dtype_str == "float32" else np.float64

    if req.get("probes_only", False):
        probes = []
        for pair in target.probe_pairs():
            xa = np.asarray(pair.x_a, dtype=dt).astype(np.float64)
            xb = np.asarray(pair.x_b, dtype=dt).astype(np.float64)
            lp_a, g_a = target.log_density_gradient(xa)
            lp_b = target.log_density(xb)
            probes.append({
                "label": pair.label,
                "lp_a": float(np.asarray(lp_a, dtype=dt)),
                "lp_b": float(np.asarray(lp_b, dtype=dt)),
                "grad_a": np.asarray(g_a, dtype=dt).astype(float).tolist(),
            })
        print(json.dumps({"effective_dtype": dtype_str, "accumulation_dtype": dtype_str, "probes": probes}))
        raise SystemExit(0)

    t0 = time.perf_counter()

    def run_hmc_chains(n_chains, n_warmup, n_draws, step_size, n_leapfrog, init_scale):
        q = rng.normal(0.0, init_scale, size=(n_chains, dim))
        if hasattr(target, "laplace_reference"):
            mu, _ = target.laplace_reference()
            q = mu[None, :] + rng.normal(0.0, init_scale * 0.2, size=(n_chains, dim))
        draws = []
        eps = float(step_size)
        for it in range(n_warmup + n_draws):
            for c in range(n_chains):
                qc = q[c].copy()
                p = rng.standard_normal(dim)
                lp0, g0 = target.log_density_gradient(qc)
                h0 = -lp0 + 0.5 * float(np.dot(p, p))
                q_new = qc.copy()
                p_new = p + 0.5 * eps * g0
                valid = True
                for lf in range(n_leapfrog):
                    q_new = q_new + eps * p_new
                    lp_new, g_new = target.log_density_gradient(q_new)
                    if not (math.isfinite(lp_new) and np.all(np.isfinite(g_new))):
                        valid = False
                        break
                    if lf != n_leapfrog - 1:
                        p_new = p_new + eps * g_new
                if valid:
                    p_new = p_new + 0.5 * eps * g_new
                    h1 = -lp_new + 0.5 * float(np.dot(p_new, p_new))
                    if math.isfinite(h1) and math.log(max(rng.random(), 1e-300)) < (h0 - h1):
                        q[c] = q_new
            if it >= n_warmup:
                draws.append(q.copy())
        return np.concatenate(draws, axis=0)

    if method == "hmc_baseline":
        draws = run_hmc_chains(n_chains=1, n_warmup=15, n_draws=40, step_size=0.08, n_leapfrog=4, init_scale=1.0)
    else:
        draws = run_hmc_chains(n_chains=4, n_warmup=15, n_draws=30, step_size=0.10, n_leapfrog=4, init_scale=2.0)

    worker_s = time.perf_counter() - t0
    np.savez_compressed(out_path, draws=draws.astype(np.float64))
    print(json.dumps({
        "worker_seconds": worker_s,
        "effective_dtype": dtype_str,
        "accumulation_dtype": dtype_str,
    }))
    """
).strip()


def run_local_smoke(*, scale: str = "smoke", n_pairs: int = 2) -> dict[str, Any]:
    """Run local CPU smoke benchmark with untimed FP64 validation, cold caches, and host scoring."""
    targets = build_gpu_t4_targets(scale=scale)  # type: ignore[arg-type]
    telemetry = collect_gpu_telemetry()
    schedule = balanced_ab_schedule(
        n_pairs=n_pairs,
        baseline_id="hmc_baseline",
        candidate_id="parallel_hmc_contender",
    )

    with tempfile.TemporaryDirectory(prefix="apin_slice2_smoke_") as tmp:
        tmp_dir = Path(tmp)
        worker_py = tmp_dir / "worker.py"
        worker_py.write_text(_LOCAL_WORKER_CODE, encoding="utf-8")

        results: list[GPUWorkerResult] = []
        fp64_reports: list[dict[str, Any]] = []
        valid_keys: dict[tuple[str, str], bool] = {}

        # Separate untimed validation pass before timed A/B runs (Rule 1 + Rule 2).
        for target in targets:
            for dt_str, prec_mode in (("float64", "fp64"), ("float32", "fp32")):
                req_path = tmp_dir / f"probe_{target.case_id}_{prec_mode}.json"
                npz_path = tmp_dir / f"probe_{target.case_id}_{prec_mode}.npz"
                req_path.write_text(
                    json.dumps(
                        {
                            "scale": scale,
                            "case_id": target.case_id,
                            "method_id": "probe",
                            "seed": 0,
                            "dtype": dt_str,
                            "probes_only": True,
                        }
                    ),
                    encoding="utf-8",
                )
                sub = run_cold_subprocess(
                    [sys.executable, str(worker_py), str(ROOT), str(req_path), str(npz_path)],
                    timeout_s=60.0,
                    extra_env={"JAX_PLATFORMS": "cpu"},
                )
                passed = False
                if sub.returncode == 0 and sub.stdout.strip():
                    meta = json.loads(sub.stdout.strip().splitlines()[-1])
                    rep = validate_fp64_diffs(
                        target,
                        meta["probes"],
                        precision_mode=prec_mode,
                        effective_dtype=dt_str,
                        accumulation_dtype=dt_str,
                    )
                    passed = rep.passed
                    fp64_reports.append(
                        {
                            "case_id": rep.case_id,
                            "precision_mode": rep.precision_mode,
                            "passed": rep.passed,
                            "max_abs_lp_diff_err": rep.max_abs_lp_diff_err,
                            "max_rel_lp_diff_err": rep.max_rel_lp_diff_err,
                            "max_rel_grad_err": rep.max_rel_grad_err,
                        }
                    )
                valid_keys[(target.case_id, prec_mode)] = passed

        for target in targets:
            for slot in schedule:
                prec_mode = "fp32" if slot.role == "candidate" else "fp64"
                dt_str = "float32" if prec_mode == "fp32" else "float64"
                req_path = tmp_dir / f"req_{target.case_id}_{slot.pair_index}_{slot.method_id}.json"
                npz_path = tmp_dir / f"out_{target.case_id}_{slot.pair_index}_{slot.method_id}.npz"
                req_path.write_text(
                    json.dumps(
                        {
                            "scale": scale,
                            "case_id": target.case_id,
                            "method_id": slot.method_id,
                            "seed": slot.seed,
                            "dtype": dt_str,
                        }
                    ),
                    encoding="utf-8",
                )
                sub = run_cold_subprocess(
                    [sys.executable, str(worker_py), str(ROOT), str(req_path), str(npz_path)],
                    timeout_s=60.0,
                    extra_env={"JAX_PLATFORMS": "cpu"},
                )
                outcome, err = classify_gpu_run_outcome(
                    telemetry=telemetry,
                    returncode=sub.returncode,
                    stderr=sub.stderr,
                    timed_out=sub.timed_out,
                    require_t4=False,
                )
                if outcome == "ok" and not valid_keys.get((target.case_id, prec_mode), False):
                    outcome = "invalid"
                    err = f"FP64 diff validation missing or failed for ({target.case_id}, {prec_mode})"

                draws = None
                worker_s = None
                if outcome == "ok" and npz_path.is_file():
                    meta = json.loads(sub.stdout.strip().splitlines()[-1])
                    worker_s = float(meta["worker_seconds"])
                    draws = np.load(npz_path)["draws"]

                results.append(
                    GPUWorkerResult(
                        case_id=target.case_id,
                        method_id=slot.method_id,
                        run_id=slot.pair_index,
                        pair_index=slot.pair_index,
                        pair_order_label=slot.pair_order_label,
                        precision_mode=prec_mode,
                        effective_dtype=dt_str,
                        accumulation_dtype=dt_str,
                        parent_wall_seconds=sub.wall_seconds,
                        worker_compile_and_run_seconds=worker_s,
                        outcome=outcome,
                        telemetry=telemetry,
                        draws=draws,
                        error=err,
                    )
                )

    cases = tuple(t.build_case_spec(weight=1.0 / len(targets)) for t in targets)
    submissions = [s for r in results if (s := worker_result_to_submission(r)) is not None]
    report = score_benchmark(cases, submissions, budgets=LOCAL_SMOKE_BUDGETS, rungs=DEFAULT_RUNGS)
    print("NOTE: local-smoke CPU check (zero Colab credits; never rejects GPU methods on CPU wall time).")
    print(format_scorecard(report))
    return {
        "mode": "local-smoke",
        "scale": scale,
        "fp64_validations": fp64_reports,
        "n_runs": len(results),
        "methods": list(report.methods),
        "scores": {f"{m}|{b}|{r}": v for (m, b, r), v in report.scores.items()},
    }


# ---------------------------------------------------------------------------
# Ephemeral Colab T4 remote runner (self-contained single-file script)
# ---------------------------------------------------------------------------


def build_colab_t4_worker_script(
    *,
    target_specs: list[dict[str, Any]],
    probes_by_case: dict[str, list[dict[str, Any]]],
    precisions: Sequence[str] = ("fp32", "mixed_fp32_fp64", "fp64"),
    n_pairs: int = 2,
    session_index: int = 0,
    child_timeout_s: int = 180,
) -> str:
    """Build a self-contained single-file Python script for `colab run --gpu T4`.

    - Receives ONLY target definitions, probe coordinates, and schedule — NEVER
      references, latent truths, verifier seeds, or scores.
    - Runs FP64 diff probes in a separate untimed pass before timed A/B runs.
    - Every timed invocation spawns a fresh subprocess with private, initially empty
      JAX/XLA and CUDA caches, catching `TimeoutExpired` per invocation.
    - Transfers complete draw arrays in their original dtype (no stride subsampling).
    - Counterbalances pair-0 ordering and shifts seeds by `session_index`.
    """
    payload_json = json.dumps(
        {
            "targets": target_specs,
            "probes": probes_by_case,
            "precisions": list(precisions),
            "n_pairs": int(n_pairs),
            "session_index": int(session_index),
            "child_timeout_s": int(child_timeout_s),
        }
    )

    child_code = textwrap.dedent(
        """
        import json, math, os, sys, time
        from pathlib import Path
        import numpy as np

        req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        out_npz = Path(sys.argv[2])
        precision = req["precision"]  # "fp32", "mixed_fp32_fp64", or "fp64"
        use_x64 = precision in ("fp64", "mixed_fp32_fp64")

        import jax
        if use_x64:
            jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        dt = jnp.float64 if precision == "fp64" else jnp.float32
        acc_dt = jnp.float64 if precision in ("fp64", "mixed_fp32_fp64") else jnp.float32
        eff_dt_name = "float64" if precision == "fp64" else "float32"
        acc_dt_name = "float64" if precision in ("fp64", "mixed_fp32_fp64") else "float32"
        t_start = time.perf_counter()

        spec = req["target"]
        kind = spec["kind"]
        rng_data = np.random.default_rng(int(spec["seed"]))

        if kind == "gpu_blr":
            n_obs, dim, rho, prior_sd = int(spec["n_obs"]), int(spec["dim"]), float(spec["rho"]), float(spec["prior_sd"])
            idx = np.arange(dim)
            corr = rho ** np.abs(idx[:, None] - idx[None, :])
            chol = np.linalg.cholesky(corr)
            X_np = (rng_data.standard_normal((n_obs, dim)) @ chol.T) / math.sqrt(dim)
            beta_true = rng_data.normal(0.0, 0.8, size=dim)
            probs = 1.0 / (1.0 + np.exp(-np.clip(X_np @ beta_true, -40.0, 40.0)))
            y_np = (rng_data.random(n_obs) < probs).astype(np.float64)
            X_j = jnp.asarray(X_np, dtype=dt)
            y_j = jnp.asarray(y_np, dtype=dt)
            inv_var = jnp.asarray(1.0 / (prior_sd ** 2), dtype=acc_dt)

            def log_density(theta):
                b = jnp.asarray(theta, dtype=dt)
                eta = jnp.matmul(X_j, b)
                terms = y_j * eta - jnp.logaddexp(jnp.zeros_like(eta), eta)
                ll = jnp.sum(terms, dtype=acc_dt)
                lp = -0.5 * jnp.sum(jnp.asarray(b, dtype=acc_dt) ** 2, dtype=acc_dt) * inv_var
                return ll + lp

        elif kind == "gpu_hier":
            n_groups, n_obs, n_feat = int(spec["n_groups"]), int(spec["n_obs"]), int(spec["n_features"])
            dim = 3 + n_feat + n_groups
            g_np = rng_data.integers(0, n_groups, size=n_obs, dtype=np.int32)
            X_np = rng_data.standard_normal((n_obs, n_feat))
            beta_true = np.linspace(-0.6, 0.8, n_feat)
            z_true = rng_data.standard_normal(n_groups)
            alpha_true = 0.4 + 0.65 * z_true
            y_np = alpha_true[g_np] + X_np @ beta_true + 1.1 * rng_data.standard_normal(n_obs)
            X_j = jnp.asarray(X_np, dtype=dt)
            y_j = jnp.asarray(y_np, dtype=dt)
            g_j = jnp.asarray(g_np, dtype=jnp.int32)
            n_obs_j = jnp.asarray(float(n_obs), dtype=acc_dt)

            def log_density(theta):
                t = jnp.asarray(theta, dtype=dt)
                mu0, log_tau, log_sigma = t[0], t[1], t[2]
                beta = t[3 : 3 + n_feat]
                z = t[3 + n_feat :]
                tau = jnp.exp(log_tau)
                inv_s2 = jnp.exp(-2.0 * log_sigma)
                alpha = mu0 + tau * z
                resid = y_j - (alpha[g_j] + jnp.matmul(X_j, beta))
                rss = jnp.sum(jnp.asarray(resid, dtype=acc_dt) ** 2, dtype=acc_dt)
                ll = -n_obs_j * jnp.asarray(log_sigma, dtype=acc_dt) - 0.5 * jnp.asarray(inv_s2, dtype=acc_dt) * rss
                lp = (
                    -0.5 * (jnp.asarray(mu0, dtype=acc_dt) / 2.0) ** 2
                    - 0.5 * ((jnp.asarray(log_tau, dtype=acc_dt) + 0.5) / 0.7) ** 2
                    - 0.5 * (jnp.asarray(log_sigma, dtype=acc_dt) / 0.7) ** 2
                    - 0.5 * jnp.sum(jnp.asarray(beta, dtype=acc_dt) ** 2, dtype=acc_dt) / (1.5 ** 2)
                    - 0.5 * jnp.sum(jnp.asarray(z, dtype=acc_dt) ** 2, dtype=acc_dt)
                )
                return ll + lp

        elif kind == "gpu_highd_bimodal":
            dim, rho, mode_shift = int(spec["dim"]), float(spec["rho"]), float(spec["mode_shift"])
            idx = np.arange(dim)
            cov = rho ** np.abs(idx[:, None] - idx[None, :])
            prec_np = np.linalg.inv(cov)
            sign, logdet = np.linalg.slogdet(cov)
            log_norm = -0.5 * (dim * math.log(2.0 * math.pi) + float(logdet))
            center = np.zeros(dim, dtype=np.float64)
            k = min(4, dim)
            center[:k] = mode_shift / math.sqrt(k)
            prec_j = jnp.asarray(prec_np, dtype=dt)
            c0 = jnp.asarray(-center, dtype=dt)
            c1 = jnp.asarray(center, dtype=dt)
            ln_j = jnp.asarray(log_norm, dtype=acc_dt)
            log2_j = jnp.asarray(math.log(2.0), dtype=acc_dt)

            def log_density(theta):
                x = jnp.asarray(theta, dtype=dt)
                d0 = x - c0
                d1 = x - c1
                q0 = jnp.sum(jnp.asarray(d0, dtype=acc_dt) * jnp.asarray(jnp.matmul(prec_j, d0), dtype=acc_dt), dtype=acc_dt)
                q1 = jnp.sum(jnp.asarray(d1, dtype=acc_dt) * jnp.asarray(jnp.matmul(prec_j, d1), dtype=acc_dt), dtype=acc_dt)
                lp0 = ln_j - 0.5 * q0
                lp1 = ln_j - 0.5 * q1
                return jnp.logaddexp(lp0, lp1) - log2_j
        else:
            raise ValueError(f"unsupported kind: {kind}")

        # Untimed FP64-diff probe pass.
        if req.get("probes_only", False):
            val_and_grad = jax.jit(jax.value_and_grad(log_density))
            probe_evals = []
            for p in req["probes"]:
                xa = jnp.asarray(p["x_a"], dtype=dt)
                xb = jnp.asarray(p["x_b"], dtype=dt)
                lp_a, g_a = val_and_grad(xa)
                lp_b, _ = val_and_grad(xb)
                jax.block_until_ready((lp_a, g_a, lp_b))
                probe_evals.append({
                    "label": p["label"],
                    "lp_a": float(np.asarray(lp_a)),
                    "lp_b": float(np.asarray(lp_b)),
                    "grad_a": np.asarray(g_a, dtype=np.float64).tolist(),
                })
            print(json.dumps({
                "effective_dtype": eff_dt_name,
                "accumulation_dtype": acc_dt_name,
                "devices": [str(d) for d in jax.devices()],
                "jax_version": jax.__version__,
                "probe_evals": probe_evals,
            }))
            raise SystemExit(0)

        method = req["method_id"]
        seed = int(req["seed"])
        key = jax.random.PRNGKey(seed)
        baseline_impl = "jax_hmc"

        if kind == "gpu_blr":
            step_size, n_leapfrog, init_scale = 0.045, 8, 0.1
        elif kind == "gpu_hier":
            step_size, n_leapfrog, init_scale = 0.015, 8, 0.1
        else:
            step_size, n_leapfrog, init_scale = 0.25, 8, 2.5

        def hmc_step_fn(eps_val, n_lf):
            eps = jnp.asarray(eps_val, dtype=dt)
            def one_chain(q, k):
                k_p, k_u = jax.random.split(k)
                p0 = jax.random.normal(k_p, shape=(dim,), dtype=dt)
                lp0, g0 = jax.value_and_grad(log_density)(q)
                h0 = -jnp.asarray(lp0, dtype=acc_dt) + 0.5 * jnp.sum(jnp.asarray(p0, dtype=acc_dt) ** 2, dtype=acc_dt)

                def lf_body(_, state):
                    qi, pi, gi = state
                    pi = pi + 0.5 * eps * jnp.asarray(gi, dtype=dt)
                    qi = qi + eps * pi
                    _, gi_new = jax.value_and_grad(log_density)(qi)
                    pi = pi + 0.5 * eps * jnp.asarray(gi_new, dtype=dt)
                    return (qi, pi, gi_new)

                q1, p1, _ = jax.lax.fori_loop(0, n_lf, lf_body, (q, p0, g0))
                lp1 = log_density(q1)
                h1 = -jnp.asarray(lp1, dtype=acc_dt) + 0.5 * jnp.sum(jnp.asarray(p1, dtype=acc_dt) ** 2, dtype=acc_dt)
                log_acc = h0 - h1
                accept = jnp.isfinite(log_acc) & (jnp.log(jnp.maximum(jax.random.uniform(k_u, dtype=acc_dt), 1e-30)) < log_acc)
                return jnp.where(accept, q1, q), accept
            return one_chain

        if method == "jax_hmc_baseline":
            n_chains, n_warmup, n_samples = 2, 150, 512
            k_init, k_run = jax.random.split(key)
            if kind == "gpu_highd_bimodal":
                q0 = jnp.broadcast_to(c0[None, :], (n_chains, dim)) + 0.5 * jax.random.normal(k_init, (n_chains, dim), dtype=dt)
            else:
                q0 = init_scale * jax.random.normal(k_init, (n_chains, dim), dtype=dt)

            # Use BlackJAX HMC when installed in the remote environment; otherwise pure-JAX HMC.
            try:
                import blackjax
                baseline_impl = f"blackjax.hmc:{blackjax.__version__}"
                inv_mass = jnp.ones((dim,), dtype=dt)
                kernel = blackjax.hmc(log_density, step_size=step_size, inverse_mass_matrix=inv_mass, num_integration_steps=n_leapfrog)
                init_v = jax.vmap(kernel.init)
                step_v = jax.vmap(kernel.step)

                @jax.jit
                def run_bj(q_init, k0):
                    states = init_v(q_init)
                    def body(carry, _):
                        st, k = carry
                        k, sub = jax.random.split(k)
                        ks = jax.random.split(sub, n_chains)
                        st, info = step_v(ks, st)
                        return (st, k), (st.position, info.is_accepted)
                    _, (qs, accs) = jax.lax.scan(body, (states, k0), None, length=n_warmup + n_samples)
                    return qs[n_warmup:], jnp.mean(accs[n_warmup:])

                draws_dev, acc_rate = run_bj(q0, k_run)
            except ImportError:
                vstep = jax.vmap(hmc_step_fn(step_size, n_leapfrog), in_axes=(0, 0))

                @jax.jit
                def run_baseline(q_init, k0):
                    def body(carry, _):
                        q, k = carry
                        k, sub = jax.random.split(k)
                        ks = jax.random.split(sub, n_chains)
                        q_next, acc = vstep(q, ks)
                        return (q_next, k), (q_next, acc)
                    _, (qs, accs) = jax.lax.scan(body, (q_init, k0), None, length=n_warmup + n_samples)
                    return qs[n_warmup:], jnp.mean(accs[n_warmup:])

                draws_dev, acc_rate = run_baseline(q0, k_run)

            jax.block_until_ready((draws_dev, acc_rate))
            # jax.lax.scan returns (n_samples, n_chains, dim); preserve (n_chains, n_samples, dim)
            chains_host = np.transpose(np.asarray(draws_dev), (1, 0, 2))
            draws_host = chains_host.reshape(-1, dim)

        elif method == "jax_parallel_hmc_contender":
            n_chains, n_warmup, n_samples = 128, 60, 16
            vstep = jax.vmap(hmc_step_fn(step_size * 1.1, n_leapfrog), in_axes=(0, 0))

            @jax.jit
            def run_parallel(q_init, k0):
                def body(carry, _):
                    q, k = carry
                    k, sub = jax.random.split(k)
                    ks = jax.random.split(sub, n_chains)
                    q_next, acc = vstep(q, ks)
                    return (q_next, k), (q_next, acc)
                _, (qs, accs) = jax.lax.scan(body, (q_init, k0), None, length=n_warmup + n_samples)
                return qs[n_warmup:], jnp.mean(accs[n_warmup:])

            k_init, k_run = jax.random.split(key)
            q0 = init_scale * jax.random.normal(k_init, (n_chains, dim), dtype=dt)
            draws_dev, acc_rate = run_parallel(q0, k_run)
            jax.block_until_ready((draws_dev, acc_rate))
            chains_host = np.transpose(np.asarray(draws_dev), (1, 0, 2))
            draws_host = chains_host.reshape(-1, dim)
        else:
            raise ValueError(f"unknown method: {method}")

        worker_s = time.perf_counter() - t_start
        # Transfer complete 3D chain array (n_chains, n_samples, dim) preserving chain identity & dtype.
        np.savez_compressed(out_npz, draws=draws_host, chains=chains_host)
        print(json.dumps({
            "worker_seconds": worker_s,
            "accept_rate": float(np.asarray(acc_rate)),
            "effective_dtype": eff_dt_name,
            "accumulation_dtype": acc_dt_name,
            "draws_dtype": str(draws_host.dtype),
            "baseline_impl": baseline_impl,
            "devices": [str(d) for d in jax.devices()],
            "jax_version": jax.__version__,
        }))
        """
    ).strip()

    remote_driver = textwrap.dedent(
        f"""
        import base64, gzip, json, os, platform, shutil, subprocess, sys, tempfile, time
        from pathlib import Path
        import numpy as np

        CONFIG = json.loads({payload_json!r})
        CHILD_CODE = {child_code!r}

        def get_nvidia_smi():
            if not shutil.which("nvidia-smi"):
                return None
            p = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,clocks.current.sm,clocks_throttle_reasons.active,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=15, check=False,
            )
            return p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else None

        smi_before = get_nvidia_smi()
        print(f"[T4] nvidia-smi before: {{smi_before}}", flush=True)

        tmp_root = Path(tempfile.mkdtemp(prefix="apin_t4_run_"))
        child_py = tmp_root / "child_worker.py"
        child_py.write_text(CHILD_CODE, encoding="utf-8")

        def run_cold_child(req_dict, out_npz, timeout_s):
            req_file = tmp_root / f"req_{{time.monotonic_ns()}}.json"
            req_file.write_text(json.dumps(req_dict), encoding="utf-8")
            cache_dir = Path(tempfile.mkdtemp(prefix="apin_cold_"))
            jax_c = cache_dir / "jax"
            cuda_c = cache_dir / "cuda"
            jax_c.mkdir()
            cuda_c.mkdir()
            env = dict(os.environ)
            env["JAX_COMPILATION_CACHE_DIR"] = str(jax_c)
            env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
            env["CUDA_CACHE_DISABLE"] = "0"
            env["CUDA_CACHE_PATH"] = str(cuda_c)
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, str(child_py), str(req_file), str(out_npz)],
                    env=env, capture_output=True, text=True, timeout=timeout_s, check=False,
                )
                return proc.returncode, time.perf_counter() - t0, False, proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return None, time.perf_counter() - t0, True, out, err
            finally:
                shutil.rmtree(cache_dir, ignore_errors=True)

        n_pairs = int(CONFIG["n_pairs"])
        session_idx = int(CONFIG["session_index"])
        child_timeout = int(CONFIG["child_timeout_s"])
        precisions = list(CONFIG["precisions"])

        # Phase 1: Untimed FP64-diff validation probes for every (target, precision).
        probe_records = []
        for target in CONFIG["targets"]:
            cid = target["case_id"]
            for prec in precisions:
                out_npz = tmp_root / f"probe_{{cid}}_{{prec}}.npz"
                print(f"[T4] probe {{cid}} | {{prec}} ...", flush=True)
                rc, wall_s, timed_out, out, err = run_cold_child(
                    {{"target": target, "precision": prec, "probes_only": True, "probes": CONFIG["probes"].get(cid, [])}},
                    out_npz,
                    child_timeout,
                )
                meta = json.loads([ln for ln in out.strip().splitlines() if ln.strip()][-1]) if (rc == 0 and out.strip()) else {{}}
                probe_records.append({{
                    "case_id": cid,
                    "precision": prec,
                    "returncode": rc,
                    "timed_out": timed_out,
                    "effective_dtype": meta.get("effective_dtype", prec),
                    "accumulation_dtype": meta.get("accumulation_dtype", prec),
                    "devices": meta.get("devices", []),
                    "jax_version": meta.get("jax_version"),
                    "probe_evals": meta.get("probe_evals", []),
                    "stderr_tail": err[-500:] if err else "",
                }})

        # Phase 2: Timed cold-cache balanced A/B pairs (counterbalanced across session_index).
        run_plan = []
        for target in CONFIG["targets"]:
            for prec in precisions:
                for pair in range(n_pairs):
                    if (pair + session_idx) % 2 == 0:
                        order = [("jax_hmc_baseline", "baseline_first"), ("jax_parallel_hmc_contender", "baseline_first")]
                    else:
                        order = [("jax_parallel_hmc_contender", "candidate_first"), ("jax_hmc_baseline", "candidate_first")]
                    for ord_idx, (mid, label) in enumerate(order):
                        run_plan.append((target, prec, pair, ord_idx, label, mid))

        records = []
        for step_i, (target, prec, pair, ord_idx, label, mid) in enumerate(run_plan):
            cid = target["case_id"]
            out_npz = tmp_root / f"out_{{step_i}}.npz"
            seed = 202604 + 1000 * session_idx + pair
            print(f"[T4] ({{step_i+1}}/{{len(run_plan)}}) {{cid}} | {{prec}} | pair={{pair}} ({{label}}) | {{mid}} ...", flush=True)
            rc, parent_wall, timed_out, out, err = run_cold_child(
                {{"target": target, "precision": prec, "method_id": mid, "seed": seed}},
                out_npz,
                child_timeout,
            )

            draws_b64 = None
            draws_shape = None
            draws_dtype = None
            chains_shape = None
            meta = {{}}
            if rc == 0 and not timed_out and out_npz.is_file():
                lines = [ln for ln in out.strip().splitlines() if ln.strip()]
                meta = json.loads(lines[-1])
                npz_data = np.load(out_npz)
                if "chains" in npz_data:
                    chains_arr = npz_data["chains"]
                    draws_b64 = base64.b64encode(chains_arr.tobytes()).decode("ascii")
                    chains_shape = list(chains_arr.shape)
                    draws_shape = [int(chains_arr.shape[0] * chains_arr.shape[1]), int(chains_arr.shape[2])]
                    draws_dtype = str(chains_arr.dtype)
                else:
                    draws_arr = npz_data["draws"]
                    draws_b64 = base64.b64encode(draws_arr.tobytes()).decode("ascii")
                    draws_shape = list(draws_arr.shape)
                    draws_dtype = str(draws_arr.dtype)
            else:
                print(f"[T4] WARN rc={{rc}} timed_out={{timed_out}} stderr={{err[-300:]}}", flush=True)

            records.append({{
                "case_id": cid,
                "precision": prec,
                "method_id": mid,
                "pair_index": pair,
                "pair_order_label": label,
                "parent_wall_seconds": parent_wall,
                "worker_seconds": meta.get("worker_seconds"),
                "accept_rate": meta.get("accept_rate"),
                "effective_dtype": meta.get("effective_dtype", prec),
                "accumulation_dtype": meta.get("accumulation_dtype", prec),
                "baseline_impl": meta.get("baseline_impl"),
                "jax_version": meta.get("jax_version"),
                "devices": meta.get("devices", []),
                "returncode": rc,
                "timed_out": timed_out,
                "stderr_tail": err[-500:] if err else "",
                "draws_b64": draws_b64,
                "draws_shape": draws_shape,
                "chains_shape": chains_shape,
                "draws_dtype": draws_dtype,
            }})

        smi_after = get_nvidia_smi()
        shutil.rmtree(tmp_root, ignore_errors=True)

        bundle = {{
            "nvidia_smi_before": smi_before,
            "nvidia_smi_after": smi_after,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "session_index": session_idx,
            "probe_records": probe_records,
            "records": records,
        }}
        blob = base64.b64encode(gzip.compress(json.dumps(bundle).encode("utf-8"))).decode("ascii")
        print("{RESULT_BEGIN}", flush=True)
        print(blob, flush=True)
        print("{RESULT_END}", flush=True)
        """
    ).strip()
    return remote_driver


def score_colab_bundle(
    bundle: Mapping[str, Any],
    targets: Sequence[GPUTarget],
    *,
    budgets: Sequence[BudgetSpec] = GPU_T4_BUDGETS,
) -> dict[str, Any]:
    """Validate and score a remote Colab bundle strictly on the trusted host.

    - Never falls back to local `nvidia-smi` (`allow_local_fallback=False`).
    - Requires every scored worker to confirm CUDA/GPU execution on a T4.
    - Withholds scores (`status="invalid"`) if FP64 diff validation for `(case_id, precision)`
      is missing or failed.
    - Passes child `timed_out` through as `status="timeout"` (score 0).
    """
    target_by_id = {t.case_id: t for t in targets}
    telemetry = collect_gpu_telemetry(
        nvidia_smi_output=bundle.get("nvidia_smi_before"),
        allow_local_fallback=False,
    )

    # Validate separate untimed probe records first.
    fp64_reports: list[dict[str, Any]] = []
    validation_passed: dict[tuple[str, str], bool] = {}
    remote_jax_version: str | None = None

    for prec_rec in bundle.get("probe_records", ()):
        cid = prec_rec["case_id"]
        prec = prec_rec["precision"]
        if prec_rec.get("jax_version") and remote_jax_version is None:
            remote_jax_version = str(prec_rec["jax_version"])
        if cid not in target_by_id:
            continue
        target = target_by_id[cid]
        evals = prec_rec.get("probe_evals") or []
        if prec_rec.get("returncode") == 0 and not prec_rec.get("timed_out") and evals:
            try:
                rep = validate_fp64_diffs(
                    target,
                    evals,
                    precision_mode=prec,
                    effective_dtype=str(prec_rec.get("effective_dtype", prec)),
                    accumulation_dtype=str(prec_rec.get("accumulation_dtype", prec)),
                )
            except (ValueError, KeyError, TypeError):
                validation_passed[(cid, prec)] = False
            else:
                validation_passed[(cid, prec)] = rep.passed
                fp64_reports.append(
                    {
                        "case_id": rep.case_id,
                        "precision_mode": rep.precision_mode,
                        "effective_dtype": rep.effective_dtype,
                        "accumulation_dtype": rep.accumulation_dtype,
                        "passed": rep.passed,
                        "max_abs_lp_diff_err": rep.max_abs_lp_diff_err,
                        "max_rel_lp_diff_err": rep.max_rel_lp_diff_err,
                        "max_abs_grad_err": rep.max_abs_grad_err,
                        "max_rel_grad_err": rep.max_rel_grad_err,
                    }
                )
        else:
            validation_passed[(cid, prec)] = False

    worker_results: list[GPUWorkerResult] = []
    for rec in bundle.get("records", ()):
        cid = rec["case_id"]
        prec = rec["precision"]
        if cid not in target_by_id:
            continue
        if rec.get("jax_version") and remote_jax_version is None:
            remote_jax_version = str(rec["jax_version"])

        outcome, err = classify_gpu_run_outcome(
            telemetry=telemetry,
            returncode=rec.get("returncode"),
            stderr=str(rec.get("stderr_tail", "")),
            timed_out=bool(rec.get("timed_out", False)),
            require_t4=True,
            worker_devices=rec.get("devices") or [],
        )
        if outcome == "ok" and not validation_passed.get((cid, prec), False):
            outcome = "invalid"
            err = f"FP64 diff validation missing or failed for ({cid}, {prec})"

        draws = None
        chains = None
        if outcome == "ok" and rec.get("draws_b64") and (rec.get("chains_shape") or rec.get("draws_shape")):
            raw = base64.b64decode(rec["draws_b64"])
            dt_np = np.dtype(rec.get("draws_dtype") or "float32")
            if rec.get("chains_shape") and len(rec["chains_shape"]) == 3:
                chains = np.frombuffer(raw, dtype=dt_np).reshape(tuple(rec["chains_shape"])).astype(np.float64)
                draws = chains.reshape(-1, chains.shape[2])
            else:
                draws = np.frombuffer(raw, dtype=dt_np).reshape(tuple(rec["draws_shape"])).astype(np.float64)

        method_label = f"{rec['method_id']}_{prec}"
        worker_results.append(
            GPUWorkerResult(
                case_id=cid,
                method_id=method_label,
                run_id=int(rec["pair_index"]),
                pair_index=int(rec["pair_index"]),
                pair_order_label=str(rec["pair_order_label"]),
                precision_mode=prec,
                effective_dtype=str(rec.get("effective_dtype", prec)),
                accumulation_dtype=str(rec.get("accumulation_dtype", prec)),
                parent_wall_seconds=float(rec["parent_wall_seconds"]),
                worker_compile_and_run_seconds=rec.get("worker_seconds"),
                outcome=outcome,
                telemetry=telemetry,
                draws=draws,
                chains=chains,
                error=err,
            )
        )

    cases = tuple(t.build_case_spec(weight=1.0 / len(targets)) for t in targets)
    submissions = [s for r in worker_results if (s := worker_result_to_submission(r)) is not None]
    report = score_benchmark(cases, submissions, budgets=budgets, rungs=DEFAULT_RUNGS)
    scorecard_md = format_scorecard(report)
    ev_by_key = {(ev.method_id, ev.case_id, ev.run_id): ev for ev in report.evaluated_runs}

    return {
        "mode": "colab-t4",
        "session_index": bundle.get("session_index", 0),
        "telemetry": {
            "nvidia_smi_before": bundle.get("nvidia_smi_before"),
            "nvidia_smi_after": bundle.get("nvidia_smi_after"),
            "gpu_name": telemetry.gpu_name,
            "vram_total_mb": telemetry.vram_total_mb,
            "sm_clock_mhz": telemetry.sm_clock_mhz,
            "throttle_reasons": telemetry.throttle_reasons,
            "driver_version": telemetry.driver_version,
            "is_t4": telemetry.is_t4,
            "python_version": bundle.get("python_version"),
            "platform": bundle.get("platform"),
            "jax_version": remote_jax_version,
        },
        "fp64_validations": fp64_reports,
        "runs": [
            {
                "case_id": r.case_id,
                "method_id": r.method_id,
                "pair_index": r.pair_index,
                "pair_order_label": r.pair_order_label,
                "precision_mode": r.precision_mode,
                "effective_dtype": r.effective_dtype,
                "accumulation_dtype": r.accumulation_dtype,
                "baseline_impl": rec.get("baseline_impl"),
                "parent_wall_seconds": r.parent_wall_seconds,
                "worker_seconds": r.worker_compile_and_run_seconds,
                "outcome": r.outcome,
                "error": r.error,
                "min_ess_bulk": (
                    float(ev.min_ess_bulk)
                    if (
                        (ev := ev_by_key.get((r.method_id, r.case_id, r.run_id))) is not None
                        and ev.min_ess_bulk is not None
                        and math.isfinite(ev.min_ess_bulk)
                    )
                    else None
                ),
                "min_ess_tail": (
                    float(ev.min_ess_tail)
                    if (
                        (ev := ev_by_key.get((r.method_id, r.case_id, r.run_id))) is not None
                        and ev.min_ess_tail is not None
                        and math.isfinite(ev.min_ess_tail)
                    )
                    else None
                ),
                "max_split_rhat": (
                    float(ev.max_split_rhat)
                    if (
                        (ev := ev_by_key.get((r.method_id, r.case_id, r.run_id))) is not None
                        and ev.max_split_rhat is not None
                        and math.isfinite(ev.max_split_rhat)
                    )
                    else None
                ),
                "split_rhat_status": getattr(ev_by_key.get((r.method_id, r.case_id, r.run_id)), "split_rhat_status", None),
            }
            for r, rec in zip(worker_results, [x for x in bundle.get("records", ()) if x["case_id"] in target_by_id])
        ],
        "scorecard_md": scorecard_md,
        "scores": {f"{m}|{b}|{r}": v for (m, b, r), v in report.scores.items()},
        "open_ended_rankings": list(report.open_ended.rankings) if report.open_ended is not None else [],
    }


def run_colab_t4(
    *,
    n_pairs: int = 2,
    timeout_s: int = 300,
    precisions: Sequence[str] = ("fp32", "mixed_fp32_fp64", "fp64"),
    session_index: int = 0,
    include_hier: bool = True,
) -> dict[str, Any]:
    """Execute the paired white-box benchmark on a fresh ephemeral Colab T4 VM and score externally."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise RuntimeError("`colab` CLI not found on PATH")

    target_list: list[GPUTarget] = [GPULogisticRegressionTarget(n_obs=50_000, dim=64)]
    if include_hier:
        target_list.append(GPUHierarchicalRegressionTarget(n_groups=500, n_obs=20_000, n_features=4))
    target_list.append(GPUHighDBimodalTarget(dim=64))
    targets = tuple(target_list)

    target_specs = [t.export_data() for t in targets]
    probes_by_case = {
        t.case_id: [
            {"label": p.label, "x_a": p.x_a.tolist(), "x_b": p.x_b.tolist()}
            for p in t.probe_pairs()
        ]
        for t in targets
    }

    script_src = build_colab_t4_worker_script(
        target_specs=target_specs,
        probes_by_case=probes_by_case,
        precisions=precisions,
        n_pairs=n_pairs,
        session_index=session_index,
    )

    with tempfile.TemporaryDirectory(prefix="apin_colab_t4_") as tmp:
        remote_py = Path(tmp) / "t4_bench.py"
        remote_py.write_text(script_src, encoding="utf-8")
        proc = subprocess.run(
            [colab_bin, "run", "--gpu", "T4", "--timeout", str(timeout_s), str(remote_py)],
            capture_output=True,
            text=True,
            timeout=timeout_s + 240,
            check=False,
        )

    stdout = proc.stdout
    stderr = proc.stderr
    if proc.returncode != 0 or RESULT_BEGIN not in stdout or RESULT_END not in stdout:
        raise RuntimeError(
            f"colab run --gpu T4 failed (exit={proc.returncode}):\n"
            f"STDOUT tail:\n{stdout[-1500:]}\nSTDERR tail:\n{stderr[-1500:]}"
        )

    blob = stdout.split(RESULT_BEGIN, 1)[1].split(RESULT_END, 1)[0].strip()
    bundle = json.loads(gzip.decompress(base64.b64decode(blob)).decode("utf-8"))
    res = score_colab_bundle(bundle, targets)
    print(res["scorecard_md"])
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Slice 2 gpu-T4 evaluation runner")
    parser.add_argument("--mode", choices=("local-smoke", "colab-t4"), default="local-smoke")
    parser.add_argument("--scale", choices=("smoke", "t4"), default="smoke")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--precisions", type=str, default="fp32,mixed_fp32_fp64,fp64")
    parser.add_argument("--session-index", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "local-smoke":
        res = run_local_smoke(scale=args.scale, n_pairs=args.pairs)
    else:
        precs = tuple(p.strip() for p in args.precisions.split(",") if p.strip())
        res = run_colab_t4(
            n_pairs=args.pairs,
            timeout_s=args.timeout,
            precisions=precs,
            session_index=args.session_index,
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        print(f"Wrote results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
