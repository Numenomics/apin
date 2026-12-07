#!/usr/bin/env python3
"""Self-contained Colab Tesla T4 runner for the first-class `sbi` & `amortized` arenas.

Ready to execute directly via:
    colab run --gpu T4 --timeout 0 apin/scripts/colab_bench_gpu_t4_sbi.py

Bootstraps `bayesflow`, `keras`, `jax[cuda12]`, `sbi`, and `torch` cleanly if missing,
then evaluates all 4 `sbibm`-grade stochastic simulators (`two_moons`, `slcp`,
`bernoulli_glm`, `stochastic_sir`) and both tractable-likelihood `amortized` families
(`amortized_linear_4d`, `amortized_harmonic_3d`) for:
  1. BayesFlow 2.0 (`bayesflow2_coupling_flow`, Keras 3 + JAX backend, official SOTA baseline)
  2. `sbi` NPE (`sbi_npe_nsf`, PyTorch Neural Spline Flow, official SOTA baseline)
  3. Paper 12 Aegis-ABI (`aegis_amortized_exact`, JAX RealNVP + Student-t base, contender)
  4. Prior-only Negative Control (`prior_only_control`, mandatory negative control)

Outputs structured JSON ready to merge into `flywheel/public/data/v3_baseline.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

# Set Keras 3 backend to JAX before importing keras or bayesflow
os.environ.setdefault("KERAS_BACKEND", "jax")


def _ensure_packages() -> None:
    """Bootstrap required GPU SBI packages cleanly if missing on Colab."""
    needed: list[tuple[str, str]] = [
        ("jax", "jax[cuda12]"),
        ("keras", "keras>=3.0"),
        ("bayesflow", "bayesflow>=2.0"),
        ("torch", "torch"),
        ("sbi", "sbi"),
    ]
    missing: list[str] = []
    for mod_name, pip_spec in needed:
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing.append(pip_spec)
    if missing:
        print(f"[bootstrap] Installing missing packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *missing]
        )


def _locate_roots() -> tuple[Path, Path]:
    here = Path(__file__).resolve()
    local_apin = here.parents[1]
    if (local_apin / "apin_eval").is_dir():
        return local_apin, local_apin.parent / "papers"
    return Path("/content/apin_work/apin"), Path("/content/apin_work/papers")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        import jax

        info["jax_devices"] = [str(d) for d in jax.devices()]
    except Exception:
        pass
    try:
        import torch

        info["torch_cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["torch_device"] = str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        pass
    return info


def _build_aegis_solver_cls(papers_root: Path):
    """Build Paper 12 Aegis-ABI solver class (works in both simulator-only SBI and amortized modes)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from apin_eval.sbi import (
        FrozenArtifact,
        GenerativeFamily,
        ObservationOracle,
        RepeatedInferenceOutput,
    )

    def _init_mlp(key, in_dim: int, hidden: int, out_dim: int):
        k1, k2, k3 = jax.random.split(key, 3)
        w1 = jax.random.normal(k1, (in_dim, hidden)) * (1.0 / np.sqrt(in_dim))
        b1 = jnp.zeros((hidden,))
        w2 = jax.random.normal(k2, (hidden, hidden)) * (1.0 / np.sqrt(hidden))
        b2 = jnp.zeros((hidden,))
        w3 = jax.random.normal(k3, (hidden, out_dim)) * 0.01
        b3 = jnp.zeros((out_dim,))
        return (w1, b1, w2, b2, w3, b3)

    def _apply_mlp(p, x):
        w1, b1, w2, b2, w3, b3 = p
        h = jax.nn.silu(x @ w1 + b1)
        h = jax.nn.silu(h @ w2 + b2)
        return h @ w3 + b3

    def _init_flow(key, dim: int, cond_dim: int, n_layers: int = 6, hidden: int = 96):
        layers = []
        for i in range(n_layers):
            key, sub = jax.random.split(key)
            mask = np.zeros(dim, dtype=np.float32)
            mask[i % 2 :: 2] = 1.0
            if dim == 1:
                mask[:] = 0.0
            mlp = _init_mlp(sub, dim + cond_dim, hidden, 2 * dim)
            layers.append((jnp.asarray(mask), mlp))
        return layers

    def _student_t_logpdf(z, df: float = 5.0):
        # Independent Student-t base density (Paper 12 heavy-tail safety)
        import math

        c = (
            math.lgamma(0.5 * (df + 1.0))
            - math.lgamma(0.5 * df)
            - 0.5 * math.log(df * math.pi)
        )
        return jnp.sum(c - 0.5 * (df + 1.0) * jnp.log1p((z * z) / df), axis=-1)

    from functools import partial

    @partial(jax.jit, static_argnames=("df",))
    def _flow_log_prob(layers, theta, cond, df: float = 5.0):
        z = theta
        log_det = jnp.zeros((theta.shape[0],), dtype=jnp.float32)
        for mask, mlp in layers:
            z_m = z * mask
            st = _apply_mlp(mlp, jnp.concatenate([z_m, cond], axis=-1))
            s, t = jnp.split(st, 2, axis=-1)
            s = jnp.tanh(s) * 1.5 * (1.0 - mask)
            t = t * (1.0 - mask)
            z = z_m + (1.0 - mask) * (z * jnp.exp(s) + t)
            log_det = log_det + jnp.sum(s, axis=-1)
        return _student_t_logpdf(z, df=df) + log_det

    @partial(jax.jit, static_argnames=("n_samples", "dim", "df"))
    def _flow_sample_and_log_prob(layers, key, cond_1d, n_samples: int, dim: int, df: float = 5.0):
        k1, k2 = jax.random.split(key)
        g = jax.random.normal(k1, (n_samples, dim), dtype=jnp.float32)
        chi2 = jax.random.gamma(k2, 0.5 * df, shape=(n_samples, dim), dtype=jnp.float32) * 2.0
        z = g / jnp.sqrt(chi2 / df)
        log_q = _student_t_logpdf(z, df=df)
        cond = jnp.broadcast_to(cond_1d[None, :], (n_samples, cond_1d.shape[0]))
        x = z
        for mask, mlp in reversed(layers):
            x_m = x * mask
            st = _apply_mlp(mlp, jnp.concatenate([x_m, cond], axis=-1))
            s, t = jnp.split(st, 2, axis=-1)
            s = jnp.tanh(s) * 1.5 * (1.0 - mask)
            t = t * (1.0 - mask)
            x = x_m + (1.0 - mask) * ((x - t) * jnp.exp(-s))
            log_q = log_q + jnp.sum(s, axis=-1)
        return x, log_q

    class AegisABISolver:
        """Paper 12 Aegis-ABI: Student-t RealNVP flow (+ self-healing IS when log_density exists)."""

        method_id = "aegis_amortized_exact"

        def train(
            self,
            family: GenerativeFamily,
            train_budget: int,
            rng: np.random.Generator,
        ) -> tuple[dict[str, Any], int]:
            jax.config.update("jax_enable_x64", False)
            n_sim = max(1000, int(train_budget))
            thetas = np.asarray(family.sample_prior(n_sim, rng), dtype=np.float32)
            ys = np.asarray(family.simulate(thetas, rng), dtype=np.float32)

            th_mean = np.mean(thetas, axis=0)
            th_std = np.std(thetas, axis=0) + 1e-4
            y_mean = np.mean(ys, axis=0)
            y_std = np.std(ys, axis=0) + 1e-4

            th_norm = jnp.asarray((thetas - th_mean) / th_std, dtype=jnp.float32)
            y_norm = jnp.asarray((ys - y_mean) / y_std, dtype=jnp.float32)

            key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))
            layers = _init_flow(key, dim=family.theta_dim, cond_dim=family.obs_dim, n_layers=6, hidden=96)
            df = 5.0

            def loss_fn(p, th_b, y_b):
                return -jnp.mean(_flow_log_prob(p, th_b, y_b, df=df))

            val_and_grad = jax.jit(jax.value_and_grad(loss_fn))
            lr, b1, b2, eps = 2.5e-3, 0.9, 0.999, 1e-8
            m_state = jax.tree.map(jnp.zeros_like, layers)
            v_state = jax.tree.map(jnp.zeros_like, layers)
            batch_size = min(256, n_sim)
            n_steps = 400
            for step in range(1, n_steps + 1):
                idx = rng.integers(0, n_sim, size=batch_size)
                _, grads = val_and_grad(layers, th_norm[idx], y_norm[idx])
                m_state = jax.tree.map(lambda m, g: b1 * m + (1.0 - b1) * g, m_state, grads)
                v_state = jax.tree.map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_state, grads)
                m_hat = jax.tree.map(lambda m: m / (1.0 - b1**step), m_state)
                v_hat = jax.tree.map(lambda v: v / (1.0 - b2**step), v_state)
                layers = jax.tree.map(
                    lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps),
                    layers,
                    m_hat,
                    v_hat,
                )

            return {
                "layers": layers,
                "th_mean": th_mean.astype(np.float64),
                "th_std": th_std.astype(np.float64),
                "y_mean": y_mean.astype(np.float64),
                "y_std": y_std.astype(np.float64),
                "df": df,
            }, n_sim

        def infer(
            self,
            artifact: FrozenArtifact,
            family: GenerativeFamily,
            y_obs: np.ndarray,
            oracle: ObservationOracle | None,
            infer_budget: int,
            rng: np.random.Generator,
        ) -> RepeatedInferenceOutput:
            p = artifact.payload
            y_c = jnp.asarray((np.asarray(y_obs, dtype=np.float64) - p["y_mean"]) / p["y_std"], dtype=jnp.float32)
            n_draws = max(128, min(int(infer_budget), 256))
            key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))

            z_draws, log_q_norm = _flow_sample_and_log_prob(
                p["layers"], key, y_c, n_samples=n_draws, dim=family.theta_dim, df=p["df"]
            )
            log_jac = float(np.sum(np.log(p["th_std"])))
            draws = np.asarray(z_draws, dtype=np.float64) * p["th_std"][None, :] + p["th_mean"][None, :]
            log_q_np = np.asarray(log_q_norm, dtype=np.float64) - log_jac

            log_weights = None
            if oracle is not None:
                lps = np.asarray(oracle.log_joint(draws), dtype=np.float64).reshape(-1)
                lw = lps - log_q_np
                lw = np.where(np.isfinite(lw), lw, -1e9)
                log_weights = lw - np.max(lw)

            def log_q_fn(th: np.ndarray) -> float:
                z = jnp.asarray(
                    ((np.asarray(th, dtype=np.float64) - p["th_mean"]) / p["th_std"])[None, :],
                    dtype=jnp.float32,
                )
                return float(_flow_log_prob(p["layers"], z, y_c[None, :], df=p["df"])[0]) - log_jac

            return RepeatedInferenceOutput(draws=draws, log_weights=log_weights, log_q_fn=log_q_fn)

    return AegisABISolver


def _summarize_family_report(fam_id: str, rep: Any, artifact: Any) -> dict[str, Any]:
    return {
        "family": fam_id,
        "n_sim": int(artifact.train_simulations),
        "t_train_s": round(float(artifact.train_wall_seconds or 0.0), 4),
        "t_infer_s": round(float(rep.mean_infer_wall_seconds), 6),
        "mean_energy_score": round(float(rep.mean_energy_score), 5),
        "se_energy_score": round(float(rep.se_energy_score), 5),
        "worst_stratum_energy_score": (
            round(float(rep.worst_stratum_energy_score), 5)
            if rep.worst_stratum_energy_score is not None
            else None
        ),
        "local_strata": [
            {
                "stratum": st.stratum_name,
                "n_obs": int(st.n_obs),
                "mean_energy_score": round(float(st.mean_energy_score), 5),
                "diag_coverage_50": round(float(st.diag_coverage_50), 4),
                "diag_coverage_90": round(float(st.diag_coverage_90), 4),
            }
            for st in rep.local_strata
        ],
        "mean_heldout_log_q": (
            round(float(rep.mean_heldout_log_q), 4) if rep.mean_heldout_log_q is not None else None
        ),
        "diag_coverage_50": round(float(rep.diag_coverage_50), 4),
        "diag_coverage_90": round(float(rep.diag_coverage_90), 4),
        "diag_sbc_ks_stat": round(float(rep.diag_sbc_ks_stat), 4),
        "diag_sbc_ks_p": round(float(rep.diag_sbc_ks_p), 4),
        "beats_prior_control": rep.beats_prior_control,
        "eligible_for_ranking": bool(rep.eligible_for_ranking),
        "es_skill": round(float(rep.es_skill), 5) if rep.es_skill is not None else None,
        "open_ended_log_skill": (
            round(float(rep.open_ended_log_skill), 5) if rep.open_ended_log_skill is not None else None
        ),
        "total_wall_by_k": {
            str(k): (round(float(v), 4) if v is not None else None)
            for k, v in rep.total_wall_by_k.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Colab T4 SBI & Amortized benchmark.")
    parser.add_argument("--n-sim", type=int, default=10_000, help="Fixed simulation budget N_sim (default: 10000)")
    parser.add_argument("--n-eval", type=int, default=40, help="Held-out (theta*, y*) eval pairs per family (default: 40)")
    parser.add_argument("--n-draws", type=int, default=256, help="Posterior draws per observation (default: 256)")
    parser.add_argument("--train-budget-s", type=float, default=120.0, help="Per-family training wall cap in seconds")
    parser.add_argument("--skip-bootstrap", action="store_true", help="Skip pip install bootstrap")
    parser.add_argument("--output", type=Path, default=Path("/content/gpu_t4_sbi_results.json"))
    args = parser.parse_args()

    if not args.skip_bootstrap:
        _ensure_packages()

    apin_root, papers_root = _locate_roots()
    if str(apin_root) not in sys.path:
        sys.path.insert(0, str(apin_root))

    import numpy as np

    from apin_eval.baselines import (
        BayesFlowBaselineAdapter,
        SBINPEBaselineAdapter,
        is_bayesflow_available,
        is_sbi_available,
    )
    from apin_eval.sbi import (
        PriorOnlyNegativeControl,
        build_amortized_families,
        build_sbi_families,
        evaluate_amortized_family,
        evaluate_sbi_family,
        meter_training,
    )

    gpu_meta = _gpu_info()
    print(f"[gpu_info] {json.dumps(gpu_meta)}", flush=True)

    AegisSolverCls = _build_aegis_solver_cls(papers_root)

    # Build method factories: (method_id, role, language, summary, factory)
    method_specs: list[tuple[str, str, str, str, Any]] = [
        (
            "prior_only_control",
            "negative_control",
            "python",
            "Mandatory prior-only negative control ignoring observations y_obs.",
            lambda: PriorOnlyNegativeControl,
        ),
        (
            "aegis_amortized_exact",
            "contender",
            "jax",
            "Paper 12: AEGIS RealNVP + Student-t base trained on T4 GPU (strict simulator-only on SBI, self-healing IS on Amortized).",
            lambda: AegisSolverCls,
        ),
    ]

    if is_bayesflow_available():
        def _make_bf_cls():
            adapter = BayesFlowBaselineAdapter(
                architecture="coupling_flow",
                method_id="bayesflow2_coupling_flow",
                epochs=40,
                batch_size=128,
                hardware_profile="gpu-T4",
            )
            wrapped = adapter.as_repeated_method(train_budget_s=args.train_budget_s)
            return type(wrapped)

        method_specs.append(
            (
                "bayesflow2_coupling_flow",
                "baseline",
                "jax/keras3",
                "Official peer baseline: BayesFlow 2.0 CouplingFlow (Keras 3 + JAX backend) trained under fixed N_sim meter.",
                _make_bf_cls,
            )
        )
    else:
        print("[warn] BayesFlow 2.0 unavailable; skipping bayesflow2_coupling_flow", flush=True)

    if is_sbi_available():
        def _make_sbi_cls():
            adapter = SBINPEBaselineAdapter(
                method_kind="npe",
                density_estimator="nsf",
                method_id="sbi_npe_nsf",
                max_num_epochs=80,
                training_batch_size=128,
                hardware_profile="gpu-T4",
            )
            wrapped = adapter.as_repeated_method(train_budget_s=args.train_budget_s)
            return type(wrapped)

        method_specs.append(
            (
                "sbi_npe_nsf",
                "baseline",
                "pytorch",
                "Official peer baseline: sbi NPE (PyTorch Neural Spline Flow) trained under fixed N_sim meter.",
                _make_sbi_cls,
            )
        )
    else:
        print("[warn] sbi/torch unavailable; skipping sbi_npe_nsf", flush=True)

    arena_panels = [
        ("sbi", "core", "simulator", build_sbi_families(), evaluate_sbi_family),
        ("amortized", "core", "blackbox", build_amortized_families(), evaluate_amortized_family),
    ]

    all_runs: list[dict[str, Any]] = []
    for arena_name, suite_name, default_access, families, eval_fn in arena_panels:
        for method_id, role, lang, summary, cls_factory in method_specs:
            print(f"\n=== GPU T4 {arena_name}/{suite_name}: {method_id} (N_sim={args.n_sim}) ===", flush=True)
            fam_reports: list[dict[str, Any]] = []
            t_trains: list[float] = []
            t_infers: list[float] = []
            for f_idx, fam in enumerate(families):
                try:
                    cls = cls_factory()
                    m_inst, artifact = meter_training(
                        cls,
                        fam,
                        train_budget=0 if method_id == "prior_only_control" else args.n_sim,
                        seed=12_000 + f_idx,
                    )
                    bench_rep = eval_fn(
                        fam,
                        [(m_inst, artifact)],
                        n_eval=args.n_eval,
                        infer_budget=args.n_draws,
                        seed=22_000 + f_idx,
                    )
                    rep = bench_rep.method_reports[0]
                    entry = _summarize_family_report(fam.family_id, rep, artifact)
                    fam_reports.append(entry)
                    t_trains.append(float(artifact.train_wall_seconds or 0.0))
                    t_infers.append(float(rep.mean_infer_wall_seconds))
                    print(
                        f"  {fam.family_id}: ES={entry['mean_energy_score']:.4f} "
                        f"worst_stratum={entry['worst_stratum_energy_score']} "
                        f"T_train={entry['t_train_s']:.2f}s T_infer={entry['t_infer_s']*1e3:.2f}ms",
                        flush=True,
                    )
                except Exception as exc:
                    traceback.print_exc()
                    fam_reports.append({"family": fam.family_id, "error": f"{type(exc).__name__}: {exc}"})

            es_vals = [f["mean_energy_score"] for f in fam_reports if "mean_energy_score" in f]
            failed_families = [f["family"] for f in fam_reports if "error" in f]
            panel_complete = len(es_vals) == len(families) and not failed_families
            gate_passed = (
                True
                if role == "negative_control"
                else all(bool(f.get("eligible_for_ranking", False)) for f in fam_reports)
            )
            t_train_mean = round(float(np.mean(t_trains)), 4) if t_trains else None
            t_infer_med = round(float(np.median(t_infers)), 6) if t_infers else None
            wall_k1000 = (
                round(float(t_train_mean + 1000.0 * t_infer_med), 4)
                if t_train_mean is not None and t_infer_med is not None
                else None
            )
            if not panel_complete:
                primary_es = None
                run_state = "disputed"
                failure_mode = "incomplete_panel"
            elif not gate_passed:
                primary_es = None
                run_state = "disputed"
                failure_mode = "failed_prior_control_gate"
            else:
                primary_es = round(float(np.mean(es_vals)), 6) if es_vals else None
                run_state = "verified"
                failure_mode = None
            access_contract = "simulator" if arena_name == "sbi" else (
                "whitebox" if method_id == "aegis_amortized_exact" else default_access
            )
            all_runs.append(
                {
                    "id": f"snap:{arena_name}:gpu-T4:{suite_name}:{method_id}",
                    "arena": arena_name,
                    "output_contract": "distribution",
                    "access_contract": access_contract,
                    "workload": "repeated(1000)",
                    "hardware_profile": "gpu-T4",
                    "suite": suite_name,
                    "method": method_id,
                    "method_family": method_id,
                    "role": role,
                    "language": lang,
                    "training_provenance": "verifier_metered",
                    "t_train_s": t_train_mean,
                    "t_infer_s": t_infer_med,
                    "primary_score": primary_es,
                    "wall_s_median": t_infer_med,
                    "state": run_state,
                    "failure_mode": failure_mode,
                    "method_summary": summary,
                    "metrics": {
                        "n_sim": int(args.n_sim),
                        "n_eval": int(args.n_eval),
                        "n_draws": int(args.n_draws),
                        "wall_k1000_s": wall_k1000,
                        "families": fam_reports,
                        "gpu": gpu_meta,
                    },
                    "created_at": _utc_now(),
                }
            )

    payload = {
        "schema_version": "v3.3-colab-gpu-t4-sbi",
        "generated_at": _utc_now(),
        "n_sim": int(args.n_sim),
        "n_eval": int(args.n_eval),
        "gpu": gpu_meta,
        "runs": all_runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== STRUCTURED JSON RESULTS ===", flush=True)
    print(json.dumps(payload, indent=2), flush=True)
    print(f"\nWrote {len(all_runs)} runs to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
