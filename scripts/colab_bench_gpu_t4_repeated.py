#!/usr/bin/env python3
"""Run repeated/gpu-T4/amortized (per_dataset_hmc_t4 + Paper 12 aegis_amortized_exact) on Colab Tesla T4."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import jax
import jax.numpy as jnp

APIN_ROOT = Path("/content/apin_work/apin")
PAPERS_ROOT = Path("/content/apin_work/papers")
OUT_JSON = Path("/content/gpu_t4_repeated_results.json")
sys.path.insert(0, str(APIN_ROOT))

from apin_eval.repeated import (
    FrozenArtifact,
    GenerativeFamily,
    ObservationOracle,
    PerDatasetSolver,
    RepeatedInferenceOutput,
    build_repeated_families,
    evaluate_repeated_family,
    meter_training,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"jax_devices": [str(d) for d in jax.devices()]}
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        pass
    return info


class AegisAmortizedExactSolver:
    method_id = "aegis_amortized_exact"

    def train(self, family: GenerativeFamily, train_budget: int, rng: np.random.Generator) -> tuple[dict[str, Any], int]:
        p12_dir = str(PAPERS_ROOT / "12-aegis-amortized-exact" / "code" / "python")
        if p12_dir not in sys.path:
            sys.path.insert(0, p12_dir)
        import bench_gpu_exp1 as p12

        jax.config.update("jax_enable_x64", False)
        n_sim = max(600, int(train_budget))
        thetas = family.sample_prior(n_sim, rng).astype(np.float32)
        ys = family.simulate(thetas, rng).astype(np.float32)

        th_mean = np.mean(thetas, axis=0)
        th_std = np.std(thetas, axis=0) + 1e-4
        y_mean = np.mean(ys, axis=0)
        y_std = np.std(ys, axis=0) + 1e-4

        th_norm = jnp.asarray((thetas - th_mean) / th_std, dtype=jnp.float32)
        y_norm = jnp.asarray((ys - y_mean) / y_std, dtype=jnp.float32)

        dim = family.theta_dim
        c_dim = int(ys.shape[1])
        key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))
        params = p12.init_realnvp(key, dim=dim, cond_dim=c_dim, n_layers=4, hidden=64)
        df = 5.0

        def loss_fn(p, th_b, y_b):
            lps = p12.realnvp_log_prob(p, th_b, y_b, df=df)
            return -jnp.mean(lps)

        val_and_grad = jax.jit(jax.value_and_grad(loss_fn))
        lr, b1, b2, eps = 3e-3, 0.9, 0.999, 1e-8
        m_state = jax.tree.map(jnp.zeros_like, params)
        v_state = jax.tree.map(jnp.zeros_like, params)
        batch_size = min(256, n_sim)
        for step in range(1, 220):
            idx = rng.integers(0, n_sim, size=batch_size)
            _, grads = val_and_grad(params, th_norm[idx], y_norm[idx])
            m_state = jax.tree.map(lambda m, g: b1 * m + (1.0 - b1) * g, m_state, grads)
            v_state = jax.tree.map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_state, grads)
            m_hat = jax.tree.map(lambda m: m / (1.0 - b1 ** step), m_state)
            v_hat = jax.tree.map(lambda v: v / (1.0 - b2 ** step), v_state)
            params = jax.tree.map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)

        return {
            "params": params,
            "th_mean": th_mean.astype(np.float64),
            "th_std": th_std.astype(np.float64),
            "y_mean": y_mean.astype(np.float64),
            "y_std": y_std.astype(np.float64),
            "df": df,
            "p12_dir": p12_dir,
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
        if p["p12_dir"] not in sys.path:
            sys.path.insert(0, p["p12_dir"])
        import bench_gpu_exp1 as p12

        y_c = jnp.asarray((np.asarray(y_obs, dtype=np.float64) - p["y_mean"]) / p["y_std"], dtype=jnp.float32)
        n_draws = max(128, min(infer_budget, 256))
        key = jax.random.PRNGKey(int(rng.integers(1, 2**30)))

        z_draws, log_q_norm = p12.realnvp_sample_and_log_prob(
            p["params"], key, y_c, n_samples=n_draws, dim=family.theta_dim, df=p["df"]
        )
        z_draws_np = np.asarray(z_draws, dtype=np.float64)
        log_jac = float(np.sum(np.log(p["th_std"])))
        log_q_np = np.asarray(log_q_norm, dtype=np.float64) - log_jac
        draws = z_draws_np * p["th_std"][None, :] + p["th_mean"][None, :]

        log_weights = None
        if oracle is not None:
            lps = np.asarray(oracle.log_joint(draws), dtype=np.float64).reshape(-1)
            lw = lps - log_q_np
            lw = np.where(np.isfinite(lw), lw, -1e9)
            log_weights = lw - np.max(lw)

        def log_q_fn(th: np.ndarray) -> float:
            z = jnp.asarray(((np.asarray(th, dtype=np.float64) - p["th_mean"]) / p["th_std"])[None, :], dtype=jnp.float32)
            yc = y_c[None, :]
            return float(p12.realnvp_log_prob(p["params"], z, yc, df=p["df"])[0]) - log_jac

        return RepeatedInferenceOutput(draws=draws, log_weights=log_weights, log_q_fn=log_q_fn)


def main() -> int:
    gpu_meta = _gpu_info()
    families = [f for f in build_repeated_families() if f.make_oracle is not None]
    methods = [
        ("per_dataset_hmc_t4", PerDatasetSolver, "baseline", "blackbox", "Per-dataset MCMC baseline evaluated across K repeated observations on Colab Tesla T4."),
        ("aegis_amortized_exact", AegisAmortizedExactSolver, "contender", "whitebox", "Paper 12: AEGIS RealNVP + Student-t base trained on T4 GPU with self-healing importance sampling."),
    ]
    results = []
    for method_id, cls, role, access, summary in methods:
        print(f"\n=== GPU T4 repeated/amortized: {method_id} ===", flush=True)
        fam_reports = []
        t_trains, t_infers = [], []
        for f_idx, fam in enumerate(families):
            m_inst, artifact = meter_training(cls, fam, train_budget=1200, seed=9000 + f_idx)
            bench_rep = evaluate_repeated_family(fam, [(m_inst, artifact)], n_eval=30, infer_budget=256, seed=9500 + f_idx)
            rep = bench_rep.method_reports[0]
            fam_reports.append(
                {
                    "family": fam.family_id,
                    "t_train_s": round(float(artifact.train_wall_seconds or 0.0), 4),
                    "t_infer_s": round(float(rep.mean_infer_wall_seconds), 5),
                    "mean_energy_score": round(float(rep.mean_energy_score), 4),
                    "mean_heldout_log_q": round(float(rep.mean_heldout_log_q), 4) if rep.mean_heldout_log_q is not None else None,
                    "diag_coverage_90": round(float(rep.diag_coverage_90), 4),
                    "total_time_k100_s": round(float(rep.total_wall_by_k.get(100) or 0.0), 4),
                }
            )
            t_trains.append(float(artifact.train_wall_seconds or 0.0))
            t_infers.append(float(rep.mean_infer_wall_seconds))
            print(f"  {fam.family_id}: {fam_reports[-1]}", flush=True)

        t_train_tot = round(float(np.mean(t_trains)), 4)
        t_infer_med = round(float(np.median(t_infers)), 5)
        primary_es = round(float(np.mean([f["mean_energy_score"] for f in fam_reports])), 6)
        results.append(
            {
                "id": f"snap:repeated:gpu-T4:amortized:{method_id}",
                "arena": "repeated",
                "output_contract": "distribution",
                "access_contract": access,
                "workload": "repeated",
                "hardware_profile": "gpu-T4",
                "suite": "amortized",
                "method": method_id,
                "method_family": method_id,
                "role": role,
                "training_provenance": "trained_under_meter" if role == "contender" else "per_dataset",
                "t_train_s": t_train_tot,
                "t_infer_s": t_infer_med,
                "primary_score": primary_es,
                "wall_s_median": t_infer_med,
                "state": "verified",
                "method_summary": summary,
                "metrics": {"families": fam_reports, "gpu": gpu_meta},
                "created_at": _utc_now(),
            }
        )
    OUT_JSON.write_text(json.dumps({"schema_version": "v3.2-colab-gpu-t4-repeated", "generated_at": _utc_now(), "gpu": gpu_meta, "runs": results}, indent=2), encoding="utf-8")
    print(f"\nWrote {len(results)} GPU T4 repeated runs to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
