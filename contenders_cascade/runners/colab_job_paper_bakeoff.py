#!/usr/bin/env python3
"""Colab Job 3: 10-Target Paper Bakeoff (Rust CascadeFFI vs BlackJAX NUTS & Pathfinder).

Runs Rust `CascadeFFI` across 10 canonical benchmark targets from the 14-paper portfolio
using `harlequin/shared/targets.py` and `papers/shared/python/sota_and_posteriordb.py`,
comparing directly against BlackJAX NUTS and BlackJAX Multi-Path Pathfinder across
3 seeds each.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

WORK_DIR = Path(os.environ.get("WORK_DIR", "/content/work"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/out.json"))
N_SEEDS = int(os.environ.get("N_SEEDS", "3"))

_HERE = Path(__file__).resolve()
_APIN_ROOT = WORK_DIR / "apin" if (WORK_DIR / "apin").is_dir() else _HERE.parents[2]
_HARLEQUIN_ROOT = WORK_DIR / "harlequin" if (WORK_DIR / "harlequin").is_dir() else _APIN_ROOT.parent / "harlequin"
_PAPERS_ROOT = WORK_DIR / "papers" if (WORK_DIR / "papers").is_dir() else _APIN_ROOT.parent / "papers"
_PAPERS_SHARED = _PAPERS_ROOT / "shared" / "python"

for p in (str(_APIN_ROOT), str(_HARLEQUIN_ROOT), str(_PAPERS_SHARED)):
    if p not in sys.path:
        sys.path.insert(0, p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import blackjax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from shared.targets import get_target  # noqa: E402
from sota_and_posteriordb import (  # noqa: E402
    load_posteriordb_model,
    run_blackjax_multipathfinder,
    run_blackjax_nuts,
    score_against_posteriordb,
)
from contenders_cascade.runners.cascade_ffi import (  # noqa: E402
    MODE_REQUEST_EVIDENCE,
    NUMENOMICS_NORM_EXACT,
    NUMENOMICS_NORM_UNNORMALIZED,
    CascadeFFI,
)

CANONICAL_TARGETS: tuple[str, ...] = (
    "student_t_10d",
    "gmm_4mode_10d",
    "gmm_8mode_20d",
    "neals_funnel_10d",
    "neals_funnel_20d",
    "eight_schools_centered",
    "eight_schools_noncentered",
    "rosenbrock_10d",
    "ill_cond_gaussian_100d",
    "blr",
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_lib_path() -> Path:
    env_path = os.environ.get("NUMENOMICS_FFI_LIB")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    candidates = [
        WORK_DIR / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        WORK_DIR / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
        WORK_DIR / "libnumenomics_ffi.so",
        _APIN_ROOT.parent / "numenomics" / "target" / "release" / "libnumenomics_ffi.so",
        _APIN_ROOT.parent / "numenomics" / "target" / "debug" / "libnumenomics_ffi.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("libnumenomics_ffi.so not found; set NUMENOMICS_FFI_LIB")


class _JaxOracleAdapter:
    """Wrap a JAX `log_prob(theta)` function for `CascadeFFI`."""

    def __init__(self, log_prob_fn: Any, dim: int) -> None:
        self.dim = int(dim)
        self._vg = jax.jit(jax.value_and_grad(log_prob_fn))
        self._lp = jax.jit(log_prob_fn)
        # Warm up XLA once before timed runs
        z0 = jnp.zeros(self.dim, dtype=jnp.float64)
        v, g = self._vg(z0)
        v.block_until_ready()
        g.block_until_ready()

    def log_density_gradient(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = self._vg(jnp.asarray(theta, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    def log_density(self, theta: np.ndarray) -> float:
        return float(self._lp(jnp.asarray(theta, dtype=jnp.float64)))


def _weighted_moments(draws: np.ndarray, log_weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if log_weights is None:
        return np.mean(draws, axis=0), np.std(draws, axis=0, ddof=1)
    lw = np.asarray(log_weights, dtype=np.float64)
    lw = lw - np.max(lw)
    w = np.exp(lw)
    w = w / np.sum(w)
    mu = np.sum(w[:, None] * draws, axis=0)
    var = np.maximum(np.sum(w[:, None] * ((draws - mu[None, :]) ** 2), axis=0), 1e-16)
    return mu, np.sqrt(var)


def _mode_tvd(
    draws: np.ndarray,
    log_weights: np.ndarray | None,
    centers: np.ndarray,
    true_weights: np.ndarray,
) -> float:
    if log_weights is None:
        w = np.full(len(draws), 1.0 / max(1, len(draws)))
    else:
        lw = np.asarray(log_weights, dtype=np.float64)
        lw = lw - np.max(lw)
        w = np.exp(lw)
        w = w / np.sum(w)
    dists = np.linalg.norm(draws[:, None, :] - centers[None, :, :], axis=2)
    assign = np.argmin(dists, axis=1)
    emp_w = np.bincount(assign, weights=w, minlength=len(centers))
    return float(0.5 * np.sum(np.abs(emp_w - true_weights)))


def _bulk_min_ess(draws: np.ndarray, n_chains: int = 4, log_weights: np.ndarray | None = None) -> float:
    if log_weights is not None:
        lw = np.asarray(log_weights, dtype=np.float64)
        fin = np.isfinite(lw)
        if not np.any(fin):
            return 0.0
        w = np.exp(lw[fin] - np.max(lw[fin]))
        return float((np.sum(w) ** 2) / np.sum(w * w))
    n_total, dim = draws.shape
    if n_total >= n_chains * 4 and n_total % n_chains == 0:
        chains = draws.reshape(n_chains, n_total // n_chains, dim)
        ess_vals = np.asarray(blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1))
        return float(np.nanmin(ess_vals))
    return float(n_total)


def _score_draws(
    *,
    draws: np.ndarray,
    log_weights: np.ndarray | None,
    ref_mu: np.ndarray | None,
    ref_sd: np.ndarray | None,
    pdb_model: Any | None,
    mode_centers: np.ndarray | None,
    true_weights: np.ndarray | None,
) -> dict[str, float | None]:
    z_err = None
    spread_err = None
    mode_tvd = None

    if pdb_model is not None:
        w = None
        if log_weights is not None:
            lw = np.asarray(log_weights, dtype=np.float64)
            w = np.exp(lw - np.max(lw))
            w = w / np.sum(w)
        sc = score_against_posteriordb(draws, pdb_model, weights=w)
        z_err = sc["rms_mean_z"]
        spread_err = sc["rms_sd_rel_err"]
    elif ref_mu is not None and ref_sd is not None:
        mu, sd = _weighted_moments(draws, log_weights)
        z_vec = np.abs(mu - ref_mu) / np.maximum(ref_sd, 1e-8)
        sp_vec = np.abs(sd / np.maximum(ref_sd, 1e-8) - 1.0)
        z_err = float(np.sqrt(np.mean(z_vec ** 2)))
        spread_err = float(np.sqrt(np.mean(sp_vec ** 2)))

    if mode_centers is not None and true_weights is not None:
        mode_tvd = _mode_tvd(draws, log_weights, mode_centers, true_weights)

    return {"z_err": z_err, "spread_err": spread_err, "mode_tvd": mode_tvd}


def _agg_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ok_runs = [r for r in runs if r.get("status") == "ok"]
    if not ok_runs:
        return {"status": "error", "n_ok": 0, "runs": runs}

    def _med(key: str) -> float | None:
        vals = [r[key] for r in ok_runs if r.get(key) is not None and math.isfinite(float(r[key]))]
        return round(float(np.median(vals)), 4) if vals else None

    routes = [str(r.get("route", "")) for r in ok_runs if r.get("route")]
    return {
        "status": "ok",
        "n_ok": len(ok_runs),
        "wall_s": _med("wall_s"),
        "min_ess": _med("min_ess"),
        "ess_per_s": _med("ess_per_s"),
        "log_z_err": _med("log_z_err"),
        "mode_tvd": _med("mode_tvd"),
        "z_err": _med("z_err"),
        "spread_err": _med("spread_err"),
        "divergences": _med("divergences"),
        "routes": routes,
        "runs": runs,
    }


def main() -> int:
    t0 = time.perf_counter()
    lib_path = _resolve_lib_path()
    ffi = CascadeFFI(lib_path)

    raw_filter = os.environ.get("TARGET_FILTER", "").strip()
    if raw_filter:
        wanted = {t.strip() for t in raw_filter.split(",") if t.strip()}
        selected_targets = [t for t in CANONICAL_TARGETS if t in wanted]
    else:
        selected_targets = list(CANONICAL_TARGETS)

    results: dict[str, Any] = {}
    for pos, name in enumerate(selected_targets):
        canon_idx = CANONICAL_TARGETS.index(name)
        print(f"\n=== [{pos + 1}/{len(selected_targets)}] Target: {name} ===", flush=True)
        pdb_model = None
        harlequin_target = None
        ref_mu = None
        ref_sd = None
        mode_centers = None
        true_weights = None
        true_log_z: float | None = None

        if name in ("eight_schools_centered", "eight_schools_noncentered", "blr"):
            pdb_model = load_posteriordb_model(name)
            dim = pdb_model.dim
            lp_fn = pdb_model.log_prob
            norm_mode = NUMENOMICS_NORM_UNNORMALIZED
        else:
            harlequin_target = get_target(name)
            dim = harlequin_target.dim
            lp_fn = harlequin_target.log_prob
            norm_mode = NUMENOMICS_NORM_EXACT
            true_log_z = 0.0
            mode_centers = harlequin_target.mode_centers
            true_weights = harlequin_target.true_weights
            if harlequin_target.exact_sample is not None:
                ref_draws = np.asarray(harlequin_target.exact_sample(jax.random.PRNGKey(9999 + canon_idx), 8192))
                ref_mu = np.mean(ref_draws, axis=0)
                ref_sd = np.std(ref_draws, axis=0, ddof=1)

        oracle = _JaxOracleAdapter(lp_fn, dim)

        # Warm up BlackJAX NUTS & Pathfinder once before timing warm wall time
        _ = run_blackjax_nuts(lp_fn, dim, jax.random.PRNGKey(500 + canon_idx), n_warmup=50, n_samples=50, n_chains=4)
        _ = run_blackjax_multipathfinder(lp_fn, dim, jax.random.PRNGKey(600 + canon_idx), num_paths=4, num_samples=128)

        cascade_runs: list[dict[str, Any]] = []
        nuts_runs: list[dict[str, Any]] = []
        pf_runs: list[dict[str, Any]] = []

        for s in range(N_SEEDS):
            seed_int = 2026 + canon_idx * 100 + s
            key_s = jax.random.PRNGKey(seed_int)

            # 1. Rust CascadeFFI
            try:
                cascade_mode_flags = MODE_REQUEST_EVIDENCE if norm_mode == NUMENOMICS_NORM_EXACT else 0
                cres = ffi.run_cascade(
                    oracle,
                    n_chains=4,
                    n_warmup=400,
                    n_draws=500,
                    seed=seed_int,
                    mode_flags=cascade_mode_flags,
                    normalization=norm_mode,
                )
                ess = _bulk_min_ess(cres.draws, n_chains=4, log_weights=cres.log_weights)
                sc = _score_draws(
                    draws=cres.draws,
                    log_weights=cres.log_weights,
                    ref_mu=ref_mu,
                    ref_sd=ref_sd,
                    pdb_model=pdb_model,
                    mode_centers=mode_centers,
                    true_weights=true_weights,
                )
                lz = cres.summary.get("log_evidence", cres.summary.get("companion_log_evidence"))
                lz_err = (
                    abs(float(lz) - true_log_z)
                    if (
                        norm_mode == NUMENOMICS_NORM_EXACT
                        and lz is not None
                        and true_log_z is not None
                        and math.isfinite(float(lz))
                    )
                    else None
                )
                divs = cres.summary.get("n_divergent", cres.summary.get("n_divergences", cres.summary.get("divergences")))
                cascade_runs.append(
                    {
                        "status": "ok",
                        "seed": s,
                        "wall_s": cres.wall_seconds,
                        "min_ess": ess,
                        "ess_per_s": ess / max(cres.wall_seconds, 1e-6),
                        "log_z_err": lz_err,
                        "divergences": int(divs) if divs is not None else None,
                        "route": cres.summary.get("route"),
                        **sc,
                    }
                )
            except Exception as exc:
                cascade_runs.append({"status": "error", "seed": s, "error": str(exc)})

            # 2. BlackJAX NUTS
            try:
                nres = run_blackjax_nuts(lp_fn, dim, key_s, n_warmup=400, n_samples=500, n_chains=4)
                sc = _score_draws(
                    draws=nres["draws"],
                    log_weights=None,
                    ref_mu=ref_mu,
                    ref_sd=ref_sd,
                    pdb_model=pdb_model,
                    mode_centers=mode_centers,
                    true_weights=true_weights,
                )
                nuts_runs.append(
                    {
                        "status": "ok",
                        "seed": s,
                        "wall_s": nres["wall_s"],
                        "min_ess": nres["min_ess"],
                        "ess_per_s": nres["min_ess"] / max(nres["wall_s"], 1e-6),
                        "log_z_err": None,
                        "divergences": nres["divergences"],
                        **sc,
                    }
                )
            except Exception as exc:
                nuts_runs.append({"status": "error", "seed": s, "error": str(exc)})

            # 3. BlackJAX Multi-Path Pathfinder
            try:
                pres = run_blackjax_multipathfinder(lp_fn, dim, key_s, num_paths=8, num_samples=1024)
                sc = _score_draws(
                    draws=pres["draws"],
                    log_weights=pres.get("log_w_norm"),
                    ref_mu=ref_mu,
                    ref_sd=ref_sd,
                    pdb_model=pdb_model,
                    mode_centers=mode_centers,
                    true_weights=true_weights,
                )
                lz = pres.get("log_z_hat")
                lz_err = abs(float(lz) - true_log_z) if (lz is not None and true_log_z is not None and math.isfinite(float(lz))) else None
                ess = float(pres.get("ess", 0.0))
                pf_runs.append(
                    {
                        "status": "ok",
                        "seed": s,
                        "wall_s": pres["wall_s"],
                        "min_ess": ess,
                        "ess_per_s": ess / max(pres["wall_s"], 1e-6),
                        "log_z_err": lz_err,
                        "divergences": 0,
                        **sc,
                    }
                )
            except Exception as exc:
                pf_runs.append({"status": "error", "seed": s, "error": str(exc)})

        results[name] = {
            "dim": dim,
            "cascade": _agg_runs(cascade_runs),
            "blackjax_nuts": _agg_runs(nuts_runs),
            "blackjax_pathfinder": _agg_runs(pf_runs),
        }

    # Crisp summary table
    print("\n" + "=" * 108)
    print("10-TARGET PAPER BAKEOFF SUMMARY (Median across seeds; warm wall time)")
    print("=" * 108)
    hdr = f"{'Target':<26} {'Method':<20} {'Wall(s)':>8} {'MinESS':>8} {'ESS/s':>8} {'logZ_err':>9} {'TVD':>7} {'z_err':>7} {'Div':>5} {'Route'}"
    print(hdr)
    print("-" * len(hdr))
    for name, entry in results.items():
        for mkey, mlabel in (
            ("cascade", "CascadeFFI"),
            ("blackjax_nuts", "BlackJAX-NUTS"),
            ("blackjax_pathfinder", "BlackJAX-PF"),
        ):
            m = entry[mkey]
            if m.get("status") != "ok":
                print(f"{name:<26} {mlabel:<20} ERROR")
                continue
            route = m["routes"][0] if m.get("routes") else "-"
            fmt = lambda v, w: f"{v:>{w}.3f}" if v is not None else f"{'-':>{w}}"
            print(
                f"{name:<26} {mlabel:<20} {fmt(m['wall_s'], 8)} {fmt(m['min_ess'], 8)} "
                f"{fmt(m['ess_per_s'], 8)} {fmt(m['log_z_err'], 9)} {fmt(m['mode_tvd'], 7)} "
                f"{fmt(m['z_err'], 7)} {fmt(m['divergences'], 5)} {route}"
            )
    print("=" * 108 + "\n", flush=True)

    payload = {
        "schema_version": "v1-colab-paper-bakeoff",
        "generated_at": _utc_now(),
        "lib_path": str(lib_path),
        "cpu": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "n_seeds": N_SEEDS,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "targets": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote paper bakeoff results to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
