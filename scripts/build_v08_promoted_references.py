#!/usr/bin/env python3
"""Build Grade B split-half verified references and compact chain pools for promoted v0.8 models.

Models:
  1. `diamonds` (already Grade B in PosteriorDB -> build `pdb_diamonds.npz` from pinned submodule).
  2. `radon_variable_intercept_slope_noncentered` (N=919, J=85, D=175 -> rebuild Grade C -> Grade B
     using 24 independent CmdStan chains with disjoint PCA pilot slice so both eval halves are
     strictly out-of-sample, plus compact `pdb_radon_variable_intercept_slope_noncentered.npz`).
  3. `bym2_offset_only` (N=1921, N_edges=5461, D=3845 -> rebuild Grade C -> Grade B using 24
     independent CmdStan chains with disjoint PCA pilot slice, plus compact
     `pdb_bym2_offset_only.npz`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval.diagnostics import rank_normalized_split_rhat
from apin_eval.posteriordb_targets import POOL_DIR
from harness import models, reference


def build_diamonds_pool() -> dict[str, Any]:
    """Build `models/reference/posteriordb/pdb_diamonds.npz` from the pinned posteriordb submodule."""
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    m = models.load()["diamonds"]
    source = "diamonds-diamonds"
    zip_path = reference.PDB / f"reference_posteriors/draws/draws/{source}.json.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"missing {zip_path}; initialize upstream/posteriordb")
    with zipfile.ZipFile(zip_path) as archive:
        rows = json.loads(archive.read(f"{source}.json"))
    ref = reference.load("diamonds")
    assert ref is not None
    assert not reference.disputed(ref).any(), "diamonds reference has split-half disputes"
    names = ref.names
    keys = {reference.stan_name(k): k for k in rows[0]}
    chains = np.stack([np.column_stack([row[keys[n]] for n in names]) for row in rows]).astype(np.float32)
    out = POOL_DIR / "pdb_diamonds.npz"
    np.savez_compressed(out, chains=chains, param_names=names)
    assert out.stat().st_size <= 1_048_576, f"{out} exceeds 1 MiB: {out.stat().st_size}"
    return {
        "model": "diamonds",
        "pool_path": str(out),
        "shape": list(chains.shape),
        "bytes": out.stat().st_size,
        "disputed": int(reference.disputed(ref).sum()),
    }


def bym2_canonical_scoring_names(n_tracts: int = 1921, n_grid: int = 20) -> list[str]:
    """Canonical 43D scoring subspace for 3845D `bym2_offset_only`:
    all 3 global hyperparameters (`beta0`, `sigma`, `rho`) plus 20 evenly-spaced
    heterogeneous (`theta.k`) and 20 evenly-spaced spatial (`phi.k`) tract effects.

    Every entry is an exact Stan `parameters`-block name present in `models/reference/bym2_offset_only.json`,
    enabling full unshrunk covariance whitening (`M=2500 >> D+2=45`) and `< 0.05 SD` drift within 1 MiB.
    """
    idx = np.linspace(1, int(n_tracts), int(n_grid), dtype=int).tolist()
    return ["beta0", "sigma", "rho", *[f"theta.{k}" for k in idx], *[f"phi.{k}" for k in idx]]


def rebuild_local_grade_b(
    model_name: str,
    *,
    chains: int = 24,
    warmup: int = 2000,
    samples: int = 5000,
    thin: int = 5,
    adapt_delta: float = 0.95,
    seed: int = 202608,
    parallel_chains: int = 24,
    pool_chains: int = 10,
    pool_draws_per_chain: int = 250,
    pool_dtype: Any = np.float32,
    pool_param_names: list[str] | None = None,
) -> dict[str, Any]:
    """Sample `model_name` with CmdStan, verify 0 disputes + 0 divs, write ref JSON + compact pool."""
    import cmdstanpy

    from apin_eval.stan_toolchain import STANC_ARGS, tuned_tree

    allm = models.load()
    m = allm[model_name]
    data_path = m.data_file(fetch=True)

    stock_cmdstan = Path(cmdstanpy.cmdstan_path())
    tuned = tuned_tree(stock_cmdstan)
    cmdstanpy.set_cmdstan_path(str(tuned))

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"apin-ref-{model_name}-") as td:
        stan_copy = Path(td) / m.stan_file.name
        stan_copy.write_bytes(m.stan_file.read_bytes())
        cm = cmdstanpy.CmdStanModel(
            stan_file=str(stan_copy),
            stanc_options={"O1": True} if "--O1" in STANC_ARGS else None,
        )
        compile_s = time.perf_counter() - t0
        t_s0 = time.perf_counter()
        fit = cm.sample(
            data=str(data_path),
            chains=int(chains),
            parallel_chains=min(int(parallel_chains), int(chains)),
            iter_warmup=int(warmup),
            iter_sampling=int(samples),
            thin=int(thin),
            adapt_delta=float(adapt_delta),
            seed=int(seed),
            show_progress=False,
            show_console=False,
        )
        wall_s = time.perf_counter() - t_s0

        # Extract draws for parameters-block variables in BridgeStan parameter order.
        import bridgestan as bs

        from harness import stan_library

        lib = stan_library.library(m.stan_file, ROOT / "build")
        bsm = bs.StanModel(str(lib), str(data_path), warn=False, capture_stan_prints=True)
        param_names = list(bsm.param_names(include_tp=False, include_gq=False))

        # fit.draws(inc_warmup=False) has shape (n_kept, n_chains, n_cols)
        col_names = list(fit.column_names)
        col_idx = {reference.stan_name(c): i for i, c in enumerate(col_names)}
        raw_draws = fit.draws(inc_warmup=False)  # (N_kept, C, K_all)
        divs = int(np.sum(raw_draws[:, :, col_idx["divergent__"]] > 0.5))
        draws_dict = {
            name: np.asarray(raw_draws[:, :, col_idx[name]], dtype=np.float64)
            for name in param_names
        }
        # Compute exact BridgeStan lp__ matching harness/reference.py convention.
        lp = reference.log_density(m, draws_dict, build_dir=ROOT / "build")

        # Diagnostics on (C, N_kept, D)
        arr_cnd = np.stack([draws_dict[n].T for n in param_names], axis=-1)  # (C, N_kept, D)
        rhat_res = rank_normalized_split_rhat(arr_cnd)
        rhat_max = float(rhat_res.max_rhat)
        ess_vals = [reference._ess_split(draws_dict[n]) for n in param_names]
        ess_min = float(np.nanmin(ess_vals))

        meta = {
            "cmdstan": f"cmdstan {cmdstanpy.cmdstan_version()}",
            "stan_file": f"models/{m.name}.stan",
            "settings": {
                "chains": int(chains),
                "warmup": int(warmup),
                "samples": int(samples),
                "thin": int(thin),
                "adapt_delta": float(adapt_delta),
                "seed": int(seed),
            },
            "checks": {
                "rhat_max": rhat_max,
                "ess_bulk_min": ess_min,
                "divergences": divs,
            },
            "compile_s": round(compile_s, 2),
            "wall_s": round(wall_s, 2),
            "draws": int(arr_cnd.shape[0] * arr_cnd.shape[1]),
            "variables": "parameters block",
            "lp": reference.LP_CONVENTION,
        }
        ref = reference.summarise(draws_dict, lp, model=m.name, source="local", meta=meta)
        disp_mask = reference.disputed(ref)
        n_disputed = int(disp_mask.sum())
        if divs != 0 or n_disputed != 0 or not math.isfinite(rhat_max) or rhat_max > 1.01:
            raise RuntimeError(
                f"{model_name}: failed Grade B gate (divs={divs}, n_disputed={n_disputed}, "
                f"rhat_max={rhat_max:.5f}, ess_min={ess_min:.1f})"
            )
        ref_path = reference.write(ref)

        # Save compact split-half chain pool under models/reference/posteriordb/pdb_<model>.npz
        # Use the last `pool_chains` chains (independent of the pilot slice).
        keep_names = list(pool_param_names) if pool_param_names is not None else list(ref.names)
        keep_idx = [param_names.index(n) for n in keep_names]
        pool_src = arr_cnd[-pool_chains:, :, :][:, :, keep_idx]
        step_idx = np.linspace(0, pool_src.shape[1] - 1, min(pool_draws_per_chain, pool_src.shape[1]), dtype=np.int64)
        pool_arr = pool_src[:, step_idx, :].astype(pool_dtype)
        POOL_DIR.mkdir(parents=True, exist_ok=True)
        pool_path = POOL_DIR / f"pdb_{m.name}.npz"
        np.savez_compressed(pool_path, chains=pool_arr, param_names=keep_names)
        assert pool_path.stat().st_size <= 1_048_576, f"{pool_path} exceeds 1 MiB: {pool_path.stat().st_size}"

        return {
            "model": m.name,
            "ref_path": str(ref_path),
            "ref_bytes": ref_path.stat().st_size,
            "pool_path": str(pool_path),
            "pool_shape": list(pool_arr.shape),
            "pool_bytes": pool_path.stat().st_size,
            "divergences": divs,
            "rhat_max": round(rhat_max, 6),
            "ess_min": round(ess_min, 1),
            "disputed": n_disputed,
            "compile_s": round(compile_s, 2),
            "wall_s": round(wall_s, 2),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["diamonds", "radon_variable_intercept_slope_noncentered", "bym2_offset_only"],
    )
    ap.add_argument("--parallel-chains", type=int, default=24)
    args = ap.parse_args()

    results = []
    for name in args.models:
        if name == "diamonds":
            res = build_diamonds_pool()
        elif name == "radon_variable_intercept_slope_noncentered":
            res = rebuild_local_grade_b(
                name,
                chains=24,
                warmup=2000,
                samples=5000,
                thin=5,
                adapt_delta=0.95,
                seed=2026081,
                parallel_chains=args.parallel_chains,
                pool_chains=10,
                pool_draws_per_chain=140,
                pool_dtype=np.float32,
            )
        elif name == "bym2_offset_only":
            res = rebuild_local_grade_b(
                name,
                chains=24,
                warmup=1000,
                samples=2500,
                thin=5,
                adapt_delta=0.95,
                seed=2026082,
                parallel_chains=args.parallel_chains,
                pool_chains=10,
                pool_draws_per_chain=500,
                pool_dtype=np.float32,
                pool_param_names=bym2_canonical_scoring_names(),
            )
        else:
            raise ValueError(f"unknown promoted model {name!r}")
        print(json.dumps(res, indent=2), flush=True)
        results.append(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
