#!/usr/bin/env python3
"""Build gold-standard split-half reference pools for the 7 Friends v0.6 compute-bound targets.

Policy (Cascade v0.6 Sprint Plan M1):
  1. Verify automated log-density parity (`< 1e-10`) between the natural textbook `.stan`
     model and its analytically equivalent reparameterized `.stan` reference model via
     BridgeStan BEFORE sampling.
  2. Sample the reparameterized `.stan` model with 16 chains (`target_accept=0.99`),
     requiring `0` divergences, `max_rhat < 1.002`, `min_ess_bulk > 10_000`, and
     `verify_split_half_agreement` (`n_disputed == 0`).
  3. Map draws back via the exact bijection `u = T(v)` into the natural textbook coordinates,
     compute high-precision reference summaries from the full pool, and save compact split-half
     compressed `.npz` pools under `models/reference/friends/<case_id>.npz` plus an audit JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import bridgestan as bs
import numpy as np
import nutpie

from apin_eval import eval_orchestrator as co
from apin_eval.diagnostics import rank_normalized_split_rhat
from apin_eval.friends_targets import FRIENDS_REF_DIR, verify_split_half_agreement
from apin_eval.friends_v06 import (
    FRIENDS_V06_CASE_IDS,
    FRIENDS_V06_STAN_PROGRAMS,
    friends_v06_bundle_data,
    get_friends_v06_target,
    materialize_friends_v06_reparam_bundle,
    verify_reparam_log_density_parity,
)
from apin_eval.metrics import weighted_spearman_corr


def _fft_ess_1d(x_chains: np.ndarray) -> float:
    """Vehtari et al. (2021) multi-chain split ESS on `(C, N)` array."""
    c, n = x_chains.shape
    half = n // 2
    if half < 4:
        return float(c * n)
    split = np.concatenate([x_chains[:, :half], x_chains[:, half : 2 * half]], axis=0)
    m, n_s = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n_s * np.var(chain_means, ddof=1))
    var_plus = ((n_s - 1.0) / n_s) * W + (1.0 / n_s) * B
    if not math.isfinite(var_plus) or var_plus <= 1e-30:
        return float(m * n_s)

    n_fft = 1 << (2 * n_s - 1).bit_length()
    centered = split - chain_means[:, None]
    f = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=n_fft, axis=1)[:, :n_s] / n_s
    # Geyer's initial positive sequence on combined rho_t = 1 - (W - mean_acov_t) / var_plus
    mean_acov = np.mean(acov, axis=0)
    rho = 1.0 - (W - mean_acov) / var_plus
    rho[0] = 1.0

    # Pairwise sum P_k = rho_{2k} + rho_{2k+1}, stop when P_k < 0 and enforce monotone decreasing
    max_pairs = (n_s - 1) // 2
    p_sum = 0.0
    prev_pair = math.inf
    for k in range(max_pairs):
        pair = float(rho[2 * k] + rho[2 * k + 1])
        if k > 0 and pair < 0.0:
            break
        pair = min(pair, prev_pair)
        prev_pair = pair
        p_sum += pair
    tau = max(1.0, -1.0 + 2.0 * p_sum)
    return float(min(m * n_s, (m * n_s) / tau))


def compute_bulk_ess(chains: np.ndarray) -> np.ndarray:
    """Rank-normalized bulk ESS per coordinate for `(C, N, D)` chains."""
    from scipy.special import ndtri

    c, n, d = chains.shape
    out = np.empty(d, dtype=np.float64)
    total = c * n
    for j in range(d):
        col = chains[:, :, j].reshape(-1)
        order = np.argsort(col, kind="mergesort")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(total)
        z = ndtri((ranks + 0.5) / total).reshape(c, n)
        out[j] = _fft_ess_1d(z)
    return out


def _sample_nutpie_reparam(
    stan_file: Path,
    data_file: Path,
    *,
    chains: int,
    tune: int,
    draws: int,
    cores: int,
    seed: int,
    target_accept: float,
    adaptation: str = "low_rank",
) -> tuple[np.ndarray, int, float]:
    code = stan_file.read_text(encoding="utf-8")
    data = json.loads(data_file.read_text(encoding="utf-8"))
    compiled = nutpie.compile_stan_model(code=code).with_data(**data)
    t0 = time.perf_counter()
    trace = nutpie.sample(
        compiled,
        chains=int(chains),
        tune=int(tune),
        draws=int(draws),
        cores=int(cores),
        seed=int(seed),
        target_accept=float(target_accept),
        adaptation=adaptation,
        progress_bar=False,
    )
    wall = time.perf_counter() - t0
    v_draws = np.asarray(trace.posterior["v"].values, dtype=np.float64)
    div = 0
    if hasattr(trace, "sample_stats") and "diverging" in trace.sample_stats:
        div = int(np.sum(np.asarray(trace.sample_stats["diverging"].values) > 0))
    return v_draws, div, wall


def _sample_cmdstan_reparam_around_map(
    stan_file: Path,
    data_file: Path,
    map_v: np.ndarray,
    *,
    chains: int,
    tune: int,
    draws: int,
    cores: int,
    seed: int,
    target_accept: float,
) -> tuple[np.ndarray, int, float]:
    import cmdstanpy

    model = cmdstanpy.CmdStanModel(stan_file=str(stan_file))
    rng = np.random.default_rng(seed)
    inits = [{"v": (map_v + rng.normal(0.0, 0.05, size=len(map_v))).tolist()} for _ in range(int(chains))]
    t0 = time.perf_counter()
    fit = model.sample(
        data=str(data_file),
        chains=int(chains),
        parallel_chains=int(cores),
        iter_warmup=int(tune),
        iter_sampling=int(draws),
        seed=int(seed),
        adapt_delta=float(target_accept),
        inits=inits,
        show_progress=False,
        show_console=False,
    )
    wall = time.perf_counter() - t0
    v_draws = np.asarray(fit.stan_variable("v"), dtype=np.float64).reshape(int(chains), int(draws), -1)
    divs = int(np.sum(fit.method_variables()["divergent__"]))
    return v_draws, divs, wall


def _find_reparam_map(m_rep: Any, dim: int, seed: int = 2026) -> tuple[np.ndarray, float, float]:
    """Multi-start L-BFGS-B MAP finder in reparameterized coordinates (returns best_v, best_lp, second_mode_lp)."""
    from scipy.optimize import minimize

    def neg_lp_grad(v: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            lp, g = m_rep.log_density_gradient(np.ascontiguousarray(v, dtype=np.float64), propto=False, jacobian=True)
            if not (math.isfinite(lp) and np.all(np.isfinite(g))):
                return 1e30, np.zeros_like(v)
            return -float(lp), -np.asarray(g, dtype=np.float64)
        except Exception:
            return 1e30, np.zeros_like(v)

    rng = np.random.default_rng(seed)
    best_x = np.zeros(dim, dtype=np.float64)
    best_lp = -math.inf
    other_lps: list[float] = []
    for k in range(20):
        x0 = np.zeros(dim, dtype=np.float64) if k == 0 else rng.normal(0.0, 1.0, size=dim)
        res = minimize(neg_lp_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        if math.isfinite(res.fun):
            lp_k = -float(res.fun)
            if lp_k > best_lp:
                if math.isfinite(best_lp) and best_lp < lp_k - 1.0:
                    other_lps.append(best_lp)
                best_lp = lp_k
                best_x = np.asarray(res.x, dtype=np.float64)
            elif lp_k < best_lp - 1.0:
                other_lps.append(lp_k)
    second_lp = max(other_lps) if other_lps else -math.inf
    return best_x, best_lp, second_lp


def build_one_reference(
    case_id: str,
    *,
    out_dir: Path = FRIENDS_REF_DIR,
    chains: int = 16,
    tune: int = 1500,
    draws: int = 2000,
    cores: int = 16,
    seed: int = 202606,
    target_accept: float = 0.99,
    max_store_per_chain: int = 500,
) -> dict[str, Any]:
    t = get_friends_v06_target(case_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"ref-v06-{case_id}-"))

    # 1. Automated BridgeStan log-density parity check BEFORE sampling
    nat_dir = td / "nat"
    nat_dir.mkdir()
    (nat_dir / "model.stan").write_text(FRIENDS_V06_STAN_PROGRAMS[case_id], encoding="utf-8")
    (nat_dir / "data.json").write_text(
        json.dumps(friends_v06_bundle_data(case_id, np.eye(t.dim), np.zeros(t.dim), 0.0, target=t)),
        encoding="utf-8",
    )
    rep_dir = materialize_friends_v06_reparam_bundle(case_id, td / "rep")

    so_nat, _ = co._precompiled_real_so(nat_dir / "model.stan")
    so_rep, _ = co._precompiled_real_so(rep_dir / "model.stan")
    m_nat = bs.StanModel(str(so_nat), str(nat_dir / "data.json"), seed=1)
    m_rep = bs.StanModel(str(so_rep), str(rep_dir / "data.json"), seed=1)

    parity = verify_reparam_log_density_parity(case_id, n_points=32, bs_nat=m_nat, bs_reparam=m_rep, tol=1e-10)
    if not parity["passed"]:
        raise RuntimeError(f"Reparameterized log-density parity FAILED for {case_id}: {parity}")

    # 2. Sample reparameterized Stan model (bump draws/target_accept if needed to meet gold standard)
    map_info: tuple[np.ndarray, float, float] | None = None
    if case_id in ("friends_hmm_regime", "friends_pk_ode_hier"):
        map_info = _find_reparam_map(m_rep, t.dim)
        print(
            f"[{case_id}] MAP lp={map_info[1]:.2f} vs runner-up local mode lp={map_info[2]:.2f} "
            f"(gap={map_info[1]-map_info[2]:.2f} nats)",
            flush=True,
        )
    attempts = [
        (chains, tune, draws, target_accept, seed),
        (chains, max(tune, 2000), max(draws, 6000), max(target_accept, 0.995), seed + 101),
        (chains, max(tune, 2500), max(draws, 10000), max(target_accept, 0.995), seed + 202),
    ]
    best: dict[str, Any] | None = None
    for idx_att, (c_ch, c_tu, c_dr, c_ta, c_sd) in enumerate(attempts):
        print(f"[{case_id}] attempt {idx_att+1}: chains={c_ch} tune={c_tu} draws={c_dr} ta={c_ta} ...", flush=True)
        if map_info is not None:
            v_chains, divs, wall = _sample_cmdstan_reparam_around_map(
                rep_dir / "model.stan",
                rep_dir / "data.json",
                map_info[0],
                chains=c_ch,
                tune=c_tu,
                draws=c_dr,
                cores=min(cores, c_ch),
                seed=c_sd,
                target_accept=c_ta,
            )
        else:
            v_chains, divs, wall = _sample_nutpie_reparam(
                rep_dir / "model.stan",
                rep_dir / "data.json",
                chains=c_ch,
                tune=c_tu,
                draws=c_dr,
                cores=min(cores, c_ch),
                seed=c_sd,
                target_accept=c_ta,
            )
        # Map every draw back via exact bijection u = T(v)
        flat_v = v_chains.reshape(-1, t.dim)
        flat_u = np.empty_like(flat_v)
        for i in range(len(flat_v)):
            flat_u[i], _ = t.reparam_to_natural(flat_v[i])
        u_chains = flat_u.reshape(v_chains.shape)

        rhat_res = rank_normalized_split_rhat(u_chains)
        max_rhat = float(rhat_res.max_rhat)
        ess_bulk = compute_bulk_ess(u_chains)
        min_ess = float(np.min(ess_bulk))
        med_ess = float(np.median(ess_bulk))

        half = c_ch // 2
        pool_a = u_chains[:half].reshape(-1, t.dim)
        pool_b = u_chains[half:].reshape(-1, t.dim)
        sh = verify_split_half_agreement(pool_a, pool_b, chains=u_chains)

        print(
            f"[{case_id}] done in {wall:.1f}s: divs={divs} max_rhat={max_rhat:.5f} "
            f"min_ess={min_ess:.0f} med_ess={med_ess:.0f} split_half_z={sh['max_z']:.2f} disputed={sh['n_disputed']}",
            flush=True,
        )
        cand = {
            "u_chains": u_chains,
            "divs": divs,
            "max_rhat": max_rhat,
            "min_ess": min_ess,
            "med_ess": med_ess,
            "split_half": sh,
            "wall_s": wall,
            "chains": c_ch,
            "tune": c_tu,
            "draws": c_dr,
            "target_accept": c_ta,
        }
        best = cand
        if divs == 0 and max_rhat < 1.002 and min_ess >= 10_000 and sh["agreed"]:
            break

    assert best is not None
    u_chains = best["u_chains"]
    c_ch, c_dr, d = u_chains.shape
    half = c_ch // 2
    full_pool = u_chains.reshape(-1, d)

    # Full-pool summary moments & MCSEs
    ref_mean = full_pool.mean(axis=0)
    ref_sd = full_pool.std(axis=0, ddof=1)
    ref_q05 = np.quantile(full_pool, 0.05, axis=0)
    ref_q95 = np.quantile(full_pool, 0.95, axis=0)
    chain_means = u_chains.mean(axis=1)
    mean_mcse = chain_means.std(axis=0, ddof=1) / math.sqrt(c_ch)
    chain_sds = u_chains.std(axis=1, ddof=1)
    spread_mcse = (chain_sds / np.maximum(ref_sd[None, :], 1e-12)).std(axis=0, ddof=1) / math.sqrt(c_ch)
    tail_a = (u_chains <= ref_q05[None, None, :]).mean(axis=1)
    tail_b = (u_chains <= ref_q95[None, None, :]).mean(axis=1)
    tail_mcse = np.maximum(tail_a.std(axis=0, ddof=1), tail_b.std(axis=0, ddof=1)) / math.sqrt(c_ch)

    # Precompute exact raw, asinh-space, and linear normal-score calibration moments from ALL
    # pre-thinning pool_a draws (disjoint from pool_b) to eliminate Marchenko-Pastur and
    # Hotelling leverage distortion in both WhitenedAsinhTransform and the linear whitener.
    from apin_eval.referee_v2 import AsinhTransform, WhitenedAsinhTransform, fit_linear_calib_stats

    full_pool_a = u_chains[:half].reshape(-1, d)
    calib_mean = full_pool_a.mean(axis=0)
    calib_cov = np.atleast_2d(np.cov(full_pool_a, rowvar=False))
    asinh_fit = AsinhTransform.fit(full_pool_a)
    a_pool_a = asinh_fit.transform(full_pool_a)
    asinh_center = a_pool_a.mean(axis=0)
    asinh_cov = np.atleast_2d(np.cov(a_pool_a, rowvar=False))
    asinh_wh = WhitenedAsinhTransform.fit(
        full_pool_a[:4],
        asinh_stats={
            "medians": asinh_fit.medians,
            "scales": asinh_fit.scales,
            "is_constant": asinh_fit.is_constant,
            "center": asinh_center,
            "cov": asinh_cov,
        },
    )
    z_pool_a = asinh_wh.transform(full_pool_a)
    asinh_radial_thr = np.quantile(np.sqrt(np.sum(z_pool_a * z_pool_a, axis=1)), [0.05, 0.5, 0.95])
    lin_fit = fit_linear_calib_stats(full_pool_a, asinh=asinh_fit)

    # Thin chains cleanly for compact storage while retaining >= 500 draws per half when possible.
    max_npz_bytes = 4_000_000
    thin = max(1, c_dr // max_store_per_chain)
    stored_chains = u_chains[:, ::thin, :][:, :max_store_per_chain, :]
    stored_a = stored_chains[:half].reshape(-1, d)
    stored_b = stored_chains[half:].reshape(-1, d)
    ref_corr = weighted_spearman_corr(stored_a)
    corr_b = weighted_spearman_corr(stored_b)
    iu = np.triu_indices(d, 1)
    corr_mcse = float(np.sqrt(np.mean((ref_corr[iu] - corr_b[iu]) ** 2)) / math.sqrt(2.0)) if d > 1 else 0.0

    out_path = out_dir / f"{case_id}.npz"
    min_per_chain = max(64, math.ceil((max(500, d + 32)) / max(1, half)))
    n_keep = stored_chains.shape[1]
    base_chains = stored_chains
    while n_keep >= min_per_chain:
        idx = np.linspace(0, base_chains.shape[1] - 1, n_keep, dtype=np.int64)
        stored_chains = base_chains[:, idx, :]
        np.savez_compressed(
            out_path,
            chains=stored_chains.astype(np.float32),
            calib_mean=calib_mean,
            calib_cov=calib_cov.astype(np.float32),
            asinh_medians=asinh_fit.medians,
            asinh_scales=asinh_fit.scales,
            asinh_is_constant=asinh_fit.is_constant,
            asinh_center=asinh_center,
            asinh_cov=asinh_cov.astype(np.float32),
            asinh_radial_thr=asinh_radial_thr,
            lin_scale=lin_fit["scale"],
            lin_corr=lin_fit["corr"].astype(np.float32),
            lin_radial_thr=lin_fit["radial_thr"],
            ref_mean=ref_mean,
            ref_sd=ref_sd,
            ref_q05=ref_q05,
            ref_q95=ref_q95,
            ref_corr=ref_corr.astype(np.float16),
            mean_mcse=mean_mcse,
            spread_mcse=spread_mcse,
            tail_mcse=tail_mcse,
            corr_mcse=np.array(corr_mcse, dtype=np.float64),
            split_half_max_z=np.array(best["split_half"]["max_z"], dtype=np.float64),
            split_half_n_disputed=np.array(best["split_half"]["n_disputed"], dtype=np.int64),
            ref_max_rhat=np.array(best["max_rhat"], dtype=np.float64),
            ref_min_ess_bulk=np.array(best["min_ess"], dtype=np.float64),
            ref_divergences=np.array(best["divs"], dtype=np.int64),
            reparam_parity_bs_err=np.array(parity["max_bs_err"], dtype=np.float64),
        )
        sz = out_path.stat().st_size
        if sz <= max_npz_bytes or n_keep == min_per_chain:
            break
        n_keep = max(min_per_chain, int(n_keep * ((max_npz_bytes * 0.95) / sz)))
        if n_keep == idx.size:
            n_keep -= 4

    audit = {
        "case_id": case_id,
        "dim": d,
        "npz_bytes": out_path.stat().st_size,
        "reparam_parity_bs_err": parity["max_bs_err"],
        "reparam_parity_np_err": parity["max_np_err"],
        "chains": best["chains"],
        "tune": best["tune"],
        "draws_per_chain": best["draws"],
        "total_draws": int(best["chains"] * best["draws"]),
        "stored_shape": list(stored_chains.shape),
        "target_accept": best["target_accept"],
        "divergences": best["divs"],
        "max_rhat": round(best["max_rhat"], 6),
        "min_ess_bulk": round(best["min_ess"], 1),
        "median_ess_bulk": round(best["med_ess"], 1),
        "split_half_max_z": round(best["split_half"]["max_z"], 3),
        "split_half_n_disputed": int(best["split_half"]["n_disputed"]),
        "split_half_agreed": bool(best["split_half"]["agreed"]),
        "gold_standard_pass": bool(
            best["divs"] == 0 and best["max_rhat"] < 1.002 and best["min_ess"] >= 10_000 and best["split_half"]["agreed"]
        ),
        "wall_s": round(best["wall_s"], 2),
    }
    return audit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="*", default=list(FRIENDS_V06_CASE_IDS))
    p.add_argument("--chains", type=int, default=16)
    p.add_argument("--tune", type=int, default=1500)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--cores", type=int, default=16)
    p.add_argument("--target-accept", type=float, default=0.99)
    p.add_argument("--out-dir", type=Path, default=FRIENDS_REF_DIR)
    args = p.parse_args()

    audit_path = args.out_dir / "v06_reference_audit.json"
    existing: dict[str, Any] = {}
    if audit_path.is_file():
        existing = json.loads(audit_path.read_text(encoding="utf-8"))

    for cid in args.cases:
        res = build_one_reference(
            cid,
            out_dir=args.out_dir,
            chains=args.chains,
            tune=args.tune,
            draws=args.draws,
            cores=args.cores,
            target_accept=args.target_accept,
        )
        existing[cid] = res
        audit_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"SAVED {cid}: {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
