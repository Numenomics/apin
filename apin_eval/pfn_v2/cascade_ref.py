"""Fast, R-hat/ESS-verified Numenomics Cascade MCMC reference runner & competitor baseline.

Invokes the compiled `numenomics sample --save-fit --json` binary in an isolated temp directory,
parses `numfit/v1` JSON posterior draws, checks convergence (`max_rhat`, `min_ess_bulk`, `divergences`),
and caches deterministic Grade-B references by content hash to avoid recomputation during rapid
Phase 2 prototyping.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _git_common_sibling_bin() -> Path | None:
    """Resolve sibling `numenomics` binary even when running from an isolated git worktree."""
    apin_root = Path(__file__).resolve().parents[2]
    dot_git = apin_root / ".git"
    if dot_git.is_file():
        try:
            text = dot_git.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (apin_root / gitdir).resolve()
                # Worktree gitdir is `<repo>/.git/worktrees/<name>`; common repo parent is 3 levels up
                for parent in gitdir.parents:
                    cand = parent / "numenomics" / "target" / "release" / "numenomics"
                    if cand.is_file():
                        return cand
        except OSError:
            return None
    return None


def resolve_numenomics_bin() -> Path:
    """Locate the compiled `numenomics` CLI binary without hardcoded user paths."""
    env = os.environ.get("NUMENOMICS_BIN")
    if env:
        return Path(env).expanduser().resolve()
    which = shutil.which("numenomics")
    if which:
        return Path(which).resolve()
    sibling = Path(__file__).resolve().parents[3] / "numenomics" / "target" / "release" / "numenomics"
    if sibling.is_file():
        return sibling
    cwd_cand = Path.cwd() / "numenomics" / "target" / "release" / "numenomics"
    if cwd_cand.is_file():
        return cwd_cand
    wt_cand = _git_common_sibling_bin()
    if wt_cand is not None:
        return wt_cand
    return sibling


def has_numenomics_bin() -> bool:
    """Return True iff a compiled `numenomics` CLI binary is available."""
    return resolve_numenomics_bin().is_file()


@dataclass(frozen=True)
class CascadeSampleResult:
    draws: np.ndarray  # (S, len(param_order))
    param_names: tuple[str, ...]
    wall_seconds: float
    sample_ms: float
    divergences: int
    max_rhat: float
    min_ess_bulk: float
    ok: bool


def _binary_signature(binary: Path) -> str:
    try:
        st = binary.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "missing"


def _cache_key(
    num_source: str,
    data: Mapping[str, Any],
    param_order: Sequence[str],
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
    binary_sig: str,
) -> str:
    payload = json.dumps(
        {
            "num_source": num_source,
            "data": data,
            "param_order": list(param_order),
            "chains": int(chains),
            "warmup": int(warmup),
            "draws": int(draws),
            "seed": int(seed),
            "binary_sig": binary_sig,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_cascade_once(
    binary: Path,
    num_source: str,
    data: Mapping[str, Any],
    param_order: Sequence[str],
    *,
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
    timeout: float,
    max_rhat_limit: float,
    min_ess_limit: float,
    max_divergences_frac: float,
) -> CascadeSampleResult:
    with tempfile.TemporaryDirectory(prefix="pfn_cascade_") as td:
        tdir = Path(td)
        model_path = tdir / "model.num"
        data_path = tdir / "data.json"
        fit_path = tdir / "fit.numfit"
        model_path.write_text(num_source, encoding="utf-8")
        data_path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [
                    str(binary),
                    "sample",
                    str(model_path),
                    "--data",
                    str(data_path),
                    "--chains",
                    str(chains),
                    "--warmup",
                    str(warmup),
                    "--draws",
                    str(draws),
                    "--seed",
                    str(seed),
                    "--save-fit",
                    str(fit_path),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"numenomics sample timed out after {timeout:.1f}s") from exc
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"numenomics sample failed (rc={proc.returncode}): {proc.stderr[:600]}"
            )
        stdout_obj = json.loads(proc.stdout)
        fit_obj = json.loads(fit_path.read_text(encoding="utf-8"))

    all_names: list[str] = list(fit_obj["param_names"])
    name_to_idx = {name: i for i, name in enumerate(all_names)}
    missing = [p for p in param_order if p not in name_to_idx]
    if missing:
        raise KeyError(f"requested params {missing} missing from numfit param_names={all_names}")

    raw_draws = np.asarray(fit_obj["draws"], dtype=np.float64)
    col_indices = [name_to_idx[p] for p in param_order]
    ordered = np.ascontiguousarray(raw_draws[:, col_indices], dtype=np.float64)

    summary_map = {s["name"]: s for s in fit_obj.get("summaries", [])}
    rhats = [float(summary_map[p]["rhat"]) for p in param_order if p in summary_map]
    esses = [float(summary_map[p]["ess_bulk"]) for p in param_order if p in summary_map]
    summaries_complete = len(rhats) == len(param_order) and len(esses) == len(param_order)
    max_rhat = max(rhats) if rhats else float("nan")
    min_ess = min(esses) if esses else float("nan")
    divergences = int(fit_obj.get("divergences", stdout_obj.get("divergences", 0)))
    sample_ms = float(stdout_obj.get("sample_ms", wall * 1000.0))
    total_draws = max(1, int(ordered.shape[0]))
    max_div = max(2, int(round(max_divergences_frac * total_draws)))
    ok = (
        bool(np.isfinite(ordered).all())
        and summaries_complete
        and math.isfinite(max_rhat)
        and math.isfinite(min_ess)
        and max_rhat <= max_rhat_limit
        and min_ess >= min_ess_limit
        and divergences <= max_div
    )
    return CascadeSampleResult(
        draws=ordered,
        param_names=tuple(param_order),
        wall_seconds=wall,
        sample_ms=sample_ms,
        divergences=divergences,
        max_rhat=max_rhat,
        min_ess_bulk=min_ess,
        ok=ok,
    )


def sample_numenomics_cascade(
    num_source: str,
    data: Mapping[str, Any],
    param_order: Sequence[str],
    *,
    chains: int = 4,
    warmup: int = 500,
    draws: int = 500,
    seed: int = 42,
    timeout: float = 60.0,
    cache_dir: Path | str | None = None,
    strict_convergence: bool = False,
    max_rhat_limit: float = 1.05,
    min_ess_limit: float = 100.0,
    max_divergences_frac: float = 0.02,
    retry_on_nonconvergence: bool = True,
) -> CascadeSampleResult:
    """Run compiled Numenomics Cascade MCMC on a `.num` model and return ordered `(S, d)` draws."""
    binary = resolve_numenomics_bin()
    bin_sig = _binary_signature(binary)
    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(num_source, data, param_order, chains, warmup, draws, seed, bin_sig)
        cache_path = cdir / f"cascade_{key[:24]}.npz"
        if cache_path.is_file():
            loaded = np.load(cache_path, allow_pickle=False)
            meta = json.loads(str(loaded["meta_json"]))
            cached_res = CascadeSampleResult(
                draws=np.array(loaded["draws"], dtype=np.float64),
                param_names=tuple(param_order),
                wall_seconds=float(meta["wall_seconds"]),
                sample_ms=float(meta["sample_ms"]),
                divergences=int(meta["divergences"]),
                max_rhat=float(meta["max_rhat"]),
                min_ess_bulk=float(meta["min_ess_bulk"]),
                ok=bool(meta["ok"]),
            )
            if not strict_convergence or cached_res.ok:
                return cached_res

    if not binary.is_file():
        raise FileNotFoundError(
            f"compiled numenomics binary not found at {binary}; set NUMENOMICS_BIN"
        )

    res = _run_cascade_once(
        binary,
        num_source,
        data,
        param_order,
        chains=chains,
        warmup=warmup,
        draws=draws,
        seed=seed,
        timeout=timeout,
        max_rhat_limit=max_rhat_limit,
        min_ess_limit=min_ess_limit,
        max_divergences_frac=max_divergences_frac,
    )
    if not res.ok and retry_on_nonconvergence:
        res_retry = _run_cascade_once(
            binary,
            num_source,
            data,
            param_order,
            chains=chains,
            warmup=warmup * 2,
            draws=draws * 2,
            seed=seed + 17,
            timeout=timeout * 1.5,
            max_rhat_limit=max_rhat_limit,
            min_ess_limit=min_ess_limit,
            max_divergences_frac=max_divergences_frac,
        )
        if res_retry.ok or (
            math.isfinite(res_retry.max_rhat)
            and (not math.isfinite(res.max_rhat) or res_retry.max_rhat < res.max_rhat)
        ):
            res = res_retry

    if strict_convergence and not res.ok:
        raise RuntimeError(
            f"Cascade reference failed convergence gate: max_rhat={res.max_rhat:.4f}, "
            f"min_ess={res.min_ess_bulk:.1f}, divergences={res.divergences}"
        )

    if cache_path is not None:
        meta = {
            "wall_seconds": res.wall_seconds,
            "sample_ms": res.sample_ms,
            "divergences": res.divergences,
            "max_rhat": res.max_rhat,
            "min_ess_bulk": res.min_ess_bulk,
            "ok": res.ok,
        }
        tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{time.time_ns()}.tmp.npz")
        np.savez_compressed(tmp, draws=res.draws, meta_json=json.dumps(meta))
        tmp.replace(cache_path)

    return res


# ---------------------------------------------------------------------------
# Vetted `.num` model templates for Grade-B Cascade MCMC references
# ---------------------------------------------------------------------------

NUM_HIERARCHICAL_FUNNEL = """model hier_funnel[G, Obs](
    y: real[Obs],
    group: index[G][Obs],
    sigma_obs: positive
) {
    mu ~ normal(0, 2)
    log_tau ~ normal(0, 0.75)
    tau = exp(log_tau)
    plate g in G {
        z[g] ~ normal(0, 1)
    }
    theta = mu + tau * z
    plate i in Obs {
        observe y[i] ~ normal(theta[group[i]], sigma_obs)
    }
    emit theta_out = theta
}
"""

NUM_LOGISTIC_REGRESSION = """model logistic_regr[N, D](
    X: real[N, D],
    y: int[N],
    prior_sd: positive
) {
    beta: real[D] ~ normal(0, prior_sd)
    plate i in N {
        observe y[i] ~ bernoulli_logit(dot(X[i], beta))
    }
}
"""

NUM_SPARSE_HORSESHOE = """model sparse_horseshoe[N, D](
    X: real[N, D],
    y: real[N],
    sigma_obs: positive,
    tau0: positive
) {
    tau: positive ~ half_cauchy(tau0)
    c_aux: positive ~ inv_gamma(2.0, 2.0)
    c2 = 4.0 * c_aux
    plate j in D {
        lam[j]: positive ~ half_cauchy(1.0)
        z[j] ~ normal(0, 1)
    }
    lam_tilde = sqrt(c2 * lam * lam / (c2 + tau * tau * lam * lam))
    beta = tau * lam_tilde * z
    plate i in N {
        observe y[i] ~ normal(dot(X[i], beta), sigma_obs)
    }
    emit beta_out = beta
}
"""

NUM_STUDENT_T_REGRESSION = """model student_t_regr[N, D](
    X: real[N, D],
    y: real[N],
    nu: positive,
    sigma_obs: positive,
    prior_sd: positive
) {
    beta: real[D] ~ normal(0, prior_sd)
    plate i in N {
        observe y[i] ~ student_t(nu, dot(X[i], beta), sigma_obs)
    }
}
"""

NUM_MISSING_MAR_REGRESSION = """model missing_mar_regr[N, D](
    X_cond: real[N, D],
    C_chol: real[N, D, D],
    y: real[N],
    sigma_obs: positive,
    prior_sd: positive
) {
    beta: real[D] ~ normal(0, prior_sd)
    plate i in N {
        mu_i = dot(X_cond[i], beta)
        v_i = C_chol[i] @ beta
        sd_i = sqrt(sigma_obs * sigma_obs + dot(v_i, v_i))
        observe y[i] ~ normal(mu_i, sd_i)
    }
}
"""

NUM_HIER_BINOMIAL_GLMM = """model hier_binomial_glmm[G](
    n_trials: int[G],
    k_success: int[G]
) {
    mu ~ normal(0, 2.5)
    log_tau ~ normal(-0.5, 0.75)
    tau = exp(log_tau)
    plate g in G {
        z[g] ~ normal(0, 1)
    }
    eta = mu + tau * z
    plate g in G {
        observe k_success[g] ~ binomial_logit(n_trials[g], eta[g])
    }
    emit eta_out = eta
}
"""
