"""Regression tests for Competitor Failure Audit — Bucket A (Shard 1: Stan/Rust NUTS peers).

Covers all 6 confirmed fixes:
- A1: CmdStan `treedepth__` and `_meter.py` `maxdepth_reached` parsing, propagation through
  `eval_orchestrator`, and `MaxTD` rendering in `run_friends_v06_bakeoff.format_gap_table`.
- A2: Honest `walnutpie` `diag_clean=None` / `N/A (no divs)` when `divs_unreported=True`
  and converged (`Rhat <= 1.05`).
- A3: `divergences=None` (never `0`) on crash/timeout in `nutpie_adapter`, `cmdstan`, `stanli`.
- A4: `median_evals=None` (rendered as `—`, never `0`) when `eval_vals` is empty.
- A5: Split `"error"` / `"timeout"` out of `reliability="silent_fail"` in `referee_v2`,
  `eval_orchestrator`, `frontier_eval`, and `run_friends_v06_bakeoff`.
- Minor: Strict BLAS/OMP single-thread parity (`*_NUM_THREADS=1`) in `cmdstan.py`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apin_eval import eval_orchestrator as co
from apin_eval.baselines import _meter, cmdstan as cs, nutpie_adapter, stanli
from apin_eval.frontier_stan import materialize_salted_frontier_bundle
from apin_eval.referee_v2 import aggregate_reliability, run_diagnostics
from scripts.run_friends_v06_bakeoff import format_gap_table


# ---------------------------------------------------------------------------
# A1: max_treedepth_hits & max_treedepth_pct (CmdStan, _meter/nutpie, stanli, orchestrator, table)
# ---------------------------------------------------------------------------


def test_a1_cmdstan_parses_treedepth_default_and_custom_max_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2 warmup rows (with treedepth 10 that must NOT leak into post-warmup hits when save_warmup=True)
    # + 4 post-warmup rows with treedepths [5, 10, 8, 10] per chain.
    def fake_run_pg(cmd: list[str], *, env: Any = None, timeout: float = 0.0) -> subprocess.CompletedProcess[str]:
        out_arg = next(a for a in cmd if a.startswith("file="))
        out_prefix = Path(out_arg.split("=", 1)[1])
        save_w = "save_warmup=1" in cmd
        rows = (["-1.0,0.8,0.1,10,1023,0,1.0,9.0,9.0"] * 2) if save_w else []
        rows += [
            "-1.0,0.8,0.1,5,31,0,1.0,0.1,0.2",
            "-1.1,0.9,0.1,10,1023,0,1.0,0.3,0.4",
            "-1.2,0.85,0.1,8,255,0,1.0,0.5,0.6",
            "-1.3,0.9,0.1,10,1023,0,1.0,0.7,0.8",
        ]
        body = "\n".join(
            [
                "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,x,y",
                *rows,
                "#  Elapsed Time: 0.10 seconds (Warm-up)",
                "#                0.20 seconds (Sampling)",
            ]
        )
        for ch in (1, 2):
            out_prefix.with_name(f"{out_prefix.stem}_{ch}.csv").write_text(body + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cs, "run_process_group", fake_run_pg)
    exe = tmp_path / "model"
    exe.write_text("", encoding="utf-8")
    stan = tmp_path / "model.stan"
    stan.write_text("parameters { real x; real y; } model { x ~ std_normal(); y ~ std_normal(); }", encoding="utf-8")

    # Default max_treedepth (10): 2 hits/chain * 2 chains = 4 / 8 draws = 50.0%
    sub_def, met_def = cs.run_cmdstan_baseline(
        case_id="exact_bimodal_2d",
        stan_file=stan,
        chains=2,
        warmup=2,
        samples=4,
        save_warmup=True,
        timing_policy="warm",
        cpu_cores_pinned=2,
        prebuilt_binary=exe,
    )
    assert sub_def.status == "ok"
    assert met_def.max_treedepth_hits == 4
    assert met_def.max_treedepth_pct == pytest.approx(50.0)

    # Configured max_treedepth=8: 3 hits/chain (8, 10, 10) * 2 chains = 6 / 8 draws = 75.0%
    sub_custom, met_custom = cs.run_cmdstan_baseline(
        case_id="exact_bimodal_2d",
        stan_file=stan,
        chains=2,
        warmup=2,
        samples=4,
        max_treedepth=8,
        timing_policy="warm",
        cpu_cores_pinned=2,
        prebuilt_binary=exe,
    )
    assert sub_custom.status == "ok"
    assert met_custom.max_treedepth_hits == 6
    assert met_custom.max_treedepth_pct == pytest.approx(75.0)


def test_a1_meter_parses_maxdepth_reached_and_propagates_through_orchestrator_and_table(
    tmp_path: Path,
) -> None:
    # _meter._trace_phase_costs parses boolean & integer maxdepth_reached arrays
    trace = SimpleNamespace(
        sample_stats={
            "n_steps": np.array([[4, 8, 16, 4], [4, 4, 8, 16]]),
            "maxdepth_reached": SimpleNamespace(values=np.array([[False, True, False, False], [True, False, False, True]])),
        }
    )
    costs = _meter._trace_phase_costs(trace, cores=2)
    assert costs["max_treedepth_hits"] == 3
    assert costs["max_treedepth_pct"] == pytest.approx(37.5)

    # Absent maxdepth_reached must not fabricate 0 hits
    trace_none = SimpleNamespace(sample_stats={"n_steps": np.array([[4, 8]])})
    costs_none = _meter._trace_phase_costs(trace_none, cores=1)
    assert "max_treedepth_hits" not in costs_none
    assert "max_treedepth_pct" not in costs_none

    # Propagates through score_cell -> collect -> format_gap_table
    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["nutpie"], n_seeds=2, n_draws=200, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def runner(cell: co.Cell, sdoc: Any, out_dir: Path, pair: Any) -> dict[str, Any]:
        rng = np.random.default_rng(10 + cell.seed)
        hits = 10 if cell.seed == 0 else 20
        return {
            "status": "ok",
            "draws": rng.normal(size=(4, 50, 2)),
            "wall_seconds": 0.2,
            "evals": 2000,
            "divergences": 0,
            "max_treedepth_hits": hits,
            "max_treedepth_pct": 100.0 * hits / 200.0,
        }

    sr = co.run_worker(shard, tmp_path / "w", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    doc = co.collect(plan, [sr])
    pc = doc["per_case"][case]["nutpie"]
    assert pc["seed_max_treedepth_hits"] == [10, 20]
    assert pc["median_max_treedepth_hits"] == pytest.approx(15.0)
    assert pc["seed_max_treedepth_pct"] == [5.0, 10.0]
    assert pc["median_max_treedepth_pct"] == pytest.approx(7.5)

    md, _ = format_gap_table(doc)
    assert "| MaxTD |" in md
    assert "| 15 (7.5%) |" in md


# ---------------------------------------------------------------------------
# A2: Honest walnutpie diag_clean=None / N/A (no divs) when divs_unreported=True
# ---------------------------------------------------------------------------


def test_a2_walnutpie_divs_unreported_converged_renders_na_never_zero_of_four(
    tmp_path: Path,
) -> None:
    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["walnutpie_stan"], n_seeds=2, n_draws=200, n_null=20)
    refs = co.RefereeCache(plan, n_null=20)
    ref = refs.get(case)
    receipt = materialize_salted_frontier_bundle(case, co.bench_salt(plan["plan_id"]), 0, tmp_path / "b0")

    rng = np.random.default_rng(7)
    u_good = rng.normal(size=(4, 50, 2))
    u_good[:, :, 0] += 2.5 * rng.choice([-1.0, 1.0], size=(4, 50))
    z_good = np.linalg.solve(receipt.A, (u_good.reshape(-1, 2) - receipt.b).T).T.reshape(u_good.shape)

    scored = co.score_cell(
        {"status": "ok", "draws": z_good, "wall_seconds": 0.2, "evals": 1000, "divergences": None},
        receipt,
        ref,
        method="walnutpie_stan",
    )
    assert scored["converged"] is True
    assert scored["diag_clean"] is None
    assert scored["divs_unreported"] is True

    # format_gap_table renders "N/A (no divs)" for converged walnutpie, NEVER "0/4"!
    doc = {
        "case_ids": [case],
        "methods": ["walnutpie", "walnutpie_unconv"],
        "per_case": {
            case: {
                "walnutpie": {
                    "n": 4,
                    "status": {"ok": 4},
                    "access_contract": "whitebox",
                    "reliability": "ok",
                    "bias_ess": {"bias_ess": 450.0},
                    "median_wall_s": 0.5,
                    "median_evals": 4000.0,
                    "median_max_rhat": 1.002,
                    "divs_unreported": True,
                    "seed_diag_clean": [None, None, None, None],
                    "seed_max_rhat": [1.001, 1.002, 1.002, 1.003],
                },
                "walnutpie_unconv": {
                    "n": 4,
                    "status": {"ok": 4},
                    "access_contract": "whitebox",
                    "reliability": "flagged",
                    "bias_ess": {"bias_ess": 20.0},
                    "median_wall_s": 0.5,
                    "median_evals": 4000.0,
                    "median_max_rhat": 1.35,
                    "divs_unreported": True,
                    "seed_diag_clean": [False, False, False, False],
                    "seed_max_rhat": [1.3, 1.4, 1.35, 1.32],
                },
            }
        },
    }
    md, _ = format_gap_table(doc)
    lines = md.splitlines()
    wp_line = next(ln for ln in lines if "| `walnutpie` |" in ln)
    wp_bad_line = next(ln for ln in lines if "| `walnutpie_unconv` |" in ln)
    assert "| N/A (no divs) |" in wp_line
    assert "| 0/4 |" not in wp_line
    assert "| 0/4 (no divs) |" in wp_bad_line

    # Direct run_diagnostics with require_divergences=True matches contract.
    diag = run_diagnostics(u_good, divergences=None, require_divergences=True)
    assert diag["converged"] is True
    assert diag["diag_clean"] is None
    assert diag["divs_unreported"] is True


# ---------------------------------------------------------------------------
# A3: divergences=None (never 0) on crash/timeout across adapters
# ---------------------------------------------------------------------------


def test_a3_crash_and_timeout_emit_divergences_none_not_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    exe = tmp_path / "m"
    exe.write_text("", encoding="utf-8")

    # 1. CmdStan timeout -> divergences is None
    def timeout_pg(cmd: list[str], *, env: Any = None, timeout: float = 0.0) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

    monkeypatch.setattr(cs, "run_process_group", timeout_pg)
    sub_t, met_t = cs.run_cmdstan_baseline(
        case_id="c", stan_file=stan, chains=2, warmup=10, samples=10, timing_policy="warm", prebuilt_binary=exe
    )
    assert sub_t.status == "timeout"
    assert met_t.divergences is None
    assert met_t.max_treedepth_hits is None

    # 2. CmdStan crash -> divergences is None
    def crash_pg(cmd: list[str], *, env: Any = None, timeout: float = 0.0) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "segfault")

    monkeypatch.setattr(cs, "run_process_group", crash_pg)
    sub_c, met_c = cs.run_cmdstan_baseline(
        case_id="c", stan_file=stan, chains=2, warmup=10, samples=10, timing_policy="warm", prebuilt_binary=exe
    )
    assert sub_c.status == "crash"
    assert met_c.divergences is None
    assert met_c.max_treedepth_hits is None

    # 3. nutpie / walnutpie _metered_run crash & timeout -> divergences is None
    def boom_crash(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("bridge init failed")

    def boom_timeout(*args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("exceeded budget")

    fake_peer = SimpleNamespace(__version__="0.14.0")
    monkeypatch.setattr(_meter, "run_metered_stan_peer", boom_crash)
    res_np_crash = nutpie_adapter._metered_run(
        "nutpie",
        fake_peer,
        case_id="c",
        stan_file=stan,
        data_file=None,
        meter_so=tmp_path / "missing_meter.so",
        real_so=tmp_path / "real.so",
        max_evals=0,
        run_id=0,
        method_id="nutpie",
        chains=2,
        tune=10,
        draws=10,
        seed=1,
        cpu_cores_pinned=1,
        git_sha=None,
        bridgestan_module=None,
    )
    assert res_np_crash.submission.status == "crash"
    assert res_np_crash.divergences is None

    monkeypatch.setattr(_meter, "run_metered_stan_peer", boom_timeout)
    res_np_to = nutpie_adapter._metered_run(
        "walnutpie",
        fake_peer,
        case_id="c",
        stan_file=stan,
        data_file=None,
        meter_so=tmp_path / "missing_meter.so",
        real_so=tmp_path / "real.so",
        max_evals=0,
        run_id=0,
        method_id="walnutpie",
        chains=2,
        tune=10,
        draws=10,
        seed=1,
        cpu_cores_pinned=1,
        git_sha=None,
        bridgestan_module=None,
    )
    assert res_np_to.submission.status == "timeout"
    assert res_np_to.divergences is None

    # 4. stanli crash -> divergences is None and max_treedepth_hits is None
    class BoomStanli:
        __version__ = "0.1"

        @staticmethod
        def Model(**kw: Any) -> Any:
            raise RuntimeError("compile error")

    sub_sl, met_sl = stanli.run_stanli_baseline(
        case_id="c", stan_file=stan, chains=2, warmup=10, samples=10, stanli_module=BoomStanli
    )
    assert sub_sl.status == "crash"
    assert met_sl.divergences is None
    assert met_sl.max_treedepth_hits is None
    assert met_sl.max_treedepth_pct is None


# ---------------------------------------------------------------------------
# A4: median_evals=None (render `—`, never `0`) when eval_vals is empty
# ---------------------------------------------------------------------------


def test_a4_empty_eval_vals_yields_median_evals_none_and_renders_dash(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"
    plan = co.make_plan((case,), ["cmdstan_diag_e"], n_seeds=2, n_draws=200, n_null=20)
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }
    sr = co.run_worker(
        shard,
        tmp_path / "w",
        method_runner=lambda cell, *_: {
            "status": "ok",
            "draws": np.random.default_rng(cell.seed + 1).normal(size=(4, 50, 2)),
            "wall_seconds": 0.4,
            "evals": None,
            "evals_scope": "sampling_only",
            "sampling_leapfrog_evals": 1200,
            "divergences": 0,
        },
        probe=lambda: 1.0,
        pairs=[(0, None)],
    )
    doc = co.collect(plan, [sr])
    pc = doc["per_case"][case]["cmdstan_diag_e"]
    assert pc["median_evals"] is None

    md, _ = format_gap_table(doc)
    row_line = next(ln for ln in md.splitlines() if "| `cmdstan_diag_e` |" in ln)
    # Last column is Evals — must be `—`, never `0`
    cells = [c.strip() for c in row_line.strip().strip("|").split("|")]
    assert cells[-1] == "—"


# ---------------------------------------------------------------------------
# A5: Split "error" / "timeout" out of reliability="silent_fail"
# ---------------------------------------------------------------------------


def test_a5_crash_and_timeout_never_classified_as_silent_fail(tmp_path: Path) -> None:
    case = "exact_bimodal_2d"
    # n_null=120 ensures finite 1-alpha/5=0.99 conformal thresholds (ceil(121*0.99)=120 <= 120).
    plan = co.make_plan((case,), ["crashed", "timed_out", "genuine_silent"], n_seeds=2, n_draws=200, n_null=120)
    refs = co.RefereeCache(plan, n_null=20)
    ref = refs.get(case)

    # Direct RefereeV2.evaluate_run checks
    v_to = ref.evaluate_run(None, None, run_status="timeout", abstain_reason="exceeded 300s")
    assert v_to.reliability == "timeout"
    v_cr = ref.evaluate_run(None, None, run_status="crash", abstain_reason="segfault")
    assert v_cr.reliability == "error"
    v_none_to = ref.evaluate_run(None, None, abstain_reason="CmdStan timed out after 300s")
    assert v_none_to.reliability == "timeout"
    v_none_err = ref.evaluate_run(None, None, abstain_reason="worker crashed")
    assert v_none_err.reliability == "error"

    # bias_ess preserves timeout / error reliability instead of overwriting with silent_fail
    rep_to = ref.bias_ess([v_to])
    assert rep_to.reliability == "timeout"
    rep_cr = ref.bias_ess([v_cr])
    assert rep_cr.reliability == "error"

    # aggregate_reliability keeps timeout/error separate from silent_fail even with bias_ess <= 2
    assert aggregate_reliability(["ok", "timeout"], 0.0) == "timeout"
    assert aggregate_reliability(["ok", "error"], 0.0) == "error"
    assert aggregate_reliability(["timeout", "error"], 0.0) == "error"
    assert aggregate_reliability(["timeout", "silent_fail"], 50.0) == "silent_fail"

    # End-to-end orchestrator score_cell -> collect
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    def runner(cell: co.Cell, *_: Any) -> dict[str, Any]:
        if cell.method == "crashed":
            return {"status": "crash", "draws": None, "wall_seconds": 0.1, "evals": 0, "error": "boom"}
        if cell.method == "timed_out":
            return {"status": "timeout", "draws": None, "wall_seconds": 300.0, "evals": 0, "error": "timed out"}
        # Genuine silent failure: completed with finite draws, tight R-hat (<= 1.005), 0 divs, wrong mean
        # Mirror each chain's first half into its second half so split-Rhat is ~1.000 deterministically.
        rng = np.random.default_rng(100 + cell.seed)
        half = rng.normal(loc=50.0, scale=0.01, size=(1, 25, 2))
        chain_base = np.concatenate([half, half], axis=1)
        draws = np.repeat(chain_base, 4, axis=0) + rng.normal(0.0, 1e-7, size=(4, 50, 2))
        return {
            "status": "ok",
            "draws": draws,
            "wall_seconds": 0.1,
            "evals": 500,
            "divergences": 0,
        }

    sr = co.run_worker(shard, tmp_path / "w", method_runner=runner, probe=lambda: 1.0, pairs=[(0, None)])
    doc = co.collect(plan, [sr])
    pc = doc["per_case"][case]

    assert pc["crashed"]["reliability"] == "error"
    assert pc["crashed"]["seed_reliability"] == ["error", "error"]
    assert pc["timed_out"]["reliability"] == "timeout"
    assert pc["timed_out"]["seed_reliability"] == ["timeout", "timeout"]
    assert pc["genuine_silent"]["reliability"] == "silent_fail"

    # format_gap_table silent_flags must ONLY include genuine_silent, NEVER crashed or timed_out!
    _, silent_flags = format_gap_table(doc)
    flagged_methods = {f["method"] for f in silent_flags}
    assert "crashed" not in flagged_methods
    assert "timed_out" not in flagged_methods
    assert "genuine_silent" in flagged_methods


# ---------------------------------------------------------------------------
# Minor: Strict BLAS/OMP thread parity in cmdstan.py
# ---------------------------------------------------------------------------


def test_minor_cmdstan_pins_blas_and_omp_threads_to_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_envs: list[dict[str, str]] = []

    def fake_run_pg(cmd: list[str], *, env: Any = None, timeout: float = 0.0) -> subprocess.CompletedProcess[str]:
        seen_envs.append(dict(env or {}))
        out_arg = next(a for a in cmd if a.startswith("file="))
        out_prefix = Path(out_arg.split("=", 1)[1])
        body = (
            "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,x\n"
            "-1.0,0.9,0.1,2,3,0,1.0,0.1\n"
            "-1.1,0.9,0.1,2,3,0,1.0,0.2\n"
        )
        for ch in (1, 2):
            out_prefix.with_name(f"{out_prefix.stem}_{ch}.csv").write_text(body, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cs, "run_process_group", fake_run_pg)
    exe = tmp_path / "model"
    exe.write_text("", encoding="utf-8")
    stan = tmp_path / "model.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")

    for cores in (1, 4):
        sub, _ = cs.run_cmdstan_baseline(
            case_id="c",
            stan_file=stan,
            chains=2,
            warmup=2,
            samples=2,
            timing_policy="warm",
            cpu_cores_pinned=cores,
            prebuilt_binary=exe,
        )
        assert sub.status == "ok"

    assert len(seen_envs) == 2
    for env in seen_envs:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            assert env[var] == "1", f"expected {var}=1, got {env.get(var)}"
    assert seen_envs[1]["STAN_NUM_THREADS"] == "4"


# ---------------------------------------------------------------------------
# Bucket A2 — Fix 1: pymc_nutpie, v09_* _jax_lane dispatch, native NumPyro, Track 1 orchestrator
# ---------------------------------------------------------------------------


def test_a2_1_run_pymc_nutpie_and_pack_v09_posterior_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval import v09_pymc_jax

    # 1a. pack_v09_posterior_draws handles compound PyMC/NumPyro sites cleanly.
    c, n = 2, 5
    # v09_ucb_admit_glmm from PyMC packed chol (c00=0.5, c10=0.3, c11=0.4 -> s0=0.5, s1=0.5, rho=0.6)
    chol = np.broadcast_to(np.array([0.5, 0.3, 0.4]), (c, n, 3)).copy()
    ucb_pymc = {
        "v_mu0": np.full((c, n), 1.0),
        "v_mu1": np.full((c, n), -0.2),
        "chol": chol,
        "z": np.zeros((c, n, 6, 2)),
    }
    packed_ucb = v09_pymc_jax.pack_v09_posterior_draws("v09_ucb_admit_glmm", ucb_pymc)
    assert packed_ucb.shape == (c, n, 17)
    np.testing.assert_allclose(packed_ucb[:, :, 2], 0.5)
    np.testing.assert_allclose(packed_ucb[:, :, 3], 0.5)
    np.testing.assert_allclose(packed_ucb[:, :, 4], 0.6)

    # v09_ucb_admit_glmm from NumPyro (sigma, L_Rho)
    l_rho = np.broadcast_to(np.array([[1.0, 0.0], [0.6, 0.8]]), (c, n, 2, 2)).copy()
    ucb_np = {
        "v_mu0": np.full((c, n), 1.0),
        "v_mu1": np.full((c, n), -0.2),
        "sigma": np.full((c, n, 2), 0.5),
        "L_Rho": l_rho,
        "z": np.zeros((c, n, 6, 2)),
    }
    np.testing.assert_allclose(v09_pymc_jax.pack_v09_posterior_draws("v09_ucb_admit_glmm", ucb_np), packed_ucb)

    # v09_semi_supervised_hmm: constrained_dim=39 (vs unconstrained_dim=33)
    hmm_post = {
        "transition_prob": np.full((c, n, 3, 3), 1.0 / 3.0),
        "emission_prob": np.full((c, n, 3, 10), 0.1),
    }
    packed_hmm = v09_pymc_jax.pack_v09_posterior_draws("v09_semi_supervised_hmm", hmm_post)
    assert packed_hmm.shape == (c, n, 39)

    # v09_lorenz_bridge from NumPyro (latents_0 + latents_rest)
    spec_lor = v09_pymc_jax.get_v09_spec("v09_lorenz_bridge")
    t_steps = (spec_lor.constrained_dim - 2) // 3
    lor_np = {
        "innovation_scale": np.ones((c, n)),
        "observation_scale": np.ones((c, n)),
        "latents_0": np.zeros((c, n, 3)),
        "latents_rest": np.ones((c, n, t_steps - 1, 3)),
    }
    packed_lor = v09_pymc_jax.pack_v09_posterior_draws("v09_lorenz_bridge", lor_np)
    assert packed_lor.shape == (c, n, spec_lor.constrained_dim)

    # 1b. run_pymc_nutpie compiles, samples, and returns standard orchestrator row with treedepth metrics.
    seen: dict[str, Any] = {}

    class _FakePosterior(dict):
        @property
        def data_vars(self):
            return list(self.keys())

    fake_trace = SimpleNamespace(
        posterior=_FakePosterior(
            early_rate=SimpleNamespace(values=np.full((2, 4), 3.0)),
            late_rate=SimpleNamespace(values=np.full((2, 4), 1.0)),
        ),
        warmup_sample_stats={"n_steps": np.full((2, 4), 5, dtype=np.int64)},
        sample_stats={
            "n_steps": np.full((2, 4), 7, dtype=np.int64),
            "diverging": SimpleNamespace(values=np.array([[0, 1, 0, 0], [0, 0, 0, 0]])),
            "maxdepth_reached": SimpleNamespace(values=np.array([[False, True, False, False], [True, False, False, False]])),
        },
    )

    def fake_compile_pymc(model: Any) -> Any:
        seen["model"] = model
        return "compiled_pymc"

    def fake_sample(compiled: Any, **kw: Any) -> Any:
        seen["compiled"] = compiled
        seen["sample_kw"] = kw
        return fake_trace

    fake_nutpie = SimpleNamespace(compile_pymc_model=fake_compile_pymc, sample=fake_sample)
    row = nutpie_adapter.run_pymc_nutpie(
        case_id="v09_coal_mining_disasters",
        model="pm_model_obj",
        chains=2,
        tune=4,
        draws=4,
        seed=7,
        cpu_cores_pinned=2,
        nutpie_module=fake_nutpie,
    )
    assert row["status"] == "ok"
    assert row["constrained"] is True
    assert row["draws"].shape == (2, 4, 2)
    assert row["divergences"] == 1
    assert row["evals"] == 2 * 4 * (5 + 7)
    assert row["max_treedepth_hits"] == 2
    assert row["max_treedepth_pct"] == pytest.approx(25.0)
    assert row["total_seconds"] == pytest.approx(row["compile_seconds"] + row["wall_seconds"])
    assert seen["compiled"] == "compiled_pymc"
    assert seen["sample_kw"]["cores"] == 2

    # Crash in pymc_nutpie emits divergences=None (never 0) and max_treedepth_hits=None.
    def boom_sample(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("nutpie compile boom")

    row_crash = nutpie_adapter.run_pymc_nutpie(
        case_id="v09_coal_mining_disasters",
        model="pm_model_obj",
        nutpie_module=SimpleNamespace(compile_pymc_model=fake_compile_pymc, sample=boom_sample),
    )
    assert row_crash["status"] == "crash"
    assert row_crash["divergences"] is None
    assert row_crash["max_treedepth_hits"] is None


def test_a2_1_jax_bundle_logp_dispatches_v09_without_keyerror_a(monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval import v09_pymc_jax
    from apin_eval.baselines import _jax_lane

    sentinel = object()
    called: list[tuple[str, Any]] = []

    def fake_build_jax_target(case_id: str, data: Any = None) -> Any:
        called.append((case_id, data))
        return SimpleNamespace(unconstrained_target=lambda: sentinel)

    monkeypatch.setattr(v09_pymc_jax, "build_jax_target", fake_build_jax_target)
    res = _jax_lane.jax_bundle_logp("v09_coal_mining_disasters", {"T": 111})
    assert res is sentinel
    assert called == [("v09_coal_mining_disasters", {"T": 111})]


def test_a2_1_v09_orchestrator_runs_track1_peers_without_stan_or_bridgestan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apin_eval import v09_pymc_jax
    from apin_eval.baselines import _jax_lane, blackjax_nuts_adapter, blackjax_smc_adapter, numenomics_adapter, numpyro_adapter
    from apin_eval.contracts import RunSubmission

    # 1. make_plan accepts v09_pymc_jax split & pymc_nutpie cleanly.
    plan = co.make_plan(
        ("v09_coal_mining_disasters",),
        ["pymc_nutpie", "numpyro", "blackjax_nuts", "blackjax_smc", "numenomics:/fake/worker"],
        n_seeds=1,
        n_draws=40,
        n_null=20,
    )
    assert plan["split"] == "v09_pymc_jax"

    # 2. _run_peer must NEVER call _precompiled_real_so for v09_* cases!
    monkeypatch.setattr(
        co,
        "_precompiled_real_so",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("BridgeStan must not run for v09_*")),
    )
    isolated_calls: list[tuple[str, Any, Any]] = []

    def fake_isolated(m: str, cell: Any, cb: Any, stan_f: Any, data_f: Any, real_so: Any, compile_s: float, **kw: Any) -> dict[str, Any]:
        isolated_calls.append((m, stan_f, real_so))
        return {"status": "ok", "draws": np.ones((2, 10, 2)), "constrained": True, "wall_seconds": 0.1, "evals": 100}

    monkeypatch.setattr(co, "_run_isolated_inproc_peer", fake_isolated)
    native_calls: list[tuple[str, Path]] = []

    def fake_native(**kw: Any) -> dict[str, Any]:
        native_calls.append((kw["case_id"], Path(kw["model_file"])))
        return {
            "status": "ok",
            "draws": np.ones((2, 10, 2)),
            "trace_names": ["early_rate", "late_rate"],
            "wall_seconds": 0.05,
            "evals": 80,
            "diagnostics": {"n_divergent": 0},
        }

    monkeypatch.setattr(numenomics_adapter, "run_numenomics_native", fake_native)

    bundle = co._materialize_v09_bundle("v09_coal_mining_disasters", tmp_path / "v09_b")
    assert not (bundle.out_dir / "model.stan").exists()
    assert bundle.data_file.is_file() and bundle.num_data_file.is_file()

    cb = co.CellBudget.from_plan(plan, co.Cell(**plan["cells"][0]), (0, None))
    for m in ("pymc_nutpie", "numpyro", "blackjax_nuts", "blackjax_smc"):
        cell = co.Cell("b0000-m0", 0, "v09_coal_mining_disasters", 0, m, 0)
        res = co._run_peer(m, cell, cb, bundle.out_dir / "model.stan", bundle.data_file, plan=plan)
        assert res["status"] == "ok"
    assert isolated_calls == [
        ("pymc_nutpie", None, None),
        ("numpyro", None, None),
        ("blackjax_nuts", None, None),
        ("blackjax_smc", None, None),
    ]

    # Native .num numenomics dispatches without BridgeStan!
    cell_num = co.Cell("b0000-m4", 0, "v09_coal_mining_disasters", 0, "numenomics:/fake/worker", 4)
    res_num = co._run_peer("numenomics:/fake/worker", cell_num, cb, bundle.out_dir / "model.stan", bundle.data_file, plan=plan)
    assert res_num["status"] == "ok"
    assert res_num["constrained"] is True
    assert native_calls == [("v09_coal_mining_disasters", v09_pymc_jax.get_v09_spec("v09_coal_mining_disasters").num_file)]

    # Stan-only peer on v09_* cleanly returns unavailable instead of crashing on missing .stan.
    cell_stan = co.Cell("b0000-m5", 0, "v09_coal_mining_disasters", 0, "cmdstan_diag_e", 5)
    res_stan = co._run_peer("cmdstan_diag_e", cell_stan, cb, bundle.out_dir / "model.stan", bundle.data_file, plan=plan)
    assert res_stan["status"] == "unavailable"

    # 3. _exec_inproc_peer_request runs v09_* numpyro (native model) & blackjax_nuts (constrain_fn) without bridgestan!
    seen_np: dict[str, Any] = {}
    monkeypatch.setattr(v09_pymc_jax, "build_numpyro_model", lambda cid, d: ("native_model", cid))

    def fake_run_numpyro(**kw: Any) -> Any:
        seen_np.update(kw)
        x = np.ones((2, 4, 2))
        return numpyro_adapter.JaxPeerRun(
            RunSubmission(kw["case_id"], "numpyro", 0, 0.2, "ok", draws=x.reshape(-1, 2), oracle_counts={"log_density_gradient": 50}, chains=x),
            x, None, _jax_lane.LaneTiming(0.1, 0.2, 0.05),
            SimpleNamespace(extra=()),
            divergences=0, max_treedepth_hits=1, max_treedepth_pct=12.5,
        )

    monkeypatch.setattr(numpyro_adapter, "run_numpyro_nuts", fake_run_numpyro)
    base_req = {
        "case_id": "v09_coal_mining_disasters",
        "cell_seed": 0,
        "stan_file": None,
        "data_file": str(bundle.data_file),
        "real_so": None,
        "n_draws": 8,
        "n_chains": 2,
        "threads": 1,
        "draws_per_chain": 4,
        "warmup": 10,
        "seed": 1,
        "peer_max_evals": 0,
        "package_defaults": False,
    }
    out_np = co._exec_inproc_peer_request({**base_req, "method": "numpyro"})
    assert out_np["status"] == "ok"
    assert out_np["constrained"] is True
    assert out_np["max_treedepth_hits"] == 1
    assert out_np["max_treedepth_pct"] == pytest.approx(12.5)
    assert seen_np["model"] == ("native_model", "v09_coal_mining_disasters")
    assert "logp" not in seen_np or seen_np["logp"] is None

    # blackjax_nuts on v09_* applies u_target.constrain_fn (exp(u) for positive rates!)
    fake_u_target = SimpleNamespace(
        dim=2,
        constrain_fn=lambda u: (np.exp(np.asarray(u, dtype=np.float64)), 0.0),
    )
    monkeypatch.setattr(_jax_lane, "jax_bundle_logp", lambda cid, d: fake_u_target)

    def fake_run_bj(**kw: Any) -> Any:
        x_u = np.zeros((2, 4, 2))  # exp(0) == 1.0 after constrain_fn!
        return numpyro_adapter.JaxPeerRun(
            RunSubmission(kw["case_id"], "blackjax_nuts", 0, 0.2, "ok", draws=x_u.reshape(-1, 2), oracle_counts={"log_density_gradient": 60}, chains=x_u),
            x_u, None, _jax_lane.LaneTiming(0.1, 0.2, 0.05),
            SimpleNamespace(extra=()),
            divergences=0, max_treedepth_hits=2, max_treedepth_pct=25.0,
        )

    monkeypatch.setattr(blackjax_nuts_adapter, "run_blackjax_nuts", fake_run_bj)
    out_bj = co._exec_inproc_peer_request({**base_req, "method": "blackjax_nuts"})
    assert out_bj["status"] == "ok"
    assert out_bj["constrained"] is True
    np.testing.assert_allclose(out_bj["draws"], 1.0)
    assert out_bj["max_treedepth_hits"] == 2
    assert out_bj["max_treedepth_pct"] == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# Bucket A2 — Fixes 2 & 4: blackjax_nuts promotion, max_num_doublings strip, init retry, treedepth
# ---------------------------------------------------------------------------


def test_a2_2_and_4_blackjax_nuts_strips_max_num_doublings_retries_init_and_counts_treedepth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from apin_eval.baselines import blackjax_nuts_adapter as bjn
    from scripts import run_friends_v06_bakeoff as bakeoff

    assert "blackjax_nuts" in bakeoff.CPU_DEFAULT_PEERS
    assert "blackjax_nuts" in co.PEER_METHODS
    assert "blackjax_nuts" in co.BASELINE_METHODS

    seen: dict[str, Any] = {"wa_kw": None, "sample_params": None, "init_evals": 0}

    def fake_wa(alg: Any, logp: Any, *, is_mass_matrix_diagonal: bool = True, target_acceptance_rate: float = 0.8):
        seen["wa_kw"] = {"is_mass_matrix_diagonal": is_mass_matrix_diagonal, "target_acceptance_rate": target_acceptance_rate}

        def _run(k: Any, init_pos: Any, num_steps: int = 10):
            return (
                SimpleNamespace(position=init_pos),
                {"step_size": 0.25, "inverse_mass_matrix": np.ones(2), "max_num_doublings": 10},
            ), SimpleNamespace(info=SimpleNamespace(num_integration_steps=np.full(num_steps, 4)))

        return SimpleNamespace(run=_run)

    def fake_nuts(logp: Any, *, max_num_doublings: int = 10, **params: Any):
        assert "max_num_doublings" not in params
        seen["sample_params"] = dict(params)
        seen["nuts_max_doublings"] = max_num_doublings

        def _step(k: Any, st: Any):
            return st, SimpleNamespace(
                num_integration_steps=1023,
                is_divergent=False,
                num_trajectory_expansions=10,
            )

        return SimpleNamespace(step=_step)

    class _RunDirectXform:
        def __init__(self, fn: Any, is_sample: bool = False):
            self._fn = fn
            self._is_sample = is_sample

        def lower(self, *args: Any):
            if self._is_sample:
                # Verify params passed into pmap(sample).lower() has NO max_num_doublings key!
                assert "max_num_doublings" not in args[1]

            def _exec(*a: Any):
                if not self._is_sample:
                    pos, ks = a
                    res = [self._fn(pos[i], ks[i]) for i in range(len(pos))]
                    return (
                        [r[0] for r in res],
                        {"step_size": np.array([r[1]["step_size"] for r in res]), "inverse_mass_matrix": np.stack([r[1]["inverse_mass_matrix"] for r in res])},
                        np.array([r[2] for r in res]),
                    )
                sts, pars, ks = a
                out_d, out_s, out_div, out_td = [], [], [], []
                for i in range(len(sts)):
                    p_i = {k: v[i] for k, v in pars.items()}
                    d_i, s_i, dv_i, td_i = self._fn(sts[i], p_i, ks[i])
                    out_d.append(d_i)
                    out_s.append(s_i)
                    out_div.append(dv_i)
                    out_td.append(td_i)
                return np.stack(out_d), np.array(out_s), np.array(out_div), np.array(out_td)

            return SimpleNamespace(compile=lambda: _exec)

    pmap_no = {"i": 0}

    def fake_pmap(fn: Any):
        is_sample = (pmap_no["i"] % 2) == 1
        pmap_no["i"] += 1
        return _RunDirectXform(fn, is_sample=is_sample)

    def fake_scan(step_fn: Any, init_st: Any, ks: Any):
        st = init_st
        outs = []
        for k in ks:
            st, y = step_fn(st, k)
            outs.append(y)
        return st, tuple(np.stack([o[j] for o in outs]) for j in range(len(outs[0])))

    fake_jax = SimpleNamespace(
        __version__="0.4.fake",
        config=SimpleNamespace(update=lambda *a, **kw: None),
        devices=lambda: [object(), object()],
        pmap=fake_pmap,
        jit=fake_pmap,
        lax=SimpleNamespace(scan=fake_scan, map=lambda f, x: x),
        random=SimpleNamespace(
            PRNGKey=lambda s: np.array([0, int(s)], dtype=np.uint64),
            split=lambda k, n=2: [np.array([i, int(k[1]) + i], dtype=np.uint64) for i in range(int(n))],
        ),
        tree_util=SimpleNamespace(tree_map=lambda f, t: t),
    )
    fake_bj = SimpleNamespace(__version__="1.2.fake", window_adaptation=fake_wa, nuts=fake_nuts)

    def _imp(name: str):
        if name == "jax":
            return fake_jax
        if name == "jax.numpy":
            return np
        if name == "blackjax":
            return fake_bj
        raise AssertionError(name)

    # First 3 init attempts return non-finite logp/grad; 4th succeeds -> init retry must recover!
    def flaky_cand(x: np.ndarray) -> tuple[float, np.ndarray]:
        seen["init_evals"] += 1
        if seen["init_evals"] <= 3:
            return float("-inf"), np.full_like(x, np.nan)
        return -0.5 * float(np.sum(x ** 2)), -x

    monkeypatch.setattr(bjn, "import_optional", _imp)
    monkeypatch.setattr(bjn, "jax_lp_grad", lambda lp, j: flaky_cand)
    monkeypatch.setattr(bjn, "compile_seconds", lambda *a, **kw: 0.01)

    res = bjn.run_blackjax_nuts(
        case_id="bj_test",
        logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
        dim=2,
        reference_lp_grad=None,
        num_warmup=4,
        num_samples=3,
        num_chains=2,
        seed=1,
        cpu_cores_pinned=2,
        target_accept_prob=0.9,
        is_mass_matrix_diagonal=False,
        max_tree_depth=10,
    )
    assert res.submission.status == "ok"
    assert seen["wa_kw"] == {"is_mass_matrix_diagonal": False, "target_acceptance_rate": 0.9}
    assert seen["nuts_max_doublings"] == 10
    assert seen["init_evals"] >= 5  # 3 rejected + 2 accepted
    # Every draw hit depth 10 -> 2 chains * 3 draws = 6 hits (100.0%)
    assert res.max_treedepth_hits == 6
    assert res.max_treedepth_pct == pytest.approx(100.0)


def test_a2_4_numpyro_native_model_init_retry_and_max_treedepth(monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval.baselines import numpyro_adapter as npa

    seen: dict[str, Any] = {"init_calls": 0, "nuts_args": None, "nuts_kw": None}

    class _FakeMCMC:
        def __init__(self, kernel, *, num_warmup, num_samples, num_chains, progress_bar, chain_method):
            self._n_chains = num_chains
            self._n_samples = num_samples
            self._kernel = kernel

        def warmup(self, key, init_params=None, collect_warmup=True, extra_fields=()):
            seen["warmup_init_params"] = init_params

        def run(self, key, extra_fields=()):
            pass

        def get_extra_fields(self):
            # 2 of 6 draws hit max_tree_depth=10 (>= 1023 steps)
            return {
                "num_steps": np.array([[15, 1023, 31], [1024, 7, 15]], dtype=np.int64),
                "diverging": np.zeros((2, 3), dtype=np.int64),
            }

        def get_samples(self, group_by_chain=True):
            if seen["nuts_args"]:  # native model mode
                return {
                    "early_rate": np.full((2, 3), 2.5),
                    "late_rate": np.full((2, 3), 0.9),
                }
            return np.zeros((2, 3, 2), dtype=np.float64)

    def fake_nuts(*args: Any, **kw: Any) -> Any:
        seen["nuts_args"] = args
        seen["nuts_kw"] = kw
        return ("kernel", args, kw)

    fake_jax = SimpleNamespace(
        __version__="0.4.fake",
        config=SimpleNamespace(update=lambda *a, **kw: None),
        devices=lambda: [object()],
        random=SimpleNamespace(
            PRNGKey=lambda s: np.array([0, int(s)], dtype=np.uint64),
            split=lambda k, n=2: [np.array([i, int(k[1]) + i], dtype=np.uint64) for i in range(int(n))],
        ),
        jit=lambda fn: fn,
        lax=SimpleNamespace(map=lambda fn, xs: xs),
        tree_util=SimpleNamespace(tree_map=lambda f, t: f(t)),
    )
    fake_infer = SimpleNamespace(
        NUTS=fake_nuts,
        MCMC=_FakeMCMC,
        init_to_uniform=lambda radius=2.0: f"init_to_uniform({radius})",
    )
    fake_numpyro = SimpleNamespace(__version__="0.15.fake")

    def _imp(name: str):
        if name == "jax":
            return fake_jax
        if name == "numpyro":
            return fake_numpyro
        if name == "numpyro.infer":
            return fake_infer
        raise AssertionError(name)

    monkeypatch.setattr(npa, "import_optional", _imp)
    monkeypatch.setattr(npa, "compile_seconds", lambda *a, **kw: 0.01)

    # 1. Native model mode on v09_coal_mining_disasters
    def dummy_model() -> None:
        pass

    res_model = npa.run_numpyro_nuts(
        case_id="v09_coal_mining_disasters",
        model=dummy_model,
        dim=2,
        num_warmup=3,
        num_samples=3,
        num_chains=2,
        seed=1,
    )
    assert res_model.submission.status == "ok"
    assert seen["nuts_args"] == (dummy_model,)
    assert seen["nuts_kw"]["init_strategy"] == "init_to_uniform(2.0)"
    assert res_model.draws_chains.shape == (2, 3, 2)
    assert res_model.max_treedepth_hits == 2
    assert res_model.max_treedepth_pct == pytest.approx(round(100.0 * 2 / 6, 4))

    # 2. potential_fn mode retries past non-finite init draws
    def flaky_cand(x: np.ndarray) -> tuple[float, np.ndarray]:
        seen["init_calls"] += 1
        if seen["init_calls"] <= 4:
            return float("nan"), np.zeros_like(x)
        return -0.5 * float(np.sum(x ** 2)), -x

    monkeypatch.setattr(npa, "jax_lp_grad", lambda lp, j: flaky_cand)
    res_lp = npa.run_numpyro_nuts(
        case_id="test_lp",
        logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
        dim=2,
        reference_lp_grad=None,
        num_warmup=3,
        num_samples=3,
        num_chains=2,
        seed=1,
    )
    assert res_lp.submission.status == "ok"
    assert seen["init_calls"] >= 6
    assert res_lp.max_treedepth_hits == 2


# ---------------------------------------------------------------------------
# Bucket A2 — Fix 3: blackjax_smc prior_scale=1.5, final lambda=1.0 mutation, dense inv_mass D<=128
# ---------------------------------------------------------------------------


def test_a2_3_blackjax_smc_prior_scale_final_mutation_and_dense_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    from apin_eval.baselines import blackjax_smc_adapter as smc

    assert smc.DEFAULT_PRIOR_SCALE == pytest.approx(1.5)
    assert smc.DENSE_MASS_MAX_DIM == 128

    seen: dict[str, Any] = {"inv_masses": [], "final_mutate_calls": 0, "final_mutate_logps": []}

    class _FakeRandom:
        @staticmethod
        def PRNGKey(seed: int) -> np.ndarray:
            return np.array([0, int(seed)], dtype=np.uint64)

        @staticmethod
        def split(key: np.ndarray, num: int = 2) -> np.ndarray:
            base = int(key[1]) * 1009 + int(key[0]) * 31 + 7
            return np.array([[i + 1, base + i * 17] for i in range(int(num))], dtype=np.uint64)

        @staticmethod
        def normal(key: np.ndarray, shape: tuple[int, ...], dtype=np.float64) -> np.ndarray:
            rng = np.random.default_rng(int(key[1]) + int(key[0]) * 13)
            return rng.normal(size=shape).astype(dtype)

    def fake_vmap(fn: Any):
        def _mapped(*args: Any):
            return np.stack([fn(*(a[i] for a in args)) for i in range(len(args[0]))])
        return _mapped

    fake_jax = SimpleNamespace(
        __version__="0.4.fake",
        config=SimpleNamespace(update=lambda *a, **kw: None),
        devices=lambda: [object()],
        random=_FakeRandom,
        jit=lambda fn: fn,
        vmap=fake_vmap,
    )

    def _hmc_init(pos: Any, logdensity_fn: Any) -> Any:
        return SimpleNamespace(position=np.asarray(pos, dtype=np.float64))

    def _hmc_kernel(k: Any, st: Any, logdensity_fn: Any, step_size: Any, inv_mass: Any, n_int: int):
        seen["final_mutate_calls"] += 1
        seen["final_mutate_logps"].append(logdensity_fn)
        # Deterministic per-particle jitter simulating one HMC step breaking resampling ties.
        rng = np.random.default_rng(int(k[1]) + int(k[0]) * 17)
        return SimpleNamespace(position=st.position + rng.normal(0.0, 0.05, size=st.position.shape)), None

    def _adaptive_tempered_smc(logprior, loglik, mcmc_kernel, mcmc_init, mcmc_params, resampling_fn, target_ess, num_mcmc_steps=10):
        seen["inv_masses"].append(np.asarray(mcmc_params["inverse_mass_matrix"]))

        def _init(particles):
            arr = np.asarray(particles, dtype=np.float64)
            return SimpleNamespace(particles=arr, weights=np.full(arr.shape[0], 1.0 / arr.shape[0]), tempering_param=0.0)

        def _step(key, st):
            n, d = st.particles.shape
            # Concentrated weights so systematic resampling creates duplicates that final mutation must break.
            pts = np.zeros((n, d), dtype=np.float64)
            pts[0] = 1.0
            w = np.zeros(n, dtype=np.float64)
            w[0] = 1.0
            return SimpleNamespace(particles=pts, weights=w, tempering_param=1.0), SimpleNamespace(
                update_info=SimpleNamespace(acceptance_rate=np.full(n, 0.65))
            )

        return SimpleNamespace(init=_init, step=_step)

    def _systematic(key, weights, num_samples):
        # All particles collapse onto index 0 (100% duplicates before final mutation!)
        return np.zeros(int(num_samples), dtype=np.int64)

    fake_bj = SimpleNamespace(
        __version__="1.2.fake",
        hmc=SimpleNamespace(build_kernel=lambda: _hmc_kernel, init=_hmc_init),
        smc=SimpleNamespace(extend_params=lambda p: p, resampling=SimpleNamespace(systematic=_systematic)),
        adaptive_tempered_smc=_adaptive_tempered_smc,
    )

    def _imp(name: str):
        if name == "jax":
            return fake_jax
        if name == "jax.numpy":
            return np
        if name == "blackjax":
            return fake_bj
        raise AssertionError(name)

    monkeypatch.setattr(smc, "import_optional", _imp)
    monkeypatch.setattr(smc, "jax_lp_grad", lambda lp, j: (lambda x: (0.0, np.zeros_like(x))))
    monkeypatch.setattr(smc, "compile_seconds", lambda *a, **kw: 0.01)

    # 1. D=8 (<= 128): dense (8, 8) SPD inv_mass, prior_scale=1.5 default, final lambda=1.0 mutation breaks ties!
    res_dense = smc.run_blackjax_smc(
        case_id="dense_test",
        logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
        dim=8,
        reference_lp_grad=None,
        n_particles=16,
        num_chains=2,
        num_mcmc_steps=4,
        num_integration_steps=3,
        seed=1,
    )
    assert res_dense.submission.status == "ok"
    extra_dense = dict(res_dense.protocol.extra)
    assert extra_dense["prior_scale"] == "1.5"
    assert extra_dense["mass_matrix"] == "dense"
    assert extra_dense["final_rejuvenation_steps"] == "1"
    assert seen["inv_masses"][0].shape == (8, 8)
    np.testing.assert_allclose(seen["inv_masses"][0], np.eye(8) * (1.5 ** 2))
    # Final mutation ran once per particle per chain (2 * 16 = 32 calls) and broke the duplicate particle ties!
    assert seen["final_mutate_calls"] == 32
    assert len(np.unique(res_dense.draws_chains[0, :, 0])) > 1
    # Gradient eval count includes both tempering steps (2 * 16 * (1 + 4*3)) and final rejuvenation (2 * 16 * (1 + 3)).
    expected_grads = 2 * 16 * (1 + 4 * 3) + 2 * 16 * (1 + 3)
    assert res_dense.submission.oracle_counts["log_density_gradient"] == expected_grads

    # 2. D=129 (> 128): falls back to diagonal (129,) inv_mass.
    seen["inv_masses"].clear()
    res_diag = smc.run_blackjax_smc(
        case_id="diag_test",
        logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
        dim=129,
        reference_lp_grad=None,
        n_particles=8,
        num_chains=1,
        seed=1,
    )
    assert res_diag.submission.status == "ok"
    assert dict(res_diag.protocol.extra)["mass_matrix"] == "diagonal"
    assert seen["inv_masses"][0].shape == (129,)


# ---------------------------------------------------------------------------
# Phase 2 — Astra R1 Fixes (P1 #1, P1 #2, P2 #3, P2 #4, P2 #5) + nutpie_low_rank + *_retry
# ---------------------------------------------------------------------------


def test_p1_1_v09_referee_cache_end_to_end_run_worker_and_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #1: RefereeCache resolves v09_* constrained reference pools for run_worker & collect."""
    rng = np.random.default_rng(2026)
    ref_dir = tmp_path / "v09_refs"
    ref_dir.mkdir()
    # Synthetic constrained-space reference pool for v09_coal_mining_disasters (D=2 positive rates).
    chains = np.exp(rng.normal(loc=[1.1, -0.1], scale=[0.12, 0.12], size=(4, 400, 2)))
    np.savez(ref_dir / "v09_coal_mining_disasters.npz", chains=chains)

    plan = co.make_plan(
        ("v09_coal_mining_disasters",),
        ["pymc_nutpie", "blackjax_nuts"],
        n_seeds=2,
        n_draws=200,
        n_null=40,
        block_split_ref=True,
    )
    plan["v09_ref_dir"] = str(ref_dir)

    def fake_runner(cell: co.Cell, pl: Any, bundle_dir: Path, cpus: Any) -> dict[str, Any]:
        r = np.random.default_rng(cell.seed * 19 + (1 if cell.method == "blackjax_nuts" else 0))
        draws = np.exp(r.normal(loc=[1.1, -0.1], scale=[0.12, 0.12], size=(4, 50, 2)))
        return {
            "status": "ok",
            "draws": draws,
            "constrained": True,
            "wall_seconds": 0.25,
            "compile_seconds": 0.1,
            "evals": 400,
            "divergences": 0,
            "max_treedepth_hits": 0,
            "max_treedepth_pct": 0.0,
        }

    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }
    res = co.run_worker(shard, tmp_path / "work", method_runner=fake_runner, probe=lambda: 1.0, pairs=[(0, None)])
    assert len(res["rows"]) == 4
    assert all(r["status"] == "ok" for r in res["rows"])

    doc = co.collect(plan, [res], block_split_ref=True)
    pc = doc["per_case"]["v09_coal_mining_disasters"]
    for m in ("pymc_nutpie", "blackjax_nuts"):
        assert pc[m]["status"] == {"ok": 2}
        assert pc[m]["bias_ess"] is not None
        assert pc[m]["bias_ess"]["bias_ess"] > 20.0

    # Also works via APIN_V09_REF_DIR env var when plan['v09_ref_dir'] is omitted.
    plan_env = {k: v for k, v in plan.items() if k != "v09_ref_dir"}
    monkeypatch.setenv("APIN_V09_REF_DIR", str(ref_dir))
    rc = co.RefereeCache(plan_env, n_null=20)
    ref = rc.get("v09_coal_mining_disasters")
    assert ref.transform.dim == 2
    a, b = rc.block_references("v09_coal_mining_disasters")
    assert a.shape[0] == 2 and b.shape[0] == 2


def test_p1_2_repack_v09_native_draws_exact_coordinate_identity_all_13_models() -> None:
    """P1 #2: Column-major .num draws & UCB L_Rho repack with exact coordinate identity across all 13 v09 models."""
    from apin_eval.v09_pymc_jax import (
        V09_MODEL_SPECS,
        pack_v09_posterior_draws,
        repack_v09_native_draws,
    )

    n_chains, n_draws = 2, 3

    def _emit_native_col_major(name: str, tensor: np.ndarray) -> tuple[list[str], list[np.ndarray]]:
        """Mirror `native_cascade.rs:1950-1982` exact column-major Stan dotted column emission."""
        val_shape = tensor.shape[2:]
        if not val_shape:
            return [name], [tensor]
        if len(val_shape) == 1:
            n = val_shape[0]
            return [f"{name}.{i + 1}" for i in range(n)], [tensor[:, :, i] for i in range(n)]
        if len(val_shape) == 2:
            rows, cols = val_shape
            names: list[str] = []
            cols_data: list[np.ndarray] = []
            for c in range(cols):
                for r in range(rows):
                    names.append(f"{name}.{r + 1}.{c + 1}")
                    cols_data.append(tensor[:, :, r, c])
            return names, cols_data
        raise AssertionError(f"unexpected rank {val_shape}")

    for spec in V09_MODEL_SPECS:
        cid = spec.case_id
        # Assign strictly unique float values to every (c, n, coord) so ANY permutation/transpose fails!
        canonical_post: dict[str, np.ndarray] = {}
        native_vars: list[tuple[str, np.ndarray]] = []
        counter = 1.0

        def _make_unique(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal counter
            total = int(n_chains * n_draws * int(np.prod(shape) if shape else 1))
            vals = np.arange(counter, counter + total, dtype=np.float64).reshape(n_chains, n_draws, *shape)
            counter += total
            return vals

        if cid == "v09_lorenz_bridge":
            inno = _make_unique(())
            obs = _make_unique(())
            lat = _make_unique((30, 3))
            canonical_post = {"innovation_scale": inno, "observation_scale": obs, "latents": lat}
            native_vars = [("innovation_scale", inno), ("observation_scale", obs), ("latents", lat)]
        elif cid == "v09_semi_supervised_hmm":
            t_mat = _make_unique((3, 3))
            e_mat = _make_unique((3, 10))
            canonical_post = {"transition_prob": t_mat, "emission_prob": e_mat}
            native_vars = [("transition_prob", t_mat), ("emission_prob", e_mat)]
        elif cid == "v09_ucb_admit_glmm":
            v_mu0 = _make_unique(())
            v_mu1 = _make_unique(())
            sigma = _make_unique((2,))
            rho = np.full((n_chains, n_draws), 0.37, dtype=np.float64) + np.arange(n_chains * n_draws).reshape(n_chains, n_draws) * 0.01
            l_rho = np.zeros((n_chains, n_draws, 2, 2), dtype=np.float64)
            l_rho[..., 0, 0] = 1.0
            l_rho[..., 1, 0] = rho
            l_rho[..., 0, 1] = 0.0
            l_rho[..., 1, 1] = np.sqrt(1.0 - rho * rho)
            z = _make_unique((6, 2))
            canonical_post = {
                "v_mu": np.stack([v_mu0, v_mu1], axis=-1),
                "sigma": sigma,
                "rho": rho,
                "z": z,
            }
            native_vars = [
                ("v_mu0", v_mu0),
                ("v_mu1", v_mu1),
                ("sigma", sigma),
                ("L_Rho", l_rho),
                ("z", z),
            ]
        else:
            for pspec in spec.param_specs:
                sh = () if pspec.size == 1 else (pspec.size,)
                t = _make_unique(sh)
                canonical_post[pspec.name] = t
                native_vars.append((pspec.name, t))

        all_names: list[str] = []
        all_cols: list[np.ndarray] = []
        for var_name, tensor in native_vars:
            ns, cs = _emit_native_col_major(var_name, tensor)
            all_names.extend(ns)
            all_cols.extend(cs)
        native_draws = np.stack(all_cols, axis=-1)

        expected = pack_v09_posterior_draws(cid, canonical_post)
        repacked = repack_v09_native_draws(cid, native_draws, all_names)
        assert repacked.shape == (n_chains, n_draws, spec.constrained_dim), cid
        np.testing.assert_array_equal(repacked, expected, err_msg=f"coordinate mismatch on {cid}")

        # Verify column-major matrix models actually WOULD have been permuted without repacking!
        if cid in ("v09_lorenz_bridge", "v09_semi_supervised_hmm"):
            assert not np.array_equal(native_draws, expected), f"{cid} native col-major should differ from row-major"
        if cid == "v09_ucb_admit_glmm":
            assert native_draws.shape[-1] == 20 and repacked.shape[-1] == 17

    # Fail-closed checks: missing trace_names, missing coordinate, wrong dim.
    with pytest.raises(ValueError, match="trace_names"):
        repack_v09_native_draws("v09_lorenz_bridge", np.ones((2, 3, 92)), None)
    with pytest.raises(ValueError, match="expected exact shape \\(30, 3\\)"):
        bad_names = ["innovation_scale", "observation_scale"] + [
            f"latents.{r}.{c}" for c in range(1, 4) for r in range(1, 31) if not (r == 15 and c == 2)
        ]
        repack_v09_native_draws("v09_lorenz_bridge", np.ones((2, 3, len(bad_names))), bad_names)

    # score_cell fails closed on V09Bundle when draws dimension mismatches canonical constrained_dim.
    bundle = co.V09Bundle(
        case_id="v09_ucb_admit_glmm",
        out_dir=Path("/tmp"),
        data_file=Path("/tmp/data.json"),
        num_data_file=Path("/tmp/num_data.json"),
        num_file=Path("/tmp/m.num"),
        dim=17,
        constrained_dim=17,
        param_names=(),
    )
    from apin_eval.frontier_stan import _canonical_target
    from apin_eval.referee_v2 import RefereeSecret, build_exact_referee

    ref = build_exact_referee("exact_bimodal_2d", _canonical_target("exact_bimodal_2d"), 40, RefereeSecret(b"k" * 16), seed=0, n_null=20)
    bad_row = co.score_cell(
        {"status": "ok", "draws": np.ones((2, 10, 20)), "constrained": True, "wall_seconds": 0.1, "evals": 10},
        bundle,
        ref,
    )
    assert bad_row["status"] == "invalid"
    assert bad_row["verdict"]["reliability"] == "error"


def test_p2_3_affirmative_clean_diagnostics_for_silent_fail() -> None:
    """P2 #3: Never classify invalid draws, diag_clean=None, or missing divs as silent_fail."""
    from apin_eval.referee_v2 import RunVerdict, judge_run
    from scripts.run_friends_v06_bakeoff import _seed_diag_clean_for_silent_fail, format_gap_table

    base_bad = RunVerdict(
        status="ok",
        n_draws=200,
        stats={},
        rung_passes={"Coarse": False},
        n_rung=0,
        n_rel=0,
        rung=None,
        reliability="silent_fail",
    )
    # Missing diag_clean or unreported divergences -> flagged, NEVER silent_fail!
    assert judge_run(base_bad, {"diag_clean": None, "converged": None}).reliability == "flagged"
    assert judge_run(base_bad, {"diag_clean": True, "divs_unreported": True, "divergences": None}).reliability == "flagged"
    assert judge_run(base_bad, {"diag_clean": True, "divs_unreported": False, "divergences": None}).reliability == "flagged"
    assert judge_run(base_bad, {"diag_clean": False, "divs_unreported": False, "divergences": 0}).reliability == "flagged"
    # Affirmative clean diagnostics (diag_clean=True, divs_unreported=False, divergences=0) -> silent_fail!
    assert judge_run(base_bad, {"diag_clean": True, "divs_unreported": False, "divergences": 0}).reliability == "silent_fail"

    # Bakeoff silent-fail helper requires affirmative clean diagnostics + real divs == 0.
    assert _seed_diag_clean_for_silent_fail(True, 1.005, 0) is True
    assert _seed_diag_clean_for_silent_fail(None, 1.005, 0) is False
    assert _seed_diag_clean_for_silent_fail(True, 1.005, None) is False
    assert _seed_diag_clean_for_silent_fail(True, 1.005, 0, divs_unreported=True) is False
    assert _seed_diag_clean_for_silent_fail(True, 1.02, 0) is False

    # format_gap_table: neither per-seed missing divs nor aggregate missing divs triggers silent_fail.
    doc = {
        "case_ids": ["c_seed", "c_agg"],
        "methods": ["walnutpie"],
        "per_case": {
            "c_seed": {
                "walnutpie": {
                    "n": 2,
                    "status": {"ok": 2},
                    "bias_ess": {"bias_ess": 4.0},
                    "median_wall_s": 1.0,
                    "median_evals": 1000,
                    "median_max_rhat": 1.002,
                    "median_divs": None,
                    "divs_unreported": True,
                    "seed_diag_clean": [None, None],
                    "seed_max_rhat": [1.001, 1.003],
                    "seed_divs": [None, None],
                    "seed_rung": ["none", "none"],
                    "seed_reliability": ["flagged", "flagged"],
                    "seed_bias_ess": [4.0, 4.0],
                    "reliability": "flagged",
                }
            },
            "c_agg": {
                "walnutpie": {
                    "n": 2,
                    "status": {"ok": 2},
                    "bias_ess": {"bias_ess": 4.0},
                    "median_wall_s": 1.0,
                    "median_evals": 1000,
                    "median_max_rhat": 1.002,
                    "median_divs": None,
                    "divs_unreported": False,
                    "reliability": "flagged",
                }
            },
        },
    }
    _, flags = format_gap_table(doc)
    assert flags == []


def test_p2_4_blackjax_nuts_passes_max_num_doublings_to_window_adaptation_and_strips_before_pmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2 #4: Custom max_tree_depth applies in window_adaptation AND is stripped before pmap(sample)."""
    from apin_eval.baselines import blackjax_nuts_adapter as bjn

    seen: dict[str, Any] = {}

    def fake_wa(
        alg: Any,
        logp: Any,
        *,
        is_mass_matrix_diagonal: bool = True,
        target_acceptance_rate: float = 0.8,
        max_num_doublings: int = 10,
    ):
        seen["wa_max_num_doublings"] = max_num_doublings

        def _run(k: Any, init_pos: Any, num_steps: int = 10):
            return (
                SimpleNamespace(position=init_pos),
                {"step_size": 0.2, "inverse_mass_matrix": np.ones(2), "max_num_doublings": max_num_doublings},
            ), SimpleNamespace(info=SimpleNamespace(num_integration_steps=np.full(num_steps, 2)))

        return SimpleNamespace(run=_run)

    def fake_nuts(logp: Any, *, max_num_doublings: int = 10, **params: Any):
        assert "max_num_doublings" not in params
        seen["sample_max_num_doublings"] = max_num_doublings

        def _step(k: Any, st: Any):
            return st, SimpleNamespace(num_integration_steps=4, is_divergent=False, num_trajectory_expansions=2)

        return SimpleNamespace(step=_step)

    class _Xform:
        def __init__(self, fn: Any, is_sample: bool):
            self._fn = fn
            self._is_sample = is_sample

        def lower(self, *args: Any):
            if self._is_sample:
                assert "max_num_doublings" not in args[1]

            def _exec(*a: Any):
                if not self._is_sample:
                    pos, ks = a
                    res = [self._fn(pos[i], ks[i]) for i in range(len(pos))]
                    return (
                        [r[0] for r in res],
                        {"step_size": np.array([r[1]["step_size"] for r in res]), "inverse_mass_matrix": np.stack([r[1]["inverse_mass_matrix"] for r in res])},
                        np.array([r[2] for r in res]),
                    )
                sts, pars, ks = a
                out = [self._fn(sts[i], {k: v[i] for k, v in pars.items()}, ks[i]) for i in range(len(sts))]
                return tuple(np.stack([o[j] for o in out]) for j in range(4))

            return SimpleNamespace(compile=lambda: _exec)

    calls = {"i": 0}

    def fake_pmap(fn: Any):
        is_sample = (calls["i"] % 2) == 1
        calls["i"] += 1
        return _Xform(fn, is_sample)

    def fake_scan(step_fn: Any, init_st: Any, ks: Any):
        st = init_st
        outs = []
        for k in ks:
            st, y = step_fn(st, k)
            outs.append(y)
        return st, tuple(np.stack([o[j] for o in outs]) for j in range(len(outs[0])))

    fake_jax = SimpleNamespace(
        __version__="0.4.fake",
        config=SimpleNamespace(update=lambda *a, **kw: None),
        devices=lambda: [object(), object()],
        pmap=fake_pmap,
        jit=fake_pmap,
        lax=SimpleNamespace(scan=fake_scan, map=lambda f, x: x),
        random=SimpleNamespace(
            PRNGKey=lambda s: np.array([0, int(s)], dtype=np.uint64),
            split=lambda k, n=2: [np.array([i, int(k[1]) + i], dtype=np.uint64) for i in range(int(n))],
        ),
        tree_util=SimpleNamespace(tree_map=lambda f, t: t),
    )
    fake_bj = SimpleNamespace(__version__="1.2.fake", window_adaptation=fake_wa, nuts=fake_nuts)
    monkeypatch.setattr(bjn, "import_optional", lambda n: fake_jax if n == "jax" else (np if n == "jax.numpy" else fake_bj))
    monkeypatch.setattr(bjn, "jax_lp_grad", lambda lp, j: (lambda x: (-0.5 * float(np.sum(x ** 2)), -x)))
    monkeypatch.setattr(bjn, "compile_seconds", lambda *a, **kw: 0.01)

    res = bjn.run_blackjax_nuts(
        case_id="wa_td_test",
        logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
        dim=2,
        reference_lp_grad=None,
        num_warmup=4,
        num_samples=3,
        num_chains=2,
        seed=1,
        cpu_cores_pinned=2,
        max_tree_depth=12,
        init_radius=0.5,
    )
    assert res.submission.status == "ok"
    assert seen["wa_max_num_doublings"] == 12
    assert seen["sample_max_num_doublings"] == 12


def test_p2_5_meter_requires_complete_per_chain_walnutpie_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 #5: Missing per-chain telemetry in walnutpie returns None (never treats missing chains as 0)."""
    from apin_eval.baselines import _meter

    # 1. _extract_walnutpie_divergences: partial chains or chain count mismatch -> None.
    partial_res = SimpleNamespace(
        chains=[SimpleNamespace(divergences=1), SimpleNamespace()]
    )
    assert _meter._extract_walnutpie_divergences(partial_res, expected_chains=2) is None
    mismatch_res = SimpleNamespace(
        chains=[SimpleNamespace(divergences=1)]
    )
    assert _meter._extract_walnutpie_divergences(mismatch_res, expected_chains=2) is None
    complete_res = SimpleNamespace(
        chains=[SimpleNamespace(divergences=1), SimpleNamespace(divergences=2)]
    )
    assert _meter._extract_walnutpie_divergences(complete_res, expected_chains=2) == 3

    # 2. _run_walnuts_metered treedepth extraction requires ALL chains to expose treedepth telemetry.
    class _FakeMeter:
        path = tmp_path / "libapin_meter.so"

        def reset_counts(self) -> None:
            pass

        def ledger(self) -> dict[str, int]:
            return {"log_density": 0, "log_density_gradient": 100}

    def _run_with_chains(chains_objs: list[Any]) -> Any:
        fake_peer = SimpleNamespace(walnuts_stan=lambda *a, **kw: chains_objs)
        fake_bs = SimpleNamespace(
            StanModel=lambda *a, **kw: SimpleNamespace(param_names=lambda: ["x"])
        )
        return _meter._run_walnuts_metered(
            fake_peer,
            _FakeMeter(),
            tmp_path / "real.so",
            {},
            0.0,
            chains=2,
            tune=5,
            draws=4,
            seed=1,
            cores=1,
            bridgestan_module=fake_bs,
        )

    # Chain 0 has maxdepth_reached, chain 1 is missing it -> must return None (NOT treat chain 1 as 0!).
    partial_td = _run_with_chains(
        [
            SimpleNamespace(raw_parameters=["x"], data=np.ones((4, 1)), maxdepth_reached=np.array([1, 0, 0, 0])),
            SimpleNamespace(raw_parameters=["x"], data=np.ones((4, 1))),
        ]
    )
    assert partial_td.max_treedepth_hits is None
    assert partial_td.max_treedepth_pct is None

    # Both chains report maxdepth_reached -> exact sum & pct!
    complete_td = _run_with_chains(
        [
            SimpleNamespace(raw_parameters=["x"], data=np.ones((4, 1)), maxdepth_reached=np.array([1, 0, 0, 0])),
            SimpleNamespace(raw_parameters=["x"], data=np.ones((4, 1)), maxdepth_reached=np.array([0, 1, 1, 0])),
        ]
    )
    assert complete_td.max_treedepth_hits == 3
    assert complete_td.max_treedepth_pct == pytest.approx(37.5)


def test_part_b_6_nutpie_low_rank_and_pymc_nutpie_low_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """Part B #6: nutpie_low_rank / pymc_nutpie_low_rank version-safe kwargs & registration."""
    from apin_eval.baselines import _meter, nutpie_adapter
    from scripts import run_friends_v06_bakeoff as bakeoff

    assert "nutpie_low_rank" in bakeoff.CPU_DEFAULT_PEERS
    assert "nutpie_low_rank" in co.PEER_METHODS
    assert "nutpie_low_rank" in co.BASELINE_METHODS
    assert "nutpie_low_rank" in co._CAPPED_PEERS
    assert "pymc_nutpie_low_rank" in co._TRACK1_PEERS
    assert co.is_peer_method("nutpie_low_rank")
    assert co.is_peer_method("pymc_nutpie_low_rank")

    # Signature 1: low_rank_modified_mass_matrix=True
    def sample_v1(compiled, *, chains=4, tune=1000, draws=1000, cores=1, seed=1, progress_bar=False,
                  low_rank_modified_mass_matrix=False, target_accept=0.8, maxdepth=10):
        pass

    assert _meter._nutpie_sample_extra_kwargs(sample_v1, low_rank=True, target_accept=0.95, maxdepth=12) == {
        "low_rank_modified_mass_matrix": True,
        "target_accept": 0.95,
        "maxdepth": 12,
    }

    # Signature 2: adaptation="low_rank"
    def sample_v2(compiled, *, chains=4, tune=1000, draws=1000, cores=1, seed=1, progress_bar=False,
                  adaptation="diag", target_accept=0.8, maxdepth=10):
        pass

    assert _meter._nutpie_sample_extra_kwargs(sample_v2, low_rank=True) == {"adaptation": "low_rank"}

    # Signature 3: neither supported -> fail loudly!
    def sample_v3(compiled, *, chains=4, tune=1000, draws=1000, cores=1, seed=1, progress_bar=False):
        pass

    with pytest.raises(RuntimeError, match="low_rank_modified_mass_matrix"):
        _meter._nutpie_sample_extra_kwargs(sample_v3, low_rank=True)

    # End-to-end run_pymc_nutpie(..., low_rank=True) passes low_rank_modified_mass_matrix=True cleanly!
    captured: dict[str, Any] = {}

    def fake_sample(compiled, *, chains=4, tune=1000, draws=1000, cores=1, seed=1, progress_bar=False,
                    low_rank_modified_mass_matrix=False, target_accept=0.8, maxdepth=10):
        captured.update(
            low_rank_modified_mass_matrix=low_rank_modified_mass_matrix,
            target_accept=target_accept,
            maxdepth=maxdepth,
        )
        return SimpleNamespace(
            posterior={
                "early_rate": SimpleNamespace(values=np.ones((2, 4))),
                "late_rate": SimpleNamespace(values=np.full((2, 4), 2.0)),
            },
            sample_stats={
                "diverging": SimpleNamespace(values=np.zeros((2, 4), dtype=bool)),
                "maxdepth_reached": SimpleNamespace(values=np.zeros((2, 4), dtype=bool)),
                "n_steps": SimpleNamespace(values=np.full((2, 4), 3)),
            },
        )

    fake_nutpie = SimpleNamespace(compile_pymc_model=lambda m: ("compiled", m), sample=fake_sample)
    row = nutpie_adapter.run_pymc_nutpie(
        case_id="v09_coal_mining_disasters",
        model="pm_model",
        chains=2,
        tune=4,
        draws=4,
        low_rank=True,
        target_accept=0.95,
        maxdepth=12,
        nutpie_module=fake_nutpie,
    )
    assert row["status"] == "ok"
    assert captured == {"low_rank_modified_mass_matrix": True, "target_accept": 0.95, "maxdepth": 12}

    # _exec_inproc_peer_request forwards low_rank=True for pymc_nutpie_low_rank & nutpie_low_rank!
    seen_pymc: dict[str, Any] = {}
    monkeypatch.setattr(nutpie_adapter, "run_pymc_nutpie", lambda **kw: (seen_pymc.update(kw), {"status": "ok", "draws": np.ones((2, 4, 2)), "wall_seconds": 0.1, "evals": 10})[1])
    out = co._exec_inproc_peer_request({
        "method": "pymc_nutpie_low_rank",
        "case_id": "v09_coal_mining_disasters",
        "cell_seed": 0,
        "stan_file": None,
        "data_file": None,
        "real_so": None,
        "n_draws": 8,
        "n_chains": 2,
        "threads": 1,
        "draws_per_chain": 4,
        "warmup": 10,
        "seed": 1,
        "peer_max_evals": 0,
        "package_defaults": False,
        "target_accept": 0.95,
        "max_treedepth": 12,
    })
    assert out["status"] == "ok"
    assert seen_pymc["low_rank"] is True
    assert seen_pymc["target_accept"] == 0.95
    assert seen_pymc["maxdepth"] == 12


def test_part_b_7_reactive_practitioner_retry_all_branches_and_wall_accounting() -> None:
    """Part B #7: Strictly self-diagnostic Reactive Practitioner Retry (`*_retry`) ladder & accounting."""
    for m in (
        "cmdstan_diag_e_retry",
        "cmdstan_dense_e_retry",
        "nutpie_retry",
        "nutpie_low_rank_retry",
        "numpyro_retry",
        "blackjax_nuts_retry",
        "pymc_nutpie_retry",
        "pymc_nutpie_low_rank_retry",
    ):
        assert co.is_peer_method(m), m

    rng = np.random.default_rng(7)
    # Well-mixed 4-chain draws (split R-hat ~ 1.00).
    good_draws = rng.normal(0.0, 1.0, size=(4, 100, 2))
    # Severely non-converged 4-chain draws (split R-hat >> 1.05).
    bad_rhat_draws = np.stack([rng.normal(loc=float(c * 10.0), scale=0.1, size=(100, 2)) for c in range(4)])

    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "cmdstan_diag_e_retry", 0)
    cb_default = co.CellBudget(
        n_draws=400, n_chains=4, threads=4, draws_per_chain=100,
        max_evals=0, max_seconds=600.0, warmup=100, seed=1, cpus=(0, 1, 2, 3),
        peer_max_evals=0, peer_timeout_seconds=600.0,
    )

    # Branch 1: Clean pass on Attempt 0 (1 attempt, cumulative == single_final).
    calls_1: list[tuple[Any, Any, Any]] = []

    def runner_clean(base, c, cb, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_1.append((target_accept, max_treedepth, init_radius))
        return {
            "status": "ok", "draws": good_draws, "wall_seconds": 3.5, "compile_seconds": 1.2,
            "evals": 1000, "divergences": 0, "max_treedepth_pct": 0.5,
        }

    out1 = co._run_reactive_retry_peer("cmdstan_diag_e", cell, cb_default, Path("m.stan"), Path("d.json"), attempt_runner=runner_clean)
    assert calls_1 == [(None, None, None)]
    # Exact identity: compile_seconds == sum(setup_s), wall_seconds == sum(sample wall_s),
    # total_seconds == compile_seconds + wall_seconds == cumulative_wall_s == 4.7
    assert out1["compile_seconds"] == pytest.approx(1.2)
    assert out1["wall_seconds"] == pytest.approx(3.5)
    assert out1["sample_seconds"] == pytest.approx(3.5)
    assert out1["total_seconds"] == pytest.approx(4.7)
    assert out1["total_seconds"] == pytest.approx(out1["compile_seconds"] + out1["wall_seconds"])
    assert out1["diagnostics"]["single_final_wall_s"] == pytest.approx(4.7)
    assert out1["diagnostics"]["single_final_sample_wall_s"] == pytest.approx(3.5)
    assert out1["diagnostics"]["cumulative_wall_s"] == pytest.approx(4.7)
    assert out1["diagnostics"]["n_attempts"] == 1
    assert out1["diagnostics"]["retry_history"][0]["trigger"] == "clean_pass"

    # Branch 2: Fast crash (<5s) -> retry with init_radius=0.5 -> clean pass!
    calls_2: list[tuple[Any, Any, Any]] = []

    def runner_fast_crash(base, c, cb, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_2.append((target_accept, max_treedepth, init_radius))
        if len(calls_2) == 1:
            return {"status": "crash", "draws": None, "wall_seconds": 0.8, "compile_seconds": 1.0, "evals": 0, "divergences": None, "error": "init fail"}
        return {"status": "ok", "draws": good_draws, "wall_seconds": 4.2, "compile_seconds": 0.0, "evals": 900, "divergences": 0, "max_treedepth_pct": 0.0}

    out2 = co._run_reactive_retry_peer("cmdstan_diag_e", cell, cb_default, Path("m.stan"), Path("d.json"), attempt_runner=runner_fast_crash)
    assert calls_2 == [(None, None, None), (None, None, 0.5)]
    assert out2["status"] == "ok"
    assert out2["compile_seconds"] == pytest.approx(1.0)
    assert out2["wall_seconds"] == pytest.approx(5.0)  # 0.8 + 4.2 sampling
    assert out2["sample_seconds"] == pytest.approx(5.0)
    assert out2["total_seconds"] == pytest.approx(6.0)  # 1.0 + 5.0
    assert out2["total_seconds"] == pytest.approx(out2["compile_seconds"] + out2["wall_seconds"])
    assert out2["diagnostics"]["single_final_wall_s"] == pytest.approx(4.2)
    assert out2["diagnostics"]["cumulative_wall_s"] == pytest.approx(6.0)
    assert out2["diagnostics"]["n_attempts"] == 2
    assert out2["diagnostics"]["retry_history"][0]["trigger"] == "fast_crash_init_0.5"

    # Slow crash (>=5s) does NOT retry!
    calls_slow: list[Any] = []
    out_slow = co._run_reactive_retry_peer(
        "cmdstan_diag_e", cell, cb_default, Path("m.stan"), Path("d.json"),
        attempt_runner=lambda *a, **kw: (calls_slow.append(1), {"status": "crash", "draws": None, "wall_seconds": 12.0, "evals": 0, "divergences": None})[1],
    )
    assert len(calls_slow) == 1 and out_slow["status"] == "crash"

    # Branch 3: Treedepth saturation (>= 5%, divs == 0) -> retry (0.80, 12) -> clean pass!
    calls_3: list[tuple[Any, Any, Any]] = []

    def runner_td(base, c, cb, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_3.append((target_accept, max_treedepth, init_radius))
        if len(calls_3) == 1:
            return {"status": "ok", "draws": good_draws, "wall_seconds": 6.0, "evals": 2000, "divergences": 0, "max_treedepth_pct": 14.5}
        return {"status": "ok", "draws": good_draws, "wall_seconds": 9.0, "evals": 3500, "divergences": 0, "max_treedepth_pct": 0.2}

    out3 = co._run_reactive_retry_peer("nutpie", cell, cb_default, Path("m.stan"), Path("d.json"), attempt_runner=runner_td)
    assert calls_3 == [(None, None, None), (0.80, 12, None)]
    assert out3["wall_seconds"] == pytest.approx(15.0)
    assert out3["evals"] == 5500
    assert out3["diagnostics"]["single_final_wall_s"] == pytest.approx(9.0)
    assert out3["diagnostics"]["cumulative_wall_s"] == pytest.approx(15.0)
    assert out3["diagnostics"]["retry_history"][0]["trigger"] == "treedepth_saturation_0.80_12"

    # Branch 4: Divergences > 0 -> (0.95, 10) -> still divs > 0 -> (0.99, 12) -> clean pass!
    calls_4: list[tuple[Any, Any, Any]] = []

    def runner_divs(base, c, cb, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_4.append((target_accept, max_treedepth, init_radius))
        idx = len(calls_4)
        if idx == 1:
            return {"status": "ok", "draws": good_draws, "wall_seconds": 5.0, "evals": 1000, "divergences": 8, "max_treedepth_pct": 0.0}
        if idx == 2:
            return {"status": "ok", "draws": good_draws, "wall_seconds": 10.0, "evals": 2000, "divergences": 2, "max_treedepth_pct": 0.0}
        return {"status": "ok", "draws": good_draws, "wall_seconds": 20.0, "evals": 4000, "divergences": 0, "max_treedepth_pct": 0.0}

    out4 = co._run_reactive_retry_peer("numpyro", cell, cb_default, Path("m.stan"), Path("d.json"), attempt_runner=runner_divs)
    assert calls_4 == [(None, None, None), (0.95, 10, None), (0.99, 12, None)]
    assert out4["wall_seconds"] == pytest.approx(35.0)
    assert out4["diagnostics"]["single_final_wall_s"] == pytest.approx(20.0)
    assert out4["diagnostics"]["cumulative_wall_s"] == pytest.approx(35.0)
    assert out4["diagnostics"]["n_attempts"] == 3
    assert [h["trigger"] for h in out4["diagnostics"]["retry_history"]] == [
        "escalate_0.95_10",
        "escalate_0.99_12",
        "clean_pass",
    ]

    # Branch 5: Elevated own split R-hat (> 1.05) with 0 divs -> escalates to (0.95, 10) with ZERO reference access!
    calls_5: list[tuple[Any, Any, Any]] = []

    def runner_rhat(base, c, cb, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_5.append((target_accept, max_treedepth, init_radius))
        if len(calls_5) == 1:
            return {"status": "ok", "draws": bad_rhat_draws, "wall_seconds": 4.0, "evals": 1000, "divergences": 0, "max_treedepth_pct": 0.0}
        return {"status": "ok", "draws": good_draws, "wall_seconds": 7.0, "evals": 1500, "divergences": 0, "max_treedepth_pct": 0.0}

    out5 = co._run_reactive_retry_peer("blackjax_nuts", cell, cb_default, Path("m.stan"), Path("d.json"), attempt_runner=runner_rhat)
    assert calls_5 == [(None, None, None), (0.95, 10, None)]
    assert out5["diagnostics"]["retry_history"][0]["max_rhat"] > 1.05
    assert out5["diagnostics"]["retry_history"][1]["max_rhat"] <= 1.05

    # Branch 6: Budget exhaustion stops cleanly when remaining budget < 15s (and passes remaining budget when >= 15s).
    cb_tight = co.CellBudget(
        n_draws=400, n_chains=4, threads=4, draws_per_chain=100,
        max_evals=0, max_seconds=25.0, warmup=100, seed=1, cpus=(0, 1, 2, 3),
        peer_max_evals=0, peer_timeout_seconds=25.0,
    )
    calls_6: list[float] = []

    def runner_budget(base, c, cb, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_6.append(cb.peer_timeout_seconds)
        return {"status": "ok", "draws": good_draws, "wall_seconds": 15.0, "evals": 1000, "divergences": 4, "max_treedepth_pct": 0.0}

    out6 = co._run_reactive_retry_peer("cmdstan_diag_e", cell, cb_tight, Path("m.stan"), Path("d.json"), attempt_runner=runner_budget)
    assert calls_6 == pytest.approx([25.0], abs=0.05)  # 25.0 - 15.0 = 10.0 < 15.0 -> stopped cleanly before attempt 1!
    assert out6["diagnostics"]["n_attempts"] == 1
    assert out6["diagnostics"]["retry_history"][0]["stop_reason"] == "budget_exhausted"

    # score_cell preserves retry diagnostics and uses cumulative_wall_s as primary wall_seconds!
    from apin_eval.frontier_stan import _canonical_target
    from apin_eval.referee_v2 import RefereeSecret, build_exact_referee

    ref = build_exact_referee("exact_bimodal_2d", _canonical_target("exact_bimodal_2d"), 400, RefereeSecret(b"k" * 16), seed=0, n_null=20)
    receipt = SimpleNamespace(case_id="exact_bimodal_2d", z_to_u=lambda x: x)
    scored = co.score_cell(out4, receipt, ref, method="numpyro_retry")
    assert scored["wall_seconds"] == pytest.approx(35.0)
    assert scored["diagnostics"]["single_final_wall_s"] == pytest.approx(20.0)
    assert scored["diagnostics"]["cumulative_wall_s"] == pytest.approx(35.0)
    assert scored["diagnostics"]["n_attempts"] == 3
    assert len(scored["diagnostics"]["retry_history"]) == 3


# ---------------------------------------------------------------------------
# Astra R2 Fixes — 4 P1s + 4 P2s Regression Suite
# ---------------------------------------------------------------------------


def test_r2_p1_1_nutpie_refuses_fake_init_radius_retry() -> None:
    """R2 P1 #1: nutpie* never silently drops init_radius or repeats an identical seeded attempt."""
    from apin_eval.baselines import _meter

    # 1. _nutpie_sample_extra_kwargs raises NotImplementedError if sample_fn lacks init_radius.
    def sample_no_init_radius(compiled, *, chains=4, tune=1000, draws=1000, cores=1, seed=1, progress_bar=False):
        pass

    with pytest.raises(NotImplementedError, match="init_radius"):
        _meter._nutpie_sample_extra_kwargs(sample_no_init_radius, init_radius=0.5)

    # 2. _run_reactive_retry_peer refuses to repeat identical attempt on fast crash for nutpie*.
    cb = co.CellBudget(
        n_draws=400, n_chains=4, threads=4, draws_per_chain=100,
        max_evals=0, max_seconds=600.0, warmup=100, seed=1, cpus=(0, 1, 2, 3),
        peer_max_evals=0, peer_timeout_seconds=600.0,
    )
    for base in ("nutpie", "nutpie_low_rank", "pymc_nutpie", "pymc_nutpie_low_rank"):
        cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, f"{base}_retry", 0)
        calls: list[Any] = []

        def _crash_fast(b, c, budget, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
            calls.append((b, target_accept, max_treedepth, init_radius))
            return {"status": "crash", "draws": None, "wall_seconds": 0.4, "evals": 0, "divergences": None, "error": "bad init"}

        out = co._run_reactive_retry_peer(base, cell, cb, Path("m.stan"), Path("d.json"), attempt_runner=_crash_fast)
        assert len(calls) == 1, f"{base} must NOT silently rerun an identical seeded attempt!"
        assert out["status"] == "crash"
        h0 = out["diagnostics"]["retry_history"][0]
        assert h0["trigger"] == "fast_crash_init_unsupported"
        assert "unsupported_reason" in h0 and "init_radius" in h0["unsupported_reason"]


def test_r2_p1_2_retry_enforces_monotonic_deadline_and_eval_budget() -> None:
    """R2 P1 #2: Retry enforces monotonic wall-clock deadline (incl. compile/overhead) and remaining peer_max_evals."""
    rng = np.random.default_rng(11)
    good_draws = rng.normal(0.0, 1.0, size=(4, 100, 2))
    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "nutpie_retry", 0)

    # 1. Monotonic wall-clock deadline catches compile/subprocess overhead even when reported wall_s is tiny!
    now = {"t": 1000.0}

    def fake_clock() -> float:
        return now["t"]

    cb_wall = co.CellBudget(
        n_draws=400, n_chains=4, threads=4, draws_per_chain=100,
        max_evals=0, max_seconds=30.0, warmup=100, seed=1, cpus=(0, 1, 2, 3),
        peer_max_evals=0, peer_timeout_seconds=30.0,
    )
    wall_calls: list[float] = []

    def runner_with_overhead(base, c, budget, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        wall_calls.append(budget.peer_timeout_seconds)
        # Attempt 0 reports only 2.0s sampling, but 18.0s real monotonic time elapsed (compile + spawn + teardown)!
        now["t"] += 18.0
        return {"status": "ok", "draws": good_draws, "wall_seconds": 2.0, "compile_seconds": 0.0, "evals": 500, "divergences": 5, "max_treedepth_pct": 0.0}

    out_wall = co._run_reactive_retry_peer(
        "nutpie", cell, cb_wall, Path("m.stan"), Path("d.json"),
        attempt_runner=runner_with_overhead, clock=fake_clock,
    )
    # Monotonic remaining = 30.0 - 18.0 = 12.0s < 15.0s -> stops cleanly before Attempt 1!
    assert wall_calls == [30.0]
    assert out_wall["diagnostics"]["n_attempts"] == 1
    assert out_wall["diagnostics"]["retry_history"][0]["stop_reason"] == "budget_exhausted"

    # 2. Eval budget decrements remaining peer_max_evals across attempts and stops when exhausted!
    cb_eval = co.CellBudget(
        n_draws=400, n_chains=4, threads=4, draws_per_chain=100,
        max_evals=0, max_seconds=600.0, warmup=100, seed=1, cpus=(0, 1, 2, 3),
        peer_max_evals=2500, peer_timeout_seconds=600.0,
    )
    seen_eval_caps: list[int] = []

    def runner_evals(base, c, budget, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        seen_eval_caps.append(budget.peer_max_evals)
        if len(seen_eval_caps) == 1:
            return {"status": "ok", "draws": good_draws, "wall_seconds": 2.0, "evals": 1500, "divergences": 4, "max_treedepth_pct": 0.0}
        return {"status": "ok", "draws": good_draws, "wall_seconds": 2.0, "evals": 1000, "divergences": 2, "max_treedepth_pct": 0.0}

    out_eval = co._run_reactive_retry_peer(
        "nutpie", cell, cb_eval, Path("m.stan"), Path("d.json"), attempt_runner=runner_evals,
    )
    # Attempt 0 gets 2500 -> consumes 1500; Attempt 1 gets remaining 1000 -> consumes 1000 -> Attempt 2 blocked!
    assert seen_eval_caps == [2500, 1000]
    assert out_eval["evals"] == 2500
    assert out_eval["diagnostics"]["n_attempts"] == 2
    assert out_eval["diagnostics"]["retry_history"][-1]["stop_reason"] == "eval_budget_exhausted"

    # 3. Compile + sampling pushing past monotonic deadline marks budget_exhausted (NOT a clean pass!).
    now_over = {"t": 500.0}

    def runner_over_deadline(base, c, budget, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        # Compile (20s) + sampling (15s) = 35s > 30s deadline even though draws look clean!
        now_over["t"] += 35.0
        return {
            "status": "ok",
            "draws": good_draws,
            "compile_seconds": 20.0,
            "wall_seconds": 15.0,
            "evals": 1000,
            "divergences": 0,
            "max_treedepth_pct": 0.0,
        }

    out_over = co._run_reactive_retry_peer(
        "cmdstan_diag_e", cell, cb_wall, Path("m.stan"), Path("d.json"),
        attempt_runner=runner_over_deadline, clock=lambda: now_over["t"],
    )
    assert out_over["status"] == "timeout"
    assert out_over["draws"] is None
    assert out_over["diagnostics"]["retry_history"][0]["stop_reason"] == "budget_exhausted"
    assert out_over["diagnostics"]["retry_history"][0]["trigger"] == "budget_exhausted"

    # 4. _run_peer recomputes remaining deadline AFTER compile and strictly bounds subprocess timeout (or aborts if <= 0)!
    compile_clock = {"t": 100.0}
    seen_isolated_timeouts: list[float] = []

    def fake_precompile(stan_f: Path) -> tuple[Path, float]:
        compile_clock["t"] += 12.0  # compile took 12s
        return stan_f.with_suffix(".so"), 12.0

    def fake_iso(m, c, budget, sf, df, rso, cs, **kw):
        seen_isolated_timeouts.append(budget.peer_timeout_seconds)
        return {"status": "ok", "draws": good_draws, "wall_seconds": 1.0, "compile_seconds": cs, "evals": 10, "divergences": 0}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(co, "_precompiled_real_so", fake_precompile)
        mp.setattr(co, "_run_isolated_inproc_peer", fake_iso)
        # Budget 30s -> compile consumes 12s -> subprocess receives strictly remaining 18s (not static 30s!).
        res_bounded = co._run_peer(
            "nutpie", cell, cb_wall, Path("m.stan"), Path("d.json"),
            deadline=130.0, clock=lambda: compile_clock["t"],
        )
        assert res_bounded["status"] == "ok"
        assert seen_isolated_timeouts == [pytest.approx(18.0)]

        # If compile alone exhausts deadline (now=112 + 12 = 124 > deadline=120), subprocess is NOT launched!
        seen_isolated_timeouts.clear()
        res_expired = co._run_peer(
            "nutpie", cell, cb_wall, Path("m.stan"), Path("d.json"),
            deadline=120.0, clock=lambda: compile_clock["t"],
        )
        assert res_expired["status"] == "timeout"
        assert seen_isolated_timeouts == []

    # 5. Pre-first-attempt deadline exhaustion returns status == "timeout" (never "crash")!
    ticks = iter([100.0, 140.0])  # start_mono=100.0, deadline=130.0, pre-attempt-0 clock()=140.0 -> expired!
    out_pre = co._run_reactive_retry_peer(
        "cmdstan_diag_e", cell, cb_wall, Path("m.stan"), Path("d.json"),
        attempt_runner=lambda *a, **kw: pytest.fail("must not launch attempt 0 after deadline"),
        clock=lambda: next(ticks),
    )
    assert out_pre["status"] == "timeout"
    assert out_pre["draws"] is None
    assert out_pre["diagnostics"]["n_attempts"] == 0


def test_r2_p1_3_nutpie_and_retry_timing_exact_algebraic_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 P1 #3: Non-overlapping setup/wall timing and exact algebraic identities in nutpie & retry."""
    from apin_eval.baselines import _meter, nutpie_adapter

    # 1. _metered_run keeps sub.wall_seconds strictly equal to res.sample_seconds (excluding compile_seconds).
    fake_res = _meter.MeteredSampleResult(
        draws=np.ones((2, 4, 1)),
        param_names=("x",),
        counts={"log_density": 0, "log_density_gradient": 50},
        compile_seconds=0.45,
        sample_seconds=1.25,
        divergences=0,
    )
    monkeypatch.setattr(_meter, "run_metered_stan_peer", lambda *a, **kw: fake_res)
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ std_normal(); }", encoding="utf-8")
    mrun = nutpie_adapter.run_nutpie_metered_stan(
        case_id="timing_id",
        stan_file=stan,
        nutpie_module=SimpleNamespace(__version__="0.14.0"),
    )
    assert mrun.compile_seconds == pytest.approx(0.45)
    assert mrun.sample_seconds == pytest.approx(1.25)
    assert mrun.submission.wall_seconds == pytest.approx(1.25)  # strictly excludes 0.45s compile/setup!

    # 2. Retry sums each attempt's true setup_s + wall_s with exact identities across multi-attempt escalations.
    rng = np.random.default_rng(13)
    good_draws = rng.normal(0.0, 1.0, size=(4, 100, 2))
    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "numpyro_retry", 0)
    cb = co.CellBudget(
        n_draws=400, n_chains=4, threads=4, draws_per_chain=100,
        max_evals=0, max_seconds=600.0, warmup=100, seed=1, cpus=(0, 1, 2, 3),
        peer_max_evals=0, peer_timeout_seconds=600.0,
    )
    per_attempt = [
        {"status": "ok", "draws": good_draws, "compile_seconds": 3.0, "wall_seconds": 5.0, "evals": 1000, "divergences": 4, "max_treedepth_pct": 0.0},
        {"status": "ok", "draws": good_draws, "compile_seconds": 1.5, "wall_seconds": 8.0, "evals": 2000, "divergences": 1, "max_treedepth_pct": 0.0},
        {"status": "ok", "draws": good_draws, "compile_seconds": 2.5, "wall_seconds": 12.0, "evals": 3000, "divergences": 0, "max_treedepth_pct": 0.0},
    ]
    idx_box = {"i": 0}

    def runner_alg(*a, **kw):
        row = per_attempt[idx_box["i"]]
        idx_box["i"] += 1
        return row

    out = co._run_reactive_retry_peer("numpyro", cell, cb, stan, tmp_path / "d.json", attempt_runner=runner_alg)
    hist = out["diagnostics"]["retry_history"]
    assert len(hist) == 3
    for h, src in zip(hist, per_attempt):
        assert h["setup_s"] == pytest.approx(src["compile_seconds"])
        assert h["wall_s"] == pytest.approx(src["wall_seconds"])
        assert h["total_wall_s"] == pytest.approx(h["setup_s"] + h["wall_s"])
    expected_cum = sum(h["total_wall_s"] for h in hist)
    assert expected_cum == pytest.approx(32.0)  # (3+5) + (1.5+8) + (2.5+12)
    assert out["diagnostics"]["cumulative_wall_s"] == pytest.approx(expected_cum)
    assert out["diagnostics"]["cumulative_setup_s"] == pytest.approx(7.0)
    assert out["diagnostics"]["single_final_wall_s"] == pytest.approx(hist[-1]["total_wall_s"])
    assert out["diagnostics"]["single_final_sample_wall_s"] == pytest.approx(hist[-1]["wall_s"])
    assert out["compile_seconds"] == pytest.approx(7.0)
    assert out["wall_seconds"] == pytest.approx(25.0)
    assert out["sample_seconds"] == pytest.approx(25.0)
    assert out["total_seconds"] == pytest.approx(32.0)
    assert out["total_seconds"] == out["compile_seconds"] + out["wall_seconds"]
    assert out["total_seconds"] == out["diagnostics"]["cumulative_wall_s"]

    # 3. Exact bit-for-bit `==` identity on a true IEEE-754 non-associative witness:
    #    (0.1 + 0.3) + (0.2 + 0.6) == 1.2000000000000002 != (0.1 + 0.2) + (0.3 + 0.6) == 1.2
    assert (0.1 + 0.3) + (0.2 + 0.6) != (0.1 + 0.2) + (0.3 + 0.6)
    ulp_attempts = [
        {"status": "ok", "draws": good_draws, "compile_seconds": 0.1, "wall_seconds": 0.3, "evals": 100, "divergences": 3, "max_treedepth_pct": 0.0},
        {"status": "ok", "draws": good_draws, "compile_seconds": 0.2, "wall_seconds": 0.6, "evals": 200, "divergences": 0, "max_treedepth_pct": 0.0},
    ]
    ulp_idx = {"i": 0}

    def runner_ulp(*a, **kw):
        row = ulp_attempts[ulp_idx["i"]]
        ulp_idx["i"] += 1
        return row

    out_ulp = co._run_reactive_retry_peer("numpyro", cell, cb, stan, tmp_path / "d.json", attempt_runner=runner_ulp)
    assert out_ulp["diagnostics"]["n_attempts"] == 2
    assert len(out_ulp["diagnostics"]["retry_history"]) == 2
    assert out_ulp["total_seconds"] == out_ulp["compile_seconds"] + out_ulp["wall_seconds"]
    assert out_ulp["total_seconds"] == out_ulp["diagnostics"]["cumulative_wall_s"]


def test_r2_p1_4_rejects_transposed_extra_vars_and_extra_hmm_rows() -> None:
    """R2 P1 #4: repack_v09_native_draws & pack_v09_posterior_draws reject transposed shapes, extra vars, and extra HMM rows."""
    from apin_eval.v09_pymc_jax import pack_v09_posterior_draws, repack_v09_native_draws

    # 1. Transposed Lorenz (3x30 instead of 30x3) must fail in BOTH repack & pack!
    lorenz_transposed_names = ["innovation_scale", "observation_scale"] + [
        f"latents.{r}.{c}" for c in range(1, 31) for r in range(1, 4)
    ]
    with pytest.raises(ValueError, match="expected exact shape \\(30, 3\\)"):
        repack_v09_native_draws("v09_lorenz_bridge", np.ones((2, 3, len(lorenz_transposed_names))), lorenz_transposed_names)
    with pytest.raises(ValueError, match="\\(30, 3\\)"):
        pack_v09_posterior_draws(
            "v09_lorenz_bridge",
            {"innovation_scale": np.ones((2, 3)), "observation_scale": np.ones((2, 3)), "latents": np.ones((2, 3, 3, 30))},
        )

    # 2. Transposed UCB z (2x6 instead of 6x2) must fail in BOTH repack & pack!
    ucb_transposed_names = (
        ["v_mu0", "v_mu1", "sigma.1", "sigma.2", "L_Rho.1.1", "L_Rho.2.1", "L_Rho.1.2", "L_Rho.2.2"]
        + [f"z.{r}.{c}" for c in range(1, 7) for r in range(1, 3)]
    )
    with pytest.raises(ValueError, match="expected exact shape \\(6, 2\\)"):
        repack_v09_native_draws("v09_ucb_admit_glmm", np.ones((2, 3, len(ucb_transposed_names))), ucb_transposed_names)
    with pytest.raises(ValueError, match="\\(6, 2\\)"):
        pack_v09_posterior_draws(
            "v09_ucb_admit_glmm",
            {
                "v_mu0": np.ones((2, 3)),
                "v_mu1": np.ones((2, 3)),
                "sigma": np.ones((2, 3, 2)),
                "L_Rho": np.broadcast_to(np.eye(2), (2, 3, 2, 2)).copy(),
                "z": np.ones((2, 3, 2, 6)),
            },
        )

    # 3. Extra unexpected variable must raise ValueError!
    with pytest.raises(ValueError, match="variable set mismatch"):
        repack_v09_native_draws(
            "v09_coal_mining_disasters",
            np.ones((2, 3, 3)),
            ["early_rate", "late_rate", "rogue_var"],
        )

    # 4. Extra HMM row (4x3 transition_prob instead of 3x3) must fail in BOTH repack & pack!
    hmm_extra_row_names = (
        [f"transition_prob.{r}.{c}" for c in range(1, 4) for r in range(1, 5)]
        + [f"emission_prob.{r}.{c}" for c in range(1, 11) for r in range(1, 4)]
    )
    with pytest.raises(ValueError, match="expected exact shape \\(3, 3\\)"):
        repack_v09_native_draws("v09_semi_supervised_hmm", np.ones((2, 3, len(hmm_extra_row_names))), hmm_extra_row_names)
    with pytest.raises(ValueError, match="\\(3, 3\\)"):
        pack_v09_posterior_draws(
            "v09_semi_supervised_hmm",
            {"transition_prob": np.ones((2, 3, 4, 3)), "emission_prob": np.ones((2, 3, 3, 10))},
        )

    # 5. Direct pack_v09_posterior_draws rejects flattened Lorenz (C, N, 90), flattened UCB z (C, N, 12), and unknown extra keys!
    with pytest.raises(ValueError, match="\\(30, 3\\)"):
        pack_v09_posterior_draws(
            "v09_lorenz_bridge",
            {"innovation_scale": np.ones((2, 3)), "observation_scale": np.ones((2, 3)), "latents": np.ones((2, 3, 90))},
        )
    with pytest.raises(ValueError, match="\\(6, 2\\)"):
        pack_v09_posterior_draws(
            "v09_ucb_admit_glmm",
            {
                "v_mu0": np.ones((2, 3)),
                "v_mu1": np.ones((2, 3)),
                "sigma": np.ones((2, 3, 2)),
                "L_Rho": np.broadcast_to(np.eye(2), (2, 3, 2, 2)).copy(),
                "z": np.ones((2, 3, 12)),
            },
        )
    with pytest.raises(ValueError, match="unexpected posterior parameter key"):
        pack_v09_posterior_draws(
            "v09_coal_mining_disasters",
            {"early_rate": np.ones((2, 3)), "late_rate": np.ones((2, 3)), "rogue_extra": np.ones((2, 3))},
        )


def test_r2_p2_5_stuck_constant_chains_not_clean_pass_and_unknown_divs_no_td_escalation() -> None:
    """R2 P2 #5: Distinct constant chains (Rhat=inf) never get clean_pass; divs=None never triggers td-only escalation."""
    import math

    rng = np.random.default_rng(19)
    good_draws = rng.normal(0.0, 1.0, size=(4, 100, 2))
    # 4 stuck constant chains at distinct locations -> within-chain variance == 0 -> Rhat == inf!
    stuck_draws = np.stack([np.full((100, 2), float(c)) for c in range(4)])
    assert not math.isfinite(co._self_max_rhat(stuck_draws))

    cell = co.Cell("b0000-m0", 0, "exact_bimodal_2d", 0, "cmdstan_diag_e_retry", 0)
    cb = co.CellBudget(
        n_draws=400, n_chains=4, threads=4, draws_per_chain=100,
        max_evals=0, max_seconds=600.0, warmup=100, seed=1, cpus=(0, 1, 2, 3),
        peer_max_evals=0, peer_timeout_seconds=600.0,
    )

    # 1. Distinct constant chains with divs=0 must NOT receive clean_pass; must escalate to 0.95/10!
    calls_stuck: list[tuple[Any, Any]] = []

    def runner_stuck(base, c, budget, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_stuck.append((target_accept, max_treedepth))
        if len(calls_stuck) == 1:
            return {"status": "ok", "draws": stuck_draws, "wall_seconds": 2.0, "evals": 100, "divergences": 0, "max_treedepth_pct": 0.0}
        return {"status": "ok", "draws": good_draws, "wall_seconds": 3.0, "evals": 200, "divergences": 0, "max_treedepth_pct": 0.0}

    out_stuck = co._run_reactive_retry_peer("cmdstan_diag_e", cell, cb, Path("m.stan"), Path("d.json"), attempt_runner=runner_stuck)
    assert calls_stuck == [(None, None), (0.95, 10)]
    assert out_stuck["diagnostics"]["retry_history"][0]["trigger"] == "escalate_0.95_10"
    assert out_stuck["diagnostics"]["retry_history"][0]["max_rhat"] == "inf"

    # 2. divs=None with high treedepth saturation (25%) must NOT fire the divs==0 treedepth-only escalation!
    calls_unknown_divs: list[tuple[Any, Any]] = []

    def runner_unknown_divs(base, c, budget, sf, df, *, plan=None, target_accept=None, max_treedepth=None, init_radius=None):
        calls_unknown_divs.append((target_accept, max_treedepth))
        return {"status": "ok", "draws": good_draws, "wall_seconds": 2.0, "evals": 100, "divergences": None, "max_treedepth_pct": 25.0}

    out_unk = co._run_reactive_retry_peer("cmdstan_diag_e", cell, cb, Path("m.stan"), Path("d.json"), attempt_runner=runner_unknown_divs)
    assert calls_unknown_divs == [(None, None)]
    assert out_unk["diagnostics"]["retry_history"][0]["trigger"] != "treedepth_saturation_0.80_12"
    assert out_unk["diagnostics"]["retry_history"][0]["trigger"] != "clean_pass"


def test_r2_p2_6_absent_divergences_key_and_missing_diag_clean_never_silent_fail() -> None:
    """R2 P2 #6: Absent 'divergences' key in judge_run and missing diag_clean in bakeoff aggregate never silent_fail."""
    from apin_eval.referee_v2 import RunVerdict, judge_run
    from scripts.run_friends_v06_bakeoff import format_gap_table

    base_bad = RunVerdict(
        status="ok",
        n_draws=200,
        stats={},
        rung_passes={"Coarse": False},
        n_rung=0,
        n_rel=0,
        rung=None,
        reliability="silent_fail",
    )
    # Absent "divergences" key (even with diag_clean=True and no pareto_k) -> flagged, NEVER silent_fail!
    assert judge_run(base_bad, {"diag_clean": True, "converged": True}).reliability == "flagged"
    assert judge_run(base_bad, {"diag_clean": True, "divs_unreported": False}).reliability == "flagged"
    # Explicit divergences=0 with diag_clean=True -> silent_fail!
    assert judge_run(base_bad, {"diag_clean": True, "divs_unreported": False, "divergences": 0}).reliability == "silent_fail"
    # Valid PSIS pareto_k <= 0.5 with diag_clean=True -> silent_fail; pareto_k > 0.5 -> flagged!
    assert judge_run(base_bad, {"diag_clean": True, "pareto_k": 0.25}).reliability == "silent_fail"
    assert judge_run(base_bad, {"diag_clean": True, "pareto_k": 0.85}).reliability == "flagged"
    # Positive divergences > 0 MUST NEVER be silent_fail even with pareto_k <= 0.5 and diag_clean=True!
    assert judge_run(base_bad, {"diag_clean": True, "divergences": 3, "pareto_k": 0.2}).reliability == "flagged"
    assert judge_run(base_bad, {"diag_clean": True, "divergences": float("nan"), "pareto_k": 0.2}).reliability == "flagged"

    # Bakeoff aggregate fallback with missing diag_clean (or diag_clean=None/False) -> NOT flagged silent_fail!
    for dc_val in ("OMIT", None, False):
        cell: dict[str, Any] = {
            "n": 4,
            "status": {"ok": 4},
            "access_contract": "whitebox",
            "reliability": "silent_fail",
            "bias_ess": {"bias_ess": 4.0},
            "median_wall_s": 1.0,
            "median_evals": 1000,
            "median_max_rhat": 1.002,
            "median_divs": 0.0,
        }
        if dc_val != "OMIT":
            cell["diag_clean"] = dc_val
        doc = {"case_ids": ["c1"], "methods": ["nutpie"], "per_case": {"c1": {"nutpie": cell}}}
        _, flags = format_gap_table(doc)
        assert flags == [], f"diag_clean={dc_val!r} should not flag silent_fail"


def test_r2_p2_7_v09_reference_pool_rejects_flat_and_single_chain(tmp_path: Path) -> None:
    """R2 P2 #7: Flat (N, D), single-chain (1, N, D), and identical/aliased pool_a/pool_b v09 pools raise ValueError."""
    from apin_eval.referee_v2 import RefereeSecret
    from apin_eval.v09_pymc_jax import build_v09_referee_from_pool, load_v09_reference_pool

    # Flat (N, D) pool saved under 'draws'
    d_flat = tmp_path / "flat"
    d_flat.mkdir()
    np.savez(d_flat / "v09_coal_mining_disasters.npz", draws=np.ones((200, 2)))
    with pytest.raises(ValueError, match="C>=2"):
        load_v09_reference_pool("v09_coal_mining_disasters", ref_dir=d_flat)

    # Single-chain (1, N, D) pool saved under 'chains'
    d_single = tmp_path / "single"
    d_single.mkdir()
    np.savez(d_single / "v09_coal_mining_disasters.npz", chains=np.ones((1, 200, 2)))
    with pytest.raises(ValueError, match="C>=2"):
        load_v09_reference_pool("v09_coal_mining_disasters", ref_dir=d_single)

    # Identical/aliased pool_a and pool_b rejected by BOTH load_v09_reference_pool and build_v09_referee_from_pool!
    rng = np.random.default_rng(77)
    chains_ok = np.exp(rng.normal(0.0, 0.2, size=(4, 100, 2)))
    dup_half = chains_ok[:2].reshape(-1, 2)
    d_dup = tmp_path / "dup_halves"
    d_dup.mkdir()
    np.savez(d_dup / "v09_coal_mining_disasters.npz", chains=chains_ok, pool_a=dup_half, pool_b=dup_half.copy())
    with pytest.raises(ValueError, match="disjoint"):
        load_v09_reference_pool("v09_coal_mining_disasters", ref_dir=d_dup)
    with pytest.raises(ValueError, match="disjoint"):
        build_v09_referee_from_pool(
            "v09_coal_mining_disasters",
            {"chains": chains_ok, "pool_a": dup_half, "pool_b": dup_half.copy()},
            n_draws=100,
            secret=RefereeSecret(b"k" * 16),
            n_null=20,
        )


def test_r2_p2_8_walnutpie_raw_telemetry_rejects_empty_nan_and_truncated_arrays(tmp_path: Path) -> None:
    """R2 P2 #8: Empty, NaN, and truncated walnutpie raw telemetry arrays yield None (never 0)."""
    from apin_eval.baselines import _meter

    def _raw_chain(div_arr: Any, td_arr: Any | None = None, n_draws: int = 4) -> Any:
        ns = SimpleNamespace(
            raw_parameters=("divergent__", "x"),
            data=np.ones((n_draws, 2)),
            get=lambda k, _d=div_arr: _d if k == "divergent__" else np.ones(n_draws),
        )
        if td_arr is not None:
            ns.maxdepth_reached = td_arr
        return ns

    # Empty array -> None (not 0!)
    assert _meter._extract_walnutpie_divergences([_raw_chain(np.array([])), _raw_chain(np.zeros(4))], expected_chains=2, expected_draws_per_chain=4) is None
    # NaN divergence array -> None (not 0!)
    assert _meter._extract_walnutpie_divergences([_raw_chain(np.array([0.0, np.nan, 0.0, 0.0])), _raw_chain(np.zeros(4))], expected_chains=2, expected_draws_per_chain=4) is None
    # Truncated chain array (len 2 != expected 4) -> None (not 0!)
    assert _meter._extract_walnutpie_divergences([_raw_chain(np.zeros(2)), _raw_chain(np.zeros(4))], expected_chains=2, expected_draws_per_chain=4) is None
    # Complete finite arrays -> exact sum!
    assert _meter._extract_walnutpie_divergences([_raw_chain(np.array([0, 1, 0, 0])), _raw_chain(np.array([1, 0, 1, 0]))], expected_chains=2, expected_draws_per_chain=4) == 3

    # End-to-end _run_walnuts_metered rejects truncated & NaN treedepth arrays as None.
    class _FakeMeter:
        path = tmp_path / "libapin_meter.so"

        def reset_counts(self) -> None:
            pass

        def ledger(self) -> dict[str, int]:
            return {"log_density": 0, "log_density_gradient": 100}

    def _run_raw(chains_objs: list[Any]) -> Any:
        fake_peer = SimpleNamespace(walnuts_stan=lambda *a, **kw: chains_objs)
        fake_bs = SimpleNamespace(StanModel=lambda *a, **kw: SimpleNamespace(param_names=lambda: ["x"]))
        return _meter._run_walnuts_metered(
            fake_peer, _FakeMeter(), tmp_path / "real.so", {}, 0.0,
            chains=2, tune=5, draws=4, seed=1, cores=1, bridgestan_module=fake_bs,
        )

    res_nan = _run_raw([
        _raw_chain(np.array([0.0, np.nan, 0.0, 0.0]), td_arr=np.array([0.0, np.nan, 0.0, 0.0])),
        _raw_chain(np.zeros(4), td_arr=np.zeros(4)),
    ])
    assert res_nan.divergences is None
    assert res_nan.max_treedepth_hits is None
    assert res_nan.max_treedepth_pct is None

    res_trunc = _run_raw([
        _raw_chain(np.zeros(2), td_arr=np.zeros(2)),
        _raw_chain(np.zeros(4), td_arr=np.zeros(4)),
    ])
    assert res_trunc.divergences is None
    assert res_trunc.max_treedepth_hits is None
    assert res_trunc.max_treedepth_pct is None



