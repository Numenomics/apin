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
        return {"status": "ok", "draws": np.ones((2, 10, 2)), "wall_seconds": 0.05, "evals": 80, "diagnostics": {"n_divergent": 0}}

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

