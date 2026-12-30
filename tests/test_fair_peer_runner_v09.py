"""Focused unit tests for v0.9.0 Fair Peer-Runner Upgrades.

Covers:
1. Multi-core JAX `XLA_FLAGS` host device count injection (preserving existing flags,
   capping by `threads`/`n_chains`, zero duplicates) and `pmap` vs `lax.map` provenance.
2. `run_numenomics_native` compile vs sampling `wall_seconds` timing symmetry.
3. `blackjax_smc` true prior-to-posterior tempering vs Gaussian-reference fallback.
4. Track 1 32-point constrained-space parity receipt helper (exact, constant-offset, mismatch).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from apin_eval import eval_orchestrator as co
from apin_eval.baselines import (
    _jax_lane,
    blackjax_nuts_adapter,
    blackjax_smc_adapter,
    numenomics_adapter,
    numpyro_adapter,
)
from apin_eval.native_ppl_parity import (
    CONSTRAINED_ABS_TOL,
    CONSTRAINED_PARITY_POINTS,
    CONSTRAINED_REL_TOL,
    NATIVE_PPL_TRACK,
    ConstrainedParamSpec,
    ConstrainedParityError,
    check_constrained_parity,
    constrained_parity_points,
    dump_constrained_parity_receipts,
    load_constrained_parity_receipts,
    require_constrained_parity,
)


# ---------------------------------------------------------------------------
# 1. XLA_FLAGS host device count injection & JAX pmap provenance
# ---------------------------------------------------------------------------


def test_resolve_xla_host_device_count_caps_by_threads_and_chains() -> None:
    assert _jax_lane.resolve_xla_host_device_count(threads=4, n_chains=4) == 4
    assert _jax_lane.resolve_xla_host_device_count(threads=2, n_chains=4) == 2
    assert _jax_lane.resolve_xla_host_device_count(threads=8, n_chains=4) == 4
    assert _jax_lane.resolve_xla_host_device_count(threads=1, n_chains=4) == 1
    assert _jax_lane.resolve_xla_host_device_count(threads=4, n_chains=1) == 1
    assert _jax_lane.resolve_xla_host_device_count(threads=4, n_chains=None) == 4


def test_configure_xla_flags_preserves_existing_and_prevents_duplicates() -> None:
    out1 = _jax_lane.configure_xla_flags("", device_count=4)
    tokens1 = out1.split()
    assert "--xla_cpu_multi_thread_eigen=false" in tokens1
    assert "--xla_force_host_platform_device_count=4" in tokens1

    # Preserves unrelated flags and replaces stale/duplicate device-count flags (both =N and 2-token forms).
    messy = (
        "--xla_dump_to=/tmp/xla "
        "--xla_force_host_platform_device_count=1 "
        "--xla_cpu_enable_fast_math=false "
        "--xla_force_host_platform_device_count 8"
    )
    out2 = _jax_lane.configure_xla_flags(messy, device_count=4)
    tokens2 = out2.split()
    assert "--xla_dump_to=/tmp/xla" in tokens2
    assert "--xla_cpu_enable_fast_math=false" in tokens2
    assert sum(1 for t in tokens2 if t.startswith("--xla_force_host_platform_device_count")) == 1
    assert "--xla_force_host_platform_device_count=4" in tokens2
    assert "8" not in tokens2

    # Idempotent on repeated calls and respects explicit user eigen setting.
    custom = "--xla_cpu_multi_thread_eigen=true --xla_force_host_platform_device_count=2"
    out3 = _jax_lane.configure_xla_flags(custom, device_count=4)
    out4 = _jax_lane.configure_xla_flags(out3, device_count=4)
    assert out3 == out4
    assert shlex.split(out3) == [
        "--xla_cpu_multi_thread_eigen=true",
        "--xla_force_host_platform_device_count=4",
    ]


def test_configure_xla_flags_preserves_quoted_spans_and_bare_flag_neighbor() -> None:
    # Quoted path containing spaces and quoted flag-like value must be preserved intact.
    quoted = (
        '--xla_dump_to="/tmp/my xla dir" '
        '--xla_custom_opt="--xla_force_host_platform_device_count=9" '
        "--xla_force_host_platform_device_count=1"
    )
    out_q = _jax_lane.configure_xla_flags(quoted, device_count=4)
    parsed_q = shlex.split(out_q)
    assert "--xla_dump_to=/tmp/my xla dir" in parsed_q
    assert "--xla_custom_opt=--xla_force_host_platform_device_count=9" in parsed_q
    assert sum(1 for t in parsed_q if t.startswith("--xla_force_host_platform_device_count")) == 1
    assert "--xla_force_host_platform_device_count=4" in parsed_q

    # Bare --xla_force_host_platform_device_count followed by another flag must NOT eat the next flag.
    bare = "--xla_force_host_platform_device_count --xla_dump_to=/tmp/keep"
    out_bare = _jax_lane.configure_xla_flags(bare, device_count=4)
    parsed_bare = shlex.split(out_bare)
    assert "--xla_dump_to=/tmp/keep" in parsed_bare
    assert parsed_bare.count("--xla_force_host_platform_device_count=4") == 1
    assert "--xla_force_host_platform_device_count" not in parsed_bare


def test_isolated_peer_launcher_injects_xla_flags_in_subprocess_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_env: dict[str, str] = {}

    class FakeProc:
        pid = 12345
        returncode = 0

        def communicate(self, timeout=None):
            return ("", "")

    def fake_popen(cmd, *, cwd, env, stdout, stderr, text, start_new_session):
        seen_env.update(env)
        out_dir = Path(cmd[-1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "wall_seconds": 0.4,
                    "compile_seconds": 0.2,
                    "evals": 100,
                    "jax_device_count": 4,
                    "jax_execution_mode": "pmap",
                }
            ),
            encoding="utf-8",
        )
        np.save(out_dir / "draws.npy", np.zeros((4, 10, 2)))
        return FakeProc()

    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/tmp/keep --xla_force_host_platform_device_count=1")
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    stan, data, so = tmp_path / "m.stan", tmp_path / "d.json", tmp_path / "m.so"
    for p in (stan, data, so):
        p.write_text("{}", encoding="utf-8")

    cell = co.Cell("b0000-m0", 0, "exact_multimodal_4d", 0, "numpyro", 0)
    cb = co.CellBudget(
        n_draws=40,
        n_chains=4,
        threads=4,
        draws_per_chain=10,
        max_evals=1000,
        max_seconds=30.0,
        warmup=10,
        seed=1,
        cpus=(0, 1, 2, 3),
    )
    out = co._run_isolated_inproc_peer("numpyro", cell, cb, stan, data, so, compile_s=1.0)
    tokens = seen_env["XLA_FLAGS"].split()
    assert "--xla_dump_to=/tmp/keep" in tokens
    assert "--xla_force_host_platform_device_count=4" in tokens
    assert sum(1 for t in tokens if t.startswith("--xla_force_host_platform_device_count")) == 1
    assert "--xla_cpu_multi_thread_eigen=false" in tokens
    assert seen_env["JAX_ENABLE_X64"] == "1"
    assert seen_env["JAX_PLATFORMS"] == "cpu"
    assert out["jax_device_count"] == 4
    assert out["jax_execution_mode"] == "pmap"

    # Capped by threads when threads < n_chains (e.g. threads=2, n_chains=4 -> 2).
    seen_env.clear()
    cb_two = co.CellBudget(
        n_draws=40,
        n_chains=4,
        threads=2,
        draws_per_chain=10,
        max_evals=1000,
        max_seconds=30.0,
        warmup=10,
        seed=1,
        cpus=(0, 1),
    )
    co._run_isolated_inproc_peer("blackjax_nuts", cell, cb_two, stan, data, so, compile_s=1.0)
    assert "--xla_force_host_platform_device_count=2" in seen_env["XLA_FLAGS"].split()


def test_numpyro_adapter_logs_pmap_vs_lax_map_and_warns_on_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _run_with_fake_devices(n_devices: int, cpu_cores: int) -> tuple[numpyro_adapter.JaxPeerRun, dict[str, Any]]:
        seen: dict[str, Any] = {}

        class _FakeCompiled:
            def __init__(self, fn):
                self._fn = fn

            def __call__(self, args):
                return self._fn(args)

        class _FakeXform:
            def __init__(self, fn, kind: str):
                self._fn = fn
                self._kind = kind

            def lower(self, args):
                seen.setdefault("kinds", []).append(self._kind)
                return SimpleNamespace(compile=lambda: _FakeCompiled(self._fn))

        fake_jax = SimpleNamespace(
            __version__="0.4.fake",
            config=SimpleNamespace(update=lambda *a, **kw: None),
            devices=lambda: [object() for _ in range(n_devices)],
            pmap=lambda fn: _FakeXform(fn, "pmap"),
            jit=lambda fn: _FakeXform(fn, "jit_lax_map"),
            lax=SimpleNamespace(map=lambda fn, xs: fn(xs)),
            random=SimpleNamespace(
                PRNGKey=lambda s: np.array([0, int(s)], dtype=np.uint64),
                split=lambda k, n=2: [np.array([i, int(k[1]) + i], dtype=np.uint64) for i in range(n)],
            ),
            tree_util=SimpleNamespace(tree_map=lambda f, t: f(t)),
        )

        class _FakeMCMC:
            def __init__(self, kernel, *, num_warmup, num_samples, num_chains, progress_bar, chain_method):
                self._n_chains = num_chains
                self._n_samples = num_samples
                self._chain_method = chain_method
                seen["chain_method"] = chain_method

            def warmup(self, key, init_params, collect_warmup=True, extra_fields=()):
                if callable(self._chain_method):
                    self._chain_method(lambda x: x)(init_params)

            def run(self, key, extra_fields=()):
                if callable(self._chain_method):
                    self._chain_method(lambda x: x)(np.zeros((self._n_chains, 2)))

            def get_extra_fields(self):
                return {"num_steps": np.ones((self._n_chains, self._n_samples), dtype=np.int64), "diverging": np.zeros((self._n_chains, self._n_samples), dtype=np.int64)}

            def get_samples(self, group_by_chain=True):
                return np.zeros((self._n_chains, self._n_samples, 2), dtype=np.float64)

        fake_numpyro = SimpleNamespace(__version__="0.15.fake")
        fake_infer = SimpleNamespace(NUTS=lambda **kw: kw, MCMC=_FakeMCMC)

        def _imp(name: str):
            if name == "jax":
                return fake_jax
            if name == "numpyro":
                return fake_numpyro
            if name == "numpyro.infer":
                return fake_infer
            raise AssertionError(name)

        monkeypatch.setattr(numpyro_adapter, "import_optional", _imp)
        monkeypatch.setattr(numpyro_adapter, "case_parity_spec", lambda c, d, s: (np.zeros((2, d)), 1e-6, 1e-6))
        monkeypatch.setattr(numpyro_adapter, "jax_lp_grad", lambda lp, j: (lambda x: (0.0, np.zeros_like(x))))
        monkeypatch.setattr(numpyro_adapter, "require_parity", lambda *a, **kw: SimpleNamespace(passed=True))
        monkeypatch.setattr(numpyro_adapter, "compile_seconds", lambda *a, **kw: 0.01)

        res = numpyro_adapter.run_numpyro_nuts(
            case_id="fake_case",
            logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
            dim=2,
            reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
            num_warmup=5,
            num_samples=5,
            num_chains=4,
            seed=1,
            cpu_cores_pinned=cpu_cores,
        )
        return res, seen

    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    res_pmap, seen_pmap = _run_with_fake_devices(n_devices=4, cpu_cores=4)
    assert res_pmap.submission.status == "ok"
    assert res_pmap.jax_device_count == 4
    assert res_pmap.jax_execution_mode == "pmap"
    assert dict(res_pmap.protocol.extra)["jax_execution_mode"] == "pmap"
    assert dict(res_pmap.protocol.extra)["jax_pmap_fallback"] == "false"
    assert seen_pmap["kinds"] == ["pmap", "pmap"]
    assert "--xla_force_host_platform_device_count=4" in os.environ["XLA_FLAGS"].split()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res_fb, seen_fb = _run_with_fake_devices(n_devices=1, cpu_cores=4)
    assert res_fb.submission.status == "ok"
    assert res_fb.jax_device_count == 1
    assert res_fb.jax_execution_mode == "lax.map"
    assert dict(res_fb.protocol.extra)["jax_execution_mode"] == "lax.map"
    assert dict(res_fb.protocol.extra)["jax_pmap_fallback"] == "true"
    assert seen_fb["kinds"] == ["jit_lax_map", "jit_lax_map"]
    assert any("pmap fallback" in rec.message for rec in caplog.records)


def test_blackjax_nuts_adapter_logs_pmap_and_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _run_bj(n_devices: int) -> tuple[numpyro_adapter.JaxPeerRun, list[str]]:
        used_modes: list[str] = []

        class _FakeXform:
            def __init__(self, mode: str, kind: str):
                self._mode = mode
                self._kind = kind

            def lower(self, *args):
                used_modes.append(self._mode)

                def _exec(*a):
                    if self._kind == "adapt":
                        return (SimpleNamespace(position=np.zeros((4, 2))), {}, np.full(4, 5, dtype=np.int64))
                    return (np.zeros((4, 6, 2), dtype=np.float64), np.full(4, 12, dtype=np.int64), np.zeros(4, dtype=np.int64))

                return SimpleNamespace(compile=lambda: _exec)

        call_no = {"i": 0}

        def _make_xform(mode: str):
            def _wrap(fn):
                kind = "adapt" if call_no["i"] % 2 == 0 else "sample"
                call_no["i"] += 1
                return _FakeXform(mode, kind)

            return _wrap

        fake_jax = SimpleNamespace(
            __version__="0.4.fake",
            config=SimpleNamespace(update=lambda *a, **kw: None),
            devices=lambda: [object() for _ in range(n_devices)],
            pmap=_make_xform("pmap"),
            jit=_make_xform("lax.map"),
            lax=SimpleNamespace(map=lambda fn, xs: xs, scan=lambda f, s, ks: (s, None)),
            random=SimpleNamespace(
                PRNGKey=lambda s: np.array([0, int(s)], dtype=np.uint64),
                split=lambda k, n=2: [np.array([i, int(k[1]) + i], dtype=np.uint64) for i in range(n)],
                uniform=lambda k, shape, dtype=np.float64, minval=-2.0, maxval=2.0: np.zeros(shape, dtype=dtype),
            ),
            tree_util=SimpleNamespace(tree_map=lambda f, t: t),
        )
        fake_bj = SimpleNamespace(__version__="1.2.fake", window_adaptation=lambda *a, **kw: None, nuts=lambda *a, **kw: None)

        def _imp(name: str):
            if name == "jax":
                return fake_jax
            if name == "jax.numpy":
                return np
            if name == "blackjax":
                return fake_bj
            raise AssertionError(name)

        monkeypatch.setattr(blackjax_nuts_adapter, "import_optional", _imp)
        monkeypatch.setattr(blackjax_nuts_adapter, "case_parity_spec", lambda c, d, s: (np.zeros((2, d)), 1e-6, 1e-6))
        monkeypatch.setattr(blackjax_nuts_adapter, "jax_lp_grad", lambda lp, j: (lambda x: (0.0, np.zeros_like(x))))
        monkeypatch.setattr(blackjax_nuts_adapter, "require_parity", lambda *a, **kw: SimpleNamespace(passed=True))
        monkeypatch.setattr(blackjax_nuts_adapter, "compile_seconds", lambda *a, **kw: 0.01)

        res = blackjax_nuts_adapter.run_blackjax_nuts(
            case_id="fake_bj",
            logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
            dim=2,
            reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
            num_warmup=5,
            num_samples=6,
            num_chains=4,
            seed=1,
            cpu_cores_pinned=4,
        )
        return res, used_modes

    monkeypatch.delitem(sys.modules, "jax", raising=False)
    res_pmap, modes_pmap = _run_bj(4)
    assert res_pmap.submission.status == "ok"
    assert res_pmap.jax_device_count == 4
    assert res_pmap.jax_execution_mode == "pmap"
    assert modes_pmap == ["pmap", "pmap"]
    assert dict(res_pmap.protocol.extra)["jax_pmap_fallback"] == "false"

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res_fb, modes_fb = _run_bj(1)
    assert res_fb.submission.status == "ok"
    assert res_fb.jax_device_count == 1
    assert res_fb.jax_execution_mode == "lax.map"
    assert modes_fb == ["lax.map", "lax.map"]
    assert dict(res_fb.protocol.extra)["jax_pmap_fallback"] == "true"
    assert any("pmap fallback" in rec.message for rec in caplog.records)


def test_score_cell_preserves_jax_and_tempering_provenance() -> None:
    from apin_eval.referee_v2 import RunVerdict

    receipt = SimpleNamespace(case_id="exact_gauss_2d", z_to_u=lambda x: x)

    class _FakeReferee:
        def evaluate_run(self, u, lw, allow_over_cap=False):
            return RunVerdict("ok", 200, {}, {}, 0, 0, None, "ok", functional_means=np.zeros(1))

    rng = np.random.default_rng(11)
    raw = {
        "status": "ok",
        "draws": rng.normal(size=(4, 50, 2)),
        "log_weights": None,
        "incremental_weights": True,
        "wall_seconds": 0.25,
        "compile_seconds": 0.75,
        "total_seconds": 1.00,
        "evals": 1000,
        "jax_device_count": 4,
        "jax_execution_mode": "threadpool_clouds",
        "tempering_mode": "prior_to_posterior",
        "diagnostics": {
            "jax_device_count": 4,
            "jax_execution_mode": "threadpool_clouds",
            "tempering_mode": "prior_to_posterior",
        },
    }
    row = co.score_cell(raw, receipt, _FakeReferee())
    assert row["jax_device_count"] == 4
    assert row["jax_execution_mode"] == "threadpool_clouds"
    assert row["tempering_mode"] == "prior_to_posterior"
    assert row["diagnostics"]["tempering_mode"] == "prior_to_posterior"
    assert row["diagnostics"]["jax_execution_mode"] == "threadpool_clouds"
    assert row["total_seconds"] == pytest.approx(1.0)

    # Full-precision consistency: compile_seconds + wall_seconds == total_seconds without rounding drift.
    raw_frac = {
        **raw,
        "wall_seconds": 0.123456789,
        "compile_seconds": 0.234567891,
        "total_seconds": 0.123456789 + 0.234567891,
    }
    row_frac = co.score_cell(raw_frac, receipt, _FakeReferee())
    assert abs(row_frac["compile_seconds"] + row_frac["wall_seconds"] - row_frac["total_seconds"]) <= 1e-12

    raw_derived = {
        **raw,
        "wall_seconds": 0.123456789,
        "compile_seconds": 0.234567891,
    }
    raw_derived.pop("total_seconds")
    row_derived = co.score_cell(raw_derived, receipt, _FakeReferee())
    assert abs(row_derived["compile_seconds"] + row_derived["wall_seconds"] - row_derived["total_seconds"]) <= 1e-12


# ---------------------------------------------------------------------------
# 2. run_numenomics_native compile_seconds vs wall_seconds timing symmetry
# ---------------------------------------------------------------------------


def test_run_numenomics_native_separates_compile_and_sampling_wall_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = tmp_path / "numenomics-worker"
    worker.write_text("#!/bin/sh\n", encoding="utf-8")
    model = tmp_path / "m.num"
    model.write_text("x ~ normal(0, 1)\n", encoding="utf-8")
    draws = np.ones((2, 4, 2), dtype=np.float64)

    # Control perf_counter deterministically: total subprocess elapsed = 1.35s, compile_s = 0.25s.
    ticks = iter([100.00, 101.35])
    monkeypatch.setattr(numenomics_adapter.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(numenomics_adapter, "_prepare_pinned_command", lambda cmd, **kw: (list(cmd), None))

    def fake_run(cmd, **kw):
        out_idx = cmd.index("--out") + 1
        out_bin = Path(cmd[out_idx])
        out_bin.write_bytes(struct.pack("<IIII", 0, 2, 2, 8))
        sidecar = Path(f"{out_bin}.json")
        sidecar.write_text(
            json.dumps(
                {
                    "compile_s": 0.25,
                    "warmup_seconds": 0.45,
                    "sampling_seconds": 0.65,
                    "total_evals": 1200,
                    "param_names": ["mu", "sigma"],
                    "coordinate_space": "constrained",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake_decoded = SimpleNamespace(
        draws=draws,
        log_weights=None,
        n_chains=2,
        draws_per_chain=4,
        abstained=False,
        abstain_reason=None,
        diagnostics_json="",
    )
    monkeypatch.setattr(numenomics_adapter.subprocess, "run", fake_run)
    import harness.v2_ipc as v2_ipc

    monkeypatch.setattr(v2_ipc, "decode_approx_v2_result", lambda payload, dim, n: fake_decoded)

    res = numenomics_adapter.run_numenomics_native(
        case_id="native_timing_test",
        model_file=model,
        data_file=None,
        worker_binary=worker,
        regime="native",
        n_chains=2,
        draws_per_chain=4,
    )
    assert res["status"] == "ok"
    assert res["compile_seconds"] == pytest.approx(0.25)
    assert res["wall_seconds"] == pytest.approx(1.10)
    assert res["total_seconds"] == pytest.approx(1.35)
    assert res["total_seconds"] == pytest.approx(res["compile_seconds"] + res["wall_seconds"])
    assert res["compile_seconds_scope"] == "setup_and_compile"
    assert res["diagnostics"]["compile_seconds_scope"] == "setup_and_compile"
    assert res["protocol"]["extra"]["compile_seconds_scope"] == "setup_and_compile"
    assert res["warmup_seconds"] == pytest.approx(0.45)
    assert res["sampling_seconds"] == pytest.approx(0.65)


def test_run_numenomics_native_clamps_compile_seconds_to_raw_wall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = tmp_path / "numenomics-worker"
    worker.write_text("#!/bin/sh\n", encoding="utf-8")
    model = tmp_path / "m.num"
    model.write_text("x ~ normal(0, 1)\n", encoding="utf-8")
    draws = np.zeros((2, 4, 2), dtype=np.float64)

    ticks = iter([50.0, 50.05])
    monkeypatch.setattr(numenomics_adapter.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(numenomics_adapter, "_prepare_pinned_command", lambda cmd, **kw: (list(cmd), None))

    def fake_run(cmd, **kw):
        out_bin = Path(cmd[cmd.index("--out") + 1])
        out_bin.write_bytes(struct.pack("<IIII", 0, 2, 2, 8))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake_decoded = SimpleNamespace(
        draws=draws,
        log_weights=None,
        n_chains=2,
        draws_per_chain=4,
        abstained=False,
        abstain_reason=None,
        diagnostics_json=json.dumps({"compile_s": 0.20, "total_evals": 100, "param_names": ["a", "b"]}),
    )
    monkeypatch.setattr(numenomics_adapter.subprocess, "run", fake_run)
    import harness.v2_ipc as v2_ipc

    monkeypatch.setattr(v2_ipc, "decode_approx_v2_result", lambda payload, dim, n: fake_decoded)

    res = numenomics_adapter.run_numenomics_native(
        case_id="native_timing_clamp",
        model_file=model,
        data_file=None,
        worker_binary=worker,
        regime="native",
        n_chains=2,
        draws_per_chain=4,
    )
    assert res["status"] == "ok"
    # raw_compile_s (0.20) > raw_wall (0.05): compile_seconds is clamped to raw_wall so total_seconds never exceeds raw_wall.
    assert res["compile_seconds"] == pytest.approx(0.05)
    assert res["wall_seconds"] == pytest.approx(0.0)
    assert res["total_seconds"] == pytest.approx(0.05)
    assert res["total_seconds"] == pytest.approx(res["compile_seconds"] + res["wall_seconds"])
    assert res["compile_seconds_scope"] == "setup_and_compile"


# ---------------------------------------------------------------------------
# 3. blackjax_smc true prior-to-posterior tempering vs Gaussian fallback
# ---------------------------------------------------------------------------


@dataclass
class _FakeSmcState:
    particles: np.ndarray
    weights: np.ndarray
    tempering_param: float


def _install_smc_stubs(monkeypatch: pytest.MonkeyPatch, *, real_parity: bool = False) -> dict[str, Any]:
    recorded: dict[str, Any] = {"smc_calls": [], "init_particles": [], "parity_logps": []}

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

    fake_jax = SimpleNamespace(
        __version__="0.4.fake",
        config=SimpleNamespace(update=lambda *a, **kw: None),
        devices=lambda: [object(), object()],
        random=_FakeRandom,
        jit=lambda fn: fn,
    )

    def _adaptive_tempered_smc(
        logprior, loglik, mcmc_kernel, mcmc_init, mcmc_params, resampling_fn, target_ess, num_mcmc_steps=10
    ):
        recorded["smc_calls"].append({"logprior": logprior, "loglik": loglik, "params": mcmc_params})

        def _init(particles):
            arr = np.asarray(particles, dtype=np.float64)
            recorded["init_particles"].append(arr.copy())
            n = arr.shape[0]
            return _FakeSmcState(arr, np.full(n, 1.0 / n, dtype=np.float64), 0.0)

        def _step(key, st):
            n = st.particles.shape[0]
            info = SimpleNamespace(update_info=SimpleNamespace(acceptance_rate=np.full(n, 0.65)))
            return _FakeSmcState(st.particles.copy(), np.full(n, 1.0 / n, dtype=np.float64), 1.0), info

        return SimpleNamespace(init=_init, step=_step)

    fake_bj = SimpleNamespace(
        __version__="1.2.fake",
        hmc=SimpleNamespace(build_kernel=lambda: None, init=lambda *a, **kw: None),
        smc=SimpleNamespace(
            extend_params=lambda p: p,
            resampling=SimpleNamespace(systematic=lambda k, w, n: np.arange(n)),
        ),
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

    def _fake_jax_lp_grad(lp, j):
        recorded["parity_logps"].append(lp)

        def _eval(x: np.ndarray) -> tuple[float, np.ndarray]:
            arr = np.asarray(x, dtype=np.float64)
            val = float(lp(arr))
            eps = 1e-6
            grad = np.empty_like(arr)
            for k in range(arr.shape[0]):
                e = np.zeros_like(arr)
                e[k] = eps
                grad[k] = (float(lp(arr + e)) - float(lp(arr - e))) / (2.0 * eps)
            return val, grad

        return _eval

    monkeypatch.setattr(blackjax_smc_adapter, "import_optional", _imp)
    monkeypatch.setattr(
        blackjax_smc_adapter,
        "case_parity_spec",
        lambda c, d, s: (
            _jax_lane.parity_points(d, seed=s) if real_parity else np.ones((2, d)),
            1e-9 if real_parity else 1e-6,
            1e-5 if real_parity else 1e-6,
        ),
    )
    monkeypatch.setattr(blackjax_smc_adapter, "jax_lp_grad", _fake_jax_lp_grad)
    if real_parity:
        monkeypatch.setattr(blackjax_smc_adapter, "require_parity", _jax_lane.require_parity)
    else:
        monkeypatch.setattr(blackjax_smc_adapter, "require_parity", lambda ref, cand, pts, **kw: SimpleNamespace(passed=True))
    monkeypatch.setattr(blackjax_smc_adapter, "compile_seconds", lambda *a, **kw: 0.01)
    return recorded


def test_blackjax_smc_prior_to_posterior_vs_gaussian_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Explicit (logprior_fn, loglik_fn, sample_prior_fn) -> true prior-to-posterior tempering.
    rec_ptp = _install_smc_stubs(monkeypatch)
    sample_calls: list[int] = []

    def true_logprior(z):
        z = np.asarray(z, dtype=np.float64)
        return -0.5 * float(np.sum((z - 3.0) ** 2))

    def true_loglik(z):
        z = np.asarray(z, dtype=np.float64)
        return -0.25 * float(np.sum((z - 1.0) ** 2))

    def sample_prior(key, n):
        sample_calls.append(int(n))
        return np.full((int(n), 2), 3.0, dtype=np.float64)

    res_ptp = blackjax_smc_adapter.run_blackjax_smc(
        case_id="ptp_case",
        logp=lambda z: true_logprior(z) + true_loglik(z),
        dim=2,
        reference_lp_grad=lambda x: (true_logprior(x) + true_loglik(x), np.zeros_like(x)),
        n_particles=16,
        num_chains=2,
        logprior_fn=true_logprior,
        loglik_fn=true_loglik,
        sample_prior_fn=sample_prior,
    )
    assert res_ptp.submission.status == "ok"
    assert res_ptp.tempering_mode == "prior_to_posterior"
    assert dict(res_ptp.protocol.extra)["tempering_mode"] == "prior_to_posterior"
    assert rec_ptp["smc_calls"][0]["logprior"] is true_logprior
    assert rec_ptp["smc_calls"][0]["loglik"] is true_loglik
    assert sample_calls == [16, 16]
    assert np.allclose(rec_ptp["init_particles"][0], 3.0)
    # Parity-gated target combines logprior + loglik (first call is parity_logp, second is logp).
    probe = np.array([1.5, -0.5])
    assert rec_ptp["parity_logps"][0](probe) == pytest.approx(true_logprior(probe) + true_loglik(probe))

    # 2) Native model object exposing `.logprior`, `.loglik`, `.sample_prior` attributes.
    rec_obj = _install_smc_stubs(monkeypatch)
    prior_sampler = sample_prior

    class _NativeModelTarget:
        logprior = staticmethod(true_logprior)
        loglik = staticmethod(true_loglik)
        sample_prior = staticmethod(prior_sampler)

        def __call__(self, z):
            return true_logprior(z) + true_loglik(z)

    res_obj = blackjax_smc_adapter.run_blackjax_smc(
        case_id="native_obj_case",
        logp=_NativeModelTarget(),
        dim=2,
        reference_lp_grad=lambda x: (true_logprior(x) + true_loglik(x), np.zeros_like(x)),
        n_particles=12,
        num_chains=2,
    )
    assert res_obj.submission.status == "ok"
    assert res_obj.tempering_mode == "prior_to_posterior"
    assert rec_obj["smc_calls"][0]["logprior"] is true_logprior

    # 2b) PriorLikelihoodSpec without explicit loglik_fn derives loglik = logp - logprior.
    rec_spec = _install_smc_stubs(monkeypatch)
    spec = _jax_lane.PriorLikelihoodSpec(logprior_fn=true_logprior, sample_prior_fn=sample_prior)
    res_spec = blackjax_smc_adapter.run_blackjax_smc(
        case_id="spec_derived_lik_case",
        logp=lambda z: true_logprior(z) + true_loglik(z),
        dim=2,
        reference_lp_grad=lambda x: (true_logprior(x) + true_loglik(x), np.zeros_like(x)),
        n_particles=10,
        num_chains=2,
        prior_spec=spec,
    )
    assert res_spec.submission.status == "ok"
    assert res_spec.tempering_mode == "prior_to_posterior"
    assert rec_spec["smc_calls"][0]["loglik"](probe) == pytest.approx(true_loglik(probe))

    # 3) Black-box oracle fallback -> Gaussian-reference tempering.
    rec_bb = _install_smc_stubs(monkeypatch)
    res_bb = blackjax_smc_adapter.run_blackjax_smc(
        case_id="blackbox_case",
        logp=lambda z: -0.5 * float(np.sum(np.asarray(z) ** 2)),
        dim=2,
        reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
        n_particles=16,
        num_chains=2,
    )
    assert res_bb.submission.status == "ok"
    assert res_bb.tempering_mode == "gaussian_reference"
    assert dict(res_bb.protocol.extra)["tempering_mode"] == "gaussian_reference"
    assert rec_bb["smc_calls"][0]["logprior"] is not true_logprior

    # 4) Incomplete explicit prior_to_posterior spec fails loudly.
    with pytest.raises(ValueError, match="sample_prior_fn"):
        blackjax_smc_adapter.run_blackjax_smc(
            case_id="bad_spec",
            logp=lambda z: 0.0,
            dim=2,
            reference_lp_grad=lambda x: (0.0, np.zeros_like(x)),
            logprior_fn=true_logprior,
        )


@pytest.mark.parametrize("bad_kind", ["inf", "nan", "cancellation"])
def test_blackjax_smc_derived_loglik_endpoint_rejects_bad_logprior(
    monkeypatch: pytest.MonkeyPatch, bad_kind: str
) -> None:
    """Derived `loglik = logp - logprior` must parity-gate `logprior + loglik` and reject inf/NaN/cancellation."""
    _install_smc_stubs(monkeypatch, real_parity=True)

    def target_logp(z):
        z = np.asarray(z, dtype=np.float64)
        return -0.5 * float(np.sum(z**2))

    def target_ref(x):
        x = np.asarray(x, dtype=np.float64)
        return -0.5 * float(np.sum(x**2)), -x

    def sample_prior(key, n):
        return np.zeros((int(n), 2), dtype=np.float64)

    if bad_kind == "inf":
        bad_logprior = lambda z: float("inf")
    elif bad_kind == "nan":
        bad_logprior = lambda z: float("nan")
    else:
        # Catastrophic cancellation: (logp(z) - 1e20) + 1e20 == 0.0 != logp(z).
        bad_logprior = lambda z: 1e20

    with pytest.raises(_jax_lane.ParityGateError):
        blackjax_smc_adapter.run_blackjax_smc(
            case_id=f"derived_bad_{bad_kind}",
            logp=target_logp,
            dim=2,
            reference_lp_grad=target_ref,
            n_particles=8,
            num_chains=2,
            logprior_fn=bad_logprior,
            sample_prior_fn=sample_prior,
        )


# ---------------------------------------------------------------------------
# 4. Track 1 32-point constrained-space parity receipt helper
# ---------------------------------------------------------------------------


def test_constrained_parity_points_respects_all_domains_and_determinism() -> None:
    specs = (
        ConstrainedParamSpec("mu", "real"),
        ConstrainedParamSpec("sigma", "positive"),
        ConstrainedParamSpec("rate", "lower", lower=2.0),
        ConstrainedParamSpec("cap", "upper", upper=-1.0),
        ConstrainedParamSpec("rho", "interval", lower=-1.0, upper=1.0),
        ConstrainedParamSpec("w", "simplex", size=3),
        ConstrainedParamSpec("c", "ordered", size=3),
    )
    pts1 = constrained_parity_points(specs, seed=42)
    pts2 = constrained_parity_points(specs, seed=42)
    assert pts1.shape == (CONSTRAINED_PARITY_POINTS, 1 + 1 + 1 + 1 + 1 + 3 + 3)
    assert np.array_equal(pts1, pts2)
    assert np.all(pts1[:, 1] > 0.0)
    assert np.all(pts1[:, 2] > 2.0)
    assert np.all(pts1[:, 3] < -1.0)
    assert np.all((pts1[:, 4] > -1.0) & (pts1[:, 4] < 1.0))
    simplex = pts1[:, 5:8]
    assert np.all(simplex > 0.0)
    assert np.allclose(np.sum(simplex, axis=1), 1.0)
    ordered = pts1[:, 8:11]
    assert np.all(np.diff(ordered, axis=1) > 0.0)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_constrained_parity_points_cholesky_corr_valid_factors(k: int) -> None:
    spec = ConstrainedParamSpec(f"L_omega_{k}", "cholesky_corr", size=k)
    assert spec.unconstrained_size == k * (k - 1) // 2
    assert spec.constrained_size == k * k
    pts = constrained_parity_points((spec,), seed=100 + k)
    assert pts.shape == (CONSTRAINED_PARITY_POINTS, k * k)
    # All 32 probes must be pairwise distinct and strictly valid Cholesky correlation factors.
    pair_linf = np.max(np.abs(pts[:, None, :] - pts[None, :, :]), axis=2)
    np.fill_diagonal(pair_linf, math.inf)
    assert float(np.min(pair_linf)) > 1e-6

    for row in pts:
        mat = row.reshape(k, k)
        # Positive diagonal
        assert np.all(np.diag(mat) > 0.0)
        # Unit row norms
        assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-14, rtol=0.0)
        # Strictly lower-triangular (upper triangle == 0)
        assert np.all(mat[np.triu_indices(k, k=1)] == 0.0)
        # SPD correlation matrix L L^T with unit diagonal
        corr = mat @ mat.T
        assert np.allclose(np.diag(corr), 1.0, atol=1e-14, rtol=0.0)
        assert np.all(np.linalg.eigvalsh(corr) > 0.0)


def test_cholesky_corr_transform_is_strictly_injective_at_large_inputs() -> None:
    spec = ConstrainedParamSpec("L_2", "cholesky_corr", size=2)
    l16 = spec.constrain(np.array([16.0])).reshape(2, 2)
    l17 = spec.constrain(np.array([17.0])).reshape(2, 2)
    assert not np.allclose(l16, l17, atol=1e-12, rtol=0.0)
    for mat in (l16, l17):
        assert np.all(np.diag(mat) > 0.0)
        assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-14, rtol=0.0)
        assert mat[0, 1] == 0.0
        corr = mat @ mat.T
        assert np.allclose(np.diag(corr), 1.0, atol=1e-14, rtol=0.0)
        assert np.all(np.linalg.eigvalsh(corr) > 0.0)


def test_constrained_parity_enforces_32_distinct_probes_and_componentwise_gradients() -> None:
    pts32 = constrained_parity_points(2, seed=99)

    def identity_lp_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return float(-0.5 * np.sum(theta**2)), -theta

    # 1D models (real, 2-simplex, 2x2 cholesky_corr) must also produce 32 pairwise-distinct probes.
    pts_1d = constrained_parity_points(1, seed=13)
    rec_1d = require_constrained_parity("dim1_ok", identity_lp_grad, identity_lp_grad, pts_1d)
    assert rec_1d.passed is True

    # 1) Reject fewer than 32 probes by default and reject min_points < 32 override attempts.
    with pytest.raises(ValueError, match="at least 32"):
        check_constrained_parity("too_few", identity_lp_grad, identity_lp_grad, pts32[:31])
    with pytest.raises(ValueError, match="at least 32"):
        require_constrained_parity("too_few", identity_lp_grad, identity_lp_grad, pts32[:8])
    with pytest.raises(ValueError, match="min_points must be >= 32"):
        check_constrained_parity("bypass_floor", identity_lp_grad, identity_lp_grad, pts32[:1], min_points=1)
    with pytest.raises(ValueError, match="min_points must be >= 32"):
        require_constrained_parity("bypass_floor", identity_lp_grad, identity_lp_grad, pts32, min_points=1)

    # 2) Reject duplicate probes (exact and near-duplicate).
    dup_exact = pts32.copy()
    dup_exact[17] = dup_exact[3]
    with pytest.raises(ValueError, match="pairwise distinct"):
        check_constrained_parity("dup_exact", identity_lp_grad, identity_lp_grad, dup_exact)

    dup_near = pts32.copy()
    dup_near[5] = dup_near[0] + 1e-15
    with pytest.raises(ValueError, match="pairwise distinct"):
        check_constrained_parity("dup_near", identity_lp_grad, identity_lp_grad, dup_near)

    # 3) Componentwise gradient check: huge component 1e12 must NOT mask sign flip on component 1.0 vs -1.0.
    def huge_ref(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return float(1e12 * theta[0] + theta[1]), np.array([1e12, 1.0], dtype=np.float64)

    def huge_bad_cand(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return float(1e12 * theta[0] + theta[1]), np.array([1e12, -1.0], dtype=np.float64)

    rec_bad = check_constrained_parity("comp_grad_fail", huge_ref, huge_bad_cand, pts32)
    assert rec_bad.passed is False
    assert rec_bad.status == "mismatch"
    assert rec_bad.max_grad_rel_err >= 2.0

    # Within componentwise tolerance passes cleanly.
    def huge_ok_cand(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return float(1e12 * theta[0] + theta[1]), np.array([1e12 * (1.0 + 1e-11), 1.0 + 1e-11], dtype=np.float64)

    rec_ok = require_constrained_parity("comp_grad_ok", huge_ref, huge_ok_cand, pts32)
    assert rec_ok.passed is True
    assert rec_ok.status == "pass_exact"


def test_constrained_parity_exact_constant_offset_and_mismatch(tmp_path: Path) -> None:
    specs = (
        ConstrainedParamSpec("mu", "real"),
        ConstrainedParamSpec("sigma", "positive"),
    )
    pts = constrained_parity_points(specs, seed=7)
    assert pts.shape == (32, 2)

    def ref_fn(theta: np.ndarray) -> tuple[float, np.ndarray]:
        mu, sigma = float(theta[0]), float(theta[1])
        lp = -0.5 * (mu - 1.2) ** 2 / (sigma**2) - math.log(sigma) - 0.5 * sigma**2
        g_mu = -(mu - 1.2) / (sigma**2)
        g_sig = (mu - 1.2) ** 2 / (sigma**3) - 1.0 / sigma - sigma
        return lp, np.array([g_mu, g_sig], dtype=np.float64)

    # 1) Exact match -> pass_exact.
    rec_exact = require_constrained_parity(
        "m_exact",
        ref_fn,
        ref_fn,
        pts,
        reference_ppl="num",
        candidate_ppl="pymc_nutpie",
        param_names=("mu", "sigma"),
        seed=7,
    )
    assert rec_exact.passed is True
    assert rec_exact.status == "pass_exact"
    assert rec_exact.track == NATIVE_PPL_TRACK
    assert rec_exact.n_points == 32
    assert rec_exact.rel_tol == CONSTRAINED_REL_TOL
    assert rec_exact.abs_tol == CONSTRAINED_ABS_TOL
    assert rec_exact.lp_offset_nats == 0.0
    assert rec_exact.max_lp_abs_err == 0.0
    assert rec_exact.max_grad_abs_err == 0.0

    # 2) Constant additive normalizing offset -> pass_up_to_constant_offset.
    const_shift = 3.0 * math.log(2.0) - 0.5 * math.log(2.0 * math.pi)

    def cand_offset(theta: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = ref_fn(theta)
        return lp + const_shift + 1e-13, g + 1e-13

    rec_off = require_constrained_parity(
        "m_offset",
        ref_fn,
        cand_offset,
        pts,
        reference_ppl="num",
        candidate_ppl="numpyro",
        param_names=("mu", "sigma"),
        seed=7,
    )
    assert rec_off.passed is True
    assert rec_off.status == "pass_up_to_constant_offset"
    assert rec_off.lp_offset_nats == pytest.approx(const_shift, abs=1e-11)
    assert rec_off.max_lp_abs_err <= 1e-10
    assert rec_off.max_grad_abs_err <= 1e-10

    # Same offset fails when allow_constant_offset=False.
    rec_strict = check_constrained_parity(
        "m_offset",
        ref_fn,
        cand_offset,
        pts,
        allow_constant_offset=False,
    )
    assert rec_strict.passed is False
    assert rec_strict.status == "mismatch"

    # 3) Genuine non-constant log-density mismatch fails loudly.
    def cand_bad_lp(theta: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = ref_fn(theta)
        return lp + 1e-5 * float(theta[0]), g

    rec_bad_lp = check_constrained_parity("m_bad_lp", ref_fn, cand_bad_lp, pts)
    assert rec_bad_lp.passed is False
    assert rec_bad_lp.status == "mismatch"
    with pytest.raises(ConstrainedParityError, match="m_bad_lp"):
        require_constrained_parity("m_bad_lp", ref_fn, cand_bad_lp, pts)

    # 4) Genuine gradient mismatch fails even when log-density matches up to constant!
    def cand_bad_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = ref_fn(theta)
        return lp + const_shift, g + np.array([1e-5, 0.0])

    rec_bad_g = check_constrained_parity("m_bad_grad", ref_fn, cand_bad_grad, pts)
    assert rec_bad_g.passed is False
    assert rec_bad_g.status == "mismatch"

    # 5) Non-finite evaluation fails cleanly.
    def cand_nan(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return float("nan"), np.array([0.0, 0.0])

    rec_nan = check_constrained_parity("m_nan", ref_fn, cand_nan, pts)
    assert rec_nan.passed is False
    assert rec_nan.status == "mismatch"
    assert math.isinf(rec_nan.max_lp_abs_err)

    # 6) Manifest JSON dump/load roundtrip for v09_pymc_jax split.
    manifest_path = tmp_path / "v09_pymc_jax_parity_receipts.json"
    doc = dump_constrained_parity_receipts([rec_exact, rec_off], manifest_path, split_id="v09_pymc_jax")
    assert doc["split_id"] == "v09_pymc_jax"
    assert doc["n_receipts"] == 2
    assert doc["n_passed"] == 2
    assert doc["all_passed"] is True
    loaded_doc, loaded_receipts = load_constrained_parity_receipts(manifest_path)
    assert loaded_doc["track"] == NATIVE_PPL_TRACK
    assert loaded_receipts == [rec_exact, rec_off]
