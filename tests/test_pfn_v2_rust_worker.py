"""End-to-end NDJSON protocol, lifecycle, failure-mode & adapter tests for `rust_worker`."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from apin_eval.pfn_v2 import (
    PredictiveEstimate,
    RustPFNV2MartingaleSolver,
    RustPFNV2TrackASolver,
    RustPFNV2TrackBSolver,
    RustPFNV2WorkerClient,
    WORKER_PROTOCOL_VERSION,
    evaluate_loop_scaling,
    has_pfn_v2_worker_bin,
    resolve_pfn_v2_worker_bin,
    run_suite,
)
from apin_eval.pfn_v2.rust_worker import _parse_float_array, _parse_json_float
from apin_eval.pfn_v2.tasks import make_corr_gauss_task

MOCK_WORKER_SOURCE = r"""
import json, math, sys, time
import numpy as np

sessions = {}
loaded = {}

def mvnorm_logpdf(pts, mu, cov):
    d = len(mu)
    L = np.linalg.cholesky(cov)
    diff = (pts - mu[None, :]).T
    sol = np.linalg.solve(L, diff)
    quad = np.sum(sol * sol, axis=0)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    return -0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    op = req.get("op")
    try:
        if op == "ping":
            resp = {
                "ok": True,
                "protocol": "numenomics.pfn_v2_worker.v1",
                "capabilities": ["track_a_frozen", "track_a_martingale", "track_b_lofi_ftt"],
            }
        elif op == "stderr_flood":
            # Emit >128 KiB to stderr before replying to verify zero pipe deadlock
            sys.stderr.write(("stderr-line-" + "x" * 100 + "\n") * 1200)
            sys.stderr.flush()
            resp = {"ok": True, "flooded": True}
        elif op == "hang":
            time.sleep(5.0)
            resp = {"ok": True}
        elif op == "crash":
            sys.stderr.write("intentional crash for restart test\n")
            sys.stderr.flush()
            sys.exit(2)
        elif op == "load_weights":
            fid = req["family_id"]
            loaded[fid] = req["weights_path"]
            resp = {"ok": True, "family_id": fid, "sha256": "mock", "theta_dim": 8, "capability": "normalized_posterior"}
        elif op == "infer_posterior":
            if req["mode"] == "frozen_flow" and req["family_id"] not in loaded:
                raise RuntimeError(f"weights not loaded in active process for {req['family_id']}")
            X = np.asarray(req["context_x"], dtype=np.float64)
            y = np.asarray(req["context_y"], dtype=np.float64)
            d = int(req["theta_dim"])
            n_draws = int(req["n_draws"])
            rng = np.random.default_rng(int(req["seed"]))
            k = max(1, int(req.get("loop_budget") or 4))
            if X.shape[1] == d and y.ndim == 1:
                prec = X.T @ X / 0.25 + np.eye(d)
                mu = np.linalg.solve(prec, X.T @ y / 0.25)
                cov = np.linalg.inv(prec) + 1e-8 * np.eye(d)
            else:
                mu = np.zeros(d)
                cov = np.eye(d)
            scale = 1.0 + 0.8 * (0.5 ** k)
            cov_k = (scale ** 2) * cov
            L = np.linalg.cholesky(cov_k)
            draws = mu[None, :] + rng.normal(size=(n_draws, d)) @ L.T
            if req["mode"] == "frozen_flow":
                sid = req["session_id"]
                sessions[sid] = ("a", mu, cov_k)
                resp = {
                    "ok": True,
                    "capability": "normalized_posterior",
                    "draws": draws.tolist(),
                    "ood_score": float(np.mean(y ** 2)),
                    "loop_residuals": [0.5 ** step for step in range(1, k + 1)],
                    "session_id": sid,
                    "metadata": {"wall_ms": 0.5, "base_tau": 1.0},
                }
            else:
                resp = {
                    "ok": True,
                    "capability": "posterior_sampler",
                    "draws": draws.tolist(),
                    "ood_score": None,
                    "loop_residuals": None,
                    "session_id": None,
                    "metadata": {"wall_ms": 0.5},
                }
        elif op == "log_prob_posterior":
            kind, mu, cov = sessions[req["session_id"]]
            pts = np.asarray(req["points"], dtype=np.float64)
            lp = mvnorm_logpdf(pts, mu, cov)
            resp = {"ok": True, "log_q": [float(v) if math.isfinite(v) else "-inf" for v in lp]}
        elif op == "infer_predictive":
            Xc = np.asarray(req["x_ctx"], dtype=np.float64)
            yc = np.asarray(req["y_ctx"], dtype=np.float64)
            Xq = np.asarray(req["x_query"], dtype=np.float64)
            n, p = Xc.shape
            m = Xq.shape[0]
            X = np.column_stack((np.ones(n), Xc))
            Q = np.column_stack((np.ones(m), Xq))
            P = X.T @ X + np.diag([1e-6] + [1.0] * p)
            beta = np.linalg.solve(P, X.T @ yc)
            s2 = max(float(np.mean((yc - X @ beta) ** 2)), 1e-4)
            mu_q = Q @ beta
            cov_q = s2 * (np.eye(m) + Q @ np.linalg.solve(P, Q.T)) + 1e-8 * np.eye(m)
            L = np.linalg.cholesky(cov_q)
            rng = np.random.default_rng(int(req["seed"]))
            draws = mu_q[None, :] + rng.normal(size=(int(req["n_draws"]), m)) @ L.T
            if req["mode"] == "lofi_ftt":
                sid = req["session_id"]
                sessions[sid] = ("b", mu_q, cov_q)
                resp = {
                    "ok": True,
                    "capability": "normalized_posterior",
                    "draws": draws.tolist(),
                    "ood_score": 0.25,
                    "session_id": sid,
                    "metadata": {"branch": "H4_NeuralLoFiSchur"},
                }
            else:
                resp = {
                    "ok": True,
                    "capability": "posterior_sampler",
                    "draws": draws.tolist(),
                    "ood_score": None,
                    "session_id": None,
                    "metadata": {"branch": "H5_Martingale"},
                }
        elif op == "log_prob_predictive":
            kind, mu, cov = sessions[req["session_id"]]
            pts = np.asarray(req["y_points"], dtype=np.float64)
            if req.get("marginal"):
                sd = np.sqrt(np.diag(cov))
                out = []
                for row in pts:
                    m_lp = -0.5 * (math.log(2.0 * math.pi) + ((row - mu) / sd) ** 2) - np.log(sd)
                    out.append([float(v) for v in m_lp])
                resp = {"ok": True, "marginal_log_p": out}
            else:
                lp = mvnorm_logpdf(pts, mu, cov)
                resp = {"ok": True, "joint_log_p": [float(v) if math.isfinite(v) else "-inf" for v in lp]}
        else:
            resp = {"ok": False, "error": f"unknown op: {op}"}
    except Exception as exc:
        resp = {"ok": False, "error": str(exc)}
    sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
    sys.stdout.flush()
"""


def test_rust_pfn_v2_worker_adapters_end_to_end(tmp_path: Path):
    worker_py = tmp_path / "mock_pfn_v2_worker.py"
    worker_py.write_text(MOCK_WORKER_SOURCE, encoding="utf-8")

    wdir = tmp_path / "weights"
    wdir.mkdir()
    # Exercise both `.frozen_pfn_v2.json` and `.json` weight naming conventions
    (wdir / "r1_corr_gauss_d8.frozen_pfn_v2.json").write_text(
        json.dumps({"schema": "numenomics.frozen_pfn.v2"}), encoding="utf-8"
    )
    (wdir / "r1_banana_d8.json").write_text(
        json.dumps({"schema": "numenomics.frozen_pfn.v2"}), encoding="utf-8"
    )

    cmd = [sys.executable, str(worker_py)]
    with RustPFNV2WorkerClient(cmd) as client:
        pong = client.ping()
        assert pong["protocol"] == WORKER_PROTOCOL_VERSION

        # Verify >128 KiB stderr flood never deadlocks the persistent worker
        assert client.request({"op": "stderr_flood"})["flooded"] is True

        # Verify worker error does not crash persistent session
        with pytest.raises(RuntimeError, match="unknown op"):
            client.request({"op": "nonexistent_op"})
        assert client.ping()["ok"] is True

        sa = RustPFNV2TrackASolver(weights_dir=wdir, client=client)
        sb = RustPFNV2TrackBSolver(client=client)
        sm = RustPFNV2MartingaleSolver(client=client)

        rep = run_suite(
            [sa, sb, sm],
            preset_name="smoke",
            seed=2027,
            include_cascade_tasks=False,
        )
        ra = rep["track_a"]["NumenomicsPFNV2_TrackA"]["r1_corr_gauss_d8"]
        assert ra["n_fail"] == 0
        assert ra["density_normalization"]["passed"] is True
        assert ra["joint_log_q"] is not None
        assert rep["track_a"]["NumenomicsPFNV2_TrackA"]["r1_multimodal_d8"]["n_ok"] == 0

        rb = rep["track_b"]["NumenomicsPFNV2_TrackB"]["r4_real_diabetes"]
        assert rb["n_fail"] == 0
        assert rb["density_normalization"]["passed"] is True
        assert rb["joint_log_q"] is not None
        assert rb["dependence_gain"] is not None

        assert rep["track_a"]["NumenomicsPFNV2_Martingale"]["r1_corr_gauss_d8"]["n_fail"] == 0
        assert rep["track_a"]["NumenomicsPFNV2_Martingale"]["r1_corr_gauss_d8"]["joint_log_q"] is None
        assert rep["track_b"]["NumenomicsPFNV2_Martingale"]["r4_real_diabetes"]["n_fail"] == 0

        # Verify worker crash -> automatic restart -> automatic weight reload in fresh process!
        with pytest.raises(RuntimeError, match="intentional crash"):
            client.request({"op": "crash"})
        t0 = make_corr_gauss_task(601, d=8, n_ref_draws=64).stripped_for_solver()
        est_after_crash = sa.infer_posterior(t0, n_draws=64, rng=np.random.default_rng(3))
        assert est_after_crash.draws.shape == (64, 8)

        # Verify H2 loop-scaling harness works through NDJSON worker
        tasks = [make_corr_gauss_task(600 + i, d=8, n_ref_draws=128) for i in range(4)]
        ls = evaluate_loop_scaling(sa, tasks, k_grid=(1, 2, 4, 8), n_draws=128)
        assert all(r["n_fail"] == 0 for r in ls["per_k"])
        assert ls["improves_with_depth"] is True
        assert ls["residual_contracts"] is True


def test_worker_timeout_nonfinite_markers_and_sampler_batch_guard(tmp_path: Path):
    worker_py = tmp_path / "mock_pfn_v2_worker.py"
    worker_py.write_text(MOCK_WORKER_SOURCE, encoding="utf-8")

    # Timeout cleanly kills hung worker promptly without waiting for 5s sleep to complete
    with RustPFNV2WorkerClient([sys.executable, str(worker_py)], timeout_s=0.25) as client:
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="timed out"):
            client.request({"op": "hang"})
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"timeout cleanup blocked for {elapsed:.2f}s"
        # Client recovers cleanly on next call
        assert client.ping()["ok"] is True

    # Non-finite string marker decoding
    assert math.isinf(_parse_json_float("-inf")) and _parse_json_float("-inf") < 0
    assert math.isinf(_parse_json_float("inf")) and _parse_json_float("inf") > 0
    assert math.isnan(_parse_json_float("nan")) and math.isnan(_parse_json_float(None))
    arr = _parse_float_array([1.25, "-inf", "inf", "nan"])
    assert arr[0] == 1.25 and arr[1] == float("-inf") and arr[2] == float("inf") and math.isnan(arr[3])

    # Fail-closed guard: posterior_sampler cannot emit joint_log_prob_batch_fn
    draws = np.random.default_rng(0).normal(size=(16, 4))
    with pytest.raises(ValueError, match="posterior_sampler"):
        PredictiveEstimate(
            draws=draws,
            capability="posterior_sampler",
            joint_log_prob_batch_fn=lambda pts: np.zeros(len(pts)),
        )


def test_resolve_pfn_v2_worker_bin_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    fake_bin = tmp_path / "pfn_v2_worker"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("NUMENOMICS_PFN_V2_WORKER", str(fake_bin))
    assert resolve_pfn_v2_worker_bin() == fake_bin.resolve()
    assert has_pfn_v2_worker_bin() is True
    monkeypatch.setenv("NUMENOMICS_PFN_V2_WORKER", str(tmp_path / "missing_worker"))
    assert has_pfn_v2_worker_bin() is False
