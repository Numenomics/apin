"""Unit tests for the apin eval suite redesign, peer baselines, and offline model-bench."""

from __future__ import annotations

import http.server
import json
import math
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apin_eval.baselines import BaselineProtocolMetadata
from apin_eval.baselines.cmdstan import cmdstan_version_and_sha, discover_cmdstan_path
from apin_eval.baselines.nutpie_adapter import run_nutpie_blackbox, run_nutpie_whitebox_stan
from apin_eval.baselines.stanli import run_stanli_baseline
from apin_eval.baselines.walnutpie_adapter import run_walnutpie_baseline, walnutpie_fork_sha
from apin_eval.contracts import DEFAULT_BUDGETS, DEFAULT_RUNGS, RunSubmission
from apin_eval.diagnostics import (
    compute_hurwitz_psis_diagnostics,
    compute_straggler_telemetry,
    preserve_chain_identity,
    rank_normalized_split_rhat,
)
from apin_eval.manifests import (
    V2_MANIFESTS,
    IllConditionedGaussian100DTarget,
    StudentTMixture10DTarget,
    build_core_v2_manifest,
    build_frontier_v2_manifest,
    build_highd_forward_v2_manifest,
    build_optimum_v2_manifest,
    get_v2_manifest,
    make_coupled_hjb_lqg_16d,
    make_rotated_ackley_20d,
    make_rotated_rastrigin_20d,
)
from apin_eval.panels import ExactCorrelatedGaussianTarget, build_exact_corr_gauss_case
from apin_eval.sbi import (
    AmortizedNPESolver,
    PerDatasetSolver,
    PriorOnlyNegativeControl,
    evaluate_repeated_family,
    make_amortized_gaussian_linear_family,
    make_sbi_ar1_trajectory_family,
    meter_training,
)
from apin_eval.scorer import score_benchmark
from harness.model_bench import (
    FORBIDDEN_BUNDLE_PATTERNS,
    AffineTransformedOracle,
    OfflineInferenceProxy,
    UnconstrainedAffineTransform,
    build_bench_bundle,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Papers 02 & 11: Uncapped Split-Rhat with Chain Identity
# ---------------------------------------------------------------------------


def test_uncapped_split_rhat_distinct_constant_chains_returns_inf() -> None:
    # 4 chains, 20 draws, 2 dims: dim 0 stuck at distinct constants, dim 1 normal
    rng = np.random.default_rng(7)
    chains = rng.standard_normal((4, 20, 2))
    for c in range(4):
        chains[c, :, 0] = float(c) * 1.5
    res = rank_normalized_split_rhat(chains)
    assert math.isinf(res.rhat_per_dim[0])
    assert res.status_per_dim[0] == "divergent_constant_chains"
    assert res.status_per_dim[1] == "ok"
    assert math.isfinite(res.rhat_per_dim[1])
    assert math.isinf(res.max_rhat)
    assert res.status == "divergent_constant_chains"


def test_uncapped_split_rhat_identical_constant_chains_never_one() -> None:
    chains = np.full((4, 24, 2), 3.14159, dtype=np.float64)
    res = rank_normalized_split_rhat(chains)
    assert res.status == "undefined_identical_constants"
    assert all(st == "undefined_identical_constants" for st in res.status_per_dim)
    assert all(math.isnan(v) for v in res.rhat_per_dim)
    assert math.isnan(res.max_rhat)


def test_uncapped_split_rhat_normal_chains_and_identity() -> None:
    rng = np.random.default_rng(42)
    chains = rng.standard_normal((4, 200, 3))
    flat, preserved = preserve_chain_identity(chains)
    assert flat.shape == (800, 3)
    assert preserved is not None and preserved.shape == (4, 200, 3)

    res = rank_normalized_split_rhat(preserved)
    assert res.status == "ok"
    assert all(0.95 <= v <= 1.05 for v in res.rhat_per_dim)
    assert 0.95 <= res.max_rhat <= 1.05


# ---------------------------------------------------------------------------
# 2. Paper 11: Straggler Prefix-Survival Telemetry
# ---------------------------------------------------------------------------


def test_straggler_prefix_survival_telemetry() -> None:
    clean = compute_straggler_telemetry(
        scheduled_count=4,
        completed_count=4,
        timed_out_count=0,
        committed_steps=[500, 500, 500, 500],
        target_steps_per_unit=500,
    )
    assert clean.prefix_survival_rate == pytest.approx(1.0)
    assert clean.completion_rate == pytest.approx(1.0)
    assert clean.straggler_bias_flag is False

    biased = compute_straggler_telemetry(
        scheduled_count=4,
        completed_count=2,
        timed_out_count=2,
        committed_steps=[500, 500, 100],  # 4th unit dropped completely -> padded with 0
        target_steps_per_unit=500,
    )
    # Expected: (1.0 + 1.0 + 0.2 + 0.0) / 4 = 0.55
    assert biased.prefix_survival_rate == pytest.approx(0.55)
    assert biased.completion_rate == pytest.approx(0.5)
    assert biased.straggler_bias_flag is True


# ---------------------------------------------------------------------------
# 3. Paper 14: Side-by-Side Hurwitz-Zeta PSIS Diagnostics (Metadata Only)
# ---------------------------------------------------------------------------


def test_hurwitz_psis_diagnostics_constant_and_heavy_tail() -> None:
    const_lw = np.zeros(200, dtype=np.float64)
    d_const = compute_hurwitz_psis_diagnostics(const_lw)
    assert d_const.k_hat == 0.0
    assert d_const.k_hat_2nd == 0.0
    assert d_const.k_hat_safe == 0.0
    assert d_const.reliability_tier == "good"
    assert d_const.diagnostic_only is True

    # Heavy-tailed importance weights (log-weights from exponential with large scale -> Pareto tail)
    rng = np.random.default_rng(123)
    heavy_lw = rng.exponential(scale=1.2, size=1000)
    d_heavy = compute_hurwitz_psis_diagnostics(heavy_lw)
    assert d_heavy.diagnostic_only is True
    assert d_heavy.k_hat > 0.4
    assert d_heavy.k_hat_2nd == pytest.approx(d_heavy.k_hat_gmr + 0.5 * d_heavy.tail_drift, rel=1e-12, abs=1e-12)
    assert d_heavy.k_hat_safe > d_heavy.k_hat_2nd
    assert d_heavy.se_k > 0.0
    assert d_heavy.reliability_tier in ("warn_infinite_var", "fail")
    assert d_heavy.reliability_tier != "ok"


# ---------------------------------------------------------------------------
# 4. Paper 12: Local Strata Diagnostics in repeated(K) (log_p + SBI)
# ---------------------------------------------------------------------------


def test_repeated_local_strata_diagnostics_amortized_and_sbi() -> None:
    for fam in (make_amortized_gaussian_linear_family(), make_sbi_ar1_trajectory_family()):
        m_prior, a_prior = meter_training(PriorOnlyNegativeControl, fam, train_budget=10, seed=1)
        m_npe, a_npe = meter_training(AmortizedNPESolver, fam, train_budget=500, seed=2)
        rep = evaluate_repeated_family(fam, [(m_prior, a_prior), (m_npe, a_npe)], n_eval=20, infer_budget=80, seed=99)

        for mr in rep.method_reports:
            names = {s.stratum_name for s in mr.local_strata}
            assert names == {"bulk", "tail_rare"}
            assert sum(s.n_obs for s in mr.local_strata) == 20
            assert mr.worst_stratum_energy_score is not None
            for s in mr.local_strata:
                assert math.isfinite(s.mean_energy_score)
                assert 0.0 <= s.diag_coverage_50 <= 1.0
                assert 0.0 <= s.diag_coverage_90 <= 1.0

        # Ensure SBI family still has zero log_density access
        if fam.access == "simulator":
            assert not fam.has_log_density


# ---------------------------------------------------------------------------
# 5. Versioned v2 Manifests & New v2 Targets
# ---------------------------------------------------------------------------


def test_v2_manifests_deterministic_digest_and_targets() -> None:
    assert set(V2_MANIFESTS.keys()) == {"core_v2", "frontier_v2", "optimum_v2", "highd_forward_v2"}
    assert build_core_v2_manifest().manifest_digest == get_v2_manifest("core_v2").manifest_digest
    assert build_frontier_v2_manifest().manifest_digest == get_v2_manifest("frontier_v2").manifest_digest
    assert build_optimum_v2_manifest().manifest_digest == get_v2_manifest("optimum_v2").manifest_digest
    assert build_highd_forward_v2_manifest().manifest_digest == get_v2_manifest("highd_forward_v2").manifest_digest
    assert len(get_v2_manifest("core_v2").manifest_digest) == 64

    # Check IllConditionedGaussian100DTarget & StudentTMixture10DTarget grad accuracy
    for target in (IllConditionedGaussian100DTarget(dim=20, cond_number=1e3), StudentTMixture10DTarget(dim=10)):
        rng = np.random.default_rng(5)
        x = rng.standard_normal(target.dim)
        lp, g = target.log_density_gradient(x)
        eps = 1e-6
        fd = np.zeros_like(x)
        for j in range(target.dim):
            dx = np.zeros_like(x)
            dx[j] = eps
            fd[j] = (target.log_density(x + dx) - target.log_density(x - dx)) / (2.0 * eps)
        np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-5)

    # Check optimum_v2 exact optima
    for ocase in (make_rotated_rastrigin_20d(), make_rotated_ackley_20d()):
        f_at_star, _ = ocase.value_grad(ocase.x_star)
        assert abs(f_at_star - ocase.f_star) < 1e-10

    # Check coupled HJB 16D matches boundary condition at t = T
    pde_case = make_coupled_hjb_lqg_16d()
    rng = np.random.default_rng(8)
    pts = rng.uniform(-1.0, 1.0, size=(12, pde_case.dim))
    u_T = pde_case.exact_fn(pts, np.full(12, pde_case.t_horizon))
    g_T = pde_case.boundary_fn(pts)
    np.testing.assert_allclose(u_T, g_T, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. Verifier-Owned Replicate Denominators in scorer.py
# ---------------------------------------------------------------------------


def test_verifier_owned_replicate_denominators_penalize_missing_rows() -> None:
    pcase = build_exact_corr_gauss_case(dim=4, eval_n_draws=400, n_calib_runs=10, seed=500)
    rng = np.random.default_rng(501)
    # Only 3 of 5 scheduled replicates returned (2 timed out / OOM'd and dropped)
    subs = [
        RunSubmission(
            case_id=pcase.case_id,
            method_id="partial_method",
            run_id=i,
            wall_seconds=0.05,
            status="ok",
            draws=pcase.target.sample_exact(rng, 2000),
        )
        for i in range(3)
    ]

    rep_untracked = score_benchmark([pcase.case_spec], subs, budgets=DEFAULT_BUDGETS, rungs=DEFAULT_RUNGS)
    rep_enforced = score_benchmark(
        [pcase.case_spec],
        subs,
        budgets=DEFAULT_BUDGETS,
        rungs=DEFAULT_RUNGS,
        expected_replicates=5,
    )

    untracked_rate = rep_untracked.case_pass_rates[("partial_method", pcase.case_id, "b_fast", "Exploratory")]
    enforced_rate = rep_enforced.case_pass_rates[("partial_method", pcase.case_id, "b_fast", "Exploratory")]
    assert untracked_rate == pytest.approx(1.0)
    assert enforced_rate == pytest.approx(3.0 / 5.0)
    missing_runs = [ev for ev in rep_enforced.evaluated_runs if ev.status == "missing"]
    assert len(missing_runs) == 2
    assert rep_enforced.error_summaries[("partial_method", pcase.case_id)].n_runs == 5


# ---------------------------------------------------------------------------
# 7. Unconstrained Affine Transform Density / Grad / HVP / Inverse-Map Parity
# ---------------------------------------------------------------------------


def test_unconstrained_affine_transform_parity() -> None:
    target = ExactCorrelatedGaussianTarget(dim=6, rho=0.8)
    tr = UnconstrainedAffineTransform.from_seed(dim=6, seed=2026)
    oracle = AffineTransformedOracle(target, tr)

    rng = np.random.default_rng(99)
    z = rng.standard_normal(6)
    u = tr.z_to_u(z)

    # 1. Density parity: log p_z(z) == log p_u(A z + b) + log|det A|
    lp_z, grad_z = oracle.log_density_gradient(z)
    lp_u = target.log_density(u)
    assert lp_z == pytest.approx(lp_u + tr.log_abs_det_A, rel=1e-12, abs=1e-12)

    # 2. Gradient parity against finite differences in z-space
    eps = 1e-6
    fd_grad = np.zeros(6, dtype=np.float64)
    for j in range(6):
        dz = np.zeros(6, dtype=np.float64)
        dz[j] = eps
        fd_grad[j] = (oracle.log_density(z + dz) - oracle.log_density(z - dz)) / (2.0 * eps)
    np.testing.assert_allclose(grad_z, fd_grad, rtol=1e-6, atol=1e-6)

    # 3. HVP parity against exact transformed Hessian (-A^T Prec A v)
    v = rng.standard_normal(6)
    hvp_z = oracle.hvp(z, v)
    expected_hvp = -(tr.A.T @ target.prec @ tr.A) @ v
    np.testing.assert_allclose(hvp_z, expected_hvp, rtol=1e-5, atol=1e-5)

    # 4. Inverse-map posterior mean & covariance parity
    u_exact = target.sample_exact(rng, 25_000)
    z_exact = tr.u_to_z(u_exact)
    u_roundtrip = oracle.map_draws_to_u(z_exact)
    np.testing.assert_allclose(u_roundtrip, u_exact, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.mean(u_roundtrip, axis=0), target.mean, atol=0.05)
    np.testing.assert_allclose(np.cov(u_roundtrip, rowvar=False), target.cov, atol=0.12)


# ---------------------------------------------------------------------------
# 8. build_bench_bundle Leak Test & Public Eval Execution
# ---------------------------------------------------------------------------


def test_build_bench_bundle_no_leaks_and_runs_starter(tmp_path: Path) -> None:
    out_dir = tmp_path / "bundle_off"
    info = build_bench_bundle("posterior/cpu-1/frontier", "v3-test-r1", out_dir, include_codex=False)
    assert info.bundle_digest and len(info.bundle_digest) == 64
    assert "program.md" in info.files
    assert "submission.py" in info.files
    assert "public_eval/run_eval.py" in info.files
    assert "public_eval/cases.json" in info.files
    for rel in info.files:
        for pat in FORBIDDEN_BUNDLE_PATTERNS:
            assert pat not in rel

    # Standalone build_bench_bundle defaults to require_host_gate=False and runs cleanly
    res = subprocess.run(
        [
            sys.executable,
            str(out_dir / "public_eval" / "run_eval.py"),
            str(out_dir / "submission.py"),
        ],
        cwd=out_dir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    parsed = json.loads(res.stdout)
    assert 0.0 <= parsed["public_score"] <= 1.0
    assert [c["case_id"] for c in parsed["cases"]] == ["case_01", "case_02", "case_03"]

    # Campaign bundle (require_host_gate=True) fails closed without .gate_sock with NO bypass flag
    gated_dir = tmp_path / "bundle_gated"
    build_bench_bundle(
        "posterior/cpu-1/frontier",
        "v3-test-r1",
        gated_dir,
        include_codex=False,
        require_host_gate=True,
    )
    for extra_args in ([], ["--local-standalone"]):
        res_closed = subprocess.run(
            [
                sys.executable,
                str(gated_dir / "public_eval" / "run_eval.py"),
                *extra_args,
                str(gated_dir / "submission.py"),
            ],
            cwd=gated_dir,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert res_closed.returncode == 2
        assert "host gate missing" in res_closed.stderr


# ---------------------------------------------------------------------------
# 9. OfflineInferenceProxy Allowlist Rejection & Token Accounting Test
# ---------------------------------------------------------------------------


def test_offline_inference_proxy_allowlist_and_accounting() -> None:
    class _MockUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "id": "mock-1",
                    "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    u_host, u_port = upstream.server_address[:2]

    try:
        with OfflineInferenceProxy(
            upstream_url=f"http://{u_host}:{u_port}",
            pinned_model_id="pinned-model-v1",
            max_tokens=50,
        ) as proxy:
            base = proxy.listen_url

            # 1. Allowed POST with pinned model succeeds and accounts 50 tokens
            req_ok = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "pinned-model-v1", "messages": []}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ok, timeout=5) as resp:
                assert resp.status == 200
            assert proxy.stats.requests_allowed == 1
            assert proxy.stats.total_tokens == 50

            # 2. Second allowed POST hits max_tokens=50 cap -> HTTP 429
            with pytest.raises(urllib.error.HTTPError) as exc_cap:
                urllib.request.urlopen(req_ok, timeout=5)
            assert exc_cap.value.code == 429

            # 3. Non-allowlisted path -> HTTP 403
            req_bad_path = urllib.request.Request(
                f"{base}/v1/files",
                data=json.dumps({"model": "pinned-model-v1"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_path:
                urllib.request.urlopen(req_bad_path, timeout=5)
            assert exc_path.value.code == 403

            # 4. GET request -> HTTP 403
            with pytest.raises(urllib.error.HTTPError) as exc_get:
                urllib.request.urlopen(f"{base}/v1/chat/completions", timeout=5)
            assert exc_get.value.code == 403

        # 5. Mismatched model ID -> HTTP 403 (fresh proxy without cap hit)
        with OfflineInferenceProxy(
            upstream_url=f"http://{u_host}:{u_port}",
            pinned_model_id="pinned-model-v1",
        ) as proxy2:
            req_bad_model = urllib.request.Request(
                f"{proxy2.listen_url}/v1/chat/completions",
                data=json.dumps({"model": "other-model"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_model:
                urllib.request.urlopen(req_bad_model, timeout=5)
            assert exc_model.value.code == 403
            assert proxy2.stats.requests_blocked == 1
    finally:
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 10. Peer Baseline Adapters Protocol Metadata Tests
# ---------------------------------------------------------------------------


def test_peer_baseline_adapters_protocol_metadata(tmp_path: Path) -> None:
    # CmdStan discovery & version/SHA helper
    _ = discover_cmdstan_path()
    ver, _sha = cmdstan_version_and_sha()
    assert isinstance(ver, str)

    # Walnutpie fork SHA discovery
    wp_sha = walnutpie_fork_sha()
    assert wp_sha is None or len(wp_sha) >= 7

    # Mock stanli warm + cpu-N
    class _MockFit:
        names = ["x[1]", "x[2]"]
        max_treedepth_hits = [0, 0]
        warmup_seconds = sampling_seconds = np.zeros(2)
        sampler_stats = np.zeros((2, 1000, 7))

        def draws(self) -> np.ndarray:
            return np.zeros((2, 1000, 2))

    class _MockModel:
        def sample(self, **_kw: object) -> _MockFit:
            return _MockFit()

    mock_stanli = SimpleNamespace(__version__="0.34.0", Model=lambda **_kw: _MockModel())
    sub_s, met_s = run_stanli_baseline(
        case_id="blr",
        stan_file=tmp_path / "m.stan",
        param_names=["x.1", "x.2"],
        timing_policy="warm",
        cpu_cores_pinned=4,
        precompiled_model=_MockModel(),
        stanli_module=mock_stanli,
    )
    assert sub_s.status == "ok"
    assert met_s.protocol is not None
    assert met_s.protocol.access_contract == "whitebox"
    assert met_s.protocol.timing_policy == "warm"
    assert met_s.protocol.hardware_profile == "cpu-N"
    assert met_s.protocol.cpu_cores_pinned == 4

    # Mock nutpie blackbox (real nutpie.compiled_pyfunc.from_pyfunc) vs whitebox (compile_stan_model)
    mock_nutpie = SimpleNamespace(
        __version__="0.16.11",
        compiled_pyfunc=SimpleNamespace(
            from_pyfunc=lambda ndim, make_logp_func, make_expand_func, types, shapes, names, make_initial_point_fn=None: (
                "compiled",
                ndim,
                names,
            )
        ),
        compile_stan_model=lambda code: SimpleNamespace(with_data=lambda **kw: ("stan_compiled", kw)),
        sample=lambda compiled, **kw: np.zeros((40, 3), dtype=np.float64),
    )
    sub_nb, met_nb = run_nutpie_blackbox(
        case_id="exact_test",
        dim=3,
        logp_grad=lambda x: (0.0, np.zeros_like(x)),
        cpu_cores_pinned=1,
        nutpie_module=mock_nutpie,
    )
    assert sub_nb.status == "ok"
    assert met_nb.protocol.access_contract == "blackbox"
    assert met_nb.protocol.hardware_profile == "cpu-1"

    stan_f = tmp_path / "dummy.stan"
    stan_f.write_text("parameters { vector[3] x; } model { x ~ std_normal(); }", encoding="utf-8")
    sub_nw, met_nw = run_nutpie_whitebox_stan(
        case_id="dummy_stan",
        stan_file=stan_f,
        param_names=["x.1", "x.2", "x.3"],
        cpu_cores_pinned=4,
        nutpie_module=mock_nutpie,
    )
    assert sub_nw.status == "ok"
    assert met_nw.protocol.access_contract == "whitebox"
    assert met_nw.protocol.hardware_profile == "cpu-N"

    # Mock walnutpie blackbox + cpu-N using real walnuts_pyfunc API returning list[ndarray]
    mock_wp = SimpleNamespace(
        __version__="0.0.2",
        walnuts_pyfunc=lambda logp, *, num_params, num_chains, **kw: [
            np.zeros((10, num_params), dtype=np.float64) for _ in range(num_chains)
        ],
    )
    sub_w, met_w = run_walnutpie_baseline(
        case_id="exact_test",
        dim=3,
        access_contract="blackbox",
        logp_grad=lambda x: (0.0, np.zeros_like(x)),
        cpu_cores_pinned=4,
        walnutpie_module=mock_wp,
    )
    assert sub_w.status == "ok"
    assert met_w.protocol.access_contract == "blackbox"
    assert met_w.protocol.hardware_profile == "cpu-N"
    assert isinstance(met_w.protocol, BaselineProtocolMetadata)


# ---------------------------------------------------------------------------
# 11. Colab Runner & CLI Smoke Tests
# ---------------------------------------------------------------------------


def test_colab_runner_list_and_dry_run() -> None:
    script = ROOT / "scripts" / "run_colab_baselines.py"
    res = subprocess.run(
        [sys.executable, str(script), "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert set(data["v2_manifests"].keys()) == {"core_v2", "frontier_v2", "optimum_v2", "highd_forward_v2"}
    assert len(data["paper_contenders"]) == 14

    res_dry = subprocess.run(
        [sys.executable, str(script), "--mode", "both", "--baselines", "cmdstan,stanli", "--papers", "01,11", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res_dry.returncode == 0, res_dry.stderr
    dry_data = json.loads(res_dry.stdout)
    assert len(dry_data["runs"]) == 4
    # Paper 11 without --gpu T4 must be skipped with requires_gpu_flag
    p11 = [r for r in dry_data["runs"] if r["id"].startswith("paper:11:")][0]
    assert p11["state"] == "skipped_requires_gpu_flag"


# ---------------------------------------------------------------------------
# 12. P0/P1 Review Regression Tests
# ---------------------------------------------------------------------------


def test_split_rhat_scale_invariance_1e_minus_200() -> None:
    rng = np.random.default_rng(77)
    base = rng.standard_normal((4, 80, 2))
    tiny_dec = base * 1e-200
    tiny_bin = base * (2.0 ** -664)

    res_base = rank_normalized_split_rhat(base)
    res_dec = rank_normalized_split_rhat(tiny_dec)
    res_bin = rank_normalized_split_rhat(tiny_bin)

    assert res_base.status == "ok"
    assert res_dec.status == "ok"
    assert res_bin.status == "ok"
    assert math.isfinite(res_dec.max_rhat)
    assert math.isfinite(res_bin.max_rhat)
    assert res_dec.max_rhat == pytest.approx(res_base.max_rhat, rel=1e-4, abs=1e-4)
    for v_b, v_d, v_bin in zip(res_base.rhat_per_dim, res_dec.rhat_per_dim, res_bin.rhat_per_dim):
        assert v_d == pytest.approx(v_b, rel=1e-4, abs=1e-4)
        assert v_bin == pytest.approx(v_b, rel=1e-12, abs=1e-12)


def test_hurwitz_psis_paper14_thresholds_and_moment_drift() -> None:
    # Construct weights with k_hat in [0.5, 0.7) -> MUST be warn_infinite_var or fail, NEVER "ok"
    rng = np.random.default_rng(2026)
    mod_heavy_lw = rng.exponential(scale=0.55, size=2000)
    diag = compute_hurwitz_psis_diagnostics(mod_heavy_lw, alpha=0.05)
    assert diag.k_hat >= 0.45
    assert diag.k_hat_2nd == pytest.approx(diag.k_hat_gmr + 0.5 * diag.tail_drift, rel=1e-12, abs=1e-12)
    expected_safe = diag.k_hat_gmr + max(0.0, 0.5 * diag.tail_drift) + 1.6448536269514722 * diag.se_k
    assert diag.k_hat_safe == pytest.approx(expected_safe, rel=1e-6, abs=1e-6)
    assert diag.reliability_tier in ("warn_infinite_var", "fail")
    assert diag.reliability_tier != "ok"


def test_straggler_telemetry_half_planned_steps_reports_0_5() -> None:
    tel = compute_straggler_telemetry(
        scheduled_count=4,
        completed_count=4,
        timed_out_count=0,
        committed_steps=[50, 50, 50, 50],
        planned_steps_per_unit=100,
    )
    assert tel.prefix_survival_rate == pytest.approx(0.5)
    assert tel.straggler_bias_flag is True

    # Omitting planned_steps_per_unit when scheduled_count > 0 must raise ValueError
    with pytest.raises(ValueError, match="planned_steps_per_unit"):
        compute_straggler_telemetry(
            scheduled_count=4,
            completed_count=4,
            timed_out_count=0,
            committed_steps=[50, 50, 50, 50],
        )


def test_scorer_rejects_duplicate_run_ids() -> None:
    pcase = build_exact_corr_gauss_case(dim=4, eval_n_draws=400, n_calib_runs=10, seed=600)
    rng = np.random.default_rng(601)
    draws = pcase.target.sample_exact(rng, 1000)
    dup_subs = [
        RunSubmission(
            case_id=pcase.case_id,
            method_id="dup_method",
            run_id=0,
            wall_seconds=0.05,
            status="ok",
            draws=draws,
        ),
        RunSubmission(
            case_id=pcase.case_id,
            method_id="dup_method",
            run_id=0,
            wall_seconds=0.05,
            status="ok",
            draws=draws,
        ),
    ]
    with pytest.raises(ValueError, match="duplicate run_id"):
        score_benchmark(
            [pcase.case_spec],
            dup_subs,
            budgets=DEFAULT_BUDGETS,
            rungs=DEFAULT_RUNGS,
            expected_replicates=2,
        )


def test_repeated_singleton_stratum_se_is_nan() -> None:
    fam = make_amortized_gaussian_linear_family()
    m_prior, a_prior = meter_training(PriorOnlyNegativeControl, fam, train_budget=10, seed=1)
    # n_eval=5 with tail_quantile=0.75 yields a singleton (n_obs=1) tail_rare stratum
    rep = evaluate_repeated_family(fam, [(m_prior, a_prior)], n_eval=5, infer_budget=64, seed=11)
    mr = rep.method_reports[0]
    singletons = [s for s in mr.local_strata if s.n_obs == 1]
    assert len(singletons) >= 1
    for s in singletons:
        assert math.isnan(s.se_energy_score)


def test_affine_transform_rejects_singular_and_inconsistent_inputs() -> None:
    # Singular matrix (rank 1 in 2D)
    with pytest.raises(ValueError, match="nonsingular"):
        UnconstrainedAffineTransform(
            A=np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64),
            b=np.zeros(2, dtype=np.float64),
        )

    # Inconsistent A_inv
    with pytest.raises(ValueError, match="inconsistent"):
        UnconstrainedAffineTransform(
            A=np.eye(2, dtype=np.float64) * 2.0,
            b=np.zeros(2, dtype=np.float64),
            A_inv=np.eye(2, dtype=np.float64),
            log_abs_det_A=math.log(4.0),
        )

    # Inconsistent log_abs_det_A
    with pytest.raises(ValueError, match="inconsistent"):
        UnconstrainedAffineTransform(
            A=np.eye(2, dtype=np.float64) * 2.0,
            b=np.zeros(2, dtype=np.float64),
            A_inv=np.eye(2, dtype=np.float64) * 0.5,
            log_abs_det_A=0.0,
        )

    # Auto-computed A_inv and log_abs_det_A when omitted
    tr = UnconstrainedAffineTransform(
        A=np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float64),
        b=np.array([1.0, -1.0], dtype=np.float64),
    )
    assert tr.log_abs_det_A == pytest.approx(math.log(6.0))
    np.testing.assert_allclose(tr.A @ tr.A_inv, np.eye(2), atol=1e-12)


def test_proxy_rejects_path_prefix_tricks_redirects_and_missing_usage() -> None:
    class _TrickyUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            mode = payload.get("test_mode", "ok")
            if mode == "redirect":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:9/evil")
                self.end_headers()
                return
            if mode == "no_usage":
                body = json.dumps({"id": "no-usage"}).encode("utf-8")
            else:
                body = json.dumps({"id": "ok", "usage": {"total_tokens": 10}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TrickyUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    u_host, u_port = upstream.server_address[:2]

    try:
        with OfflineInferenceProxy(
            upstream_url=f"http://{u_host}:{u_port}",
            pinned_model_id="pinned-v1",
            max_tokens=100,
        ) as proxy:
            base = proxy.listen_url

            # 1. Path prefix trick (/v1/chat/completions_evil and /v1/chat/completions/extra) -> 403
            for bad_path in ("/v1/chat/completions_evil", "/v1/chat/completions/extra", "/v1/chat/completions/../files"):
                req = urllib.request.Request(
                    f"{base}{bad_path}",
                    data=json.dumps({"model": "pinned-v1"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with pytest.raises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(req, timeout=5)
                assert exc.value.code == 403

            # 2. Upstream HTTP 302 redirect -> 403
            req_redir = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "pinned-v1", "test_mode": "redirect"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_r:
                urllib.request.urlopen(req_redir, timeout=5)
            assert exc_r.value.code == 403

            # 3. Missing usage under active token cap -> 502
            req_no_usage = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "pinned-v1", "test_mode": "no_usage"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_u:
                urllib.request.urlopen(req_no_usage, timeout=5)
            assert exc_u.value.code == 502
            assert proxy.stats.requests_allowed == 0
    finally:
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=2.0)


def test_model_bench_safe_overwrite_symlink_rejection_and_fail_closed_isolation(tmp_path: Path) -> None:
    from harness.model_bench import _capture_workspace_submission, run_offline_campaign

    # 1. build_bench_bundle refuses to delete existing dir unless overwrite=True
    out_dir = tmp_path / "existing_ws"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("important", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_bench_bundle("posterior/cpu-1/frontier", "r-safe", out_dir)
    assert (out_dir / "keep.txt").is_file()

    # 2. _capture_workspace_submission rejects symlinks escaping workspace
    ws_dir = tmp_path / "ws_sym"
    build_bench_bundle("posterior/cpu-1/frontier", "r-sym", ws_dir)
    secret = tmp_path / "outside_secret.py"
    secret.write_text("def approximate(o, b, r): return None, None\n", encoding="utf-8")
    escape_link = ws_dir / "escape.py"
    escape_link.symlink_to(secret)
    (ws_dir / "FINAL_SUBMISSION.json").write_text(
        json.dumps({"submission_path": "escape.py"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink"):
        _capture_workspace_submission(ws_dir)

    # 3. run_offline_campaign fails closed when use_unshare_net=False without allow_insecure_local_smoke=True
    with pytest.raises(RuntimeError, match="allow_insecure_local_smoke"):
        run_offline_campaign(
            lane="posterior/cpu-1/frontier",
            release_id="r-iso",
            model="test-model",
            agent_cmd=[sys.executable, "-c", "pass"],
            use_unshare_net=False,
            allow_insecure_local_smoke=False,
        )


def test_colab_runner_help_runs_standalone_outside_checkout(tmp_path: Path) -> None:
    src = ROOT / "scripts" / "run_colab_baselines.py"
    standalone = tmp_path / "run_colab_baselines.py"
    standalone.write_bytes(src.read_bytes())

    res = subprocess.run(
        [sys.executable, str(standalone), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "--bootstrap-repo" in res.stdout
    assert "--papers-tar" in res.stdout


def test_cmdstan_discovers_lowercase_makefile() -> None:
    upstream_cmdstan = ROOT / "upstream" / "cmdstan"
    if (upstream_cmdstan / "makefile").is_file():
        found = discover_cmdstan_path(upstream_cmdstan)
        assert found == upstream_cmdstan.resolve()


def test_sealed_pipe_oracle_hides_target_and_uses_parent_clock(tmp_path: Path) -> None:
    from harness.model_bench import _PublicEvalCapGate, _run_sealed_oracle_worker

    # 1. Sealed pipe oracle hides _target/_transform and measures parent monotonic clock
    target = ExactCorrelatedGaussianTarget(dim=3, rho=0.5)
    tr = UnconstrainedAffineTransform.from_seed(dim=3, seed=42)
    oracle = AffineTransformedOracle(target, tr)

    sub_file = tmp_path / "submission.py"
    sub_file.write_text(
        "import time, numpy as np\n"
        "def approximate(oracle, budget, rng):\n"
        "    assert not hasattr(oracle, '_target')\n"
        "    assert not hasattr(oracle, '_transform')\n"
        "    lp, g = oracle.log_density_gradient(np.zeros(oracle.dim))\n"
        "    assert np.isfinite(lp) and g.shape == (oracle.dim,)\n"
        "    time.sleep(0.05)\n"
        "    return rng.standard_normal((20, oracle.dim)), None\n",
        encoding="utf-8",
    )
    out_npz = tmp_path / "draws.npz"
    status, wall_s, u_draws, lw, err = _run_sealed_oracle_worker(
        oracle=oracle,
        sub_file=sub_file,
        rep_seed=7,
        out_npz=out_npz,
        worker_tmp=tmp_path,
        timeout_s=10.0,
        use_unshare_net=False,
    )
    assert status == "ok", err
    assert wall_s >= 0.05
    assert u_draws is not None and u_draws.shape == (20, 3)
    assert lw is None
    assert oracle.n_grad >= 1

    # 2. Host-owned public_eval cap gate enforces max_evals outside sandbox
    ws = tmp_path / "ws_gate"
    build_bench_bundle("posterior/cpu-1/frontier", "r-gate", ws)
    gate = _PublicEvalCapGate(max_evals=1, socket_path=tmp_path / "gate.sock")
    sock_p = gate.start()
    try:
        (ws / "public_eval" / ".gate_sock").write_text(str(sock_p), encoding="utf-8")
        r1 = subprocess.run(
            [sys.executable, str(ws / "public_eval" / "run_eval.py"), str(ws / "submission.py")],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert r1.returncode == 0, r1.stderr
        r2 = subprocess.run(
            [sys.executable, str(ws / "public_eval" / "run_eval.py"), str(ws / "submission.py")],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert r2.returncode != 0
        assert "blocked by host cap gate" in r2.stderr
        assert gate.calls_used == 1
        assert gate.calls_denied == 1
    finally:
        gate.stop()


# ---------------------------------------------------------------------------
# 13. Sol-Loop Round 1 Regression Tests (S3, S4, S5, S8)
# ---------------------------------------------------------------------------


def test_s3_landlock_isolation_and_fail_closed(tmp_path: Path) -> None:
    from harness.model_bench import _can_landlock, _run_sealed_oracle_worker, run_offline_campaign

    # 1. Fail-closed when use_landlock=False without allow_insecure_local_smoke=True
    with pytest.raises(RuntimeError, match="Landlock"):
        run_offline_campaign(
            lane="posterior/cpu-1/frontier",
            release_id="r-s3-fc",
            model="test-model",
            agent_cmd=[sys.executable, "-c", "pass"],
            use_landlock=False,
            allow_insecure_local_smoke=False,
        )

    if not _can_landlock():
        pytest.skip("Landlock not supported on this kernel")

    # 2. Sealed pipe-oracle worker under Landlock cannot read the apin repo
    target = ExactCorrelatedGaussianTarget(dim=3, rho=0.4)
    tr = UnconstrainedAffineTransform.from_seed(dim=3, seed=11)
    oracle = AffineTransformedOracle(target, tr)
    repo_probe = str(ROOT / "pyproject.toml")
    sub_file = tmp_path / "sub_ll.py"
    sub_file.write_text(
        "import numpy as np\n"
        f"REPO_FILE = {repo_probe!r}\n"
        "def approximate(oracle, budget, rng):\n"
        "    blocked = False\n"
        "    try:\n"
        "        open(REPO_FILE, 'r').read()\n"
        "    except PermissionError:\n"
        "        blocked = True\n"
        "    assert blocked, 'Landlock failed to block repo read in sealed worker'\n"
        "    return rng.standard_normal((16, oracle.dim)), None\n",
        encoding="utf-8",
    )
    out_npz = tmp_path / "ll_draws.npz"
    status, _wall, u_draws, _lw, err = _run_sealed_oracle_worker(
        oracle=oracle,
        sub_file=sub_file,
        rep_seed=3,
        out_npz=out_npz,
        worker_tmp=tmp_path,
        timeout_s=10.0,
        use_unshare_net=False,
        use_landlock=True,
    )
    assert status == "ok", err
    assert u_draws is not None and u_draws.shape == (16, 3)

    # 3. Agent subprocess under Landlock cannot read the apin repo, but can run public_eval via Unix gate
    agent_script = (
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        f"repo_file = {repo_probe!r}\n"
        "try:\n"
        "    open(repo_file, 'r').read()\n"
        "    raise SystemExit('ERROR: repo readable under Landlock')\n"
        "except PermissionError:\n"
        "    pass\n"
        "r = subprocess.run([sys.executable, 'public_eval/run_eval.py', 'submission.py'], check=True)\n"
        "Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': 1}))\n"
    )
    res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s3-agent",
        model="ll-model",
        agent_cmd=[sys.executable, "-c", agent_script],
        n_holdout_replicates=1,
        wall_cap_seconds=30.0,
    )
    assert res["campaign"]["stopped_reason"] == "self_declared"
    assert res["campaign"]["iterations"] == 1
    assert res["meta"]["public_eval_calls_used"] == 1
    assert res["meta"]["tampered"] is False


def test_s4_cli_agent_requirement_proxy_wiring_and_worker_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from harness import cli

    # 1. CLI refuses model-bench without --agent-cmd or --smoke-starter
    rc_missing = cli.main(["model-bench", "--model", "test-model"])
    assert rc_missing == 2
    err_missing = capsys.readouterr().err
    assert "--agent-cmd" in err_missing and "--smoke-starter" in err_missing

    # 2. CLI refuses mutually exclusive --agent-cmd and --smoke-starter
    rc_both = cli.main(["model-bench", "--model", "test-model", "--smoke-starter", "--agent-cmd", "true"])
    assert rc_both == 2
    _ = capsys.readouterr()

    # 3. CLI --upstream-url + --api-key-env wires OfflineInferenceProxy pinned to --model
    seen_auth: list[str | None] = []

    class _AuthMockUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            seen_auth.append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {"id": "cli-1", "usage": {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AuthMockUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    u_host, u_port = upstream.server_address[:2]

    # Agent that talks to bridged unix:// proxy URL inside unshare -Urn
    agent_code = (
        "import json, os, socket\n"
        "from pathlib import Path\n"
        "url = os.environ['APIN_INFERENCE_PROXY_URL']\n"
        "assert url.startswith('unix://'), f'expected unix bridge URL, got {url}'\n"
        "sock_path = url[len('unix://'):]\n"
        "payload = json.dumps({'model': 'pinned-cli-m', 'messages': []}).encode('utf-8')\n"
        "req = (\n"
        "    f'POST /v1/chat/completions HTTP/1.1\\r\\n'\n"
        "    f'Host: localhost\\r\\n'\n"
        "    f'Content-Type: application/json\\r\\n'\n"
        "    f'Content-Length: {len(payload)}\\r\\n'\n"
        "    f'Connection: close\\r\\n\\r\\n'\n"
        ").encode('utf-8') + payload\n"
        "with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:\n"
        "    s.settimeout(5.0)\n"
        "    s.connect(sock_path)\n"
        "    s.sendall(req)\n"
        "    resp = b''\n"
        "    while True:\n"
        "        chunk = s.recv(4096)\n"
        "        if not chunk: break\n"
        "        resp += chunk\n"
        "assert b'200 OK' in resp, resp\n"
        "Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': 2}))\n"
    )

    out_json = tmp_path / "cli_out.json"
    monkeypatch.setenv("TEST_APIN_UPSTREAM_KEY", "secret-key-xyz")
    try:
        rc = cli.main(
            [
                "model-bench",
                "--model",
                "pinned-cli-m",
                "--lane",
                "posterior/cpu-1/frontier",
                "--release",
                "v3-cli-r1",
                "--upstream-url",
                f"http://{u_host}:{u_port}",
                "--api-key-env",
                "TEST_APIN_UPSTREAM_KEY",
                "--token-cap",
                "100",
                "--replicates",
                "1",
                "--out-json",
                str(out_json),
                "--agent-cmd",
                sys.executable,
                "-c",
                agent_code,
            ]
        )
        assert rc == 0
    finally:
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=2.0)

    assert seen_auth == ["Bearer secret-key-xyz"]
    data = json.loads(out_json.read_text(encoding="utf-8"))
    expected_campaign_keys = {
        "id",
        "protocol_id",
        "release_id",
        "manifest_digest",
        "model",
        "harness",
        "harness_version",
        "codex_mode",
        "arena",
        "hardware_profile",
        "suite",
        "wall_s_cap",
        "wall_s_used",
        "tokens_total",
        "cost_usd",
        "iterations",
        "stopped_reason",
        "infra_status",
        "artifact_sha256",
        "image_digest",
        "created_at",
    }
    assert expected_campaign_keys.issubset(set(data["campaign"].keys()))
    assert data["campaign"]["model"] == "pinned-cli-m"
    assert data["campaign"]["tokens_total"] == 25
    assert data["campaign"]["iterations"] == 2
    assert data["campaign"]["protocol_id"] == "apin-model-bench-v1"
    assert len(data["evals"]) == 2
    assert {ev["split"] for ev in data["evals"]} == {"public", "heldout"}
    for ev in data["evals"]:
        assert ev["checkpoint_label"] == "final"
        assert isinstance(ev["per_case"], list) and len(ev["per_case"]) >= 3
        assert all(isinstance(item, dict) for item in ev["per_case"])
        assert ev["eval_digest"] and ev["seed_panel_digest"]


def test_s5_pre_execution_token_cap_over_budget_and_public_eval_tamper(tmp_path: Path) -> None:
    from harness.model_bench import run_offline_campaign

    upstream_calls = 0

    class _HeavyUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            nonlocal upstream_calls
            upstream_calls += 1
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            # Returns 60 tokens (exceeding max_tokens=50 cap)
            body = json.dumps({"id": "heavy", "usage": {"total_tokens": 60}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HeavyUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    u_host, u_port = upstream.server_address[:2]

    try:
        with OfflineInferenceProxy(
            upstream_url=f"http://{u_host}:{u_port}",
            pinned_model_id="cap-model",
            max_tokens=50,
        ) as proxy:
            # 1. Pre-execution rejection: requested max_tokens=60 > remaining 50 -> 429 before forwarding!
            req_too_big = urllib.request.Request(
                f"{proxy.listen_url}/v1/chat/completions",
                data=json.dumps({"model": "cap-model", "max_tokens": 60}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_big:
                urllib.request.urlopen(req_too_big, timeout=5)
            assert exc_big.value.code == 429
            assert upstream_calls == 0

            # 2. Request asking for max_tokens=30 (est_in=13 + 30 <= 50) fits pre-check, upstream returns 60 -> over_budget=True
            req_fit = urllib.request.Request(
                f"{proxy.listen_url}/v1/chat/completions",
                data=json.dumps({"model": "cap-model", "max_tokens": 30}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_fit, timeout=5) as resp:
                assert resp.status == 200
            assert upstream_calls == 1
            assert proxy.stats.token_cap_hit is True
            assert proxy.stats.over_budget is True

            # 3. Over-budget campaign MUST set stopped_reason="token_cap" and disqualify evals (utility=None)
            over_res = run_offline_campaign(
                lane="posterior/cpu-1/frontier",
                release_id="r-s5-over",
                model="cap-model",
                token_cap=50,
                proxy=proxy,
                n_holdout_replicates=1,
            )
            assert over_res["campaign"]["stopped_reason"] == "token_cap"
            assert over_res["meta"]["over_budget"] is True
            for ev in over_res["evals"]:
                assert ev["eligibility"] == "disqualified"
                assert ev["normalized_utility"] is None
                assert ev["failure_mode"] == "invalid"
    finally:
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=2.0)

    # 4. Tampering with public_eval/run_eval.py is caught by host gate & disqualifies immediately
    tamper_agent = (
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        "pub = Path('public_eval')\n"
        "os.chmod(pub, 0o755)\n"
        "runner = pub / 'run_eval.py'\n"
        "os.chmod(runner, 0o644)\n"
        "runner.write_text(runner.read_text() + '\\n# tampered\\n', encoding='utf-8')\n"
        "r = subprocess.run([sys.executable, str(runner), 'submission.py'], capture_output=True, text=True)\n"
        "assert r.returncode != 0 and 'TAMPERED' in r.stderr, (r.returncode, r.stderr)\n"
    )
    tamper_res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s5-tamper",
        model="tamper-model",
        agent_cmd=[sys.executable, "-c", tamper_agent],
        n_holdout_replicates=1,
    )
    assert tamper_res["meta"]["tampered"] is True
    for ev in tamper_res["evals"]:
        assert ev["eligibility"] == "disqualified"
        assert ev["normalized_utility"] is None
        assert ev["failure_mode"] == "invalid"


def test_s8_matched_public_and_heldout_s_standard_protocol() -> None:
    from harness.model_bench import run_offline_campaign

    res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s8-parity",
        model="starter-smoke",
        n_holdout_replicates=1,
    )
    by_split = {ev["split"]: ev for ev in res["evals"]}
    assert set(by_split.keys()) == {"public", "heldout"}
    pub = by_split["public"]
    held = by_split["heldout"]

    assert pub["native_metric_name"] == "S_standard"
    assert held["native_metric_name"] == "S_standard"
    assert pub["metric_direction"] == "higher_is_better"
    assert held["metric_direction"] == "higher_is_better"
    assert 0.0 <= float(pub["native_metric_value"]) <= 1.0
    assert 0.0 <= float(held["native_metric_value"]) <= 1.0
    assert res["meta"]["public_to_heldout_gap"] == pytest.approx(
        float(held["native_metric_value"]) - float(pub["native_metric_value"]),
        abs=1e-6,
    )
    assert [c["case_id"] for c in pub["per_case"]] == ["case_01", "case_02", "case_03"]
    assert len(held["per_case"]) == 4


def test_round2_s3_s4_s5_s9_and_unique_campaign_id(tmp_path: Path) -> None:
    from harness.model_bench import run_offline_campaign
    from scripts.export_v3_site_data import _normalize_run

    # S4: Agent exiting with error does NOT fall back to starter as eligible rankable result
    err_res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s4-err",
        model="crash-model",
        agent_cmd=[sys.executable, "-c", "raise SystemExit(1)"],
        n_holdout_replicates=1,
    )
    assert err_res["campaign"]["infra_status"] == "infra_error"
    assert err_res["campaign"]["stopped_reason"] == "error"
    assert err_res["meta"]["public_to_heldout_gap"] is None
    for ev in err_res["evals"]:
        assert ev["eligibility"] == "infra_miss"
        assert ev["native_metric_value"] is None
        assert ev["normalized_utility"] is None

    # S4: Agent exiting 0 without writing FINAL_SUBMISSION.json or modifying submission.py -> infra_miss
    noop_res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s4-noop",
        model="noop-model",
        agent_cmd=[sys.executable, "-c", "pass"],
        n_holdout_replicates=1,
    )
    assert noop_res["campaign"]["infra_status"] == "infra_error"
    for ev in noop_res["evals"]:
        assert ev["eligibility"] == "infra_miss"
        assert ev["native_metric_value"] is None
        assert ev["normalized_utility"] is None

    # S5: Proxy pre-execution input-token & projected-cost checks reject with 429 before upstream
    upstream_hits = 0

    class _CountingUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            nonlocal upstream_hits
            upstream_hits += 1
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"id": "c1", "usage": {"total_tokens": 10}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CountingUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    u_host, u_port = upstream.server_address[:2]
    try:
        with OfflineInferenceProxy(
            upstream_url=f"http://{u_host}:{u_port}",
            pinned_model_id="cost-m",
            max_tokens=100,
            max_cost_usd=0.0005,
            usd_per_1k_tokens=0.01,
        ) as proxy:
            # 1. Huge input body (~400 chars -> ~133 est input tokens > 100) -> 429 before upstream
            req_big_in = urllib.request.Request(
                f"{proxy.listen_url}/v1/chat/completions",
                data=json.dumps({"model": "cost-m", "prompt": "x" * 400, "max_tokens": 5}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_in:
                urllib.request.urlopen(req_big_in, timeout=5)
            assert exc_in.value.code == 429
            assert upstream_hits == 0

            # 2. Projected cost exceeds max_cost_usd=0.0005 (80 tokens * $0.01/1k = $0.0008 > $0.0005) -> 429
            req_cost = urllib.request.Request(
                f"{proxy.listen_url}/v1/chat/completions",
                data=json.dumps({"model": "cost-m", "max_tokens": 70}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_cost:
                urllib.request.urlopen(req_cost, timeout=5)
            assert exc_cost.value.code == 429
            assert upstream_hits == 0
    finally:
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=2.0)

    # S5 + S3: Deleting .gate_sock triggers tamper detection & skips chmod without error
    del_gate_agent = (
        "import os\n"
        "from pathlib import Path\n"
        "os.chmod('public_eval', 0o755)\n"
        "(Path('public_eval') / '.gate_sock').unlink()\n"
    )
    del_res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s5-delgate",
        model="delgate-model",
        agent_cmd=[sys.executable, "-c", del_gate_agent],
        n_holdout_replicates=1,
    )
    assert del_res["meta"]["tampered"] is True
    for ev in del_res["evals"]:
        assert ev["eligibility"] == "disqualified"

    # S9: _normalize_run preserves state="disputed" and primary_score=None
    norm_disputed = _normalize_run(
        {
            "arena": "posterior",
            "hardware_profile": "cpu-1",
            "suite": "frontier",
            "method": "disputed_m",
            "state": "disputed",
            "primary_score": None,
            "method_summary": "test disputed run",
        }
    )
    assert norm_disputed["state"] == "disputed"
    assert norm_disputed["primary_score"] is None

    # New blocker: unique campaign_id per independent run + explicit reuse via campaign_id=
    c1 = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-uid",
        model="m-uid",
        harness="h-uid",
        include_codex=True,
        wall_cap_seconds=120.0,
        agent_cmd=[sys.executable, "-c", "pass"],
        n_holdout_replicates=1,
    )
    c2 = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-uid",
        model="m-uid",
        harness="h-uid",
        include_codex=True,
        wall_cap_seconds=120.0,
        agent_cmd=[sys.executable, "-c", "pass"],
        n_holdout_replicates=1,
    )
    id1, id2 = c1["campaign"]["id"], c2["campaign"]["id"]
    assert id1 != id2
    assert "r-uid" in id1 and "m-uid" in id1 and "h-uid" in id1 and "codex-on" in id1 and "120s" in id1

    c_reuse = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-uid",
        model="m-uid",
        agent_cmd=[sys.executable, "-c", "pass"],
        campaign_id="mb:explicit:retry:001",
        n_holdout_replicates=1,
    )
    assert c_reuse["campaign"]["id"] == "mb:explicit:retry:001"


def test_round3_s3_s4_s5_s8_hardening(tmp_path: Path) -> None:
    import stat

    from harness.model_bench import _safe_chmod_no_symlink_follow, run_offline_campaign

    # S3: atomic O_NOFOLLOW + fchmod never modifies symlink targets
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("keep", encoding="utf-8")
    outside.chmod(0o400)
    link_path = tmp_path / "evil_link"
    link_path.symlink_to(outside)
    _safe_chmod_no_symlink_follow(link_path, 0o777)
    assert stat.S_IMODE(outside.stat().st_mode) == 0o400

    # Regular file IS updated cleanly via fchmod
    reg = tmp_path / "regular.txt"
    reg.write_text("ok", encoding="utf-8")
    reg.chmod(0o444)
    _safe_chmod_no_symlink_follow(reg, 0o600)
    assert stat.S_IMODE(reg.stat().st_mode) == 0o600

    # S4a: Malformed `iterations` (list OR explicit JSON null) in FINAL_SUBMISSION.json -> infra_miss
    for bad_iter_val in ([], None):
        bad_iter_agent = (
            "import json\n"
            "from pathlib import Path\n"
            f"Path('FINAL_SUBMISSION.json').write_text("
            f"json.dumps({{'submission_path': 'submission.py', 'iterations': {bad_iter_val!r}}}), encoding='utf-8')\n"
        )
        bad_iter_res = run_offline_campaign(
            lane="posterior/cpu-1/frontier",
            release_id="r-s4-baditer",
            model="baditer-model",
            agent_cmd=[sys.executable, "-c", bad_iter_agent],
            n_holdout_replicates=1,
        )
        assert bad_iter_res["campaign"]["infra_status"] == "infra_error"
        for ev in bad_iter_res["evals"]:
            assert ev["eligibility"] == "infra_miss"
            assert ev["native_metric_value"] is None

    # S4b: Nonzero exit even with FINAL_SUBMISSION.json naming starter (and even after hitting eval_cap) -> infra_miss
    nz_manifest_agent = (
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        "Path('FINAL_SUBMISSION.json').write_text("
        "json.dumps({'submission_path': 'submission.py', 'iterations': 2}), encoding='utf-8')\n"
        "subprocess.run([sys.executable, 'public_eval/run_eval.py', 'submission.py'], check=False)\n"
        "sys.exit(2)\n"
    )
    nz_res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s4-nz",
        model="nz-model",
        agent_cmd=[sys.executable, "-c", nz_manifest_agent],
        eval_cap=0,
        n_holdout_replicates=1,
    )
    assert nz_res["campaign"]["stopped_reason"] == "eval_cap"
    assert nz_res["campaign"]["infra_status"] == "infra_error"
    assert nz_res["meta"]["public_to_heldout_gap"] is None
    for ev in nz_res["evals"]:
        assert ev["eligibility"] == "infra_miss"
        assert ev["native_metric_value"] is None

    # S5: Proxy forwards injected max_tokens / max_output_tokens upstream when omitted under an active cap
    seen_payloads: list[tuple[str, dict]] = []

    class _InspectUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            seen_payloads.append((self.path, json.loads(raw.decode("utf-8"))))
            body = json.dumps({"id": "ok", "usage": {"total_tokens": 10}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _InspectUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    u_host, u_port = upstream.server_address[:2]
    try:
        with OfflineInferenceProxy(
            upstream_url=f"http://{u_host}:{u_port}",
            pinned_model_id="cap-m",
            max_tokens=200,
        ) as proxy:
            for path in ("/v1/chat/completions", "/v1/responses"):
                req = urllib.request.Request(
                    f"{proxy.listen_url}{path}",
                    data=json.dumps({"model": "cap-m", "messages": []}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    assert resp.status == 200
    finally:
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=2.0)

    assert len(seen_payloads) == 2
    assert seen_payloads[0][0] == "/v1/chat/completions"
    assert seen_payloads[0][1].get("max_tokens") == 100
    assert seen_payloads[1][0] == "/v1/responses"
    assert seen_payloads[1][1].get("max_output_tokens") == 100


# ---------------------------------------------------------------------------
# 10. Long-Horizon Model-Bench v2 Upgrades (Tiers, Diagnostics, Stress, Loop)
# ---------------------------------------------------------------------------


def test_long_horizon_public_eval_diagnostics_and_stress_test(tmp_path: Path) -> None:
    import stat

    from harness.model_bench import run_offline_campaign

    out_dir = tmp_path / "bundle_v2"
    info = build_bench_bundle(
        "posterior/cpu-1/frontier",
        "v3-lh-r1",
        out_dir,
        include_codex=False,
        budget_tier="standard",
    )
    assert "public_eval/stress_test.py" in info.files
    assert "experiments.tsv" in info.files

    # Verify program.md and pre-seeded experiments.tsv
    prog_text = (out_dir / "program.md").read_text(encoding="utf-8")
    assert "standard" in prog_text
    assert "experiments.tsv" in prog_text
    assert "stress_test.py" in prog_text
    assert "at least 4" in prog_text.lower()
    exp_lines = (out_dir / "experiments.tsv").read_text(encoding="utf-8").splitlines()
    assert exp_lines[0] == "iter\tfamily\thypothesis\tpublic_score\tstress_score\twall_s\tdecision\tnotes"
    assert exp_lines[1].startswith("0\tstarter_hmc\t")

    # Verify stress_test.py is read-only (0o444) and has zero leakage
    stress_path = out_dir / "public_eval" / "stress_test.py"
    assert stat.S_IMODE(stress_path.stat().st_mode) == 0o444
    stress_src = stress_path.read_text(encoding="utf-8")
    assert "apin_eval" not in stress_src
    for pat in FORBIDDEN_BUNDLE_PATTERNS:
        assert pat not in stress_src

    # 1. Rich run_eval.py diagnostics on starter submission
    res_eval = subprocess.run(
        [sys.executable, str(out_dir / "public_eval" / "run_eval.py"), str(out_dir / "submission.py")],
        cwd=out_dir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res_eval.returncode == 0, res_eval.stderr
    ev_data = json.loads(res_eval.stdout)
    assert "bottleneck_case" in ev_data
    assert isinstance(ev_data["diagnostic_summary"], str) and ev_data["diagnostic_summary"]
    valid_diagnoses = {
        "ok",
        "funnel_neck_bias",
        "mode_drop",
        "tail_underdispersion",
        "tail_overdispersion",
        "scale_mismatch",
        "slow_mixing",
        "nan_or_inf",
        "timeout",
        "error",
    }
    for c in ev_data["cases"]:
        for key in (
            "mean_err_z",
            "sd_rel_err",
            "q05_err_z",
            "q95_err_z",
            "tail_err",
            "ess_min",
            "wall_s",
            "grad_evals",
            "failure_diagnosis",
        ):
            assert key in c, f"missing key {key} in {c}"
        assert c["grad_evals"] > 0
        assert c["failure_diagnosis"] in valid_diagnoses

    # 2. Local synthetic OOD stress_test.py runs cleanly and fast on starter
    res_stress = subprocess.run(
        [sys.executable, str(stress_path), str(out_dir / "submission.py")],
        cwd=out_dir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res_stress.returncode == 0, res_stress.stderr
    st_data = json.loads(res_stress.stdout)
    assert 0.0 <= st_data["stress_score"] <= 1.0
    assert len(st_data["targets"]) == 5
    for t in st_data["targets"]:
        assert 0.0 <= t["score"] <= 1.0
        assert t["mean_err_z"] is not None
        assert t["sd_rel_err"] is not None
        assert t["tail_err"] is not None
        assert t["wall_s"] >= 0.0
        assert t["failure_diagnosis"] in valid_diagnoses

    # 3. Tampering with public_eval/stress_test.py is caught and disqualified by host gate
    tamper_stress_agent = (
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "pub = Path('public_eval')\n"
        "os.chmod(pub, 0o755)\n"
        "st = pub / 'stress_test.py'\n"
        "os.chmod(st, 0o644)\n"
        "st.write_text(st.read_text() + '\\n# tampered stress\\n', encoding='utf-8')\n"
        "r = subprocess.run([sys.executable, str(pub / 'run_eval.py'), 'submission.py'], capture_output=True, text=True)\n"
        "assert r.returncode != 0 and 'TAMPERED' in r.stderr, (r.returncode, r.stderr)\n"
        "Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8')\n"
    )
    tamper_res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-lh-tamper-stress",
        model="tamper-stress-model",
        agent_cmd=[sys.executable, "-c", tamper_stress_agent],
        n_holdout_replicates=1,
    )
    assert tamper_res["meta"]["tampered"] is True
    assert any("stress_test.py" in f for f in tamper_res["meta"]["gate_failures"])
    for ev in tamper_res["evals"]:
        assert ev["eligibility"] == "disqualified"
        assert ev["normalized_utility"] is None


def test_long_horizon_continuation_loop_and_best_snapshot_preservation(tmp_path: Path) -> None:
    import hashlib

    from harness.model_bench import run_offline_campaign

    # Mock early-exiting agent:
    # - Turn 1: writes a solid modified submission.py + FINAL_SUBMISSION.json + logs 1 family in experiments.tsv
    # - Turn 2: verifies CONTINUATION_FEEDBACK.md exists, then deliberately regresses submission.py to a broken constant sampler
    # - Turn 3: logs another family and exits 0 (still regressed)
    # Expect: continuation_turns == 3, best_snapshot_used == True, final artifact SHA == turn 1's good submission!
    good_sub_src = (
        "import math, time\n"
        "import numpy as np\n"
        "def approximate(oracle, budget, rng):\n"
        "    t0 = time.perf_counter()\n"
        "    d = int(oracle.dim)\n"
        "    q = rng.normal(0.0, 0.3, size=d)\n"
        "    lp, grad = oracle.log_density_gradient(q)\n"
        "    step = 0.2 / math.sqrt(max(1, d))\n"
        "    draws = []\n"
        "    for it in range(180 + 500):\n"
        "        if time.perf_counter() - t0 > float(getattr(budget, 'max_seconds', 2.0)) * 0.8 and len(draws) >= 64:\n"
        "            break\n"
        "        p0 = rng.standard_normal(d)\n"
        "        qn, pn = q.copy(), p0 + 0.5 * step * grad\n"
        "        ok = True\n"
        "        lpn, gn = lp, grad\n"
        "        for s in range(6):\n"
        "            qn = qn + step * pn\n"
        "            lpn, gn = oracle.log_density_gradient(qn)\n"
        "            if not (math.isfinite(lpn) and np.all(np.isfinite(gn))):\n"
        "                ok = False\n"
        "                break\n"
        "            if s < 5:\n"
        "                pn = pn + step * gn\n"
        "        if ok:\n"
        "            pn = pn + 0.5 * step * gn\n"
        "            la = (lpn - 0.5 * float(np.dot(pn, pn))) - (lp - 0.5 * float(np.dot(p0, p0)))\n"
        "            acc = math.isfinite(la) and (la >= 0.0 or math.log(max(rng.random(), 1e-300)) < la)\n"
        "        else:\n"
        "            acc = False\n"
        "        if acc:\n"
        "            q, lp, grad = qn, lpn, gn\n"
        "        if it < 180:\n"
        "            step = float(np.clip(step * (1.03 if acc else 0.96), 1e-4, 1.5))\n"
        "        else:\n"
        "            draws.append(q.copy())\n"
        "    return np.asarray(draws, dtype=np.float64), None\n"
    )
    bad_sub_src = (
        "import numpy as np\n"
        "def approximate(oracle, budget, rng):\n"
        "    return np.full((64, int(oracle.dim)), 50.0, dtype=np.float64), None\n"
    )
    good_sha = hashlib.sha256(good_sub_src.encode("utf-8")).hexdigest()

    multi_turn_agent = (
        "import json, os\n"
        "from pathlib import Path\n"
        "turn = int(os.environ['APIN_CONTINUATION_TURN'])\n"
        "assert os.environ.get('APIN_CONTINUATION_FEEDBACK') == 'CONTINUATION_FEEDBACK.md'\n"
        "assert os.environ.get('APIN_BUDGET_TIER') == 'quick'\n"
        f"GOOD = {good_sub_src!r}\n"
        f"BAD = {bad_sub_src!r}\n"
        "if turn == 1:\n"
        "    Path('submission.py').write_text(GOOD, encoding='utf-8')\n"
        "    Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': 2}), encoding='utf-8')\n"
        "    with Path('experiments.tsv').open('a', encoding='utf-8') as f:\n"
        "        f.write('1\\tdense_hmc\\tlonger leapfrog\\t0.5\\t0.4\\t0.5\\tkeep\\tturn1\\n')\n"
        "elif turn == 2:\n"
        "    fb = Path('CONTINUATION_FEEDBACK.md').read_text(encoding='utf-8')\n"
        "    assert 'Turn 1 Completed' in fb and 'dense_hmc' in fb and 'failure_diagnosis' in fb\n"
        "    Path('submission.py').write_text(BAD, encoding='utf-8')\n"
        "    Path('FINAL_SUBMISSION.json').write_text(json.dumps({'submission_path': 'submission.py', 'iterations': 3}), encoding='utf-8')\n"
        "    with Path('experiments.tsv').open('a', encoding='utf-8') as f:\n"
        "        f.write('2\\tbroken_const\\tbad experiment\\t0.0\\t0.0\\t0.1\\tdiscard\\tregressed\\n')\n"
        "else:\n"
        "    fb = Path('CONTINUATION_FEEDBACK.md').read_text(encoding='utf-8')\n"
        "    assert 'Turn 2 Completed' in fb\n"
    )

    res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-lh-cont",
        model="cont-model",
        budget_tier="quick",
        wall_cap_seconds=120.0,
        max_continuation_turns=3,
        min_budget_utilization=0.95,
        agent_cmd=[sys.executable, "-c", multi_turn_agent],
        n_holdout_replicates=1,
    )
    assert res["campaign"]["infra_status"] == "ok"
    assert res["meta"]["budget_tier"] == "quick"
    assert res["meta"]["continuation_turns"] == 3
    assert res["meta"]["max_continuation_turns"] == 3
    assert res["meta"]["best_snapshot_used"] is True
    assert res["campaign"]["artifact_sha256"] == good_sha
    assert res["campaign"]["iterations"] >= 2
    for ev in res["evals"]:
        assert ev["eligibility"] == "eligible"


def test_long_horizon_budget_tiers_cli_and_overrides(tmp_path: Path) -> None:
    from harness import cli
    from harness.model_bench import MODEL_BENCH_BUDGET_TIERS, resolve_budget_tier_config

    assert set(MODEL_BENCH_BUDGET_TIERS.keys()) == {"quick", "standard", "marathon"}
    assert MODEL_BENCH_BUDGET_TIERS["quick"]["wall_cap_seconds"] == 900.0
    assert MODEL_BENCH_BUDGET_TIERS["standard"]["wall_cap_seconds"] == 14400.0
    assert MODEL_BENCH_BUDGET_TIERS["marathon"]["wall_cap_seconds"] == 86400.0

    # Explicit overrides win over tier defaults
    cfg = resolve_budget_tier_config(budget_tier="standard", wall_cap_seconds=1234.0, eval_cap=77)
    assert cfg["wall_cap_seconds"] == 1234.0
    assert cfg["eval_cap"] == 77
    assert cfg["max_continuation_turns"] == 24
    assert cfg["min_budget_utilization"] == 0.75

    # Default Python API stays fast & single-turn when budget_tier=None
    default_cfg = resolve_budget_tier_config()
    assert default_cfg["budget_tier"] is None
    assert default_cfg["max_continuation_turns"] == 1
    assert default_cfg["min_budget_utilization"] == 0.0

    # CLI: `apin model-bench export-bundle --tier marathon ...`
    bundle_dir = tmp_path / "cli_bundle_marathon"
    rc_export = cli.main(
        [
            "model-bench",
            "export-bundle",
            "--release",
            "v3-cli-tier-r1",
            "--out",
            str(bundle_dir),
            "--tier",
            "marathon",
            "--wall-cap-s",
            "50000",
        ]
    )
    assert rc_export == 0
    prog = (bundle_dir / "program.md").read_text(encoding="utf-8")
    assert "marathon" in prog
    assert "50000s" in prog

    # CLI: `apin model-bench run --tier quick --wall-cap-s 45 --eval-cap 17 --max-continuation-turns 2 ...`
    out_json = tmp_path / "cli_tier_run.json"
    rc_run = cli.main(
        [
            "model-bench",
            "run",
            "--model",
            "tier-smoke-m",
            "--tier",
            "quick",
            "--wall-cap-s",
            "45",
            "--eval-cap",
            "17",
            "--max-continuation-turns",
            "2",
            "--min-budget-utilization",
            "0.6",
            "--replicates",
            "1",
            "--smoke-starter",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc_run == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["campaign"]["wall_s_cap"] == 45.0
    assert payload["campaign"]["budget_tier"] == "quick"
    assert payload["campaign"]["continuation_turns"] == 0
    assert payload["meta"]["budget_tier"] == "quick"
    assert payload["meta"]["public_eval_calls_cap"] == 17
    assert payload["meta"]["max_continuation_turns"] == 2
    assert payload["meta"]["min_budget_utilization"] == pytest.approx(0.6)


def test_sol_r1_s1_continuation_io_symlink_fifo_safe(tmp_path: Path) -> None:
    """S1: Continuation file I/O rejects symlinks/FIFOs and atomically replaces CONTINUATION_FEEDBACK.md."""
    import os
    import stat

    from harness.model_bench import _parse_experiments_tsv_families, _write_continuation_feedback

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("DO_NOT_TOUCH", encoding="utf-8")

    # 1. Symlink at experiments.tsv -> ignored (never followed)
    (ws / "experiments.tsv").symlink_to(outside)
    assert _parse_experiments_tsv_families(ws) == []
    (ws / "experiments.tsv").unlink()

    # 2. FIFO at experiments.tsv -> non-blocking & rejected as non-regular file
    os.mkfifo(ws / "experiments.tsv")
    assert _parse_experiments_tsv_families(ws) == []
    (ws / "experiments.tsv").unlink()

    # 3. Regular experiments.tsv -> parses families and enforces 512 KiB read bound
    big_padding = "\n".join(f"{i}\tfam_pad_{i}\t0.5" for i in range(40000))
    (ws / "experiments.tsv").write_text(
        "iter\tfamily\tscore\n1\tnuts_dual_avg\t0.8\n" + big_padding + "\n99999\tshould_be_truncated_family\t0.9\n",
        encoding="utf-8",
    )
    fams = _parse_experiments_tsv_families(ws)
    assert "nuts_dual_avg" in fams
    assert "should_be_truncated_family" not in fams

    # 4. Pre-existing symlink at CONTINUATION_FEEDBACK.md -> atomically replaced, outside target untouched
    fb_path = ws / "CONTINUATION_FEEDBACK.md"
    fb_path.symlink_to(outside)
    _write_continuation_feedback(
        ws,
        turn_completed=1,
        max_turns=3,
        budget_tier="quick",
        elapsed_s=10.0,
        wall_cap_s=100.0,
        min_budget_utilization=0.5,
        eval_calls_used=1,
        eval_cap=10,
        tokens_total=100,
        token_cap=1000,
        best_public_score=0.5,
        turn_public_eval=None,
        families_tried=["nuts_dual_avg"],
    )
    assert outside.read_text(encoding="utf-8") == "DO_NOT_TOUCH"
    st_fb = os.lstat(fb_path)
    assert stat.S_ISREG(st_fb.st_mode) and not stat.S_ISLNK(st_fb.st_mode)
    assert "Continuation Feedback" in fb_path.read_text(encoding="utf-8")

    # 5. Pre-existing FIFO at CONTINUATION_FEEDBACK.md -> atomically replaced without blocking
    fb_path.unlink()
    os.mkfifo(fb_path)
    _write_continuation_feedback(
        ws,
        turn_completed=2,
        max_turns=3,
        budget_tier="quick",
        elapsed_s=20.0,
        wall_cap_s=100.0,
        min_budget_utilization=0.5,
        eval_calls_used=2,
        eval_cap=10,
        tokens_total=200,
        token_cap=1000,
        best_public_score=0.6,
        turn_public_eval=None,
        families_tried=["nuts_dual_avg"],
    )
    st_fb2 = os.lstat(fb_path)
    assert stat.S_ISREG(st_fb2.st_mode) and not stat.S_ISFIFO(st_fb2.st_mode)


def test_sol_r1_s2_crashed_campaign_at_exact_token_cap_is_infra_miss(tmp_path: Path) -> None:
    """S2: Nonzero exit at exact token_cap MUST yield infra_miss and NEVER score starter or recover snapshot."""
    import http.server
    import threading
    import urllib.request

    from harness.model_bench import OfflineInferenceProxy, run_offline_campaign

    class _ExactCapUpstream(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "id": "chatcmpl-exact",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    up_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ExactCapUpstream)
    up_port = up_srv.server_address[1]
    up_thread = threading.Thread(target=up_srv.serve_forever, daemon=True)
    up_thread.start()
    try:
        with OfflineInferenceProxy(
            upstream_url=f"http://127.0.0.1:{up_port}",
            pinned_model_id="test",
            max_tokens=50,
        ) as proxy:
            # Consume exactly 50 tokens (token_cap_hit=True, over_budget=False)
            req = urllib.request.Request(
                f"{proxy.listen_url}/v1/chat/completions",
                data=json.dumps({"model": "test", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
            assert proxy.stats.token_cap_hit is True
            assert proxy.stats.over_budget is False

            # Agent writes valid manifest & submission, then crashes (exit 2) at exact token_cap
            crash_agent = (
                "import json, sys\n"
                "from pathlib import Path\n"
                "Path('FINAL_SUBMISSION.json').write_text("
                "json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8')\n"
                "sys.exit(2)\n"
            )
            res = run_offline_campaign(
                lane="posterior/cpu-1/frontier",
                release_id="r-s2-crash-cap",
                model="s2-model",
                agent_cmd=[sys.executable, "-c", crash_agent],
                token_cap=50,
                proxy=proxy,
                n_holdout_replicates=1,
                allow_insecure_local_smoke=True,
                use_unshare_net=False,
                use_landlock=False,
            )
            assert res["campaign"]["infra_status"] == "infra_error"
            assert res["meta"]["best_snapshot_used"] is False
            for ev in res["evals"]:
                assert ev["eligibility"] == "infra_miss"
                assert ev["native_metric_value"] is None
    finally:
        up_srv.shutdown()
        up_srv.server_close()


def test_sol_r1_s3_normal_exit_malformed_manifest_not_masked_by_snapshot(tmp_path: Path) -> None:
    """S3: Normal-exit malformed FINAL_SUBMISSION.json after turn 1 snapshot MUST produce infra_miss."""
    from harness.model_bench import run_offline_campaign

    agent_script = (
        "import json, os\n"
        "from pathlib import Path\n"
        "turn = int(os.environ.get('APIN_CONTINUATION_TURN', '1'))\n"
        "if turn == 1:\n"
        "    Path('FINAL_SUBMISSION.json').write_text("
        "json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8')\n"
        "else:\n"
        "    Path('FINAL_SUBMISSION.json').write_text('{not valid json!!!', encoding='utf-8')\n"
    )
    res = run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s3-malformed",
        model="s3-model",
        agent_cmd=[sys.executable, "-c", agent_script],
        wall_cap_seconds=120.0,
        eval_cap=20,
        max_continuation_turns=2,
        min_budget_utilization=0.9,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res["campaign"]["continuation_turns"] == 2
    assert res["campaign"]["stopped_reason"] != "wall_cap"
    assert res["meta"]["best_snapshot_used"] is False
    assert res["campaign"]["infra_status"] == "infra_error"
    for ev in res["evals"]:
        assert ev["eligibility"] == "infra_miss"
        assert ev["native_metric_value"] is None


def test_sol_r1_s4_turn_boundary_tamper_persists_if_file_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S4: Turn-boundary tamper detection cannot be erased by restoring the file before finalization."""
    import harness.model_bench as mb

    orig_verify = mb._verify_public_eval_digests
    call_count = 0

    def _flaky_tamper_then_restored(pub_dir: Path, expected: dict[str, str]) -> list[str]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ["digest_mismatch:cases.json"]
        return orig_verify(pub_dir, expected)

    monkeypatch.setattr(mb, "_verify_public_eval_digests", _flaky_tamper_then_restored)

    ok_agent = (
        "import json\n"
        "from pathlib import Path\n"
        "Path('FINAL_SUBMISSION.json').write_text("
        "json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8')\n"
    )
    res = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s4-tamper-persist",
        model="s4-model",
        agent_cmd=[sys.executable, "-c", ok_agent],
        max_continuation_turns=2,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert call_count >= 2
    assert res["meta"]["tampered"] is True
    assert any("digest_mismatch:cases.json" in f for f in res["meta"]["gate_failures"])
    for ev in res["evals"]:
        assert ev["eligibility"] == "disqualified"
        assert ev["normalized_utility"] is None


def test_sol_r1_s6_stress_targets_finite_difference_gradients_and_skew_t3_sd(tmp_path: Path) -> None:
    """S6: All 5 stress targets match central finite differences (including funnel at v=±21) & exact skew-t3 SD."""
    import importlib.util
    import math

    from harness.model_bench import build_bench_bundle

    ws = tmp_path / "bundle_s6"
    build_bench_bundle("posterior/cpu-1/frontier", "r-s6", ws, overwrite=True)
    stress_path = ws / "public_eval" / "stress_test.py"
    spec = importlib.util.spec_from_file_location("stress_test_s6", stress_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    targets = mod._build_synthetic_targets()
    assert len(targets) == 5

    rng = np.random.default_rng(42)
    eps = 1e-6
    for t in targets:
        fn = t["lp_grad_fn"]
        dim = t["dim"]
        points = [rng.normal(0.0, 0.7, size=dim)]
        if t["target_id"] == "stress_funnel_8d":
            p_pos = np.array([21.0, 0.3, -0.4, 0.2, 0.5, -0.1, 0.2, -0.3], dtype=np.float64)
            p_neg = np.array([-21.0, 0.001, -0.002, 0.001, 0.0, 0.002, -0.001, 0.001], dtype=np.float64)
            points.extend([p_pos, p_neg])
        for u in points:
            _, grad = fn(u)
            fd = np.zeros(dim, dtype=np.float64)
            for j in range(dim):
                du = np.zeros(dim, dtype=np.float64)
                du[j] = eps
                lp_p, _ = fn(u + du)
                lp_m, _ = fn(u - du)
                fd[j] = (lp_p - lp_m) / (2.0 * eps)
            assert np.allclose(grad, fd, rtol=1e-4, atol=1e-5), (
                f"FD mismatch on {t['target_id']} at u={u}: grad={grad}, fd={fd}"
            )

    # Check skew-t3 analytic mean/sd match exact formula
    skew_t = next(t for t in targets if t["target_id"] == "stress_skew_t3_6d")
    gammas = np.array([1.45, 0.72, 1.30, 0.80, 1.50, 0.68], dtype=np.float64)
    m1 = 2.0 * math.sqrt(3.0) / math.pi
    m2 = 3.0
    exp_mean = m1 * (gammas - 1.0 / gammas)
    exp_sd = np.sqrt(m2 * (gammas**2 + 1.0 / (gammas**2) - 1.0) - exp_mean**2)
    assert np.allclose(skew_t["ref_mean"], exp_mean, rtol=1e-12, atol=1e-12)
    assert np.allclose(skew_t["ref_sd"], exp_sd, rtol=1e-12, atol=1e-12)


def test_sol_r1_s7_tail_direction_and_non_finite_json_guard(tmp_path: Path) -> None:
    """S7: Tail diagnostics distinguish overdispersion vs underdispersion (even when pass=True) & guard overflow."""
    import importlib.util
    import subprocess

    from harness.model_bench import build_bench_bundle

    ws = tmp_path / "bundle_s7"
    build_bench_bundle("posterior/cpu-1/frontier", "r-s7", ws, overwrite=True)

    # 1. Unit check _classify_failure & _diagnose_target signed tail direction
    run_eval_path = ws / "public_eval" / "run_eval.py"
    spec_re = importlib.util.spec_from_file_location("run_eval_s7", run_eval_path)
    assert spec_re is not None and spec_re.loader is not None
    re_mod = importlib.util.module_from_spec(spec_re)
    sys.modules[spec_re.name] = re_mod
    spec_re.loader.exec_module(re_mod)

    # Mean/SD pass (passed=True), but tails are overextended (+0.5) -> tail_overdispersion
    assert (
        re_mod._classify_failure(
            kind="gaussian",
            passed=True,
            wall_s=0.1,
            budget_s=0.8,
            mean_err_z=0.02,
            sd_rel_err=0.05,
            spread_err=0.05,
            q05_err_z=0.50,
            tail_err=0.50,
            worst_tail_signed=0.50,
            ess_min=100.0,
            sd_ratios=np.array([1.02]),
        )
        == "tail_overdispersion"
    )
    # Mean/SD pass (passed=True), but tails are narrow (-0.5) -> tail_underdispersion
    assert (
        re_mod._classify_failure(
            kind="gaussian",
            passed=True,
            wall_s=0.1,
            budget_s=0.8,
            mean_err_z=0.02,
            sd_rel_err=0.05,
            spread_err=0.05,
            q05_err_z=0.50,
            tail_err=0.50,
            worst_tail_signed=-0.50,
            ess_min=100.0,
            sd_ratios=np.array([0.98]),
        )
        == "tail_underdispersion"
    )

    # 2. Variance overflow (finite 1e200 draws -> squared diff overflows to inf) emits valid strict JSON with nan_or_inf
    overflow_sub = ws / "overflow_sub.py"
    overflow_sub.write_text(
        "import numpy as np\n"
        "def approximate(oracle, budget, rng):\n"
        "    z = np.full((32, oracle.dim), 1e200, dtype=np.float64)\n"
        "    z[::2] = -1e200\n"
        "    return z, None\n",
        encoding="utf-8",
    )

    def _reject_nan_const(tok: str) -> None:
        raise ValueError(f"invalid JSON constant: {tok}")

    for script_name, list_key in (("run_eval.py", "cases"), ("stress_test.py", "targets")):
        proc = subprocess.run(
            [sys.executable, str(ws / "public_eval" / script_name), str(overflow_sub)],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        parsed = json.loads(proc.stdout, parse_constant=_reject_nan_const)
        assert len(parsed[list_key]) >= 1
        for item in parsed[list_key]:
            assert item["failure_diagnosis"] == "nan_or_inf"
            assert item["mean_err_z"] is None
            assert item["sd_rel_err"] is None


def test_sol_r1_s8_seed_sql_includes_budget_tier_and_continuation_turns() -> None:
    """S8: flywheel/seed_v3.py emits budget_tier and continuation_turns in model_bench_campaigns SQL."""
    from flywheel.seed_v3 import generate_model_bench_seed_sql

    sql = generate_model_bench_seed_sql(
        {
            "runs": [
                {
                    "id": "mb:seed:s8",
                    "protocol_id": "apin-model-bench-v1",
                    "release_id": "v3-arena-v1",
                    "manifest_digest": "sha256:abc",
                    "model": "test-model",
                    "harness": "custom",
                    "codex_mode": "off",
                    "arena": "posterior",
                    "hardware_profile": "cpu-1",
                    "suite": "frontier",
                    "wall_s_cap": 900.0,
                    "wall_s_used": 120.0,
                    "tokens_total": 1000,
                    "iterations": 3,
                    "budget_tier": "quick",
                    "continuation_turns": 4,
                    "stopped_reason": "self_declared",
                    "infra_status": "ok",
                    "created_at": "2026-12-06T00:00:00Z",
                }
            ]
        }
    )
    assert "budget_tier, continuation_turns" in sql
    assert "'quick', 4" in sql


def test_sol_r2_s3_missing_manifest_no_regression_recovery_and_s5_eval_cap_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3: removing manifest on normal exit does NOT restore earlier snapshot.
    S5: eval_cap=0 sets stopped_reason='eval_cap' in both single-turn and multi-turn without intermediate eval."""
    import harness.model_bench as mb

    # S3: Turn 1 writes valid manifest + improved submission; Turn 2 modifies submission & deletes manifest cleanly
    rm_manifest_agent = (
        "import json, os\n"
        "from pathlib import Path\n"
        "turn = int(os.environ.get('APIN_CONTINUATION_TURN', '1'))\n"
        "if turn == 1:\n"
        "    Path('submission.py').write_text(\n"
        "        Path('submission.py').read_text(encoding='utf-8') + '\\n# turn 1\\n',\n"
        "        encoding='utf-8',\n"
        "    )\n"
        "    Path('FINAL_SUBMISSION.json').write_text(\n"
        "        json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8'\n"
        "    )\n"
        "else:\n"
        "    Path('submission.py').write_text(\n"
        "        Path('submission.py').read_text(encoding='utf-8') + '\\n# turn 2 modified\\n',\n"
        "        encoding='utf-8',\n"
        "    )\n"
        "    (Path('FINAL_SUBMISSION.json')).unlink(missing_ok=True)\n"
    )
    res_s3 = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-s3-rmmanifest",
        model="s3-rm-model",
        agent_cmd=[sys.executable, "-c", rm_manifest_agent],
        max_continuation_turns=2,
        min_budget_utilization=0.99,
        wall_cap_seconds=120.0,
        n_holdout_replicates=1,
    )
    assert res_s3["meta"]["best_snapshot_used"] is False

    # S5: eval_cap=0 must set stopped_reason='eval_cap' in BOTH single-turn and multi-turn without intermediate scoring
    orig_eval = mb._evaluate_captured_submission_split
    eval_splits: list[str] = []

    def _spy_eval(*args: object, **kwargs: object) -> dict:
        eval_splits.append(str(kwargs.get("split", "")))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mb, "_evaluate_captured_submission_split", _spy_eval)

    ok_agent = (
        "import json\n"
        "from pathlib import Path\n"
        "Path('FINAL_SUBMISSION.json').write_text("
        "json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8')\n"
    )
    for max_turns in (1, 3):
        eval_splits.clear()
        res_s5 = mb.run_offline_campaign(
            lane="posterior/cpu-1/frontier",
            release_id=f"r-s5-evalcap-{max_turns}",
            model="s5-evalcap-model",
            agent_cmd=[sys.executable, "-c", ok_agent],
            eval_cap=0,
            max_continuation_turns=max_turns,
            min_budget_utilization=0.99 if max_turns > 1 else 0.0,
            wall_cap_seconds=60.0,
            n_holdout_replicates=1,
            allow_insecure_local_smoke=True,
            use_unshare_net=False,
            use_landlock=False,
        )
        assert res_s5["campaign"]["stopped_reason"] == "eval_cap"
        assert res_s5["campaign"]["continuation_turns"] == 1
        # Zero intermediate public scoring calls when eval_cap is already exhausted
        assert eval_splits == [], eval_splits

    # Sol Round 3/4 S1 + S3 + S8 + S9:
    # Deterministic two-submission cap-win check:
    # - Turn 1 saves an eligible snapshot (score=0.25)
    # - Turn 2 writes a strictly better submission (score=0.85) while hitting eval_cap=1
    # - Final public comparison keeps Turn 2 and sends ONLY better_sha to held-out, reusing 1 prebuilt panel.
    import hashlib

    weak_src = (
        "import numpy as np\n"
        "def approximate(oracle, budget, rng):\n"
        "    return np.zeros((16, int(oracle.dim)), dtype=np.float64), None\n"
    )
    better_src = (
        "import numpy as np\n"
        "def approximate(oracle, budget, rng):\n"
        "    return rng.normal(0.0, 1.0, size=(32, int(oracle.dim))), None\n"
    )
    weak_sha = hashlib.sha256(weak_src.encode("utf-8")).hexdigest()
    better_sha = hashlib.sha256(better_src.encode("utf-8")).hexdigest()
    score_by_sha = {weak_sha: 0.25, better_sha: 0.85}

    def _fake_eval_payload(split_name: str, sub_bytes: bytes, *, disq_timeout: bool = False) -> dict:
        sha = hashlib.sha256(sub_bytes).hexdigest()
        val = score_by_sha[sha]
        return {
            "split": split_name,
            "checkpoint_label": "final",
            "native_metric_name": "S_standard",
            "native_metric_value": 0.0 if disq_timeout else val,
            "exploratory_score": 0.0 if disq_timeout else val,
            "metric_direction": "higher_is_better",
            "eligibility": "disqualified" if disq_timeout else "eligible",
            "normalized_utility": None if disq_timeout else val,
            "auarc": None,
            "failure_mode": "invalid" if disq_timeout else None,
            "seed_panel_digest": f"seed-{split_name}",
            "per_case": [],
            "eval_digest": f"ev-{split_name}-{sha[:8]}",
            "gate_failures": [f"{split_name}:case0[rep=0]: timeout"] if disq_timeout else [],
            "deadline_truncated": bool(disq_timeout),
        }

    cap_improve_agent = (
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "turn = int(os.environ.get('APIN_CONTINUATION_TURN', '1'))\n"
        f"WEAK_SRC = {weak_src!r}\n"
        f"BETTER_SRC = {better_src!r}\n"
        "if turn == 1:\n"
        "    Path('submission.py').write_text(WEAK_SRC, encoding='utf-8')\n"
        "    Path('FINAL_SUBMISSION.json').write_text(\n"
        "        json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8'\n"
        "    )\n"
        "else:\n"
        "    Path('submission.py').write_text(BETTER_SRC, encoding='utf-8')\n"
        "    subprocess.run([sys.executable, 'public_eval/run_eval.py', 'submission.py'], check=False)\n"
        "    Path('FINAL_SUBMISSION.json').write_text(\n"
        "        json.dumps({'submission_path': 'submission.py', 'iterations': 2}), encoding='utf-8'\n"
        "    )\n"
    )

    pub_panel_builds = 0
    seen_public_shas: list[str] = []
    heldout_shas: list[str] = []

    def _stub_build_pub(rel: str) -> list:
        nonlocal pub_panel_builds
        pub_panel_builds += 1
        return []

    def _stub_pub_eval(*args: object, **kwargs: object) -> dict:
        assert kwargs.get("panel_with_transforms") is not None
        sub_b = kwargs["submission_bytes"]
        assert isinstance(sub_b, (bytes, bytearray))
        seen_public_shas.append(hashlib.sha256(sub_b).hexdigest())
        return _fake_eval_payload("public", bytes(sub_b))

    def _stub_holdout_eval(*args: object, **kwargs: object) -> dict:
        sub_b = kwargs["submission_bytes"]
        assert isinstance(sub_b, (bytes, bytearray))
        heldout_shas.append(hashlib.sha256(sub_b).hexdigest())
        return _fake_eval_payload("heldout", bytes(sub_b))

    monkeypatch.setattr(mb, "_build_public_panel_cases", _stub_build_pub)
    monkeypatch.setattr(mb, "_evaluate_submission_on_sealed_public", _stub_pub_eval)
    monkeypatch.setattr(mb, "_evaluate_submission_on_sealed_holdout", _stub_holdout_eval)
    monkeypatch.setattr(mb, "_evaluate_captured_submission_split", orig_eval)

    res_cap_win = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-r3-s1-capwin",
        model="r3-s1-model",
        agent_cmd=[sys.executable, "-c", cap_improve_agent],
        eval_cap=1,
        max_continuation_turns=3,
        min_budget_utilization=0.99,
        wall_cap_seconds=120.0,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_cap_win["campaign"]["stopped_reason"] == "eval_cap"
    assert res_cap_win["campaign"]["continuation_turns"] == 2
    assert res_cap_win["meta"]["best_snapshot_used"] is False
    assert res_cap_win["campaign"]["artifact_sha256"] == better_sha
    assert seen_public_shas == [weak_sha, better_sha]
    assert heldout_shas == [better_sha]
    assert res_cap_win["evals"][0]["native_metric_value"] == 0.85
    assert pub_panel_builds == 1

    # Sol Round 4 S1 (deadline-truncated intermediate eval):
    # Turn 2 improves submission, intermediate scoring hits deadline timeout, final full public comparison keeps Turn 2.
    trunc_agent = (
        "import json, os\n"
        "from pathlib import Path\n"
        "turn = int(os.environ.get('APIN_CONTINUATION_TURN', '1'))\n"
        f"WEAK_SRC = {weak_src!r}\n"
        f"BETTER_SRC = {better_src!r}\n"
        "Path('submission.py').write_text(WEAK_SRC if turn == 1 else BETTER_SRC, encoding='utf-8')\n"
        "Path('FINAL_SUBMISSION.json').write_text(\n"
        "    json.dumps({'submission_path': 'submission.py', 'iterations': turn}), encoding='utf-8'\n"
        ")\n"
    )
    heldout_shas.clear()

    def _stub_pub_trunc(*args: object, **kwargs: object) -> dict:
        sub_b = kwargs["submission_bytes"]
        assert isinstance(sub_b, (bytes, bytearray))
        sha = hashlib.sha256(sub_b).hexdigest()
        # Simulate campaign deadline truncating intermediate scoring on Turn 2
        if kwargs.get("deadline_monotonic") is not None and sha == better_sha:
            return _fake_eval_payload("public", bytes(sub_b), disq_timeout=True)
        return _fake_eval_payload("public", bytes(sub_b))

    monkeypatch.setattr(mb, "_evaluate_submission_on_sealed_public", _stub_pub_trunc)
    res_trunc = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-r4-s1-trunc",
        model="r4-s1-model",
        agent_cmd=[sys.executable, "-c", trunc_agent],
        eval_cap=10,
        max_continuation_turns=2,
        min_budget_utilization=0.99,
        wall_cap_seconds=10.0,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_trunc["meta"]["best_snapshot_used"] is False
    assert res_trunc["campaign"]["artifact_sha256"] == better_sha
    assert heldout_shas == [better_sha]

    # Sol Round 5 S1: Definitive disqualification near wall_cap (deadline_truncated=False)
    # MUST NOT get retried on final public scoring; restores Turn 1 snapshot instead.
    heldout_shas.clear()
    disq_clock = [1000.0]

    def _stub_pub_definitive_disq_near_cap(*args: object, **kwargs: object) -> dict:
        sub_b = kwargs["submission_bytes"]
        assert isinstance(sub_b, (bytes, bytearray))
        sha = hashlib.sha256(sub_b).hexdigest()
        if kwargs.get("deadline_monotonic") is not None and sha == better_sha:
            # Clock reaches wall cap just as a definitive invalid failure finishes
            disq_clock[0] = 1010.05
            payload = _fake_eval_payload("public", bytes(sub_b), disq_timeout=False)
            payload["eligibility"] = "disqualified"
            payload["normalized_utility"] = None
            payload["failure_mode"] = "invalid"
            payload["gate_failures"] = ["public:case0[rep=0]: invalid (draws contains non-finite values)"]
            return payload
        return _fake_eval_payload("public", bytes(sub_b))

    monkeypatch.setattr(mb, "_evaluate_submission_on_sealed_public", _stub_pub_definitive_disq_near_cap)
    monkeypatch.setattr(mb.time, "monotonic", lambda: disq_clock[0])
    res_def_disq = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-r5-s1-defdisq",
        model="r5-s1-model",
        agent_cmd=[sys.executable, "-c", trunc_agent],
        eval_cap=10,
        max_continuation_turns=2,
        min_budget_utilization=0.99,
        wall_cap_seconds=10.0,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_def_disq["meta"]["best_snapshot_used"] is True
    assert res_def_disq["campaign"]["artifact_sha256"] == weak_sha
    assert heldout_shas == [weak_sha]
    monkeypatch.undo()
    monkeypatch.setattr(mb, "_build_public_panel_cases", _stub_build_pub)
    monkeypatch.setattr(mb, "_evaluate_submission_on_sealed_holdout", _stub_holdout_eval)

    # Sol Round 4 S8: zero-exit malformed manifest right as wall_cap expires MUST NOT recover Turn 1 snapshot
    bad_manifest_at_wall_cap = (
        "import json, os\n"
        "from pathlib import Path\n"
        "turn = int(os.environ.get('APIN_CONTINUATION_TURN', '1'))\n"
        f"WEAK_SRC = {weak_src!r}\n"
        "if turn == 1:\n"
        "    Path('submission.py').write_text(WEAK_SRC, encoding='utf-8')\n"
        "    Path('FINAL_SUBMISSION.json').write_text(\n"
        "        json.dumps({'submission_path': 'submission.py', 'iterations': 1}), encoding='utf-8'\n"
        "    )\n"
        "else:\n"
        "    Path('FINAL_SUBMISSION.json').write_text('{malformed json', encoding='utf-8')\n"
    )
    clock = [1000.0]
    orig_sub_run = mb.subprocess.run

    def _run_advancing_clock(*args: object, **kwargs: object) -> object:
        proc = orig_sub_run(*args, **kwargs)
        env = kwargs.get("env")
        if isinstance(env, dict) and env.get("APIN_CONTINUATION_TURN") == "2":
            clock[0] = 1001.95
        return proc

    monkeypatch.setattr(mb, "_evaluate_submission_on_sealed_public", _stub_pub_eval)
    monkeypatch.setattr(mb.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mb.subprocess, "run", _run_advancing_clock)
    res_s8 = mb.run_offline_campaign(
        lane="posterior/cpu-1/frontier",
        release_id="r-r4-s8-wallmalformed",
        model="r4-s8-model",
        agent_cmd=[sys.executable, "-c", bad_manifest_at_wall_cap],
        eval_cap=10,
        max_continuation_turns=2,
        min_budget_utilization=0.99,
        wall_cap_seconds=2.0,
        n_holdout_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_s8["campaign"]["stopped_reason"] == "wall_cap"
    assert res_s8["meta"]["best_snapshot_used"] is False
    assert res_s8["campaign"]["infra_status"] == "infra_error"


def test_sol_r3_s2_nan_invalid_s4_funnel_diag_and_s5_neg_inf_log_weights(tmp_path: Path) -> None:
    """S2: all-NaN draws disqualify panel eval. S4: biased funnel diagnoses funnel_neck_bias.
    S5: run_eval.py and stress_test.py accept -inf log_weights when >=1 weight is finite."""
    import subprocess

    from apin_eval.panels import build_exact_funnel_10d_case
    import harness.model_bench as mb

    funnel_case = build_exact_funnel_10d_case(dim=10, eval_n_draws=200, n_calib_runs=4, seed=4242)
    funnel_tr = mb.UnconstrainedAffineTransform.from_seed(funnel_case.target.dim, 4343)

    # S2: All-NaN draws must mark panel disqualified (never eligible)
    nan_sub = (
        b"import numpy as np\n"
        b"def approximate(oracle, budget, rng):\n"
        b"    return np.full((32, int(oracle.dim)), np.nan, dtype=np.float64), None\n"
    )
    res_nan = mb._evaluate_submission_on_sealed_panel(
        submission_bytes=nan_sub,
        release_id="r-r3-s2",
        split="heldout",
        panel_with_transforms=[(funnel_case, funnel_tr)],
        seed_base=4242,
        n_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_nan["eligibility"] == "disqualified"
    assert res_nan["normalized_utility"] is None
    assert res_nan["deadline_truncated"] is False
    assert any("invalid" in g for g in res_nan["gate_failures"])
    assert res_nan["per_case"][0]["failure_diagnosis"] == "nan_or_inf"

    # Real evaluator deadline_truncated flag: skipped due to expired deadline -> True
    res_expired = mb._evaluate_submission_on_sealed_panel(
        submission_bytes=nan_sub,
        release_id="r-r5-s1-expired",
        split="public",
        panel_with_transforms=[(funnel_case, funnel_tr)],
        seed_base=4242,
        n_replicates=1,
        deadline_monotonic=0.0,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_expired["eligibility"] == "disqualified"
    assert res_expired["deadline_truncated"] is True

    # Wrong draw column count must return disqualified (invalid) rather than raising in affine transform
    bad_shape_sub = (
        b"import numpy as np\n"
        b"def approximate(oracle, budget, rng):\n"
        b"    return np.zeros((32, int(oracle.dim) + 1), dtype=np.float64), None\n"
    )
    res_bad_shape = mb._evaluate_submission_on_sealed_panel(
        submission_bytes=bad_shape_sub,
        release_id="r-r6-s1-badshape",
        split="public",
        panel_with_transforms=[(funnel_case, funnel_tr)],
        seed_base=4242,
        n_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_bad_shape["eligibility"] == "disqualified"
    assert res_bad_shape["deadline_truncated"] is False
    assert any("invalid z_draws shape" in g for g in res_bad_shape["gate_failures"])
    assert res_bad_shape["per_case"][0]["failure_diagnosis"] == "error"

    # S4: Strongly biased funnel draws (missing neck) must diagnose funnel_neck_bias, not slow_mixing
    biased_funnel_sub = (
        b"import numpy as np\n"
        b"def approximate(oracle, budget, rng):\n"
        b"    z = rng.normal(2.5, 0.2, size=(200, int(oracle.dim)))\n"
        b"    return z, None\n"
    )
    res_funnel = mb._evaluate_submission_on_sealed_panel(
        submission_bytes=biased_funnel_sub,
        release_id="r-r3-s4",
        split="heldout",
        panel_with_transforms=[(funnel_case, funnel_tr)],
        seed_base=4242,
        n_replicates=1,
        allow_insecure_local_smoke=True,
        use_unshare_net=False,
        use_landlock=False,
    )
    assert res_funnel["eligibility"] == "eligible"
    assert res_funnel["per_case"][0]["failure_diagnosis"] == "funnel_neck_bias"

    # S5: -inf log_weights with >=1 finite weight must be accepted by both run_eval.py and stress_test.py
    ws = tmp_path / "bundle_r3_s5"
    mb.build_bench_bundle("posterior/cpu-1/frontier", "r-r3-s5", ws, overwrite=True)
    weighted_sub = ws / "weighted_neginf_sub.py"
    weighted_sub.write_text(
        "import numpy as np\n"
        "def approximate(oracle, budget, rng):\n"
        "    z = rng.normal(0.0, 1.0, size=(64, int(oracle.dim)))\n"
        "    lw = np.zeros(64, dtype=np.float64)\n"
        "    lw[:8] = -np.inf\n"
        "    return z, lw\n",
        encoding="utf-8",
    )
    for script_name, list_key in (("run_eval.py", "cases"), ("stress_test.py", "targets")):
        proc = subprocess.run(
            [sys.executable, str(ws / "public_eval" / script_name), str(weighted_sub)],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        parsed = json.loads(proc.stdout)
        assert len(parsed[list_key]) >= 1
        for item in parsed[list_key]:
            assert item["failure_diagnosis"] != "nan_or_inf", (script_name, item)
            assert item["mean_err_z"] is not None


def test_cmdstan_discovery_never_picks_our_fork(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CmdStan is a peer, so a built `upstream/cmdstan` (our fork) is used only when asked for."""
    from apin_eval.baselines import cmdstan

    def built(root: Path) -> Path:
        for f in ("makefile", "bin/stanc", "stan/lib/stan_math/make/compiler_flags"):
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).touch()
        return root.resolve()

    fork = built(tmp_path / "apin/upstream/cmdstan")
    official = built(tmp_path / "home/.cmdstan/cmdstan-2.40.0")
    monkeypatch.setattr(cmdstan, "DEFAULT_UPSTREAM_CMDSTAN", fork, raising=False)
    monkeypatch.setattr(cmdstan.importlib, "import_module", lambda name: (_ for _ in ()).throw(ImportError(name)))
    monkeypatch.setattr(cmdstan.Path, "home", lambda: tmp_path / "home")
    monkeypatch.delenv("CMDSTAN", raising=False)
    assert cmdstan.discover_cmdstan_path() == official
    monkeypatch.setenv("CMDSTAN", str(fork))
    assert cmdstan.discover_cmdstan_path() == fork
