"""Unit tests for apin v3 Slice 2: gpu-T4 rules, stanli adapter, and yardstick fidelity.

All tests run fast on CPU without requiring GPU, JAX, BlackJAX, or stanli installed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apin_eval.baselines.stanli import (
    StanliUnavailableError,
    extract_aligned_draws,
    run_stanli_baseline,
)
from apin_eval.contracts import BudgetSpec, DEFAULT_RUNGS
from apin_eval.gpu_t4 import (
    GPUTelemetry,
    GPUWorkerResult,
    balanced_ab_schedule,
    build_cold_cache_env,
    classify_gpu_run_outcome,
    collect_gpu_telemetry,
    run_cold_subprocess,
    validate_fp64_diffs,
    validate_gpu_target_fp64_diff,
    worker_result_to_submission,
)
from apin_eval.gpu_targets import (
    GPUHighDBimodalTarget,
    GPUHierarchicalRegressionTarget,
    GPULogisticRegressionTarget,
    build_gpu_t4_targets,
)
from apin_eval.scorer import score_benchmark
from apin_eval.yardstick import (
    FidelityObservation,
    YardstickFidelityTracker,
    compute_yardstick_fidelity,
)


# ---------------------------------------------------------------------------
# 1. GPU-scale targets & analytical FP64 gradients
# ---------------------------------------------------------------------------


def test_gpu_targets_fit_in_16gb_and_match_finite_diff_gradients() -> None:
    # Full T4 scale targets fit comfortably inside 16 GB VRAM.
    t4_targets = build_gpu_t4_targets(scale="t4")
    assert len(t4_targets) == 3
    for t in t4_targets:
        assert t.vram_estimate_mb(dtype_bytes=4) < 512.0
        assert t.vram_estimate_mb(dtype_bytes=8) < 1024.0

    # Smoke scale targets match central finite differences in FP64.
    smoke_targets = build_gpu_t4_targets(scale="smoke")
    rng = np.random.default_rng(123)
    eps = 1e-6
    for target in smoke_targets:
        x = rng.normal(0.0, 0.3, size=target.dim)
        lp, grad = target.log_density_gradient(x)
        assert math.isfinite(lp)
        assert grad.shape == (target.dim,)
        check_idx = np.linspace(0, target.dim - 1, min(8, target.dim), dtype=int)
        for j in check_idx:
            dx = np.zeros(target.dim, dtype=np.float64)
            dx[j] = eps
            fd = (target.log_density(x + dx) - target.log_density(x - dx)) / (2.0 * eps)
            assert math.isclose(grad[j], fd, rel_tol=1e-5, abs_tol=1e-5), (
                f"{target.case_id} coord {j}: analytic={grad[j]} vs fd={fd}"
            )
        spec = target.build_case_spec()
        assert spec.contract.access == "whitebox"
        assert spec.contract.output == "distribution"


# ---------------------------------------------------------------------------
# 2. Rule 1: FP64 log-density difference & gradient validator
# ---------------------------------------------------------------------------


def test_fp64_diff_validator_passes_exact_up_to_constant_and_catches_fp32_cancellation() -> None:
    target = GPULogisticRegressionTarget(n_obs=4_000, dim=16)

    # Exact FP64 evaluator shifted by a huge additive constant MUST pass because
    # we validate log-density *differences* lp(x_a) - lp(x_b).
    def shifted_fp64(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = target.log_density_gradient(x)
        return lp + 12345.6789, g

    rep_ok = validate_gpu_target_fp64_diff(
        target,
        shifted_fp64,
        precision_mode="fp64",
        effective_dtype="float64",
        accumulation_dtype="float64",
    )
    assert rep_ok.passed
    assert rep_ok.max_abs_lp_diff_err < 1e-8
    assert rep_ok.max_abs_grad_err < 1e-12
    assert rep_ok.effective_dtype == "float64"
    assert rep_ok.accumulation_dtype == "float64"

    # Simulated FP32 catastrophic cancellation: adding a 1e8 baseline offset in float32
    # destroys lp(x_a) - lp(x_b) completely. Validator MUST catch this defect.
    def cancelled_fp32(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = target.log_density_gradient(x)
        lp32 = float(np.float32(1e8) + np.float32(lp))
        return lp32, g.astype(np.float32).astype(np.float64)

    rep_bad = validate_gpu_target_fp64_diff(
        target,
        cancelled_fp32,
        precision_mode="fp32",
        effective_dtype="float32",
        accumulation_dtype="float32",
    )
    assert not rep_bad.passed
    assert rep_bad.max_abs_lp_diff_err > 1.0

    # Non-finite output also fails cleanly.
    probes = target.probe_pairs()
    bad_evals = [{"lp_a": float("nan"), "lp_b": 0.0, "grad_a": np.zeros(target.dim)} for _ in probes]
    rep_nan = validate_fp64_diffs(target, bad_evals)
    assert not rep_nan.passed
    assert all(not pt.finite for pt in rep_nan.points)


# ---------------------------------------------------------------------------
# 3. Rule 2: Cold-cache subprocess isolation & parent wall timing
# ---------------------------------------------------------------------------


def test_cold_subprocess_uses_private_initially_empty_cache_dirs(tmp_path: Path) -> None:
    # Even if parent env has pre-populated shared cache paths, build_cold_cache_env overrides them.
    fake_shared = tmp_path / "shared_cache"
    fake_shared.mkdir()
    (fake_shared / "stale.bin").write_bytes(b"stale")
    env, caches = build_cold_cache_env(
        base_env={"JAX_COMPILATION_CACHE_DIR": str(fake_shared), "CUDA_CACHE_PATH": str(fake_shared)}
    )
    try:
        assert caches.all_initially_empty
        assert env["JAX_COMPILATION_CACHE_DIR"] != str(fake_shared)
        assert env["CUDA_CACHE_PATH"] != str(fake_shared)
        assert not any(caches.jax_cache.iterdir())
        assert not any(caches.cuda_cache.iterdir())
    finally:
        import shutil

        shutil.rmtree(caches.root, ignore_errors=True)

    # Spawn a real cold subprocess and verify it sees empty private cache dirs,
    # parent wall time is recorded, and cache dirs are cleaned up after exit.
    probe_code = (
        "import json, os; from pathlib import Path; "
        "j = Path(os.environ['JAX_COMPILATION_CACHE_DIR']); "
        "c = Path(os.environ['CUDA_CACHE_PATH']); "
        "print(json.dumps({'jax_empty': not any(j.iterdir()), 'cuda_empty': not any(c.iterdir()), 'jax': str(j)}))"
    )
    res = run_cold_subprocess([sys.executable, "-c", probe_code], timeout_s=15.0, cleanup_caches=True)
    assert res.returncode == 0
    assert not res.timed_out
    assert res.caches_initially_empty
    assert res.wall_seconds > 0.0
    payload = json.loads(res.stdout.strip())
    assert payload["jax_empty"] is True
    assert payload["cuda_empty"] is True
    assert not Path(res.cache_root).exists()


# ---------------------------------------------------------------------------
# 4. Rule 3: Balanced A/B ordering, telemetry, infra_miss vs candidate OOM
# ---------------------------------------------------------------------------


def test_balanced_ab_schedule_alternates_order_per_pair() -> None:
    sched = balanced_ab_schedule(n_pairs=4, baseline_id="base", candidate_id="cand", base_seed=100)
    assert len(sched) == 8
    # Pair 0: baseline first; Pair 1: candidate first; Pair 2: baseline first; Pair 3: candidate first.
    assert [s.method_id for s in sched] == ["base", "cand", "cand", "base", "base", "cand", "cand", "base"]
    assert [s.pair_order_label for s in sched] == [
        "baseline_first",
        "baseline_first",
        "candidate_first",
        "candidate_first",
        "baseline_first",
        "baseline_first",
        "candidate_first",
        "candidate_first",
    ]
    # Identical seed within each pair.
    for p in range(4):
        pair_slots = [s for s in sched if s.pair_index == p]
        assert pair_slots[0].seed == pair_slots[1].seed == 100 + p


def test_telemetry_infra_miss_vs_candidate_oom_scoring() -> None:
    t4_tel = collect_gpu_telemetry(nvidia_smi_output="Tesla T4, 15360, 128, 1590, 0x0000000000000000, 550.54.15")
    assert t4_tel.gpu_present is True
    assert t4_tel.is_t4 is True
    assert t4_tel.vram_total_mb == 15360.0
    assert t4_tel.sm_clock_mhz == 1590.0

    non_t4_tel = collect_gpu_telemetry(nvidia_smi_output="NVIDIA L4, 23034, 0, 2040, 0x0, 550.54")
    assert non_t4_tel.gpu_present is True
    assert non_t4_tel.is_t4 is False

    # Missing T4 -> infra_miss -> excluded from RunSubmission (returns None).
    kind_miss, _ = classify_gpu_run_outcome(
        telemetry=non_t4_tel, returncode=0, stderr="", timed_out=False, require_t4=True
    )
    assert kind_miss == "infra_miss"
    res_miss = GPUWorkerResult(
        case_id="gpu_highd_bimodal_16d",
        method_id="cand",
        run_id=0,
        pair_index=0,
        pair_order_label="baseline_first",
        precision_mode="fp32",
        effective_dtype="float32",
        accumulation_dtype="float32",
        parent_wall_seconds=1.0,
        worker_compile_and_run_seconds=0.8,
        outcome=kind_miss,
        telemetry=non_t4_tel,
    )
    assert worker_result_to_submission(res_miss) is None

    # Candidate OOM on an eligible T4 -> status="oom" -> score 0.0 in apin_eval.scorer!
    kind_oom, _ = classify_gpu_run_outcome(
        telemetry=t4_tel,
        returncode=1,
        stderr="jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory",
        timed_out=False,
        require_t4=True,
    )
    assert kind_oom == "oom"
    res_oom = GPUWorkerResult(
        case_id="gpu_highd_bimodal_16d",
        method_id="oom_cand",
        run_id=0,
        pair_index=0,
        pair_order_label="baseline_first",
        precision_mode="fp32",
        effective_dtype="float32",
        accumulation_dtype="float32",
        parent_wall_seconds=2.5,
        worker_compile_and_run_seconds=None,
        outcome=kind_oom,
        telemetry=t4_tel,
        error="OOM",
    )
    sub_oom = worker_result_to_submission(res_oom)
    assert sub_oom is not None
    assert sub_oom.status == "oom"

    target = GPUHighDBimodalTarget(dim=16)
    case = target.build_case_spec(weight=1.0)
    report = score_benchmark(
        (case,),
        (sub_oom,),
        budgets=(BudgetSpec("b_std", 30.0),),
        rungs=DEFAULT_RUNGS,
    )
    assert report.scores[("oom_cand", "b_std", "Exploratory")] == 0.0
    assert report.scores[("oom_cand", "b_std", "Standard")] == 0.0


# ---------------------------------------------------------------------------
# 5. Optional `stanli` peer baseline adapter
# ---------------------------------------------------------------------------


def test_stanli_adapter_graceful_missing_and_mocked_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    import apin_eval.baselines.stanli as stanli_mod

    monkeypatch.setattr(stanli_mod, "_import_stanli", lambda: (_ for _ in ()).throw(StanliUnavailableError("missing")))
    with pytest.raises(StanliUnavailableError):
        run_stanli_baseline(case_id="eight_schools_noncentered", stan_file="models/eight_schools_noncentered.stan")

    # Mocked stanli Fit + Model verifying 1-based dot-notation alignment & lp__ extraction.
    rng = np.random.default_rng(7)
    n_total = 40
    theta_arr = rng.normal(0.0, 1.0, size=(n_total, 3))
    mu_arr = rng.normal(1.0, 0.5, size=(n_total,))
    lp_arr = rng.normal(-10.0, 1.0, size=(2, 20))

    class FakeFit:
        divergences = np.array([1, 2], dtype=np.int64)
        max_treedepth_hits = np.array([0, 1], dtype=np.int64)
        sampler_stats = np.stack([lp_arr] + [np.zeros_like(lp_arr)] * 6, axis=-1)

        def stan_variables(self) -> dict[str, np.ndarray]:
            return {"theta": theta_arr, "mu": mu_arr}

        def draws(self, name: str | None = None) -> np.ndarray:
            if name == "lp__":
                raise ValueError("'lp__' is not a column or variable of this fit")
            return np.zeros((2, 20, 4))

    class FakeModel:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def sample(self, **kwargs: Any) -> FakeFit:
            return FakeFit()

    class FakeStanli:
        __version__ = "0.34.0-mock"
        Model = FakeModel

    sub, metrics = run_stanli_baseline(
        case_id="eight_schools_noncentered",
        stan_file="models/eight_schools_noncentered.stan",
        data_file="models/data/eight_schools.json",
        param_names=("theta.1", "theta.2", "theta.3", "mu"),
        chains=2,
        warmup=20,
        samples=20,
        seed=42,
        stanli_module=FakeStanli,
    )
    assert sub.status == "ok"
    assert sub.draws is not None and sub.draws.shape == (n_total, 4)
    np.testing.assert_allclose(sub.draws[:, 0], theta_arr[:, 0])
    np.testing.assert_allclose(sub.draws[:, 2], theta_arr[:, 2])
    np.testing.assert_allclose(sub.draws[:, 3], mu_arr)
    assert sub.lp is not None and sub.lp.shape == (n_total,)
    assert metrics.divergences == 3
    assert metrics.max_treedepth_hits == 1
    assert metrics.stanli_version == "0.34.0-mock"

    # Also test default column enumeration when param_names=None.
    draws_all, _, names_all = extract_aligned_draws(FakeFit())
    assert names_all == ("theta.1", "theta.2", "theta.3", "mu")
    assert draws_all.shape == (n_total, 4)


# ---------------------------------------------------------------------------
# 6. DuoDiscover Two-Loop Yardstick-Fidelity Tracker
# ---------------------------------------------------------------------------


def test_yardstick_fidelity_noise_filtering_healthy_and_drifted() -> None:
    # 1. Noisy unresolved pairs are excluded -> insufficient_pairs (no false drift alarm!).
    noisy_obs = [
        FidelityObservation("r1", yardstick_score=1.0, true_score=0.50, true_noise=0.10),
        FidelityObservation("r2", yardstick_score=2.0, true_score=0.45, true_noise=0.10),
        FidelityObservation("r3", yardstick_score=3.0, true_score=0.42, true_noise=0.10),
    ]
    # Max |true_i - true_j| = 0.08 <= sqrt(0.1^2 + 0.1^2) = 0.1414 -> 0 resolved pairs!
    rep_noisy = compute_yardstick_fidelity(noisy_obs, min_resolved_pairs=2)
    assert rep_noisy.n_total_pairs == 3
    assert rep_noisy.n_resolved_pairs == 0
    assert rep_noisy.status == "insufficient_pairs"
    assert rep_noisy.kendall_tau is None

    # 2. Monotone proxy on well-resolved revisions -> healthy (tau = 1.0),
    # even if one noisy pair flips inside the noise floor.
    tracker = YardstickFidelityTracker(min_resolved_pairs=3, drift_threshold=0.5)
    tracker.record("r1", yardstick_score=0.10, true_score=0.10, true_noise=0.02)
    tracker.record("r2", yardstick_score=0.20, true_score=0.11, true_noise=0.02)  # unresolved vs r1 (0.01 <= 0.028)
    tracker.record("r3", yardstick_score=0.50, true_score=0.50, true_noise=0.02)
    tracker.record("r4", yardstick_score=0.90, true_score=0.90, true_noise=0.02)
    rep_healthy = tracker.report()
    assert rep_healthy.status == "healthy"
    assert rep_healthy.n_total_pairs == 6
    assert rep_healthy.n_resolved_pairs == 5  # (r1, r2) filtered out!
    assert rep_healthy.concordant == 5
    assert rep_healthy.discordant == 0
    assert rep_healthy.kendall_tau == pytest.approx(1.0)

    # 3. True rank inversions (Goodhart collapse) -> drifted (tau < 0.5).
    drifted_obs = [
        FidelityObservation("r1", yardstick_score=0.1, true_score=0.9, true_noise=0.01),
        FidelityObservation("r2", yardstick_score=0.4, true_score=0.6, true_noise=0.01),
        FidelityObservation("r3", yardstick_score=0.7, true_score=0.3, true_noise=0.01),
        FidelityObservation("r4", yardstick_score=0.95, true_score=0.1, true_noise=0.01),
    ]
    rep_drifted = compute_yardstick_fidelity(drifted_obs, min_resolved_pairs=3, drift_threshold=0.5)
    assert rep_drifted.status == "drifted"
    assert rep_drifted.n_resolved_pairs == 6
    assert rep_drifted.discordant == 6
    assert rep_drifted.kendall_tau == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# 7. End-to-end local-smoke runner check
# ---------------------------------------------------------------------------


def test_run_slice2_gpu_local_smoke_end_to_end() -> None:
    import scripts.run_slice2_gpu as runner

    out = runner.run_local_smoke(scale="smoke", n_pairs=1)
    assert out["mode"] == "local-smoke"
    assert out["n_runs"] == 6  # 3 targets x 2 methods x 1 pair
    assert len(out["fp64_validations"]) == 6  # 3 targets x 2 precisions (untimed probe pass)
    assert all(v["passed"] for v in out["fp64_validations"])


# ---------------------------------------------------------------------------
# 8. Sol-loop regression tests (S1, S2, S4, S5, S7, S8, S9, S10)
# ---------------------------------------------------------------------------


def test_colab_bundle_rejects_missing_telemetry_cpu_worker_and_failed_probes() -> None:
    import base64
    import scripts.run_slice2_gpu as runner

    target = GPUHighDBimodalTarget(dim=16)
    rng = np.random.default_rng(42)
    # Exact-ish draws in float64 to verify full-dtype decoding (S8).
    chol = np.linalg.cholesky(target.cov)
    comp = rng.random(200) >= 0.5
    draws = rng.standard_normal((200, 16)) @ chol.T + target.centers[comp.astype(int)]
    draws_b64 = base64.b64encode(draws.astype(np.float64).tobytes()).decode("ascii")

    valid_probes = []
    for p in target.probe_pairs():
        lp_a, g_a = target.log_density_gradient(p.x_a)
        lp_b = target.log_density(p.x_b)
        valid_probes.append({"label": p.label, "lp_a": lp_a, "lp_b": lp_b, "grad_a": g_a.tolist()})

    base_rec = {
        "case_id": target.case_id,
        "precision": "fp64",
        "method_id": "jax_hmc_baseline",
        "pair_index": 0,
        "pair_order_label": "baseline_first",
        "parent_wall_seconds": 2.0,
        "worker_seconds": 1.0,
        "effective_dtype": "float64",
        "accumulation_dtype": "float64",
        "jax_version": "0.5.0",
        "devices": ["cuda(id=0)"],
        "returncode": 0,
        "timed_out": False,
        "stderr_tail": "",
        "draws_b64": draws_b64,
        "draws_shape": list(draws.shape),
        "draws_dtype": "float64",
    }

    # S1a: Missing remote nvidia-smi MUST become infra_miss (never fall back to host GPU).
    res_no_smi = runner.score_colab_bundle(
        {
            "nvidia_smi_before": None,
            "probe_records": [{"case_id": target.case_id, "precision": "fp64", "returncode": 0, "probe_evals": valid_probes}],
            "records": [base_rec],
        },
        (target,),
    )
    assert res_no_smi["runs"][0]["outcome"] == "infra_miss"
    assert res_no_smi["scores"] == {}

    # S1b & S1c: CPU-only or null JAX worker device on T4 VM MUST become infra_miss.
    for bad_devices in (["CpuDevice(id=0)"], None):
        cpu_rec = dict(base_rec, devices=bad_devices)
        res_cpu = runner.score_colab_bundle(
            {
                "nvidia_smi_before": "Tesla T4, 15360, 0, 1590, 0x0, 580.82",
                "probe_records": [{"case_id": target.case_id, "precision": "fp64", "returncode": 0, "probe_evals": valid_probes}],
                "records": [cpu_rec],
            },
            (target,),
        )
        assert res_cpu["runs"][0]["outcome"] == "infra_miss"

    # S2: Missing, incomplete, or malformed FP64 probe MUST withhold score (status="invalid", score 0.0).
    for bad_probes in (
        [],
        [{"case_id": target.case_id, "precision": "fp64", "returncode": 0, "probe_evals": valid_probes[:2]}],
        [{"case_id": target.case_id, "precision": "fp64", "returncode": 0, "probe_evals": [{"lp_a": None}] * len(valid_probes)}],
    ):
        res_no_probe = runner.score_colab_bundle(
            {
                "nvidia_smi_before": "Tesla T4, 15360, 0, 1590, 0x0, 580.82",
                "probe_records": bad_probes,
                "records": [base_rec],
            },
            (target,),
        )
        assert res_no_probe["runs"][0]["outcome"] == "invalid"
        assert res_no_probe["scores"]["jax_hmc_baseline_fp64|b_fast|Exploratory"] == 0.0

    # S7: Child timeout is recorded as timeout (score 0) without discarding sibling runs.
    timeout_rec = dict(base_rec, pair_index=1, returncode=None, timed_out=True, draws_b64=None, draws_shape=None)
    res_to = runner.score_colab_bundle(
        {
            "nvidia_smi_before": "Tesla T4, 15360, 0, 1590, 0x0, 580.82",
            "probe_records": [{"case_id": target.case_id, "precision": "fp64", "returncode": 0, "probe_evals": valid_probes}],
            "records": [base_rec, timeout_rec],
        },
        (target,),
    )
    assert [r["outcome"] for r in res_to["runs"]] == ["ok", "timeout"]
    assert res_to["telemetry"]["jax_version"] == "0.5.0"


def test_laplace_excludes_precision_hier_tail_grad_and_bimodal_shuffle_caught() -> None:
    from apin_eval.contracts import RunSubmission
    from apin_eval.scorer import check_case_rung_eligibility

    # S4: Laplace references exclude Precision honestly.
    blr = GPULogisticRegressionTarget(n_obs=4_000, dim=16)
    hier = GPUHierarchicalRegressionTarget(n_groups=40, n_obs=1_000, n_features=4)
    prec_rung = [r for r in DEFAULT_RUNGS if r.name == "Precision"][0]
    assert check_case_rung_eligibility(blr.build_case_spec(), prec_rung) is not None
    assert check_case_rung_eligibility(hier.build_case_spec(), prec_rung) is not None

    # S9 & S11: Hierarchical analytic gradient matches finite difference at log_sigma=-21
    # and returns rejectable non-finite values (no OverflowError) at log_sigma=-400.
    x = np.zeros(hier.dim, dtype=np.float64)
    x[2] = -21.0
    _, grad = hier.log_density_gradient(x)
    eps = 1e-6
    dx = np.zeros(hier.dim, dtype=np.float64)
    dx[2] = eps
    fd = (hier.log_density(x + dx) - hier.log_density(x - dx)) / (2.0 * eps)
    assert math.isclose(grad[2], fd, rel_tol=1e-4, abs_tol=1e-4)

    x_extreme = np.zeros(hier.dim, dtype=np.float64)
    x_extreme[2] = -400.0
    assert hier.log_density(x_extreme) == -math.inf
    lp_ext, g_ext = hier.log_density_gradient(x_extreme)
    assert lp_ext == -math.inf and bool(np.all(np.isnan(g_ext)))

    # S5: Shuffling non-mode coordinates of GPUHighDBimodalTarget breaks adjacent_corr_non_mode
    # and MUST fail Precision and Standard.
    bimodal = GPUHighDBimodalTarget(dim=16, rho=0.6)
    rng = np.random.default_rng(99)
    chol = np.linalg.cholesky(bimodal.cov)
    comp = rng.random(2000) >= 0.5
    draws = rng.standard_normal((2000, 16)) @ chol.T + bimodal.centers[comp.astype(int)]
    # Shuffle each non-mode coordinate independently across rows (destroys rho=0.6 -> ~0.0).
    shuffled = draws.copy()
    for j in range(4, 16):
        rng.shuffle(shuffled[:, j])

    sub_shuf = RunSubmission(
        case_id=bimodal.case_id,
        method_id="shuffled",
        run_id=0,
        wall_seconds=1.0,
        status="ok",
        draws=shuffled,
    )
    rep = score_benchmark((bimodal.build_case_spec(),), (sub_shuf,), budgets=(BudgetSpec("b_std", 30.0),), rungs=DEFAULT_RUNGS)
    assert rep.scores[("shuffled", "b_std", "Standard")] == 0.0
    assert rep.scores[("shuffled", "b_std", "Precision")] == 0.0
