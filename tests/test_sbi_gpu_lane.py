"""Unit and CPU-smoke tests for the GPU-focused SBI benchmark lane (`apin_eval.sbi_gpu_lane`)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from apin_eval.sbi_gpu_lane import (
    GpuEnvironmentReport,
    GpuMemoryMonitor,
    build_gpu_sbi_methods,
    build_gpu_sbi_preset,
    probe_gpu_sbi_environment,
    run_gpu_sbi_benchmark,
    summarize_gpu_sbi_results,
    write_gpu_sbi_report,
)
from scripts import bench_gpu_sbi


def test_probe_gpu_sbi_environment_detects_rtx5090_and_sm120_advisory():
    def fake_smi(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 0, stdout="NVIDIA GeForce RTX 5090, 572.16, 32607, 12.0\n", stderr=""
        )

    rep = probe_gpu_sbi_environment(smi_runner=fake_smi)
    assert rep.nvidia_smi_available is True
    assert rep.gpu_name == "NVIDIA GeForce RTX 5090"
    assert rep.driver_version == "572.16"
    assert rep.total_vram_mb == pytest.approx(32607.0)
    assert rep.cuda_compute_capability == "12.0"
    assert rep.hardware_used == "cuda"
    assert rep.hardware_profile == "gpu-5090"
    assert rep.sm_120_tf32_advisory is True
    assert rep.t4_bf16_advisory is False


def test_probe_gpu_sbi_environment_detects_t4_and_rejects_mismatched_override():
    def fake_smi(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Tesla T4, 550.54, 15360, 7.5\n", stderr=""
        )

    rep = probe_gpu_sbi_environment(smi_runner=fake_smi)
    assert rep.hardware_profile == "gpu-T4"
    assert rep.t4_bf16_advisory is True
    assert rep.sm_120_tf32_advisory is False

    with pytest.raises(ValueError, match="contradicts"):
        probe_gpu_sbi_environment(hardware_profile_override="gpu-5090", smi_runner=fake_smi)


def test_gpu_memory_monitor_tracks_nvidia_smi_peak_and_delta():
    readings = iter([1000.0, 1450.0, 2380.0, 1900.0])

    def fake_query():
        try:
            return next(readings)
        except StopIteration:
            return 1900.0

    with GpuMemoryMonitor(poll_interval_s=0.05, enable_nvidia_smi_poll=True, smi_query_fn=fake_query) as mon:
        time.sleep(0.16)

    snap = mon.snapshot
    assert snap.nvidia_smi_baseline_mb == pytest.approx(1000.0)
    assert snap.nvidia_smi_peak_mb == pytest.approx(2380.0)
    assert snap.nvidia_smi_delta_mb == pytest.approx(1380.0)
    assert snap.peak_vram_mb == pytest.approx(1380.0)


def test_gpu_sbi_presets_cover_all_tiers_and_validate_methods():
    smoke = build_gpu_sbi_preset("gpu_smoke")
    core = build_gpu_sbi_preset("gpu_core")
    sealed = build_gpu_sbi_preset("gpu_sealed")
    frontier = build_gpu_sbi_preset("gpu_frontier_scale")

    assert smoke.name == "gpu_smoke"
    assert smoke.evidence_tier == "fast_dev"
    assert core.name == "gpu_core"
    assert core.evidence_tier == "dev_regression"
    assert core.budgets == (10000, 20000, 50000)
    assert sealed.name == "gpu_sealed"
    assert sealed.evidence_tier == "sealed_promotion"
    assert len(sealed.families) == 5
    assert frontier.name == "gpu_frontier_scale"
    assert frontier.evidence_tier == "scale_stress"
    assert "frontier_hierarchical_ddm_24d" in {f.family_id for f in frontier.families}
    assert "frontier_damped_spectral_24d" in {f.family_id for f in frontier.families}

    # Backwards-compatible legacy aliases normalize to hardware-neutral preset names.
    core_legacy = build_gpu_sbi_preset("gpu_core_5090")
    sealed_legacy = build_gpu_sbi_preset("gpu_sealed_5090")
    assert core_legacy.name == "gpu_core"
    assert [f.family_id for f in core_legacy.families] == [f.family_id for f in core.families]
    assert core_legacy.budgets == core.budgets
    assert sealed_legacy.name == "gpu_sealed"
    assert [f.family_id for f in sealed_legacy.families] == [f.family_id for f in sealed.families]
    assert sealed_legacy.budgets == sealed.budgets

    with pytest.raises(ValueError, match="unknown GPU SBI preset"):
        build_gpu_sbi_preset("nonexistent_preset")

    flagship = build_gpu_sbi_methods("gpu_flagship")
    ids = {m.method_id for m in flagship}
    assert {
        "prior_only_control",
        "prism",
        "bf_coupling_affine",
        "bf_flow_matching",
        "bf_meanflow",
        "sbi_npe_nsf",
        "sbi_fmpe",
    } <= ids


def test_run_gpu_sbi_benchmark_fails_closed_without_gpu():
    cpu_env = GpuEnvironmentReport(
        platform="linux",
        python="3.12",
        wsl2_detected=False,
        dxg_device_present=False,
        nvidia_smi_available=False,
        gpu_name=None,
        driver_version=None,
        total_vram_mb=None,
        cuda_compute_capability=None,
        torch_cuda_available=False,
        jax_gpu_available=False,
        vulkan_icd_detected=False,
        vulkan_icd_files=(),
        vulkan_wsl2_dozen_detected=False,
        hardware_used="cpu",
        hardware_profile="cpu-1",
        sm_120_tf32_advisory=False,
        t4_bf16_advisory=False,
    )
    preset = build_gpu_sbi_preset("gpu_smoke")
    with pytest.raises(RuntimeError, match="require_gpu=True"):
        run_gpu_sbi_benchmark(
            preset,
            methods_factory=lambda sf: build_gpu_sbi_methods("prior_only_control"),
            require_gpu=True,
            env_report=cpu_env,
        )


def test_summarize_gpu_sbi_results_separates_capabilities():
    rows = [
        {
            "family_id": "slcp",
            "n_sim": 10000,
            "hardware_profile": "gpu-5090",
            "method_id": "bf_coupling_spline",
            "capability": "normalized_posterior",
            "mean_energy_score": 1.85,
            "es_skill": 0.31,
            "mean_heldout_log_q": -5.1,
            "t_train_s": 8.2,
            "peak_vram_mb": 1200.0,
        },
        {
            "family_id": "slcp",
            "n_sim": 10000,
            "hardware_profile": "gpu-5090",
            "method_id": "bf_flow_matching",
            "capability": "posterior_sampler",
            "mean_energy_score": 1.80,
            "es_skill": 0.33,
            "mean_heldout_log_q": -999.0,  # Must be suppressed for posterior_sampler
            "t_train_s": 6.5,
            "peak_vram_mb": 950.0,
        },
    ]
    summary = summarize_gpu_sbi_results(rows)
    assert len(summary["normalized_posterior"]) == 1
    assert summary["normalized_posterior"][0]["mean_heldout_log_q"] == pytest.approx(-5.1)
    assert len(summary["posterior_sampler"]) == 1
    assert summary["posterior_sampler"][0]["mean_heldout_log_q"] is None
    assert summary["posterior_sampler"][0]["t_train_s"] == pytest.approx(6.5)
    assert summary["posterior_sampler"][0]["train_wall_s"] == pytest.approx(6.5)

    # Real prism_eval rows emit `train_wall_s`; verify precedence, NaN/Inf filtering, and fallback.
    real_rows = [
        {
            "family_id": "ddm_varn",
            "n_sim": 2000,
            "hardware_profile": "gpu-5090",
            "method_id": "sbi_npe_nsf",
            "capability": "normalized_posterior",
            "mean_energy_score": 0.21,
            "es_skill": 0.74,
            "mean_heldout_log_q": 4.1,
            "train_wall_s": 38.4,
            "t_train_s": 999.0,  # train_wall_s takes precedence
            "peak_vram_mb": 420.0,
        },
        {
            "family_id": "ddm_varn",
            "n_sim": 2000,
            "hardware_profile": "gpu-5090",
            "method_id": "sbi_npe_nsf",
            "capability": "normalized_posterior",
            "mean_energy_score": 0.23,
            "es_skill": 0.72,
            "mean_heldout_log_q": 3.9,
            "train_wall_s": float("nan"),  # non-finite falls back to t_train_s
            "t_train_s": 41.6,
            "peak_vram_mb": 440.0,
        },
        {
            "family_id": "ddm_varn",
            "n_sim": 2000,
            "hardware_profile": "gpu-5090",
            "method_id": "sbi_npe_nsf",
            "capability": "normalized_posterior",
            "mean_energy_score": 0.22,
            "es_skill": 0.73,
            "mean_heldout_log_q": 4.0,
            "train_wall_s": float("inf"),  # non-finite excluded entirely
            "t_train_s": float("nan"),
            "peak_vram_mb": 430.0,
        },
    ]
    real_summary = summarize_gpu_sbi_results(real_rows)
    assert real_summary["normalized_posterior"][0]["train_wall_s"] == pytest.approx(40.0)
    assert real_summary["normalized_posterior"][0]["t_train_s"] == pytest.approx(40.0)


def test_probe_gpu_sbi_environment_lazily_imports_jax_when_installed(monkeypatch):
    import importlib
    import importlib.metadata
    import os
    import sys
    import types

    seen_prealloc: list[str | None] = []
    fake_jax = types.ModuleType("jax")
    fake_jax.default_backend = lambda: "gpu"
    fake_dev = types.SimpleNamespace(device_kind="NVIDIA GeForce RTX 5090")
    fake_jax.devices = lambda kind=None: [fake_dev]

    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    orig_version = importlib.metadata.version
    orig_import = importlib.import_module

    def _fake_version(name: str) -> str:
        if name == "jax":
            return "0.12.2"
        if name == "torch":
            raise importlib.metadata.PackageNotFoundError(name)
        return orig_version(name)

    def _fake_import(name: str, package=None):
        if name == "jax":
            seen_prealloc.append(os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"))
            return fake_jax
        return orig_import(name, package)

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    monkeypatch.setattr(importlib, "import_module", _fake_import)

    def _no_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    # 1. Initially absent: preallocation disabled during import and cleaned up afterward.
    rep = probe_gpu_sbi_environment(smi_runner=_no_smi)
    assert rep.jax_gpu_available is True
    assert rep.gpu_name == "NVIDIA GeForce RTX 5090"
    assert rep.hardware_profile == "gpu-5090"
    assert seen_prealloc == ["false"]
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ

    # 2. Explicit caller override is preserved during and after probe.
    seen_prealloc.clear()
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    rep_override = probe_gpu_sbi_environment(smi_runner=_no_smi)
    assert rep_override.jax_gpu_available is True
    assert seen_prealloc == ["true"]
    assert os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") == "true"

    # 3. Failed JAX import still cleans up injected env var.
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    seen_fail_prealloc: list[str | None] = []

    def _failing_import(name: str, package=None):
        if name == "jax":
            seen_fail_prealloc.append(os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"))
            raise ImportError("synthetic jax failure")
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _failing_import)
    rep_fail = probe_gpu_sbi_environment(smi_runner=_no_smi)
    assert rep_fail.jax_gpu_available is False
    assert seen_fail_prealloc == ["false"]
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ


def test_bench_gpu_sbi_cli_cpu_smoke_roundtrip(tmp_path: Path):
    out_file = tmp_path / "gpu_sbi_smoke.json"
    rc = bench_gpu_sbi.main(
        [
            "--preset",
            "gpu_smoke",
            "--families",
            "slcp",
            "--methods",
            "prior_only_control,frozen_bank_abc",
            "--budgets",
            "64",
            "--seeds",
            "1",
            "--n-eval",
            "4",
            "--n-draws",
            "32",
            "--n-ref-cases",
            "0",
            "--allow-cpu-smoke",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["schema_version"] == "prism.sbi_gpu_lane.v1"
    assert data["preset"] == "gpu_smoke"
    assert data["hardware_profile"] == data["environment"]["hardware_profile"]
    assert data["evidence_tier"] == "custom_override"
    assert data["preset_overridden"] is True

    # Legacy alias normalizes to canonical hardware-neutral preset name on CLI too.
    alias_file = tmp_path / "gpu_sbi_core_alias.json"
    rc_alias = bench_gpu_sbi.main(
        [
            "--preset",
            "gpu_core_5090",
            "--families",
            "slcp",
            "--methods",
            "prior_only_control",
            "--budgets",
            "64",
            "--seeds",
            "1",
            "--n-eval",
            "4",
            "--n-draws",
            "32",
            "--n-ref-cases",
            "0",
            "--allow-cpu-smoke",
            "--output",
            str(alias_file),
        ]
    )
    assert rc_alias == 0
    alias_data = json.loads(alias_file.read_text(encoding="utf-8"))
    assert alias_data["preset"] == "gpu_core"
    assert alias_data["hardware_profile"] == alias_data["environment"]["hardware_profile"]
    assert len(data["rows"]) == 2
    assert {r["method_id"] for r in data["rows"]} == {"prior_only_control", "frozen_bank_abc"}
    assert all(
        "vram" in r
        and "t_sim_bank_s" in r
        and "adapter_name" in r
        and "precision_mode" in r
        and "compile_s" in r
        and "peak_rss_mb" in r
        for r in data["rows"]
    )
    assert len(data["summary"]["normalized_posterior"]) == 1
    assert len(data["summary"]["posterior_sampler"]) == 1
    # Verify atomic writer enforces allow_nan=False
    with pytest.raises(ValueError):
        write_gpu_sbi_report({"bad": float("nan")}, tmp_path / "nan.json")


def test_gpu_memory_snapshot_excludes_cumulative_jax_and_zero_torch_from_per_method_peak():
    from apin_eval.sbi_gpu_lane import GpuMemorySnapshot

    # Idle 0.0 MiB Torch peak and cumulative process-lifetime JAX peak must not shadow nvidia-smi delta
    snap = GpuMemorySnapshot(
        peak_vram_torch_allocated_mb=0.0,
        process_cumulative_jax_vram_mb=9500.0,
        nvidia_smi_baseline_mb=1000.0,
        nvidia_smi_peak_mb=2400.0,
        nvidia_smi_delta_mb=1400.0,
    )
    assert snap.peak_vram_mb == pytest.approx(1400.0)

    # Active positive Torch allocation takes precedence for PyTorch contenders
    snap_torch = GpuMemorySnapshot(
        peak_vram_torch_allocated_mb=820.5,
        process_cumulative_jax_vram_mb=9500.0,
        nvidia_smi_delta_mb=1400.0,
    )
    assert snap_torch.peak_vram_mb == pytest.approx(820.5)


def test_run_gpu_sbi_benchmark_captures_failing_contender_and_continues():
    class _FailingContender:
        method_id = "failing_probe"
        capability = "posterior_sampler"

        def fit_from_bank(self, bank, rng):
            raise RuntimeError("synthetic fit crash")

    preset = build_gpu_sbi_preset("gpu_smoke")
    single_fam = type(preset)(
        name=preset.name,
        evidence_tier="fast_dev",
        families=(preset.families[0],),
        budgets=(64,),
        n_eval=4,
        n_draws=32,
        n_ref_cases=0,
        seeds=1,
        description="single-family failure test",
    )
    report = run_gpu_sbi_benchmark(
        single_fam,
        methods_factory=lambda sf: [_FailingContender(), *build_gpu_sbi_methods("prior_only_control")],
        require_gpu=False,
        enable_nvidia_smi_poll=False,
    )
    assert len(report["errors"]) == 1
    assert report["errors"][0]["method_id"] == "failing_probe"
    assert "synthetic fit crash" in report["errors"][0]["status"]
    assert len(report["rows"]) == 1
    assert report["rows"][0]["method_id"] == "prior_only_control"


def test_probe_gpu_honors_cuda_visible_devices(monkeypatch):
    def fake_smi(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="Tesla T4, 550.54, 15360, 7.5\nNVIDIA GeForce RTX 5090, 572.16, 32607, 12.0\n",
            stderr="",
        )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    rep = probe_gpu_sbi_environment(smi_runner=fake_smi)
    assert rep.gpu_name == "NVIDIA GeForce RTX 5090"
    assert rep.hardware_profile == "gpu-5090"

