"""Tests for XLA single-thread Eigen configuration in `apin_eval.bnn_paper_methods`."""

from __future__ import annotations

from apin_eval.bnn_paper_methods import _configure_xla_single_thread


def test_configure_xla_single_thread_sets_flags_from_empty() -> None:
    env: dict[str, str] = {}
    out = _configure_xla_single_thread(env)
    assert "--xla_cpu_multi_thread_eigen=false" in out.split()
    assert "intra_op_parallelism_threads=1" in out.split()
    assert env["XLA_FLAGS"] == out


def test_configure_xla_single_thread_preserves_existing_and_is_idempotent() -> None:
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=4"}
    first = _configure_xla_single_thread(env)
    second = _configure_xla_single_thread(env)
    assert first == second
    tokens = first.split()
    assert "--xla_force_host_platform_device_count=4" in tokens
    assert tokens.count("--xla_cpu_multi_thread_eigen=false") == 1
    assert tokens.count("intra_op_parallelism_threads=1") == 1


def test_configure_xla_single_thread_respects_user_override() -> None:
    env = {"XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"}
    out = _configure_xla_single_thread(env)
    assert out == "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
