"""Offline unit tests for `scripts/check_stan_model.py`."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_stan_model as csm  # noqa: E402
from apin_eval.baselines import BaselineProtocolMetadata  # noqa: E402
from apin_eval.baselines.cmdstan import CmdStanRunMetrics  # noqa: E402
from apin_eval.contracts import RunSubmission  # noqa: E402


# ---------------------------------------------------------------------------
# Fake BridgeStan model for offline tests
# ---------------------------------------------------------------------------


class _FakeBSModel:
    """Simple 2D Gaussian-like unconstrained model with positive second parameter."""

    def __init__(self, names: tuple[str, ...] = ("mu", "sigma")) -> None:
        self._names = list(names)

    def param_unc_num(self) -> int:
        return len(self._names)

    def param_names(self, *, include_tp: bool = False, include_gq: bool = False) -> list[str]:
        del include_tp, include_gq
        return list(self._names)

    def log_density_gradient(
        self, q: np.ndarray, *, propto: bool = False, jacobian: bool = True
    ) -> tuple[float, np.ndarray]:
        assert propto is False and jacobian is True
        q = np.asarray(q, dtype=np.float64)
        lp = -0.5 * float(np.sum(q * q))
        grad = -q.copy()
        return lp, grad

    def param_constrain(
        self, q: np.ndarray, *, include_tp: bool = False, include_gq: bool = False
    ) -> np.ndarray:
        del include_tp, include_gq
        q = np.asarray(q, dtype=np.float64)
        out = q.copy()
        if out.size >= 2:
            out[1] = math.exp(float(out[1]))
        return out


# ---------------------------------------------------------------------------
# 1. CLI parsing & validation
# ---------------------------------------------------------------------------


def test_cli_parsing_full_flags() -> None:
    ap = csm.build_arg_parser()
    args = ap.parse_args(
        [
            "--stan",
            "my_model.stan",
            "--data",
            "my_data.json",
            "--chains",
            "4",
            "--warmup",
            "500",
            "--draws",
            "1000",
            "--seed",
            "42",
            "--rebase-1based",
            "a,b",
            "--rebase-1based",
            "b, c",
            "--parity-only",
            "--json-out",
            "report.json",
        ]
    )
    assert args.stan == Path("my_model.stan")
    assert args.data == Path("my_data.json")
    assert args.chains == 4
    assert args.warmup == 500
    assert args.draws == 1000
    assert args.seed == 42
    assert csm.parse_rebase_1based(args.rebase_1based) == ["a", "b", "c"]
    assert args.parity_only is True
    assert args.json_out == Path("report.json")


def test_cli_missing_files_fail_loudly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = csm.main(["--stan", str(tmp_path / "does_not_exist.stan")])
    assert rc == csm.EXIT_UNAVAILABLE
    assert "not found" in capsys.readouterr().err

    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")
    rc2 = csm.main(["--stan", str(stan_file), "--data", str(tmp_path / "missing.json")])
    assert rc2 == csm.EXIT_UNAVAILABLE
    assert "not found" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 2. Parity comparison math
# ---------------------------------------------------------------------------


def test_compute_parity_metrics_exact_and_ln2_offset_and_mismatch() -> None:
    lp_bs = [-10.0, -25.5, -3.2]
    grad_bs = [np.array([1.0, -2.0]), np.array([0.5, 4.0]), np.array([-3.0, 0.2])]
    theta_bs = [np.array([0.1, 1.2]), np.array([-0.5, 2.5]), np.array([0.0, 0.8])]

    # Exact FP64 parity
    exact = csm.compute_parity_metrics(
        lp_bs,
        grad_bs,
        [v + 1e-14 for v in lp_bs],
        [g + 1e-15 for g in grad_bs],
        theta_bs=theta_bs,
        theta_num=theta_bs,
        tol=1e-10,
    )
    assert exact["status"] == "pass_exact"
    assert exact["passed"] is True
    assert exact["max_lp_rel_err"] < 1e-12
    assert exact["max_grad_rel_err"] < 1e-12
    assert exact["max_theta_err"] == 0.0

    # Exact +2*ln(2) half-prior truncation shift with identical gradients
    shift = 2.0 * math.log(2.0)
    shifted = csm.compute_parity_metrics(
        lp_bs,
        grad_bs,
        [v + shift for v in lp_bs],
        grad_bs,
        theta_bs=theta_bs,
        theta_num=theta_bs,
        tol=1e-10,
    )
    assert shifted["status"] == "pass_up_to_constant_offset"
    assert shifted["passed"] is True
    assert shifted["lp_offset_ln2_multiple"] == 2
    assert shifted["lp_offset_spread_rel"] < 1e-12
    assert shifted["max_grad_rel_err"] == 0.0

    # Non-constant logp error -> hard mismatch
    bad_lp = csm.compute_parity_metrics(
        lp_bs,
        grad_bs,
        [lp_bs[0] + 0.1, lp_bs[1] - 0.2, lp_bs[2] + 0.3],
        grad_bs,
        tol=1e-10,
    )
    assert bad_lp["status"] == "mismatch"
    assert bad_lp["passed"] is False

    # Gradient mismatch -> hard mismatch
    bad_grad = csm.compute_parity_metrics(
        lp_bs,
        grad_bs,
        lp_bs,
        [grad_bs[0] + np.array([0.0, 1e-3]), grad_bs[1], grad_bs[2]],
        tol=1e-10,
    )
    assert bad_grad["status"] == "mismatch"
    assert bad_grad["passed"] is False

    # Non-finite value -> fails loudly
    with pytest.raises(AssertionError):
        csm.compute_parity_metrics([math.nan], [np.array([1.0])], [0.0], [np.array([1.0])])


# ---------------------------------------------------------------------------
# 3. Sampler diagnostics & posterior agreement summary math
# ---------------------------------------------------------------------------


def test_sampler_diagnostics_compile_inclusive_and_ess_rates() -> None:
    rng = np.random.default_rng(123)
    chains = rng.normal(loc=[1.0, -2.0], scale=[0.5, 1.5], size=(4, 400, 2))
    diag = csm.compute_sampler_diagnostics(
        chains,
        compile_s=3.5,
        sampling_s=1.5,
        divergences=2,
        warmup_s=0.6,
        evals=12_000,
    )
    assert diag["compile_s"] == pytest.approx(3.5)
    assert diag["sampling_s"] == pytest.approx(1.5)
    assert diag["total_wall_s"] == pytest.approx(5.0)
    assert diag["min_ess_bulk"] > 500.0
    assert diag["min_ess_tail"] > 400.0
    assert diag["min_ess_bulk_per_s"] == pytest.approx(diag["min_ess_bulk"] / 1.5)
    assert diag["min_ess_bulk_per_total_s"] == pytest.approx(diag["min_ess_bulk"] / 5.0)
    assert diag["min_ess_tail_per_s"] == pytest.approx(diag["min_ess_tail"] / 1.5)
    assert diag["min_ess_tail_per_total_s"] == pytest.approx(diag["min_ess_tail"] / 5.0)
    assert diag["rhat_status"] == "ok"
    assert 0.98 <= diag["max_rhat"] <= 1.05
    assert diag["divergences"] == 2
    assert diag["evals"] == 12_000


def test_posterior_agreement_math_and_name_alignment() -> None:
    # Construct exact known sample means and SDs so formulas are verified analytically.
    n = 1000
    base = np.linspace(-1.0, 1.0, n)
    base = (base - np.mean(base)) / np.std(base, ddof=1)

    stan_a = 10.0 + 2.0 * base  # mean=10, sd=2
    stan_b = -3.0 + 0.5 * base  # mean=-3, sd=0.5
    num_a = 10.2 + 2.2 * base  # |dmean|/sd = 0.2/2 = 0.10, |dsd|/sd = 0.2/2 = 0.10
    num_b = -3.1 + 0.4 * base  # |dmean|/sd = 0.1/0.5 = 0.20, |dsd|/sd = 0.1/0.5 = 0.20

    draws_stan = np.column_stack([stan_a, stan_b]).reshape(4, 250, 2)
    # Intentionally reverse parameter order for Numenomics to verify name alignment.
    draws_num = np.column_stack([num_b, num_a]).reshape(4, 250, 2)

    ag = csm.compute_posterior_agreement(draws_num, ["b", "a"], draws_stan, ["a", "b"])
    assert ag["n_params"] == 2
    assert ag["max_mean_z_param"] == "b"
    assert ag["max_mean_z_err"] == pytest.approx(0.20, abs=1e-12)
    assert ag["max_sd_rel_param"] == "b"
    assert ag["max_sd_rel_err"] == pytest.approx(0.20, abs=1e-12)
    assert ag["degenerate_stan_sd_params"] == []

    # Missing parameter fails loudly
    with pytest.raises(ValueError, match="parameter name mismatch"):
        csm.compute_posterior_agreement(draws_num, ["b", "wrong"], draws_stan, ["a", "b"])

    # Degenerate zero-SD Stan chain reports explicit infinity if means disagree
    const_stan = np.zeros((2, 10, 1))
    shifted_num = np.ones((2, 10, 1))
    ag_deg = csm.compute_posterior_agreement(shifted_num, ["x"], const_stan, ["x"])
    assert ag_deg["degenerate_stan_sd_params"] == ["x"]
    assert math.isinf(ag_deg["max_mean_z_err"])


# ---------------------------------------------------------------------------
# 4. Parity subprocess paths & StanImportError::Unsupported fallback
# ---------------------------------------------------------------------------


def test_parity_check_unsupported_vs_hard_error_and_pass4_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stan_file = tmp_path / "model.stan"
    data_file = tmp_path / "data.json"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    data_file.write_text("{}", encoding="utf-8")
    fake_nb = tmp_path / "num_bench"
    fake_nb.write_text("#!/bin/sh\n", encoding="utf-8")
    bs = _FakeBSModel()

    # Case A: Clean StanImportError::Unsupported refusal -> explicit fallback flag
    def fake_unsupported(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "num_bench failed: stan-import failed: unsupported Stan construct `while` on line 7\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_unsupported)
    res_unsup = csm.run_bridgestan_parity_check(
        stan_path=stan_file,
        data_path=data_file,
        bs_model=bs,
        num_bench=fake_nb,
    )
    assert res_unsup["status"] == "unsupported_stan_import"
    assert res_unsup["error_kind"] == "StanImportError::Unsupported"
    assert res_unsup["fallback_to_bridgestan"] is True
    assert res_unsup["passed"] is False

    # Case B: Real compiler/parse bug -> NOT classified as unsupported, fallback=False
    def fake_compile_bug(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "num_bench failed: stan-import failed: Stan parse error on line 2: internal bug\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_compile_bug)
    res_err = csm.run_bridgestan_parity_check(
        stan_path=stan_file,
        data_path=data_file,
        bs_model=bs,
        num_bench=fake_nb,
    )
    assert res_err["status"] == "error"
    assert res_err["fallback_to_bridgestan"] is False
    assert res_err["passed"] is False

    # Case C: Pass 4 reduced dimension (2 -> 1) -> verified via central FD gradient check
    def fake_pass4(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        pfile = Path(cmd[cmd.index("--probe-parity") + 1])
        pts = json.loads(pfile.read_text(encoding="utf-8"))
        probes = [
            {
                "status": "finite",
                "logp": -0.5 * (pt[0] ** 2),
                "grad": [-pt[0]],
                "theta": [pt[0]],
            }
            for pt in pts
        ]
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps({"reduced_dim": 1, "reduced_param_names": ["mu"], "param_names": ["mu", "sigma"], "probes": probes}),
            "",
        )

    monkeypatch.setattr(subprocess, "run", fake_pass4)
    res_p4 = csm.run_bridgestan_parity_check(
        stan_path=stan_file,
        data_path=data_file,
        bs_model=bs,
        num_bench=fake_nb,
    )
    assert res_p4["status"] == "pass_reduced_pass4_fd"
    assert res_p4["passed"] is True
    assert res_p4["reduced_dim"] == 1
    assert res_p4["reduced_fd_grad_rel_err"] < 1e-9

    # Case D: num_bench unavailable -> explicitly reported, never silently passes
    res_missing = csm.run_bridgestan_parity_check(
        stan_path=stan_file,
        data_path=data_file,
        bs_model=bs,
        num_bench=None,
    )
    assert res_missing["status"] == "num_bench_unavailable"
    assert res_missing["passed"] is False
    assert res_missing["fallback_to_bridgestan"] is True


# ---------------------------------------------------------------------------
# 5. End-to-end CLI flow (fully mocked offline): parity-only & full fallback
# ---------------------------------------------------------------------------


def test_end_to_end_unsupported_fallback_to_stan_bench_and_json_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stan_file = tmp_path / "custom.stan"
    data_file = tmp_path / "custom.json"
    out_json = tmp_path / "receipt.json"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    data_file.write_text('{"N": 10}', encoding="utf-8")

    fake_nb = tmp_path / "num_bench"
    fake_sb = tmp_path / "stan_bench"
    fake_nb.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_sb.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_so = tmp_path / "custom_model.so"
    fake_so.write_bytes(b"ELF")

    # Mock `bridgestan` module and `compile_real_model`
    fake_bs_mod = types.ModuleType("bridgestan")
    fake_bs_mod.__version__ = "2.9.0-test"  # type: ignore[attr-defined]
    fake_bs_mod.StanModel = lambda so, data=None, warn=False: _FakeBSModel()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bridgestan", fake_bs_mod)
    monkeypatch.setattr(csm, "compile_real_model", lambda stan_p, bs_mod=None: fake_so)

    # Mock CmdStan discovery, tuned_tree, and baseline runner
    fake_cmdstan_dir = tmp_path / "cmdstan"
    fake_cmdstan_dir.mkdir()
    monkeypatch.setattr(csm, "discover_cmdstan_path", lambda p=None: fake_cmdstan_dir)
    monkeypatch.setattr(csm, "tuned_tree", lambda stock: stock)
    monkeypatch.setattr(csm, "cmdstan_version_and_sha", lambda stock=None: ("2.36.0", "deadbeef"))

    rng = np.random.default_rng(77)
    stan_draws_3d = rng.normal(loc=[0.0, 1.0], scale=[1.0, 0.2], size=(4, 120, 2))
    stan_draws_3d[:, :, 1] = np.abs(stan_draws_3d[:, :, 1]) + 0.1

    def fake_run_cmdstan(**kw: Any) -> tuple[RunSubmission, CmdStanRunMetrics]:
        proto = BaselineProtocolMetadata(
            adapter="cmdstan",
            access_contract="whitebox",
            timing_policy="cold",
            package_version="2.36.0",
            git_sha="deadbeef",
            cpu_cores_pinned=int(kw["cpu_cores_pinned"]),
            hardware_profile="cpu-N",
            parent_clock_used=True,
        )
        sub = RunSubmission(
            case_id=kw["case_id"],
            method_id="cmdstan_nuts_diag_e_cold",
            run_id=0,
            wall_seconds=4.5,
            status="ok",
            draws=stan_draws_3d.reshape(-1, 2),
        )
        metrics = CmdStanRunMetrics(
            case_id=kw["case_id"],
            compile_seconds=3.0,
            sample_seconds=1.2,
            total_seconds=4.5,
            n_chains=4,
            n_draws=480,
            divergences=0,
            protocol=proto,
            total_evals=9600,
            warmup_seconds=0.5,
            sampling_seconds=0.7,
        )
        return sub, metrics

    monkeypatch.setattr(csm, "run_cmdstan_baseline", fake_run_cmdstan)

    # Mock subprocess.run for BOTH `num_bench` (unsupported) and `stan_bench` (BridgeStan fallback)
    num_unc = stan_draws_3d.copy()
    num_unc[:, :, 1] = np.log(num_unc[:, :, 1])
    num_unc += rng.normal(0.0, 0.01, size=num_unc.shape)

    def fake_subprocess_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        exe = Path(cmd[0]).name
        if exe == "num_bench":
            return subprocess.CompletedProcess(
                cmd,
                1,
                "",
                "num_bench failed: stan-import failed: unsupported Stan construct `ode_rk45` on line 14\n",
            )
        if exe == "stan_bench":
            draws_out = Path(cmd[cmd.index("--draws-out") + 1])
            draws_out.write_text(json.dumps(num_unc.tolist()), encoding="utf-8")
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps(
                    {
                        "coordinate_space": "unconstrained",
                        "route": "AdaptiveWalnuts",
                        "n_divergences": 0,
                        "n_evals": 4200,
                    }
                ),
                "",
            )
        raise AssertionError(f"unexpected subprocess command: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    # 1. `--parity-only` exits EXIT_UNSUPPORTED_PARITY_ONLY (3) and reports StanImportError::Unsupported
    rc_po = csm.main(
        [
            "--stan",
            str(stan_file),
            "--data",
            str(data_file),
            "--num-bench",
            str(fake_nb),
            "--parity-only",
        ]
    )
    out_po = capsys.readouterr().out
    assert rc_po == csm.EXIT_UNSUPPORTED_PARITY_ONLY
    assert "StanImportError::Unsupported" in out_po
    assert "Fallback to BridgeStan" in out_po

    # 2. Full head-to-head run falls back cleanly to `stan_bench` and produces Markdown + strict JSON
    # Ensure worker discovery does not pick up a stray local worker
    monkeypatch.setattr(csm, "DEFAULT_WORKER_CANDIDATES", ())
    monkeypatch.delenv("NUMENOMICS_WORKER", raising=False)
    real_which = csm.shutil.which
    monkeypatch.setattr(
        csm.shutil,
        "which",
        lambda name: None if name == "numenomics-worker" else real_which(name),
    )

    rc_full = csm.main(
        [
            "--stan",
            str(stan_file),
            "--data",
            str(data_file),
            "--chains",
            "4",
            "--warmup",
            "100",
            "--draws",
            "120",
            "--seed",
            "42",
            "--threads",
            "2",
            "--num-bench",
            str(fake_nb),
            "--stan-bench",
            str(fake_sb),
            "--json-out",
            str(out_json),
        ]
    )
    out_full = capsys.readouterr().out
    assert rc_full == csm.EXIT_OK
    assert "compile_s" in out_full
    assert "sampling_s" in out_full
    assert "total_wall_s" in out_full
    assert "min_ess_bulk/s" in out_full
    assert "min_ess_tail/s" in out_full
    assert "max_rhat" in out_full
    assert "divergences" in out_full
    assert "--O1" in out_full
    assert "stan_bench_bridgestan_fallback" in out_full
    assert "max |mean_num - mean_stan| / sd_stan" in out_full
    assert "max |sd_num - sd_stan| / sd_stan" in out_full

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == "apin.check_stan_model.v1"
    assert doc["parity"]["error_kind"] == "StanImportError::Unsupported"
    assert doc["parity"]["fallback_to_bridgestan"] is True
    assert doc["sampling"]["cmdstan"]["compile_s"] == pytest.approx(3.0)
    assert doc["sampling"]["cmdstan"]["sampling_s"] == pytest.approx(1.2)
    assert doc["sampling"]["cmdstan"]["total_wall_s"] == pytest.approx(4.2)
    assert doc["sampling"]["cmdstan"]["stanc_flags"] == ["--O1"]
    assert doc["sampling"]["cmdstan"]["stan_threads"] is True
    assert doc["sampling"]["numenomics"]["backend"] == "stan_bench_bridgestan_fallback"
    assert doc["sampling"]["numenomics"]["total_wall_s"] == pytest.approx(
        doc["sampling"]["numenomics"]["compile_s"] + doc["sampling"]["numenomics"]["sampling_s"]
    )
    assert doc["sampling"]["posterior_agreement"]["n_params"] == 2
    assert doc["sampling"]["posterior_agreement"]["max_mean_z_err"] < 0.05
    assert doc["sampling"]["posterior_agreement"]["max_sd_rel_err"] < 0.05


def test_end_to_end_exact_parity_uses_native_stan_import_and_passes_parity_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stan_file = tmp_path / "eight.stan"
    data_file = tmp_path / "eight.json"
    out_json = tmp_path / "parity.json"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    data_file.write_text("{}", encoding="utf-8")
    fake_nb = tmp_path / "num_bench"
    fake_nb.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_so = tmp_path / "eight_model.so"
    fake_so.write_bytes(b"ELF")

    bs_inst = _FakeBSModel()
    fake_bs_mod = types.ModuleType("bridgestan")
    fake_bs_mod.__version__ = "2.9.0-test"  # type: ignore[attr-defined]
    fake_bs_mod.StanModel = lambda so, data=None, warn=False: bs_inst  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bridgestan", fake_bs_mod)
    monkeypatch.setattr(csm, "compile_real_model", lambda stan_p, bs_mod=None: fake_so)

    def fake_nb_exact(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        pfile = Path(cmd[cmd.index("--probe-parity") + 1])
        pts = json.loads(pfile.read_text(encoding="utf-8"))
        # Permute order ("sigma", "mu") to verify automatic name alignment in parity check
        probes = []
        for pt in pts:
            q_bs = np.array([pt[1], pt[0]], dtype=np.float64)
            lp, g_bs = bs_inst.log_density_gradient(q_bs, propto=False, jacobian=True)
            th_bs = bs_inst.param_constrain(q_bs, include_tp=False, include_gq=False)
            probes.append(
                {
                    "status": "finite",
                    "logp": lp,
                    "grad": [float(g_bs[1]), float(g_bs[0])],
                    "theta": [float(th_bs[1]), float(th_bs[0])],
                }
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps(
                {
                    "reduced_dim": 2,
                    "reduced_param_names": ["sigma", "mu"],
                    "param_names": ["sigma", "mu"],
                    "probes": probes,
                }
            ),
            "",
        )

    monkeypatch.setattr(subprocess, "run", fake_nb_exact)

    rc = csm.main(
        [
            "--stan",
            str(stan_file),
            "--data",
            str(data_file),
            "--n-probes",
            "5",
            "--num-bench",
            str(fake_nb),
            "--parity-only",
            "--json-out",
            str(out_json),
        ]
    )
    out = capsys.readouterr().out
    assert rc == csm.EXIT_OK
    assert "pass_exact" in out
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["parity"]["passed"] is True
    assert doc["parity"]["status"] == "pass_exact"
    assert doc["parity"]["max_lp_rel_err"] == 0.0
    assert doc["parity"]["max_grad_rel_err"] == 0.0
    assert doc["parity"]["max_theta_err"] == 0.0


def test_parity_mismatch_fails_loudly_before_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stan_file = tmp_path / "bad.stan"
    out_json = tmp_path / "mismatch.json"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    fake_nb = tmp_path / "num_bench"
    fake_nb.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_so = tmp_path / "bad_model.so"
    fake_so.write_bytes(b"ELF")

    bs_inst = _FakeBSModel()
    fake_bs_mod = types.ModuleType("bridgestan")
    fake_bs_mod.__version__ = "2.9.0-test"  # type: ignore[attr-defined]
    fake_bs_mod.StanModel = lambda so, data=None, warn=False: bs_inst  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bridgestan", fake_bs_mod)
    monkeypatch.setattr(csm, "compile_real_model", lambda stan_p, bs_mod=None: fake_so)

    def fake_nb_wrong_grad(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        pfile = Path(cmd[cmd.index("--probe-parity") + 1])
        pts = json.loads(pfile.read_text(encoding="utf-8"))
        probes = [{"status": "finite", "logp": 0.0, "grad": [99.0, -99.0], "theta": [0.0, 1.0]} for _ in pts]
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps({"reduced_dim": 2, "reduced_param_names": ["mu", "sigma"], "param_names": ["mu", "sigma"], "probes": probes}),
            "",
        )

    monkeypatch.setattr(subprocess, "run", fake_nb_wrong_grad)
    monkeypatch.setattr(
        csm,
        "run_cmdstan_head_to_head",
        lambda **kw: (_ for _ in ()).throw(AssertionError("sampling must not run after parity mismatch")),
    )

    rc = csm.main(["--stan", str(stan_file), "--num-bench", str(fake_nb), "--json-out", str(out_json)])
    out = capsys.readouterr().out
    assert rc == csm.EXIT_FAIL
    assert "mismatch" in out
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["parity"]["status"] == "mismatch"
    assert doc["parity"]["passed"] is False
    assert doc["sampling"] is None


def test_run_numenomics_head_to_head_native_path_and_unavailable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    fake_worker = tmp_path / "numenomics-worker"
    fake_worker.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_so = tmp_path / "m_model.so"
    fake_so.write_bytes(b"ELF")
    bs_inst = _FakeBSModel()

    rng = np.random.default_rng(9)
    native_draws = rng.normal(size=(4, 50, 2))
    monkeypatch.setattr(
        csm,
        "run_numenomics_native",
        lambda **kw: {
            "status": "ok",
            "draws": native_draws,
            "trace_names": ["mu", "sigma"],
            "compile_seconds": 0.02,
            "wall_seconds": 0.12,
            "warmup_seconds": 0.04,
            "evals": 3200,
            "diagnostics": {"n_divergent": 0, "kernel": "AdaptiveWalnuts", "original_dim": 2, "reduced_dim": 2},
        },
    )
    chains_out, names_out, summary = csm.run_numenomics_head_to_head(
        stan_path=stan_file,
        data_path=None,
        real_so=fake_so,
        bs_model=bs_inst,
        bridgestan_compile_s=4.0,
        use_native_stan_import=True,
        rebase_1based=[],
        worker_binary=fake_worker,
        stan_bench=None,
        chains=4,
        draws=50,
        seed=42,
        threads=2,
        max_evals=100_000,
        timeout=60.0,
    )
    assert chains_out.shape == (4, 50, 2)
    assert names_out == ["mu", "sigma"]
    assert summary["backend"] == "native_zero_stanc_stan_import"
    assert summary["compile_s"] == pytest.approx(0.02)
    assert summary["sampling_s"] == pytest.approx(0.10)
    assert summary["total_wall_s"] == pytest.approx(0.12)

    with pytest.raises(csm.NumenomicsUnavailableError):
        csm.run_numenomics_head_to_head(
            stan_path=stan_file,
            data_path=None,
            real_so=fake_so,
            bs_model=bs_inst,
            bridgestan_compile_s=4.0,
            use_native_stan_import=False,
            rebase_1based=[],
            worker_binary=None,
            stan_bench=None,
            chains=4,
            draws=50,
            seed=42,
            threads=2,
            max_evals=100_000,
            timeout=60.0,
        )

