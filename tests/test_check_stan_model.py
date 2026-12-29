"""Offline unit tests for `scripts/check_stan_model.py` (covering B1-B4, S1-S4, and Nits)."""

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
from apin_eval.baselines.cmdstan import CmdStanRunMetrics, cmdstan_version_and_sha  # noqa: E402
from apin_eval.contracts import RunSubmission  # noqa: E402
from verify_num_bridgestan_parity import _ordered_softplus_to_exp, _simplex_sb_to_ilr  # noqa: E402


# ---------------------------------------------------------------------------
# Fake BridgeStan models for offline tests
# ---------------------------------------------------------------------------


class _FakeBSModel:
    """Simple 2D unconstrained model with positive second parameter."""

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


class _FakeCompositeBSModel:
    """Model combining `simplex[3] w`, `matrix[2, 3] B` (col-major), `cholesky_factor_corr[2] L`, and `ordered[2] c`."""

    NAMES = [
        "w.1",
        "w.2",
        "w.3",
        "B.1.1",
        "B.2.1",
        "B.1.2",
        "B.2.2",
        "B.1.3",
        "B.2.3",
        "L.1.1",
        "L.2.1",
        "L.1.2",
        "L.2.2",
        "c.1",
        "c.2",
    ]
    UNC_DIM = 11  # 2 (simplex[3]) + 6 (matrix[2,3]) + 1 (cholesky_factor_corr[2]) + 2 (ordered[2])

    def param_unc_num(self) -> int:
        return self.UNC_DIM

    def param_names(self, *, include_tp: bool = False, include_gq: bool = False) -> list[str]:
        del include_tp, include_gq
        return list(self.NAMES)

    def log_density_gradient(
        self, q: np.ndarray, *, propto: bool = False, jacobian: bool = True
    ) -> tuple[float, np.ndarray]:
        assert propto is False and jacobian is True
        q = np.asarray(q, dtype=np.float64)
        # Anisotropic quadratic in BridgeStan unconstrained space so any mis-indexing or
        # missing Jacobian transform immediately causes a huge mismatch.
        weights = np.arange(1.0, self.UNC_DIM + 1.0, dtype=np.float64)
        lp = -0.5 * float(np.sum(weights * q * q))
        grad = -weights * q
        return lp, grad

    def param_constrain(
        self, q: np.ndarray, *, include_tp: bool = False, include_gq: bool = False
    ) -> np.ndarray:
        del include_tp, include_gq
        q = np.asarray(q, dtype=np.float64)
        # Forward-Helmert ILR -> simplex[3]
        k = 3
        H = np.zeros((k, k - 1), dtype=np.float64)
        for j in range(k - 1):
            w_j = 1.0 / math.sqrt(float((j + 1) * (j + 2)))
            H[: j + 1, j] = w_j
            H[j + 1, j] = -float(j + 1) * w_j
        logits = H @ q[:2]
        logits -= float(np.max(logits))
        w = np.exp(logits)
        w /= float(np.sum(w))
        B_col = q[2:8]
        # cholesky_factor_corr[2] in column-major order: [L.1.1, L.2.1, L.1.2, L.2.2]
        rho = math.tanh(float(q[8]))
        L_col = np.array([1.0, rho, 0.0, math.sqrt(max(1e-12, 1.0 - rho * rho))], dtype=np.float64)
        c = np.array([q[9], q[9] + math.exp(float(q[10]))], dtype=np.float64)
        return np.concatenate([w, B_col, L_col, c])


class _FakeArrayVectorBSModel:
    """BridgeStan model for `array[2] vector[3] v` and `array[2] row_vector[3] rv`.

    Mirrors real BridgeStan 2.9.0 behavior: unconstrained `q` is row-major (contiguous per array
    element), whereas `param_names()` and `param_constrain(q)` emit column-major order
    (`param_constrain([1,2,3,4,5,6]) == [1,4,2,5,3,6]`).
    """

    NAMES = [
        "v.1.1",
        "v.2.1",
        "v.1.2",
        "v.2.2",
        "v.1.3",
        "v.2.3",
        "rv.1.1",
        "rv.2.1",
        "rv.1.2",
        "rv.2.2",
        "rv.1.3",
        "rv.2.3",
    ]
    UNC_DIM = 12
    ROW_TO_COL = [0, 3, 1, 4, 2, 5]

    def param_unc_num(self) -> int:
        return self.UNC_DIM

    def param_names(self, *, include_tp: bool = False, include_gq: bool = False) -> list[str]:
        del include_tp, include_gq
        return list(self.NAMES)

    def log_density_gradient(
        self, q: np.ndarray, *, propto: bool = False, jacobian: bool = True
    ) -> tuple[float, np.ndarray]:
        assert propto is False and jacobian is True
        q = np.asarray(q, dtype=np.float64)
        weights = np.arange(1.0, self.UNC_DIM + 1.0, dtype=np.float64)
        return -0.5 * float(np.sum(weights * q * q)), -weights * q

    def param_constrain(
        self, q: np.ndarray, *, include_tp: bool = False, include_gq: bool = False
    ) -> np.ndarray:
        del include_tp, include_gq
        q = np.asarray(q, dtype=np.float64)
        return np.concatenate([q[0:6][self.ROW_TO_COL], q[6:12][self.ROW_TO_COL]])


# ---------------------------------------------------------------------------
# 1. CLI parsing, validation & Nits (`--n-probes >= 2`, strict unsupported prefix)
# ---------------------------------------------------------------------------


def test_cli_parsing_full_flags_and_n_probes_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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

    # Nit: `--n-probes < 2` and `--chains < 2` fail loudly
    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")
    rc = csm.main(["--stan", str(stan_file), "--n-probes", "1"])
    assert rc == csm.EXIT_FAIL
    assert "--n-probes must be >= 2" in capsys.readouterr().err

    rc_c1 = csm.main(["--stan", str(stan_file), "--chains", "1"])
    assert rc_c1 == csm.EXIT_FAIL
    assert "chains>=2" in capsys.readouterr().err


def test_cli_missing_files_and_strict_unsupported_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = csm.main(["--stan", str(tmp_path / "does_not_exist.stan")])
    assert rc == csm.EXIT_UNAVAILABLE
    assert "not found" in capsys.readouterr().err

    # Strict prefix check: genuine prefix matches; arbitrary message containing substring does NOT!
    assert csm.is_stan_import_unsupported(1, "num_bench failed: stan-import failed: unsupported Stan construct `while`\n")
    assert csm.is_stan_import_unsupported(1, "StanImportError::Unsupported: custom op\n")
    assert not csm.is_stan_import_unsupported(1, "internal panic: saw StanImportError::Unsupported in comment\n")
    assert not csm.is_stan_import_unsupported(2, "StanImportError::Unsupported: wrong rc\n")


# ---------------------------------------------------------------------------
# 2. Parity comparison math & B3 (`matrix[2,3]`, `simplex[3]`, `ordered[2]`, `log_lik`)
# ---------------------------------------------------------------------------


def test_compute_parity_metrics_exact_and_ln2_offset_and_mismatch() -> None:
    lp_bs = [-10.0, -25.5, -3.2]
    grad_bs = [np.array([1.0, -2.0]), np.array([0.5, 4.0]), np.array([-3.0, 0.2])]
    theta_bs = [np.array([0.1, 1.2]), np.array([-0.5, 2.5]), np.array([0.0, 0.8])]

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

    bad_grad = csm.compute_parity_metrics(
        lp_bs,
        grad_bs,
        lp_bs,
        [grad_bs[0] + np.array([0.0, 1e-3]), grad_bs[1], grad_bs[2]],
        tol=1e-10,
    )
    assert bad_grad["status"] == "mismatch"
    assert bad_grad["passed"] is False

    # Require >= 2 probes
    with pytest.raises(ValueError, match="at least 2 probes"):
        csm.compute_parity_metrics([-1.0], [np.array([1.0])], [-1.0], [np.array([1.0])])

    with pytest.raises(AssertionError):
        csm.compute_parity_metrics([math.nan, 0.0], [np.array([1.0]), np.array([1.0])], [0.0, 0.0], [np.array([1.0]), np.array([1.0])])


def test_b3_matrix_cholesky_simplex_ordered_and_generated_quantities_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B3 + Blocker 1: real `num_bench` col-major `param_names` + row-major `theta` for `matrix[2,3]`,
    `cholesky_factor_corr[2]`, `simplex[3]`, `ordered[2]`, and extra `log_lik.*` pass parity cleanly.
    """
    stan_file = tmp_path / "composite.stan"
    stan_file.write_text(
        """
        parameters {
          simplex[3] w;
          matrix[2, 3] B;
          cholesky_factor_corr[2] L;
          ordered[2] c;
        }
        model {}
        generated quantities {
          vector[2] log_lik;
        }
        """,
        encoding="utf-8",
    )
    fake_nb = tmp_path / "num_bench"
    fake_nb.write_text("#!/bin/sh\n", encoding="utf-8")
    bs = _FakeCompositeBSModel()

    # Real `num_bench` emits row-major flat B.1..B.6 for reduced_param_names,
    # column-major dotted `param_names` (B.1.1, B.2.1, ..., L.1.1, L.2.1, L.1.2, L.2.2),
    # AND row-major `theta` values ([B11,B12,B13,B21,B22,B23], [L11,L12,L21,L22])!
    port_names = ["w.1", "w.2", "B.1", "B.2", "B.3", "B.4", "B.5", "B.6", "L.1", "c.1", "c.2"]
    num_constrained_names_col_major = [
        "w.1",
        "w.2",
        "w.3",
        "B.1.1",
        "B.2.1",
        "B.1.2",
        "B.2.2",
        "B.1.3",
        "B.2.3",
        "L.1.1",
        "L.2.1",
        "L.1.2",
        "L.2.2",
        "c.1",
        "c.2",
        "log_lik.1",
        "log_lik.2",
    ]
    row_to_col_B = [0, 3, 1, 4, 2, 5]
    col_to_row_B = [0, 2, 4, 1, 3, 5]
    col_to_row_L = [0, 2, 1, 3]

    def fake_nb_composite(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        pfile = Path(cmd[cmd.index("--probe-parity") + 1])
        pts = json.loads(pfile.read_text(encoding="utf-8"))
        probes = []
        for pt in pts:
            u = np.asarray(pt, dtype=np.float64)
            u_ilr, ld_s, J_s, dld_s = _simplex_sb_to_ilr(u[0:2])
            B_col = u[2:8][row_to_col_B]
            L_unc = u[8:9]
            v_exp, ld_o, J_o, dld_o = _ordered_softplus_to_exp(u[9:11])
            q_bs = np.concatenate([u_ilr, B_col, L_unc, v_exp])
            lp_bs, g_bs = bs.log_density_gradient(q_bs, propto=False, jacobian=True)
            lp_num = lp_bs + ld_s + ld_o
            g_w = J_s.T @ g_bs[0:2] + dld_s
            g_B_row = g_bs[2:8][col_to_row_B]
            g_L = g_bs[8:9]
            g_c = J_o.T @ g_bs[9:11] + dld_o
            g_num = np.concatenate([g_w, g_B_row, g_L, g_c])
            th_bs = bs.param_constrain(q_bs, include_tp=False, include_gq=False)
            # Emit theta in row-major order for both B and L, plus extra log_lik.*!
            th_num = np.concatenate(
                [
                    th_bs[0:3],
                    th_bs[3:9][col_to_row_B],
                    th_bs[9:13][col_to_row_L],
                    th_bs[13:15],
                    np.array([-1.0, -2.0]),
                ]
            )
            probes.append(
                {
                    "status": "finite",
                    "logp": float(lp_num),
                    "grad": g_num.tolist(),
                    "theta": th_num.tolist(),
                }
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps(
                {
                    "reduced_dim": 11,
                    "reduced_param_names": port_names,
                    "param_names": num_constrained_names_col_major,
                    "probes": probes,
                }
            ),
            "",
        )

    monkeypatch.setattr(subprocess, "run", fake_nb_composite)
    res = csm.run_bridgestan_parity_check(
        stan_path=stan_file,
        data_path=None,
        bs_model=bs,
        num_bench=fake_nb,
        n_probes=4,
    )
    assert res["status"] == "pass_exact"
    assert res["passed"] is True
    assert res["simplex_slices"] == [[0, 2]]
    assert res["ordered_slices"] == [[9, 11]]
    assert res["max_lp_rel_err"] < 1e-12
    assert res["max_grad_rel_err"] < 1e-12
    assert res["max_theta_err"] < 1e-12

    # Also verify projecting constrained native draws with flat row-major B.1..B.6 + log_lik.*
    flat_names = [
        "w.1", "w.2", "w.3",
        "B.1", "B.2", "B.3", "B.4", "B.5", "B.6",
        "L.1", "L.2", "L.3", "L.4",
        "c.1", "c.2",
        "log_lik.1", "log_lik.2",
    ]
    raw_draws = np.arange(4 * 10 * len(flat_names), dtype=np.float64).reshape(4, 10, -1)
    proj, names, ignored = csm.project_constrained_draws_to_bs_names(raw_draws, flat_names, bs.NAMES)
    assert names == bs.NAMES
    assert ignored == ["log_lik.1", "log_lik.2"]
    assert proj.shape == (4, 10, len(bs.NAMES))
    # B.2.1 is BridgeStan index 4, which corresponds to row-major B.4 (index 6 in flat_names)
    assert np.array_equal(proj[:, :, 4], raw_draws[:, :, 6])


def test_array_of_vectors_unconstrained_order_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker 2: `array[2] vector[3]` and `array[2] row_vector[3]` are row-major in BridgeStan
    unconstrained `q` while `param_names()` / `param_constrain()` are column-major.
    """
    stan_file = tmp_path / "arr_vec.stan"
    stan_file.write_text(
        """
        parameters {
          array[2] vector[3] v;
          array[2] row_vector[3] rv;
        }
        model {}
        """,
        encoding="utf-8",
    )
    fake_nb = tmp_path / "num_bench"
    fake_nb.write_text("#!/bin/sh\n", encoding="utf-8")
    bs = _FakeArrayVectorBSModel()

    # Sanity-check our fake matches Opus's BridgeStan observation:
    assert bs.param_constrain(np.array([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6], dtype=np.float64))[:6].tolist() == [
        1.0, 4.0, 2.0, 5.0, 3.0, 6.0
    ]

    # Real num_bench stores both unconstrained q and probe theta row-major, while emitting col-major labels
    port_names = ["v.1", "v.2", "v.3", "v.4", "v.5", "v.6", "rv.1", "rv.2", "rv.3", "rv.4", "rv.5", "rv.6"]
    col_major_names = list(bs.NAMES)

    def fake_nb_arr_vec(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        pfile = Path(cmd[cmd.index("--probe-parity") + 1])
        pts = json.loads(pfile.read_text(encoding="utf-8"))
        probes = []
        for pt in pts:
            q_row = np.asarray(pt, dtype=np.float64)
            # In BridgeStan unconstrained space, array[2] vector[3] IS row-major (same as num_bench!)
            lp, g = bs.log_density_gradient(q_row, propto=False, jacobian=True)
            probes.append(
                {
                    "status": "finite",
                    "logp": float(lp),
                    "grad": g.tolist(),
                    "theta": q_row.tolist(),  # num_bench emits theta row-major!
                }
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps(
                {
                    "reduced_dim": 12,
                    "reduced_param_names": port_names,
                    "param_names": col_major_names,
                    "probes": probes,
                }
            ),
            "",
        )

    monkeypatch.setattr(subprocess, "run", fake_nb_arr_vec)
    res = csm.run_bridgestan_parity_check(
        stan_path=stan_file,
        data_path=None,
        bs_model=bs,
        num_bench=fake_nb,
        n_probes=4,
    )
    assert res["status"] == "pass_exact"
    assert res["passed"] is True
    assert res["max_lp_rel_err"] < 1e-12
    assert res["max_grad_rel_err"] < 1e-12
    assert res["max_theta_err"] < 1e-12


# ---------------------------------------------------------------------------
# 3. B1: Pass-4 reduced-dim parity fails closed unless unreduced oracle verified
# ---------------------------------------------------------------------------


def test_b1_pass4_reduced_dim_fails_closed_when_blackbox_unavailable_and_passes_when_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stan_file = tmp_path / "hier.stan"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    fake_nb = tmp_path / "num_bench"
    fake_nb.write_text("#!/bin/sh\n", encoding="utf-8")
    bs = _FakeBSModel()

    # Subcase A: Pass 4 reduces dim (2 -> 1) and `--regime blackbox` is NOT supported -> FAIL CLOSED!
    def fake_pass4_no_bb(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        if "--regime" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "error: --regime not supported with --stan-import\n")
        pfile = Path(cmd[cmd.index("--probe-parity") + 1])
        pts = json.loads(pfile.read_text(encoding="utf-8"))
        # Even a WRONG prior (-5 * x^2) has consistent self-FD, so it MUST NOT pass parity!
        probes = [{"status": "finite", "logp": -5.0 * (pt[0] ** 2), "grad": [-10.0 * pt[0]], "theta": [pt[0]]} for pt in pts]
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps({"reduced_dim": 1, "reduced_param_names": ["mu"], "param_names": ["mu", "sigma"], "probes": probes}),
            "",
        )

    monkeypatch.setattr(subprocess, "run", fake_pass4_no_bb)
    res_unverified = csm.run_bridgestan_parity_check(
        stan_path=stan_file,
        data_path=None,
        bs_model=bs,
        num_bench=fake_nb,
    )
    assert res_unverified["status"] == "not_verified_reduced"
    assert res_unverified["passed"] is False
    assert res_unverified["unreduced_blackbox_checked"] is False
    assert "verified against CmdStan" not in str(res_unverified.get("error", ""))

    # Subcase B: Pass 4 reduces dim (2 -> 1), AND `--regime blackbox` returns unreduced 2D ->
    # WRONG model fails mismatch, CORRECT model passes!
    def fake_pass4_with_bb(wrong_prior: bool):
        def _runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            del kw
            pfile = Path(cmd[cmd.index("--probe-parity") + 1])
            pts = json.loads(pfile.read_text(encoding="utf-8"))
            if "--regime" in cmd and "blackbox" in cmd:
                scale = 5.0 if wrong_prior else 1.0
                probes = []
                for pt in pts:
                    q = np.asarray(pt, dtype=np.float64)
                    lp, g = bs.log_density_gradient(q, propto=False, jacobian=True)
                    th = bs.param_constrain(q, include_tp=False, include_gq=False)
                    probes.append({"status": "finite", "logp": lp * scale, "grad": (g * scale).tolist(), "theta": th.tolist()})
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    json.dumps({"reduced_dim": 2, "reduced_param_names": ["mu", "sigma"], "param_names": ["mu", "sigma"], "probes": probes}),
                    "",
                )
            probes = [{"status": "finite", "logp": -0.5 * (pt[0] ** 2), "grad": [-pt[0]], "theta": [pt[0]]} for pt in pts]
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps({"reduced_dim": 1, "reduced_param_names": ["mu"], "param_names": ["mu", "sigma"], "probes": probes}),
                "",
            )

        return _runner

    monkeypatch.setattr(subprocess, "run", fake_pass4_with_bb(wrong_prior=True))
    res_wrong = csm.run_bridgestan_parity_check(stan_path=stan_file, data_path=None, bs_model=bs, num_bench=fake_nb)
    assert res_wrong["status"] == "mismatch"
    assert res_wrong["passed"] is False

    monkeypatch.setattr(subprocess, "run", fake_pass4_with_bb(wrong_prior=False))
    res_ok = csm.run_bridgestan_parity_check(stan_path=stan_file, data_path=None, bs_model=bs, num_bench=fake_nb)
    assert res_ok["status"] == "pass_exact"
    assert res_ok["passed"] is True
    assert res_ok["unreduced_blackbox_checked"] is True


# ---------------------------------------------------------------------------
# 4. S1 (structural constants), B2 (MCSE agreement verdict), S2 (CmdStan 2.40 makefile)
# ---------------------------------------------------------------------------


def test_s1_structural_constants_excluded_from_min_ess_and_rhat() -> None:
    rng = np.random.default_rng(123)
    varying = rng.normal(loc=[1.0, -2.0], scale=[0.5, 1.5], size=(4, 400, 2))
    # Add Cholesky structural constants L.1.1 == 1.0 and L.1.2 == 0.0
    l11 = np.ones((4, 400, 1), dtype=np.float64)
    l12 = np.zeros((4, 400, 1), dtype=np.float64)
    chains = np.concatenate([l11, l12, varying], axis=2)

    diag = csm.compute_sampler_diagnostics(
        chains,
        compile_s=3.5,
        sampling_s=1.5,
        divergences=0,
        warmup_s=0.6,
        evals=12_000,
        param_names=["L.1.1", "L.1.2", "mu", "sigma"],
    )
    assert diag["excluded_constant_params"] == ["L.1.1", "L.1.2"]
    assert diag["n_varying_params"] == 2
    assert diag["min_ess_bulk"] > 500.0
    assert diag["min_ess_tail"] > 400.0
    assert diag["rhat_status"] == "ok"
    assert diag["total_wall_s"] == pytest.approx(5.0)
    assert diag["min_ess_bulk_per_s"] == pytest.approx(diag["min_ess_bulk"] / 1.5)
    assert diag["min_ess_bulk_per_total_s"] == pytest.approx(diag["min_ess_bulk"] / 5.0)

    # Distinct stuck chains (chain 0 at 0.0, chain 1 at 1.0) are NEVER excluded as structural constants!
    stuck = np.zeros((2, 100, 2), dtype=np.float64)
    stuck[1, :, 0] = 1.0
    stuck[:, :, 1] = rng.normal(size=(2, 100))
    diag_stuck = csm.compute_sampler_diagnostics(
        stuck, compile_s=0.0, sampling_s=1.0, divergences=0, param_names=["stuck_p", "good_p"]
    )
    assert diag_stuck["excluded_constant_params"] == []
    assert diag_stuck["rhat_status"] == "divergent_constant_chains"
    assert math.isinf(diag_stuck["max_rhat"])


def test_b2_mcse_agreement_verdict_and_unchecked_parity_gates() -> None:
    rng = np.random.default_rng(42)
    stan_draws = rng.normal(loc=[0.0, 5.0], scale=[1.0, 2.0], size=(4, 400, 2))
    # Add identical structural constant L.1.1 = 1.0 to both
    stan_3d = np.concatenate([np.ones((4, 400, 1)), stan_draws], axis=2)
    good_num_3d = np.concatenate(
        [np.ones((4, 400, 1)), rng.normal(loc=[0.0, 5.0], scale=[1.0, 2.0], size=(4, 400, 2))], axis=2
    )
    bad_mean_num_3d = np.concatenate(
        [np.ones((4, 400, 1)), rng.normal(loc=[1.5, 5.0], scale=[1.0, 2.0], size=(4, 400, 2))], axis=2
    )
    names = ["L.1.1", "a", "b"]

    cs_sum = csm.compute_sampler_diagnostics(stan_3d, compile_s=1.0, sampling_s=1.0, divergences=0, param_names=names)
    nm_good_sum = csm.compute_sampler_diagnostics(good_num_3d, compile_s=0.1, sampling_s=0.2, divergences=0, param_names=names)
    nm_bad_sum = csm.compute_sampler_diagnostics(bad_mean_num_3d, compile_s=0.1, sampling_s=0.2, divergences=0, param_names=names)

    ag_good = csm.compute_posterior_agreement(good_num_3d, names, stan_3d, names)
    assert ag_good["structural_constant_params"] == ["L.1.1"]
    v_ok = csm.evaluate_sampling_verdict(
        cmdstan_summary=cs_sum,
        numenomics_summary=nm_good_sum,
        agreement=ag_good,
        parity={"status": "pass_exact"},
    )
    assert v_ok["passed"] is True
    assert v_ok["exit_code"] == csm.EXIT_OK

    # Biased posterior -> fails MC-error-aware gate with EXIT_AGREEMENT_FAIL
    ag_bad = csm.compute_posterior_agreement(bad_mean_num_3d, names, stan_3d, names)
    v_bad = csm.evaluate_sampling_verdict(
        cmdstan_summary=cs_sum,
        numenomics_summary=nm_bad_sum,
        agreement=ag_bad,
        parity={"status": "pass_exact"},
    )
    assert v_bad["passed"] is False
    assert v_bad["exit_code"] == csm.EXIT_AGREEMENT_FAIL
    assert any("mean_disagreement" in r for r in v_bad["reasons"])

    # Missing num_bench (unchecked parity) -> returns non-zero EXIT_UNAVAILABLE even when draws agree!
    v_unchecked = csm.evaluate_sampling_verdict(
        cmdstan_summary=cs_sum,
        numenomics_summary=nm_good_sum,
        agreement=ag_good,
        parity={"status": "num_bench_unavailable"},
    )
    assert v_unchecked["passed"] is False
    assert v_unchecked["exit_code"] == csm.EXIT_UNAVAILABLE

    # Divergences > 0 -> fails gate with EXIT_AGREEMENT_FAIL
    nm_div = {**nm_good_sum, "divergences": 3}
    v_div = csm.evaluate_sampling_verdict(
        cmdstan_summary=cs_sum,
        numenomics_summary=nm_div,
        agreement=ag_good,
        parity={"status": "pass_exact"},
    )
    assert v_div["passed"] is False
    assert v_div["exit_code"] == csm.EXIT_AGREEMENT_FAIL
    assert any("numenomics_divergences=3" in r for r in v_div["reasons"])


def test_blocker3_frozen_parameter_in_one_sampler_fails_and_sd_tol_capped() -> None:
    """Blocker 3: A parameter frozen at 0.0 in Numenomics while CmdStan samples N(0, 1)
    must NEVER be masked as a structural constant and must fail with EXIT_AGREEMENT_FAIL.
    Low ESS must also never inflate SD tolerance to accept a 100% SD error.
    """
    rng = np.random.default_rng(99)
    names = ["L.1.1", "a", "b"]
    # L.1.1 == 1.0 in BOTH samplers (true structural constant); a ~ N(0, 1) in BOTH;
    # b ~ N(0, 1) in CmdStan, but FROZEN at 0.0 in Numenomics!
    stan_3d = np.stack(
        [np.ones((4, 300)), rng.normal(0.0, 1.0, size=(4, 300)), rng.normal(0.0, 1.0, size=(4, 300))],
        axis=2,
    )
    num_3d = np.stack(
        [np.ones((4, 300)), rng.normal(0.0, 1.0, size=(4, 300)), np.zeros((4, 300))],
        axis=2,
    )

    cs_raw = csm.compute_sampler_diagnostics(stan_3d, compile_s=1.0, sampling_s=0.5, divergences=0, param_names=names)
    nm_raw = csm.compute_sampler_diagnostics(num_3d, compile_s=0.1, sampling_s=0.2, divergences=0, param_names=names)
    cs_rec, nm_rec, joint = csm.reconcile_head_to_head_diagnostics(
        stan_chains=stan_3d,
        stan_names=names,
        stan_summary=cs_raw,
        num_chains=num_3d,
        num_names=names,
        num_summary=nm_raw,
    )
    # Only L.1.1 is a joint structural constant; frozen `b` is NOT excluded!
    assert joint == ["L.1.1"]
    assert cs_rec["excluded_constant_params"] == ["L.1.1"]
    assert nm_rec["excluded_constant_params"] == ["L.1.1"]
    assert nm_rec["min_ess_bulk"] == 0.0
    assert nm_rec["rhat_status"] == "undefined_identical_constants"

    ag = csm.compute_posterior_agreement(num_3d, names, stan_3d, names)
    assert ag["structural_constant_params"] == ["L.1.1"]
    assert ag["frozen_in_one_sampler_params"] == ["b"]

    verdict = csm.evaluate_sampling_verdict(
        cmdstan_summary=cs_rec,
        numenomics_summary=nm_rec,
        agreement=ag,
        parity={"status": "pass_exact"},
    )
    assert verdict["passed"] is False
    assert verdict["exit_code"] == csm.EXIT_AGREEMENT_FAIL
    assert any("frozen_in_one_sampler:b" in r for r in verdict["reasons"])
    assert any("sd_disagreement:b" in r for r in verdict["reasons"])

    # Also test capped SD tolerance directly on a low-ESS non-frozen row with 100% SD error:
    fake_ag_low_ess = {
        "n_params": 1,
        "frozen_in_one_sampler_params": [],
        "degenerate_stan_sd_params": [],
        "per_param": [
            {
                "name": "x",
                "structural_constant": False,
                "mean_mcse_z": 0.1,
                "sd_rel_err": 1.0,
                "combined_sd_se": 0.71,  # 5 * 0.71 = 3.55 uncapped, but capped at 0.50!
            }
        ],
    }
    v_cap = csm.evaluate_sampling_verdict(
        cmdstan_summary=cs_rec,
        numenomics_summary={**cs_rec},
        agreement=fake_ag_low_ess,
        parity={"status": "pass_exact"},
    )
    assert v_cap["passed"] is False
    assert v_cap["exit_code"] == csm.EXIT_AGREEMENT_FAIL
    assert any("sd_disagreement:x(sd_rel=1.000>0.500)" in r for r in v_cap["reasons"])


def test_s2_cmdstan_version_reads_past_line_80(tmp_path: Path) -> None:
    """S2: CmdStan 2.40.0 places `CMDSTAN_VERSION := 2.40.0` around line 151."""
    cs_dir = tmp_path / "cmdstan-2.40.0"
    cs_dir.mkdir()
    lines = ["# header comment"] * 150 + ["CMDSTAN_VERSION := 2.40.0", "# footer"]
    (cs_dir / "makefile").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ver, _sha = cmdstan_version_and_sha(cs_dir)
    assert ver == "2.40.0"


# ---------------------------------------------------------------------------
# 5. B4 & S3 & S4: CmdStan fairness (prewarm, save_warmup=0, pinning, timeout) + constraining timer
# ---------------------------------------------------------------------------


def test_b4_s3_s4_cmdstan_fairness_and_constraining_timer_included(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stan_file = tmp_path / "fair.stan"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    fake_cmdstan = tmp_path / "cmdstan"
    fake_cmdstan.mkdir()

    recorded: dict[str, Any] = {}
    monkeypatch.setattr(csm, "discover_cmdstan_path", lambda p=None: fake_cmdstan)
    monkeypatch.setattr(csm, "tuned_tree", lambda stock: stock)
    monkeypatch.setattr(csm, "cmdstan_version_and_sha", lambda stock=None: ("2.40.0", "abc"))

    def fake_prewarm(tuned_root: Path, *, stan_threads: bool, threads: int, timeout: float) -> float:
        recorded["prewarm_called_before_baseline"] = "baseline_called" not in recorded
        recorded["prewarm_stan_threads"] = stan_threads
        return 0.25

    monkeypatch.setattr(csm, "_prewarm_cmdstan_toolchain", fake_prewarm)

    rng = np.random.default_rng(7)
    draws_3d = rng.normal(loc=[0.0, 1.0], scale=[1.0, 0.2], size=(4, 40, 2))

    def fake_baseline(**kw: Any) -> tuple[RunSubmission, CmdStanRunMetrics]:
        recorded["baseline_called"] = True
        recorded["save_warmup"] = kw["save_warmup"]
        recorded["cpu_affinity"] = kw["cpu_affinity"]
        recorded["timeout_seconds"] = kw["timeout_seconds"]
        proto = BaselineProtocolMetadata(
            adapter="cmdstan",
            access_contract="whitebox",
            timing_policy="cold",
            package_version="2.40.0",
            git_sha="abc",
            cpu_cores_pinned=2,
            hardware_profile="cpu-N",
            parent_clock_used=True,
        )
        return (
            RunSubmission(
                case_id="fair", method_id="cmdstan", run_id=0, wall_seconds=2.5, status="ok", draws=draws_3d.reshape(-1, 2)
            ),
            CmdStanRunMetrics(
                case_id="fair",
                compile_seconds=1.2,
                sample_seconds=0.8,
                total_seconds=2.5,
                n_chains=4,
                n_draws=160,
                divergences=0,
                protocol=proto,
                total_evals=None,
                sampling_leapfrog_evals=1000,
                evals_scope="sampling_only",
                warmup_seconds=0.3,
                sampling_seconds=0.5,
            ),
        )

    monkeypatch.setattr(csm, "run_cmdstan_baseline", fake_baseline)
    _, _, cs_diag = csm.run_cmdstan_head_to_head(
        stan_path=stan_file,
        data_path=None,
        param_names=["mu", "sigma"],
        chains=4,
        warmup=500,
        draws=40,
        seed=42,
        threads=2,
        timeout=90.0,
        cpus=[0, 2],
    )
    assert recorded["prewarm_called_before_baseline"] is True
    assert recorded["save_warmup"] is False
    assert recorded["cpu_affinity"] == [0, 2]
    assert recorded["timeout_seconds"] == 90.0
    assert cs_diag["toolchain_prewarm_s"] == pytest.approx(0.25)
    assert cs_diag["save_warmup"] is False
    assert cs_diag["pinned_cpus"] == [0, 2]
    assert cs_diag["sampling_evals"] == 1000
    assert cs_diag["total_evals"] is None

    # S4: verify `_run_stan_bench_fallback` stops `sampling_s` AFTER constraining draws AND uses exact `timeout`
    fake_sb = tmp_path / "stan_bench"
    fake_sb.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_so = tmp_path / "fair_model.so"
    fake_so.write_bytes(b"ELF")

    clock = [100.0]

    def fake_perf_counter() -> float:
        return clock[0]

    class _TimedBS(_FakeBSModel):
        def param_constrain(self, q: np.ndarray, *, include_tp: bool = False, include_gq: bool = False) -> np.ndarray:
            clock[0] += 0.001  # 160 draws * 0.001 = +0.16s constraining cost
            return super().param_constrain(q, include_tp=include_tp, include_gq=include_gq)

    seen_sb: dict[str, Any] = {}

    def fake_sb_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen_sb["timeout"] = kw["timeout"]
        clock[0] += 0.50  # 0.50s sampling time
        draws_out = Path(cmd[cmd.index("--draws-out") + 1])
        draws_out.write_text(json.dumps(draws_3d.tolist()), encoding="utf-8")
        return subprocess.CompletedProcess(
            cmd, 0, json.dumps({"coordinate_space": "unconstrained", "warmup_seconds": 0.2, "n_evals": 500}), ""
        )

    monkeypatch.setattr(csm.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(subprocess, "run", fake_sb_run)
    _, _, sb_diag = csm._run_stan_bench_fallback(
        stan_bench=fake_sb,
        stan_path=stan_file,
        data_path=None,
        real_so=fake_so,
        bs_model=_TimedBS(),
        bridgestan_compile_s=2.0,
        chains=4,
        draws=40,
        seed=42,
        threads=2,
        cpus=[0, 2],
        max_evals=10_000,
        timeout=90.0,
    )
    assert seen_sb["timeout"] == 90.0  # Identical timeout limit as CmdStan (NOT 2*timeout + 30)!
    assert sb_diag["sampling_s"] == pytest.approx(0.50 + 160 * 0.001, abs=1e-6)
    assert sb_diag["warmup_s"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 6. End-to-end CLI flow (fully mocked offline): fallback, report formatting & exit codes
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

    fake_bs_mod = types.ModuleType("bridgestan")
    fake_bs_mod.__version__ = "2.9.0-test"  # type: ignore[attr-defined]
    fake_bs_mod.StanModel = lambda so, data=None, warn=False: _FakeBSModel()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bridgestan", fake_bs_mod)
    monkeypatch.setattr(csm, "compile_real_model", lambda stan_p, bs_mod=None: fake_so)

    fake_cmdstan_dir = tmp_path / "cmdstan"
    fake_cmdstan_dir.mkdir()
    monkeypatch.setattr(csm, "discover_cmdstan_path", lambda p=None: fake_cmdstan_dir)
    monkeypatch.setattr(csm, "tuned_tree", lambda stock: stock)
    monkeypatch.setattr(csm, "cmdstan_version_and_sha", lambda stock=None: ("2.40.0", "deadbeef"))
    monkeypatch.setattr(csm, "_prewarm_cmdstan_toolchain", lambda *a, **kw: 0.1)

    rng = np.random.default_rng(77)
    stan_draws_3d = rng.normal(loc=[0.0, 1.0], scale=[1.0, 0.2], size=(4, 120, 2))
    stan_draws_3d[:, :, 1] = np.abs(stan_draws_3d[:, :, 1]) + 0.1

    def fake_run_cmdstan(**kw: Any) -> tuple[RunSubmission, CmdStanRunMetrics]:
        proto = BaselineProtocolMetadata(
            adapter="cmdstan",
            access_contract="whitebox",
            timing_policy="cold",
            package_version="2.40.0",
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

    num_unc = stan_draws_3d.copy()
    num_unc[:, :, 1] = np.log(num_unc[:, :, 1])
    num_unc += rng.normal(0.0, 0.01, size=num_unc.shape)

    def fake_subprocess_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        # Command may be wrapped with `taskset -c ... <exe>`
        exe = Path(cmd[3] if Path(cmd[0]).name == "taskset" else cmd[0]).name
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
                        "warmup_seconds": 0.15,
                        "n_divergences": 0,
                        "n_evals": 4200,
                    }
                ),
                "",
            )
        raise AssertionError(f"unexpected subprocess command: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    # 1. `--parity-only` exits EXIT_UNSUPPORTED_PARITY_ONLY (3)
    rc_po = csm.main(
        ["--stan", str(stan_file), "--data", str(data_file), "--num-bench", str(fake_nb), "--parity-only"]
    )
    out_po = capsys.readouterr().out
    assert rc_po == csm.EXIT_UNSUPPORTED_PARITY_ONLY
    assert "StanImportError::Unsupported" in out_po

    # 2. Full head-to-head run falls back to `stan_bench`, checks agreement verdict, and exits 0
    monkeypatch.setattr(csm, "DEFAULT_WORKER_CANDIDATES", ())
    monkeypatch.delenv("NUMENOMICS_WORKER", raising=False)
    real_which = csm.shutil.which
    monkeypatch.setattr(csm.shutil, "which", lambda name: None if name == "numenomics-worker" else real_which(name))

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
    assert "make_local=[" in out_full
    assert "PRECOMPILED_HEADERS=false" in out_full
    assert "save_warmup=0" in out_full
    assert "sampling_s` includes warmup" in out_full
    assert "`warmup_s`" in out_full
    assert "`sampling_evals` (post-warmup)" in out_full
    assert "— (save_warmup=0)" in out_full
    assert "Overall Verdict:** **`PASS`**" in out_full

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["sampling"]["verdict"]["passed"] is True
    assert doc["sampling"]["verdict"]["exit_code"] == csm.EXIT_OK
    assert doc["sampling"]["cmdstan"]["version"] == "2.40.0"
    assert doc["sampling"]["numenomics"]["warmup_s"] == pytest.approx(0.15)


def test_end_to_end_missing_num_bench_exits_nonzero_in_full_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """B2: Full mode returns non-zero EXIT_UNAVAILABLE when `num_bench` is missing (parity unchecked)."""
    stan_file = tmp_path / "m.stan"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    fake_sb = tmp_path / "stan_bench"
    fake_sb.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_so = tmp_path / "m_model.so"
    fake_so.write_bytes(b"ELF")

    fake_bs_mod = types.ModuleType("bridgestan")
    fake_bs_mod.__version__ = "2.9.0-test"  # type: ignore[attr-defined]
    fake_bs_mod.StanModel = lambda so, data=None, warn=False: _FakeBSModel()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bridgestan", fake_bs_mod)
    monkeypatch.setattr(csm, "compile_real_model", lambda stan_p, bs_mod=None: fake_so)

    fake_cmdstan_dir = tmp_path / "cmdstan"
    fake_cmdstan_dir.mkdir()
    monkeypatch.setattr(csm, "discover_cmdstan_path", lambda p=None: fake_cmdstan_dir)
    monkeypatch.setattr(csm, "tuned_tree", lambda stock: stock)
    monkeypatch.setattr(csm, "cmdstan_version_and_sha", lambda stock=None: ("2.40.0", "abc"))
    monkeypatch.setattr(csm, "_prewarm_cmdstan_toolchain", lambda *a, **kw: 0.05)

    rng = np.random.default_rng(11)
    draws_3d = rng.normal(loc=[0.0, 1.0], scale=[1.0, 0.2], size=(4, 120, 2))
    draws_3d[:, :, 1] = np.abs(draws_3d[:, :, 1]) + 0.1
    monkeypatch.setattr(
        csm,
        "run_cmdstan_head_to_head",
        lambda **kw: (
            draws_3d,
            ["mu", "sigma"],
            csm.compute_sampler_diagnostics(draws_3d, compile_s=1.0, sampling_s=0.5, divergences=0, param_names=["mu", "sigma"]),
        ),
    )
    monkeypatch.setattr(
        csm,
        "run_numenomics_head_to_head",
        lambda **kw: (
            draws_3d,
            ["mu", "sigma"],
            {
                **csm.compute_sampler_diagnostics(draws_3d, compile_s=1.0, sampling_s=0.4, divergences=0, param_names=["mu", "sigma"]),
                "backend": "stan_bench_bridgestan_fallback",
            },
        ),
    )
    monkeypatch.setattr(csm, "DEFAULT_NUM_BENCH_CANDIDATES", ())
    monkeypatch.delenv("NUMENOMICS_NUM_BENCH", raising=False)
    real_which = csm.shutil.which
    monkeypatch.setattr(csm.shutil, "which", lambda name: None if name == "num_bench" else real_which(name))

    rc = csm.main(["--stan", str(stan_file), "--stan-bench", str(fake_sb)])
    out = capsys.readouterr().out
    assert rc == csm.EXIT_UNAVAILABLE
    assert "num_bench_unavailable" in out
    assert "Overall Verdict:** **`FAIL`**" in out


def test_native_worker_receives_symmetric_subprocess_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Should-fix: native worker receives the exact same subprocess timeout as CmdStan."""
    stan_file = tmp_path / "sym.stan"
    stan_file.write_text("parameters { real mu; real<lower=0> sigma; } model {}\n", encoding="utf-8")
    fake_worker = tmp_path / "numenomics-worker"
    fake_worker.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_so = tmp_path / "sym_model.so"
    fake_so.write_bytes(b"ELF")

    seen: dict[str, Any] = {}
    rng = np.random.default_rng(5)
    draws_3d = rng.normal(size=(4, 40, 2))

    def fake_native(**kw: Any) -> dict[str, Any]:
        seen["subprocess_timeout"] = kw["subprocess_timeout"]
        return {
            "status": "ok",
            "draws": draws_3d,
            "trace_names": ["mu", "sigma"],
            "compile_seconds": 0.01,
            "wall_seconds": 0.11,
            "warmup_seconds": 0.04,
            "evals": 2000,
            "sampling_evals": 1200,
            "diagnostics": {"n_divergent": 0, "kernel": "AdaptiveWalnuts"},
        }

    monkeypatch.setattr(csm, "run_numenomics_native", fake_native)
    _, _, summ = csm.run_numenomics_head_to_head(
        stan_path=stan_file,
        data_path=None,
        real_so=fake_so,
        bs_model=_FakeBSModel(),
        bridgestan_compile_s=2.0,
        use_native_stan_import=True,
        rebase_1based=[],
        worker_binary=fake_worker,
        stan_bench=None,
        chains=4,
        draws=40,
        seed=42,
        threads=2,
        cpus=[0, 1],
        max_evals=100_000,
        timeout=75.0,
    )
    assert seen["subprocess_timeout"] == 75.0
    assert summ["sampling_evals"] == 1200
    assert summ["total_evals"] == 2000
