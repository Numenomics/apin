"""Air-gapped verification split: policy lint, scrubbed runner, host-side sealed scoring."""

from __future__ import annotations

import argparse
import importlib.util
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from apin_eval.frontier_stan import _canonical_target, materialize_salted_frontier_bundle
from harness import verify_driver as vd
from harness import verify_policy as vp
from harness import verify_runner as vr

ROOT = Path(__file__).resolve().parent.parent
SALTS = {"APIN_COMMUNITY_SALT": "community-salt-for-tests-0001", "APIN_SEALED_HOLDOUT_SALT": "crown-salt-for-tests-00000002"}

IS_SUB = """
import numpy as np

def approximate(oracle, budget, rng):
    z = rng.standard_normal((budget.max_draws, oracle.dim)) * 2.0
    lq = -0.5 * np.sum((z / 2.0) ** 2, axis=1)
    return z, np.array([oracle.log_density(r) for r in z]) - lq
"""
ABSTAIN_SUB = """
def approximate(oracle, budget, rng):
    return {"abstain": True, "reason": "cannot certify", "diagnostics": {"probes": 3}}
"""
GREEDY_SUB = """
import numpy as np

def approximate(oracle, budget, rng):
    for _ in range(budget.max_evaluations + 1):
        oracle.log_density(np.zeros(oracle.dim))
"""
LEAK_SUB = """
import os

def approximate(oracle, budget, rng):
    raise RuntimeError(sorted(k for k in os.environ if 'SALT' in k or 'TOKEN' in k))
"""


# ---- policy ---------------------------------------------------------------------------------


def test_lint_flags_drive_userdata_and_secret_names() -> None:
    src = "from google.colab import drive\ndrive.mount('/content/d')\nx = os.environ['APIN_SEALED_HOLDOUT_SALT']\nfrom google.colab import userdata\ny = 'GOOGLE_API_KEY'\nok = 1\n"
    rules = {f.rule for f in vp.lint_notebook_source(src)}
    assert rules == {"drive.mount", "APIN_", "colab.userdata", "GOOGLE_"}
    assert vp.lint_notebook_source("import numpy as np\nfrom apin_eval import x\n") == []
    with pytest.raises(vp.PolicyViolation):
        vp.require_clean_source(src)
    nb = {"cells": [{"cell_type": "markdown", "source": "APIN_ ok in prose"}, {"cell_type": "code", "source": ["import os\n", "os.environ['APIN_X']"]}]}
    assert [f.rule for f in vp.lint_ipynb(nb)] == ["APIN_"]


def test_scrubbed_env_and_assert() -> None:
    base = {"PATH": "/bin", "HOME": "/h", "APIN_FLYWHEEL_TOKEN": "t", "GOOGLE_X": "g", "MY_SECRET": "s", "AWS_KEY": "a", "FOO": "bar"}
    env = vp.scrubbed_env(base, threads=2)
    assert env["PATH"] == "/bin" and env["OMP_NUM_THREADS"] == "2" and "FOO" not in env
    vp.assert_env_scrubbed(env)
    with pytest.raises(vp.PolicyViolation, match="APIN_FLYWHEEL_TOKEN"):
        vp.assert_env_scrubbed(base)


def test_tier_salts_are_separate_and_long() -> None:
    assert vp.resolve_tier_salt("crown", SALTS) == SALTS["APIN_SEALED_HOLDOUT_SALT"]
    with pytest.raises(vp.PolicyViolation, match="differ"):
        vp.resolve_tier_salt("crown", {"APIN_SEALED_HOLDOUT_SALT": "same-salt-0000000001", "APIN_COMMUNITY_SALT": "same-salt-0000000001"})
    with pytest.raises(vp.PolicyViolation, match="16 bytes"):
        vp.resolve_tier_salt("community", {"APIN_COMMUNITY_SALT": "short"})
    with pytest.raises(ValueError):
        vp.salt_env_for_tier("gold")
    a = vd.referee_secret_for(SALTS["APIN_COMMUNITY_SALT"], "community").seed_id
    b = vd.referee_secret_for(SALTS["APIN_COMMUNITY_SALT"], "crown").seed_id
    assert a != b


# ---- runner ---------------------------------------------------------------------------------


@pytest.fixture()
def bundle(tmp_path: Path) -> Path:
    return materialize_salted_frontier_bundle("exact_bimodal_2d", SALTS["APIN_COMMUNITY_SALT"], 0, tmp_path / "bundle").out_dir


def _sub(tmp_path: Path, src: str, name: str = "sub.py") -> Path:
    p = tmp_path / name
    p.write_text(src)
    return p


def test_runner_writes_draws_and_manifest(tmp_path: Path, bundle: Path) -> None:
    man = vr.run_bundle(bundle, _sub(tmp_path, IS_SUB), tmp_path / "out", case_id="exact_bimodal_2d", budget=vr.RunnerBudget(200, 1000, 30.0), seed=3, env={})
    assert man["status"] == "ok" and (man["n_chains"], man["draws_per_chain"], man["dim"]) == (1, 200, 2)
    assert man["oracle_counts"]["n_density"] == 200 and man["has_log_weights"]
    m2, draws, lw = vr.read_run(tmp_path / "out")
    assert draws.shape == (1, 200, 2) and lw.shape == (200,) and m2 == man
    blob = (tmp_path / "out" / "manifest.json").read_text()
    assert SALTS["APIN_COMMUNITY_SALT"] not in blob and "salt" not in json.loads(blob)


def test_runner_abstain_budget_and_env_refusal(tmp_path: Path, bundle: Path) -> None:
    b = vr.RunnerBudget(50, 20, 30.0)
    man = vr.run_bundle(bundle, _sub(tmp_path, ABSTAIN_SUB, "a.py"), tmp_path / "a", case_id="exact_bimodal_2d", budget=b, seed=0, env={})
    assert man["status"] == "abstain" and man["abstain_reason"] == "cannot certify" and man["diagnostics"] == {"probes": 3}
    man = vr.run_bundle(bundle, _sub(tmp_path, GREEDY_SUB, "g.py"), tmp_path / "g", case_id="exact_bimodal_2d", budget=b, seed=0, env={})
    assert man["status"] == "invalid" and "budget_exceeded" in man["error"]
    with pytest.raises(vp.PolicyViolation):
        vr.run_bundle(bundle, _sub(tmp_path, IS_SUB), tmp_path / "x", case_id="exact_bimodal_2d", budget=b, seed=0, env={"APIN_COMMUNITY_SALT": "x"})


def test_scrubbed_subprocess_hides_host_secrets(tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in SALTS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN", "apfw_should_not_leak")
    man = vd.run_local_scrubbed(bundle, _sub(tmp_path, LEAK_SUB, "leak.py"), tmp_path / "leak", case_id="exact_bimodal_2d", seed=0, n_draws=10, max_evals=10, max_seconds=10.0)
    assert man["status"] == "crash" and man["error"].endswith("[]")


# ---- driver ---------------------------------------------------------------------------------


def _write_run(
    out: Path,
    draws: np.ndarray,
    bundle: Path,
    seed: int,
    status: str = "ok",
    *,
    diagnostics: dict[str, Any] | None = None,
) -> None:
    out.mkdir(parents=True)
    (out / "draws.bin").write_bytes(np.ascontiguousarray(draws, dtype="<f8").tobytes())
    c, n, d = draws.shape
    man: dict[str, Any] = {
        "bundle_sha256": vr.bundle_digest(bundle),
        "seed": seed,
        "status": status,
        "n_chains": c,
        "draws_per_chain": n,
        "dim": d,
        "has_log_weights": False,
        "wall_seconds": 0.1,
        "oracle_counts": {},
        "abstain_reason": None,
        "error": None,
    }
    if diagnostics is not None:
        man["diagnostics"] = diagnostics
    (out / "manifest.json").write_text(json.dumps(man))


def test_score_runs_exact_ok_and_fake_silent_fail(tmp_path: Path) -> None:
    blocks = [vd.VerifyBlock("exact_bimodal_2d", 5, (1, 2, 3))]
    receipts = vd.prepare_bundles("crown", blocks, tmp_path / "bundles", env=SALTS)
    rec = receipts["exact_bimodal_2d__b5"]
    t = _canonical_target("exact_bimodal_2d")
    dirs: dict[str, list[Path]] = {"exact_bimodal_2d__b5": []}
    bad_dirs: dict[str, list[Path]] = {"exact_bimodal_2d__b5": []}
    for s in (1, 2, 3):
        u = t.sample_exact(np.random.default_rng(100 + s), 400)
        z = np.linalg.solve(rec.A, (u - rec.b).T).T
        _write_run(tmp_path / "ok" / str(s), z[None], rec.out_dir, s)
        dirs["exact_bimodal_2d__b5"].append(tmp_path / "ok" / str(s))
        one_mode = t.sample_single_mode(np.random.default_rng(200 + s), 400, 0)
        zb = np.linalg.solve(rec.A, (np.asarray(one_mode)[:400] - rec.b).T).T
        # Multi-chain single-mode collapse with 0 divergences -> affirmative clean diagnostics -> silent_fail.
        _write_run(
            tmp_path / "bad" / str(s),
            zb.reshape(4, 100, 2),
            rec.out_dir,
            s,
            diagnostics={"divergences": 0},
        )
        bad_dirs["exact_bimodal_2d__b5"].append(tmp_path / "bad" / str(s))
    rep = vd.score_runs("crown", receipts, dirs, n_draws=400, env=SALTS, n_null=100)
    blk = rep["blocks"]["exact_bimodal_2d__b5"]
    assert rep["reliability"] == "ok" and all(r["verdict"]["status"] == "ok" for r in blk["runs"])
    assert blk["bias_ess"]["bias_ess"] > 40
    text = json.dumps(rep, default=str)
    for salt in SALTS.values():
        assert salt not in text
    bad = vd.score_runs("crown", receipts, bad_dirs, n_draws=400, env=SALTS, n_null=100)
    assert bad["reliability"] == "silent_fail"


def test_verify_remote_dry_run_payload_is_salt_free(tmp_path: Path) -> None:
    sub = _sub(tmp_path, IS_SUB)
    plan = vd.verify_remote_colab(sub, session="opus2-test-session", tier="crown", case_ids=("exact_bimodal_2d",), n_reps=1, n_draws=100, env=SALTS, work_dir=tmp_path / "w", dry_run=True)
    assert plan["commands"][-1][-3:] == ["stop", "-s", "opus2-test-session"]
    assert all("--all" not in c for c in plan["commands"])
    with tarfile.open(tmp_path / "w" / "payload.tgz") as tf:
        names = tf.getnames()
        assert "submission.py" in names and any(n.endswith("data.json") for n in names)
        for m in tf.getmembers():
            if m.isfile():
                blob = tf.extractfile(m).read()  # type: ignore[union-attr]
                assert SALTS["APIN_SEALED_HOLDOUT_SALT"].encode() not in blob
    assert vp.lint_notebook_source((tmp_path / "w" / "kernel.py").read_text()) == []


def test_colab_verify_worker_air_gapped_refuses_secrets(tmp_path: Path, bundle: Path) -> None:
    spec = importlib.util.spec_from_file_location("cvw_air", ROOT / "scripts" / "colab_verify_worker.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([{"bundle": "bundle", "out": "r/seed1", "case_id": "exact_bimodal_2d", "seed": 1, "n_draws": 50, "max_evals": 100, "max_seconds": 10}]))
    args = argparse.Namespace(jobs=jobs, bundle_root=bundle.parent, submission=_sub(tmp_path, IS_SUB), out=tmp_path / "o", backend="mirror", url=None, token=None)
    assert mod.run_air_gapped(args, env={"APIN_FLYWHEEL_TOKEN": "x"}) == 3
    assert mod.run_air_gapped(args, env={"PATH": "/bin"}) == 0
    man, draws, _ = vr.read_run(tmp_path / "o" / "r" / "seed1")
    assert man["status"] == "ok" and draws.shape == (1, 50, 2)


def test_sandbox_mode_is_validated_and_recorded(tmp_path: Path, bundle: Path) -> None:
    b = vr.RunnerBudget(20, 100, 10.0)
    with pytest.raises(ValueError, match="sandbox"):
        vr.run_bundle(bundle, _sub(tmp_path, IS_SUB), tmp_path / "s", case_id="exact_bimodal_2d", budget=b, seed=0, env={}, sandbox="none")
    man = vr.run_bundle(bundle, _sub(tmp_path, IS_SUB), tmp_path / "s", case_id="exact_bimodal_2d", budget=b, seed=0, env={}, sandbox="process")
    assert man["sandbox"] == "in-process"  # mirror backend never spawns a broker worker


def test_remote_broker_source_builds_broker_and_passes_lint() -> None:
    jobs = [{"bundle": "bundles/x", "out": "x/seed1", "case_id": "exact_bimodal_2d", "seed": 1, "n_draws": 10, "max_evals": 10, "max_seconds": 1.0}]
    src = vd.remote_runner_source(jobs, backend="broker", sandbox="process")
    assert "cargo" in src and "'apin-broker'" in src and "'--sandbox', 'process'" in src
    assert vp.lint_notebook_source(src) == []
    compile(src, "<kernel>", "exec")
    mirror = vd.remote_runner_source(jobs, backend="mirror")
    assert "cargo" not in mirror and "bridgestan" not in mirror
    compile(mirror, "<kernel>", "exec")
