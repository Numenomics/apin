"""Offline unit tests for external private holdout pack loader, 4-point provenance contract, and zero-leak guard."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apin_eval import eval_orchestrator as co
from apin_eval.private_pack import (
    LOGZ_MANIFEST_SCHEMA,
    PACK_MANIFEST_SCHEMA,
    PRIMARY_PRIVATE_SPLIT,
    PRIVATE_PACK_ENV_VAR,
    SALTED_PRIVATE_SPLIT,
    NormalizationProvenance,
    PrivatePackError,
    assert_no_private_split_pooling,
    load_logz_manifest,
    load_private_pack,
    resolve_pack_dir,
    sha256_file,
)
from apin_eval.provenance import (
    EVAL_LEDGER_RELPATH,
    RAW_SHARD_CHECKSUMS_FILENAME,
    ProvenanceError,
    append_eval_ledger,
    build_release_provenance_receipt,
    compute_raw_shard_checksums,
    read_eval_ledger,
    validate_release_batch,
    verify_raw_shard_checksums,
)
from harness import cli

ROOT = Path(__file__).resolve().parent.parent


def _load_integrity_mod():
    spec = importlib.util.spec_from_file_location("_check_repo_integrity", ROOT / "scripts" / "check_repo_integrity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_reference_npz(path: Path, *, dim: int = 3, n_chains: int = 8, n_draws: int = 128, seed: int = 7) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    chains = rng.normal(loc=0.2, scale=0.9, size=(n_chains, n_draws, dim)).astype(np.float64)
    param_names = np.array([f"theta.{i}" for i in range(dim)])
    np.savez(path, chains=chains, param_names=param_names)
    return sha256_file(path)


def _make_logz_models(pack_dir: Path, *, n_grade_a: int = 5, n_grade_b: int = 5) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for i in range(n_grade_a):
        models.append(
            {
                "target_id": f"priv_test_logz_a_{i}",
                "dim": 3 + i,
                "reference_grade": "A",
                "normalization_provenance": NormalizationProvenance.EXACT_ANALYTICAL.value,
                "propto": False,
                "jacobian": True,
                "c_trunc_nats": 0.0,
                "c_trunc_count": 0,
                "true_log_z": -1.25 - 0.5 * i,
                "reference_mcse": 0.0,
                "description": f"Synthetic Grade-A analytical model {i}",
            }
        )
    provs = [
        NormalizationProvenance.PROPER_PRIOR_UNTRUNCATED.value,
        NormalizationProvenance.EXPLICIT_TRUNCATION_CORRECTED.value,
        NormalizationProvenance.CROSS_ALGORITHM_CONSENSUS.value,
    ]
    for j in range(n_grade_b):
        lz_a = -4.0 - 0.3 * j
        lz_b = lz_a + 0.015
        mcse_a = 0.02
        mcse_b = 0.025
        inv_a = 1.0 / (mcse_a * mcse_a)
        inv_b = 1.0 / (mcse_b * mcse_b)
        pooled = (inv_a * lz_a + inv_b * lz_b) / (inv_a + inv_b)
        pooled_mcse = float((1.0 / (inv_a + inv_b)) ** 0.5)
        models.append(
            {
                "target_id": f"priv_test_logz_b_{j}",
                "dim": 4 + j,
                "reference_grade": "B",
                "normalization_provenance": provs[j % len(provs)],
                "propto": False,
                "jacobian": True,
                "c_trunc_nats": 0.0,
                "c_trunc_count": 0,
                "true_log_z": pooled,
                "reference_mcse": pooled_mcse,
                "consensus": {
                    "method_a": "tempered_smc",
                    "log_z_a": lz_a,
                    "mcse_a": mcse_a,
                    "method_b": "defensive_is_bridge",
                    "log_z_b": lz_b,
                    "mcse_b": mcse_b,
                    "z_crit": 3.0,
                },
                "description": f"Synthetic Grade-B cross-algorithm consensus model {j}",
            }
        )
    return models


def _build_synthetic_pack(
    pack_dir: Path,
    *,
    include_salted: bool = True,
    include_logz: bool = True,
) -> dict[str, Any]:
    """Create a complete, valid synthetic private holdout pack in ``pack_dir``."""
    (pack_dir / "models").mkdir(parents=True, exist_ok=True)
    (pack_dir / "num").mkdir(parents=True, exist_ok=True)
    (pack_dir / "data").mkdir(parents=True, exist_ok=True)
    (pack_dir / "reference").mkdir(parents=True, exist_ok=True)

    primary_targets: list[dict[str, Any]] = []
    for idx, slug in enumerate(("priv_test_alpha", "priv_test_beta")):
        stan_rel = f"models/{slug}.stan"
        num_rel = f"num/{slug}.num"
        data_rel = f"data/{slug}.json"
        npz_rel = f"reference/{slug}.npz"
        (pack_dir / stan_rel).write_text(
            "data { int<lower=1> D; } parameters { vector[D] theta; } model { theta ~ std_normal(); }\n",
            encoding="utf-8",
        )
        (pack_dir / num_rel).write_text("model { param theta[3]; theta ~ normal(0, 1); }\n", encoding="utf-8")
        (pack_dir / data_rel).write_text(json.dumps({"D": 3}), encoding="utf-8")
        npz_sha = _write_reference_npz(pack_dir / npz_rel, dim=3, seed=100 + idx)
        primary_targets.append(
            {
                "target_id": slug,
                "family_key": f"priv_test_family_{idx}",
                "split": PRIMARY_PRIVATE_SPLIT,
                "reference_grade": "B",
                "dim": 3,
                "stan": stan_rel,
                "num": num_rel,
                "data": data_rel,
                "reference_npz": npz_rel,
                "reference_npz_sha256": npz_sha,
                "param_names": ["theta.0", "theta.1", "theta.2"],
                "grade_note": "synthetic Grade-B split-half pool",
            }
        )

    salted_targets: list[dict[str, Any]] = []
    if include_salted:
        slug = "priv_test_alpha_bb_salted"
        stan_rel = f"models/{slug}.stan"
        data_rel = f"data/{slug}.json"
        npz_rel = f"reference/{slug}.npz"
        (pack_dir / stan_rel).write_text(
            "data { int<lower=1> D; } parameters { vector[D] z; } model { z ~ std_normal(); }\n",
            encoding="utf-8",
        )
        (pack_dir / data_rel).write_text(json.dumps({"D": 3}), encoding="utf-8")
        npz_sha = _write_reference_npz(pack_dir / npz_rel, dim=3, seed=200)
        salted_targets.append(
            {
                "target_id": slug,
                "family_key": "priv_test_family_salted_0",
                "split": SALTED_PRIVATE_SPLIT,
                "reference_grade": "B",
                "dim": 3,
                "stan": stan_rel,
                "data": data_rel,
                "reference_npz": npz_rel,
                "reference_npz_sha256": npz_sha,
                "param_names": ["theta.0", "theta.1", "theta.2"],
            }
        )

    manifest: dict[str, Any] = {
        "schema": PACK_MANIFEST_SCHEMA,
        "pack_id": "private_holdout_v09_test",
        "pack_version": "0.9.0-test",
        "primary_split": PRIMARY_PRIVATE_SPLIT,
        "targets": primary_targets,
    }
    if include_salted:
        manifest["salted_split"] = SALTED_PRIVATE_SPLIT
        manifest["salted_targets"] = salted_targets

    if include_logz:
        logz_doc = {
            "schema": LOGZ_MANIFEST_SCHEMA,
            "models": _make_logz_models(pack_dir, n_grade_a=5, n_grade_b=5),
        }
        (pack_dir / "logz_manifest.json").write_text(json.dumps(logz_doc, indent=2) + "\n", encoding="utf-8")
        manifest["logz_manifest"] = "logz_manifest.json"

    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _make_shard_doc(
    *,
    shard: int,
    release_batch_id: str,
    git_sha: str,
    started_at: datetime,
    completed_at: datetime,
    methods: tuple[str, ...] = ("numenomics", "nutpie"),
    case_id: str = "priv_test_alpha",
    seed: int = 0,
    drift: float = 0.02,
    quarantined: bool = False,
    plan_id: str = "plan_test_0001",
    worker_sha256: str = "a" * 64,
) -> dict[str, Any]:
    rows = [
        {
            "cell_id": f"b{seed:04d}-m{mi}",
            "block": seed,
            "case_id": case_id,
            "seed": seed,
            "method": m,
            "order": mi,
            "status": "ok",
            "wall_seconds": 0.25,
            "evals": 1000,
        }
        for mi, m in enumerate(methods)
    ]
    return {
        "schema": "apin.shard_result.v1",
        "plan_id": plan_id,
        "shard": shard,
        "release_batch_id": release_batch_id,
        "calibration": {"before_s": 0.05, "after_s": 0.05 * (1.0 + drift), "drift": drift, "limit": 0.05},
        "quarantined": quarantined,
        "provenance": {
            "release_batch_id": release_batch_id,
            "numenomics_git_sha": git_sha,
            "worker_sha256": worker_sha256,
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 1. Opt-in external private pack loader + manifest validation
# ---------------------------------------------------------------------------


def test_private_pack_is_strictly_opt_in_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PRIVATE_PACK_ENV_VAR, raising=False)
    assert resolve_pack_dir(None) is None
    assert load_private_pack(None) is None
    # Public planning stays 100% unchanged with zero dependency on private repo.
    pub_plan = co.make_plan(("exact_bimodal_2d",), ["nutpie", "pathfinder"], n_seeds=2)
    assert pub_plan["split"] == "dev"
    assert "private_pack" not in pub_plan
    # Requesting a private split without --pack-dir / env fails closed.
    with pytest.raises(PrivatePackError, match="neither --pack-dir nor APIN_PRIVATE_HOLDOUT_DIR"):
        co.make_plan((), ["nutpie"], split=PRIMARY_PRIVATE_SPLIT)


def test_valid_pack_load_via_arg_and_env_plus_logz_stratification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack_dir = tmp_path / "pack"
    _build_synthetic_pack(pack_dir, include_salted=True, include_logz=True)

    # Load via explicit pack_dir.
    monkeypatch.delenv(PRIVATE_PACK_ENV_VAR, raising=False)
    pack = load_private_pack(pack_dir)
    assert pack is not None
    assert pack.pack_id == "private_holdout_v09_test"
    assert pack.primary_split == PRIMARY_PRIVATE_SPLIT
    assert pack.salted_split == SALTED_PRIVATE_SPLIT
    assert [t.target_id for t in pack.primary_targets] == ["priv_test_alpha", "priv_test_beta"]
    assert all(t.num_path is not None and t.num_path.is_file() and not t.salted for t in pack.primary_targets)
    assert [t.target_id for t in pack.salted_targets] == ["priv_test_alpha_bb_salted"]
    assert pack.salted_targets[0].salted is True
    assert pack.salted_targets[0].num_path is None

    # Load Grade-B reference pool & verify immutable chains.
    ref_target = pack.get_target("priv_test_alpha").load_reference_target()
    assert ref_target.chains.shape == (8, 128, 3)
    assert ref_target.chains.flags.writeable is False

    # 10-model logz_manifest Grade-A / Grade-B & NormalizationProvenance stratification.
    assert pack.logz_manifest is not None
    assert len(pack.logz_manifest.models) == 10
    by_grade = pack.logz_manifest.stratify_by_grade()
    assert len(by_grade["A"]) == 5 and len(by_grade["B"]) == 5
    by_prov = pack.logz_manifest.stratify_by_provenance()
    assert len(by_prov[NormalizationProvenance.EXACT_ANALYTICAL]) == 5
    assert (
        len(by_prov[NormalizationProvenance.PROPER_PRIOR_UNTRUNCATED])
        + len(by_prov[NormalizationProvenance.EXPLICIT_TRUNCATION_CORRECTED])
        + len(by_prov[NormalizationProvenance.CROSS_ALGORITHM_CONSENSUS])
        == 5
    )

    # Load via APIN_PRIVATE_HOLDOUT_DIR environment variable.
    monkeypatch.setenv(PRIVATE_PACK_ENV_VAR, str(pack_dir))
    env_pack = load_private_pack()
    assert env_pack is not None and env_pack.manifest_sha256 == pack.manifest_sha256

    # CLI `apin private-pack validate --json` succeeds via env var and explicit --pack-dir.
    assert cli.main(["private-pack", "validate", "--json"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["pack_id"] == "private_holdout_v09_test"
    assert cli_out["n_primary_targets"] == 2
    assert cli_out["n_salted_targets"] == 1
    assert cli_out["logz"]["n_models"] == 10

    # Primary and salted splits can NEVER be pooled.
    with pytest.raises(PrivatePackError, match="refusing to pool"):
        pack.resolve_cases(["priv_test_alpha", "priv_test_alpha_bb_salted"], split=None)
    with pytest.raises(PrivatePackError, match="refusing to pool"):
        pack.resolve_cases(["priv_test_alpha_bb_salted"], split=PRIMARY_PRIVATE_SPLIT)
    with pytest.raises(PrivatePackError, match="refusing to pool"):
        assert_no_private_split_pooling([PRIMARY_PRIVATE_SPLIT, SALTED_PRIVATE_SPLIT])


def test_pack_rejects_public_id_and_family_collision(tmp_path: Path) -> None:
    pack_dir = tmp_path / "pack_collide_id"
    manifest = _build_synthetic_pack(pack_dir, include_salted=False, include_logz=False)
    # Colliding target_id (both raw public ID and priv_<public_id>).
    manifest["targets"][0]["target_id"] = "eight_schools_noncentered"
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="private target_id must match"):
        load_private_pack(pack_dir)

    manifest["targets"][0]["target_id"] = "priv_" + "eight_schools_noncentered"
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="collides with public apin_eval/split_registry.json"):
        load_private_pack(pack_dir)

    # Colliding family_key with public split_registry.json.
    manifest["targets"][0]["target_id"] = "priv_test_alpha"
    manifest["targets"][0]["family_key"] = "eight_schools"
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="family_key.*collides with public"):
        load_private_pack(pack_dir)


def test_pack_rejects_sha256_mismatch_and_path_traversal(tmp_path: Path) -> None:
    pack_dir = tmp_path / "pack_bad_sha"
    manifest = _build_synthetic_pack(pack_dir, include_salted=False, include_logz=False)
    manifest["targets"][0]["reference_npz_sha256"] = "0" * 64
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="SHA-256 mismatch"):
        load_private_pack(pack_dir)

    # Valid load followed by post-load tampering of .npz is also caught on load_reference_target().
    pack_dir2 = tmp_path / "pack_tamper_after_load"
    _build_synthetic_pack(pack_dir2, include_salted=False, include_logz=False)
    pack = load_private_pack(pack_dir2)
    assert pack is not None
    _write_reference_npz(pack_dir2 / "reference" / "priv_test_alpha.npz", dim=3, seed=999)
    with pytest.raises(PrivatePackError, match="SHA-256 mismatch"):
        pack.get_target("priv_test_alpha").load_reference_target()

    # Path traversal outside pack_dir fails closed.
    outside = tmp_path / "outside.stan"
    outside.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")
    pack_dir3 = tmp_path / "pack_escape"
    m3 = _build_synthetic_pack(pack_dir3, include_salted=False, include_logz=False)
    m3["targets"][0]["stan"] = "../outside.stan"
    (pack_dir3 / "pack_manifest.json").write_text(json.dumps(m3), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="path traversal"):
        load_private_pack(pack_dir3)


def test_logz_manifest_rejects_nonzero_c_trunc_and_bad_consensus(tmp_path: Path) -> None:
    pack_dir = tmp_path / "pack_logz"
    _build_synthetic_pack(pack_dir, include_salted=False, include_logz=True)
    logz_path = pack_dir / "logz_manifest.json"
    doc = json.loads(logz_path.read_text(encoding="utf-8"))

    # Nonzero c_trunc_nats fails closed.
    bad_trunc = json.loads(json.dumps(doc))
    bad_trunc["models"][0]["c_trunc_nats"] = 0.693147
    logz_path.write_text(json.dumps(bad_trunc), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="c_trunc_nats must be 0.0"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)

    # Same-algorithm "consensus" fails closed.
    bad_same = json.loads(json.dumps(doc))
    bad_same["models"][5]["consensus"]["method_b"] = bad_same["models"][5]["consensus"]["method_a"]
    logz_path.write_text(json.dumps(bad_same), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="two distinct independent algorithms"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)

    # Disagreed cross-algorithm consensus fails closed.
    bad_disagree = json.loads(json.dumps(doc))
    bad_disagree["models"][5]["consensus"]["log_z_b"] = bad_disagree["models"][5]["consensus"]["log_z_a"] + 5.0
    logz_path.write_text(json.dumps(bad_disagree), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="consensus disagreed"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)

    # Wrong model count (not 10) fails closed.
    bad_count = {"schema": LOGZ_MANIFEST_SCHEMA, "models": doc["models"][:9]}
    logz_path.write_text(json.dumps(bad_count), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="exactly 10 models"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)


def test_orchestrator_plan_worker_collect_end_to_end_with_private_pack(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack_dir = tmp_path / "pack"
    _build_synthetic_pack(pack_dir, include_salted=True, include_logz=False)

    # CLI `apin plan --pack-dir ...` produces isolated private plan.
    plan_file = tmp_path / "plan.json"
    rc = cli.main(
        [
            "plan",
            "--pack-dir",
            str(pack_dir),
            "--split",
            PRIMARY_PRIVATE_SPLIT,
            "--methods",
            "good_peer,bad_peer",
            "--seeds",
            "2",
            "--draws",
            "200",
            "--n-null",
            "40",
            "--release-batch-id",
            "batch-priv-001",
            "--out",
            str(plan_file),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert plan["split"] == PRIMARY_PRIVATE_SPLIT
    assert plan["case_ids"] == ["priv_test_alpha", "priv_test_beta"]
    assert plan["private_pack"]["salted"] is False
    assert plan["release_batch_id"] == "batch-priv-001"

    # Refuses mixing --pack-dir with a public split.
    with pytest.raises(PrivatePackError, match="public split"):
        co.make_plan((), ["good_peer", "bad_peer"], split="dev", pack_dir=pack_dir)

    # Synthetic runner returns constrained draws matching the reference archive (no BridgeStan build needed).
    pack = load_private_pack(pack_dir)
    assert pack is not None

    def _runner(cell: co.Cell, _plan: Any, bundle_dir: Path, _cpus: Any) -> dict[str, Any]:
        assert (bundle_dir / "model.stan").is_file()
        assert (bundle_dir / "model.num").is_file()
        assert (bundle_dir / "data.json").is_file()
        rng = np.random.default_rng(cell.seed * 17 + (cell.method == "bad_peer"))
        ref = pack.get_target(cell.case_id).load_reference_target()
        flat = ref.chains.reshape(-1, ref.chains.shape[-1])
        idx = rng.integers(0, len(flat), size=(2, 100))
        draws = flat[idx]
        if cell.method == "bad_peer":
            draws = draws + 4.0
        return {
            "status": "ok",
            "draws": draws,
            "constrained": True,
            "wall_seconds": 0.1,
            "evals": 400,
            "numenomics_git_sha": "deadbeef1234",
            "worker_sha256": "b" * 64,
        }

    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }
    res = co.run_worker(shard, tmp_path / "work", method_runner=_runner, probe=lambda: 0.05, pairs=[(0, 1)])
    assert res["provenance"]["release_batch_id"] == "batch-priv-001"
    assert res["provenance"]["numenomics_git_sha"] == "deadbeef1234"

    run = co.collect(plan, [res], enforce_release_batch=True)
    assert run["private_pack"]["pack_id"] == "private_holdout_v09_test"
    assert run["release_batch"]["release_batch_id"] == "batch-priv-001"
    assert run["release_batch"]["valid"] is True
    assert run["per_case"]["priv_test_alpha"]["good_peer"]["reliability"] == "ok"


# ---------------------------------------------------------------------------
# 2. 4-Point Provenance Contract (Anti-P0-1, Anti-P0-2, Anti-P0-3, Receipt)
# ---------------------------------------------------------------------------


def test_anti_p0_1_pre_run_eval_ledger_and_prior_count(tmp_path: Path) -> None:
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    r0 = append_eval_ledger(
        pack_dir,
        {
            "release_batch_id": "v09-batch-001",
            "numenomics_git_sha": "abcdef1234567890",
            "split": PRIMARY_PRIVATE_SPLIT,
            "operator": "ci-bot",
        },
    )
    assert r0.prior_private_eval_count == 0
    assert r0.entry_index == 0
    assert (pack_dir / EVAL_LEDGER_RELPATH).is_file()

    r1 = append_eval_ledger(
        pack_dir,
        {
            "release_batch_id": "v09-batch-002",
            "numenomics_git_sha": "1234567890abcdef",
            "split": PRIMARY_PRIVATE_SPLIT,
        },
    )
    assert r1.prior_private_eval_count == 1
    assert r1.prev_entry_sha256 == r0.entry_sha256

    entries = read_eval_ledger(pack_dir)
    assert len(entries) == 2
    assert [e["prior_private_eval_count"] for e in entries] == [0, 1]

    # Duplicate release_batch_id fails closed.
    with pytest.raises(ProvenanceError, match="duplicate release_batch_id"):
        append_eval_ledger(
            pack_dir,
            {
                "release_batch_id": "v09-batch-002",
                "numenomics_git_sha": "1234567890abcdef",
                "split": PRIMARY_PRIVATE_SPLIT,
            },
        )

    # Non-pre_run phase fails closed.
    with pytest.raises(ProvenanceError, match="pre-run"):
        append_eval_ledger(
            pack_dir,
            {
                "release_batch_id": "v09-batch-003",
                "numenomics_git_sha": "1234567890abcdef",
                "split": PRIMARY_PRIVATE_SPLIT,
                "phase": "post_run",
            },
        )

    # Tampering with an earlier line breaks the hash chain and fails closed.
    ledger_path = pack_dir / EVAL_LEDGER_RELPATH
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["split"] = "dev"
    lines[0] = json.dumps(tampered)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="tamper detected"):
        read_eval_ledger(pack_dir)


def test_anti_p0_2_validate_release_batch_enforces_sha_window_and_anti_stitching() -> None:
    t0 = datetime(2026, 12, 29, 10, 0, tzinfo=timezone.utc)
    s0 = _make_shard_doc(
        shard=0,
        release_batch_id="batch-2026-12-29",
        git_sha="a1b2c3d4e5f6",
        started_at=t0,
        completed_at=t0 + timedelta(hours=2),
        seed=0,
    )
    s1 = _make_shard_doc(
        shard=1,
        release_batch_id="batch-2026-12-29",
        git_sha="a1b2c3d4e5f6",
        started_at=t0 + timedelta(hours=2),
        completed_at=t0 + timedelta(hours=6),
        seed=1,
    )
    report = validate_release_batch([s0, s1])
    assert report.valid is True
    assert report.release_batch_id == "batch-2026-12-29"
    assert report.numenomics_git_sha == "a1b2c3d4e5f6"
    assert report.n_shards == 2
    assert report.window_hours == pytest.approx(6.0)

    # Mixed numenomics_git_sha fails closed.
    s1_mixed_sha = _make_shard_doc(
        shard=1,
        release_batch_id="batch-2026-12-29",
        git_sha="ffffffff0000",
        started_at=t0 + timedelta(hours=1),
        completed_at=t0 + timedelta(hours=2),
        seed=1,
    )
    with pytest.raises(ProvenanceError, match="mixed numenomics_git_sha"):
        validate_release_batch([s0, s1_mixed_sha])

    # Mixed release_batch_id fails closed.
    s1_mixed_bid = _make_shard_doc(
        shard=1,
        release_batch_id="batch-other",
        git_sha="a1b2c3d4e5f6",
        started_at=t0 + timedelta(hours=1),
        completed_at=t0 + timedelta(hours=2),
        seed=1,
    )
    with pytest.raises(ProvenanceError, match="mixed release_batch_id"):
        validate_release_batch([s0, s1_mixed_bid])

    # Window > 48h fails closed.
    s1_late = _make_shard_doc(
        shard=1,
        release_batch_id="batch-2026-12-29",
        git_sha="a1b2c3d4e5f6",
        started_at=t0 + timedelta(hours=47),
        completed_at=t0 + timedelta(hours=49),
        seed=1,
    )
    with pytest.raises(ProvenanceError, match="exceeds maximum allowed 48.00h"):
        validate_release_batch([s0, s1_late])

    # Stitched single-peer shards fail closed (even with same SHA & batch ID!).
    stitched_a = _make_shard_doc(
        shard=0,
        release_batch_id="batch-2026-12-29",
        git_sha="a1b2c3d4e5f6",
        started_at=t0,
        completed_at=t0 + timedelta(hours=1),
        methods=("numenomics",),
        seed=0,
    )
    stitched_b = _make_shard_doc(
        shard=1,
        release_batch_id="batch-2026-12-29",
        git_sha="a1b2c3d4e5f6",
        started_at=t0 + timedelta(hours=1),
        completed_at=t0 + timedelta(hours=2),
        methods=("nutpie",),
        seed=1,
    )
    with pytest.raises(ProvenanceError, match="stitched single-peer shard"):
        validate_release_batch([stitched_a, stitched_b])

    # Stitched split block (same case_id + seed split across two shards) fails closed.
    split_block_b = _make_shard_doc(
        shard=1,
        release_batch_id="batch-2026-12-29",
        git_sha="a1b2c3d4e5f6",
        started_at=t0 + timedelta(hours=1),
        completed_at=t0 + timedelta(hours=2),
        methods=("nutpie",),
        seed=0,
    )
    with pytest.raises(ProvenanceError, match="stitched block detected"):
        validate_release_batch([stitched_a, split_block_b])


def test_anti_p0_3_write_once_checksums_quarantine_wipe_and_drift_abort(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 29, 10, 0, tzinfo=timezone.utc)

    # 1. max_drift > 0.15 aborts BEFORE writing raw_shard_checksums.json.
    high_drift_dir = tmp_path / "high_drift"
    high_drift_dir.mkdir()
    bad_shard = _make_shard_doc(
        shard=0,
        release_batch_id="b1",
        git_sha="abcdef1234",
        started_at=t0,
        completed_at=t0 + timedelta(minutes=10),
        drift=0.18,
        quarantined=True,
    )
    (high_drift_dir / "shard_000.json").write_text(json.dumps(bad_shard), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="max_drift=0.1800 exceeds limit 0.1500"):
        compute_raw_shard_checksums(high_drift_dir)
    assert not (high_drift_dir / RAW_SHARD_CHECKSUMS_FILENAME).exists()

    # 2. Valid shard dir (one clean, one quarantined with drift 0.08 <= 0.15) seals write-once.
    shard_dir = tmp_path / "sealed"
    shard_dir.mkdir()
    ok_shard = _make_shard_doc(
        shard=0,
        release_batch_id="b2",
        git_sha="abcdef1234",
        started_at=t0,
        completed_at=t0 + timedelta(minutes=10),
        drift=0.02,
        quarantined=False,
        seed=0,
    )
    q_shard = _make_shard_doc(
        shard=1,
        release_batch_id="b2",
        git_sha="abcdef1234",
        started_at=t0 + timedelta(minutes=10),
        completed_at=t0 + timedelta(minutes=20),
        drift=0.08,
        quarantined=True,
        seed=1,
    )
    (shard_dir / "shard_000.json").write_text(json.dumps(ok_shard), encoding="utf-8")
    (shard_dir / "shard_001.json").write_text(json.dumps(q_shard), encoding="utf-8")

    sealed = compute_raw_shard_checksums(shard_dir)
    assert sealed.verified_existing is False
    assert sealed.max_drift == pytest.approx(0.08)
    assert sealed.quarantined_shards == ("shard_001.json",)
    assert (shard_dir / RAW_SHARD_CHECKSUMS_FILENAME).is_file()

    # Re-running is idempotent verification (write-once; never overwrites).
    reverified = verify_raw_shard_checksums(shard_dir)
    assert reverified.verified_existing is True
    assert reverified.quarantined_shards == ("shard_001.json",)

    # Silent quarantine wiping (deleting shard_001.json) fails closed!
    (shard_dir / "shard_001.json").unlink()
    with pytest.raises(ProvenanceError, match="silent quarantine wiping detected"):
        compute_raw_shard_checksums(shard_dir)

    # Restoring a tampered shard_001.json (with quarantined=False) also fails closed!
    tampered_q = {**q_shard, "quarantined": False}
    (shard_dir / "shard_001.json").write_text(json.dumps(tampered_q), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="tampering with sealed quarantined shard"):
        compute_raw_shard_checksums(shard_dir)

    # Combined 4-point provenance receipt binds ledger + batch + checksums.
    (shard_dir / "shard_001.json").write_text(json.dumps(q_shard), encoding="utf-8")
    pack_dir = tmp_path / "pack_receipt"
    _build_synthetic_pack(pack_dir, include_salted=False, include_logz=False)
    pack = load_private_pack(pack_dir)
    assert pack is not None
    ledger_rec = append_eval_ledger(
        pack_dir,
        {
            "release_batch_id": "b2",
            "numenomics_git_sha": "abcdef1234",
            "split": PRIMARY_PRIVATE_SPLIT,
        },
    )
    batch_rep = validate_release_batch([ok_shard, q_shard])
    checksum_man = verify_raw_shard_checksums(shard_dir)
    receipt = build_release_provenance_receipt(
        ledger_record=ledger_rec,
        batch_report=batch_rep,
        checksum_manifest=checksum_man,
        pack_summary=pack.summary_dict(),
    )
    assert receipt["prior_private_eval_count"] == 0
    assert receipt["release_batch_id"] == "b2"
    assert receipt["raw_shard_checksums"]["quarantined_shards"] == ["shard_001.json"]
    assert receipt["private_pack"]["pack_id"] == "private_holdout_v09_test"


# ---------------------------------------------------------------------------
# 3. Public Repo Zero-Leak Integrity Guard
# ---------------------------------------------------------------------------


def test_zero_leak_guard_catches_leaks_and_allowlists_synthetic_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_integrity_mod()

    # Real public Numenomics/apin repo passes cleanly.
    assert mod.check_private_holdout_zero_leak() == []

    # Synthetic tmp repo with allowlisted test fixture passes.
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "tests" / "test_private_pack_and_provenance.py").write_text(
        'SYNTH = "priv_test_alpha"\n',
        encoding="utf-8",
    )
    (tmp_path / "apin_eval").mkdir(parents=True)
    (tmp_path / "apin_eval" / "clean.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    assert mod.check_private_holdout_zero_leak() == []

    # Real non-test priv_* target ID in tracked source fails closed.
    leaked_id = "priv" + "_secret_funnel"
    (tmp_path / "apin_eval" / "leak.py").write_text(f'ID = "{leaked_id}"\n', encoding="utf-8")
    problems = mod.check_private_holdout_zero_leak()
    assert any("private target ID leak" in p and "apin_eval/leak.py" in p for p in problems)
    (tmp_path / "apin_eval" / "leak.py").unlink()

    # Even in an allowlisted test file, a real non-priv_test_* ID fails closed!
    (tmp_path / "tests" / "test_private_pack_and_provenance.py").write_text(
        f'REAL_LEAK = "{leaked_id}"\n',
        encoding="utf-8",
    )
    problems_allow = mod.check_private_holdout_zero_leak()
    assert any("private target ID leak" in p for p in problems_allow)
    (tmp_path / "tests" / "test_private_pack_and_provenance.py").write_text(
        'SYNTH = "priv_test_alpha"\n',
        encoding="utf-8",
    )

    # Leaked private model file or manifest artifact fails closed.
    (tmp_path / "models").mkdir(parents=True)
    leaked_stan = tmp_path / "models" / f"{leaked_id}.stan"
    leaked_stan.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")
    problems_file = mod.check_private_holdout_zero_leak()
    assert any("private holdout file path tracked" in p for p in problems_file)
    leaked_stan.unlink()

    # Leaked reference .npz SHA-256 hash (via explicit forbidden_npz_hashes and JSON field) fails closed.
    fake_hash = hashlib.sha256(b"private-npz-bytes").hexdigest()
    (tmp_path / "apin_eval" / "hash_leak.json").write_text(
        json.dumps({"reference_npz_sha256": fake_hash}),
        encoding="utf-8",
    )
    problems_hash = mod.check_private_holdout_zero_leak(forbidden_npz_hashes=[fake_hash])
    assert any("reference_npz_sha256 digest leaked" in p for p in problems_hash)
    assert any("SHA-256 hash leaked" in p for p in problems_hash)
