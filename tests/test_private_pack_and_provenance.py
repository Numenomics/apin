"""Offline unit tests for external private holdout pack loader, 4-point provenance contract, and zero-leak guard."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apin_eval import eval_orchestrator as co
from apin_eval.contracts import RunSubmission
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


def _write_reference_npz(
    path: Path,
    *,
    dim: int = 3,
    n_chains: int = 8,
    n_draws: int = 128,
    seed: int = 7,
    chains: np.ndarray | None = None,
    param_names: list[str] | None = None,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if chains is None:
        rng = np.random.default_rng(seed)
        chains = rng.normal(loc=0.2, scale=0.9, size=(n_chains, n_draws, dim)).astype(np.float64)
    if param_names is None:
        param_names = [f"theta.{i}" for i in range(chains.shape[-1])]
    np.savez(path, chains=np.asarray(chains, dtype=np.float64), param_names=np.array(param_names))
    return sha256_file(path)


def _make_logz_models(pack_dir: Path, *, n_grade_a: int = 5, n_grade_b: int = 5) -> list[dict[str, Any]]:
    del pack_dir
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
                "salted": False,
                "reference_grade": "B",
                "dim": 3,
                "stan": stan_rel,
                "stan_sha256": sha256_file(pack_dir / stan_rel),
                "num": num_rel,
                "num_sha256": sha256_file(pack_dir / num_rel),
                "data": data_rel,
                "data_sha256": sha256_file(pack_dir / data_rel),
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
                "salted": True,
                "reference_grade": "B",
                "dim": 3,
                "stan": stan_rel,
                "stan_sha256": sha256_file(pack_dir / stan_rel),
                "data": data_rel,
                "data_sha256": sha256_file(pack_dir / data_rel),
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
    worker_sha256: str | None = "a" * 64,
    before_s: float = 0.05,
    after_s: float | None = None,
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
    eff_after = before_s * (1.0 + drift) if after_s is None else after_s
    prov: dict[str, Any] = {
        "release_batch_id": release_batch_id,
        "numenomics_git_sha": git_sha,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
    }
    if worker_sha256 is not None:
        prov["worker_sha256"] = worker_sha256
    return {
        "schema": "apin.shard_result.v1",
        "plan_id": plan_id,
        "shard": shard,
        "release_batch_id": release_batch_id,
        "calibration": {"before_s": before_s, "after_s": eff_after, "drift": drift, "limit": 0.05},
        "quarantined": quarantined,
        "provenance": prov,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 1. Opt-in external private pack loader + manifest & should-fix validations
# ---------------------------------------------------------------------------


def test_private_pack_is_strictly_opt_in_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PRIVATE_PACK_ENV_VAR, raising=False)
    assert resolve_pack_dir(None) is None
    assert load_private_pack(None) is None
    pub_plan = co.make_plan(("exact_bimodal_2d",), ["nutpie", "pathfinder"], n_seeds=2)
    assert pub_plan["split"] == "dev"
    assert "private_pack" not in pub_plan
    with pytest.raises(PrivatePackError, match="neither --pack-dir nor APIN_PRIVATE_HOLDOUT_DIR"):
        co.make_plan((), ["nutpie"], split=PRIMARY_PRIVATE_SPLIT)


def test_valid_pack_load_via_arg_and_env_plus_logz_stratification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack_dir = tmp_path / "pack"
    _build_synthetic_pack(pack_dir, include_salted=True, include_logz=True)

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

    ref_target = pack.get_target("priv_test_alpha").load_reference_target()
    assert ref_target.chains.shape == (8, 128, 3)
    assert ref_target.chains.flags.writeable is False

    assert pack.logz_manifest is not None
    assert len(pack.logz_manifest.models) == 10
    by_grade = pack.logz_manifest.stratify_by_grade()
    assert len(by_grade["A"]) == 5 and len(by_grade["B"]) == 5
    by_prov = pack.logz_manifest.stratify_by_provenance()
    assert len(by_prov[NormalizationProvenance.EXACT_ANALYTICAL]) == 5

    monkeypatch.setenv(PRIVATE_PACK_ENV_VAR, str(pack_dir))
    env_pack = load_private_pack()
    assert env_pack is not None and env_pack.manifest_sha256 == pack.manifest_sha256

    # `--cases priv_*` with APIN_PRIVATE_HOLDOUT_DIR set infers private split (never defaults to `dev`!).
    plan_out = tmp_path / "env_cases_plan.json"
    assert cli.main(["plan", "--cases", "priv_test_alpha", "--methods", "numenomics,nutpie", "--seeds", "1", "--out", str(plan_out)]) == 0
    _ = capsys.readouterr()
    inferred_plan = json.loads(plan_out.read_text(encoding="utf-8"))
    assert inferred_plan["split"] == PRIMARY_PRIVATE_SPLIT
    assert inferred_plan["case_ids"] == ["priv_test_alpha"]

    assert cli.main(["private-pack", "validate", "--json"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["pack_id"] == "private_holdout_v09_test"
    assert cli_out["n_primary_targets"] == 2
    assert cli_out["n_salted_targets"] == 1
    assert cli_out["logz"]["n_models"] == 10

    with pytest.raises(PrivatePackError, match="refusing to pool"):
        pack.resolve_cases(["priv_test_alpha", "priv_test_alpha_bb_salted"], split=None)
    with pytest.raises(PrivatePackError, match="refusing to pool"):
        pack.resolve_cases(["priv_test_alpha_bb_salted"], split=PRIMARY_PRIVATE_SPLIT)
    with pytest.raises(PrivatePackError, match="refusing to pool"):
        assert_no_private_split_pooling([PRIMARY_PRIVATE_SPLIT, SALTED_PRIVATE_SPLIT])


def test_plan_id_depends_on_manifest_sha256_not_local_path_and_worker_verifies_manifest(tmp_path: Path) -> None:
    dir_a = tmp_path / "clone_location_a"
    dir_b = tmp_path / "clone_location_b"
    _build_synthetic_pack(dir_a, include_salted=False, include_logz=False)
    shutil.copytree(dir_a, dir_b)

    plan_a = co.make_plan((), ["numenomics", "nutpie"], split=PRIMARY_PRIVATE_SPLIT, pack_dir=dir_a, n_seeds=2)
    plan_b = co.make_plan((), ["numenomics", "nutpie"], split=PRIMARY_PRIVATE_SPLIT, pack_dir=dir_b, n_seeds=2)
    assert plan_a["plan_id"] == plan_b["plan_id"]
    assert plan_a["private_pack"]["manifest_sha256"] == plan_b["private_pack"]["manifest_sha256"]

    # Mutate pack_manifest.json in dir_b -> worker MUST fail closed on manifest_sha256 mismatch!
    m_b = json.loads((dir_b / "pack_manifest.json").read_text(encoding="utf-8"))
    m_b["pack_version"] = "0.9.1-tampered"
    (dir_b / "pack_manifest.json").write_text(json.dumps(m_b, indent=2) + "\n", encoding="utf-8")
    plan_pointing_to_mutated = {**plan_a, "private_pack": {**plan_a["private_pack"], "pack_dir": str(dir_b)}}
    with pytest.raises(PrivatePackError, match="manifest_sha256 mismatch"):
        co.RefereeCache(plan_pointing_to_mutated)._get_private_pack()


def test_pack_enforces_salted_flag_and_required_file_sha256s(tmp_path: Path) -> None:
    # Mismatched salted=True in primary lane fails closed.
    p1 = tmp_path / "bad_salted_primary"
    m1 = _build_synthetic_pack(p1, include_salted=True, include_logz=False)
    m1["targets"][0]["salted"] = True
    (p1 / "pack_manifest.json").write_text(json.dumps(m1), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="salted=True conflicts with lane"):
        load_private_pack(p1)

    # Mismatched salted=False in bb_salted lane fails closed.
    p2 = tmp_path / "bad_salted_bb"
    m2 = _build_synthetic_pack(p2, include_salted=True, include_logz=False)
    m2["salted_targets"][0]["salted"] = False
    (p2 / "pack_manifest.json").write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="salted=False conflicts with lane"):
        load_private_pack(p2)

    # Missing stan_sha256, num_sha256, or data_sha256 fails closed.
    for key in ("stan_sha256", "num_sha256", "data_sha256"):
        p_miss = tmp_path / f"missing_{key}"
        mm = _build_synthetic_pack(p_miss, include_salted=False, include_logz=False)
        del mm["targets"][0][key]
        (p_miss / "pack_manifest.json").write_text(json.dumps(mm), encoding="utf-8")
        with pytest.raises(PrivatePackError, match="64-char lowercase hex SHA-256"):
            load_private_pack(p_miss)


def test_pack_rejects_public_id_and_family_collision(tmp_path: Path) -> None:
    pack_dir = tmp_path / "pack_collide_id"
    manifest = _build_synthetic_pack(pack_dir, include_salted=False, include_logz=False)
    manifest["targets"][0]["target_id"] = "eight_schools_noncentered"
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="private target_id must match"):
        load_private_pack(pack_dir)

    manifest["targets"][0]["target_id"] = "priv_" + "eight_schools_noncentered"
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="collides with public apin_eval/split_registry.json"):
        load_private_pack(pack_dir)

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

    pack_dir2 = tmp_path / "pack_tamper_after_load"
    _build_synthetic_pack(pack_dir2, include_salted=False, include_logz=False)
    pack = load_private_pack(pack_dir2)
    assert pack is not None
    _write_reference_npz(pack_dir2 / "reference" / "priv_test_alpha.npz", dim=3, seed=999)
    with pytest.raises(PrivatePackError, match="SHA-256 mismatch"):
        pack.get_target("priv_test_alpha").load_reference_target()

    outside = tmp_path / "outside.stan"
    outside.write_text("parameters { real x; } model { x ~ std_normal(); }\n", encoding="utf-8")
    pack_dir3 = tmp_path / "pack_escape"
    m3 = _build_synthetic_pack(pack_dir3, include_salted=False, include_logz=False)
    m3["targets"][0]["stan"] = "../outside.stan"
    (pack_dir3 / "pack_manifest.json").write_text(json.dumps(m3), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="path traversal"):
        load_private_pack(pack_dir3)


def test_logz_manifest_requires_explicit_propto_jacobian_and_zero_c_trunc(tmp_path: Path) -> None:
    pack_dir = tmp_path / "pack_logz"
    _build_synthetic_pack(pack_dir, include_salted=False, include_logz=True)
    logz_path = pack_dir / "logz_manifest.json"
    doc = json.loads(logz_path.read_text(encoding="utf-8"))

    # Missing propto or jacobian keys MUST fail closed (never default to passing).
    for req_key in ("propto", "jacobian"):
        bad_missing = json.loads(json.dumps(doc))
        del bad_missing["models"][0][req_key]
        logz_path.write_text(json.dumps(bad_missing), encoding="utf-8")
        with pytest.raises(PrivatePackError, match=f"explicitly set {req_key}"):
            load_logz_manifest(logz_path, pack_dir=pack_dir)

    bad_trunc = json.loads(json.dumps(doc))
    bad_trunc["models"][0]["c_trunc_nats"] = 0.693147
    logz_path.write_text(json.dumps(bad_trunc), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="c_trunc_nats must be 0.0"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)

    bad_same = json.loads(json.dumps(doc))
    bad_same["models"][5]["consensus"]["method_b"] = bad_same["models"][5]["consensus"]["method_a"]
    logz_path.write_text(json.dumps(bad_same), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="two distinct independent algorithms"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)

    bad_disagree = json.loads(json.dumps(doc))
    bad_disagree["models"][5]["consensus"]["log_z_b"] = bad_disagree["models"][5]["consensus"]["log_z_a"] + 5.0
    logz_path.write_text(json.dumps(bad_disagree), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="consensus disagreed"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)

    bad_count = {"schema": LOGZ_MANIFEST_SCHEMA, "models": doc["models"][:9]}
    logz_path.write_text(json.dumps(bad_count), encoding="utf-8")
    with pytest.raises(PrivatePackError, match="exactly 10 models"):
        load_logz_manifest(logz_path, pack_dir=pack_dir)


# ---------------------------------------------------------------------------
# 2. B1 REGRESSION TEST: Real CmdStan/Pathfinder/Stanli/nutpie dispatch on priv_*
# ---------------------------------------------------------------------------


def test_b1_cmdstan_and_peers_do_not_double_constrain_private_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1 regression: CmdStan returns constrained draws under exp() transform -> must score Precision, never no rung."""
    pack_dir = tmp_path / "pack_exp"
    (pack_dir / "models").mkdir(parents=True)
    (pack_dir / "num").mkdir(parents=True)
    (pack_dir / "data").mkdir(parents=True)
    (pack_dir / "reference").mkdir(parents=True)

    slug = "priv_test_exp_scale"
    stan_p = pack_dir / "models" / f"{slug}.stan"
    num_p = pack_dir / "num" / f"{slug}.num"
    data_p = pack_dir / "data" / f"{slug}.json"
    npz_p = pack_dir / "reference" / f"{slug}.npz"
    stan_p.write_text("parameters { real<lower=0> sigma; real<lower=0> tau; } model { log(sigma) ~ std_normal(); log(tau) ~ std_normal(); }\n", encoding="utf-8")
    num_p.write_text("model { param<lower=0> sigma; param<lower=0> tau; }\n", encoding="utf-8")
    data_p.write_text(json.dumps({}), encoding="utf-8")

    # Constrained reference draws: sigma = exp(z0), tau = exp(z1), z ~ N(0, 0.35^2)
    rng_ref = np.random.default_rng(777)
    ref_chains = np.exp(rng_ref.normal(loc=0.0, scale=0.35, size=(12, 500, 2)))
    npz_sha = _write_reference_npz(npz_p, chains=ref_chains, param_names=["sigma", "tau"])

    manifest = {
        "schema": PACK_MANIFEST_SCHEMA,
        "pack_id": "priv_test_b1_pack",
        "pack_version": "0.9.0-test",
        "primary_split": PRIMARY_PRIVATE_SPLIT,
        "targets": [
            {
                "target_id": slug,
                "family_key": "priv_test_exp_family",
                "split": PRIMARY_PRIVATE_SPLIT,
                "salted": False,
                "reference_grade": "B",
                "dim": 2,
                "stan": f"models/{slug}.stan",
                "stan_sha256": sha256_file(stan_p),
                "num": f"num/{slug}.num",
                "num_sha256": sha256_file(num_p),
                "data": f"data/{slug}.json",
                "data_sha256": sha256_file(data_p),
                "reference_npz": f"reference/{slug}.npz",
                "reference_npz_sha256": npz_sha,
                "param_names": ["sigma", "tau"],
            }
        ],
    }
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    plan = co.make_plan(
        [slug],
        ["cmdstan_diag_e", "pathfinder"],
        split=PRIMARY_PRIVATE_SPLIT,
        pack_dir=pack_dir,
        n_seeds=1,
        n_draws=1000,
        n_null=200,
        release_batch_id="b1-check-001",
        numenomics_git_sha="abcdef123456",
    )
    cell_cmdstan = co.Cell(**[c for c in plan["cells"] if c["method"] == "cmdstan_diag_e"][0])
    bundle_dir = tmp_path / "bundle"
    pack = load_private_pack(pack_dir)
    assert pack is not None
    private_target = pack.get_target(slug).load_reference_target()
    rec = private_target.materialize(bundle_dir)

    # Track calls to real CmdStan dispatch without ever hardcoding constrained=True in the stub!
    seen_cmdstan_kwargs: dict[str, Any] = {}

    def fake_run_cmdstan_baseline(**kw: Any):
        seen_cmdstan_kwargs.update(kw)
        # Return EXACT constrained draws sigma = exp(z0), tau = exp(z1) (4 chains x 250 = 1000 draws).
        rng = np.random.default_rng(12345)
        exact_constrained = np.exp(rng.normal(loc=0.0, scale=0.35, size=(1000, 2)))
        sub = RunSubmission(
            case_id=kw["case_id"],
            method_id=kw["method_id"],
            run_id=kw["run_id"],
            wall_seconds=0.2,
            status="ok",
            draws=exact_constrained,
            oracle_counts={"log_density_gradient": 4000},
        )
        metrics = types.SimpleNamespace(divergences=0, warmup_seconds=0.05, sampling_seconds=0.15)
        return sub, metrics

    import apin_eval.baselines.cmdstan as cmdstan_mod

    monkeypatch.setattr(co, "_precompiled_cmdstan", lambda *_a, **_kw: (tmp_path / "fake_exe", 0.01))
    monkeypatch.setattr(cmdstan_mod, "run_cmdstan_baseline", fake_run_cmdstan_baseline)

    # Call REAL run_method_cell -> REAL _run_peer("cmdstan_diag_e", ...)!
    raw = co.run_method_cell(cell_cmdstan, plan, bundle_dir, (0, None))
    assert seen_cmdstan_kwargs["param_names"] == ("sigma", "tau"), "CmdStan must receive private param_names"
    assert raw["constrained"] is True, "_run_peer must mark private CmdStan draws as constrained=True"

    # Attach a fake BridgeStan handle whose param_constrain applies exp() — if score_cell tried to
    # double-constrain, draws would become exp(exp(z)) and fail with no rung / n_rel=0!
    constrain_calls = 0

    class _FakeExpBS:
        def param_unc_num(self) -> int:
            return 2

        def param_names(self, include_tp: bool = False, include_gq: bool = False) -> list[str]:
            del include_tp, include_gq
            return ["sigma", "tau"]

        def param_constrain(self, row: np.ndarray, include_tp: bool = False, include_gq: bool = False) -> np.ndarray:
            nonlocal constrain_calls
            del include_tp, include_gq
            constrain_calls += 1
            return np.exp(row)

    rec.__dict__["bs"] = _FakeExpBS()
    referee = co.RefereeCache(plan).get(slug)
    scored = co.score_cell({**raw, "_private_target": private_target}, rec, referee, method="cmdstan_diag_e")
    assert constrain_calls == 0, "score_cell must NOT double-constrain constrained CmdStan draws!"
    assert scored["verdict"]["rung"] == "Precision", f"expected Precision rung, got {scored['verdict']}"
    assert scored["verdict"]["n_rel"] > 0

    # Also prove that if constrained were wrongly False (the old B1 bug!), exp(exp(z)) collapses to no rung / n_rel=0.
    bad_raw = {**raw, "constrained": False, "_private_target": private_target}
    double_constrained_scored = co.score_cell(bad_raw, rec, referee, method="cmdstan_diag_e")
    assert constrain_calls > 0
    assert double_constrained_scored["verdict"]["rung"] is None
    assert double_constrained_scored["verdict"]["n_rel"] == 0

    # Verify Pathfinder, Stanli, and nutpie all propagate param_names / constrained / trace_names on priv_*!
    seen_pf: dict[str, Any] = {}
    import apin_eval.baselines.cmdstan_pathfinder_adapter as pf_mod

    def fake_pf(**kw: Any):
        seen_pf.update(kw)
        sub = RunSubmission(
            case_id=kw["case_id"], method_id="pathfinder", run_id=kw["run_id"],
            wall_seconds=0.1, status="ok", draws=np.ones((200, 2)),
        )
        return sub, types.SimpleNamespace(pathfinder_seconds=0.08)

    monkeypatch.setattr(pf_mod, "run_cmdstan_pathfinder", fake_pf)
    cell_pf = co.Cell(**[c for c in plan["cells"] if c["method"] == "pathfinder"][0])
    raw_pf = co.run_method_cell(cell_pf, plan, bundle_dir, (0, None))
    assert seen_pf["param_names"] == ("sigma", "tau")
    assert raw_pf["constrained"] is True

    # Stanli in-process isolated peer request
    import apin_eval.baselines.stanli as stanli_mod

    seen_stanli: dict[str, Any] = {}

    def fake_stanli(**kw: Any):
        seen_stanli.update(kw)
        sub = RunSubmission(
            case_id=kw["case_id"], method_id="stanli", run_id=kw["run_id"],
            wall_seconds=0.1, status="ok", draws=np.ones((400, 2)),
        )
        m = types.SimpleNamespace(n_chains=4, compile_seconds=0.01, total_seconds=0.11, total_evals=500, divergences=0)
        return sub, m

    monkeypatch.setattr(stanli_mod, "run_stanli_baseline", fake_stanli)
    raw_stanli = co._exec_inproc_peer_request(
        {
            "method": "stanli",
            "case_id": slug,
            "cell_seed": 0,
            "stan_file": str(bundle_dir / "model.stan"),
            "data_file": str(bundle_dir / "data.json"),
            "real_so": str(bundle_dir / "model.stan"),
            "n_draws": 400,
            "n_chains": 4,
            "threads": 1,
            "draws_per_chain": 100,
            "warmup": 100,
            "seed": 1,
            "peer_max_evals": 0,
            "package_defaults": False,
            "is_stan_target": True,
            "param_names": ["sigma", "tau"],
        }
    )
    assert seen_stanli["param_names"] == ("sigma", "tau")
    assert raw_stanli["constrained"] is True

    # nutpie in-process isolated peer request emits trace_names on priv_*!
    import apin_eval.baselines.nutpie_adapter as nutpie_mod

    def fake_nutpie(**kw: Any):
        sub = RunSubmission(case_id=kw["case_id"], method_id="nutpie", run_id=kw["run_id"], wall_seconds=0.1, status="ok")
        return types.SimpleNamespace(
            submission=sub,
            draws_chains=np.ones((4, 100, 2)),
            param_names=("sigma", "tau"),
            oracle_counts={"log_density_gradient": 1000},
            compile_seconds=0.01,
            divergences=0,
        )

    monkeypatch.setattr(nutpie_mod, "run_nutpie_metered_stan", fake_nutpie)
    raw_nutpie = co._exec_inproc_peer_request(
        {
            "method": "nutpie",
            "case_id": slug,
            "cell_seed": 0,
            "stan_file": str(bundle_dir / "model.stan"),
            "data_file": str(bundle_dir / "data.json"),
            "real_so": str(bundle_dir / "model.stan"),
            "n_draws": 400,
            "n_chains": 4,
            "threads": 1,
            "draws_per_chain": 100,
            "warmup": 100,
            "seed": 1,
            "peer_max_evals": 0,
            "package_defaults": False,
            "is_stan_target": True,
            "param_names": ["sigma", "tau"],
        }
    )
    assert raw_nutpie["trace_names"] == ["sigma", "tau"]


# ---------------------------------------------------------------------------
# 3. B2 + B4 End-to-End Orchestrator: Pre-run Ledger, Mandatory Checks, Receipt
# ---------------------------------------------------------------------------


def test_b2_b4_private_plan_enforces_pre_run_ledger_seal_and_receipt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack_dir = tmp_path / "pack"
    _build_synthetic_pack(pack_dir, include_salted=True, include_logz=False)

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
            "--shards",
            "2",
            "--draws",
            "200",
            "--n-null",
            "40",
            "--release-batch-id",
            "batch-priv-001",
            "--numenomics-git-sha",
            "deadbeef1234",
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
    assert plan["numenomics_git_sha"] == "deadbeef1234"

    with pytest.raises(PrivatePackError, match="public split"):
        co.make_plan((), ["good_peer", "bad_peer"], split="dev", pack_dir=pack_dir)

    pack = load_private_pack(pack_dir)
    assert pack is not None
    ledger_saw_pre_run: list[int] = []

    def _runner(cell: co.Cell, _plan: Any, bundle_dir: Path, _cpus: Any) -> dict[str, Any]:
        # B2: Verify pre-run ledger was ALREADY written BEFORE sampling started!
        entries = read_eval_ledger(pack_dir)
        batch_entries = [e for e in entries if e["entry_kind"] == "batch_pre_run"]
        assert len(batch_entries) == 1
        assert batch_entries[0]["release_batch_id"] == "batch-priv-001"
        assert batch_entries[0]["phase"] == "pre_run"
        ledger_saw_pre_run.append(batch_entries[0]["prior_private_eval_count"])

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

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    shard_results = []
    shard_paths = []
    for s_idx in range(2):
        shard = {
            **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
            "shard": s_idx,
            "cells": [c.to_json() for c in co.shard_cells(plan, s_idx)],
        }
        res = co.run_worker(shard, tmp_path / f"work_{s_idx}", method_runner=_runner, probe=lambda: 0.05, pairs=[(0, 1)])
        assert res["provenance"]["release_batch_id"] == "batch-priv-001"
        assert res["provenance"]["numenomics_git_sha"] == "deadbeef1234"
        assert res["provenance"]["prior_private_eval_count"] == 0
        sp = shard_dir / f"shard_{s_idx:03d}.json"
        sp.write_bytes(co.dump_run(res))
        shard_results.append(res)
        shard_paths.append(sp)

    assert len(ledger_saw_pre_run) == len(plan["cells"])
    ledger_entries = read_eval_ledger(pack_dir)
    assert len(ledger_entries) == 2  # 1 batch_pre_run (shard 0) + 1 shard_launch (shard 1)
    assert sum(1 for e in ledger_entries if e["entry_kind"] == "batch_pre_run") == 1
    assert sum(1 for e in ledger_entries if e["entry_kind"] == "shard_launch") == 1

    # B4: Private collect() CANNOT disable enforcement, CANNOT omit shard_dir, CANNOT drop a planned shard!
    with pytest.raises(ProvenanceError, match="cannot disable release-batch provenance enforcement"):
        co.collect(plan, shard_results, enforce_release_batch=False, shard_dir=shard_dir)
    with pytest.raises(ProvenanceError, match="requires shard_dir"):
        co.collect(plan, shard_results)
    with pytest.raises(ProvenanceError, match="incomplete or mismatched shard set"):
        co.collect(plan, [shard_results[0]], shard_dir=shard_dir, seal_shards=True)

    # B3: CLI `apin collect --seal-shard-dir` rejects mismatched shard directory!
    wrong_dir = tmp_path / "wrong_shards"
    wrong_dir.mkdir()
    shutil.copy(shard_paths[0], wrong_dir / "shard_000.json")
    with pytest.raises(ProvenanceError, match="does not reside inside sealed shard_dir"):
        cli.main(
            [
                "collect",
                str(plan_file),
                str(shard_paths[0]),
                str(shard_paths[1]),
                "--seal-shard-dir",
                str(wrong_dir),
                "--out",
                str(tmp_path / "bad_run.json"),
            ]
        )

    # Happy path via CLI `apin collect --seal-shard-dir` builds full run.json + live release_provenance receipt!
    out_run = tmp_path / "run.json"
    assert (
        cli.main(
            [
                "collect",
                str(plan_file),
                str(shard_paths[0]),
                str(shard_paths[1]),
                "--seal-shard-dir",
                str(shard_dir),
                "--out",
                str(out_run),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    run = json.loads(out_run.read_text(encoding="utf-8"))
    assert run["private_pack"]["pack_id"] == "private_holdout_v09_test"
    assert run["release_batch"]["release_batch_id"] == "batch-priv-001"
    assert run["release_batch"]["valid"] is True
    assert run["release_provenance"]["prior_private_eval_count"] == 0
    assert run["release_provenance"]["raw_shard_checksums"]["n_files"] == 2
    assert (shard_dir / RAW_SHARD_CHECKSUMS_FILENAME).is_file()
    assert run["per_case"]["priv_test_alpha"]["good_peer"]["reliability"] == "ok"


def test_b1_numenomics_metered_stan_accepts_private_target_without_D_in_data_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker 1: Numenomics metered Stan lane must use stan_target.dim and never crash with KeyError('D')."""
    import subprocess
    from apin_eval.baselines import numenomics_adapter as na
    from harness.v2_ipc import encode_approx_v2_result

    pack_dir = tmp_path / "pack_num_nod"
    (pack_dir / "models").mkdir(parents=True)
    (pack_dir / "num").mkdir(parents=True)
    (pack_dir / "data").mkdir(parents=True)
    (pack_dir / "reference").mkdir(parents=True)

    slug = "priv_test_no_d_key"
    stan_p = pack_dir / "models" / f"{slug}.stan"
    num_p = pack_dir / "num" / f"{slug}.num"
    data_p = pack_dir / "data" / f"{slug}.json"
    npz_p = pack_dir / "reference" / f"{slug}.npz"
    stan_p.write_text("data { int N; } parameters { vector[2] theta; } model { theta ~ std_normal(); }\n", encoding="utf-8")
    num_p.write_text("model { param theta[2]; theta ~ normal(0, 1); }\n", encoding="utf-8")
    # Deliberately NO "D" key in data.json!
    data_p.write_text(json.dumps({"N": 25, "y": [0.1, -0.2, 0.3]}), encoding="utf-8")

    rng_ref = np.random.default_rng(314)
    ref_chains = rng_ref.normal(loc=0.0, scale=1.0, size=(12, 500, 2))
    npz_sha = _write_reference_npz(npz_p, chains=ref_chains, param_names=["theta.1", "theta.2"])

    manifest = {
        "schema": PACK_MANIFEST_SCHEMA,
        "pack_id": "priv_test_num_nod_pack",
        "pack_version": "0.9.0-test",
        "primary_split": PRIMARY_PRIVATE_SPLIT,
        "targets": [
            {
                "target_id": slug,
                "family_key": "priv_test_no_d_family",
                "split": PRIMARY_PRIVATE_SPLIT,
                "salted": False,
                "reference_grade": "B",
                "dim": 2,
                "stan": f"models/{slug}.stan",
                "stan_sha256": sha256_file(stan_p),
                "num": f"num/{slug}.num",
                "num_sha256": sha256_file(num_p),
                "data": f"data/{slug}.json",
                "data_sha256": sha256_file(data_p),
                "reference_npz": f"reference/{slug}.npz",
                "reference_npz_sha256": npz_sha,
                "param_names": ["theta.1", "theta.2"],
            }
        ],
    }
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    fake_worker = tmp_path / "numenomics-worker"
    fake_worker.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_worker.chmod(0o755)
    fake_meter = tmp_path / "libapin_meter.so"
    fake_meter.write_bytes(b"ELF-fake-meter")
    fake_real_so = tmp_path / "model.so"
    fake_real_so.write_bytes(b"ELF-fake-model")

    plan = co.make_plan(
        [slug],
        [f"numenomics:{fake_worker}"],
        split=PRIMARY_PRIVATE_SPLIT,
        pack_dir=pack_dir,
        n_seeds=1,
        n_draws=1000,
        n_null=200,
        release_batch_id="b1-num-001",
        numenomics_git_sha="abcdef123456",
    )
    cell = co.Cell(**plan["cells"][0])
    pack = load_private_pack(pack_dir)
    assert pack is not None
    private_target = pack.get_target(slug).load_reference_target()
    bundle_dir = tmp_path / "bundle_num"
    rec = private_target.materialize(bundle_dir)

    def fake_subprocess_run(cmd: list[str], **kw: Any):
        out_path = Path(cmd[cmd.index("--out") + 1])
        counts_path = Path(kw["env"]["APIN_METER_COUNTS_FILE"])
        draws = np.random.default_rng(2718).normal(loc=0.0, scale=1.0, size=(4, 250, 2))
        out_path.write_bytes(
            encode_approx_v2_result(
                draws,
                log_weights=None,
                diagnostics={"n_divergent": 0, "total_evals": 2000, "warmup_evals": 800, "sampling_evals": 1200},
            )
        )
        counts_path.write_text(
            json.dumps({"log_density_gradient": 2000, "log_density": 0, "log_density_hvp": 0, "log_density_hessian": 0}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(co, "_precompiled_real_so", lambda *_a, **_kw: (fake_real_so, 0.01))
    monkeypatch.setattr(na, "default_meter_path", lambda: fake_meter)
    monkeypatch.setattr(na, "_prepare_pinned_command", lambda cmd, **_kw: (cmd, None))
    monkeypatch.setattr(na.subprocess, "run", fake_subprocess_run)

    # Call REAL run_method_cell -> REAL _run_peer -> REAL run_numenomics_metered_stan!
    raw = co.run_method_cell(cell, plan, bundle_dir, (0, None))
    assert raw["status"] == "ok", f"numenomics adapter failed: {raw}"
    assert np.asarray(raw["draws"]).shape == (4, 250, 2)

    class _IdentityBS:
        def param_unc_num(self) -> int:
            return 2

        def param_names(self, include_tp: bool = False, include_gq: bool = False) -> list[str]:
            del include_tp, include_gq
            return ["theta.1", "theta.2"]

        def param_constrain(self, row: np.ndarray, include_tp: bool = False, include_gq: bool = False) -> np.ndarray:
            del include_tp, include_gq
            return np.asarray(row, dtype=np.float64)

    rec.__dict__["bs"] = _IdentityBS()
    referee = co.RefereeCache(plan).get(slug)
    scored = co.score_cell({**raw, "_private_target": private_target}, rec, referee, method=cell.method)
    assert scored["verdict"]["rung"] == "Precision"
    assert scored["verdict"]["n_rel"] > 0


def test_b2_rerun_counting_ledger_hash_time_ordering_and_in_memory_seal_check(tmp_path: Path) -> None:
    """Blocker 2 + Minor Tightening 1: distinct plan_id, shard reruns, post-run ledger, hash mismatch, and in-memory tamper."""
    pack_dir = tmp_path / "pack_b2"
    _build_synthetic_pack(pack_dir, include_salted=False, include_logz=False)
    pack = load_private_pack(pack_dir)
    assert pack is not None

    def _run_plan_shards(plan: dict[str, Any], out_dir: Path, *, shard_indices: list[int] | None = None) -> list[dict[str, Any]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        indices = list(range(int(plan["n_shards"]))) if shard_indices is None else shard_indices

        def _runner(cell: co.Cell, _plan: Any, _bundle_dir: Path, _cpus: Any) -> dict[str, Any]:
            rng = np.random.default_rng(cell.seed * 13 + (cell.method == "bad_peer"))
            ref = pack.get_target(cell.case_id).load_reference_target()
            flat = ref.chains.reshape(-1, ref.chains.shape[-1])
            draws = flat[rng.integers(0, len(flat), size=(2, 100))]
            return {
                "status": "ok",
                "draws": draws,
                "constrained": True,
                "wall_seconds": 0.1,
                "evals": 300,
                "numenomics_git_sha": "deadbeef1234",
                "worker_sha256": "b" * 64,
            }

        results = []
        for s_idx in indices:
            shard = {
                **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
                "shard": s_idx,
                "cells": [c.to_json() for c in co.shard_cells(plan, s_idx)],
            }
            res = co.run_worker(shard, tmp_path / f"work_{out_dir.name}_{s_idx}_{len(results)}", method_runner=_runner, probe=lambda: 0.05, pairs=[(0, 1)])
            (out_dir / f"shard_{s_idx:03d}.json").write_bytes(co.dump_run(res))
            results.append(res)
        return results

    # Run 1: Plan P1 (2 shards) under batch "shared-batch" -> prior_private_eval_count == 0.
    p1 = co.make_plan(
        ["priv_test_alpha"],
        ["good_peer", "bad_peer"],
        split=PRIMARY_PRIVATE_SPLIT,
        pack_dir=pack_dir,
        n_seeds=2,
        n_shards=2,
        base_seed=0,
        n_draws=200,
        n_null=40,
        release_batch_id="shared-batch",
        numenomics_git_sha="deadbeef1234",
    )
    dir_p1 = tmp_path / "shards_p1"
    res_p1 = _run_plan_shards(p1, dir_p1)
    assert res_p1[0]["provenance"]["prior_private_eval_count"] == 0
    assert res_p1[1]["provenance"]["prior_private_eval_count"] == 0
    assert res_p1[0]["provenance"]["ledger_entry_sha256"] == res_p1[1]["provenance"]["ledger_entry_sha256"]
    compute_raw_shard_checksums(dir_p1)

    # Minor tightening 1: Mutating an in-memory shard dict vs sealed file on disk MUST fail closed!
    tampered_in_mem = json.loads(json.dumps(res_p1))
    tampered_in_mem[0]["rows"][0]["wall_seconds"] = 0.001
    with pytest.raises(ProvenanceError, match="in-memory shard 0 payload does not match sealed shard file"):
        co.collect(p1, tampered_in_mem, shard_dir=dir_p1)

    # Blocker 2a: Second plan P2 with DIFFERENT seeds (different plan_id) under the SAME release_batch_id & git SHA
    # MUST append a new batch_pre_run entry and report prior_private_eval_count == 1!
    p2 = co.make_plan(
        ["priv_test_alpha"],
        ["good_peer", "bad_peer"],
        split=PRIMARY_PRIVATE_SPLIT,
        pack_dir=pack_dir,
        n_seeds=2,
        n_shards=2,
        base_seed=100,
        n_draws=200,
        n_null=40,
        release_batch_id="shared-batch",
        numenomics_git_sha="deadbeef1234",
    )
    assert p2["plan_id"] != p1["plan_id"]
    dir_p2 = tmp_path / "shards_p2"
    res_p2 = _run_plan_shards(p2, dir_p2)
    assert res_p2[0]["provenance"]["prior_private_eval_count"] == 1
    assert res_p2[1]["provenance"]["prior_private_eval_count"] == 1
    assert res_p2[0]["provenance"]["ledger_entry_sha256"] != res_p1[0]["provenance"]["ledger_entry_sha256"]
    compute_raw_shard_checksums(dir_p2)
    collected_p2 = co.collect(p2, res_p2, shard_dir=dir_p2)
    assert collected_p2["release_provenance"]["prior_private_eval_count"] == 1

    # Blocker 2b: Rerunning shard 0 of P1 (same plan_id, manifest, batch_id, sha) MUST be counted (prior_count == 2)
    # and get a fresh ledger_entry_sha256 so it CANNOT be cherry-picked / mixed with original shard 1!
    dir_rerun = tmp_path / "shards_p1_rerun"
    res_p1_rerun_s0 = _run_plan_shards(p1, dir_rerun, shard_indices=[0])
    assert res_p1_rerun_s0[0]["provenance"]["prior_private_eval_count"] == 2
    assert res_p1_rerun_s0[0]["provenance"]["ledger_entry_sha256"] != res_p1[0]["provenance"]["ledger_entry_sha256"]
    # Mixing rerun shard 0 with original shard 1 fails closed on mixed ledger_entry_sha256!
    dir_mixed = tmp_path / "shards_mixed"
    dir_mixed.mkdir()
    (dir_mixed / "shard_000.json").write_bytes(co.dump_run(res_p1_rerun_s0[0]))
    (dir_mixed / "shard_001.json").write_bytes(co.dump_run(res_p1[1]))
    compute_raw_shard_checksums(dir_mixed)
    with pytest.raises(ProvenanceError, match="mixed provenance.ledger_entry_sha256"):
        co.collect(p1, [res_p1_rerun_s0[0], res_p1[1]], shard_dir=dir_mixed)

    # Blocker 2c: Mismatched shard ledger_entry_sha256 is rejected by collect().
    dir_bad_lsha = tmp_path / "shards_bad_lsha"
    dir_bad_lsha.mkdir()
    bad_lsha_shards = json.loads(json.dumps(res_p1))
    for sr in bad_lsha_shards:
        sr["provenance"]["ledger_entry_sha256"] = "f" * 64
        (dir_bad_lsha / f"shard_{sr['shard']:03d}.json").write_bytes(co.dump_run(sr))
    compute_raw_shard_checksums(dir_bad_lsha)
    with pytest.raises(ProvenanceError, match="not found as a batch_pre_run record"):
        co.collect(p1, bad_lsha_shards, shard_dir=dir_bad_lsha)

    # Blocker 2d: Post-run ledger entry (recorded_at > batch window_start) is rejected by collect()!
    dir_post = tmp_path / "shards_post_run"
    dir_post.mkdir()
    early_shards = json.loads(json.dumps(res_p1))
    early_start = datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc)
    for idx, sr in enumerate(early_shards):
        sr["provenance"]["started_at"] = (early_start + timedelta(minutes=idx)).isoformat()
        sr["provenance"]["completed_at"] = (early_start + timedelta(minutes=idx + 5)).isoformat()
        (dir_post / f"shard_{sr['shard']:03d}.json").write_bytes(co.dump_run(sr))
    compute_raw_shard_checksums(dir_post)
    with pytest.raises(ProvenanceError, match="post-run eval ledger rejected"):
        co.collect(p1, early_shards, shard_dir=dir_post)

    # Post-#142 invariant: a peer crash on a private plan MUST be rejected even when require_complete=False,
    # and passing allow_peer_failures=True on a private plan also fails closed!
    p_crash = co.make_plan(
        ["priv_test_alpha"],
        ["numenomics", "nutpie"],
        split=PRIMARY_PRIVATE_SPLIT,
        pack_dir=pack_dir,
        n_seeds=1,
        n_shards=1,
        n_draws=200,
        n_null=40,
        release_batch_id="batch-peer-crash",
        numenomics_git_sha="deadbeef1234",
    )

    def _crashing_peer_runner(cell: co.Cell, _plan: Any, _bundle_dir: Path, _cpus: Any) -> dict[str, Any]:
        if cell.method == "nutpie":
            return {
                "status": "crash",
                "draws": None,
                "wall_seconds": 0.05,
                "evals": 0,
                "error": "simulated peer crash",
                "numenomics_git_sha": "deadbeef1234",
                "worker_sha256": "b" * 64,
            }
        rng = np.random.default_rng(cell.seed * 19 + 1)
        ref = pack.get_target(cell.case_id).load_reference_target()
        flat = ref.chains.reshape(-1, ref.chains.shape[-1])
        draws = flat[rng.integers(0, len(flat), size=(2, 100))]
        return {
            "status": "ok",
            "draws": draws,
            "constrained": True,
            "wall_seconds": 0.1,
            "evals": 300,
            "numenomics_git_sha": "deadbeef1234",
            "worker_sha256": "b" * 64,
        }

    dir_crash = tmp_path / "shards_peer_crash"
    dir_crash.mkdir()
    crash_shard_doc = {
        **{k: v for k, v in p_crash.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(p_crash, 0)],
    }
    res_crash = co.run_worker(
        crash_shard_doc,
        tmp_path / "work_peer_crash",
        method_runner=_crashing_peer_runner,
        probe=lambda: 0.05,
        pairs=[(0, 1)],
    )
    (dir_crash / "shard_000.json").write_bytes(co.dump_run(res_crash))
    compute_raw_shard_checksums(dir_crash)
    with pytest.raises(ValueError, match="runtime failure"):
        co.collect(p_crash, [res_crash], require_complete=False, shard_dir=dir_crash)
    with pytest.raises(ProvenanceError, match="cannot permit peer failures on private holdout plans"):
        co.collect(p_crash, [res_crash], require_complete=False, allow_peer_failures=True, shard_dir=dir_crash)


# ---------------------------------------------------------------------------
# 4. 4-Point Provenance Contract (Anti-P0-1, Anti-P0-2, Anti-P0-3 / B3 / B4)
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

    with pytest.raises(ProvenanceError, match="duplicate release_batch_id"):
        append_eval_ledger(
            pack_dir,
            {
                "release_batch_id": "v09-batch-002",
                "numenomics_git_sha": "1234567890abcdef",
                "split": PRIMARY_PRIVATE_SPLIT,
            },
        )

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

    ledger_path = pack_dir / EVAL_LEDGER_RELPATH
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["split"] = "dev"
    lines[0] = json.dumps(tampered)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="tamper detected"):
        read_eval_ledger(pack_dir)


def test_anti_p0_2_validate_release_batch_enforces_sha_worker_engine_window_and_anti_stitching() -> None:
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
    report = validate_release_batch([s0, s1], expected_shards=[0, 1])
    assert report.valid is True
    assert report.release_batch_id == "batch-2026-12-29"
    assert report.numenomics_git_sha == "a1b2c3d4e5f6"
    assert report.worker_sha256 == "a" * 64
    assert report.n_shards == 2
    assert report.window_hours == pytest.approx(6.0)

    # B4: Missing shard vs expected_shards fails closed.
    with pytest.raises(ProvenanceError, match="incomplete or mismatched shard set"):
        validate_release_batch([s0], expected_shards=[0, 1])

    # B4: Missing worker_sha256 fails closed by default.
    s0_no_wsha = _make_shard_doc(
        shard=0,
        release_batch_id="batch-2026-12-29",
        git_sha="a1b2c3d4e5f6",
        started_at=t0,
        completed_at=t0 + timedelta(hours=1),
        seed=0,
        worker_sha256=None,
    )
    with pytest.raises(ProvenanceError, match="missing required worker_sha256"):
        validate_release_batch([s0_no_wsha])

    # B4: Per-row engine_sha or worker_sha256 mismatch fails closed.
    s0_bad_engine = json.loads(json.dumps(s0))
    s0_bad_engine["rows"][0]["engine_sha"] = "99999999aaaa"
    with pytest.raises(ProvenanceError, match="mixed numenomics_git_sha/engine_sha"):
        validate_release_batch([s0_bad_engine])

    s0_bad_row_wsha = json.loads(json.dumps(s0))
    s0_bad_row_wsha["rows"][0]["worker_sha256"] = "c" * 64
    with pytest.raises(ProvenanceError, match="mixed worker_sha256 inside shard"):
        validate_release_batch([s0_bad_row_wsha])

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

    # Stitched single-peer shards fail closed.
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


def test_b3_anti_p0_3_recomputes_drift_blocks_quarantine_bypass_and_wipe(tmp_path: Path) -> None:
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

    # 2. B3: Spoofed low `drift: 0.01` when raw before_s/after_s gives 0.18 MUST FAIL CLOSED!
    spoof_dir = tmp_path / "spoof_drift"
    spoof_dir.mkdir()
    spoofed = _make_shard_doc(
        shard=0,
        release_batch_id="b_spoof",
        git_sha="abcdef1234",
        started_at=t0,
        completed_at=t0 + timedelta(minutes=10),
        drift=0.01,
        before_s=1.0,
        after_s=1.18,
        quarantined=False,
    )
    (spoof_dir / "shard_000.json").write_text(json.dumps(spoofed), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="calibration.drift mismatch"):
        compute_raw_shard_checksums(spoof_dir)
    with pytest.raises(ProvenanceError, match="calibration.drift mismatch"):
        validate_release_batch([spoofed])

    # 3. B3: Unflagged quarantine bypass (recomputed 0.08 > 0.05 with quarantined=False, even with inflated limit!) FAILS CLOSED!
    bypass_dir = tmp_path / "bypass_q"
    bypass_dir.mkdir()
    unflagged = _make_shard_doc(
        shard=0,
        release_batch_id="b_unflagged",
        git_sha="abcdef1234",
        started_at=t0,
        completed_at=t0 + timedelta(minutes=10),
        drift=0.08,
        before_s=1.0,
        after_s=1.08,
        quarantined=False,
    )
    unflagged["calibration"]["limit"] = 0.50
    (bypass_dir / "shard_000.json").write_text(json.dumps(unflagged), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="unflagged quarantine bypass"):
        compute_raw_shard_checksums(bypass_dir)
    with pytest.raises(ProvenanceError, match="unflagged quarantine bypass"):
        validate_release_batch([unflagged])

    # 4. B3: Missing before_s/after_s calibration timings FAILS CLOSED!
    missing_cal = json.loads(json.dumps(unflagged))
    missing_cal["calibration"] = {"drift": 0.01}
    with pytest.raises(ProvenanceError, match="missing numeric before_s/after_s"):
        validate_release_batch([missing_cal])

    # 5. Valid shard dir (one clean, one quarantined with drift 0.08 <= 0.15) seals write-once.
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

    reverified = verify_raw_shard_checksums(
        shard_dir,
        expected_files=[shard_dir / "shard_000.json", shard_dir / "shard_001.json"],
    )
    assert reverified.verified_existing is True

    # Subset expected_files mismatch fails closed!
    with pytest.raises(ProvenanceError, match="collected shard set mismatch"):
        verify_raw_shard_checksums(shard_dir, expected_files=[shard_dir / "shard_000.json"])

    # Silent quarantine wiping fails closed!
    (shard_dir / "shard_001.json").unlink()
    with pytest.raises(ProvenanceError, match="silent quarantine wiping detected"):
        compute_raw_shard_checksums(shard_dir)

    # Restoring a tampered shard_001.json (with quarantined=False) fails closed!
    tampered_q = {**q_shard, "quarantined": False}
    (shard_dir / "shard_001.json").write_text(json.dumps(tampered_q), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="unflagged quarantine bypass"):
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
    batch_rep = validate_release_batch([ok_shard, q_shard], expected_shards=[0, 1])
    checksum_man = verify_raw_shard_checksums(shard_dir)
    receipt = build_release_provenance_receipt(
        ledger_record=ledger_rec,
        batch_report=batch_rep,
        checksum_manifest=checksum_man,
        pack_summary=pack.summary_dict(),
        pack_dir=pack_dir,
    )
    assert receipt["prior_private_eval_count"] == 0
    assert receipt["total_private_eval_count"] == 1
    assert receipt["split_private_eval_count"] == 1
    assert receipt["ledger_head_sha256"] == ledger_rec.entry_sha256
    assert receipt["release_batch_id"] == "b2"
    assert receipt["raw_shard_checksums"]["quarantined_shards"] == ["shard_001.json"]
    assert receipt["private_pack"]["pack_id"] == "private_holdout_v09_test"

    # Multi-split ledger: a run on another split plus a later rerun on the primary split must
    # keep total_private_eval_count >= prior_private_eval_count + 1 across ALL splits while
    # split_private_eval_count tracks the per-split count and ledger_head_sha256 tracks the tip.
    other_split_rec = append_eval_ledger(
        pack_dir,
        {
            "release_batch_id": "b3-other-split",
            "numenomics_git_sha": "abcdef1234",
            "split": "private_eval_salted",
        },
    )
    later_rec = append_eval_ledger(
        pack_dir,
        {
            "release_batch_id": "b4-later-rerun",
            "numenomics_git_sha": "abcdef1234",
            "split": PRIMARY_PRIVATE_SPLIT,
        },
    )
    assert other_split_rec.prior_private_eval_count == 1
    assert later_rec.prior_private_eval_count == 2
    receipt_after_rerun = build_release_provenance_receipt(
        ledger_record=ledger_rec,
        batch_report=batch_rep,
        checksum_manifest=checksum_man,
        pack_summary=pack.summary_dict(),
        pack_dir=pack_dir,
    )
    assert receipt_after_rerun["prior_private_eval_count"] == 0
    assert receipt_after_rerun["total_private_eval_count"] == 3
    assert receipt_after_rerun["split_private_eval_count"] == 2
    assert receipt_after_rerun["total_private_eval_count"] >= receipt_after_rerun["prior_private_eval_count"] + 1
    assert receipt_after_rerun["ledger_entry_sha256"] == ledger_rec.entry_sha256
    assert receipt_after_rerun["ledger_head_sha256"] == later_rec.entry_sha256
    assert receipt_after_rerun["ledger_head_sha256"] != receipt_after_rerun["ledger_entry_sha256"]

    # Even when collecting the later run (prior=2), total_private_eval_count=3 >= prior+1 (never prior=2, total=2!).
    later_shards = [
        {**ok_shard, "release_batch_id": "b4-later-rerun"},
        {**q_shard, "release_batch_id": "b4-later-rerun"},
    ]
    later_batch_rep = validate_release_batch(later_shards, expected_shards=[0, 1])
    receipt_later = build_release_provenance_receipt(
        ledger_record=later_rec,
        batch_report=later_batch_rep,
        checksum_manifest=checksum_man,
        pack_summary=pack.summary_dict(),
        pack_dir=pack_dir,
    )
    assert receipt_later["prior_private_eval_count"] == 2
    assert receipt_later["total_private_eval_count"] == 3
    assert receipt_later["split_private_eval_count"] == 2
    assert receipt_later["total_private_eval_count"] >= receipt_later["prior_private_eval_count"] + 1


# ---------------------------------------------------------------------------
# 5. Public Repo Zero-Leak Integrity Guard (all text files, case-insensitive, prefixed)
# ---------------------------------------------------------------------------


def test_zero_leak_guard_catches_leaks_across_all_text_files_and_case_variants(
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

    leaked_id = "priv" + "_secret_funnel"

    # Case-insensitive + prefixed IDs (`PRIV_*`, `pdb_priv_*`) across ANY text file type (.ipynb, .csv, .html, .tsx, .log, Dockerfile, upstream/).
    test_cases = [
        ("notebooks/demo.ipynb", json.dumps({"cells": [{"source": [leaked_id.upper()]}]})),
        ("results/table.csv", f"model,score\npdb_{leaked_id},1.0\n"),
        ("web/page.html", f"<div>{leaked_id}</div>\n"),
        ("web/view.tsx", f"const x = '{leaked_id.upper()}';\n"),
        ("logs/run.log", f"running PDB_{leaked_id.upper()}\n"),
        ("Dockerfile", f"ENV TARGET={leaked_id}\n"),
        ("upstream/notes.md", f"leaked: {leaked_id}\n"),
    ]
    for rel_str, content in test_cases:
        f = tmp_path / rel_str
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content, encoding="utf-8")
        probs = mod.check_private_holdout_zero_leak()
        assert any("private target ID leak" in p and rel_str in p for p in probs), f"missed leak in {rel_str}: {probs}"
        f.unlink()

    # Even in an allowlisted test file, a real non-priv_test_* ID fails closed!
    (tmp_path / "tests" / "test_private_pack_and_provenance.py").write_text(
        f'REAL_LEAK = "pdb_{leaked_id}"\n',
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

    # Leaked reference_npz_sha256 in single-quoted, double-quoted, YAML, or docs/ files fails closed!
    fake_hash = hashlib.sha256(b"private-npz-bytes").hexdigest()
    for rel_str, body in (
        ("apin_eval/hash_leak.json", json.dumps({"reference_npz_sha256": fake_hash})),
        ("apin_eval/hash_leak.py", f"H = {{'reference_npz_sha256': '{fake_hash}'}}\n"),
        ("apin_eval/hash_leak.yaml", f"reference_npz_sha256: '{fake_hash}'\n"),
        ("docs/protocol_notes.md", f'example: "reference_npz_sha256": "{fake_hash}"\n'),
    ):
        f = tmp_path / rel_str
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body, encoding="utf-8")
        problems_hash = mod.check_private_holdout_zero_leak(forbidden_npz_hashes=[fake_hash])
        assert any("reference_npz_sha256 digest leaked" in p for p in problems_hash), f"missed {rel_str}: {problems_hash}"
        assert any("SHA-256 hash leaked" in p for p in problems_hash)
        f.unlink()

    # UTF-16 encoded files (with BOM and BOM-less LE/BE) containing leaked private IDs are caught!
    for rel_str, enc in (
        ("notes/utf16_bom.txt", "utf-16"),
        ("notes/utf16_le.txt", "utf-16-le"),
        ("notes/utf16_be.txt", "utf-16-be"),
    ):
        f = tmp_path / rel_str
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(f"leaked model identifier: {leaked_id}\n".encode(enc))
        probs_u16 = mod.check_private_holdout_zero_leak()
        assert any("private target ID leak" in p and rel_str in p for p in probs_u16), f"missed {enc} leak: {probs_u16}"
        f.unlink()


def test_run_worker_private_shard_primes_referees_after_pre_run_ledger_and_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anti-P0-1 ordering: private pre_run ledger precedes referee priming, which precedes calibration probe."""
    import os

    from apin_eval import provenance as prov_mod

    pack_dir = tmp_path / "pack_order"
    _build_synthetic_pack(pack_dir, include_salted=False, include_logz=False)
    pack = load_private_pack(pack_dir)
    assert pack is not None

    plan = co.make_plan(
        ["priv_test_alpha"],
        ["good_peer"],
        split=PRIMARY_PRIVATE_SPLIT,
        pack_dir=pack_dir,
        n_seeds=1,
        n_shards=1,
        n_draws=100,
        n_null=20,
        release_batch_id="batch-ref-prime-order-001",
        numenomics_git_sha="deadbeef1234",
    )
    shard = {
        **{k: v for k, v in plan.items() if k not in ("cells", "shards")},
        "shard": 0,
        "cells": [c.to_json() for c in co.shard_cells(plan, 0)],
    }

    events: list[str] = []
    real_ensure = prov_mod.ensure_eval_ledger_entry
    real_ref_get = co.RefereeCache.get

    def tracking_ensure(pdir: Any, entry: Any) -> Any:
        rec = real_ensure(pdir, entry)
        events.append(f"ledger:{entry['phase']}")
        return rec

    def tracking_ref_get(self: co.RefereeCache, case_id: str) -> Any:
        was_cached = case_id in self._refs
        assert len(read_eval_ledger(pack_dir)) == 1
        events.append(f"{'ref_hit' if was_cached else 'ref_prime'}:{case_id}")
        return real_ref_get(self, case_id)

    monkeypatch.setattr(prov_mod, "ensure_eval_ledger_entry", tracking_ensure)
    monkeypatch.setattr(co.RefereeCache, "get", tracking_ref_get)

    probe_calls = {"n": 0}

    def probe_fn() -> float:
        probe_calls["n"] += 1
        events.append("probe:before" if probe_calls["n"] == 1 else "probe:after")
        return 0.05

    def runner_fn(cell: co.Cell, _sdoc: Any, _bdir: Path, _cpus: Any) -> dict[str, Any]:
        events.append(f"runner:{cell.method}")
        ref = pack.get_target(cell.case_id).load_reference_target()
        flat = ref.chains.reshape(-1, ref.chains.shape[-1])
        draws = flat[np.random.default_rng(7).integers(0, len(flat), size=(2, 50))]
        return {
            "status": "ok",
            "draws": draws,
            "constrained": True,
            "wall_seconds": 0.05,
            "evals": 200,
            "numenomics_git_sha": "deadbeef1234",
            "worker_sha256": "b" * 64,
        }

    allowed_cpu = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    res = co.run_worker(
        shard,
        tmp_path / "work_order",
        method_runner=runner_fn,
        probe=probe_fn,
        pairs=[(allowed_cpu, None)],
        thermal_sys_root=tmp_path / "no_sys",
    )
    assert res["provenance"]["prior_private_eval_count"] == 0
    assert events == [
        "ledger:pre_run",
        "ref_prime:priv_test_alpha",
        "probe:before",
        "runner:good_peer",
        "ref_hit:priv_test_alpha",
        "probe:after",
    ]
