"""Host-side sealed verification driver.

The host holds the tier salt (`APIN_SEALED_HOLDOUT_SALT` for the crown tier,
`APIN_COMMUNITY_SALT` for the community tier) and the Referee v2 key derived from it. Only
salted Stan bundles and the submission leave the host. The untrusted side
(`harness.verify_runner`, locally in a scrubbed subprocess or on a Colab VM) returns
`draws.bin` + `manifest.json` in the sampled `z` space. The host maps `z -> u` with the
bundle receipt and scores with Referee v2. Nothing secret appears in the report; it carries
`salt_id` and the referee `seed_id` only.

Remote Colab sessions are stopped by name (`colab stop -s <session>`), never with `--all`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import verify_policy

REPORT_SCHEMA = "apin.verify_report.v1"
APIN_ROOT = Path(__file__).resolve().parent.parent
CROWN_CASES: tuple[str, ...] = ("exact_funnel_10d", "student_t_mix_10d", "ill_cond_gaussian_100d")


def referee_secret_for(salt: str, tier: str) -> Any:
    """Referee v2 key for a tier, derived from (and as secret as) the tier salt."""
    from apin_eval.referee_v2 import RefereeSecret

    return RefereeSecret(hmac.new(salt.encode("utf-8"), f"apin-referee-v2:{tier}".encode(), hashlib.sha256).digest())


@dataclass(frozen=True)
class VerifyBlock:
    case_id: str
    block_seed: int
    replicate_seeds: tuple[int, ...]


def default_blocks(case_ids: Sequence[str], n_reps: int, *, base_block: int = 0) -> list[VerifyBlock]:
    return [VerifyBlock(c, base_block + i, tuple(range(1000 * (base_block + i) + 1, 1000 * (base_block + i) + 1 + n_reps))) for i, c in enumerate(case_ids)]


def prepare_bundles(tier: str, blocks: Sequence[VerifyBlock], out_root: Path | str, *, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Materialize salted bundles under `out_root/<case>__b<block>/`. Returns receipts (host only)."""
    from apin_eval.frontier_stan import materialize_salted_frontier_bundle

    salt = verify_policy.resolve_tier_salt(tier, env)
    root = Path(out_root)
    receipts = {}
    for b in blocks:
        key = f"{b.case_id}__b{b.block_seed}"
        receipts[key] = materialize_salted_frontier_bundle(b.case_id, salt, b.block_seed, root / key)
    return receipts


def run_local_scrubbed(
    bundle_dir: Path,
    submission: Path,
    out_dir: Path,
    *,
    case_id: str,
    seed: int,
    n_draws: int,
    max_evals: int,
    max_seconds: float,
    backend: str = "mirror",
    n_chains: int = 1,
    timeout: float = 600.0,
    worker_cpu: int | None = None,
    broker_cpu: int | None = None,
    sandbox: str = "strict",
) -> dict[str, Any]:
    """Run `harness.verify_runner` in a subprocess with an allowlisted, secret-free environment."""
    env = verify_policy.scrubbed_env(threads=1)
    env["PYTHONPATH"] = str(APIN_ROOT)
    cmd = [
        sys.executable,
        "-m",
        "harness.verify_runner",
        "--bundle",
        str(bundle_dir),
        "--submission",
        str(submission),
        "--out",
        str(out_dir),
        "--case-id",
        case_id,
        "--backend",
        backend,
        "--max-draws",
        str(n_draws),
        "--max-evals",
        str(max_evals),
        "--max-seconds",
        str(max_seconds),
        "--n-chains",
        str(n_chains),
        "--seed",
        str(seed),
        "--sandbox",
        sandbox,
    ]
    if backend == "broker":
        cmd += ([] if worker_cpu is None else ["--worker-cpu", str(worker_cpu)]) + ([] if broker_cpu is None else ["--broker-cpu", str(broker_cpu)])
    p = subprocess.run(cmd, env=env, cwd=str(APIN_ROOT), capture_output=True, text=True, timeout=timeout)
    if not (Path(out_dir) / "manifest.json").is_file():
        raise RuntimeError(f"verify_runner produced no manifest (exit {p.returncode}): {p.stderr[-2000:]}")
    return json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))


def score_runs(tier: str, receipts: Mapping[str, Any], run_dirs: Mapping[str, Sequence[Path]], *, n_draws: int, env: Mapping[str, str] | None = None, n_null: int = 400) -> dict[str, Any]:
    """Referee v2 verdicts + Bias-ESS per block from runner outputs. Report holds no secrets."""
    from apin_eval.frontier_stan import _canonical_target
    from apin_eval.referee_v2 import aggregate_reliability, build_exact_referee, judge_run, run_diagnostics

    from .verify_runner import read_run

    salt = verify_policy.resolve_tier_salt(tier, env)
    secret = referee_secret_for(salt, tier)
    blocks_out: dict[str, Any] = {}
    referees: dict[str, Any] = {}
    for key, rec in receipts.items():
        if rec.case_id not in referees:
            referees[rec.case_id] = build_exact_referee(rec.case_id, _canonical_target(rec.case_id), n_draws, secret, seed=int.from_bytes(hashlib.sha256(salt.encode()).digest()[:4], "little"), n_null=n_null)
        ref = referees[rec.case_id]
        verdicts = []
        runs = []
        for d in run_dirs.get(key, ()):
            man, draws, lw = read_run(d)
            if man.get("bundle_sha256") is None:
                raise ValueError(f"{d}: manifest has no bundle hash")
            if man["status"] == "ok" and draws is not None:
                u = rec.z_to_u(draws.reshape(-1, draws.shape[-1])).reshape(draws.shape)
                diag_meta = man.get("diagnostics") if isinstance(man.get("diagnostics"), Mapping) else {}
                divs = man.get("divergences")
                if divs is None:
                    divs = diag_meta.get("divergences", diag_meta.get("n_divergent"))
                # The manifest does not say whether weights are one-shot or incremental, so they get no k-hat test.
                v = judge_run(ref.evaluate_run(u, lw), run_diagnostics(u, lw, divergences=divs, incremental_weights=True))
            elif man["status"] == "abstain":
                v = ref.evaluate_run(None, None, abstain=True, abstain_reason=man.get("abstain_reason"))
            else:
                v = ref.evaluate_run(None, None, abstain_reason=f"{man['status']}: {man.get('error') or ''}"[:300])
            verdicts.append(v)
            runs.append({"seed": man["seed"], "status": man["status"], "wall_seconds": man["wall_seconds"], "oracle_counts": man["oracle_counts"], "verdict": _verdict_public(v)})
        bias = ref.bias_ess(verdicts).to_json() if verdicts else None
        rel = aggregate_reliability([v.reliability for v in verdicts] + ([bias["reliability"]] if bias else []))
        blocks_out[key] = {"case_id": rec.case_id, "block_seed": rec.block_seed, "salt_id": rec.salt_id, "runs": runs, "bias_ess": bias, "reliability": rel}
    return {
        "schema": REPORT_SCHEMA,
        "tier": tier,
        "referee_seed_id": secret.seed_id,
        "n_draws": int(n_draws),
        "blocks": blocks_out,
        "reliability": aggregate_reliability([b["reliability"] for b in blocks_out.values()]) if blocks_out else "silent_fail",
    }


def _verdict_public(v: Any) -> dict[str, Any]:
    return {"status": v.status, "rung": v.rung, "n_rung": v.n_rung, "n_rel": v.n_rel, "reliability": v.reliability, "reason": v.reason}


def verify_local(
    submission: Path | str,
    *,
    tier: str = "community",
    case_ids: Sequence[str] = CROWN_CASES,
    n_reps: int = 4,
    n_draws: int = 1000,
    max_evals: int = 200_000,
    max_seconds: float = 120.0,
    backend: str = "mirror",
    work_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    n_null: int = 400,
    sandbox: str = "strict",
) -> dict[str, Any]:
    """Full local loop: salted bundles -> scrubbed runner subprocesses -> Referee v2 report."""
    wd = Path(work_dir or tempfile.mkdtemp(prefix="apin-verify-"))
    blocks = default_blocks(case_ids, n_reps)
    receipts = prepare_bundles(tier, blocks, wd / "bundles", env=env)
    run_dirs: dict[str, list[Path]] = {}
    for b in blocks:
        key = f"{b.case_id}__b{b.block_seed}"
        for s in b.replicate_seeds:
            out = wd / "runs" / key / f"seed{s}"
            run_local_scrubbed(receipts[key].out_dir, Path(submission), out, case_id=b.case_id, seed=s, n_draws=n_draws, max_evals=max_evals, max_seconds=max_seconds, backend=backend, sandbox=sandbox)
            run_dirs.setdefault(key, []).append(out)
    return score_runs(tier, receipts, run_dirs, n_draws=n_draws, env=env, n_null=n_null)


# ---------------------------------------------------------------------------
# Remote (Colab) execution: only bundles + submission leave the host
# ---------------------------------------------------------------------------


def remote_runner_source(jobs: Sequence[Mapping[str, Any]], *, backend: str, sandbox: str = "process") -> str:
    """Kernel source for `colab exec`. Linted: no Drive, no userdata, no secret env names.

    With the broker or BridgeStan backend the VM installs BridgeStan, and for the broker it builds
    `apin-broker` from the shipped crate sources before any job runs.
    """
    prepare = ""
    if backend in ("broker", "bridgestan"):
        prepare += "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bridgestan==2.9.0'], check=True)\n"
    if backend == "broker":
        prepare += (
            "import os, shutil\n"
            "cargo = shutil.which('cargo') or os.path.expanduser('~/.cargo/bin/cargo')\n"
            "if not os.path.exists(cargo):\n"
            "    subprocess.run('curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal', shell=True, check=True)\n"
            "subprocess.run([cargo, 'build', '--release', '-p', 'apin-broker'], cwd=root + '/apin', check=True)\n"
        )
    return (
        "import json, os, subprocess, sys, tarfile\n"
        "root = '/content/apin_verify'\n"
        "os.makedirs(root, exist_ok=True)\n"
        "with tarfile.open('/content/apin_verify_payload.tgz') as tf:\n"
        "    tf.extractall(root)\n"
        + prepare +
        "sys.path.insert(0, root + '/apin')\n"
        "from importlib import import_module\n"
        "env = import_module('harness.verify_policy').scrubbed_env(threads=1)\n"
        "env['PYTHONPATH'] = root + '/apin'\n"
        f"jobs = json.loads({json.dumps(json.dumps(list(jobs)))})\n"
        "for j in jobs:\n"
        "    cmd = [sys.executable, '-m', 'harness.verify_runner', '--bundle', root + '/' + j['bundle'], '--submission', root + '/submission.py',\n"
        "           '--out', root + '/out/' + j['out'], '--case-id', j['case_id'], '--seed', str(j['seed']), '--max-draws', str(j['n_draws']),\n"
        f"           '--max-evals', str(j['max_evals']), '--max-seconds', str(j['max_seconds']), '--backend', {backend!r}, '--sandbox', {sandbox!r}]\n"
        "    p = subprocess.run(cmd, env=env, cwd=root + '/apin', capture_output=True, text=True)\n"
        "    print(j['out'], p.returncode, p.stdout.strip()[-300:])\n"
        "subprocess.run(['tar', 'czf', '/content/apin_verify_out.tgz', '-C', root, 'out'], check=True)\n"
    )


def verify_remote_colab(
    submission: Path | str,
    *,
    session: str,
    config: Path | str | None = None,
    tier: str = "community",
    case_ids: Sequence[str] = CROWN_CASES,
    n_reps: int = 4,
    n_draws: int = 1000,
    max_evals: int = 200_000,
    max_seconds: float = 120.0,
    backend: str = "mirror",
    work_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    n_null: int = 400,
    timeout: float = 1800.0,
    dry_run: bool = False,
    sandbox: str = "process",
) -> dict[str, Any]:
    """Run the zero-secret runner on a named Colab session, score locally, stop only that session."""
    from apin_eval.eval_orchestrator import RUNNER_PACK, ColabSession, pack_apin, run_cmd

    sess = ColabSession(session, Path(config) if config else None)
    wd = Path(work_dir or tempfile.mkdtemp(prefix="apin-verify-remote-"))
    blocks = default_blocks(case_ids, n_reps)
    receipts = prepare_bundles(tier, blocks, wd / "payload" / "bundles", env=env)
    jobs = [
        {"bundle": f"bundles/{b.case_id}__b{b.block_seed}", "out": f"{b.case_id}__b{b.block_seed}/seed{s}", "case_id": b.case_id, "seed": s, "n_draws": n_draws, "max_evals": max_evals, "max_seconds": max_seconds}
        for b in blocks
        for s in b.replicate_seeds
    ]
    src = remote_runner_source(jobs, backend=backend, sandbox=sandbox)
    verify_policy.require_clean_source(src, label="verify-remote kernel source")
    payload = wd / "payload"
    (payload / "submission.py").write_bytes(Path(submission).read_bytes())
    keep = RUNNER_PACK + (("Cargo.toml", "Cargo.lock", "crates") if backend == "broker" else ())
    spine = pack_apin(APIN_ROOT, wd / "apin.tgz", keep=keep)  # runner code only: no tests, no models
    with tarfile.open(spine) as tf:
        tf.extractall(payload, filter="data")
    tgz = wd / "payload.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        for p in sorted(payload.iterdir()):
            tf.add(p, arcname=p.name)
    _assert_payload_has_no_salt(tgz, tier, env)
    src_file = wd / "kernel.py"
    src_file.write_text(src, encoding="utf-8")
    steps = [
        sess.new_cmd(high_mem=True),
        sess.upload_cmd(tgz, "/content/apin_verify_payload.tgz"),
        sess.exec_cmd(src_file, timeout=timeout),
        sess.download_cmd("/content/apin_verify_out.tgz", wd / "out.tgz"),
    ]
    if dry_run:
        return {"commands": steps + [sess.stop_cmd()], "jobs": jobs, "work_dir": str(wd)}
    try:
        for cmd in steps:
            run_cmd(cmd, timeout=timeout + 300)
    finally:
        run_cmd(sess.stop_cmd(), timeout=120, check=False)
    with tarfile.open(wd / "out.tgz") as tf:
        tf.extractall(wd, filter="data")
    run_dirs: dict[str, list[Path]] = {}
    for j in jobs:
        run_dirs.setdefault(j["out"].split("/")[0], []).append(wd / "out" / j["out"])
    return score_runs(tier, receipts, run_dirs, n_draws=n_draws, env=env, n_null=n_null)


def _assert_payload_has_no_salt(tgz: Path, tier: str, env: Mapping[str, str] | None) -> None:
    """Defense in depth: no configured tier salt bytes may appear anywhere in the outgoing payload."""
    e = os.environ if env is None else env
    # Always validate the active tier (enforces presence/separation rules).
    active = verify_policy.resolve_tier_salt(tier, env)
    salts: list[tuple[str, bytes]] = [(tier, active.encode("utf-8"))]
    # Also check any other configured tier salt present in env (defense in depth).
    for other_tier, name in verify_policy.TIER_SALT_ENV.items():
        if other_tier == tier:
            continue
        val = e.get(name, "")
        if len(val.encode("utf-8")) >= verify_policy.MIN_SALT_BYTES:
            salts.append((other_tier, val.encode("utf-8")))
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            data = f.read()
            for salt_tier, salt_bytes in salts:
                if salt_bytes in data:
                    raise verify_policy.PolicyViolation(f"payload member {m.name} contains the {salt_tier} salt")


def write_report(report: Mapping[str, Any], out: Path | str) -> Path:
    p = Path(out)
    p.write_text(json.dumps(report, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)) + "\n", encoding="utf-8")
    return p


__all__ = [
    "CROWN_CASES",
    "REPORT_SCHEMA",
    "VerifyBlock",
    "default_blocks",
    "prepare_bundles",
    "referee_secret_for",
    "remote_runner_source",
    "run_local_scrubbed",
    "score_runs",
    "verify_local",
    "verify_remote_colab",
    "write_report",
]

