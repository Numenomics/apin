"""Pass 4B: offline prebuilt libraries, the Harbor v2 verifier, the v2 trial loop and verify-next,
and the retired v1 code staying retired.

The cold offline smoke runs harbor/verify.py the way tests/test.sh does (`python -I`), in a new
network and mount namespace (`unshare -rmn`: no network at all), with $APIN_PREBUILT_DIR set,
$BRIDGESTAN pointing at a path that does not exist and the BridgeStan tree's TBB directory hidden
under an empty tmpfs, so a model can load only from the prebuilt libraries and their runtime.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness import autoresearch, cli, flywheel, real_gate, stan_library, v2_eval, v2_fingerprint
from harness.models import ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_fakes import bind_everything, fake_report  # noqa: E402

SP = Path(__file__).resolve().parent
DIGEST_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")  # flywheel/src/index.ts DIGEST_RE
FAKE_DIGEST = "ab" * 32


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_verify():
    spec = importlib.util.spec_from_file_location("apin_harbor_verify_pass4", ROOT / "harbor" / "verify.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. stan_library.library(): explicit library, prebuilt directory, never a silent build
# ---------------------------------------------------------------------------

def _prebuilt(tmp_path: Path, stan: Path, so_bytes: bytes = b"\x7fELF fake") -> Path:
    pdir = tmp_path / "prebuilt"
    pdir.mkdir()
    so = pdir / f"{stan.stem}_model.so"
    so.write_bytes(so_bytes)
    # A real shared object for the runtime slot: library() dlopens it before returning.
    import ctypes.util
    libm = Path(ctypes.util.find_library("m") or "libm.so.6")
    libm = libm if libm.is_absolute() else next(Path(p) / libm for p in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib64", "/usr/lib64") if (Path(p) / libm).exists())
    shutil.copyfile(libm, pdir / "libtbb.so.2")
    (pdir / "manifest.json").write_text(json.dumps({
        "schema": 1, "bridgestan": {"package": "2.9.0", "tree": {"Makefile": "x"}},
        "runtime": {"libtbb.so.2": _sha(pdir / "libtbb.so.2")},
        "models": {stan.stem: {"file": so.name, "stan_sha256": _sha(stan), "so_sha256": _sha(so)}}}))
    return pdir


def test_library_resolves_so_path_then_prebuilt_and_never_calls_tree(tmp_path, monkeypatch):
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ normal(0, 1); }\n")

    def no_tree(*a, **k):
        raise AssertionError("tree() must not be called")

    monkeypatch.setattr(stan_library, "tree", no_tree)
    monkeypatch.delenv(stan_library.PREBUILT_ENV, raising=False)
    explicit = tmp_path / "explicit_model.so"
    explicit.write_bytes(b"\x7fELF")
    assert stan_library.library(stan, tmp_path, so_path=explicit) == explicit.resolve()
    with pytest.raises(RuntimeError, match="no shared library"):
        stan_library.library(stan, tmp_path, so_path=tmp_path / "missing.so")

    pdir = _prebuilt(tmp_path, stan)
    monkeypatch.setenv(stan_library.PREBUILT_ENV, str(pdir))
    assert stan_library.library(stan, tmp_path) == pdir / "m_model.so"
    # The release fingerprint names the build host's BridgeStan, read from the manifest.
    assert v2_fingerprint.bridgestan_identity() == {"package": "2.9.0", "tree": {"Makefile": "x"}}
    # Another model, a changed .stan file or a tampered library is an error, never a rebuild.
    other = tmp_path / "other.stan"
    other.write_text("parameters { real y; } model { y ~ normal(0, 1); }\n")
    with pytest.raises(RuntimeError, match="no prebuilt library for other"):
        stan_library.library(other, tmp_path)
    (pdir / "m_model.so").write_bytes(b"\x7fELF tampered")
    with pytest.raises(RuntimeError, match="does not match its manifest"):
        stan_library.library(stan, tmp_path)
    stan.write_text("parameters { real x; } model { x ~ normal(1, 1); }\n")
    with pytest.raises(RuntimeError, match="built from another"):
        stan_library.library(stan, tmp_path)
    (pdir / "manifest.json").write_text("{}")
    with pytest.raises(RuntimeError, match="prebuilt library manifest"):
        stan_library.library(stan, tmp_path)
    # Without a prebuilt directory, library() builds from a source tree.
    monkeypatch.delenv(stan_library.PREBUILT_ENV)
    with pytest.raises(AssertionError, match="tree"):
        stan_library.library(stan, tmp_path)


@pytest.mark.parametrize("damage", ["no_identity", "no_runtime", "bad_runtime_sha", "no_stan_sha", "no_so_sha",
                                    "wrong_file", "runtime_missing", "runtime_tampered", "stan_unreadable"])
def test_prebuilt_provenance_is_required_in_full(tmp_path, monkeypatch, damage):
    """A manifest without the builder's identity, a runtime record or both SHA-256 values, a missing
    or tampered runtime library or an unreadable .stan file is a setup error, never a load."""
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ normal(0, 1); }\n")
    pdir = _prebuilt(tmp_path, stan)
    monkeypatch.setenv(stan_library.PREBUILT_ENV, str(pdir))
    monkeypatch.setattr(stan_library, "_LOADED_RUNTIME", {})
    man = json.loads((pdir / "manifest.json").read_text())
    entry = man["models"]["m"]
    if damage == "no_identity":
        man.pop("bridgestan")
    elif damage == "no_runtime":
        man.pop("runtime")
    elif damage == "bad_runtime_sha":
        man["runtime"]["libtbb.so.2"] = "x"
    elif damage == "no_stan_sha":
        entry.pop("stan_sha256")
    elif damage == "no_so_sha":
        entry["so_sha256"] = None
    elif damage == "wrong_file":
        entry["file"] = "../evil.so"
    elif damage == "runtime_missing":
        (pdir / "libtbb.so.2").unlink()
    elif damage == "runtime_tampered":
        (pdir / "libtbb.so.2").write_bytes(b"\x7fELF other")
    elif damage == "stan_unreadable":
        stan.unlink()
    (pdir / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(RuntimeError):
        stan_library.library(stan, tmp_path)
    if damage in ("no_identity", "no_runtime"):
        assert "prebuilt" in json.dumps(v2_fingerprint.bridgestan_identity())  # the digest says unavailable


def test_a_runtime_library_changed_after_loading_is_refused(tmp_path, monkeypatch):
    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ normal(0, 1); }\n")
    pdir = _prebuilt(tmp_path, stan)
    monkeypatch.setenv(stan_library.PREBUILT_ENV, str(pdir))
    monkeypatch.setattr(stan_library, "_LOADED_RUNTIME", {})
    stan_library.library(stan, tmp_path)
    man = json.loads((pdir / "manifest.json").read_text())
    # Swap in a new file (a new inode): rewriting a mapped, loaded library in place raises SIGBUS.
    (pdir / "swapped").write_bytes(b"\x7fELF swapped")
    os.replace(pdir / "swapped", pdir / "libtbb.so.2")
    man["runtime"]["libtbb.so.2"] = _sha(pdir / "libtbb.so.2")  # even with a matching manifest
    (pdir / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match="changed after this process loaded it"):
        stan_library.library(stan, tmp_path)


def test_every_stan_caller_loads_through_library():
    for mod in ("v2_targets", "reference", "cost", "adapters/walnutpie"):
        src = (ROOT / "harness" / f"{mod}.py").read_text()
        assert "stan_library.library(" in src, mod
        assert "stan_library.build(" not in src and "stan_library.tree(" not in src, mod


def test_walnutpie_runs_on_prebuilt_libraries_without_a_bridgestan_tree(tmp_path, monkeypatch):
    from harness import sampler
    from harness.adapters import walnutpie

    stan = tmp_path / "m.stan"
    stan.write_text("parameters { real x; } model { x ~ normal(0, 1); }\n")
    pdir = _prebuilt(tmp_path, stan)
    cli_bin = tmp_path / "stan_cli"
    cli_bin.write_text("#!/bin/sh\n")
    monkeypatch.setenv(stan_library.PREBUILT_ENV, str(pdir))
    monkeypatch.delenv("BRIDGESTAN", raising=False)
    monkeypatch.setattr(stan_library, "tree", lambda *a, **k: pytest.fail("tree() must not be called"))
    a = walnutpie.Adapter(sampler.Settings(options={"cli": str(cli_bin)}, build_dir=tmp_path / "b"))
    a.check()
    assert a.describe()["prebuilt"] == str(pdir) and "bridgestan" not in a.describe()
    so = a.build(stan)
    assert so == pdir / "m_model.so"


# ---------------------------------------------------------------------------
# 2. The Harbor v2 verifier: outcomes and rewards
# ---------------------------------------------------------------------------

def _small_panel(models=("blr", "garch11"), reps=3):
    return real_gate.official_panel(models=list(models), reps=reps)


def _tests_dir(tmp_path: Path, lane: str) -> Path:
    d = tmp_path / "tests"
    d.mkdir()
    start = ROOT / "autoresearch" / "lanes" / lane / "start.py"
    for name in ("baseline.py", "reference.py", "frontier.py"):
        shutil.copyfile(start, d / name)
    return d


def _grade(tmp_path, monkeypatch, lane: str, cand_cost: float | dict, *, outcome="passed", status="passed_0.1sd_gate",
           bind=True, reason=""):
    verify = _load_verify()
    if bind:
        bind_everything(monkeypatch)
    monkeypatch.setattr(real_gate, "release_digest", lambda panel: FAKE_DIGEST)
    panel = _small_panel()
    sub = tmp_path / "submission.py"
    sub.write_text("# candidate\n")
    calls = []

    def evaluate(path, lane_, panel_, *, use_queue=True, job=""):
        calls.append(job)
        if job == "harbor-candidate":
            return fake_report(lane_, panel_, cand_cost, sha=_sha(path), outcome=outcome, status=status, reason=reason)
        return fake_report(lane_, panel_, 100.0, sha=_sha(path))

    out = tmp_path / "out"
    rc = verify.verify_optimize(lane, sub, out, tests_dir=_tests_dir(tmp_path, lane), panel=panel, evaluate=evaluate,
                                runtime_info={"python": "x"})
    details = json.loads((out / "details.json").read_text())
    rewards = json.loads((out / "reward.json").read_text())
    assert float((out / "reward.txt").read_text()) == rewards["reward"]
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rewards.values()), rewards
    return rc, details, rewards, calls


def test_harbor_passed_candidate_is_rewarded_with_its_speedup(tmp_path, monkeypatch):
    rc, d, r, calls = _grade(tmp_path, monkeypatch, "C1", 50.0)
    # start, reference and frontier are byte-identical (the shipped fallback): the baseline is
    # scored once and its comparison reused, so a 2x candidate clears the 1.2x frontier bar.
    assert rc == 0 and d["outcome"] == "solved" and r["reward"] == pytest.approx(2.0)
    assert d["start_speedup"] == d["raw_speedup"] == d["ref_speedup"] == d["frontier_speedup"] == pytest.approx(2.0)
    assert r["solved"] == 1 and r["improved"] == 1
    assert calls == ["harbor-candidate", "harbor-start"]
    assert d["denominators"]["reference"]["source"] == "same as start"
    assert d["eval_digest"] == FAKE_DIGEST and d["partial"] is True


def test_harbor_ratio_is_unset_for_a_missing_or_failed_denominator(monkeypatch):
    verify = _load_verify()
    bind_everything(monkeypatch)
    panel = _small_panel()
    start = fake_report("C1", panel, 100.0, sha="a" * 64)
    cand = fake_report("C1", panel, 50.0, sha="c" * 64)
    failed = fake_report("C1", panel, 100.0, sha="f" * 64, outcome="failed_bias", status="failed_bias", reason="x")
    faster = fake_report("C1", panel, 25.0, sha="e" * 64)
    dens = {"start": {"report": start}, "reference": {"report": None}, "frontier": {"report": failed}}
    got = verify.classify(cand, dens)
    assert got["start_speedup"] == pytest.approx(2.0) and got["ref_speedup"] is None and got["frontier_speedup"] is None
    assert got["outcome"] == "improved" and got["reward"] == pytest.approx(2.0)
    got = verify.classify(cand, {**dens, "frontier": {"report": faster}})
    assert got["frontier_speedup"] == pytest.approx(0.5) and got["outcome"] == "improved"


def test_harbor_floor_violation_pays_zero_and_keeps_the_raw_speedup(tmp_path, monkeypatch):
    # 4x faster on blr, 2.5x slower on garch11: the geometric mean is above 1, the floor is broken.
    rc, d, r, _ = _grade(tmp_path, monkeypatch, "C1", {"blr": 25.0, "garch11": 250.0})
    assert rc == 0 and d["outcome"] == "no_gain" and d["v2_outcome"] == "floor_violation"
    assert r["reward"] == 0.0 and r["floor_violated"] == 1
    assert d["raw_speedup"] == pytest.approx(1.2649, rel=1e-3) and d["start_speedup"] is None
    assert "class floor" in d["reason"] and "garch11" in d["reason"]


@pytest.mark.parametrize("outcome,status,expected", [
    ("invalid", "error", "invalid"), ("kernel_failed", "passed_0.1sd_gate", "invalid"),
    ("failed_bias", "failed_bias", "failed_bias"), ("sbc_failed", "passed_0.1sd_gate", "sbc_failed"),
    ("unproven", "unproven", "unproven"),
])
def test_harbor_failed_candidates_pay_zero_without_scoring_denominators(tmp_path, monkeypatch, outcome, status, expected):
    rc, d, r, calls = _grade(tmp_path, monkeypatch, "C2", 10.0, outcome=outcome, status=status, reason="why")
    assert r["reward"] == 0.0 and d["outcome"] == expected and d["v2_outcome"] == outcome
    assert rc == (1 if expected == "invalid" else 0)
    assert calls == ["harbor-candidate"]


def test_harbor_passed_but_unbound_candidate_is_unproven(tmp_path, monkeypatch):
    """A passing comparison without a bound SBC report (or C2 gate) never earns a reward."""
    monkeypatch.setattr(v2_eval, "sbc_binds", lambda rep: False)
    monkeypatch.setattr(v2_eval, "lane_gate_binds", lambda rep: True)
    monkeypatch.setattr(v2_eval, "baseline_is_lane_start", lambda rep, candidate=None: True)
    rc, d, r, _ = _grade(tmp_path, monkeypatch, "C2", 50.0, bind=False)
    assert d["outcome"] == "unproven" and r["reward"] == 0.0 and "SBC" in d["reason"]


def test_harbor_missing_submission_is_invalid(tmp_path, monkeypatch):
    verify = _load_verify()
    monkeypatch.setattr(real_gate, "release_digest", lambda panel: FAKE_DIGEST)
    rc = verify.verify_optimize("O", tmp_path / "nope.py", tmp_path / "out", panel=_small_panel(),
                                runtime_info={"python": "x"})
    assert rc == 1 and json.loads((tmp_path / "out" / "reward.json").read_text())["reward"] == 0.0


def test_frozen_denominators_bind_to_the_release_digest(tmp_path, monkeypatch):
    verify = _load_verify()
    panel = _small_panel()
    tests = _tests_dir(tmp_path, "C3")
    sha = _sha(tests / "baseline.py")
    rep = fake_report("C3", panel, 100.0, sha=sha)
    (tests / verify.FROZEN_FILE).write_text(json.dumps(
        verify.frozen_record("C3", panel, FAKE_DIGEST, {"start": (sha, rep), "reference": (sha, rep), "frontier": (sha, rep)})))
    frozen = verify.load_frozen(tests)
    files = {role: tests / name for role, name in verify.DENOMINATOR_FILES.items()}

    def never(*a, **k):
        raise AssertionError("a frozen denominator must not be scored live")

    got = verify.denominators("C3", files, panel, FAKE_DIGEST, frozen, tmp_path / "w", evaluate=never)
    assert got["start"]["source"] == "frozen" and got["frontier"]["source"] == "same as start"
    live = []
    got = verify.denominators("C3", files, panel, "cd" * 32, frozen, tmp_path / "w2",
                              evaluate=lambda p, lane, pn, **k: live.append(p) or fake_report(lane, pn, 100.0, sha=_sha(p)))
    assert got["start"]["source"] == "live" and len(live) == 1


# ---------------------------------------------------------------------------
# 3. Cold offline smoke: python -I, no network, prebuilt libraries only
# ---------------------------------------------------------------------------

def _unshare_ok() -> bool:
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-rmn", "sh", "-c", "mount -t tmpfs none /mnt"],
                          capture_output=True).returncode == 0


@pytest.fixture(scope="module")
def prebuilt_blr(tmp_path_factory):
    """blr built (or taken from the build cache) into a prebuilt directory, as the image builder does."""
    if not _unshare_ok():
        pytest.skip("unshare -rmn (a network-less mount namespace) is not available here")
    out = tmp_path_factory.mktemp("prebuilt")
    try:  # the prerequisites only: a BridgeStan tree, make and a C++ compiler
        root = stan_library.tree()
    except Exception as exc:
        pytest.skip(f"no BridgeStan tree here: {type(exc).__name__}: {exc}")
    if not (root / "Makefile").is_file() or not shutil.which("make") or not shutil.which("g++"):
        pytest.skip("no BridgeStan build toolchain (Makefile, make, g++) here")
    # With the prerequisites present, a prebuild failure is a failure of the code under test.
    ident = v2_fingerprint.bridgestan_identity()
    stan_library.write_prebuilt([ROOT / "models" / "blr.stan"], out, ROOT / "build", identity=ident)
    return out


def _cold_env(prebuilt: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("APIN_", "BRIDGESTAN"))}
    env.update(APIN_PREBUILT_DIR=str(prebuilt), BRIDGESTAN=str(ROOT / "nonexistent-bridgestan-tree"),
               PYTEST_CURRENT_TEST=os.environ.get("PYTEST_CURRENT_TEST", "test_v2_pass4"))
    return env


def _hidden_tbb() -> Path | None:
    """The BridgeStan tree's TBB directory, which the cold runs hide under an empty tmpfs: a
    model library's RUNPATH points there, and a verifier image has no such tree."""
    try:
        d = stan_library.tree() / stan_library.TBB_DIR
    except Exception:
        return None
    return d if d.is_dir() else None


def _cold(argv: list[str], prebuilt: Path, cwd: Path) -> subprocess.CompletedProcess:
    """`python -I argv` with no network, $APIN_PREBUILT_DIR set, $BRIDGESTAN pointing nowhere and the
    BridgeStan tree's TBB directory hidden (a private mount namespace)."""
    tbb = _hidden_tbb()
    if tbb is None:
        pytest.skip("no BridgeStan TBB directory to hide")
    cmd = ["unshare", "-rmn", "sh", "-c", 'mount -t tmpfs none "$0" && exec "$@"', str(tbb), sys.executable, "-I",
           *argv]
    return subprocess.run(cmd, cwd=cwd, env=_cold_env(prebuilt), capture_output=True, text=True, timeout=600)


def test_cold_offline_verifier_scores_an_invalid_candidate_zero(tmp_path, prebuilt_blr):
    bad = tmp_path / "submission.py"
    bad.write_text("def adapt_metric(oracle, budget, rng):\n    return 42\n")
    out = tmp_path / "out"
    r = _cold([str(ROOT / "harbor" / "verify.py"), "optimize", "--lane", "C1", "--submission", str(bad),
               "--out-dir", str(out), "--models", "blr", "--reps", "3", "--sbc-datasets", "2"], prebuilt_blr, tmp_path)
    assert r.returncode == 1, r.stderr[-2000:]
    assert (out / "reward.txt").read_text().strip() == "0.000000"
    d = json.loads((out / "details.json").read_text())
    assert d["outcome"] == "invalid" and "adapt_metric" in d["reason"] and d["partial"] is True
    # The model really loaded (offline, from the prebuilt library) and the candidate then failed.
    assert d["candidate"]["targets"][0]["model"] == "blr" and "WorkerError" in d["candidate"]["targets"][0]["reason"]
    assert DIGEST_RE.match(d["eval_digest"]) and (out / "submission.py").read_bytes() == bad.read_bytes()


_DRIVER = """
import hashlib, importlib.util, sys
sys.path[:0] = [{root!r}, {tests!r}]
spec = importlib.util.spec_from_file_location("v", {verify!r})
verify = importlib.util.module_from_spec(spec); spec.loader.exec_module(verify)
from v2_fakes import fake_report

def evaluate(path, lane, panel, *, use_queue=True, job=""):
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    cost = 400.0 if job == "harbor-candidate" else 100.0  # 4x slower: under the 0.5x class floor
    return fake_report(lane, panel, cost, sha=sha)

verify.real_gate.evaluate = evaluate
sys.exit(verify.main(sys.argv[1:]))
"""


def test_cold_offline_verifier_scores_a_floor_violation_zero(tmp_path, prebuilt_blr):
    """The real entry point (preflight, confinement probe, release fingerprint from the prebuilt
    manifest, reward files) offline, with the model runs replaced by fixed reports."""
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER.format(root=str(ROOT), tests=str(SP), verify=str(ROOT / "harbor" / "verify.py")))
    sub = tmp_path / "submission.py"
    sub.write_text("# a slow candidate\n")
    out = tmp_path / "out"
    r = _cold([str(driver), "optimize", "--lane", "C1", "--submission", str(sub), "--out-dir", str(out),
               "--models", "blr", "--reps", "3", "--sbc-datasets", "2"], prebuilt_blr, tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    rewards = json.loads((out / "reward.json").read_text())
    d = json.loads((out / "details.json").read_text())
    assert rewards["reward"] == 0.0 and rewards["floor_violated"] == 1
    assert d["outcome"] == "no_gain" and d["v2_outcome"] == "floor_violation"
    assert d["raw_speedup"] == pytest.approx(0.25) and "class floor" in d["reason"]
    assert DIGEST_RE.match(d["eval_digest"]) and d["panel_version"] == real_gate.load()["id"]


# ---------------------------------------------------------------------------
# 4. The trial loop and verify-next on v2
# ---------------------------------------------------------------------------

def _gate_result(lane: str, cand_cost, monkeypatch, *, outcome="passed", status="passed_0.1sd_gate", panel=None):
    bind_everything(monkeypatch)
    gate = real_gate.load()
    panel = panel or real_gate.official_panel(gate)
    base = fake_report(lane, panel, 100.0, sha="b" * 64)
    cand = fake_report(lane, panel, cand_cost, sha="c" * 64, outcome=outcome, status=status, reason="r")
    res = real_gate.verdict(gate, panel, base, cand, digest=FAKE_DIGEST)
    res.update(baseline_source="frozen", work_dir="w")
    return res


def test_verdict_fields_satisfy_the_flywheel_passing_rule(monkeypatch):
    res = _gate_result("C2", 50.0, monkeypatch)
    gate = real_gate.load()
    assert res["passed"] and res["outcome"] == "passed" and res["verified_speedup"] == pytest.approx(2.0)
    f = real_gate.flywheel_fields(res)
    assert f["real_gate"] == gate["id"] and f["real_stan_passed"] == f["real_stan_total"] == len(gate["required"])
    assert f["real_models_passed"] == sorted(gate["required"])
    assert f["sbc_passed"] is True and f["invariance_passed"] is True
    assert DIGEST_RE.match(f["eval_digest"]) and DIGEST_RE.match(f["panel_version"])
    assert f["panel_version"] == gate["id"]
    floor = _gate_result("C2", {m: (25.0 if m == "blr" else 400.0) for m in gate["required"] + gate["reported"]},
                         monkeypatch)
    assert not floor["passed"] and floor["verified_speedup"] is None and floor["outcome"] == "floor_violation"


def _mock_flywheel(monkeypatch, tmp_path, lane: str, source: str) -> dict:
    posted: dict = {}
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    (tmp_path / "autoresearch" / "lanes" / lane).mkdir(parents=True)
    monkeypatch.setattr(flywheel, "_resolve_token", lambda token=None: "tok")
    monkeypatch.setattr(flywheel, "verify_claim", lambda **kw: {
        "lease": {"node_id": f"{lane}:run:T0001", "lease_token": "L1", "lane": lane, "lease_expires_at": "later"},
        "node": {"lane": lane, "claimed_speedup": 1.7, "yardstick": "v2-real-sbc-v1"}})
    monkeypatch.setattr(flywheel, "get_source", lambda node_id, **kw: {"source": source, "sha256": sha})

    def verify_result(node_id, lease_token, passed, **kw):
        posted.update(node_id=node_id, lease_token=lease_token, passed=passed, **kw)
        return {"ok": True}

    monkeypatch.setattr(flywheel, "verify_result", verify_result)
    posted["expected_sha"] = sha
    return posted


def test_verify_next_promotes_with_every_verifier_owned_field(tmp_path, monkeypatch, capsys):
    posted = _mock_flywheel(monkeypatch, tmp_path, "C2", "def init_kernel(w, rng): pass\n")
    res = _gate_result("C2", 50.0, monkeypatch)
    seen = {}

    def run(path, lane, **kw):
        seen.update(path=Path(path), lane=lane, **kw)
        return dict(res, source_sha256=_sha(path))  # the snapshot real_gate.run evaluated

    monkeypatch.setattr(real_gate, "run", run)
    assert cli.main(["autoresearch", "verify-next", "--lane", "C2"]) == 0
    gate = real_gate.load()
    assert seen["lane"] == "C2" and seen["models"] is None and seen["reps"] is None and seen["panel_seed"] is None
    assert posted["passed"] is True and posted["node_id"] == "C2:run:T0001" and posted["lease_token"] == "L1"
    assert posted["source_sha256"] == posted["expected_sha"]
    assert posted["verified_speedup"] == pytest.approx(2.0) and posted["eval_digest"] == FAKE_DIGEST
    assert posted["panel_version"] == gate["id"] and posted["real_gate"] == gate["id"]
    assert posted["real_stan_passed"] == posted["real_stan_total"] == len(gate["required"])
    assert posted["real_models_passed"] == sorted(gate["required"])
    assert posted["sbc_passed"] is True and posted["invariance_passed"] is True
    assert posted["metrics"]["outcome"] == "passed" and posted["metrics"]["claimed_speedup"] == 1.7
    assert "passed the 0.1-SD bench gate at this budget" in capsys.readouterr().out


def test_verify_next_posts_a_floor_violation_as_failed_without_a_speedup(tmp_path, monkeypatch):
    posted = _mock_flywheel(monkeypatch, tmp_path, "C1", "def adapt_metric(o, b, rng): pass\n")
    gate = real_gate.load()
    res = _gate_result("C1", {m: (25.0 if m == "blr" else 400.0) for m in gate["required"] + gate["reported"]},
                       monkeypatch)
    monkeypatch.setattr(real_gate, "run", lambda path, lane, **kw: dict(res, source_sha256=_sha(path)))
    assert cli.main(["autoresearch", "verify-next", "--lane", "C1"]) == 0
    assert posted["passed"] is False and "verified_speedup" not in posted
    assert posted["metrics"]["floor_violated"] is True and posted["metrics"]["outcome"] == "floor_violation"
    assert posted["sbc_passed"] is True and "invariance_passed" not in posted  # C1 has no kernel gate


def test_verify_next_posts_nothing_when_the_evaluated_source_is_not_the_fetched_one(tmp_path, monkeypatch, capsys):
    """The verdict is posted under the fetched SHA-256 only when the evaluator's snapshot has that
    SHA-256: a file replaced between the fetch and the snapshot is never scored as the trial."""
    posted = _mock_flywheel(monkeypatch, tmp_path, "C2", "def init_kernel(w, rng): pass\n")
    res = _gate_result("C2", 50.0, monkeypatch)
    monkeypatch.setattr(real_gate, "run", lambda path, lane, **kw: dict(res, source_sha256="f" * 64))
    assert cli.main(["autoresearch", "verify-next", "--lane", "C2"]) == 1
    assert "passed" not in posted and "no result posted" in capsys.readouterr().err


def test_verify_next_posts_nothing_on_a_setup_error(tmp_path, monkeypatch):
    posted = _mock_flywheel(monkeypatch, tmp_path, "O", "def approximate(o, b, rng): pass\n")

    def boom(*a, **k):
        raise real_gate.SetupError("no reference posterior here")

    monkeypatch.setattr(real_gate, "run", boom)
    assert cli.main(["autoresearch", "verify-next", "--lane", "O"]) == 1
    assert "passed" not in posted


def _trial_dir(tmp_path: Path, lane: str, body: str) -> Path:
    ar = tmp_path / "autoresearch"
    (ar / "lanes" / lane).mkdir(parents=True)
    (ar / "lanes" / lane / "submission.py").write_text(body)
    return ar


def test_trial_loop_keeps_a_passing_trial_and_never_keeps_a_floor_violation(tmp_path, monkeypatch):
    monkeypatch.setattr(flywheel, "_resolve_token", lambda token=None: None)
    ar = _trial_dir(tmp_path, "C1", "def adapt_metric(oracle, budget, rng):\n    return 1\n")
    gate = real_gate.load()
    every = gate["required"] + gate["reported"]
    results = iter([_gate_result("C1", 50.0, monkeypatch),
                    _gate_result("C1", {m: (25.0 if m == "blr" else 400.0) for m in every}, monkeypatch)])
    runner = lambda *a, **k: next(results)  # noqa: E731
    row = autoresearch.evaluate_lane_trial("C1", "h1", autoresearch_dir=ar, run_id="r", gate_runner=runner)
    assert row["decision"] == "keep_baseline" and row["speedup"] == pytest.approx(2.0)
    assert row["claimed_speedup"] == pytest.approx(2.0) and row["yardstick"] == gate["yardstick"]
    assert row["eval_digest"] == FAKE_DIGEST and row["sbc_passed"] is True
    (ar / "lanes" / "C1" / "submission.py").write_text("def adapt_metric(oracle, budget, rng):\n    return 2\n")
    row2 = autoresearch.evaluate_lane_trial("C1", "h2", autoresearch_dir=ar, run_id="r", gate_runner=runner)
    assert row2["decision"] == "discard_no_gain" and row2["class_floor"] and row2["claimed_speedup"] is None
    assert (ar / "lanes" / "C1" / "runs" / "r" / "incumbent.py").read_text().endswith("return 1\n")
    lines = autoresearch.trial_report(row2, "r")
    assert any(line.startswith("CLASS FLOOR") for line in lines) and "METRIC speedup=0" in lines


def test_trial_loop_lint_and_exploratory_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(flywheel, "_resolve_token", lambda token=None: None)
    ar = _trial_dir(tmp_path, "C2", "def transition(t, c, o, rng):\n    return c\n")

    def never(*a, **k):
        raise AssertionError("a file that fails the lint is never evaluated")

    row = autoresearch.evaluate_lane_trial("C2", "no init_kernel", autoresearch_dir=ar, run_id="r", gate_runner=never)
    assert row["decision"] == "discard_invalid" and "init_kernel" in row["error"]
    (ar / "lanes" / "C2" / "submission.py").write_text("def init_kernel(w, rng):\n    pass\n"
                                                       "def transition(t, c, o, rng):\n    return c\n")
    seen = {}

    def partial(path, lane, **kw):
        seen.update(kw)
        res = _gate_result("C2", 50.0, monkeypatch, panel=real_gate.official_panel(models=["blr"], reps=3))
        assert res["partial"]
        return res

    row = autoresearch.evaluate_lane_trial("C2", "explore", models=["blr"], reps=3, autoresearch_dir=ar, run_id="r",
                                           gate_runner=partial)
    assert seen["models"] == ["blr"] and seen["reps"] == 3
    assert row["decision"] == "exploratory" and row["speedup"] is None and row["yardstick"] is None
    with pytest.raises(ValueError, match="eval-s"):
        autoresearch.evaluate_lane_trial("S", "x", autoresearch_dir=ar)


# ---------------------------------------------------------------------------
# 5. Release hygiene: the retired v1 code stays retired
# ---------------------------------------------------------------------------

RETIRED_MODULES = ("grade", "tracks", "judge", "ipc")


def test_retired_v1_code_is_gone_and_nothing_imports_it():
    for mod in RETIRED_MODULES:
        assert not (ROOT / "harness" / f"{mod}.py").exists(), mod
    assert not (ROOT / "harness" / "adapters" / "logdensity.py").exists()
    for lane in ("A0", "A1", "A2", "A3", "A4", "S2", "S3"):
        assert not (ROOT / "autoresearch" / "lanes" / lane).exists(), lane
    assert sorted(p.name for p in (ROOT / "autoresearch" / "lanes").iterdir() if p.is_dir()) == ["C1", "C2", "C3", "O", "S"]
    pat = re.compile(r"(from\s+(harness|\.)\s+import\s+[^\n]*\b(grade|tracks|judge|ipc)\b(?!_)|harness\.(grade|tracks|judge|ipc)\b"
                     r"|import\s+harness\.(grade|tracks|judge|ipc)\b)")
    offenders = []
    for folder in ("harness", "scripts", "tests", "harbor"):
        for f in (ROOT / folder).rglob("*.py"):
            if "__pycache__" in f.parts or f.name == "test_v2_pass4.py":
                continue
            if pat.search(f.read_text(encoding="utf-8", errors="replace")):
                offenders.append(str(f.relative_to(ROOT)))
    assert offenders == []


def test_every_harness_module_and_script_imports():
    for f in sorted((ROOT / "harness").glob("*.py")):
        importlib.import_module(f"harness.{f.stem}")
    for f in sorted((ROOT / "scripts").glob("*.py")):
        compile(f.read_text(encoding="utf-8"), str(f), "exec")
    _load_verify()


def test_join_txt_copies_are_byte_identical():
    assert (ROOT / "join.txt").read_bytes() == (ROOT / "flywheel" / "public" / "join.txt").read_bytes()


def test_sync_harbor_tests_check_passes_on_exactly_the_four_v2_tasks():
    spec = importlib.util.spec_from_file_location("sync_harbor_tests_pass4", ROOT / "scripts" / "sync_harbor_tests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.problems() == [] and mod.main(["--check"]) == 0
    verify = _load_verify()
    assert verify.LANE_TASKS == {lane: task for lane, task in mod.TASK_DIRS.items()}
    tasks = sorted(p.name for p in (ROOT / "harbor" / "tasks").iterdir() if p.is_dir())
    assert tasks == sorted(verify.LANE_TASKS.values())


def test_harbor_image_stages_only_shipped_data_and_panel_models(tmp_path):
    spec = importlib.util.spec_from_file_location("build_harbor_base_pass4", ROOT / "scripts" / "build_harbor_base.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = mod.stage(tmp_path / "ctx")
    gate = real_gate.load()
    panel = set(gate["required"]) | set(gate["reported"])
    stans = {p.stem for p in (ctx / "models").glob("*.stan")}
    assert stans == panel
    shipped = mod.shipped_datasets()
    for f in (ctx / "data").glob("*.json"):
        assert f.stem in shipped
    for leak in ("harbor", "tests", "upstream", ".git", "autoresearch/lanes/S", "flywheel", "examples"):
        assert not (ctx / leak).exists(), leak
    # Only reference summaries and halves, never draws, come from models/.
    assert {p.relative_to(ctx / "models").parts[0] for p in (ctx / "models").rglob("*") if p.is_file()} <= (
        {f"{m}.stan" for m in panel} | {"manifest.json", "costs.json", "reference"})
    for lane in ("O", "C1", "C2", "C3"):
        assert (ctx / "autoresearch" / "lanes" / lane / "submission.py").read_bytes() == \
            (ROOT / "autoresearch" / "lanes" / lane / "start.py").read_bytes()
    assert "HIDDEN_PANEL_SEED" not in "".join(p.read_text(errors="ignore") for p in ctx.rglob("*.py"))


def test_harbor_image_refuses_a_fetch_only_panel_model(monkeypatch):
    spec = importlib.util.spec_from_file_location("build_harbor_base_pass4b", ROOT / "scripts" / "build_harbor_base.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit, match="fetch-only"):
        mod.model_files(["kidscore_momiq"])


def test_site_and_catalog_name_only_v2_lanes():
    js = (ROOT / "flywheel" / "public" / "assets" / "benchmark.js").read_text()
    assert "--lane A1" not in js and not re.search(r"\ba[0-4]-[a-z]", js)
    assert "--lane C1" in js
    cat = json.loads((ROOT / "autoresearch" / "task_catalog.json").read_text())
    assert {t["lane"] for t in cat["tasks"]} <= {"O", "C1", "C2", "C3", "S"}
    for t in cat["tasks"]:
        assert (ROOT / t["starting_file"]).is_file(), t["id"]


def _load_freeze():
    spec = importlib.util.spec_from_file_location("apin_freeze_pass4", ROOT / "scripts" / "freeze_harbor_references.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_freeze_check_validates_each_role_like_the_verifier_and_never_freezes_a_failure(tmp_path, monkeypatch):
    freeze, verify = _load_freeze(), _load_verify()
    bind_everything(monkeypatch)
    monkeypatch.setattr(real_gate, "release_digest", lambda panel: FAKE_DIGEST)
    task = verify.LANE_TASKS["C1"]
    tests = tmp_path / task / "tests"
    tests.mkdir(parents=True)
    for name in verify.DENOMINATOR_FILES.values():
        shutil.copyfile(ROOT / "harbor" / "tasks" / task / "tests" / name, tests / name)
    monkeypatch.setattr(freeze, "TASKS", tmp_path)
    panel = verify.hidden_panel()
    reports = {role: (_sha(tests / name), fake_report("C1", panel, 100.0, sha=_sha(tests / name)))
               for role, name in verify.DENOMINATOR_FILES.items()}
    (tests / verify.FROZEN_FILE).write_text(json.dumps(verify.frozen_record("C1", panel, FAKE_DIGEST, reports)))
    frozen_lines = lambda: [x for x in freeze.stale(verify, ["C1"]) if verify.FROZEN_FILE in x]  # noqa: E731
    assert frozen_lines() == []
    (tests / "frontier.py").write_text("# a new frontier\n")  # same digest and panel, another file
    assert any("role frontier does not bind" in x for x in frozen_lines())

    # A start report that did not pass is never written.
    out = tests / verify.FROZEN_FILE
    before = out.read_text()
    monkeypatch.setattr(real_gate, "evaluate", lambda path, lane, pn, **k: fake_report(
        lane, pn, 100.0, sha=_sha(path), outcome="unproven", status="unproven", reason="r"))
    with pytest.raises(freeze.FreezeError, match="did not pass"):
        freeze.freeze_hidden(verify, "C1", None, use_queue=False, log=lambda *a: None)
    assert out.read_text() == before
