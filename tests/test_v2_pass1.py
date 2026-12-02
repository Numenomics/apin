"""Pass 1 (Track O, diagnostic only): worker boundary, wire protocol, reference parity, budgets.

Fast tests run by default. `-m slow` adds the real BridgeStan checks (fixed-point density
conventions, functional counts and an end-to-end isolated run on blr and
eight_schools_noncentered)."""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import cli, cost, gate, logdensity, reference, screen, shapes, stan_warmup, v2_eval, v2_ipc, v2_targets
from harness.logdensity import BudgetExceeded, ContractError, Counter
from harness.models import ROOT
from harness.real_gate import SetupError

O_START = ROOT / "autoresearch" / "lanes" / "O" / "start.py"
O_SUB = ROOT / "autoresearch" / "lanes" / "O" / "submission.py"
SECRETS = ("APIN_FLYWHEEL_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "T3_ACP_MCP_AUTHORIZATION")
W = v2_eval.SYNTHETIC_COST_WEIGHTS


class CountingTarget:
    """A standard normal that counts every call the parent makes into it."""

    def __init__(self, dim: int = 3):
        self.dim = dim
        self.calls = 0

    def param_unc_num(self) -> int:
        return self.dim

    def log_density(self, x, propto=False, jacobian=True):
        self.calls += 1
        x = np.asarray(x, dtype=float)
        return -0.5 * float(x @ x)

    def log_density_gradient(self, x, propto=False, jacobian=True):
        self.calls += 1
        x = np.asarray(x, dtype=float)
        return -0.5 * float(x @ x), -x


def _budget(draws=50, evals=1000, seconds=20.0) -> v2_eval.ApproxBudget:
    return v2_eval.ApproxBudget(max_draws=draws, max_evaluations=evals, max_seconds=seconds)


def _sub(tmp_path: Path, body: str, name: str = "sub.py") -> Path:
    p = tmp_path / name
    p.write_text("import numpy as np\n" + body)
    return p


VALID = """
requires = ["grad"]

def approximate(oracle, budget, rng):
    x = rng.standard_normal((10, oracle.dim))
    for row in x[:3]:
        oracle.log_density_gradient(row)
    return x, None
"""


def _run(target, sub: Path, budget=None, seed=1, **kw):
    return v2_ipc.run_isolated_approximate(target, sub, budget or _budget(), seed=seed, cost_weights=W, **kw)


# ---------------------------------------------------------------------------
# Fake workers: a raw-socket child that speaks (or breaks) the protocol on purpose.
# ---------------------------------------------------------------------------

FAKE_HEADER = r'''
import json, os, socket, struct, subprocess, sys, time
s = socket.socket(fileno=int(sys.argv[1]))
H = struct.Struct("<BI")
def send(tag, payload=b""):
    s.sendall(H.pack(tag, len(payload)) + payload)
def recv():
    def exact(n):
        b = b""
        while len(b) < n:
            c = s.recv(n - len(b))
            if not c:
                raise SystemExit(0)
            b += c
        return b
    tag, n = H.unpack(exact(5))
    return tag, exact(n)
def confined():
    send(3, json.dumps({"mode": "strict", "active": True, "landlock_abi": 1, "network_guard": True, "pid_namespace": True}).encode())
def ready(req=("grad",)):
    send(2, json.dumps({"requires": list(req)}).encode())
'''


@pytest.fixture
def fake_worker(monkeypatch, tmp_path):
    """Replace the worker command by a script; returns a function that installs a body."""

    def install(body: str) -> Path:
        script = tmp_path / "fake_worker.py"
        script.write_text(FAKE_HEADER + body)
        monkeypatch.setattr(v2_ipc, "_worker_command",
                            lambda fd, mode, strict, dim, sub, lane: [sys.executable, str(script), str(fd)])
        return _sub(tmp_path, VALID, "valid.py")

    return install


# ---------------------------------------------------------------------------
# 1. Worker & CLI boundary
# ---------------------------------------------------------------------------

def test_worker_module_imports_no_target_code():
    code = ("import harness.v2_ipc, sys; print(json.dumps(sorted(m for m in sys.modules "
            "if m.startswith('harness') or m.startswith('bridgestan'))))")
    out = subprocess.run([sys.executable, "-c", "import json; " + code], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    assert json.loads(out) == ["harness", "harness.ns", "harness.sandbox", "harness.v2_ipc", "harness.worker_env"]


def test_worker_env_has_no_secrets_and_pins_blas(fake_worker, monkeypatch):
    for k in SECRETS:
        monkeypatch.setenv(k, "secret-value")
    sub = fake_worker("""
confined()
send(31, json.dumps({"kind": "Env", "message": json.dumps(dict(os.environ))}).encode())
recv()
""")
    with pytest.raises(v2_ipc.WorkerError) as ei:
        _run(CountingTarget(), sub)
    msg = str(ei.value)
    env = json.loads(msg.split("Env: ", 1)[1])
    for k in SECRETS:
        assert k not in env
    assert "secret-value" not in msg
    assert env["OMP_NUM_THREADS"] == "1" and env["OPENBLAS_NUM_THREADS"] == "1"


def test_strict_sandbox_is_active_before_the_submission_is_imported(tmp_path):
    # Landlock is installed before import, so reading a file outside the submission fails at
    # import time, and that is a candidate failure, never a setup error.
    sub = _sub(tmp_path, "np.loadtxt('/etc/hostname')\n" + VALID)
    with pytest.raises(v2_ipc.WorkerError, match="Permission"):
        _run(CountingTarget(), sub)
    res = _run(CountingTarget(), _sub(tmp_path, VALID, "ok.py"))
    assert res.confinement["active"] is True and res.confinement["network_guard"] is True
    assert res.confinement["landlock_abi"] >= 1


def test_simulated_strict_unavailability_is_a_setup_error(monkeypatch, tmp_path):
    monkeypatch.setattr(v2_ipc, "_preflight", None)
    monkeypatch.setattr(v2_ipc, "_probe_strict_sandbox", lambda: {"active": False, "error": "simulated"})
    with pytest.raises(SetupError, match="simulated"):
        _run(CountingTarget(), _sub(tmp_path, VALID))
    for argv in (["v2", "eval-o", "--submission", str(O_START), "--models", "blr", "--reps", "1"],
                 ["autoresearch", "screen", "--lane", "O", "--submission", str(O_START), "--reps", "1"]):
        assert cli.main(argv) == 2


def test_worker_setup_error_only_before_confinement(fake_worker):
    sub = fake_worker("""
send(32, json.dumps({"kind": "RuntimeError", "message": "no landlock"}).encode())
""")
    with pytest.raises(SetupError, match="no landlock"):
        _run(CountingTarget(), sub)
    sub = fake_worker("""
confined()
send(32, json.dumps({"kind": "RuntimeError", "message": "pretend setup"}).encode())
recv()
""")
    with pytest.raises(ContractError, match="after confinement"):
        _run(CountingTarget(), sub)


@pytest.mark.parametrize("where", ["import", "run"])
def test_submission_exceptions_are_candidate_failures(tmp_path, where):
    body = ("raise RuntimeError('boom at import')\n" + VALID) if where == "import" else """
def approximate(oracle, budget, rng):
    raise RuntimeError('boom in run')
"""
    with pytest.raises(v2_ipc.WorkerError, match="boom"):
        _run(CountingTarget(), _sub(tmp_path, body))


@pytest.mark.parametrize("before_confined", [True, False])
def test_oracle_call_before_handshake_is_rejected_with_zero_target_calls(fake_worker, before_confined):
    theta = struct.pack("<3d", 0.0, 0.0, 0.0)
    sub = fake_worker(("" if before_confined else "confined()\n") + f"send(11, {theta!r})\nrecv()\n")
    tgt = CountingTarget()
    with pytest.raises(ContractError, match="before the handshake"):
        _run(tgt, sub)
    assert tgt.calls == 0


def test_duplicate_handshake_is_rejected(fake_worker):
    sub = fake_worker("""
confined()
ready()
recv()
ready()
recv()
""")
    with pytest.raises(ContractError, match="duplicate handshake"):
        _run(CountingTarget(), sub)


def test_worker_gets_exactly_three_budget_fields_and_no_cost_weight(tmp_path):
    cmd = v2_ipc.encode_approximate_command(_budget(7, 99, 3.5), 12345)
    assert len(cmd) == struct.calcsize("<QQdQ") == 32
    budget, seed = v2_ipc.decode_approximate_command(cmd)
    assert budget == v2_ipc.WorkerBudget(7, 99, 3.5) and seed == 12345
    assert v2_ipc.WorkerBudget._fields == ("max_draws", "max_evaluations", "max_seconds")
    assert [f for f in v2_eval.ApproxBudget.__dataclass_fields__] == ["max_draws", "max_evaluations", "max_seconds"]
    sub = _sub(tmp_path, """
def approximate(oracle, budget, rng):
    if tuple(budget._fields) != ("max_draws", "max_evaluations", "max_seconds"):
        raise ValueError("unexpected budget fields")
    if getattr(budget, "r_grad", None) is not None:
        raise ValueError("cost weight leaked")
    return np.zeros((budget.max_draws, oracle.dim)) + np.arange(budget.max_draws)[:, None], None
""")
    res = _run(CountingTarget(), sub, _budget(draws=7))
    assert res.n_draws == 7


def test_density_only_rejects_gradients_and_unknown_capabilities_are_refused(tmp_path):
    sub = _sub(tmp_path, """
requires = []

def approximate(oracle, budget, rng):
    refused = 0.0
    try:
        oracle.log_density_gradient(np.zeros(oracle.dim))
    except Exception as exc:
        refused = 1.0 if "density_only" in str(exc) else 0.5
    lp = oracle.log_density(np.zeros(oracle.dim))
    return np.full((4, oracle.dim), refused) + np.arange(4)[:, None] * (lp == 0.0), None
""")
    tgt = CountingTarget()
    res = _run(tgt, sub)
    assert res.draws[0, 0] == 1.0 and res.gradient_evals == 0 and res.density_evals == 1 and tgt.calls == 1
    with pytest.raises(ContractError, match="'hess' is not permitted"):
        _run(CountingTarget(), _sub(tmp_path, 'requires = ["hess"]\n' + VALID.replace('requires = ["grad"]', ""),
                                    "hess.py"))
    assert v2_ipc.authorize_requires([]) == {"density_only"}
    assert v2_ipc.authorize_requires(["grad"]) == set()
    for bad in (["hvp"], ["grad", "grad"], ["teleport"], "grad", [1]):
        with pytest.raises(ContractError):
            v2_ipc.authorize_requires(bad)


def test_binary_round_trip_keeps_minus_inf_as_zero_weight_and_rejects_bad_weights(tmp_path):
    draws = np.arange(12, dtype=float).reshape(4, 3)
    lw = np.array([0.0, -np.inf, np.log(3.0), -np.inf])
    payload = v2_ipc.encode_approx_result((draws, lw))
    d, w = v2_ipc.decode_approx_result(payload, 3, 10)
    assert np.array_equal(d, draws) and np.array_equal(w, lw)
    _, weights = v2_eval.normalize_weighted_draws((d, w), 3, 10)
    assert np.allclose(weights, [0.25, 0.0, 0.75, 0.0]) and weights[1] == 0.0
    for bad in ([0.0, np.nan, 0.0, 0.0], [0.0, np.inf, 0.0, 0.0], [-np.inf] * 4):
        with pytest.raises(ContractError):
            v2_eval.normalize_weighted_draws((draws, np.array(bad)), 3, 10)
    # through the real worker
    sub = _sub(tmp_path, """
def approximate(oracle, budget, rng):
    x = rng.standard_normal((5, oracle.dim))
    return x, np.array([0.0, -np.inf, 1.0, -np.inf, 0.5])
""")
    res = _run(CountingTarget(), sub)
    assert res.weights[1] == 0.0 and res.weights[3] == 0.0 and abs(res.weights.sum() - 1.0) < 1e-12
    nan_sub = _sub(tmp_path, """
def approximate(oracle, budget, rng):
    return rng.standard_normal((5, oracle.dim)), np.array([0.0, np.nan, 1.0, 0.0, 0.5])
""", "nan.py")
    with pytest.raises(ContractError, match="NaN"):
        _run(CountingTarget(), nan_sub)


def test_result_header_and_length_are_checked_before_decoding():
    good = v2_ipc.encode_approx_result((np.zeros((4, 3)), None))
    with pytest.raises(ContractError, match="dim"):
        v2_ipc.decode_approx_result(good, 2, 10)
    with pytest.raises(ContractError, match="outside"):
        v2_ipc.decode_approx_result(good, 3, 3)
    with pytest.raises(ContractError, match="expected"):
        v2_ipc.decode_approx_result(good[:-1], 3, 10)
    with pytest.raises(ContractError, match="has_log_weights"):
        v2_ipc.decode_approx_result(struct.pack("<III", 4, 3, 2) + good[12:], 3, 10)
    with pytest.raises(ContractError, match="header"):
        v2_ipc.decode_approx_result(b"\x00" * 5, 3, 10)


def test_oversize_frame_is_rejected_before_its_payload_is_read():
    a, b = socket.socketpair()
    try:
        b.sendall(struct.pack("<BI", 33, v2_ipc.MAX_FRAME_BYTES + 1))  # header only, no payload
        t0 = time.monotonic()
        with pytest.raises(ContractError, match="over the"):
            v2_ipc.recv_frame(a, time.monotonic() + 5.0)
        assert time.monotonic() - t0 < 1.0
    finally:
        a.close()
        b.close()


def test_truncated_and_malformed_frames_are_rejected(fake_worker):
    a, b = socket.socketpair()
    b.sendall(struct.pack("<BI", 33, 100) + b"x" * 10)
    b.close()
    with pytest.raises(ContractError, match="truncated"):
        v2_ipc.recv_frame(a, time.monotonic() + 5.0)
    a.close()
    a, b = socket.socketpair()
    b.close()
    with pytest.raises(EOFError):  # a clean close between frames
        v2_ipc.recv_frame(a, time.monotonic() + 5.0)
    a.close()
    sub = fake_worker("""
confined()
ready()
recv()
send(33, struct.pack("<III", 4, 3, 0) + b"\\x00" * 7)
recv()
""")
    with pytest.raises(ContractError, match="expected"):
        _run(CountingTarget(), sub)
    sub = fake_worker("""
confined()
ready()
recv()
s.sendall(H.pack(33, 400) + b"\\x00" * 20)
""")
    with pytest.raises(ContractError, match="truncated"):
        _run(CountingTarget(), sub)


def test_swallowed_budget_exceeded_is_caught_by_the_sticky_flag(tmp_path):
    sub = _sub(tmp_path, """
def approximate(oracle, budget, rng):
    n = 0
    while True:
        try:
            oracle.log_density_gradient(np.zeros(oracle.dim))
            n += 1
        except Exception:
            break
    return rng.standard_normal((4, oracle.dim)), None
""")
    tgt = CountingTarget()
    with pytest.raises(BudgetExceeded, match="caught the error"):
        _run(tgt, sub, _budget(evals=25))
    assert tgt.calls == 25


def test_deadline_on_a_slow_partial_frame_drip():
    a, b = socket.socketpair()
    stop = threading.Event()

    def drip():
        frame = struct.pack("<BI", 33, 64) + b"\x00" * 64
        for byte in frame:
            if stop.is_set():
                return
            try:
                b.send(bytes([byte]))
            except OSError:
                return
            time.sleep(0.05)

    th = threading.Thread(target=drip, daemon=True)
    th.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(BudgetExceeded, match="deadline"):
            v2_ipc.recv_frame(a, time.monotonic() + 0.3)
        elapsed = time.monotonic() - t0
        assert 0.25 <= elapsed < 0.6, elapsed
    finally:
        stop.set()
        th.join()
        a.close()
        b.close()


def test_deadline_on_a_late_final_reply(fake_worker):
    sub = fake_worker("""
confined()
ready()
recv()
time.sleep(1.5)
send(33, struct.pack("<III", 2, 3, 0) + b"\\x00" * 48)
recv()
""")
    t0 = time.monotonic()
    with pytest.raises(BudgetExceeded, match="deadline"):
        _run(CountingTarget(), sub, _budget(seconds=0.6))
    assert time.monotonic() - t0 < 2.0


def test_deadline_kills_a_worker_that_never_answers(tmp_path):
    sub = _sub(tmp_path, """
def approximate(oracle, budget, rng):
    x = 0
    while True:
        x = x + 1
""")
    t0 = time.monotonic()
    with pytest.raises(BudgetExceeded, match="deadline"):
        _run(CountingTarget(), sub, _budget(seconds=1.0))
    assert time.monotonic() - t0 < 2.5


def _alive(pid: int) -> bool:
    """True while /proc still has the pid at all (a zombie counts as alive here)."""
    return Path(f"/proc/{pid}").exists()


def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.02)
    return False


def test_process_group_cleanup_when_the_leader_exits_before_its_grandchild(fake_worker, tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    sub = fake_worker(f"""
gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open({str(pid_file)!r}, "w").write(str(gc.pid))
confined()
os._exit(0)
""")
    with pytest.raises(ContractError, match="exited"):
        _run(CountingTarget(), sub)
    pid = int(pid_file.read_text())
    assert _wait_dead(pid), f"grandchild {pid} survived"


def test_reap_process_group_directly(tmp_path):
    pid_file = tmp_path / "gc.pid"
    code = ("import subprocess, sys, time; "
            "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(gc.pid))")
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    end = time.monotonic() + 10
    while not pid_file.exists() or not pid_file.read_text():
        assert time.monotonic() < end
        time.sleep(0.02)
    v2_ipc.reap_process_group(proc)
    assert proc.returncode is not None
    assert _wait_dead(int(pid_file.read_text()))


def test_legacy_sbc_runs_the_lane_file_in_a_worker_not_the_parent(monkeypatch):
    src = (ROOT / "harness" / "screen.py").read_text()
    assert "resolve_lane_submission" not in src and "isolated_sbc_runner(sub, lane)" in src
    before = set(sys.modules)
    run = screen.isolated_sbc_runner((ROOT / "examples" / "samplers" / "hmc.py").resolve(), None)
    draws, weights, c = run(v2_eval.PriorSimulatedLogisticTarget(3, 11), screen.SBC_BUDGET, 5)
    assert draws.shape == (screen.SBC_BUDGET.max_draws, 3) and c > 0 and abs(weights.sum() - 1) < 1e-12
    assert not {m for m in set(sys.modules) - before if "submission" in m}
    assert "apin_submission" not in sys.modules or sys.modules["apin_submission"] is None or before >= {"apin_submission"}


def test_screen_dispatches_lane_o_before_any_legacy_stage(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("legacy stage ran for lane O")

    monkeypatch.setattr(screen.grade, "load_check", boom)
    monkeypatch.setattr(screen.ipc, "execute_run_isolated", boom)
    monkeypatch.setattr(v2_ipc, "_preflight", None)
    monkeypatch.setattr(v2_ipc, "_probe_strict_sandbox", lambda: {"active": False, "error": "simulated"})
    with pytest.raises(SetupError):
        screen.run_screen(O_START, lane="O")


# ---------------------------------------------------------------------------
# 2. Reference parity, disputed halves, budget semantics
# ---------------------------------------------------------------------------

def _tp_model_draws(seed: int = 3, n: int = 400, chains: int = 4):
    """Chain-preserved draws of a small model with transformed parameters and a constant."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(1.0, 0.5, (n, chains))
    log_tau = rng.normal(-0.3, 0.4, (n, chains))
    tau = np.exp(log_tau)
    z = rng.standard_normal((n, chains, 2))
    theta = mu[:, :, None] + tau[:, :, None] * z  # transformed parameters
    draws = {"theta.1": theta[:, :, 0], "theta.2": theta[:, :, 1], "mu": mu, "tau": tau,
             "L.1.1": np.ones((n, chains))}
    lp = -0.5 * (z ** 2).sum(axis=2) - 0.5 * ((mu - 1.0) / 0.5) ** 2 + log_tau
    return draws, lp


def _summary_from(ref: reference.Reference, tmp_path: Path, monkeypatch) -> v2_eval.SummaryReference:
    monkeypatch.setattr(reference, "REF_DIR", tmp_path / "ref")
    (tmp_path / "ref" / "halves").mkdir(parents=True)
    reference.path(ref.model).write_text(ref.to_json())
    reference.halves_path(ref.model).write_text(ref.halves_json())
    return v2_eval.SummaryReference(ref.model)


def test_summary_and_draw_references_agree_on_the_ordered_functionals(tmp_path, monkeypatch):
    draws, lp = _tp_model_draws()
    names = ["theta.1", "theta.2", "mu", "tau", "L.1.1"]
    dref = v2_eval.DrawReference(draws, lp, names=names, model="tp_fixture")
    sref = _summary_from(dref.ref, tmp_path, monkeypatch)
    a, b = dref.spec, sref.spec
    assert a.names == b.names
    assert a.names[:4] == ["theta.1:mean", "theta.1:square", "theta.1:below_q05", "theta.1:below_q95"]
    assert a.names[-1] == "lp__:below_q95" and len(a.names) == 4 * len(dref.ref.series)
    assert dref.ref.constants == {"L.1.1": 1.0} and sref.ref.constants == {"L.1.1": 1.0}
    for x, y in ((a.target, b.target), (a.sd, b.sd), (a.mcse, b.mcse), (a.ref_mcse_sd, b.ref_mcse_sd)):
        assert np.allclose(x, y, rtol=0, atol=1e-6)
    assert np.array_equal(a.disputed, b.disputed)
    # array constructor gives the same reference
    arr = np.stack([draws[n] for n in names], axis=2)
    assert v2_eval.DrawReference.from_array(arr, names, lp).spec.names == a.names

    # a weighted run: nonuniform weights with -inf, and an exact cut-off tie on theta.1
    rng = np.random.default_rng(9)
    run_draws, run_lp = _tp_model_draws(seed=10, n=40, chains=1)
    run = {k: v[:, 0].copy() for k, v in run_draws.items()}
    lp_run = run_lp[:, 0]
    ref = dref.ref
    i = ref.names.index("theta.1")
    q05 = float(ref.stats["q05"][i])
    x = float(ref.loc[i] + q05 * ref.scale[i])
    for _ in range(100):  # find x whose standardized value is exactly the stored cut-off
        s = (x - ref.loc[i]) / ref.scale[i]
        if s == q05:
            break
        x = float(np.nextafter(x, np.inf if s < q05 else -np.inf))
    assert (x - ref.loc[i]) / ref.scale[i] == q05
    run["theta.1"][0] = x
    lw = rng.normal(0.0, 1.0, 40)
    lw[[3, 7]] = -np.inf
    _, w = v2_eval.normalize_weighted_draws((np.zeros((40, 1)), lw), 1, 40)
    ea = v2_eval.evaluate_functionals(a, run, lp_run, w)
    eb = v2_eval.evaluate_functionals(b, run, lp_run, w)
    assert np.allclose(ea, eb, rtol=0, atol=1e-6)
    # hand calculation of theta.1:below_q05 with the `<=` tie convention
    z = [(v - ref.loc[i]) / ref.scale[i] for v in run["theta.1"]]
    est = sum(wk * (1.0 if zk <= q05 else 0.0) for wk, zk in zip(w, z))
    k = a.names.index("theta.1:below_q05")
    p05 = float(ref.stats["p05"][i])
    assert ea[k] == pytest.approx((est - p05) / np.sqrt(p05 * (1 - p05)), abs=1e-12)
    assert w[0] > 0  # the tie draw counts
    # and theta.1:mean by hand
    km = a.names.index("theta.1:mean")
    est_mean = sum(wk * zk for wk, zk in zip(w, z))
    assert ea[km] == pytest.approx((est_mean - ref.stats["m1"][i]) / ref.stats["sd1"][i], abs=1e-12)


def _fixture_spec():
    draws, lp = _tp_model_draws()
    return v2_eval.DrawReference(draws, lp, model="tp_fixture").spec


def _fixture_run(n: int = 30):
    d, lp = _tp_model_draws(seed=21, n=n, chains=1)
    return {k: v[:, 0].copy() for k, v in d.items()}, lp[:, 0].copy(), np.full(n, 1.0 / n)


def test_constant_check_catches_one_bad_row_even_when_the_mean_matches():
    spec = _fixture_spec()
    run, lp, w = _fixture_run()
    v2_eval.evaluate_functionals(spec, run, lp, w)
    run["L.1.1"][0] += 1e-3
    run["L.1.1"][1] -= 1e-3  # the weighted mean is still exactly 1
    assert float(np.dot(w, run["L.1.1"])) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ContractError, match="constant L.1.1"):
        v2_eval.evaluate_functionals(spec, run, lp, w)
    w0 = w.copy()
    w0[[0, 1]] = 0.0
    w0 /= w0.sum()
    v2_eval.evaluate_functionals(spec, run, lp, w0)  # zero-weight rows are not checked


def test_zero_sd_functional_is_compared_directly():
    spec = _fixture_spec()
    run, lp, w = _fixture_run()
    base = v2_eval.evaluate_functionals(spec, run, lp, w)
    k = spec.names.index("mu:mean")
    est = base[k] * spec.sd[k] + spec.target[k]
    spec.sd[k] = 0.0
    spec.target[k] = est
    with np.errstate(all="raise"):
        e = v2_eval.evaluate_functionals(spec, run, lp, w)
    assert abs(e[k]) < 1e-12
    spec.target[k] = est + 0.01
    with pytest.raises(ContractError, match="exact functional mu:mean"):
        v2_eval.evaluate_functionals(spec, run, lp, w)
    spec.disputed[k] = True
    assert v2_eval.evaluate_functionals(spec, run, lp, w)[k] == pytest.approx(-0.01)


def test_non_finite_functional_from_overflow_is_a_candidate_error():
    spec = _fixture_spec()
    run, lp, w = _fixture_run()
    run["theta.2"][4] = 1e200  # finite draw, but s * s overflows
    with pytest.raises(ContractError, match="non-finite"):
        v2_eval.evaluate_functionals(spec, run, lp, w)
    run, lp, w = _fixture_run()
    run["mu"][2] = np.nan
    with pytest.raises(ContractError, match="non-finite"):
        v2_eval.evaluate_functionals(spec, run, lp, w)


def _ref_like_run(ref: reference.Reference, n: int, rng) -> tuple[dict, np.ndarray]:
    run = {name: ref.loc[i] + ref.scale[i] * rng.standard_normal(n) for i, name in enumerate(ref.names)}
    lp = ref.stats["loc"][-1] + ref.stats["scale"][-1] * rng.standard_normal(n)
    return run, lp


def test_logmesquite_dispute_is_flagged_and_does_not_hide_other_failures():
    sref = v2_eval.SummaryReference("logmesquite_logvash")
    spec = sref.spec
    k6 = spec.names.index("beta.6:below_q95")
    assert spec.disputed[k6] and int(spec.disputed.sum()) == 1
    rng = np.random.default_rng(4)
    n = 4000
    run, lp = _ref_like_run(sref.ref, n, rng)
    w = np.full(n, 1.0 / n)
    i6 = sref.ref.names.index("beta.6")
    run["beta.6"] = run["beta.6"] - 5.0 * sref.ref.scale[i6]  # wildly off, including the disputed quantity
    i1 = sref.ref.names.index("beta.1")
    err = v2_eval.evaluate_functionals(spec, run, lp, w)
    worst, name = v2_eval.worst_functional(spec, err)
    assert name != "beta.6:below_q95" and worst > 1.0
    k6m = spec.names.index("beta.6:mean")
    assert not spec.disputed[k6m] and abs(err[k6m]) > 1.0  # the same variable's other functionals still count
    # A dispute on beta.6 does not hide a shift on beta.1 either
    run, lp = _ref_like_run(sref.ref, n, rng)
    run["beta.1"] = run["beta.1"] + 2.0 * sref.ref.scale[i1]
    err = v2_eval.evaluate_functionals(spec, run, lp, w)
    k1 = spec.names.index("beta.1:mean")
    assert not spec.disputed[k1] and err[k1] > 1.5
    assert v2_eval.worst_functional(spec, err)[0] >= err[k1]
    # nor a non-finite value elsewhere
    run["sigma"][0] = np.inf
    with pytest.raises(ContractError, match="sigma"):
        v2_eval.evaluate_functionals(spec, run, lp, w)


def test_missing_cost_data_reference_or_model_is_a_setup_error(tmp_path, monkeypatch):
    empty = tmp_path / "costs.json"
    empty.write_text("{}")
    with pytest.raises(SetupError, match="cost"):
        v2_targets.load_stan_target("blr", costs_path=empty)
    with pytest.raises(SetupError, match="unknown model"):
        v2_targets.load_stan_target("no_such_model")
    monkeypatch.setenv("APIN_DATA_CACHE", str(tmp_path / "nocache"))
    with pytest.raises(SetupError, match="data"):
        v2_targets.load_stan_target("logmesquite_logvash", fetch=False)
    monkeypatch.setattr(reference, "REF_DIR", tmp_path / "noref")
    with pytest.raises(SetupError, match="reference"):
        v2_targets.load_stan_target("blr")
    with pytest.raises(SetupError):
        v2_eval.SummaryReference("blr")
    with pytest.raises(SetupError, match="cost weights"):
        v2_ipc.run_isolated_approximate(CountingTarget(), O_START, _budget(), seed=1, cost_weights=None)


def _load_start():
    spec = importlib.util.spec_from_file_location("apin_o_start_test", O_START)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_lane_o_start_mirrors_stan_warmup_and_passes_the_lint():
    src = Path(stan_warmup.__file__).read_bytes()
    assert O_START.read_bytes() == src and O_SUB.read_bytes() == src
    logdensity.check_imports(O_START.read_text())
    start = _load_start()
    tgt = shapes.IllCondGaussian(dim=4, seed=12, rotated=True, kappa=16.0)
    budget = SimpleNamespace(max_draws=200, max_evaluations=6000, max_seconds=60.0)
    out = []
    for fn in (stan_warmup.stan_nuts_run, start.stan_nuts_run):
        c = Counter(tgt, max_evaluations=6000, max_seconds=60.0)
        info = fn(c.oracle(), budget, np.random.default_rng(77))
        out.append((info, c.gradient, c.density))
    (a, ga, da), (b, gb, db) = out
    assert np.array_equal(a["draws"], b["draws"]) and ga == gb == a["calls_used"] == b["calls_used"] and da == db == 0


@pytest.mark.parametrize("max_evals", [10, 11, 12, 13, 37, 100, 1000])
def test_tight_budget_traces_never_trip_the_limit_or_pad(max_evals):
    tgt = shapes.IllCondGaussian(dim=4, seed=1, rotated=True, kappa=9.0)
    c = Counter(tgt, max_evaluations=max_evals, max_seconds=60.0)
    info = stan_warmup.stan_nuts_run(c.oracle(), SimpleNamespace(max_draws=500, max_evaluations=max_evals,
                                                                  max_seconds=60.0), np.random.default_rng(3))
    assert c.exceeded == ""
    assert c.gradient == info["calls_used"] <= max_evals
    assert c.gradient >= info["init_calls"] >= 1 and info["warmup_calls"] >= info["init_calls"]
    n = info["draws"].shape[0]
    assert n >= 2 and n == len(info["depths"])  # one draw per completed trajectory, no padding
    # the sampling schedule is fixed before the first draw and its worst case fits
    planned_n, depth = stan_warmup.sampling_schedule(max_evals - info["warmup_calls"], 500)
    assert n == planned_n and info["sample_depth"] == depth
    assert planned_n * (2 ** depth - 1) <= max_evals - info["warmup_calls"]
    assert max(info["depths"]) <= depth


@pytest.mark.parametrize("max_evals", [0, 5, 9])
def test_budget_too_small_for_two_draws_raises_cleanly(max_evals):
    tgt = shapes.IllCondGaussian(dim=4, seed=1, rotated=True, kappa=9.0)
    c = Counter(tgt, max_evaluations=max(1, max_evals), max_seconds=60.0)
    with pytest.raises(ValueError, match="budget too small to complete at least 2 NUTS draws"):
        stan_warmup.stan_nuts_run(c.oracle(), SimpleNamespace(max_draws=100, max_evaluations=max_evals,
                                                               max_seconds=60.0), np.random.default_rng(3))
    assert c.exceeded == "" and c.gradient == 0


def test_isolated_start_matches_in_process_draws_and_parent_counts():
    tgt = shapes.IllCondGaussian(dim=3, seed=2, rotated=True, kappa=4.0)
    budget = _budget(draws=60, evals=1500, seconds=60.0)
    res = v2_ipc.run_isolated_approximate(tgt, O_START, budget, seed=4242, cost_weights=W)
    c = Counter(tgt, max_evaluations=1500, max_seconds=60.0)
    info = stan_warmup.stan_nuts_run(c.oracle(), budget, np.random.default_rng(4242))
    assert np.array_equal(res.draws, info["draws"])
    assert res.gradient_evals == info["calls_used"] == c.gradient and res.density_evals == 0
    assert res.cost == pytest.approx(2.0 * res.gradient_evals)
    assert res.requires == ["grad"]


def test_replicate_seeds_depend_on_panel_and_model_only():
    a = v2_eval.replicate_seed(1, "blr", 0)
    assert a == v2_eval.replicate_seed(1, "blr", 0)
    assert len({a, v2_eval.replicate_seed(1, "blr", 1), v2_eval.replicate_seed(2, "blr", 0),
                v2_eval.replicate_seed(1, "eight_schools_noncentered", 0)}) == 4


def test_failed_replicate_is_invalid_and_keeps_partial_diagnostics(tmp_path):
    draws, lp = _tp_model_draws()
    dref = v2_eval.DrawReference({k: v for k, v in draws.items() if k != "L.1.1"}, None, model="tp")

    class FakeStan:
        name = "tp"
        ref = dref.ref
        cost_weights = W
        setup_wall_s = 0.0

        def sampling_target(self):
            return CountingTarget(4)

    sub = _sub(tmp_path, """
def approximate(oracle, budget, rng):
    for _ in range(5):
        oracle.log_density_gradient(np.zeros(oracle.dim))
    raise RuntimeError("gave up")
""")
    rep = v2_eval.evaluate_target_o(FakeStan(), sub, _budget(), reps=2)
    assert rep.status == "error" and "gave up" in rep.reason
    assert len(rep.per_replicate) == 1 and rep.per_replicate[0].gradient_evals == 5
    assert rep.speedup is None and rep.ess_eff is None and rep.replicate_errors == []


# ---------------------------------------------------------------------------
# 3. Slow: real BridgeStan
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_bridgestan_density_conventions_and_functional_counts():
    es = v2_targets.load_stan_target("eight_schools_noncentered")
    u = 0.1 * np.arange(10)
    c = Counter(es.sampling_target(), max_evaluations=10, max_seconds=60.0)
    assert c.log_density(u) == -43.45652951593789  # sampling: propto=False, jacobian=True
    assert es.scoring_lp(u[None, :])[0] == -3.501772750581639  # scoring: propto=True, jacobian=True
    assert len(es.constrained_names) == 18
    picked = es.constrain_draws(u[None, :])
    assert list(picked) == [f"theta.{k}" for k in range(1, 9)] + ["mu", "tau"]
    vals = np.asarray(es.bs.param_constrain(u, include_tp=True, include_gq=False))
    for name, v in picked.items():
        assert v[0] == vals[es.constrained_names.index(name)]
    assert len(v2_eval.FunctionalSpec.from_reference(es.ref).names) == 84
    blr = v2_targets.load_stan_target("blr")
    assert len(v2_eval.FunctionalSpec.from_reference(blr.ref).names) == 52


@pytest.mark.slow
def test_end_to_end_isolated_start_on_blr_and_eight_schools():
    rep = v2_eval.evaluate_track_o(O_START, ["blr", "eight_schools_noncentered"], reps=1,
                                   budget=v2_eval.ApproxBudget(400, 40_000, 120.0), use_queue=False)
    assert rep.outcome == "diagnostic_only", rep.reason
    counts = {t.model: t.n_functionals for t in rep.targets}
    assert counts == {"blr": 52, "eight_schools_noncentered": 84}
    for t in rep.targets:
        r = t.per_replicate[0]
        assert t.status == "diagnostic_only" and r.error is None and r.n_draws >= 2
        assert r.gradient_evals <= 40_000 and r.cost == pytest.approx(r.gradient_evals * t.cost_weights["r_grad"])
        assert t.speedup is None and np.isfinite(r.max_abs_err_sd)
    json.dumps(rep.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# Checkpoint 1 review follow-ups
# ---------------------------------------------------------------------------

def test_session_guard_keeps_the_worker_one_process_in_its_group():
    code = """
import os
from harness import v2_ipc
v2_ipc._install_session_guard()
bad = []
for name, call in (("setsid", os.setsid), ("setpgid", lambda: os.setpgid(0, 0)), ("fork", os.fork)):
    try:
        call()
        bad.append(name)
    except PermissionError:
        pass
print(len(bad))
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0"


def test_truncated_frame_during_init_is_a_contract_error_not_setup(fake_worker):
    sub = fake_worker("""
s.sendall(H.pack(3, 50) + b"{")
""")
    with pytest.raises(ContractError, match="truncated"):
        _run(CountingTarget(), sub)


def test_worker_launch_failure_is_a_setup_error(monkeypatch, tmp_path):
    def broken(*a, **k):
        raise OSError("simulated spawn failure")

    monkeypatch.setattr(v2_ipc, "_spawn_worker", broken)
    with pytest.raises(SetupError, match="simulated spawn failure"):
        _run(CountingTarget(), _sub(tmp_path, VALID))


def test_deadline_covers_decode_and_normalization(monkeypatch, tmp_path):
    real = v2_eval.normalize_weighted_draws

    def slow(*a, **k):
        time.sleep(1.2)
        return real(*a, **k)

    monkeypatch.setattr(v2_eval, "normalize_weighted_draws", slow)
    with pytest.raises(BudgetExceeded, match="deadline"):
        _run(CountingTarget(), _sub(tmp_path, VALID), _budget(seconds=1.0))


def _fake_report(outcome: str) -> v2_eval.V2EvalReport:
    return v2_eval.V2EvalReport(outcome=outcome, submission="x", panel_seed=1, reps=1,
                                budget={"max_draws": 1, "max_evaluations": 1, "max_seconds": 1.0}, targets=[])


@pytest.mark.parametrize("cmd", ["eval-o", "screen"])
@pytest.mark.parametrize("result,code", [("diagnostic_only", 0), ("invalid", 1), ("setup", 2)])
def test_cli_exit_codes(monkeypatch, cmd, result, code, tmp_path):
    def fake(*a, **k):
        if result == "setup":
            raise SetupError("simulated")
        return _fake_report(result)

    monkeypatch.setattr(v2_eval, "evaluate_track_o", fake)
    monkeypatch.setattr(screen, "run_track_o_screen", fake)
    out = tmp_path / "r.json"
    argv = (["v2", "eval-o", "--submission", str(O_START), "--json-out", str(out)] if cmd == "eval-o"
            else ["autoresearch", "screen", "--lane", "O", "--submission", str(O_START), "--json-out", str(out)])
    assert cli.main(argv) == code
    if result != "setup":
        assert json.loads(out.read_text())["outcome"] == result


_SUPERVISOR_PROBE = """
import json, os, sys
from harness import v2_ipc
v2_ipc.enter_private_pid_namespace()
env = {k: os.environ.get(k) for k in ("APIN_SANDBOX", "OMP_NUM_THREADS")}
env["secrets"] = sorted(k for k in os.environ if "KEY" in k or "TOKEN" in k or "SECRET" in k)
env["pid"] = os.getpid()
env.update(passed=False, stages={})
print("APIN_SCREEN_RESULT " + json.dumps(env))
"""


def test_legacy_screen_runs_in_a_strict_secret_free_supervisor(monkeypatch):
    for k in SECRETS:
        monkeypatch.setenv(k, "secret-value")
    monkeypatch.setenv("APIN_SANDBOX", "off")
    monkeypatch.setattr(screen, "_supervisor_command", lambda args: [sys.executable, "-c", _SUPERVISOR_PROBE])
    res = screen.run_screen(ROOT / "examples" / "samplers" / "hmc.py", lane=None)
    assert res["APIN_SANDBOX"] == "strict" and res["OMP_NUM_THREADS"] == "1"
    assert res["secrets"] == [] and res["pid"] == 1
    assert os.environ["APIN_SANDBOX"] == "off" and os.environ["OPENAI_API_KEY"] == "secret-value"


def test_legacy_screen_supervisor_runs_the_real_stages(monkeypatch):
    for k in SECRETS:
        monkeypatch.setenv(k, "secret-value")
    bad = ROOT / "examples" / "samplers" / "hmc.py"
    res = screen.run_screen(bad, lane=None, dim=2, n_chains=2, k_steps=4, adapt_draws=4, run_sbc=False)
    assert "stages" in res and "load_lint" in res["stages"]
    assert os.environ["OPENAI_API_KEY"] == "secret-value"


def test_legacy_screen_supervisor_timeout_and_missing_result(monkeypatch):
    monkeypatch.setattr(screen, "_supervisor_command",
                        lambda args: [sys.executable, "-c", "import time; time.sleep(60)"])
    t0 = time.monotonic()
    res = screen.run_legacy_screen_supervised({"submission": "x", "lane": None}, timeout_s=0.5)
    assert time.monotonic() - t0 < 5.0
    assert res["passed"] is False and "exceeded" in res["first_failure"]
    monkeypatch.setattr(screen, "_supervisor_command", lambda args: [sys.executable, "-c", "pass"])
    with pytest.raises(SetupError, match="without a result"):
        screen.run_legacy_screen_supervised({"submission": "x", "lane": None})


# ---------------------------------------------------------------------------
# Checkpoint 2 review follow-ups
# ---------------------------------------------------------------------------

def test_draw_reference_dispute_mask_matches_the_stored_rounding(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((100, 4))
    x[:, 2:] += 0.19127
    dref = v2_eval.DrawReference({"x": x}, None, model="round_fixture")
    sref = _summary_from(dref.ref, tmp_path, monkeypatch)
    assert dref.spec.names == sref.spec.names
    assert np.array_equal(dref.spec.disputed, sref.spec.disputed)


def test_overflowing_standardized_error_is_a_candidate_error():
    spec = _fixture_spec()
    run, lp, w = _fixture_run()
    k = spec.names.index("theta.1:square")
    spec.sd[k] = 5e-324
    with pytest.raises(ContractError, match="non-finite standardized error"):
        v2_eval.evaluate_functionals(spec, run, lp, w)


def test_sampling_schedule_is_fixed_and_fits():
    assert stan_warmup.sampling_schedule(8, 100) == (8, 1)
    assert stan_warmup.sampling_schedule(75_000, 1000) == (1000, 6)
    assert stan_warmup.sampling_schedule(10 ** 9, 10) == (10, 10)


def test_unselected_non_finite_constrained_value_is_rejected():
    class FakeBS:
        def param_constrain(self, row, include_tp, include_gq):
            return np.array([1.0, np.inf])

    t = v2_targets.StanTarget(name="f", model=None, bs=FakeBS(), ref=SimpleNamespace(names=["a"], constants={}),
                              cost_weights=W, library=Path("x"), setup_wall_s=0.0, constrained_names=["a", "tp"])
    with pytest.raises(ContractError, match="tp"):
        t.constrain_draws(np.zeros((2, 1)))


def test_malformed_cost_or_reference_is_a_setup_error(tmp_path, monkeypatch):
    bad = tmp_path / "costs.json"
    bad.write_text(json.dumps({"blr": {"r_grad": "2.0"}}))
    with pytest.raises(SetupError, match="cost"):
        v2_targets.load_stan_target("blr", costs_path=bad)
    ref = reference.load("blr")
    ref.halves = {k: v[:1] for k, v in ref.halves.items()}  # one half only
    monkeypatch.setattr(reference, "load", lambda name: ref)
    with pytest.raises(SetupError, match="malformed"):
        v2_targets.load_stan_target("blr")


# ---------------------------------------------------------------------------
# Checkpoint 3 review follow-ups
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stat,value", [("q95", np.nan), ("scale", 0.0), ("p05", 1.5), ("sd1", -1.0)])
def test_unusable_reference_numbers_are_a_setup_error(monkeypatch, stat, value):
    ref = reference.load("eight_schools_noncentered")
    ref.stats = {k: v.copy() for k, v in ref.stats.items()}
    ref.stats[stat][-1] = value  # lp__ (or last projection) row
    monkeypatch.setattr(reference, "load", lambda name: ref)
    with pytest.raises(SetupError, match="malformed"):
        v2_eval.SummaryReference("eight_schools_noncentered")
    with pytest.raises(SetupError, match="malformed"):
        v2_targets.load_stan_target("eight_schools_noncentered")


def test_non_finite_reference_direction_is_a_setup_error(monkeypatch):
    ref = reference.load("blr")
    ref.directions = ref.directions.copy()
    ref.directions[0, 0] = np.inf
    monkeypatch.setattr(reference, "load", lambda name: ref)
    with pytest.raises(SetupError, match="malformed"):
        v2_eval.SummaryReference("blr")


def test_every_stored_reference_passes_validation():
    import glob

    names = [Path(p).stem for p in glob.glob(str(ROOT / "models" / "reference" / "*.json"))]
    refs = [r for r in (reference.load(n) for n in names) if r is not None]
    assert refs
    for r in refs:
        v2_eval.validate_reference(r)


@pytest.mark.parametrize("row", [None, [], "x", {"r_grad": None}])
def test_null_or_odd_cost_row_is_a_setup_error(tmp_path, row):
    bad = tmp_path / "costs.json"
    bad.write_text(json.dumps({"blr": row}))
    with pytest.raises(SetupError, match="cost"):
        v2_targets.load_stan_target("blr", costs_path=bad)


@pytest.mark.parametrize("cmd", ["eval-o", "screen"])
@pytest.mark.parametrize("extra", [["--reps", "0"], ["--max-draws", "1"], ["--max-evals", "0"],
                                   ["--max-seconds", "nan"], ["--max-seconds", "inf"], ["--max-seconds", "0"],
                                   ["--seed", "-1"], ["--seed", str(2**64)], ["--models", ","],
                                   ["--models", ""], ["--max-evals", str(2**64)], ["--max-draws", str(2**64)],
                                   ["--max-seconds", "1e12"]])
def test_cli_rejects_unusable_track_o_arguments(monkeypatch, cmd, extra, capsys):
    def boom(*a, **k):
        raise AssertionError("setup must not start")

    monkeypatch.setattr(v2_eval, "evaluate_track_o", boom)
    monkeypatch.setattr(screen, "run_track_o_screen", boom)
    base = (["v2", "eval-o", "--submission", str(O_START)] if cmd == "eval-o"
            else ["autoresearch", "screen", "--lane", "O", "--submission", str(O_START)])
    assert cli.main(base + extra) == 2
    assert "ARGUMENT ERROR" in capsys.readouterr().err


_INIT_PROBE = """
import json, os, signal, subprocess, sys, time
from harness import v2_ipc
v2_ipc.enter_private_pid_namespace()
child = subprocess.run([sys.executable, "-c", "import os, signal; os.kill(1, signal.SIGINT); os.kill(1, signal.SIGTERM)"])
time.sleep(0.3)
out = {"pid": os.getpid(), "child_rc": child.returncode, "own_proc": v2_ipc._proc_is_own_namespace(),
       "members": v2_ipc._group_members(os.getpgid(0))}
out.update(passed=False, stages={})
print("APIN_SCREEN_RESULT " + json.dumps(out))
"""


def test_supervisor_init_ignores_signals_from_its_descendants(monkeypatch):
    monkeypatch.setattr(screen, "_supervisor_command", lambda args: [sys.executable, "-c", _INIT_PROBE])
    res = screen.run_legacy_screen_supervised({"submission": "x", "lane": None}, timeout_s=60)
    assert res["pid"] == 1 and res["child_rc"] == 0
    # the host /proc is not this namespace's view: no group sweep with mismatched ids
    assert res["own_proc"] is False and res["members"] == []


def test_proc_view_matches_outside_a_namespace():
    assert v2_ipc._proc_is_own_namespace() is True


def test_malformed_reference_halves_or_series_order_is_a_setup_error(monkeypatch):
    base = reference.load("blr")
    bad_half = reference.load("blr")
    bad_half.halves = {k: np.array(v, dtype=float) for k, v in bad_half.halves.items()}
    bad_half.halves["mcse"][0, 0, 0] = np.nan
    swapped = reference.load("blr")
    swapped.series = list(swapped.series)
    swapped.series[0], swapped.series[1] = swapped.series[1], swapped.series[0]
    for ref in (bad_half, swapped):
        monkeypatch.setattr(reference, "load", lambda name, r=ref: r)
        with pytest.raises(SetupError, match="malformed"):
            v2_eval.SummaryReference("blr")
    def broken(name):
        raise json.JSONDecodeError("bad", "", 0)
    monkeypatch.setattr(reference, "load", broken)
    with pytest.raises(SetupError, match="unreadable"):
        v2_eval.SummaryReference("blr")
    v2_eval.validate_reference(base)


# ---------------------------------------------------------------------------
# Checkpoint 3 second re-review follow-ups
# ---------------------------------------------------------------------------

_LAUNCH_PROBE = """
import json, os, subprocess, sys, tempfile
from pathlib import Path
from harness import ns, v2_ipc
v2_ipc.enter_private_pid_namespace()
me = {k: os.readlink(f"/proc/self/ns/{k}") for k in ("ipc", "net", "pid", "user")}
launcher = ns.write_launcher(Path(tempfile.mkdtemp()), sys.executable)
code = ("import json, os; print(json.dumps({'pid': os.getpid(), "
        "'ns': {k: os.readlink('/proc/self/ns/' + k) for k in ('ipc', 'net', 'pid', 'user')}}))")
out = json.loads(subprocess.run([str(launcher), "-c", code], capture_output=True, text=True, check=True).stdout)
print("APIN_SCREEN_RESULT " + json.dumps({"me": me, "child": out, "passed": False, "stages": {}}))
"""


def test_legacy_launcher_gives_each_worker_its_own_namespaces(monkeypatch):
    monkeypatch.setattr(screen, "_supervisor_command", lambda args: [sys.executable, "-c", _LAUNCH_PROBE])
    res = screen.run_legacy_screen_supervised({"submission": "x", "lane": None}, timeout_s=60)
    assert res["child"]["pid"] == 1
    for k in ("ipc", "net", "pid", "user"):
        assert res["child"]["ns"][k] != res["me"][k], k


def test_supervisor_namespaces_are_private_from_the_evaluator(monkeypatch):
    monkeypatch.setattr(screen, "_supervisor_command", lambda args: [sys.executable, "-c", _LAUNCH_PROBE])
    res = screen.run_legacy_screen_supervised({"submission": "x", "lane": None}, timeout_s=60)
    for k in ("ipc", "net", "pid", "user"):
        assert res["me"][k] != os.readlink(f"/proc/self/ns/{k}"), k


def test_present_but_empty_halves_file_is_a_setup_error(monkeypatch):
    ref = reference.load("blr")
    ref.halves = {}
    monkeypatch.setattr(reference, "load", lambda name: ref)
    with pytest.raises(SetupError, match="malformed"):
        v2_eval.SummaryReference("blr")
    with pytest.raises(SetupError, match="malformed"):
        v2_targets.load_stan_target("blr")


def test_legacy_screen_setup_error_exits_2(monkeypatch, capsys):
    def unavailable(*a, **k):
        raise SetupError("strict confinement unavailable (simulated)")

    monkeypatch.setattr(screen, "run_legacy_screen_supervised", unavailable)
    argv = ["autoresearch", "screen", "--lane", "A0", "--submission", str(ROOT / "examples" / "samplers" / "hmc.py")]
    assert cli.main(argv) == 2
    assert "SETUP ERROR" in capsys.readouterr().err


def test_reap_never_sweeps_after_releasing_the_leader_pid(monkeypatch):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    seen = []
    real = v2_ipc._group_members

    def spy(pgid):
        seen.append(proc.returncode)  # None: the leader is not yet reaped, so its pid is held
        return real(pgid)

    monkeypatch.setattr(v2_ipc, "_group_members", spy)
    assert v2_ipc.reap_process_group(proc, grace_s=0.0) == []
    assert seen and all(rc is None for rc in seen) and proc.returncode is not None


# ---------------------------------------------------------------------------
# Checkpoint 3 third re-review follow-ups
# ---------------------------------------------------------------------------

_GUARD_PROBE = """
import ctypes, errno, fcntl, json, os, socket, struct, sys, tempfile
_libc = ctypes.CDLL(None, use_errno=True)
def _sysv(name, *args):
    r = getattr(_libc, name)(*args)
    if r == -1:
        e = ctypes.get_errno()
        raise (PermissionError if e == errno.EPERM else OSError)(e, os.strerror(e))
    return r
target = tempfile.NamedTemporaryFile(delete=False)
target.close()
out = {}
for name, call in [("unix", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)),
                   ("socketpair", lambda: socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)),
                   ("chmod", lambda: os.chmod(target.name, 0)),
                   ("utime", lambda: os.utime(target.name, (0, 0))),
                   ("truncate", lambda: os.truncate(target.name, 0)),
                   ("setsid", os.setsid),
                   ("fork", os.fork),
                   ("memfd", lambda: os.memfd_create("x")),
                   ("shmget", lambda: _sysv("shmget", 0, 1 << 20, 0o1600)),
                   ("msgget", lambda: _sysv("msgget", 0, 0o1600)),
                   ("semget", lambda: _sysv("semget", 0, 1, 0o1600)),
                   ("spawn", lambda: __import__("subprocess").run(["/bin/true"]))]:
    try:
        call()
        out[name] = "allowed"
    except PermissionError:
        out[name] = "denied"
import threading
box = []
t = threading.Thread(target=lambda: box.append(sum(range(1000))))
t.start(); t.join()
out["thread"] = box == [499500]
with open(target.name, "rb") as fh:
    try:
        fcntl.ioctl(fh.fileno(), 0x80086601, b"\\0" * 8)  # FS_IOC_GETFLAGS: not on the allow list
        out["ioctl_flags"] = "allowed"
    except OSError as exc:
        out["ioctl_flags"] = errno.errorcode.get(exc.errno, str(exc.errno))
    os.set_inheritable(fh.fileno(), True)  # FIONCLEX / FIOCLEX stay usable
    out["inheritable"] = os.get_inheritable(fh.fileno())
out["isatty"] = os.isatty(fh.fileno()) if False else os.isatty(0) in (True, False)
try:
    import numpy as np
    np.ones(5 << 30 >> 3)  # 5 GiB
    out["big_alloc"] = "allowed"
except MemoryError:
    out["big_alloc"] = "MemoryError"
try:
    with open(os.path.join(tempfile.gettempdir(), "apin-fsize-probe-%d" % os.getpid()), "wb") as fh:
        try:
            fh.write(b"\\0" * (32 << 20)); fh.flush(); out["big_write"] = "allowed"
        except OSError as exc:
            out["big_write"] = errno.errorcode.get(exc.errno, str(exc.errno))
    os.unlink(fh.name)
except PermissionError:
    out["big_write"] = "no-unlink"
os.unlink(target.name) if os.path.exists(target.name) else None
if "PAIR" in globals():
    PAIR[0].sendall(b"x"); out["pair"] = PAIR[1].recv(1).decode()
print(json.dumps(out))
"""
_DENIED = ("unix", "socketpair", "chmod", "utime", "truncate", "setsid", "fork", "spawn", "memfd", "shmget", "msgget",
           "semget")


def _guard_expectations(out):
    assert {k: out[k] for k in _DENIED} == dict.fromkeys(_DENIED, "denied")
    assert out["ioctl_flags"] == "ENOTTY" and out["inheritable"] is True and out["isatty"] is True
    assert out["big_write"] == "EFBIG" and out["big_alloc"] == "MemoryError" and out["thread"] is True


def test_worker_guard_refuses_sockets_metadata_and_session_changes():
    code = ("import socket\nPAIR = socket.socketpair()\nfrom harness import ns\nns.install_worker_guard()\n"
            "ns.limit_file_size()\nns.limit_address_space()\n" + _GUARD_PROBE)
    out = json.loads(subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout)
    _guard_expectations(out)
    assert out["pair"] == "x"  # a socketpair made before the guard (as the broker's is) keeps working


def test_launcher_applies_the_guard_and_bounds_output(tmp_path):
    from harness import ns

    launcher = ns.write_launcher(tmp_path, sys.executable)
    out = json.loads(subprocess.run([str(launcher), "-c", _GUARD_PROBE], cwd=ROOT, capture_output=True,
                                    text=True, check=True).stdout)
    _guard_expectations(out)
    spew = "import sys\nsys.stderr.write('x' * (4 << 20))\nsys.stderr.write('\\nLAST LINE\\n')\nprint('ok')"
    res = subprocess.run([str(launcher), "-c", spew], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and res.stdout == "ok\n"
    assert len(res.stderr) <= ns.OUTPUT_HEAD_BYTES + ns.OUTPUT_TAIL_BYTES + 200
    assert "bytes dropped" in res.stderr and res.stderr.rstrip().endswith("LAST LINE")
    bad = subprocess.run([str(launcher), "-c", "import sys; sys.exit(7)"], cwd=ROOT)
    assert bad.returncode == 7


@pytest.mark.parametrize("prefix", [0, 1, 2, 3])
def test_launcher_clipping_never_splits_a_utf8_character(tmp_path, prefix):
    from harness import ns

    launcher = ns.write_launcher(tmp_path, sys.executable)
    spew = (f"import sys\nsys.stderr.write('a' * {prefix} + '\\u00e9\\u20ac\\U0001F600' * 200000)\n"
            "sys.stderr.write('\\nLAST\\n')")
    res = subprocess.run([str(launcher), "-c", spew], cwd=ROOT, capture_output=True, timeout=60)
    text = res.stderr.decode("utf-8")  # strict, as grade.load_check decodes it
    assert res.returncode == 0 and "bytes dropped" in text and text.rstrip().endswith("LAST")


def test_nested_sbc_setup_error_is_not_a_candidate_failure(monkeypatch):
    def unavailable(*a, **k):
        raise SetupError("nested strict confinement unavailable (simulated)")

    monkeypatch.setattr(v2_eval, "check_sbc", unavailable)
    with pytest.raises(SetupError, match="simulated"):
        screen._run_legacy_screen(ROOT / "autoresearch" / "lanes" / "A0" / "start.py", lane="A0", seed=1, dim=2,
                                  n_chains=2, k_steps=4, adapt_draws=4, run_sbc=True, sbc_datasets=2,
                                  fail_fast=False)


def test_huge_candidate_messages_are_clipped_in_the_screen_result(monkeypatch):
    def loud(*a, **k):
        raise RuntimeError("\u00e9" * 5_000_000)

    monkeypatch.setattr(screen.grade, "load_check", loud)
    res = screen._run_legacy_screen(ROOT / "autoresearch" / "lanes" / "A0" / "start.py", lane="A0", seed=1, dim=2,
                                    n_chains=2, k_steps=4, adapt_draws=4, run_sbc=False, sbc_datasets=2,
                                    fail_fast=True)
    assert res["passed"] is False and len(res["stages"]["load_lint"]["error"]) < 2100
    assert len(res["first_failure"]) < 2200
    big = {"a": ["x" * 10**6] * 3, "b": {"c" * 10**4: "d"}}
    assert len(json.dumps(screen._clip_strings(big))) < 10_000


# ---------------------------------------------------------------------------
# Checkpoint 3 sixth re-review follow-ups
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tag", [2, 3, 31, 32, 10, 11])
def test_control_frames_have_a_small_limit(tag):
    a, b = socket.socketpair()
    try:
        b.sendall(struct.pack("<BI", tag, v2_ipc.MAX_CONTROL_FRAME_BYTES + 1))
        with pytest.raises(ContractError, match="over the"):
            v2_ipc.recv_frame(a, time.monotonic() + 5.0)
    finally:
        a.close()
        b.close()


def test_oversized_source_is_rejected_without_reading_it_all(tmp_path, monkeypatch):
    big = tmp_path / "big.py"
    big.write_bytes(b"#" * (logdensity.MAX_SOURCE_BYTES + 10))
    real_open = open
    reads = []

    class Spy:
        def __init__(self, fh):
            self.fh = fh
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.fh.close()
        def read(self, n=-1):
            reads.append(n)
            return self.fh.read(n)

    monkeypatch.setattr("builtins.open", lambda p, mode="r", *a, **k: Spy(real_open(p, mode, *a, **k))
                        if str(p) == str(big) else real_open(p, mode, *a, **k))
    with pytest.raises(ContractError, match="source cap"):
        _run(CountingTarget(), big, strict_sandbox=False)
    assert reads == [logdensity.MAX_SOURCE_BYTES + 1]


def test_legacy_screen_json_is_strict(monkeypatch, capsys):
    res = {"submission": "x", "lane": "A0", "passed": False, "first_failure": "sbc: boom",
           "stages": {"sbc": {"passed": False, "max_rank_z": float("inf"), "error": "e" * 10**5}}}
    monkeypatch.setattr(screen, "run_screen", lambda *a, **k: res)
    argv = ["autoresearch", "screen", "--lane", "A0", "--submission", str(ROOT / "examples" / "samplers" / "hmc.py"),
            "--json"]
    assert cli.main(argv) == 1
    out = json.loads(capsys.readouterr().out, parse_constant=lambda c: pytest.fail(f"non-strict token {c}"))
    assert out["stages"]["sbc"]["max_rank_z"] is None and len(out["stages"]["sbc"]["error"]) < 2100


def test_join_lane_o_prints_the_diagnostic_commands(capsys):
    assert cli.main(["join", "--lane", "O", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "apin v2 eval-o" in out and "--sbc" not in out
    assert "autoresearch eval --lane O" not in out and "autoresearch gate" not in out


def test_text_report_prints_missing_metrics_as_na():
    res = {"submission": "x", "lane": "A0", "passed": False, "first_failure": "f", "wall_s": 1.0,
           "stages": {"geometry_panel": {"geo_eff": None, "wall_s": 1.0,
                                         "targets": [{"family": "funnel", "passed": False, "eff": None,
                                                      "ess_gain": None, "adapt_cost": 81, "overhead_ratio": None,
                                                      "max_z": None, "z_thresh": 4.0, "reason": "r"}]},
                      "sbc": {"passed": False, "n_datasets": 2, "max_rank_z": None, "z_threshold": 3.5,
                              "min_ks_p": None, "wall_s": 1.0, "error": "e"}}}
    text = screen.format_screen_report(res)
    assert "geo_eff=n/a" in text and "eff=n/a" in text and "max_z=n/a" in text


def test_legacy_screen_lint_reads_a_bounded_source(tmp_path):
    big = tmp_path / "big.py"
    big.write_bytes(b"#" * (logdensity.MAX_SOURCE_BYTES + 10))
    res = screen._run_legacy_screen(big, lane="A0", seed=1, dim=2, n_chains=2, k_steps=4, adapt_draws=4,
                                    run_sbc=False, sbc_datasets=2, fail_fast=True)
    assert res["passed"] is False and "source cap" in res["first_failure"]


# ---------------------------------------------------------------------------
# Checkpoint 3 eighth re-review follow-ups
# ---------------------------------------------------------------------------

def test_served_oracle_calls_do_not_accumulate_points():
    class Rec:
        def __init__(self):
            self.step_seen = set()

        def log_density(self, theta):
            self.step_seen.add(bytes(theta))
            return 0.0

        def log_density_gradient(self, theta):
            self.step_seen.add(bytes(theta))
            return 0.0, np.zeros(2)

    c = Rec()
    a, b = socket.socketpair()
    try:
        for tag in (v2_ipc.TAG_OP_DENSITY, v2_ipc.TAG_OP_GRAD):
            v2_ipc._serve_op(a, tag, np.array([1.0, 2.0]).tobytes(), c, 2, time.monotonic() + 5.0)
            assert c.step_seen == set()
            v2_ipc._recv_frame(b, time.monotonic() + 5.0)
    finally:
        a.close()
        b.close()


def test_unreadable_model_manifest_is_a_setup_error(monkeypatch):
    def broken():
        raise json.JSONDecodeError("bad manifest", "", 0)

    monkeypatch.setattr(v2_targets.models_mod, "load", broken)
    with pytest.raises(SetupError, match="manifest unreadable"):
        v2_targets.load_stan_target("blr")


@pytest.mark.parametrize("cmd", ["eval-o", "screen"])
def test_unwritable_json_out_exits_2(monkeypatch, cmd, tmp_path, capsys):
    monkeypatch.setattr(v2_eval, "evaluate_track_o", lambda *a, **k: _fake_report("diagnostic_only"))
    monkeypatch.setattr(screen, "run_track_o_screen", lambda *a, **k: _fake_report("diagnostic_only"))
    argv = (["v2", "eval-o", "--submission", str(O_START), "--json-out", str(tmp_path)] if cmd == "eval-o"
            else ["autoresearch", "screen", "--lane", "O", "--submission", str(O_START), "--json-out", str(tmp_path)])
    assert cli.main(argv) == 2
    assert "OUTPUT ERROR" in capsys.readouterr().err


def test_live_lane_o_brief_offers_no_graded_starting_point(monkeypatch):
    from harness import autoresearch, flywheel

    row = {"lane": "O", "id": "n1", "speedup": 2.0, "verified": True, "title": "t", "hypothesis": "h"}
    monkeypatch.setattr(flywheel, "get_frontier", lambda **k: {"frontier": [row], "real_gate": "g"})
    monkeypatch.setattr(flywheel, "get_nodes", lambda **k: {"nodes": []})
    monkeypatch.setattr(flywheel, "get_claims", lambda **k: {"claims": []})
    out = autoresearch.build_research_brief("O", flywheel_url="https://example.invalid")
    assert "Starting Point on O" not in out and "--fork-of" not in out
    assert "apin v2 eval-o" in out


# ---------------------------------------------------------------------------
# Checkpoint 3 ninth re-review follow-ups: the exit-code contract at every boundary
# ---------------------------------------------------------------------------

_FULL_STDOUT = """
import sys
from harness import cli, v2_eval, screen
rep = v2_eval.V2EvalReport(outcome="diagnostic_only", submission="x", panel_seed=1, reps=1,
                           budget={"max_draws": 2, "max_evaluations": 1, "max_seconds": 1.0}, targets=[])
v2_eval.evaluate_track_o = lambda *a, **k: rep
screen.run_track_o_screen = lambda *a, **k: rep
res = {"submission": "x", "lane": "A0", "passed": True, "stages": {}}
screen.run_screen = lambda *a, **k: res
sys.exit(cli.main(sys.argv[1:]))
"""


@pytest.mark.parametrize("argv", [["v2", "eval-o", "--submission", str(O_START), "--json"],
                                  ["v2", "eval-o", "--submission", str(O_START)],
                                  ["autoresearch", "screen", "--lane", "O", "--submission", str(O_START)],
                                  ["autoresearch", "screen", "--lane", "A0", "--submission", str(O_START), "--json"]])
def test_stdout_write_failure_exits_2(argv):
    with open("/dev/full", "w") as full:
        r = subprocess.run([sys.executable, "-c", _FULL_STDOUT, *argv], cwd=ROOT, stdout=full,
                           stderr=subprocess.PIPE, text=True, timeout=120)
    assert r.returncode == 2, r.stderr
    assert "OUTPUT ERROR" in r.stderr


def test_host_lock_failures_are_setup_errors(monkeypatch):
    from harness import queue
    import contextlib

    @contextlib.contextmanager
    def broken_enter(*a, **k):
        raise FileExistsError("lock path unusable")
        yield  # pragma: no cover

    monkeypatch.setattr(queue, "eval_slot", broken_enter)
    with pytest.raises(SetupError, match="take the host evaluation lock"):
        with v2_eval.host_slot("job"):
            pass

    @contextlib.contextmanager
    def broken_exit(*a, **k):
        yield 0.0
        raise OSError("cannot unlock")

    monkeypatch.setattr(queue, "eval_slot", broken_exit)
    with pytest.raises(SetupError, match="release the host evaluation lock"):
        with v2_eval.host_slot("job"):
            pass
    with pytest.raises(KeyError):  # the body's own error passes unchanged
        with v2_eval.host_slot("job"):
            raise KeyError("body")


def test_unreadable_source_is_a_setup_error(tmp_path):
    sub = _sub(tmp_path, VALID, "locked.py")
    sub.chmod(0)
    try:
        if os.access(sub, os.R_OK):
            pytest.skip("running with privileges that ignore file modes")
        with pytest.raises(SetupError, match="cannot (read|snapshot) the submission"):
            v2_eval.evaluate_track_o(sub, ["blr"], reps=1, use_queue=False)
        with pytest.raises(SetupError, match="cannot (read|snapshot) the submission"):
            screen.run_screen(sub, lane="A0")
    finally:
        sub.chmod(0o644)


@pytest.mark.parametrize("extra", [["--seed", "-100"], ["--dim", "1"], ["--chains", "0"], ["--steps", "0"],
                                   ["--adapt-draws", "-1"], ["--sbc-datasets", "1"], ["--lane", "Z9"]])
def test_legacy_screen_rejects_unusable_arguments(extra, capsys, monkeypatch):
    monkeypatch.setattr(screen, "run_screen", lambda *a, **k: pytest.fail("setup must not start"))
    argv = ["autoresearch", "screen", "--submission", str(ROOT / "examples" / "samplers" / "hmc.py"), *extra]
    assert cli.main(argv) == 2
    assert "ARGUMENT ERROR" in capsys.readouterr().err


def test_legacy_screen_missing_submission_exits_2(tmp_path, capsys):
    argv = ["autoresearch", "screen", "--lane", "A0", "--submission", str(tmp_path / "nope.py")]
    assert cli.main(argv) == 2
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize("body,match", [
    ('print("APIN_SCREEN_RESULT {\\"passed\\": tr")', "unreadable result"),
    ('print("APIN_SCREEN_RESULT [1, 2]")', "not an object"),
    ('print("APIN_SCREEN_RESULT {\\"lane\\": \\"A0\\"}")', "incomplete result"),
])
def test_malformed_supervisor_results_are_setup_errors(monkeypatch, body, match):
    monkeypatch.setattr(screen, "_supervisor_command", lambda args: [sys.executable, "-c", body])
    with pytest.raises(SetupError, match=match):
        screen.run_legacy_screen_supervised({"submission": "x", "lane": "A0"}, timeout_s=60)


def test_supervisor_launcher_failure_is_a_setup_error(monkeypatch):
    code = ("import sys\nfrom harness import ns, screen\n"
            "def no(*a, **k):\n    raise PermissionError('noexec mount')\n"
            "ns.write_launcher = no\nsys.exit(screen._supervisor_main(sys.argv[1:]))\n")
    monkeypatch.setattr(screen, "_supervisor_command", lambda args: [sys.executable, "-c", code, json.dumps(args)])
    with pytest.raises(SetupError, match="noexec mount"):
        screen.run_legacy_screen_supervised({"submission": "x", "lane": "A0"}, timeout_s=60)


def test_approximate_must_return_the_documented_pair():
    with pytest.raises(ValueError, match="must return"):
        v2_ipc.encode_approx_result(np.zeros((3, 2)))
    assert v2_ipc.encode_approx_result((np.zeros((3, 2)), None))


# ---------------------------------------------------------------------------
# Checkpoint 3 tenth re-review follow-ups
# ---------------------------------------------------------------------------

def test_report_arrays_are_never_truncated():
    spec = v2_eval.SummaryReference("lsat_model").spec
    assert len(spec.names) > 1000
    data = {"names": list(spec.names), "errors": [0.5] * len(spec.names)}
    out = json.loads(json.dumps(screen._clip_strings(data)))
    assert out["names"] == list(spec.names) and len(out["errors"]) == len(spec.names)


@pytest.mark.parametrize("argv", [["v2", "eval-o", "--submission", str(O_START), "--json"],
                                  ["v2", "eval-o", "--submission", str(O_START), "--reps", "0"],
                                  ["autoresearch", "screen", "--lane", "A0", "--submission", str(O_START)]])
def test_full_stdout_and_stderr_still_exit_2(argv):
    with open("/dev/full", "w") as full:
        r = subprocess.run([sys.executable, "-c", _FULL_STDOUT, *argv], cwd=ROOT, stdout=full, stderr=full,
                           timeout=120)
    assert r.returncode == 2


def test_legacy_lint_host_failures_are_setup_errors(monkeypatch, tmp_path):
    def cannot_start(*a, **k):
        raise FileNotFoundError("python vanished")

    monkeypatch.setattr(screen.grade, "load_check", cannot_start)
    kw = dict(lane="A0", seed=1, dim=2, n_chains=2, k_steps=4, adapt_draws=4, run_sbc=False, sbc_datasets=2,
              fail_fast=True)
    with pytest.raises(SetupError, match="cannot start the load check"):
        screen._run_legacy_screen(ROOT / "autoresearch" / "lanes" / "A0" / "start.py", **kw)
    with pytest.raises(SetupError, match="not found"):
        screen._run_legacy_screen(tmp_path / "gone.py", **kw)


def test_deadline_before_confinement_is_a_setup_error(fake_worker):
    sub = fake_worker("time.sleep(5)\nconfined()\nready()\nrecv()\n")
    with pytest.raises(SetupError, match="before the worker was confined"):
        _run(CountingTarget(), sub, _budget(seconds=0.5), strict_sandbox=False)


def test_deadline_after_confinement_stays_a_budget_failure(fake_worker):
    sub = fake_worker("confined()\ntime.sleep(5)\nready()\nrecv()\n")
    with pytest.raises(BudgetExceeded):
        _run(CountingTarget(), sub, _budget(seconds=0.5), strict_sandbox=False)


# ---------------------------------------------------------------------------
# Checkpoint 3 eleventh re-review follow-ups
# ---------------------------------------------------------------------------

def test_every_replicate_runs_one_snapshot_of_the_source(tmp_path, monkeypatch):
    import hashlib

    sub = _sub(tmp_path, VALID, "edited.py")
    original = hashlib.sha256(sub.read_bytes()).hexdigest()
    seen = []

    def fake_run(target, path, budget, **k):
        seen.append((Path(path), hashlib.sha256(Path(path).read_bytes()).hexdigest()))
        sub.write_text(VALID + "\n# edited while the evaluation runs\n")  # the owner saves a new version
        raise ContractError("stop after recording")

    monkeypatch.setattr(v2_ipc, "run_isolated_approximate", fake_run)
    # a failed replicate ends its model, so two models give two runs, with an edit between them
    rep = v2_eval.evaluate_track_o(sub, ["blr", "eight_schools_noncentered"], reps=1, use_queue=False,
                                   strict_sandbox=False)
    assert len(seen) == 2 and len({p for p, _ in seen}) == 1 and seen[0][0] != sub
    assert {d for _, d in seen} == {original} and rep.source_sha256 == original
    assert rep.submission == str(sub.resolve()) and not seen[0][0].exists()  # snapshot removed afterwards


@pytest.mark.parametrize("flag", ["--sbc", "--fail-fast"])
def test_lane_o_rejects_legacy_only_flags(flag, capsys, monkeypatch):
    monkeypatch.setattr(screen, "run_track_o_screen", lambda *a, **k: pytest.fail("setup must not start"))
    assert cli.main(["autoresearch", "screen", "--lane", "O", "--submission", str(O_START), flag]) == 2
    assert "legacy lanes" in capsys.readouterr().err


@pytest.mark.parametrize("exc,setup", [(OSError(28, "No space left on device"), True),
                                       (ConnectionResetError("worker reset the socket"), False),
                                       (TimeoutError("worker timed out"), False)])
def test_abi_replay_host_errors_are_setup_errors(monkeypatch, exc, setup):
    monkeypatch.setattr(screen.grade, "load_check", lambda *a, **k: None)

    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(screen.ipc, "execute_run_isolated", boom)
    kw = dict(lane="A0", seed=1, dim=2, n_chains=2, k_steps=4, adapt_draws=4, run_sbc=False, sbc_datasets=2,
              fail_fast=True)
    sub = ROOT / "autoresearch" / "lanes" / "A0" / "start.py"
    if setup:
        with pytest.raises(SetupError, match="could not run here"):
            screen._run_legacy_screen(sub, **kw)
    else:
        res = screen._run_legacy_screen(sub, **kw)
        assert res["passed"] is False and res["first_failure"].startswith("abi_replay")


# ---------------------------------------------------------------------------
# Checkpoint 3 twelfth re-review follow-ups
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lane,extra,flag", [
    ("O", ["--dim", "4"], "--dim"), ("O", ["--chains", "4"], "--chains"), ("O", ["--steps", "3"], "--steps"),
    ("O", ["--adapt-draws", "5"], "--adapt-draws"), ("O", ["--sbc-datasets", "4"], "--sbc-datasets"),
    ("A0", ["--max-seconds", "1"], "--max-seconds"), ("A0", ["--models", "blr"], "--models"),
    ("A0", ["--reps", "3"], "--reps"), ("A0", ["--max-evals", "10"], "--max-evals"),
    ("A0", ["--max-draws", "10"], "--max-draws"),
    ("O", ["--adapt-draws", "0"], "--adapt-draws"), ("A0", ["--max-seconds", "0"], "--max-seconds"),
    ("A0", ["--reps", "0"], "--reps")])
def test_screen_rejects_flags_of_the_other_lane(lane, extra, flag, capsys, monkeypatch):
    monkeypatch.setattr(screen, "run_track_o_screen", lambda *a, **k: pytest.fail("setup must not start"))
    monkeypatch.setattr(screen, "run_screen", lambda *a, **k: pytest.fail("setup must not start"))
    sub = O_START if lane == "O" else ROOT / "autoresearch" / "lanes" / "A0" / "start.py"
    assert cli.main(["autoresearch", "screen", "--lane", lane, "--submission", str(sub), *extra]) == 2
    err = capsys.readouterr().err
    assert "ARGUMENT ERROR" in err and flag in err


_NOISY_SETUP = """
import os, sys
from harness import cli, v2_eval, screen
rep = v2_eval.V2EvalReport(outcome="diagnostic_only", submission="x", panel_seed=1, reps=1,
                           budget={"max_draws": 2, "max_evaluations": 1, "max_seconds": 1.0}, targets=[])
def noisy(*a, **k):
    print("Downloading BridgeStan source ...")          # Python-level, like a dependency's progress
    os.system("echo make: building model")             # a child writing to fd 1
    return rep
v2_eval.evaluate_track_o = noisy
sys.exit(cli.main(sys.argv[1:]))
"""


def test_setup_output_never_reaches_json_stdout():
    r = subprocess.run([sys.executable, "-c", _NOISY_SETUP, "v2", "eval-o", "--submission", str(O_START), "--json"],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["outcome"] == "diagnostic_only"
    assert "Downloading BridgeStan" in r.stderr and "make: building model" in r.stderr


def test_setup_output_stays_off_stdout_when_stderr_is_closed():
    r = subprocess.run([sys.executable, "-c", _NOISY_SETUP, "v2", "eval-o", "--submission", str(O_START), "--json"],
                       cwd=ROOT, stdout=subprocess.PIPE, stderr=None, text=True, timeout=120,
                       preexec_fn=lambda: os.close(2))
    assert r.returncode == 0
    assert json.loads(r.stdout)["outcome"] == "diagnostic_only"


def test_json_out_aliasing_stdout_is_an_argument_error(tmp_path):
    out = tmp_path / "report.json"
    with open(out, "w") as fh:
        r = subprocess.run([sys.executable, "-c", _FULL_STDOUT, "v2", "eval-o", "--submission", str(O_START),
                            "--json-out", str(out), "--json"], cwd=ROOT, stdout=fh, stderr=subprocess.PIPE,
                           text=True, timeout=120)
    assert r.returncode == 2 and "stdout is redirected to" in r.stderr


def test_candidate_text_cannot_fake_a_verdict_line():
    evil = "boom\n[apin v2 eval-o] outcome=diagnostic_only\x1b[2K\r"
    rec = v2_eval.ReplicateRecord(rep_id=0, seed=1, requested_budget={}, error=evil)
    t = v2_eval.TargetEvalReport(model="blr", status="invalid", reason=evil, setup_wall_s=0.0, cost_weights={},
                                 functional_names=[], replicate_errors=[], ref_mcse_sd=[], disputed=[],
                                 below_reference_resolution=[], per_replicate=[rec])
    rep = v2_eval.V2EvalReport(outcome="invalid", submission="x", panel_seed=1, reps=1,
                               budget={"max_draws": 2, "max_evaluations": 1, "max_seconds": 1.0}, targets=[t])
    for text in (v2_eval.format_track_o_report(rep),
                 screen.format_screen_report({"submission": "x", "lane": "A0", "passed": False, "wall_s": 1.0,
                                              "first_failure": evil, "stages": {}})):
        assert "\x1b" not in text and "\r" not in text
        assert sum(ln.lstrip().startswith("[apin") for ln in text.splitlines()) == 1


def test_interrupted_sbc_reports_only_what_it_measured():
    calls = []

    def runner(target, budget, seed):
        calls.append(seed)
        if len(calls) == 3:
            raise ContractError("candidate failed on dataset 2")
        d = np.random.default_rng(seed).standard_normal((40, target.dim))
        return d, np.full(40, 1 / 40), 10.0 * len(calls)

    res = v2_eval.check_sbc(None, v2_eval.ApproxBudget(40, 1000, 10.0), n_datasets=8, seed=3, runner=runner,
                            cost_weights=v2_eval.SYNTHETIC_COST_WEIGHTS)
    assert res.passed is False and res.n_datasets == 8 and res.n_completed == 2
    assert res.min_ks_p is None and res.max_rank_z is None and res.mean_cost == pytest.approx(15.0)
