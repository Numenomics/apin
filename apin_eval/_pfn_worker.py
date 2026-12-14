"""One persistent JSON Lines subprocess for numenomics.pfn_worker.v1."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ._pfn_laws import BERNOULLI, Grid, JointPredictiveLaw, M

PROTOCOL = "numenomics.pfn_worker.v1"
DEFAULT_BINARY = Path(__file__).resolve().parents[2] / "numenomics/target/release/examples/pfn_worker"


def worker_path():
    return Path(os.environ.get("NUMENOMICS_PFN_WORKER", DEFAULT_BINARY)).resolve()


def visible_request(request):
    """Allowlist the protocol fields. Precomputed features bind the entire history."""
    r = request.canonical()
    first = r.bank[0]

    def prior(d):
        return {
            "prior_mean": d.mean.tolist(),
            "prior_precision_diag": d.precision.tolist(),
            "nig_a0": d.a0,
            "nig_b0": d.b0,
            "known_noise_sd": d.noise,
        }

    candidates = []
    if len(r.bank) > 1:
        for d in r.bank:
            candidates.append(
                dict(
                    **prior(d),
                    prior_weight=d.weight,
                    warp_params=list(d.warp),
                    context_features=d.x.tolist(),
                    query_features=d.q.tolist(),
                    context_rel_precision=r.w.tolist(),
                    query_rel_precision=r.wq.tolist(),
                )
            )
    spec = dict(
        response_kind="bernoulli" if r.binary else "continuous",
        feature_dim=len(first.mean),
        **prior(first),
        prior_center=0.0,
        prior_scale=1.0,
        latent=bool(r.latent),
        bank_candidates=candidates,
    )
    context = {
        "features": first.x.tolist(),
        "outcomes": r.y.tolist(),
        "rel_precision": r.w.tolist(),
        "group_ids": r.groups.tolist(),
        "timestamps": r.times.tolist(),
    }
    queries = [
        {
            "features": first.q[j].tolist(),
            "rel_precision": float(r.wq[j]),
            "group_id": int(r.query_groups[j]),
            "timestamp": float(r.query_times[j]),
            "event_id": int(r.event_ids[j]),
        }
        for j in range(r.m)
    ]
    return {"spec": spec, "context": context, "queries": queries}


def decode_prediction(response, request):
    p = response
    r, m, k = p["n_states"], p["n_queries"], p["n_cells"]
    expected = "bernoulli" if request.binary else "continuous"
    if (
        p["response_kind"] != expected
        or p["dyadic_m"] != M
        or type(p.get("unit_fallback", False)) is not bool
        or m != request.m
        or any(type(i) is not int or not 1 <= i <= M for i in (r, m, k))
        or (not request.binary and k < 3)
        or len(p["gate_counts"]) != r
        or len(p["state_cell_counts"]) != r * m * k
        or np.shape(p["affine_shift"]) != (m,)
        or np.shape(p["affine_scale"]) != (m,)
        or any(type(i) is not int for key in ("gate_counts", "state_cell_counts") for i in p[key])
        or np.ndim(p["state_cell_counts"]) != 1
    ):
        raise ValueError("invalid worker dimensions or response kind")
    if request.binary:
        if p["grid_edges"] != []:
            raise ValueError("unexpected binary edges")
        grid = BERNOULLI
    else:
        grid = Grid(
            p["grid_edges"],
            (p["tail_lambda_left"], p["tail_lambda_right"]),
            (p["tail_nu_left"], p["tail_nu_right"]),
        )
    return JointPredictiveLaw(
        p["gate_counts"],
        np.reshape(p["state_cell_counts"], (r, m, k)),
        grid,
        p["affine_shift"],
        p["affine_scale"],
        unit_fallback=p.get("unit_fallback", False),
    )


class WorkerUnavailable(RuntimeError):
    pass


class NumenomicsPFN:
    method_id = "NumenomicsPFN"

    def __init__(self, path=None, timeout=30.0, seed=0, config=None):
        self.path = Path(path).resolve() if path else worker_path()
        self.timeout, self.seed = timeout, seed
        self.config = {
            "n_states": 8,
            "n_interior_bars": 32,
            "grid_lo": -4.0,
            "grid_hi": 4.0,
            "tail_lambda_left": 1.0,
            "tail_lambda_right": 1.0,
            "tail_nu_left": 3,
            "tail_nu_right": 3,
            "hidden_dim": 16,
            "lr": 0.003,
            "weight_decay": 0.0001,
            "max_grad_norm": 1.0,
            "mode": "learned",
            "balanced_rho": None,
        } | (config or {})
        self.process = None
        self.binary_sha256 = None
        self.status = (
            "available" if self.path.is_file() and os.access(self.path, os.X_OK) else "unavailable"
        )

    def __enter__(self):
        if self.status == "unavailable":
            raise WorkerUnavailable(f"PFN worker unavailable: {self.path}")
        if self.process is not None:
            return self
        with self.path.open("rb") as f:
            self.binary_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        self.process = subprocess.Popen(
            [str(self.path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self.executor = ThreadPoolExecutor(max_workers=1)
        try:
            ping = self.call("ping")
            if ping["protocol"] != PROTOCOL or ping["dyadic_m"] != M:
                raise ValueError("incompatible worker protocol")
            self.call("init", seed=self.seed, config=self.config)
        except Exception:
            self.close()
            raise
        return self

    def close(self):
        if self.process is not None:
            p = self.process
            p.kill()
            p.wait()
            self.executor.shutdown()
            p.stdin.close()
            p.stdout.close()
            self.process = None

    def __exit__(self, *_):
        self.close()

    def call(self, cmd, **fields):
        if self.process is None:
            if self.binary_sha256 is not None:
                raise RuntimeError("worker session closed, frozen state must be reloaded")
            self.__enter__()
        p = self.process
        line = json.dumps(dict(cmd=cmd, **fields), allow_nan=False).encode() + b"\n"

        def exchange():
            p.stdin.write(line)
            p.stdin.flush()
            return p.stdout.readline(64 * 1024 * 1024)

        try:
            raw = self.executor.submit(exchange).result(timeout=self.timeout)
            reply = json.loads(raw)
        except Exception:
            self.close()
            raise
        if not isinstance(reply, dict):
            raise TypeError("expected worker reply object")
        if reply.get("ok") is not True:
            raise RuntimeError(reply.get("error", "worker command failed"))
        return reply

    def train_batch(self, tasks):
        batch = [dict(**visible_request(r), outcomes=np.asarray(y).tolist()) for r, y in tasks]
        result = self.call("train_batch", tasks=batch)
        if result["n_tasks"] != len(batch) or not np.isfinite(result["mean_loss"]):
            raise ValueError("inconsistent worker training response")
        return result["mean_loss"]

    def freeze(self):
        result = self.call("freeze")
        if result["schema"] != "numenomics.frozen_pfn.v1":
            raise ValueError("unknown frozen schema")
        return json.dumps(result["artifact"], allow_nan=False).encode()

    def load(self, artifact):
        self.call("load", artifact=json.loads(artifact))

    def predict(self, request, rng=None, size=512):
        return decode_prediction(self.call("predict", **visible_request(request)), request)

    def eval_probes(self, request, y, p, a, n_draws=8, draw_seed=12345):
        """For public parity fixtures only. Never used by the scoring path."""
        return self.call(
            "eval_probes",
            **visible_request(request),
            probe_y=list(y),
            probe_p=list(p),
            linear_weights=list(a),
            n_draws=n_draws,
            draw_seed=draw_seed,
        )
