"""One persistent JSON Lines subprocess for the numenomics PFN worker."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from ._pfn_laws import BERNOULLI, AnalyticLaw, Grid, JointPredictiveLaw, M

PROTOCOL = "numenomics.pfn_worker.v2"
LEGACY_PROTOCOL = "numenomics.pfn_worker.v1"
DEFAULT_BINARY = (
    Path(__file__).resolve().parents[2] / "numenomics/target/release/examples/pfn_worker"
)


def worker_path():
    return Path(os.environ.get("NUMENOMICS_PFN_WORKER", DEFAULT_BINARY)).resolve()


def visible_request(request, *, extra_spec=True):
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
    if extra_spec:
        spec.update(
            student_nu=r.nu if r.model == "student" else None,
            gp_kernel=(
                {
                    "kind": r.kernel,
                    "length_scale": float(r.length_scale),
                    "amplitude": 1.0,
                    "noise_sd": 0.1,
                }
                if r.model == "gp"
                else None
            ),
            residual_ar1=r.model == "simplex_ar",
            effect_constraint={
                "positive_media": "positive_media",
                "simplex_ar": "simplex_donors",
            }.get(r.model),
            pooling_group_dim=2 if np.any(r.groups) or np.any(r.query_groups) else None,
            auto_discover=bool(r.auto_discover),
        )
        if len(r.bank) == 1 and first.warp:
            spec["warp_params"] = list(first.warp)
        if r.lags is not None:
            context["lag_windows"] = r.lags.tolist()
        for j, query in enumerate(queries):
            if r.query_lags is not None:
                query["lag_windows"] = r.query_lags[j].tolist()
            if r.policy_lags is not None:
                query["policy_lag_windows"] = r.policy_lags[j].tolist()
    return {"spec": spec, "context": context, "queries": queries}


def _continuous_law(data, request):
    """Only numeric arrays cross this boundary. JSON null denotes a Gaussian df."""

    def numeric(x):
        a = np.asarray(x)
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("invalid continuous law array")
        return a

    if not isinstance(data, dict) or data.get("kind") != "elliptical_mixture":
        raise ValueError("unknown continuous law")
    if "latent" in data and data["latent"] is not bool(request.latent):
        raise ValueError("worker estimand mismatch")
    try:
        means = numeric(data["means"])
        if means.ndim != 2 or means.shape[1] != request.m:
            raise ValueError("invalid continuous law dimensions")
        dfs = data["dfs"]
        if any(
            v is not None and (type(v) not in (int, float) or not np.isfinite(v) or v <= 0)
            for v in dfs
        ):
            raise ValueError("invalid degrees of freedom")
        if "log_weights" in data:
            logw = numeric(data["log_weights"])
        else:
            weights = numeric(data["weights"])
            if np.any(weights <= 0) or not np.isclose(weights.sum(), 1, atol=1e-10, rtol=0):
                raise ValueError("invalid continuous mixture weights")
            logw = np.log(weights)
        return AnalyticLaw(
            logw,
            means,
            [numeric(f) for f in data["factors"]],
            latent=request.latent,
            dfs=dfs,
            diag_var=numeric(data["diag_var"]),
        )
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed continuous law") from exc


def decode_prediction(response, request, *, prefer_continuous=True):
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
    dyadic = JointPredictiveLaw(
        p["gate_counts"],
        np.reshape(p["state_cell_counts"], (r, m, k)),
        grid,
        p["affine_shift"],
        p["affine_scale"],
        unit_fallback=p.get("unit_fallback", False),
    )
    if prefer_continuous and not request.binary and p.get("continuous_law") is not None:
        return _continuous_law(p["continuous_law"], request)
    return dyadic


class WorkerUnavailable(RuntimeError):
    pass


class NumenomicsPFN:
    method_id = "NumenomicsPFN"

    def __init__(
        self,
        path=None,
        timeout=30.0,
        seed=0,
        config=None,
        *,
        auto_discover=False,
        prefer_continuous=True,
        extra_spec=True,
    ):
        self.path = Path(path).resolve() if path else worker_path()
        self.timeout, self.seed = timeout, seed
        self.auto_discover = auto_discover
        self.prefer_continuous = prefer_continuous
        self.extra_spec = extra_spec
        self.protocol = None
        self._legacy_media = False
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
            [str(self.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.executor = ThreadPoolExecutor(max_workers=1)
        try:
            ping = self.call("ping")
            self.protocol = ping["protocol"]
            if self.protocol not in (PROTOCOL, LEGACY_PROTOCOL) or ping["dyadic_m"] != M:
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

    def _visible(self, request):
        if self.auto_discover:
            request = replace(request, auto_discover=True)
        if request.auto_discover and not self.extra_spec:
            raise WorkerUnavailable("worker does not support automatic discovery")
        packet = visible_request(request, extra_spec=self.extra_spec)
        if self.protocol == PROTOCOL or self._legacy_media:
            # Rust's wire contract expects [row, lag, channel] and omits the
            # single-design warp field (kept in visible_request for digesting).
            packet["spec"].pop("warp_params", None)
            for block in (packet["context"], *packet["queries"]):
                for key in ("lag_windows", "policy_lag_windows"):
                    if key in block:
                        block[key] = np.asarray(block[key]).swapaxes(-1, -2).tolist()
        return packet

    def _request(self, cmd, fields):
        if self.process is None and self.protocol is None:
            if self.binary_sha256 is not None:
                raise RuntimeError("worker session closed, frozen state must be reloaded")
            self.__enter__()
        try:
            return self.call(cmd, **fields())
        except RuntimeError as exc:
            # Some workers advertise v1 while supporting the extended schema.
            # Only retry a v1 deserialization rejection (before any state change).
            if (
                self.protocol != LEGACY_PROTOCOL
                or not self.extra_spec
                or "unknown field" not in str(exc)
            ):
                raise
            if "unknown field `warp_params`" in str(exc):
                self._legacy_media = True
            else:
                self.extra_spec = False
            return self.call(cmd, **fields())

    def train_batch(self, tasks):
        tasks = list(tasks)

        def fields():
            return {
                "tasks": [
                    dict(**self._visible(r), outcomes=np.asarray(y).tolist()) for r, y in tasks
                ]
            }

        result = self._request("train_batch", fields)
        if result["n_tasks"] != len(tasks) or not np.isfinite(result["mean_loss"]):
            raise ValueError("inconsistent worker training response")
        return result["mean_loss"]

    def freeze(self):
        result = self.call("freeze")
        if result["schema"] not in ("numenomics.frozen_pfn.v1", "numenomics.frozen_pfn.v2"):
            raise ValueError("unknown frozen schema")
        return json.dumps(result["artifact"], allow_nan=False).encode()

    def load(self, artifact):
        self.call("load", artifact=json.loads(artifact))

    def predict(self, request, rng=None, size=512):
        response = self._request("predict", lambda: self._visible(request))
        data = response.get("continuous_law")
        if (
            self.protocol == PROTOCOL
            and self.prefer_continuous
            and not request.binary
            and data is None
        ):
            raise ValueError("v2 worker omitted continuous law")
        # v1's sole continuous variant was untagged. Only promote the complete
        # legacy shape. The public decoder always requires an explicit kind.
        if (
            self.protocol == LEGACY_PROTOCOL
            and isinstance(data, dict)
            and set(data) == {"latent", "dfs", "log_weights", "means", "diag_var", "factors"}
        ):
            response = response | {"continuous_law": data | {"kind": "elliptical_mixture"}}
        return decode_prediction(response, request, prefer_continuous=self.prefer_continuous)

    def eval_probes(self, request, y, p, a, n_draws=8, draw_seed=12345):
        """For public parity fixtures only. Never used by the scoring path."""
        return self._request(
            "eval_probes",
            lambda: dict(
                **self._visible(request),
                probe_y=list(y),
                probe_p=list(p),
                linear_weights=list(a),
                n_draws=n_draws,
                draw_seed=draw_seed,
            ),
        )


class NumenomicsPFNAuto(NumenomicsPFN):
    method_id = "NumenomicsPFNAuto"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, auto_discover=True, **kwargs)


class NumenomicsPFNDyadic(NumenomicsPFN):
    method_id = "NumenomicsPFNDyadic"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, prefer_continuous=False, **kwargs)
