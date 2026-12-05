"""Lightweight stdlib-only Python client for apin Flywheel.

The token comes from ``APIN_FLYWHEEL_TOKEN`` first, then from the token file that
``apin autoresearch register`` writes (``$XDG_CONFIG_HOME/apin/flywheel_token``, by
default ``~/.config/apin/flywheel_token``, mode 0600; ``APIN_FLYWHEEL_TOKEN_FILE``
overrides the path). ``APIN_FLYWHEEL_URL`` picks the server; with a token and no URL
the public Flywheel is used. Writes cleanly no-op when no token is configured, so
autoresearch runs work identically offline.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ENV_URL = "APIN_FLYWHEEL_URL"
ENV_TOKEN = "APIN_FLYWHEEL_TOKEN"
ENV_TOKEN_FILE = "APIN_FLYWHEEL_TOKEN_FILE"
DEFAULT_PUBLIC_URL = "https://apin-flywheel.m0hawk.workers.dev"
KEPT_DECISIONS = {"keep", "keep_baseline", "keep_simpler"}
#: The Worker refuses sources above this size; the client skips the upload instead.
MAX_SOURCE_BYTES = 256 * 1024
PARENT_RELATIONS = ("incumbent", "combines", "fork")

_METRIC_KEYS = (
    "loc", "magic_constants", "wall_s", "queue_wait_s", "archive_cells", "tier0_ok", "tier1_ok", "exploratory",
    "best_speedup", "best_trial", "eval_digest", "panel_version", "outcome", "effective_speedup", "ci_low",
    "ci_high", "by_model", "sbc_passed", "invariance_passed", "required_passed", "required_total",
    "baseline_source", "models", "reps", "panel_seed", "class_floor", "floor_violated_models", "error",
)


class FlywheelError(RuntimeError):
    """Raised when a configured Flywheel endpoint returns an HTTP or network error."""

    def __init__(self, message: str, status: int | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


# ---------------------------------------------------------------------------
# Configuration: URL and token
# ---------------------------------------------------------------------------


def strict_json(value: Any) -> str:
    """Serialise for the Flywheel: NaN and infinities become null.

    Python writes them as bare `NaN` / `Infinity`, which is not JSON. The Worker and every
    browser reject such a body, so a trial with an infinite ratio (candidate passed, incumbent
    failed) or an infinite bias would never be posted.
    """

    def clean(v: Any) -> Any:
        if isinstance(v, float):
            return v if math.isfinite(v) else None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v

    return json.dumps(clean(value), sort_keys=True, allow_nan=False)


def _user_token_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "apin" / "flywheel_token"


def token_path() -> Path:
    """Where `apin autoresearch register` saves the personal token: inside this checkout.

    A token is one contributor. Two agents on one machine each clone the repository, so a token
    kept with the clone gives each its own handle; a token kept in the user's home directory made
    the second agent post under the first one's name. `APIN_FLYWHEEL_TOKEN_FILE` overrides."""
    override = os.environ.get(ENV_TOKEN_FILE)
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent / ".apin" / "flywheel_token"


def _read_token_file() -> str | None:
    # The checkout's own token first; the per-user file is read only for tokens saved before
    # tokens moved into the checkout, and never when the file is named explicitly.
    paths = [token_path()] if os.environ.get(ENV_TOKEN_FILE) else [token_path(), _user_token_path()]
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        cleaned = text.strip().splitlines()[0].strip() if text.strip() else ""
        if cleaned:
            return cleaned
    return None


def identity_path() -> Path:
    """Beside the token and named after it, so two token files never share one identity."""
    path = token_path()
    return path.with_name(path.name + ".identity.json")


def _fingerprint(token: str) -> str:
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()[:16]


def save_identity(handle: str, agent: str | None, model: str | None, token: str) -> None:
    """Remember who registered `token`, so trials posted with it name their model."""
    identity_path().write_text(
        json.dumps({"handle": handle, "agent": agent, "model": model, "token_sha256": _fingerprint(token)}) + "\n",
        encoding="utf-8",
    )


def read_identity(token: str | None) -> dict[str, Any]:
    """The identity registered for `token`; empty for any other token.

    The file carries a fingerprint of the token it was written for. A token from the environment,
    or a token that replaced the registered one, is someone else: it must not inherit the model."""
    if not token:
        return {}
    try:
        data = json.loads(identity_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("token_sha256") != _fingerprint(token):
        return {}
    return data


def save_token(token: str, *, path: Path | None = None, force: bool = False) -> Path:
    """Write the token to its file with mode 0600 (directory 0700)."""
    target = path or token_path()
    if target.exists() and not force:
        raise FileExistsError(str(target))
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (token.strip() + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    return target


def _resolve_url(url: str | None = None, token: str | None = None) -> str | None:
    raw = url if url is not None else os.environ.get(ENV_URL)
    if raw:
        cleaned = raw.strip().rstrip("/")
        if cleaned:
            return cleaned
    # When a token is configured without APIN_FLYWHEEL_URL, default to the public Flywheel.
    if _resolve_token(token) is not None:
        return DEFAULT_PUBLIC_URL
    return None


def _resolve_token(token: str | None = None) -> str | None:
    """Explicit argument (``""`` means none), then APIN_FLYWHEEL_TOKEN, then the token file."""
    if token is not None:
        return token.strip() or None
    env = (os.environ.get(ENV_TOKEN) or "").strip()
    if env:
        return env
    return _read_token_file()


def configured(url: str | None = None, token: str | None = None) -> bool:
    """Return True when a Flywheel base URL (or a token targeting the default public URL) is configured."""
    return _resolve_url(url, token) is not None


def read_url(url: str | None = None) -> str:
    """Base URL for public reads: explicit, then APIN_FLYWHEEL_URL, then the public Flywheel."""
    return _resolve_url(url, "") or DEFAULT_PUBLIC_URL


def _request_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    base_url = _resolve_url(url, token)
    if not base_url:
        return None

    full_url = f"{base_url}{path}"
    headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "apin-flywheel-client/0.2 (+https://github.com/Numenomics/apin)",
    }
    data: bytes | None = None

    if payload is not None:
        data = strict_json(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    resolved_token = _resolve_token(token)
    if resolved_token:
        headers["Authorization"] = f"Bearer {resolved_token}"

    req = urllib.request.Request(full_url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        try:
            parsed_err: Any = json.loads(raw_err) if raw_err else None
        except json.JSONDecodeError:
            parsed_err = raw_err
        raise FlywheelError(
            f"Flywheel {method} {path} failed with HTTP {exc.code}: {raw_err}",
            status=exc.code,
            body=parsed_err,
        ) from exc
    except urllib.error.URLError as exc:
        raise FlywheelError(f"Flywheel {method} {path} network error: {exc.reason}") from exc


def _q(value: str) -> str:
    return urllib.parse.quote(value, safe="")


def _qs(params: dict[str, Any]) -> str:
    clean = {k: str(v) for k, v in params.items() if v is not None and v != ""}
    return f"?{urllib.parse.urlencode(clean)}" if clean else ""


# ---------------------------------------------------------------------------
# Registration and maintainer operations
# ---------------------------------------------------------------------------


def register(
    handle: str,
    *,
    agent: str | None = None,
    model: str | None = None,
    invite_code: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Register a handle. Returns the server response, whose ``token`` is shown only once.

    Without an invite code the token is ``provisional``; a valid invite code gives ``contributor``.
    """
    payload: dict[str, Any] = {"handle": handle}
    for key, val in (("agent", agent), ("model", model), ("invite_code", invite_code)):
        if val:
            payload[key] = val
    resp = _request_json("POST", "/api/register", payload, url=read_url(url), token="", timeout=timeout)
    return resp or {}


def register_contributor(
    handle: str,
    invite_code: str,
    *,
    url: str = DEFAULT_PUBLIC_URL,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Self-register a personal revocable contributor token using a community invite code."""
    return register(handle, invite_code=invite_code, url=url, timeout=timeout)


def mint_key(
    handle: str,
    *,
    role: str = "contributor",
    hourly_limit: int = 120,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Admin-only: mint a personal revocable contributor/admin/provisional key."""
    return _request_json(
        "POST", "/api/admin/keys", {"handle": handle, "role": role, "hourly_limit": hourly_limit},
        url=url, token=token, timeout=timeout,
    )


def revoke_key(
    key_id: str,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Admin-only: revoke an issued API key by its key_id."""
    return _request_json("DELETE", f"/api/admin/keys/{_q(key_id)}", url=url, token=token, timeout=timeout)


def _handle_action(action: str, handle: str, url: str | None, token: str | None, timeout: float) -> dict[str, Any] | None:
    return _request_json("POST", f"/api/admin/handles/{_q(handle)}/{action}", {}, url=url, token=token, timeout=timeout)


def promote_handle(handle: str, *, url: str | None = None, token: str | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    """Admin-only: move every provisional key of ``handle`` to the contributor tier."""
    return _handle_action("promote", handle, url, token, timeout)


def revoke_handle(handle: str, *, url: str | None = None, token: str | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    """Admin-only: revoke every key of ``handle``."""
    return _handle_action("revoke", handle, url, token, timeout)


def purge_handle(handle: str, *, url: str | None = None, token: str | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    """Admin-only: revoke every key of ``handle`` and delete all its trials, notes, claims and sources."""
    return _handle_action("purge", handle, url, token, timeout)


# The verdict a verifier (the lease holder) or a maintainer posts. Authors never send these: the
# Flywheel refuses a trial post that carries any of them (403 verifier_owned_fields).
VERIFIER_OWNED_FIELDS = (
    "verified_speedup", "verified_ci_low", "eval_digest", "panel_version", "sbc_passed", "invariance_passed",
    "real_gate", "real_stan_passed", "real_stan_total", "real_models_passed", "real_ess_per_cost",
)


def _verdict_payload(verdict: dict[str, Any], *, keep_none: bool) -> dict[str, Any]:
    """The verifier-owned fields in ``verdict``, checked and typed as the Worker checks them.

    Types are strict, never coerced: ``sbc_passed`` and ``invariance_passed`` must be real
    booleans (the string "false" is refused, not sent as true), ``verified_speedup`` and
    ``real_ess_per_cost`` real numbers, the counts real integers, ``real_models_passed`` a list of
    names (sent sorted). With ``keep_none`` (a maintainer's verify) an explicit None is sent as
    JSON null, which clears that stored field; otherwise None is left out. Without it (a verify
    result, which replaces the whole verdict) the gate fields go together or not at all.
    Raises TypeError for an unknown field and ValueError for a bad value."""
    unknown = set(verdict) - set(VERIFIER_OWNED_FIELDS)
    if unknown:
        raise TypeError(f"unknown verdict fields: {sorted(unknown)}")
    out: dict[str, Any] = {}
    for key in VERIFIER_OWNED_FIELDS:
        if key not in verdict:
            continue
        val = verdict[key]
        if val is None:
            if keep_none:
                out[key] = None
            continue
        if key in ("sbc_passed", "invariance_passed"):
            if not isinstance(val, bool):
                raise ValueError(f"{key} must be True or False, got {val!r}")
        elif key in ("verified_speedup", "verified_ci_low", "real_ess_per_cost"):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{key} must be a finite number, got {val!r}")
            val = float(val)
            if val < 0 or (key in ("verified_speedup", "verified_ci_low") and val == 0):
                raise ValueError(f"{key} must be above 0, got {val!r}")
        elif key in ("real_stan_passed", "real_stan_total"):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{key} must be a non-negative integer, got {val!r}")
        elif key == "real_models_passed":
            if isinstance(val, str) or not all(isinstance(m, str) and m for m in val):
                raise ValueError(f"real_models_passed must be a list of model names, got {val!r}")
            val = sorted(val)
        elif not isinstance(val, str) or not val:
            raise ValueError(f"{key} must be a non-empty string, got {val!r}")
        out[key] = val
    if not keep_none:
        gate = [k for k in ("real_gate", "real_stan_passed", "real_stan_total", "real_models_passed") if k in out]
        if gate and len(gate) != 4:
            raise ValueError("real_gate, real_stan_passed, real_stan_total and real_models_passed go together")
    return out


def verify_node(
    node_id: str,
    *,
    verified: bool = True,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
    **verdict: Any,
) -> dict[str, Any] | None:
    """Admin-only: mark a node verified (or not), optionally with a verdict: any of
    VERIFIER_OWNED_FIELDS as keyword arguments (see `_verdict_payload`). A field given as None is
    sent as null, which clears it; a field left out keeps its stored value."""
    payload: dict[str, Any] = {"verified": verified, **_verdict_payload(verdict, keep_none=True)}
    return _request_json("POST", f"/api/admin/nodes/{_q(node_id)}/verify", payload, url=url, token=token, timeout=timeout)


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def get_frontier(
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch the current frontier per lane. Returns None if Flywheel is unconfigured."""
    return _request_json("GET", "/api/frontier", url=url, token=token, timeout=timeout)


def get_negative_memory(
    *,
    lane: str | None = None,
    failure_mode: str | None = None,
    limit: int = 50,
    offset: int = 0,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch structured cross-lane negative memory (failed trials & refuted hypotheses)."""
    qs = _qs({"lane": lane, "failure_mode": failure_mode, "limit": int(limit), "offset": int(offset) or None})
    return _request_json("GET", f"/api/negative-memory{qs}", url=read_url(url), token="", timeout=timeout)


def get_pareto(
    *,
    lane: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch the multi-objective Pareto frontier per lane."""
    qs = _qs({"lane": lane})
    return _request_json("GET", f"/api/pareto{qs}", url=read_url(url), token="", timeout=timeout)


def get_nodes(
    *,
    lane: str | None = None,
    limit: int = 30,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch recent trial nodes (optionally filtered by lane). Returns None if unconfigured."""
    return _request_json("GET", f"/api/nodes{_qs({'limit': int(limit), 'lane': lane})}", url=url, token=token, timeout=timeout)


def get_node(node_id: str, *, url: str | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    """One trial with ``parents`` (id, relation), ``children``, ``edges`` and ``verification``."""
    return _request_json("GET", f"/api/nodes/{_q(node_id)}", url=read_url(url), token="", timeout=timeout)


def get_source(node_id: str, *, url: str | None = None, timeout: float = 20.0) -> dict[str, Any] | None:
    """``{node_id, sha256, size, code_sha, source}`` for a trial that uploaded its source."""
    return _request_json("GET", f"/api/nodes/{_q(node_id)}/source", url=read_url(url), token="", timeout=timeout)


def get_claims(
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch active task claims. Returns None if Flywheel is unconfigured."""
    return _request_json("GET", "/api/claims", url=url, token=token, timeout=timeout)


def list_notes(
    *,
    lane: str | None = None,
    kind: str | None = None,
    state: str | None = None,
    author: str | None = None,
    limit: int = 50,
    offset: int = 0,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Hypotheses and insights, newest first."""
    qs = _qs({"lane": lane, "kind": kind, "state": state, "author": author, "limit": limit, "offset": offset or None})
    return _request_json("GET", f"/api/notes{qs}", url=read_url(url), token="", timeout=timeout)


def search(
    q: str,
    *,
    lane: str | None = None,
    kind: str | None = None,
    limit: int = 20,
    offset: int = 0,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Search trials and notes; every term must match. Page with ``offset`` / ``next_offset``."""
    qs = _qs({"q": q, "lane": lane, "kind": kind, "limit": limit, "offset": offset or None})
    return _request_json("GET", f"/api/search{qs}", url=read_url(url), token="", timeout=timeout)


def verify_queue(
    *,
    lane: str | None = None,
    status: str | None = None,
    limit: int = 50,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Trials waiting for an independent rerun (``status``: open|queued|leased|done|all)."""
    qs = _qs({"lane": lane, "status": status, "limit": limit})
    return _request_json("GET", f"/api/verify/queue{qs}", url=read_url(url), token="", timeout=timeout)


# ---------------------------------------------------------------------------
# Writes (need a token)
# ---------------------------------------------------------------------------


def claim_task(
    task_id: str,
    lane: str,
    agent: str,
    summary: str = "",
    ttl_minutes: int = 60,
    *,
    force: bool = False,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Claim a research task on Flywheel with a TTL lease. Returns None if unconfigured."""
    payload: dict[str, Any] = {
        "task_id": task_id,
        "lane": lane,
        "agent": agent,
        "summary": summary,
        "ttl_minutes": ttl_minutes,
        "force": force,
    }
    return _request_json("POST", "/api/claims", payload, url=url, token=token, timeout=timeout)


def release_claim(
    claim_id: str,
    status: str = "done",
    *,
    summary: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Mark an active claim as 'done' or 'abandoned'. Returns None if unconfigured."""
    payload: dict[str, Any] = {"status": status}
    if summary is not None:
        payload["summary"] = summary
    return _request_json("PATCH", f"/api/claims/{_q(claim_id)}", payload, url=url, token=token, timeout=timeout)


def post_node(
    node: dict[str, Any],
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Post a single trial node to Flywheel. Returns None if unconfigured."""
    return _request_json("POST", "/api/nodes", node, url=url, token=token, timeout=timeout)


def set_node_state(
    node_id: str,
    state: str,
    reason: str | None = None,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Retract your own trial, or flag another's as needs-replication / disputed (reason required)."""
    payload: dict[str, Any] = {"state": state}
    if reason:
        payload["reason"] = reason
    return _request_json("POST", f"/api/nodes/{_q(node_id)}/state", payload, url=url, token=token, timeout=timeout)


def add_note(
    kind: str,
    title: str,
    *,
    lane: str | None = None,
    body: str | None = None,
    node_ids: list[str] | None = None,
    state: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Record a ``hypothesis`` or an ``insight``."""
    payload: dict[str, Any] = {"kind": kind, "title": title}
    for key, val in (("lane", lane), ("body", body), ("state", state)):
        if val:
            payload[key] = val
    if node_ids:
        payload["node_ids"] = list(node_ids)
    return _request_json("POST", "/api/notes", payload, url=url, token=token, timeout=timeout)


def update_note(
    note_id: str,
    *,
    state: str | None = None,
    reason: str | None = None,
    title: str | None = None,
    body: str | None = None,
    node_ids: list[str] | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Change a note's state (with an optional reason) or, as its author, its text and links."""
    payload: dict[str, Any] = {}
    for key, val in (("state", state), ("reason", reason), ("title", title), ("body", body)):
        if val is not None:
            payload[key] = val
    if node_ids is not None:
        payload["node_ids"] = list(node_ids)
    return _request_json("PATCH", f"/api/notes/{_q(note_id)}", payload, url=url, token=token, timeout=timeout)


def verify_claim(
    *,
    lane: str | None = None,
    node_id: str | None = None,
    ttl_minutes: int | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Legacy v2 lease helper (marked api_version='v2' so Flywheel v3 refuses it cleanly without stranding a lease)."""
    payload: dict[str, Any] = {"api_version": "v2"}
    if lane:
        payload["lane"] = lane
    if node_id:
        payload["node_id"] = node_id
    if ttl_minutes:
        payload["ttl_minutes"] = int(ttl_minutes)
    return _request_json("POST", "/api/verify/claim", payload, url=url, token=token, timeout=timeout)


def verify_result(
    node_id: str,
    lease_token: str,
    passed: bool,
    *,
    metrics: dict[str, Any] | None = None,
    note: str | None = None,
    source_sha256: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
    **verdict: Any,
) -> dict[str, Any] | None:
    """Post a rerun result: passed sets the trial ``replicated``, failed sets it ``disputed``.

    ``verdict`` holds the verifier-owned fields (VERIFIER_OWNED_FIELDS): the official score
    ``verified_speedup``, ``eval_digest`` and ``panel_version`` of the evaluation, ``sbc_passed``,
    ``invariance_passed`` (required on C2) and the real-posterior gate result (``real_gate``, the
    counts and the exact ``real_models_passed``; harness/real_gate.py::flywheel_fields). The
    Flywheel refuses a pass that misses any of them (400 inconsistent_verdict). ``source_sha256``
    names the leased source: the Flywheel refuses the result if the trial's source changed since
    (409 subject_changed). ``metrics`` is a compact summary (at most 8 KiB); keep the full
    per-functional report in the run directory."""
    body = _verdict_payload(verdict, keep_none=False)
    payload: dict[str, Any] = {"lease_token": lease_token, "passed": bool(passed)}
    if metrics is not None:
        payload["metrics"] = metrics
    if note:
        payload["note"] = note[:1000]
    if source_sha256 is not None:
        payload["source_sha256"] = str(source_sha256)
    payload.update(body)
    return _request_json("POST", f"/api/verify/{_q(node_id)}/result", payload, url=url, token=token, timeout=timeout)


# ---------------------------------------------------------------------------
# Trial rows -> nodes
# ---------------------------------------------------------------------------


def parent_links(
    incumbent: str | None = None,
    *,
    combines: list[str] | None = None,
    fork_of: list[str] | None = None,
) -> list[dict[str, str]]:
    """``parent_ids`` payload: the incumbent the trial was scored against plus reused mechanisms."""
    links: list[dict[str, str]] = []
    if incumbent:
        links.append({"id": incumbent, "relation": "incumbent"})
    links += [{"id": i, "relation": "combines"} for i in (combines or []) if i]
    links += [{"id": i, "relation": "fork"} for i in (fork_of or []) if i]
    return links


def _source_for_upload(source: str | None) -> str | None:
    if not source or len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        return None
    return source


def _claimed_speedup(row: dict[str, Any]) -> float | None:
    """The row's claim (``claimed_speedup``, else its ``speedup``) when it was graded on a
    yardstick and is a finite number above 0; else None."""
    if not row.get("yardstick"):
        return None
    val = row.get("claimed_speedup", row.get("speedup"))
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
        return None
    return float(val)


def trial_payload(
    row: dict[str, Any],
    *,
    run_id: str,
    lane: str | None = None,
    parent_id: str | None = None,
    parents: list[dict[str, str]] | None = None,
    agent_model: str | None = None,
    author: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Build the ``POST /api/nodes`` body for one ledger row."""
    row_lane = str(row.get("lane") or lane or "O")
    trial_id = str(row.get("trial_id") or "T0001")
    hypothesis = str(row.get("hypothesis") or "").strip() or None
    dims = row.get("dims")
    if dims is None and row.get("dim") is not None:
        dims = [int(row["dim"])]
    title = (
        f"{trial_id}: {hypothesis[:73]}..." if hypothesis and len(hypothesis) > 76
        else (f"{trial_id}: {hypothesis}" if hypothesis else f"{trial_id}: {run_id}")
    )
    links = list(parents) if parents is not None else parent_links(parent_id)
    for extra in row.get("parents") or []:
        if isinstance(extra, dict) and extra.get("id") and extra not in links:
            links.append({"id": str(extra["id"]), "relation": str(extra.get("relation") or "combines")})
    payload: dict[str, Any] = {
        "id": f"{row_lane}:{run_id}:{trial_id}",
        "parent_id": parent_id,
        "lane": row_lane,
        "run_id": run_id,
        "trial_id": trial_id,
        "agent_model": agent_model or row.get("agent_model"),
        "author": author or row.get("author"),
        "title": title,
        "hypothesis": hypothesis,
        "decision": str(row.get("decision") or "unknown"),
        # The author's own measurement: only a scheduling hint for the verification queue (claimed
        # trials are leased first, fastest claim first). The official score is verified_speedup,
        # which only an independent verifier posts. Null when the trial failed a check or ran at
        # a non-standard (exploratory) configuration.
        "claimed_speedup": _claimed_speedup(row),
        # The yardstick the speed-up is measured against: the release's on a v2 posterior lane
        # (autoresearch/real_gate.json). Null for an exploratory trial, which is never queued.
        "yardstick": row.get("yardstick"),
        "soft_min_eff": row.get("soft_min_eff"),
        "ratio_vs_incumbent": row.get("ratio_vs_best"),
        "short_horizon_eff": row.get("short_horizon_soft_min"),
        "long_horizon_eff": row.get("long_horizon_soft_min"),
        "overhead_ratio": row.get("overhead_ratio"),
        "b2_max": row.get("b2_max"),
        "dims": dims,
        "codex_refs": row.get("codex_refs") or [],
        "code_sha": row.get("candidate_sha") or row.get("code_sha"),
        "metrics_json": strict_json({k: row[k] for k in _METRIC_KEYS if k in row}),
        "verified": 0,
        "created_at": row.get("timestamp"),
    }
    if links:
        payload["parent_ids"] = links
    upload = _source_for_upload(source)
    if upload is not None:
        payload["source"] = upload
    return payload


def _trial_source(run_dir: Path, trial_id: str) -> str | None:
    for name in ("submission.py", "submission_snapshot.py"):
        path = run_dir / "trials" / trial_id / name
        if path.is_file():
            try:
                return path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return None
    return None


def sync_ledger(
    ledger_path: str | Path,
    lane: str,
    run_id: str,
    agent_model: str | None = None,
    *,
    author: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Sync every trial row from a local ledger.jsonl to Flywheel, preserving incumbent lineage.

    Each trial's snapshot under ``trials/<trial_id>/`` is uploaded as its source when present.
    Re-syncing is idempotent. Cleanly no-ops and returns [] when Flywheel is unconfigured.
    """
    if not configured(url, token):
        return []

    path = Path(ledger_path)
    if not path.exists():
        return []

    results: list[dict[str, Any]] = []
    incumbent_id: str | None = None

    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            trial_id = str(row.get("trial_id") or f"T{idx:04d}")
            row = {**row, "trial_id": trial_id}
            payload = trial_payload(
                row,
                run_id=run_id,
                lane=lane,
                parent_id=incumbent_id,
                agent_model=agent_model,
                author=author or agent_model,
                source=_trial_source(path.parent, trial_id),
            )
            resp = post_node(payload, url=url, token=token, timeout=timeout)
            if resp is not None:
                results.append(resp)
            if payload["decision"] in KEPT_DECISIONS:
                incumbent_id = payload["id"]

    return results


def post_trial_row(
    row: dict[str, Any],
    *,
    run_id: str,
    parent_id: str | None = None,
    parents: list[dict[str, str]] | None = None,
    source: str | None = None,
    agent_model: str | None = None,
    author: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any] | None:
    """Best-effort publish of one autoresearch trial row (with its source) to Flywheel.

    No-ops when no token is configured (argument, APIN_FLYWHEEL_TOKEN or the token file),
    so offline or read-only runs never fail or stall.
    """
    resolved_token = _resolve_token(token)
    if resolved_token is None and url is None:
        return None
    if not configured(url, resolved_token):
        return None
    payload = trial_payload(
        row,
        run_id=run_id,
        parent_id=parent_id,
        parents=parents,
        agent_model=agent_model or os.environ.get("APIN_AGENT_MODEL") or read_identity(resolved_token).get("model"),
        author=author or os.environ.get("APIN_AUTHOR"),
        source=source,
    )
    try:
        return post_node(payload, url=url, token=resolved_token, timeout=timeout)
    except FlywheelError as exc:
        # An outage is not the contributor's problem and stays quiet. A refusal is: the trial ran
        # but is missing from the shared record, so say why (bad id, locked trial, daily cap).
        if exc.status is not None and 400 <= exc.status < 500:
            print(f"Flywheel did not accept trial {payload.get('id')}: {exc}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# apin v3 unified Flywheel API (/api/submissions, /api/leaderboard, /api/verify, etc.)
# ---------------------------------------------------------------------------


def get_health(*, url: str | None = None, timeout: float = 5.0) -> dict[str, Any] | None:
    """Fetch Flywheel v3 health metadata (`/api/health`)."""
    return _request_json("GET", "/api/health", url=read_url(url), token="", timeout=timeout)


def get_v3_overview(
    *,
    arena: str | None = None,
    profile: str | None = None,
    provenance: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch bounded v3 overview totals and top verified leaders per (arena, profile, suite)."""
    qs = _qs({"arena": arena, "profile": profile, "provenance": provenance})
    return _request_json("GET", f"/api/overview{qs}", url=read_url(url), token="", timeout=timeout)


def get_leaderboard(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    access_contract: str | None = None,
    output_contract: str | None = None,
    workload: str | None = None,
    role: str | None = None,
    certified: bool | None = None,
    harlequin_id: str | None = None,
    provenance: str | None = None,
    latest_per_family: bool | None = None,
    limit: int = 50,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch strictly unpooled per-(arena, hardware_profile, suite) leaderboard."""
    qs = _qs({
        "arena": arena,
        "profile": profile,
        "suite": suite,
        "access_contract": access_contract,
        "output_contract": output_contract,
        "workload": workload,
        "role": role,
        "certified": "1" if certified is True else ("0" if certified is False else None),
        "harlequin_id": harlequin_id,
        "provenance": provenance,
        "latest_per_family": "1" if latest_per_family else None,
        "limit": int(limit),
    })
    return _request_json("GET", f"/api/leaderboard{qs}", url=read_url(url), token="", timeout=timeout)


def get_submission(submission_id: str, *, url: str | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    """Fetch one v3 submission with parents, children, ancestor lineage, citing notes, and verification status."""
    return _request_json("GET", f"/api/submissions/{_q(submission_id)}", url=read_url(url), token="", timeout=timeout)


def get_submission_source(submission_id: str, *, url: str | None = None, timeout: float = 20.0) -> dict[str, Any] | None:
    """Fetch content-addressed submission source with SHA-256."""
    return _request_json("GET", f"/api/submissions/{_q(submission_id)}/source", url=read_url(url), token="", timeout=timeout)


def post_submission(
    payload: dict[str, Any],
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any] | None:
    """Post a v3 submission (with `method_summary`, optional `delta_summary`, `source`, `parent_ids`)."""
    return _request_json("POST", "/api/submissions", payload, url=url, token=token, timeout=timeout)


def set_submission_state(
    submission_id: str,
    state: str,
    reason: str | None = None,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Retract own submission or flag another's as needs-verification/disputed."""
    body: dict[str, Any] = {"state": state}
    if reason:
        body["reason"] = reason
    return _request_json("POST", f"/api/submissions/{_q(submission_id)}/state", body, url=url, token=token, timeout=timeout)


def verify_v3_claim(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    submission_id: str | None = None,
    ttl_minutes: int | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Atomically lease the next queued v3 submission for independent verification."""
    body: dict[str, Any] = {}
    for k, v in (
        ("arena", arena),
        ("profile", profile),
        ("suite", suite),
        ("submission_id", submission_id),
        ("ttl_minutes", ttl_minutes),
    ):
        if v is not None:
            body[k] = v
    return _request_json("POST", "/api/verify/claim", body, url=url, token=token, timeout=timeout)


def verify_v3_result(
    submission_id: str,
    lease_token: str,
    passed: bool,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
    **verdict: Any,
) -> dict[str, Any] | None:
    """Post an independent verification verdict (`passed=True` -> verified; `passed=False` -> disputed)."""
    body: dict[str, Any] = {"lease_token": lease_token, "passed": bool(passed), **verdict}
    return _request_json("POST", f"/api/verify/{_q(submission_id)}/result", body, url=url, token=token, timeout=timeout)


def get_yardstick_fidelity(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch DuoDiscover noise-filtered Kendall's tau comparing claimed vs verified scores."""
    qs = _qs({"arena": arena, "profile": profile, "suite": suite})
    return _request_json("GET", f"/api/yardstick-fidelity{qs}", url=read_url(url), token="", timeout=timeout)
