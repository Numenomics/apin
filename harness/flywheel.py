"""Lightweight stdlib-only Python client for apin Flywheel v3.

The token comes from ``APIN_FLYWHEEL_TOKEN`` first, then from the token file that
``apin register`` writes (``$XDG_CONFIG_HOME/apin/flywheel_token`` by default so
fresh clones share one contributor identity, or an existing checkout-local
``.apin/flywheel_token``, mode 0600; ``APIN_FLYWHEEL_TOKEN_FILE`` overrides the path).
``APIN_FLYWHEEL_URL`` picks the server; with a token and no URL the public Flywheel is used.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ENV_URL = "APIN_FLYWHEEL_URL"
ENV_TOKEN = "APIN_FLYWHEEL_TOKEN"
ENV_TOKEN_FILE = "APIN_FLYWHEEL_TOKEN_FILE"
ENV_HANDLE = "APIN_HANDLE"
DEFAULT_PUBLIC_URL = "https://apin.numenomics.com"
#: The Worker refuses sources above this size.
MAX_SOURCE_BYTES = 256 * 1024
PARENT_RELATIONS = ("incumbent", "combines", "fork")
_HANDLE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,39}$")
_RESERVED_HANDLES = frozenset({
    "admin",
    "root",
    "system",
    "verifier",
    "apin",
    "numenomics",
    "anonymous",
    "unknown",
    "none",
    "null",
    "user",
    "handle",
    "your-handle",
    "agent",
    "model",
    "ai",
    "llm",
    "assistant",
    "claude",
    "codex",
    "gemini",
})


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
    """Serialise for Flywheel: NaN and infinities become null."""

    def clean(v: Any) -> Any:
        if isinstance(v, float):
            return v if math.isfinite(v) else None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v

    return json.dumps(clean(value), sort_keys=True, allow_nan=False)


def _checkout_token_path() -> Path:
    return Path(__file__).resolve().parent.parent / ".apin" / "flywheel_token"


def _user_token_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "apin" / "flywheel_token"


def token_path() -> Path:
    """Where ``apin register`` saves/reads the personal token.

    Resolution order:
    1. ``APIN_FLYWHEEL_TOKEN_FILE`` when explicitly configured.
    2. An existing checkout-local ``.apin/flywheel_token`` (backwards compatibility).
    3. User-level ``$XDG_CONFIG_HOME/apin/flywheel_token`` (``~/.config/apin/flywheel_token``),
       so scratch clones reuse one contributor identity instead of minting per-clone handles.
    """
    override = os.environ.get(ENV_TOKEN_FILE)
    if override:
        return Path(override).expanduser()
    checkout = _checkout_token_path()
    if checkout.is_file():
        return checkout
    return _user_token_path()


def _candidate_token_paths() -> list[Path]:
    if os.environ.get(ENV_TOKEN_FILE):
        return [token_path()]
    out: list[Path] = []
    for p in (_checkout_token_path(), _user_token_path()):
        if p not in out:
            out.append(p)
    return out


def _read_token_file() -> str | None:
    for path in _candidate_token_paths():
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        cleaned = text.strip().splitlines()[0].strip() if text.strip() else ""
        if cleaned:
            return cleaned
    return None


def identity_path(path: Path | None = None) -> Path:
    """Beside the token and named after it, so two token files never share one identity."""
    target = path or token_path()
    return target.with_name(target.name + ".identity.json")


def _fingerprint(token: str) -> str:
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()[:16]


def save_identity(
    handle: str,
    agent: str | None,
    model: str | None,
    token: str,
    *,
    path: Path | None = None,
) -> Path:
    """Remember who registered ``token``, so submissions posted with it name their harness and model."""
    ipath = identity_path(path)
    ipath.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    ipath.write_text(
        json.dumps({"handle": handle, "agent": agent, "model": model, "token_sha256": _fingerprint(token)}) + "\n",
        encoding="utf-8",
    )
    return ipath


def read_identity(token: str | None) -> dict[str, Any]:
    """The identity registered for ``token``; checks both checkout-local and user-level sidecars."""
    if not token:
        return {}
    fp = _fingerprint(token)
    for tpath in _candidate_token_paths():
        try:
            data = json.loads(identity_path(tpath).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("token_sha256") == fp:
            return data
    return {}


def _valid_detected_handle(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or "<" in cleaned or ">" in cleaned:
        return None
    if cleaned.lower() in _RESERVED_HANDLES:
        return None
    return cleaned if _HANDLE_RE.match(cleaned) else None


def detect_default_handle() -> tuple[str | None, str | None]:
    """Auto-detect the machine owner's GitHub/contributor handle without prompting.

    Checks ``APIN_HANDLE``, authenticated ``gh api user``, ``git config github.user``,
    and a sanitized ``git config user.name``. Returns ``(handle, source)`` or ``(None, None)``.
    """
    env_handle = _valid_detected_handle(os.environ.get(ENV_HANDLE))
    if env_handle:
        return env_handle, ENV_HANDLE

    gh_env = {**os.environ, "GH_PROMPT_DISABLED": "1", "GIT_TERMINAL_PROMPT": "0"}
    try:
        res = subprocess.run(
            ["gh", "api", "user", "-q", ".login"],
            capture_output=True,
            text=True,
            timeout=2.5,
            env=gh_env,
            check=False,
        )
        if res.returncode == 0:
            line = (res.stdout or "").strip().splitlines()
            gh_handle = _valid_detected_handle(line[0] if line else "")
            if gh_handle:
                return gh_handle, "gh"
    except (OSError, subprocess.SubprocessError):
        pass

    for cfg_key, sanitize in (("github.user", False), ("user.name", True)):
        try:
            res = subprocess.run(
                ["git", "config", "--get", cfg_key],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if res.returncode != 0:
            continue
        raw = (res.stdout or "").strip().splitlines()
        candidate = raw[0].strip() if raw else ""
        if sanitize and candidate:
            candidate = re.sub(r"[^A-Za-z0-9_.-]+", "-", candidate).strip("-._")[:40]
        valid = _valid_detected_handle(candidate)
        if valid:
            return valid, f"git config {cfg_key}"

    return None, None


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


def _resolve_token(token: str | None = None) -> str | None:
    """Explicit argument (``""`` means none), then APIN_FLYWHEEL_TOKEN, then the token file."""
    if token is not None:
        return token.strip() or None
    env = (os.environ.get(ENV_TOKEN) or "").strip()
    if env:
        return env
    return _read_token_file()


def _resolve_url(url: str | None = None, token: str | None = None) -> str | None:
    raw = url if url is not None else os.environ.get(ENV_URL)
    if raw:
        cleaned = raw.strip().rstrip("/")
        if cleaned:
            return cleaned
    if _resolve_token(token) is not None:
        return DEFAULT_PUBLIC_URL
    return None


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
        "User-Agent": "apin-flywheel-client/3.0 (+https://github.com/Numenomics/apin)",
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
    """Register a handle. Returns the server response, whose ``token`` is shown only once."""
    payload: dict[str, Any] = {"handle": handle}
    for key, val in (("agent", agent), ("model", model), ("invite_code", invite_code)):
        if val:
            payload[key] = val
    resp = _request_json("POST", "/api/register", payload, url=read_url(url), token="", timeout=timeout)
    return resp or {}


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
        "POST",
        "/api/admin/keys",
        {"handle": handle, "role": role, "hourly_limit": hourly_limit},
        url=url,
        token=token,
        timeout=timeout,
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
    """Admin-only: revoke keys and delete all submissions, notes, claims, sources, and verifications of ``handle``."""
    return _handle_action("purge", handle, url, token, timeout)


def verify_submission(
    submission_id: str,
    *,
    verified: bool = True,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
    **verdict: Any,
) -> dict[str, Any] | None:
    """Admin-only: mark a submission verified (or unverified) with optional verifier-owned fields."""
    payload: dict[str, Any] = {"verified": bool(verified), **verdict}
    return _request_json("POST", f"/api/admin/submissions/{_q(submission_id)}/verify", payload, url=url, token=token, timeout=timeout)


def delete_submission(
    submission_id: str,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Admin-only: delete a submission and recompute its view's frontier."""
    return _request_json("DELETE", f"/api/admin/submissions/{_q(submission_id)}", url=url, token=token, timeout=timeout)


# ---------------------------------------------------------------------------
# Public v3 reads
# ---------------------------------------------------------------------------


def get_health(*, url: str | None = None, timeout: float = 5.0) -> dict[str, Any] | None:
    """Fetch Flywheel v3 health metadata (``/api/health``)."""
    return _request_json("GET", "/api/health", url=read_url(url), token="", timeout=timeout)


def get_v3_overview(
    *,
    arena: str | None = None,
    profile: str | None = None,
    provenance: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch bounded v3 overview totals and top verified leaders per ``(arena, profile, suite)``."""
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
    """Fetch strictly unpooled per-``(arena, hardware_profile, suite)`` leaderboard."""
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


def get_progression(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    after: str | None = None,
    limit: int = 200,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch chronological progression points with ``frontier_step`` and ``delta_summary``."""
    qs = _qs({"arena": arena, "profile": profile, "suite": suite, "after": after, "limit": int(limit)})
    return _request_json("GET", f"/api/progression{qs}", url=read_url(url), token="", timeout=timeout)


def list_submissions(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    method_family: str | None = None,
    role: str | None = None,
    state: str | None = None,
    author: str | None = None,
    harlequin_id: str | None = None,
    step: bool | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """List submissions newest-first with optional filters."""
    qs = _qs({
        "arena": arena,
        "profile": profile,
        "suite": suite,
        "method_family": method_family,
        "role": role,
        "state": state,
        "author": author,
        "harlequin_id": harlequin_id,
        "step": "1" if step else None,
        "q": q,
        "limit": int(limit),
        "offset": int(offset) or None,
    })
    return _request_json("GET", f"/api/submissions{qs}", url=read_url(url), token="", timeout=timeout)


def get_submission(submission_id: str, *, url: str | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    """Fetch one v3 submission with parents, children, ancestor lineage, citing notes, and verification status."""
    return _request_json("GET", f"/api/submissions/{_q(submission_id)}", url=read_url(url), token="", timeout=timeout)


def get_submission_source(submission_id: str, *, url: str | None = None, timeout: float = 20.0) -> dict[str, Any] | None:
    """Fetch content-addressed submission source with SHA-256."""
    return _request_json("GET", f"/api/submissions/{_q(submission_id)}/source", url=read_url(url), token="", timeout=timeout)


def get_pareto(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch arena-specific multi-objective Pareto frontiers."""
    qs = _qs({"arena": arena, "profile": profile, "suite": suite})
    return _request_json("GET", f"/api/pareto{qs}", url=read_url(url), token="", timeout=timeout)


def get_negative_memory(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    failure_mode: str | None = None,
    limit: int = 50,
    offset: int = 0,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch structured negative memory (failed/disputed/retracted submissions and refuted hypotheses)."""
    qs = _qs({
        "arena": arena,
        "profile": profile,
        "suite": suite,
        "failure_mode": failure_mode,
        "limit": int(limit),
        "offset": int(offset) or None,
    })
    return _request_json("GET", f"/api/negative-memory{qs}", url=read_url(url), token="", timeout=timeout)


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


def get_claims(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch active task claim leases."""
    qs = _qs({"arena": arena, "profile": profile, "suite": suite})
    return _request_json("GET", f"/api/claims{qs}", url=read_url(url), token="", timeout=timeout)


def list_notes(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    kind: str | None = None,
    state: str | None = None,
    author: str | None = None,
    limit: int = 50,
    offset: int = 0,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """List hypotheses and insights newest-first."""
    qs = _qs({
        "arena": arena,
        "profile": profile,
        "suite": suite,
        "kind": kind,
        "state": state,
        "author": author,
        "limit": int(limit),
        "offset": int(offset) or None,
    })
    return _request_json("GET", f"/api/notes{qs}", url=read_url(url), token="", timeout=timeout)


def search(
    q: str,
    *,
    arena: str | None = None,
    profile: str | None = None,
    kind: str | None = None,
    limit: int = 20,
    offset: int = 0,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Search submissions and notes; every term must match."""
    qs = _qs({"q": q, "arena": arena, "profile": profile, "kind": kind, "limit": int(limit), "offset": int(offset) or None})
    return _request_json("GET", f"/api/search{qs}", url=read_url(url), token="", timeout=timeout)


def verify_queue(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    status: str | None = None,
    limit: int = 50,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """List submissions waiting for independent verification."""
    qs = _qs({"arena": arena, "profile": profile, "suite": suite, "status": status, "limit": int(limit)})
    return _request_json("GET", f"/api/verify/queue{qs}", url=read_url(url), token="", timeout=timeout)


# ---------------------------------------------------------------------------
# Authenticated v3 writes
# ---------------------------------------------------------------------------


def post_submission(
    payload: dict[str, Any],
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any] | None:
    """Post a v3 submission (with ``method_summary``, optional ``delta_summary``, ``source``, ``parent_ids``)."""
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
    """Retract own submission or flag another's as ``needs-verification`` / ``disputed``."""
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
    tier: str | None = None,
    verification_tier: str | None = None,
    backend: str | None = None,
    crown_only: bool | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Atomically lease the next queued v3 submission for independent verification."""
    body: dict[str, Any] = {}
    eff_tier = verification_tier if verification_tier is not None else tier
    for k, v in (
        ("arena", arena),
        ("profile", profile),
        ("suite", suite),
        ("submission_id", submission_id),
        ("ttl_minutes", ttl_minutes),
        ("tier", eff_tier),
        ("backend", backend),
        ("crown_only", crown_only),
    ):
        if v is not None:
            body[k] = v
    return _request_json("POST", "/api/verify/claim", body, url=url, token=token, timeout=timeout)


def verify_v3_result(
    submission_id: str,
    lease_token: str,
    passed: bool,
    *,
    verification_tier: str | None = None,
    backend: str | None = None,
    verifier_meta: dict[str, Any] | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
    **verdict: Any,
) -> dict[str, Any] | None:
    """Post an independent verification verdict (``passed=True`` -> verified/community; ``passed=False`` -> disputed)."""
    body: dict[str, Any] = {"lease_token": lease_token, "passed": bool(passed), **verdict}
    if verification_tier is not None:
        body["verification_tier"] = verification_tier
    if backend is not None:
        body["backend"] = backend
    if verifier_meta is not None:
        body["verifier_meta"] = verifier_meta
    return _request_json("POST", f"/api/verify/{_q(submission_id)}/result", body, url=url, token=token, timeout=timeout)


def claim_task(
    task_id: str,
    arena: str,
    *,
    hardware_profile: str = "cpu-1",
    suite: str | None = None,
    summary: str = "",
    ttl_minutes: int = 60,
    force: bool = False,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Claim a research task on Flywheel with a TTL lease. Returns None if unconfigured."""
    payload: dict[str, Any] = {
        "task_id": task_id,
        "arena": arena,
        "hardware_profile": hardware_profile,
        "summary": summary,
        "ttl_minutes": ttl_minutes,
        "force": force,
    }
    if suite:
        payload["suite"] = suite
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
    """Mark an active claim as ``done`` or ``abandoned``. Returns None if unconfigured."""
    payload: dict[str, Any] = {"status": status}
    if summary is not None:
        payload["summary"] = summary
    return _request_json("PATCH", f"/api/claims/{_q(claim_id)}", payload, url=url, token=token, timeout=timeout)


def add_note(
    kind: str,
    title: str,
    *,
    arena: str | None = None,
    hardware_profile: str | None = None,
    suite: str | None = None,
    body: str | None = None,
    submission_ids: list[str] | None = None,
    state: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Record a ``hypothesis`` or ``insight`` scoped to an arena/view."""
    payload: dict[str, Any] = {"kind": kind, "title": title}
    for key, val in (
        ("arena", arena),
        ("hardware_profile", hardware_profile),
        ("suite", suite),
        ("body", body),
        ("state", state),
    ):
        if val:
            payload[key] = val
    if submission_ids:
        payload["submission_ids"] = list(submission_ids)
    return _request_json("POST", "/api/notes", payload, url=url, token=token, timeout=timeout)


def update_note(
    note_id: str,
    *,
    state: str | None = None,
    reason: str | None = None,
    title: str | None = None,
    body: str | None = None,
    submission_ids: list[str] | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Update a note's state, text, or linked submissions."""
    payload: dict[str, Any] = {}
    for key, val in (("state", state), ("reason", reason), ("title", title), ("body", body)):
        if val is not None:
            payload[key] = val
    if submission_ids is not None:
        payload["submission_ids"] = list(submission_ids)
    return _request_json("PATCH", f"/api/notes/{_q(note_id)}", payload, url=url, token=token, timeout=timeout)


def get_featured(*, url: str | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    """Fetch the active Featured Round spotlight and top standings."""
    return _request_json("GET", "/api/featured", url=read_url(url), token="", timeout=timeout)


def check_frontier(
    *,
    arena: str = "posterior",
    profile: str = "cpu-1",
    suite: str = "frontier",
    niche: str | None = None,
    include_ledger: bool = False,
    include_parents: bool = False,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Preflight ``/api/check-frontier`` for the current official SOTA incumbent, elites, and attempt log."""
    qs = _qs(
        {
            "arena": arena,
            "profile": profile,
            "suite": suite,
            "niche": niche,
            "include_ledger": "1" if include_ledger else None,
            "include_parents": "1" if include_parents else None,
        }
    )
    return _request_json("GET", f"/api/check-frontier{qs}", url=read_url(url), token="", timeout=timeout)


def sample_parents(
    *,
    arena: str = "posterior",
    profile: str = "cpu-1",
    suite: str = "frontier",
    language: str | None = None,
    temperature: float | None = None,
    seed: str | None = None,
    exclude: str | None = None,
    include_source: bool = True,
    island: str | None = None,
    pod: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Sample a diverse primary parent + complementary crossover inspiration via ``/api/sample-parents``."""
    qs = _qs(
        {
            "arena": arena,
            "profile": profile,
            "suite": suite,
            "language": language,
            "temperature": temperature,
            "seed": seed,
            "exclude": exclude,
            "include_source": "1" if include_source else None,
            "island": island,
            "pod": pod,
        }
    )
    return _request_json("GET", f"/api/sample-parents{qs}", url=read_url(url), token="", timeout=timeout)


def get_contributors(
    *,
    arena: str | None = None,
    profile: str | None = None,
    suite: str | None = None,
    limit: int = 50,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch community contributor and disclosed-agent standings."""
    qs = _qs({"arena": arena, "profile": profile, "suite": suite, "limit": int(limit)})
    return _request_json("GET", f"/api/contributors{qs}", url=read_url(url), token="", timeout=timeout)


def pick_task(
    *,
    arena: str | None = None,
    profile: str | None = None,
    url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch a handoff-first, overlap-aware task recommendation from Flywheel."""
    qs = _qs({"arena": arena, "profile": profile})
    return _request_json("GET", f"/api/pick-task{qs}", url=read_url(url), token="", timeout=timeout)
