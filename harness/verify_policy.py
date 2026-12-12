"""Policy for the air-gapped verifier split (host driver <-> remote zero-secret runner).

Rules enforced here:

1. **Remote code is secret-free.** Notebook / remote source shipped to Colab must not mount
   Google Drive, read `APIN_*` variables or touch `GOOGLE_*` credentials
   (`lint_notebook_source`). The remote runner's environment is rebuilt from an allowlist
   (`scrubbed_env`), so a leaked variable cannot reach the untrusted submission.
2. **Two-salt separation.** Crown (sealed holdout) bundles are salted with
   `APIN_SEALED_HOLDOUT_SALT`; community bundles with `APIN_COMMUNITY_SALT`. A tier never falls
   back to the other tier's salt, and the two salts must differ, so community results can never
   be replayed against crown transforms.
3. **Salts stay on the host.** Only `salt_id` (a public hash) leaves the host.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

Tier = Literal["crown", "community"]
TIER_SALT_ENV: dict[str, str] = {"crown": "APIN_SEALED_HOLDOUT_SALT", "community": "APIN_COMMUNITY_SALT"}
MIN_SALT_BYTES = 16

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("drive.mount", re.compile(r"\bdrive\s*\.\s*mount\s*\(|from\s+google\.colab\s+import\s+drive\b")),
    ("APIN_", re.compile(r"APIN_[A-Z0-9_]*")),
    ("GOOGLE_", re.compile(r"GOOGLE_[A-Z0-9_]*")),
    ("colab.userdata", re.compile(r"google\.colab\s*\.\s*userdata|from\s+google\.colab\s+import\s+userdata")),
)

ENV_ALLOWLIST: tuple[str, ...] = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONHASHSEED", "TZ")
THREAD_ENV: tuple[str, ...] = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")
SECRET_ENV_PREFIXES: tuple[str, ...] = ("APIN_", "GOOGLE_", "GCP_", "AWS_", "HF_", "GITHUB_", "CLOUDSDK_")


class PolicyViolation(ValueError):
    """Remote source or environment would let a secret reach the untrusted side."""


@dataclass(frozen=True)
class LintFinding:
    rule: str
    line: int
    text: str


def lint_notebook_source(source: str) -> list[LintFinding]:
    """Findings for every forbidden construct in notebook or script source (empty = clean)."""
    out: list[LintFinding] = []
    for i, line in enumerate(source.splitlines(), start=1):
        for rule, pat in _FORBIDDEN_PATTERNS:
            if pat.search(line):
                out.append(LintFinding(rule, i, line.strip()[:200]))
    return out


def require_clean_source(source: str, *, label: str = "remote source") -> None:
    findings = lint_notebook_source(source)
    if findings:
        detail = "; ".join(f"line {f.line}: {f.rule}" for f in findings[:10])
        raise PolicyViolation(f"{label} violates the air-gap policy: {detail}")


def lint_ipynb(nb_json: Mapping[str, object]) -> list[LintFinding]:
    """Lint every code cell of a parsed `.ipynb` document."""
    cells = nb_json.get("cells", [])
    src: list[str] = []
    for cell in cells if isinstance(cells, list) else []:
        if isinstance(cell, Mapping) and cell.get("cell_type") == "code":
            body = cell.get("source", "")
            src.append("".join(body) if isinstance(body, list) else str(body))
    return lint_notebook_source("\n".join(src))


def is_secret_env_name(name: str) -> bool:
    return name.startswith(SECRET_ENV_PREFIXES) or any(k in name.upper() for k in ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "SALT"))


def scrubbed_env(base: Mapping[str, str] | None = None, *, threads: int = 1) -> dict[str, str]:
    """Allowlisted environment for the remote runner: no secrets, pinned thread counts."""
    src = os.environ if base is None else base
    env = {k: src[k] for k in ENV_ALLOWLIST if k in src}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("LANG", "C.UTF-8")
    for k in THREAD_ENV:
        env[k] = str(max(1, int(threads)))
    env["PYTHONHASHSEED"] = "0"
    assert not any(is_secret_env_name(k) for k in env), "scrubbed env leaked a secret-like name"
    return env


def assert_env_scrubbed(env: Mapping[str, str]) -> None:
    leaked = sorted(k for k in env if is_secret_env_name(k))
    if leaked:
        raise PolicyViolation(f"runner environment carries secret-like variables: {leaked}")


def salt_env_for_tier(tier: str) -> str:
    try:
        return TIER_SALT_ENV[tier]
    except KeyError:
        raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(TIER_SALT_ENV)}") from None


def resolve_tier_salt(tier: str, env: Mapping[str, str] | None = None) -> str:
    """The salt for `tier`, with two-salt separation enforced. Never logs or returns the other salt."""
    e = os.environ if env is None else env
    name = salt_env_for_tier(tier)
    salt = e.get(name, "")
    if len(salt.encode("utf-8")) < MIN_SALT_BYTES:
        raise PolicyViolation(f"{tier} tier needs {name} (>= {MIN_SALT_BYTES} bytes); it is unset or too short")
    other = e.get(TIER_SALT_ENV["community" if tier == "crown" else "crown"], "")
    if other and other == salt:
        raise PolicyViolation("APIN_SEALED_HOLDOUT_SALT and APIN_COMMUNITY_SALT must differ")
    return salt


__all__ = [
    "ENV_ALLOWLIST",
    "MIN_SALT_BYTES",
    "TIER_SALT_ENV",
    "LintFinding",
    "PolicyViolation",
    "Tier",
    "assert_env_scrubbed",
    "is_secret_env_name",
    "lint_ipynb",
    "lint_notebook_source",
    "require_clean_source",
    "resolve_tier_salt",
    "salt_env_for_tier",
    "scrubbed_env",
]
