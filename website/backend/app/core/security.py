"""Security helpers.

Security policy for self-healing corrections
--------------------------------------------
The self-healing agent *never* executes LLM-generated Python. Corrections are
restricted to a fixed, audited registry of predefined data operations (see
``app/agents/operations.py``). The registry is the only place where data
transformations are implemented. LLM output may only influence *which*
predefined operation is chosen and with which validated parameters.

This module provides the guardrails that enforce that policy plus small
utilities used to keep user data and secrets out of responses.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Pattern

# A conservative allow-list of tokens that would be acceptable inside a
# generated snippet. This is used by ``inspect_generated_code`` only to
# *reject* suspicious content — it never grants permission to execute it.
_BLOCKED_CODE_PATTERNS: List[Pattern[str]] = [
    re.compile(r"\bimport\b"),
    re.compile(r"\bexec\b"),
    re.compile(r"\beval\b"),
    re.compile(r"\bcompile\b"),
    re.compile(r"\b__import__\b"),
    re.compile(r"\bopen\s*\("),
    re.compile(r"\bos\.system\b"),
    re.compile(r"\bsubprocess\b"),
    re.compile(r"\bsocket\b"),
    re.compile(r"\brequests\b"),
    re.compile(r"\burllib\b"),
    re.compile(r"\bshutil\b"),
    re.compile(r"\bpathlib\b"),
    re.compile(r"\bglob\b"),
    re.compile(r"\bgetattr\b"),
    re.compile(r"\bsetattr\b"),
    re.compile(r"\bdelattr\b"),
    re.compile(r"\b__\w+__\b"),
]


def inspect_generated_code(code: str) -> Dict[str, Any]:
    """Inspect a proposed code string and return a safety verdict.

    The verdict is advisory: the application does not execute generated code,
    regardless of the result. It exists to give the self-healing agent a
    machine-readable reason to reject or replace a proposed correction.
    """
    findings: List[str] = []
    for pattern in _BLOCKED_CODE_PATTERNS:
        if pattern.search(code):
            findings.append(f"blocked token pattern: {pattern.pattern}")

    return {
        "safe": not findings,
        "findings": findings,
        "executable": False,  # generated code is never executed
    }


def redact_secrets(text: str, secrets: List[str] | None = None) -> str:
    """Mask any known secret values that appear in a string."""
    if not secrets:
        return text
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***REDACTED***")
    return text


def safe_public_error(exc: BaseException) -> Dict[str, Any]:
    """Return a safe, non-sensitive representation of an exception."""
    name = exc.__class__.__name__
    message = str(exc) or name
    # Strip anything that looks like an absolute filesystem path.
    message = re.sub(r"[A-Za-z]:[\\/][^\s]*", "<path>", message)
    message = re.sub(r"(/[\w\-\.]+){2,}", "<path>", message)
    return {"type": name, "message": message[:500]}
