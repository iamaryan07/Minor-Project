"""Live Groq integration diagnostic.

Makes a *real* request to the Groq API only when credentials are configured, so
it catches model-ID changes (e.g. Groq renaming/deprecating a model) that the
offline test suite cannot see.

The test reads ``GROQ_API_KEY`` / ``GROQ_MODEL`` directly from ``backend/.env``
(or the process environment) — bypassing the offline test fixtures that force an
empty key — and is skipped when no API key is present.

Run it explicitly with::

    .venv\\Scripts\\python -m pytest tests/test_groq_diagnostic.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _configured() -> tuple[str, str] | None:
    """Return ``(api_key, model)`` from ``.env``/env, or ``None`` if no key."""
    values: dict[str, str] = {}
    env_path = BACKEND_ROOT / ".env"
    if env_path.exists():
        try:
            from dotenv import dotenv_values

            values.update(dotenv_values(env_path))
        except Exception:  # noqa: BLE001
            pass

    api_key = (values.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        return None
    model = (values.get("GROQ_MODEL") or os.environ.get("GROQ_MODEL") or "").strip()
    return api_key, (model or "qwen/qwen3.8-27b")


def test_groq_live_diagnostic():
    configured = _configured()
    if configured is None:
        pytest.skip("GROQ_API_KEY not configured — skipping live Groq diagnostic.")

    api_key, model = configured

    from groq import Groq

    client = Groq(api_key=api_key)

    # 1) The configured model must actually exist on the account.
    try:
        models = client.models.list()
        available = {m.id for m in models.data}
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"Could not reach the Groq API (check key/network): {type(exc).__name__}: {exc}"
        )

    assert model in available, (
        f"Configured model {model!r} is NOT available on this account. "
        f"Available models: {sorted(available)}"
    )

    # 2) A trivial completion must succeed and return content.
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        max_tokens=16,
        temperature=0,
    )
    content = (resp.choices[0].message.content or "").strip()
    assert content, f"Model {model!r} returned empty content for a trivial prompt."
