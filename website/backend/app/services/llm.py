"""LLM client (Groq via LangChain) with honest availability reporting.

The application is fully functional without an LLM: when the Groq key is
missing or a call fails, :meth:`LLMClient.generate` returns ``used=False`` and
callers fall back to deterministic logic while reporting the LLM's status.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResult:
    text: Optional[str] = None
    used: bool = False
    error: Optional[str] = None
    model: Optional[str] = None


@dataclass
class LLMStatus:
    configured: bool = False
    available: bool = False
    model: Optional[str] = None
    error: Optional[str] = None


class LLMClient:
    """Thin wrapper around a LangChain Groq chat model.

    Import and client construction are both lazy and guarded so a missing or
    broken dependency never crashes the application.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat = None
        self._init_error: Optional[str] = None
        self._last_error: Optional[str] = None

    # -- lifecycle ----------------------------------------------------------

    def _ensure_chat(self) -> bool:
        if self._chat is not None:
            return True
        if not self.settings.llm_enabled:
            return False
        try:
            from langchain_groq import ChatGroq

            self._chat = ChatGroq(
                model=self.settings.groq_model,
                api_key=self.settings.groq_api_key,
                temperature=self.settings.groq_temperature,
                max_tokens=self.settings.llm_max_tokens,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=1,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"Failed to initialize Groq model: {exc}"
            logger.warning(self._init_error)
            return False

    @property
    def configured(self) -> bool:
        return self.settings.llm_enabled

    def status(self) -> LLMStatus:
        if not self.settings.llm_enabled:
            return LLMStatus(configured=False, error="GROQ_API_KEY is not set")
        if self._init_error:
            return LLMStatus(configured=True, available=False, error=self._init_error)
        if self._last_error:
            return LLMStatus(
                configured=True,
                available=True,
                model=self.settings.groq_model,
                error=f"Last request failed: {self._last_error}",
            )
        return LLMStatus(
            configured=True,
            available=True,
            model=self.settings.groq_model,
        )

    # -- generation ---------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        """Generate text. Never raises; reports ``used=False`` on any failure."""
        if not self._ensure_chat():
            return LLMResult(
                used=False,
                error=self._init_error or "LLM not configured",
                model=self.settings.groq_model,
            )
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            messages = []
            if system:
                messages.append(SystemMessage(content=system))
            messages.append(HumanMessage(content=prompt))

            kwargs: dict[str, Any] = {}
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens

            response = self._chat.invoke(messages, **kwargs)
            text = response.content if hasattr(response, "content") else str(response)
            text = (text or "").strip()
            self._last_error = None
            return LLMResult(text=text, used=True, model=self.settings.groq_model)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            logger.warning("LLM request failed: %s", exc)
            return LLMResult(
                used=False,
                error=str(exc),
                model=self.settings.groq_model,
            )

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        """Generate and attempt to parse a JSON object from the response."""
        result = self.generate(prompt, system=system, max_tokens=max_tokens)
        if not result.used or result.text is None:
            return result

        import json
        import re

        # Tolerate code fences and leading/trailing prose.
        text = result.text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1)
        else:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                text = match.group(0)
        try:
            parsed = json.loads(text)
            result.text = json.dumps(parsed)
        except json.JSONDecodeError as exc:
            result.error = f"Could not parse JSON from LLM response: {exc}"
            result.used = False
        return result
