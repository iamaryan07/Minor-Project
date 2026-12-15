"""Shared agent utilities: step results and error capture."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

from app.core.exceptions import AppError
from app.core.security import safe_public_error

STEP_COMPLETED = "completed"
STEP_FAILED = "failed"
STEP_SKIPPED = "skipped"


class StepResult:
    """A uniform, JSON-serializable record for one pipeline step."""

    def __init__(self, step: str) -> None:
        self.step = step
        self.status = "running"
        self.started_at = time.time()
        self.completed_at: float | None = None
        self.data: Dict[str, Any] = {}
        self.summary: str = ""
        self.healing_events: List[Dict[str, Any]] = []

    def complete(self, data: Dict[str, Any], summary: str = "") -> Dict[str, Any]:
        self.status = STEP_COMPLETED
        self.data = data
        self.summary = summary
        self.completed_at = time.time()
        return self.to_dict()

    def fail(self, error: BaseException, summary: str = "") -> Dict[str, Any]:
        self.status = STEP_FAILED
        self.summary = summary or getattr(error, "message", str(error))
        self.data = {"error": safe_public_error(error)}
        self.completed_at = time.time()
        return self.to_dict()

    def skip(self, reason: str) -> Dict[str, Any]:
        self.status = STEP_SKIPPED
        self.summary = reason
        self.data = {"reason": reason}
        self.completed_at = time.time()
        return self.to_dict()

    def add_healing_event(self, event: Dict[str, Any]) -> None:
        self.healing_events.append(event)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "status": self.status,
            "summary": self.summary,
            "data": self.data,
            "healing_events": self.healing_events,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


def run_guarded(step_name: str, func: Callable[[], Dict[str, Any]]) -> StepResult:
    """Run an agent step, capturing any exception as a failed step result.

    ``func`` should return the step's ``data`` dict; a summary may be attached
    by returning ``(data, summary)``. Failures are recorded but never raised,
    so the pipeline can continue and the self-healing agent can act on them.
    """
    result = StepResult(step_name)
    try:
        outcome = func()
        if isinstance(outcome, tuple):
            data, summary = outcome
        else:
            data, summary = outcome, ""
        result.complete(data, summary)
    except AppError as exc:
        result.fail(exc)
    except Exception as exc:  # noqa: BLE001
        result.fail(exc, f"{step_name} failed: {exc}")
    return result
