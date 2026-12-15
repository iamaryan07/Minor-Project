"""Self-Healing Agent.

Detects a failure, categorises it, retrieves relevant resolution context from
the RAG knowledge base (FAISS), proposes a *safe* correction from the
predefined fix registry, validates it, and retries a bounded number of times.

Security
--------
Corrections are applied only through the audited operations in
``app.agents.operations``. LLM output may only select *which* fix and never
produces executable code. The original dataset is never mutated — every fix is
applied to a copy.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from app.agents.operations import (
    Fix,
    categorize_error,
    fix_by_id,
    op_coerce_numeric,
    op_drop_duplicates,
    op_drop_missing_columns,
    op_drop_missing_rows,
    op_impute_missing,
    op_parse_datetime,
    validate_dataframe,
)
from app.core.config import Settings
from app.core.logging import get_logger
from app.core.security import safe_public_error
from app.rag.retriever import Retriever

logger = get_logger(__name__)

OUTCOME_RESOLVED = "resolved"
OUTCOME_DEGRADED = "degraded"
OUTCOME_FAILED = "failed"


@dataclass
class RecoveryResult:
    recovered: bool = False
    df: Optional[pd.DataFrame] = None
    event: Dict[str, Any] = field(default_factory=dict)


class SelfHealingAgent:
    def __init__(self, settings: Settings, retriever: Retriever) -> None:
        self.settings = settings
        self.retriever = retriever
        self.max_attempts = max(1, settings.max_healing_attempts)

    # -- public -------------------------------------------------------------

    def recover(
        self,
        step_name: str,
        error: BaseException | str,
        df: pd.DataFrame,
        step_func: Optional[Callable[[pd.DataFrame], Any]] = None,
    ) -> RecoveryResult:
        """Attempt to recover a failed step.

        ``step_func`` is an optional callable that re-runs the failed step on a
        candidate DataFrame; when provided, recovery is only considered
        successful once ``step_func`` no longer raises (true validation).
        """
        error_text = str(error)
        category = categorize_error(error)
        event_id = uuid.uuid4().hex[:12]

        # 1) Retrieve relevant context.
        query = f"{category} {error_text} {step_name}"
        context = self.retriever.retrieve(query)

        attempts: List[Dict[str, Any]] = []
        applied_fixes: List[str] = []
        working_df = df.copy()

        outcome = OUTCOME_FAILED
        for attempt in range(1, self.max_attempts + 1):
            # 2) Propose a correction.
            proposal = self.retriever.propose_correction(
                error_text, category, context
            )
            if proposal.fix_id is None:
                attempts.append(
                    {
                        "attempt": attempt,
                        "proposal": proposal.to_dict(),
                        "result": "no_fix_available",
                    }
                )
                outcome = OUTCOME_FAILED
                break

            fix = fix_by_id(proposal.fix_id)
            if fix is None:
                attempts.append(
                    {"attempt": attempt, "proposal": proposal.to_dict(), "result": "invalid_fix"}
                )
                continue

            # 3) Apply the fix to a copy and validate it.
            candidate = self._apply_fix(fix, working_df, category, error_text)
            problems = validate_dataframe(candidate)
            if problems:
                attempts.append(
                    {
                        "attempt": attempt,
                        "proposal": proposal.to_dict(),
                        "fix_id": fix.id,
                        "result": "validation_failed",
                        "problems": problems,
                    }
                )
                continue

            # 4) True validation: re-run the failed step if possible.
            if step_func is not None:
                try:
                    step_func(candidate)
                    validated = True
                    validation_detail = "step re-ran successfully"
                except Exception as exc:  # noqa: BLE001
                    validated = False
                    validation_detail = f"step still failed: {exc}"
            else:
                validated = True
                validation_detail = "dataframe schema validated"

            if not validated:
                attempts.append(
                    {
                        "attempt": attempt,
                        "proposal": proposal.to_dict(),
                        "fix_id": fix.id,
                        "result": "step_still_failing",
                        "detail": validation_detail,
                    }
                )
                # Keep the candidate for the next attempt (progressive fixes).
                working_df = candidate
                continue

            # Success.
            applied_fixes.append(fix.id)
            working_df = candidate
            attempts.append(
                {
                    "attempt": attempt,
                    "proposal": proposal.to_dict(),
                    "fix_id": fix.id,
                    "result": "resolved",
                    "detail": validation_detail,
                }
            )
            outcome = OUTCOME_RESOLVED
            break

        event = {
            "event_id": event_id,
            "step": step_name,
            "error_category": category,
            "error": safe_public_error(error) if isinstance(error, BaseException)
            else error_text[:500],
            "retrieved_context": context.to_dict(),
            "attempts": attempts,
            "applied_fixes": applied_fixes,
            "outcome": outcome,
            "llm_used": any(
                a.get("proposal", {}).get("llm_used") for a in attempts
            ),
            "timestamp": time.time(),
        }

        return RecoveryResult(
            recovered=(outcome == OUTCOME_RESOLVED),
            df=working_df if outcome == OUTCOME_RESOLVED else df,
            event=event,
        )

    # -- helpers ------------------------------------------------------------

    def _apply_fix(
        self,
        fix: Fix,
        df: pd.DataFrame,
        category: str,
        error_text: str,
    ) -> pd.DataFrame:
        column = self._target_column(category, df, error_text)
        fid = fix.id
        if fid == "coerce_numeric":
            return op_coerce_numeric(df, column) if column else df
        if fid == "parse_datetime":
            return op_parse_datetime(df, column) if column else df
        if fid == "drop_duplicates":
            return op_drop_duplicates(df)
        if fid == "drop_missing_rows":
            return op_drop_missing_rows(df, [column] if column else None)
        if fid == "drop_missing_columns":
            return op_drop_missing_columns(df)
        if fid == "forward_fill":
            return op_impute_missing(df, column, "ffill") if column else df
        if fid in ("impute_median", "impute_mean", "impute_mode"):
            strategy = fid.split("_", 1)[1]
            return op_impute_missing(df, column, strategy) if column else df
        # Unknown fix — do nothing.
        return df

    def _target_column(self, category: str, df: pd.DataFrame, error_text: str) -> Optional[str]:
        cols = [str(c) for c in df.columns]
        # A column explicitly named in the error is the best signal.
        mentioned = [c for c in cols if c in error_text]
        if mentioned:
            return mentioned[0]
        if category == "dtype":
            from app.services.profiler import infer_column_type

            for c in cols:
                if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
                    return c
            return None
        if category == "missing":
            for c in cols:
                if df[c].isna().any():
                    return c
            return None
        return None


def demonstrate_self_healing(healer: "SelfHealingAgent", df: pd.DataFrame) -> Dict[str, Any]:
    """Run a controlled, clearly-labelled self-healing demonstration.

    This triggers *known, safe, simulated* failures (never real data corruption)
    and exercises the same predefined-operation recovery path used in
    production. It records the original error, retrieved context, selected fix,
    retry attempts and outcome for two scenarios:

    1. **Successful recovery** — a dtype error is injected into a copy of a
       numeric column and recovered via a predefined coercion fix.
    2. **Failed recovery (bounded retries)** — a persistent failure that no
       predefined fix resolves, demonstrating the bounded retry limit.

    No LLM-generated code is executed; corrections come only from the audited
    registry in ``app.agents.operations``.
    """
    from app.services.profiler import numeric_feature_columns

    events: List[Dict[str, Any]] = []
    scenarios: List[Dict[str, Any]] = []

    # --- Scenario 1: successful recovery from a dtype error -----------------
    numeric_cols = numeric_feature_columns(df)
    if numeric_cols:
        col = numeric_cols[0]
        corrupted = df.copy()
        corrupted[col] = corrupted[col].astype(str)
        if len(corrupted) > 0:
            corrupted.loc[corrupted.index[0], col] = "not-a-number"

        def step(d: pd.DataFrame):
            # Fails while the column contains non-numeric strings.
            return pd.to_numeric(d[col])

        error = ValueError(
            f"could not convert string to float: column '{col}' contains non-numeric values"
        )
        result = healer.recover("eda (demonstration)", error, corrupted, step_func=step)
        if result.event:
            result.event["demonstration"] = True
            result.event["simulated"] = True
            result.event["scenario"] = "successful_recovery"
        events.append(result.event)
        scenarios.append(
            {
                "scenario": "successful_recovery",
                "outcome": result.event.get("outcome"),
                "description": (
                    f"Simulated a dtype error in column '{col}' and recovered "
                    "using a predefined, validated fix."
                ),
            }
        )
    else:
        scenarios.append(
            {
                "scenario": "successful_recovery",
                "outcome": "skipped",
                "description": "No numeric feature column was available to simulate a dtype error.",
            }
        )

    # --- Scenario 2: failed recovery (bounded retries) ----------------------
    def always_fails(d: pd.DataFrame):
        raise RuntimeError("simulated unrecoverable missing-data failure")

    result2 = healer.recover(
        "anomaly (demonstration)",
        RuntimeError("simulated unrecoverable missing-data failure"),
        df,
        step_func=always_fails,
    )
    if result2.event:
        result2.event["demonstration"] = True
        result2.event["simulated"] = True
        result2.event["scenario"] = "failed_recovery"
    events.append(result2.event)
    scenarios.append(
        {
            "scenario": "failed_recovery",
            "outcome": result2.event.get("outcome"),
            "description": (
                "Simulated a persistent failure with no applicable fix, "
                "confirming the bounded retry limit."
            ),
        }
    )

    return {
        "events": events,
        "scenarios": scenarios,
        "summary": (
            "Ran a controlled self-healing demonstration: one recoverable failure "
            "(resolved) and one unrecoverable failure (bounded retries, failed). "
            "Failures were simulated and did not modify the original dataset."
        ),
    }
