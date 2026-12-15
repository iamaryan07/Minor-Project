"""Planner Agent: builds an analysis plan from the dataset profile and an
optional user objective.

The plan is always produced deterministically (it is derived from the actual
dataset profile). When the Groq LLM is available it is asked to add reasoning
and possibly prioritise steps; otherwise the plan stands on its own and the
response honestly reports that the LLM was unavailable.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from app.core.logging import get_logger
from app.services.llm import LLMClient

logger = get_logger(__name__)

STEP_ORDER = [
    "cleaning",
    "eda",
    "visualization",
    "anomaly",
    "forecasting",
    "report",
]

STEP_TITLES = {
    "cleaning": "Data Cleaning",
    "eda": "Exploratory Data Analysis",
    "visualization": "Interactive Visualization",
    "anomaly": "Anomaly Detection",
    "forecasting": "Forecasting",
    "report": "Report Generation",
}


def build_deterministic_plan(
    profile: Dict[str, Any],
    objective: str,
    time_column: Optional[str],
    category: str = "full_analysis",
) -> Dict[str, Any]:
    from app.agents.question import CATEGORY_AGENTS

    active_steps = set(CATEGORY_AGENTS.get(category, CATEGORY_AGENTS["full_analysis"]))
    rows = profile.get("rows", 0)
    columns = profile.get("columns", 0)
    missing_pct = profile.get("missing_pct", 0.0)
    duplicates = profile.get("duplicate_rows", 0)
    type_counts = profile.get("column_types", {})
    has_time = time_column is not None

    steps: List[Dict[str, Any]] = []

    cleaning_ops = []
    if duplicates:
        cleaning_ops.append("drop_duplicates")
    if missing_pct > 0:
        cleaning_ops.append("impute_missing")
    if type_counts.get("text"):
        cleaning_ops.append("coerce_numeric")

    steps.append(
        {
            "step": "cleaning",
            "title": STEP_TITLES["cleaning"],
            "description": (
                f"Detected {duplicates} duplicate row(s) and {missing_pct}% missing "
                "values. Clean data while preserving the original dataset."
            ),
            "operations": cleaning_ops or ["validate"],
        }
    )

    steps.append(
        {
            "step": "eda",
            "title": STEP_TITLES["eda"],
            "description": (
                f"Compute descriptive statistics, distributions and correlations "
                f"across {columns} columns and {rows} rows."
            ),
            "operations": ["describe", "correlations", "insights"],
        }
    )

    steps.append(
        {
            "step": "visualization",
            "title": STEP_TITLES["visualization"],
            "description": "Generate interactive charts from actual dataset values.",
            "operations": ["histograms", "bar_charts", "scatter", "heatmap"],
        }
    )

    steps.append(
        {
            "step": "anomaly",
            "title": STEP_TITLES["anomaly"],
            "description": (
                "Detect outliers in numeric columns and explain the chosen method."
            ),
            "operations": ["iqr_or_zscore"],
        }
    )

    if has_time:
        steps.append(
            {
                "step": "forecasting",
                "title": STEP_TITLES["forecasting"],
                "description": (
                    f"Forecast the primary numeric series over time using column "
                    f"'{time_column}'."
                ),
                "operations": ["trend_forecast"],
            }
        )
    else:
        steps.append(
            {
                "step": "forecasting",
                "title": STEP_TITLES["forecasting"],
                "description": "Forecasting will be skipped (no suitable time column).",
                "operations": [],
                "skip": True,
            }
        )

    steps.append(
        {
            "step": "report",
            "title": STEP_TITLES["report"],
            "description": "Generate a downloadable PDF and CSV report of the findings.",
            "operations": ["pdf_report", "csv_summary"],
        }
    )

    # Mark steps that are out of scope for the question category as skipped.
    for step in steps:
        if step["step"] != "report" and step["step"] not in active_steps:
            step["skip"] = True
            step["description"] = f"{step['title']} is not needed for this question."

    return {
        "category": category,
        "objective": objective.strip() or "General-purpose analysis of the uploaded dataset.",
        "plan": steps,
        "reasoning": (
            f"Deterministic plan derived from the dataset profile: {rows} rows, "
            f"{columns} columns, {missing_pct}% missing values, {duplicates} "
            f"duplicates, time series {'present' if has_time else 'absent'}."
        ),
        "llm_available": False,
        "llm_model": None,
    }


def refine_with_llm(
    plan: Dict[str, Any],
    profile: Dict[str, Any],
    llm: LLMClient,
) -> Dict[str, Any]:
    """Optionally enrich the plan with LLM reasoning. Never mutates the plan
    steps; only improves the narrative and marks LLM availability."""
    if not llm.configured:
        return plan

    summary = {
        "rows": profile.get("rows"),
        "columns": profile.get("columns"),
        "missing_pct": profile.get("missing_pct"),
        "duplicate_rows": profile.get("duplicate_rows"),
        "column_types": profile.get("column_types"),
    }
    prompt = (
        "You are an autonomous data analyst. Given the dataset summary and the "
        "proposed analysis plan, produce a short (3-6 sentence) plain-text "
        "rationale for the plan and the likely insights to look for. Do not use "
        "markdown. Return only the rationale text.\n\n"
        f"Objective: {plan['objective']}\n"
        f"Dataset summary: {json.dumps(summary)}\n"
        f"Plan: {json.dumps([s['title'] for s in plan['plan']])}\n"
    )
    result = llm.generate(prompt, max_tokens=300)
    if result.used and result.text:
        plan["reasoning"] = result.text
        plan["llm_available"] = True
        plan["llm_model"] = result.model
    else:
        plan["llm_available"] = False
        plan["llm_model"] = None
    return plan


def plan_analysis(
    profile: Dict[str, Any],
    objective: str,
    time_column: Optional[str],
    llm: LLMClient,
    category: str = "full_analysis",
) -> Dict[str, Any]:
    plan = build_deterministic_plan(profile, objective, time_column, category=category)
    return refine_with_llm(plan, profile, llm)
