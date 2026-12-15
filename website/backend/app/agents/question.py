"""Question-aware planning and direct answering.

Classifies a natural-language question/objective into a category and, for
simple questions, computes a deterministic answer directly from the actual
uploaded dataset — without running the cleaning / EDA / visualization /
anomaly / forecasting / report agents.

Exact numerical questions (row counts, missing values, statistics) are answered
with deterministic pandas operations. The LLM is *not* required here; it is
reserved for interpretation and explanation elsewhere in the pipeline.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.core.serialization import safe_float, to_json_safe
from app.services.profiler import infer_column_type, is_id_column

# --- Question categories ----------------------------------------------------

CATEGORY_ROW_COUNT = "row_count"
CATEGORY_COLUMN_INFO = "column_info"
CATEGORY_MISSING = "missing_values"
CATEGORY_DESCRIPTIVE = "descriptive_stats"
CATEGORY_COMPARISON = "comparison"
CATEGORY_VISUALIZATION = "visualization"
CATEGORY_ANOMALY = "anomalies"
CATEGORY_FORECAST = "forecasting"
CATEGORY_FULL = "full_analysis"
CATEGORY_SELF_HEALING_DEMO = "self_healing_demo"

# Categories answered directly from the dataset (no agents, no report).
DIRECT_CATEGORIES = {
    CATEGORY_ROW_COUNT,
    CATEGORY_COLUMN_INFO,
    CATEGORY_MISSING,
    CATEGORY_DESCRIPTIVE,
    CATEGORY_COMPARISON,
}

# Which agents each non-direct category requires (canonical mapping shared with
# the planner and the pipeline).
CATEGORY_AGENTS: Dict[str, List[str]] = {
    CATEGORY_FULL: ["cleaning", "eda", "visualization", "anomaly", "forecasting"],
    CATEGORY_VISUALIZATION: ["eda", "visualization"],
    CATEGORY_ANOMALY: ["anomaly"],
    CATEGORY_FORECAST: ["forecasting"],
}

# --- Classification patterns (checked in priority order) --------------------

_ROW_COUNT_RE = re.compile(
    r"\bhow many\b|\bnumber of\b|\bcount\b|\brows?\b|\brecords?\b|\bentries\b|\bobservations?\b"
    r"|\bdata points?\b",
    re.IGNORECASE,
)
_COLUMN_INFO_RE = re.compile(
    r"\bcolumns?\b|\bfields?\b|\bvariables?\b|\battributes?\b|\bschema\b|\bwhat (does|do)\b",
    re.IGNORECASE,
)
_MISSING_RE = re.compile(
    r"\bmissing\b|\bnulls?\b|\bnan\b|\bempty values?\b|\bblanks?\b|\bnot available\b",
    re.IGNORECASE,
)
_DESCRIPTIVE_RE = re.compile(
    r"\b(mean|average|median|minimum|maximum|min|max|std|standard deviation|sum|total|"
    r"range|quartile|percentile|variance|describe|statistics|summary statistics|"
    r"distribution|skew|kurtosis)\b",
    re.IGNORECASE,
)
_COMPARISON_RE = re.compile(
    r"\bcompare\b|\bversus\b|\bvs\.?\b|\bcorrelat\w+\b|\brelationship between\b|"
    r"\bdifference between\b|\bhigher than\b|\blower than\b",
    re.IGNORECASE,
)
_VISUALIZATION_RE = re.compile(
    r"\b(plot|chart|graph|visuali[sz]e|histogram|bar chart|scatter|line chart|"
    r"show me|draw|display)\b",
    re.IGNORECASE,
)
_ANOMALY_RE = re.compile(
    r"\b(anomaly|anomalies|outlier|outliers|unusual|abnormal|extreme values?)\b",
    re.IGNORECASE,
)
_FORECAST_RE = re.compile(
    r"\b(forecast|forecasting|predict|prediction|project|future|trend|extrapolate)\b",
    re.IGNORECASE,
)

# Full-analysis / report requests. These take precedence over narrow intents so
# that e.g. "Generate a comprehensive customer analytics report with charts and
# findings." routes to the full pipeline rather than matching "customer".
_FULL_ANALYSIS_RE = re.compile(
    r"\b(comprehensive|full|complete|entire|whole|overall|thorough|detailed)\b"
    r"|\breport\b|\bfindings\b|\banalytics\b"
    r"|\ball\s+(the\s+)?(findings|insights|results)\b",
    re.IGNORECASE,
)

# Controlled self-healing demonstration requests.
_SELF_HEALING_DEMO_RE = re.compile(
    r"\b(demonstrat\w*|simulat\w*|test|show|trigger)\b.*\b(recover\w*|self[- ]?heal\w*|healing|failure|error)\b"
    r"|\b(recover\w*|self[- ]?heal\w*|healing)\b.*\b(demonstrat\w*|simulat\w*|test|show|trigger)\b"
    r"|\bsimulated\s+(analysis\s+)?(error|failure)\b"
    r"|\brecovery\s+log\b",
    re.IGNORECASE,
)

# Column names are excluded from target extraction for descriptive/comparison
# questions when they are identifiers.
_ID_NAME_HINTS = {"id", "uuid", "key", "index"}


def classify_question(question: str) -> Dict[str, Any]:
    """Classify a user question into a category.

    Returns ``{"category": ..., "confidence": ..., "target_columns": [...]}``.
    """
    q = (question or "").strip()
    if not q:
        return {"category": CATEGORY_FULL, "confidence": 1.0, "target_columns": []}

    lowered = q.lower()

    if lowered.strip() in {"analyze", "analyze the dataset", "run analysis", "analyse"}:
        return {"category": CATEGORY_FULL, "confidence": 1.0, "target_columns": []}

    # Controlled self-healing demonstration (explicit request).
    if _SELF_HEALING_DEMO_RE.search(lowered):
        return {"category": CATEGORY_SELF_HEALING_DEMO, "confidence": 0.9, "target_columns": []}

    # Full-analysis / report requests take precedence over narrow intents.
    if _FULL_ANALYSIS_RE.search(lowered):
        return {"category": CATEGORY_FULL, "confidence": 0.9, "target_columns": []}

    # Priority-ordered intent detection. More specific intents (missing values,
    # column info) are checked before the generic "how many"/"count" patterns.
    if _MISSING_RE.search(lowered):
        return {"category": CATEGORY_MISSING, "confidence": 0.85, "target_columns": []}
    if _COLUMN_INFO_RE.search(lowered):
        return {"category": CATEGORY_COLUMN_INFO, "confidence": 0.85, "target_columns": []}
    if _ROW_COUNT_RE.search(lowered) and not _DESCRIPTIVE_RE.search(lowered):
        return {"category": CATEGORY_ROW_COUNT, "confidence": 0.85, "target_columns": []}
    if _FORECAST_RE.search(lowered):
        return {"category": CATEGORY_FORECAST, "confidence": 0.85, "target_columns": []}
    if _ANOMALY_RE.search(lowered):
        return {"category": CATEGORY_ANOMALY, "confidence": 0.85, "target_columns": []}
    if _VISUALIZATION_RE.search(lowered):
        return {"category": CATEGORY_VISUALIZATION, "confidence": 0.85, "target_columns": []}
    if _COMPARISON_RE.search(lowered):
        return {"category": CATEGORY_COMPARISON, "confidence": 0.8, "target_columns": []}
    if _DESCRIPTIVE_RE.search(lowered):
        return {"category": CATEGORY_DESCRIPTIVE, "confidence": 0.8, "target_columns": []}

    return {"category": CATEGORY_FULL, "confidence": 0.5, "target_columns": []}


def extract_target_columns(question: str, df: pd.DataFrame) -> List[str]:
    """Return dataset column names mentioned in the question (case-insensitive).

    Uses word-boundary matching so "age" does not match inside "average".
    """
    if not question:
        return []
    lowered = question.lower()
    columns = [str(c) for c in df.columns]
    matched: List[str] = []
    for c in sorted(columns, key=len, reverse=True):
        name = c.lower()
        boundary = r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])"
        if re.search(boundary, lowered):
            matched.append(c)
            continue
        # Normalized match: underscores/hyphens treated as spaces ("customer id"
        # matches column "customer_id").
        normalized = re.sub(r"[^a-z0-9]+", " ", name).strip()
        if normalized and normalized != name:
            boundary = r"(?<![a-z0-9])" + re.escape(normalized) + r"(?![a-z0-9])"
            if re.search(boundary, lowered):
                matched.append(c)
    return matched


# --- Direct answer computation ---------------------------------------------


def compute_direct_answer(
    category: str,
    df: pd.DataFrame,
    question: str,
) -> Dict[str, Any]:
    """Compute a deterministic answer for a simple question category."""
    target_cols = extract_target_columns(question, df)

    if category == CATEGORY_ROW_COUNT:
        return _answer_row_count(df)
    if category == CATEGORY_COLUMN_INFO:
        return _answer_column_info(df)
    if category == CATEGORY_MISSING:
        return _answer_missing(df)
    if category == CATEGORY_DESCRIPTIVE:
        return _answer_descriptive(df, target_cols)
    if category == CATEGORY_COMPARISON:
        return _answer_comparison(df, target_cols)

    # Fallback (should not happen for direct categories).
    return {
        "text": f"The dataset has {len(df)} rows and {len(df.columns)} columns.",
        "values": {"rows": int(len(df)), "columns": int(len(df.columns))},
    }


def _answer_row_count(df: pd.DataFrame) -> Dict[str, Any]:
    rows = int(len(df))
    columns = int(len(df.columns))

    id_cols = [str(c) for c in df.columns if is_id_column(str(c), df[c])]
    unique_ids: Dict[str, int] = {}
    for c in id_cols:
        unique_ids[c] = int(df[c].nunique(dropna=True))

    text = f"The dataset contains {rows} rows and {columns} columns."

    clarification = (
        f"The value {rows} is the number of rows. It equals the number of customers "
        "only if each row represents exactly one customer."
    )
    if unique_ids:
        ids_desc = "; ".join(f"'{c}' has {n} unique value(s)" for c, n in unique_ids.items())
        clarification += (
            f" If the dataset uses an identifier column to distinguish customers, "
            f"the number of distinct customers is the unique count of that column: {ids_desc}."
        )

    values: Dict[str, Any] = {"rows": rows, "columns": columns}
    if unique_ids:
        values["unique_identifiers"] = unique_ids

    return {"text": text, "values": values, "clarification": clarification}


def _answer_column_info(df: pd.DataFrame) -> Dict[str, Any]:
    columns = []
    for c in df.columns:
        series = df[c]
        col_type = infer_column_type(series)
        columns.append(
            {
                "name": str(c),
                "type": col_type,
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
            }
        )
    names = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
    text = f"The dataset has {len(columns)} columns: {names}."
    return {"text": text, "values": {"columns": columns}}


def _answer_missing(df: pd.DataFrame) -> Dict[str, Any]:
    per_column = {
        str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()
    }
    total = int(sum(per_column.values()))
    if total == 0:
        text = "The dataset has no missing values."
    else:
        detail = ", ".join(f"'{c}': {n}" for c, n in per_column.items())
        text = f"The dataset has {total} missing value(s) across {len(per_column)} column(s): {detail}."
    return {
        "text": text,
        "values": {"total_missing": total, "per_column": per_column},
    }


def _answer_descriptive(df: pd.DataFrame, target_cols: List[str]) -> Dict[str, Any]:
    numeric_cols = [
        str(c) for c in df.columns
        if infer_column_type(df[c]) == "numeric" and not is_id_column(str(c), df[c])
    ]
    # Restrict to mentioned numeric columns when possible.
    cols = [c for c in target_cols if c in numeric_cols] or numeric_cols

    if not cols:
        return {
            "text": "No numeric columns were found to summarize.",
            "values": {"statistics": []},
        }

    stats: List[Dict[str, Any]] = []
    for c in cols:
        series = pd.to_numeric(df[c], errors="coerce")
        stats.append(
            {
                "column": c,
                "count": int(series.notna().sum()),
                "mean": safe_float(series.mean()),
                "median": safe_float(series.median()),
                "min": safe_float(series.min()),
                "max": safe_float(series.max()),
                "std": safe_float(series.std()),
            }
        )

    if len(stats) == 1:
        s = stats[0]
        text = (
            f"For '{s['column']}': count {s['count']}, mean {s['mean']}, "
            f"median {s['median']}, min {s['min']}, max {s['max']}."
        )
    else:
        parts = ", ".join(
            f"'{s['column']}' (mean {s['mean']}, min {s['min']}, max {s['max']})"
            for s in stats
        )
        text = f"Summary statistics — {parts}."

    return {"text": text, "values": {"statistics": stats}}


def _answer_comparison(df: pd.DataFrame, target_cols: List[str]) -> Dict[str, Any]:
    numeric_cols = [
        str(c) for c in df.columns
        if infer_column_type(df[c]) == "numeric" and not is_id_column(str(c), df[c])
    ]
    mentioned = [c for c in target_cols if c in numeric_cols]

    if len(mentioned) >= 2:
        a, b = mentioned[0], mentioned[1]
    elif len(mentioned) == 1 and len(numeric_cols) >= 2:
        a = mentioned[0]
        b = next((c for c in numeric_cols if c != a), None)
        if b is None:
            return {
                "text": f"Only one numeric column ('{a}') is available to compare.",
                "values": {"comparison": []},
            }
    elif len(numeric_cols) >= 2:
        a, b = numeric_cols[0], numeric_cols[1]
    else:
        return {
            "text": "At least two numeric columns are required for a comparison.",
            "values": {"comparison": []},
        }

    sa = pd.to_numeric(df[a], errors="coerce")
    sb = pd.to_numeric(df[b], errors="coerce")
    corr = safe_float(sa.corr(sb))
    comparison = [
        {
            "column": a,
            "mean": safe_float(sa.mean()),
            "median": safe_float(sa.median()),
            "min": safe_float(sa.min()),
            "max": safe_float(sa.max()),
        },
        {
            "column": b,
            "mean": safe_float(sb.mean()),
            "median": safe_float(sb.median()),
            "min": safe_float(sb.min()),
            "max": safe_float(sb.max()),
        },
    ]
    corr_text = (
        f" Their Pearson correlation is {corr}."
        if corr is not None
        else " A correlation could not be computed."
    )
    text = (
        f"Comparing '{a}' and '{b}': {a} has mean {comparison[0]['mean']} "
        f"(min {comparison[0]['min']}, max {comparison[0]['max']}), while {b} has "
        f"mean {comparison[1]['mean']} (min {comparison[1]['min']}, max {comparison[1]['max']})."
        + corr_text
    )
    return {
        "text": text,
        "values": {"comparison": comparison, "correlation": corr},
    }
