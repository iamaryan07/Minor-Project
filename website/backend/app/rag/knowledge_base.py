"""Curated knowledge base of error-resolution context for self-healing.

Each entry is a self-contained snippet describing a class of analysis failure
and the safe, predefined remedy. These entries are embedded and indexed into
FAISS so the self-healing agent can retrieve the most relevant context for a
given failure.

The knowledge base is intentionally small and deterministic — it is the
*context* the agent retrieves, not executable code.
"""

from __future__ import annotations

from typing import Any, Dict, List

KnowledgeEntry = Dict[str, Any]


KNOWLEDGE_BASE: List[KnowledgeEntry] = [
    {
        "id": "kb-dtype-numeric",
        "category": "dtype",
        "title": "Numeric conversion failure",
        "problem": "A column that should be numeric contains strings, symbols, or "
        "mixed types, causing type errors during analysis.",
        "remedy": "Coerce the column to numeric with non-numeric values converted "
        "to missing (NaN) before computing statistics.",
        "fix_id": "coerce_numeric",
    },
    {
        "id": "kb-dtype-datetime",
        "category": "dtype",
        "title": "Datetime parsing failure",
        "problem": "A date/time column uses an ambiguous or inconsistent format, "
        "so time-based analysis and forecasting fail.",
        "remedy": "Parse the column as datetime, converting unparseable values to "
        "NaT, then optionally drop or fill those rows.",
        "fix_id": "parse_datetime",
    },
    {
        "id": "kb-missing-impute",
        "category": "missing",
        "title": "Missing values distort statistics",
        "problem": "Missing values inflate or deflate descriptive statistics and "
        "break models that require complete data.",
        "remedy": "Impute missing values using the median (robust to outliers) or "
        "the mean, or drop affected rows when loss is acceptable.",
        "fix_id": "impute_median",
    },
    {
        "id": "kb-missing-drop-rows",
        "category": "missing",
        "title": "Missing values block modeling",
        "problem": "Models such as correlation or anomaly detection cannot handle "
        "rows with missing values.",
        "remedy": "Drop rows that contain missing values, keeping only complete "
        "observations for the affected computation.",
        "fix_id": "drop_missing_rows",
    },
    {
        "id": "kb-missing-drop-columns",
        "category": "missing",
        "title": "Mostly-empty columns add noise",
        "problem": "Columns where most values are missing provide little signal "
        "and can break correlation and visualization.",
        "remedy": "Drop columns where the missing fraction exceeds a threshold "
        "(for example 60%).",
        "fix_id": "drop_missing_columns",
    },
    {
        "id": "kb-duplicate-rows",
        "category": "duplicate",
        "title": "Duplicate rows skew results",
        "problem": "Duplicated observations double-count records and bias "
        "statistics, correlations and anomaly scores.",
        "remedy": "Remove exactly duplicated rows before analysis.",
        "fix_id": "drop_duplicates",
    },
    {
        "id": "kb-empty-after-cleaning",
        "category": "empty",
        "title": "Dataset became empty after a filter",
        "problem": "A cleaning or filtering operation removed all rows, leaving "
        "nothing to analyze.",
        "remedy": "Relax the operation (drop fewer rows or impute instead of "
        "dropping) and re-validate that rows remain.",
        "fix_id": "drop_missing_rows",
    },
    {
        "id": "kb-constant-column",
        "category": "constant",
        "title": "Constant or zero-variance column",
        "problem": "A column with a single unique value has zero variance, so "
        "correlation and scaling are undefined.",
        "remedy": "Exclude constant columns from correlation and anomaly "
        "detection while retaining them in the overview.",
        "fix_id": None,
    },
    {
        "id": "kb-insufficient-data",
        "category": "insufficient",
        "title": "Insufficient data for a computation",
        "problem": "Too few observations make a statistic or model unreliable "
        "(for example correlation of two points).",
        "remedy": "Reduce the number of bins or skip the computation and record "
        "a limitation instead of returning an error.",
        "fix_id": None,
    },
    {
        "id": "kb-forecast-not-applicable",
        "category": "forecast",
        "title": "Forecasting not applicable",
        "problem": "The dataset has no usable time column or time series, so "
        "forecasting is skipped.",
        "remedy": "Skip forecasting and report that it is not applicable, rather "
        "than producing a misleading forecast.",
        "fix_id": None,
    },
    {
        "id": "kb-non-numeric-correlation",
        "category": "dtype",
        "title": "Correlation requires numeric columns",
        "problem": "Correlation was requested on non-numeric columns, which is "
        "undefined.",
        "remedy": "Select only numeric columns for correlation, coercing numeric "
        "strings to numbers first.",
        "fix_id": "coerce_numeric",
    },
    {
        "id": "kb-outlier-method",
        "category": "anomaly",
        "title": "Choosing an anomaly detection method",
        "problem": "Different outlier methods suit different distributions; a "
        "single fixed threshold is often misleading.",
        "remedy": "Use a robust method such as the interquartile range (IQR) for "
        "skewed data or z-score for near-normal data, and explain the choice.",
        "fix_id": None,
    },
]


def get_knowledge_base() -> List[KnowledgeEntry]:
    return list(KNOWLEDGE_BASE)


def entry_text(entry: KnowledgeEntry) -> str:
    """Compose the searchable text for an entry."""
    return " ".join(
        [
            str(entry.get("title", "")),
            str(entry.get("problem", "")),
            str(entry.get("remedy", "")),
            str(entry.get("category", "")),
        ]
    )
