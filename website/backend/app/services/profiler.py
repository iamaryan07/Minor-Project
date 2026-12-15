"""Dataset profiling: column types, metadata, preview and summary statistics."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def infer_column_type(series: pd.Series) -> str:
    """Return a coarse column type: numeric, datetime, categorical, boolean, text."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    # Try to detect numeric strings / datetime strings for string/object columns.
    # pandas 3.0 uses the ``str`` dtype for strings instead of ``object``.
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        non_null = series.dropna()
        if non_null.empty:
            return "text"
        # Datetime detection.
        try:
            converted = pd.to_datetime(non_null, errors="coerce", format="mixed")
            if converted.notna().mean() > 0.9:
                return "datetime"
        except Exception:  # noqa: BLE001
            pass
        # Numeric string detection.
        try:
            numeric = pd.to_numeric(non_null, errors="coerce")
            if numeric.notna().mean() > 0.9:
                return "numeric"
        except Exception:  # noqa: BLE001
            pass
        # Categorical detection: low-cardinality text.
        if non_null.nunique() <= 30:
            return "categorical"
        return "text"
    return "text"


def is_id_column(name: str, series: pd.Series) -> bool:
    """Heuristic: is this column an identifier rather than a measurement?

    Identifier columns (``id``, ``customer_id``, ``uuid``, ...) are noise in
    correlation matrices, scatter plots and histograms, so they are excluded
    from those computations while remaining visible in the overview.
    """
    n = str(name).lower().strip()
    if n in {"id", "index", "key", "uuid", "row", "rownum", "row_number", "record_id"}:
        return True
    if n.endswith("_id") or n.endswith("-id"):
        return True
    if n.startswith("id_") or n.startswith("id-"):
        return True
    if "uuid" in n or "identifier" in n:
        return True
    # Trailing "id"/"Id"/"ID" (e.g. "customerId") — only when high cardinality,
    # so ordinary words like "valid" are not misclassified.
    if re.search(r"[a-z]id$", n):
        nrows = int(len(series))
        if nrows and int(series.nunique(dropna=True)) / nrows >= 0.9:
            return True
    return False


def numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    """Numeric columns that are meaningful features (excludes ID columns)."""
    return [
        str(c)
        for c in df.columns
        if infer_column_type(df[c]) == "numeric" and not is_id_column(str(c), df[c])
    ]


def _safe_json_value(value: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-safe Python types."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.ndarray,)):
        return [_safe_json_value(v) for v in value.tolist()]
    if pd.isna(value):
        return None
    return value


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Build the full metadata/profile payload for a dataset."""
    rows, cols = df.shape
    columns: List[Dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        col_type = infer_column_type(series)
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        unique = int(series.nunique(dropna=True))
        entry: Dict[str, Any] = {
            "name": str(col),
            "type": col_type,
            "dtype": str(series.dtype),
            "non_null": non_null,
            "missing": missing,
            "missing_pct": round(missing / rows * 100, 2) if rows else 0.0,
            "unique": unique,
        }
        if col_type == "numeric":
            numeric = pd.to_numeric(series, errors="coerce")
            entry["min"] = _safe_json_value(numeric.min())
            entry["max"] = _safe_json_value(numeric.max())
            entry["mean"] = _safe_json_value(numeric.mean())
            entry["std"] = _safe_json_value(numeric.std())
        elif col_type in ("categorical", "text", "boolean"):
            # Top values for categorical preview.
            value_counts = series.value_counts(dropna=True).head(10)
            entry["top_values"] = [
                {"value": _safe_json_value(v), "count": int(c)}
                for v, c in value_counts.items()
            ]
        elif col_type == "datetime":
            try:
                dts = pd.to_datetime(series, errors="coerce")
                entry["min"] = _safe_json_value(dts.min())
                entry["max"] = _safe_json_value(dts.max())
            except Exception:  # noqa: BLE001
                pass
        columns.append(entry)

    # Preview (first N rows) — JSON safe.
    preview_df = df.head(10)
    preview_rows: List[Dict[str, Any]] = []
    for _, row in preview_df.iterrows():
        preview_rows.append(
            {str(k): _safe_json_value(v) for k, v in row.items()}
        )

    # Overall quality metrics.
    total_cells = rows * cols
    total_missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    type_counts: Dict[str, int] = {}
    for col in columns:
        type_counts[col["type"]] = type_counts.get(col["type"], 0) + 1

    return {
        "rows": rows,
        "columns": cols,
        "total_cells": total_cells,
        "total_missing": total_missing,
        "missing_pct": round(total_missing / total_cells * 100, 2) if total_cells else 0.0,
        "duplicate_rows": duplicate_rows,
        "column_types": type_counts,
        "column_details": columns,
        "preview": preview_rows,
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
    }


def detect_time_column(df: pd.DataFrame, columns: List[Dict[str, Any]]) -> str | None:
    """Heuristically find the most likely time/date column, if any."""
    candidates = []
    for col in columns:
        name = str(col["name"]).lower()
        if col["type"] == "datetime":
            candidates.append((2, col["name"]))
        elif any(keyword in name for keyword in ("date", "time", "day", "month", "year", "timestamp")):
            candidates.append((1, col["name"]))
    if not candidates:
        return None
    # Prefer a true datetime column, then a date-looking name.
    candidates.sort(key=lambda item: (-item[0], str(item[1])))
    return str(candidates[0][1])
