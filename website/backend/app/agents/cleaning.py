"""Cleaning Agent: identifies and fixes missing values, duplicates and
data-type issues while always preserving the original dataset.

The original file is never modified; the agent returns a *new* cleaned
DataFrame plus a detailed, traceable report of every operation it applied.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

from app.services.profiler import infer_column_type


def _coerce_column(df: pd.DataFrame, column: str, target: str) -> Tuple[pd.DataFrame, int, bool]:
    """Coerce a column to numeric/datetime, returning the new frame, the number
    of values that failed to convert, and whether anything changed."""
    out = df.copy()
    before = out[column].copy()
    if target == "numeric":
        converted = pd.to_numeric(out[column], errors="coerce")
    elif target == "datetime":
        converted = pd.to_datetime(out[column], errors="coerce")
    else:
        return out, 0, False

    failed = int(converted.isna().sum() - before.isna().sum())
    failed = max(0, failed)
    out[column] = converted
    changed = not before.equals(converted)
    return out, failed, changed


def clean_dataset(df: pd.DataFrame, profile: Dict[str, Any] | None = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean a DataFrame and return ``(cleaned_df, report)``.

    The input DataFrame is never mutated — cleaning operates on a copy.
    """
    df = df.copy()
    original_shape = list(df.shape)
    operations: List[Dict[str, Any]] = []
    dtype_issues: List[Dict[str, Any]] = []

    # 1) Duplicates.
    dup_before = int(df.duplicated().sum())
    if dup_before:
        df = df.drop_duplicates().copy()
        dup_after = int(df.duplicated().sum())
        operations.append(
            {
                "type": "drop_duplicates",
                "description": "Removed duplicated rows.",
                "rows_removed": dup_before - dup_after,
                "count": dup_before - dup_after,
            }
        )
    else:
        dup_after = dup_before

    # 2) Data-type fixes for string/object columns that look numeric or date.
    for column in df.columns:
        series = df[column]
        inferred = infer_column_type(series)
        if inferred == "numeric" and not pd.api.types.is_numeric_dtype(series):
            df, failed, changed = _coerce_column(df, str(column), "numeric")
            if changed:
                dtype_issues.append(
                    {
                        "column": str(column),
                        "original_dtype": str(series.dtype),
                        "target_type": "numeric",
                        "failed": failed,
                    }
                )
                operations.append(
                    {
                        "type": "coerce_numeric",
                        "description": f"Coerced '{column}' to numeric.",
                        "column": str(column),
                        "count": failed,
                    }
                )
        elif inferred == "datetime" and not pd.api.types.is_datetime64_any_dtype(series):
            df, failed, changed = _coerce_column(df, str(column), "datetime")
            if changed:
                dtype_issues.append(
                    {
                        "column": str(column),
                        "original_dtype": str(series.dtype),
                        "target_type": "datetime",
                        "failed": failed,
                    }
                )
                operations.append(
                    {
                        "type": "parse_datetime",
                        "description": f"Parsed '{column}' as datetime.",
                        "column": str(column),
                        "count": failed,
                    }
                )

    # 3) Missing-value imputation.
    missing_before: Dict[str, int] = {
        str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()
    }
    for column in df.columns:
        if df[column].isna().sum() == 0:
            continue
        col_type = infer_column_type(df[column])
        if col_type == "numeric":
            strategy = "median"
            value = df[column].median()
        elif col_type == "datetime":
            strategy = "ffill"
            value = None
        else:
            strategy = "mode"
            mode = df[column].mode()
            value = mode.iloc[0] if not mode.empty else "missing"

        before = int(df[column].isna().sum())
        if strategy == "ffill":
            df[column] = df[column].ffill()
        else:
            df[column] = df[column].fillna(value)
        after = int(df[column].isna().sum())
        operations.append(
            {
                "type": f"impute_{strategy}",
                "description": (
                    f"Imputed missing values in '{column}' using {strategy}."
                ),
                "column": str(column),
                "strategy": strategy,
                "count": before - after,
            }
        )

    missing_after: Dict[str, int] = {
        str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()
    }

    report: Dict[str, Any] = {
        "original_shape": original_shape,
        "cleaned_shape": list(df.shape),
        "operations": operations,
        "duplicates": {"before": dup_before, "after": dup_after},
        "missing_values": {"before": missing_before, "after": missing_after},
        "dtype_issues": dtype_issues,
        "columns": [str(c) for c in df.columns],
    }
    return df, report
