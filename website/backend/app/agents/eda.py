"""EDA Agent: descriptive statistics, distributions, correlations and
data-driven insights computed from the actual (cleaned) dataset values."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.core.serialization import safe_float, to_json_safe
from app.services.profiler import infer_column_type, numeric_feature_columns


def _column_summary(series: pd.Series, col_type: str) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "name": str(series.name),
        "type": col_type,
        "count": int(series.notna().sum()),
        "missing": int(series.isna().sum()),
        "unique": int(series.nunique(dropna=True)),
    }
    if col_type == "numeric":
        numeric = pd.to_numeric(series, errors="coerce")
        summary.update(
            {
                "min": safe_float(numeric.min()),
                "max": safe_float(numeric.max()),
                "mean": safe_float(numeric.mean()),
                "median": safe_float(numeric.median()),
                "std": safe_float(numeric.std()),
                "q25": safe_float(numeric.quantile(0.25)),
                "q75": safe_float(numeric.quantile(0.75)),
                "skew": safe_float(numeric.skew()),
                "kurtosis": safe_float(numeric.kurtosis()),
            }
        )
    elif col_type in ("categorical", "boolean", "text"):
        counts = series.value_counts(dropna=True).head(10)
        summary["top_values"] = [
            {"value": to_json_safe(v), "count": int(c)} for v, c in counts.items()
        ]
    elif col_type == "datetime":
        try:
            dts = pd.to_datetime(series, errors="coerce")
            summary["min"] = to_json_safe(dts.min())
            summary["max"] = to_json_safe(dts.max())
        except Exception:  # noqa: BLE001
            pass
    return summary


def compute_eda(df: pd.DataFrame) -> Dict[str, Any]:
    # Numeric *feature* columns only — identifier columns are excluded because
    # their statistics and correlations carry no analytical meaning.
    numeric_cols = numeric_feature_columns(df)
    categorical_cols = [
        str(c)
        for c in df.columns
        if infer_column_type(df[c]) in ("categorical", "boolean")
    ]
    datetime_cols = [
        str(c)
        for c in df.columns
        if infer_column_type(df[c]) == "datetime"
    ]

    distributions = [
        _column_summary(df[c], "numeric") for c in numeric_cols
    ]

    # Correlations.
    correlations: List[Dict[str, Any]] = []
    correlation_matrix: Dict[str, Any] = {}
    if len(numeric_cols) >= 2:
        numeric_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        corr = numeric_df.corr(numeric_only=True)
        correlation_matrix = {
            "columns": numeric_cols,
            "values": [
                [to_json_safe(corr.loc[a, b]) for b in numeric_cols]
                for a in numeric_cols
            ],
        }
        seen = set()
        for a in numeric_cols:
            for b in numeric_cols:
                if a >= b:
                    continue
                value = safe_float(corr.loc[a, b])
                if value is not None and abs(value) >= 0.5:
                    correlations.append(
                        {
                            "x": a,
                            "y": b,
                            "correlation": round(value, 4),
                            "strength": _corr_strength(value),
                        }
                    )
                    seen.add((a, b))
        correlations.sort(key=lambda item: abs(item["correlation"]), reverse=True)

    insights = _generate_insights(
        df, numeric_cols, categorical_cols, datetime_cols, distributions, correlations
    )

    return {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "descriptive_stats": distributions,
        "correlations": correlations[:20],
        "correlation_matrix": correlation_matrix,
        "insights": insights,
    }


def _corr_strength(value: float) -> str:
    value = abs(value)
    if value >= 0.8:
        return "very strong"
    if value >= 0.6:
        return "strong"
    return "moderate"


def _generate_insights(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    datetime_cols: List[str],
    distributions: List[Dict[str, Any]],
    correlations: List[Dict[str, Any]],
) -> List[str]:
    insights: List[str] = []
    rows, cols = df.shape
    insights.append(
        f"The dataset contains {rows} rows and {cols} columns after cleaning."
    )

    if correlations:
        top = correlations[0]
        insights.append(
            f"The strongest correlation is between '{top['x']}' and '{top['y']}' "
            f"(r = {top['correlation']}, {top['strength']})."
        )

    for dist in distributions:
        skew = dist.get("skew")
        if skew is not None and abs(skew) > 1.0:
            direction = "right" if skew > 0 else "left"
            insights.append(
                f"'{dist['name']}' is {direction}-skewed (skew = {round(skew, 2)}), "
                "which suggests possible outliers or a non-normal distribution."
            )

    # Coefficient of variation for spread.
    for dist in distributions:
        mean = dist.get("mean")
        std = dist.get("std")
        if mean and std and mean != 0:
            cv = abs(std / mean)
            if cv > 1.5:
                insights.append(
                    f"'{dist['name']}' has high relative variability "
                    f"(coefficient of variation = {round(cv, 2)})."
                )
            break

    if categorical_cols:
        col = categorical_cols[0]
        top = df[col].value_counts(dropna=True)
        if not top.empty:
            value, count = top.index[0], int(top.iloc[0])
            pct = round(count / rows * 100, 1)
            insights.append(
                f"The most common value of '{col}' is {to_json_safe(value)!r} "
                f"({count} rows, {pct}%)."
            )

    if datetime_cols:
        col = datetime_cols[0]
        dts = pd.to_datetime(df[col], errors="coerce")
        insights.append(
            f"'{col}' spans {to_json_safe(dts.min())} to {to_json_safe(dts.max())}."
        )

    return insights
