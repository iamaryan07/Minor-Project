"""Visualization Agent: produces interactive chart specs from actual dataset
values. The frontend renders these specs with Plotly.

To keep payloads small for large datasets, numeric distributions are binned
server-side and scatter/line series are downsampled deterministically.

Every chart is validated before it is returned so downstream consumers (the
frontend and the PDF report) never receive an empty or unrenderable chart.
Identifier columns (``id``, ``customer_id``, ...) and constant columns are
excluded from histograms, scatter plots and correlation matrices because they
carry no analytical signal.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from app.core.serialization import to_json_safe
from app.services.profiler import infer_column_type, is_id_column, numeric_feature_columns

MAX_HISTOGRAMS = 4
MAX_BAR_CHARTS = 3
MAX_SCATTER_POINTS = 500
MAX_LINE_POINTS = 800
MAX_TOTAL_CHARTS = 10


def is_valid_chart(chart: Dict[str, Any]) -> bool:
    """Return True if the chart contains usable, renderable data."""
    ctype = chart.get("type")
    data = chart.get("data") or {}

    if ctype in ("histogram", "bar"):
        x = data.get("x") or []
        y = data.get("y") or []
        if len(x) == 0 or len(x) != len(y):
            return False
        # A histogram/bar chart is only useful if at least one bar has a count.
        return any(float(v) != 0 for v in y)

    if ctype in ("scatter", "line"):
        x = data.get("x") or []
        y = data.get("y") or []
        return len(x) > 0 and len(x) == len(y) and len(y) >= 2

    if ctype == "heatmap":
        values = data.get("values") or []
        columns = data.get("columns") or []
        return len(columns) >= 2 and len(values) == len(columns)

    return False


def _downsample(x: Sequence, y: Sequence, max_points: int):
    x = list(x)
    y = list(y)
    if len(x) <= max_points:
        return x, y
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [x[i] for i in idx], [y[i] for i in idx]


def _histogram(series: pd.Series, name: str) -> Dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if values.empty or values.nunique() <= 1:
        return {}
    counts, edges = np.histogram(values, bins="auto")
    if len(counts) == 0 or int(counts.sum()) == 0:
        return {}
    centers = (edges[:-1] + edges[1:]) / 2.0
    return {
        "x": [round(float(c), 4) for c in centers],
        "y": [int(c) for c in counts],
        "edges": [round(float(e), 4) for e in edges],
        "n": int(len(values)),
    }


def build_charts(
    df: pd.DataFrame,
    time_column: str | None = None,
    correlation_matrix: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    charts: List[Dict[str, Any]] = []

    # Numeric *feature* columns (identifier columns excluded).
    numeric_cols = numeric_feature_columns(df)
    categorical_cols = [
        c for c in df.columns if infer_column_type(df[c]) in ("categorical", "boolean")
    ]
    datetime_cols = [c for c in df.columns if infer_column_type(df[c]) == "datetime"]

    # 1) Histograms for numeric feature columns.
    for col in numeric_cols[:MAX_HISTOGRAMS]:
        data = _histogram(df[col], str(col))
        if not data:
            continue
        chart = {
            "id": f"hist_{col}",
            "type": "histogram",
            "title": f"Distribution of {col}",
            "description": f"Binned distribution of the numeric column '{col}'.",
            "x_label": str(col),
            "y_label": "Count",
            "data": data,
        }
        if is_valid_chart(chart):
            charts.append(chart)

    # 2) Bar charts for categorical columns.
    for col in categorical_cols[:MAX_BAR_CHARTS]:
        counts = df[col].value_counts(dropna=True).head(10)
        if counts.empty:
            continue
        chart = {
            "id": f"bar_{col}",
            "type": "bar",
            "title": f"Top values of {col}",
            "description": f"Most frequent values of '{col}'.",
            "x_label": str(col),
            "y_label": "Count",
            "data": {
                "x": [to_json_safe(v) for v in counts.index],
                "y": [int(c) for c in counts.values],
            },
        }
        if is_valid_chart(chart):
            charts.append(chart)

    # 3) Scatter for the most correlated numeric *feature* pair.
    if len(numeric_cols) >= 2:
        pair = _pick_scatter_pair(numeric_cols, correlation_matrix)
        if pair:
            a, b = pair
            x = pd.to_numeric(df[a], errors="coerce")
            y = pd.to_numeric(df[b], errors="coerce")
            mask = x.notna() & y.notna()
            xs, ys = _downsample(x[mask].tolist(), y[mask].tolist(), MAX_SCATTER_POINTS)
            chart = {
                "id": f"scatter_{a}_{b}",
                "type": "scatter",
                "title": f"{a} vs {b}",
                "description": f"Relationship between '{a}' and '{b}'.",
                "x_label": str(a),
                "y_label": str(b),
                "data": {"x": [to_json_safe(v) for v in xs], "y": [to_json_safe(v) for v in ys]},
            }
            if is_valid_chart(chart):
                charts.append(chart)

    # 4) Line chart for time series.
    time_col = time_column or (datetime_cols[0] if datetime_cols else None)
    if time_col and numeric_cols:
        target = numeric_cols[0]
        series = df[[time_col, target]].dropna().copy()
        if not series.empty:
            try:
                series[time_col] = pd.to_datetime(series[time_col], errors="coerce")
                series = series.dropna().sort_values(time_col)
                x = [to_json_safe(v) for v in series[time_col]]
                y = [to_json_safe(v) for v in series[target]]
                x, y = _downsample(x, y, MAX_LINE_POINTS)
                chart = {
                    "id": f"line_{target}_over_time",
                    "type": "line",
                    "title": f"{target} over time",
                    "description": f"Time series of '{target}' over '{time_col}'.",
                    "x_label": str(time_col),
                    "y_label": str(target),
                    "data": {"x": x, "y": y},
                }
                if is_valid_chart(chart):
                    charts.append(chart)
            except Exception:  # noqa: BLE001
                pass

    # 5) Correlation heatmap (already excludes ID columns via EDA).
    if correlation_matrix and correlation_matrix.get("columns"):
        chart = {
            "id": "correlation_heatmap",
            "type": "heatmap",
            "title": "Correlation matrix",
            "description": "Pairwise Pearson correlation of numeric feature columns.",
            "data": correlation_matrix,
        }
        if is_valid_chart(chart):
            charts.append(chart)

    # Cap the total number of charts.
    return charts[:MAX_TOTAL_CHARTS]


def _pick_scatter_pair(
    numeric_cols: List[str],
    correlation_matrix: Dict[str, Any] | None,
):
    if correlation_matrix and correlation_matrix.get("columns"):
        cols = correlation_matrix["columns"]
        values = correlation_matrix.get("values", [])
        if cols and values and len(cols) >= 2:
            best = None
            best_abs = -1.0
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    try:
                        v = abs(float(values[i][j]))
                    except Exception:  # noqa: BLE001
                        continue
                    if v > best_abs:
                        best_abs = v
                        best = (cols[i], cols[j])
            if best:
                return best
    if len(numeric_cols) >= 2:
        return (numeric_cols[0], numeric_cols[1])
    return None
