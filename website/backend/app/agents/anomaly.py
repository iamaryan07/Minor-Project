"""Anomaly Detection Agent: identifies outliers and explains the method.

The agent chooses a method per numeric column:
  * IQR (Tukey's fences, 1.5x) — the robust default, safe for skewed data.
  * z-score (threshold 3) — used only for near-normal columns (|skew| < 0.5).

An optional multivariate Isolation Forest pass complements the univariate
detection when scikit-learn is available and the data is large enough.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.core.logging import get_logger
from app.core.serialization import safe_float, to_json_safe
from app.services.profiler import infer_column_type

logger = get_logger(__name__)

MAX_REPORTED_ANOMALIES = 200


def detect_anomalies(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols = [c for c in df.columns if infer_column_type(df[c]) == "numeric"]
    anomalies: List[Dict[str, Any]] = []
    per_column: Dict[str, Any] = {}
    methods_used: Dict[str, int] = {"iqr": 0, "zscore": 0}

    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        clean = series.dropna()
        if clean.empty:
            continue
        skew = float(clean.skew())
        n = int(clean.size)

        # Method selection with justification.
        if n >= 30 and abs(skew) < 0.5:
            method = "zscore"
            threshold = 3.0
            mean = clean.mean()
            std = clean.std()
            if std == 0:
                continue  # constant column
            scores = (series - mean) / std
            flags = scores.abs() > threshold
            reason = (
                f"'{col}' is near-normal (|skew|={abs(skew):.2f} < 0.5), so a "
                f"z-score threshold of {threshold} was used."
            )
        else:
            method = "iqr"
            q1 = clean.quantile(0.25)
            q3 = clean.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue  # constant column
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            flags = (series < lower) | (series > upper)
            reason = (
                f"'{col}' is skewed or small (|skew|={abs(skew):.2f}, n={n}), so "
                "Tukey's IQR rule (1.5x) was used as a robust threshold."
            )

        methods_used[method] += 1
        col_anomalies = []
        for idx in series[flags].index:
            value = safe_float(series.loc[idx])
            if value is None:
                continue
            if method == "iqr":
                col_anomalies.append(
                    {
                        "column": str(col),
                        "index": int(idx),
                        "value": value,
                        "lower_bound": safe_float(lower),
                        "upper_bound": safe_float(upper),
                        "score": None,
                        "reason": "Outside the IQR bounds.",
                    }
                )
            else:
                col_anomalies.append(
                    {
                        "column": str(col),
                        "index": int(idx),
                        "value": value,
                        "score": safe_float(scores.loc[idx]),
                        "lower_bound": None,
                        "upper_bound": None,
                        "reason": "|z-score| exceeds 3.",
                    }
                )

        per_column[str(col)] = {
            "method": method,
            "count": len(col_anomalies),
            "reason": reason,
        }
        anomalies.extend(col_anomalies)

    # Optional multivariate pass with Isolation Forest.
    isolation_forest: Dict[str, Any] = {}
    if len(numeric_cols) >= 2 and len(df) >= 50:
        try:
            from sklearn.ensemble import IsolationForest

            matrix = df[numeric_cols].apply(pd.to_numeric, errors="coerce").dropna()
            if len(matrix) >= 50:
                model = IsolationForest(
                    n_estimators=100,
                    contamination=0.05,
                    random_state=42,
                )
                labels = model.fit_predict(matrix.values)
                n_outliers = int((labels == -1).sum())
                isolation_forest = {
                    "applied": True,
                    "method": "isolation_forest",
                    "n_outliers": n_outliers,
                    "contamination": 0.05,
                    "description": (
                        "A multivariate Isolation Forest (5% contamination) was "
                        "also run to flag records that are anomalous across all "
                        "numeric dimensions simultaneously."
                    ),
                }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Isolation Forest failed: %s", exc)
            isolation_forest = {
                "applied": False,
                "method": "isolation_forest",
                "reason": str(exc),
            }

    total = len(anomalies)
    return {
        "method": "adaptive",
        "method_description": (
            "Univariate outliers were detected per column using an adaptive "
            "rule: z-score (|z| > 3) for near-normal columns and Tukey's IQR "
            "(1.5x) for skewed or small columns. "
            + (
                "A multivariate Isolation Forest pass was also applied."
                if isolation_forest.get("applied")
                else "No multivariate pass was applied."
            )
        ),
        "methods_used": methods_used,
        "anomalies": anomalies[:MAX_REPORTED_ANOMALIES],
        "summary": {
            "total_anomalies": total,
            "reported": min(total, MAX_REPORTED_ANOMALIES),
            "per_column": per_column,
            "rows_analyzed": int(len(df)),
        },
        "isolation_forest": isolation_forest,
    }
