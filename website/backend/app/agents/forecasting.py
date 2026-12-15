"""Forecasting Agent: runs only when the dataset contains suitable time-series
data, and reports honestly when it does not.

The default method is a deterministic linear-trend regression over the ordinal
time axis (implemented with scikit-learn), which is interpretable and stable
for small-to-medium series. A persistence/moving-average fallback is used when
the linear fit fails. Forecasts are clearly labelled as approximate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.core.logging import get_logger
from app.core.serialization import safe_float, to_json_safe
from app.services.profiler import infer_column_type

logger = get_logger(__name__)

MIN_POINTS = 5


def is_forecast_applicable(
    df: pd.DataFrame,
    time_column: Optional[str],
) -> Tuple[bool, str, Optional[str]]:
    """Return ``(applicable, reason, target_column)``."""
    if not time_column or time_column not in df.columns:
        return False, "No suitable time/date column was detected.", None
    numeric_cols = [c for c in df.columns if infer_column_type(df[c]) == "numeric"]
    target = next((c for c in numeric_cols if c != time_column), None)
    if target is None:
        return False, "No numeric target column is available to forecast.", None
    valid = df[[time_column, target]].dropna()
    if len(valid) < MIN_POINTS:
        return (
            False,
            f"Insufficient observations ({len(valid)} < {MIN_POINTS}) for a "
            "reliable forecast.",
            target,
        )
    return True, "A suitable time series was detected.", target


def forecast(
    df: pd.DataFrame,
    time_column: str,
    target_column: str,
    horizon: int = 10,
) -> Dict[str, Any]:
    applicable, reason, _ = is_forecast_applicable(df, time_column)
    if not applicable:
        return {"applicable": False, "reason": reason}

    series = df[[time_column, target_column]].dropna().copy()
    try:
        series[time_column] = pd.to_datetime(series[time_column], errors="coerce")
        is_datetime = series[time_column].notna().all()
        if is_datetime:
            series = series.dropna().sort_values(time_column)
            times = series[time_column].values
            time_labels = [pd.Timestamp(t).isoformat() for t in times]
            x = np.arange(len(times), dtype=float)
        else:
            series = series.sort_values(time_column)
            x = pd.to_numeric(series[time_column], errors="coerce").values.astype(float)
            time_labels = [to_json_safe(v) for v in series[time_column]]
    except Exception:  # noqa: BLE001
        series = series.reset_index(drop=True)
        x = np.arange(len(series), dtype=float)
        time_labels = [to_json_safe(v) for v in series[time_column]]
        is_datetime = False

    y = pd.to_numeric(series[target_column], errors="coerce").values.astype(float)
    mask = ~np.isnan(y)
    x = x[mask]
    y = y[mask]
    time_labels = [time_labels[i] for i in range(len(time_labels)) if mask[i]]

    if len(y) < MIN_POINTS:
        return {
            "applicable": False,
            "reason": "Insufficient complete observations for forecasting.",
        }

    horizon = max(1, min(horizon, len(y)))

    method = "linear_trend"
    metrics: Dict[str, Any] = {}
    limitations: List[str] = [
        "Forecasts are linear-trend approximations and should not be treated as "
        "guaranteed predictions.",
        "The model does not account for seasonality, holidays or external shocks.",
    ]

    try:
        from sklearn.linear_model import LinearRegression

        model = LinearRegression()
        model.fit(x.reshape(-1, 1), y)
        y_pred = model.predict(x.reshape(-1, 1))

        # In-sample metrics.
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            mape = float(np.mean(np.abs((y - y_pred) / np.where(y == 0, np.nan, y))) * 100)
        if not np.isfinite(mape):
            mape = None
        metrics = {"r2": round(r2, 4), "mape": round(mape, 2) if mape is not None else None}

        # Future x values.
        if len(x) >= 2:
            step = float(np.median(np.diff(x)))
        else:
            step = 1.0
        if step <= 0:
            step = 1.0
        future_x = np.arange(x[-1] + step, x[-1] + step * (horizon + 1), step)[:horizon]
        future_y = model.predict(future_x.reshape(-1, 1))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Linear trend forecast failed (%s); using moving average.", exc)
        method = "moving_average"
        window = max(2, min(5, len(y) - 1))
        last = np.mean(y[-window:])
        step = 1.0
        if len(x) >= 2:
            step = float(np.median(np.diff(x))) or 1.0
        future_x = np.arange(x[-1] + step, x[-1] + step * (horizon + 1), step)[:horizon]
        future_y = np.full(len(future_x), last)
        metrics = {}
        limitations.append(
            "The linear-trend fit failed; a moving-average projection was used instead."
        )

    future_labels = _future_labels(
        future_x, time_labels, is_datetime, horizon
    )

    forecast_points = [
        {"t": future_labels[i], "y": round(float(future_y[i]), 4)}
        for i in range(horizon)
    ]

    # Historical (downsampled for the chart).
    hist = [{"t": time_labels[i], "y": round(float(y[i]), 4)} for i in range(len(y))]
    if len(hist) > 800:
        idx = np.linspace(0, len(hist) - 1, 800, dtype=int)
        hist = [hist[i] for i in idx]

    return {
        "applicable": True,
        "reason": reason,
        "time_column": str(time_column),
        "target_column": str(target_column),
        "method": method,
        "horizon": horizon,
        "historical": hist,
        "forecast": forecast_points,
        "metrics": metrics,
        "limitations": limitations,
    }


def _future_labels(
    future_x: np.ndarray,
    time_labels: List[str],
    is_datetime: bool,
    horizon: int,
) -> List[str]:
    if not is_datetime:
        # Numeric time axis: round ordinals and offset from the last value.
        labels: List[str] = []
        for i, fx in enumerate(future_x):
            try:
                last = float(time_labels[-1])
            except (ValueError, TypeError, IndexError):
                labels.append(str(round(float(fx), 2)))
                continue
            step = float(future_x[1] - future_x[0]) if len(future_x) > 1 else 1.0
            labels.append(to_json_safe(round(last + step * (i + 1), 4)))
        return labels

    # Datetime axis: infer the median time step from the last two labels.
    try:
        last_dt = pd.Timestamp(time_labels[-1])
        if len(time_labels) >= 2:
            step = pd.Timestamp(time_labels[-1]) - pd.Timestamp(time_labels[-2])
        else:
            step = pd.Timedelta(days=1)
        return [(last_dt + step * (i + 1)).isoformat() for i in range(horizon)]
    except Exception:  # noqa: BLE001
        return [str(i) for i in range(horizon)]
