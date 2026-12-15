"""JSON-safe serialization helpers shared across the backend."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def to_json_safe(value: Any) -> Any:
    """Convert numpy/pandas/timestamp/NaN values into plain JSON-safe types."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.datetime64, pd.Timestamp)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (np.ndarray,)):
        return [to_json_safe(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, pd.Series):
        return [to_json_safe(v) for v in value.tolist()]
    if hasattr(value, "item"):  # catch remaining numpy scalars
        try:
            return to_json_safe(value.item())
        except Exception:  # noqa: BLE001
            pass
    try:
        if pd.isna(value):
            return None
    except Exception:  # noqa: BLE001
        pass
    return value


def safe_float(value: Any) -> float | None:
    """Return a finite float or None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f
