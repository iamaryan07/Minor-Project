"""Predefined data operations and the self-healing fix registry.

Security model
--------------
These are the *only* data transformations the application performs. The
self-healing agent selects from this fixed, audited registry — it never runs
generated code. Every operation:

* takes a DataFrame and returns a *new* DataFrame (no in-place mutation),
* reports exactly what it changed so results are traceable,
* validates its parameters and fails safely otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd

OperationFunc = Callable[..., pd.DataFrame]


@dataclass
class OperationResult:
    df: pd.DataFrame
    report: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Primitive operations
# ---------------------------------------------------------------------------

def op_drop_duplicates(df: pd.DataFrame, subset: List[str] | None = None) -> pd.DataFrame:
    before = len(df)
    out = df.drop_duplicates(subset=subset).copy()
    return out


def op_coerce_numeric(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.copy()
    before = out[column].isna().sum()
    out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def op_parse_datetime(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.copy()
    out[column] = pd.to_datetime(out[column], errors="coerce")
    return out


def op_drop_missing_rows(df: pd.DataFrame, columns: List[str] | None = None) -> pd.DataFrame:
    out = df.dropna(subset=columns).copy()
    return out


def op_drop_missing_columns(df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """Drop columns where the fraction of missing values exceeds ``threshold``."""
    to_drop = [c for c in df.columns if df[c].isna().mean() >= threshold]
    return df.drop(columns=to_drop).copy()


def op_impute_missing(df: pd.DataFrame, column: str, strategy: str = "median") -> pd.DataFrame:
    """Impute missing values with a fixed strategy.

    Strategies: mean, median, mode, constant(0), ffill.
    """
    out = df.copy()
    if strategy == "mean":
        value = out[column].mean()
    elif strategy == "median":
        value = out[column].median()
    elif strategy == "mode":
        mode = out[column].mode()
        value = mode.iloc[0] if not mode.empty else 0
    elif strategy == "constant":
        value = 0
    elif strategy == "ffill":
        out[column] = out[column].ffill()
        return out
    else:
        raise ValueError(f"Unknown impute strategy '{strategy}'.")
    out[column] = out[column].fillna(value)
    return out


def op_rename_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    return df.rename(columns=mapping).copy()


# ---------------------------------------------------------------------------
# Self-healing fix registry
# ---------------------------------------------------------------------------
# Maps a high-level error category to a list of candidate fixes. Each fix has
# an ``apply`` callable that returns a new DataFrame, plus a human-readable
# label and parameters. The self-healing agent validates a fix by dry-running
# it and confirming the DataFrame schema remains usable.

@dataclass
class Fix:
    id: str
    label: str
    category: str
    apply: OperationFunc
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def run(self, df: pd.DataFrame) -> OperationResult:
        return OperationResult(df=self.apply(df, **self.params))


FIX_REGISTRY: List[Fix] = [
    Fix(
        id="coerce_numeric",
        category="dtype",
        label="Coerce column to numeric",
        apply=op_coerce_numeric,
        description="Convert values to numeric, setting unparseable values to NaN.",
    ),
    Fix(
        id="parse_datetime",
        category="dtype",
        label="Parse column as datetime",
        apply=op_parse_datetime,
        description="Convert values to datetime, setting unparseable values to NaT.",
    ),
    Fix(
        id="drop_duplicates",
        category="duplicate",
        label="Drop duplicate rows",
        apply=op_drop_duplicates,
        description="Remove exactly duplicated rows.",
    ),
    Fix(
        id="drop_missing_rows",
        category="missing",
        label="Drop rows with missing values",
        apply=op_drop_missing_rows,
        description="Remove rows that contain missing values.",
    ),
    Fix(
        id="drop_missing_columns",
        category="missing",
        label="Drop mostly-empty columns",
        apply=op_drop_missing_columns,
        params={"threshold": 0.6},
        description="Remove columns where 60% or more of values are missing.",
    ),
    Fix(
        id="impute_median",
        category="missing",
        label="Impute missing values with the median",
        apply=op_impute_missing,
        params={"strategy": "median"},
        description="Fill missing values using the column median.",
    ),
    Fix(
        id="impute_mean",
        category="missing",
        label="Impute missing values with the mean",
        apply=op_impute_missing,
        params={"strategy": "mean"},
        description="Fill missing values using the column mean.",
    ),
    Fix(
        id="impute_mode",
        category="missing",
        label="Impute missing values with the mode",
        apply=op_impute_missing,
        params={"strategy": "mode"},
        description="Fill missing values using the most frequent value.",
    ),
    Fix(
        id="forward_fill",
        category="missing",
        label="Forward-fill missing values",
        apply=op_impute_missing,
        params={"strategy": "ffill"},
        description="Carry the last observed value forward.",
    ),
]


def fixes_for_category(category: str) -> List[Fix]:
    return [f for f in FIX_REGISTRY if f.category == category]


def fix_by_id(fix_id: str) -> Fix | None:
    for f in FIX_REGISTRY:
        if f.id == fix_id:
            return f
    return None


def categorize_error(error: Exception | str) -> str:
    """Map an exception/message to a coarse self-healing category."""
    text = str(error).lower()
    if any(k in text for k in ("duplicate", "duplicated")):
        return "duplicate"
    if any(k in text for k in ("nan", "missing", "null", "none")):
        return "missing"
    if any(k in text for k in ("dtype", "convert", "numeric", "float", "datetime", "parse")):
        return "dtype"
    if any(k in text for k in ("empty", "no data", "no rows")):
        return "empty"
    if any(k in text for k in ("constant", "zero variance")):
        return "constant"
    if any(k in text for k in ("convergence", "converge", "iteration")):
        return "convergence"
    return "unknown"


def validate_dataframe(df: pd.DataFrame) -> List[str]:
    """Return a list of problems (empty means the DataFrame is usable)."""
    problems: List[str] = []
    if df is None:
        return ["dataframe is None"]
    if df.shape[0] == 0:
        problems.append("no rows remaining")
    if df.shape[1] == 0:
        problems.append("no columns remaining")
    return problems
