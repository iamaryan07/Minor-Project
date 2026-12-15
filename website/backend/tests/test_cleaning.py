"""Tests for the cleaning agent: missing values, duplicates and dtype fixes."""

from __future__ import annotations

import pandas as pd

from app.agents.cleaning import clean_dataset


def test_removes_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2, 3], "b": [10, 10, 20, 30]})
    cleaned, report = clean_dataset(df)
    assert report["duplicates"]["before"] == 1
    assert report["duplicates"]["after"] == 0
    assert len(cleaned) == 3


def test_imputes_missing_numeric():
    df = pd.DataFrame({"a": [1.0, 2.0, None, 4.0]})
    cleaned, report = clean_dataset(df)
    assert cleaned["a"].isna().sum() == 0
    assert report["missing_values"]["before"]["a"] == 1
    assert report["missing_values"]["after"].get("a", 0) == 0


def test_coerces_numeric_strings():
    df = pd.DataFrame({"a": ["1", "2", "3", "4"]})
    cleaned, report = clean_dataset(df)
    assert pd.api.types.is_numeric_dtype(cleaned["a"])
    assert any(op["type"] == "coerce_numeric" for op in report["operations"])


def test_preserves_original_dataframe():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [1.0, None, 3.0]})
    snapshot = df.copy()
    clean_dataset(df)
    # The original frame must not be mutated.
    pd.testing.assert_frame_equal(df, snapshot)


def test_cleaning_reports_operations():
    df = pd.DataFrame(
        {"a": [1, 1, 2, 3], "b": ["x", "x", None, "y"]}
    )
    cleaned, report = clean_dataset(df)
    assert isinstance(report["operations"], list)
    assert report["cleaned_shape"][0] <= report["original_shape"][0]
    assert set(report.keys()) >= {
        "original_shape", "cleaned_shape", "operations",
        "duplicates", "missing_values", "dtype_issues",
    }
