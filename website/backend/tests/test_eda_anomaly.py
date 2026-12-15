"""Tests for the EDA and anomaly-detection agents."""

from __future__ import annotations

import pandas as pd

from app.agents.anomaly import detect_anomalies
from app.agents.eda import compute_eda


def test_eda_computes_stats(sample_df):
    result = compute_eda(sample_df)
    assert result["numeric_columns"] == ["age", "salary"]
    assert len(result["descriptive_stats"]) == 2
    assert len(result["insights"]) > 0


def test_eda_correlation_matrix(sample_df):
    result = compute_eda(sample_df)
    matrix = result["correlation_matrix"]
    assert matrix["columns"] == ["age", "salary"]
    assert len(matrix["values"]) == 2


def test_eda_handles_no_numeric():
    df = pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})
    result = compute_eda(df)
    assert result["numeric_columns"] == []
    assert result["correlation_matrix"] == {}


def test_anomaly_detects_outlier(sample_df):
    result = detect_anomalies(sample_df)
    assert result["summary"]["total_anomalies"] >= 1
    # The 120 value in "age" should be flagged.
    columns = {a["column"] for a in result["anomalies"]}
    assert "age" in columns
    assert result["method"] == "adaptive"


def test_anomaly_reports_method_explanation(sample_df):
    result = detect_anomalies(sample_df)
    assert result["method_description"]


def test_anomaly_no_numeric_columns():
    df = pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
    result = detect_anomalies(df)
    assert result["summary"]["total_anomalies"] == 0
