"""Tests for report generation and forecasting."""

from __future__ import annotations

import pandas as pd
import pytest

from app.agents.forecasting import forecast, is_forecast_applicable
from app.reports.generator import generate_report


def test_report_generation(settings, sample_df):
    findings = {
        "cleaning": {"operations": [], "original_shape": [12, 4], "cleaned_shape": [12, 4]},
        "eda": {"insights": ["Insight one", "Insight two"], "correlations": []},
        "charts": [],
        "anomaly": {"method_description": "None", "anomalies": [], "summary": {"total_anomalies": 0}},
        "forecast": {"applicable": False, "reason": "no time series"},
        "limitations": ["Automated findings are descriptive."],
    }
    profile = {
        "rows": 12,
        "columns": 4,
        "total_missing": 0,
        "duplicate_rows": 0,
    }
    info = generate_report(settings, "test-dataset", "Test objective", profile, findings)
    assert info["generated"] is True
    assert any(f["name"] == "report.pdf" for f in info["files"])
    assert any(f["name"] == "summary.csv" for f in info["files"])


def test_report_pdf_exists_on_disk(settings, sample_df):
    findings = {
        "cleaning": {"operations": [], "original_shape": [12, 4], "cleaned_shape": [12, 4]},
        "eda": {"insights": ["a", "b"], "correlations": []},
        "charts": [],
        "anomaly": {"method_description": "", "anomalies": [], "summary": {"total_anomalies": 0}},
        "forecast": {"applicable": False, "reason": ""},
        "limitations": [],
    }
    info = generate_report(settings, "test-dataset-2", "obj", {}, findings)
    pdf_path = settings.reports_path / info["files"][0]["path"]
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")


def test_forecast_applicable(timeseries_df):
    applicable, reason, target = is_forecast_applicable(timeseries_df, "date")
    assert applicable is True
    assert target == "sales"


def test_forecast_produces_points(timeseries_df):
    result = forecast(timeseries_df, "date", "sales", horizon=5)
    assert result["applicable"] is True
    assert len(result["forecast"]) == 5
    assert result["historical"]
    assert "method" in result


def test_forecast_not_applicable_no_time():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    applicable, _, _ = is_forecast_applicable(df, None)
    assert applicable is False


def test_forecast_insufficient_points():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "v": [1, 2]})
    applicable, _, _ = is_forecast_applicable(df, "date")
    assert applicable is False
