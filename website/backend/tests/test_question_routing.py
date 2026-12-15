"""Tests for question-aware routing, direct answers, chart validation and
question-aware report section planning."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from app.agents.question import (
    classify_question,
    compute_direct_answer,
    extract_target_columns,
)
from app.agents.visualization import build_charts, is_valid_chart
from app.reports.generator import plan_sections
from app.services import dataset_store
from app.services.loader import load_dataframe
from app.services.profiler import profile_dataset


def _customers_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "age": [25, 30, 35, 40, 45, 50, 55, 60],
            "spend": [120.0, 200.0, 150.0, None, 300.0, 250.0, 175.0, 225.0],
            "segment": ["A", "B", "A", "B", "A", "B", "A", "B"],
        }
    )


def _create_dataset(settings, df: pd.DataFrame, name: str = "customers.csv") -> str:
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    df.to_csv(path, index=False)
    loaded, info = load_dataframe(Path(path), name)
    profile = profile_dataset(loaded)
    meta = dataset_store.create_dataset(settings, Path(path), name, profile, info)
    return meta["dataset_id"]


# --- Classification ---------------------------------------------------------


@pytest.mark.parametrize(
    "question,expected",
    [
        ("How many customers are in the dataset?", "row_count"),
        ("How many rows are there?", "row_count"),
        ("What is the row count?", "row_count"),
        ("What columns are in the dataset?", "column_info"),
        ("List the fields", "column_info"),
        ("Are there any missing values?", "missing_values"),
        ("How many nulls are there?", "missing_values"),
        ("What is the average spend?", "descriptive_stats"),
        ("What is the mean age?", "descriptive_stats"),
        ("Compare spend and age", "comparison"),
        ("Show me a chart of spend", "visualization"),
        ("Plot a histogram of age", "visualization"),
        ("Are there any outliers?", "anomalies"),
        ("Forecast sales", "forecasting"),
        ("Predict future values", "forecasting"),
        ("", "full_analysis"),
        ("analyze", "full_analysis"),
        ("run full analysis", "full_analysis"),
        ("Run a comprehensive analysis of the dataset", "full_analysis"),
        ("Generate a comprehensive customer analytics report with charts and findings.", "full_analysis"),
        ("full analysis", "full_analysis"),
        ("complete analytics", "full_analysis"),
        ("all findings", "full_analysis"),
        ("generate a report", "full_analysis"),
        ("Demonstrate recovery from a simulated analysis error and show the recovery log.", "self_healing_demo"),
        ("show me the self-healing recovery log", "self_healing_demo"),
    ],
)
def test_classify_question(question, expected):
    assert classify_question(question)["category"] == expected


def test_extract_target_columns_word_boundary():
    df = _customers_df()
    # "age" must not match inside "average".
    assert extract_target_columns("What is the average spend?", df) == ["spend"]
    assert extract_target_columns("What is the average age?", df) == ["age"]
    assert extract_target_columns("Compare spend and age", df) == ["spend", "age"]


# --- Direct answers ---------------------------------------------------------


def test_row_count_direct_answer():
    df = _customers_df()
    answer = compute_direct_answer("row_count", df, "How many customers are in the dataset?")
    assert answer["values"]["rows"] == 8
    assert answer["values"]["columns"] == 4
    # Clarifies rows != customers and distinguishes unique IDs.
    assert "only if each row represents exactly one customer" in answer["clarification"]
    assert "customer_id" in answer["clarification"]
    assert answer["values"]["unique_identifiers"]["customer_id"] == 8


def test_row_count_distinguishes_unique_ids():
    # 8 rows but only 4 unique customer ids (each id appears twice).
    df = _customers_df()
    df["customer_id"] = [1, 1, 2, 2, 3, 3, 4, 4]
    answer = compute_direct_answer("row_count", df, "How many customers?")
    assert answer["values"]["rows"] == 8
    assert answer["values"]["unique_identifiers"]["customer_id"] == 4


def test_missing_values_direct_answer():
    df = _customers_df()
    answer = compute_direct_answer("missing_values", df, "How many missing values?")
    assert answer["values"]["total_missing"] == 1
    assert answer["values"]["per_column"]["spend"] == 1


def test_descriptive_direct_answer_targets_single_column():
    df = _customers_df()
    answer = compute_direct_answer("descriptive_stats", df, "What is the average spend?")
    stats = answer["values"]["statistics"]
    assert [s["column"] for s in stats] == ["spend"]


# --- Pipeline routing (irrelevant agents skipped) ---------------------------


def test_simple_question_runs_no_agents(settings):
    from app.analysis.pipeline import run_analysis
    from app.services import job_store

    df = _customers_df()
    dataset_id = _create_dataset(settings, df)

    result = run_analysis(settings, dataset_id, "How many customers are in the dataset?")

    assert result["mode"] == "direct"
    assert result["answer"]["values"]["rows"] == 8
    # No full-analysis artifacts were produced.
    for key in ("cleaning", "eda", "charts", "anomaly", "forecast", "report", "plan"):
        assert key not in result

    # Only the planning/answer step was recorded — no agents ran.
    job = job_store.get_job(settings, result["job_id"])
    assert set(job["steps"].keys()) == {"planning"}


def test_visualization_question_skips_unrelated_agents(settings):
    from app.analysis.pipeline import run_analysis
    from app.services import job_store

    df = _customers_df()
    dataset_id = _create_dataset(settings, df)

    result = run_analysis(settings, dataset_id, "Show me a chart of spend")

    assert result["mode"] == "full"
    assert result["charts"]  # charts produced
    # Unrelated agents were not run.
    assert result["cleaning"] is None
    assert result["anomaly"] is None
    assert result["forecast"] is None

    job = job_store.get_job(settings, result["job_id"])
    assert "cleaning" not in job["steps"]
    assert "anomaly" not in job["steps"]
    assert "forecasting" not in job["steps"]


def test_full_analysis_runs_all_agents(settings):
    from app.analysis.pipeline import run_analysis

    df = _customers_df()
    dataset_id = _create_dataset(settings, df)

    result = run_analysis(settings, dataset_id, "")

    assert result["mode"] == "full"
    assert result["cleaning"] is not None
    assert result["eda"] is not None
    assert result["report"]["generated"] is True


# --- Chart validation and column mapping ------------------------------------


def test_is_valid_chart_rejects_empty():
    assert is_valid_chart({"type": "histogram", "data": {"x": [], "y": []}}) is False
    assert is_valid_chart({"type": "bar", "data": {"x": [1, 2], "y": [0, 0]}}) is False
    assert is_valid_chart({"type": "scatter", "data": {"x": [1, 2], "y": [3]}}) is False
    assert is_valid_chart({"type": "heatmap", "data": {"columns": [], "values": []}}) is False


def test_is_valid_chart_accepts_usable():
    assert is_valid_chart({"type": "bar", "data": {"x": ["a", "b"], "y": [1, 2]}}) is True
    assert is_valid_chart({"type": "scatter", "data": {"x": [1, 2], "y": [3, 4]}}) is True


def test_visualization_excludes_id_columns():
    df = _customers_df()
    charts = build_charts(df, None, None)
    ids = [c["id"] for c in charts]
    # No histogram or scatter of the identifier column.
    assert "hist_customer_id" not in ids
    assert not any(cid.startswith("scatter_customer_id") for cid in ids)
    # The scatter must not involve customer_id.
    scatters = [c for c in charts if c["type"] == "scatter"]
    for s in scatters:
        assert "customer_id" not in s["x_label"]
        assert "customer_id" not in s["y_label"]


def test_visualization_skips_constant_columns():
    df = pd.DataFrame({"id": [1, 2, 3], "constant": [5, 5, 5], "x": [1, 2, 3]})
    charts = build_charts(df, None, None)
    ids = [c["id"] for c in charts]
    assert "hist_constant" not in ids


def test_histogram_has_edges_for_width():
    from app.agents.visualization import _histogram

    data = _histogram(pd.Series([100, 200, 300, 1000, 1500, 2000]), "spend")
    assert data and len(data["edges"]) == len(data["x"]) + 1


# --- Report section planning ------------------------------------------------


def test_section_numbering_is_continuous():
    findings = {
        "cleaning": {
            "operations": [{"description": "Removed duplicates", "count": 1}],
            "original_shape": [10, 3],
            "cleaned_shape": [9, 3],
        },
        "eda": {
            "insights": ["insight a"],
            "correlations": [{"x": "a", "y": "b", "correlation": 0.8, "strength": "strong"}],
        },
        "charts": [{"id": "hist_a", "type": "histogram", "data": {"x": [1, 2], "y": [3, 4], "edges": [0, 2, 4]}}],
        "anomaly": {
            "method_description": "IQR",
            "anomalies": [{"column": "a", "index": 0, "value": 99, "reason": "outlier"}],
            "summary": {"total_anomalies": 1},
        },
        "forecast": {
            "applicable": True,
            "method": "linear_trend",
            "horizon": 3,
            "target_column": "sales",
            "forecast": [{"t": "1", "y": 10}],
        },
        "limitations": ["Automated findings are descriptive."],
    }
    sections = plan_sections(findings, "full_analysis")
    numbers = [s["number"] for s in sections]
    assert numbers == list(range(1, len(numbers) + 1))
    assert numbers[0] == 1


def test_no_empty_headings():
    # No insights, no correlations, no anomalies, no forecast, no limitations.
    findings = {
        "cleaning": {"operations": [], "original_shape": [5, 2], "cleaned_shape": [5, 2]},
        "eda": {"insights": [], "correlations": []},
        "charts": [],
        "anomaly": {},
        "forecast": {"applicable": False},
        "limitations": [],
    }
    sections = plan_sections(findings, "full_analysis")
    titles = [s["title"] for s in sections]
    assert "Key Insights" not in titles
    assert "Correlations" not in titles
    assert "Visualizations" not in titles
    assert "Anomaly Detection" not in titles
    assert "Forecast" not in titles
    assert "Limitations" not in titles


def test_focused_category_only_relevant_sections():
    findings = {
        "cleaning": {"operations": [{"description": "x", "count": 1}], "original_shape": [5, 2], "cleaned_shape": [5, 2]},
        "eda": {"insights": ["i"], "correlations": []},
        "charts": [{"id": "bar_seg", "type": "bar", "data": {"x": ["A"], "y": [3]}}],
        "anomaly": {"method_description": "IQR", "anomalies": [], "summary": {"total_anomalies": 0}},
        "forecast": {"applicable": False},
        "limitations": ["Automated findings are descriptive."],
    }
    sections = plan_sections(findings, "visualization")
    titles = [s["title"] for s in sections]
    assert titles == ["Visualizations", "Limitations"]


def test_render_chart_images_omits_invalid_and_warns(tmp_path):
    """Invalid/empty charts are omitted from the PDF and reported as warnings."""
    from app.reports.generator import _render_chart_images

    charts = [
        {
            "id": "valid_bar",
            "type": "bar",
            "title": "Valid",
            "x_label": "x",
            "y_label": "y",
            "data": {"x": ["a", "b"], "y": [1, 2]},
        },
        {
            "id": "empty_hist",
            "type": "histogram",
            "title": "Empty",
            "data": {"x": [], "y": []},
        },
        {
            "id": "zero_counts",
            "type": "bar",
            "title": "Zero",
            "data": {"x": ["a", "b"], "y": [0, 0]},
        },
    ]
    images, warnings = _render_chart_images(charts, tmp_path)

    assert [c["id"] for c, _ in images] == ["valid_bar"]
    assert len(warnings) == 2
    assert any("empty_hist" in w for w in warnings)
    assert any("zero_counts" in w for w in warnings)


# --- Full-analysis routing and self-healing demonstration -------------------


def test_full_analysis_question_runs_full_pipeline(settings):
    from app.analysis.pipeline import run_analysis

    df = _customers_df()
    dataset_id = _create_dataset(settings, df)

    result = run_analysis(
        settings, dataset_id,
        "Generate a comprehensive customer analytics report with charts and findings.",
    )

    assert result["mode"] == "full"
    assert result["cleaning"] is not None
    assert result["eda"] is not None
    assert result["charts"]
    assert result["anomaly"] is not None
    assert result["report"]["generated"] is True


def test_self_healing_demo_pipeline(settings):
    from app.analysis.pipeline import run_analysis
    from app.services import job_store

    df = _customers_df()
    dataset_id = _create_dataset(settings, df)

    result = run_analysis(
        settings, dataset_id,
        "Demonstrate recovery from a simulated analysis error and show the recovery log.",
    )

    assert result["mode"] == "demonstration"
    demo = result["self_healing_demo"]
    scenarios = {s["scenario"]: s["outcome"] for s in demo["scenarios"]}
    assert scenarios["successful_recovery"] == "resolved"
    assert scenarios["failed_recovery"] == "failed"

    # Two recorded events, both labelled as simulated demonstrations.
    events = result["self_healing_log"]
    assert len(events) == 2
    for event in events:
        assert event.get("demonstration") is True
        assert event.get("simulated") is True
        assert event.get("error_category")
        assert event.get("outcome") in ("resolved", "failed")

    # The failed scenario must respect the bounded retry limit.
    failed = next(e for e in events if e["scenario"] == "failed_recovery")
    assert len(failed["attempts"]) <= 3

    # Events were persisted to the job record.
    job = job_store.get_job(settings, result["job_id"])
    assert len(job["self_healing_log"]) == 2


def test_successful_demo_uses_predefined_fix(settings):
    """The successful recovery scenario applies a fix from the audited registry."""
    from app.analysis.pipeline import run_analysis

    df = _customers_df()
    dataset_id = _create_dataset(settings, df)

    result = run_analysis(settings, dataset_id, "Demonstrate self-healing recovery")

    events = result["self_healing_log"]
    resolved = next(e for e in events if e["scenario"] == "successful_recovery")
    assert resolved["outcome"] == "resolved"
    # The applied fix must come from the predefined registry (never generated code).
    assert resolved["applied_fixes"]
    for fix_id in resolved["applied_fixes"]:
        from app.agents.operations import fix_by_id

        assert fix_by_id(fix_id) is not None
