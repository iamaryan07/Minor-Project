"""Tests for the self-healing agent: recovery, retry limits and failed cases."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from app.agents.operations import fix_by_id
from app.agents.self_healing import SelfHealingAgent
from app.rag.retriever import CorrectionProposal, Retriever
from app.services.llm import LLMClient


@pytest.fixture
def agent(settings):
    llm = LLMClient(settings)
    retriever = Retriever(settings, llm)
    return SelfHealingAgent(settings, retriever)


def test_successful_dtype_recovery(agent):
    df = pd.DataFrame({"value": ["10", "20", "abc"], "other": [1, 2, 3]})

    def step(d):
        # Requires "value" to be numeric; raises on "abc".
        return pd.to_numeric(d["value"])

    with pytest.raises(ValueError):
        step(df)

    result = agent.recover("eda", ValueError("could not convert string to float"), df, step_func=step)
    assert result.recovered is True
    assert result.event["outcome"] == "resolved"
    assert result.event["error_category"] == "dtype"
    assert "coerce_numeric" in result.event["applied_fixes"]
    # Retrieved context must be present (TF-IDF/FAISS or keyword fallback).
    assert result.event["retrieved_context"]["backend"] in (
        "faiss+tfidf", "keyword-fallback", "faiss+sentence-transformers"
    )


def test_original_dataframe_not_mutated(agent):
    df = pd.DataFrame({"value": ["10", "abc"], "other": [1, 2]})
    snapshot = df.copy(deep=True)

    def step(d):
        return pd.to_numeric(d["value"])

    agent.recover("eda", ValueError("bad"), df, step_func=step)
    pd.testing.assert_frame_equal(df, snapshot)


def test_retry_limit_respected(agent, monkeypatch):
    df = pd.DataFrame({"value": [1, 2, 3]})

    def step(d):
        raise ValueError("persistent failure")

    # A proposal that never validates: a fix that drops every row would fail
    # validation, so we simulate by returning a fix whose application is
    # rejected (here we simply return a proposal that keeps failing the step).
    def fake_propose(error_text, category, context, max_tokens=400):
        return CorrectionProposal(
            fix_id="impute_median",
            fix_label="Impute missing values with the median",
            params={"strategy": "median"},
            reasoning="test",
            llm_used=False,
        )

    monkeypatch.setattr(agent.retriever, "propose_correction", fake_propose)

    result = agent.recover("eda", ValueError("missing data"), df, step_func=step)
    assert result.recovered is False
    assert result.event["outcome"] == "failed"
    assert len(result.event["attempts"]) == agent.max_attempts


def test_failed_recovery_no_fix(agent):
    df = pd.DataFrame({"a": [1, 2, 3]})

    def step(d):
        raise RuntimeError("a totally unknown and unrecoverable failure")

    result = agent.recover("anomaly", RuntimeError("a totally unknown and unrecoverable failure"), df, step_func=step)
    assert result.recovered is False
    assert result.event["outcome"] == "failed"
    # Only one attempt is attempted when no fix is available.
    assert len(result.event["attempts"]) == 1
    assert result.event["attempts"][0]["result"] == "no_fix_available"


def test_fix_registry_has_categories():
    from app.agents.operations import FIX_REGISTRY

    categories = {f.category for f in FIX_REGISTRY}
    assert {"dtype", "missing", "duplicate"} <= categories


def test_pipeline_step_self_heals(settings):
    """The pipeline step wrapper should recover and record a healing event."""
    from app.analysis.pipeline import AnalysisPipeline
    from app.services import job_store

    pipeline = AnalysisPipeline(settings)
    job = job_store.create_job(settings, "dummy-dataset", "")

    df = pd.DataFrame({"value": ["10", "abc"], "other": [1, 2]})

    def broken_step(d):
        # Fails while "value" contains a non-numeric string.
        return {"converted": pd.to_numeric(d["value"]).tolist()}

    new_df, result, events = pipeline._run_step(job["job_id"], "eda", df, broken_step)

    assert len(events) == 1
    assert events[0]["outcome"] == "resolved"
    assert result is not None
    converted = result["report"]["converted"]
    assert converted[0] == 10.0
    assert converted[1] is None or (isinstance(converted[1], float) and math.isnan(converted[1]))

    stored = job_store.get_job(settings, job["job_id"])
    assert len(stored["self_healing_log"]) == 1
    assert stored["steps"]["eda"]["status"] == "completed"
