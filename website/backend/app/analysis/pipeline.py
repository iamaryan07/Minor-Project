"""The analysis orchestration pipeline.

Runs the agents in order, wiring self-healing into every fallible step:

    planning → cleaning → EDA → visualization → anomaly → forecasting → report

Each step is executed through :class:`AnalysisPipeline._run_step`, which catches
failures, invokes the self-healing agent for bounded, validated recovery, and
records the healing events. The pipeline updates the persistent job record at
each step so the frontend can poll live progress.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from app.agents import anomaly as anomaly_agent
from app.agents import cleaning as cleaning_agent
from app.agents import eda as eda_agent
from app.agents import forecasting as forecasting_agent
from app.agents import visualization as visualization_agent
from app.agents.planner import plan_analysis
from app.agents.question import (
    CATEGORY_AGENTS,
    CATEGORY_SELF_HEALING_DEMO,
    DIRECT_CATEGORIES,
    classify_question,
    compute_direct_answer,
    extract_target_columns,
)
from app.agents.self_healing import SelfHealingAgent, demonstrate_self_healing
from app.core.config import Settings
from app.core.exceptions import DatasetNotFoundError
from app.core.logging import get_logger
from app.core.serialization import to_json_safe
from app.rag.retriever import Retriever
from app.services import dataset_store, job_store
from app.services.llm import LLMClient
from app.services.profiler import detect_time_column, profile_dataset

logger = get_logger(__name__)


class AnalysisPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm = LLMClient(settings)
        self.retriever = Retriever(settings, self.llm)
        self.healer = SelfHealingAgent(settings, self.retriever)

    # -- public entry point -------------------------------------------------

    def run(
        self,
        dataset_id: str,
        objective: str = "",
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the pipeline, routing simple questions to a direct answer."""
        started = time.time()

        if job_id is None:
            job = job_store.create_job(self.settings, dataset_id, objective)
            job_id = job["job_id"]
        else:
            job_store.start_job(self.settings, job_id)

        try:
            df, meta = dataset_store.load_original(self.settings, dataset_id)
        except DatasetNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001
            job_store.fail_job(self.settings, job_id, {"type": type(exc).__name__, "message": str(exc)})
            raise

        profile = profile_dataset(df)
        time_column = detect_time_column(df, profile["column_details"])

        # Question classification.
        classification = classify_question(objective)
        classification["target_columns"] = extract_target_columns(objective, df)
        category = classification["category"]

        # 1a) Direct answer for simple questions — skip the whole pipeline.
        if category in DIRECT_CATEGORIES:
            return self._finish_direct(
                job_id, dataset_id, objective, profile, time_column, classification, category, df, started
            )

        # 1b) Controlled self-healing demonstration.
        if category == CATEGORY_SELF_HEALING_DEMO:
            return self._finish_self_healing_demo(job_id, dataset_id, objective, profile, classification, df, started)

        # 1c) Focused or full pipeline.
        agents = CATEGORY_AGENTS.get(category, CATEGORY_AGENTS["full_analysis"])
        plan = plan_analysis(profile, objective, time_column, self.llm, category=category)
        job_store.set_step(
            self.settings,
            job_id,
            "planning",
            {"status": "completed", "data": plan, "summary": plan["objective"]},
        )

        working_df = df
        cleaning_report: Optional[Dict[str, Any]] = None
        eda_report: Optional[Dict[str, Any]] = None
        charts: List[Dict[str, Any]] = []
        anomaly_report: Optional[Dict[str, Any]] = None
        forecast_report: Optional[Dict[str, Any]] = None

        # Cleaning (only for full analysis; focused tasks operate on raw data).
        if "cleaning" in agents:
            cleaned_df, clean_result, _ = self._run_step(
                job_id, "cleaning", df, lambda d: cleaning_agent.clean_dataset(d, profile)
            )
            cleaning_report = clean_result["report"] if clean_result else None
            if cleaned_df is not None and cleaning_report is not None:
                dataset_store.save_cleaned(self.settings, dataset_id, cleaned_df)
            working_df = cleaned_df if cleaned_df is not None else df

        # EDA (provides the correlation matrix used by scatter/heatmap charts).
        corr_matrix: Dict[str, Any] = {}
        if "eda" in agents:
            _, eda_result, _ = self._run_step(
                job_id, "eda", working_df, eda_agent.compute_eda
            )
            eda_report = eda_result["report"] if eda_result else None
            corr_matrix = (eda_report or {}).get("correlation_matrix") or {}

        # Visualization.
        if "visualization" in agents:
            _, viz_result, _ = self._run_step(
                job_id,
                "visualization",
                working_df,
                lambda d: visualization_agent.build_charts(d, time_column, corr_matrix),
            )
            charts = viz_result["report"] if viz_result else []

        # Anomaly detection.
        if "anomaly" in agents:
            _, anomaly_result, _ = self._run_step(
                job_id, "anomaly", working_df, anomaly_agent.detect_anomalies
            )
            anomaly_report = anomaly_result["report"] if anomaly_result else None

        # Forecasting.
        if "forecasting" in agents:
            forecast_report = self._run_forecast(job_id, working_df, time_column)

        # Report generation (question-aware).
        limitations = self._collect_limitations(forecast_report, anomaly_report)
        report_info = self._run_report(
            job_id, dataset_id, objective, profile, category,
            {
                "plan": plan,
                "cleaning": cleaning_report,
                "eda": eda_report,
                "charts": charts,
                "anomaly": anomaly_report,
                "forecast": forecast_report,
                "limitations": limitations,
            },
        )

        healing_log = job_store.get_job(self.settings, job_id).get("self_healing_log", [])

        result: Dict[str, Any] = {
            "mode": "full",
            "dataset_id": dataset_id,
            "job_id": job_id,
            "objective": plan.get("objective"),
            "question": classification,
            "profile": profile,
            "time_column": time_column,
            "plan": plan,
            "cleaning": cleaning_report,
            "eda": eda_report,
            "charts": charts,
            "anomaly": anomaly_report,
            "forecast": forecast_report,
            "report": report_info,
            "self_healing_log": healing_log,
            "limitations": limitations,
            "llm": {
                "available": plan.get("llm_available", False),
                "configured": self.llm.configured,
                "status": self.llm.status().__dict__,
            },
            "rag": self.retriever.status(),
            "timing": {"elapsed_seconds": round(time.time() - started, 2)},
        }

        job_store.complete_job(
            self.settings,
            job_id,
            result,
            plan.get("llm_available", False),
        )
        return result

    def _finish_direct(
        self,
        job_id: str,
        dataset_id: str,
        objective: str,
        profile: Dict[str, Any],
        time_column: Optional[str],
        classification: Dict[str, Any],
        category: str,
        df: pd.DataFrame,
        started: float,
    ) -> Dict[str, Any]:
        """Complete a job with a direct answer (no agents, no report)."""
        answer = compute_direct_answer(category, df, objective)
        job_store.set_step(
            self.settings,
            job_id,
            "planning",
            {
                "status": "completed",
                "data": {"category": category, "target_columns": classification.get("target_columns", [])},
                "summary": f"Answered '{category}' directly from the dataset.",
            },
        )

        result: Dict[str, Any] = {
            "mode": "direct",
            "dataset_id": dataset_id,
            "job_id": job_id,
            "objective": objective,
            "question": classification,
            "answer": answer,
            "profile": profile,
            "time_column": time_column,
            "llm": {
                "available": False,
                "configured": self.llm.configured,
                "status": self.llm.status().__dict__,
            },
            "rag": self.retriever.status(),
            "timing": {"elapsed_seconds": round(time.time() - started, 2)},
        }

        job_store.complete_job(self.settings, job_id, result, False)
        return result

    def _finish_self_healing_demo(
        self,
        job_id: str,
        dataset_id: str,
        objective: str,
        profile: Dict[str, Any],
        classification: Dict[str, Any],
        df: pd.DataFrame,
        started: float,
    ) -> Dict[str, Any]:
        """Complete a job with a controlled self-healing demonstration."""
        demo = demonstrate_self_healing(self.healer, df)

        for event in demo["events"]:
            if event:
                job_store.append_healing_event(self.settings, job_id, event)

        job_store.set_step(
            self.settings,
            job_id,
            "self_healing",
            {
                "status": "completed",
                "data": {"scenarios": demo["scenarios"]},
                "summary": demo["summary"],
            },
        )

        result: Dict[str, Any] = {
            "mode": "demonstration",
            "dataset_id": dataset_id,
            "job_id": job_id,
            "objective": objective,
            "question": classification,
            "profile": profile,
            "self_healing_log": demo["events"],
            "self_healing_demo": {
                "summary": demo["summary"],
                "scenarios": demo["scenarios"],
            },
            "answer": {
                "text": demo["summary"],
                "values": {},
            },
            "llm": {
                "available": False,
                "configured": self.llm.configured,
                "status": self.llm.status().__dict__,
            },
            "rag": self.retriever.status(),
            "timing": {"elapsed_seconds": round(time.time() - started, 2)},
        }

        job_store.complete_job(self.settings, job_id, result, False)
        return result

    # -- internals ----------------------------------------------------------

    def _run_step(
        self,
        job_id: str,
        step_name: str,
        df: pd.DataFrame,
        func: Callable[[pd.DataFrame], Any],
    ) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Execute ``func(df)`` with self-healing recovery on failure.

        Returns ``(new_df_or_none, {report: ...} | None, healing_events)``.
        """
        events: List[Dict[str, Any]] = []
        try:
            outcome = func(df)
            new_df, report = self._split_outcome(outcome)
            job_store.set_step(
                self.settings, job_id, step_name,
                {"status": "completed", "data": report, "summary": ""},
            )
            return new_df, {"report": report}, events
        except Exception as exc:  # noqa: BLE001
            logger.warning("Step '%s' failed, invoking self-healing: %s", step_name, exc)
            recovery = self.healer.recover(step_name, exc, df, step_func=func)
            events.append(recovery.event)
            job_store.append_healing_event(self.settings, job_id, recovery.event)

            if recovery.recovered:
                try:
                    outcome = func(recovery.df)
                    new_df, report = self._split_outcome(outcome)
                    job_store.set_step(
                        self.settings, job_id, step_name,
                        {
                            "status": "completed",
                            "data": report,
                            "summary": f"Recovered via self-healing ({len(recovery.event.get('applied_fixes', []))} fix(es)).",
                        },
                    )
                    return new_df, {"report": report}, events
                except Exception as exc2:  # noqa: BLE001
                    job_store.set_step(
                        self.settings, job_id, step_name,
                        {"status": "failed", "data": {"error": str(exc2)}, "summary": str(exc2)},
                    )
                    return None, None, events

            job_store.set_step(
                self.settings, job_id, step_name,
                {
                    "status": "failed",
                    "data": {"error": str(exc)},
                    "summary": f"Self-healing could not recover: {exc}",
                },
            )
            return None, None, events

    @staticmethod
    def _split_outcome(outcome: Any) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        if isinstance(outcome, tuple) and len(outcome) == 2 and isinstance(outcome[0], pd.DataFrame):
            return outcome[0], outcome[1]
        return None, outcome

    def _run_forecast(self, job_id: str, df: pd.DataFrame, time_column: Optional[str]) -> Dict[str, Any]:
        applicable, reason, target = forecasting_agent.is_forecast_applicable(df, time_column)
        if not applicable:
            report = {"applicable": False, "reason": reason}
            job_store.set_step(
                self.settings, job_id, "forecasting",
                {"status": "skipped", "data": report, "summary": reason},
            )
            return report

        try:
            report = forecasting_agent.forecast(df, time_column, target)
            job_store.set_step(
                self.settings, job_id, "forecasting",
                {"status": "completed", "data": report, "summary": f"Forecast using {report.get('method')}"},
            )
            return report
        except Exception as exc:  # noqa: BLE001
            report = {"applicable": False, "reason": f"Forecasting failed: {exc}"}
            job_store.set_step(
                self.settings, job_id, "forecasting",
                {"status": "failed", "data": report, "summary": str(exc)},
            )
            return report

    def _run_report(
        self,
        job_id: str,
        dataset_id: str,
        objective: str,
        profile: Dict[str, Any],
        question_category: str,
        findings: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        from app.reports.generator import generate_report

        try:
            info = generate_report(self.settings, dataset_id, objective, profile, findings, question_category)
            job_store.set_step(
                self.settings, job_id, "report",
                {"status": "completed", "data": info, "summary": "Report generated"},
            )
            return info
        except Exception as exc:  # noqa: BLE001
            logger.warning("Report generation failed: %s", exc)
            job_store.set_step(
                self.settings, job_id, "report",
                {"status": "failed", "data": {"error": str(exc)}, "summary": str(exc)},
            )
            return {"generated": False, "error": str(exc)}

    @staticmethod
    def _collect_limitations(forecast_report: Optional[Dict[str, Any]], anomaly_report: Optional[Dict[str, Any]]) -> List[str]:
        limitations: List[str] = []
        if forecast_report and not forecast_report.get("applicable"):
            limitations.append("Forecasting was not applied: " + forecast_report.get("reason", "no time series"))
        if forecast_report and forecast_report.get("applicable"):
            limitations.extend(forecast_report.get("limitations", []))
        if anomaly_report and anomaly_report.get("isolation_forest"):
            iso = anomaly_report["isolation_forest"]
            if not iso.get("applied"):
                limitations.append("Multivariate anomaly detection was not applied.")
        limitations.append(
            "Automated findings are descriptive and should be reviewed by a human analyst before decisions."
        )
        return limitations


def run_analysis(
    settings: Settings,
    dataset_id: str,
    objective: str = "",
    job_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience entry point used by tests and the API layer."""
    return AnalysisPipeline(settings).run(dataset_id, objective, job_id)
