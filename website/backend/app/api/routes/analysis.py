"""Analysis initiation, job status and results endpoints."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field

from app.analysis.pipeline import run_analysis
from app.api.deps import get_settings_dep
from app.core.config import Settings
from app.core.exceptions import DatasetNotFoundError, JobNotFoundError
from app.services import dataset_store, job_store

router = APIRouter(tags=["analysis"])


class AnalyzeRequest(BaseModel):
    objective: str = Field(default="", max_length=2000)


@router.post("/datasets/{dataset_id}/analyze")
def start_analysis(
    dataset_id: str,
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings_dep),
):
    """Start an analysis job (runs in the background) and return the job id."""
    # Validate the dataset exists before launching a job.
    try:
        dataset_store.get_meta(settings, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.to_dict()) from exc

    job = job_store.create_job(settings, dataset_id, request.objective)
    job_store.start_job(settings, job["job_id"])

    background_tasks.add_task(_run_job, dataset_id, request.objective, job["job_id"])
    return {"job_id": job["job_id"], "status": job_store.get_job(settings, job["job_id"])}


def _run_job(dataset_id: str, objective: str, job_id: str) -> None:
    """Background task wrapper — never lets an exception escape uncaught."""
    from app.core.config import get_settings
    from app.core.security import safe_public_error

    settings = get_settings()
    try:
        run_analysis(settings, dataset_id, objective, job_id)
    except Exception as exc:  # noqa: BLE001
        job_store.fail_job(settings, job_id, safe_public_error(exc))


@router.get("/jobs")
def list_jobs(settings: Settings = Depends(get_settings_dep)):
    jobs = job_store.list_jobs(settings)
    return {"count": len(jobs), "jobs": jobs}


@router.get("/datasets/{dataset_id}/jobs")
def list_dataset_jobs(dataset_id: str, settings: Settings = Depends(get_settings_dep)):
    jobs = job_store.list_jobs_for_dataset(settings, dataset_id)
    return {"count": len(jobs), "jobs": jobs}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, settings: Settings = Depends(get_settings_dep)):
    try:
        return job_store.get_job(settings, job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.to_dict()) from exc
