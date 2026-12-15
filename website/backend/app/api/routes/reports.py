"""Report artifact listing and download endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from app.api.deps import get_settings_dep
from app.core.config import Settings
from app.core.exceptions import ArtifactNotFoundError, JobNotFoundError
from app.services import job_store

router = APIRouter(tags=["reports"])


def _report_files(settings: Settings, job_id: str):
    try:
        job = job_store.get_job(settings, job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.to_dict()) from exc

    result = job.get("result") or {}
    report = result.get("report") or {}
    files = report.get("files") or []
    if not files:
        # Fall back to scanning the reports directory for this dataset.
        dataset_id = job.get("dataset_id")
        directory = settings.reports_path / dataset_id
        if directory.exists():
            files = []
            for p in sorted(directory.rglob("*")):
                if p.is_file() and p.suffix in (".pdf", ".csv"):
                    files.append(
                        {
                            "name": p.name,
                            "path": str(p.relative_to(settings.reports_path)),
                            "size": p.stat().st_size,
                        }
                    )
    return files


@router.get("/jobs/{job_id}/report/files")
def list_report_files(job_id: str, settings: Settings = Depends(get_settings_dep)):
    files = _report_files(settings, job_id)
    return {"job_id": job_id, "files": files}


@router.get("/jobs/{job_id}/report/download")
def download_report(
    job_id: str,
    file: str,
    settings: Settings = Depends(get_settings_dep),
):
    """Download a generated report artifact by name (no path traversal)."""
    files = _report_files(settings, job_id)
    allowed = {f["name"] for f in files}
    if file not in allowed:
        raise HTTPException(
            status_code=404,
            detail={"error": "artifact_not_found", "message": f"Unknown artifact '{file}'."},
        )

    target = next(f for f in files if f["name"] == file)
    path = settings.reports_path / target["path"]
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail={"error": "artifact_not_found", "message": f"Artifact '{file}' is missing on disk."},
        )

    media_type = "application/pdf" if path.suffix == ".pdf" else "text/csv"
    return FileResponse(path, media_type=media_type, filename=path.name)
