"""Analysis job tracking with persistent JSON storage.

Jobs record pipeline status, per-step results, the self-healing log and the
final combined result so the frontend can poll progress and the history can be
restored across restarts.

Concurrency
-----------
The backend is a single process where the pipeline runs in a worker thread
while the event loop serves status polls. All job file access is serialized
with a process-wide reentrant lock, and writes use a unique temp file followed
by an atomic replace (with a fallback) to avoid Windows file-locking races.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import Settings
from app.core.exceptions import JobNotFoundError

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

_STEP_ORDER = [
    "planning",
    "cleaning",
    "eda",
    "visualization",
    "anomaly",
    "forecasting",
    "self_healing",
    "report",
]

# Rough progress weight per step (used to compute a coarse percentage).
_STEP_WEIGHTS = {
    "planning": 10,
    "cleaning": 25,
    "eda": 20,
    "visualization": 15,
    "anomaly": 15,
    "forecasting": 10,
    "report": 5,
}

_LOCK = threading.RLock()


def _job_path(settings: Settings, job_id: str) -> Path:
    return settings.jobs_path / f"{job_id}.json"


def _default_job(job_id: str, dataset_id: str, objective: str | None) -> Dict[str, Any]:
    now = time.time()
    return {
        "job_id": job_id,
        "dataset_id": dataset_id,
        "objective": objective or "",
        "status": STATUS_PENDING,
        "progress": 0,
        "current_step": None,
        "steps": {},
        "self_healing_log": [],
        "result": None,
        "error": None,
        "llm_available": None,
        "created_at": now,
        "started_at": None,
        "completed_at": None,
    }


def create_job(settings: Settings, dataset_id: str, objective: str | None = None) -> Dict[str, Any]:
    settings.ensure_directories()
    job_id = uuid.uuid4().hex
    job = _default_job(job_id, dataset_id, objective)
    _write(settings, job)
    return job


def _atomic_dump(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically, tolerant of transient Windows file locks."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.flush()
        os.fsync(handle.fileno())

    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.01)
        except OSError:
            time.sleep(0.01)

    # Last resort: write directly in place.
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
    finally:
        tmp.unlink(missing_ok=True)


def _write(settings: Settings, job: Dict[str, Any]) -> None:
    settings.ensure_directories()
    with _LOCK:
        _atomic_dump(_job_path(settings, job["job_id"]), job)


def _read_job_file(path: Path) -> Dict[str, Any]:
    for _ in range(20):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except json.JSONDecodeError:
            # Torn write — retry briefly.
            time.sleep(0.01)
        except FileNotFoundError:
            raise
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def get_job(settings: Settings, job_id: str) -> Dict[str, Any]:
    path = _job_path(settings, job_id)
    if not path.exists():
        raise JobNotFoundError(job_id)
    with _LOCK:
        return _read_job_file(path)


def update_job(settings: Settings, job_id: str, **updates: Any) -> Dict[str, Any]:
    with _LOCK:
        job = _read_job_file(_job_path(settings, job_id))
        job.update(updates)
        _atomic_dump(_job_path(settings, job_id), job)
        return job


def start_job(settings: Settings, job_id: str) -> Dict[str, Any]:
    return update_job(
        settings,
        job_id,
        status=STATUS_RUNNING,
        started_at=time.time(),
        current_step="planning",
    )


def set_step(settings: Settings, job_id: str, step: str, result: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        path = _job_path(settings, job_id)
        job = _read_job_file(path)
        job["steps"][step] = result
        job["current_step"] = step
        job["progress"] = _compute_progress(job["steps"])
        _atomic_dump(path, job)
        return job


def _compute_progress(steps: Dict[str, Any]) -> int:
    completed_weight = 0
    for step, result in steps.items():
        if result.get("status") in (STATUS_COMPLETED, STATUS_FAILED, "skipped"):
            completed_weight += _STEP_WEIGHTS.get(step, 5)
    total_weight = sum(_STEP_WEIGHTS.values())
    return min(99, int(completed_weight / total_weight * 100)) if total_weight else 0


def append_healing_event(settings: Settings, job_id: str, event: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        path = _job_path(settings, job_id)
        job = _read_job_file(path)
        job["self_healing_log"].append(event)
        _atomic_dump(path, job)
        return job


def complete_job(settings: Settings, job_id: str, result: Dict[str, Any], llm_available: bool | None) -> Dict[str, Any]:
    return update_job(
        settings,
        job_id,
        status=STATUS_COMPLETED,
        progress=100,
        current_step="report",
        result=result,
        llm_available=llm_available,
        completed_at=time.time(),
    )


def fail_job(settings: Settings, job_id: str, error: Dict[str, Any]) -> Dict[str, Any]:
    return update_job(
        settings,
        job_id,
        status=STATUS_FAILED,
        error=error,
        completed_at=time.time(),
    )


def list_jobs(settings: Settings, limit: int = 100) -> List[Dict[str, Any]]:
    if not settings.jobs_path.exists():
        return []
    jobs: List[Dict[str, Any]] = []
    with _LOCK:
        for path in settings.jobs_path.glob("*.json"):
            try:
                jobs.append(_read_job_file(path))
            except Exception:  # noqa: BLE001
                continue
    jobs.sort(key=lambda j: j.get("created_at", 0), reverse=True)
    return jobs[:limit]


def list_jobs_for_dataset(settings: Settings, dataset_id: str) -> List[Dict[str, Any]]:
    return [j for j in list_jobs(settings) if j.get("dataset_id") == dataset_id]
