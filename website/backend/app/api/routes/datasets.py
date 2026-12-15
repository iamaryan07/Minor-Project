"""Dataset upload, validation, listing and metadata endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.deps import get_settings_dep
from app.core.config import Settings
from app.core.exceptions import AppError, DatasetNotFoundError
from app.services import dataset_store, loader, profiler

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("/upload")
def upload_dataset(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
):
    """Upload and validate a CSV or Excel dataset."""
    if not file.filename:
        raise HTTPException(status_code=422, detail="A filename is required.")

    content = file.file.read()
    try:
        tmp_path = loader.validate_upload(content, file.filename, settings.max_upload_size_mb)
        try:
            df, load_info = loader.load_dataframe(tmp_path, file.filename)
            profile = profiler.profile_dataset(df)
            meta = dataset_store.create_dataset(
                settings, tmp_path, file.filename, profile, load_info
            )
        finally:
            # Remove the temporary upload file after it is copied into storage.
            tmp_path.unlink(missing_ok=True)
    except AppError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.to_dict()) from exc

    return {
        "dataset_id": meta["dataset_id"],
        "filename": meta["original_filename"],
        "profile": meta["profile"],
        "load_info": meta["load_info"],
    }


@router.get("")
def list_datasets(settings: Settings = Depends(get_settings_dep)):
    datasets = dataset_store.list_datasets(settings)
    return {
        "count": len(datasets),
        "datasets": [
            {
                "dataset_id": d["dataset_id"],
                "filename": d.get("original_filename"),
                "created_at": d.get("created_at"),
                "profile": d.get("profile"),
                "cleaned": d.get("cleaned", False),
            }
            for d in datasets
        ],
    }


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, settings: Settings = Depends(get_settings_dep)):
    try:
        meta = dataset_store.get_meta(settings, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.to_dict()) from exc
    return meta


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, settings: Settings = Depends(get_settings_dep)):
    import shutil

    try:
        directory = settings.datasets_path / dataset_id
        if not directory.exists():
            raise DatasetNotFoundError(dataset_id)
        shutil.rmtree(directory, ignore_errors=True)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.to_dict()) from exc
    return {"deleted": dataset_id}
