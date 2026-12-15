"""Dataset storage: file management, registry and retention policy.

Layout
------
``<data_dir>/datasets/<dataset_id>/``
    original.<ext>      the uploaded file, preserved untouched
    cleaned.csv         the cleaned dataset (written after the cleaning step)
    meta.json           profile + load info + original filename

A dataset's *original* bytes are never modified by any agent.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.config import Settings
from app.core.exceptions import DatasetNotFoundError
from app.services.profiler import _safe_json_value

_META_LOCK = threading.RLock()


def _dataset_dir(settings: Settings, dataset_id: str) -> Path:
    return settings.datasets_path / dataset_id


def create_dataset(
    settings: Settings,
    source_path: Path,
    original_filename: str,
    profile: Dict[str, Any],
    load_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist an uploaded dataset and return its metadata record."""
    dataset_id = uuid.uuid4().hex
    directory = _dataset_dir(settings, dataset_id)
    directory.mkdir(parents=True, exist_ok=True)

    suffix = Path(original_filename).suffix.lower() or ".csv"
    original_path = directory / f"original{suffix}"
    shutil.copy2(source_path, original_path)

    meta = {
        "dataset_id": dataset_id,
        "original_filename": original_filename,
        "created_at": time.time(),
        "load_info": load_info,
        "profile": profile,
        "cleaned": False,
    }
    _write_meta(directory, meta)
    return meta


def _write_meta(directory: Path, meta: Dict[str, Any]) -> None:
    with _META_LOCK:
        tmp = directory / "meta.json.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2, default=str)
        try:
            os.replace(tmp, directory / "meta.json")
        except PermissionError:
            with open(directory / "meta.json", "w", encoding="utf-8") as handle:
                json.dump(meta, handle, ensure_ascii=False, indent=2, default=str)
            tmp.unlink(missing_ok=True)


def get_meta(settings: Settings, dataset_id: str) -> Dict[str, Any]:
    directory = _dataset_dir(settings, dataset_id)
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        raise DatasetNotFoundError(dataset_id)
    with _META_LOCK:
        with open(meta_path, "r", encoding="utf-8") as handle:
            return json.load(handle)


def update_meta(settings: Settings, dataset_id: str, **updates: Any) -> Dict[str, Any]:
    meta = get_meta(settings, dataset_id)
    meta.update(updates)
    _write_meta(_dataset_dir(settings, dataset_id), meta)
    return meta


def original_path(settings: Settings, dataset_id: str) -> Path:
    directory = _dataset_dir(settings, dataset_id)
    for candidate in directory.glob("original.*"):
        return candidate
    raise DatasetNotFoundError(dataset_id)


def cleaned_path(settings: Settings, dataset_id: str) -> Path:
    directory = _dataset_dir(settings, dataset_id)
    return directory / "cleaned.csv"


def save_cleaned(settings: Settings, dataset_id: str, df: pd.DataFrame) -> Path:
    path = cleaned_path(settings, dataset_id)
    df.to_csv(path, index=False)
    update_meta(settings, dataset_id, cleaned=True)
    return path


def load_original(settings: Settings, dataset_id: str) -> tuple[pd.DataFrame, Dict[str, Any]]:
    from app.services.loader import load_dataframe

    path = original_path(settings, dataset_id)
    meta = get_meta(settings, dataset_id)
    df, _ = load_dataframe(path, meta.get("original_filename"))
    return df, meta


def load_cleaned(settings: Settings, dataset_id: str) -> pd.DataFrame:
    path = cleaned_path(settings, dataset_id)
    if not path.exists():
        raise DatasetNotFoundError(
            f"No cleaned dataset exists for '{dataset_id}' yet."
        )
    return pd.read_csv(path)


def list_datasets(settings: Settings) -> List[Dict[str, Any]]:
    if not settings.datasets_path.exists():
        return []
    results: List[Dict[str, Any]] = []
    for directory in sorted(settings.datasets_path.iterdir()):
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            continue
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        results.append(meta)
    results.sort(key=lambda m: m.get("created_at", 0), reverse=True)
    return results


def cleanup_expired(settings: Settings) -> int:
    """Remove datasets older than the retention policy. Returns count removed."""
    if settings.data_retention_days <= 0:
        return 0
    cutoff = time.time() - settings.data_retention_days * 86400
    removed = 0
    if not settings.datasets_path.exists():
        return 0
    for directory in settings.datasets_path.iterdir():
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
        except Exception:  # noqa: BLE001
            continue
        if meta.get("created_at", 0) < cutoff:
            shutil.rmtree(directory, ignore_errors=True)
            removed += 1
    return removed


def dataset_file_paths(settings: Settings, dataset_id: str) -> Dict[str, Optional[str]]:
    """Return the on-disk paths for a dataset's artifacts (for the API)."""
    directory = _dataset_dir(settings, dataset_id)
    if not directory.exists():
        raise DatasetNotFoundError(dataset_id)
    result: Dict[str, Optional[str]] = {"original": None, "cleaned": None}
    for candidate in directory.glob("original.*"):
        result["original"] = candidate.name
    if (directory / "cleaned.csv").exists():
        result["cleaned"] = "cleaned.csv"
    return result
