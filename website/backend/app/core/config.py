"""Application settings loaded from environment variables and a local ``.env``.

All configuration lives here so that nothing else in the codebase hardcodes
secrets, model names, or filesystem locations.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# The backend root is the directory that contains the ``app`` package.
BACKEND_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(value: str) -> Path:
    """Resolve a configured path against the backend root when relative."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BACKEND_ROOT / path
    return path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Autonomous Data Analyst"
    app_env: str = "development"
    debug: bool = True
    api_prefix: str = "/api"

    # CORS
    # ``NoDecode`` prevents pydantic-settings from JSON-decoding the raw value,
    # so the comma-separated string form is parsed by the validator below.
    cors_origins: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_cors(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    # Storage
    data_dir: str = "./data"
    max_upload_size_mb: int = 50
    data_retention_days: int = 7

    # LLM (Groq)
    groq_api_key: str = ""
    # Groq renamed/deprecated its legacy "llama-*-versatile" model IDs in favor
    # of "vendor/model" names. The former default "llama-3.3-70b-versatile" now
    # returns 404 (model_not_found); use a currently-listed chat model.
    groq_model: str = "qwen/qwen3.8-27b"
    groq_temperature: float = 0.0
    llm_timeout_seconds: float = 30.0
    llm_max_tokens: int = 1024

    # Embeddings / RAG
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # "auto" tries sentence-transformers and falls back to TF-IDF;
    # "tfidf" forces the deterministic offline fallback (used by tests).
    embedding_mode: str = "auto"
    rag_top_k: int = 4

    # Self-healing
    max_healing_attempts: int = 3

    # --- Derived helpers ----------------------------------------------------

    @property
    def data_path(self) -> Path:
        return _resolve_path(self.data_dir)

    @property
    def datasets_path(self) -> Path:
        return self.data_path / "datasets"

    @property
    def reports_path(self) -> Path:
        return self.data_path / "reports"

    @property
    def jobs_path(self) -> Path:
        return self.data_path / "jobs"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.groq_api_key.strip())

    def ensure_directories(self) -> None:
        for path in (self.datasets_path, self.reports_path, self.jobs_path):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings


def reset_settings_cache() -> None:
    """Clear the cached settings (used by tests to inject overrides)."""
    get_settings.cache_clear()
