"""Health-check endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from app import __version__
from app.api.deps import get_settings_dep
from app.core.config import Settings
from app.rag.retriever import Retriever
from app.services.llm import LLMClient

router = APIRouter(tags=["health"])


@router.get("/health")
def health(settings: Settings = Depends(get_settings_dep)):
    llm = LLMClient(settings)
    retriever = Retriever(settings, llm)
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": __version__,
        "time": time.time(),
        "llm": llm.status().__dict__,
        "rag": retriever.status(),
    }
