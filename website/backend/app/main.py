"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import analysis, datasets, health, reports
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    from app.services.dataset_store import cleanup_expired

    removed = cleanup_expired(settings)
    if removed:
        logger.info("Cleaned up %d expired dataset(s).", removed)
    yield


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "AI-powered data analysis platform with a self-healing agentic "
            "pipeline: cleaning, EDA, visualization, anomaly detection, "
            "forecasting and report generation."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Application-level exception handler — never leaks tracebacks.
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "message": "An unexpected error occurred. Please try again.",
            },
        )

    prefix = settings.api_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(datasets.router, prefix=prefix)
    app.include_router(analysis.router, prefix=prefix)
    app.include_router(reports.router, prefix=prefix)

    @app.get("/")
    def root():
        return {
            "app": settings.app_name,
            "version": __version__,
            "docs": "/docs",
            "health": f"{prefix}/health",
        }

    # Convenience alias so a plain GET /health does not return 404.
    # The canonical endpoint remains /api/health.
    @app.get("/health", include_in_schema=False)
    def health_alias():
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": __version__,
            "canonical": f"{prefix}/health",
        }

    return app


app = create_app()
