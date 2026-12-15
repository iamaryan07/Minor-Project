"""Custom exceptions and safe HTTP error responses.

We never leak raw tracebacks or internal details to API clients. Exceptions
are converted into structured JSON responses with meaningful status codes.
"""

from __future__ import annotations

from typing import Any, Dict


class AppError(Exception):
    """Base class for all application errors."""

    status_code: int = 500
    error_code: str = "internal_error"
    message: str = "An unexpected error occurred."

    def __init__(self, message: str | None = None, **details: Any) -> None:
        if message is not None:
            self.message = message
        self.details = details
        super().__init__(self.message)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "error": self.error_code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload


class ValidationError(AppError):
    status_code = 422
    error_code = "validation_error"
    message = "The request could not be validated."


class FileTypeError(ValidationError):
    status_code = 415
    error_code = "unsupported_file_type"
    message = "Unsupported file type."


class FileTooLargeError(ValidationError):
    status_code = 413
    error_code = "file_too_large"
    message = "The uploaded file exceeds the size limit."


class EmptyDatasetError(ValidationError):
    status_code = 422
    error_code = "empty_dataset"
    message = "The dataset contains no usable rows or columns."


class DatasetNotFoundError(AppError):
    status_code = 404
    error_code = "dataset_not_found"
    message = "The requested dataset does not exist."


class JobNotFoundError(AppError):
    status_code = 404
    error_code = "job_not_found"
    message = "The requested analysis job does not exist."


class ArtifactNotFoundError(AppError):
    status_code = 404
    error_code = "artifact_not_found"
    message = "The requested artifact does not exist."


class AnalysisError(AppError):
    status_code = 422
    error_code = "analysis_error"
    message = "The analysis could not be completed."


class ReportGenerationError(AppError):
    status_code = 500
    error_code = "report_generation_error"
    message = "The report could not be generated."
