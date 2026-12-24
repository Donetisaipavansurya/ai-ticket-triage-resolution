"""Application exceptions and the centralized FastAPI exception handlers."""
import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.middleware.request_id import get_request_id

logger = logging.getLogger(__name__)


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class InvalidStatusTransitionError(ConflictError):
    code = "invalid_status_transition"


class BadRequestError(AppError):
    status_code = 422
    code = "invalid_request"


class UnsupportedDocumentError(AppError):
    status_code = 415
    code = "unsupported_document_type"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class DocumentProcessingError(AppError):
    status_code = 422
    code = "document_processing_error"


class EmbeddingError(AppError):
    status_code = 503
    code = "embedding_error"


class RetrievalError(AppError):
    status_code = 503
    code = "vector_retrieval_error"


class LLMError(AppError):
    """Base class for LLM problems. Services catch these and fall back."""

    status_code = 502
    code = "llm_error"


class LLMUnavailableError(LLMError):
    code = "llm_unavailable"


class LLMTimeoutError(LLMError):
    status_code = 504
    code = "llm_timeout"


class LLMOutputError(LLMError):
    code = "llm_invalid_output"


def error_body(code: str, message: str, details: Any | None = None) -> dict:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
            "request_id": get_request_id(),
        }
    }


def _json_safe(errors: list[dict]) -> list[dict]:
    safe = []
    for err in errors:
        safe.append(
            {
                "loc": [str(part) for part in err.get("loc", [])],
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
        )
    return safe


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        level = logging.ERROR if exc.status_code >= 500 else logging.INFO
        logger.log(level, "application error", extra={"error_code": exc.code, "detail": exc.message})
        return JSONResponse(status_code=exc.status_code, content=error_body(exc.code, exc.message, exc.details))

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=error_body("validation_error", "Request validation failed", _json_safe(exc.errors())),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body("http_error", str(exc.detail)),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(IntegrityError)
    async def handle_integrity(request: Request, exc: IntegrityError) -> JSONResponse:
        logger.warning("database integrity error", extra={"error_type": type(exc.orig).__name__})
        return JSONResponse(
            status_code=409,
            content=error_body("database_conflict", "The request conflicts with existing data"),
        )

    @app.exception_handler(OperationalError)
    async def handle_operational(request: Request, exc: OperationalError) -> JSONResponse:
        logger.error("database unavailable", extra={"error_type": type(exc.orig).__name__})
        return JSONResponse(
            status_code=503,
            content=error_body("database_unavailable", "The database is currently unavailable"),
        )

    @app.exception_handler(SQLAlchemyError)
    async def handle_sqlalchemy(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.error("database error", extra={"error_type": type(exc).__name__})
        return JSONResponse(
            status_code=500,
            content=error_body("database_error", "A database error occurred"),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled exception")
        return JSONResponse(
            status_code=500,
            content=error_body("internal_error", "An unexpected error occurred"),
        )
