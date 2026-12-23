"""One error shape for the whole API: {"error": {code, message, details}}."""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for expected errors. Subclasses set the status and code."""

    status_code = 400
    code = "bad_request"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class UnsupportedFileType(AppError):
    status_code = 415
    code = "unsupported_file_type"


class FileTooLarge(AppError):
    status_code = 413
    code = "file_too_large"


class EmptyDocument(AppError):
    status_code = 422
    code = "empty_document"


class InvalidDocument(AppError):
    status_code = 422
    code = "invalid_document"


class DuplicateDocument(AppError):
    status_code = 409
    code = "duplicate_document"


class DocumentNotFound(AppError):
    status_code = 404
    code = "document_not_found"


class LLMUnavailable(AppError):
    status_code = 503
    code = "llm_unavailable"


def _response(status: int, code: str, message: str, details=None, headers=None):
    body = {"error": {"code": code, "message": message, "details": details}}
    return JSONResponse(status_code=status, content=body, headers=headers)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError):
        return _response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError):
        details = [
            {"field": ".".join(map(str, e["loc"])), "message": e["msg"]}
            for e in exc.errors()
        ]
        return _response(422, "validation_error", "Invalid request.", details)

    @app.exception_handler(HTTPException)
    async def handle_http(request: Request, exc: HTTPException):
        return _response(
            exc.status_code, "http_error", str(exc.detail), headers=exc.headers
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception):
        # Log the traceback, but never send internals to the client.
        logger.error("Unhandled error on %s", request.url.path, exc_info=exc)
        return _response(500, "internal_error", "Something went wrong.")