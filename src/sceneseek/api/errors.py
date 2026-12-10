"""Consistent error responses: {"error": {"code", "message"}}."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from sceneseek.domain.errors import (
    ClipCutError,
    FrameExtractionError,
    IndexingError,
    InvalidInputError,
    ModelResponseError,
    ModelUnavailableError,
    NotFoundError,
    ProbeError,
    SceneDetectionError,
    SceneSeekError,
    StorageError,
    UnsupportedMediaError,
    UploadTooLargeError,
)


def _json(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def _classify(exc: SceneSeekError) -> tuple[int, str]:
    if isinstance(exc, UploadTooLargeError):
        return 413, "upload_too_large"
    if isinstance(exc, UnsupportedMediaError):
        return 415, "unsupported_media"
    if isinstance(exc, NotFoundError):
        return 404, "not_found"
    if isinstance(exc, ModelUnavailableError):
        return 503, "model_unavailable"
    if isinstance(exc, ModelResponseError):
        return 502, "model_error"
    if isinstance(exc, ProbeError):
        return 422, "probe_failed"
    if isinstance(exc, (SceneDetectionError, FrameExtractionError)):
        return 422, "media_error"
    if isinstance(exc, InvalidInputError):
        return 400, "invalid_input"
    if isinstance(exc, (ClipCutError, IndexingError, StorageError)):
        return 500, "internal_error"
    return 500, "internal_error"


async def _scene_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, SceneSeekError)
    status_code, code = _classify(exc)
    return _json(status_code, code, str(exc) or code)


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = exc.errors()
    message = "invalid request"
    if errors:
        location = ".".join(str(part) for part in errors[0].get("loc", ()))
        detail = str(errors[0].get("msg", "invalid"))
        message = f"{location}: {detail}" if location else detail
    return _json(422, "validation_error", message)


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = "not_found" if exc.status_code == 404 else "http_error"
    return _json(exc.status_code, code, str(exc.detail))


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(SceneSeekError, _scene_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
