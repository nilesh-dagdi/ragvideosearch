"""FastAPI application factory and middleware."""

from __future__ import annotations

import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response

from sceneseek.api.deps import IndexRunner
from sceneseek.api.errors import install_error_handlers
from sceneseek.api.jobs import JobScheduler
from sceneseek.api.routes import clips, health, search, videos
from sceneseek.config import Settings, get_settings
from sceneseek.deps import AppContext, build_context
from sceneseek.logging import configure_logging, set_correlation_id
from sceneseek.metrics import observe_http
from sceneseek.worker.tasks import index_with_context, requeue_stuck_jobs

logger = structlog.get_logger("sceneseek.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"

_MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def declared_content_too_large(content_length: str | None, max_bytes: int) -> bool:
    """True when the client declares a multipart body above the upload cap."""
    if not content_length:
        return False
    try:
        declared = int(content_length)
    except (TypeError, ValueError):
        return False
    return declared > max_bytes + _MULTIPART_OVERHEAD_BYTES


def create_app(
    *,
    settings: Settings | None = None,
    context: AppContext | None = None,
    index_runner: IndexRunner | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = context
        owns_context = False
        if resolved is None:
            resolved_settings = settings or get_settings()
            configure_logging(log_file=resolved_settings.data_dir / "logs" / "sceneseek.log")
            resolved = await build_context(resolved_settings)
            owns_context = True
        app.state.context = resolved
        if owns_context:
            tmp_dir = resolved.settings.data_dir / "tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tempfile.tempdir = str(tmp_dir)
        app.state.index_runner = index_runner or index_with_context
        scheduler = JobScheduler()
        app.state.scheduler = scheduler
        try:
            requeued = await requeue_stuck_jobs(resolved)
            for video_id in requeued:
                scheduler.schedule(resolved, video_id, app.state.index_runner)
            yield
        finally:
            await scheduler.shutdown()
            if owns_context:
                await resolved.aclose()

    app = FastAPI(title="SceneSeek", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    install_error_handlers(app)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        set_correlation_id(request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        response: Response | None = None
        if request.method == "POST" and request.url.path == "/videos":
            context = getattr(request.app.state, "context", None)
            if context is not None:
                max_mb = context.settings.limits.max_upload_mb
                declared = request.headers.get("content-length")
                if declared_content_too_large(declared, max_mb * 1024 * 1024):
                    logger.warning(
                        "upload_rejected_too_large",
                        content_length=declared,
                        max_mb=max_mb,
                    )
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "code": "upload_too_large",
                                "message": f"upload exceeds {max_mb} MB",
                            }
                        },
                    )
        if response is None:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception(
                    "http_request_failed", method=request.method, path=request.url.path
                )
                structlog.contextvars.clear_contextvars()
                raise
        assert response is not None
        elapsed = time.perf_counter() - started
        elapsed_ms = round(elapsed * 1000, 1)
        route = request.scope.get("route")
        path_label = getattr(route, "path", None) or "unmatched"
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            elapsed_ms=elapsed_ms,
        )
        observe_http(request.method, path_label, response.status_code, elapsed)
        response.headers["X-Request-ID"] = request_id
        structlog.contextvars.clear_contextvars()
        return response

    app.include_router(videos.router)
    app.include_router(search.router)
    app.include_router(clips.router)
    app.include_router(health.router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    return app


app = create_app()
