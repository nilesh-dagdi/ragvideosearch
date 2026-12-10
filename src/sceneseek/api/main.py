"""FastAPI application factory and middleware."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from sceneseek.api.deps import IndexRunner
from sceneseek.api.errors import install_error_handlers
from sceneseek.api.routes import clips, health, search, videos
from sceneseek.config import Settings
from sceneseek.deps import AppContext, build_context
from sceneseek.logging import configure_logging, set_correlation_id
from sceneseek.worker.tasks import index_with_context

logger = structlog.get_logger("sceneseek.api")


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
            configure_logging()
            resolved = await build_context(settings)
            owns_context = True
        app.state.context = resolved
        app.state.index_runner = index_runner or index_with_context
        try:
            yield
        finally:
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
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("http_request_failed", method=request.method, path=request.url.path)
            structlog.contextvars.clear_contextvars()
            raise
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            elapsed_ms=elapsed_ms,
        )
        response.headers["X-Request-ID"] = request_id
        structlog.contextvars.clear_contextvars()
        return response

    app.include_router(videos.router)
    app.include_router(search.router)
    app.include_router(clips.router)
    app.include_router(health.router)
    return app


app = create_app()
