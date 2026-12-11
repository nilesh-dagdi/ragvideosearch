"""FastAPI dependencies backed by the application lifespan context."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, cast

from fastapi import Request

from sceneseek.config import Settings
from sceneseek.deps import AppContext

if TYPE_CHECKING:  # pragma: no cover
    from sceneseek.api.jobs import JobScheduler

IndexRunner = Callable[[AppContext, str], Awaitable[object]]


def get_context(request: Request) -> AppContext:
    return cast(AppContext, request.app.state.context)


def get_settings(request: Request) -> Settings:
    return get_context(request).settings


def get_index_runner(request: Request) -> IndexRunner:
    return cast(IndexRunner, request.app.state.index_runner)


def get_scheduler(request: Request) -> JobScheduler:
    return cast("JobScheduler", request.app.state.scheduler)
