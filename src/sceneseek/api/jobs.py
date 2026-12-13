"""Tracked background indexing jobs with timeouts and graceful shutdown."""

from __future__ import annotations

import asyncio

import structlog

from sceneseek.api.deps import IndexRunner
from sceneseek.deps import AppContext

logger = structlog.get_logger("sceneseek.jobs")


class JobScheduler:
    """Runs indexing jobs as tracked tasks so they can be cancelled on shutdown.

    The per-job timeout lives in :func:`sceneseek.worker.tasks.index_with_context`;
    the scheduler only owns cancellation and final status bookkeeping.
    """

    def __init__(self, *, shutdown_grace_s: float = 10.0, max_active: int = 1) -> None:
        self._tasks: set[asyncio.Task[None]] = set()
        self._shutdown_grace_s = shutdown_grace_s
        self._semaphore = asyncio.Semaphore(max(1, max_active))

    @property
    def active(self) -> int:
        return len(self._tasks)

    def schedule(
        self, context: AppContext, video_id: str, runner: IndexRunner
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(self._run(context, video_id, runner))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _run(self, context: AppContext, video_id: str, runner: IndexRunner) -> None:
        try:
            async with self._semaphore:
                await runner(context, video_id)
        except asyncio.CancelledError:
            logger.info("index_cancelled", video_id=video_id)
            await self._mark(context, video_id, "queued", "cancelled during shutdown")
            raise
        except Exception as exc:
            logger.exception("index_failed", video_id=video_id, error=str(exc))
            await self._mark(context, video_id, "failed", str(exc)[:500])

    async def _mark(self, context: AppContext, video_id: str, status: str, error: str) -> None:
        try:
            await context.metadata.update_video(video_id, status=status, error=error)
        except Exception:  # pragma: no cover - best-effort status write
            logger.exception("index_status_write_failed", video_id=video_id)

    async def shutdown(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if not tasks:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True), timeout=self._shutdown_grace_s
            )
        except TimeoutError:  # pragma: no cover - hard hang
            logger.warning("index_shutdown_timeout", active=len(self._tasks))
