from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from sceneseek.api.jobs import JobScheduler
from sceneseek.domain.errors import IndexingError
from sceneseek.worker import tasks as worker_tasks
from sceneseek.worker.tasks import index_with_context, requeue_stuck_jobs


class FakeMetadata:
    def __init__(self, stuck: list[Any] | None = None) -> None:
        self.stuck = list(stuck or [])
        self.updates: list[tuple[str, dict[str, Any]]] = []

    async def list_stuck_videos(self, before: Any) -> list[Any]:
        return list(self.stuck)

    async def update_video(self, video_id: str, **fields: Any) -> None:
        self.updates.append((video_id, fields))


class FakeJson:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    async def get_json(self, path: str) -> dict[str, Any]:
        return self._payload


def _context(metadata: FakeMetadata, *, timeout_s: float = 1800.0) -> Any:
    index = SimpleNamespace(timeout_s=timeout_s, requeue_stale_s=600.0)
    vlm = SimpleNamespace(model="qwen2.5vl:7b", base_url="http://vlm")
    embed_server = SimpleNamespace(base_url="http://embed")
    asr = SimpleNamespace(enabled=False, base_url="http://asr")
    settings = SimpleNamespace(index=index, vlm=vlm, embed_server=embed_server, asr=asr)
    models = SimpleNamespace(
        vlm_client=FakeJson({"models": [{"name": "qwen2.5vl:7b"}]}),
        embed_client=FakeJson(
            {"status": "ok", "models": {"siglip": {"loaded": True}, "bge": {"loaded": True}}}
        ),
        asr_client=None,
    )
    return SimpleNamespace(settings=settings, metadata=metadata, models=models)


@pytest.mark.asyncio
async def test_scheduler_runs_runner_to_completion() -> None:
    metadata = FakeMetadata()
    scheduler = JobScheduler()
    seen: list[str] = []

    async def runner(ctx: Any, video_id: str) -> None:
        seen.append(video_id)

    task = scheduler.schedule(_context(metadata), "v1", runner)
    await task
    assert seen == ["v1"]
    assert metadata.updates == []
    assert scheduler.active == 0


@pytest.mark.asyncio
async def test_scheduler_marks_failed_on_exception() -> None:
    metadata = FakeMetadata()
    scheduler = JobScheduler()

    async def runner(ctx: Any, video_id: str) -> None:
        raise RuntimeError("boom")

    await scheduler.schedule(_context(metadata), "v1", runner)
    assert metadata.updates == [("v1", {"status": "failed", "error": "boom"})]


@pytest.mark.asyncio
async def test_scheduler_requeues_on_cancel() -> None:
    metadata = FakeMetadata()
    scheduler = JobScheduler()
    started = asyncio.Event()

    async def runner(ctx: Any, video_id: str) -> None:
        started.set()
        await asyncio.sleep(3600)

    task = scheduler.schedule(_context(metadata), "v1", runner)
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert metadata.updates == [("v1", {"status": "queued", "error": "cancelled during shutdown"})]


@pytest.mark.asyncio
async def test_scheduler_shutdown_cancels_active_tasks() -> None:
    metadata = FakeMetadata()
    scheduler = JobScheduler(shutdown_grace_s=1.0)

    async def runner(ctx: Any, video_id: str) -> None:
        await asyncio.sleep(3600)

    scheduler.schedule(_context(metadata), "v1", runner)
    await asyncio.sleep(0.01)
    assert scheduler.active == 1
    await scheduler.shutdown()
    assert scheduler.active == 0
    assert metadata.updates[0][1]["status"] == "queued"


@pytest.mark.asyncio
async def test_scheduler_serializes_jobs() -> None:
    metadata = FakeMetadata()
    scheduler = JobScheduler()
    running = 0
    peak = 0
    order: list[tuple[str, str]] = []

    async def runner(ctx: Any, video_id: str) -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        order.append(("start", video_id))
        await asyncio.sleep(0.02)
        order.append(("end", video_id))
        running -= 1

    first = scheduler.schedule(_context(metadata), "v1", runner)
    second = scheduler.schedule(_context(metadata), "v2", runner)
    await asyncio.gather(first, second)

    assert peak == 1
    assert order == [
        ("start", "v1"),
        ("end", "v1"),
        ("start", "v2"),
        ("end", "v2"),
    ]


@pytest.mark.asyncio
async def test_requeue_stuck_jobs_resets_old_rows() -> None:
    rows = [SimpleNamespace(id="v1", status="processing")]
    metadata = FakeMetadata(stuck=rows)
    requeued = await requeue_stuck_jobs(_context(metadata))
    assert requeued == ["v1"]
    assert metadata.updates == [("v1", {"status": "queued", "error": None})]


@pytest.mark.asyncio
async def test_index_timeout_marks_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = FakeMetadata()

    class SlowIndexer:
        async def index(self, video_id: str) -> Any:
            await asyncio.sleep(3600)

    monkeypatch.setattr(worker_tasks, "build_indexer", lambda ctx: SlowIndexer())
    with pytest.raises(IndexingError):
        await index_with_context(_context(metadata, timeout_s=0.01), "v1")
    assert metadata.updates == [
        ("v1", {"status": "failed", "error": "indexing timed out after 0s"})
    ]
