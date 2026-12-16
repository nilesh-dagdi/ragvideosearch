from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from numpy.typing import NDArray

from sceneseek.api.main import create_app
from sceneseek.config import Settings
from sceneseek.domain.models import Caption
from sceneseek.models.fakes import FakeCaptioner, FakeImageEmbedder, FakeReranker, FakeTextEmbedder
from sceneseek.store.files import FileStore
from sceneseek.store.metadata import MetadataStore
from sceneseek.store.vector import SegmentHit


class FakeVectors:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.ping_result = True
        self.hits: list[SegmentHit] = []
        self.speech_calls = 0

    async def search_segments(self, **_: Any) -> list[SegmentHit]:
        return list(self.hits)

    async def search_segments_by(
        self, *, using: str, vector: NDArray[np.float32], **_: Any
    ) -> list[SegmentHit]:
        return list(self.hits)

    async def search_frames(self, **_: Any) -> list[Any]:
        return []

    async def count_segments(self, **_: Any) -> int:
        return len(self.hits)

    async def count_frames(self, **_: Any) -> int:
        return 0

    async def search_speech(self, **_: Any) -> list[Any]:
        self.speech_calls += 1
        return []

    async def count_speech(self, **_: Any) -> int:
        return 0

    async def delete_video(self, video_id: str) -> None:
        self.deleted.append(video_id)

    async def ping(self) -> bool:
        return self.ping_result

    async def aclose(self) -> None:
        return None


class FakeHttp:
    def __init__(self, ok: bool = True, payload: dict[str, Any] | None = None) -> None:
        self.ok = ok
        self.payload = payload
        self.paths: list[str] = []

    async def get_json(self, path: str) -> dict[str, Any]:
        self.paths.append(path)
        if not self.ok:
            raise RuntimeError(f"unavailable: {path}")
        if self.payload is not None:
            return self.payload
        if path == "/api/tags":
            return {"models": [{"name": "qwen2.5vl:7b"}]}
        if path == "/health":
            return {
                "status": "ok",
                "models": {"siglip": {"loaded": True}, "bge": {"loaded": True}},
            }
        return {}


class FakeModels:
    def __init__(self) -> None:
        self.image_embedder = FakeImageEmbedder()
        self.text_embedder = FakeTextEmbedder()
        self.captioner = FakeCaptioner()
        self.reranker = FakeReranker()
        self.speech_translator = None
        self.caption_prompt_version = "test"
        self.embed_client = FakeHttp()
        self.vlm_client = FakeHttp()

    async def aclose(self) -> None:
        return None


@dataclass
class ApiEnv:
    client: AsyncClient
    context: Any
    vectors: FakeVectors
    calls: list[str]
    models: FakeModels


@pytest.fixture
async def api(settings: Settings) -> AsyncIterator[ApiEnv]:
    files = FileStore(
        settings.data_dir,
        allowed_ext=settings.limits.allowed_ext,
        max_bytes=settings.limits.max_upload_mb * 1024 * 1024,
    )
    metadata = MetadataStore(settings.db_path)
    vectors = FakeVectors()
    models = FakeModels()
    context = SimpleNamespace(
        settings=settings,
        files=files,
        metadata=metadata,
        vectors=vectors,
        models=models,
    )
    calls: list[str] = []

    async def runner(ctx: Any, video_id: str) -> None:
        calls.append(video_id)
        await ctx.metadata.update_video(
            video_id,
            status="ready",
            index_version="test-v1",
            segments_total=1,
            segments_done=1,
        )

    app = create_app(context=context, index_runner=runner)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield ApiEnv(client, context, vectors, calls, models)
    metadata.close()


async def _upload(env: ApiEnv, sample_video: Path) -> str:
    data = sample_video.read_bytes()
    response = await env.client.post("/videos", files={"file": ("sample.mp4", data, "video/mp4")})
    assert response.status_code == 202, response.text
    video_id = response.json()["video_id"]
    assert response.json()["status"] == "queued"
    for _ in range(200):
        row = await env.context.metadata.get_video(video_id)
        if row is not None and row.status == "ready":
            break
        await asyncio.sleep(0.01)
    return video_id


async def test_upload_lists_and_reports_status(api: ApiEnv, sample_video: Path) -> None:
    video_id = await _upload(api, sample_video)
    assert api.calls == [video_id]

    status = await api.client.get(f"/videos/{video_id}")
    assert status.status_code == 200
    body = status.json()
    assert body["status"] == "ready"
    assert body["filename"] == "sample.mp4"
    assert body["index_version"] == "test-v1"
    assert body["duration_s"] == pytest.approx(10.0, abs=0.3)

    listing = await api.client.get("/videos")
    assert listing.status_code == 200
    assert [row["id"] for row in listing.json()] == [video_id]

    missing = await api.client.get("/videos/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


async def test_upload_rejects_oversized_body_before_parsing(api: ApiEnv) -> None:
    original = api.context.settings.limits.max_upload_mb
    api.context.settings.limits.max_upload_mb = 1
    try:
        payload = b"0" * (3 * 1024 * 1024)
        response = await api.client.post(
            "/videos", files={"file": ("big.mp4", payload, "video/mp4")}
        )
    finally:
        api.context.settings.limits.max_upload_mb = original

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "upload_too_large"
    assert api.calls == []


async def test_delete_removes_vectors_files_and_rows(api: ApiEnv, sample_video: Path) -> None:
    video_id = await _upload(api, sample_video)
    row = await api.context.metadata.get_video(video_id)
    assert row is not None
    source = api.context.files.resolve(row.path)
    assert source.is_file()

    response = await api.client.delete(f"/videos/{video_id}")
    assert response.status_code == 204
    assert api.vectors.deleted == [video_id]
    assert await api.context.metadata.get_video(video_id) is None
    assert not source.exists()

    again = await api.client.delete(f"/videos/{video_id}")
    assert again.status_code == 404


async def test_search_returns_hits(api: ApiEnv) -> None:
    api.vectors.hits = [
        SegmentHit(
            segment_id="seg-1",
            video_id="vid-1",
            index=0,
            start_s=0.0,
            end_s=3.0,
            score=0.9,
            caption=Caption(summary="a boy cries in the rain", mood="sad"),
        )
    ]
    response = await api.client.post(
        "/search", json={"query": "sad boy", "rerank": False, "top_k": 5}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == "sad boy"
    assert len(body["results"]) == 1
    hit = body["results"][0]
    assert hit["segment_id"] == "seg-1"
    assert hit["caption"]["summary"] == "a boy cries in the rain"
    assert "fusion" in hit["matched_by"]


async def test_search_validation_and_missing_video(api: ApiEnv) -> None:
    blank = await api.client.post("/search", json={"query": "   "})
    assert blank.status_code == 400
    assert blank.json()["error"]["code"] == "invalid_input"

    unknown = await api.client.post(
        "/search", json={"query": "anything", "video_id": "nope", "rerank": False}
    )
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "not_found"


async def test_clip_streams_and_supports_range(api: ApiEnv, sample_video: Path) -> None:
    video_id = await _upload(api, sample_video)

    full = await api.client.get(f"/clips/{video_id}", params={"start": 2.0, "end": 4.0})
    assert full.status_code == 200, full.text
    assert full.headers["content-type"] == "video/mp4"
    assert len(full.content) > 100

    ranged = await api.client.get(
        f"/clips/{video_id}",
        params={"start": 2.0, "end": 4.0},
        headers={"Range": "bytes=0-99"},
    )
    assert ranged.status_code == 206
    assert len(ranged.content) == 100
    assert ranged.headers["content-range"].startswith("bytes 0-99/")


async def test_health_reports_dependencies(api: ApiEnv) -> None:
    healthy = await api.client.get("/health")
    assert healthy.status_code == 200
    body = healthy.json()
    assert body["status"] == "ok"
    assert body["qdrant"] is True
    assert body["embed_server"] is True
    assert body["ollama"] is True
    assert body["vlm_model_present"] is True
    assert body["vlm_model"] == "qwen2.5vl:7b"
    assert api.models.embed_client.paths == ["/health"]
    assert api.models.vlm_client.paths == ["/api/tags"]

    api.vectors.ping_result = False
    degraded = await api.client.get("/health")
    assert degraded.json()["status"] == "degraded"
    assert degraded.json()["qdrant"] is False


async def test_health_degrades_when_vlm_model_missing(api: ApiEnv) -> None:
    api.models.vlm_client.payload = {"models": []}
    response = await api.client.get("/health")
    body = response.json()
    assert body["status"] == "degraded"
    assert body["ollama"] is True
    assert body["vlm_model_present"] is False


async def test_upload_rejects_unsupported_type(api: ApiEnv) -> None:
    response = await api.client.post(
        "/videos", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media"


async def test_upload_rejects_invalid_video(api: ApiEnv) -> None:
    response = await api.client.post(
        "/videos", files={"file": ("broken.mp4", b"not a video", "video/mp4")}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "probe_failed"
    assert api.calls == []


async def test_ui_is_served(api: ApiEnv) -> None:
    index = await api.client.get("/")
    assert index.status_code == 200
    assert "text/html" in index.headers["content-type"]
    assert "SceneSeek" in index.text

    script = await api.client.get("/static/app.js")
    assert script.status_code == 200

    favicon = await api.client.get("/favicon.ico")
    assert favicon.status_code == 204


async def test_request_id_header_is_echoed_or_generated(api: ApiEnv) -> None:
    response = await api.client.get("/health", headers={"x-request-id": "abc123"})
    assert response.headers["x-request-id"] == "abc123"

    generated = await api.client.get("/health")
    assert generated.headers["x-request-id"]


async def test_metrics_endpoint_exposes_prometheus_text(api: ApiEnv) -> None:
    await api.client.get("/health")
    response = await api.client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    body = response.text
    assert "sceneseek_http_requests_total" in body
    assert 'path="/health"' in body


def _dummy(sequence: Sequence[float] | None = None) -> NDArray[np.float32]:
    return np.zeros((0, 16), dtype=np.float32)
