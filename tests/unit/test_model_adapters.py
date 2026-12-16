from __future__ import annotations

import json
import math
from typing import Any

import httpx
import numpy as np
import pytest

from sceneseek.domain.errors import ModelNotFoundError, ModelResponseError
from sceneseek.domain.models import Frame, SegmentFrames
from sceneseek.models.bge import RemoteBgeEmbedder
from sceneseek.models.http import RemoteHttpClient
from sceneseek.models.ollama_vlm import (
    OllamaVLM,
    text_score,
    yes_score_from_logprobs,
)
from sceneseek.models.prompts import prompt_version
from sceneseek.models.schema import caption_schema
from sceneseek.models.siglip import RemoteSiglipEmbedder


class StubPoster:
    def __init__(self, responses: dict[str, Any]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((path, payload))
        value = self._responses[path]
        if isinstance(value, list):
            return value.pop(0)
        return value


class RaisingPoster:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise self._exc


def _segment(index: int = 0) -> SegmentFrames:
    return SegmentFrames(
        video_id="v1",
        index=index,
        start_s=0.0,
        end_s=3.0,
        frames=(Frame(0.5, b"jpeg-a"), Frame(1.5, b"jpeg-b")),
    )


def _caption_json() -> str:
    return json.dumps(
        {
            "summary": "A red screen.",
            "actions": [],
            "objects": [],
            "scene": "studio",
            "people": [],
            "mood": "neutral",
            "tags": ["red"],
        }
    )


def _yes_no_logprobs(p_yes: float = 0.9) -> dict[str, Any]:
    return {
        "token": "Yes",
        "logprob": math.log(0.9),
        "top_logprobs": [
            {"token": "Yes", "logprob": math.log(p_yes)},
            {"token": "No", "logprob": math.log(1 - p_yes)},
        ],
    }


@pytest.mark.asyncio
async def test_siglip_normalizes_and_sends_batch_size() -> None:
    stub = StubPoster({"/embed/visual-images": {"vectors": [[3.0, 4.0], [0.0, 5.0]]}})
    embedder = RemoteSiglipEmbedder(stub, batch_size=8, dim=2)

    matrix = await embedder.embed_images([b"a", b"b"])

    assert matrix.shape == (2, 2)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    _, payload = stub.calls[0]
    assert payload["batch_size"] == 8
    assert len(payload["images"]) == 2


@pytest.mark.asyncio
async def test_siglip_empty_input_skips_request() -> None:
    stub = StubPoster({})
    embedder = RemoteSiglipEmbedder(stub, dim=4)
    matrix = await embedder.embed_images([])
    assert matrix.shape == (0, 4)
    assert stub.calls == []


@pytest.mark.asyncio
async def test_siglip_rejects_wrong_dim() -> None:
    stub = StubPoster({"/embed/visual-text": {"vectors": [[1.0, 2.0, 3.0]]}})
    embedder = RemoteSiglipEmbedder(stub, dim=2)
    with pytest.raises(ModelResponseError):
        await embedder.embed_text(["hello"])


@pytest.mark.asyncio
async def test_bge_normalizes() -> None:
    stub = StubPoster({"/embed/text": {"vectors": [[0.0, 9.0]]}})
    embedder = RemoteBgeEmbedder(stub, dim=2)
    matrix = await embedder.embed(["hello"])
    assert matrix.shape == (1, 2)
    assert np.allclose(matrix[0], [0.0, 1.0])


def test_yes_score_from_logprobs_is_graded() -> None:
    score = yes_score_from_logprobs(_yes_no_logprobs(0.9))
    assert score is not None
    assert score == pytest.approx(0.9, abs=1e-6)
    low = yes_score_from_logprobs(_yes_no_logprobs(0.1))
    assert low == pytest.approx(0.1, abs=1e-6)


def test_yes_score_missing_top_logprobs() -> None:
    assert yes_score_from_logprobs({"token": "Yes", "logprob": -0.1}) is None


def test_text_score() -> None:
    assert text_score("yes") == 1.0
    assert text_score(" Yes.") == 1.0
    assert text_score("No") == 0.0
    assert text_score("sorry") == 0.0


@pytest.mark.asyncio
async def test_ollama_caption_parses_structured_output() -> None:
    stub = StubPoster({"/api/chat": {"message": {"content": _caption_json()}}})
    vlm = OllamaVLM(stub, model="m", caption_prompt="cap", rerank_prompt="re")

    captions = await vlm.caption([_segment()])

    assert captions[0] is not None
    assert captions[0].summary == "A red screen."
    path, payload = stub.calls[0]
    assert path == "/api/chat"
    assert payload["format"]["type"] == "object"
    assert payload["options"]["num_ctx"] == 8192
    assert payload["options"]["num_predict"] == 512
    assert len(payload["messages"][0]["images"]) == 2


@pytest.mark.asyncio
async def test_ollama_caption_strips_code_fences() -> None:
    content = f"```json\n{_caption_json()}\n```"
    stub = StubPoster({"/api/chat": {"message": {"content": content}}})
    vlm = OllamaVLM(stub, model="m", caption_prompt="cap", rerank_prompt="re")
    captions = await vlm.caption([_segment()])
    assert captions[0] is not None


@pytest.mark.asyncio
async def test_ollama_caption_invalid_json_returns_none() -> None:
    stub = StubPoster({"/api/chat": {"message": {"content": "not json"}}})
    vlm = OllamaVLM(stub, model="m", caption_prompt="cap", rerank_prompt="re")
    captions = await vlm.caption([_segment()])
    assert captions == [None]


@pytest.mark.asyncio
async def test_ollama_caption_request_error_returns_none() -> None:
    poster = RaisingPoster(httpx.ReadTimeout("slow caption"))
    vlm = OllamaVLM(poster, model="m", caption_prompt="cap", rerank_prompt="re")
    assert await vlm.caption([_segment()]) == [None]


def test_http_client_detects_missing_model() -> None:
    response = httpx.Response(404, text='{"error":"model \'qwen2.5vl:7b\' not found"}')
    with pytest.raises(ModelNotFoundError):
        RemoteHttpClient._parse(response, "/api/chat")


@pytest.mark.asyncio
async def test_ollama_caption_missing_model_is_fatal() -> None:
    poster = RaisingPoster(ModelNotFoundError("model missing"))
    vlm = OllamaVLM(poster, model="m", caption_prompt="cap", rerank_prompt="re")
    with pytest.raises(ModelNotFoundError):
        await vlm.caption([_segment()])


@pytest.mark.asyncio
async def test_ollama_rerank_request_error_returns_zero() -> None:
    poster = RaisingPoster(httpx.ReadTimeout("slow rerank"))
    vlm = OllamaVLM(poster, model="m", caption_prompt="cap", rerank_prompt="Q: {query}")
    assert await vlm.score("x", [_segment()]) == [0.0]


@pytest.mark.asyncio
async def test_ollama_rerank_missing_model_is_fatal() -> None:
    poster = RaisingPoster(ModelNotFoundError("model missing"))
    vlm = OllamaVLM(poster, model="m", caption_prompt="cap", rerank_prompt="Q: {query}")
    with pytest.raises(ModelNotFoundError):
        await vlm.score("x", [_segment()])


def test_caption_schema_bounds_arrays() -> None:
    properties = caption_schema()["properties"]
    assert properties["actions"]["maxItems"] == 8
    assert properties["objects"]["maxItems"] == 12
    assert properties["people"]["maxItems"] == 6
    assert properties["tags"]["maxItems"] == 12


@pytest.mark.asyncio
async def test_ollama_rerank_uses_logprobs() -> None:
    stub = StubPoster({"/api/generate": {"response": "Yes", "logprobs": [_yes_no_logprobs(0.8)]}})
    vlm = OllamaVLM(stub, model="m", caption_prompt="cap", rerank_prompt="Query: {query}")

    scores = await vlm.score("a red screen", [_segment(), _segment(1)])

    assert len(scores) == 2
    assert all(score == pytest.approx(0.8, abs=1e-6) for score in scores)
    _, payload = stub.calls[0]
    assert "a red screen" in payload["prompt"]
    assert "{query}" not in payload["prompt"]


@pytest.mark.asyncio
async def test_ollama_rerank_falls_back_to_text() -> None:
    stub = StubPoster({"/api/generate": {"response": "No"}})
    vlm = OllamaVLM(stub, model="m", caption_prompt="cap", rerank_prompt="Q: {query}")
    scores = await vlm.score("x", [_segment()])
    assert scores == [0.0]


@pytest.mark.asyncio
async def test_ollama_rerank_without_frames_is_zero() -> None:
    stub = StubPoster({})
    vlm = OllamaVLM(stub, model="m", caption_prompt="cap", rerank_prompt="Q: {query}")
    empty = SegmentFrames("v1", 0, 0.0, 1.0, ())
    assert await vlm.score("x", [empty]) == [0.0]
    assert await vlm.caption([empty]) == [None]
    assert stub.calls == []


def test_prompt_version_is_stable() -> None:
    version = prompt_version("caption_v1")
    assert version.startswith("caption_v1-")
    assert version == prompt_version("caption_v1")


def _structured_rerank_content() -> str:
    return json.dumps(
        {
            "match": True,
            "confidence": 0.91,
            "reason": "A red object is clearly visible.",
            "evidence": [
                {
                    "timestamp": 1.2,
                    "observation": "A red object is visible on the ground.",
                }
            ],
        }
    )


@pytest.mark.asyncio
async def test_ollama_structured_rerank_prefers_boolean_logprobs() -> None:
    response = {
        "message": {
            "content": _structured_rerank_content(),
            "logprobs": [
                {
                    "token": "true",
                    "logprob": math.log(0.92),
                    "top_logprobs": [
                        {"token": "true", "logprob": math.log(0.92)},
                        {"token": "false", "logprob": math.log(0.08)},
                    ],
                }
            ],
        }
    }
    stub = StubPoster({"/api/chat": response})
    vlm = OllamaVLM(
        stub,
        model="m",
        caption_prompt="cap",
        rerank_prompt="r",
        rerank_structured_prompt="Query: {query}",
    )

    judgments = await vlm.score_evidence("a red screen", [_segment()])
    judgment = judgments[0]
    assert judgment.status == "ok"
    assert judgment.match is True
    assert judgment.probability == pytest.approx(0.92)
    assert judgment.probability_source == "logprob"
    assert judgment.calibrated is False
    assert judgment.evidence[0].timestamp_s == pytest.approx(1.2)
    path, payload = stub.calls[0]
    assert path == "/api/chat"
    assert payload["format"]["properties"]["match"]["type"] == "boolean"
    assert payload["logprobs"] is True
    assert len(payload["messages"][0]["images"]) == 2


@pytest.mark.asyncio
async def test_ollama_structured_rerank_reports_model_confidence_as_uncalibrated() -> None:
    stub = StubPoster({"/api/chat": {"message": {"content": _structured_rerank_content()}}})
    vlm = OllamaVLM(
        stub,
        model="m",
        caption_prompt="cap",
        rerank_prompt="r",
        rerank_structured_prompt="Query: {query}",
    )

    judgment = (await vlm.score_evidence("a red screen", [_segment()]))[0]
    assert judgment.probability == pytest.approx(0.91)
    assert judgment.probability_source == "reported"
    assert judgment.calibrated is False


@pytest.mark.asyncio
async def test_ollama_structured_rerank_malformed_output_is_not_rejection() -> None:
    stub = StubPoster({"/api/chat": {"message": {"content": "not json"}}})
    vlm = OllamaVLM(
        stub,
        model="m",
        caption_prompt="cap",
        rerank_prompt="r",
        rerank_structured_prompt="Query: {query}",
    )

    judgment = (await vlm.score_evidence("a red screen", [_segment()]))[0]
    assert judgment.status == "malformed"
    assert judgment.match is None


@pytest.mark.asyncio
async def test_ollama_structured_rerank_timeout_is_error() -> None:
    poster = RaisingPoster(httpx.ReadTimeout("slow structured rerank"))
    vlm = OllamaVLM(
        poster,
        model="m",
        caption_prompt="cap",
        rerank_prompt="r",
        rerank_structured_prompt="Query: {query}",
    )

    judgment = (await vlm.score_evidence("a red screen", [_segment()]))[0]
    assert judgment.status == "timeout"
    assert judgment.match is None


@pytest.mark.asyncio
async def test_ollama_structured_rerank_without_frames_does_not_call_model() -> None:
    stub = StubPoster({})
    vlm = OllamaVLM(
        stub,
        model="m",
        caption_prompt="cap",
        rerank_prompt="r",
        rerank_structured_prompt="Query: {query}",
    )
    empty = SegmentFrames("v1", 0, 0.0, 1.0, ())

    judgment = (await vlm.score_evidence("a red screen", [empty]))[0]
    assert judgment.status == "missing_frames"
    assert stub.calls == []
