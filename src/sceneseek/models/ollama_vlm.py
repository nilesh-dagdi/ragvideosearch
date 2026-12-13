"""Ollama-backed VLM adapter: structured captioning + graded reranking.

Both features share one model (Qwen2.5-VL). Captioning uses Ollama's
JSON-schema ``format``; reranking uses token logprobs (verified on Ollama
0.16.1) to produce a probability that the model answers "yes".
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
from collections.abc import Sequence
from typing import Any

import structlog
from pydantic import ValidationError

from sceneseek.domain.errors import ModelNotFoundError
from sceneseek.domain.models import Caption, SegmentFrames
from sceneseek.models.http import JsonPoster
from sceneseek.models.schema import caption_schema

logger = structlog.get_logger(__name__)

_YES_TOKENS = {"yes"}
_NO_TOKENS = {"no"}


def _norm_token(token: object) -> str:
    if not isinstance(token, str):
        return ""
    return token.strip().lower().strip(" .,!?:;\"'()[]")


def _prob(logprob: object) -> float:
    try:
        return math.exp(float(logprob))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0.0


def yes_score_from_logprobs(entry: dict[str, Any]) -> float | None:
    """Return P(yes) / (P(yes) + P(no)) from an Ollama token logprob entry."""
    options = entry.get("top_logprobs")
    if not isinstance(options, list) or not options:
        return None
    p_yes = 0.0
    p_no = 0.0
    for option in options:
        if not isinstance(option, dict):
            continue
        token = _norm_token(option.get("token"))
        probability = _prob(option.get("logprob"))
        if token in _YES_TOKENS:
            p_yes += probability
        elif token in _NO_TOKENS:
            p_no += probability
    total = p_yes + p_no
    if total <= 0.0:
        return None
    return p_yes / total


def text_score(answer: str) -> float:
    normalized = answer.strip().lower()
    if normalized.startswith("yes"):
        return 1.0
    return 0.0


def _strip_fences(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: -len("```")]
    return text.strip()


class OllamaVLM:
    def __init__(
        self,
        client: JsonPoster,
        *,
        model: str,
        caption_prompt: str,
        rerank_prompt: str,
        num_ctx: int = 8192,
        max_frames: int = 5,
        concurrency: int = 1,
        keep_alive: str = "30m",
    ) -> None:
        self._client = client
        self._model = model
        self._caption_prompt = caption_prompt
        self._rerank_prompt = rerank_prompt
        self._num_ctx = num_ctx
        self._max_frames = max_frames
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._keep_alive = keep_alive

    def _images(self, item: SegmentFrames) -> list[str]:
        frames = item.frames[: self._max_frames]
        return [base64.b64encode(frame.image_jpeg).decode("ascii") for frame in frames]

    async def caption(self, segments: Sequence[SegmentFrames]) -> list[Caption | None]:
        async def run(segment: SegmentFrames) -> Caption | None:
            async with self._semaphore:
                return await self._caption_one(segment)

        return list(await asyncio.gather(*(run(segment) for segment in segments)))

    async def score(self, query: str, items: Sequence[SegmentFrames]) -> list[float]:
        async def run(item: SegmentFrames) -> float:
            async with self._semaphore:
                return await self._rerank_one(query, item)

        return list(await asyncio.gather(*(run(item) for item in items)))

    async def _caption_one(self, segment: SegmentFrames) -> Caption | None:
        images = self._images(segment)
        if not images:
            return None
        prompt = (
            f"{self._caption_prompt}\n\nThe {len(images)} frames are shown in chronological order."
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt, "images": images}],
            "stream": False,
            "format": caption_schema(),
            "keep_alive": self._keep_alive,
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": 512,
                "temperature": 0,
            },
        }
        try:
            data = await self._client.post_json("/api/chat", payload)
        except ModelNotFoundError:
            raise
        except Exception as exc:
            logger.warning("caption_request_failed", segment=segment.index, error=str(exc))
            return None
        content = data.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            logger.warning("caption_empty", segment=segment.index)
            return None
        try:
            return Caption.model_validate_json(_strip_fences(content))
        except (ValidationError, json.JSONDecodeError) as exc:
            logger.warning("caption_invalid_json", segment=segment.index, error=str(exc))
            return None

    async def _rerank_one(self, query: str, item: SegmentFrames) -> float:
        images = self._images(item)
        if not images:
            return 0.0
        prompt = (
            self._rerank_prompt.replace("{query}", query.strip())
            + f"\n\nThe {len(images)} frames are shown in chronological order."
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "images": images,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 5,
            "keep_alive": self._keep_alive,
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": 1,
                "temperature": 0,
            },
        }
        try:
            data = await self._client.post_json("/api/generate", payload)
        except ModelNotFoundError:
            raise
        except Exception as exc:
            logger.warning("rerank_request_failed", segment=item.index, error=str(exc))
            return 0.0
        entries = data.get("logprobs")
        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
            score = yes_score_from_logprobs(entries[0])
            if score is not None:
                return score
        answer = data.get("response")
        if isinstance(answer, str):
            return text_score(answer)
        return 0.0
