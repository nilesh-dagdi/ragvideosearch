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
from typing import Any, Literal

import structlog
from pydantic import ValidationError

from sceneseek.domain.errors import ModelNotFoundError
from sceneseek.domain.models import Caption, RerankEvidence, RerankJudgment, SegmentFrames
from sceneseek.models.http import JsonPoster
from sceneseek.models.schema import caption_schema, rerank_schema

logger = structlog.get_logger(__name__)

_YES_TOKENS = {"yes", "true"}
_NO_TOKENS = {"no", "false"}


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


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _chat_logprob_entries(data: dict[str, object]) -> list[dict[str, object]]:
    message = data.get("message")
    if isinstance(message, dict):
        logprobs = message.get("logprobs")
        if isinstance(logprobs, list):
            return [entry for entry in logprobs if isinstance(entry, dict)]
        if isinstance(logprobs, dict):
            content = logprobs.get("content")
            if isinstance(content, list):
                return [entry for entry in content if isinstance(entry, dict)]
    logprobs = data.get("logprobs")
    if isinstance(logprobs, list):
        return [entry for entry in logprobs if isinstance(entry, dict)]
    if isinstance(logprobs, dict):
        content = logprobs.get("content")
        if isinstance(content, list):
            return [entry for entry in content if isinstance(entry, dict)]
    return []


def bool_probability_from_logprobs(entries: list[dict[str, object]]) -> float | None:
    """Derive P(match) from a boolean JSON token when both alternatives are visible."""
    for entry in entries:
        token = _norm_token(entry.get("token"))
        if token not in {"true", "false"}:
            continue
        options = entry.get("top_logprobs")
        if not isinstance(options, list) or len(options) < 2:
            continue
        p_yes = 0.0
        p_no = 0.0
        for option in options:
            if not isinstance(option, dict):
                continue
            option_token = _norm_token(option.get("token"))
            probability = _prob(option.get("logprob"))
            if option_token in _YES_TOKENS:
                p_yes += probability
            elif option_token in _NO_TOKENS:
                p_no += probability
        total = p_yes + p_no
        if total > 0:
            return _clamp01(p_yes / total)
    return None


def _evidence_from_payload(value: object) -> list[RerankEvidence]:
    if not isinstance(value, list):
        return []
    evidence: list[RerankEvidence] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        timestamp = _as_float(item.get("timestamp"))
        observation = item.get("observation")
        if timestamp is None or not isinstance(observation, str) or not observation.strip():
            continue
        try:
            evidence.append(
                RerankEvidence(
                    timestamp_s=max(0.0, timestamp),
                    observation=observation.strip()[:240],
                )
            )
        except ValueError:
            continue
        if len(evidence) >= 4:
            break
    return evidence


def _structured_judgment(content: object, logprobs: list[dict[str, object]]) -> RerankJudgment | None:
    if not isinstance(content, str) or not content.strip():
        return None
    try:
        payload = json.loads(_strip_fences(content))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    match = payload.get("match")
    confidence = _as_float(payload.get("confidence"))
    reason = payload.get("reason")
    evidence = _evidence_from_payload(payload.get("evidence"))
    if not isinstance(match, bool) or confidence is None or not isinstance(reason, str):
        return None

    logprob = bool_probability_from_logprobs(logprobs)
    probability = logprob if logprob is not None else _clamp01(confidence)
    source: Literal["logprob", "reported"] = "logprob" if logprob is not None else "reported"
    return RerankJudgment(
        status="ok" if match else "rejected",
        match=match,
        reported_confidence=_clamp01(confidence),
        probability=probability,
        probability_source=source,
        calibrated=False,
        reason=reason.strip()[:240],
        evidence=evidence,
    )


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
        rerank_structured_prompt: str = "",
        num_ctx: int = 8192,
        max_frames: int = 5,
        structured_max_frames: int = 12,
        concurrency: int = 1,
        keep_alive: str = "30m",
    ) -> None:
        self._client = client
        self._model = model
        self._caption_prompt = caption_prompt
        self._rerank_prompt = rerank_prompt
        self._rerank_structured_prompt = rerank_structured_prompt
        self._num_ctx = num_ctx
        self._max_frames = max_frames
        self._structured_max_frames = max(1, min(12, structured_max_frames))
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._keep_alive = keep_alive

    def _images(self, item: SegmentFrames) -> list[str]:
        frames = item.frames[: self._max_frames]
        return [base64.b64encode(frame.image_jpeg).decode("ascii") for frame in frames]

    def _rerank_images(self, item: SegmentFrames) -> list[tuple[float, str]]:
        frames = item.frames[: self._structured_max_frames]
        return [
            (
                float(frame.timestamp_s),
                base64.b64encode(frame.image_jpeg).decode("ascii"),
            )
            for frame in frames
        ]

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

    async def score_evidence(
        self,
        query: str,
        items: Sequence[SegmentFrames],
        *,
        rewrites: Sequence[str] = (),
    ) -> list[RerankJudgment]:
        async def run(item: SegmentFrames) -> RerankJudgment:
            async with self._semaphore:
                return await self._rerank_structured_one(query, item, rewrites)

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

    async def _rerank_structured_one(
        self,
        query: str,
        item: SegmentFrames,
        rewrites: Sequence[str],
    ) -> RerankJudgment:
        if not self._rerank_structured_prompt:
            score = await self._rerank_one(query, item)
            return RerankJudgment(
                status="ok" if score >= 0.5 else "rejected",
                match=score >= 0.5,
                reported_confidence=None,
                probability=score,
                probability_source="logprob" if score not in {0.0, 1.0} else "reported",
                calibrated=False,
                reason="legacy single-token rerank fallback",
            )
        frames = self._rerank_images(item)
        if not frames:
            return RerankJudgment(status="missing_frames", error="no frames supplied")
        timestamps = ", ".join(f"{timestamp:.1f}s" for timestamp, _ in frames)
        rewrite_text = ", ".join(rewrite for rewrite in rewrites if rewrite and rewrite != query)
        prompt = (
            self._rerank_structured_prompt.replace("{query}", query.strip())
            .replace("{rewrites}", rewrite_text or "none")
            .replace("{start_s}", f"{item.start_s:.1f}")
            .replace("{end_s}", f"{item.end_s:.1f}")
            .replace("{timestamps}", timestamps)
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image for _, image in frames],
                }
            ],
            "stream": False,
            "format": rerank_schema(),
            "logprobs": True,
            "top_logprobs": 5,
            "keep_alive": self._keep_alive,
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": 320,
                "temperature": 0,
            },
        }
        try:
            data = await self._client.post_json("/api/chat", payload)
        except ModelNotFoundError:
            raise
        except Exception as exc:
            logger.warning("structured_rerank_request_failed", segment=item.index, error=str(exc))
            failure = f"{type(exc).__name__} {exc}".lower()
            return RerankJudgment(
                status="timeout" if "timeout" in failure else "error",
                error=str(exc),
            )
        raw_message = data.get("message")
        message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}
        judgment = _structured_judgment(message.get("content"), _chat_logprob_entries(data))
        if judgment is not None:
            return judgment
        logger.warning("structured_rerank_invalid_json", segment=item.index)
        return RerankJudgment(
            status="malformed",
            error="structured reranker returned invalid JSON",
        )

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
