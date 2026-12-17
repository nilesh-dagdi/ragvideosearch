from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import structlog

from sceneseek.models.base import SpeechQueryType, SpeechQueryUnderstanding
from sceneseek.models.http import JsonPoster
from sceneseek.models.ollama_vlm import text_score, yes_score_from_logprobs
from sceneseek.models.schema import speech_query_schema
from sceneseek.pipeline.speech_aliases import speech_query_expansions

logger = structlog.get_logger(__name__)

_ALLOWED_QUERY_TYPES = {"quote", "phrase_intent", "topic"}


def _strip_fences(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return stripped


def _cache_path(cache_dir: Path | None, namespace: str, key: str) -> Path | None:
    if cache_dir is None:
        return None
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return cache_dir / "speech_v2" / namespace / f"{digest}.json"


def _read_cache(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write_cache(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        return


def _string_list(value: object, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in result:
            result.append(cleaned)
        if len(result) >= limit:
            break
    return result


class OllamaSpeechQueryUnderstanding:
    def __init__(
        self,
        client: JsonPoster,
        *,
        model: str,
        prompt: str,
        prompt_version: str,
        keep_alive: str = "30m",
        num_ctx: int = 8192,
        cache_dir: Path | None = None,
        static_hints: bool = True,
    ) -> None:
        self._client = client
        self._model = model
        self._prompt = prompt
        self._prompt_version = prompt_version
        self._keep_alive = keep_alive
        self._num_ctx = num_ctx
        self._cache_dir = cache_dir
        self._static_hints = static_hints

    async def expand(self, query: str) -> SpeechQueryUnderstanding | None:
        cache_key = f"{self._model}|{self._prompt_version}|{query.strip()}"
        path = _cache_path(self._cache_dir, "query", cache_key)
        cached = _read_cache(path)
        if cached is not None:
            parsed = self._parse_cached(cached)
            if parsed is not None:
                return parsed
        hints = speech_query_expansions(query, enabled=self._static_hints)
        hint_text = "\n".join(f"- {hint}" for hint in hints) if hints else "- none"
        prompt = (
            self._prompt.replace("{query}", query.strip()).replace("{hints}", hint_text)
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": speech_query_schema(),
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": 0,
                "num_ctx": self._num_ctx,
                "num_predict": 320,
            },
        }
        try:
            data = await self._client.post_json("/api/chat", payload)
        except Exception as exc:
            logger.warning("speech_query_understanding_failed", error=str(exc))
            return None
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            return None
        try:
            parsed_json = json.loads(_strip_fences(content))
        except ValueError:
            logger.warning("speech_query_understanding_invalid_json")
            return None
        if not isinstance(parsed_json, dict):
            return None
        result = self._parse_payload(parsed_json)
        if result is None:
            return None
        _write_cache(
            path,
            {
                "type": result.query_type,
                "variants": list(result.variants),
                "keywords": list(result.keywords),
            },
        )
        return result

    def _parse_cached(self, payload: dict[str, Any]) -> SpeechQueryUnderstanding | None:
        return self._parse_payload(payload)

    def _parse_payload(self, payload: dict[str, Any]) -> SpeechQueryUnderstanding | None:
        raw_type = payload.get("type")
        if not isinstance(raw_type, str) or raw_type not in _ALLOWED_QUERY_TYPES:
            return None
        query_type: SpeechQueryType = raw_type  # type: ignore[assignment]
        variants: list[str] = []
        if isinstance(payload.get("variants"), list):
            variants = _string_list(payload.get("variants"), limit=12)
        else:
            for field in ("en", "hi_devanagari", "hinglish_roman"):
                for variant in _string_list(payload.get(field), limit=4):
                    if variant not in variants:
                        variants.append(variant)
        if not variants:
            return None
        keywords = tuple(_string_list(payload.get("keywords"), limit=12))
        return SpeechQueryUnderstanding(
            query_type=query_type,
            variants=tuple(variants),
            keywords=keywords,
        )


class OllamaSpeechJudge:
    def __init__(
        self,
        client: JsonPoster,
        *,
        model: str,
        prompt: str,
        prompt_version: str,
        keep_alive: str = "30m",
        num_ctx: int = 8192,
        cache_dir: Path | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._prompt = prompt
        self._prompt_version = prompt_version
        self._keep_alive = keep_alive
        self._num_ctx = num_ctx
        self._cache_dir = cache_dir

    async def score(self, query: str, text: str) -> float | None:
        cache_key = f"{self._model}|{self._prompt_version}|{query.strip()}|{text}"
        path = _cache_path(self._cache_dir, "judge_b", cache_key)
        cached = _read_cache(path)
        if cached is not None:
            value = cached.get("probability")
            if isinstance(value, (int, float)):
                return min(1.0, max(0.0, float(value)))
        prompt = self._prompt.replace("{query}", query.strip()).replace(
            "{transcript}", text.strip()
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 5,
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": 0,
                "num_ctx": self._num_ctx,
                "num_predict": 1,
            },
        }
        try:
            data = await self._client.post_json("/api/generate", payload)
        except Exception as exc:
            logger.warning("speech_judge_b_failed", error=str(exc))
            return None
        result: float | None = None
        entries = data.get("logprobs")
        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
            result = yes_score_from_logprobs(entries[0])
        if result is None:
            answer = data.get("response")
            if isinstance(answer, str):
                result = text_score(answer)
        if result is None:
            return None
        result = min(1.0, max(0.0, float(result)))
        _write_cache(path, {"probability": result})
        return result


class HttpSpeechRerankJudge:
    def __init__(
        self,
        client: JsonPoster,
        *,
        model: str,
        path: str = "/rerank",
        cache_dir: Path | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._path = path
        self._cache_dir = cache_dir

    async def score(self, query: str, text: str) -> float | None:
        cache_key = f"{self._model}|{self._path}|{query.strip()}|{text}"
        path = _cache_path(self._cache_dir, "judge_a", cache_key)
        cached = _read_cache(path)
        if cached is not None:
            value = cached.get("probability")
            if isinstance(value, (int, float)):
                return min(1.0, max(0.0, float(value)))
        payload: dict[str, Any] = {
            "model": self._model,
            "query": query.strip(),
            "texts": [text],
        }
        try:
            data = await self._client.post_json(self._path, payload)
        except Exception as exc:
            logger.warning("speech_judge_a_failed", error=str(exc))
            return None
        results = data.get("results")
        if not isinstance(results, list) or not results or not isinstance(results[0], dict):
            return None
        raw = results[0].get("relevance_score", results[0].get("score"))
        if not isinstance(raw, (int, float)):
            return None
        value = float(raw)
        probability = value if 0.0 <= value <= 1.0 else 1.0 / (1.0 + math.exp(-value))
        probability = min(1.0, max(0.0, probability))
        _write_cache(path, {"probability": probability})
        return probability
