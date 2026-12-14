"""Ollama-backed English-to-Hindi speech query translator (optional)."""

from __future__ import annotations

import re
from typing import Any

from sceneseek.models.http import JsonPoster

_DEVANAGARI = re.compile(r"[\u0900-\u097f]")


class OllamaSpeechTranslator:
    def __init__(
        self,
        client: JsonPoster,
        *,
        model: str,
        prompt: str,
        keep_alive: str = "30m",
    ) -> None:
        self._client = client
        self._model = model
        self._prompt = prompt
        self._keep_alive = keep_alive

    async def translate(self, text: str) -> str | None:
        prompt = self._prompt.replace("{query}", text.strip())
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {"temperature": 0, "num_predict": 64},
        }
        data = await self._client.post_json("/api/generate", payload)
        answer = data.get("response")
        if not isinstance(answer, str):
            return None
        cleaned = answer.strip().splitlines()[0].strip().strip("\"'").strip()
        if not cleaned or not _DEVANAGARI.search(cleaned):
            return None
        return cleaned
