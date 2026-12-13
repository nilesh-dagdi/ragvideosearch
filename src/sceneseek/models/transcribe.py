"""Remote faster-whisper transcriber (served by the vaultstack ASR server)."""

from __future__ import annotations

from typing import Any, Protocol

from sceneseek.domain.errors import ModelResponseError
from sceneseek.domain.models import Transcript


class BytePoster(Protocol):
    async def post_bytes(
        self, path: str, data: bytes, *, headers: dict[str, str] | None = None
    ) -> dict[str, Any]: ...


class RemoteTranscriber:
    def __init__(self, client: BytePoster, *, model: str, prefer_lang: str | None = None) -> None:
        self._client = client
        self._model = model
        self._prefer_lang = prefer_lang

    @property
    def model_version(self) -> str:
        return self._model

    async def transcribe(self, wav: bytes, *, prefer_lang: str | None = None) -> Transcript:
        if not wav:
            raise ModelResponseError("empty audio passed to transcriber")
        lang = prefer_lang or self._prefer_lang
        headers = {"content-type": "audio/wav"}
        if lang:
            headers["x-prefer-language"] = lang
        data = await self._client.post_bytes("/asr", wav, headers=headers)
        transcript = Transcript.from_asr_payload(data)
        if not transcript.model:
            transcript = transcript.model_copy(update={"model": self._model})
        return transcript
