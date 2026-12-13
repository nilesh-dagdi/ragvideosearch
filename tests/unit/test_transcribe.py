from __future__ import annotations

from typing import Any

import pytest

from sceneseek.domain.errors import ModelResponseError
from sceneseek.models.transcribe import RemoteTranscriber

_PAYLOAD: dict[str, Any] = {
    "language": "hi",
    "language_probability": 0.91,
    "duration_s": 2.0,
    "model": "large-v3",
    "audio_hash": "abc123",
    "words": [
        {"word": "रंजीत", "start": 0.4, "end": 1.0, "confidence": 0.88},
        {"word": "के", "start": 1.0, "end": 1.2, "confidence": 0.95},
    ],
    "segments": [{"start": 0.4, "end": 1.2, "text": "रंजीत के", "lang": "hi"}],
}


class RecordingPoster:
    def __init__(self, response: dict[str, Any]) -> None:
        self._response = response
        self.calls: list[tuple[str, bytes, dict[str, str]]] = []

    async def post_bytes(
        self, path: str, data: bytes, *, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        self.calls.append((path, data, headers or {}))
        return self._response


@pytest.mark.asyncio
async def test_transcriber_parses_payload_into_transcript() -> None:
    poster = RecordingPoster(_PAYLOAD)
    transcriber = RemoteTranscriber(poster, model="large-v3")
    transcript = await transcriber.transcribe(b"RIFFdata")
    assert transcript.language == "hi"
    assert transcript.audio_hash == "abc123"
    assert [w.text for w in transcript.words] == ["रंजीत", "के"]
    assert transcript.words[0].confidence == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_transcriber_sends_prefer_language_header() -> None:
    poster = RecordingPoster(_PAYLOAD)
    transcriber = RemoteTranscriber(poster, model="large-v3", prefer_lang="en")
    await transcriber.transcribe(b"RIFFdata")
    assert poster.calls[0][2].get("x-prefer-language") == "en"


@pytest.mark.asyncio
async def test_transcriber_rejects_empty_audio() -> None:
    transcriber = RemoteTranscriber(RecordingPoster(_PAYLOAD), model="large-v3")
    with pytest.raises(ModelResponseError):
        await transcriber.transcribe(b"")
