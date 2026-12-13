"""SceneSeek ASR (transcription) server.

Runs on the GPU host (vaultstackai) and is reached over an SSH local-forward on
port 11436. Loads faster-whisper (large-v3 by default) once, keeps it on GPU, and
transcribes uploaded 16 kHz mono WAV with word-level timestamps, per-segment
language detection, and Silero VAD.

The WAV is decoded here with the standard library (``wave`` -> numpy) rather than
faster-whisper's built-in file loader, which trips over a PyAV version mismatch.
Transcripts are cached in-process by audio hash so re-indexing skips ASR.

Endpoints
    GET  /health
    POST /asr   raw body = 16-bit PCM mono WAV; optional header X-Prefer-Language
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import wave
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

LOG = logging.getLogger("sceneseek.asr_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ASR_MODEL = os.environ.get("ASR_MODEL", "large-v3")
ASR_COMPUTE = os.environ.get("ASR_COMPUTE", "int8_float16")
DEVICE = os.environ.get("DEVICE") or "cuda"
BEAM_SIZE = int(os.environ.get("ASR_BEAM_SIZE", "5"))
VAD_FILTER = os.environ.get("ASR_VAD", "1") == "1"
GPU_CONCURRENCY = int(os.environ.get("GPU_CONCURRENCY", "1"))
MAX_AUDIO_BYTES = int(os.environ.get("ASR_MAX_AUDIO_MB", "2048")) * 1024 * 1024

_state: dict[str, Any] = {"model": None, "error": None}
_lock = threading.Lock()
_gpu_sem = asyncio.Semaphore(GPU_CONCURRENCY)
_cache: dict[str, dict[str, Any]] = {}


def _ensure_loaded() -> None:
    if _state["model"] is not None:
        return
    with _lock:
        if _state["model"] is not None:
            return
        try:
            LOG.info("loading ASR model %s (%s) on %s", ASR_MODEL, ASR_COMPUTE, DEVICE)
            from faster_whisper import WhisperModel

            model = WhisperModel(ASR_MODEL, device=DEVICE, compute_type=ASR_COMPUTE)
            _state.update(model=model, error=None)
            LOG.info("ASR model ready")
        except Exception as exc:  # noqa: BLE001 - surface via /health
            _state["error"] = f"{type(exc).__name__}: {exc}"
            LOG.exception("ASR model load failed")
            raise


def _safe_load() -> None:
    try:
        _ensure_loaded()
    except Exception:  # noqa: BLE001
        pass


def _decode_wav(raw: bytes) -> tuple[np.ndarray, int]:
    import io

    with wave.open(io.BytesIO(raw), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise HTTPException(status_code=400, detail=f"expected 16-bit PCM, got {width * 8}-bit")
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32), rate


def _transcribe(audio: np.ndarray, prefer_lang: str | None) -> dict[str, Any]:
    model = _state["model"]
    segments, info = model.transcribe(
        audio,
        language=prefer_lang,
        beam_size=BEAM_SIZE,
        vad_filter=VAD_FILTER,
        word_timestamps=True,
    )
    words: list[dict[str, Any]] = []
    chunk_segments: list[dict[str, Any]] = []
    for segment in segments:
        seg_words = []
        for word in segment.words or []:
            entry = {
                "word": word.word,
                "start": float(word.start),
                "end": float(word.end),
                "confidence": float(word.probability),
            }
            seg_words.append(entry)
            words.append({**entry, "lang": info.language})
        chunk_segments.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
                "lang": info.language,
                "words": seg_words,
            }
        )
    return {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration_s": round(len(audio) / 16000.0, 3),
        "model": ASR_MODEL,
        "compute_type": ASR_COMPUTE,
        "words": words,
        "segments": chunk_segments,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_safe_load, daemon=True).start()
    yield


app = FastAPI(title="SceneSeek ASR server", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if _state["error"] is None else "error",
        "device": DEVICE,
        "model": ASR_MODEL,
        "compute_type": ASR_COMPUTE,
        "loaded": _state["model"] is not None,
        "error": _state["error"],
        "cache_size": len(_cache),
    }


@app.post("/asr")
async def asr(request: Request) -> JSONResponse:
    _ensure_loaded()
    if _state["error"]:
        raise HTTPException(status_code=503, detail=_state["error"])
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="empty audio body")
    if len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="audio too large")
    prefer_lang = request.headers.get("x-prefer-language") or None
    audio_hash = hashlib.sha256(raw).hexdigest()
    cached = _cache.get(audio_hash)
    if cached is not None:
        return JSONResponse({**cached, "cached": True})
    audio, _rate = _decode_wav(raw)
    async with _gpu_sem:
        result = await asyncio.to_thread(_transcribe, audio, prefer_lang)
    result["audio_hash"] = audio_hash
    result["cached"] = False
    _cache[audio_hash] = result
    return JSONResponse(result)
