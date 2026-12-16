"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sceneseek.domain.models import SearchHit


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class VideoCreateResponse(BaseModel):
    video_id: str
    status: str = "queued"


class VideoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    status: str
    duration_s: float
    fps: float
    width: int
    height: int
    error: str | None = None
    created_at: datetime
    index_version: str | None = None
    segments_total: int = 0
    segments_done: int = 0
    segments_failed: int = 0
    warnings: int = 0
    speech_status: str = "none"
    speech_version: str | None = None
    speech_chunks: int = 0
    speech_words: int = 0


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    video_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    rerank: bool | None = None
    channels: list[Literal["visual", "speech"]] | None = None
    debug: bool = False


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]


class HealthResponse(BaseModel):
    status: str
    qdrant: bool
    embed_server: bool
    ollama: bool
    vlm_model: str | None = None
    vlm_model_present: bool = False
    asr_enabled: bool = False
    asr: bool = False
    asr_model: str | None = None
    asr_model_present: bool = False
    index_version: str | None = None
