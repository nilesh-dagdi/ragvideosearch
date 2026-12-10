"""Core domain models.

These are pure values used across ingest, storage, pipelines and the API. They
must not import any infrastructure (no qdrant, httpx, torch, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

VideoStatus = Literal["queued", "processing", "ready", "failed", "reindexing"]
MatchedBy = Literal["visual", "caption", "fusion", "rerank"]


class Person(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1)
    emotion: str = "neutral"
    body_language: str = "none visible"


class Caption(BaseModel):
    """Structured VLM output. JSON-schema enforced when captioning."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)
    actions: list[str] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    scene: str = ""
    people: list[Person] = Field(default_factory=list)
    mood: str = ""
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Caption:
        return self


def caption_text(caption: Caption) -> str:
    """Build the deterministic text used for BGE-M3 embedding.

    Emotion words are surfaced explicitly so emotional queries match.
    """
    parts: list[str] = [caption.summary.strip()]
    if caption.actions:
        parts.append("Actions: " + "; ".join(a.strip() for a in caption.actions if a.strip()))
    if caption.scene:
        parts.append("Scene: " + caption.scene.strip())
    if caption.people:
        people_bits = []
        for person in caption.people:
            bit = person.description.strip()
            if person.emotion:
                bit += f" (emotion: {person.emotion.strip()}"
                if person.body_language and person.body_language != "none visible":
                    bit += f"; body language: {person.body_language.strip()}"
                bit += ")"
            people_bits.append(bit)
        parts.append("People: " + "; ".join(people_bits))
    if caption.mood:
        parts.append("Mood: " + caption.mood.strip())
    if caption.tags:
        parts.append("Tags: " + ", ".join(t.strip() for t in caption.tags if t.strip()))
    return ". ".join(part for part in parts if part)


class VideoMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duration_s: float = Field(gt=0)
    fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    codec: str = ""
    nb_frames: int | None = None


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_id: str
    video_id: str
    index: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    frame_times_s: list[float] = Field(default_factory=list)
    caption: Caption | None = None

    @model_validator(mode="after")
    def _check(self) -> Segment:
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        if self.frame_times_s != sorted(self.frame_times_s):
            raise ValueError("frame_times_s must be sorted")
        return self


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str
    segment_id: str
    index: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    score: float
    caption: Caption | None = None
    matched_by: list[MatchedBy] = Field(default_factory=list)
    explain: dict[str, float] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Frame:
    """A sampled frame encoded as JPEG bytes plus its timestamp."""

    timestamp_s: float
    image_jpeg: bytes


@dataclass(frozen=True, slots=True)
class SegmentFrames:
    """Frames sampled for one segment; the unit of work for models."""

    video_id: str
    index: int
    start_s: float
    end_s: float
    frames: tuple[Frame, ...]
