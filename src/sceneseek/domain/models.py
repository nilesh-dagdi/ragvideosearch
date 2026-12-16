"""Core domain models.

These are pure values used across ingest, storage, pipelines and the API. They
must not import any infrastructure (no qdrant, httpx, torch, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

VideoStatus = Literal["queued", "processing", "ready", "failed", "reindexing"]
MatchedBy = Literal["visual", "caption", "fusion", "rerank", "speech"]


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
    has_audio: bool = False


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


class RerankEvidence(BaseModel):
    """One visible-frame observation returned by the structured reranker."""

    model_config = ConfigDict(extra="forbid")

    timestamp_s: float = Field(ge=0)
    observation: str = Field(min_length=1)


RerankStatus = Literal[
    "ok",
    "rejected",
    "malformed",
    "timeout",
    "error",
    "missing_frames",
    "not_reranked",
    "skipped",
]


class RerankJudgment(BaseModel):
    """Structured output from the single VLM reranker.

    A model-reported confidence is intentionally not labeled calibrated. Use
    ``probability_source`` to distinguish raw text confidence from logprob evidence.
    """

    model_config = ConfigDict(extra="forbid")

    status: RerankStatus
    match: bool | None = None
    reported_confidence: float | None = Field(default=None, ge=0, le=1)
    probability: float | None = Field(default=None, ge=0, le=1)
    probability_source: Literal["reported", "logprob", "none"] = "none"
    calibrated: bool = False
    reason: str | None = None
    evidence: list[RerankEvidence] = Field(default_factory=list)
    error: str | None = None


class ScoreStep(BaseModel):
    """One human-readable step in the scoring pipeline.

    ``breakdown`` on :class:`SearchHit` is an ordered list of these so a client
    can show exactly how the final score was produced: raw signals, the formula
    applied, the config constants it used, and whether a gate passed.
    """

    model_config = ConfigDict(extra="forbid")

    step: str
    formula: str
    value: float
    inputs: dict[str, float] = Field(default_factory=dict)
    status: Literal["pass", "fail", "info"] = "info"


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
    breakdown: list[ScoreStep] = Field(default_factory=list)
    transcript: str | None = None
    matched_words: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] | None = None

    @model_serializer(mode="wrap")
    def _serialize_without_empty_debug(self, handler: Any) -> dict[str, Any]:
        data = dict(handler(self))
        if self.diagnostics is None:
            data.pop("diagnostics", None)
        return data


class Word(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idx: int = Field(ge=0)
    text: str
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    confidence: float = Field(default=0.0, ge=0, le=1)
    lang: str = ""


class SpeechChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idx: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    text: str
    lang: str = ""
    translit: str = ""


class Transcript(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str = ""
    language_probability: float = Field(default=0.0, ge=0, le=1)
    duration_s: float = Field(default=0.0, ge=0)
    words: list[Word] = Field(default_factory=list)
    segments: list[SpeechChunk] = Field(default_factory=list)
    audio_hash: str = ""
    model: str = ""

    @classmethod
    def from_asr_payload(cls, payload: dict[str, object]) -> Transcript:
        words: list[Word] = []
        for index, word in enumerate(_as_list(payload.get("words"))):
            if not isinstance(word, dict):
                continue
            words.append(
                Word(
                    idx=index,
                    text=str(word.get("word", "")).strip(),
                    start_s=_as_float(word.get("start")),
                    end_s=_as_float(word.get("end")),
                    confidence=_as_float(word.get("confidence")),
                    lang=str(word.get("lang", payload.get("language", ""))),
                )
            )
        segments: list[SpeechChunk] = []
        for index, segment in enumerate(_as_list(payload.get("segments"))):
            if not isinstance(segment, dict):
                continue
            segments.append(
                SpeechChunk(
                    idx=index,
                    start_s=_as_float(segment.get("start")),
                    end_s=_as_float(segment.get("end")),
                    text=str(segment.get("text", "")).strip(),
                    lang=str(segment.get("lang", payload.get("language", ""))),
                )
            )
        return cls(
            language=str(payload.get("language", "")),
            language_probability=_as_float(payload.get("language_probability")),
            duration_s=_as_float(payload.get("duration_s")),
            words=words,
            segments=segments,
            audio_hash=str(payload.get("audio_hash", "")),
            model=str(payload.get("model", "")),
        )


def _as_list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []


def _as_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except ValueError:
            return default
    return default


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
