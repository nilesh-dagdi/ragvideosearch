"""Indexing pipeline: probe -> scenes -> segments -> frames -> captions -> vectors."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
import structlog

from sceneseek.config import Settings
from sceneseek.domain.errors import (
    IndexingError,
    ModelNotFoundError,
    ModelUnavailableError,
    NotFoundError,
)
from sceneseek.domain.models import Caption, SegmentFrames, VideoMeta, caption_text
from sceneseek.ids import segment_id as make_segment_id
from sceneseek.ids import speech_chunk_id as make_speech_chunk_id
from sceneseek.ingest.audio import audio_hash, extract_audio_wav, read_wav_bytes
from sceneseek.ingest.frames import sample_segment_frames
from sceneseek.ingest.probe import probe_video
from sceneseek.ingest.scenes import detect_scenes
from sceneseek.ingest.segments import build_segments
from sceneseek.models.base import Captioner, FloatMatrix, ImageEmbedder, TextEmbedder, Transcriber
from sceneseek.models.http import RemoteHttpClient
from sceneseek.models.preflight import asr_available
from sceneseek.models.vectors import l2_normalize
from sceneseek.pipeline.cache import CaptionCache, TranscriptCache
from sceneseek.pipeline.speech import build_chunks
from sceneseek.store.files import FileStore
from sceneseek.store.metadata import MetadataStore, SegmentRow
from sceneseek.store.vector import (
    FramePoint,
    QdrantVectorStore,
    SegmentPoint,
    SpeechPoint,
)

logger = structlog.get_logger(__name__)

T = TypeVar("T")


def _chunks(items: Sequence[T], size: int) -> list[Sequence[T]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def compute_index_version(settings: Settings, *, caption_prompt_version: str) -> str:
    """Deterministic version hash covering models, prompts, and segmentation."""
    payload = {
        "schema": "index/v1",
        "version_prefix": settings.index.version_prefix,
        "image_embedder": settings.models.image_embedder,
        "text_embedder": settings.models.text_embedder,
        "caption_prompt": caption_prompt_version,
        "segmentation": settings.segmentation.model_dump(mode="json"),
        "max_image_side": settings.vlm.max_image_side,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"{settings.index.version_prefix}-{digest}"


def compute_speech_version(settings: Settings) -> str:
    """Deterministic version for the speech index (independent of visual)."""
    payload = {
        "schema": "speech/v1",
        "prefix": settings.index.version_prefix,
        "model": settings.asr.model,
        "compute_type": settings.asr.compute_type,
        "language": settings.asr.language,
        "vad": settings.asr.vad_filter,
        "word_timestamps": settings.asr.word_timestamps,
        "beam_size": settings.asr.beam_size,
        "transliterate": settings.asr.transliterate,
        "chunk_target_s": settings.asr.chunk_target_s,
        "chunk_max_s": settings.asr.chunk_max_s,
        "chunk_min_pause_s": settings.asr.chunk_min_pause_s,
        "text_embedder": settings.models.text_embedder,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"sp-{settings.index.version_prefix}-{digest}"


@dataclass(frozen=True, slots=True)
class IndexingResult:
    video_id: str
    index_version: str
    status: str
    segments_total: int
    segments_done: int
    segments_failed: int


class Indexer:
    def __init__(
        self,
        settings: Settings,
        *,
        metadata: MetadataStore,
        vectors: QdrantVectorStore,
        files: FileStore,
        image_embedder: ImageEmbedder,
        text_embedder: TextEmbedder,
        captioner: Captioner,
        caption_prompt_version: str,
        transcriber: Transcriber | None = None,
        asr_client: RemoteHttpClient | None = None,
    ) -> None:
        self._settings = settings
        self._metadata = metadata
        self._vectors = vectors
        self._files = files
        self._image_embedder = image_embedder
        self._text_embedder = text_embedder
        self._captioner = captioner
        self._caption_cache = CaptionCache(files, caption_prompt_version)
        self._transcriber = transcriber
        self._asr_client = asr_client
        self._transcript_cache = (
            TranscriptCache(files, transcriber.model_version) if transcriber is not None else None
        )
        self.index_version = compute_index_version(
            settings, caption_prompt_version=caption_prompt_version
        )

    def _resolve_path(self, stored: str) -> Path:
        path = Path(stored.replace("\\", "/"))
        if not path.is_absolute():
            path = self._settings.data_dir / path
        if not path.is_file():
            raise IndexingError(f"video file not found: {path}")
        return path

    async def index(self, video_id: str) -> IndexingResult:
        row = await self._metadata.get_video(video_id)
        if row is None:
            raise NotFoundError(f"video {video_id} not found")
        path = self._resolve_path(row.path)

        await self._metadata.update_video(
            video_id,
            status="processing",
            error=None,
            index_version=self.index_version,
            segments_total=0,
            segments_done=0,
            segments_failed=0,
            warnings=0,
        )
        started = time.perf_counter()
        try:
            meta = await self._run_stage(
                video_id,
                "probe",
                probe_video,
                path,
                self._settings.clips.ffmpeg_dir,
            )
            raw_scenes = await self._run_stage(
                video_id,
                "scene_detect",
                detect_scenes,
                path,
                duration_s=meta.duration_s,
            )
            spans = build_segments(raw_scenes, meta.duration_s, self._settings.segmentation)
            if not spans:
                raise IndexingError("segmenter produced no segments")
            specs = [(index, start, end) for index, (start, end) in enumerate(spans)]
            total = len(specs)
            await self._metadata.update_video(video_id, segments_total=total)
            sampled = await self._run_stage(
                video_id,
                "frame_sampling",
                sample_segment_frames,
                path,
                specs,
                video_id=video_id,
                frames_per_segment=self._settings.segmentation.frames_per_segment,
                max_image_side=self._settings.vlm.max_image_side,
            )
            if not sampled:
                raise IndexingError("frame sampler produced no segments")

            await self._vectors.ensure_collections(
                visual_dim=self._image_embedder.dim,
                text_dim=self._text_embedder.dim,
            )

            done = 0
            failed = 0
            for batch in _chunks(sampled, self._settings.index.chunk_segments):
                batch_done, batch_failed = await self._process_batch(video_id, batch)
                done += batch_done
                failed += batch_failed
                await self._metadata.update_video(
                    video_id, segments_done=done, segments_failed=failed
                )

            elapsed = time.perf_counter() - started
            ratio = failed / total
            if ratio > self._settings.index.max_failed_ratio:
                error = f"{failed}/{total} segments failed (> max ratio)"
                await self._metadata.update_video(
                    video_id, status="failed", error=error, warnings=failed
                )
                status = "failed"
            else:
                await self._metadata.update_video(
                    video_id, status="ready", error=None, warnings=failed
                )
                status = "ready"

            await self._index_speech(video_id, path, meta)

            elapsed = time.perf_counter() - started
            logger.info(
                "indexing_completed",
                video_id=video_id,
                index_version=self.index_version,
                segments_total=total,
                segments_done=done,
                segments_failed=failed,
                duration_s=meta.duration_s,
                elapsed_s=round(elapsed, 2),
                status=status,
            )
            return IndexingResult(
                video_id=video_id,
                index_version=self.index_version,
                status=status,
                segments_total=total,
                segments_done=done,
                segments_failed=failed,
            )
        except Exception as exc:
            await self._metadata.update_video(video_id, status="failed", error=str(exc)[:500])
            logger.exception("indexing_failed", video_id=video_id, error=str(exc))
            raise

    async def _run_stage(
        self,
        job_video_id: str,
        stage: str,
        func: Callable[..., T],
        *args: object,
        **kwargs: object,
    ) -> T:
        """Run a blocking stage in a thread while logging a periodic heartbeat."""
        started = time.perf_counter()
        task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=30.0)
                if done:
                    return task.result()
                logger.info(
                    "index_heartbeat",
                    video_id=job_video_id,
                    stage=stage,
                    elapsed_s=round(time.perf_counter() - started, 1),
                )
        finally:
            if not task.done():
                task.cancel()

    async def _await_heartbeat(self, job_video_id: str, stage: str, awaitable: Awaitable[T]) -> T:
        started = time.perf_counter()
        task = asyncio.ensure_future(awaitable)
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=30.0)
                if done:
                    return task.result()
                logger.info(
                    "index_heartbeat",
                    video_id=job_video_id,
                    stage=stage,
                    elapsed_s=round(time.perf_counter() - started, 1),
                )
        finally:
            if not task.done():
                task.cancel()

    async def _index_speech(self, video_id: str, path: Path, meta: VideoMeta) -> None:
        """Run ASR and populate the speech index. Never fails the visual job."""
        asr = self._settings.asr
        if not asr.enabled or self._transcriber is None:
            return
        if not await asr_available(self._settings, self._asr_client):
            await self._metadata.update_video(
                video_id,
                speech_status="unavailable",
                speech_version=compute_speech_version(self._settings),
                speech_error="ASR server not ready",
            )
            return
        if not meta.has_audio:
            await self._metadata.update_video(video_id, speech_status="none", speech_error=None)
            return
        version = compute_speech_version(self._settings)
        wav_path = self._settings.data_dir / "tmp" / f"{video_id}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            await self._run_stage(
                video_id,
                "audio_extract",
                extract_audio_wav,
                path,
                wav_path,
                ffmpeg_dir=self._settings.clips.ffmpeg_dir,
                sample_rate=asr.sample_rate,
            )
            data = await asyncio.to_thread(read_wav_bytes, wav_path)
            digest = audio_hash(data)
            transcript = None
            if self._transcript_cache is not None:
                transcript = await self._transcript_cache.get(digest)
            if transcript is None:
                transcript = await self._await_heartbeat(
                    video_id, "asr", self._transcriber.transcribe(data)
                )
                if self._transcript_cache is not None:
                    await self._transcript_cache.put(digest, transcript)
            chunks = build_chunks(list(transcript.words), asr)
            if not chunks:
                await self._metadata.update_video(
                    video_id,
                    speech_status="none",
                    speech_version=version,
                    speech_chunks=0,
                    speech_words=len(transcript.words),
                    speech_error=None,
                    audio_hash=digest,
                )
                return
            matrix = await self._embed_texts([chunk.text for chunk in chunks])
            await self._vectors.ensure_speech(text_dim=self._text_embedder.dim)
            points = [
                SpeechPoint(
                    video_id=video_id,
                    chunk_id=make_speech_chunk_id(video_id, chunk.idx, version),
                    index=chunk.idx,
                    start_s=chunk.start_s,
                    end_s=chunk.end_s,
                    index_version=version,
                    text=chunk.text,
                    lang=chunk.lang,
                    vector=matrix[position],
                )
                for position, chunk in enumerate(chunks)
            ]
            await self._vectors.upsert_speech(points)
            await self._metadata.replace_speech(
                video_id,
                list(transcript.words),
                list(chunks),
                audio_hash=digest,
                index_version=version,
            )
            await self._metadata.update_video(
                video_id,
                speech_status="ready",
                speech_version=version,
                speech_chunks=len(chunks),
                speech_words=len(transcript.words),
                speech_error=None,
                audio_hash=digest,
            )
            logger.info(
                "asr_indexed",
                video_id=video_id,
                speech_version=version,
                words=len(transcript.words),
                chunks=len(chunks),
                language=transcript.language,
            )
        except Exception as exc:
            logger.warning("asr_indexing_failed", video_id=video_id, error=str(exc)[:300])
            with contextlib.suppress(Exception):
                await self._metadata.update_video(
                    video_id,
                    speech_status="failed",
                    speech_version=version,
                    speech_error=str(exc)[:500],
                )
        finally:
            wav_path.unlink(missing_ok=True)

    async def _process_batch(
        self, video_id: str, batch: Sequence[SegmentFrames]
    ) -> tuple[int, int]:
        try:
            return await self._process_batch_once(video_id, batch)
        except (ModelUnavailableError, ModelNotFoundError):
            logger.error(
                "index_model_unavailable",
                video_id=video_id,
                segments=len(batch),
            )
            raise
        except Exception as exc:
            logger.warning(
                "index_chunk_failed",
                video_id=video_id,
                segments=len(batch),
                error=str(exc),
                exc_info=True,
            )
            if len(batch) <= 1:
                return 0, 1
            middle = len(batch) // 2
            done_head, failed_head = await self._process_batch(video_id, batch[:middle])
            done_tail, failed_tail = await self._process_batch(video_id, batch[middle:])
            return done_head + done_tail, failed_head + failed_tail

    async def _process_batch_once(
        self, video_id: str, batch: Sequence[SegmentFrames]
    ) -> tuple[int, int]:
        cached = await asyncio.gather(*(self._caption_cache.get(seg) for seg in batch))
        captions: dict[int, Caption] = {
            seg.index: caption
            for seg, caption in zip(batch, cached, strict=True)
            if caption is not None
        }
        missing = [seg for seg, caption in zip(batch, cached, strict=True) if caption is None]
        if missing:
            fresh = await self._captioner.caption(missing)
            for segment, caption in zip(missing, fresh, strict=True):
                if caption is None:
                    continue
                captions[segment.index] = caption
                await self._caption_cache.put(segment, caption)

        valid = [
            (segment, captions[segment.index])
            for segment in batch
            if segment.index in captions and segment.frames
        ]
        failed = len(batch) - len(valid)
        if not valid:
            return 0, failed

        segment_points, frame_points, rows = await self._build(video_id, valid)
        if frame_points:
            await self._vectors.upsert_frames(frame_points)
        await self._vectors.upsert_segments(segment_points)
        await self._metadata.upsert_segments(rows)
        return len(valid), failed

    async def _build(
        self, video_id: str, valid: Sequence[tuple[SegmentFrames, Caption]]
    ) -> tuple[list[SegmentPoint], list[FramePoint], list[SegmentRow]]:
        images = [frame.image_jpeg for segment, _ in valid for frame in segment.frames]
        image_matrix = await self._embed_images(images)
        texts = [caption_text(caption) for _, caption in valid]
        caption_matrix = await self._embed_texts(texts)

        mode = self._settings.segmentation.vector_mode
        segment_points: list[SegmentPoint] = []
        frame_points: list[FramePoint] = []
        rows: list[SegmentRow] = []
        cursor = 0
        for position, (segment, caption) in enumerate(valid):
            count = len(segment.frames)
            frame_vectors = image_matrix[cursor : cursor + count]
            cursor += count
            mean = l2_normalize(frame_vectors.mean(axis=0, keepdims=True))[0]
            sid = make_segment_id(video_id, segment.index, self.index_version)
            segment_points.append(
                SegmentPoint(
                    video_id=video_id,
                    segment_id=sid,
                    index=segment.index,
                    start_s=segment.start_s,
                    end_s=segment.end_s,
                    index_version=self.index_version,
                    vector_mode=mode,
                    caption=caption,
                    caption_text=texts[position],
                    visual=mean,
                    caption_vector=caption_matrix[position],
                )
            )
            rows.append(
                SegmentRow(
                    id=sid,
                    video_id=video_id,
                    idx=segment.index,
                    start_s=segment.start_s,
                    end_s=segment.end_s,
                    caption_json=caption.model_dump_json(),
                )
            )
            if mode == "per_frame":
                for frame, vector in zip(segment.frames, frame_vectors, strict=True):
                    frame_points.append(
                        FramePoint(
                            video_id=video_id,
                            segment_id=sid,
                            index=segment.index,
                            frame_ts=frame.timestamp_s,
                            index_version=self.index_version,
                            visual=vector,
                        )
                    )
        return segment_points, frame_points, rows

    async def _embed_images(self, images: Sequence[bytes]) -> FloatMatrix:
        batches = _chunks(list(images), self._settings.embed_server.batch_size)
        matrices = [await self._image_embedder.embed_images(batch) for batch in batches]
        if not matrices:
            return np.zeros((0, self._image_embedder.dim), dtype=np.float32)
        return np.vstack(matrices).astype(np.float32)

    async def _embed_texts(self, texts: Sequence[str]) -> FloatMatrix:
        batches = _chunks(list(texts), self._settings.embed_server.batch_size)
        matrices = [await self._text_embedder.embed(batch) for batch in batches]
        if not matrices:
            return np.zeros((0, self._text_embedder.dim), dtype=np.float32)
        return np.vstack(matrices).astype(np.float32)
