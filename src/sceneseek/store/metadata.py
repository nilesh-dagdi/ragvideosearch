"""SQLite metadata store (SQLModel) with async wrappers.

Public methods are async: each runs a short synchronous SQLite transaction in a
worker thread so the event loop stays responsive. SQLite is the only supported
backend for now; the interface is intentionally small.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar, cast

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlmodel import Field, Session, SQLModel, create_engine, delete, select

from sceneseek.domain.errors import NotFoundError
from sceneseek.domain.models import SpeechChunk, Word
from sceneseek.ids import speech_chunk_id as _speech_chunk_id

T = TypeVar("T")


class VideoRow(SQLModel, table=True):
    __tablename__ = "videos"

    id: str = Field(primary_key=True)
    filename: str
    path: str
    duration_s: float
    fps: float
    width: int
    height: int
    status: str = "queued"
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    index_version: str | None = None
    segments_total: int = 0
    segments_done: int = 0
    segments_failed: int = 0
    warnings: int = 0
    speech_status: str = "none"
    speech_version: str | None = None
    speech_chunks: int = 0
    speech_words: int = 0
    speech_error: str | None = None
    audio_hash: str | None = None


class SegmentRow(SQLModel, table=True):
    __tablename__ = "segments"

    id: str = Field(primary_key=True)
    video_id: str = Field(index=True)
    idx: int
    start_s: float
    end_s: float
    caption_json: str | None = None


class ClipRow(SQLModel, table=True):
    __tablename__ = "clips"

    id: str = Field(primary_key=True)
    video_id: str = Field(index=True)
    start_s: float
    end_s: float
    path: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WordRow(SQLModel, table=True):
    __tablename__ = "speech_words"

    video_id: str = Field(primary_key=True)
    idx: int = Field(primary_key=True)
    text: str
    start_s: float
    end_s: float
    confidence: float = 0.0
    lang: str = ""
    audio_hash: str = ""
    index_version: str = ""


class SpeechChunkRow(SQLModel, table=True):
    __tablename__ = "speech_chunks"

    id: str = Field(primary_key=True)
    video_id: str = Field(index=True)
    idx: int
    start_s: float
    end_s: float
    text: str
    translit: str = ""
    lang: str = ""
    audio_hash: str = ""
    index_version: str = ""


@dataclass(frozen=True, slots=True)
class SpeechSearchHit:
    chunk_id: str
    video_id: str
    idx: int
    start_s: float
    end_s: float
    text: str
    lang: str
    score: float


_UPDATABLE_VIDEO_FIELDS = {
    "status",
    "error",
    "index_version",
    "segments_total",
    "segments_done",
    "segments_failed",
    "warnings",
    "speech_status",
    "speech_version",
    "speech_chunks",
    "speech_words",
    "speech_error",
    "audio_hash",
}

_STUCK_STATUSES = ("queued", "processing", "reindexing")


class MetadataStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._engine: Engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False, "timeout": 30},
        )
        SQLModel.metadata.create_all(self._engine)
        self._migrate()
        with self._engine.begin() as connection:
            connection.execute(text("PRAGMA journal_mode=WAL"))

    def _migrate(self) -> None:
        """Apply additive migrations that ``create_all`` cannot handle."""
        with self._engine.begin() as connection:
            columns = {row[1] for row in connection.execute(text("PRAGMA table_info(videos)"))}
            if "updated_at" not in columns:
                connection.execute(text("ALTER TABLE videos ADD COLUMN updated_at DATETIME"))
                connection.execute(
                    text("UPDATE videos SET updated_at = created_at WHERE updated_at IS NULL")
                )
            for column, decl in (
                ("speech_status", "TEXT NOT NULL DEFAULT 'none'"),
                ("speech_version", "TEXT"),
                ("speech_chunks", "INTEGER NOT NULL DEFAULT 0"),
                ("speech_words", "INTEGER NOT NULL DEFAULT 0"),
                ("speech_error", "TEXT"),
                ("audio_hash", "TEXT"),
            ):
                if column not in columns:
                    connection.execute(text(f"ALTER TABLE videos ADD COLUMN {column} {decl}"))
            self._ensure_speech_fts(connection)

    @staticmethod
    def _ensure_speech_fts(connection: Any) -> None:
        """Create the FTS5 index over speech chunks (BM25 + phrase queries)."""
        connection.execute(
            text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS speech_chunks_fts USING fts5("
                "text, translit, content='speech_chunks', content_rowid='rowid')"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS speech_chunks_ai AFTER INSERT ON speech_chunks "
                "BEGIN INSERT INTO speech_chunks_fts(rowid, text, translit) "
                "VALUES (new.rowid, new.text, new.translit); END"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS speech_chunks_ad AFTER DELETE ON speech_chunks "
                "BEGIN INSERT INTO speech_chunks_fts(speech_chunks_fts, rowid, text, translit) "
                "VALUES ('delete', old.rowid, old.text, old.translit); END"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS speech_chunks_au AFTER UPDATE ON speech_chunks "
                "BEGIN INSERT INTO speech_chunks_fts(speech_chunks_fts, rowid, text, translit) "
                "VALUES ('delete', old.rowid, old.text, old.translit); "
                "INSERT INTO speech_chunks_fts(rowid, text, translit) "
                "VALUES (new.rowid, new.text, new.translit); END"
            )
        )

    def close(self) -> None:
        self._engine.dispose()

    async def _run(self, fn: Callable[..., T], *args: object) -> T:
        return await asyncio.to_thread(fn, *args)

    def _session(self) -> Session:
        return Session(self._engine, expire_on_commit=False)

    # ------------------------------------------------------------------ videos
    async def add_video(self, row: VideoRow) -> VideoRow:
        return await self._run(self._add_video, row)

    def _add_video(self, row: VideoRow) -> VideoRow:
        with self._session() as session:
            session.add(row)
            session.commit()
            return row

    async def get_video(self, video_id: str) -> VideoRow | None:
        return await self._run(self._get_video, video_id)

    def _get_video(self, video_id: str) -> VideoRow | None:
        with self._session() as session:
            return session.get(VideoRow, video_id)

    async def list_videos(self) -> list[VideoRow]:
        return await self._run(self._list_videos)

    def _list_videos(self) -> list[VideoRow]:
        with self._session() as session:
            return list(session.exec(select(VideoRow).order_by("created_at")).all())

    async def update_video(self, video_id: str, **fields: Any) -> VideoRow:
        unknown = set(fields) - _UPDATABLE_VIDEO_FIELDS
        if unknown:
            raise ValueError(f"cannot update fields: {sorted(unknown)}")
        return await self._run(self._update_video, video_id, fields)

    def _update_video(self, video_id: str, fields: dict[str, Any]) -> VideoRow:
        with self._session() as session:
            row = session.get(VideoRow, video_id)
            if row is None:
                raise NotFoundError(f"video {video_id} not found")
            for key, value in fields.items():
                setattr(row, key, value)
            row.updated_at = datetime.now(UTC)
            session.add(row)
            session.commit()
            return row

    async def list_stuck_videos(self, before: datetime) -> list[VideoRow]:
        return await self._run(self._list_stuck_videos, before)

    def _list_stuck_videos(self, before: datetime) -> list[VideoRow]:
        with self._session() as session:
            rows = session.exec(
                select(VideoRow).where(cast(Any, VideoRow.status).in_(_STUCK_STATUSES))
            ).all()
            return [row for row in rows if (row.updated_at or row.created_at) < before]

    async def delete_video(self, video_id: str) -> bool:
        return await self._run(self._delete_video, video_id)

    def _delete_video(self, video_id: str) -> bool:
        with self._session() as session:
            row = session.get(VideoRow, video_id)
            if row is None:
                return False
            session.exec(delete(SegmentRow).where(cast(Any, SegmentRow.video_id) == video_id))
            session.exec(delete(ClipRow).where(cast(Any, ClipRow.video_id) == video_id))
            session.exec(
                delete(SpeechChunkRow).where(cast(Any, SpeechChunkRow.video_id) == video_id)
            )
            session.exec(delete(WordRow).where(cast(Any, WordRow.video_id) == video_id))
            session.delete(row)
            session.commit()
            return True

    # ---------------------------------------------------------------- segments
    async def upsert_segment(self, row: SegmentRow) -> SegmentRow:
        return await self._run(self._upsert_segment, row)

    def _upsert_segment(self, row: SegmentRow) -> SegmentRow:
        with self._session() as session:
            merged = session.merge(row)
            session.commit()
            return merged

    async def upsert_segments(self, rows: Sequence[SegmentRow]) -> None:
        await self._run(self._upsert_segments, rows)

    def _upsert_segments(self, rows: Sequence[SegmentRow]) -> None:
        with self._session() as session:
            for row in rows:
                session.merge(row)
            session.commit()

    async def list_segments(self, video_id: str) -> list[SegmentRow]:
        return await self._run(self._list_segments, video_id)

    def _list_segments(self, video_id: str) -> list[SegmentRow]:
        with self._session() as session:
            return list(
                session.exec(
                    select(SegmentRow)
                    .where(cast(Any, SegmentRow.video_id) == video_id)
                    .order_by("idx")
                ).all()
            )

    # ------------------------------------------------------------------- clips
    async def add_clip(self, row: ClipRow) -> ClipRow:
        return await self._run(self._add_clip, row)

    def _add_clip(self, row: ClipRow) -> ClipRow:
        with self._session() as session:
            session.add(row)
            session.commit()
            return row

    async def upsert_clip(self, row: ClipRow) -> ClipRow:
        return await self._run(self._upsert_clip, row)

    def _upsert_clip(self, row: ClipRow) -> ClipRow:
        with self._session() as session:
            merged = session.merge(row)
            session.commit()
            return merged

    async def get_clip(self, clip_id: str) -> ClipRow | None:
        return await self._run(self._get_clip, clip_id)

    def _get_clip(self, clip_id: str) -> ClipRow | None:
        with self._session() as session:
            return session.get(ClipRow, clip_id)

    async def list_clips(self, video_id: str) -> list[ClipRow]:
        return await self._run(self._list_clips, video_id)

    def _list_clips(self, video_id: str) -> list[ClipRow]:
        with self._session() as session:
            return list(
                session.exec(
                    select(ClipRow)
                    .where(cast(Any, ClipRow.video_id) == video_id)
                    .order_by("created_at")
                ).all()
            )

    # ------------------------------------------------------------------- speech
    async def replace_speech(
        self,
        video_id: str,
        words: Sequence[Word],
        chunks: Sequence[SpeechChunk],
        *,
        audio_hash: str,
        index_version: str,
    ) -> tuple[int, int]:
        """Replace all stored words and chunks for a video; returns the counts."""
        return await self._run(
            self._replace_speech, video_id, words, chunks, audio_hash, index_version
        )

    def _replace_speech(
        self,
        video_id: str,
        words: Sequence[Word],
        chunks: Sequence[SpeechChunk],
        audio_hash: str,
        index_version: str,
    ) -> tuple[int, int]:
        with self._session() as session:
            session.exec(delete(WordRow).where(cast(Any, WordRow.video_id) == video_id))
            session.exec(
                delete(SpeechChunkRow).where(cast(Any, SpeechChunkRow.video_id) == video_id)
            )
            for word in words:
                session.add(
                    WordRow(
                        video_id=video_id,
                        idx=word.idx,
                        text=word.text,
                        start_s=word.start_s,
                        end_s=word.end_s,
                        confidence=word.confidence,
                        lang=word.lang,
                        audio_hash=audio_hash,
                        index_version=index_version,
                    )
                )
            for chunk in chunks:
                session.add(
                    SpeechChunkRow(
                        id=_speech_chunk_id(video_id, chunk.idx, index_version),
                        video_id=video_id,
                        idx=chunk.idx,
                        start_s=chunk.start_s,
                        end_s=chunk.end_s,
                        text=chunk.text,
                        translit=chunk.translit,
                        lang=chunk.lang,
                        audio_hash=audio_hash,
                        index_version=index_version,
                    )
                )
            session.commit()
            return len(words), len(chunks)

    async def list_words(
        self,
        video_id: str,
        *,
        index_version: str | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> list[WordRow]:
        return await self._run(self._list_words, video_id, index_version, start_s, end_s)

    def _list_words(
        self,
        video_id: str,
        index_version: str | None,
        start_s: float | None,
        end_s: float | None,
    ) -> list[WordRow]:
        with self._session() as session:
            stmt = select(WordRow).where(cast(Any, WordRow.video_id) == video_id)
            if index_version is not None:
                stmt = stmt.where(cast(Any, WordRow.index_version) == index_version)
            if start_s is not None:
                stmt = stmt.where(cast(Any, WordRow.end_s) >= start_s)
            if end_s is not None:
                stmt = stmt.where(cast(Any, WordRow.start_s) <= end_s)
            return list(session.exec(stmt.order_by("idx")).all())

    async def list_speech_chunks(
        self, video_id: str, *, index_version: str | None = None
    ) -> list[SpeechChunkRow]:
        return await self._run(self._list_speech_chunks, video_id, index_version)

    def _list_speech_chunks(self, video_id: str, index_version: str | None) -> list[SpeechChunkRow]:
        with self._session() as session:
            stmt = select(SpeechChunkRow).where(cast(Any, SpeechChunkRow.video_id) == video_id)
            if index_version is not None:
                stmt = stmt.where(cast(Any, SpeechChunkRow.index_version) == index_version)
            return list(session.exec(stmt.order_by("idx")).all())

    async def list_all_speech_chunks(
        self, *, index_version: str | None = None
    ) -> list[SpeechChunkRow]:
        return await self._run(self._list_all_speech_chunks, index_version)

    def _list_all_speech_chunks(self, index_version: str | None) -> list[SpeechChunkRow]:
        with self._session() as session:
            stmt = select(SpeechChunkRow)
            if index_version is not None:
                stmt = stmt.where(
                    cast(Any, SpeechChunkRow.index_version) == index_version
                )
            return list(session.exec(stmt).all())

    async def search_speech(
        self,
        query: str,
        *,
        video_id: str | None = None,
        index_version: str | None = None,
        limit: int = 20,
        phrase: bool = False,
    ) -> list[SpeechSearchHit]:
        """BM25/FTS5 lexical search over transcript chunks (both scripts)."""
        expression = _fts_expression(query, phrase=phrase)
        if not expression:
            return []
        return await self._run(self._search_speech, expression, video_id, index_version, limit)

    def _search_speech(
        self, expression: str, video_id: str | None, index_version: str | None, limit: int
    ) -> list[SpeechSearchHit]:
        sql = text(
            "SELECT c.id, c.video_id, c.idx, c.start_s, c.end_s, c.text, c.lang, "
            "bm25(speech_chunks_fts) AS b "
            "FROM speech_chunks_fts f JOIN speech_chunks c ON c.rowid = f.rowid "
            "WHERE speech_chunks_fts MATCH :match "
            "AND (:video_id IS NULL OR c.video_id = :video_id) "
            "AND (:version IS NULL OR c.index_version = :version) "
            "ORDER BY b LIMIT :limit"
        )
        hits: list[SpeechSearchHit] = []
        with self._session() as session:
            rows = session.execute(
                sql,
                {
                    "match": expression,
                    "video_id": video_id,
                    "version": index_version,
                    "limit": limit,
                },
            ).all()
        for row in rows:
            hits.append(
                SpeechSearchHit(
                    chunk_id=str(row[0]),
                    video_id=str(row[1]),
                    idx=int(row[2]),
                    start_s=float(row[3]),
                    end_s=float(row[4]),
                    text=str(row[5]),
                    lang=str(row[6]),
                    score=-float(row[7]),
                )
            )
        return hits


def _fts_tokens(query: str) -> list[str]:
    cleaned = (
        query.replace('"', " ")
        .replace("*", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace("^", " ")
        .replace(":", " ")
        .replace("-", " ")
    )
    return [token for token in cleaned.split() if token]


def _fts_expression(query: str, *, phrase: bool) -> str:
    tokens = _fts_tokens(query)
    if not tokens:
        return ""
    if phrase:
        return '"' + " ".join(tokens) + '"'
    return " ".join(f'"{token}"' for token in tokens)
