"""SQLite metadata store (SQLModel) with async wrappers.

Public methods are async: each runs a short synchronous SQLite transaction in a
worker thread so the event loop stays responsive. SQLite is the only supported
backend for now; the interface is intentionally small.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar, cast

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlmodel import Field, Session, SQLModel, create_engine, delete, select

from sceneseek.domain.errors import NotFoundError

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


_UPDATABLE_VIDEO_FIELDS = {
    "status",
    "error",
    "index_version",
    "segments_total",
    "segments_done",
    "segments_failed",
    "warnings",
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
