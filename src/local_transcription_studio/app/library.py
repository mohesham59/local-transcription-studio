"""Saved sessions for the dashboard, history and editor screens (read from the session database)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..storage import SessionDatabase, SessionRecord

log = logging.getLogger(__name__)

STATUS_LABELS = {
    "recording": "Recording",
    "paused": "Paused",
    "finishing": "Finishing",
    "completed": "Completed",
    "completed_with_errors": "Completed (with errors)",
    "cancelled": "Cancelled (kept)",
    "interrupted": "Recovered after interruption",
    "failed": "Failed",
}


@dataclass(frozen=True)
class SessionSummary:
    id: str
    title: str
    folder: Path
    created_at: datetime  # local time
    ended_at: datetime | None
    status: str
    duration_s: float
    segments: int
    language: str | None
    preview: str
    edited: bool
    audio_kept: bool
    missing: bool  # folder deleted outside the app
    record: SessionRecord

    @property
    def status_label(self) -> str:
        return "Files missing" if self.missing else STATUS_LABELS.get(self.status, self.status.capitalize())

    @property
    def label(self) -> str:
        return f"{self.title} · {self.created_at:%Y-%m-%d %H:%M} · {_duration(self.duration_s)}"


def _duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def _preview(folder: Path, n: int = 3) -> str:
    """First words of the transcript (reads only the first lines of segments.jsonl)."""
    path = folder / "segments.jsonl"
    texts: list[str] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    texts.append(json.loads(line)["text"])
                except (ValueError, KeyError):
                    continue
                if len(texts) >= n:
                    break
    except OSError:
        return ""
    preview = " ".join(t.strip() for t in texts)
    return preview[:140] + ("…" if len(preview) > 140 else "")


def _local(dt: datetime) -> datetime:
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def summarize(record: SessionRecord) -> SessionSummary:
    folder = Path(record.folder)
    missing = not folder.is_dir()
    return SessionSummary(
        id=record.id, title=record.title, folder=folder, created_at=_local(record.started),
        ended_at=_local(record.ended) if record.ended else None, status=record.status,
        duration_s=record.duration_s, segments=record.segments, language=record.detected_language,
        preview="" if missing else _preview(folder), edited=(folder / "transcript_edited.json").exists(),
        audio_kept=record.audio_kept and not missing, missing=missing, record=record,
    )


class SessionLibrary:
    def __init__(self, db: SessionDatabase) -> None:
        self.db = db

    def count(self) -> int:
        return self.db.count()

    def recent(self, limit: int = 10) -> list[SessionSummary]:
        return [summarize(r) for r in self.db.list(limit=limit)]

    def search(self, text: str = "", sort: str = "newest", limit: int | None = 200) -> list[SessionSummary]:
        return [summarize(r) for r in self.db.list(search=text, sort=sort, limit=limit)]

    def get(self, session_id: str) -> SessionSummary:
        return summarize(self.db.get(session_id))

    def by_folder(self, folder: str | Path) -> SessionSummary | None:
        r = self.db.find_by_folder(Path(folder))
        return summarize(r) if r else None
