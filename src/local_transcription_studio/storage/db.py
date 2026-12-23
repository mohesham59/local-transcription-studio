"""SQLite index of recording sessions.

The session folders (audio, ``segments.jsonl``, ``session.json``, transcripts)
remain the source of truth for content: they are written chunk by chunk and
survive crashes. The database is a fast, searchable catalogue of them. It can
always be rebuilt from the folders (``sync_folder`` / ``rebuild``), which is
also how a damaged database file is recovered.

Reliability:
* every write is one transaction (``with self._tx()``); a failed statement rolls back;
* WAL journal + ``synchronous=FULL``: a crash never leaves a half-written row;
* one connection shared under a lock, so the GUI and pipeline threads can both write;
* schema version in ``PRAGMA user_version``; ``MIGRATIONS`` are applied in order,
  each in its own transaction, after a backup copy of the file is made;
* a database written by a newer version of the app is refused, not modified.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

from ..errors import StudioError

log = logging.getLogger(__name__)

STATUSES = ("recording", "paused", "finishing", "completed", "completed_with_errors", "cancelled", "interrupted", "failed")
SORTS = {
    "newest": "started_at DESC",
    "oldest": "started_at ASC",
    "title": "title COLLATE NOCASE ASC, started_at DESC",
    "longest": "duration_s DESC",
}

# Each entry migrates from version i to i+1. Never edit a released entry: append a new one.
MIGRATIONS: list[str] = [
    # v1: the catalogue
    """
    CREATE TABLE sessions (
        id              TEXT PRIMARY KEY,           -- uuid4 hex, unique forever
        title           TEXT NOT NULL CHECK (length(trim(title)) > 0),
        recording_date  TEXT NOT NULL,              -- local date YYYY-MM-DD
        started_at      TEXT NOT NULL,              -- ISO-8601 with time zone
        ended_at        TEXT,
        duration_s      REAL NOT NULL DEFAULT 0 CHECK (duration_s >= 0),
        audio_source    TEXT,                       -- device label(s) that were recorded
        recording_mode  TEXT,                       -- system_only | system_and_mic
        model           TEXT,
        language        TEXT,                       -- setting: auto | ar | en
        detected_language TEXT,                     -- what the session decided
        status          TEXT NOT NULL,
        folder          TEXT NOT NULL UNIQUE,
        transcript_path TEXT,
        audio_path      TEXT,                       -- NULL when the audio was not kept
        segments        INTEGER NOT NULL DEFAULT 0,
        created_at      TEXT NOT NULL,
        updated_at      TEXT NOT NULL
    );
    """,
    # v2: export history and indexes for the history screen
    """
    ALTER TABLE sessions ADD COLUMN exported_at TEXT;
    CREATE INDEX idx_sessions_started ON sessions (started_at);
    CREATE INDEX idx_sessions_title ON sessions (title COLLATE NOCASE);
    """,
]
SCHEMA_VERSION = len(MIGRATIONS)


class DatabaseError(StudioError):
    """The session database could not be used."""


class SessionNotFound(DatabaseError):
    pass


@dataclass(frozen=True)
class SessionRecord:
    id: str
    title: str
    recording_date: str
    started_at: str
    ended_at: str | None
    duration_s: float
    audio_source: str | None
    recording_mode: str | None
    model: str | None
    language: str | None
    detected_language: str | None
    status: str
    folder: str
    transcript_path: str | None
    audio_path: str | None
    segments: int
    created_at: str
    updated_at: str
    exported_at: str | None = None

    @property
    def started(self) -> datetime:
        return _parse(self.started_at)

    @property
    def ended(self) -> datetime | None:
        return _parse(self.ended_at) if self.ended_at else None

    @property
    def path(self) -> Path:
        return Path(self.folder)

    @property
    def audio_kept(self) -> bool:
        return bool(self.audio_path)


COLUMNS = tuple(f.name for f in fields(SessionRecord))
EDITABLE = set(COLUMNS) - {"id", "created_at", "folder"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt.astimezone() if dt.tzinfo else dt  # local time for display


def new_session_id() -> str:
    return uuid.uuid4().hex


def default_title(started: datetime) -> str:
    return f"Recording {started:%Y-%m-%d %H:%M}"


class SessionDatabase:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.recovered_from: Path | None = None  # set if a damaged file was moved aside
        self._conn = self._open()

    # ------------------------------------------------------------------ opening / migration
    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        return conn

    @staticmethod
    def _configure(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode = WAL")  # (changes the file header: only after the version check)
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute("PRAGMA foreign_keys = ON")

    def _open(self) -> sqlite3.Connection:
        conn = None
        try:
            conn = self._connect()
            conn.execute("PRAGMA quick_check").fetchone()
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        except sqlite3.DatabaseError as exc:  # not a database / malformed: keep the file aside, start fresh
            if conn is not None:
                conn.close()
            aside = self.path.with_name(f"{self.path.name}.damaged-{datetime.now():%Y%m%d-%H%M%S}")
            log.error("session database %s is damaged (%s); moved to %s and rebuilt", self.path, exc, aside)
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(self.path) + suffix)
                if p.exists():
                    p.replace(Path(str(aside) + suffix))
            self.recovered_from = aside
            conn = self._connect()
            version = 0
        if version > len(MIGRATIONS):
            conn.close()
            raise DatabaseError(
                f"The session database was created by a newer version of Local Transcription Studio "
                f"(schema {version}, this version knows {len(MIGRATIONS)}). Please update the app.",
                detail=str(self.path))
        self._configure(conn)
        try:
            self._migrate(conn)
        except sqlite3.Error as exc:  # the file is fine and unchanged (each step is a transaction)
            conn.close()
            raise DatabaseError(f"The session database could not be upgraded: {exc}. It was not changed.",
                                detail=str(self.path)) from exc
        return conn

    def _migrate(self, conn: sqlite3.Connection) -> None:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= len(MIGRATIONS):
            return
        if version > 0:  # keep a copy of the old file before changing it
            backup = self.path.with_name(f"{self.path.name}.v{version}.bak")
            conn.execute("PRAGMA wal_checkpoint(FULL)")
            shutil.copy2(self.path, backup)
            log.info("backed up session database (schema %d) to %s", version, backup)
        for target in range(version + 1, len(MIGRATIONS) + 1):
            try:
                conn.execute("BEGIN IMMEDIATE")
                for statement in _statements(MIGRATIONS[target - 1]):  # not executescript: it would COMMIT
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {target}")
                conn.execute("COMMIT")
                log.info("session database migrated to schema %d", target)
            except Exception:  # roll back the whole step, then re-raise
                conn.execute("ROLLBACK")
                raise

    @property
    def schema_version(self) -> int:
        with self._lock:
            return self._conn.execute("PRAGMA user_version").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One transaction: committed on success, rolled back on any error."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield self._conn
                self._conn.execute("COMMIT")
            except sqlite3.Error as exc:
                self._conn.execute("ROLLBACK")
                raise DatabaseError(f"Could not save to the session database: {exc}.", detail=str(self.path)) from exc
            except BaseException:  # also KeyboardInterrupt: never leave a transaction open
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------ writing
    def add(self, *, folder: Path, started_at: str, id: str | None = None, title: str | None = None,
            status: str = "recording", **values) -> SessionRecord:
        started = _parse(started_at)
        row = dict(
            id=id or new_session_id(), title=(title or "").strip() or default_title(started),
            recording_date=f"{started:%Y-%m-%d}", started_at=started_at, ended_at=None, duration_s=0.0,
            audio_source=None, recording_mode=None, model=None, language=None, detected_language=None,
            status=_status(status), folder=str(Path(folder).resolve()), transcript_path=None, audio_path=None,
            segments=0, created_at=_now(), updated_at=_now(), exported_at=None,
        )
        unknown = set(values) - EDITABLE
        if unknown:
            raise ValueError(f"unknown session fields: {sorted(unknown)}")
        row.update(values)
        with self._tx() as c:
            c.execute(f"INSERT INTO sessions ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                      list(row.values()))
        return self.get(row["id"])

    def update(self, session_id: str, **values) -> SessionRecord:
        if not values:
            return self.get(session_id)
        unknown = set(values) - EDITABLE
        if unknown:
            raise ValueError(f"unknown session fields: {sorted(unknown)}")
        if "status" in values:
            values["status"] = _status(values["status"])
        if "title" in values:
            values["title"] = _title(values["title"])
        values["updated_at"] = _now()
        with self._tx() as c:
            cur = c.execute(f"UPDATE sessions SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?",
                            [*values.values(), session_id])
            if cur.rowcount == 0:
                raise SessionNotFound("This session no longer exists.", detail=session_id)
        return self.get(session_id)

    def rename(self, session_id: str, title: str) -> SessionRecord:
        return self.update(session_id, title=title)

    def delete(self, session_id: str) -> None:
        with self._tx() as c:
            if c.execute("DELETE FROM sessions WHERE id = ?", (session_id,)).rowcount == 0:
                raise SessionNotFound("This session no longer exists.", detail=session_id)

    # ------------------------------------------------------------------ reading
    def get(self, session_id: str) -> SessionRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise SessionNotFound("This session no longer exists.", detail=session_id)
        return SessionRecord(**{k: row[k] for k in COLUMNS})

    def find_by_folder(self, folder: Path) -> SessionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE folder = ?",
                                     (str(Path(folder).resolve()),)).fetchone()
        return SessionRecord(**{k: row[k] for k in COLUMNS}) if row else None

    def list(self, *, search: str = "", sort: str = "newest", limit: int | None = None,
             offset: int = 0) -> list[SessionRecord]:
        if sort not in SORTS:
            raise ValueError(f"sort must be one of {sorted(SORTS)}")
        sql, args = "SELECT * FROM sessions", []
        term = search.strip()
        if term:
            escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql += " WHERE title LIKE ? ESCAPE '\\'"
            args.append(f"%{escaped}%")
        sql += f" ORDER BY {SORTS[sort]}"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            args += [int(limit), int(offset)]
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [SessionRecord(**{k: r[k] for k in COLUMNS}) for r in rows]

    def count(self, search: str = "") -> int:
        return len(self.list(search=search)) if search else self._scalar("SELECT COUNT(*) FROM sessions")

    def total_duration(self) -> float:
        return float(self._scalar("SELECT COALESCE(SUM(duration_s), 0) FROM sessions"))

    def _scalar(self, sql: str):
        with self._lock:
            return self._conn.execute(sql).fetchone()[0]

    # ------------------------------------------------------------------ folders <-> rows
    def sync_folder(self, folder: Path, **extra) -> SessionRecord | None:
        """Create or refresh the row for a session folder from its session.json (content wins)."""
        folder = Path(folder)
        meta_path = folder / "session.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("cannot read %s: %s", meta_path, exc)
            return None
        values = values_from_folder(folder, meta)
        values.update(extra)
        existing = self.find_by_folder(folder)
        if existing:
            values.pop("id", None)
            values.pop("started_at", None)
            if existing.title and meta.get("title") is None:
                values.pop("title", None)  # a rename stored only in the database
            return self.update(existing.id, **values)
        sid = values.pop("id")
        try:
            self.get(sid)
            sid = new_session_id()  # an id collision (e.g. a copied folder): never overwrite another row
        except SessionNotFound:
            pass
        return self.add(folder=folder, id=sid, **values)

    def rebuild(self, roots: list[Path]) -> int:
        """Add every session folder found under ``roots`` that is not in the database yet."""
        added = 0
        for root in roots:
            if not Path(root).is_dir():
                continue
            for folder in sorted(Path(root).iterdir()):
                if (folder / "session.json").exists() and self.find_by_folder(folder) is None:
                    if self.sync_folder(folder):
                        added += 1
        return added

    def prune_missing(self) -> int:
        """Forget rows whose folder was deleted outside the app (files are never touched here)."""
        gone = [r.id for r in self.list() if not Path(r.folder).exists()]
        for sid in gone:
            self.delete(sid)
        return len(gone)


def _statements(script: str) -> list[str]:
    return [s.strip() for s in script.split(";") if s.strip() and not s.strip().startswith("--")]


def _status(value: str) -> str:
    if value not in STATUSES:
        raise ValueError(f"unknown session status: {value}")
    return value


def _title(value: str) -> str:
    title = " ".join((value or "").split())
    if not title:
        raise DatabaseError("A session title cannot be empty.")
    if len(title) > 200:
        raise DatabaseError("A session title can be at most 200 characters.")
    return title


AUDIO_GLOBS = ("system*.wav", "microphone*.wav")


def audio_files(folder: Path) -> list[Path]:
    """Recordings this app made in a session folder (never anything else)."""
    folder = Path(folder)
    return sorted(p for pattern in AUDIO_GLOBS for p in folder.glob(pattern) if p.is_file())


def values_from_folder(folder: Path, meta: dict) -> dict:
    settings = meta.get("settings") or {}
    stats = meta.get("stats") or {}
    started_at = meta.get("created_at") or datetime.fromtimestamp(folder.stat().st_mtime, timezone.utc).isoformat()
    audio = audio_files(folder)
    duration = stats.get("recording_s")
    if duration is None:
        duration = sum(max(0, p.stat().st_size - 44) for p in audio if p.name.startswith("system")) / 32000
    segments = 0
    seg_path = folder / "segments.jsonl"
    if seg_path.exists():
        segments = sum(1 for line in seg_path.read_text(encoding="utf-8").splitlines() if line.strip().endswith("}"))
    transcript = next((folder / n for n in ("transcript_edited.txt", "transcript.txt") if (folder / n).exists()), None)
    status = meta.get("status", "interrupted")
    devices = meta.get("devices") or {}
    return dict(
        id=meta.get("id") or new_session_id(),
        title=meta.get("title") or default_title(_parse(started_at)),
        started_at=started_at,
        ended_at=meta.get("ended_at"),
        duration_s=float(duration),
        audio_source=" + ".join(devices.values()) or None,
        recording_mode=meta.get("mode"),
        model=settings.get("model"),
        language=settings.get("language"),
        detected_language=meta.get("language"),
        status=status if status in STATUSES else "interrupted",
        transcript_path=str(transcript) if transcript else None,
        audio_path=str(audio[0]) if audio else None,
        segments=segments,
    )
