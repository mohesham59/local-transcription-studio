"""Files of saved sessions: export, audio retention, deletion, storage usage, temp cleanup.

Safety rules (each enforced here, not in the UI):
* Only files this app created are ever deleted: a folder must contain a
  ``session.json`` whose id matches the database row, and audio means our own
  ``system*.wav`` / ``microphone*.wav`` in that folder (never symlinks). The
  media you were playing in VLC, a browser, etc. is never read from or written to.
* Nothing is deleted without ``confirmed=True``; the UI asks first. Deleting a
  session moves its folder to the desktop Trash when possible (``gio trash``),
  so it can be restored.
* The session that is currently recording is never touched.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..errors import StudioError
from .db import SessionDatabase, SessionRecord, audio_files

log = logging.getLogger(__name__)

KEEP_AUDIO = "keep_audio"
TRANSCRIPTS_ONLY = "transcripts_only"
DELETE_AFTER_EXPORT = "delete_after_export"
RETENTION = {
    KEEP_AUDIO: "Keep audio recordings",
    TRANSCRIPTS_ONLY: "Keep transcripts only (delete the audio once a recording is fully transcribed)",
    DELETE_AFTER_EXPORT: "Delete the audio after the transcript is exported",
}
EXPORT_FORMATS = {
    "txt": "Text (.txt)",
    "txt_timestamps": "Text with timestamps (.txt)",
    "json": "JSON with segments (.json)",
}
TRANSCRIPT_NAMES = re.compile(r"^(transcript.*\.(txt|json)|segments\.jsonl|chunks\.jsonl|session\.json)$")
TEMP_PATTERNS = ("spill/*.npy", "*.tmp", "original/*.tmp")


class ConfirmationNeeded(StudioError):
    """The action deletes data; ask the user, then call again with confirmed=True."""


@dataclass(frozen=True)
class StorageUsage:
    sessions: int
    audio_bytes: int
    transcript_bytes: int
    temp_bytes: int
    temp_files: int
    other_bytes: int  # logs, edit backups
    database_bytes: int
    models_bytes: int

    @property
    def total_bytes(self) -> int:
        """Everything the app stores, models included."""
        return (self.audio_bytes + self.transcript_bytes + self.temp_bytes + self.other_bytes
                + self.database_bytes + self.models_bytes)


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _size(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() and not path.is_symlink() else 0
    except OSError:
        return 0


def _tree_size(root: Path) -> int:
    total = 0
    if root.is_dir():
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                total += _size(Path(dirpath) / f)
    return total


class StorageService:
    def __init__(self, db: SessionDatabase, *, models_dir: Path | None = None, active_dir=None) -> None:
        self.db = db
        self.models_dir = Path(models_dir) if models_dir else None
        self._active_dir = active_dir or (lambda: None)  # callable: folder of the running recording

    # ------------------------------------------------------------------ checks
    def _owned_folder(self, record: SessionRecord) -> Path:
        """The record's folder, but only if it really is one of our session folders."""
        folder = Path(record.folder)
        if folder.is_symlink() or not folder.is_dir():
            raise StudioError(f"The session folder {folder} no longer exists.")
        try:
            meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StudioError(f"{folder} does not look like a session folder; nothing was changed.") from exc
        if meta.get("id") != record.id and not record.folder.endswith(str(meta.get("id"))):
            raise StudioError(f"{folder} belongs to a different session; nothing was changed.")
        return folder

    def _not_active(self, record: SessionRecord) -> None:
        active = self._active_dir()
        if active is not None and Path(active).resolve() == Path(record.folder).resolve():
            raise StudioError("This session is still recording. Stop it first.")

    # ------------------------------------------------------------------ rename
    def rename(self, session_id: str, title: str, *, live_meta: dict | None = None) -> SessionRecord:
        """New title in the database and in the folder's session.json (so a rebuild keeps it)."""
        record = self.db.rename(session_id, title)
        if live_meta is not None:  # recording now: the pipeline writes session.json itself
            live_meta["title"] = record.title
        elif Path(record.folder).is_dir():
            try:
                self._note(self._owned_folder(record), title=record.title)
            except (StudioError, OSError) as exc:
                log.warning("title of %s kept in the database only: %s", session_id, exc)
        return record

    # ------------------------------------------------------------------ export
    def export(self, session_id: str, fmt: str, dest_dir: Path) -> Path:
        """Write the transcript (your edited version if there is one) to ``dest_dir``."""
        from ..app import editor, export  # editor knows the edited-vs-original rule

        if fmt not in EXPORT_FORMATS:
            raise StudioError(f"Unknown export format: {fmt}")
        record = self.db.get(session_id)
        folder = self._owned_folder(record)
        self._not_active(record)
        segments = editor.current_segments(folder)
        if fmt in ("txt", "txt_timestamps"):
            body = export.render(segments, export.PLAIN if fmt == "txt" else export.TIMESTAMPED)
            name = export.default_filename(record.title, _local_date(record),
                                           export.PLAIN if fmt == "txt" else export.TIMESTAMPED)
        else:
            body = json.dumps({"title": record.title, "started_at": record.started_at,
                               "duration_s": record.duration_s, "language": record.detected_language,
                               "model": record.model, "segments": segments}, ensure_ascii=False, indent=2)
            name = export.default_filename(record.title, _local_date(record))[:-4] + ".json"
        try:
            target = export.write_text(Path(dest_dir), name, body)
        except export.ExportError as exc:
            raise StudioError(exc.message) from exc
        self.db.update(session_id, exported_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        return target

    # ------------------------------------------------------------------ audio retention
    def audio_bytes(self, record: SessionRecord) -> int:
        return sum(_size(p) for p in audio_files(Path(record.folder)))

    def delete_audio(self, session_id: str, *, confirmed: bool = False) -> int:
        """Delete this session's recorded audio, keep its transcript. Returns bytes freed."""
        record = self.db.get(session_id)
        folder = self._owned_folder(record)
        self._not_active(record)
        files = [p for p in audio_files(folder) if not p.is_symlink()]
        if not files:
            self.db.update(session_id, audio_path=None)
            return 0
        if not confirmed:
            raise ConfirmationNeeded(
                f"Delete the audio of '{record.title}' ({human_size(sum(map(_size, files)))})? The transcript "
                "is kept, but the recording cannot be listened to or transcribed again.")
        freed = 0
        for p in files:
            freed += _size(p)
            p.unlink()
        self._note(folder, audio_deleted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.db.update(session_id, audio_path=None)
        log.info("deleted audio of session %s (%d bytes)", session_id, freed)
        return freed

    def fully_transcribed(self, record: SessionRecord) -> bool:
        """True only when every part of the recording has text: the condition for automatic audio removal."""
        if record.status != "completed":
            return False
        try:
            meta = json.loads((Path(record.folder) / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        stats = meta.get("stats") or {}
        return not meta.get("errors") and stats.get("failed", 0) == 0 and \
            stats.get("processed", 0) + stats.get("silent", 0) >= stats.get("chunks", 0)

    def apply_retention(self, session_id: str, policy: str, *, event: str) -> str | None:
        """Run the user's retention setting after ``event`` ('completed' or 'exported'). Returns a note."""
        record = self.db.get(session_id)
        wanted = (policy == TRANSCRIPTS_ONLY and event == "completed") or \
                 (policy == DELETE_AFTER_EXPORT and event == "exported")
        if not wanted or not record.audio_path:
            return None
        if not self.fully_transcribed(record):
            return ("The audio was kept because part of the recording has no text yet "
                    "(you chose to delete audio only for fully transcribed recordings).")
        freed = self.delete_audio(session_id, confirmed=True)  # confirmed once, when the setting was chosen
        return f"The audio ({human_size(freed)}) was deleted as set in Settings → Storage. The transcript is kept."

    # ------------------------------------------------------------------ deleting sessions
    def delete_session(self, session_id: str, *, confirmed: bool = False) -> str:
        """Remove a session: folder to the Trash (or deleted if there is no Trash), row removed."""
        record = self.db.get(session_id)
        self._not_active(record)
        folder = Path(record.folder)
        if not folder.exists():  # already gone outside the app: just forget it
            self.db.delete(session_id)
            return "The session's files were already gone; it was removed from the history."
        folder = self._owned_folder(record)
        if not confirmed:
            raise ConfirmationNeeded(
                f"Delete '{record.title}'? Its transcript and audio go to the Trash.")
        how = _to_trash(folder)
        if how is None:
            shutil.rmtree(folder)
            how = "deleted permanently (no Trash is available on this system)"
        self.db.delete(session_id)
        log.info("session %s %s", session_id, how)
        return f"'{record.title}' was {how}."

    # ------------------------------------------------------------------ usage / cleanup
    def temp_files(self, roots: list[Path]) -> list[Path]:
        active = self._active_dir()
        active = Path(active).resolve() if active else None
        out: list[Path] = []
        for root in {Path(r) for r in roots}:
            if not root.is_dir():
                continue
            for meta in root.glob("*/session.json"):
                folder = meta.parent
                if active is not None and folder.resolve() == active:
                    continue  # its spill files are in use
                for pattern in TEMP_PATTERNS:
                    out.extend(p for p in folder.glob(pattern) if p.is_file() and not p.is_symlink())
        exports = [p for r in roots for p in Path(r).glob("*.part")] if roots else []
        return sorted(set(out + exports))

    def cleanup_temp(self, roots: list[Path]) -> tuple[int, int]:
        """Delete leftover temporary files (spilled audio parts, half-written files). Returns (files, bytes)."""
        files, freed = 0, 0
        for p in self.temp_files(roots):
            size = _size(p)
            try:
                p.unlink()
            except OSError as exc:
                log.warning("could not delete %s: %s", p, exc)
                continue
            files += 1
            freed += size
            spill = p.parent
            if spill.name == "spill" and not any(spill.iterdir()):
                spill.rmdir()
        return files, freed

    def usage(self, roots: list[Path]) -> StorageUsage:
        temp = self.temp_files(roots)
        temp_set = set(temp)
        audio = transcript = other = 0
        folders = set()
        for root in {Path(r) for r in roots} | {Path(r.folder).parent for r in self.db.list()}:
            if not root.is_dir():
                continue
            for meta in root.glob("*/session.json"):
                folder = meta.parent
                if folder in folders:
                    continue
                folders.add(folder)
                audio_set = set(audio_files(folder))
                for dirpath, _dirs, names in os.walk(folder):
                    for name in names:
                        p = Path(dirpath) / name
                        if p in temp_set:
                            continue
                        size = _size(p)
                        if p in audio_set:
                            audio += size
                        elif Path(dirpath) == folder and TRANSCRIPT_NAMES.match(name):
                            transcript += size
                        else:
                            other += size
        db_bytes = sum(_size(Path(str(self.db.path) + s)) for s in ("", "-wal", "-shm"))
        return StorageUsage(
            sessions=self.db.count(), audio_bytes=audio, transcript_bytes=transcript,
            temp_bytes=sum(_size(p) for p in temp), temp_files=len(temp), other_bytes=other,
            database_bytes=db_bytes, models_bytes=_tree_size(self.models_dir) if self.models_dir else 0)

    @staticmethod
    def _note(folder: Path, **changes) -> None:
        path = folder / "session.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta.update(changes)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def _local_date(record: SessionRecord):
    try:
        return record.started.date()
    except ValueError:
        return None


def _to_trash(folder: Path) -> str | None:
    gio = shutil.which("gio")
    if not gio:
        return None
    try:
        r = subprocess.run([gio, "trash", str(folder)], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode == 0 and not folder.exists():
        return "moved to the Trash"
    log.warning("gio trash failed for %s: %s", folder, r.stderr.strip())
    return None
