"""Transcript persistence for one session (crash-safe, append-only).

Layout of a session folder::

    session.json         status, settings, pauses, counters (atomic rewrite)
    segments.jsonl       one committed segment per line, fsync'd per chunk
    chunks.jsonl         one line per processed chunk (id, index, times, status)
    removed.jsonl        every piece of recognised text that was NOT put in the transcript, with
                         the reason (suspected hallucination, heard twice in an overlap, echo)
    system.wav           recorded audio (and microphone.wav in mic mode)
    transcript.txt       final plain transcript (written on stop)
    transcript.json      final structured transcript (written on stop)
    session.log          log of this session
    spill/               backlog chunks waiting on disk (normally empty)

After a crash the folder still holds every committed segment and the audio
(header repaired on recovery), plus enough to transcribe the remainder.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..audio.wav import repair_wav
from ..transcription.result import TranscribedSegment, format_timestamp

log = logging.getLogger(__name__)

ACTIVE_STATES = {"recording", "paused", "finishing"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class SessionStore:
    def __init__(self, folder: Path, meta: dict) -> None:
        self.dir = Path(folder)
        self.meta = meta
        self._fh: dict[str, object] = {}  # file name -> open append handle
        self._meta_lock = threading.Lock()  # pipeline threads and the controller both update session.json

    # ---------------------------------------------------------------- create / open
    @classmethod
    def create(cls, root: Path, settings: dict | None = None) -> "SessionStore":
        sid = uuid.uuid4().hex  # globally unique session id (the folder name uses its first 8 characters)
        folder = Path(root) / f"{datetime.now():%Y%m%d-%H%M%S}-{sid[:8]}"
        folder.mkdir(parents=True, exist_ok=False)
        meta = {
            "id": sid, "title": None, "created_at": _now(), "updated_at": _now(), "status": "recording",
            "settings": settings or {}, "language": None, "language_reason": None,
            "pauses": [], "errors": [], "stats": {}, "ended_at": None,
        }
        store = cls(folder, meta)
        store.save_meta()
        return store

    @classmethod
    def open(cls, folder: Path) -> "SessionStore":
        folder = Path(folder)
        meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        return cls(folder, meta)

    # ---------------------------------------------------------------- writing
    def save_meta(self, **changes) -> None:
        with self._meta_lock:
            self.meta.update(changes)
            self.meta["updated_at"] = _now()
            _atomic_write(self.dir / "session.json", json.dumps(self.meta, ensure_ascii=False, indent=2))

    def _append(self, name: str, lines: list[dict]) -> None:
        fh = self._fh.get(name)
        if fh is None:
            fh = self._fh[name] = open(self.dir / name, "a", encoding="utf-8")
        for line in lines:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    def append_segments(self, chunk_index: int, segments: list[TranscribedSegment]) -> None:
        if segments:
            self._append("segments.jsonl", [dict(s.to_dict(), chunk=chunk_index) for s in segments])

    def record_chunk(self, index: int, start: float, end: float, status: str, **extra) -> None:
        """``start``/``end``: the chunk's audio on the recording timeline (seconds in the WAV);
        ``new_start`` (in ``extra``) is where its new audio begins after an overlap."""
        cid = f"{self.meta['id'][:8]}-{index:05d}"
        self._append("chunks.jsonl", [dict(id=cid, index=index, start=round(start, 3), end=round(end, 3),
                                           status=status, **extra)])

    def append_removed(self, items: list[dict]) -> None:
        if items:
            self._append("removed.jsonl", items)

    def removed(self) -> list[dict]:
        return self._read_jsonl("removed.jsonl")

    def _read_jsonl(self, name: str) -> list[dict]:
        path = self.dir / name
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    def add_error(self, message: str) -> None:
        self.meta["errors"] = (self.meta.get("errors") or [])[-49:] + [{"at": _now(), "message": message}]
        self.save_meta()

    def add_pause(self, at_s: float) -> None:
        self.meta["pauses"].append({"at_s": round(at_s, 3), "paused_at": _now(), "resumed_at": None})
        self.save_meta()

    def mark_resumed(self) -> None:
        if self.meta["pauses"] and self.meta["pauses"][-1]["resumed_at"] is None:
            self.meta["pauses"][-1]["resumed_at"] = _now()
            self.save_meta()

    # ---------------------------------------------------------------- reading
    def segments(self) -> list[dict]:
        path = self.dir / "segments.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("ignoring truncated line in %s", path)  # crash mid-write
        return out

    def chunks(self) -> list[dict]:
        path = self.dir / "chunks.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    # ---------------------------------------------------------------- finishing
    def finalize(self, status: str, **meta) -> None:
        segs = self.segments()
        text = "\n".join(s["text"] for s in segs)
        _atomic_write(self.dir / "transcript.txt", text + ("\n" if text else ""))
        stamped = "\n".join(f"[{format_timestamp(s['start'])}] {s['text']}" for s in segs)
        _atomic_write(self.dir / "transcript_timestamps.txt", stamped + ("\n" if stamped else ""))
        _atomic_write(self.dir / "transcript.json", json.dumps(
            {"session": self.meta["id"], "language": self.meta.get("language"), "segments": segs},
            ensure_ascii=False, indent=2))
        self.close()
        self.save_meta(status=status, ended_at=_now(), **meta)

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh.clear()

    def discard(self) -> None:
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)


# -------------------------------------------------------------------- recovery


@dataclass
class RecoveredSession:
    store: SessionStore
    previous_status: str
    segments: int
    transcribed_until: float  # end of the last processed chunk (s)
    audio_files: list[Path] = field(default_factory=list)


def find_interrupted(root: Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    out = []
    for meta in sorted(root.glob("*/session.json")):
        try:
            status = json.loads(meta.read_text(encoding="utf-8")).get("status")
        except (OSError, json.JSONDecodeError):
            continue
        if status in ACTIVE_STATES:
            out.append(meta.parent)
    return out


def recover(folder: Path) -> RecoveredSession:
    """Make an interrupted session consistent: repair WAV headers, write the
    transcript files from what was committed, mark it ``interrupted``."""
    store = SessionStore.open(folder)
    prev = store.meta.get("status", "?")
    wavs = sorted(Path(folder).glob("*.wav"))
    for w in wavs:
        repair_wav(w)
    # Transcribed audio = the contiguous run of finished chunks from the start;
    # anything after the first failed/missing chunk still needs transcription.
    until = 0.0
    for expected, c in enumerate(sorted(store.chunks(), key=lambda c: c["index"])):
        if c["index"] != expected or c.get("status") not in ("done", "silent"):
            break
        until = c["end"]
    store.finalize("interrupted", transcribed_until=until)
    log.info("recovered session %s (was %s), transcribed until %.1fs", folder, prev, until)
    return RecoveredSession(store, prev, len(store.segments()), until, wavs)
