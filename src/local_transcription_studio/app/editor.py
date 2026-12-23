"""Editing a session transcript without losing the generated original.

The editor works on plain text, one segment per line::

    [00:01:07] النهارده هنتكلم عن Kubernetes
    [00:01:15] and how the scheduler works.

* Lines keep their timestamp; a line without one continues the segment above
  on a new line (newlines and blank lines inside a segment are kept).
* Deleting a line deletes that segment.
* "Save" writes ``transcript_edited.*`` next to the original; the generated
  ``transcript.*`` and ``segments.jsonl`` are never touched by it.
* Replacing the original requires ``confirmed=True`` and first copies the
  generated files to ``original/`` (only once, so the very first version survives).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..errors import StudioError
from ..transcription.language import text_direction
from ..transcription.result import format_timestamp

RLM = "\u200f"  # invisible right-to-left mark: makes an Arabic line display RTL in the editor box
BIDI_MARKS = dict.fromkeys(map(ord, "\u200e\u200f\u061c"))
TS_RE = re.compile(r"^\s*\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]\s?(.*)$")
DRAFT = "transcript_draft.json"  # autosaved, not-yet-saved editor text (see save_draft)
REFINED_DRAFT = "transcript_refined_draft.json"  # the same for the Refined view
EDITED = ("transcript_edited.txt", "transcript_edited_timestamps.txt", "transcript_edited.json")
ORIGINAL = ("transcript.txt", "transcript_timestamps.txt", "transcript.json")


class OverwriteConfirmationRequired(StudioError):
    """Replacing the generated transcript needs an explicit yes from the user."""


@dataclass(frozen=True)
class LoadedTranscript:
    text: str
    source: str  # "edited" | "original"
    segments: int


def _mark(line: str) -> str:
    return RLM + line if line and text_direction(line) == "rtl" else line


def to_text(segments: list[dict]) -> str:
    """Editor text. Arabic lines get an invisible RLM, so a line that starts with an English term
    still displays right-to-left; parse_text removes it again."""
    lines = []
    for s in segments:
        first, *rest = s["text"].strip("\n ").split("\n")
        lines.append(f"[{format_timestamp(s['start'])}] {_mark(first.strip())}")
        lines.extend(_mark(r.strip()) for r in rest)
    return "\n".join(lines)


def parse_text(text: str) -> list[dict]:
    """Editor text -> segments (start, text), keeping the user's line breaks.

    Only the display marks this editor inserts are removed; everything else (Arabic letters,
    diacritics, punctuation, English terms) is kept exactly as typed.
    """
    out: list[dict] = []
    blanks = 0
    for raw in text.translate(BIDI_MARKS).splitlines():  # display marks never reach the saved files
        line = raw.strip()
        if not line:
            blanks += 1
            continue
        m = TS_RE.match(line)
        if m:
            h, mi, sec, body = m.groups()
            start = int(h or 0) * 3600 + int(mi) * 60 + int(sec)
            out.append({"start": float(start), "text": body.strip()})
        elif out:
            gap = "\n" * (min(blanks, 1) + 1) if out[-1]["text"] else ""
            out[-1]["text"] = f"{out[-1]['text']}{gap}{line}"
        else:
            out.append({"start": 0.0, "text": line})
        blanks = 0
    out = [seg for seg in out if seg["text"]]  # a timestamp with no words is not a segment
    for i, seg in enumerate(out):  # end = next start (approximate; edits change wording, not timing)
        seg["end"] = out[i + 1]["start"] if i + 1 < len(out) else seg["start"]
    return out


def original_segments(folder: Path) -> list[dict]:
    folder = Path(folder)
    if (folder / "transcript.json").exists():
        return json.loads((folder / "transcript.json").read_text(encoding="utf-8"))["segments"]
    from ..pipeline.store import SessionStore

    return SessionStore.open(folder).segments()


def current_segments(folder: Path) -> list[dict]:
    """The user's edited segments if saved, else the generated ones (what an export contains)."""
    edited = Path(folder) / "transcript_edited.json"
    if edited.exists():
        return json.loads(edited.read_text(encoding="utf-8"))["segments"]
    return original_segments(Path(folder))


def load(folder: Path) -> LoadedTranscript:
    """The latest saved edit if there is one, else the generated transcript."""
    folder = Path(folder)
    edited = folder / "transcript_edited.json"
    if edited.exists():
        segs = json.loads(edited.read_text(encoding="utf-8"))["segments"]
        return LoadedTranscript(to_text(segs), "edited", len(segs))
    segs = original_segments(folder)
    return LoadedTranscript(to_text(segs), "original", len(segs))


def load_original(folder: Path) -> LoadedTranscript:
    segs = original_segments(folder)
    return LoadedTranscript(to_text(segs), "original", len(segs))


def _write(folder: Path, names: tuple[str, str, str], segs: list[dict], extra: dict) -> None:
    from .export import plain_text, timestamped_text

    payload = json.dumps(dict(extra, segments=segs), ensure_ascii=False, indent=2)
    for name, content in zip(names, (plain_text(segs), timestamped_text(segs), payload)):
        tmp = folder / (name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(folder / name)


def save_edits(folder: Path, text: str) -> Path:
    """Save the user's edited version next to the original (never overwrites the original)."""
    folder = Path(folder)
    segs = parse_text(text)
    _write(folder, EDITED, segs, {"edited_at": datetime.now().isoformat(timespec="seconds")})
    discard_draft(folder)  # saved: the autosaved draft is no longer needed
    return folder / EDITED[0]


# ---------------------------------------------------------------------- autosaved drafts


@dataclass(frozen=True)
class Draft:
    text: str
    saved_at: datetime


def save_draft(folder: Path, text: str, name: str = DRAFT) -> Draft:
    """Autosave unsaved editor text (exactly as typed) so it survives a closed tab or a crash."""
    folder = Path(folder)
    if not (folder / "session.json").exists():
        raise StudioError("This session folder no longer exists; the draft was not saved.")
    now = datetime.now()
    tmp = folder / (name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"text": text, "saved_at": now.isoformat(timespec="seconds")}, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(folder / name)
    return Draft(text, now)


def load_draft(folder: Path, name: str = DRAFT) -> Draft | None:
    path = Path(folder) / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Draft(data["text"], datetime.fromisoformat(data["saved_at"]))
    except (OSError, ValueError, KeyError):
        return None


def discard_draft(folder: Path, name: str = DRAFT) -> None:
    (Path(folder) / name).unlink(missing_ok=True)


def replace_original(folder: Path, text: str, *, confirmed: bool = False) -> Path:
    folder = Path(folder)
    if not confirmed:
        raise OverwriteConfirmationRequired(
            "Replace the generated transcript with your edited text? A copy of the generated "
            "version is kept in the session's 'original' folder."
        )
    backup = folder / "original"
    if not backup.exists():
        backup.mkdir()
        for name in ORIGINAL:
            if (folder / name).exists():
                shutil.copy2(folder / name, backup / name)
    segs = parse_text(text)
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8")) if (folder / "session.json").exists() else {}
    _write(folder, ORIGINAL, segs, {"session": meta.get("id"), "language": meta.get("language"),
                                    "replaced_by_user_at": datetime.now().isoformat(timespec="seconds")})
    save_edits(folder, text)  # the edited copy matches the new original
    return folder / ORIGINAL[0]


def replace_all(text: str, find: str, replacement: str, whole_word: bool = True) -> tuple[str, int]:
    """Correct a recurring term everywhere (e.g. "كوبرنيتس" -> "Kubernetes"). Timestamps are never changed."""
    if not find.strip():
        return text, 0
    word = r"(?<![\w])" + re.escape(find) + r"(?![\w])" if whole_word else re.escape(find)
    pattern = re.compile(word, re.IGNORECASE if find.isascii() else 0)
    out, total = [], 0
    for line in text.split("\n"):
        m = TS_RE.match(line)
        if m:
            prefix = line[: len(line) - len(m.group(4))]
            body, n = pattern.subn(lambda _: replacement, m.group(4))
            out.append(prefix + body)
        else:
            body, n = pattern.subn(lambda _: replacement, line)
            out.append(body)
        total += n
    return "\n".join(out), total
