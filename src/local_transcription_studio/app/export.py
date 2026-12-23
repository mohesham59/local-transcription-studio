"""Transcript export: the two text formats, safe file names, and writing without overwriting.

Formats (UTF-8, ``\\n`` line endings, no byte-order mark):

* plain       – only the spoken text, one segment per line (line breaks you
                added inside a segment are kept)::

                  وزي ما كنا قلنا قبل كده إن الـ Pod هي أصغر Component في Kubernetes.
                  The container is running inside the Pod.

* timestamped – each segment starts with its start time::

                  [00:00:05] وزي ما كنا قلنا قبل كده إن الـ Pod هي أصغر Component في Kubernetes.
                  [00:00:12] The container is running inside the Pod.

The text is written exactly as it is in the transcript: no translation, no
summarising, no normalisation of Arabic letters. Only the invisible direction
marks the editor adds for display are removed.
"""

from __future__ import annotations

import os
import re
import unicodedata
from datetime import date
from pathlib import Path

from ..errors import StudioError
from ..transcription.result import format_timestamp

PLAIN, TIMESTAMPED, LECTURE = "plain", "timestamped", "lecture"
KINDS = {
    LECTURE: "Lecture transcript (speaker header, [m:ss] \"…\" paragraphs)",
    PLAIN: "Plain transcript (spoken text only)",
    TIMESTAMPED: "Timestamped transcript ([hh:mm:ss] per segment)",
}
BIDI_MARKS = dict.fromkeys(map(ord, "\u200e\u200f\u061c"))
MAX_STEM = 100
WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


class ExportError(StudioError):
    pass


def _clean(text: str) -> str:
    return text.translate(BIDI_MARKS).replace("\r\n", "\n").replace("\r", "\n").strip()


def plain_text(segments: list[dict]) -> str:
    lines = [_clean(s["text"]) for s in segments]
    body = "\n".join(t for t in lines if t)
    return body + "\n" if body else ""


def timestamped_text(segments: list[dict]) -> str:
    lines = [f"[{format_timestamp(s['start'])}] {_clean(s['text'])}" for s in segments if _clean(s["text"])]
    return "\n".join(lines) + "\n" if lines else ""


def render(segments: list[dict], kind: str, *, speaker: str = "Speaker", paragraphs: bool = False) -> str:
    """``paragraphs``: the segments already are paragraphs (the Refined view); otherwise the lecture
    format groups the raw segments into paragraphs first (without changing a word)."""
    if kind == LECTURE:
        from ..refine.paragraphs import build_paragraphs
        from ..refine.pipeline import lecture_text

        paras = segments if paragraphs else [{"start": p.start, "text": p.text} for p in build_paragraphs(segments)]
        return _clean(lecture_text(paras, speaker))
    if kind == PLAIN:
        return plain_text(segments)
    if kind == TIMESTAMPED:
        return timestamped_text(segments)
    raise ExportError(f"Unknown export format: {kind}")


def slug(text: str) -> str:
    """'Kubernetes Lecture: Pods & Nodes' -> 'kubernetes_lecture_pods_nodes'; Arabic letters are kept."""
    text = unicodedata.normalize("NFC", text.translate(BIDI_MARKS)).lower()
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE)  # \w: letters/digits of any script, and _
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:MAX_STEM].rstrip("_")


def default_filename(title: str, recorded: date | None, kind: str = PLAIN) -> str:
    """kubernetes_lecture_2026-12-22.txt (timestamped: kubernetes_lecture_2026-12-22_timestamps.txt)."""
    stem = slug(title) or "transcript"
    if recorded is not None:
        day = f"{recorded:%Y-%m-%d}"
        stem = re.sub(r"_?(recording_)?\d{4}_\d{2}_\d{2}(_\d{2}_\d{2})?$", "", stem) or "recording"
        stem = f"{stem}_{day}"
    return f"{stem}{ {TIMESTAMPED: '_timestamps', LECTURE: '_lecture'}.get(kind, '')}.txt"


def safe_filename(name: str) -> str:
    """Make a user-typed file name safe: no folders, no hidden or reserved names, always .txt."""
    raw = name.translate(BIDI_MARKS).strip()
    if not raw:
        raise ExportError("Please enter a file name.")
    if "/" in raw or "\\" in raw or raw in (".", ".."):
        raise ExportError("The file name cannot contain '/' or '\\'. Choose the folder in 'Output folder'.")
    stem = raw[:-4] if raw.lower().endswith(".txt") else raw
    stem = re.sub(r'[<>:"|?*\x00-\x1f]', "_", stem).strip(" .")
    stem = re.sub(r"\s+", "_", stem)
    if not stem:
        raise ExportError("Please enter a file name with letters or digits.")
    if stem.lower() in WINDOWS_RESERVED:
        stem += "_transcript"
    return stem[:MAX_STEM] + ".txt"


def unique_path(folder: Path, filename: str) -> Path:
    """Never overwrite: lecture.txt -> lecture_2.txt -> lecture_3.txt …"""
    target = folder / filename
    stem, ext = os.path.splitext(filename)
    n = 2
    while target.exists() or target.is_symlink():
        target = folder / f"{stem}_{n}{ext}"
        n += 1
    return target


def write_text(folder: Path, filename: str, text: str) -> Path:
    """Write UTF-8 text to a new file in ``folder`` (atomic; never replaces an existing file)."""
    folder = Path(folder).expanduser()
    if not folder.is_absolute():
        raise ExportError("Please enter a full folder path, for example /home/you/Transcripts.")
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"Cannot create the folder {folder}: {exc.strerror}.") from exc
    if not os.access(folder, os.W_OK):
        raise ExportError(f"The folder {folder} is not writable.")
    target = unique_path(folder, filename)
    tmp = folder / f".{target.name}.part"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, target)  # appears complete or not at all; fails instead of overwriting
        except FileExistsError:
            raise
        except OSError:  # no hard links (FAT/exFAT USB drives): exclusive create, still never overwrites
            with open(target, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
    except FileExistsError:
        return write_text(folder, filename, text)  # the name was taken meanwhile: pick the next one
    except OSError as exc:
        raise ExportError(f"Could not write {target}: {exc.strerror}.") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return target
