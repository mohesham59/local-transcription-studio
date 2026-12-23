"""Segment merging: chunk results → one ordered, duplicate-free transcript.

Duplicates can only arise in the ``overlap`` region that follows a forced
cut (the same audio is heard by two chunks). They are removed by:

1. **time** – a segment of the new chunk that lies entirely inside audio the
   previous chunk already covered is dropped;
2. **text** – the longest run of leading words of the new chunk that repeats
   the last words already committed is removed (compared after normalising
   case, punctuation, Arabic diacritics and alef forms).

A third, different kind of repeat is removed too: **prompt echo**. Each chunk
is transcribed with the end of the transcript so far as context. On a short or
nearly silent chunk Whisper sometimes "transcribes" that context again, a
sentence nobody said a second time (found in Phase 9 testing, at the end of a
lecture excerpt). A segment of 5+ words whose whole text already appears, word
for word, in that context is dropped, but only if the audio under it is mostly
quiet: a speaker who really says a sentence again produces speech energy there,
and that repetition is kept (Phase 12: repetitions are never removed for being
redundant).

Nothing is removed silently: every removed piece of text is kept in
``removed`` with its reason, time and chunk, and the session saves it
(``removed.jsonl``) so it can be reviewed.

Segments are committed strictly in chunk order with non-decreasing
timestamps. Only committed (final) segments are ever published.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import replace

from ..transcription.result import TranscribedSegment
from .chunker import FRAME, SR, Chunk, frame_db

log = logging.getLogger(__name__)

MAX_OVERLAP_WORDS = 12
TAIL_WORDS = 40
MIN_ECHO_WORDS = 5  # shorter lines ("yes", "okay so") are repeated for real all the time
ECHO_MAX_VOICED = 0.35  # an echo sits on (mostly) quiet audio; real speech has energy in more frames
VOICED_DB = -45.0


def norm_word(w: str) -> str:
    w = unicodedata.normalize("NFKC", w).lower()
    w = re.sub(r"[\u064B-\u0652\u0640]", "", w)
    w = w.translate(str.maketrans("أإآ", "ااا"))
    return re.sub(r"[^\w]", "", w)


def overlap_length(tail: list[str], words: list[str], trust_single: bool = False) -> int:
    """Number of leading ``words`` that repeat the end of ``tail``.

    One-word matches only count for words of 4+ characters, so a common
    short word ("the", "في") is not removed by coincidence, unless
    ``trust_single`` (the segment's timing already places it in the overlap).
    """
    t = [norm_word(x) for x in tail[-MAX_OVERLAP_WORDS:]]
    w = [norm_word(x) for x in words[:MAX_OVERLAP_WORDS]]
    for k in range(min(len(t), len(w)), 0, -1):
        if t[-k:] == w[:k] and all(w[:k]):
            if k >= 2 or len(w[0]) >= 4 or trust_single:
                return k
    return 0


def is_echo(context: list[str], words: list[str]) -> bool:
    """True if all of ``words`` (5 or more) appear as one contiguous run inside ``context``."""
    w = [x for x in (norm_word(t) for t in words) if x]
    if len(w) < MIN_ECHO_WORDS:
        return False
    c = [x for x in (norm_word(t) for t in context) if x]
    return any(c[i:i + len(w)] == w for i in range(len(c) - len(w) + 1))


def voiced_fraction(chunk: Chunk, start: float, end: float) -> float | None:
    """Share of 30 ms frames with speech-level energy between ``start`` and ``end`` (timeline
    seconds) inside this chunk's audio; None if the chunk carries no samples (unknown)."""
    if chunk.samples.size < FRAME:
        return None
    a = max(0, int((start - chunk.start) * SR))
    b = min(chunk.samples.size, int((end - chunk.start) * SR))
    db = frame_db(chunk.samples[a:b])
    if db.size == 0:
        return 0.0
    return float((db > VOICED_DB).mean())


class SegmentMerger:
    def __init__(self) -> None:
        self.committed_until = 0.0  # end of audio already covered by committed chunks
        self.last_end = 0.0
        self.tail: list[str] = []
        self.next_chunk = 0
        self.duplicates_removed = 0  # words
        self.echoes_removed = 0  # segments: the model repeated its context (see module docstring)
        self.repeats_kept = 0  # segments that repeat the context but were really spoken again
        self.removed: list[dict] = []  # every removed text, with reason (the session saves and clears it)

    def _removed(self, chunk: Chunk, seg: TranscribedSegment, text: str, reason: str) -> None:
        self.removed.append(dict(chunk=chunk.index, start=round(seg.start, 3), end=round(seg.end, 3),
                                 text=text, reason=reason))

    @property
    def tail_text(self) -> str:
        return " ".join(self.tail)

    def merge(self, chunk: Chunk, segments: list[TranscribedSegment]) -> list[TranscribedSegment]:
        if chunk.index != self.next_chunk:
            raise ValueError(f"chunk {chunk.index} arrived out of order (expected {self.next_chunk})")
        self.next_chunk += 1
        out: list[TranscribedSegment] = []
        overlapped = chunk.overlap_samples > 0
        overlap_end = chunk.new_audio_start
        context = list(self.tail)  # what the model was given as previous text for this chunk
        for seg in sorted(segments, key=lambda s: s.start):
            if not seg.text:
                continue
            if is_echo(context, seg.text.split()):
                voiced = voiced_fraction(chunk, seg.start, seg.end)
                if voiced is not None and voiced > ECHO_MAX_VOICED:
                    self.repeats_kept += 1  # spoken again for real: keep it
                    log.info("chunk %d: kept a repeated sentence (speech in %.0f%% of its audio): %r",
                             chunk.index, voiced * 100, seg.text)
                else:
                    self.echoes_removed += 1
                    self.duplicates_removed += len(seg.text.split())
                    self._removed(chunk, seg, seg.text, "echo_of_previous_text")
                    log.info("chunk %d: dropped a segment that repeats the previous text over quiet audio: %r",
                             chunk.index, seg.text)
                    continue
            if overlapped and seg.end <= overlap_end + 0.05:
                self.duplicates_removed += len(seg.text.split())
                self._removed(chunk, seg, seg.text, "overlap_heard_twice")
                continue  # entirely inside audio the previous chunk covered
            text = seg.text
            if overlapped and not out and seg.start < overlap_end + 1.0:
                words = text.split()
                k = overlap_length(self.tail, words, trust_single=seg.start < overlap_end)
                if k:
                    self.duplicates_removed += k
                    self._removed(chunk, seg, " ".join(words[:k]), "overlap_heard_twice")
                    text = " ".join(words[k:])
                    if not text:
                        continue
            start = max(seg.start, self.last_end)
            end = max(seg.end, start)
            seg = replace(seg, text=text, start=round(start, 3), end=round(end, 3))
            out.append(seg)
            self.last_end = end
            self.tail = (self.tail + text.split())[-TAIL_WORDS:]
        self.committed_until = max(self.committed_until, chunk.end)
        return out

    def skip(self, chunk: Chunk) -> None:
        """Account for a chunk that produced no transcript (silent or failed)."""
        if chunk.index != self.next_chunk:
            raise ValueError(f"chunk {chunk.index} arrived out of order (expected {self.next_chunk})")
        self.next_chunk += 1
        self.committed_until = max(self.committed_until, chunk.end)
