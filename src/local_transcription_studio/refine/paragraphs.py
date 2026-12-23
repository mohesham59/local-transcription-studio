"""Group transcript segments into readable paragraphs, each starting with a real timestamp.

Whisper's segments are short (a few seconds). A lecture transcript reads better
in paragraphs, so consecutive segments are joined until one of these happens:

* a meaningful pause (``PAUSE_S`` of silence between two segments);
* the speaker starts a new explanation: a segment opens with a cue such as
  "طب", "تعالوا نشوف", "يعني مثلاً", "أول حاجة" (only once the paragraph has
  ``MIN_WORDS``, so short sentences are not each a paragraph);
* the paragraph is long enough and a sentence has just ended;
* it reaches ``MAX_WORDS``.

The timestamp of a paragraph is the start of its first segment: an actual time
from the speech engine, never an invented one. Two paragraphs never show the
same timestamp: if they would, they are one paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PAUSE_S = 2.0       # silence that ends a paragraph (once it has MIN_WORDS)
MIN_WORDS = 20      # a paragraph is not cut below this, except by a long pause
LONG_PAUSE_S = 4.0  # ... which always starts a new paragraph
TARGET_WORDS = 70   # from here, a finished sentence ends the paragraph
MAX_WORDS = 110     # hard limit

# Openings of a new explanation or example (compared without diacritics or hamza forms)
CUES = (
    "طب", "طيب", "تعالوا نشوف", "تعالى نشوف", "تعالو نشوف", "يعني مثلا", "مثلا", "خلينا", "نيجي",
    "اول حاجة", "تاني حاجة", "تالت حاجة", "اخر حاجة", "دلوقتي بقى", "بص", "بصوا", "ناخد مثال",
    "so", "now", "let's", "first", "next",
)
SENTENCE_END = re.compile(r"[.!?؟…]\s*$")


@dataclass
class Paragraph:
    start: float
    end: float
    segments: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s["text"].strip() for s in self.segments if s["text"].strip())

    @property
    def words(self) -> int:
        return len(self.text.split())


def _plain(text: str) -> str:
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text).translate(str.maketrans("أإآ", "ااا")).lower()
    return re.sub(r"[^\w\s']", " ", text).strip()


def starts_with_cue(text: str) -> bool:
    t = _plain(text)
    t = re.sub(r"^(و|ف)(?=\S)", "", t)  # "وطب", "فيعني" also open an explanation
    return any(t == c or t.startswith(c + " ") for c in CUES)


def display_time(seconds: float) -> str:
    """0:23, 12:05, 1:02:09: the lecture-transcript style."""
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def split_sentences(seg: dict) -> list[dict]:
    """Split a long segment at sentence ends, using Whisper's word timings for the start times.
    Without word timings (or with only one sentence) the segment is returned unchanged."""
    words = seg.get("words") or []
    if len(words) < 2 or " ".join(w["word"].strip() for w in words).split() != seg["text"].split():
        return [seg]  # timings must cover exactly this text (not after an edit)
    pieces, cur = [], []
    for w in words:
        cur.append(w)
        if SENTENCE_END.search(w["word"].strip()):
            pieces.append(cur)
            cur = []
    if cur:
        pieces.append(cur)
    if len(pieces) < 2:
        return [seg]
    return [{**seg, "start": float(p[0]["start"]), "end": float(p[-1]["end"]), "words": p,
             "text": " ".join(w["word"].strip() for w in p)} for p in pieces]


def build_paragraphs(segments: list[dict]) -> list[Paragraph]:
    out: list[Paragraph] = []
    cur: Paragraph | None = None
    pieces = [p for s in segments if s.get("text", "").strip() for p in split_sentences(s)]
    for seg in sorted(pieces, key=lambda s: s["start"]):
        if cur is not None:
            gap = seg["start"] - cur.end
            words = cur.words
            last = cur.segments[-1]["text"]
            new = (
                words >= MAX_WORDS
                or gap >= LONG_PAUSE_S
                or (words >= MIN_WORDS and (gap >= PAUSE_S or starts_with_cue(seg["text"])))
                or (words >= TARGET_WORDS and (SENTENCE_END.search(last) or gap >= 0.8))
            )
            if new and display_time(seg["start"]) == display_time(cur.start):
                new = False  # never two paragraphs with the same timestamp
            if not new:
                cur.segments.append(seg)
                cur.end = max(cur.end, seg.get("end", seg["start"]))
                continue
        cur = Paragraph(seg["start"], seg.get("end", seg["start"]), [seg])
        out.append(cur)
    return out
