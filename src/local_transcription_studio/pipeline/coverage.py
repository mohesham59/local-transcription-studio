"""Where is there sound but no transcribed word? (a completeness check that needs no reference)

"All chunks transcribed" says every part of the audio reached the model, not that the model wrote
every word. Whisper can skip a phrase, and voice detection can cut a quiet one. This finds stretches
of a chunk's new audio that carry speech-level energy while no recognised word lies within
``PAD_S`` of them. They are reported (never filled with text) so the user knows where to listen.

It cannot tell speech from music or noise: a reported place may be an intro jingle or applause.
"""

from __future__ import annotations

import numpy as np

from .chunker import FRAME, SR, Chunk, frame_db

MIN_GAP_S = 1.5  # shorter quiet-of-text stretches are normal (breaths, word timing slack)
PAD_S = 0.5  # word timestamps are approximate
RELATIVE_DB = 25.0  # "sound" = within this of the chunk's loud level (90th percentile)
FLOOR_DB = -60.0


def untranscribed_sound(chunk: Chunk, segments) -> list[tuple[float, float]]:
    """[(start_s, end_s)] on the recording timeline, inside the chunk's new audio."""
    db = frame_db(chunk.samples)
    if db.size == 0 or chunk.is_silent:
        return []
    loud = float(np.percentile(db, 90))
    sound = db > max(FLOOR_DB, loud - RELATIVE_DB)
    covered = np.zeros(db.size, bool)
    pad = int(PAD_S * SR / FRAME)
    for seg in segments:
        spans = [(w.start, w.end) for w in seg.words] if getattr(seg, "words", None) else [(seg.start, seg.end)]
        for a, b in spans:
            i = int((a - chunk.start) * SR / FRAME) - pad
            j = int((b - chunk.start) * SR / FRAME) + pad + 1
            covered[max(0, i):max(0, j)] = True
    first_new = int(chunk.overlap_samples / FRAME)  # the overlap was checked with the previous chunk
    lost = sound & ~covered
    lost[:first_new] = False
    out: list[tuple[float, float]] = []
    i, n = 0, db.size
    bridge = int(0.3 * SR / FRAME)  # short dips inside one stretch do not split it
    while i < n:
        if not lost[i]:
            i += 1
            continue
        j = i
        while j < n and (lost[j] or lost[j:j + bridge].any()):
            j += 1
        if (j - i) * FRAME / SR >= MIN_GAP_S:
            out.append((round(chunk.start + i * FRAME / SR, 2), round(chunk.start + j * FRAME / SR, 2)))
        i = j
    return out
