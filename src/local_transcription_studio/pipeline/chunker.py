"""Chunk creation: turns the continuous 16 kHz stream into transcription chunks.

Strategy (progressive chunk transcription, not true streaming):

* Audio accumulates until at least ``min_s``. From then on the chunker looks
  for a pause (a quiet ``silence_window_s`` stretch) and cuts in the middle of
  it, preferring the pause nearest ``target_s``. Cutting inside a pause means
  no word is split, so no overlap is needed and nothing is duplicated.
* If no pause is found by ``max_s`` (fast continuous speech, music), the
  chunk is cut at the quietest point and the next chunk starts
  ``overlap_s`` earlier, so a word split at the cut is heard completely by
  the next chunk. The merger removes the words heard twice.
* Every sample belongs to exactly one chunk's new region: chunks are
  contiguous on the recording timeline (overlap only repeats audio).
* Chunks with no speech energy are marked silent and are not transcribed.

The timeline is the recorded audio (pauses excluded), so chunk times match
positions in the saved WAV file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 16_000
FRAME = int(0.03 * SR)  # 30 ms analysis frames


@dataclass(frozen=True)
class ChunkerConfig:
    target_s: float = 15.0
    min_s: float = 8.0
    max_s: float = 25.0
    overlap_s: float = 1.0  # used only after a forced cut
    silence_window_s: float = 0.3
    silence_db: float = -45.0  # absolute ceiling for "quiet"
    relative_silence_db: float = 12.0  # or this far below the chunk's speech level
    # Chunks whose loudest 30 ms frame stays below this are silent and are not transcribed.
    # Phase 12: -50 dBFS skipped real, recognisable speech played very quietly (a lecture 45 dB
    # down peaks at -57 dBFS; the model still got 61 of its 63 words). An idle monitor delivers
    # digital silence (about -120 dBFS), so -70 still skips true silence, and anything quieter
    # than speech is filtered by the model's own voice detection, not here.
    speech_db: float = -70.0

    def __post_init__(self) -> None:
        if not 0 < self.min_s <= self.target_s <= self.max_s:
            raise ValueError("chunk durations must satisfy 0 < min <= target <= max")
        if not 0 <= self.overlap_s < self.min_s:
            raise ValueError("overlap must be shorter than the minimum chunk")
        if self.max_s > 30:
            raise ValueError("Whisper processes at most 30 s at once; max_s must be <= 30")


@dataclass(frozen=True)
class Chunk:
    index: int
    start_sample: int  # timeline position of samples[0] (includes the overlap)
    samples: np.ndarray  # int16 mono
    overlap_samples: int  # leading samples already contained in the previous chunk
    cut_reason: str  # silence | forced | pause | stop
    is_silent: bool
    peak_db: float

    @property
    def start(self) -> float:
        return self.start_sample / SR

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.samples.size

    @property
    def end(self) -> float:
        return self.end_sample / SR

    @property
    def new_audio_start(self) -> float:
        return (self.start_sample + self.overlap_samples) / SR

    @property
    def duration(self) -> float:
        return self.samples.size / SR


def frame_db(samples: np.ndarray) -> np.ndarray:
    n = samples.size // FRAME
    if n == 0:
        return np.zeros(0)
    x = samples[: n * FRAME].astype(np.float64).reshape(n, FRAME) / 32768.0
    rms = np.sqrt((x * x).mean(axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


class AudioChunker:
    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self.cfg = config or ChunkerConfig()
        self._buf = np.zeros(0, np.int16)
        self._buf_start = 0  # timeline index of _buf[0]
        self._overlap = 0  # leading samples of _buf that repeat the previous chunk
        self._next_index = 0
        self.total_samples = 0  # recorded samples received (the timeline length)

    def push(self, samples: np.ndarray) -> list[Chunk]:
        if samples.size == 0:
            return []
        self._buf = np.concatenate([self._buf, samples.astype(np.int16, copy=False)])
        self.total_samples += samples.size
        out: list[Chunk] = []
        while True:
            chunk = self._try_cut()
            if chunk is None:
                return out
            out.append(chunk)

    def flush(self, reason: str = "stop") -> list[Chunk]:
        """Emit everything buffered (on pause or stop). No overlap follows a flush."""
        new = self._buf.size - self._overlap
        if new <= 0:
            self._buf = np.zeros(0, np.int16)
            self._buf_start = self.total_samples
            self._overlap = 0
            return []
        chunk = self._emit(self._buf.size, reason, keep_overlap=False)
        return [chunk]

    # ------------------------------------------------------------------
    def _try_cut(self) -> Chunk | None:
        c = self.cfg
        n = self._buf.size
        if n < int(c.min_s * SR):
            return None
        cut = self._find_pause(int(c.min_s * SR), min(n, int(c.max_s * SR)), int(c.target_s * SR))
        if cut is not None:
            # Only commit to a pause before the target once the target has been
            # reached (a later, better pause might still come); at max_s, any pause.
            if n >= int(c.target_s * SR) or cut >= int(c.target_s * SR):
                return self._emit(cut, "silence", keep_overlap=False)
        if n >= int(c.max_s * SR):
            db = frame_db(self._buf[: int(c.max_s * SR)])
            lo = int(c.target_s * SR) // FRAME
            if db.size > lo:
                cut_frame = lo + int(np.argmin(db[lo:]))
                cut = (cut_frame + 1) * FRAME
            else:
                cut = int(c.max_s * SR)
            return self._emit(cut, "forced", keep_overlap=True)
        return None

    def _find_pause(self, lo: int, hi: int, target: int) -> int | None:
        if hi - lo < FRAME * 2:
            return None
        db = frame_db(self._buf[:hi])
        if db.size == 0:
            return None
        loud = np.percentile(db, 90)
        threshold = min(self.cfg.silence_db, loud - self.cfg.relative_silence_db)
        k = max(1, int(self.cfg.silence_window_s / 0.03))
        quiet = db < threshold
        # windows of k consecutive quiet frames
        run = np.convolve(quiet.astype(int), np.ones(k, int), mode="valid") == k
        centres = (np.flatnonzero(run) + k / 2) * FRAME
        centres = centres[(centres >= lo) & (centres <= hi)]
        if centres.size == 0:
            return None
        return int(centres[np.argmin(np.abs(centres - target))])

    def _emit(self, cut: int, reason: str, keep_overlap: bool) -> Chunk:
        piece = self._buf[:cut].copy()
        peak = float(frame_db(piece).max()) if piece.size >= FRAME else -120.0
        chunk = Chunk(
            index=self._next_index,
            start_sample=self._buf_start,
            samples=piece,
            overlap_samples=self._overlap,
            cut_reason=reason,
            is_silent=peak < self.cfg.speech_db,
            peak_db=peak,
        )
        self._next_index += 1
        ov = min(int(self.cfg.overlap_s * SR), cut) if keep_overlap else 0
        self._buf = self._buf[cut - ov:]
        self._buf_start += cut - ov
        self._overlap = ov
        return chunk
