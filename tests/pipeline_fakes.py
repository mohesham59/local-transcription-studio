"""Fake speech and a fake engine that 'hears' it, for pipeline tests.

Each word is a 0.4 s tone burst whose frequency encodes the word number
(300 Hz + 15 Hz × n). The fake engine finds the bursts present in the audio it
is given and returns them as words with real timestamps, so lost, duplicated
or misplaced words at chunk boundaries become visible in tests.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np

from local_transcription_studio.errors import TranscriptionCancelled
from local_transcription_studio.transcription.language import LanguageDecision
from local_transcription_studio.transcription.result import TranscribedSegment, TranscriptionResult

SR = 16_000
WORD_S = 0.4


def speech(n_words: int, gap_s: float = 0.15, sentence_every: int = 6, pause_s: float = 0.9,
           first: int = 0) -> tuple[np.ndarray, list[tuple[int, float, float]]]:
    """int16 audio + truth [(word, start, end)]. gap_s < 0.3 means no usable pause inside a sentence."""
    parts, truth, t = [], [], 0.0
    lead = np.zeros(int(0.3 * SR), np.int16)
    parts.append(lead)
    t += lead.size / SR
    for i in range(n_words):
        n = first + i
        f = 300 + 15 * n
        tt = np.arange(int(WORD_S * SR)) / SR
        env = np.minimum(1, np.minimum(tt, WORD_S - tt) / 0.01)
        burst = (0.3 * 32767 * env * np.sin(2 * np.pi * f * tt)).astype(np.int16)
        parts.append(burst)
        truth.append((n, t, t + WORD_S))
        t += WORD_S
        gap = pause_s if sentence_every and (i + 1) % sentence_every == 0 else gap_s
        g = np.zeros(int(gap * SR), np.int16)
        parts.append(g)
        t += g.size / SR
    return np.concatenate(parts), truth


def speech_ids(ids: list[int], gaps: list[float] | float = 0.15, lead_s: float = 0.3
               ) -> tuple[np.ndarray, list[tuple[int, float, float]]]:
    """Like ``speech`` but with chosen word numbers (repeats allowed) and per-word gaps after each."""
    gaps = [gaps] * len(ids) if isinstance(gaps, (int, float)) else list(gaps)
    parts, truth, t = [np.zeros(int(lead_s * SR), np.int16)], [], lead_s
    tt = np.arange(int(WORD_S * SR)) / SR
    env = np.minimum(1, np.minimum(tt, WORD_S - tt) / 0.01)
    for n, gap in zip(ids, gaps):
        parts.append((0.3 * 32767 * env * np.sin(2 * np.pi * (300 + 15 * n) * tt)).astype(np.int16))
        truth.append((n, t, t + WORD_S))
        t += WORD_S
        parts.append(np.zeros(int(gap * SR), np.int16))
        t += int(gap * SR) / SR
    return np.concatenate(parts), truth


def decode_words(audio: np.ndarray, offset: float) -> list[tuple[int, float, float]]:
    x = audio.astype(np.float32)
    if x.dtype != np.float32 or np.abs(x).max() > 2:
        x = x / 32768.0
    frame = int(0.01 * SR)
    n = x.size // frame
    if n == 0:
        return []
    e = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    loud = e > 0.02
    words, i = [], 0
    while i < n:
        if not loud[i]:
            i += 1
            continue
        j = i
        while j < n and loud[j]:
            j += 1
        if (j - i) * 0.01 >= 0.3:  # at least 75 % of the word is in this audio
            seg = x[i * frame:j * frame]
            spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
            f = np.fft.rfftfreq(seg.size, 1 / SR)[np.argmax(spec)]
            words.append((int(round((f - 300) / 15)), offset + i * 0.01, offset + j * 0.01))
        i = j
    return words


def seg(start, end, text):
    return TranscribedSegment(start=start, end=end, text=text, language="ar", script="en", avg_logprob=-0.1,
                              no_speech_prob=0.01, compression_ratio=1.2)


class FakeEngine:
    def __init__(self, delay_s: float = 0.0, fail_chunks: dict[int, int] | None = None,
                 load_error: Exception | None = None) -> None:
        self.settings = SimpleNamespace(to_dict=lambda: {"model": "fake"})
        self.delay = delay_s
        self.fail = dict(fail_chunks or {})  # call number -> failures left
        self.load_error = load_error
        self.calls: list[dict] = []
        self.loads = 0
        self._n = 0
        self._lock = threading.Lock()

    def load(self):
        self.loads += 1
        if self.load_error:
            raise self.load_error
        return SimpleNamespace(model="fake", device="cpu", compute_type="int8")

    def decide_language(self, audio, override=None):
        return LanguageDecision(override or "ar", "fake detection")

    def transcribe(self, audio, *, language=None, offset=0.0, previous_text=None, cancel=None):
        with self._lock:
            call = len(self.calls)
            self.calls.append(dict(offset=offset, n=len(audio), previous_text=previous_text, language=language))
        key = round(offset, 2)
        if self.fail.get(key, 0) > 0:
            self.fail[key] -= 1
            raise RuntimeError(f"temporary failure at {key}")
        if self.delay:
            end = time.monotonic() + self.delay
            while time.monotonic() < end:
                if cancel is not None and cancel.is_set():
                    raise TranscriptionCancelled("cancelled")
                time.sleep(0.005)
        words = decode_words(np.asarray(audio), offset)
        segments, cur = [], []
        for w in words:  # a segment per sentence (gap > 0.5 s)
            if cur and w[1] - cur[-1][2] > 0.5:
                segments.append(cur)
                cur = []
            cur.append(w)
        if cur:
            segments.append(cur)
        res = TranscriptionResult(language=language, duration=len(audio) / SR)
        res.segments = [seg(round(s[0][1], 3), round(s[-1][2], 3), " ".join(f"w{w[0]}" for w in s)) for s in segments]
        return res


def words_of(segments) -> list[int]:
    out = []
    for s in segments:
        text = s.text if hasattr(s, "text") else s["text"]
        out += [int(w[1:]) for w in text.split()]
    return out
