"""Structured transcription output."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class WordTiming:
    start: float
    end: float
    word: str
    probability: float


@dataclass(frozen=True)
class TranscribedSegment:
    start: float  # seconds from the start of the recording
    end: float
    text: str  # as recognised; only surrounding whitespace is removed
    language: str | None  # decoding language for this segment
    script: str | None  # 'ar' | 'en' | 'mixed' from the characters actually written
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    words: tuple[WordTiming, ...] = ()
    flags: tuple[str, ...] = ()  # e.g. 'low_confidence', 'possible_hallucination', 'repetition'

    @property
    def confidence(self) -> float:
        """Rough 0–1 confidence: geometric mean token probability."""
        return math.exp(min(0.0, self.avg_logprob))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = round(self.confidence, 4)
        return d


@dataclass
class TranscriptionResult:
    segments: list[TranscribedSegment] = field(default_factory=list)
    language: str | None = None
    language_probability: float = 0.0
    language_reason: str = ""
    duration: float = 0.0  # seconds of audio
    processing_time: float = 0.0  # seconds of wall time
    model: str = ""
    device: str = ""
    compute_type: str = ""
    dropped_segments: list[TranscribedSegment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segments if s.text)

    @property
    def real_time_factor(self) -> float:
        return self.processing_time / self.duration if self.duration else 0.0

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "language_reason": self.language_reason,
            "duration": round(self.duration, 3),
            "processing_time": round(self.processing_time, 3),
            "real_time_factor": round(self.real_time_factor, 3),
            "model": self.model,
            "device": self.device,
            "compute_type": self.compute_type,
            "segments": [s.to_dict() for s in self.segments],
            "dropped_segments": [s.to_dict() for s in self.dropped_segments],
        }


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
