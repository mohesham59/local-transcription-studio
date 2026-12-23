"""Audio level measurement and silence tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import SAMPLE_RATE

FLOOR_DB = -96.0
DEFAULT_SILENCE_DB = -55.0


def rms_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return FLOOR_DB
    x = samples.astype(np.float64) / 32768.0
    rms = math.sqrt(float(np.mean(x * x)))
    return max(FLOOR_DB, 20.0 * math.log10(rms)) if rms > 0 else FLOOR_DB


def peak_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return FLOOR_DB
    peak = int(np.max(np.abs(samples.astype(np.int32))))
    return max(FLOOR_DB, 20.0 * math.log10(peak / 32768.0)) if peak > 0 else FLOOR_DB


@dataclass(frozen=True)
class LevelReading:
    rms_db: float
    peak_db: float
    silence_s: float
    clipped_samples: int

    @property
    def is_silent(self) -> bool:
        return self.silence_s > 0


class LevelMeter:
    """Tracks the latest level, consecutive silence and clipping for one source."""

    def __init__(self, silence_threshold_db: float = DEFAULT_SILENCE_DB) -> None:
        self.threshold = silence_threshold_db
        self.rms_db = FLOOR_DB
        self.peak_db = FLOOR_DB
        self.silent_samples = 0
        self.clipped = 0

    def update(self, samples: np.ndarray) -> None:
        self.rms_db = rms_dbfs(samples)
        self.peak_db = peak_dbfs(samples)
        self.clipped += int(np.count_nonzero((samples >= 32767) | (samples <= -32768)))
        if self.rms_db < self.threshold:
            self.silent_samples += samples.size
        else:
            self.silent_samples = 0

    def reading(self) -> LevelReading:
        return LevelReading(self.rms_db, self.peak_db, self.silent_samples / SAMPLE_RATE, self.clipped)
