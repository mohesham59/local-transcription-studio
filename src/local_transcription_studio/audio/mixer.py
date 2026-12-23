"""Combines system and microphone blocks into one mono stream for transcription.

Both sources are aligned by sample count (both run on the same 16 kHz clock
inside PipeWire). If one source falls more than ``max_lag`` behind, or has been
removed, the other is not held back: the missing part is treated as silence.
Mixing is a clipped sum, which keeps each source at its natural level.
"""

from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE


class SourceMixer:
    def __init__(self, sources: list[str], max_lag_s: float = 1.0) -> None:
        if not sources:
            raise ValueError("at least one source")
        self.active = list(sources)
        self.max_lag = int(max_lag_s * SAMPLE_RATE)
        self._buf: dict[str, np.ndarray] = {s: np.zeros(0, np.int16) for s in sources}
        self.padded_samples = 0
        self.clipped_samples = 0

    def remove_source(self, source: str) -> list[np.ndarray]:
        """Drop a source (e.g. unplugged mic); returns what can be emitted now."""
        out = self.flush() if len(self.active) > 1 else []
        if source in self.active and len(self.active) > 1:
            self.active.remove(source)
            self._buf.pop(source, None)
        return out

    def push(self, source: str, samples: np.ndarray) -> list[np.ndarray]:
        if source not in self.active:
            return []
        if len(self.active) == 1:
            return [samples]
        self._buf[source] = np.concatenate([self._buf[source], samples])
        lengths = {s: self._buf[s].size for s in self.active}
        n = min(lengths.values())
        longest = max(lengths.values())
        if longest - n > self.max_lag:
            n = longest - self.max_lag  # let the lagging source fall behind as silence
        return [self._mix(n)] if n > 0 else []

    def flush(self) -> list[np.ndarray]:
        if len(self.active) == 1:
            return []
        n = max(self._buf[s].size for s in self.active)
        return [self._mix(n)] if n > 0 else []

    def _mix(self, n: int) -> np.ndarray:
        acc = np.zeros(n, np.int32)
        for s in self.active:
            buf = self._buf[s]
            take = min(n, buf.size)
            acc[:take] += buf[:take]
            self.padded_samples += n - take
            self._buf[s] = buf[take:]
        clipped = np.clip(acc, -32768, 32767)
        self.clipped_samples += int(np.count_nonzero(clipped != acc))
        return clipped.astype(np.int16)
