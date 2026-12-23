"""Audio preprocessing and the backlog queue between chunking and transcription."""

from __future__ import annotations

import logging
import threading
from collections import deque
from pathlib import Path

import numpy as np

from .chunker import SR, Chunk

log = logging.getLogger(__name__)


def preprocess(chunk: Chunk) -> np.ndarray:
    """int16 → float32 in [-1, 1] with DC offset removed. No resampling, no
    normalisation (Whisper normalises its own features)."""
    x = chunk.samples.astype(np.float32) / 32768.0
    if x.size:
        x -= float(x.mean())
    return x


class ChunkQueue:
    """FIFO of chunks waiting for transcription.

    If transcription falls behind, chunks beyond ``memory_budget_s`` of audio
    are written to ``spill_dir`` and read back when their turn comes, so a
    long backlog cannot exhaust RAM. Order is always preserved.
    """

    def __init__(self, spill_dir: Path, memory_budget_s: float = 300.0) -> None:
        self.spill_dir = Path(spill_dir)
        self.budget = int(memory_budget_s * SR)
        self._items: deque = deque()  # Chunk | (Chunk-without-samples, path) | None (end)
        self._cond = threading.Condition()
        self._in_memory = 0
        self.spilled = 0

    def put(self, chunk: Chunk | None) -> None:
        with self._cond:
            if chunk is not None and self._in_memory + chunk.samples.size > self.budget:
                self.spill_dir.mkdir(parents=True, exist_ok=True)
                path = self.spill_dir / f"chunk_{chunk.index:06d}.npy"
                np.save(path, chunk.samples)
                stub = Chunk(chunk.index, chunk.start_sample, np.zeros(0, np.int16), chunk.overlap_samples,
                             chunk.cut_reason, chunk.is_silent, chunk.peak_db)
                self._items.append((stub, path, chunk.samples.size))
                self.spilled += 1
                log.info("backlog over budget: chunk %d spilled to disk", chunk.index)
            else:
                self._items.append(chunk)
                if chunk is not None:
                    self._in_memory += chunk.samples.size
            self._cond.notify()

    def get(self, timeout: float | None = None) -> Chunk | None:
        """Next chunk, or ``None`` for end-of-stream. Raises TimeoutError."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._items, timeout):
                raise TimeoutError
            item = self._items.popleft()
            if isinstance(item, tuple):
                stub, path, _n = item
                samples = np.load(path)
                path.unlink(missing_ok=True)
                return Chunk(stub.index, stub.start_sample, samples, stub.overlap_samples,
                             stub.cut_reason, stub.is_silent, stub.peak_db)
            if item is not None:
                self._in_memory -= item.samples.size
            return item

    def backlog(self) -> tuple[int, float]:
        """(chunks waiting, seconds of audio waiting)."""
        with self._cond:
            n = 0
            samples = 0
            for item in self._items:
                if item is None:
                    continue
                n += 1
                samples += item[2] if isinstance(item, tuple) else item.samples.size
            return n, samples / SR

    def clear(self) -> None:
        with self._cond:
            for item in self._items:
                if isinstance(item, tuple):
                    item[1].unlink(missing_ok=True)
            self._items.clear()
            self._in_memory = 0
