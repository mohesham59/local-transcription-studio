"""Crash-tolerant streaming WAV writer (16-bit mono PCM).

The header is rewritten every few seconds, so a crash or power loss leaves a
playable file missing at most the last ``sync_seconds`` of audio. Files are
split before the 4 GiB RIFF limit (~37 hours at 16 kHz mono), which keeps very
long sessions valid.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

from . import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH

HEADER_BYTES = 44
RIFF_LIMIT = 0xFFFFFFFF - HEADER_BYTES


def _header(data_bytes: int, rate: int = SAMPLE_RATE) -> bytes:
    byte_rate = rate * CHANNELS * SAMPLE_WIDTH
    return (
        b"RIFF"
        + struct.pack("<I", 36 + data_bytes)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, CHANNELS, rate, byte_rate, CHANNELS * SAMPLE_WIDTH, SAMPLE_WIDTH * 8)
        + b"data"
        + struct.pack("<I", data_bytes)
    )


class StreamingWavWriter:
    def __init__(
        self,
        path: str | os.PathLike,
        *,
        sync_seconds: float = 5.0,
        max_data_bytes: int = RIFF_LIMIT - (RIFF_LIMIT % 2),
    ) -> None:
        self.base_path = Path(path)
        self.sync_bytes = int(sync_seconds * SAMPLE_RATE) * SAMPLE_WIDTH
        self.max_data_bytes = max_data_bytes
        self.paths: list[Path] = []
        self.total_samples = 0
        self._fh = None
        self._data_bytes = 0
        self._unsynced = 0
        self._open_part()

    def _open_part(self) -> None:
        n = len(self.paths)
        path = self.base_path if n == 0 else self.base_path.with_name(f"{self.base_path.stem}.part{n + 1}{self.base_path.suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "wb")
        self._fh.write(_header(0))
        self._data_bytes = 0
        self._unsynced = 0
        self.paths.append(path)

    def write(self, samples: np.ndarray) -> None:
        if self._fh is None:
            raise ValueError("writer is closed")
        data = np.ascontiguousarray(samples, dtype="<i2").tobytes()
        while data:
            room = self.max_data_bytes - self._data_bytes
            if room <= 0:
                self._finalize_part()
                self._open_part()
                continue
            piece, data = data[:room], data[room:]
            self._fh.write(piece)
            self._data_bytes += len(piece)
            self._unsynced += len(piece)
            self.total_samples += len(piece) // SAMPLE_WIDTH
        if self._unsynced >= self.sync_bytes:
            self.sync()

    def sync(self) -> None:
        """Patch the header with the current size and push data to disk."""
        if self._fh is None:
            return
        pos = self._fh.tell()
        self._fh.seek(0)
        self._fh.write(_header(self._data_bytes))
        self._fh.seek(pos)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._unsynced = 0

    def _finalize_part(self) -> None:
        try:
            self.sync()
        finally:  # even when the disk is full: release the file (repair_wav fixes the header later)
            fh, self._fh = self._fh, None
            try:
                fh.close()
            except OSError:
                pass

    def close(self) -> None:
        if self._fh is not None:
            self._finalize_part()

    @property
    def closed(self) -> bool:
        return self._fh is None

    @property
    def duration_s(self) -> float:
        return self.total_samples / SAMPLE_RATE


def repair_wav(path: str | os.PathLike) -> int:
    """Fix the header of a WAV left by a crash. Returns the number of data bytes."""
    path = Path(path)
    size = path.stat().st_size
    data_bytes = max(0, size - HEADER_BYTES)
    data_bytes -= data_bytes % SAMPLE_WIDTH
    with open(path, "r+b") as fh:
        fh.seek(0)
        fh.write(_header(data_bytes))
        fh.truncate(HEADER_BYTES + data_bytes)
    return data_bytes
