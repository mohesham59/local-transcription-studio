"""System audio and microphone capture sources.

Each source owns one PCM stream and two daemon threads:

* reader   – only reads fixed 100 ms blocks and enqueues them. It never does
             I/O or processing, so the OS pipe never fills and no frames are
             dropped.
* watchdog – notices a stream that stopped delivering data (device removed,
             audio server restarted) and asks the device manager whether the
             device still exists.

Sources never touch the GUI; they report through a shared queue.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np

from ..errors import CaptureError
from . import BLOCK_BYTES, SAMPLE_WIDTH
from .devices import AudioDevice, AudioDeviceManager
from .stream import PcmStream

log = logging.getLogger(__name__)

SYSTEM = "system"
MICROPHONE = "microphone"


@dataclass(frozen=True)
class AudioBlock:
    source: str
    samples: np.ndarray  # int16 mono 16 kHz
    index: int
    received_at: float


class CaptureEventKind(str, Enum):
    DISCONNECTED = "disconnected"
    STALLED = "stalled"
    RECOVERED = "recovered"


@dataclass(frozen=True)
class CaptureEvent:
    source: str
    kind: CaptureEventKind
    message: str


StreamFactory = Callable[[AudioDevice, str], PcmStream]


class CaptureSource:
    def __init__(
        self,
        source: str,
        device: AudioDevice,
        out: "queue.Queue[AudioBlock | CaptureEvent]",
        stream_factory: StreamFactory,
        *,
        is_available: Callable[[AudioDevice], bool] | None = None,
        stall_timeout: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.source = source
        self.device = device
        self._out = out
        self._factory = stream_factory
        self._is_available = is_available
        self._stall_timeout = stall_timeout
        self._clock = clock
        self._stream: PcmStream | None = None
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None
        self._watchdog: threading.Thread | None = None
        self._last_data = 0.0
        self._stalled = False
        self._lost = False
        self.blocks = 0
        self.samples = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        try:
            self._stream = self._factory(self.device, self.source)
        except FileNotFoundError as exc:
            raise CaptureError(
                "The audio capture tool is missing. Install it with: sudo apt install pipewire-bin",
                detail=str(exc),
            ) from exc
        except OSError as exc:
            raise CaptureError(f"Could not open '{self.device.description}'.", detail=str(exc)) from exc
        self._last_data = self._clock()
        self._reader = threading.Thread(target=self._read_loop, name=f"capture-{self.source}", daemon=True)
        self._reader.start()
        if self._stall_timeout > 0:
            self._watchdog = threading.Thread(target=self._watch_loop, name=f"watchdog-{self.source}", daemon=True)
            self._watchdog.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop capturing and release the device. Safe to call repeatedly."""
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:  # pragma: no cover - defensive
                log.exception("error closing %s stream", self.source)
        for t in (self._reader, self._watchdog):
            if t is not None and t is not threading.current_thread():
                t.join(timeout)

    @property
    def running(self) -> bool:
        return self._reader is not None and self._reader.is_alive()

    @property
    def lost(self) -> bool:
        return self._lost

    # -- threads -----------------------------------------------------------
    def _read_loop(self) -> None:
        assert self._stream is not None
        while not self._stop.is_set():
            data = self._stream.read(BLOCK_BYTES)
            usable = len(data) - (len(data) % SAMPLE_WIDTH)
            if usable:
                samples = np.frombuffer(data[:usable], dtype="<i2").copy()
                self._last_data = self._clock()
                self._out.put(AudioBlock(self.source, samples, self.blocks, self._last_data))
                self.blocks += 1
                self.samples += samples.size
                if self._stalled:
                    self._stalled = False
                    self._out.put(CaptureEvent(self.source, CaptureEventKind.RECOVERED, "Audio is flowing again."))
            if len(data) < BLOCK_BYTES:  # end of stream
                if not self._stop.is_set():
                    self._report_lost(self._stream.diagnostics())
                return

    def _watch_loop(self) -> None:
        while not self._stop.wait(0.5):
            idle = self._clock() - self._last_data
            if idle < self._stall_timeout or self._lost:
                continue
            available = True if self._is_available is None else self._is_available(self.device)
            if not available:
                self._report_lost(f"no data for {idle:.1f}s and device is gone")
                if self._stream is not None:
                    self._stream.close()  # unblocks the reader
                return
            if not self._stalled:
                self._stalled = True
                self._out.put(
                    CaptureEvent(
                        self.source,
                        CaptureEventKind.STALLED,
                        f"'{self.device.description}' has delivered no audio for {idle:.0f} s.",
                    )
                )

    def _report_lost(self, why: str) -> None:
        if self._lost:
            return
        self._lost = True
        log.warning("%s capture lost (%s): %s", self.source, self.device.id, why)
        self._out.put(
            CaptureEvent(
                self.source,
                CaptureEventKind.DISCONNECTED,
                f"'{self.device.description}' was disconnected or stopped delivering audio.",
            )
        )


def subprocess_stream_factory(manager: AudioDeviceManager) -> StreamFactory:
    from .stream import SubprocessPcmStream

    def factory(device: AudioDevice, source: str) -> PcmStream:
        return SubprocessPcmStream(manager.capture_command(device, client_name=f"Local Transcription Studio ({source})"))

    return factory


class SystemAudioCapture(CaptureSource):
    """Captures an output monitor. Refuses physical microphones."""

    def __init__(self, device: AudioDevice, out, stream_factory: StreamFactory, **kw) -> None:
        AudioDeviceManager.require_system_device(device)
        super().__init__(SYSTEM, device, out, stream_factory, **kw)


class MicrophoneCapture(CaptureSource):
    """Captures a microphone. Refuses output monitors."""

    def __init__(self, device: AudioDevice, out, stream_factory: StreamFactory, **kw) -> None:
        AudioDeviceManager.require_microphone(device)
        super().__init__(MICROPHONE, device, out, stream_factory, **kw)
