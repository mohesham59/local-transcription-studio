"""Audio Recording Manager.

Owns the capture sources for one recording and a single consumer thread that

* updates level meters,
* writes each source to its own WAV track (``system.wav``, ``microphone.wav``),
* mixes the sources into one 16 kHz mono stream and hands it to listeners
  (the transcription chunker in the next phase).

All public methods return quickly and are safe to call from a GUI thread.
"""

from __future__ import annotations

import errno
import logging
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from ..errors import CaptureError, RecorderStateError
from . import SAMPLE_RATE
from .capture import (
    MICROPHONE,
    SYSTEM,
    AudioBlock,
    CaptureEvent,
    CaptureEventKind,
    CaptureSource,
    MicrophoneCapture,
    StreamFactory,
    SystemAudioCapture,
    subprocess_stream_factory,
)
from .devices import AudioDevice, AudioDeviceManager
from .levels import LevelMeter, LevelReading
from .mixer import SourceMixer
from .wav import StreamingWavWriter, repair_wav

log = logging.getLogger(__name__)

Listener = Callable[[np.ndarray], None]
SILENCE_WARNING_S = 10.0


class RecordingMode(str, Enum):
    SYSTEM_ONLY = "system_only"
    SYSTEM_AND_MIC = "system_and_mic"


class RecorderState(str, Enum):
    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass(frozen=True)
class RecorderStatus:
    state: RecorderState
    mode: RecordingMode | None
    duration_s: float
    levels: dict[str, LevelReading]
    warnings: tuple[str, ...]
    error: str | None
    files: dict[str, tuple[Path, ...]]
    devices: dict[str, str]
    queued_blocks: int
    output: str | None = None  # where the computer's sound plays now ("… · Headphones (built-in)")


@dataclass
class _Session:
    output_dir: Path
    mode: RecordingMode
    sources: dict[str, CaptureSource]
    writers: dict[str, StreamingWavWriter]
    meters: dict[str, LevelMeter]
    mixer: SourceMixer
    warnings: list[str] = field(default_factory=list)
    transient: dict[str, str] = field(default_factory=dict)  # source -> stall message
    output: str | None = None  # where sound plays now, from the output watcher


_STOP = object()

MB = 1024 * 1024
#: Below this much free space a recording is not started.
MIN_FREE_TO_START = 100 * MB
#: Below this a running recording is stopped and saved, before the disk is actually full
#: (a full disk would leave a WAV header that can't be updated and no room for the transcript).
MIN_FREE_WHILE_RECORDING = 30 * MB
DISK_CHECK_INTERVAL_S = 2.0
#: How often the output watcher reads the audio server's device list while recording (metadata
#: only: no extra audio stream is opened). pw-dump takes about 20 ms.
OUTPUT_CHECK_INTERVAL_S = 2.0
ROUTE = "output"  # key of the output watcher's message in _Session.transient
#: 16 kHz mono 16-bit, per track
BYTES_PER_HOUR = 16000 * 2 * 3600


def free_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return -1  # unknown: don't block the recording on it


class AudioRecordingManager:
    def __init__(
        self,
        device_manager: AudioDeviceManager,
        *,
        stream_factory: StreamFactory | None = None,
        stall_timeout: float = 3.0,
        min_free_to_start: int = MIN_FREE_TO_START,
        min_free_while_recording: int = MIN_FREE_WHILE_RECORDING,
    ) -> None:
        self.devices = device_manager
        self.min_free_to_start = min_free_to_start
        self.min_free_while_recording = min_free_while_recording
        self._factory = stream_factory or subprocess_stream_factory(device_manager)
        self._stall_timeout = stall_timeout
        self._lock = threading.RLock()
        self._state = RecorderState.IDLE
        self._error: str | None = None
        self._session: _Session | None = None
        self._queue: queue.Queue = queue.Queue()
        self._consumer: threading.Thread | None = None
        self._listeners: list[Listener] = []
        self._discard_drain = False
        self._watcher: threading.Thread | None = None
        self._watch_stop = threading.Event()

    # -- listeners ---------------------------------------------------------
    def add_listener(self, fn: Listener) -> None:
        """Receive mixed int16 blocks while recording (not while paused)."""
        self._listeners.append(fn)

    def remove_listener(self, fn: Listener) -> None:
        self._listeners.remove(fn)

    # -- control -----------------------------------------------------------
    def start(
        self,
        output_dir: str | Path,
        *,
        mode: RecordingMode = RecordingMode.SYSTEM_ONLY,
        system_device: AudioDevice | None = None,
        mic_device: AudioDevice | None = None,
    ) -> RecorderStatus:
        with self._lock:
            if self._state in (RecorderState.RECORDING, RecorderState.PAUSED, RecorderState.STOPPING):
                raise RecorderStateError("A recording is already in progress.")
            system_device = system_device or self.devices.default_system_device()
            AudioDeviceManager.require_system_device(system_device)
            if mode is RecordingMode.SYSTEM_AND_MIC:
                mic_device = mic_device or self.devices.default_microphone()
                if mic_device is None:
                    raise CaptureError("No microphone was found. Connect one or choose 'System audio only'.")
                AudioDeviceManager.require_microphone(mic_device)
                if mic_device.id == system_device.id:
                    raise CaptureError("System audio and microphone must be different devices.")
            else:
                mic_device = None  # never open the microphone unless asked

            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            free = free_bytes(out)
            if 0 <= free < self.min_free_to_start:
                raise CaptureError(
                    f"Not enough free disk space to record: {free // MB} MB left on the drive that holds "
                    f"{out.parent}. Free at least {self.min_free_to_start // MB} MB (one hour of audio takes "
                    f"about {BYTES_PER_HOUR // MB} MB), or choose another recordings folder in Settings.")
            self._queue = queue.Queue()
            kw = dict(is_available=self.devices.is_available, stall_timeout=self._stall_timeout)
            sources: dict[str, CaptureSource] = {
                SYSTEM: SystemAudioCapture(system_device, self._queue, self._factory, **kw)
            }
            if mic_device is not None:
                sources[MICROPHONE] = MicrophoneCapture(mic_device, self._queue, self._factory, **kw)

            writers = {name: StreamingWavWriter(out / f"{name}.wav") for name in sources}
            session = _Session(
                output_dir=out,
                mode=mode,
                sources=sources,
                writers=writers,
                meters={name: LevelMeter() for name in sources},
                mixer=SourceMixer(list(sources)),
            )
            if mic_device is not None:
                session.warnings.extend(self.devices.feedback_warnings(system_device, mic_device))

            started: list[CaptureSource] = []
            try:
                for src in sources.values():
                    src.start()
                    started.append(src)
            except Exception:  # undo the partial start, then re-raise
                for src in started:
                    src.stop()
                for w in writers.values():
                    w.close()
                raise

            self._session = session
            self._error = None
            self._discard_drain = False
            self._state = RecorderState.RECORDING
            self._consumer = threading.Thread(target=self._consume, name="recorder", daemon=True)
            self._consumer.start()
            self._watch_stop = threading.Event()
            self._watcher = threading.Thread(target=self._watch_output, args=(session, system_device),
                                             name="output-watch", daemon=True)
            self._watcher.start()
            log.info("recording started: mode=%s system=%s mic=%s dir=%s", mode.value, system_device.id,
                     mic_device.id if mic_device else None, out)
            return self.status()

    def pause(self) -> RecorderStatus:
        with self._lock:
            if self._state is not RecorderState.RECORDING:
                raise RecorderStateError(f"Cannot pause while {self._state.value}.")
            self._state = RecorderState.PAUSED
            self._queue.put(("pause", None))
        return self.status()

    def resume(self) -> RecorderStatus:
        with self._lock:
            if self._state is not RecorderState.PAUSED:
                raise RecorderStateError(f"Cannot resume while {self._state.value}.")
            self._state = RecorderState.RECORDING
        return self.status()

    def stop(self, timeout: float = 10.0) -> RecorderStatus:
        """Stop, drain every captured frame to disk and release the devices."""
        with self._lock:
            if self._state in (RecorderState.IDLE, RecorderState.STOPPED):
                return self.status()
            failed = self._state is RecorderState.ERROR
            self._discard_drain = self._state is RecorderState.PAUSED
            self._state = RecorderState.STOPPING
            session = self._session
        self._watch_stop.set()
        if session is not None:
            for src in session.sources.values():
                src.stop()
            self._queue.put(_STOP)
            if self._consumer is not None and self._consumer is not threading.current_thread():
                self._consumer.join(timeout)
        with self._lock:
            self._state = RecorderState.ERROR if failed else RecorderState.STOPPED
        log.info("recording stopped: %.1fs", self._duration())
        return self.status()

    # -- status ------------------------------------------------------------
    @property
    def state(self) -> RecorderState:
        return self._state

    def _duration(self) -> float:
        s = self._session
        return s.writers[SYSTEM].total_samples / SAMPLE_RATE if s else 0.0

    def status(self) -> RecorderStatus:
        s = self._session
        warnings: list[str] = []
        levels: dict[str, LevelReading] = {}
        files: dict[str, tuple[Path, ...]] = {}
        devices: dict[str, str] = {}
        if s is not None:
            warnings = list(s.warnings) + list(s.transient.values())
            for name, meter in s.meters.items():
                levels[name] = meter.reading()
            sys_silence = levels[SYSTEM].silence_s
            if self._state is RecorderState.RECORDING and sys_silence >= SILENCE_WARNING_S:
                warnings.append(
                    f"No sound from system audio for {sys_silence:.0f} s. Is the video playing, "
                    "and on the output device you selected?"
                )
            files = {name: tuple(w.paths) for name, w in s.writers.items()}
            devices = {name: src.device.label for name, src in s.sources.items()}
        output = s.output if s is not None else None
        return RecorderStatus(
            state=self._state,
            mode=s.mode if s else None,
            duration_s=self._duration(),
            levels=levels,
            warnings=tuple(warnings),
            error=self._error,
            files=files,
            devices=devices,
            queued_blocks=self._queue.qsize(),
            output=output,
        )

    # -- output watcher --------------------------------------------------------
    def _watch_output(self, s: _Session, device: AudioDevice) -> None:
        """Know where the sound plays while recording, and say so when it is not what is recorded:
        e.g. a Bluetooth headset was connected (it became the default output) while the laptop's
        speakers are recorded. Reads device metadata only; never opens or moves an audio stream."""
        while True:
            try:
                note = self.check_output(s, device)
            except Exception as exc:  # the watcher is an extra: it must never break a recording
                log.debug("output check failed: %s", exc)
                note = None
            with self._lock:
                if note:
                    s.transient[ROUTE] = note
                else:
                    s.transient.pop(ROUTE, None)
            if self._watch_stop.wait(OUTPUT_CHECK_INTERVAL_S):
                return

    def check_output(self, s: _Session, device: AudioDevice) -> str | None:
        snap = self.devices.refresh()
        now = snap.current_output
        s.output = now.output_text if now else None
        if device.follow_default:
            if now is None:
                return "No output device is active, so there is no system audio to record."
            if device.backend != "pipewire" and device.sink_name and snap.default_sink != device.sink_name:
                # parec resolves @DEFAULT_MONITOR@ once; a PipeWire stream follows by itself
                return (f"Sound now plays on '{now.output_text}', but this recording started on another output. "
                        "Stop and start again to record the new output.")
            return None
        recorded = snap.output(device.sink_name)
        if recorded is None:
            return (f"The recorded output '{device.description}' is no longer available (unplugged, turned off "
                    "or disconnected). Choose another output or 'Follow current output'.")
        if now is not None and now.sink_name != device.sink_name:
            return (f"Sound now plays on '{now.output_text}', but '{recorded.output_text}' is being recorded, so "
                    "what you hear is not recorded. Stop, choose 'Follow current output' (or that device) and "
                    "start again.")
        return None

    # -- consumer thread -----------------------------------------------------
    def _consume(self) -> None:
        s = self._session
        assert s is not None
        next_disk_check = time.monotonic() + DISK_CHECK_INTERVAL_S
        disk_low = False
        try:
            while True:
                item = self._queue.get()
                if item is _STOP:
                    break
                if not disk_low and time.monotonic() >= next_disk_check:
                    next_disk_check = time.monotonic() + DISK_CHECK_INTERVAL_S
                    free = free_bytes(s.output_dir)
                    if 0 <= free < self.min_free_while_recording:
                        disk_low = True  # stop like an unplugged device: drain, save, report
                        log.warning("disk almost full (%d MB free): stopping the recording", free // MB)
                        self._fail(f"The disk is almost full ({free // MB} MB left), so the recording was "
                                   "stopped. The audio recorded so far has been saved. Free some space "
                                   "before recording again.")
                        threading.Thread(target=self._stop_sources, args=(s,), daemon=True).start()
                if isinstance(item, tuple) and item[0] == "pause":
                    self._emit(s.mixer.flush())
                elif isinstance(item, AudioBlock):
                    self._handle_block(s, item)
                elif isinstance(item, CaptureEvent):
                    self._handle_event(s, item)
            # The sources are stopped; anything still queued was captured before Stop.
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, AudioBlock):
                    self._handle_block(s, item, draining=True)
            self._emit(s.mixer.flush())
        except OSError as exc:
            log.exception("recorder could not write audio")
            if exc.errno == errno.ENOSPC:
                self._fail("The disk is full, so the recording stopped. The audio recorded up to that point "
                           "has been saved. Free some space before recording again.")
            else:
                self._fail(f"Recording stopped: the audio could not be written ({exc.strerror or exc}).")
            for src in s.sources.values():
                src.stop()
        except Exception as exc:  # pragma: no cover - defensive: never lose the files
            log.exception("recorder consumer failed")
            self._fail(f"Recording failed: {exc}")
            for src in s.sources.values():
                src.stop()
        finally:
            for w in s.writers.values():
                try:
                    w.close()
                except OSError:  # full disk: fix the header in place (needs no new space)
                    log.exception("could not finalise %s", w.base_path)
                    for path in w.paths:
                        try:
                            repair_wav(path)
                        except OSError:
                            log.exception("could not repair %s", path)

    def _handle_block(self, s: _Session, block: AudioBlock, draining: bool = False) -> None:
        s.meters[block.source].update(block.samples)
        if self._state is RecorderState.PAUSED or (draining and self._discard_drain):
            return
        # Blocks that arrive after a failure were still captured before the
        # sources were stopped, so they are written too: no frame is dropped.
        s.writers[block.source].write(block.samples)
        self._emit(s.mixer.push(block.source, block.samples))

    def _handle_event(self, s: _Session, ev: CaptureEvent) -> None:
        if ev.kind is CaptureEventKind.STALLED:
            s.transient[ev.source] = ev.message
        elif ev.kind is CaptureEventKind.RECOVERED:
            s.transient.pop(ev.source, None)
        elif ev.kind is CaptureEventKind.DISCONNECTED:
            s.transient.pop(ev.source, None)
            if ev.source == MICROPHONE:
                s.warnings.append(ev.message + " Continuing with system audio only.")
                self._emit(s.mixer.remove_source(MICROPHONE))
                s.sources[MICROPHONE].stop()
            else:
                self._fail(ev.message + " The audio recorded so far has been saved.")
                # Stop the other source from a helper thread; this thread keeps
                # draining so every captured frame reaches disk.
                threading.Thread(target=self._stop_sources, args=(s,), daemon=True).start()

    def _stop_sources(self, s: _Session) -> None:
        for src in s.sources.values():
            src.stop()
        self._queue.put(_STOP)

    def _fail(self, message: str) -> None:
        with self._lock:
            self._error = message
            self._state = RecorderState.ERROR

    def _emit(self, blocks: list[np.ndarray]) -> None:
        for b in blocks:
            if b.size == 0:
                continue
            for fn in list(self._listeners):
                try:
                    fn(b)
                except Exception:  # a failing listener must never stop the recording
                    log.exception("recording listener failed")
