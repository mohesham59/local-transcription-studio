"""Live transcription session: capture → buffer → chunks → transcription → merge → store → UI.

Each stage runs on its own thread and hands work to the next through a queue:

    recorder threads ──(mixed blocks)──▶ audio queue
    chunker thread   ──(chunks)───────▶ ChunkQueue (spills to disk if large)
    worker thread    ──▶ engine.transcribe ──▶ SegmentMerger ──▶ SessionStore
                     └─▶ events to subscribers / status() for polling

Nothing here runs on, or blocks, a GUI thread: ``start``/``pause``/``resume``
return immediately, ``stop(wait=False)`` finishes the backlog in the
background, and the UI polls ``status()`` or subscribes to events (called on
worker threads — the UI must hand them to its own thread).

This is *progressive chunk transcription*: text for a stretch of speech
appears after its chunk has been captured and transcribed (typically one
chunk length plus processing time), never word-by-word, and only final text is
published.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from ..audio.devices import AudioDevice
from ..audio.recorder import AudioRecordingManager, RecorderState, RecordingMode
from ..errors import (
    InsufficientMemoryError,
    ModelLoadError,
    ModelNotDownloadedError,
    SettingsError,
    StudioError,
    TranscriptionCancelled,
)
from ..transcription.result import TranscribedSegment
from .chunker import SR, AudioChunker, Chunk, ChunkerConfig
from .coverage import untranscribed_sound
from .merger import SegmentMerger
from .queue import ChunkQueue, preprocess
from .store import SessionStore

log = logging.getLogger(__name__)
PKG_LOGGER = "local_transcription_studio"

_PAUSE = object()
_STOP = object()


class ConfirmationRequired(StudioError):
    """Discarding would delete recorded audio/transcript; ask the user first."""


class Transcriber(Protocol):  # what the pipeline needs from TranscriptionEngine
    settings: object

    def load(self) -> object: ...

    def decide_language(self, audio: np.ndarray, override: str | None = None) -> object: ...

    def transcribe(self, audio: np.ndarray, *, language: str | None = None, offset: float = 0.0,
                   previous_text: str | None = None, cancel: threading.Event | None = None) -> object: ...


@dataclass(frozen=True)
class PipelineConfig:
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)
    memory_budget_s: float = 300.0  # backlog audio kept in RAM before spilling to disk
    max_retries: int = 2  # per chunk, for temporary transcription failures
    retry_backoff_s: float = 1.0
    language: str | None = None  # None = engine settings (auto by default)
    latest_segments: int = 5  # how many recent segments status() carries
    memory_retry_s: float = 20.0  # while RAM is short: retry loading the model this often


@dataclass(frozen=True)
class PipelineEvent:
    kind: str  # state | segments | chunk | error
    data: object = None


@dataclass(frozen=True)
class PipelineStatus:
    state: str  # idle | recording | paused | finishing | completed | cancelled | failed
    transcription: str  # idle | loading_model | ready | waiting_for_memory | unavailable
    recording_s: float
    chunks_created: int
    chunks_processed: int
    chunks_failed: int
    chunks_silent: int
    backlog_chunks: int
    backlog_s: float
    lag_s: float  # recorded audio not yet transcribed
    segments: int
    latest: tuple[TranscribedSegment, ...]
    language: str | None
    real_time_factor: float
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    session_dir: Path | None
    chunks_in_progress: int = 0  # captured, not yet finished (queued + the one being transcribed)
    final_buffer: str = "not_yet"  # not_yet (still recording) | processing (after Stop) | processed
    removed_segments: int = 0  # recognised text kept out of the transcript (see removed.jsonl)
    outcome: str | None = None  # after finishing: completed | completed_with_errors
    ledger_problems: tuple[str, ...] = ()  # chunk bookkeeping errors found at the end (should be none)
    sound_without_text: tuple[tuple[float, float], ...] = ()  # places to listen to (see coverage.py)

    @property
    def latest_text(self) -> str:
        return "\n".join(s.text for s in self.latest)

    @property
    def chunks_transcribed(self) -> int:
        """Chunks finished successfully: transcribed, or silent (nothing to transcribe)."""
        return self.chunks_processed - self.chunks_failed


class LiveTranscriptionSession:
    def __init__(self, recorder: AudioRecordingManager, engine: Transcriber, sessions_root: Path,
                 config: PipelineConfig | None = None) -> None:
        self.recorder = recorder
        self.engine = engine
        self.root = Path(sessions_root)
        self.cfg = config or PipelineConfig()
        self._lock = threading.RLock()
        self._subscribers: list[Callable[[PipelineEvent], None]] = []
        self._reset()

    def _reset(self) -> None:
        self.state = "idle"
        self.transcription = "idle"
        self.store: SessionStore | None = None
        self._audio_q: queue.Queue = queue.Queue()
        self._chunks: ChunkQueue | None = None
        self._chunker: AudioChunker | None = None
        self._merger = SegmentMerger()
        self._cancel = threading.Event()
        self._wake = threading.Event()  # interrupts the wait for memory (stop / cancel)
        self._finishing = False
        self._memory_note: str | None = None
        self._threads: list[threading.Thread] = []
        self._finisher: threading.Thread | None = None
        self._log_handler: logging.Handler | None = None
        self._recorded = 0
        self._created = self._processed = self._failed = self._silent = 0
        self._segments: list[TranscribedSegment] = []
        self._segment_count = 0
        self._errors: list[str] = []
        self._language: str | None = None
        self._audio_done = 0.0
        self._proc_time = 0.0
        self._final_done = False  # the worker has finished the last chunk after Stop
        self._removed_count = 0
        self._outcome: str | None = None
        self._ledger_problems: list[str] = []
        self._no_text: list[tuple[float, float]] = []

    # ------------------------------------------------------------------ events
    def subscribe(self, fn: Callable[[PipelineEvent], None]) -> None:
        self._subscribers.append(fn)

    def _emit(self, kind: str, data=None) -> None:
        ev = PipelineEvent(kind, data)
        for fn in list(self._subscribers):
            try:
                fn(ev)
            except Exception:  # a failing UI subscriber must never stop the pipeline
                log.exception("pipeline subscriber failed")

    def _set_state(self, state: str) -> None:
        with self._lock:
            self.state = state
        log.info("session state: %s", state)
        self._emit("state", state)

    def _error(self, message: str) -> None:
        log.error(message)
        with self._lock:
            self._errors.append(message)
        if self.store is not None:
            self.store.add_error(message)
        self._emit("error", message)

    # ------------------------------------------------------------------ controls
    def start(self, *, mode: RecordingMode = RecordingMode.SYSTEM_ONLY, system_device: AudioDevice | None = None,
              mic_device: AudioDevice | None = None) -> PipelineStatus:
        with self._lock:
            if self.state in ("recording", "paused", "finishing"):
                raise StudioError("A session is already running.")
            self._reset()
            settings = getattr(self.engine, "settings", None)
            settings_dict = settings.to_dict() if hasattr(settings, "to_dict") else {}
            self.store = SessionStore.create(self.root, dict(settings_dict, chunker=self.cfg.chunker.__dict__))
            self._attach_log()
            self._chunker = AudioChunker(self.cfg.chunker)
            self._chunks = ChunkQueue(self.store.dir / "spill", self.cfg.memory_budget_s)
            self._threads = [
                threading.Thread(target=self._chunk_loop, name="pipeline-chunker", daemon=True),
                threading.Thread(target=self._worker_loop, name="pipeline-worker", daemon=True),
            ]
            for t in self._threads:
                t.start()
            self.recorder.add_listener(self._on_audio)
            try:
                self.recorder.start(self.store.dir, mode=mode, system_device=system_device, mic_device=mic_device)
            except Exception:  # undo the partial start, then re-raise
                self.recorder.remove_listener(self._on_audio)
                self._cancel.set()
                self._audio_q.put(_STOP)
                for t in self._threads:
                    t.join(5)
                self.store.discard()
                self._detach_log()
                self.state = "idle"
                raise
            self.state = "recording"
            watcher = threading.Thread(target=self._watch_recorder, name="pipeline-watch", daemon=True)
            watcher.start()
            self._threads.append(watcher)
        self._emit("state", "recording")
        log.info("session %s started in %s", self.store.meta["id"], self.store.dir)
        return self.status()

    def pause(self) -> PipelineStatus:
        with self._lock:
            if self.state != "recording":
                raise StudioError(f"Cannot pause while {self.state}.")
            self.recorder.pause()
            self._audio_q.put(_PAUSE)  # flush the partial chunk so it is transcribed now
            self.store.add_pause(self._recorded / SR)
        self._set_state("paused")
        return self.status()

    def resume(self) -> PipelineStatus:
        with self._lock:
            if self.state != "paused":
                raise StudioError(f"Cannot resume while {self.state}.")
            self.recorder.resume()
            self.store.mark_resumed()
        self._set_state("recording")
        return self.status()

    def stop(self, wait: bool = True, timeout: float | None = None) -> PipelineStatus:
        """Stop capturing, transcribe everything still buffered, save the transcript."""
        with self._lock:
            already = self.state not in ("recording", "paused")
            if not already:
                self.state = "finishing"
                self._finishing = True
                self._wake.set()
                self._finisher = threading.Thread(target=self._finish, name="pipeline-finish", daemon=True)
        if already:
            # Already finishing (e.g. the device was unplugged) or done. Wait WITHOUT holding the
            # lock: the worker needs it to finish the last chunks (Phase 12: this used to hang).
            if wait and self._finisher is not None:
                self._finisher.join(timeout)
            return self.status()
        self._emit("state", "finishing")
        self._finisher.start()
        if wait:
            self._finisher.join(timeout)
        return self.status()

    def wait(self, timeout: float | None = None) -> PipelineStatus:
        if self._finisher is not None:
            self._finisher.join(timeout)
        return self.status()

    def has_unsaved_data(self) -> bool:
        return self._recorded > 0 or self._segment_count > 0

    def discard_summary(self) -> str:
        """What discarding would delete, in words (for the confirmation question)."""
        mins = self._recorded / SR / 60
        return (f"Discard this session? {mins:.1f} min of audio and {self._segment_count} transcript "
                "segments will be permanently deleted.")

    def cancel(self, *, discard: bool = False, confirmed: bool = False) -> PipelineStatus:
        """Stop immediately without transcribing the backlog.

        ``discard=True`` deletes the session's audio and transcript; this
        raises ``ConfirmationRequired`` unless ``confirmed`` (the UI asks first).
        Without ``discard`` the audio and the transcript so far are kept.
        """
        with self._lock:
            if self.state not in ("recording", "paused", "finishing"):
                return self.status()
            if discard and self.has_unsaved_data() and not confirmed:
                raise ConfirmationRequired(self.discard_summary())
            self._cancel.set()
            self._wake.set()
            self.state = "cancelling"
        self.recorder.stop()
        self.recorder.remove_listener(self._on_audio)
        if self._chunks is not None:
            self._chunks.clear()
        self._audio_q.put(_STOP)
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(10)
        if discard:
            self.store.discard()
            log.info("session discarded")
        else:
            self.store.finalize("cancelled", stats=self._stats())
        self._detach_log()
        self._set_state("cancelled")
        return self.status()

    # ------------------------------------------------------------------ status
    def status(self) -> PipelineStatus:
        with self._lock:
            backlog = self._chunks.backlog() if self._chunks else (0, 0.0)
            if self._final_done:
                final = "processed"
            elif self.state in ("finishing", "completed", "cancelled", "cancelling"):
                final = "processing" if self.state == "finishing" else "not_processed"
            else:
                final = "not_yet"
            rec_status = self.recorder.status() if self.state in ("recording", "paused") else None
            recording_s = self._recorded / SR
            return PipelineStatus(
                state=self.state,
                transcription=self.transcription,
                recording_s=recording_s,
                chunks_created=self._created,
                chunks_processed=self._processed,
                chunks_failed=self._failed,
                chunks_silent=self._silent,
                backlog_chunks=backlog[0],
                backlog_s=backlog[1],
                lag_s=max(0.0, recording_s - self._merger.committed_until),
                segments=self._segment_count,
                latest=tuple(self._segments[-self.cfg.latest_segments:]),
                language=self._language,
                real_time_factor=self._proc_time / self._audio_done if self._audio_done else 0.0,
                errors=tuple(self._errors[-5:]),
                warnings=(rec_status.warnings if rec_status else ()) + (
                    (self._memory_note,) if self._memory_note else ()),
                session_dir=self.store.dir if self.store else None,
                chunks_in_progress=max(0, self._created - self._processed),
                final_buffer=final,
                removed_segments=self._removed_count,
                outcome=self._outcome,
                ledger_problems=tuple(self._ledger_problems),
                sound_without_text=tuple(self._no_text),
            )

    def _stats(self) -> dict:
        s = self.status()
        return dict(recording_s=round(s.recording_s, 2), chunks=s.chunks_created, processed=s.chunks_processed,
                    failed=s.chunks_failed, silent=s.chunks_silent, segments=s.segments,
                    real_time_factor=round(s.real_time_factor, 3),
                    duplicate_words_removed=self._merger.duplicates_removed,
                    removed_segments=self._removed_count, repeats_kept=self._merger.repeats_kept,
                    final_buffer_processed=self._final_done,
                    sound_without_text=[list(g) for g in self._no_text],
                    spilled_chunks=self._chunks.spilled if self._chunks else 0)

    # ------------------------------------------------------------------ stage 1+2: capture → buffer
    def _on_audio(self, block: np.ndarray) -> None:
        self._audio_q.put(block)  # called on the recorder thread: never block here

    # ------------------------------------------------------------------ stage 3: chunk creation
    def _chunk_loop(self) -> None:
        try:
            while True:
                item = self._audio_q.get()
                if item is _STOP:
                    self._enqueue(self._chunker.flush("stop"))
                    break
                if item is _PAUSE:
                    self._enqueue(self._chunker.flush("pause"))
                    continue
                self._enqueue(self._chunker.push(item))
                self._recorded = self._chunker.total_samples
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("chunker failed")
            self._error(f"Audio chunking failed: {exc}")
        finally:
            if self._chunker is not None:
                self._recorded = self._chunker.total_samples
            self._chunks.put(None)

    def _enqueue(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            if self._cancel.is_set():
                return
            with self._lock:
                self._created += 1
            log.debug("chunk %d: %.2f–%.2fs (%s%s)", c.index, c.start, c.end, c.cut_reason,
                      ", silent" if c.is_silent else "")
            self._chunks.put(c)

    # ------------------------------------------------------------------ stages 4–7
    @staticmethod
    def _chunk_info(chunk: Chunk) -> dict:
        return dict(new_start=round(chunk.new_audio_start, 3), overlap_s=round(chunk.overlap_samples / SR, 3),
                    cut=chunk.cut_reason)

    def _worker_loop(self) -> None:
        available = self._load_model()
        while True:
            chunk = self._chunks.get()
            if chunk is None and not self._cancel.is_set():
                with self._lock:
                    self._final_done = True  # end of stream: every chunk, the last one included, is done
                return
            if chunk is None or self._cancel.is_set():
                return
            if chunk.is_silent:
                self._merger.skip(chunk)
                self.store.record_chunk(chunk.index, chunk.start, chunk.end, "silent", **self._chunk_info(chunk))
                with self._lock:
                    self._processed += 1
                    self._silent += 1
                self._emit("chunk", chunk.index)
                continue
            if not available and self.transcription == "waiting_for_memory":
                available = self._wait_for_memory()  # chunks stay queued, in order, meanwhile
                if self._cancel.is_set():
                    return
            if not available:
                self._merger.skip(chunk)
                self.store.record_chunk(chunk.index, chunk.start, chunk.end, "untranscribed",
                                        **self._chunk_info(chunk))
                with self._lock:
                    self._processed += 1
                    self._failed += 1
                continue
            try:
                self._process(chunk)
            except TranscriptionCancelled:
                return

    def _load_model(self) -> bool:
        with self._lock:
            self.transcription = "loading_model"
        self._emit("state", self.state)
        try:
            self.engine.load()
        except InsufficientMemoryError as exc:
            # temporary: other programs may free memory; keep the audio queued and retry
            note = (f"{exc.message} Recording continues; transcription starts by itself when enough memory "
                    f"is free (checked every {self.cfg.memory_retry_s:.0f} s).")
            log.warning(note)
            with self._lock:
                self._memory_note = note
                self.transcription = "waiting_for_memory"
            self._emit("state", self.state)
            return False
        except (ModelNotDownloadedError, ModelLoadError, SettingsError) as exc:
            # error first, so a UI never sees "unavailable" without the reason
            self._error(f"Transcription is unavailable: {exc.message} Audio is still being recorded "
                        "and can be transcribed later.")
            with self._lock:
                self.transcription = "unavailable"
            return False
        except Exception as exc:  # any model failure: keep recording, report, never crash
            self._error(f"Transcription is unavailable: {exc}. Audio is still being recorded.")
            with self._lock:
                self.transcription = "unavailable"
            return False
        with self._lock:
            self.transcription = "ready"
            self._memory_note = None
        self._emit("state", self.state)
        return True

    def _wait_for_memory(self) -> bool:
        """Retry loading the model until it fits, the session is cancelled, or Stop gives up."""
        while not self._cancel.is_set():
            last_try = self._finishing
            if not last_try:
                self._wake.wait(self.cfg.memory_retry_s)
                self._wake.clear()
                if self._cancel.is_set():
                    return False
            if self._load_model():
                log.info("enough memory now: transcribing the waiting parts")
                return True
            if self.transcription != "waiting_for_memory":
                return False  # a different, permanent problem
            if last_try:
                with self._lock:
                    self._memory_note = None
                    self.transcription = "unavailable"
                self._error("There was not enough free memory to transcribe this recording. The audio is "
                            "saved and can be transcribed later.")
                return False
        return False

    def _process(self, chunk: Chunk) -> None:
        audio = preprocess(chunk)  # stage 4
        if self._language is None:
            decision = self.engine.decide_language(audio, self.cfg.language)
            with self._lock:
                self._language = decision.language
            self.store.save_meta(language=decision.language, language_reason=decision.reason)
            log.info("session language: %s (%s)", decision.language, decision.reason)
        result = None
        for attempt in range(self.cfg.max_retries + 1):  # stage 5 with retries
            try:
                t0 = time.monotonic()
                result = self.engine.transcribe(audio, language=self._language, offset=chunk.start,
                                                previous_text=self._merger.tail_text or None,
                                                cancel=self._cancel)
                elapsed = time.monotonic() - t0
                break
            except TranscriptionCancelled:
                raise
            except Exception as exc:  # retried, then the chunk is skipped (audio is kept)
                log.warning("chunk %d attempt %d failed: %s", chunk.index, attempt + 1, exc)
                if attempt < self.cfg.max_retries:
                    if self._cancel.wait(self.cfg.retry_backoff_s * (attempt + 1)):
                        raise TranscriptionCancelled("cancelled") from exc
                else:
                    self._merger.skip(chunk)
                    self.store.record_chunk(chunk.index, chunk.start, chunk.end, "failed", error=str(exc),
                                            **self._chunk_info(chunk))
                    with self._lock:
                        self._processed += 1
                        self._failed += 1
                    self._error(f"Chunk {chunk.index + 1} ({chunk.start:.0f}–{chunk.end:.0f}s) could not be "
                                f"transcribed after {self.cfg.max_retries + 1} attempts: {exc}. Its audio is saved.")
                    return
        merged = self._merger.merge(chunk, list(result.segments))  # stage 6
        self.store.append_segments(chunk.index, merged)  # stage 7
        removed = self._merger.removed + [
            dict(chunk=chunk.index, start=round(d.start, 3), end=round(d.end, 3), text=d.text,
                 reason="possible_hallucination", flags=list(d.flags))
            for d in getattr(result, "dropped_segments", ())]
        self._merger.removed = []
        self.store.append_removed(removed)
        try:
            no_text = untranscribed_sound(chunk, merged)
        except Exception:  # pragma: no cover - a diagnostic must never cost a chunk
            log.exception("chunk %d: coverage check failed", chunk.index)
            no_text = []
        for a, b in no_text:
            log.info("chunk %d: sound with no transcribed words at %.1f-%.1fs", chunk.index, a, b)
        self.store.record_chunk(chunk.index, chunk.start, chunk.end, "done", segments=len(merged),
                                seconds=round(elapsed, 3), removed=len(removed),
                                sound_without_text=[list(g) for g in no_text], **self._chunk_info(chunk))
        with self._lock:
            self._processed += 1
            self._removed_count += len(removed)
            self._no_text.extend(no_text)
            self._segments.extend(merged)
            self._segments = self._segments[-50:]
            self._segment_count += len(merged)
            self._audio_done += chunk.duration
            self._proc_time += elapsed
        if merged:
            self._emit("segments", tuple(merged))  # stage 8: UI update
        self._emit("chunk", chunk.index)

    # ------------------------------------------------------------------ finishing
    def _finish(self) -> None:
        rec = self.recorder.stop()  # flushes all captured audio to our listener
        self.recorder.remove_listener(self._on_audio)
        self._audio_q.put(_STOP)
        for t in self._threads:
            if t is not threading.current_thread():
                t.join()
        if self._cancel.is_set():  # cancel() took over and finalised the session
            return
        status = "completed"
        if rec.state is RecorderState.ERROR and rec.error:
            self._error(f"Recording ended early: {rec.error}")
            status = "completed_with_errors"
        elif self._failed:
            status = "completed_with_errors"
        problems = self._check_ledger()
        if problems:
            status = "completed_with_errors"
            for p in problems:
                self._error(f"Chunk check: {p}")
        with self._lock:
            self._ledger_problems = problems
            self._outcome = status
        self.store.finalize(status, stats=self._stats())
        log.info("session finished: %s", self._stats())
        self._detach_log()
        self._set_state("completed")

    def _check_ledger(self) -> list[str]:
        """Every recorded sample must belong to exactly one finished chunk: indices 0..n-1 once each,
        each chunk's new audio starting where the previous one ended, the last ending at the end of
        the recording, and the final buffer processed. (Chunks that failed to transcribe are
        reported, one by one, when they fail; they are counted in ``chunks_failed``.)"""
        problems: list[str] = []
        chunks = sorted(self.store.chunks(), key=lambda c: c["index"])
        indices = [c["index"] for c in chunks]
        if indices != list(range(len(chunks))):
            problems.append(f"chunk numbers are not 1..{len(chunks)} exactly once: {indices}")
        if len(chunks) != self._created:
            problems.append(f"{self._created} chunks were captured but {len(chunks)} were recorded as processed")
        end = 0.0
        for c in chunks:
            new_start = c.get("new_start", c["start"])
            if abs(new_start - end) > 0.002:
                problems.append(f"gap or overlap before chunk {c['index'] + 1}: {end:.3f}s → {new_start:.3f}s")
            end = c["end"]
        if chunks and abs(end - self._recorded / SR) > 0.002:
            problems.append(f"chunks end at {end:.3f}s but {self._recorded / SR:.3f}s were recorded")
        if not self._final_done:
            problems.append("the last part of the audio (after Stop) was not processed")
        log.info("chunk check: %d chunks, %s", len(chunks), "; ".join(problems) or "complete and contiguous")
        return problems

    def _watch_recorder(self) -> None:
        """If the capture device disappears, finish the session on its own."""
        while self.state in ("recording", "paused"):
            if self.recorder.state is RecorderState.ERROR:
                log.warning("recorder failed; finishing session")
                self.stop(wait=False)
                return
            time.sleep(0.3)

    # ------------------------------------------------------------------ logging
    def _attach_log(self) -> None:
        h = logging.FileHandler(self.store.dir / "session.log", encoding="utf-8")
        h.setLevel(logging.INFO)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"))
        logger = logging.getLogger(PKG_LOGGER)
        if logger.level == logging.NOTSET or logger.level > logging.INFO:
            logger.setLevel(logging.INFO)
        logger.addHandler(h)
        self._log_handler = h

    def _detach_log(self) -> None:
        if self._log_handler is not None:
            logging.getLogger(PKG_LOGGER).removeHandler(self._log_handler)
            self._log_handler.close()
            self._log_handler = None
