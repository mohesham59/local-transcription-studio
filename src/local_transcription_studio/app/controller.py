"""The application's single entry point for any front end (Gradio today).

It owns the long-lived objects (device manager, recorder, one transcription
engine whose model stays loaded between recordings, the current pipeline
session) and exposes small, fast methods. Nothing here blocks for longer
than a device query: recording, model loading, transcription, finishing and
model downloads all run on background threads, and the UI polls ``snapshot()``.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..audio.devices import AudioDevice, AudioDeviceManager
from ..audio.recorder import AudioRecordingManager, RecordingMode
from ..errors import SettingsError, StudioError
from ..pipeline import ChunkerConfig, LiveTranscriptionSession, PipelineConfig, find_interrupted, recover
from ..paths import data_dir
from ..storage import (
    KEEP_AUDIO, RETENTION, ConfirmationNeeded, DatabaseError, SessionDatabase, StorageService, StorageUsage,
)
from ..transcription.models import CATALOGUE, ModelManager, canonical_name
from ..transcription.result import TranscribedSegment
from ..transcription.settings import (
    TranscriptionSettings,
    load_settings,
    save_settings,
    vocabulary_path,
)
from ..transcription.vocabulary import Vocabulary
from .app_settings import AppSettings, check_output_dir, load_app_settings, save_app_settings
from . import editor
from .library import SessionLibrary, SessionSummary

log = logging.getLogger(__name__)

ACTIVE = ("recording", "paused", "finishing")


@dataclass(frozen=True)
class DeviceChoice:
    id: str
    label: str
    details: str


@dataclass(frozen=True)
class LiveSnapshot:
    state: str  # idle | recording | paused | finishing | completed | cancelled | failed
    transcription: str  # idle | loading_model | ready | unavailable
    recording_s: float
    levels: dict[str, tuple[float, float]]  # source -> (rms dBFS, peak dBFS)
    devices: dict[str, str]  # source -> device label
    mode: str | None
    chunks_created: int
    chunks_processed: int
    chunks_failed: int
    backlog_chunks: int
    backlog_s: float
    lag_s: float
    language: str | None
    real_time_factor: float
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    session_dir: Path | None
    segments: tuple[TranscribedSegment, ...]
    segments_version: int
    model: str
    chunk_s: float
    notes: tuple[str, ...] = ()  # storage messages about the last session (e.g. audio deleted per settings)
    chunks_silent: int = 0
    chunks_in_progress: int = 0
    final_buffer: str = "not_yet"  # not_yet | processing | processed | not_processed
    removed_segments: int = 0
    outcome: str | None = None  # completed | completed_with_errors (after finishing)
    ledger_problems: tuple[str, ...] = ()
    sound_without_text: tuple[tuple[float, float], ...] = ()
    output: str | None = None  # where the computer's sound plays now (while recording)

    @property
    def active(self) -> bool:
        return self.state in ACTIVE


@dataclass
class _Download:
    state: str = "idle"  # idle | downloading | done | failed
    message: str = ""


class StudioController:
    def __init__(
        self,
        *,
        devices: AudioDeviceManager | None = None,
        recorder: AudioRecordingManager | None = None,
        engine=None,
        models: ModelManager | None = None,
        app_settings: AppSettings | None = None,
        transcription_settings: TranscriptionSettings | None = None,
        vocabulary: Vocabulary | None = None,
        persist: bool = True,
        recover_on_start: bool = True,
        database: SessionDatabase | None = None,
    ) -> None:
        self.persist = persist  # False in tests: never touch the user's config files
        self.devices = devices or AudioDeviceManager()
        self.recorder = recorder or AudioRecordingManager(self.devices)
        self.models = models or ModelManager()
        self.app = app_settings or (load_app_settings() if persist else AppSettings())
        tsettings = transcription_settings or (load_settings() if persist else TranscriptionSettings())
        vocab = vocabulary or (Vocabulary.load(vocabulary_path()) if persist else Vocabulary())
        if engine is None:
            from ..transcription.engine import TranscriptionEngine

            engine = TranscriptionEngine(tsettings, vocab, model_manager=self.models)
        self.engine = engine
        self._lock = threading.RLock()
        self._session: LiveTranscriptionSession | None = None
        self._segments: list[TranscribedSegment] = []
        self._version = 0
        self._downloads: dict[str, _Download] = {}
        self._refine_job: dict | None = None
        self.recovered: list[str] = []
        self._notes: list[str] = []
        self._row_id: str | None = None  # database row of the current session, once registered
        self.db = database or SessionDatabase(data_dir() / "sessions.db" if persist else ":memory:")
        if self.db.recovered_from:
            self.recovered.append(f"The session database was damaged and has been rebuilt from your session "
                                  f"folders. The damaged file was kept as {self.db.recovered_from.name}.")
        self.storage = StorageService(self.db, models_dir=self.models.root, active_dir=self._active_dir)
        if recover_on_start:
            self._recover()
        self._import_folders()

    # ------------------------------------------------------------------ helpers
    @property
    def settings(self) -> TranscriptionSettings:
        return self.engine.settings

    @property
    def vocabulary(self) -> Vocabulary:
        return self.engine.vocabulary

    @property
    def library(self) -> SessionLibrary:
        return SessionLibrary(self.db)

    def _active_dir(self) -> Path | None:
        s = self._session
        return s.store.dir if s is not None and s.state in ACTIVE and s.store is not None else None

    def _recover(self) -> None:
        """Repair sessions left behind by a crash or power loss (see pipeline.store.recover)."""
        roots = {self.app.sessions_dir} | {Path(r.folder).parent for r in self._db_rows_active()}
        for root in roots:
            for folder in find_interrupted(root):
                try:
                    r = recover(folder)
                    row = self._db_safe(self.db.sync_folder, folder)
                    name = f"'{row.title}'" if row else f"A recording in {folder.name}"
                    self.recovered.append(
                        f"{name} was interrupted (the app closed unexpectedly). Its audio and {r.segments} "
                        f"transcribed segment(s) were recovered; it is in the History.")
                except Exception:  # never prevent the app from opening
                    log.exception("recovery of %s failed", folder)
        for row in self._db_rows_active():  # crash after the folder was finished but before the row was
            self._db_safe(self.db.sync_folder, Path(row.folder))

    def _db_rows_active(self):
        try:
            return [r for r in self.db.list() if r.status in ACTIVE]
        except DatabaseError:
            return []

    def _import_folders(self) -> None:
        """Sessions recorded before the database existed (or by a copy of the app) get a row."""
        if self.persist:  # folders made before Phase 8 were readable by other users
            from ..privacy import make_private

            root = self.app.sessions_dir
            sessions = [f for f in root.iterdir() if (f / "session.json").exists()] if root.is_dir() else []
            make_private(data_dir(), *sessions)
        added = self._db_safe(self.db.rebuild, [self.app.sessions_dir])
        if added:
            log.info("added %d existing session folder(s) to the database", added)

    def _db_safe(self, fn, *args, **kw):
        """Database bookkeeping must never stop a recording: the folder on disk stays the source of truth
        and the row is rebuilt from it on the next start."""
        try:
            return fn(*args, **kw)
        except (DatabaseError, OSError) as exc:
            log.error("session database: %s", exc)
            with self._lock:
                note = f"The session list could not be updated ({exc}). Your files are safe."
                if note not in self._notes:
                    self._notes.append(note)
            return None

    # ------------------------------------------------------------------ devices
    def system_devices(self) -> list[DeviceChoice]:
        return [DeviceChoice(d.id, d.label, self.describe(d)) for d in self.devices.system_devices()]

    def microphones(self) -> list[DeviceChoice]:
        return [DeviceChoice(d.id, d.label, self.describe(d)) for d in self.devices.microphones()]

    def default_system_id(self) -> str:
        # "Follow current output": switching to headphones (Bluetooth, USB) keeps recording what is heard
        return self.devices.preferred_system_device().id

    def current_output(self) -> str | None:
        """Where the computer's sound plays now, e.g. "… Analog Stereo · Headphones (built-in)"."""
        try:
            now = self.devices.snapshot(refresh=True).current_output
        except StudioError:
            return None
        return now.output_text if now else None

    @staticmethod
    def describe(d: AudioDevice) -> str:
        what = "records what you hear (system output), not the microphone" if d.is_system_audio \
            else "records your voice from this microphone"
        parts = [d.description, f"— {what}.", f"Backend: {d.backend}"]
        if d.sink_name:
            parts.append(f"· output: {d.sink_name}")
        if d.form_factor:
            parts.append(f"· type: {d.form_factor}")
        parts.append(f"· id: {d.id}")
        return " ".join(parts)

    def resolve(self, device_id: str | None, mic: bool = False) -> AudioDevice | None:
        if not device_id:
            return self.devices.default_microphone() if mic else self.devices.preferred_system_device()
        return self.devices.get(device_id)

    def _saved_device(self, device_id: str | None, *, mic: bool) -> tuple[str | None, str | None]:
        """The remembered device, or the default one (with a note) if it is no longer connected."""
        if not device_id:
            return None, None
        try:
            if self.devices.is_available(self.devices.get(device_id)):
                return device_id, None
        except StudioError:
            pass
        what = "microphone" if mic else "system audio device"
        return None, (f"The {what} chosen last time ({device_id.split(':')[-1]}) is not connected, so the "
                      f"default {'microphone' if mic else 'output'} is recorded instead.")

    def feedback_warnings(self, system_id: str | None, mic_id: str | None) -> list[str]:
        try:
            return self.devices.feedback_warnings(self.resolve(system_id), self.resolve(mic_id, mic=True))
        except StudioError:
            return []

    # ------------------------------------------------------------------ recording controls
    def start(self, mode: str | None = None, system_id: str | None = None, mic_id: str | None = None) -> LiveSnapshot:
        """Begin a new recording session; returns at once (the model loads in the background)."""
        with self._lock:
            if self._session is not None and self._session.state in ACTIVE:
                raise StudioError("A recording is already in progress.")
            mode = mode or self.app.recording_mode
            rmode = RecordingMode(mode)
            notes: list[str] = []
            quick_system = system_id is None
            if system_id is None:  # Quick Start: the device chosen last time, as the Record screen shows
                system_id, note = self._saved_device(self.app.system_device_id, mic=False)
                notes += [note] if note else []
            if mic_id is None and rmode is RecordingMode.SYSTEM_AND_MIC:
                mic_id, note = self._saved_device(self.app.mic_device_id, mic=True)
                notes += [note] if note else []
            system = self.resolve(system_id)
            mic = self.resolve(mic_id, mic=True) if rmode is RecordingMode.SYSTEM_AND_MIC else None
            if rmode is RecordingMode.SYSTEM_AND_MIC and mic is None:
                raise StudioError("No microphone was found. Choose 'System audio only' or connect a microphone.")
            t = self.app.chunk_s
            cfg = PipelineConfig(chunker=ChunkerConfig(target_s=t, min_s=max(4.0, t * 0.5), max_s=min(30.0, t * 1.6)))
            sessions_dir = check_output_dir(self.app.output_dir)
            session = LiveTranscriptionSession(self.recorder, self.engine, sessions_dir, cfg)
            session.subscribe(self._on_event)
            self._segments = []
            self._notes = notes
            self._row_id = None
            self._version += 1
            self._session = session
            session.start(mode=rmode, system_device=system, mic_device=mic)
            self._register(session, mode, system, mic)
            # a temporary fallback to the default device keeps the user's choice for next time
            keep_sys = system_id or (self.app.system_device_id if notes and quick_system else None)
            self._remember(recording_mode=mode, system_device_id=keep_sys,
                           mic_device_id=(mic_id or None) if mic and not notes else self.app.mic_device_id)
            return self.snapshot()

    def _register(self, session: LiveTranscriptionSession, mode: str, system, mic) -> None:
        store = session.store
        devices = {"system": system.label if system else "default output"}
        if mic is not None:
            devices["microphone"] = mic.label
        store.save_meta(mode=mode, devices=devices)
        row = self._db_safe(
            self.db.add, folder=store.dir, id=store.meta["id"], started_at=store.meta["created_at"],
            status="recording", audio_source=" + ".join(devices.values()), recording_mode=mode,
            model=self.settings.model, language=self.settings.language,
            audio_path=str(store.dir / "system.wav"))
        with self._lock:
            self._row_id = row.id if row else None

    def _remember(self, **changes) -> None:
        new = self.app.with_(**changes)
        if new != self.app:
            self.app = new
            if self.persist:
                save_app_settings(new)

    def _require(self) -> LiveTranscriptionSession:
        if self._session is None:
            raise StudioError("No recording has been started.")
        return self._session

    def pause(self) -> LiveSnapshot:
        self._require().pause()
        return self.snapshot()

    def resume(self) -> LiveSnapshot:
        self._require().resume()
        return self.snapshot()

    def stop(self) -> LiveSnapshot:
        """Stop capturing; the remaining audio is transcribed in the background ('finishing')."""
        self._require().stop(wait=False)
        return self.snapshot()

    def wait(self, timeout: float | None = None) -> LiveSnapshot:
        if self._session is not None:
            self._session.wait(timeout)
        return self.snapshot()

    def cancel(self, *, discard: bool = False, confirmed: bool = False) -> LiveSnapshot:
        """Stop without transcribing the backlog. Discarding raises ConfirmationRequired unless confirmed."""
        session = self._require()
        sid = session.store.meta["id"] if session.store else None
        session.cancel(discard=discard, confirmed=confirmed)
        if discard:
            with self._lock:
                self._segments = []
                self._version += 1
            if sid:
                try:
                    self.db.delete(sid)
                except DatabaseError:
                    pass  # no row (or it is already gone)
        return self.snapshot()

    def _on_event(self, ev) -> None:
        session = self._session
        live = session.store if session is not None else None
        # progress updates only once the row exists; the final sync records everything (and creates
        # the row if adding it failed earlier)
        store = live if live is not None and self._row_id == live.meta.get("id") else None
        if ev.kind == "state" and live is not None and ev.data in ("completed", "cancelled") and live.dir.exists():
            self._finished(live.dir, live.meta["id"], completed=ev.data == "completed")
            return
        if ev.kind == "segments":
            with self._lock:
                self._segments.extend(ev.data)
                self._version += 1
                count = len(self._segments)
            if store is not None:  # autosave: segments are already on disk; keep the catalogue current
                self._db_safe(self.db.update, store.meta["id"], segments=count,
                              duration_s=round(max(seg.end for seg in ev.data), 2))
        elif ev.kind == "state" and store is not None and ev.data in ("recording", "paused", "finishing"):
            self._db_safe(self.db.update, store.meta["id"], status=ev.data)

    def _finished(self, folder: Path, sid: str, *, completed: bool) -> None:
        row = self._db_safe(self.db.sync_folder, folder)
        if row is None or not completed:
            return
        try:
            note = self.storage.apply_retention(row.id, self.app.retention, event="completed")
        except StudioError as exc:
            note = f"The audio could not be removed: {exc}"
        if note:
            with self._lock:
                self._notes.append(note)

    # ------------------------------------------------------------------ status
    def snapshot(self) -> LiveSnapshot:
        s = self._session
        with self._lock:
            segs, version = tuple(self._segments), self._version
        if s is None:
            return LiveSnapshot("idle", "idle", 0.0, {}, {}, None, 0, 0, 0, 0, 0.0, 0.0, None, 0.0, (), (),
                                None, (), version, self.settings.model, self.app.chunk_s)
        st = s.status()
        levels, devices, mode, output = {}, {}, None, None
        if st.state in ("recording", "paused"):
            rs = self.recorder.status()
            levels = {k: (v.rms_db, v.peak_db) for k, v in rs.levels.items()}
            devices = dict(rs.devices)
            mode = rs.mode.value if rs.mode else None
            output = rs.output
        return LiveSnapshot(
            state=st.state, transcription=st.transcription, recording_s=st.recording_s, levels=levels,
            devices=devices, mode=mode, output=output, chunks_created=st.chunks_created, chunks_processed=st.chunks_processed,
            chunks_failed=st.chunks_failed, backlog_chunks=st.backlog_chunks, backlog_s=st.backlog_s,
            lag_s=st.lag_s, language=st.language, real_time_factor=st.real_time_factor, errors=st.errors,
            warnings=st.warnings, session_dir=st.session_dir, segments=segs, segments_version=version,
            model=self.settings.model, chunk_s=self.app.chunk_s, notes=tuple(self._notes),
            chunks_silent=st.chunks_silent, chunks_in_progress=st.chunks_in_progress, final_buffer=st.final_buffer,
            removed_segments=st.removed_segments, outcome=st.outcome, ledger_problems=st.ledger_problems,
            sound_without_text=st.sound_without_text,
        )

    def unsaved_summary(self) -> str:
        """What a discard would delete, in words (used by the confirmation dialog)."""
        s = self._session
        return s.discard_summary() if s is not None and s.state in ACTIVE else ""

    # ------------------------------------------------------------------ settings
    def model_choices(self) -> list[tuple[str, str]]:
        out = []
        for name, info in CATALOGUE.items():
            have = self.models.is_downloaded(name)
            tag = "downloaded" if have else f"not downloaded, {info.download_mb} MB"
            out.append((f"{name} — Arabic {info.arabic_quality}, ~{info.ram_mb / 1000:.1f} GB RAM ({tag})", name))
        return out

    def apply_settings(self, *, model: str, language: str, vocabulary_text: str, chunk_s: float,
                       compute_type: str, output_dir: str) -> list[str]:
        """Validate and save everything from the settings screen. Returns notes for the user."""
        with self._lock:
            if self._session is not None and self._session.state in ACTIVE:
                raise SettingsError("Settings can be changed after the current recording is finished.")
            notes = []
            path = check_output_dir(output_dir)
            vocab = Vocabulary.parse(vocabulary_text)
            if not vocab.terms and vocabulary_text.strip():
                raise SettingsError("The vocabulary has no terms. Put one term per line (or comma-separated).")
            model = canonical_name(model)
            new_t = self.settings.with_(model=model, language=language, compute_type=compute_type)
            new_app = self.app.with_(chunk_s=float(chunk_s), output_dir=output_dir.strip())
            if not self.models.is_downloaded(model):
                notes.append(f"The '{model}' model is not downloaded yet. Download it before recording, "
                             "or recordings will be saved as audio only.")
            self.engine.update_settings(new_t)
            self.engine.vocabulary = vocab
            self.app = new_app
            if self.persist:
                save_settings(new_t)
                vocab.save(vocabulary_path())
                save_app_settings(new_app)
            notes.insert(0, f"Settings saved. Recordings are stored in {path}.")
            return notes

    def reset_vocabulary(self) -> str:
        return Vocabulary().dumps()

    # ------------------------------------------------------------------ model downloads
    def download_model(self, name: str) -> None:
        """Start a user-requested download in the background (never automatic)."""
        name = canonical_name(name)
        with self._lock:
            d = self._downloads.get(name)
            if d and d.state == "downloading":
                return
            if self.models.is_downloaded(name):
                self._downloads[name] = _Download("done", f"'{name}' is already downloaded.")
                return
            self._downloads[name] = _Download("downloading", f"Downloading '{name}' "
                                                             f"(about {CATALOGUE[name].download_mb} MB)…")

        def run() -> None:
            try:
                self.models.download(name)
                result = _Download("done", f"'{name}' downloaded.")
            except Exception as exc:  # offline, disk full, ...
                log.exception("download of %s failed", name)
                result = _Download("failed", f"Download of '{name}' failed: {exc}. Check the internet "
                                             "connection and free disk space, then try again.")
            with self._lock:
                self._downloads[name] = result

        threading.Thread(target=run, name=f"download-{name}", daemon=True).start()

    def download_status(self, name: str) -> tuple[str, str]:
        d = self._downloads.get(canonical_name(name))
        return (d.state, d.message) if d else ("idle", "")

    # ------------------------------------------------------------------ shutdown
    def shutdown(self) -> None:
        """App closing: finish (not discard) a running session so nothing is lost."""
        s = self._session
        if s is not None and s.state in ("recording", "paused"):
            s.stop(wait=True, timeout=120)
        elif s is not None and s.state == "finishing":
            s.wait(120)

    # ------------------------------------------------------------------ history
    def history(self, search: str = "", sort: str = "newest") -> list[SessionSummary]:
        return self.library.search(search or "", sort)

    def session(self, session_id: str) -> SessionSummary:
        return self.library.get(session_id)

    def session_for_folder(self, folder: str | Path) -> SessionSummary | None:
        return self.library.by_folder(folder)

    def rename_session(self, session_id: str, title: str) -> SessionSummary:
        s = self._session
        live = s.store.meta if s is not None and s.store is not None and s.store.meta.get("id") == session_id \
            and s.state in ACTIVE else None
        self.storage.rename(session_id, title, live_meta=live)
        return self.session(session_id)

    def delete_session(self, session_id: str, *, confirmed: bool = False) -> str:
        return self.storage.delete_session(session_id, confirmed=confirmed)

    def delete_audio(self, session_id: str, *, confirmed: bool = False) -> str:
        freed = self.storage.delete_audio(session_id, confirmed=confirmed)
        from ..storage import human_size
        return f"Audio deleted ({human_size(freed)} freed). The transcript is kept." if freed else \
            "This session has no audio to delete."

    def export_session(self, session_id: str, fmt: str = "txt") -> tuple[Path, str]:
        """Export again; returns the file and a message (which may mention the retention setting)."""
        path = self.storage.export(session_id, fmt, self.app.exports_dir)
        msg = f"Exported to {path}"
        try:
            note = self.storage.apply_retention(session_id, self.app.retention, event="exported")
        except StudioError as exc:
            note = f"The audio could not be removed: {exc}"
        return path, f"{msg}. {note}" if note else msg

    # ------------------------------------------------------------------ editor export / drafts
    def default_export_name(self, folder: str | Path | None, kind: str) -> str:
        from . import export

        s = self.session_for_folder(folder) if folder else None
        if s is None:
            return export.default_filename("transcript", None, kind)
        return export.default_filename(s.title, s.created_at.date(), kind)

    def export_text(self, folder: str | Path, text: str, kind: str, out_dir: str, filename: str,
                    view: str = "raw") -> tuple[Path, str]:
        """Export the editor's current text (what the user sees, saved or not) as a new TXT file.
        ``view`` says whether that text is the raw transcript or the refined paragraphs."""
        from . import export

        segments = editor.parse_text(text or "")
        if not segments:
            raise StudioError("There is no text to export.")
        name = export.safe_filename(filename) if (filename or "").strip() else \
            self.default_export_name(folder, kind)
        folder_out = Path(out_dir.strip()).expanduser() if (out_dir or "").strip() else self.app.exports_dir
        body = export.render(segments, kind, speaker=self.app.speaker_label, paragraphs=view == "refined")
        path = export.write_text(folder_out, name, body)
        if (out_dir or "").strip() and out_dir.strip() != self.app.export_dir:
            self._remember(export_dir=out_dir.strip())  # the chosen folder becomes the default
        msg = f"Exported to {path}"
        if path.name != name:
            msg += f" ('{name}' already exists, so it was not overwritten)"
        row = self.db.find_by_folder(Path(folder)) if folder else None
        if row is not None:
            self._db_safe(self.db.update, row.id, exported_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            try:
                note = self.storage.apply_retention(row.id, self.app.retention, event="exported")
            except StudioError as exc:
                note = f"The audio could not be removed: {exc}"
            if note:
                msg += f". {note}"
        return path, msg

    @staticmethod
    def _draft_name(view: str) -> str:
        return editor.REFINED_DRAFT if view == "refined" else editor.DRAFT

    def save_draft(self, folder: str | Path, text: str, view: str = "raw") -> editor.Draft:
        return editor.save_draft(Path(folder), text, self._draft_name(view))

    def load_draft(self, folder: str | Path, view: str = "raw") -> editor.Draft | None:
        return editor.load_draft(Path(folder), self._draft_name(view)) if folder else None

    def discard_draft(self, folder: str | Path, view: str = "raw") -> None:
        if folder:
            editor.discard_draft(Path(folder), self._draft_name(view))

    def save_edits(self, folder: str | Path, text: str, view: str = "raw") -> Path:
        if view == "refined":
            from ..refine import pipeline as refine

            path = refine.save_refined_edits(Path(folder), text)
            editor.discard_draft(Path(folder), editor.REFINED_DRAFT)
            return path
        path = editor.save_edits(Path(folder), text)
        self._db_safe(self.db.sync_folder, Path(folder))
        return path

    # ------------------------------------------------------------------ refinement (Phase 10)
    @property
    def default_view(self) -> str:
        return "refined" if self.app.refinement else "raw"

    def refined_text(self, folder: str | Path, *, generated: bool = False) -> tuple[str, str]:
        """Editor text of the Refined view and what it is ("edited" / "generated" / "new").
        A session never refined gets the instant terms step now (saved next to the raw files);
        the slow language-model step only runs when the user asks for it."""
        from ..refine import pipeline as refine

        folder = Path(folder)
        if generated:
            res = refine.load_refined(folder)
            if res is not None:
                return refine.editor_text(res.paragraphs), "generated"
        got = refine.refined_paragraphs(folder)
        if got is not None:
            paras, source = got
            return refine.editor_text(paras), source
        res = refine.refine_session(folder, self.vocabulary, engine=refine.TERMS)
        return refine.editor_text(res.paragraphs), "new"

    def refinement_info(self, folder: str | Path) -> str:
        """One line about the stored refinement: engine, review marks, warnings, staleness."""
        from ..refine import pipeline as refine

        folder = Path(folder)
        res = refine.load_refined(folder)
        if res is None:
            return ""
        how = (f"terms + local model `{res.llm_model}`" if res.llm_used else "technical terms step")
        parts = [f"Refined with the {how} ({res.created_at.replace('T', ' ')})."]
        if res.raw_words:
            parts.append(f"Every one of the {res.raw_words} recognised words is kept "
                         f"({res.refined_words} in the refined text, counting split articles like الـ).")
        review = [p.timestamp for p in res.paragraphs if p.needs_review]
        if review:
            parts.append(f"⚠ Check {len(review)} paragraph(s) marked for review: " + ", ".join(review[:12])
                         + ("…" if len(review) > 12 else "") + ".")
        parts += [f"⚠ {w}" for w in res.warnings]
        raw_files = [folder / n for n in ("transcript_edited.json", "transcript.json") if (folder / n).exists()]
        refined_at = (folder / refine.REFINED[1]).stat().st_mtime
        if raw_files and raw_files[0].stat().st_mtime > refined_at + 1:
            parts.append("The raw transcript changed after this refinement: click **Refine again** to update it.")
        return " ".join(parts)

    def ollama_models(self) -> list[str]:
        from ..refine.ollama import OllamaClient, OllamaError

        try:
            return [m.name for m in OllamaClient().models()]
        except OllamaError:
            return []

    def apply_refinement_settings(self, *, enabled: bool, engine: str, ollama_model: str, speaker: str) -> str:
        speaker = (speaker or "").strip() or "Speaker"
        self._remember(refinement=bool(enabled), refine_engine=engine, ollama_model=ollama_model or "",
                       speaker_label=speaker)
        if not enabled:
            return "Transcript refinement is off: the editor and exports use the raw transcript."
        if engine == "terms_llm":
            models = self.ollama_models()
            if not models:
                return ("Refinement on. Ollama is not running or has no model, so only the technical-terms step "
                        "will be applied until it is available.")
            return (f"Refinement on, with the local model `{ollama_model or models[0]}`. It runs only when you click "
                    "**Refine with local model** in the Edit tab (it is slow: minutes per 10 minutes of speech).")
        return "Refinement on: technical terms are written in English when a session is opened."

    def start_refine(self, folder: str | Path, *, replace_edits: bool = False) -> None:
        """Refine in the background with the engine from the settings (see refine_status)."""
        from ..refine import pipeline as refine

        folder = Path(folder)
        engine = self.app.refine_engine
        with self._lock:
            job = self._refine_job
            if job and job["state"] == "running":
                raise StudioError("A refinement is already running.")
            if engine == refine.TERMS_LLM and self.snapshot().active:
                raise StudioError("Stop the recording first: the local language model needs the memory and "
                                  "processor that live transcription is using.")
            if (folder / refine.REFINED_EDITED[1]).exists() and not replace_edits:
                raise refine.EditsWouldBeReplaced("You edited the refined transcript of this session.")
            cancel = threading.Event()
            job = {"folder": str(folder), "state": "running", "done": 0, "total": 0, "message": "Starting…",
                   "cancel": cancel, "engine": engine}
            self._refine_job = job

        def progress(done: int, total: int) -> None:
            job.update(done=done, total=total, message=f"Refining paragraph {done} of {total}…")

        def run() -> None:
            try:
                res = refine.refine_session(folder, self.vocabulary, engine=engine, llm_model=self.app.ollama_model or None,
                                            replace_edits=True, progress=progress, cancel=cancel)
                note = " ".join(res.warnings)
                review = sum(p.needs_review for p in res.paragraphs)
                job.update(state="done", message=(f"Refined {len(res.paragraphs)} paragraph(s)"
                                                  + (f" with `{res.llm_model}` in {res.llm_seconds / 60:.1f} min"
                                                     if res.llm_used else "")
                                                  + (f"; {review} marked for review" if review else "")
                                                  + (f". {note}" if note else ".")))
            except StudioError as exc:
                job.update(state="cancelled" if cancel.is_set() else "error", message=exc.message)
            except Exception as exc:  # noqa: BLE001 - shown to the user; the raw transcript is untouched
                log.exception("refinement failed")
                job.update(state="error", message=f"Refinement failed: {exc}. The raw transcript is unchanged.")
            finally:
                if engine == refine.TERMS_LLM:  # give the memory back for recording
                    from ..refine.ollama import OllamaClient, OllamaError
                    try:
                        client = OllamaClient()
                        model = self.app.ollama_model or client.default_model()
                        if model:
                            client.unload(model)
                    except OllamaError:
                        pass

        threading.Thread(target=run, name="refine", daemon=True).start()

    def refine_status(self) -> dict:
        job = self._refine_job
        return {k: v for k, v in job.items() if k != "cancel"} if job else {"state": "idle", "message": ""}

    def cancel_refine(self) -> None:
        job = self._refine_job
        if job and job["state"] == "running":
            job["cancel"].set()
            job["message"] = "Cancelling after the current paragraph…"

    def replace_original(self, folder: str | Path, text: str) -> Path:
        path = editor.replace_original(Path(folder), text, confirmed=True)  # the UI asked first
        self._db_safe(self.db.sync_folder, Path(folder))
        return path

    # ------------------------------------------------------------------ storage
    def storage_roots(self) -> list[Path]:
        return [self.app.sessions_dir]

    def storage_usage(self) -> StorageUsage:
        return self.storage.usage(self.storage_roots())

    def cleanup_temp(self) -> str:
        from ..storage import human_size
        files, freed = self.storage.cleanup_temp(self.storage_roots())
        return f"Removed {files} temporary file(s), {human_size(freed)} freed." if files else \
            "There were no temporary files to remove."

    def set_retention(self, policy: str, *, confirmed: bool = False) -> str:
        if policy not in RETENTION:
            raise SettingsError(f"Unknown audio retention setting: {policy}")
        if policy != KEEP_AUDIO and policy != self.app.retention and not confirmed:
            raise ConfirmationNeeded(
                "From now on the audio of new recordings will be deleted "
                + ("as soon as the recording is completely transcribed." if policy == "transcripts_only"
                   else "after you export the transcript.")
                + " Recordings with untranscribed parts always keep their audio. Existing recordings are not changed.")
        self._remember(retention=policy)
        return f"Audio retention: {RETENTION[policy]}."

    def set_export_dir(self, path: str) -> str:
        """An entered folder is checked (and created) now; the default one only when the first export is made."""
        p = check_output_dir(path) if path.strip() else AppSettings().exports_dir
        self._remember(export_dir=path.strip())
        return f"Exports are saved in {p}."


    @staticmethod
    def open_folder(path: str | Path) -> None:
        """Show a session folder in the desktop's file manager."""
        import shutil as _sh
        import subprocess

        p = Path(path)
        if not p.is_dir():
            raise StudioError(f"The folder {p} no longer exists.")
        opener = _sh.which("xdg-open")
        if not opener:
            raise StudioError(f"Cannot open the file manager. The files are in {p}")
        subprocess.Popen([opener, str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
