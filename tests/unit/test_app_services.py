"""Controller, session library, transcript editor and HTML rendering (no Gradio)."""

from __future__ import annotations

import json
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FakePcmStream, FakeStreamFactory, wait_for
from pipeline_fakes import SR, FakeEngine, seg, speech

from local_transcription_studio.app import AppSettings, StudioController, editor
from local_transcription_studio.app.library import SessionLibrary
from local_transcription_studio.audio.recorder import AudioRecordingManager
from local_transcription_studio.errors import SettingsError, StudioError
from local_transcription_studio.pipeline import ConfirmationRequired, SessionStore
from local_transcription_studio.storage import SessionDatabase
from local_transcription_studio.transcription.models import ModelManager
from local_transcription_studio.ui import render


class SettingsEngine(FakeEngine):
    """FakeEngine with real settings/vocabulary attributes, like TranscriptionEngine."""

    def __init__(self, **kw):
        super().__init__(**kw)
        from local_transcription_studio.transcription import TranscriptionSettings, Vocabulary

        self.settings = TranscriptionSettings()
        self.vocabulary = Vocabulary()
        self.updates = []

    def update_settings(self, s):
        self.settings = s
        self.updates.append(s)


def controller(pw_manager, tmp_path, audio=None, *, speed=40.0, engine=None, models=None, database=None, **app_kw):
    signal = np.concatenate([audio if audio is not None else speech(30)[0], np.zeros(SR * 60, np.int16)])
    rec = AudioRecordingManager(pw_manager, stream_factory=FakeStreamFactory(system=FakePcmStream(signal, speed=speed)),
                                stall_timeout=0)
    app = AppSettings(chunk_s=8, output_dir=str(tmp_path / "out"), export_dir=str(tmp_path / "exports"), **app_kw)
    return StudioController(devices=pw_manager, recorder=rec, engine=engine or SettingsEngine(),
                            models=models or ModelManager(tmp_path / "models"), app_settings=app, persist=False,
                            database=database)


# ------------------------------------------------------------------ controller


def test_full_recording_cycle_through_controller(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path, speed=20)
    assert ctl.snapshot().state == "idle" and not ctl.snapshot().active
    snap = ctl.start()
    assert snap.state == "recording"
    assert wait_for(lambda: ctl.snapshot().segments, 10)  # progressive segments collected for the UI
    snap = ctl.snapshot()
    assert "system" in snap.levels and snap.devices["system"]
    v = snap.segments_version
    ctl.pause()
    assert ctl.snapshot().state == "paused"
    with pytest.raises(StudioError):
        ctl.start()  # one recording at a time
    ctl.resume()
    assert wait_for(lambda: ctl.snapshot().recording_s > 6, 10)
    t0 = time.monotonic()
    snap = ctl.stop()
    assert time.monotonic() - t0 < 1.0  # returns immediately; finishing runs in the background
    assert snap.state in ("finishing", "completed")
    snap = ctl.wait(30)
    assert snap.state == "completed" and snap.segments_version >= v and snap.segments
    assert (snap.session_dir / "transcript.txt").exists()
    assert snap.session_dir.parent == tmp_path / "out"  # the configured output folder
    assert ctl.library.count() == 1


def test_controls_reject_invalid_order(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    for action in (ctl.pause, ctl.resume, ctl.stop):
        with pytest.raises(StudioError):
            action()


def test_cancel_discard_requires_confirmation(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 2, 10)
    assert "permanently deleted" in ctl.unsaved_summary()
    assert ctl.snapshot().state == "recording"  # asking never cancels
    with pytest.raises(ConfirmationRequired):
        ctl.cancel(discard=True)
    folder = ctl.snapshot().session_dir
    snap = ctl.cancel(discard=True, confirmed=True)
    assert snap.state == "cancelled" and not folder.exists() and snap.segments == ()


def test_cancel_keep_keeps_files(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 2, 10)
    snap = ctl.cancel()
    assert snap.state == "cancelled" and (snap.session_dir / "system.wav").exists()
    assert ctl.unsaved_summary() == ""  # nothing running anymore


def test_microphone_mode_requires_a_microphone(pw_manager, tmp_path, monkeypatch):
    ctl = controller(pw_manager, tmp_path)
    monkeypatch.setattr(ctl.devices, "default_microphone", lambda refresh=True: None)
    with pytest.raises(StudioError, match="No microphone"):
        ctl.start(mode="system_and_mic")
    assert ctl.snapshot().state == "idle"


def test_device_choices_and_descriptions(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    systems, mics = ctl.system_devices(), ctl.microphones()
    assert systems and all(d.label.startswith(("System audio", "Virtual")) for d in systems)
    assert mics and all(d.label.startswith("Microphone") for d in mics)
    assert "not the microphone" in systems[0].details
    assert ctl.default_system_id() in {d.id for d in systems}


def test_apply_settings_validates_and_updates_engine(pw_manager, tmp_path):
    eng = SettingsEngine()
    ctl = controller(pw_manager, tmp_path, engine=eng)
    out = tmp_path / "Transcripts"
    notes = ctl.apply_settings(model="small", language="ar", vocabulary_text="[Cloud]\nTerraform\nAnsible",
                               chunk_s=10, compute_type="int8", output_dir=str(out))
    assert out.is_dir() and str(out) in notes[0]
    assert "not downloaded" in notes[1]  # the test models folder is empty
    assert eng.settings.language.value == "ar" and eng.settings.compute_type == "int8"
    assert eng.vocabulary.terms == ["Terraform", "Ansible"]
    assert ctl.app.chunk_s == 10 and ctl.app.sessions_dir == out
    with pytest.raises(SettingsError, match="full folder path"):
        ctl.apply_settings(model="small", language="auto", vocabulary_text="", chunk_s=15,
                           compute_type="auto", output_dir="relative/dir")
    with pytest.raises(SettingsError, match="between"):
        ctl.apply_settings(model="small", language="auto", vocabulary_text="", chunk_s=40,
                           compute_type="auto", output_dir="")


def test_settings_locked_while_recording(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    ctl.start()
    with pytest.raises(SettingsError, match="after the current recording"):
        ctl.apply_settings(model="small", language="auto", vocabulary_text="", chunk_s=15,
                           compute_type="auto", output_dir="")
    ctl.cancel(discard=True, confirmed=True)


def test_model_download_runs_in_background(pw_manager, tmp_path, monkeypatch):
    models = ModelManager(tmp_path / "models")
    started = []

    def slow_download(name):
        started.append(name)
        time.sleep(0.3)
        (models.path(name)).mkdir(parents=True)
        for f in ("model.bin", "config.json"):
            (models.path(name) / f).write_text("x")
        return models.path(name)

    monkeypatch.setattr(models, "download", slow_download)
    ctl = controller(pw_manager, tmp_path, models=models)
    t0 = time.monotonic()
    ctl.download_model("tiny")
    assert time.monotonic() - t0 < 0.2 and ctl.download_status("tiny")[0] == "downloading"
    assert wait_for(lambda: ctl.download_status("tiny")[0] == "done", 5)
    assert "(downloaded)" in dict((v, k) for k, v in ctl.model_choices())["tiny"]


def test_model_download_failure_is_reported(pw_manager, tmp_path, monkeypatch):
    models = ModelManager(tmp_path / "models")
    monkeypatch.setattr(models, "download", lambda name: (_ for _ in ()).throw(OSError("network unreachable")))
    ctl = controller(pw_manager, tmp_path, models=models)
    ctl.download_model("base")
    assert wait_for(lambda: ctl.download_status("base")[0] == "failed", 5)
    assert "network unreachable" in ctl.download_status("base")[1]


def test_interrupted_session_recovered_on_startup(pw_manager, tmp_path):
    store = SessionStore.create(tmp_path / "out", {})
    store.close()  # status stays "recording": the app died
    ctl = controller(pw_manager, tmp_path)  # opening the app repairs it
    assert len(ctl.recovered) == 1 and "interrupted" in ctl.recovered[0]
    assert SessionStore.open(store.dir).meta["status"] == "interrupted"


def test_open_folder(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: calls.append(cmd))
    StudioController.open_folder(tmp_path)
    assert calls and calls[0][-1] == str(tmp_path)
    with pytest.raises(StudioError, match="no longer exists"):
        StudioController.open_folder(tmp_path / "gone")


# ------------------------------------------------------------------ library


def test_library_lists_newest_first(tmp_path):
    root = tmp_path / "sessions"
    a = SessionStore.create(root, {})
    a.append_segments(0, [seg(0, 2, "النهارده هنتكلم عن Docker")])
    a.finalize("completed", stats={"recording_s": 75})
    time.sleep(1.1)
    b = SessionStore.create(root, {})
    b.finalize("cancelled")
    (root / "not-a-session").mkdir()
    db = SessionDatabase(tmp_path / "s.db")
    assert db.rebuild([root, tmp_path / "missing"]) == 2  # folders from before the database existed
    lib = SessionLibrary(db)
    recent = lib.recent()
    assert lib.count() == 2 and [s.folder for s in recent] == [b.dir.resolve(), a.dir.resolve()]
    s = recent[1]
    assert s.duration_s == 75 and s.segments == 1 and s.preview.startswith("النهارده") and s.status_label == "Completed"
    assert recent[0].status_label == "Cancelled (kept)" and s.title.startswith("Recording ")
    import shutil
    shutil.rmtree(a.dir)  # deleted outside the app: listed as missing, never crashes
    assert lib.recent()[1].status_label == "Files missing" and lib.recent()[1].preview == ""


# ------------------------------------------------------------------ editor


def make_session(tmp_path):
    store = SessionStore.create(tmp_path / "s", {})
    store.append_segments(0, [
        seg(1.0, 4.0, "النهارده هنتكلم عن كوبرنيتس."),
        seg(65.0, 70.0, "So let's start with the cluster."),
    ])
    store.finalize("completed")
    return store.dir


def test_editor_round_trip_and_original_untouched(tmp_path):
    folder = make_session(tmp_path)
    original = (folder / "transcript.txt").read_text()
    t = editor.load(folder)
    assert t.source == "original" and t.text.splitlines()[1] == "[00:01:05] So let's start with the cluster."
    text, n = editor.replace_all(t.text, "كوبرنيتس", "Kubernetes")
    assert n == 1
    text = text.replace("cluster.", "cluster, step by step.") + "\nthis continues the line above"
    editor.save_edits(folder, text)
    assert (folder / "transcript.txt").read_text() == original  # generated transcript unchanged
    edited = json.loads((folder / "transcript_edited.json").read_text())["segments"]
    assert [s["start"] for s in edited] == [1.0, 65.0]
    assert edited[0]["text"] == "النهارده هنتكلم عن Kubernetes."
    assert edited[1]["text"] == "So let's start with the cluster, step by step.\nthis continues the line above"  # newline kept
    assert editor.load(folder).source == "edited"
    assert editor.load_original(folder).text == t.text


def test_editor_delete_lines(tmp_path):
    folder = make_session(tmp_path)
    text = editor.load(folder).text.splitlines()[1]  # delete the Arabic line
    editor.save_edits(folder, text)
    assert (folder / "transcript_edited.txt").read_text() == "So let's start with the cluster.\n"


def test_replace_original_needs_confirmation_and_keeps_backup(tmp_path):
    folder = make_session(tmp_path)
    original = (folder / "transcript.txt").read_text()
    with pytest.raises(editor.OverwriteConfirmationRequired):
        editor.replace_original(folder, "[00:00:01] edited")
    assert (folder / "transcript.txt").read_text() == original
    editor.replace_original(folder, "[00:00:01] edited", confirmed=True)
    assert (folder / "transcript.txt").read_text() == "edited\n"
    assert (folder / "original" / "transcript.txt").read_text() == original
    editor.replace_original(folder, "[00:00:01] edited twice", confirmed=True)
    assert (folder / "original" / "transcript.txt").read_text() == original  # first version survives


def test_replace_all_whole_words_and_timestamps_safe():
    text = "[00:00:05] Docker and docker-compose, not Dockerfile\n[00:00:10] port 00"
    new, n = editor.replace_all(text, "docker", "Docker")
    assert n == 2 and new.startswith("[00:00:05] Docker and Docker-compose, not Dockerfile")
    new, n = editor.replace_all(text, "00", "XX")
    assert n == 1 and new.endswith("[00:00:10] port XX")  # timestamps are never rewritten
    assert editor.replace_all(text, "  ", "x") == (text, 0)


def test_parse_text_edge_cases():
    segs = editor.parse_text("untimed first line\n\n[1:02:03] later\n[00:05]   short form\n[00:00:09]")
    assert [(s["start"], s["text"]) for s in segs] == [(0.0, "untimed first line"), (3723.0, "later"), (5.0, "short form")]


# ------------------------------------------------------------------ rendering


def test_transcript_html_bidi_and_escaping():
    segs = [SimpleNamespace(start=3, text="النهارده هنتكلم عن Kubernetes", flags=()),
            SimpleNamespace(start=9, text="<script>alert(1)</script> and كلمة", flags=("low_confidence",))]
    html = render.transcript_html(segs)
    assert 'class="tx" dir="rtl">النهارده' in html and html.count('class="ts" dir="ltr"') == 2  # per-line
    assert render.text_direction("Docker images بتتخزن في الـ registry، و kubectl apply بيعمل deploy.") == "rtl"
    assert render.text_direction("So the kubelet talks to the API server, يعني") == "ltr"
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert 'class="seg low"' in html and "00:00:09" in html
    assert "appear here" in render.transcript_html(())
    assert render.plain_transcript(segs).splitlines()[0] == "[00:00:03] النهارده هنتكلم عن Kubernetes"


def test_processing_html_states():
    from local_transcription_studio.app.controller import LiveSnapshot

    base = dict(transcription="ready", recording_s=40, levels={"system": (-20.0, -6.0)}, devices={}, mode=None,
                chunks_created=3, chunks_processed=2, chunks_failed=0, backlog_chunks=0, backlog_s=0.0, lag_s=12.0,
                language="ar", real_time_factor=0.3, errors=(), warnings=(), session_dir=None, segments=(),
                segments_version=0, model="small", chunk_s=15)
    rec = render.processing_html(LiveSnapshot(state="recording", **base))
    assert "Arabic" in rec and "2/3</b>" in rec and "Listening" in rec and "12 s" in rec
    busy = render.processing_html(LiveSnapshot(state="recording", **dict(base, backlog_chunks=2, backlog_s=30)))
    assert "2 part(s) waiting" in busy
    down = render.processing_html(LiveSnapshot(state="recording", **dict(base, transcription="unavailable",
                                                                       errors=("model missing",))))
    assert "unavailable" in down and "model missing" in down and "Listening" not in down
    meter = render.levels_html(LiveSnapshot(state="recording", **base))
    assert "System audio" in meter and "width:67%" in meter
    assert "Paused" in render.levels_html(LiveSnapshot(state="paused", **base))


def test_chunk_ledger_reports_every_count_and_the_final_buffer():
    from local_transcription_studio.app.controller import LiveSnapshot

    base = dict(transcription="ready", recording_s=635, levels={}, devices={}, mode=None,
                chunks_created=32, chunks_processed=32, chunks_failed=0, backlog_chunks=0, backlog_s=0.0, lag_s=0.0,
                language="ar", real_time_factor=0.3, errors=(), warnings=(), session_dir=None, segments=(),
                segments_version=0, model="large-v3-turbo", chunk_s=15)
    done = render.processing_html(LiveSnapshot(state="completed", outcome="completed", final_buffer="processed",
                                               **base))
    for text in ("Audio duration", "00:10:35", "Captured chunks", "<b>32</b>", "32/32</b>", "Still processing",
                 "Failed chunks", "processed ✓", ">Completed<", "does not guarantee"):
        assert text in done, text
    busy = render.processing_html(LiveSnapshot(state="finishing", final_buffer="processing", chunks_in_progress=3,
                                               **dict(base, chunks_processed=29)))
    assert "29/32</b>" in busy and "<b>3</b>" in busy and "being transcribed" in busy and "Finishing" in busy
    bad = render.processing_html(LiveSnapshot(state="completed", outcome="completed_with_errors", final_buffer="processed",
                                              sound_without_text=((83.0, 86.5),), removed_segments=2,
                                              **dict(base, chunks_failed=1)))
    assert "31/32</b>" in bad and "Completed with errors" in bad and "00:01:23" in bad and "removed.jsonl" in bad
    assert "(their audio is saved)" in bad


def test_editor_marks_arabic_lines_rtl_without_saving_the_marks(tmp_path):
    store = SessionStore.create(tmp_path / "s", {})
    store.append_segments(0, [seg(0, 3, "Docker images بتتخزن في الـ registry"), seg(4, 6, "Back to English.")])
    store.finalize("completed")
    text = editor.load(store.dir).text
    assert text.splitlines()[0] == "[00:00:00] \u200fDocker images بتتخزن في الـ registry"
    assert "\u200f" not in text.splitlines()[1]
    editor.save_edits(store.dir, text)
    saved = (store.dir / "transcript_edited.txt").read_text()
    assert "\u200f" not in saved and saved.startswith("Docker images بتتخزن")
    assert editor.replace_all(text, "Docker", "Podman")[1] == 1  # still finds the word after the mark


def test_shutdown_saves_running_recording(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 3, 10)
    ctl.pause()
    ctl.shutdown()  # the app is closing
    snap = ctl.snapshot()
    assert snap.state == "completed" and (snap.session_dir / "transcript.txt").exists()


# ------------------------------------------------------------------ session database through the controller


def test_recording_is_catalogued_from_start_to_finish(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path, speed=20)
    ctl.start()
    sid = ctl.snapshot().session_dir
    row = ctl.db.find_by_folder(sid)
    assert row.status == "recording" and row.recording_mode == "system_only" and row.model == "small"
    assert row.audio_source and row.language == "auto" and row.audio_path.endswith("system.wav")
    assert wait_for(lambda: ctl.db.get(row.id).segments > 0, 10)  # autosaved while recording
    ctl.pause()
    assert wait_for(lambda: ctl.db.get(row.id).status == "paused", 5)
    ctl.resume()
    ctl.stop()
    ctl.wait(30)
    assert wait_for(lambda: ctl.db.get(row.id).status == "completed", 5)
    done = ctl.db.get(row.id)
    assert done.ended_at and done.duration_s > 0 and done.transcript_path.endswith("transcript.txt")
    assert done.segments == len(ctl.snapshot().segments)
    meta = json.loads((sid / "session.json").read_text())
    assert meta["mode"] == "system_only" and meta["devices"]["system"]


def test_discarded_recording_leaves_no_row(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 2, 10)
    ctl.cancel(discard=True, confirmed=True)
    assert ctl.db.count() == 0


def test_crash_recovery_restores_row_and_transcript(pw_manager, tmp_path):
    db = SessionDatabase(tmp_path / "s.db")
    store = SessionStore.create(tmp_path / "out", {"model": "small"})
    store.append_segments(0, [seg(0, 4, "النهارده هنتكلم عن Docker"), seg(5, 8, "and Kubernetes.")])
    store.record_chunk(0, 0, 8, "done", segments=2)
    store.close()  # the app died while recording; the row still says "recording"
    db.add(folder=store.dir, id=store.meta["id"], started_at=store.meta["created_at"], status="recording")
    ctl = controller(pw_manager, tmp_path, database=db)
    row = ctl.db.get(store.meta["id"])
    assert row.status == "interrupted" and row.segments == 2 and row.transcript_path.endswith("transcript.txt")
    assert "Docker" in (store.dir / "transcript.txt").read_text()  # processed text was preserved
    assert len(ctl.recovered) == 1


def test_existing_folders_are_imported_on_start(pw_manager, tmp_path):
    old = SessionStore.create(tmp_path / "out", {})
    old.finalize("completed", stats={"recording_s": 30})
    ctl = controller(pw_manager, tmp_path)
    assert ctl.library.count() == 1 and ctl.history()[0].folder == old.dir.resolve()


def test_transcripts_only_retention_after_recording(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path, speed=20, retention="transcripts_only")
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 4, 10)
    ctl.stop()
    snap = ctl.wait(30)
    assert wait_for(lambda: ctl.snapshot().notes, 5)
    assert not (snap.session_dir / "system.wav").exists() and (snap.session_dir / "transcript.txt").exists()
    assert "deleted as set in Settings" in ctl.snapshot().notes[0]
    assert ctl.history()[0].audio_kept is False


def test_retention_setting_needs_confirmation(pw_manager, tmp_path):
    from local_transcription_studio.storage import ConfirmationNeeded

    ctl = controller(pw_manager, tmp_path)
    with pytest.raises(ConfirmationNeeded, match="Existing recordings are not changed"):
        ctl.set_retention("transcripts_only")
    assert ctl.app.retention == "keep_audio"
    ctl.set_retention("delete_after_export", confirmed=True)
    assert ctl.app.retention == "delete_after_export"
    assert "Keep audio" in ctl.set_retention("keep_audio")  # keeping never needs a question
    with pytest.raises(SettingsError):
        ctl.set_retention("shred")


def test_history_actions_through_controller(pw_manager, tmp_path, monkeypatch):
    from local_transcription_studio.storage import ConfirmationNeeded
    from local_transcription_studio.storage import manager as mgr

    ctl = controller(pw_manager, tmp_path, speed=20, retention="delete_after_export")
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 4, 10)
    sid = ctl.db.find_by_folder(ctl.snapshot().session_dir).id
    assert ctl.rename_session(sid, "Live lecture").title == "Live lecture"  # while recording
    with pytest.raises(StudioError, match="still recording"):
        ctl.delete_session(sid, confirmed=True)
    ctl.stop()
    snap = ctl.wait(30)
    assert json.loads((snap.session_dir / "session.json").read_text())["title"] == "Live lecture"
    assert [s.title for s in ctl.history("live")] == ["Live lecture"] and ctl.history("nothing") == []
    path, msg = ctl.export_session(sid, "txt")
    assert path.parent == tmp_path / "exports" and re.fullmatch(r"live_lecture_\d{4}-\d{2}-\d{2}\.txt", path.name) and path.read_text().strip()
    assert "audio" in msg and not (snap.session_dir / "system.wav").exists()  # delete-after-export setting
    assert ctl.delete_audio(sid) == "This session has no audio to delete."
    monkeypatch.setattr(mgr, "_to_trash", lambda p: None)
    with pytest.raises(ConfirmationNeeded):
        ctl.delete_session(sid)
    ctl.delete_session(sid, confirmed=True)
    assert ctl.library.count() == 0 and not snap.session_dir.exists() and path.exists()  # export kept


def test_edits_update_the_catalogue(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    store = SessionStore.create(tmp_path / "out", {})
    store.append_segments(0, [seg(0, 3, "first")])
    store.finalize("completed")
    ctl._import_folders()
    ctl.save_edits(store.dir, "[00:00:00] first, edited")
    assert ctl.session_for_folder(store.dir).record.transcript_path.endswith("transcript_edited.txt")
    assert ctl.session_for_folder(store.dir).edited


def test_database_failure_never_stops_a_recording(pw_manager, tmp_path, monkeypatch):
    from local_transcription_studio.storage import DatabaseError

    ctl = controller(pw_manager, tmp_path, speed=20)

    def broken(*a, **k):
        raise DatabaseError("disk I/O error")

    monkeypatch.setattr(ctl.db, "update", broken)
    monkeypatch.setattr(ctl.db, "sync_folder", broken)
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().segments, 10)
    ctl.stop()
    snap = ctl.wait(30)
    assert snap.state == "completed" and (snap.session_dir / "transcript.txt").read_text().strip()
    assert any("Your files are safe" in n for n in snap.notes)
    monkeypatch.undo()
    ctl._import_folders()  # next start: the row is brought up to date from the folder
    assert ctl.db.find_by_folder(snap.session_dir) is not None


def test_storage_usage_and_cleanup(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    store = SessionStore.create(tmp_path / "out", {})
    (store.dir / "spill").mkdir()
    (store.dir / "spill" / "chunk_000000.npy").write_bytes(b"x" * 100)
    store.finalize("completed")
    ctl._import_folders()
    u = ctl.storage_usage()
    assert u.sessions == 1 and u.temp_files == 1
    assert ctl.cleanup_temp().startswith("Removed 1 temporary file")
    assert ctl.cleanup_temp() == "There were no temporary files to remove."


def test_quick_start_uses_the_device_chosen_last_time(pw_manager, tmp_path):
    """Phase 8 bug: the Dashboard's Quick Start recorded from the default output, although the
    Record screen showed (and Settings had saved) another device."""
    probe = controller(pw_manager, tmp_path)
    default = probe.default_system_id()
    chosen = next(d for d in probe.system_devices() if d.id != default and "@default" not in d.id)
    ctl = controller(pw_manager, tmp_path, speed=20, system_device_id=chosen.id)
    snap = ctl.start()  # no device given, as Quick Start does
    assert snap.devices["system"] == chosen.label
    ctl.cancel(discard=True, confirmed=True)


def test_quick_start_falls_back_when_the_chosen_device_is_unplugged(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path, speed=20, system_device_id="pipewire:monitor:usb-headset-that-is-unplugged")
    snap = ctl.start()
    assert snap.state == "recording" and snap.devices["system"]  # still records (default output)
    assert any("not connected" in n for n in snap.notes)
    assert ctl.app.system_device_id == "pipewire:monitor:usb-headset-that-is-unplugged"  # choice kept
    ctl.cancel(discard=True, confirmed=True)
