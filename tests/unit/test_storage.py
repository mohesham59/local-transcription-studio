"""Session database (SQLite) and session file management."""

from __future__ import annotations

import json
import sqlite3
import threading
import wave
from pathlib import Path

import pytest
from pipeline_fakes import seg

from local_transcription_studio.pipeline import SessionStore
from local_transcription_studio.storage import (
    DELETE_AFTER_EXPORT, KEEP_AUDIO, SCHEMA_VERSION, TRANSCRIPTS_ONLY, ConfirmationNeeded, DatabaseError,
    SessionDatabase, SessionNotFound, StorageService,
)
from local_transcription_studio.storage import db as dbmod
from local_transcription_studio.storage import manager as mgr
from local_transcription_studio.errors import StudioError

T0 = "2026-12-20T09:30:00+00:00"


@pytest.fixture
def db(tmp_path):
    d = SessionDatabase(tmp_path / "db" / "sessions.db")
    yield d
    d.close()


def folder(tmp_path, name="f"):
    p = tmp_path / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_wav(path: Path, seconds: float = 1.0) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))


def make_session(root: Path, *, status="completed", texts=("النهارده هنتكلم عن Docker", "So we start."),
                 audio=True, failed=0, title=None) -> SessionStore:
    store = SessionStore.create(root, {"model": "small", "language": "auto"})
    if title:
        store.save_meta(title=title)
    store.save_meta(mode="system_only", devices={"system": "Built-in Audio (monitor)"})
    store.append_segments(0, [seg(i * 5.0, i * 5.0 + 4, t) for i, t in enumerate(texts)])
    if audio:
        write_wav(store.dir / "system.wav", 2)
    n = len(texts)
    store.finalize(status, stats={"recording_s": 10.0, "chunks": n, "processed": n - failed, "failed": failed,
                                  "silent": 0})
    return store


# ====================================================================== database: initialisation


def test_new_database_is_initialised(db):
    assert db.schema_version == SCHEMA_VERSION == 2
    with db._lock:
        cols = [r[1] for r in db._conn.execute("PRAGMA table_info(sessions)")]
        mode = db._conn.execute("PRAGMA journal_mode").fetchone()[0]
    for c in ("id", "title", "recording_date", "started_at", "ended_at", "duration_s", "audio_source", "model",
              "language", "status", "transcript_path", "audio_path", "exported_at"):
        assert c in cols
    assert mode == "wal" and db.count() == 0 and db.list() == []


def test_add_and_get_with_defaults(db, tmp_path):
    r = db.add(folder=folder(tmp_path), started_at=T0, model="small", language="ar", audio_source="Speakers",
               recording_mode="system_only")
    assert len(r.id) == 32 and r.status == "recording" and r.segments == 0 and r.duration_s == 0
    assert r.title.startswith("Recording 2026-12-20") and r.recording_date == "2026-12-20"
    assert r.folder == str(folder(tmp_path).resolve()) and db.get(r.id) == r
    assert db.find_by_folder(folder(tmp_path)) == r and db.find_by_folder(tmp_path / "other") is None


def test_session_ids_are_unique(db, tmp_path):
    ids = {dbmod.new_session_id() for _ in range(10000)}
    assert len(ids) == 10000
    r = db.add(folder=folder(tmp_path, "a"), started_at=T0)
    with pytest.raises(DatabaseError):
        db.add(folder=folder(tmp_path, "b"), started_at=T0, id=r.id)  # same id refused
    with pytest.raises(DatabaseError):
        db.add(folder=folder(tmp_path, "a"), started_at=T0)  # same folder refused
    assert db.count() == 1  # the failed inserts left nothing behind


def test_add_rejects_unknown_fields_and_statuses(db, tmp_path):
    with pytest.raises(ValueError):
        db.add(folder=folder(tmp_path), started_at=T0, colour="red")
    with pytest.raises(ValueError):
        db.add(folder=folder(tmp_path), started_at=T0, status="exploded")
    assert db.count() == 0


# ====================================================================== database: changes


def test_update_and_errors(db, tmp_path):
    r = db.add(folder=folder(tmp_path), started_at=T0)
    u = db.update(r.id, status="completed", duration_s=61.5, segments=12, ended_at="2026-12-20T09:31:01+00:00",
                  transcript_path="/x/transcript.txt")
    assert (u.status, u.duration_s, u.segments) == ("completed", 61.5, 12) and u.updated_at >= r.updated_at
    assert u.ended.minute == 31
    assert db.update(r.id) == u  # nothing to change
    with pytest.raises(ValueError):
        db.update(r.id, id="other")  # the id can never change
    with pytest.raises(ValueError):
        db.update(r.id, status="??")
    with pytest.raises(SessionNotFound):
        db.update("missing", status="completed")
    with pytest.raises(DatabaseError):
        db.update(r.id, duration_s=-1)  # CHECK constraint, rolled back
    assert db.get(r.id).duration_s == 61.5


def test_rename(db, tmp_path):
    r = db.add(folder=folder(tmp_path), started_at=T0)
    assert db.rename(r.id, "  Kubernetes   lecture \n 3 ").title == "Kubernetes lecture 3"
    assert db.rename(r.id, "محاضرة Docker").title == "محاضرة Docker"
    for bad in ("", "   ", "x" * 201):
        with pytest.raises(DatabaseError):
            db.rename(r.id, bad)
    assert db.get(r.id).title == "محاضرة Docker"
    with pytest.raises(SessionNotFound):
        db.rename("missing", "x")


def test_delete(db, tmp_path):
    r = db.add(folder=folder(tmp_path), started_at=T0)
    db.delete(r.id)
    assert db.count() == 0
    with pytest.raises(SessionNotFound):
        db.get(r.id)
    with pytest.raises(SessionNotFound):
        db.delete(r.id)


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "s.db"
    a = SessionDatabase(path)
    r = a.add(folder=folder(tmp_path), started_at=T0, title="Lecture 1")
    a.close()
    b = SessionDatabase(path)
    assert b.get(r.id).title == "Lecture 1" and b.schema_version == SCHEMA_VERSION
    b.close()


def test_failed_transaction_changes_nothing(db, tmp_path):
    r = db.add(folder=folder(tmp_path), started_at=T0, title="Before")
    with pytest.raises(RuntimeError):
        with db._tx() as c:
            c.execute("UPDATE sessions SET title = 'During' WHERE id = ?", (r.id,))
            raise RuntimeError("crash in the middle")
    assert db.get(r.id).title == "Before"
    db.rename(r.id, "After")  # the connection is still usable
    assert db.get(r.id).title == "After"


def test_concurrent_writers(db, tmp_path):
    errors = []

    def work(n):
        try:
            for i in range(20):
                r = db.add(folder=folder(tmp_path, f"t{n}-{i}"), started_at=T0)
                db.update(r.id, segments=i)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and db.count() == 100


# ====================================================================== database: queries


@pytest.fixture
def filled(db, tmp_path):
    rows = [
        ("Kubernetes lecture", "2026-12-01T10:00:00+00:00", 3600),
        ("Docker basics", "2026-12-03T10:00:00+00:00", 600),
        ("محاضرة الشبكات", "2026-12-02T10:00:00+00:00", 1800),
        ("100% CPU_debug", "2026-11-30T10:00:00+00:00", 60),
        ("kubectl cheatsheet", "2026-12-04T10:00:00+00:00", 120),
    ]
    for i, (title, started, dur) in enumerate(rows):
        db.add(folder=folder(tmp_path, f"s{i}"), started_at=started, title=title, duration_s=dur)
    return db


def titles(rows):
    return [r.title for r in rows]


def test_search_by_title(filled):
    assert titles(filled.list(search="kube")) == ["kubectl cheatsheet", "Kubernetes lecture"]  # case-insensitive
    assert titles(filled.list(search="الشبكات")) == ["محاضرة الشبكات"]
    assert titles(filled.list(search="100%")) == ["100% CPU_debug"]  # % and _ are literal, not wildcards
    assert filled.list(search="%") != filled.list() and titles(filled.list(search="_")) == ["100% CPU_debug"]
    assert filled.list(search="nothing like this") == [] and len(filled.list(search="  ")) == 5
    assert filled.count("kube") == 2 and filled.count() == 5


def test_sort_and_paging(filled):
    assert titles(filled.list(sort="newest"))[:2] == ["kubectl cheatsheet", "Docker basics"]
    assert titles(filled.list(sort="oldest"))[0] == "100% CPU_debug"
    assert titles(filled.list(sort="title"))[:3] == ["100% CPU_debug", "Docker basics", "kubectl cheatsheet"]
    assert titles(filled.list(sort="longest"))[0] == "Kubernetes lecture"
    assert titles(filled.list(limit=2, offset=1)) == ["Docker basics", "محاضرة الشبكات"]
    with pytest.raises(ValueError):
        filled.list(sort="random; DROP TABLE sessions")
    assert filled.total_duration() == 3600 + 600 + 1800 + 60 + 120


# ====================================================================== database: migrations


def make_v1(path: Path, folder_path: Path) -> None:
    conn = sqlite3.connect(path)
    for stmt in dbmod._statements(dbmod.MIGRATIONS[0]):
        conn.execute(stmt)
    conn.execute("INSERT INTO sessions (id, title, recording_date, started_at, status, folder, created_at, "
                 "updated_at) VALUES ('old1', 'Old lecture', '2026-01-01', '2026-01-01T10:00:00+00:00', "
                 "'completed', ?, 'x', 'x')", (str(folder_path),))
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()


def test_migration_from_v1_keeps_data_and_backs_up(tmp_path):
    path = tmp_path / "sessions.db"
    make_v1(path, folder(tmp_path))
    d = SessionDatabase(path)
    assert d.schema_version == 2 and d.get("old1").title == "Old lecture" and d.get("old1").exported_at is None
    assert (tmp_path / "sessions.db.v1.bak").exists()
    d.update("old1", exported_at="2026-12-20T00:00:00+00:00")  # new column works
    d.close()


def test_failed_migration_is_rolled_back(tmp_path, monkeypatch):
    path = tmp_path / "sessions.db"
    make_v1(path, folder(tmp_path))
    monkeypatch.setattr(dbmod, "MIGRATIONS", [dbmod.MIGRATIONS[0], "ALTER TABLE sessions ADD COLUMN a TEXT;"
                                              "ALTER TABLE nope ADD COLUMN b TEXT"])
    monkeypatch.setattr(dbmod, "SCHEMA_VERSION", 2)
    with pytest.raises(DatabaseError):
        SessionDatabase(path)
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert "a" not in [r[1] for r in conn.execute("PRAGMA table_info(sessions)")]  # first statement undone too
    assert conn.execute("SELECT title FROM sessions").fetchone()[0] == "Old lecture"
    conn.close()


def test_database_from_a_newer_app_is_refused_untouched(tmp_path):
    path = tmp_path / "sessions.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE future (x)")
    conn.execute("PRAGMA user_version = 99")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    with pytest.raises(DatabaseError, match="newer version"):
        SessionDatabase(path)
    assert path.read_bytes() == before


def test_damaged_database_is_set_aside_and_recreated(tmp_path):
    path = tmp_path / "sessions.db"
    path.write_bytes(b"this is not a database" * 100)
    d = SessionDatabase(path)
    assert d.recovered_from is not None and d.recovered_from.exists()
    assert d.recovered_from.read_bytes().startswith(b"this is not")
    assert d.schema_version == SCHEMA_VERSION and d.count() == 0
    d.close()


# ====================================================================== database <-> folders


def test_sync_folder_reads_session_json(db, tmp_path):
    store = make_session(tmp_path / "sessions", title="Networking 101")
    r = db.sync_folder(store.dir)
    assert r.id == store.meta["id"] and r.title == "Networking 101" and r.status == "completed"
    assert r.duration_s == 10.0 and r.segments == 2 and r.model == "small" and r.language == "auto"
    assert r.recording_mode == "system_only" and r.audio_source == "Built-in Audio (monitor)"
    assert r.transcript_path.endswith("transcript.txt") and r.audio_path.endswith("system.wav")
    assert r.ended_at is not None
    (store.dir / "transcript_edited.txt").write_text("x")
    assert db.sync_folder(store.dir).transcript_path.endswith("transcript_edited.txt")  # edits win


def test_sync_keeps_a_database_only_title(db, tmp_path):
    store = make_session(tmp_path / "sessions")
    r = db.sync_folder(store.dir)
    db.rename(r.id, "Renamed")
    assert db.sync_folder(store.dir).title == "Renamed"


def test_sync_never_overwrites_another_session_with_the_same_id(db, tmp_path):
    a = make_session(tmp_path / "sessions")
    db.sync_folder(a.dir)
    copy = tmp_path / "copy"
    import shutil
    shutil.copytree(a.dir, copy)  # e.g. the user copied a folder
    r = db.sync_folder(copy)
    assert r.id != a.meta["id"] and db.count() == 2


def test_sync_and_rebuild_ignore_broken_folders(db, tmp_path):
    root = tmp_path / "sessions"
    good = make_session(root)
    bad = root / "broken"
    bad.mkdir()
    (bad / "session.json").write_text("{not json")
    (root / "not-a-session").mkdir()
    assert db.sync_folder(bad) is None
    assert db.rebuild([root, tmp_path / "missing"]) == 1
    assert db.rebuild([root]) == 0  # already known
    assert db.find_by_folder(good.dir) is not None


def test_prune_missing_forgets_rows_only(db, tmp_path):
    root = tmp_path / "sessions"
    a, b = make_session(root), make_session(root)
    db.rebuild([root])
    import shutil
    shutil.rmtree(a.dir)
    assert db.prune_missing() == 1 and db.count() == 1 and b.dir.exists()


# ====================================================================== storage: export


@pytest.fixture
def svc(db, tmp_path):
    return StorageService(db, models_dir=tmp_path / "models")


def synced(db, store):
    return db.sync_folder(store.dir)


def test_export_formats(svc, db, tmp_path):
    r = synced(db, make_session(tmp_path / "sessions", title="Docker: intro / part 1"))
    out = tmp_path / "exports"
    txt = svc.export(r.id, "txt", out)
    day = r.started.date().isoformat()
    assert txt.name == f"docker_intro_part_1_{day}.txt"  # safe name: lower case, underscores, date
    assert txt.read_text() == "النهارده هنتكلم عن Docker\nSo we start.\n"
    stamped = svc.export(r.id, "txt_timestamps", out).read_text()
    assert stamped.splitlines()[1] == "[00:00:05] So we start." and "\u200f" not in stamped
    data = json.loads(svc.export(r.id, "json", out).read_text())
    assert data["title"] == "Docker: intro / part 1" and len(data["segments"]) == 2
    assert db.get(r.id).exported_at is not None
    with pytest.raises(StudioError):
        svc.export(r.id, "docx", out)


def test_export_uses_edits_and_never_overwrites(svc, db, tmp_path):
    from local_transcription_studio.app import editor

    store = make_session(tmp_path / "sessions")
    r = synced(db, store)
    editor.save_edits(store.dir, "[00:00:00] النهارده هنتكلم عن Kubernetes")
    out = tmp_path / "exports"
    first = svc.export(r.id, "txt", out)
    second = svc.export(r.id, "txt", out)
    assert first != second and second.name.endswith("_2.txt") and first.exists()
    assert first.read_text() == "النهارده هنتكلم عن Kubernetes\n"
    assert (store.dir / "transcript.txt").read_text().startswith("النهارده هنتكلم عن Docker")  # original intact


# ====================================================================== storage: deleting audio


def test_delete_audio_asks_and_removes_only_our_recordings(svc, db, tmp_path):
    store = make_session(tmp_path / "sessions")
    write_wav(store.dir / "microphone.wav")
    media = tmp_path / "Videos" / "lecture.wav"  # the file the user was playing elsewhere
    media.parent.mkdir()
    write_wav(media)
    (store.dir / "notes.wav").write_bytes(b"user file")  # not one of our names
    r = synced(db, store)
    with pytest.raises(ConfirmationNeeded, match="Delete the audio"):
        svc.delete_audio(r.id)
    assert (store.dir / "system.wav").exists()
    freed = svc.delete_audio(r.id, confirmed=True)
    assert freed > 0 and not (store.dir / "system.wav").exists() and not (store.dir / "microphone.wav").exists()
    assert (store.dir / "notes.wav").exists() and media.exists()
    assert (store.dir / "transcript.txt").exists() and db.get(r.id).audio_path is None
    assert json.loads((store.dir / "session.json").read_text())["audio_deleted_at"]
    assert svc.delete_audio(r.id) == 0  # nothing left: no question needed


def test_symlinked_audio_is_never_followed(svc, db, tmp_path):
    store = make_session(tmp_path / "sessions", audio=False)
    media = tmp_path / "Music" / "song.wav"
    media.parent.mkdir()
    write_wav(media)
    (store.dir / "system.wav").symlink_to(media)
    r = synced(db, store)
    svc.delete_audio(r.id, confirmed=True)
    assert media.exists()


def test_only_real_session_folders_are_touched(svc, db, tmp_path):
    other = folder(tmp_path, "Documents")
    write_wav(other / "system.wav")
    r = db.add(folder=other, started_at=T0, audio_path=str(other / "system.wav"))  # row pointing elsewhere
    with pytest.raises(StudioError, match="does not look like a session folder"):
        svc.delete_audio(r.id, confirmed=True)
    store = make_session(tmp_path / "sessions")
    r2 = db.add(folder=store.dir, started_at=T0)  # folder of a different session id
    with pytest.raises(StudioError, match="different session"):
        svc.delete_session(r2.id, confirmed=True)
    assert (other / "system.wav").exists() and store.dir.exists()


def test_the_recording_session_is_never_touched(db, tmp_path):
    store = make_session(tmp_path / "sessions")
    r = synced(db, store)
    svc = StorageService(db, active_dir=lambda: store.dir)
    for action in (lambda: svc.delete_audio(r.id, confirmed=True), lambda: svc.delete_session(r.id, confirmed=True),
                   lambda: svc.export(r.id, "txt", tmp_path / "e")):
        with pytest.raises(StudioError, match="still recording"):
            action()
    assert (store.dir / "system.wav").exists()
    assert svc.temp_files([tmp_path / "sessions"]) == []  # its spill files are in use


# ====================================================================== storage: deleting sessions


def test_delete_session_goes_to_trash(svc, db, tmp_path, monkeypatch):
    store = make_session(tmp_path / "sessions", title="Old lecture")
    r = synced(db, store)
    trash = tmp_path / "Trash"
    trash.mkdir()

    def fake_trash(path):
        path.rename(trash / path.name)
        return "moved to the Trash"

    monkeypatch.setattr(mgr, "_to_trash", fake_trash)
    with pytest.raises(ConfirmationNeeded, match="Old lecture"):
        svc.delete_session(r.id)
    assert store.dir.exists() and db.count() == 1
    assert svc.delete_session(r.id, confirmed=True) == "'Old lecture' was moved to the Trash."
    assert not store.dir.exists() and (trash / store.dir.name / "transcript.txt").exists() and db.count() == 0


def test_delete_session_without_trash_and_missing_folder(svc, db, tmp_path, monkeypatch):
    monkeypatch.setattr(mgr, "_to_trash", lambda p: None)
    a, b = make_session(tmp_path / "sessions"), make_session(tmp_path / "sessions")
    ra, rb = synced(db, a), synced(db, b)
    assert "deleted permanently" in svc.delete_session(ra.id, confirmed=True) and not a.dir.exists()
    import shutil
    shutil.rmtree(b.dir)  # removed outside the app: forgetting it needs no confirmation
    assert "already gone" in svc.delete_session(rb.id) and db.count() == 0


# ====================================================================== storage: retention


def test_retention_policies(svc, db, tmp_path):
    root = tmp_path / "sessions"
    keep = synced(db, make_session(root))
    assert svc.apply_retention(keep.id, KEEP_AUDIO, event="completed") is None
    assert svc.apply_retention(keep.id, DELETE_AFTER_EXPORT, event="completed") is None  # not exported yet
    assert db.get(keep.id).audio_path

    only = synced(db, make_session(root))
    note = svc.apply_retention(only.id, TRANSCRIPTS_ONLY, event="completed")
    assert "deleted" in note and db.get(only.id).audio_path is None

    exported = synced(db, make_session(root))
    assert "deleted" in svc.apply_retention(exported.id, DELETE_AFTER_EXPORT, event="exported")


def test_retention_keeps_audio_that_still_needs_transcribing(svc, db, tmp_path):
    root = tmp_path / "sessions"
    partial = synced(db, make_session(root, failed=1, status="completed"))
    note = svc.apply_retention(partial.id, TRANSCRIPTS_ONLY, event="completed")
    assert "kept" in note and (Path(partial.folder) / "system.wav").exists()
    for status in ("cancelled", "interrupted", "completed_with_errors"):
        r = synced(db, make_session(root, status=status))
        assert "kept" in svc.apply_retention(r.id, TRANSCRIPTS_ONLY, event="completed")
        assert (Path(r.folder) / "system.wav").exists()


# ====================================================================== storage: usage and cleanup


def test_usage_and_temp_cleanup(svc, db, tmp_path):
    root = tmp_path / "sessions"
    store = make_session(root)
    db.rebuild([root])
    (store.dir / "spill").mkdir()
    (store.dir / "spill" / "chunk_000001.npy").write_bytes(b"x" * 1000)
    (store.dir / "session.json.tmp").write_bytes(b"y" * 10)
    (store.dir / "session.log").write_text("log")
    models = tmp_path / "models" / "small"
    models.mkdir(parents=True)
    (models / "model.bin").write_bytes(b"m" * 5000)
    u = svc.usage([root])
    wav = (store.dir / "system.wav").stat().st_size
    assert u.sessions == 1 and u.audio_bytes == wav and u.temp_files == 2 and u.temp_bytes == 1010
    assert u.models_bytes == 5000 and u.transcript_bytes > 0 and u.other_bytes == 3 and u.database_bytes > 0
    assert u.total_bytes == (u.audio_bytes + u.transcript_bytes + u.temp_bytes + u.other_bytes
                             + u.database_bytes + u.models_bytes)
    assert svc.cleanup_temp([root]) == (2, 1010)
    assert not (store.dir / "spill").exists() and (store.dir / "system.wav").exists()
    assert (store.dir / "session.log").exists() and svc.usage([root]).temp_files == 0


def test_human_size():
    assert [mgr.human_size(n) for n in (0, 999, 2048, 5 * 1024 ** 2, 3 * 1024 ** 3)] == \
        ["0 B", "999 B", "2.0 KB", "5.0 MB", "3.0 GB"]


def test_rename_writes_session_json(svc, db, tmp_path):
    store = make_session(tmp_path / "sessions")
    r = synced(db, store)
    svc.rename(r.id, "Lecture 4")
    assert json.loads((store.dir / "session.json").read_text())["title"] == "Lecture 4"
    db.delete(r.id)
    assert db.sync_folder(store.dir).title == "Lecture 4"  # survives a rebuild of the database
    live = {"title": None}
    svc.rename(db.find_by_folder(store.dir).id, "Live title", live_meta=live)
    assert live["title"] == "Live title"
