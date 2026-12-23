"""The Gradio layer: every control is wired to real behaviour, and its handlers drive the controller."""

from __future__ import annotations

import gradio as gr
import pytest
from conftest import wait_for
from test_app_services import controller

from local_transcription_studio.ui import app as ui


@pytest.fixture
def built(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path, speed=20)
    demo = ui.build_app(ctl)
    yield ctl, demo
    if ctl.snapshot().active:
        ctl.cancel(discard=True, confirmed=True)


def handlers(demo):
    """button label -> list of (python fn or None, js) for its click events."""
    by_id = {b._id: b for b in demo.blocks.values()}
    out = {}
    for f in demo.fns.values():
        for block_id, event in f.targets:
            block = by_id.get(block_id)
            if isinstance(block, gr.Button) and event == "click":
                out.setdefault(block.value, []).append((f.fn, f.js))
    return out


def fn_named(demo, name):
    return next(f.fn for f in demo.fns.values() if f.fn is not None and f.fn.__name__ == name)


def test_no_decorative_buttons(built):
    _, demo = built
    buttons = [b for b in demo.blocks.values() if isinstance(b, gr.Button)]
    wired = handlers(demo)
    unwired = [b.value for b in buttons if b.value not in wired]
    assert not unwired, f"buttons without an action: {unwired}"
    for label, hs in wired.items():
        assert any(fn is not None or js for fn, js in hs), label  # does something, in Python or in the page


def test_tick_renders_every_output(built):
    ctl, demo = built
    tick = fn_named(demo, "tick")
    n_outputs = len(next(f for f in demo.fns.values() if f.fn is tick).outputs)
    out = tick({"v": -1, "state": None})
    assert len(out) == n_outputs and out[-1]["state"] == "idle"
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().segments, 10)
    out = tick(out[-1])
    assert len(out) == n_outputs and out[-1]["state"] == "recording"
    assert "seg" in out[3]  # transcript re-rendered with the new segments
    again = tick(out[-1])
    assert len(again) == n_outputs


def test_tick_skips_unchanged_transcript(built):
    _, demo = built
    tick = fn_named(demo, "tick")
    first = tick({"v": -1, "state": None})
    second = tick(first[-1])
    assert isinstance(first[3], str) and not isinstance(second[3], str)  # gr.skip(): keeps the scroll position


def test_start_pause_resume_stop_handlers(built):
    ctl, demo = built
    start = fn_named(demo, "start")
    system = ctl.default_system_id()
    start("system_only", system, None)
    assert ctl.snapshot().state == "recording"
    wired = handlers(demo)
    for label, state in (("❚❚ Pause", "paused"), ("▶ Resume", "recording")):
        (fn, _), = wired[label]
        fn()
        assert ctl.snapshot().state == state
    (fn, _), = wired["■ Stop & save"]
    fn()
    assert ctl.wait(30).state == "completed"


def test_quick_start_starts_and_switches_to_record_tab(built):
    ctl, demo = built
    fn_named(demo, "quick_start")()
    assert ctl.snapshot().state == "recording"
    switches = [f.js for f in demo.fns.values() if f.js and "[role=tab]" in f.js]
    assert any("'Record'" in js for js in switches) and any("'Edit'" in js for js in switches)


def test_cancel_dialog_flow(built):
    ctl, demo = built
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 2, 10)
    box, msg = fn_named(demo, "ask_cancel")()
    assert "Discard recording" in msg and "permanently deleted" in msg
    assert ctl.snapshot().state == "recording"  # opening the dialog changes nothing
    folder = ctl.snapshot().session_dir
    discard = next(fn for fn, _ in handlers(demo)["Discard recording"])
    discard()
    assert ctl.snapshot().state == "cancelled" and not folder.exists()


def test_errors_become_warnings_not_crashes(built, monkeypatch):
    ctl, demo = built
    warnings = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: warnings.append(msg))
    (fn, _), = handlers(demo)["❚❚ Pause"]
    fn()  # nothing is recording
    assert warnings and "No recording" in warnings[0]


def test_settings_handler_reports_validation(built, monkeypatch, tmp_path):
    ctl, demo = built
    warnings = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(gr, "Info", lambda msg, *a, **k: None)
    save = fn_named(demo, "save_settings")
    save("small", "auto", "auto", 15, "Kubernetes", "not/absolute", "")
    assert "full folder path" in warnings[-1]
    save("small", "auto", "auto", 15, "Kubernetes", "", "relative/exports")
    assert "full folder path" in warnings[-1]
    msg, *_ = save("small", "en", "auto", 12, "Kubernetes", "", str(tmp_path / "exports"))
    assert len(warnings) == 2, warnings
    assert msg.startswith("Settings saved") and ctl.app.chunk_s == 12
    assert ctl.app.exports_dir == tmp_path / "exports" and "Exports are saved in" in msg


def test_history_screen_handlers(built, monkeypatch, tmp_path):
    from local_transcription_studio.pipeline import SessionStore
    from local_transcription_studio.storage import manager as mgr
    from pipeline_fakes import seg

    ctl, demo = built
    infos, warnings = [], []
    monkeypatch.setattr(gr, "Info", lambda msg, *a, **k: infos.append(msg))
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(mgr, "_to_trash", lambda p: None)
    store = SessionStore.create(tmp_path / "out", {"model": "small"})
    store.append_segments(0, [seg(0, 3, "النهارده هنتكلم عن Docker")])
    (store.dir / "system.wav").write_bytes(b"RIFF" + b"\0" * 100)
    store.finalize("completed", stats={"recording_s": 3})
    ctl._import_folders()
    sid = ctl.history()[0].id

    html, count = fn_named(demo, "history_list")("", "newest", None)
    assert f'data-id="{sid}"' in html and count == "1 session"
    html, count = fn_named(demo, "history_list")("no such title", "newest", None)
    assert "No session title contains" in html and count == "0 of 1 sessions"

    out = fn_named(demo, "show_session")(sid, "", "newest")
    assert out[0] == sid and "selected" in out[1] and "Recorded" in out[5] and out[6].startswith("Recording ")

    details, title, *_ = fn_named(demo, "rename")(sid, "Docker lecture", "", "newest")
    assert title == "Docker lecture" and "Docker lecture" in details and ctl.session(sid).title == "Docker lecture"
    fn_named(demo, "rename")(sid, "   ", "", "newest")
    assert "cannot be empty" in warnings[-1]

    file_upd, msg, *_ = fn_named(demo, "export")(sid, "txt_timestamps", "", "newest")
    assert file_upd["visible"] and file_upd["value"].endswith("_timestamps.txt") and "docker_lecture_" in file_upd["value"]
    assert "Exported to" in msg

    ask_audio, ask_session = [f.fn for f in demo.fns.values() if f.fn is not None and f.fn.__name__ == "fn"
                              and f.fn.__qualname__.startswith("build_app.<locals>.ask_delete")]
    box, text, pending, *_ = ask_audio(sid, "", "newest")
    assert box["visible"] and "Delete the audio" in text and pending == "audio"
    assert (store.dir / "system.wav").exists()  # asking deletes nothing
    confirm = fn_named(demo, "confirm_delete")
    out = confirm("audio", sid, "", "newest")
    assert "Audio deleted" in out[1] and not (store.dir / "system.wav").exists() and ctl.session(sid).folder.exists()
    box, text, pending, *_ = ask_session(sid, "", "newest")
    assert pending == "session" and "Delete 'Docker lecture'" in text
    out = confirm("session", sid, "", "newest")
    assert out[2] is None and not store.dir.exists() and ctl.library.count() == 0


def test_retention_dialog(built, monkeypatch):
    ctl, demo = built
    monkeypatch.setattr(gr, "Info", lambda msg, *a, **k: None)
    box, text, msg, _ = fn_named(demo, "ask_retention")("transcripts_only")
    assert box["visible"] and "will be deleted" in text and ctl.app.retention == "keep_audio"
    box, msg, _ = fn_named(demo, "confirm_retention")("transcripts_only")
    assert not box["visible"] and ctl.app.retention == "transcripts_only"
    box, _, msg, _ = fn_named(demo, "ask_retention")("keep_audio")  # back to keeping: no question
    assert not box["visible"] and ctl.app.retention == "keep_audio"
