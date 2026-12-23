"""Transcript editor text integrity, export formats, file naming, drafts and the export workflow."""

from __future__ import annotations

import os
import stat
import time
from datetime import date
from pathlib import Path

import gradio as gr
import pytest
from conftest import wait_for
from pipeline_fakes import seg

from local_transcription_studio.app import editor
from local_transcription_studio.app import export as ex
from local_transcription_studio.errors import StudioError
from local_transcription_studio.pipeline import SessionStore

AR = "وزي ما كنا قلنا قبل كده إن الـ Pod هي أصغر Component في Kubernetes."
EN = "The container is running inside the Pod."
# diacritics, tatweel, Arabic comma/question mark, Arabic-Indic digits, ZWNJ, emoji: all must survive
TRICKY = "الـ Deployment بيعمل replicas ٣، صح؟ تَشْكِيل ‌ok 🚀"


def segs(*items):
    return [{"start": float(t), "end": float(t) + 1, "text": x} for t, x in items]


# ====================================================================== formats


def test_formats_match_the_specification():
    s = segs((5, AR), (12, EN))
    assert ex.plain_text(s) == f"{AR}\n{EN}\n"
    assert ex.timestamped_text(s) == f"[00:00:05] {AR}\n[00:00:12] {EN}\n"
    assert ex.render(s, ex.PLAIN) == ex.plain_text(s)
    assert ex.timestamped_text(segs((3725, "late"))) == "[01:02:05] late\n"
    assert ex.plain_text([]) == "" and ex.timestamped_text([]) == ""
    with pytest.raises(ex.ExportError):
        ex.render(s, "docx")


def test_text_is_exported_exactly_as_written():
    s = segs((0, TRICKY), (4, "  spaced  "))
    out = ex.plain_text(s)
    assert out == f"{TRICKY}\nspaced\n"  # no translation, no summarising, no letter normalisation
    assert out.encode("utf-8").decode("utf-8") == out
    assert "\u200c" in out  # zero-width non-joiner is part of the text, not a display mark
    marked = segs((0, "\u200f" + AR))  # the editor's display mark is never exported
    assert ex.plain_text(marked) == AR + "\n"


def test_newlines_inside_segments_are_kept():
    s = segs((0, "first line\nsecond line\n\nnew paragraph"), (9, "next"))
    assert ex.plain_text(s) == "first line\nsecond line\n\nnew paragraph\nnext\n"
    assert ex.timestamped_text(s) == "[00:00:00] first line\nsecond line\n\nnew paragraph\n[00:00:09] next\n"
    assert ex.plain_text(segs((0, "windows\r\nline"))) == "windows\nline\n"


# ====================================================================== editor text integrity


def test_editor_round_trip_keeps_every_character_and_line_break():
    text = (f"[00:00:05] \u200f{AR}\n[00:00:12] {EN}\nwith a second line\n\nand a paragraph\n"
            f"[00:00:20] {TRICKY}")
    parsed = editor.parse_text(text)
    assert [p["start"] for p in parsed] == [5.0, 12.0, 20.0]
    assert parsed[0]["text"] == AR
    assert parsed[1]["text"] == f"{EN}\nwith a second line\n\nand a paragraph"
    assert parsed[2]["text"] == TRICKY
    again = editor.parse_text(editor.to_text(parsed))  # load -> save -> load gives the same text
    assert [(p["start"], p["text"]) for p in again] == [(p["start"], p["text"]) for p in parsed]


def test_editor_marks_each_arabic_line_for_display_only():
    text = editor.to_text(segs((0, "Docker images بتتخزن في الـ registry\nkubectl get pods")))
    first, second = text.split("\n")
    assert first == "[00:00:00] \u200fDocker images بتتخزن في الـ registry" and second == "kubectl get pods"
    assert "\u200f" not in "".join(p["text"] for p in editor.parse_text(text))


def test_editor_edge_cases():
    assert editor.parse_text("") == []
    assert editor.parse_text("[00:00:03]\n[00:00:04] kept") == [{"start": 4.0, "text": "kept", "end": 4.0}]
    lead = editor.parse_text("no timestamp yet\n[00:00:02] then one")
    assert lead[0] == {"start": 0.0, "text": "no timestamp yet", "end": 2.0}
    assert editor.parse_text("[1:05] short form")[0]["start"] == 65.0
    assert editor.parse_text("[00:00:01] a\r\nb")[0]["text"] == "a\nb"


def test_saved_edit_files_are_utf8_with_newlines(tmp_path):
    store = SessionStore.create(tmp_path / "s", {})
    store.finalize("completed")
    editor.save_edits(store.dir, f"[00:00:05] {AR}\nsecond line\n[00:00:12] {EN}")
    raw = (store.dir / "transcript_edited.txt").read_bytes()
    assert raw == f"{AR}\nsecond line\n{EN}\n".encode("utf-8") and b"\r" not in raw
    assert not raw.startswith(b"\xef\xbb\xbf")  # no byte-order mark
    stamped = (store.dir / "transcript_edited_timestamps.txt").read_text(encoding="utf-8")
    assert stamped == f"[00:00:05] {AR}\nsecond line\n[00:00:12] {EN}\n"


# ====================================================================== file naming


def test_default_file_names():
    d = date(2026, 12, 22)
    assert ex.default_filename("Kubernetes Lecture", d) == "kubernetes_lecture_2026-12-22.txt"
    assert ex.default_filename("Kubernetes Lecture", d, ex.TIMESTAMPED) == "kubernetes_lecture_2026-12-22_timestamps.txt"
    assert ex.default_filename("Recording 2026-12-22 14:05", d) == "recording_2026-12-22.txt"  # no doubled date
    assert ex.default_filename("Pods & Nodes: part 2/3", d) == "pods_nodes_part_2_3_2026-12-22.txt"
    assert ex.default_filename("محاضرة Docker", d) == "محاضرة_docker_2026-12-22.txt"  # Arabic letters kept
    assert ex.default_filename("", None) == "transcript.txt"
    assert ex.default_filename("../../etc/passwd", d) == "etc_passwd_2026-12-22.txt"
    assert len(ex.default_filename("x" * 500, d)) < 130


def test_custom_file_names_are_made_safe():
    assert ex.safe_filename("my notes") == "my_notes.txt"
    assert ex.safe_filename("lecture.TXT") == "lecture.txt"
    assert ex.safe_filename("درس الشبكات") == "درس_الشبكات.txt"
    assert ex.safe_filename('a<b>c:"d"?') == "a_b_c__d__.txt"  # characters other systems forbid
    assert ex.safe_filename("CON") == "CON_transcript.txt"
    assert ex.safe_filename(" .hidden ") == "hidden.txt"
    for bad in ("", "   ", "../x", "a/b", "a\\b", "..", "..."):
        with pytest.raises(ex.ExportError):
            ex.safe_filename(bad)


def test_never_overwrites(tmp_path):
    (tmp_path / "lecture.txt").write_text("my earlier export")
    first = ex.write_text(tmp_path, "lecture.txt", "new")
    second = ex.write_text(tmp_path, "lecture.txt", "newer")
    assert (first.name, second.name) == ("lecture_2.txt", "lecture_3.txt")
    assert (tmp_path / "lecture.txt").read_text() == "my earlier export"
    target = tmp_path / "elsewhere.txt"
    target.write_text("keep me")
    (tmp_path / "link.txt").symlink_to(target)  # a link with that name is not followed
    assert ex.write_text(tmp_path, "link.txt", "x").name == "link_2.txt" and target.read_text() == "keep me"
    assert not list(tmp_path.glob(".*.part"))  # no temporary files left behind


def test_write_text_folder_checks(tmp_path):
    out = ex.write_text(tmp_path / "new" / "folder", "a.txt", f"{AR}\n")
    assert out.read_bytes() == f"{AR}\n".encode("utf-8")
    with pytest.raises(ex.ExportError, match="full folder path"):
        ex.write_text(Path("relative/dir"), "a.txt", "x")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if not os.access(locked, os.W_OK):  # (root can write anyway)
            with pytest.raises(ex.ExportError, match="not writable"):
                ex.write_text(locked, "a.txt", "x")
    finally:
        locked.chmod(stat.S_IRWXU)


def test_drives_without_hard_links_still_never_overwrite(tmp_path, monkeypatch):
    def no_links(*a):
        raise PermissionError(1, "Operation not permitted")  # FAT/exFAT USB stick

    monkeypatch.setattr(os, "link", no_links)
    (tmp_path / "a.txt").write_text("old")
    p = ex.write_text(tmp_path, "a.txt", "new")
    assert p.name == "a_2.txt" and p.read_text() == "new" and (tmp_path / "a.txt").read_text() == "old"


# ====================================================================== drafts (autosave)


def test_drafts(tmp_path):
    store = SessionStore.create(tmp_path / "s", {})
    store.finalize("completed")
    assert editor.load_draft(store.dir) is None
    d = editor.save_draft(store.dir, f"[00:00:01] {TRICKY}\n")
    loaded = editor.load_draft(store.dir)
    assert loaded.text == f"[00:00:01] {TRICKY}\n" and loaded.saved_at == d.saved_at.replace(microsecond=0)
    editor.save_edits(store.dir, loaded.text)  # saving makes the draft unnecessary
    assert editor.load_draft(store.dir) is None
    editor.save_draft(store.dir, "x")
    editor.discard_draft(store.dir)
    assert editor.load_draft(store.dir) is None
    (store.dir / editor.DRAFT).write_text("{broken")
    assert editor.load_draft(store.dir) is None
    with pytest.raises(StudioError):
        editor.save_draft(tmp_path / "gone", "x")


# ====================================================================== controller + UI: the full workflow


@pytest.fixture
def app(pw_manager, tmp_path, monkeypatch):
    from test_app_services import controller

    from local_transcription_studio.ui import app as ui

    ctl = controller(pw_manager, tmp_path, speed=20)
    demo = ui.build_app(ctl)
    monkeypatch.setattr(gr, "Info", lambda *a, **k: None)
    warnings = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: warnings.append(msg))
    fns = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    fns["load_session"] = lambda folder: fns["request_open"](folder, "", "", ex.PLAIN, "raw")[:10]  # the Open button
    yield ctl, demo, fns, warnings
    if ctl.snapshot().active:
        ctl.cancel(discard=True, confirmed=True)


def make_finished(ctl, tmp_path, title="Kubernetes lecture"):
    store = SessionStore.create(tmp_path / "out", {"model": "small"})
    store.append_segments(0, [seg(5, 11, "وزي ما كنا قلنا قبل كده إن الـ بود هي أصغر Component في كوبرنيتس."),
                              seg(12, 15, EN)])
    store.finalize("completed", stats={"recording_s": 15})
    ctl._import_folders()
    sid = ctl.db.find_by_folder(store.dir).id
    ctl.rename_session(sid, title)
    return str(store.dir), ctl.db.get(sid)


def test_complete_export_workflow(app, tmp_path):
    ctl, demo, fns, warnings = app
    folder, row = make_finished(ctl, tmp_path)
    day = row.started.date().isoformat()

    out = fns["load_session"](folder)
    box_update, saved, _, _, draft_box, _, preview, name, *_ = out
    text = box_update["value"]
    assert box_update["interactive"] and text == saved
    assert name == f"kubernetes_lecture_{day}.txt" and not draft_box["visible"]
    assert 'data-dirty="0"' in preview and 'dir="rtl"' in preview and 'dir="ltr"' in preview

    # correct recognition errors by hand, and a term everywhere
    text = fns["replace_terms"](text, "كوبرنيتس", "Kubernetes")
    text = text.replace("الـ بود", "الـ Pod")
    assert fns["replace_terms"](text, "nothing-here", "x") == text
    preview = fns["on_edit"](folder, text, saved)
    assert 'data-dirty="1"' in preview and "autosaved as a draft" in preview
    assert ctl.load_draft(folder).text == text  # autosaved before saving

    # export what is on screen (not yet saved), plain and timestamped
    x_dir = str(tmp_path / "Transcripts")
    f, msg, used_dir = fns["export_txt"](folder, text, ex.PLAIN, x_dir, "")
    plain_path = Path(f["value"])
    assert plain_path.name == f"kubernetes_lecture_{day}.txt" and used_dir == x_dir
    assert plain_path.read_text(encoding="utf-8") == f"{AR}\n{EN}\n"
    stamped_name = fns["kind_changed"](ex.TIMESTAMPED, folder, plain_path.name)
    assert stamped_name == f"kubernetes_lecture_{day}_timestamps.txt"
    f, msg, _ = fns["export_txt"](folder, text, ex.TIMESTAMPED, x_dir, stamped_name)
    assert Path(f["value"]).read_text(encoding="utf-8") == f"[00:00:05] {AR}\n[00:00:12] {EN}\n"

    # again with the same name: a new file, the first one untouched
    f, msg, _ = fns["export_txt"](folder, text, ex.PLAIN, x_dir, "")
    assert Path(f["value"]).name == f"kubernetes_lecture_{day}_2.txt" and "not overwritten" in msg
    assert plain_path.read_text(encoding="utf-8") == f"{AR}\n{EN}\n"

    # custom file name, and the folder is remembered for next time
    f, *_ = fns["export_txt"](folder, text, ex.PLAIN, x_dir, "Pods درس 1")
    assert Path(f["value"]).name == "Pods_درس_1.txt"
    assert ctl.app.exports_dir == Path(x_dir) and ctl.db.get(row.id).exported_at

    # the Copy button gets exactly the export text (rendered into the preview by the server)
    import html as _html
    import re
    copied = re.search(r'id="copy-timestamped">(.*?)</textarea>', preview, re.S).group(1)
    assert _html.unescape(copied) == f"[00:00:05] {AR}\n[00:00:12] {EN}\n"

    # save changes: the draft goes, the generated transcript stays as it was
    saved_text, status, preview = fns["save"](folder, text)
    assert 'data-dirty="0"' in preview and ctl.load_draft(folder) is None
    assert "كوبرنيتس" in (Path(folder) / "transcript.txt").read_text(encoding="utf-8")
    assert (Path(folder) / "transcript_edited.txt").read_text(encoding="utf-8") == f"{AR}\n{EN}\n"


def test_unsaved_changes_survive_leaving_and_can_be_restored(app, tmp_path):
    ctl, demo, fns, warnings = app
    folder, _ = make_finished(ctl, tmp_path)
    box_update, saved, *_ = fns["load_session"](folder)
    text = box_update["value"]
    edited = text + "\n[00:00:20] سطر جديد بالعربي and English"
    fns["on_edit"](folder, edited, saved)  # typing autosaves
    # leaving: opening another session with unsaved changes asks first
    other, _ = make_finished(ctl, tmp_path, title="Other")
    out = fns["request_open"](other, edited, saved, ex.PLAIN)
    assert out[-2]["visible"] and out[-1] == other  # the "unsaved changes" question
    # coming back later (e.g. the page was closed): the draft is offered
    out = fns["load_session"](folder)
    assert out[4]["visible"] and "unsaved changes" in out[5]
    box, restored, status = fns["restore_draft"](folder)
    assert restored == edited and not box["visible"]
    fns["discard_draft"](folder)
    assert not fns["load_session"](folder)[4]["visible"]
    # nothing unsaved -> nothing autosaved, nothing offered
    fns["on_edit"](folder, text, text)
    assert ctl.load_draft(folder) is None


def test_export_errors_are_explained(app, tmp_path):
    ctl, demo, fns, warnings = app
    folder, _ = make_finished(ctl, tmp_path)
    fns["export_txt"](folder, "", ex.PLAIN, str(tmp_path / "x"), "")
    assert "no text" in warnings[-1]
    fns["export_txt"](folder, "[00:00:01] hi", ex.PLAIN, "relative/folder", "")
    assert "full folder path" in warnings[-1]
    fns["export_txt"](folder, "[00:00:01] hi", ex.PLAIN, str(tmp_path / "x"), "a/b")
    assert "cannot contain" in warnings[-1]
    assert not (tmp_path / "x").exists() or not list((tmp_path / "x").iterdir())
    fns["save"](None, "x")
    assert "Open a session first" in warnings[-1]


def test_export_after_a_real_recording_with_retention(pw_manager, tmp_path):
    from test_app_services import controller

    ctl = controller(pw_manager, tmp_path, speed=20, retention="delete_after_export")
    ctl.start()
    assert wait_for(lambda: ctl.snapshot().recording_s > 4, 10)
    ctl.stop()
    snap = ctl.wait(30)
    text = editor.load(snap.session_dir).text
    path, msg = ctl.export_text(snap.session_dir, text, ex.TIMESTAMPED, str(tmp_path / "e"), "")
    assert path.read_text(encoding="utf-8").startswith("[00:00:")
    assert "audio" in msg and not (snap.session_dir / "system.wav").exists()


def test_copy_and_export_buttons_are_wired(app):
    _, demo, _, _ = app
    by_id = {b._id: b for b in demo.blocks.values()}
    js = [f.js for f in demo.fns.values() for t in f.targets
          if isinstance(by_id.get(t[0]), gr.Button) and by_id[t[0]].value == "⧉ Copy all text"]
    assert js and "'copy-' + (kind" in js[0] and "clipboard" in js[0]  # copy-plain / -timestamped / -lecture
    page_js = demo.fns  # the beforeunload guard is part of the page script
    from local_transcription_studio.ui import app as ui
    assert "beforeunload" in ui.FORCE_DARK_JS and 'data-dirty="1"' in ui.FORCE_DARK_JS
    assert page_js


# ====================================================================== Phase 10: raw / refined views


def test_refined_view_edit_and_lecture_export(app, tmp_path):
    from local_transcription_studio.refine import pipeline as refine

    ctl, demo, fns, warnings = app
    ctl._remember(speaker_label="Mohamed H.Elsayed")
    folder, _ = make_finished(ctl, tmp_path)
    raw_before = (Path(folder) / "transcript.json").read_bytes()

    out = fns["request_open"](folder, "", "", ex.LECTURE, "refined")
    box, saved, *_ = out
    assert out[10] == "refined" and box["value"] == saved
    assert "الـ Pod" in saved and "Kubernetes" in saved and "كوبرنيتس" not in saved  # terms in English
    assert saved.startswith("[0:05] ")  # a real segment start, m:ss
    assert "copy-lecture" in out[6] and "Mohamed H.Elsayed&#x27;s audio:" in out[6]

    # edit the refined text: saved apart, the raw transcript is unchanged
    edited = saved.replace("أصغر", "أصغر حاجة")
    fns["on_edit"](folder, edited, saved, "refined")
    assert ctl.load_draft(folder, "refined").text == edited and ctl.load_draft(folder) is None
    new_saved, status, _ = fns["save"](folder, edited, "refined")
    assert new_saved == edited and "raw transcript" in status
    assert (Path(folder) / refine.REFINED_EDITED[1]).exists()
    assert (Path(folder) / "transcript.json").read_bytes() == raw_before

    # export: the lecture format with the speaker header and quoted paragraphs
    f, msg, _ = fns["export_txt"](folder, edited, ex.LECTURE, str(tmp_path / "x"), "", "refined")
    body = Path(f["value"]).read_text(encoding="utf-8")
    assert body.startswith("Mohamed H.Elsayed's audio:\n\n[0:05] \"") and "أصغر حاجة" in body

    # switching views with unsaved changes is refused; without, it shows the raw text
    out = fns["switch_view"](folder, edited + " x", edited, ex.PLAIN, "raw", "refined")
    assert warnings and out[-1]["value"] == "refined"
    out = fns["switch_view"](folder, edited, edited, ex.PLAIN, "raw", "refined")
    assert out[10] == "raw" and "كوبرنيتس" in out[1]

    # refining again would replace the user's refined edits: asked first
    msg, timer, cancel, box = fns["start_refine"](folder, edited, edited)
    assert box["visible"] is True
    fns["start_refine"](folder, edited, edited, True)
    for _ in range(50):
        if ctl.refine_status()["state"] != "running":
            break
        time.sleep(0.1)
    assert ctl.refine_status()["state"] == "done"
    assert not (Path(folder) / refine.REFINED_EDITED[1]).exists()


def test_refinement_off_means_raw_only(app, tmp_path):
    ctl, demo, fns, warnings = app
    ctl._remember(refinement=False)
    folder, _ = make_finished(ctl, tmp_path)
    out = fns["request_open"](folder, "", "", ex.PLAIN, "refined")
    assert out[10] == "raw" and "كوبرنيتس" in out[1]
    assert not (Path(folder) / "transcript_refined.json").exists()
