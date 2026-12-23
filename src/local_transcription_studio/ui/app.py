"""Gradio front end. Layout and wiring only: every action calls StudioController
or the editor service; no recording, transcription or file logic lives here.

Live updates: a 0.5 s gr.Timer polls ``controller.snapshot()`` (fast, no I/O)
and only re-renders what changed. All long work happens on the controller's
background threads, so no callback waits on the model.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

# telemetry switches are set by the package __init__ (privacy.py) before gradio is imported

import gradio as gr  # noqa: E402

from ..app import editor  # noqa: E402
from ..app import export as exporter  # noqa: E402
from ..app.controller import StudioController  # noqa: E402
from ..errors import StudioError  # noqa: E402
from ..pipeline import ConfirmationRequired  # noqa: E402
from ..refine import pipeline as refine_pipeline  # noqa: E402
from ..storage import EXPORT_FORMATS, RETENTION, ConfirmationNeeded  # noqa: E402
from ..transcription.settings import COMPUTE_TYPES  # noqa: E402
from . import render  # noqa: E402

log = logging.getLogger(__name__)

CSS = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")
FORCE_DARK_JS = """
() => {
  document.body.classList.add('dark');
  // Closing or reloading the page with unsaved edits asks first (the editor preview carries the flag).
  window.addEventListener('beforeunload', (ev) => {
    if (document.querySelector('#editor-preview [data-dirty="1"]')) { ev.preventDefault(); ev.returnValue = ''; }
  });
  document.documentElement.style.colorScheme = 'dark';
  // A click on a recent session remembers its folder and presses the hidden "open" button,
  // whose js pre-step hands the folder to Python (see OPEN_BRIDGE_JS).
  // A click on a history row does the same with the session id and the hidden "select" button.
  document.addEventListener('click', (ev) => {
    const hist = ev.target.closest('.hrow');
    if (hist) {
      const b = document.getElementById('btn-hist-bridge');
      if (b) { window.__ltsHist = hist.dataset.id; b.click(); }
      return;
    }
    const row = ev.target.closest('.sess');
    const btn = document.getElementById('btn-open-bridge');
    if (!row || !btn) return;
    window.__ltsOpen = row.dataset.folder;
    btn.click();
  });
}
"""
COPY_JS = """
() => {
  const rows = [...document.querySelectorAll('#live-transcript .seg')].map(
      r => '[' + r.querySelector('.ts').innerText.trim() + '] ' + r.querySelector('.tx').innerText.trim());
  const text = rows.join('\\n');
  const btn = document.getElementById('btn-copy');
  const done = (ok) => { if (!btn) return; const old = btn.dataset.label || btn.innerText;
      btn.dataset.label = old; btn.innerText = ok ? (rows.length ? '✓ Copied' : 'Nothing to copy yet') : 'Copy failed';
      setTimeout(() => { btn.innerText = old; }, 1600); };
  if (!rows.length) { done(true); return []; }
  const fallback = () => { const ta = document.createElement('textarea'); ta.value = text;
      document.body.appendChild(ta); ta.select(); let ok = false;
      try { ok = document.execCommand('copy'); } catch (e) {} ta.remove(); done(ok); };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(() => done(true), fallback);
  } else { fallback(); }
  window.__ltsLastCopy = text;
  return [];
}
"""
COPY_EDITOR_JS = """
(kind) => {
  // the exact export text, rendered by the server into the preview (same code as Export TXT)
  const src = document.getElementById('copy-' + (kind || 'plain'));
  const text = src ? src.value : '';
  const btn = document.getElementById('btn-copy-all');
  const done = (ok) => { if (!btn) return; const old = btn.dataset.label || btn.innerText;
      btn.dataset.label = old; btn.innerText = ok ? (text.trim() ? '✓ Copied' : 'Nothing to copy') : 'Copy failed';
      setTimeout(() => { btn.innerText = old; }, 1600); };
  window.__ltsLastCopy = text;
  if (!text.trim()) { done(true); return []; }
  const fallback = () => { const ta = document.createElement('textarea'); ta.value = text;
      document.body.appendChild(ta); ta.select(); let ok = false;
      try { ok = document.execCommand('copy'); } catch (e) {} ta.remove(); done(ok); };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(() => done(true), fallback);
  } else { fallback(); }
  return [];
}
"""
OPEN_BRIDGE_JS = "(folder) => [window.__ltsOpen || '']"  # only the folder: State values are server-side
HIST_BRIDGE_JS = "(sid) => [window.__ltsHist || '']"


def switch_tab_js(label: str) -> str:
    """Switch tabs in the page, exactly like a user's click. (Setting gr.Tabs(selected=...) from Python
    leaves Gradio's tab bar out of step: the next click on another tab lands on the first tab.)"""
    return ("() => { const t = [...document.querySelectorAll('[role=tab]')]"
            f".find(b => b.innerText.includes({label!r})); if (t) t.click(); return []; }}")


AUTOSCROLL_JS = """
(auto) => {
  if (auto) { const el = document.getElementById('live-transcript'); if (el) el.scrollTop = el.scrollHeight; }
  return [];
}
"""

MODES = [("System audio only (recommended)", "system_only"), ("System audio + Microphone", "system_and_mic")]
LANGUAGES = [
    ("Auto-detect: Arabic or English (recommended)", "auto"),
    ("Arabic mode: Egyptian / MSA, English terms kept as spoken", "ar"),
    ("English mode", "en"),
]
COMPUTE_LABELS = {
    "auto": "Automatic (recommended)",
    "int8": "int8: fastest on CPU",
    "int8_float32": "int8_float32",
    "int8_float16": "int8_float16 (NVIDIA GPU)",
    "float16": "float16 (NVIDIA GPU)",
    "float32": "float32: slowest, uses most memory",
}
CONTROL_STATES = {  # which recording buttons do something in each state
    "recording": dict(start=False, pause=True, resume=False, stop=True, cancel=True),
    "paused": dict(start=False, pause=False, resume=True, stop=True, cancel=True),
    "finishing": dict(start=False, pause=False, resume=False, stop=False, cancel=True),
    "cancelling": dict(start=False, pause=False, resume=False, stop=False, cancel=False),
}
SORTS = [("Newest first", "newest"), ("Oldest first", "oldest"), ("Title A–Z", "title"),
         ("Longest first", "longest")]
IDLE_CONTROLS = dict(start=True, pause=False, resume=False, stop=False, cancel=False)


def _dirty(text: str | None, saved: str | None) -> bool:
    """Editor text differs from what was last loaded or saved (an empty box arrives as None)."""
    return (text or "") != (saved or "")


def refine_label(ctl: StudioController) -> str:
    return "✨ Refine with local model" if ctl.app.refine_engine == refine_pipeline.TERMS_LLM else "✨ Refine again"


REFINED_NOTES = {
    "edited": "Showing **your edited refined transcript**. The raw transcript is unchanged.",
    "generated": "Showing the **refined transcript**. The raw transcript is unchanged; your changes are saved "
                 "as a separate copy.",
    "new": "Showing the **refined transcript**, just made: the same speech in paragraphs, with technical terms "
           "written in English. The raw transcript is unchanged.",
}


def _warn(exc: Exception) -> None:
    msg = exc.message if isinstance(exc, StudioError) else str(exc)
    if isinstance(exc, StudioError) and exc.detail:
        log.info("detail: %s", exc.detail)
    gr.Warning(msg)


def build_app(ctl: StudioController, on_quit: Callable[[], None] | None = None) -> gr.Blocks:
    """Build the interface. ``on_quit`` adds a Quit button that closes the whole app (used when
    the app runs without a terminal, e.g. started from the Ubuntu applications menu)."""
    # ------------------------------------------------------------------ helpers bound to the controller
    def device_updates(mode: str | None = None):
        systems = ctl.system_devices()
        mics = ctl.microphones()
        sys_value = ctl.app.system_device_id if any(d.id == ctl.app.system_device_id for d in systems) \
            else (ctl.default_system_id() if systems else None)
        mic_value = ctl.app.mic_device_id if any(d.id == ctl.app.mic_device_id for d in mics) \
            else next((d.id for d in mics if "(default)" in d.label), mics[0].id if mics else None)
        mode = mode or ctl.app.recording_mode
        return (
            gr.update(value=mode),
            gr.update(choices=[(d.label, d.id) for d in systems], value=sys_value),
            gr.update(choices=[(d.label, d.id) for d in mics], value=mic_value, visible=mode == "system_and_mic"),
            device_info(mode, sys_value, mic_value),
        )

    def device_info(mode, system_id, mic_id) -> str:
        def row(title: str, choice, what: str) -> str:
            return (f'<div class="dev"><b>{title}</b> {render.esc(choice.label.split(": ", 1)[-1])}'
                    f'<div class="dev-what">{what}</div><div class="dev-id">{render.esc(choice.id)}</div></div>')

        parts = []
        try:
            systems = ctl.system_devices()
            system = next((d for d in systems if d.id == system_id), None)
            now = ctl.current_output()
            parts.append(f'<div class="dev"><b>Sound plays on:</b> {render.esc(now or "no output device found")}'
                         '<div class="dev-what">The output your system uses now (Settings › Sound).</div></div>')
            if system:
                parts.append(row("Recording:", system, "What your computer plays (videos, lectures, calls)."))
                sel = next((d for d in ctl.devices.system_devices(refresh=False) if d.id == system_id), None)
                if sel is not None and not sel.follow_default and now and sel.output_text != now:
                    parts.append(f'<div class="warn">⚠ Your sound plays on {render.esc(now)}, but '
                                 f'{render.esc(sel.output_text)} is selected: what you hear would not be recorded. '
                                 'Choose "Follow current output" to record whichever output you use.</div>')
            elif not systems:
                parts.append('<span class="warn">No output monitor was found: there is no system audio to record. '
                             'Check that an output device is enabled in Settings › Sound, then press Refresh.</span>')
            if mode == "system_and_mic":
                mic = next((m for m in ctl.microphones() if m.id == mic_id), None)
                if mic:
                    parts.append(row("Microphone:", mic, "Your voice, mixed in and also saved as its own track."))
                else:
                    parts.append('<span class="warn">No microphone found.</span>')
                for w in ctl.feedback_warnings(system_id, mic_id):
                    parts.append(f'<div class="warn">⚠ {render.esc(w)}</div>')
            else:
                parts.append('<div class="dev-what">Your microphone is <b>not</b> recorded.</div>')
        except StudioError as exc:
            parts.append(f'<span class="error">{render.esc(exc.message)}</span>')
        return '<div class="device-info">' + "".join(parts) + "</div>"

    def sessions_choices():
        return [(render.session_choice_label(s), str(s.folder)) for s in ctl.library.recent(50)]

    def dashboard(snap=None):
        snap = snap or ctl.snapshot()
        recent = ctl.library.recent(10)
        return render.dashboard_status_html(snap, ctl.library.count()), render.sessions_list_html(recent)

    def controls(state: str):
        c = CONTROL_STATES.get(state, IDLE_CONTROLS)
        editable = state not in CONTROL_STATES
        return [gr.update(interactive=c[k]) for k in ("start", "pause", "resume", "stop", "cancel")] + [
            gr.update(interactive=editable) for _ in range(4)]

    # ------------------------------------------------------------------ layout
    with gr.Blocks(title="Local Transcription Studio", fill_width=True, analytics_enabled=False,
                   delete_cache=(1800, 3600)) as demo:  # download copies of exports: gone after an hour
        ui = gr.State({"v": -1, "state": None})
        editor_folder = gr.State(None)
        editor_saved = gr.State("")
        editor_view = gr.State("raw")  # which text the editor holds: "raw" or "refined"
        pending_open = gr.State(None)

        with gr.Row(elem_id="topbar"):
            gr.HTML('<div class="brand"><div class="brand-logo">T</div><div><h1>Local Transcription Studio</h1>'
                    "<p>Offline transcription of what your computer plays: Arabic, English, or both</p></div></div>")
            top_status = gr.HTML(render.state_pill("idle"), elem_id="top-status")
            b_quit = gr.Button("⏻ Quit", size="sm", scale=0, min_width=90, elem_id="btn-quit",
                               visible=on_quit is not None)
        with gr.Column(visible=False, elem_classes="confirm") as quit_box:
            quit_msg = gr.Markdown()
            with gr.Row():
                q_yes = gr.Button("Quit the app", variant="stop", size="sm", elem_id="btn-quit-yes")
                q_no = gr.Button("Keep it open", size="sm", elem_id="btn-quit-no")
        quit_done = gr.HTML(visible=False, elem_id="quit-done")

        with gr.Tabs(selected="dash") as tabs:
            # ============================================================ dashboard
            with gr.Tab("⌂ Dashboard", id="dash") as tab_dash:
                dash_cards = gr.HTML()
                if ctl.recovered:
                    gr.HTML("".join(f'<div class="notice">↺ {render.esc(m)}</div>' for m in ctl.recovered))
                with gr.Row():
                    quick = gr.Button("● Quick Start Recording", variant="primary", size="lg", elem_id="btn-quick")
                    goto_rec = gr.Button("Recording workspace", size="lg")
                gr.Markdown("### Recent sessions")
                recent = gr.HTML(render.sessions_list_html([]), elem_id="recent")
                open_bridge = gr.Textbox(visible=False)
                open_bridge_btn = gr.Button("open", elem_id="btn-open-bridge", elem_classes="bridge")
                gr.Markdown("Click a session to open it in the editor.", elem_classes="muted")

            # ============================================================ recording workspace
            with gr.Tab("● Record", id="record") as tab_rec:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=330):
                        rec_header = gr.HTML(render.recorder_header_html(ctl.snapshot()))
                        levels = gr.HTML(render.levels_html(ctl.snapshot()))
                        with gr.Row(elem_classes="controls"):
                            b_start = gr.Button("● Start", elem_id="btn-start", min_width=80)
                            b_pause = gr.Button("❚❚ Pause", interactive=False, elem_id="btn-pause", min_width=80)
                            b_resume = gr.Button("▶ Resume", interactive=False, elem_id="btn-resume", min_width=80)
                        with gr.Row(elem_classes=["controls", "two"]):
                            b_stop = gr.Button("■ Stop & save", variant="primary", interactive=False,
                                               elem_id="btn-stop", min_width=80)
                            b_cancel = gr.Button("✕ Cancel", interactive=False,
                                                 elem_id="btn-cancel", min_width=80)
                        with gr.Column(visible=False, elem_classes="confirm") as cancel_box:
                            cancel_msg = gr.Markdown()
                            with gr.Row():
                                c_keep = gr.Button("Cancel, keep audio", size="sm", elem_id="btn-cancel-keep")
                                c_discard = gr.Button("Discard recording", variant="stop", size="sm",
                                                      elem_id="btn-cancel-discard")
                                c_back = gr.Button("Continue recording", size="sm", elem_id="btn-cancel-back")
                        gr.Markdown("#### Audio source")
                        mode = gr.Radio(MODES, value=ctl.app.recording_mode, show_label=False, elem_id="mode")
                        system_dd = gr.Dropdown(label="System audio (what you hear)", elem_id="system-dd")
                        mic_dd = gr.Dropdown(label="Microphone", visible=False, elem_id="mic-dd")
                        b_refresh = gr.Button("⟳ Refresh devices", size="sm", elem_id="btn-refresh")
                        dev_info = gr.HTML()
                    with gr.Column(scale=7, min_width=360):
                        with gr.Row(equal_height=True):
                            gr.Markdown("#### Live transcript")
                            autoscroll = gr.Checkbox(value=ctl.app.autoscroll, label="Auto-scroll to newest",
                                                     elem_id="autoscroll", scale=0, min_width=200)
                            b_copy = gr.Button("⧉ Copy transcript", size="sm", elem_id="btn-copy", scale=0,
                                               min_width=150)
                        live = gr.HTML(render.transcript_html(()), elem_id="live-transcript")
                        proc = gr.HTML(render.processing_html(ctl.snapshot()))
                        with gr.Row():
                            b_edit_this = gr.Button("✎ Edit this transcript", visible=False, elem_id="btn-edit-this")
                            b_open_dir = gr.Button("📂 Open session folder", visible=False, elem_id="btn-open-dir")

            # ============================================================ editor
            with gr.Tab("✎ Edit", id="edit") as tab_edit:
                with gr.Row(equal_height=True):
                    session_dd = gr.Dropdown(label="Session", scale=5, elem_id="session-dd")
                    b_open = gr.Button("Open", scale=1, elem_id="btn-open")
                with gr.Row(equal_height=True):
                    view_radio = gr.Radio([("Raw transcript", "raw"), ("Refined transcript", "refined")],
                                          value=ctl.default_view, show_label=False, scale=4, elem_id="view",
                                          visible=ctl.app.refinement)
                    b_refine = gr.Button(refine_label(ctl), scale=1, elem_id="btn-refine", visible=ctl.app.refinement)
                    b_refine_cancel = gr.Button("Stop refining", scale=1, visible=False, elem_id="btn-refine-cancel")
                refine_msg = gr.Markdown(elem_classes="muted", elem_id="refine-msg")
                with gr.Column(visible=False, elem_classes="confirm") as refine_box:
                    gr.Markdown("**You edited the refined transcript of this session.** Refining again replaces "
                                "those edits. The raw transcript is not affected.")
                    with gr.Row():
                        rf_yes = gr.Button("Refine again", variant="stop", size="sm", elem_id="btn-refine-yes")
                        rf_no = gr.Button("Keep my edits", size="sm", elem_id="btn-refine-no")
                with gr.Column(visible=False, elem_classes="confirm") as unsaved_box:
                    gr.Markdown("**You have unsaved changes.** If you open another session they are not lost: "
                                "they stay autosaved as a draft, and you can restore them when you open this "
                                "session again.")
                    with gr.Row():
                        u_open = gr.Button("Open the other session", variant="stop", size="sm",
                                           elem_id="btn-open-anyway")
                        u_back = gr.Button("Keep editing", size="sm", elem_id="btn-keep-editing")
                with gr.Column(visible=False, elem_classes="confirm") as draft_box:
                    draft_msg = gr.Markdown()
                    with gr.Row():
                        d_restore = gr.Button("Restore my unsaved changes", variant="primary", size="sm",
                                              elem_id="btn-draft-restore")
                        d_discard = gr.Button("Discard them", size="sm", elem_id="btn-draft-discard")
                editor_status = gr.Markdown("Choose a session to edit.", elem_classes="muted")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, min_width=320):
                        editor_box = gr.Textbox(show_label=False, lines=20, max_lines=40, elem_id="editor",
                                                placeholder="[00:00:05] One line per transcript segment…",
                                                interactive=False)
                        gr.Markdown("Fix words and punctuation, delete lines, press Enter for a new line. Keep "
                                    "the <code>[hh:mm:ss]</code> (or <code>[m:ss]</code>) at the start of a line "
                                    "to keep its time; a line without one continues the line above. The Raw view "
                                    "is the speech recognition result; the Refined view is the same speech in "
                                    "paragraphs, with technical terms in English.", elem_classes="muted")
                    with gr.Column(scale=5, min_width=300):
                        gr.Markdown("#### Preview")
                        editor_preview = gr.HTML(render.editor_preview_html([], dirty=False), elem_id="editor-preview")
                with gr.Row(equal_height=True):
                    find = gr.Textbox(label="Find (e.g. a misheard term)", scale=3, elem_id="find")
                    repl = gr.Textbox(label="Replace with", scale=3, elem_id="repl")
                    b_replace = gr.Button("Replace all", scale=1, elem_id="btn-replace")
                with gr.Row():
                    b_save = gr.Button("💾 Save changes", variant="primary", elem_id="btn-save")
                    b_reload = gr.Button("↺ Show generated transcript", elem_id="btn-reload")
                    b_overwrite = gr.Button("Replace generated transcript…", elem_id="btn-overwrite")
                with gr.Column(visible=False, elem_classes="confirm") as overwrite_box:
                    gr.Markdown("**Replace the generated transcript with your edited text?** "
                                "The generated version is kept in the session's `original` folder.")
                    with gr.Row():
                        o_yes = gr.Button("Yes, replace it", variant="stop", size="sm", elem_id="btn-overwrite-yes")
                        o_no = gr.Button("No", size="sm", elem_id="btn-overwrite-no")
                gr.Markdown("#### Export")
                x_kind = gr.Radio([(v, k) for k, v in exporter.KINDS.items()],
                                  value=exporter.LECTURE if ctl.app.refinement else exporter.PLAIN,
                                  show_label=False, elem_id="x-kind")
                with gr.Row(equal_height=True):
                    x_dir = gr.Textbox(label="Output folder", value=str(ctl.app.exports_dir), scale=3,
                                       elem_id="x-dir", info="Created if it does not exist.")
                    x_name = gr.Textbox(label="File name", scale=3, elem_id="x-name",
                                        info="An existing file is never overwritten (_2, _3… is added).")
                with gr.Row():
                    b_export = gr.Button("⭳ Export TXT", variant="primary", elem_id="btn-export-txt")
                    b_copy_all = gr.Button("⧉ Copy all text", elem_id="btn-copy-all")
                x_file = gr.File(label="Exported file", visible=False, interactive=False, elem_id="x-file")
                x_msg = gr.Markdown()

            # ============================================================ history
            with gr.Tab("☰ History", id="history") as tab_hist:
                hist_selected = gr.State(None)
                hist_pending = gr.State(None)  # "audio" | "session" while the confirmation is open
                with gr.Row(equal_height=True):
                    h_search = gr.Textbox(label="Search by title", placeholder="e.g. Kubernetes lecture",
                                          scale=4, elem_id="h-search")
                    h_sort = gr.Dropdown(SORTS, value="newest", label="Sort", scale=2, elem_id="h-sort")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, min_width=340):
                        with gr.Row(elem_id="h-toolbar"):
                            h_count = gr.Markdown(elem_classes="muted")
                            h_refresh = gr.Button("⟳ Refresh", size="sm", min_width=90, scale=0,
                                                  elem_id="btn-h-refresh")
                        h_list = gr.HTML(render.history_list_html([], None), elem_id="h-list")
                        hist_bridge = gr.Textbox(visible=False)
                        hist_bridge_btn = gr.Button("select", elem_id="btn-hist-bridge", elem_classes="bridge")
                    with gr.Column(scale=5, min_width=320):
                        h_empty = gr.Markdown("Click a session to see its details.", elem_classes="muted")
                        with gr.Column(visible=False) as h_panel:
                            h_details = gr.HTML(elem_id="h-details")
                            with gr.Row(equal_height=True):
                                h_title = gr.Textbox(label="Title", scale=4, elem_id="h-title")
                                h_rename = gr.Button("Rename", scale=1, min_width=90, elem_id="btn-rename")
                            with gr.Row(equal_height=True):
                                h_format = gr.Dropdown([(v, k) for k, v in EXPORT_FORMATS.items()], value="txt",
                                                       label="Export format", scale=4, elem_id="h-format")
                                h_export = gr.Button("⭳ Export", scale=1, min_width=90, elem_id="btn-export")
                            h_file = gr.File(label="Exported file", visible=False, interactive=False,
                                             elem_id="h-file")
                            with gr.Row():
                                h_edit = gr.Button("✎ Open in editor", elem_id="btn-h-edit")
                                h_folder = gr.Button("📂 Open folder", elem_id="btn-h-folder")
                            with gr.Row():
                                h_del_audio = gr.Button("Delete audio only…", elem_id="btn-del-audio")
                                h_delete = gr.Button("Delete session…", variant="stop", elem_id="btn-delete")
                            with gr.Column(visible=False, elem_classes="confirm") as h_confirm:
                                h_confirm_msg = gr.Markdown()
                                with gr.Row():
                                    h_yes = gr.Button("Yes, delete", variant="stop", size="sm", elem_id="btn-del-yes")
                                    h_no = gr.Button("No, keep it", size="sm", elem_id="btn-del-no")
                        h_msg = gr.Markdown()

            # ============================================================ settings
            with gr.Tab("⚙ Settings", id="settings") as tab_settings:
                with gr.Row(equal_height=False):
                    with gr.Column():
                        gr.Markdown("#### Transcription")
                        s_model = gr.Dropdown(label="Whisper model", elem_id="s-model",
                                              info="'small' is the best balance on this computer. "
                                                   "Bigger = better Arabic but slower.")
                        with gr.Row():
                            b_download = gr.Button("⭳ Download selected model", size="sm", elem_id="btn-download")
                        dl_status = gr.Markdown(elem_classes="muted")
                        s_lang = gr.Radio(LANGUAGES, label="Language", elem_id="s-lang")
                        s_compute = gr.Dropdown([(COMPUTE_LABELS[c], c) for c in COMPUTE_TYPES],
                                                label="Compute type", elem_id="s-compute")
                        s_chunk = gr.Slider(8, 25, step=1, label="Chunk duration (seconds)", elem_id="s-chunk",
                                            info="Shorter = text appears sooner but uses more CPU. 15 s is "
                                                 "recommended; text appears about 5–20 s after it is spoken.")
                    with gr.Column():
                        gr.Markdown("#### Custom vocabulary")
                        s_vocab = gr.Textbox(show_label=False, lines=12, max_lines=20, elem_id="s-vocab",
                                             info="Technical terms to recognise, one per line, under [Category] "
                                                  "headings. Add how a term sounds in Arabic for refinement: "
                                                  "Kube-Proxy = كيوب بروكسي | كوب بروكسي")
                        b_vocab_reset = gr.Button("Restore default vocabulary", size="sm", elem_id="btn-vocab-reset")
                        gr.Markdown("#### Transcript refinement")
                        s_refine = gr.Checkbox(label="Enable Transcript Refinement", elem_id="s-refine",
                                               info="On: sessions open in the Refined view (paragraphs, English "
                                                    "terms) and that is what you export. Off: raw transcript only.")
                        s_engine = gr.Radio([(v, k) for k, v in refine_pipeline.ENGINES.items()], label="Refinement",
                                            elem_id="s-engine")
                        s_ollama = gr.Dropdown(label="Local language model (Ollama)", elem_id="s-ollama",
                                               info="Models already installed in Ollama on this computer. Nothing "
                                                    "is downloaded. Every change it makes is checked; risky ones "
                                                    "are refused.")
                        s_speaker = gr.Textbox(label="Speaker name (lecture export header)", elem_id="s-speaker",
                                               placeholder="Speaker", max_length=80)
                        gr.Markdown("#### Output")
                        s_output = gr.Textbox(label="Output folder", elem_id="s-output",
                                              placeholder=str(ctl.app.sessions_dir),
                                              info="Leave empty for the default folder.")
                        s_export = gr.Textbox(label="Export folder", elem_id="s-export",
                                              placeholder=str(ctl.app.exports_dir),
                                              info="Where History → Export saves files. Leave empty for the default.")
                b_settings_save = gr.Button("Save settings", variant="primary", elem_id="btn-settings-save")
                settings_msg = gr.Markdown()
                gr.Markdown("#### Storage")
                storage_box = gr.HTML(elem_id="storage")
                with gr.Row():
                    b_storage_refresh = gr.Button("⟳ Refresh", size="sm", elem_id="btn-storage-refresh")
                    b_cleanup = gr.Button("🧹 Clean up temporary files", size="sm", elem_id="btn-cleanup")
                cleanup_msg = gr.Markdown()
                s_retention = gr.Radio([(v, k) for k, v in RETENTION.items()], value=ctl.app.retention,
                                       label="Audio recordings", elem_id="s-retention",
                                       info="Only this app's own recordings are ever deleted, never the video or "
                                            "audio file you were playing. Existing sessions are not changed.")
                b_retention = gr.Button("Apply audio setting", size="sm", elem_id="btn-retention")
                with gr.Column(visible=False, elem_classes="confirm") as retention_box:
                    retention_confirm = gr.Markdown()
                    with gr.Row():
                        r_yes = gr.Button("Yes, use this setting", variant="stop", size="sm", elem_id="btn-ret-yes")
                        r_no = gr.Button("No, keep audio", size="sm", elem_id="btn-ret-no")
                retention_msg = gr.Markdown()

        timer = gr.Timer(0.5)
        dl_timer = gr.Timer(1.0, active=False)
        refine_timer = gr.Timer(1.0, active=False)

        # ------------------------------------------------------------------ live refresh
        rec_controls = [b_start, b_pause, b_resume, b_stop, b_cancel, mode, system_dd, mic_dd, b_refresh]

        def tick(ui_state):
            snap = ctl.snapshot()
            changed_state = snap.state != ui_state["state"]
            changed_text = snap.segments_version != ui_state["v"]
            out = [render.recorder_header_html(snap), render.levels_html(snap), render.processing_html(snap)]
            out.append(render.transcript_html(snap.segments) if (changed_text or changed_state) else gr.skip())
            if changed_state:
                done = snap.state in ("completed", "cancelled") and snap.session_dir and snap.session_dir.exists()
                out += controls(snap.state)
                out += [gr.update(visible=bool(done)), gr.update(visible=bool(done)), render.state_pill(snap.state)]
                out += list(dashboard(snap))
            else:
                out += [gr.skip()] * (len(rec_controls) + 3 + 2)
            if snap.active and not changed_state and int(snap.recording_s * 2) % 4 == 0:
                out[-2] = render.dashboard_status_html(snap, ctl.library.count())  # dashboard card, every ~2 s
            return out + [{"v": snap.segments_version, "state": snap.state}]

        tick_outputs = [rec_header, levels, proc, live, *rec_controls, b_edit_this, b_open_dir, top_status,
                        dash_cards, recent, ui]
        # one tick at a time, so an older snapshot can never overwrite a newer one
        timer.tick(tick, ui, tick_outputs, show_progress="hidden", concurrency_limit=1,
                   trigger_mode="always_last").then(
            None, autoscroll, None, js=AUTOSCROLL_JS, show_progress="hidden")

        # ------------------------------------------------------------------ recording controls
        def start(mode_v, system_v, mic_v):
            try:
                ctl.start(mode_v, system_v, mic_v)
            except StudioError as exc:
                _warn(exc)
            return gr.update(visible=False)

        def quick_start():
            try:
                ctl.start()
            except StudioError as exc:
                _warn(exc)

        def simple(action):
            def fn():
                try:
                    getattr(ctl, action)()
                except StudioError as exc:
                    _warn(exc)
            return fn

        b_start.click(start, [mode, system_dd, mic_dd], cancel_box)
        quick.click(quick_start).then(None, js=switch_tab_js("Record"))
        goto_rec.click(None, js=switch_tab_js("Record"))
        b_pause.click(simple("pause"))
        b_resume.click(simple("resume"))
        b_stop.click(simple("stop"))

        def ask_cancel():
            msg = ctl.unsaved_summary()
            if not msg:
                return gr.update(visible=False), gr.skip()
            detail = msg.removeprefix("Discard this session? ")
            return gr.update(visible=True), (
                "**Cancel this recording?**\n\n"
                "- **Cancel, keep audio**: stop now and keep what was recorded. Audio not yet transcribed "
                "stays in the saved file but gets no text.\n"
                f"- **Discard recording**: {detail}\n"
                "- **Continue recording**: nothing changes.")

        def do_cancel(discard: bool):
            def fn():
                try:
                    ctl.cancel(discard=discard, confirmed=discard)  # the dialog is the confirmation
                except ConfirmationRequired as exc:
                    _warn(exc)
                except StudioError as exc:
                    _warn(exc)
                return gr.update(visible=False)
            return fn

        b_cancel.click(ask_cancel, None, [cancel_box, cancel_msg])
        c_keep.click(do_cancel(False), None, cancel_box)
        c_discard.click(do_cancel(True), None, cancel_box)
        c_back.click(lambda: gr.update(visible=False), None, cancel_box)

        def ask_quit():
            text = ("**Quit Local Transcription Studio?**")
            if ctl.snapshot().active:
                text += (" A recording is running: it is stopped and saved first, and the rest of the "
                         "audio is transcribed before the app closes (this can take a minute).")
            else:
                text += " Your sessions are saved. Start the app again from the applications menu."
            return gr.update(visible=True), text

        def do_quit():
            if on_quit is not None:
                on_quit()  # returns at once; the app closes in the background
            return (gr.update(visible=False), gr.update(
                visible=True, value='<div class="notice">The app is closing. You can close this browser tab.</div>'))

        b_quit.click(ask_quit, None, [quit_box, quit_msg])
        q_no.click(lambda: gr.update(visible=False), None, quit_box)
        q_yes.click(do_quit, None, [quit_box, quit_done])

        def mode_changed(mode_v, system_v, mic_v):
            return gr.update(visible=mode_v == "system_and_mic"), device_info(mode_v, system_v, mic_v)

        mode.change(mode_changed, [mode, system_dd, mic_dd], [mic_dd, dev_info])
        system_dd.change(device_info, [mode, system_dd, mic_dd], dev_info)
        mic_dd.change(device_info, [mode, system_dd, mic_dd], dev_info)

        def refresh_devices(mode_v):
            try:
                return device_updates(mode_v)
            except StudioError as exc:
                _warn(exc)
                return gr.skip(), gr.skip(), gr.skip(), f'<div class="error">{render.esc(exc.message)}</div>'

        b_refresh.click(refresh_devices, mode, [mode, system_dd, mic_dd, dev_info])
        b_copy.click(None, None, None, js=COPY_JS)

        def open_dir():
            snap = ctl.snapshot()
            try:
                ctl.open_folder(snap.session_dir)
            except StudioError as exc:
                _warn(exc)

        b_open_dir.click(open_dir)

        # ------------------------------------------------------------------ editor
        def preview(folder, text, saved, draft_at=None, view="raw"):
            segs = editor.parse_text(text or "")
            return render.editor_preview_html(
                segs, dirty=bool(folder) and _dirty(text, saved), draft_at=draft_at,
                plain=exporter.plain_text(segs), timestamped=exporter.timestamped_text(segs),
                lecture=exporter.render(segs, exporter.LECTURE, speaker=ctl.app.speaker_label,
                                        paragraphs=view == "refined") if segs else "")

        def load_session(folder, kind=exporter.PLAIN, view=None):
            """Open a session in the editor (outputs: editor_outputs)."""
            if not folder:
                return [gr.skip()] * len(editor_outputs)
            view = (view or ctl.default_view) if ctl.app.refinement else "raw"
            note = ""
            if view == "refined":
                try:
                    text, source = ctl.refined_text(folder)
                    note = " ".join(x for x in (REFINED_NOTES[source], ctl.refinement_info(folder)) if x)
                except (StudioError, OSError, ValueError, KeyError) as exc:
                    gr.Warning(f"Showing the raw transcript: the refined one could not be made "
                               f"({getattr(exc, 'message', exc)}).")
                    view = "raw"
            if view == "raw":
                try:
                    t = editor.load(folder)
                except (OSError, ValueError, KeyError) as exc:
                    gr.Warning(f"Could not open this session: {exc}")
                    return [gr.skip()] * len(editor_outputs)
                text = t.text
                note = ("Showing **your saved edits**." if t.source == "edited"
                        else "Showing the **generated transcript**. Your changes are saved as a separate copy.")
                if not t.segments:
                    note += " This session has no transcript text."
            draft = ctl.load_draft(folder, view)
            if draft is not None and draft.text != text:
                box = gr.update(visible=True)
                msg = (f"**This session has unsaved changes** from {draft.saved_at:%Y-%m-%d %H:%M} "
                       "(autosaved before the page was closed or another session was opened). Restore them?")
            else:
                box, msg = gr.update(visible=False), ""
            return [gr.update(value=text, interactive=True), text, folder, note, box, msg,
                    preview(folder, text, text, view=view), ctl.default_export_name(folder, kind or exporter.PLAIN),
                    gr.update(value=None, visible=False), "", view, gr.update(value=view)]

        editor_outputs = [editor_box, editor_saved, editor_folder, editor_status, draft_box, draft_msg,
                          editor_preview, x_name, x_file, x_msg, editor_view, view_radio]
        EO = len(editor_outputs)

        def request_open(folder, text, saved, kind, view=None):
            if folder and _dirty(text, saved):
                return [gr.skip()] * EO + [gr.update(visible=True), folder]
            return list(load_session(folder, kind, view)) + [gr.update(visible=False), None]

        b_open.click(request_open, [session_dd, editor_box, editor_saved, x_kind, view_radio],
                     editor_outputs + [unsaved_box, pending_open])
        u_open.click(lambda f, k, v: list(load_session(f, k, v)) + [gr.update(visible=False)],
                     [pending_open, x_kind, view_radio], editor_outputs + [unsaved_box])

        def switch_view(folder, text, saved, kind, view, current):
            """The user picked Raw / Refined: show that text (unsaved changes must be saved first)."""
            if view == current:
                return [gr.skip()] * EO
            if folder and _dirty(text, saved):
                gr.Warning("Save your changes first (or click the other view again after undoing them): "
                           "switching views would hide them.")
                return [gr.skip()] * (EO - 1) + [gr.update(value=current)]
            if not folder:
                return [gr.skip()] * (EO - 2) + [view, gr.skip()]
            return load_session(folder, kind, view)

        view_radio.input(switch_view, [editor_folder, editor_box, editor_saved, x_kind, view_radio, editor_view],
                         editor_outputs)
        u_back.click(lambda: gr.update(visible=False), None, unsaved_box)

        def open_from_dashboard(bridge, text, saved, kind, view=None):
            folder = bridge or ""
            if not folder:
                return [gr.skip()] * (EO + 3)
            if _dirty(text, saved):
                return [gr.skip()] * EO + [gr.update(visible=True), folder, gr.skip()]
            return list(load_session(folder, kind, view)) + [gr.update(visible=False), None,
                                                             gr.update(choices=sessions_choices(), value=folder)]

        open_bridge_btn.click(lambda f: f, open_bridge, pending_open, js=OPEN_BRIDGE_JS).then(
            open_from_dashboard, [pending_open, editor_box, editor_saved, x_kind, view_radio],
            editor_outputs + [unsaved_box, pending_open, session_dd]).then(None, js=switch_tab_js("Edit"))

        def edit_this(text, saved, kind, view=None):
            snap = ctl.snapshot()
            folder = str(snap.session_dir) if snap.session_dir else None
            if _dirty(text, saved):
                return [gr.skip()] * EO + [gr.update(visible=True), folder, gr.update()]
            return list(load_session(folder, kind, view)) + [gr.update(visible=False), None,
                                                             gr.update(choices=sessions_choices(), value=folder)]

        b_edit_this.click(edit_this, [editor_box, editor_saved, x_kind, view_radio],
                          editor_outputs + [unsaved_box, pending_open, session_dd]).then(None, js=switch_tab_js("Edit"))

        def on_edit(folder, text, saved, view="raw"):
            """Every change: refresh the preview and autosave a draft (only when there is something unsaved)."""
            draft_at = None
            if folder and _dirty(text, saved):
                try:
                    draft_at = ctl.save_draft(folder, text or "", view).saved_at
                except (StudioError, OSError) as exc:
                    log.warning("draft not saved: %s", exc)
            return preview(folder, text, saved, draft_at, view)

        editor_box.change(on_edit, [editor_folder, editor_box, editor_saved, editor_view], editor_preview,
                          trigger_mode="always_last", show_progress="hidden")

        def restore_draft(folder, view="raw"):
            draft = ctl.load_draft(folder, view)
            if draft is None:
                gr.Warning("The autosaved changes are no longer there.")
                return gr.update(visible=False), gr.skip(), gr.skip()
            return (gr.update(visible=False), draft.text,
                    "Restored your unsaved changes. Click **Save changes** to keep them.")

        d_restore.click(restore_draft, [editor_folder, editor_view], [draft_box, editor_box, editor_status])

        def discard_draft(folder, view="raw"):
            ctl.discard_draft(folder, view)
            return gr.update(visible=False), "The autosaved changes were discarded."

        d_discard.click(discard_draft, [editor_folder, editor_view], [draft_box, editor_status])

        def save(folder, text, view="raw"):
            if not folder:
                gr.Warning("Open a session first.")
                return gr.skip(), gr.skip(), gr.skip()
            try:
                path = ctl.save_edits(folder, text or "", view)
            except (StudioError, OSError) as exc:
                _warn(exc if isinstance(exc, StudioError) else StudioError(f"Could not save: {exc}"))
                return gr.skip(), gr.skip(), gr.skip()
            gr.Info("Changes saved.")
            what = ("The raw transcript and the generated refinement are unchanged." if view == "refined"
                    else "The generated transcript is unchanged.")
            return (text, f"Saved your changes to `{path.name}`. {what}", preview(folder, text, text, view=view))

        b_save.click(save, [editor_folder, editor_box, editor_view], [editor_saved, editor_status, editor_preview])

        def show_original(folder, view="raw"):
            if not folder:
                return gr.skip(), gr.skip()
            if view == "refined":
                text, _ = ctl.refined_text(folder, generated=True)
                return text, ("Showing the **generated refined transcript** (not saved yet). Click *Save changes* "
                              "to make it your edited copy.")
            t = editor.load_original(folder)
            return t.text, ("Showing the **generated transcript** (not saved yet). Click *Save changes* to "
                            "make it your edited copy, or open the session again to see your saved edits.")

        b_reload.click(show_original, [editor_folder, editor_view], [editor_box, editor_status])

        def replace_terms(text, f, r):
            new, n = editor.replace_all(text or "", f or "", r or "")
            gr.Info(f"Replaced {n} occurrence(s)." if n else f"'{f}' was not found.")
            return new

        b_replace.click(replace_terms, [editor_box, find, repl], editor_box)

        def ask_overwrite(folder, view="raw"):
            if not folder:
                gr.Warning("Open a session first.")
                return gr.skip()
            if view == "refined":
                gr.Warning("This replaces the raw transcript, so it is only available in the Raw view. The refined "
                           "text is saved with Save changes.")
                return gr.skip()
            return gr.update(visible=True)

        b_overwrite.click(ask_overwrite, [editor_folder, editor_view], overwrite_box)

        def overwrite(folder, text):
            path = ctl.replace_original(folder, text or "")  # confirmed in the dialog
            gr.Info("Generated transcript replaced.")
            return (gr.update(visible=False), text,
                    f"`{path.name}` now contains your edited text; the generated version is in `original/`.",
                    preview(folder, text, text))

        o_yes.click(overwrite, [editor_folder, editor_box], [overwrite_box, editor_saved, editor_status, editor_preview])
        o_no.click(lambda: gr.update(visible=False), None, overwrite_box)
        tab_edit.select(lambda f: gr.update(choices=sessions_choices(), value=f), editor_folder, session_dd)

        # ------------------------------------------------------------------ export from the editor
        def kind_changed(kind, folder, name):
            """Switching format updates the suggested file name, unless the user typed their own."""
            suggested = {ctl.default_export_name(folder, k) for k in exporter.KINDS}
            if not (name or "").strip() or name in suggested:
                return ctl.default_export_name(folder, kind)
            return gr.skip()

        x_kind.change(kind_changed, [x_kind, editor_folder, x_name], x_name)

        def export_txt(folder, text, kind, out_dir, name, view="raw"):
            try:
                path, msg = ctl.export_text(folder, text or "", kind, out_dir or "", name or "", view)
            except StudioError as exc:
                _warn(exc)
                return gr.skip(), gr.skip(), gr.skip()
            gr.Info("Transcript exported.")
            return gr.update(value=str(path), visible=True), msg, str(path.parent)

        b_export.click(export_txt, [editor_folder, editor_box, x_kind, x_dir, x_name, editor_view],
                       [x_file, x_msg, x_dir])

        # ------------------------------------------------------------------ refinement (Phase 10)
        def start_refine(folder, text, saved, replace=False):
            """Outputs: refine_msg, refine_timer, b_refine_cancel, refine_box."""
            if not folder:
                gr.Warning("Open a session first.")
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            if _dirty(text, saved):
                gr.Warning("Save your changes first: refining works on the saved transcript.")
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            try:
                ctl.start_refine(folder, replace_edits=replace)
            except refine_pipeline.EditsWouldBeReplaced:
                return gr.skip(), gr.skip(), gr.skip(), gr.update(visible=True)
            except StudioError as exc:
                _warn(exc)
                return gr.skip(), gr.skip(), gr.skip(), gr.update(visible=False)
            return ("Refining… the raw transcript is not changed.", gr.Timer(active=True),
                    gr.update(visible=True), gr.update(visible=False))

        refine_outputs = [refine_msg, refine_timer, b_refine_cancel, refine_box]
        b_refine.click(start_refine, [editor_folder, editor_box, editor_saved], refine_outputs)
        rf_yes.click(lambda f, t, s: start_refine(f, t, s, True), [editor_folder, editor_box, editor_saved],
                     refine_outputs)
        rf_no.click(lambda: gr.update(visible=False), None, refine_box)
        b_refine_cancel.click(ctl.cancel_refine)

        def refine_tick(folder, text, saved, kind):
            st = ctl.refine_status()
            if st["state"] == "running":
                return [st["message"], gr.skip(), gr.skip()] + [gr.skip()] * EO
            done = [st["message"], gr.Timer(active=False), gr.update(visible=False)]
            if st["state"] == "done" and st.get("folder") == folder and not _dirty(text, saved):
                return done + list(load_session(folder, kind, "refined"))
            return done + [gr.skip()] * EO

        refine_timer.tick(refine_tick, [editor_folder, editor_box, editor_saved, x_kind],
                          [refine_msg, refine_timer, b_refine_cancel] + editor_outputs, show_progress="hidden")
        b_copy_all.click(None, x_kind, None, js=COPY_EDITOR_JS)

        # ------------------------------------------------------------------ settings
        def settings_values():
            s, a = ctl.settings, ctl.app
            lang = s.language.value if hasattr(s.language, "value") else s.language
            models = ctl.ollama_models()
            preferred = [m for m in refine_pipeline.PREFERRED_MODELS if m in models]
            chosen = a.ollama_model if a.ollama_model in models else (preferred or models or [None])[0]
            return (gr.update(choices=ctl.model_choices(), value=s.model), lang, s.compute_type, a.chunk_s,
                    ctl.vocabulary.dumps(), a.output_dir, a.export_dir, a.retention, storage_view(),
                    a.refinement, a.refine_engine,
                    gr.update(choices=models, value=chosen,
                              info=None if models else "Ollama is not running or has no model installed: only "
                                                       "the technical-terms step is available."),
                    a.speaker_label)

        settings_outputs = [s_model, s_lang, s_compute, s_chunk, s_vocab, s_output, s_export, s_retention,
                            storage_box, s_refine, s_engine, s_ollama, s_speaker]

        def save_settings(model, lang, compute, chunk, vocab, output, export, refine_on=None, engine=None,
                          ollama_model=None, speaker=None):
            skip = [gr.skip()] * 7
            try:
                notes = ctl.apply_settings(model=model, language=lang, vocabulary_text=vocab, chunk_s=chunk,
                                           compute_type=compute, output_dir=output)
                notes.append(ctl.set_export_dir(export or ""))
                if refine_on is not None:
                    notes.append(ctl.apply_refinement_settings(
                        enabled=refine_on, engine=engine or refine_pipeline.TERMS, ollama_model=ollama_model or "",
                        speaker=speaker or ""))
            except StudioError as exc:
                _warn(exc)
                return skip
            gr.Info("Settings saved.")
            snap = ctl.snapshot()
            on = ctl.app.refinement
            return ("\n\n".join(notes), render.processing_html(snap),
                    render.dashboard_status_html(snap, ctl.library.count()), str(ctl.app.exports_dir),
                    gr.update(visible=on), gr.update(visible=on, value=refine_label(ctl)),
                    gr.update(value=exporter.LECTURE if on else exporter.PLAIN))

        b_settings_save.click(save_settings, [s_model, s_lang, s_compute, s_chunk, s_vocab, s_output, s_export,
                                              s_refine, s_engine, s_ollama, s_speaker],
                              [settings_msg, proc, dash_cards, x_dir, view_radio, b_refine, x_kind])
        b_vocab_reset.click(ctl.reset_vocabulary, None, s_vocab)

        def start_download(model):
            ctl.download_model(model)
            state, msg = ctl.download_status(model)
            return msg, gr.Timer(active=state == "downloading")

        def poll_download(model):
            state, msg = ctl.download_status(model)
            if state == "downloading":
                return msg, gr.skip(), gr.skip()
            return msg, gr.Timer(active=False), gr.update(choices=ctl.model_choices(), value=model)

        b_download.click(start_download, s_model, [dl_status, dl_timer])
        dl_timer.tick(poll_download, s_model, [dl_status, dl_timer, s_model], show_progress="hidden")

        def model_selected(model):
            have = ctl.models.is_downloaded(model)
            return gr.update(interactive=not have,
                             value="✓ Model downloaded" if have else "⭳ Download selected model"), ""

        s_model.change(model_selected, s_model, [b_download, dl_status])
        tab_settings.select(settings_values, None, settings_outputs)

        # ------------------------------------------------------------------ storage
        def storage_view():
            try:
                return render.storage_html(ctl.storage_usage(), ctl.app.retention)
            except StudioError as exc:
                return f'<div class="error">{render.esc(exc.message)}</div>'

        b_storage_refresh.click(storage_view, None, storage_box)

        def cleanup():
            msg = ctl.cleanup_temp()
            gr.Info(msg)
            return msg, storage_view()

        b_cleanup.click(cleanup, None, [cleanup_msg, storage_box])

        def ask_retention(policy):
            try:
                msg = ctl.set_retention(policy)
            except ConfirmationNeeded as exc:
                return gr.update(visible=True), f"**Change what happens to recordings?**\n\n{exc.message}", gr.skip(), gr.skip()
            except StudioError as exc:
                _warn(exc)
                return gr.update(visible=False), gr.skip(), gr.skip(), gr.skip()
            return gr.update(visible=False), gr.skip(), msg, storage_view()

        def confirm_retention(policy):
            msg = ctl.set_retention(policy, confirmed=True)  # the user said yes in the dialog
            gr.Info(msg)
            return gr.update(visible=False), msg, storage_view()

        b_retention.click(ask_retention, s_retention, [retention_box, retention_confirm, retention_msg, storage_box])
        r_yes.click(confirm_retention, s_retention, [retention_box, retention_msg, storage_box])
        r_no.click(lambda: (gr.update(visible=False), ctl.app.retention, "Nothing was changed."), None,
                   [retention_box, s_retention, retention_msg])

        # ------------------------------------------------------------------ history
        def history_list(search, sort, selected):
            items = ctl.history(search or "", sort or "newest")
            total = ctl.library.count()
            count = (f"{len(items)} of {total} sessions" if (search or "").strip() else
                     f"{total} session{'s' if total != 1 else ''}")
            return render.history_list_html(items, selected, search or ""), count

        h_list_outputs = [h_list, h_count]
        # .change (not .input): Gradio 6 does not send the textbox's input event in this layout
        h_search.change(history_list, [h_search, h_sort, hist_selected], h_list_outputs,
                        trigger_mode="always_last", show_progress="hidden")
        h_search.submit(history_list, [h_search, h_sort, hist_selected], h_list_outputs, show_progress="hidden")
        h_sort.change(history_list, [h_search, h_sort, hist_selected], h_list_outputs, show_progress="hidden")
        h_refresh.click(history_list, [h_search, h_sort, hist_selected], h_list_outputs)
        tab_hist.select(history_list, [h_search, h_sort, hist_selected], h_list_outputs)

        def show_session(sid, search, sort):
            """Select a session: details panel, title box, fresh export/confirm state."""
            empty = [gr.update(visible=False), gr.update(visible=True), gr.skip(), gr.skip(),
                     gr.update(visible=False), gr.update(visible=False)]
            if not sid:
                return [None, *history_list(search, sort, None), *empty, ""]
            try:
                s = ctl.session(sid)
            except StudioError as exc:
                return [None, *history_list(search, sort, None), *empty, exc.message]
            return [sid, *history_list(search, sort, sid), gr.update(visible=True), gr.update(visible=False),
                    render.session_details_html(s), s.title, gr.update(value=None, visible=False),
                    gr.update(visible=False), ""]

        select_outputs = [hist_selected, h_list, h_count, h_panel, h_empty, h_details, h_title, h_file,
                          h_confirm, h_msg]
        hist_bridge_btn.click(lambda x: x, hist_bridge, hist_pending, js=HIST_BRIDGE_JS).then(
            show_session, [hist_pending, h_search, h_sort], select_outputs)

        def rename(sid, title, search, sort):
            try:
                s = ctl.rename_session(sid, title or "")
            except StudioError as exc:
                _warn(exc)
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            gr.Info("Session renamed.")
            return (render.session_details_html(s), s.title, *history_list(search, sort, sid))

        h_rename.click(rename, [hist_selected, h_title, h_search, h_sort], [h_details, h_title, h_list, h_count])
        h_title.submit(rename, [hist_selected, h_title, h_search, h_sort], [h_details, h_title, h_list, h_count])

        def export(sid, fmt, search, sort):
            try:
                path, msg = ctl.export_session(sid, fmt)
            except StudioError as exc:
                _warn(exc)
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
            gr.Info("Transcript exported.")
            return (gr.update(value=str(path), visible=True), msg, render.session_details_html(ctl.session(sid)),
                    *history_list(search, sort, sid))

        h_export.click(export, [hist_selected, h_format, h_search, h_sort], [h_file, h_msg, h_details, h_list, h_count])

        def open_hist_folder(sid):
            try:
                ctl.open_folder(ctl.session(sid).folder)
            except StudioError as exc:
                _warn(exc)

        h_folder.click(open_hist_folder, hist_selected)

        def ask_delete(kind):
            def fn(sid, search, sort):
                action = ctl.delete_audio if kind == "audio" else ctl.delete_session
                try:
                    msg = action(sid)  # not confirmed: asks unless there is nothing to delete
                except ConfirmationNeeded as exc:
                    return gr.update(visible=True), f"**{exc.message}**", kind, gr.skip(), gr.skip(), gr.skip(), gr.skip()
                except StudioError as exc:
                    _warn(exc)
                    return gr.update(visible=False), gr.skip(), None, gr.skip(), gr.skip(), gr.skip(), gr.skip()
                return (gr.update(visible=False), gr.skip(), None, msg, *history_list(search, sort, sid),
                        details_or_hide(sid))
            return fn

        def details_or_hide(sid):
            try:
                return render.session_details_html(ctl.session(sid))
            except StudioError:
                return ""

        delete_outputs = [h_confirm, h_confirm_msg, hist_pending, h_msg, h_list, h_count, h_details]
        h_del_audio.click(ask_delete("audio"), [hist_selected, h_search, h_sort], delete_outputs)
        h_delete.click(ask_delete("session"), [hist_selected, h_search, h_sort], delete_outputs)

        def confirm_delete(kind, sid, search, sort):
            try:
                if kind == "audio":
                    msg = ctl.delete_audio(sid, confirmed=True)  # the user said yes in the dialog
                elif kind == "session":
                    msg = ctl.delete_session(sid, confirmed=True)
                else:
                    return [gr.update(visible=False)] + [gr.skip()] * 7
            except StudioError as exc:
                _warn(exc)
                return [gr.update(visible=False)] + [gr.skip()] * 7
            gr.Info(msg)
            gone = kind == "session"
            return [gr.update(visible=False), msg, None if gone else sid, *history_list(search, sort, None if gone else sid),
                    gr.update(visible=not gone), gr.update(visible=gone), details_or_hide(sid) if not gone else ""]

        h_yes.click(confirm_delete, [hist_pending, hist_selected, h_search, h_sort],
                    [h_confirm, h_msg, hist_selected, h_list, h_count, h_panel, h_empty, h_details])
        h_no.click(lambda: (gr.update(visible=False), None, "Nothing was deleted."), None,
                   [h_confirm, hist_pending, h_msg])

        def open_hist_in_editor(sid, text, saved, kind):
            try:
                folder = str(ctl.session(sid).folder)
            except StudioError as exc:
                _warn(exc)
                return [gr.skip()] * (EO + 3)
            if _dirty(text, saved):
                return [gr.skip()] * EO + [gr.update(visible=True), folder, gr.skip()]
            return list(load_session(folder, kind)) + [gr.update(visible=False), None,
                                                       gr.update(choices=sessions_choices(), value=folder)]

        h_edit.click(open_hist_in_editor, [hist_selected, editor_box, editor_saved, x_kind],
                     editor_outputs + [unsaved_box, pending_open, session_dd]).then(None, js=switch_tab_js("Edit"))

        # ------------------------------------------------------------------ first load
        def on_load():
            try:
                devs = list(device_updates())
            except StudioError as exc:
                devs = [gr.skip(), gr.skip(), gr.skip(), f'<div class="error">{render.esc(exc.message)}</div>']
            snap = ctl.snapshot()
            return (devs + list(dashboard(snap)) + list(settings_values()) + [gr.update(choices=sessions_choices())]
                    + list(history_list("", "newest", None)))

        demo.load(on_load, None, [mode, system_dd, mic_dd, dev_info, dash_cards, recent,
                                  *settings_outputs, session_dd, *h_list_outputs])
        tab_dash.select(lambda: dashboard(), None, [dash_cards, recent])
    return demo


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=["Ubuntu Sans", "Ubuntu", "Noto Sans", "Noto Sans Arabic", "DejaVu Sans", "sans-serif"],
    font_mono=["Ubuntu Mono", "DejaVu Sans Mono", "monospace"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill_dark="#0f1218",
    block_background_fill_dark="#161b24",
    block_border_color_dark="#2a3242",
    input_background_fill_dark="#1c2230",
    border_color_primary_dark="#2a3242",
    button_secondary_background_fill_dark="#232a38",
    button_secondary_background_fill_hover_dark="#2c3546",
    button_primary_background_fill_dark="#3b6fe0",
    button_primary_background_fill_hover_dark="#4f8cff",
    block_title_text_color_dark="#c9d1df",
    button_cancel_background_fill_dark="#b8323f",
    button_cancel_background_fill_hover_dark="#d23d4b",
    button_cancel_text_color_dark="#ffffff",
    button_cancel_border_color_dark="#b8323f",
)


def launch(ctl: StudioController | None = None, *, port: int = 7860, open_browser: bool = True,
           prevent_thread_lock: bool = False,
           on_quit: Callable[[], None] | None = None) -> tuple[gr.Blocks, StudioController]:
    ctl = ctl or StudioController()
    demo = build_app(ctl, on_quit)
    demo.queue(default_concurrency_limit=4)
    demo.launch(
        server_name="127.0.0.1",  # local only: never reachable from the network
        server_port=port,
        inbrowser=open_browser,
        share=False,
        theme=THEME,
        css=CSS,
        js=FORCE_DARK_JS,
        ssr_mode=False,
        footer_links=[],
        prevent_thread_lock=prevent_thread_lock,
        quiet=True,
        show_error=True,  # an unexpected error is shown to the user, never silently swallowed
    )
    return demo, ctl
