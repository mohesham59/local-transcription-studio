"""Pure functions that turn controller snapshots into HTML for the Gradio UI.

Bidirectional text: every transcript line is its own element whose direction
comes from the majority script of that line (``text_direction``), so Arabic
lines read right-to-left and English lines left-to-right, even when an Arabic
sentence starts with an English term; the Unicode bidi algorithm orders the
mixed words inside the line. The timestamp lives in its own LTR cell, so
digits and brackets never get reordered into the text.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from datetime import datetime

from ..app.controller import LiveSnapshot
from ..app.library import SessionSummary
from ..storage import RETENTION, StorageUsage, human_size
from ..transcription.language import text_direction
from ..transcription.result import TranscribedSegment, format_timestamp

#: live segments (objects) or editor/saved segments (dicts with start, end, text)
Segments = Sequence[TranscribedSegment | dict]

STATE_LABELS = {
    "idle": ("Ready", "idle"),
    "recording": ("Recording", "rec"),
    "paused": ("Paused", "paused"),
    "finishing": ("Finishing transcription", "busy"),
    "completed": ("Saved", "done"),
    "cancelled": ("Cancelled", "idle"),
    "cancelling": ("Cancelling", "busy"),
    "failed": ("Failed", "error"),
}

MODEL_LABELS = {
    "idle": "not loaded",
    "loading_model": "loading…",
    "ready": "ready",
    "unavailable": "unavailable",
    "waiting_for_memory": "waiting for free memory",
}


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def duration(seconds: float) -> str:
    return format_timestamp(seconds)


def state_pill(state: str) -> str:
    label, cls = STATE_LABELS.get(state, (state.capitalize(), "idle"))
    return f'<span class="pill pill-{cls}"><span class="dot"></span>{esc(label)}</span>'


def transcript_html(segments: Segments, *, empty_hint: str = "") -> str:
    """Final (committed) segments only; nothing provisional is ever shown here."""
    if not segments:
        hint = empty_hint or "The transcript will appear here, a part at a time, while you record."
        return f'<div class="transcript empty"><p class="hint">{esc(hint)}</p></div>'
    rows = []
    for s in segments:
        start = s["start"] if isinstance(s, dict) else s.start
        text = s["text"] if isinstance(s, dict) else s.text
        flags = (s.get("flags") if isinstance(s, dict) else getattr(s, "flags", ())) or ()
        cls = " low" if "low_confidence" in flags else ""
        title = ' title="Low confidence: please check this line"' if cls else ""
        rows.append(
            f'<div class="seg{cls}"{title}><span class="ts" dir="ltr">{format_timestamp(start)}</span>'
            f'<span class="tx" dir="{text_direction(text)}">{esc(text.strip())}</span></div>'
        )
    return '<div class="transcript">' + "".join(rows) + "</div>"


def editor_preview_html(segments: list[dict], *, dirty: bool, draft_at: datetime | None = None, plain: str = "",
                        timestamped: str = "", lecture: str = "") -> str:
    """How the edited text will read: each line in its own direction (RTL for Arabic sentences,
    LTR for English ones). Also carries the exact export text for the Copy button and a
    ``data-dirty`` flag the page uses to warn before closing with unsaved changes."""
    if dirty and draft_at is not None:
        state = (f'<span class="warn">● Unsaved changes</span> · autosaved as a draft at '
                 f'<span dir="ltr">{draft_at:%H:%M:%S}</span>. Click <b>Save changes</b> to keep them.')
    elif dirty:
        state = '<span class="warn">● Unsaved changes</span>'
    else:
        state = '<span class="ok">✓ All changes saved</span>'
    rows = []
    for seg in segments:
        lines = "".join(f'<div class="ln" dir="{text_direction(line)}">{esc(line) or "&nbsp;"}</div>'
                        for line in seg["text"].split("\n"))
        rows.append(f'<div class="seg"><span class="ts" dir="ltr">{format_timestamp(seg["start"])}</span>'
                    f'<span class="tx">{lines}</span></div>')
    body = "".join(rows) or '<p class="hint">No text yet. Open a session, or type here.</p>'
    return (f'<div class="editor-state" data-dirty="{int(dirty)}">{state}</div>'
            f'<div class="transcript preview">{body}</div>'
            f'<textarea hidden readonly id="copy-plain">{esc(plain)}</textarea>'
            f'<textarea hidden readonly id="copy-timestamped">{esc(timestamped)}</textarea>'
            f'<textarea hidden readonly id="copy-lecture">{esc(lecture)}</textarea>')


def plain_transcript(segments: Segments) -> str:
    out = []
    for s in segments:
        start = s["start"] if isinstance(s, dict) else s.start
        text = s["text"] if isinstance(s, dict) else s.text
        out.append(f"[{format_timestamp(start)}] {text.strip()}")
    return "\n".join(out)


def _meter(name: str, rms_db: float, peak_db: float) -> str:
    pct = max(0.0, min(100.0, (rms_db + 60.0) / 60.0 * 100.0))
    level = "hot" if peak_db > -1.0 else "ok" if rms_db > -45.0 else "low"
    return (f'<div class="meter"><span class="meter-name">{esc(name)}</span>'
            f'<span class="meter-bar"><span class="meter-fill {level}" style="width:{pct:.0f}%"></span></span>'
            f'<span class="meter-db">{rms_db:5.0f} dB</span></div>')


def levels_html(snap: LiveSnapshot) -> str:
    if not snap.levels:
        return ('<div class="meters muted">Audio level appears here while recording.</div>')
    names = {"system": "System audio", "microphone": "Microphone"}
    if snap.state == "paused":
        return '<div class="meters muted">Paused: no audio is being recorded.</div>'
    route = ""
    if snap.output or snap.devices.get("system"):
        recorded = snap.devices.get("system", "").split(": ", 1)[-1]
        route = (f'<div class="route"><span>Sound plays on: <b>{esc(snap.output or "no output device")}</b></span>'
                 f'<span>Recording: <b>{esc(recorded)}</b></span></div>')
    return '<div class="meters">' + "".join(
        _meter(names.get(k, k), *v) for k, v in sorted(snap.levels.items())) + route + "</div>"


def recorder_header_html(snap: LiveSnapshot) -> str:
    return (f'<div class="rec-header">{state_pill(snap.state)}'
            f'<span class="clock" dir="ltr">{duration(snap.recording_s)}</span></div>')


FINAL_BUFFER = {
    "not_yet": "after Stop",
    "processing": "being transcribed…",
    "processed": "processed ✓",
    "not_processed": "not processed (cancelled)",
}


def _status_word(snap: LiveSnapshot) -> tuple[str, str]:
    if snap.state == "completed":
        if snap.outcome == "completed_with_errors" or snap.chunks_failed or snap.ledger_problems:
            return "Completed with errors", "warn"
        return "Completed", "ok"
    return {"recording": ("Recording", ""), "paused": ("Paused", ""), "finishing": ("Finishing: transcribing the rest", ""),
            "cancelled": ("Cancelled", "warn"), "cancelling": ("Cancelling", "warn"),
            "failed": ("Failed", "error")}.get(snap.state, (snap.state.capitalize(), ""))


def chunk_ledger_html(snap: LiveSnapshot) -> str:
    """Every chunk of captured audio accounted for (Phase 12): captured, transcribed, in progress,
    failed, and whether the final buffer (the audio after the last cut) was processed."""
    done = snap.chunks_processed - snap.chunks_failed
    status, cls = _status_word(snap)
    silent = f" ({snap.chunks_silent} with no sound)" if snap.chunks_silent else ""
    rows = [
        ("Audio duration", f'<b dir="ltr">{duration(snap.recording_s)}</b>'),
        ("Captured chunks", f"<b>{snap.chunks_created}</b>"),
        ("Transcribed chunks", f'<b dir="ltr">{done}/{snap.chunks_created}</b>{silent}'),
        ("Still processing", f"<b>{snap.chunks_in_progress}</b>"),
        ("Failed chunks", f'<b class="{"warn" if snap.chunks_failed else ""}">{snap.chunks_failed}</b>'
                          + (" (their audio is saved)" if snap.chunks_failed else "")),
        ("Final audio buffer", esc(FINAL_BUFFER.get(snap.final_buffer, snap.final_buffer))),
        ("Status", f'<b class="{cls}">{esc(status)}</b>'),
    ]
    out = ['<div class="ledger">'] + [
        f'<div class="ledger-row"><span>{label}</span><span>{value}</span></div>' for label, value in rows]
    if snap.sound_without_text:
        places = ", ".join(f'<span dir="ltr">{duration(a)}</span>' for a, _ in snap.sound_without_text[:8])
        more = f" and {len(snap.sound_without_text) - 8} more" if len(snap.sound_without_text) > 8 else ""
        out.append(f'<div class="ledger-note warn">Sound with no text at {places}{more}: listen there; it may be '
                   "skipped words, music or noise.</div>")
    if snap.removed_segments:
        out.append(f'<div class="ledger-note">{snap.removed_segments} recognised piece(s) were kept out of the '
                   "transcript (heard twice where chunks overlap, or a suspected invented line); they are listed in "
                   "<code>removed.jsonl</code> in the session folder.</div>")
    for p in snap.ledger_problems:
        out.append(f'<div class="ledger-note error">Chunk check: {esc(p)}</div>')
    out.append('<div class="ledger-note muted">All chunks transcribed means every part of the audio was '
               "processed. It does not guarantee that every spoken word was recognised correctly.</div>")
    out.append("</div>")
    return "".join(out)


def processing_html(snap: LiveSnapshot) -> str:
    """Recording/processing indicators: what is done, what is waiting, how far behind."""
    if snap.state == "idle":
        return (f'<div class="proc muted">Model: <b>{esc(snap.model)}</b> · parts of ~{snap.chunk_s:.0f} s · '
                "text appears after each part is transcribed (not word by word).</div>")
    items = [f"Model <b>{esc(snap.model)}</b>: {MODEL_LABELS.get(snap.transcription, snap.transcription)}"]
    if snap.language:
        items.append(f"Language: <b>{'Arabic' if snap.language == 'ar' else 'English' if snap.language == 'en' else esc(snap.language)}</b>")
    lines = ['<div class="proc">' + " · ".join(items) + "</div>", chunk_ledger_html(snap)]
    if snap.active and snap.transcription == "waiting_for_memory":
        kept = (f"{snap.backlog_chunks} part(s) ({snap.backlog_s:.0f} s of audio) are waiting in order"
                if snap.backlog_chunks else "Everything recorded is kept in order")
        lines.append(f'<div class="pending">⏳ Not transcribing yet: waiting for free memory. {kept} and will '
                     "be transcribed automatically. Closing other programs helps.</div>")
    elif snap.active and snap.transcription != "unavailable":
        waiting = snap.lag_s
        if snap.backlog_chunks:
            lines.append(f'<div class="pending">⏳ {snap.backlog_chunks} part(s) waiting to be transcribed '
                         f"({snap.backlog_s:.0f} s of audio). Text is about {waiting:.0f} s behind.</div>")
        elif waiting >= 1 and snap.state == "recording":
            lines.append(f'<div class="pending">🎙 Listening… the last {waiting:.0f} s will appear once this '
                         f"part (~{snap.chunk_s:.0f} s) is transcribed.</div>")
        elif snap.state == "finishing":
            lines.append('<div class="pending">⏳ Transcribing the last part…</div>')
    for w in snap.warnings:
        lines.append(f'<div class="warn">⚠ {esc(w)}</div>')
    for e in snap.errors[-3:]:
        lines.append(f'<div class="error">✕ {esc(e)}</div>')
    for n in snap.notes:
        lines.append(f'<div class="ok">ℹ {esc(n)}</div>')
    if snap.state == "completed" and snap.session_dir:
        lines.append(f'<div class="ok">✓ Transcript saved in <code>{esc(str(snap.session_dir))}</code></div>')
    if snap.state == "cancelled" and snap.session_dir and snap.session_dir.exists():
        lines.append(f'<div class="ok">Recording cancelled. Audio and text so far were kept in '
                     f"<code>{esc(str(snap.session_dir))}</code></div>")
    elif snap.state == "cancelled":
        lines.append('<div class="muted">Recording cancelled and discarded.</div>')
    return "".join(lines)


def dashboard_status_html(snap: LiveSnapshot, total_sessions: int) -> str:
    if snap.active:
        detail = f"{duration(snap.recording_s)} recorded · {len(snap.segments)} lines transcribed"
    else:
        detail = "No recording in progress"
    return (
        '<div class="cards">'
        f'<div class="card"><div class="card-label">Status</div><div class="card-value">{state_pill(snap.state)}</div>'
        f'<div class="card-detail">{esc(detail)}</div></div>'
        f'<div class="card"><div class="card-label">Saved sessions</div><div class="card-value big">{total_sessions}</div>'
        '<div class="card-detail">in your history</div></div>'
        f'<div class="card"><div class="card-label">Model</div><div class="card-value">{esc(snap.model)}</div>'
        f'<div class="card-detail">parts of ~{snap.chunk_s:.0f} s</div></div>'
        "</div>"
    )


STATUS_CLASSES = {"completed": "done", "completed_with_errors": "paused", "interrupted": "paused",
                  "recording": "rec", "paused": "paused", "finishing": "busy"}


def _session_row(s: SessionSummary, *, history: bool = False, selected: bool = False) -> str:
    status_cls = "error" if s.missing else STATUS_CLASSES.get(s.status, "idle")
    attrs = (f'class="sess hrow{" selected" if selected else ""}" data-id="{esc(s.id)}" title="Show details"'
             if history else f'class="sess" data-folder="{esc(str(s.folder))}" title="Open in the editor"')
    flags = (" · edited" if s.edited else "") + ("" if s.audio_kept or s.missing else " · no audio")
    text = s.preview or "(no text)"
    return (
        f'<button type="button" {attrs}>'
        f'<span class="sess-date" dir="ltr">{s.created_at:%Y-%m-%d %H:%M}</span>'
        f'<span class="sess-len" dir="ltr">{duration(s.duration_s)}</span>'
        f'<span class="sess-status pill pill-{status_cls}"><span class="dot"></span>{esc(s.status_label)}{flags}</span>'
        f'<span class="sess-lines">{s.segments} lines</span>'
        f'<span class="sess-main"><span class="sess-title" dir="{text_direction(s.title)}">{esc(s.title)}</span>'
        f'<span class="sess-preview" dir="{text_direction(text)}">{esc(text)}</span></span></button>'
    )


def sessions_list_html(sessions: list[SessionSummary]) -> str:
    """Recent sessions as clickable rows (the page script forwards a click to the editor)."""
    if not sessions:
        return ('<div class="sessions empty"><p class="hint">No sessions yet. Press <b>Quick Start Recording</b> '
                "and play a lecture: it will appear here.</p></div>")
    return '<div class="sessions">' + "".join(_session_row(s) for s in sessions) + "</div>"


def history_list_html(sessions: list[SessionSummary], selected: str | None, search: str = "") -> str:
    if not sessions:
        hint = (f"No session title contains “{esc(search)}”." if search.strip()
                else "No sessions yet. Recordings appear here as soon as they start.")
        return f'<div class="sessions empty"><p class="hint">{hint}</p></div>'
    rows = "".join(_session_row(s, history=True, selected=s.id == selected) for s in sessions)
    return f'<div class="sessions history">{rows}</div>'


LANG_SETTING = {"auto": "Auto-detect", "ar": "Arabic mode", "en": "English mode"}
LANG_NAMES = {"ar": "Arabic", "en": "English"}
MODE_NAMES = {"system_only": "System audio only", "system_and_mic": "System audio + Microphone"}


def session_details_html(s: SessionSummary) -> str:
    r = s.record
    end = f"{s.ended_at:%H:%M:%S}" if s.ended_at else "—"
    lang = LANG_SETTING.get(r.language or "", r.language or "—")
    if r.detected_language:
        lang += f" · detected {LANG_NAMES.get(r.detected_language, r.detected_language)}"
    if s.missing:
        audio = '<span class="error">the session folder was deleted outside the app</span>'
    elif s.audio_kept:
        audio = f'<code dir="ltr">{esc(r.audio_path)}</code>'
    else:
        audio = '<span class="muted">not kept</span>'
    rows = [
        ("Recorded", f'<span dir="ltr">{s.created_at:%Y-%m-%d} · {s.created_at:%H:%M:%S} → {end}</span>'),
        ("Duration", f'<span dir="ltr">{duration(s.duration_s)}</span> · {s.segments} lines'),
        ("Audio source", f'{esc(MODE_NAMES.get(r.recording_mode or "", "—"))}'
                         + (f" · {esc(r.audio_source)}" if r.audio_source else "")),
        ("Model · language", f"{esc(r.model or '—')} · {esc(lang)}"),
        ("Status", esc(s.status_label) + (" · edited" if s.edited else "")),
        ("Transcript", f'<code dir="ltr">{esc(r.transcript_path)}</code>' if r.transcript_path
         else '<span class="muted">none yet</span>'),
        ("Audio file", audio),
    ]
    if r.exported_at:
        exported = datetime.fromisoformat(r.exported_at).astimezone()
        rows.append(("Last export", f'<span dir="ltr">{exported:%Y-%m-%d %H:%M}</span>'))
    body = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    return (f'<div class="details"><h3 dir="{text_direction(s.title)}">{esc(s.title)}</h3>'
            f'<dl>{body}</dl><div class="dev-id">id {esc(s.id)}</div></div>')


def storage_html(u: StorageUsage, retention: str) -> str:
    cards = [
        ("Total app storage", human_size(u.total_bytes), "sessions, database and models"),
        ("Saved sessions", str(u.sessions), "in the history"),
        ("Audio", human_size(u.audio_bytes), "recordings (.wav)"),
        ("Transcripts", human_size(u.transcript_bytes), "text, timestamps, segments"),
        ("Models", human_size(u.models_bytes), "downloaded Whisper models"),
        ("Temporary files", human_size(u.temp_bytes), f"{u.temp_files} file(s) that can be removed"),
    ]
    extra = human_size(u.database_bytes + u.other_bytes)
    html_cards = "".join(
        f'<div class="card"><div class="card-label">{k}</div><div class="card-value">{esc(v)}</div>'
        f'<div class="card-detail">{esc(d)}</div></div>' for k, v, d in cards)
    return (f'<div class="cards storage">{html_cards}</div>'
            f'<p class="muted">Database, logs and edit backups: {esc(extra)}. '
            f'Audio retention: <b>{esc(RETENTION.get(retention, retention))}</b>.</p>')


def session_choice_label(s: SessionSummary) -> str:
    return s.label
