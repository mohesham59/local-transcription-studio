"""Command-line tools for checking audio capture (``lts devices``, ``lts record``)."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .audio.devices import AudioDeviceManager, DeviceKind
from .audio.recorder import AudioRecordingManager, RecorderState, RecordingMode
from .errors import StudioError

DEFAULT_PORT = 7860

if TYPE_CHECKING:  # annotations only (heavy modules are imported lazily by each command)
    from .pipeline.session import PipelineEvent
    from .transcription.result import TranscribedSegment


def _meter(db: float, width: int = 30) -> str:
    filled = max(0, min(width, int((db + 60) / 60 * width)))
    return "█" * filled + "·" * (width - filled)


def cmd_devices(args: argparse.Namespace) -> int:
    mgr = AudioDeviceManager()
    snap = mgr.refresh()
    print(f"Backend: {mgr.backend.name}")
    now = snap.current_output
    print(f"Sound plays on: {now.output_text if now else snap.default_sink or 'no output device'}")
    print(f"Default output: {snap.default_sink}   Default input: {snap.default_source}\n")
    groups = [
        ("System audio (output monitors) — recommended", DeviceKind.SYSTEM_MONITOR),
        ("Virtual sources", DeviceKind.VIRTUAL_SOURCE),
        ("Microphones (only used in 'system + mic' mode)", DeviceKind.MICROPHONE),
    ]
    for title, kind in groups:
        items = [d for d in snap.devices if d.kind is kind]
        if not items:
            continue
        print(title)
        for d in items:
            star = "*" if d.is_default and not d.follow_default else " "
            name = d.output_text if kind is DeviceKind.SYSTEM_MONITOR and not d.follow_default else d.description
            print(f"  {star} {name}")
            print(f"      id: {d.id}")
        print()
    if snap.loopback_nodes:
        print("Note: loopback nodes present:", ", ".join(snap.loopback_nodes))
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    mgr = AudioDeviceManager()
    system = mgr.get(args.device) if args.device else mgr.default_system_device()
    mode = RecordingMode.SYSTEM_AND_MIC if args.mic is not None else RecordingMode.SYSTEM_ONLY
    mic = None
    if args.mic:
        mic = mgr.get(args.mic)
    rec = AudioRecordingManager(mgr)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    st = rec.start(Path(args.out), mode=mode, system_device=system, mic_device=mic)
    for name, label in st.devices.items():
        print(f"{name:>10}: {label}")
    for w in st.warnings:
        print("WARNING:", w)
    print("Recording… press Ctrl+C to stop" + (f" (auto-stop after {args.seconds}s)" if args.seconds else ""))
    started = time.monotonic()
    paused_once = False
    while not stop.is_set():
        time.sleep(0.5)
        st = rec.status()
        if st.state is RecorderState.ERROR:
            print("\nERROR:", st.error)
            break
        if args.pause_test and not paused_once and st.duration_s >= args.seconds / 3:
            rec.pause(); print("\n[paused 2s]"); time.sleep(2); rec.resume(); paused_once = True
        lv = "  ".join(f"{n}: {_meter(r.rms_db, 20)} {r.rms_db:6.1f} dBFS" for n, r in st.levels.items())
        print(f"\r{st.state.value:9} {st.duration_s:7.1f}s  {lv}", end="", flush=True)
        if args.seconds and time.monotonic() - started >= args.seconds:
            break
    st = rec.stop()
    print(f"\nStopped. state={st.state.value} duration={st.duration_s:.1f}s")
    for name, paths in st.files.items():
        for p in paths:
            print(f"  {name}: {p} ({p.stat().st_size / 1e6:.2f} MB)")
    for w in st.warnings:
        print("WARNING:", w)
    return 0 if st.state is RecorderState.STOPPED else 1


def cmd_models(args: argparse.Namespace) -> int:
    from .system_info import available_memory_mb, cuda_device_count
    from .transcription.models import CATALOGUE, ModelManager, recommend_model

    mm = ModelManager()
    if args.action == "download":
        print(f"Downloading {args.name} to {mm.path(args.name)} …")
        mm.download(args.name)
        print("Done.")
        return 0
    if args.action == "delete":
        mm.delete(args.name)
        print(f"Deleted {args.name}.")
        return 0
    rec = recommend_model(available_memory_mb(), cuda_device_count())
    print(f"Models folder: {mm.root}\n")
    print(f"  {'model':16} {'download':>9} {'RAM':>8}  {'Arabic':7} status")
    for name, info in CATALOGUE.items():
        status = f"downloaded ({mm.size_on_disk_mb(name)} MB)" if mm.is_downloaded(name) else "not downloaded"
        star = " ← recommended" if name == rec else ""
        print(f"  {name:16} {info.download_mb:>6} MB {info.ram_mb:>5} MB  {info.arabic_quality:7} {status}{star}")
    print("\nDownload one with: lts models download NAME")
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    import json

    from .transcription.engine import TranscriptionEngine
    from .transcription.result import format_timestamp
    from .transcription.settings import load_settings, vocabulary_path
    from .transcription.vocabulary import Vocabulary

    settings = load_settings()
    changes = {k: v for k, v in dict(model=args.model, language=args.language, device=args.device,
                                       compute_type=args.compute_type, beam_size=args.beam_size,
                                       vocabulary=args.vocabulary).items() if v is not None}
    settings = settings.with_(**changes)
    if not Path(args.file).is_file():  # before spending seconds and memory on the model
        raise FileNotFoundError(f"Audio file not found: {args.file}")
    engine = TranscriptionEngine(settings, Vocabulary.load(vocabulary_path()))
    info = engine.load()
    print(f"Model {info.model} on {info.device}/{info.compute_type}, {info.cpu_threads} threads "
          f"(loaded in {info.load_seconds:.1f}s)", file=sys.stderr)

    def show(seg: TranscribedSegment) -> None:
        print(f"[{format_timestamp(seg.start)} → {format_timestamp(seg.end)}] {seg.text}", flush=True)

    def progress(done: float, total: float) -> None:
        print(f"  … {done / total * 100:5.1f}%", file=sys.stderr, flush=True)

    res = engine.transcribe_file(args.file, on_segment=show, progress=progress)
    print(f"\nLanguage: {res.language} ({res.language_reason}); {res.duration:.1f}s of audio in "
          f"{res.processing_time:.1f}s (real-time factor {res.real_time_factor:.2f}); "
          f"{len(res.dropped_segments)} suspected hallucination(s) removed", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(res.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON written to {args.json}", file=sys.stderr)
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    """Create the app's folders, settings, vocabulary and database (safe to repeat)."""
    from .doctor import setup

    done = setup()
    print("\n".join(f"  {line}" for line in done) or "  everything was already in place")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Health check: exit 0 if the app can run, 1 if something must be fixed first."""
    from .doctor import FAIL, OK, run_checks

    port = gui_port(args.port) if args.port is not None or not args.no_port else None
    checks = run_checks(port)
    mark = {OK: "  OK  ", FAIL: " FAIL "}
    for c in checks:
        if args.quiet and c.status == OK:
            continue
        print(f"[{mark.get(c.status, ' WARN ')}] {c.name}: {c.detail}")
    failed = [c for c in checks if c.status == FAIL]
    if not args.quiet:
        print("\nAll required checks passed." if not failed else f"\n{len(failed)} problem(s) must be fixed first.")
    return 1 if failed else 0


def cmd_vocab(args: argparse.Namespace) -> int:
    from .transcription.settings import vocabulary_path
    from .transcription.vocabulary import Vocabulary

    path = vocabulary_path()
    if args.reset or not path.exists():
        Vocabulary().save(path)
    print(f"Vocabulary file: {path}  (edit it with any text editor)\n")
    print(path.read_text(encoding="utf-8"))
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    """Progressive transcription of system audio in the terminal."""
    from .paths import data_dir
    from .pipeline import ChunkerConfig, LiveTranscriptionSession, PipelineConfig, find_interrupted, recover
    from .transcription.engine import TranscriptionEngine
    from .transcription.result import format_timestamp
    from .transcription.settings import load_settings, vocabulary_path
    from .transcription.vocabulary import Vocabulary

    from .instance import AlreadyRunning, InstanceLock

    try:  # the GUI's sessions live here too: never "recover" a session it is recording
        lock = InstanceLock().acquire(command="lts live")  # noqa: F841 - held until the process ends
    except AlreadyRunning as exc:
        print(exc, file=sys.stderr)
        return 1
    root = Path(args.sessions or data_dir() / "sessions")
    for folder in find_interrupted(root):
        r = recover(folder)
        print(f"Recovered interrupted session {folder.name}: {r.segments} segments, audio kept "
              f"(transcribed up to {r.transcribed_until:.0f}s).", file=sys.stderr)
    settings = load_settings()
    changes = {k: v for k, v in dict(model=args.model, language=args.language).items() if v}
    settings = settings.with_(**changes)
    t = args.chunk
    cfg = PipelineConfig(chunker=ChunkerConfig(target_s=t, min_s=max(2.0, t * 0.5), max_s=min(30.0, t * 1.6)))
    mgr = AudioDeviceManager()
    system = mgr.get(args.device) if args.device else mgr.default_system_device()
    session = LiveTranscriptionSession(AudioRecordingManager(mgr), TranscriptionEngine(settings, Vocabulary.load(
        vocabulary_path())), root, cfg)

    def on_event(ev: PipelineEvent) -> None:
        if ev.kind == "segments":
            for s in ev.data:
                print(f"\r\033[K[{format_timestamp(s.start)}] {s.text}", flush=True)
        elif ev.kind == "error":
            print(f"\r\033[KERROR: {ev.data}", flush=True)

    session.subscribe(on_event)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # Ctrl+C, kill, logout: stop and save
        signal.signal(sig, lambda *_: stop.set())
    session.start(system_device=system)
    print(f"Live transcription of {system.label} (chunks ~{t:.0f}s, text appears after each chunk). "
          "Ctrl+C to stop.", file=sys.stderr)
    started = time.monotonic()
    while not stop.is_set() and session.status().state in ("recording", "paused"):
        time.sleep(0.5)
        st = session.status()
        print(f"\r\033[K  {st.state} {format_timestamp(st.recording_s)} | model {st.transcription} | "
              f"chunks {st.chunks_processed}/{st.chunks_created} | backlog {st.backlog_chunks} ({st.backlog_s:.0f}s) | "
              f"behind {st.lag_s:.0f}s", end="", file=sys.stderr, flush=True)
        if args.seconds and time.monotonic() - started >= args.seconds:
            break
    print("\r\033[KStopping: transcribing the remaining audio…", file=sys.stderr)
    st = session.stop()
    print(f"Audio duration: {format_timestamp(st.recording_s)}\n"
          f"Captured chunks: {st.chunks_created}\n"
          f"Transcribed chunks: {st.chunks_transcribed}/{st.chunks_created}"
          + (f" ({st.chunks_silent} with no sound)" if st.chunks_silent else "") + "\n"
          f"Failed chunks: {st.chunks_failed}\n"
          f"Final audio buffer: {'processed' if st.final_buffer == 'processed' else 'NOT processed'}\n"
          f"Status: {'Completed' if st.outcome == 'completed' else 'Completed with errors'}", file=sys.stderr)
    for a, b in st.sound_without_text:
        print(f"  sound with no text at {format_timestamp(a)}-{format_timestamp(b)}: listen there", file=sys.stderr)
    for p in st.ledger_problems:
        print(f"  chunk check: {p}", file=sys.stderr)
    print(f"{st.segments} segments, real-time factor {st.real_time_factor:.2f}. "
          "(All chunks transcribed does not guarantee every word was recognised correctly.)\n"
          f"Saved in {st.session_dir}", file=sys.stderr)
    return 0 if st.state == "completed" and st.outcome == "completed" else 1


def _remove_temp_copies() -> None:
    """Gradio's copies of exported files are only needed for the download link."""
    import shutil

    from .privacy import private_temp_dir

    shutil.rmtree(private_temp_dir(), ignore_errors=True)


def cmd_gui(args: argparse.Namespace) -> int:
    """Open the desktop GUI in the browser (local only, offline)."""
    args.port = gui_port(args.port)
    from .instance import AlreadyRunning, InstanceLock
    from .ui.app import launch

    try:
        lock = InstanceLock().acquire(url=f"http://127.0.0.1:{args.port}")
    except AlreadyRunning as exc:
        print(exc, file=sys.stderr)
        if exc.info.get("url") and not args.no_browser:
            import webbrowser

            webbrowser.open(exc.info["url"])  # bring the user to the copy that is running
        return 1
    quit_event = threading.Event()
    try:
        demo, ctl = launch(port=args.port, open_browser=not args.no_browser, prevent_thread_lock=True,
                           on_quit=quit_event.set)
    except OSError as exc:  # e.g. the port is taken by another program
        lock.release()
        raise OSError(f"Could not start the app on port {args.port}: {exc}. Another program may be using "
                      f"this port; choose another with --port or LTS_PORT.") from exc
    print(f"Local Transcription Studio is running at http://127.0.0.1:{args.port}", file=sys.stderr)
    print("Quit with the Quit button in the app, or press Ctrl+C here.", file=sys.stderr)
    # Ctrl+C, closing the terminal or logging out: finish and save a running recording first
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: quit_event.set())
    # Wake up regularly: a signal delivered to one of the worker threads only sets a flag, and
    # Python runs the handler when the main thread next executes. An untimed wait() could
    # sleep through SIGTERM forever while recording (found in Phase 8 testing).
    while not quit_event.wait(0.25):
        pass
    if ctl.snapshot().active:
        print("Closing: the running recording is stopped and saved first…", file=sys.stderr)
    ctl.shutdown()
    demo.close()
    _remove_temp_copies()
    lock.release()
    return 0


def _port(value: str) -> int:
    """A local port number from 1024 to 65535 (ports below 1024 need root)."""
    try:
        port = int(value)
    except ValueError:
        port = 0
    if not 1024 <= port <= 65535:
        raise ValueError(f"invalid port {value!r}: use a number from 1024 to 65535")
    return port


_port.__name__ = "port"  # argparse names the type in its error message


def gui_port(arg: int | None) -> int:
    """--port, else $LTS_PORT, else 7860."""
    if arg is not None:
        return arg
    env = os.environ.get("LTS_PORT", "").strip()
    try:
        return _port(env) if env else DEFAULT_PORT
    except ValueError as exc:
        raise ValueError(f"LTS_PORT: {exc}") from None


def main(argv: list[str] | None = None) -> int:
    from .privacy import use_private_file_permissions

    use_private_file_permissions()  # recordings and transcripts: owner only
    p = argparse.ArgumentParser(prog="lts", description="Local Transcription Studio tools")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices", help="list capture devices").set_defaults(fn=cmd_devices)
    r = sub.add_parser("record", help="record system audio to WAV")
    r.add_argument("--out", default="recordings/test", help="output directory")
    r.add_argument("--seconds", type=float, default=0, help="stop automatically after N seconds")
    r.add_argument("--device", help="system audio device id (default: current output monitor)")
    r.add_argument("--mic", nargs="?", const="", default=None,
                   help="also record a microphone; optional device id (default mic if omitted)")
    r.add_argument("--pause-test", action="store_true", help="pause for 2 s a third of the way through")
    r.set_defaults(fn=cmd_record)
    m = sub.add_parser("models", help="list, download or delete Whisper models")
    m.add_argument("action", nargs="?", choices=["list", "download", "delete"], default="list")
    m.add_argument("name", nargs="?")
    m.set_defaults(fn=cmd_models)
    t = sub.add_parser("transcribe", help="transcribe an audio/video file")
    t.add_argument("file")
    t.add_argument("--model")
    t.add_argument("--language", choices=["auto", "ar", "en"])
    t.add_argument("--device", choices=["auto", "cpu", "cuda"])
    t.add_argument("--compute-type")
    t.add_argument("--beam-size", type=int)
    t.add_argument("--vocabulary", choices=["off", "hotwords", "prompt", "both"])
    t.add_argument("--json", help="write structured segments to this JSON file")
    t.set_defaults(fn=cmd_transcribe)
    g = sub.add_parser("gui", help="open the application window (in your browser)")
    g.add_argument("--port", type=_port, default=None,
                   help="local port of the app (default: $LTS_PORT, else 7860); the app is only "
                        "reachable from this computer, at http://127.0.0.1:PORT")
    g.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    g.set_defaults(fn=cmd_gui)
    lv = sub.add_parser("live", help="record system audio and transcribe it progressively")
    lv.add_argument("--seconds", type=float, default=0, help="stop automatically after N seconds")
    lv.add_argument("--chunk", type=float, default=15.0, help="target chunk length in seconds (default 15)")
    lv.add_argument("--model")
    lv.add_argument("--language", choices=["auto", "ar", "en"])
    lv.add_argument("--device", help="system audio device id (lts devices)")
    lv.add_argument("--sessions", help="folder for session data")
    lv.set_defaults(fn=cmd_live)
    sp = sub.add_parser("setup", help="create the app's folders and database (install.sh runs this)")
    sp.set_defaults(fn=cmd_setup)
    ck = sub.add_parser("check", help="check that everything the app needs is in place")
    ck.add_argument("--port", type=_port, default=None, help="also check this local port (default: $LTS_PORT or 7860)")
    ck.add_argument("--no-port", action="store_true", help="skip the port check")
    ck.add_argument("--quiet", action="store_true", help="print only warnings and problems")
    ck.set_defaults(fn=cmd_check)
    v = sub.add_parser("vocab", help="show (and create) the editable vocabulary file")
    v.add_argument("--reset", action="store_true", help="restore the default vocabulary")
    v.set_defaults(fn=cmd_vocab)
    args = p.parse_args(argv)
    if args.cmd == "models" and args.action in ("download", "delete") and not args.name:
        p.error("give a model name, e.g. lts models download small")
    from .logsetup import configure_logging

    configure_logging(verbose=args.verbose)
    try:
        return args.fn(args)
    except StudioError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        if exc.detail and args.verbose:
            print(f"  detail: {exc.detail}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:  # unreadable input file, full disk...: a message, not a traceback
        if args.verbose:
            raise
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
