"""Installation set-up and health checks (``lts setup`` and ``lts check``).

``install.sh`` runs both; ``run.sh`` runs the check before every start. Each check
returns a status and one plain sentence a beginner can act on.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
from dataclasses import dataclass
from pathlib import Path

from .paths import config_dir, data_dir, models_dir
from .privacy import OFFLINE_ENV

OK, WARN, FAIL = "ok", "warning", "error"
MB = 1024 * 1024
MIN_PYTHON = (3, 11)
FREE_FAIL_MB = 100   # below this the recorder refuses to start (audio/recorder.py)
FREE_WARN_MB = 1024  # about 9 hours of audio


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _free_mb(path: Path) -> int:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free // MB


# ---------------------------------------------------------------------- setup
def setup() -> list[str]:
    """Create the app's folders and its database. Safe to run again: nothing is overwritten."""
    from .app.app_settings import app_settings_path, load_app_settings, save_app_settings
    from .privacy import make_private, use_private_file_permissions
    from .storage.db import SessionDatabase
    from .transcription.settings import vocabulary_path
    from .transcription.vocabulary import Vocabulary

    use_private_file_permissions()
    done = []
    app = load_app_settings()
    for folder in (config_dir(), data_dir(), models_dir(), app.sessions_dir, data_dir() / "logs"):
        if not folder.is_dir():
            folder.mkdir(parents=True, exist_ok=True)
            done.append(f"created {folder}")
    make_private(config_dir(), data_dir())
    if not app_settings_path().exists():
        save_app_settings(app)
        done.append(f"created the settings file {app_settings_path()}")
    if not vocabulary_path().exists():
        Vocabulary().save(vocabulary_path())
        done.append(f"created the vocabulary file {vocabulary_path()}")
    db_path = data_dir() / "sessions.db"
    existed = db_path.exists()
    db = SessionDatabase(db_path)
    try:
        if not existed:
            done.append(f"created the database {db_path}")
        if db.recovered_from is not None:
            done.append(f"the database was damaged: it was moved to {db.recovered_from} and a new one was made")
    finally:
        db.close()
    return done


# ---------------------------------------------------------------------- checks
def check_python() -> Check:
    v = sys.version_info
    status = OK if v[:2] >= MIN_PYTHON else FAIL
    return Check("Python", status, f"{v.major}.{v.minor}.{v.micro}"
                 + ("" if status == OK else f" (needs {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer)"))


def check_media_decoder() -> Check:
    """Media files are decoded with PyAV, which bundles FFmpeg's libraries."""
    try:
        import av
    except ImportError:
        return Check("Media decoder (FFmpeg)", FAIL, "the 'av' package is missing: run ./install.sh again")
    libs = av.library_versions.get("libavcodec")
    system = shutil.which("ffmpeg")
    detail = f"PyAV {av.__version__} with built-in FFmpeg libraries (libavcodec {'.'.join(map(str, libs or ()))})"
    detail += "; system ffmpeg also found" if system else "; no system ffmpeg needed"
    return Check("Media decoder (FFmpeg)", OK, detail)


def check_speech_engine() -> Check:
    try:
        import ctranslate2
        import faster_whisper
    except ImportError as exc:
        return Check("Speech engine", FAIL, f"{exc.name} is missing: run ./install.sh again")
    return Check("Speech engine", OK, f"faster-whisper {faster_whisper.__version__}, "
                 f"CTranslate2 {ctranslate2.__version__} (runs on this computer)")


def check_audio() -> list[Check]:
    from .audio.devices import AudioDeviceManager, detect_backend
    from .errors import StudioError

    try:
        backend = detect_backend()
    except StudioError as exc:
        return [Check("Audio server", FAIL, exc.message)]
    try:
        manager = AudioDeviceManager(backend)
        systems = manager.system_devices()
        mics = manager.microphones(refresh=False)
    except StudioError as exc:
        return [Check("Audio server", FAIL, f"{backend.name}: {exc.message}")]
    checks = [Check("Audio server", OK, f"{backend.name} is running")]
    if not systems:
        checks.append(Check("System audio", FAIL, "no output device to record from: enable speakers, "
                            "headphones or HDMI in Settings › Sound"))
    else:
        try:
            default = manager.default_system_device(refresh=False).label
        except StudioError:
            default = systems[0].label
        default = default.split(": ", 1)[-1]  # labels start with "System audio: "
        checks.append(Check("System audio", OK, f"{len(systems)} source(s); default: {default}"))
    checks.append(Check("Microphone", OK if mics else WARN,
                        f"{len(mics)} found (only recorded when you choose it)" if mics
                        else "none found (only needed for 'System audio + microphone')"))
    return checks


def check_disk() -> Check:
    from .app.app_settings import load_app_settings

    folder = load_app_settings().sessions_dir
    free = _free_mb(folder)
    if free < FREE_FAIL_MB:
        return Check("Disk space", FAIL, f"only {free} MB free for recordings in {folder}; free some space")
    hours = free / 115
    status = OK if free >= FREE_WARN_MB else WARN
    return Check("Disk space", status, f"{free / 1024:.1f} GB free for recordings (about {hours:.0f} hours of audio)")


def check_database() -> Check:
    from .storage.db import SessionDatabase

    path = data_dir() / "sessions.db"
    if not path.exists():
        return Check("Database", WARN, f"{path} does not exist yet: it is created on first start (or by lts setup)")
    try:
        db = SessionDatabase(path)
        try:
            n = db.count()
            moved = db.recovered_from
        finally:
            db.close()
    except Exception as exc:  # any database problem is reported, never raised, by a health check
        return Check("Database", FAIL, f"{path} cannot be opened: {exc}")
    if moved is not None:
        return Check("Database", WARN, f"was damaged; moved to {moved} and a new one was made")
    return Check("Database", OK, f"{n} session(s) in {path}")


def check_models() -> Check:
    from .transcription.models import CATALOGUE, ModelManager, canonical_name
    from .transcription.settings import load_settings

    mm = ModelManager()
    have = mm.downloaded()
    chosen = canonical_name(load_settings().model)
    size = CATALOGUE[chosen].download_mb if chosen in CATALOGUE else None
    how = f"download it once, while online: .venv/bin/lts models download {chosen}" + \
        (f" (about {size} MB)" if size else "")
    if not have:
        return Check("Speech models", WARN, f"none downloaded yet in {mm.root}. Recording needs one: {how}")
    if chosen not in have:
        return Check("Speech models", WARN, f"the model chosen in Settings, '{chosen}', is not downloaded: {how}, "
                     f"or choose one you have in Settings ({', '.join(have)})")
    return Check("Speech models", OK, f"using '{chosen}'; downloaded: " + ", ".join(have) + f" (in {mm.root})")


def check_refinement() -> Check:
    """Transcript refinement: Ollama is only needed when the local-model step is chosen in Settings."""
    from .app.app_settings import load_app_settings

    app = load_app_settings()
    if not app.refinement:
        return Check("Refinement", OK, "off (raw transcript only); Ollama is not needed")
    if app.refine_engine != "terms_llm":
        return Check("Refinement", OK, "technical terms only; Ollama is not needed")
    from .refine.ollama import PREFERRED_MODELS, OllamaClient, OllamaError

    client = OllamaClient()
    try:
        models = [m.name for m in client.models()]
    except OllamaError:
        return Check("Refinement", WARN, "the local-model step is chosen but Ollama is not running at "
                     f"{client.url}. Start it (sudo systemctl start ollama) or choose 'Technical terms only'. "
                     "Until then only the terms step is applied.")
    wanted = app.ollama_model or next((m for m in PREFERRED_MODELS if m in models), models[0] if models else "")
    if not wanted or wanted not in models:
        return Check("Refinement", WARN, f"Ollama runs, but the model '{wanted or '-'}' is not installed "
                     f"(installed: {', '.join(models) or 'none'}). Install one with: ollama pull <model>")
    return Check("Refinement", OK, f"local model '{wanted}' via Ollama at {client.url}")


def check_privacy() -> Check:
    def flag(value: str | None) -> bool | None:
        v = (value or "").strip().lower()
        return True if v in ("1", "true", "yes", "on") else False if v in ("0", "false", "no", "off") else None

    # compare meanings: libraries may rewrite "1" as "True" (huggingface_hub does)
    wrong = [k for k, v in OFFLINE_ENV.items() if flag(os.environ.get(k)) != flag(v)]
    if wrong:
        return Check("Privacy switches", FAIL, "not applied: " + ", ".join(wrong))
    return Check("Privacy switches", OK, "telemetry and analytics of all libraries turned off")


def check_port(port: int) -> Check:
    from .instance import read_lock_info

    running = read_lock_info()
    if running:
        return Check("Local address", OK, f"the app is already running at {running.get('url', '?')} "
                     f"(process {running.get('pid')})")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return Check("Local address", FAIL, f"port {port} is used by another program; set another "
                         "port with LTS_PORT in the .env file")
    return Check("Local address", OK, f"http://127.0.0.1:{port} is free (only this computer can open it)")


def run_checks(port: int | None = None) -> list[Check]:
    checks = [check_python(), check_privacy(), check_media_decoder(), check_speech_engine()]
    checks += check_audio()
    checks += [check_disk(), check_database(), check_models(), check_refinement()]
    if port is not None:
        checks.append(check_port(port))
    return checks
