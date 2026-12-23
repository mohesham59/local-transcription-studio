"""Offline-only switches for the third-party libraries the app uses.

The app itself never contacts the network (models load with ``local_files_only``,
Gradio listens on 127.0.0.1 only). Some dependencies, however, phone home by
default. Measured on 2026-12-23 with ``strace -e connect``: ONNX Runtime 1.32
(used by faster-whisper's voice-activity detector) sent usage events over HTTPS to
``mobile.events.data.microsoft.com`` within a minute of transcribing. These
variables switch that and similar reporting off. They must be set before the
libraries are imported, which is why this runs from the package ``__init__``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

#: Forced values (not defaults): an offline app should not inherit telemetry from the environment.
OFFLINE_ENV = {
    "ORT_DISABLE_TELEMETRY": "1",          # ONNX Runtime 1DS telemetry (Microsoft)
    "GRADIO_ANALYTICS_ENABLED": "False",   # Gradio usage analytics
    "HF_HUB_DISABLE_TELEMETRY": "1",       # Hugging Face Hub (only used by explicit model downloads)
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # never send a stored HF token with a model download
    "DO_NOT_TRACK": "1",                   # honoured by several libraries
}


def private_temp_dir() -> Path:
    """Per-user folder for Gradio's copies of downloaded files (exports).

    Gradio's default is the shared ``/tmp/gradio``, where the copies were readable by
    other users and never deleted (found in Phase 8). ``$XDG_RUNTIME_DIR`` is the
    user's own 0700 tmpfs, emptied at logout; the fallback is under ``~/.cache``.
    """
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(runtime) if runtime and os.access(runtime, os.W_OK) else Path.home() / ".cache"
    return base / "local-transcription-studio" / "tmp"


LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def apply_offline_environment() -> None:
    os.environ.update(OFFLINE_ENV)
    os.environ["GRADIO_TEMP_DIR"] = str(private_temp_dir())
    # The app talks to itself on 127.0.0.1 (Gradio checks its own address at start). With a
    # system proxy configured, that local traffic must never be sent to the proxy.
    for var in ("NO_PROXY", "no_proxy"):
        have = [h.strip() for h in os.environ.get(var, "").split(",") if h.strip()]
        os.environ[var] = ",".join(have + [h for h in LOCAL_HOSTS if h not in have])


def disable_onnxruntime_telemetry() -> None:
    """Second switch, at run time, once ONNX Runtime is loaded anyway (called when a model loads)."""
    try:
        import onnxruntime

        onnxruntime.disable_telemetry_events()
    except Exception as exc:  # noqa: BLE001 - optional library / older versions
        log.debug("could not call onnxruntime.disable_telemetry_events: %s", exc)


#: Recordings and transcripts are personal: files the app creates are readable by
#: the user only (0600 files, 0700 folders), whatever the desktop's umask is.
PRIVATE_UMASK = 0o077


def use_private_file_permissions() -> None:
    os.umask(PRIVATE_UMASK)


def make_private(*folders) -> int:
    """Restrict app-owned folders created before this was in place (0700). Returns how many changed.

    Only the folder itself is changed: without search permission on it, nobody else
    can open anything inside, so its files need not be touched one by one.
    """
    changed = 0
    for folder in folders:
        try:
            mode = os.stat(folder).st_mode & 0o777
            if mode & 0o077:
                os.chmod(folder, mode & 0o700)
                changed += 1
        except OSError:
            continue
    return changed
