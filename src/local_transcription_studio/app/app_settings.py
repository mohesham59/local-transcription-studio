"""Application-level preferences (not transcription): chunk length, output folder, recording mode."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from ..errors import SettingsError
from ..paths import config_dir, data_dir

log = logging.getLogger(__name__)

CHUNK_MIN_S, CHUNK_MAX_S = 8.0, 25.0


@dataclass(frozen=True)
class AppSettings:
    chunk_s: float = 15.0  # target chunk length (see docs/PIPELINE.md for the measured trade-off)
    output_dir: str = ""  # "" = default data folder
    recording_mode: str = "system_only"  # system_only | system_and_mic
    system_device_id: str | None = None  # None = current default output
    mic_device_id: str | None = None
    autoscroll: bool = True
    retention: str = "keep_audio"  # keep_audio | transcripts_only | delete_after_export (see storage.manager)
    export_dir: str = ""  # "" = ~/Documents/Transcripts
    # Transcript refinement (Phase 10, see docs/REFINEMENT.md)
    refinement: bool = True  # off: views and exports use the raw transcript only
    refine_engine: str = "terms"  # terms | terms_llm
    ollama_model: str = ""  # "" = the preferred installed model
    speaker_label: str = "Speaker"  # header of the lecture export: "<label>'s audio:"

    def __post_init__(self) -> None:
        if not CHUNK_MIN_S <= float(self.chunk_s) <= CHUNK_MAX_S:
            raise SettingsError(f"Chunk duration must be between {CHUNK_MIN_S:.0f} and {CHUNK_MAX_S:.0f} seconds.")
        if self.recording_mode not in ("system_only", "system_and_mic"):
            raise SettingsError(f"Unknown recording mode: {self.recording_mode}")
        if self.retention not in ("keep_audio", "transcripts_only", "delete_after_export"):
            raise SettingsError(f"Unknown audio retention setting: {self.retention}")
        if self.refine_engine not in ("terms", "terms_llm"):
            raise SettingsError(f"Unknown refinement engine: {self.refine_engine}")
        if len(self.speaker_label) > 80 or "\n" in self.speaker_label:
            raise SettingsError("The speaker name must be one line of at most 80 characters.")

    @property
    def sessions_dir(self) -> Path:
        return Path(self.output_dir).expanduser() if self.output_dir else data_dir() / "sessions"

    @property
    def exports_dir(self) -> Path:
        return Path(self.export_dir).expanduser() if self.export_dir else Path.home() / "Documents" / "Transcripts"

    def with_(self, **changes) -> "AppSettings":
        return AppSettings(**{**asdict(self), **changes})


def check_output_dir(path: str, default: Path | None = None) -> Path:
    """Validate (and create) an output folder; raises SettingsError with a readable reason."""
    if not path.strip():
        p = default or data_dir() / "sessions"
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = Path(path.strip()).expanduser()
    if not p.is_absolute():
        raise SettingsError("Please enter a full folder path, for example /home/you/Transcripts.")
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SettingsError(f"Cannot create the folder {p}: {exc.strerror}.") from exc
    if not os.access(p, os.W_OK):
        raise SettingsError(f"The folder {p} is not writable.")
    return p


def app_settings_path() -> Path:
    return config_dir() / "app.json"


def load_app_settings(path: Path | None = None) -> AppSettings:
    path = path or app_settings_path()
    if not path.exists():
        return AppSettings()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(AppSettings)}
        return AppSettings(**{k: v for k, v in data.items() if k in known})
    except (ValueError, TypeError, SettingsError) as exc:
        log.warning("ignoring invalid app settings %s: %s", path, exc)
        return AppSettings()


def save_app_settings(settings: AppSettings, path: Path | None = None) -> None:
    path = path or app_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    tmp.replace(path)
