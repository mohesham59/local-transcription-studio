"""XDG locations for configuration, data and models."""

from __future__ import annotations

import os
from pathlib import Path

APP = "local-transcription-studio"


def _xdg(var: str, default: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / default) / APP


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config")


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


def models_dir() -> Path:
    return Path(os.environ.get("LTS_MODELS_DIR") or data_dir() / "models")
