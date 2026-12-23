"""Transcription settings (persisted as JSON, editable from the UI later)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from enum import Enum
from pathlib import Path

from ..errors import SettingsError
from ..paths import config_dir
from .models import DEFAULT_MODEL, canonical_name

DEVICES = ("auto", "cpu", "cuda")
COMPUTE_TYPES = ("auto", "int8", "int8_float32", "int8_float16", "float16", "float32")


class LanguageMode(str, Enum):
    AUTO = "auto"
    ARABIC = "ar"
    ENGLISH = "en"


class VocabularyMode(str, Enum):
    OFF = "off"
    HOTWORDS = "hotwords"  # term list re-sent with every 30 s window
    PROMPT = "prompt"  # style sentence for the first window only
    BOTH = "both"


@dataclass(frozen=True)
class TranscriptionSettings:
    model: str = DEFAULT_MODEL
    device: str = "auto"
    compute_type: str = "auto"
    cpu_threads: int = 0  # 0 = number of physical cores
    language: LanguageMode = LanguageMode.AUTO
    # Auto mode: when Arabic is at least this probable relative to English,
    # Arabic is used. Forcing English on Arabic speech makes Whisper translate.
    arabic_bias: float = 0.15
    # Auto mode only chooses among these; an empty tuple allows any language.
    auto_languages: tuple[str, ...] = ("ar", "en")
    vocabulary: VocabularyMode = VocabularyMode.HOTWORDS
    beam_size: int = 5
    vad: bool = True
    # Word alignment gives accurate segment starts when a chunk begins mid-sentence
    # (measured: 5.5 s error without, 0.1 s with) for ~8 % more processing time.
    word_timestamps: bool = True
    condition_on_previous_text: bool = True
    drop_hallucinations: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", canonical_name(self.model))
        object.__setattr__(self, "language", LanguageMode(self.language))
        object.__setattr__(self, "vocabulary", VocabularyMode(self.vocabulary))
        object.__setattr__(self, "auto_languages", tuple(self.auto_languages or ()))
        if self.device not in DEVICES:
            raise SettingsError(f"Device must be one of {', '.join(DEVICES)}.")
        if self.compute_type not in COMPUTE_TYPES:
            raise SettingsError(f"Compute type must be one of {', '.join(COMPUTE_TYPES)}.")
        if not 1 <= self.beam_size <= 10:
            raise SettingsError("Beam size must be between 1 and 10.")
        if self.cpu_threads < 0:
            raise SettingsError("CPU threads cannot be negative.")
        if not 0.0 <= self.arabic_bias <= 1.0:
            raise SettingsError("Arabic bias must be between 0 and 1.")

    def with_(self, **changes) -> "TranscriptionSettings":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["language"] = self.language.value
        d["vocabulary"] = self.vocabulary.value
        d["auto_languages"] = list(self.auto_languages)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "TranscriptionSettings":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def settings_path() -> Path:
    return config_dir() / "transcription.json"


def vocabulary_path() -> Path:
    return config_dir() / "vocabulary.txt"


def load_settings(path: Path | None = None) -> TranscriptionSettings:
    path = path or settings_path()
    if not path.exists():
        return TranscriptionSettings()
    try:
        return TranscriptionSettings.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise SettingsError(f"The settings file {path} is invalid; delete it to restore defaults.", detail=str(exc)) from exc


def save_settings(settings: TranscriptionSettings, path: Path | None = None) -> None:
    path = path or settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
