"""Local, offline transcription with Faster-Whisper."""

from .engine import TranscriptionEngine
from .models import CATALOGUE, ModelManager
from .result import TranscribedSegment, TranscriptionResult
from .settings import LanguageMode, TranscriptionSettings, VocabularyMode, load_settings, save_settings
from .vocabulary import Vocabulary

__all__ = [
    "CATALOGUE",
    "LanguageMode",
    "ModelManager",
    "TranscribedSegment",
    "TranscriptionEngine",
    "TranscriptionResult",
    "TranscriptionSettings",
    "Vocabulary",
    "VocabularyMode",
    "load_settings",
    "save_settings",
]
