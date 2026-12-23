"""Local Transcription Studio."""

from .privacy import apply_offline_environment

apply_offline_environment()  # before any third-party library is imported

__version__ = "0.1.0"
