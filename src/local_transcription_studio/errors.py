"""Application exception hierarchy.

Every error carries a message written for the end user; technical detail
goes into ``detail`` and the log.
"""

from __future__ import annotations


class StudioError(Exception):
    """Base class for all application errors."""

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message if not self.detail else f"{self.message} ({self.detail})"


class AudioBackendUnavailableError(StudioError):
    """Neither PipeWire nor PulseAudio command-line tools can be used."""


class AudioDeviceError(StudioError):
    """Device discovery failed or a device is unusable."""


class DeviceNotFoundError(AudioDeviceError):
    """The requested device does not exist (any more)."""


class DeviceKindError(AudioDeviceError):
    """A device of the wrong kind was selected (e.g. a microphone as system audio)."""


class CaptureError(StudioError):
    """Audio capture failed while recording."""


class DeviceDisconnectedError(CaptureError):
    """The capture device vanished during a recording."""


class RecorderStateError(StudioError):
    """An operation is not valid in the recorder's current state."""


class TranscriptionError(StudioError):
    """Base class for transcription failures."""


class ModelNotDownloadedError(TranscriptionError):
    """The selected model is not on disk (models are never downloaded implicitly)."""


class ModelLoadError(TranscriptionError):
    """The model exists but could not be loaded (memory, CUDA, corrupt files)."""


class InsufficientMemoryError(ModelLoadError):
    """Not enough free RAM for the selected model."""


class SettingsError(StudioError):
    """Invalid transcription settings."""


class TranscriptionCancelled(TranscriptionError):
    """The caller cancelled a running transcription."""
