"""Whisper model catalogue and on-disk model management.

Models are downloaded only when the user explicitly asks
(``ModelManager.download`` / ``lts models download NAME``). Loading always
uses ``local_files_only=True``, so transcription never touches the network.
"""

from __future__ import annotations

import logging
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

from ..errors import ModelNotDownloadedError, SettingsError
from ..paths import models_dir

log = logging.getLogger(__name__)

# Files a CTranslate2 Whisper model directory must contain to be loadable.
REQUIRED_FILES = ("model.bin", "config.json")


@dataclass(frozen=True)
class ModelInfo:
    name: str
    download_mb: int  # approximate download size
    ram_mb: int  # approximate peak memory while transcribing with int8 on CPU
    arabic_quality: str
    note: str = ""


# Download sizes are approximate. RAM = peak process memory while transcribing;
# tiny (332 MB), small (~1.1 GB) and large-v3-turbo (1.64 GB) were measured on
# the development laptop (docs/TRANSCRIPTION_EVALUATION.md), the rest estimated.
CATALOGUE: dict[str, ModelInfo] = {
    m.name: m
    for m in [
        ModelInfo("tiny", 75, 350, "poor", "for quick tests only"),
        ModelInfo("base", 145, 500, "poor"),
        ModelInfo("small", 485, 1100, "fair", "recommended for live transcription on CPU"),
        ModelInfo("medium", 1530, 1500, "good", "slower than turbo on CPU"),
        ModelInfo("large-v3-turbo", 1620, 1650, "good", "best accuracy that fits this laptop; ~real time on CPU"),
        ModelInfo("large-v3", 3090, 2800, "best", "needs a GPU or much more free RAM"),
    ]
}
ALIASES = {"large": "large-v3", "turbo": "large-v3-turbo"}
DEFAULT_MODEL = "small"


def canonical_name(name: str) -> str:
    key = (name or "").strip().lower()
    key = ALIASES.get(key, key)
    if key not in CATALOGUE:
        raise SettingsError(
            f"Unknown model '{name}'. Choose one of: {', '.join(CATALOGUE)}."
        )
    return key


class ModelManager:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else models_dir()

    def path(self, name: str) -> Path:
        return self.root / canonical_name(name)

    def is_downloaded(self, name: str) -> bool:
        p = self.path(name)
        return all((p / f).is_file() for f in REQUIRED_FILES)

    def downloaded(self) -> list[str]:
        return [n for n in CATALOGUE if self.is_downloaded(n)]

    def size_on_disk_mb(self, name: str) -> int:
        p = self.path(name)
        if not p.exists():
            return 0
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) // 1_000_000

    def require(self, name: str) -> Path:
        if not self.is_downloaded(name):
            info = CATALOGUE[canonical_name(name)]
            raise ModelNotDownloadedError(
                f"The '{canonical_name(name)}' model is not downloaded yet (about {info.download_mb} MB). "
                f"Download it once while online with: lts models download {canonical_name(name)}",
                detail=str(self.path(name)),
            )
        return self.path(name)

    def download(self, name: str) -> Path:
        """Explicit, user-requested download from Hugging Face."""
        from faster_whisper.utils import download_model

        name = canonical_name(name)
        target = self.path(name)
        log.info("downloading model %s to %s", name, target)
        # Public models need no account: hide the server's "set a HF_TOKEN" advice and a deprecation
        # warning from faster-whisper's own call, which only confuse a first-time user.
        hub_log = logging.getLogger("huggingface_hub.utils._http")
        no_token_advice = _DropMessages("HF_TOKEN")
        hub_log.addFilter(no_token_advice)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")
                download_model(name, output_dir=str(target))
        finally:
            hub_log.removeFilter(no_token_advice)
        if not self.is_downloaded(name):
            raise ModelNotDownloadedError(f"Download of '{name}' did not complete.", detail=str(target))
        return target

    def delete(self, name: str) -> None:
        shutil.rmtree(self.path(name), ignore_errors=True)


class _DropMessages(logging.Filter):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def filter(self, record: logging.LogRecord) -> bool:
        return self.text not in record.getMessage()


def recommend_model(available_ram_mb: int, cuda_devices: int) -> str:
    """Pick a sensible default for this machine (Arabic needs a multilingual model)."""
    if cuda_devices > 0:
        return "large-v3-turbo"
    if available_ram_mb >= 2500:
        return "small"  # turbo is offered as the accurate option; small keeps up in real time
    if available_ram_mb >= 900:
        return "small"
    return "base"
