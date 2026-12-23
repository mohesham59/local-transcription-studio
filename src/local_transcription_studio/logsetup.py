"""Logging for the whole app.

* stderr: short human-readable lines (warnings, or everything with ``-v``).
* ``<data dir>/logs/app.log``: structured JSON lines at INFO, rotated at 2 MB
  (3 old files kept), so a problem can be diagnosed even when the GUI was started
  from a launcher with no terminal. Nothing leaves the computer.

Privacy: INFO-level messages never contain transcript text or audio, only
states, timings, counts and file names (each session folder also keeps its own
``session.log``).
"""

from __future__ import annotations

import json
import logging
import logging.handlers
from pathlib import Path

from .paths import data_dir

HUMAN_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}",
            "level": record.levelname,
            "logger": record.name,
            "thread": record.threadName,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def configure_logging(verbose: bool = False, log_file: Path | None = None) -> Path | None:
    """Returns the log file path, or None if it could not be opened (logging to stderr still works)."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    console.setFormatter(logging.Formatter(HUMAN_FORMAT))
    root.addHandler(console)
    for noisy in ("httpx", "httpcore", "urllib3", "asyncio", "multipart", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    path = log_file or data_dir() / "logs" / "app.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    except OSError:
        return None
    fh.setLevel(logging.INFO)
    fh.setFormatter(JsonLineFormatter())
    root.addHandler(fh)
    return path
