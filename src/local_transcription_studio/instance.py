"""One running copy per user (data folder).

Two copies sharing the same data folder would step on each other: on start-up a
copy repairs sessions that look interrupted, and a session that another copy is
still recording looks exactly like that. Found in Phase 8 testing: a second copy
marked the first copy's live recording as "interrupted". The lock is an
``flock`` on a file in the data folder, so the kernel releases it when the
process ends, also after a crash or ``kill -9``: there is never a stale lock.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

from .errors import StudioError
from .paths import data_dir


class AlreadyRunning(StudioError):
    def __init__(self, info: dict) -> None:
        self.info = info
        where = f" at {info['url']}" if info.get("url") else ""
        super().__init__(f"Local Transcription Studio is already running{where} (process {info.get('pid', '?')}). "
                         "Use that window, or close it first.")


class InstanceLock:
    def __init__(self, folder: Path | None = None) -> None:
        self.path = (folder or data_dir()) / "app.lock"
        self._fd: int | None = None

    def acquire(self, **info) -> InstanceLock:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                held = json.loads(os.read(fd, 4096) or b"{}")
            except ValueError:
                held = {}
            os.close(fd)
            raise AlreadyRunning(held) from None
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": os.getpid(), **info}).encode())
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # closing releases the flock
            self._fd = None

    def __enter__(self) -> InstanceLock:
        return self.acquire() if self._fd is None else self

    def __exit__(self, *exc) -> None:
        self.release()


def read_lock_info(folder: Path | None = None) -> dict | None:
    """Who holds the lock, without taking it: ``{"pid", "url", ...}``, or None if no copy runs."""
    path = (folder or data_dir()) / "app.lock"
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                return json.loads(os.read(fd, 4096) or b"{}")
            except ValueError:
                return {}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)
