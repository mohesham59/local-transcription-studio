"""Raw PCM streams from capture subprocesses (``pw-record`` / ``parec``).

Capture runs in a separate process: a misbehaving audio stack cannot crash or
freeze the application, and stopping always releases the device (the process
is terminated, then killed).
"""

from __future__ import annotations

import fcntl
import logging
import signal
import subprocess
import tempfile
from typing import Protocol

log = logging.getLogger(__name__)

F_SETPIPE_SZ = 1031  # Linux fcntl
PIPE_BYTES = 1 << 20  # 1 MiB ≈ 32 s of 16 kHz mono s16: slack if the reader is briefly late


class PcmStream(Protocol):
    def read(self, n: int) -> bytes:
        """Block until ``n`` bytes are read; fewer bytes means end of stream."""

    def close(self) -> None: ...

    @property
    def alive(self) -> bool: ...

    def diagnostics(self) -> str:
        """Short text explaining why the stream ended (stderr, exit code)."""


class SubprocessPcmStream:
    def __init__(self, cmd: list[str]) -> None:
        self.cmd = cmd
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self._stderr, bufsize=0
            )
        except FileNotFoundError:
            self._stderr.close()
            raise
        try:
            fcntl.fcntl(self._proc.stdout.fileno(), F_SETPIPE_SZ, PIPE_BYTES)
        except OSError:  # pragma: no cover - limited by /proc/sys/fs/pipe-max-size
            log.debug("could not enlarge capture pipe")
        log.info("capture process %d started: %s", self._proc.pid, " ".join(cmd))

    @property
    def pid(self) -> int:
        return self._proc.pid

    def read(self, n: int) -> bytes:
        out = self._proc.stdout
        if out is None or out.closed:
            return b""
        chunks: list[bytes] = []
        remaining = n
        while remaining:
            try:
                piece = out.read(remaining)
            except (OSError, ValueError):
                break
            if not piece:
                break
            chunks.append(piece)
            remaining -= len(piece)
        return b"".join(chunks)

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None

    def diagnostics(self) -> str:
        code = self._proc.poll()
        try:
            self._stderr.seek(0)
            err = self._stderr.read()[-500:].decode(errors="replace").strip()
        except (OSError, ValueError):
            err = ""
        return f"exit code {code}" + (f": {err}" if err else "")

    def close(self) -> None:
        if self._proc.poll() is None:
            # SIGINT lets pw-record/parec shut their stream down cleanly.
            self._proc.send_signal(signal.SIGINT)
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)
        if self._proc.stdout and not self._proc.stdout.closed:
            self._proc.stdout.close()
        log.info("capture process %d stopped (%s)", self._proc.pid, self.diagnostics())
        self._stderr.close()
