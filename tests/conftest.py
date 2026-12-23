from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from local_transcription_studio.audio import BLOCK_SAMPLES, SAMPLE_RATE
from local_transcription_studio.audio.devices import (
    AudioDeviceManager,
    PipeWireBackend,
    PulseBackend,
)

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text()


class FakeRunner:
    """Stands in for pw-dump / pactl; the returned data can be swapped mid-test."""

    def __init__(self, outputs: dict[str, str]) -> None:
        self.outputs = outputs
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str]) -> str:
        self.calls.append(cmd)
        return self.outputs[" ".join(cmd)]


@pytest.fixture
def pw_runner() -> FakeRunner:
    return FakeRunner({"pw-dump": fixture_text("pw_dump_laptop.json")})


@pytest.fixture
def pw_manager(pw_runner) -> AudioDeviceManager:
    return AudioDeviceManager(PipeWireBackend(pw_runner))


@pytest.fixture
def pulse_manager() -> AudioDeviceManager:
    runner = FakeRunner({
        "pactl -f json list sources": fixture_text("pactl_sources.json"),
        "pactl get-default-sink": "alsa_output.pci-0000_05_00.6.analog-stereo\n",
        "pactl get-default-source": "alsa_input.pci-0000_05_00.6.analog-stereo\n",
    })
    return AudioDeviceManager(PulseBackend(runner))


def tone(freq: float, seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * 32767 * np.sin(2 * np.pi * freq * t)).astype(np.int16)


class FakePcmStream:
    """A mock audio device.

    Delivers ``signal`` block by block (optionally paced in real time scaled by
    ``speed``), then either ends (simulated disconnect) or, with ``loop``,
    repeats until closed. ``stall_after`` stops delivering data without ending.
    """

    def __init__(self, signal: np.ndarray, *, speed: float = 0.0, loop: bool = False,
                 stall_after: int | None = None) -> None:
        self.data = signal.astype("<i2").tobytes()
        self.speed = speed
        self.loop = loop
        self.stall_after = stall_after
        self.pos = 0
        self.reads = 0
        self.closed = False
        self._closed_evt = threading.Event()
        self.bytes_delivered = 0

    def read(self, n: int) -> bytes:
        if self.closed:
            return b""
        if self.stall_after is not None and self.reads >= self.stall_after:
            self._closed_evt.wait()
            return b""
        if self.speed:
            if self._closed_evt.wait(n / 2 / SAMPLE_RATE / self.speed):
                return b""
        if self.pos >= len(self.data):
            if not self.loop:
                return b""
            self.pos = 0
        out = self.data[self.pos:self.pos + n]
        self.pos += len(out)
        self.reads += 1
        self.bytes_delivered += len(out)
        return out

    @property
    def alive(self) -> bool:
        return not self.closed

    def diagnostics(self) -> str:
        return "fake stream ended"

    def close(self) -> None:
        self.closed = True
        self._closed_evt.set()


class FakeStreamFactory:
    def __init__(self, **per_source) -> None:
        self.per_source = per_source  # source name -> FakePcmStream
        self.opened: list[tuple[str, str]] = []

    def __call__(self, device, source):
        self.opened.append((source, device.id))
        return self.per_source[source]


def wait_for(cond, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


@pytest.fixture
def fakes():
    return {"tone": tone, "stream": FakePcmStream, "factory": FakeStreamFactory, "wait_for": wait_for,
            "BLOCK_SAMPLES": BLOCK_SAMPLES}
