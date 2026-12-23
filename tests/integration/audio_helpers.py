"""Helpers for tests that use the real PipeWire graph."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from local_transcription_studio.audio import SAMPLE_RATE


def write_wav(path: Path, samples: np.ndarray, rate: int = 48_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return path


def tone_file(path: Path, freq: float, seconds: float, amp: float = 0.3, rate: int = 48_000) -> Path:
    t = np.arange(int(seconds * rate)) / rate
    fade = np.minimum(1, np.minimum(t, seconds - t) / 0.05)
    return write_wav(path, amp * 32767 * fade * np.sin(2 * np.pi * freq * t), rate)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64) / 32768


def band_energy_db(x: np.ndarray, freq: float, width: float = 30) -> float:
    """Energy (dB) in a narrow band around ``freq`` relative to total energy."""
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, 1 / SAMPLE_RATE)
    band = spec[(freqs > freq - width) & (freqs < freq + width)].sum()
    return 10 * np.log10(band / spec.sum()) if spec.sum() > 0 else -np.inf


def dominant_freq(x: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(x))
    spec[:5] = 0
    return float(np.fft.rfftfreq(x.size, 1 / SAMPLE_RATE)[np.argmax(spec)])


def pipewire_running() -> bool:
    if not shutil.which("pw-dump"):
        return False
    try:
        return subprocess.run(["pw-dump"], capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def links_into(node_name: str) -> list[tuple[str, str]]:
    """(source node name, media.class) of every node linked into ``node_name``."""
    objs = json.loads(subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=10).stdout)
    nodes = {o["id"]: (o["info"].get("props") or {}) for o in objs if o.get("type") == "PipeWire:Interface:Node"}
    ours = {nid for nid, p in nodes.items() if p.get("node.name") == node_name}
    out = []
    for o in objs:
        if o.get("type") != "PipeWire:Interface:Link":
            continue
        info = o.get("info") or {}
        if info.get("input-node-id") in ours:
            src = nodes.get(info.get("output-node-id"), {})
            out.append((src.get("node.name"), src.get("media.class")))
    return out


def wait_for_links(node_name: str, timeout: float = 5.0) -> list[tuple[str, str]]:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        links = links_into(node_name)
        if links:
            return links
        time.sleep(0.2)
    return []
