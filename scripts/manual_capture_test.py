#!/usr/bin/env python3
"""Manual integration test: capture a real lecture playing in VLC / Chrome / Firefox.

Usage:
    .venv/bin/python scripts/manual_capture_test.py [--seconds 30] [--device ID] [--mic]

Steps:
  1. Start a lecture video in VLC or a browser and keep it playing.
  2. Run this script. It records the selected output monitor (never the
     microphone unless --mic is given), shows a live level meter, pauses
     for 3 s in the middle, then saves WAV files.
  3. Listen to the result:  pw-play <path to system.wav>
     PASS when you hear the lecture clearly, with no room noise, gaps or
     speed changes, and the 3 s pause is missing from the file.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_transcription_studio.audio.devices import AudioDeviceManager  # noqa: E402
from local_transcription_studio.audio.levels import rms_dbfs  # noqa: E402
from local_transcription_studio.audio.recorder import (  # noqa: E402
    AudioRecordingManager,
    RecorderState,
    RecordingMode,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--device", help="system audio device id (see: lts devices)")
    ap.add_argument("--mic", action="store_true", help="also record the default microphone")
    args = ap.parse_args()

    mgr = AudioDeviceManager()
    print(f"Audio backend: {mgr.backend.name}")
    for d in mgr.system_devices():
        print(f"  [system] {d.label}\n           id={d.id}")
    for d in mgr.microphones(refresh=False):
        print(f"  [mic]    {d.label}\n           id={d.id}")

    system = mgr.get(args.device) if args.device else mgr.default_system_device()
    out = Path("recordings") / f"manual-{datetime.now():%Y%m%d-%H%M%S}"
    rec = AudioRecordingManager(mgr)
    blocks: list[np.ndarray] = []
    rec.add_listener(blocks.append)
    mode = RecordingMode.SYSTEM_AND_MIC if args.mic else RecordingMode.SYSTEM_ONLY
    st = rec.start(out, mode=mode, system_device=system)
    print(f"\nRecording {st.devices} for {args.seconds:.0f}s. Keep the lecture playing.")
    for w in st.warnings:
        print("  WARNING:", w)

    t0 = time.monotonic()
    paused = False
    while time.monotonic() - t0 < args.seconds:
        time.sleep(0.25)
        el = time.monotonic() - t0
        if not paused and el > args.seconds / 2:
            rec.pause()
            print("\n  … paused for 3 s (this part must not be in the file)")
            time.sleep(3)
            rec.resume()
            paused = True
        st = rec.status()
        if st.state is RecorderState.ERROR:
            print("\nERROR:", st.error)
            break
        lv = st.levels.get("system")
        bar = "#" * max(0, int((lv.rms_db + 60) / 2)) if lv else ""
        print(f"\r  {st.state.value:9} {st.duration_s:5.1f}s  {lv.rms_db:6.1f} dBFS  {bar:<30}", end="", flush=True)
    st = rec.stop()

    mixed = np.concatenate(blocks) if blocks else np.zeros(0, np.int16)
    frames = mixed.reshape(-1, 1600)[: mixed.size // 1600] if mixed.size >= 1600 else mixed.reshape(0, 1600)
    active = np.mean([rms_dbfs(f) > -50 for f in frames]) * 100 if len(frames) else 0
    print(f"\n\nState: {st.state.value}   recorded: {st.duration_s:.1f}s   audio present in {active:.0f}% of blocks")
    for name, paths in st.files.items():
        for p in paths:
            print(f"  {name}: {p}")
    print("\nListen to it with:\n  pw-play", st.files["system"][0])
    ok = st.state is RecorderState.STOPPED and active > 20
    print("\nAUTOMATIC CHECK:", "PASS (now listen to confirm)" if ok else "FAIL (no audio or an error)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
