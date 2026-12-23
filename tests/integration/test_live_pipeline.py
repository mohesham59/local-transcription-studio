"""Real end-to-end progressive transcription: speakers → PipeWire monitor → pipeline → small model.

Audible (~80 s). Run: .venv/bin/pytest -m "pipewire and models" -v -s tests/integration/test_live_pipeline.py
"""

from __future__ import annotations

import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from audio_helpers import pipewire_running
from test_engine_real import NUMS, make_long_varied

from local_transcription_studio.audio.devices import AudioDeviceManager
from local_transcription_studio.audio.recorder import AudioRecordingManager
from local_transcription_studio.pipeline import LiveTranscriptionSession, SessionStore
from local_transcription_studio.transcription import ModelManager, TranscriptionEngine, TranscriptionSettings, Vocabulary

pytestmark = [pytest.mark.pipewire, pytest.mark.models,
              pytest.mark.skipif(not pipewire_running(), reason="PipeWire is not running"),
              pytest.mark.timeout(400)]

ROOT = Path(__file__).resolve().parents[2]


def step_times(segments) -> dict[int, float]:
    """step number -> start time of the word 'Step' that announces it (word timestamps)."""
    out: dict[int, float] = {}
    for s in segments:
        words = s["words"] if isinstance(s, dict) else [w.__dict__ for w in s.words]
        tokens = [(re.sub(r"[^a-z0-9]", "", w["word"].lower()), w["start"]) for w in words]
        for i, (tok, start) in enumerate(tokens):
            if tok != "step" or i + 1 >= len(tokens):
                continue
            nxt = tokens[i + 1][0]
            nxt2 = tokens[i + 2][0] if i + 2 < len(tokens) else ""
            for k, n in enumerate(NUMS):
                if nxt == str(k + 1) or n == nxt or n == f"{nxt} {nxt2}":
                    out.setdefault(k + 1, start)
    return out


def test_live_session_end_to_end(tmp_path):
    if not ModelManager().is_downloaded("small"):
        pytest.skip("small model not downloaded")
    src = ROOT / "build" / "long_varied_en.wav"
    if not src.exists():
        make_long_varied(src)
    with wave.open(str(src)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2")[: 75 * 16000]
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())

    engine = TranscriptionEngine(TranscriptionSettings(model="small", language="auto"), Vocabulary())
    engine.load()
    session = LiveTranscriptionSession(AudioRecordingManager(AudioDeviceManager()), engine, tmp_path / "sessions")
    first_text_at = []
    session.subscribe(lambda ev: ev.kind == "segments" and not first_text_at and first_text_at.append(time.monotonic()))
    session.start()
    t0 = time.monotonic()
    player = subprocess.Popen(["pw-play", "--volume", "0.3", str(clip)])
    time.sleep(30)
    session.pause()
    pause_at = session.status().recording_s
    time.sleep(4)
    session.resume()
    player.wait(timeout=120)
    time.sleep(1.0)
    stop_pressed = time.monotonic()
    st = session.stop()
    print(f"\n  recorded {st.recording_s:.1f}s, chunks {st.chunks_created} (silent {st.chunks_silent}), "
          f"segments {st.segments}, RTF {st.real_time_factor:.2f}, first text after {first_text_at[0] - t0:.1f}s, "
          f"stop→saved {time.monotonic() - stop_pressed:.1f}s, language {st.language}")

    assert st.state == "completed" and not st.errors
    assert first_text_at and first_text_at[0] < stop_pressed - 20  # progressive, not at the end
    assert st.language == "en"
    store = SessionStore.open(st.session_dir)
    live = step_times(store.segments())
    print("  live steps:", sorted(live))
    starts = [s["start"] for s in store.segments()]
    assert starts == sorted(starts)
    # Steps spoken while paused are absent; the rest are present exactly once.
    text = (st.session_dir / "transcript.txt").read_text().lower().replace("-", " ")
    for i, n in enumerate(NUMS[:8]):
        assert len(re.findall(rf"\bstep ({n}|{i + 1})\b", text)) <= 1
    assert len(live) >= 6
    # Timestamps match the saved audio: re-transcribe the WAV in file mode and compare.
    ref = step_times(engine.transcribe_file(st.session_dir / "system.wav").segments)
    common = set(live) & set(ref)
    assert len(common) >= 5
    for k in common:
        assert abs(live[k] - ref[k]) < 2.0, (k, live[k], ref[k])
    print(f"  pause at {pause_at:.1f}s; max timestamp difference live vs file: "
          f"{max(abs(live[k] - ref[k]) for k in common):.2f}s over {len(common)} steps")
