"""Real Faster-Whisper inference (needs downloaded models; run: pytest -m models -v)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest
from audio_helpers import pipewire_running

from local_transcription_studio.transcription import ModelManager, TranscriptionEngine, TranscriptionSettings, Vocabulary

pytestmark = pytest.mark.models

ROOT = Path(__file__).resolve().parents[2]
SYNTH = ROOT / "build" / "synthetic"
MM = ModelManager()


def need(model: str):
    if not MM.is_downloaded(model):
        pytest.skip(f"model {model} not downloaded")


@pytest.fixture(scope="module", autouse=True)
def samples():
    if not (SYNTH / "en_kubernetes.wav").exists():
        subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/make_synthetic_samples.py"),
                        "--out", str(SYNTH)], check=True)


@pytest.fixture(scope="module")
def small():
    need("small")
    eng = TranscriptionEngine(TranscriptionSettings(model="small"), Vocabulary())
    eng.load()
    return eng


def test_english_technical_terms_preserved(small):
    res = small.transcribe_file(SYNTH / "en_kubernetes.wav")
    text = res.text
    assert res.language == "en"
    for term in ("Kubernetes", "kubectl", "Service", "Namespace"):
        assert term.lower() in text.lower(), text
    assert all(s.end >= s.start for s in res.segments)
    assert res.segments[0].start < 2.0 and res.segments[-1].end > 7.0  # timestamps kept


def test_arabic_mode_does_not_translate_english_speech(small):
    res = small.transcribe_file(SYNTH / "en_telecom.wav", language="ar")
    assert res.language == "ar"
    assert "mediation" in res.text.lower() and "billing" in res.text.lower()


def test_arabic_mode_outputs_arabic_script(small):
    res = small.transcribe_file(SYNTH / "ar_msa.wav", language="ar")
    letters = [c for c in res.text if c.isalpha()]
    assert letters and sum("\u0600" <= c <= "\u06FF" for c in letters) / len(letters) > 0.9


def test_json_output_is_utf8_and_structured(small, tmp_path):
    res = small.transcribe_file(SYNTH / "mixed_telecom.wav", language="ar")
    out = tmp_path / "r.json"
    out.write_text(json.dumps(res.to_dict(), ensure_ascii=False), encoding="utf-8")
    data = json.loads(out.read_text(encoding="utf-8"))
    seg = data["segments"][0]
    assert {"start", "end", "text", "language", "script", "confidence", "avg_logprob", "no_speech_prob"} <= seg.keys()


def test_model_loaded_once(small):
    before = small.load_count
    small.transcribe_file(SYNTH / "en_kubernetes.wav")
    small.transcribe_file(SYNTH / "en_telecom.wav")
    assert small.load_count == before


NUMS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
        "twenty one", "twenty two", "twenty three", "twenty four", "twenty five", "twenty six",
        "twenty seven", "twenty eight", "twenty nine", "thirty"]


def make_long_varied(path: Path) -> None:
    """~5 minutes: 30 different sentences, each with a unique 'Step N' marker."""
    import tempfile
    import wave

    import numpy as np

    topics = ["Kubernetes", "Docker", "Linux", "Java", "Networking", "Billing"]
    verbs = ["configure", "monitor", "deploy", "restart", "inspect", "scale"]
    objs = ["the cluster", "a container", "the terminal", "the database", "the gateway", "the service"]
    pieces = []
    for i, n in enumerate(NUMS):
        s = f"Step {n}. Now we {verbs[i % 6]} {objs[(i * 5) % 6]} and check the {topics[(i * 7) % 6]} logs carefully before moving on."
        with tempfile.NamedTemporaryFile(suffix=".wav") as t:
            subprocess.run(["espeak-ng", "-v", "en-us", "-s", "145", "-w", t.name, s], check=True)
            with wave.open(t.name) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
                r = w.getframerate()
        x = np.interp(np.linspace(0, x.size - 1, int(x.size * 16000 / r)), np.arange(x.size), x)
        pieces += [x, np.zeros(int(16000 * np.random.default_rng(i).uniform(0.4, 1.5)))]
    a = np.concatenate(pieces)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.clip(a, -32768, 32767).astype("<i2").tobytes())


def steps_found(text: str) -> int:
    import re

    t = text.lower().replace("-", " ")
    return sum(1 for i, n in enumerate(NUMS) if re.search(rf"\bstep ({n}|{i + 1})\b", t))


def test_long_recording_in_blocks_loses_nothing():
    need("small")
    path = ROOT / "build" / "long_varied_en.wav"
    if not path.exists():
        make_long_varied(path)
    eng = TranscriptionEngine(TranscriptionSettings(model="small", language="en"), Vocabulary())
    progress = []
    res = eng.transcribe_file(path, block_seconds=60, progress=lambda d, t: progress.append(d))
    assert len(progress) >= 4  # processed in several blocks
    assert steps_found(res.text) == 30, res.text
    starts = [s.start for s in res.segments]
    assert starts == sorted(starts) and res.segments[-1].end > res.duration - 10


@pytest.mark.pipewire
@pytest.mark.skipif(not pipewire_running(), reason="PipeWire is not running")
def test_capture_then_transcribe_end_to_end(small, tmp_path):
    """Audio played on the desktop → Phase 2 recorder → Phase 3 engine."""
    from local_transcription_studio.audio.devices import AudioDeviceManager
    from local_transcription_studio.audio.recorder import AudioRecordingManager

    rec = AudioRecordingManager(AudioDeviceManager())
    rec.start(tmp_path / "rec")
    time.sleep(0.5)
    subprocess.run(["pw-play", "--volume", "0.3", str(SYNTH / "en_kubernetes.wav")], check=True, timeout=30)
    time.sleep(0.5)
    st = rec.stop()
    res = small.transcribe_file(st.files["system"][0])
    assert "kubernetes" in res.text.lower() and "pod" in res.text.lower(), res.text
