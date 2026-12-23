"""Real capture through PipeWire. Plays short, quiet tones on the default output.

Run with:  .venv/bin/pytest -m pipewire -v
"""

from __future__ import annotations

import subprocess
import threading
import time

import pytest
from audio_helpers import (
    band_energy_db,
    dominant_freq,
    pipewire_running,
    read_wav,
    tone_file,
    wait_for_links,
)

from local_transcription_studio.audio.devices import AudioDeviceManager, DeviceKind
from local_transcription_studio.audio.recorder import AudioRecordingManager, RecorderState, RecordingMode

pytestmark = [
    pytest.mark.pipewire,
    pytest.mark.skipif(not pipewire_running(), reason="PipeWire is not running"),
]

CLIENT = "Local Transcription Studio (system)"


@pytest.fixture(scope="module")
def manager():
    return AudioDeviceManager()


def play(path, volume=0.15):
    return subprocess.Popen(["pw-play", "--volume", str(volume), str(path)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def record_while_playing(manager, tmp_path, device, freq, seconds=2.0):
    src = tone_file(tmp_path / f"tone{freq}.wav", freq, seconds)
    rec = AudioRecordingManager(manager)
    rec.start(tmp_path / "out", system_device=device)
    links = wait_for_links(CLIENT)
    time.sleep(0.3)
    player = play(src)
    player.wait(timeout=seconds + 10)
    time.sleep(0.3)
    st = rec.stop()
    return st, links, read_wav(tmp_path / "out" / "system.wav")


def test_discovers_real_devices(manager):
    monitors = manager.list_devices(DeviceKind.SYSTEM_MONITOR)
    assert any(d.follow_default for d in monitors)
    real = [d for d in monitors if not d.follow_default]
    assert real, "no output device found"
    assert manager.default_system_device().kind is DeviceKind.SYSTEM_MONITOR
    for mic in manager.microphones():
        assert mic.id not in {d.id for d in monitors}


@pytest.mark.parametrize("which", ["default", "follow"])
def test_captures_desktop_audio_from_monitor_not_microphone(manager, tmp_path, which):
    device = manager.default_system_device() if which == "default" else manager.list_devices(DeviceKind.SYSTEM_MONITOR)[0]
    st, links, audio = record_while_playing(manager, tmp_path, device, 1000)
    assert st.state is RecorderState.STOPPED, st.error
    # Our capture node is fed by the output sink only: never by a microphone.
    assert links, "capture stream was not linked"
    assert {cls for _, cls in links} == {"Audio/Sink"}, links
    assert dominant_freq(audio) == pytest.approx(1000, abs=5)
    assert band_energy_db(audio, 1000) > -3  # the tone dominates the recording
    assert audio.size / 16000 == pytest.approx(st.duration_s)


def test_pause_resume_real(manager, tmp_path):
    src = tone_file(tmp_path / "long.wav", 700, 4.0)
    rec = AudioRecordingManager(manager)
    rec.start(tmp_path / "out")
    player = play(src)
    time.sleep(1.0)
    rec.pause()
    time.sleep(1.5)
    assert rec.status().state is RecorderState.PAUSED
    rec.resume()
    player.wait(timeout=15)
    st = rec.stop()
    assert st.state is RecorderState.STOPPED
    # ~1 s before the pause + ~1.5 s of the 4 s tone left after resuming
    # (wall time ~4 s): the 1.5 s pause must not be in the recording.
    assert 1.5 < st.duration_s < 3.5, f"unexpected duration {st.duration_s:.2f}s"


def test_resources_released_after_stop(manager, tmp_path):
    rec = AudioRecordingManager(manager)
    rec.start(tmp_path / "out")
    assert wait_for_links(CLIENT)
    rec.stop()
    time.sleep(0.5)
    assert wait_for_links(CLIENT, timeout=1.0) == []
    assert not [t for t in threading.enumerate() if t.name.startswith(("capture-", "recorder"))]


def test_system_plus_microphone_tracks(manager, tmp_path):
    mic = manager.default_microphone()
    if mic is None:
        pytest.skip("no microphone")
    src = tone_file(tmp_path / "t.wav", 1000, 2.0)
    rec = AudioRecordingManager(manager)
    mixed = []
    rec.add_listener(mixed.append)
    st = rec.start(tmp_path / "out", mode=RecordingMode.SYSTEM_AND_MIC)
    assert "microphone" in st.devices
    mic_links = wait_for_links("Local Transcription Studio (microphone)")
    assert mic_links and {c for _, c in mic_links} <= {"Audio/Source", "Audio/Source/Virtual"}
    play(src).wait(timeout=12)
    st = rec.stop()
    assert st.state is RecorderState.STOPPED, st.error
    system = read_wav(tmp_path / "out" / "system.wav")
    micwav = read_wav(tmp_path / "out" / "microphone.wav")
    assert dominant_freq(system) == pytest.approx(1000, abs=5)
    assert micwav.size > 0.8 * system.size  # both tracks recorded side by side
    assert sum(b.size for b in mixed) >= 0.9 * system.size


@pytest.fixture
def temporary_sink():
    """A virtual output device that exists only while pw-loopback runs."""
    name = f"lts-test-sink-{int(time.time())}"
    proc = subprocess.Popen(
        ["pw-loopback", "--capture-props", f"media.class=Audio/Sink node.name={name} node.description=LTS-Test-Sink",
         "--playback-props", "node.passive=true"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    yield name, proc
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=5)


def test_unplugged_output_device_is_detected(manager, tmp_path, temporary_sink):
    name, proc = temporary_sink
    dev_id = f"pipewire:monitor:{name}"
    for _ in range(25):
        if any(d.id == dev_id for d in manager.list_devices()):
            break
        time.sleep(0.2)
    device = manager.get(dev_id)
    rec = AudioRecordingManager(manager)
    rec.start(tmp_path / "out", system_device=device)
    time.sleep(1.5)
    proc.terminate()  # "unplug"
    proc.wait(timeout=5)
    deadline = time.monotonic() + 10
    while rec.state is not RecorderState.ERROR and time.monotonic() < deadline:
        time.sleep(0.1)
    st = rec.status()
    assert st.state is RecorderState.ERROR, f"disconnect not detected: {st}"
    assert "disconnected" in st.error
    st = rec.stop()
    assert read_wav(tmp_path / "out" / "system.wav").size >= 16000  # audio before the unplug kept
    assert not manager.is_available(device)
