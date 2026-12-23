"""Recording engine tests against mocked audio devices (no sound hardware)."""

import threading
import time
import wave

import numpy as np
import pytest
from conftest import FakePcmStream, FakeStreamFactory, tone, wait_for

from local_transcription_studio.audio import SAMPLE_RATE
from local_transcription_studio.audio.recorder import (
    AudioRecordingManager,
    RecorderState,
    RecordingMode,
)
from local_transcription_studio.errors import CaptureError, DeviceKindError, RecorderStateError


def wav_samples(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def make(pw_manager, **streams):
    factory = FakeStreamFactory(**streams)
    rec = AudioRecordingManager(pw_manager, stream_factory=factory, stall_timeout=0.5)
    return rec, factory


def test_system_only_records_every_frame_and_never_opens_mic(pw_manager, tmp_path):
    signal = tone(1000, 3.0)
    rec, factory = make(pw_manager, system=FakePcmStream(signal))
    got = []
    rec.add_listener(got.append)
    rec.start(tmp_path)
    # A finite fake stream ending looks like a disconnect: the recorder must
    # still keep every frame it received.
    assert wait_for(lambda: rec.state is RecorderState.ERROR)
    st = rec.stop()
    assert [s for s, _ in factory.opened] == ["system"]  # microphone never opened
    assert np.array_equal(wav_samples(tmp_path / "system.wav"), signal)
    assert np.array_equal(np.concatenate(got), signal)
    assert st.duration_s == pytest.approx(3.0)
    assert not (tmp_path / "microphone.wav").exists()


def test_start_stop_status_and_resource_release(pw_manager, tmp_path):
    stream = FakePcmStream(tone(1000, 1.0), loop=True, speed=20)
    rec, _ = make(pw_manager, system=stream)
    st = rec.start(tmp_path)
    assert st.state is RecorderState.RECORDING
    assert "System audio" in st.devices["system"]
    assert wait_for(lambda: rec.status().duration_s > 2)
    st = rec.status()
    assert st.levels["system"].rms_db == pytest.approx(-13.5, abs=0.5)
    st = rec.stop()
    assert st.state is RecorderState.STOPPED and st.error is None
    assert stream.closed  # device released
    assert not any(t.name.startswith(("capture-", "watchdog-", "recorder")) for t in threading.enumerate())
    assert wav_samples(tmp_path / "system.wav").size == int(st.duration_s * SAMPLE_RATE)


def test_pause_and_resume(pw_manager, tmp_path):
    rec, _ = make(pw_manager, system=FakePcmStream(tone(500, 1.0), loop=True, speed=10))
    got = []
    rec.add_listener(got.append)
    rec.start(tmp_path)
    assert wait_for(lambda: rec.status().duration_s >= 1.0)
    rec.pause()
    time.sleep(0.15)  # let in-flight blocks settle
    paused_at = rec.status().duration_s
    time.sleep(0.5)  # ~5 s of audio arrive while paused and must be discarded
    st = rec.status()
    assert st.state is RecorderState.PAUSED
    assert st.duration_s == pytest.approx(paused_at)
    assert st.levels["system"].rms_db > -20  # meter keeps working while paused
    rec.resume()
    assert wait_for(lambda: rec.status().duration_s >= paused_at + 1.0)
    st = rec.stop()
    assert sum(b.size for b in got) == wav_samples(tmp_path / "system.wav").size
    assert st.duration_s < 4.5  # far less than wall-clock audio (~10 s delivered)


def test_invalid_state_transitions(pw_manager, tmp_path):
    rec, _ = make(pw_manager, system=FakePcmStream(tone(500, 1.0), loop=True, speed=5))
    with pytest.raises(RecorderStateError):
        rec.pause()
    with pytest.raises(RecorderStateError):
        rec.resume()
    rec.start(tmp_path)
    with pytest.raises(RecorderStateError):
        rec.start(tmp_path)
    with pytest.raises(RecorderStateError):
        rec.resume()
    rec.stop()
    assert rec.stop().state is RecorderState.STOPPED  # idempotent


def test_restart_after_stop(pw_manager, tmp_path):
    for i in range(2):
        rec, _ = make(pw_manager, system=FakePcmStream(tone(500, 1.0), loop=True, speed=20))
        rec.start(tmp_path / str(i))
        assert wait_for(lambda: rec.status().duration_s > 0.5)
        assert rec.stop().state is RecorderState.STOPPED


def test_rejects_microphone_as_system_device(pw_manager, tmp_path):
    rec, _ = make(pw_manager)
    with pytest.raises(DeviceKindError):
        rec.start(tmp_path, system_device=pw_manager.default_microphone())
    assert rec.state is RecorderState.IDLE


def test_rejects_same_device_twice(pw_manager, tmp_path):
    rec, _ = make(pw_manager)
    virtual = pw_manager.get("pipewire:source:input.loopback-mic")
    with pytest.raises(CaptureError, match="different devices"):
        rec.start(tmp_path, mode=RecordingMode.SYSTEM_AND_MIC, system_device=virtual, mic_device=virtual)


def test_system_and_mic_tracks_kept_separate_and_mixed(pw_manager, tmp_path):
    sys_sig, mic_sig = tone(1000, 1.0, 0.2), tone(300, 2.0, 0.2)
    rec, factory = make(
        pw_manager,
        system=FakePcmStream(sys_sig, loop=True, speed=20),
        microphone=FakePcmStream(mic_sig, speed=20),
    )
    got = []
    rec.add_listener(got.append)
    st = rec.start(tmp_path, mode=RecordingMode.SYSTEM_AND_MIC)
    assert any("headphones" in w for w in st.warnings)  # speakers + mic = echo risk
    assert wait_for(lambda: any("system audio only" in w for w in rec.status().warnings))
    rec.stop()
    assert sorted(s for s, _ in factory.opened) == ["microphone", "system"]
    system = wav_samples(tmp_path / "system.wav")
    assert np.array_equal(system, np.resize(sys_sig, system.size))  # untouched system track
    assert np.array_equal(wav_samples(tmp_path / "microphone.wav"), mic_sig)  # untouched mic track
    mixed = np.concatenate(got)
    assert mixed.size == system.size
    expected = (np.resize(sys_sig, mic_sig.size).astype(np.int32) + mic_sig).astype(np.int16)
    assert np.array_equal(mixed[: mic_sig.size], expected)
    assert np.array_equal(mixed[mic_sig.size:], system[mic_sig.size:])


def test_late_frames_after_system_failure_are_kept(pw_manager, tmp_path):
    """Unpaced streams: the system device ends first, mic frames still reach disk."""
    sys_sig, mic_sig = tone(1000, 0.5), tone(300, 2.0)
    rec, _ = make(pw_manager, system=FakePcmStream(sys_sig), microphone=FakePcmStream(mic_sig))
    rec.start(tmp_path, mode=RecordingMode.SYSTEM_AND_MIC)
    assert wait_for(lambda: rec.state is RecorderState.ERROR)
    rec.stop()
    assert np.array_equal(wav_samples(tmp_path / "system.wav"), sys_sig)
    mic = wav_samples(tmp_path / "microphone.wav")
    assert mic.size > 0 and np.array_equal(mic, mic_sig[: mic.size])


def test_system_device_disconnect_saves_audio_and_reports(pw_manager, tmp_path):
    rec, _ = make(pw_manager, system=FakePcmStream(tone(1000, 1.0), speed=20))
    rec.start(tmp_path)
    assert wait_for(lambda: rec.state is RecorderState.ERROR)
    st = rec.status()
    assert "disconnected" in st.error and "saved" in st.error
    st = rec.stop()
    assert st.state is RecorderState.ERROR
    assert wav_samples(tmp_path / "system.wav").size == SAMPLE_RATE


def test_microphone_disconnect_continues_with_system(pw_manager, tmp_path):
    rec, _ = make(
        pw_manager,
        system=FakePcmStream(tone(1000, 1.0), loop=True, speed=20),
        microphone=FakePcmStream(tone(300, 0.5), speed=20),
    )
    rec.start(tmp_path, mode=RecordingMode.SYSTEM_AND_MIC)
    assert wait_for(lambda: any("Continuing with system audio only" in w for w in rec.status().warnings))
    d = rec.status().duration_s
    assert wait_for(lambda: rec.status().duration_s > d + 1.0)  # still recording
    st = rec.stop()
    assert st.state is RecorderState.STOPPED
    assert wav_samples(tmp_path / "microphone.wav").size == SAMPLE_RATE // 2


def test_stalled_device_that_vanished_is_detected(pw_runner, pw_manager, tmp_path):
    """A device that stops sending data (no EOF) and disappears from the graph."""
    rec, _ = make(pw_manager, system=FakePcmStream(tone(1000, 1.0), loop=True, stall_after=5))
    rec.start(tmp_path)
    pw_runner.outputs["pw-dump"] = "[]"  # device gone
    assert wait_for(lambda: rec.state is RecorderState.ERROR, timeout=5)
    rec.stop()
    assert wav_samples(tmp_path / "system.wav").size == 5 * 1600


def test_stall_on_present_device_is_a_warning_only(pw_manager, tmp_path):
    rec, _ = make(pw_manager, system=FakePcmStream(tone(1000, 1.0), loop=True, stall_after=3))
    rec.start(tmp_path)
    assert wait_for(lambda: any("no audio" in w for w in rec.status().warnings), timeout=5)
    assert rec.state is RecorderState.RECORDING
    rec.stop()


def test_silence_warning(pw_manager, tmp_path):
    rec, _ = make(pw_manager, system=FakePcmStream(np.zeros(SAMPLE_RATE, np.int16), loop=True, speed=50))
    rec.start(tmp_path)
    assert wait_for(lambda: any("No sound from system audio" in w for w in rec.status().warnings), timeout=5)
    rec.stop()


def test_failing_listener_does_not_stop_recording(pw_manager, tmp_path):
    rec, _ = make(pw_manager, system=FakePcmStream(tone(1000, 1.0), loop=True, speed=20))
    rec.add_listener(lambda b: 1 / 0)
    rec.start(tmp_path)
    assert wait_for(lambda: rec.status().duration_s > 1.0)
    assert rec.stop().state is RecorderState.STOPPED


def test_gui_calls_return_quickly(pw_manager, tmp_path):
    rec, _ = make(pw_manager, system=FakePcmStream(tone(1000, 1.0), loop=True, speed=1))
    t0 = time.monotonic()
    rec.start(tmp_path)
    for _ in range(100):
        rec.status()
    rec.pause()
    rec.resume()
    assert time.monotonic() - t0 < 0.5
    rec.stop()


def test_long_session_no_frame_loss(pw_manager, tmp_path):
    """30 minutes of audio as fast as possible: every sample is written once."""
    minutes = 30
    rng = np.random.default_rng(0)
    one_min = rng.integers(-3000, 3000, SAMPLE_RATE * 60).astype(np.int16)
    stream = FakePcmStream(one_min, loop=True)
    rec, _ = make(pw_manager, system=stream)
    total = {"n": 0}
    rec.add_listener(lambda b: total.__setitem__("n", total["n"] + b.size))
    rec.start(tmp_path)
    assert wait_for(lambda: stream.bytes_delivered >= minutes * 60 * SAMPLE_RATE * 2, timeout=60)
    st = rec.stop()
    delivered = stream.bytes_delivered // 2
    assert st.duration_s * SAMPLE_RATE == delivered
    assert total["n"] == delivered
    assert (tmp_path / "system.wav").stat().st_size == 44 + delivered * 2
