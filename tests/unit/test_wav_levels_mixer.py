import wave

import numpy as np
import pytest
from conftest import tone

from local_transcription_studio.audio import SAMPLE_RATE
from local_transcription_studio.audio.levels import FLOOR_DB, LevelMeter, peak_dbfs, rms_dbfs
from local_transcription_studio.audio.mixer import SourceMixer
from local_transcription_studio.audio.wav import StreamingWavWriter, repair_wav


# ------------------------------------------------------------------ WAV


def read_wav(path):
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SAMPLE_RATE)
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def test_wav_roundtrip(tmp_path):
    x = tone(440, 2.5)
    w = StreamingWavWriter(tmp_path / "a.wav")
    for i in range(0, x.size, 1600):
        w.write(x[i:i + 1600])
    w.close()
    assert np.array_equal(read_wav(tmp_path / "a.wav"), x)
    assert w.duration_s == pytest.approx(2.5)


def test_wav_header_valid_while_still_recording(tmp_path):
    """Crash safety: after a sync the file on disk is a valid WAV."""
    w = StreamingWavWriter(tmp_path / "live.wav", sync_seconds=1.0)
    w.write(tone(440, 1.5))
    got = read_wav(tmp_path / "live.wav")  # writer still open
    assert got.size == int(1.5 * SAMPLE_RATE)
    w.close()


def test_wav_repair_after_crash(tmp_path):
    w = StreamingWavWriter(tmp_path / "crash.wav", sync_seconds=100)
    w.write(tone(440, 2.0))
    w._fh.flush()  # data on disk, header still says 0 bytes: simulated crash
    data_bytes = repair_wav(tmp_path / "crash.wav")
    assert data_bytes == 2 * SAMPLE_RATE * 2
    assert read_wav(tmp_path / "crash.wav").size == 2 * SAMPLE_RATE


def test_wav_splits_before_riff_limit(tmp_path):
    w = StreamingWavWriter(tmp_path / "long.wav", max_data_bytes=SAMPLE_RATE * 2)  # 1 s per part
    x = tone(440, 2.5)
    w.write(x)
    w.close()
    assert [p.name for p in w.paths] == ["long.wav", "long.part2.wav", "long.part3.wav"]
    joined = np.concatenate([read_wav(p) for p in w.paths])
    assert np.array_equal(joined, x)


def test_write_after_close_fails(tmp_path):
    w = StreamingWavWriter(tmp_path / "c.wav")
    w.close()
    with pytest.raises(ValueError):
        w.write(tone(1, 0.1))


# ------------------------------------------------------------------ levels


def test_levels():
    assert rms_dbfs(np.zeros(1600, np.int16)) == FLOOR_DB
    full = tone(1000, 0.1, amp=1.0)
    assert rms_dbfs(full) == pytest.approx(-3.0, abs=0.1)  # sine RMS = peak / sqrt(2)
    assert peak_dbfs(full) == pytest.approx(0.0, abs=0.1)
    assert rms_dbfs(tone(1000, 0.1, amp=0.01)) == pytest.approx(-43.0, abs=0.2)


def test_silence_tracking_and_reset():
    m = LevelMeter()
    for _ in range(30):
        m.update(np.zeros(1600, np.int16))
    assert m.reading().silence_s == pytest.approx(3.0)
    m.update(tone(1000, 0.1))
    assert m.reading().silence_s == 0
    m.update(np.full(1600, 32767, np.int16))
    assert m.reading().clipped_samples == 1600


# ------------------------------------------------------------------ mixer


def test_single_source_passthrough():
    m = SourceMixer(["system"])
    x = tone(440, 0.1)
    out = m.push("system", x)
    assert len(out) == 1 and out[0] is x


def test_two_sources_aligned_sum():
    m = SourceMixer(["system", "microphone"])
    a, b = tone(440, 0.1, 0.2), tone(880, 0.1, 0.2)
    assert m.push("system", a) == []  # waits for the mic
    out = m.push("microphone", b)
    assert np.array_equal(out[0], (a.astype(np.int32) + b).astype(np.int16))


def test_lagging_source_does_not_block():
    m = SourceMixer(["system", "microphone"], max_lag_s=1.0)
    out = []
    for _ in range(15):  # 1.5 s of system audio, microphone silent/stuck
        out += m.push("system", tone(440, 0.1))
    total = sum(o.size for o in out)
    assert total == int(0.5 * SAMPLE_RATE)
    assert m.padded_samples == total


def test_remove_source_switches_to_passthrough():
    m = SourceMixer(["system", "microphone"])
    m.push("system", tone(440, 0.1))
    flushed = m.remove_source("microphone")
    assert sum(f.size for f in flushed) == 1600
    x = tone(440, 0.1)
    assert m.push("system", x)[0] is x
    assert m.push("microphone", x) == []


def test_mix_clips_instead_of_wrapping():
    m = SourceMixer(["system", "microphone"])
    loud = np.full(100, 30000, np.int16)
    m.push("system", loud)
    out = m.push("microphone", loud)[0]
    assert out.max() == 32767 and m.clipped_samples == 100
