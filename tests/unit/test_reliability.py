"""Phase 8: privacy switches, single instance, file permissions, disk space and damaged input files."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import wave

import numpy as np
import pytest
from conftest import FakePcmStream, FakeStreamFactory, tone, wait_for

from local_transcription_studio import privacy
from local_transcription_studio.audio import recorder as recorder_mod
from local_transcription_studio.audio.recorder import AudioRecordingManager, RecorderState
from local_transcription_studio.errors import CaptureError
from local_transcription_studio.instance import AlreadyRunning, InstanceLock
from local_transcription_studio.transcription.engine import AudioFileReader, decode_with_av

# ====================================================================== privacy


def test_telemetry_is_switched_off_before_any_library_loads():
    # a fresh interpreter, with telemetry switched ON in the environment: the package must override it
    code = ("import os, sys; import local_transcription_studio; "
            "print(json.dumps({k: os.environ.get(k) for k in "
            "['ORT_DISABLE_TELEMETRY', 'GRADIO_ANALYTICS_ENABLED', 'HF_HUB_DISABLE_TELEMETRY', 'GRADIO_TEMP_DIR']}))")
    env = {**os.environ, "ORT_DISABLE_TELEMETRY": "0", "GRADIO_ANALYTICS_ENABLED": "True"}
    out = subprocess.run([sys.executable, "-c", "import json; " + code], env=env, capture_output=True,
                         text=True, check=True).stdout
    got = json.loads(out)
    assert got["ORT_DISABLE_TELEMETRY"] == "1" and got["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert got["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert "local-transcription-studio" in got["GRADIO_TEMP_DIR"] and not got["GRADIO_TEMP_DIR"].startswith("/tmp/gradio")


def test_onnxruntime_telemetry_switch_is_safe_to_call():
    privacy.disable_onnxruntime_telemetry()  # real onnxruntime: must not raise


def test_temp_dir_is_per_user(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert privacy.private_temp_dir() == tmp_path / "local-transcription-studio" / "tmp"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "missing"))
    assert ".cache" in str(privacy.private_temp_dir())


def test_app_never_listens_beyond_this_computer():
    from local_transcription_studio.ui import app as ui
    import inspect

    src = inspect.getsource(ui.launch)
    assert 'server_name="127.0.0.1"' in src and "share=False" in src


def test_private_file_permissions(tmp_path):
    old = os.umask(0o002)
    try:
        privacy.use_private_file_permissions()
        (tmp_path / "f.txt").write_text("x")
        (tmp_path / "d").mkdir()
        assert stat.S_IMODE((tmp_path / "f.txt").stat().st_mode) == 0o600
        assert stat.S_IMODE((tmp_path / "d").stat().st_mode) == 0o700
    finally:
        os.umask(old)


def test_make_private_restricts_old_folders_only(tmp_path):
    shared = tmp_path / "old_session"
    shared.mkdir()
    shared.chmod(0o775)
    private = tmp_path / "new_session"
    private.mkdir()
    private.chmod(0o700)
    assert privacy.make_private(shared, private, tmp_path / "missing") == 1
    assert stat.S_IMODE(shared.stat().st_mode) == 0o700 and stat.S_IMODE(private.stat().st_mode) == 0o700


# ====================================================================== one running copy


def test_second_copy_is_refused_and_told_where_the_first_runs(tmp_path):
    first = InstanceLock(tmp_path).acquire(url="http://127.0.0.1:7860")
    try:
        # a separate process, as a second app would be
        code = ("import sys; from pathlib import Path; from local_transcription_studio.instance import *\n"
                "try:\n    InstanceLock(Path(sys.argv[1])).acquire()\nexcept AlreadyRunning as e:\n"
                "    print('REFUSED', e.info['url'], e.info['pid'])\n")
        out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True).stdout
        assert out.split() == ["REFUSED", "http://127.0.0.1:7860", str(os.getpid())]
        assert stat.S_IMODE((tmp_path / "app.lock").stat().st_mode) == 0o600
    finally:
        first.release()
    InstanceLock(tmp_path).acquire().release()  # free again after release


def test_lock_is_released_when_the_process_dies(tmp_path):
    code = ("import os, sys; from pathlib import Path; from local_transcription_studio.instance import InstanceLock\n"
            "InstanceLock(Path(sys.argv[1])).acquire(); os.kill(os.getpid(), 9)\n")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)])  # killed while holding the lock
    with InstanceLock(tmp_path):  # no stale lock
        pass


def test_already_running_message():
    msg = str(AlreadyRunning({"pid": 42, "url": "http://127.0.0.1:7860"}))
    assert "already running at http://127.0.0.1:7860" in msg and "42" in msg


# ====================================================================== disk space


def make(pw_manager, stream, **kw):
    return AudioRecordingManager(pw_manager, stream_factory=FakeStreamFactory(system=stream), stall_timeout=0.5, **kw)


def test_recording_refused_when_the_disk_is_nearly_full(pw_manager, tmp_path, monkeypatch):
    monkeypatch.setattr(recorder_mod, "free_bytes", lambda p: 20 * recorder_mod.MB)
    rec = make(pw_manager, FakePcmStream(tone(440, 1.0), loop=True))
    with pytest.raises(CaptureError, match="Not enough free disk space.*20 MB left"):
        rec.start(tmp_path)
    assert rec.state is RecorderState.IDLE


def test_recording_stops_and_saves_before_the_disk_is_full(pw_manager, tmp_path, monkeypatch):
    free = {"bytes": 500 * recorder_mod.MB}
    monkeypatch.setattr(recorder_mod, "free_bytes", lambda p: free["bytes"])
    monkeypatch.setattr(recorder_mod, "DISK_CHECK_INTERVAL_S", 0.05)
    rec = make(pw_manager, FakePcmStream(tone(440, 1.0), loop=True, speed=10))
    rec.start(tmp_path)
    assert wait_for(lambda: rec.status().duration_s > 1)
    free["bytes"] = 10 * recorder_mod.MB  # something else filled the disk
    assert wait_for(lambda: rec.state is RecorderState.ERROR, 5)
    st = rec.stop()
    assert "disk is almost full" in st.error and "saved" in st.error
    with wave.open(str(tmp_path / "system.wav")) as w:  # valid file with the audio so far
        assert w.getnframes() / 16000 == pytest.approx(st.duration_s, abs=0.2) and w.getnframes() > 16000


def test_write_failure_on_a_full_disk_is_explained_and_audio_kept(pw_manager, tmp_path, monkeypatch):
    from local_transcription_studio.audio import wav as wav_mod

    real_write = wav_mod.StreamingWavWriter.write
    calls = {"n": 0}

    def write(self, samples):
        calls["n"] += 1
        if calls["n"] > 20:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_write(self, samples)

    monkeypatch.setattr(wav_mod.StreamingWavWriter, "write", write)
    rec = make(pw_manager, FakePcmStream(tone(440, 1.0), loop=True, speed=10))
    rec.start(tmp_path)
    assert wait_for(lambda: rec.state is RecorderState.ERROR, 5)
    st = rec.stop()
    assert st.error.startswith("The disk is full") and "Errno" not in st.error
    with wave.open(str(tmp_path / "system.wav")) as w:
        assert w.getnframes() > 0


# ====================================================================== damaged / unusual input files


@pytest.mark.parametrize("name,content,expected", [
    ("empty.wav", b"", "not a supported audio or video file"),
    ("notes.wav", b"just some text\n", "not a supported audio or video file"),
    ("header_only.wav", b"RIFF\x24\x00\x00\x00WAVEfmt ", "not a supported"),
])
def test_unreadable_files_give_a_clear_error(tmp_path, name, content, expected):
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(ValueError, match=expected):
        AudioFileReader(p)


def test_random_bytes_are_rejected(tmp_path):
    p = tmp_path / "noise.mp3"
    p.write_bytes(np.random.default_rng(1).integers(0, 256, 200_000, dtype=np.uint8).tobytes())
    try:  # FFmpeg may find a few MP3 frame headers in random data and decode a fraction of a second
        assert AudioFileReader(p).duration < 1.0
    except ValueError as exc:
        assert "decode" in str(exc).lower() or "read" in str(exc).lower()


def test_other_formats_decode_without_system_ffmpeg(tmp_path, monkeypatch):
    import av

    path = tmp_path / "talk.m4a"
    with av.open(str(path), "w") as c:  # a real compressed file, made with PyAV's own FFmpeg
        st = c.add_stream("aac", rate=44100)  # the lecture files' codec
        x = (np.sin(np.arange(44100 * 3) * 2 * np.pi * 440 / 44100) * 0.3).astype(np.float32)
        st.codec_context.layout = "mono"
        for i in range(0, x.size, 1024):  # AAC takes 1024-sample frames
            frame = av.AudioFrame.from_ndarray(x[i:i + 1024].reshape(1, -1), format="fltp", layout="mono")
            frame.rate, frame.pts = 44100, i
            for packet in st.encode(frame):
                c.mux(packet)
        for packet in st.encode(None):
            c.mux(packet)
    monkeypatch.setenv("PATH", str(tmp_path))  # no ffmpeg binary anywhere
    r = AudioFileReader(path)
    assert r.duration == pytest.approx(3.0, abs=0.1)
    pcm = decode_with_av(path, as_int16=True)
    assert pcm.dtype == np.int16  # half the memory of float32 for long imports
    block = r.read(16000)
    assert block.dtype == np.float32 and 0.15 < float(np.sqrt((block ** 2).mean())) < 0.25


def test_missing_pyav_is_explained(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_av(name, *a, **k):
        if name == "av":
            raise ImportError("No module named 'av'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_av)
    with pytest.raises(ValueError, match="needs the 'av' package"):
        decode_with_av(tmp_path / "x.mp3")


# ====================================================================== logging


def test_structured_log_file(tmp_path):
    import logging

    from local_transcription_studio.logsetup import configure_logging

    root = logging.getLogger()
    saved = (root.level, list(root.handlers))
    try:
        path = configure_logging(log_file=tmp_path / "logs" / "app.log")
        logging.getLogger("local_transcription_studio.test").info("recording started: %s", "مثال")
        logging.getLogger("local_transcription_studio.test").debug("not written at INFO")
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logging.getLogger("x").exception("failed")
        for h in root.handlers:
            h.flush()
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert lines[0]["message"] == "recording started: مثال" and lines[0]["level"] == "INFO"
        assert {"time", "logger", "thread"} <= set(lines[0])
        assert len(lines) == 2 and "RuntimeError: boom" in lines[1]["exception"]
    finally:
        for h in list(root.handlers):
            root.removeHandler(h)
            if h not in saved[1]:
                h.close()
        root.setLevel(saved[0])
        for h in saved[1]:
            root.addHandler(h)


def _aac_file(path, seconds=20.0, container="mpegts"):
    import av

    with av.open(str(path), "w", format=container) as c:
        st = c.add_stream("aac", rate=44100)
        st.codec_context.layout = "mono"
        n = int(44100 * seconds)
        x = (np.sin(np.arange(n) * 2 * np.pi * 440 / 44100) * 0.3).astype(np.float32)
        for i in range(0, n, 1024):
            frame = av.AudioFrame.from_ndarray(x[i:i + 1024].reshape(1, -1), format="fltp", layout="mono")
            frame.rate, frame.pts = 44100, i
            for packet in st.encode(frame):
                c.mux(packet)
        for packet in st.encode(None):
            c.mux(packet)


def test_damaged_packets_in_the_middle_are_skipped_not_fatal(tmp_path):
    path = tmp_path / "lecture.ts"
    _aac_file(path, 20.0)
    data = bytearray(path.read_bytes())
    mid = len(data) // 2
    data[mid:mid + 4000] = np.random.default_rng(3).integers(0, 256, 4000, dtype=np.uint8).tobytes()
    path.write_bytes(bytes(data))
    r = AudioFileReader(path)
    assert r.duration > 17.0  # only the damaged fraction of a second is lost, not the second half


def test_local_traffic_bypasses_a_system_proxy():
    """With a desktop proxy set, the app's own 127.0.0.1 traffic must not go to the proxy (Phase 9)."""
    code = ("import os, json, local_transcription_studio, httpx; "
            "print(json.dumps([os.environ['NO_PROXY'], os.environ['no_proxy']]))")
    env = {**os.environ, "http_proxy": "http://proxy.invalid:3128", "NO_PROXY": "intranet.example", "no_proxy": ""}
    out = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                    check=True).stdout)
    for value in out:
        hosts = value.split(",")
        assert "127.0.0.1" in hosts and "localhost" in hosts
    assert out[0].startswith("intranet.example")  # the user's own entries are kept
