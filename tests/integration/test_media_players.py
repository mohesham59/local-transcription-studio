"""Capture audio played by real desktop applications (VLC, Chromium-based browsers, Firefox).

Each test plays a short tone at a frequency unique to that player through the
application itself, records the default output monitor, and checks the tone is
in the recording. Audible at low volume. Opens a browser window briefly using
a throw-away profile (never your normal browser profile).

Run with:  .venv/bin/pytest -m players -v -s
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
import warnings
from pathlib import Path

import pytest
from audio_helpers import band_energy_db, dominant_freq, pipewire_running, read_wav, tone_file

from local_transcription_studio.audio.devices import AudioDeviceManager
from local_transcription_studio.audio.recorder import AudioRecordingManager, RecorderState

pytestmark = [
    pytest.mark.players,
    pytest.mark.skipif(not pipewire_running(), reason="PipeWire is not running"),
]

ROOT = Path(__file__).resolve().parents[2]
# Snap-packaged apps can read non-hidden folders in $HOME, but not /tmp.
MEDIA = ROOT / "build" / "player-media"
PROFILE = Path.home() / "snap" / "brave" / "common" / "lts-test-profile"  # parent dir is used

CHROMIUM_FAMILY = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "brave", "brave-browser"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def first_available(names):
    return next((n for n in names if shutil.which(n)), None)


def capture_during(run_player, tmp_path: Path, freq: int, seconds: float):
    rec = AudioRecordingManager(AudioDeviceManager())
    rec.start(tmp_path / "out")
    try:
        run_player()
    finally:
        st = rec.stop()
    return st, read_wav(tmp_path / "out" / "system.wav")


def check(st, audio, freq):
    assert st.state is RecorderState.STOPPED, st.error
    loud = audio[abs(audio) > 1e-4]
    assert loud.size > 16000, "no audio captured from the player"
    print(f"\n  captured {st.duration_s:.1f}s, dominant {dominant_freq(audio):.0f} Hz, "
          f"band energy {band_energy_db(audio, freq):.1f} dB")
    assert dominant_freq(audio) == pytest.approx(freq, abs=10)
    assert band_energy_db(audio, freq) > -6


@pytest.mark.skipif(not shutil.which("vlc"), reason="VLC not installed")
def test_capture_vlc(tmp_path):
    media = tone_file(MEDIA / "vlc_700hz.wav", 700, 3.0, amp=0.15)

    def run():
        subprocess.run(["vlc", "-I", "dummy", "--play-and-exit", "--no-video", str(media)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)

    st, audio = capture_during(run, tmp_path, 700, 3.0)
    check(st, audio, 700)


def _close_via_devtools(port: int) -> bool:
    """Close every tab through the DevTools HTTP endpoint; the browser then exits.

    Used instead of signals: snap-confined browsers may refuse signals from
    outside their sandbox.
    """
    base = f"http://127.0.0.1:{port}"
    try:
        targets = json.loads(urllib.request.urlopen(f"{base}/json/list", timeout=3).read())
        for t in targets:
            if t.get("type") == "page":
                urllib.request.urlopen(f"{base}/json/close/{t['id']}", timeout=3).read()
        return True
    except OSError:
        return False


def _play_in_browser(cmd: list[str], seconds: float, port: int | None = None) -> None:
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(seconds + 6)  # startup + playback
    finally:
        closed = port is not None and _close_via_devtools(port)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
            except PermissionError:
                pass
        if not closed and proc.poll() is None:
            warnings.warn("could not close the test browser window; please close it by hand")


@pytest.mark.skipif(not first_available(CHROMIUM_FAMILY), reason="no Chrome/Chromium/Brave installed")
def test_capture_chromium_browser(tmp_path):
    browser = first_available(CHROMIUM_FAMILY)
    tone_file(MEDIA / "browser_1300hz.wav", 1300, 4.0, amp=0.15)
    page = MEDIA / "play.html"
    page.write_text('<!doctype html><title>LTS capture test</title>'
                    '<audio src="browser_1300hz.wav" autoplay></audio>')
    # A fresh throw-away profile per run, so we never attach to a running browser.
    base = PROFILE.parent if "brave" in browser else ROOT / "build"
    profile = base / f"lts-test-profile-{os.getpid()}-{int(time.time())}"
    profile.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    cmd = [browser, f"--user-data-dir={profile}", f"--remote-debugging-port={port}", "--no-first-run",
           "--no-default-browser-check", "--autoplay-policy=no-user-gesture-required", "--new-window",
           "--window-size=400,300", page.as_uri()]
    print(f"\n  browser: {browser}")
    try:
        st, audio = capture_during(lambda: _play_in_browser(cmd, 4.0, port), tmp_path, 1300, 4.0)
    finally:
        time.sleep(1)
        shutil.rmtree(profile, ignore_errors=True)
    check(st, audio, 1300)


@pytest.mark.skipif(not shutil.which("firefox"), reason="Firefox not installed")
def test_capture_firefox(tmp_path):
    tone_file(MEDIA / "firefox_1700hz.wav", 1700, 4.0, amp=0.15)
    page = MEDIA / "play_ff.html"
    page.write_text('<!doctype html><audio src="firefox_1700hz.wav" autoplay></audio>')
    profile = Path.home() / "snap" / "firefox" / "common" / "lts-test-profile"
    profile.mkdir(parents=True, exist_ok=True)
    (profile / "user.js").write_text('user_pref("media.autoplay.default", 0);\n'
                                     'user_pref("browser.shell.checkDefaultBrowser", false);\n')
    port = _free_port()
    cmd = ["firefox", "--new-instance", "-profile", str(profile), f"--remote-debugging-port={port}", page.as_uri()]
    st, audio = capture_during(lambda: _play_in_browser(cmd, 4.0), tmp_path, 1700, 4.0)
    check(st, audio, 1700)
