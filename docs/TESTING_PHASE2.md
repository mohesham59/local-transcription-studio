# Phase 2: Audio capture test guide and results

## Setup (once)

```bash
cd ~/Desktop/STT
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

No `sudo` is needed. Capture uses `pw-dump` / `pw-record`, which ship with Ubuntu 24.04.
If you install `pulseaudio-utils`, the PulseAudio backend (`pactl` / `parec`) can be used with `LTS_AUDIO_BACKEND=pulse`.

## Automated tests

| Command | What it does | Hardware |
|---|---|---|
| `.venv/bin/pytest` | 52 unit tests with mocked devices and streams | none |
| `.venv/bin/pytest -m pipewire -v` | 7 tests on the real PipeWire graph; plays quiet 1 kHz tones | speakers/headphones |
| `.venv/bin/pytest -m players -v -s` | plays tones through VLC, a Chromium-based browser and Firefox, and checks the tone is captured | audible; briefly opens a browser window with a throw-away profile |

## Manual test with a real lecture

1. Start a lecture in VLC or the browser.
2. Run `.venv/bin/python scripts/manual_capture_test.py --seconds 30`.
3. Listen to the result with `pw-play recordings/manual-<timestamp>/system.wav`.

The test passes if the lecture sounds clear with no room noise, gaps or speed changes, and the 3 s pause is missing from the file.

CLI helpers: `.venv/bin/lts devices` and `.venv/bin/lts record --seconds 20 [--device ID] [--mic] [--pause-test]`.

## Results on the development laptop (2026-12-22)

Machine: Ubuntu 24.04.5, PipeWire 1.0.5, Ryzen 7 4800H.

| Suite | Result |
|---|---|
| Unit (mocked) | **52 passed**; also passed 5 runs in a row, so not flaky |
| PipeWire (real) | **7 passed**: device discovery, capture from the default monitor and from "follow current output", proof that the capture node is linked only to an `Audio/Sink` (never a microphone), pause/resume, release of the device after stop, system + microphone tracks, and a real unplug of a temporary output device |
| VLC 3.0.24 (snap) | **passed**: 700 Hz tone captured, the tone is essentially all of the captured energy |
| Brave 1.101 (snap, Chromium engine) | **passed**: 1300 Hz tone captured |
| Google Chrome | not installed. Chrome uses the same Chromium audio path as Brave, so the test will run automatically once Chrome is installed |
| Firefox | not installed, test skipped |
| Manual script while VLC played audio | PASS: 10 s run with a 3 s pause gave 6.9 s recorded, audio present in 70 % of blocks |
