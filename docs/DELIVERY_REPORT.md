# Phase 9: installation, deployment and final delivery

Date: 2026-12-23. Ubuntu 24.04.5, Python 3.12.3, PipeWire 1.0.5, CPU only (Ryzen 7 4800H).

Only what was actually run is reported as verified.

## Exact commands

Install (once, as your normal user, without sudo):

```bash
cd ~/Desktop/STT
```

```bash
./install.sh
```

Start:

```bash
~/Desktop/STT/run.sh
```

You can also start it from the applications menu (**Local Transcription Studio**). The app opens at http://127.0.0.1:7860.

Download a speech model, if you skipped it during installation (once, online):

```bash
~/Desktop/STT/.venv/bin/lts models download small
```

Check the installation:

```bash
~/Desktop/STT/.venv/bin/lts check
```

Uninstall (your data is kept unless you answer yes):

```bash
~/Desktop/STT/uninstall.sh
```

## What was delivered

| File | Purpose |
|---|---|
| `install.sh` | The 10 required steps, then the menu entry and an optional model download (asks first). Safe to run again: a second run took 4.9 s and changed nothing. |
| `run.sh` | Uses the virtual environment and reads `.env` (only the app's `LTS_*` keys; nothing in it is executed). Checks audio, disk, database and port, and reuses a copy that is already running. Prints the local URL. The app takes over the process with `exec`, so Ctrl+C, SIGTERM and logout all save the recording. Started from the menu, it writes to `logs/run.log` and shows problems in a dialog. |
| `uninstall.sh` | Always removes `.venv`, the menu entry and the icon. Models, recordings (asked twice), the database and settings are deleted only on "yes". It refuses while the app is running. Exported TXT files and the source folder are never touched. |
| `requirements.txt` / `requirements-dev.txt` | The exact versions that were tested together (59 packages). Test tools are only in the dev file. |
| `.env.example`, `.gitignore` | Port, browser opening, models folder, audio backend. |
| `assets/local-transcription-studio.svg` | The menu icon. |
| `README.md` | Full beginner guide: everything Phase 9 asked for. |
| New code | `doctor.py` (`lts setup`, `lts check`); a **⏻ Quit** button that asks first; the port setting (`--port`, `LTS_PORT`); `read_lock_info()`. |

No placeholders. Every new button and option was exercised (see below).

## Final verification (clean installation)

**Set-up.**
- I copied the source alone (no `.venv`, no caches) to a new folder whose name contains a space (`My Apps/STT`), to test path quoting.
- It was used with an **empty home directory**: no settings, data, models or pip cache.
- `./install.sh --model tiny` passed all 10 steps and downloaded the `tiny` model. It took 152 s.

**Testing.** The installed app was then started with `run.sh` inside a **sandbox with no network at all** (`unshare -rn`, loopback only). A local socket bridged the app's port to the browser. Every `connect()` was traced. Media played into a silent virtual output, so nothing was audible.

| Requirement | Result | Evidence |
|---|---|---|
| The application starts | **Verified** | `run.sh`: all checks passed, then the URL was printed. Menu launcher (`gio launch` of the installed `.desktop` file): started in 4 s, and a second launch reused the running copy. |
| VLC audio can be captured | **Verified** | VLC 3 (snap), 90 s of a lecture ("API Server"). The session recorded `--target lts-qa-sink`, 96 s, 7 parts, status `completed`. |
| Chrome audio can be captured | **Not verified with Google Chrome**, which is not installed on this computer | Verified with **Brave**, which is built on the same Chromium engine and audio path: 60 s of a lecture ("Kube-proxy") was captured. The PipeWire graph showed `Brave → test output → Local Transcription Studio`. |
| Transcription works | **Verified** | Both sessions were transcribed live while recording (15 and 11 lines). |
| Egyptian Arabic is supported | **Verified, not perfect** | The phrasing stays Egyptian and isn't converted to MSA: "طب دلوقت الدولبر عايز يعمل كريت لبود", "مش كده بس ده كمان بيبقى مسؤول عن". Errors remain (e.g. "الكمينيكيشن"). |
| English technical terms are supported | **Partly** | Written in English: kubectl, API server, validator request, Admission Control, Cluster. Written in Arabic letters: "الكيوب بروكسي" (kube-proxy), "السرفس" (Service). Misheard: "Lossentication" (Authentication). This is what Phase 10 is about. |
| TXT export works | **Verified** | The export of the edited transcript is valid UTF-8, contains no invisible marks, and is **byte for byte identical** to the saved edit. |
| Transcript editing | **Verified** | **Find / Replace all** changed "الكيوب بروكسي" to "kube-proxy" in 3 whole-word places and left "للكيوب بروكسي" alone. The generated transcript stayed unchanged (11 lines). |
| History works | **Verified** | 2 sessions listed, newest first, marked "Completed · edited", with duration and line counts. |
| Offline after set-up | **Verified** | Over the whole session (start, two recordings, editing, export, History, Quit), the app made **2 connections, both to its own address 127.0.0.1:7862**, and none to the internet. |
| Quit / shutdown | **Verified** | **⏻ Quit** asks first, then the app exits within 1 s and its private temp folder is removed. SIGTERM also stops it cleanly. |
| Uninstall | **Verified** | Without a terminal, everything personal was kept. Interactively, answering "yes" to all questions deleted models, sessions, database and settings, and kept the exported TXT. |
| Unit tests | **271 passed** (was 248) | Includes 23 new Phase 9 tests: setup, checks, port, lock reader, Quit button (also a real `lts gui` process), proxy bypass, prompt echo, script syntax. |

You also used the test window during the run: you paused the first recording, started the second with Quick Start (which correctly used the saved test device), and deleted four lines in the editor. All of it behaved correctly, and the results above include those actions.

**Speed during this test:** the real-time factor was 1.08 and 0.96 with `small`, against 0.5–0.7 in Phase 8. At the time, a Brave window you had opened was using about 125% CPU, and the load average was 7.4. On a busy machine `small` is around real time; on a quiet one it is about twice as fast.

## Bugs found and fixed in Phase 9

| # | Bug | Fix |
|---|---|---|
| 1 | **Invented text: Whisper "prompt echo".** At the end of the Brave test, the last part was 3.6 s long (a cut-off word, then silence). Whisper returned the sentence it had been given as context, so a line appeared twice, 7 s apart. | The merger drops a segment of 5 or more words whose whole text repeats the context word for word. Shorter lines and real repetitions with new words are kept. Tested with the real text. |
| 2 | Started from the menu, the app had no way to quit: the server ran on in the background. | **⏻ Quit** button with confirmation. A running recording is stopped and saved first. |
| 3 | A system proxy could receive the app's own `127.0.0.1` traffic: Gradio checks its own address at start. | `NO_PROXY` always includes 127.0.0.1, localhost and ::1, keeping any entries you already have. |
| 4 | `LTS_AUDIO_BACKEND=auto`, the value the docs suggest, was rejected. | `auto` is accepted. |
| 5 | `uninstall.sh` ignored a models folder set in `.env`. | It reads `LTS_MODELS_DIR` from `.env`, the same way `run.sh` does. |
| 6 | The model download printed "set a HF_TOKEN…" and a deprecation warning, which confuse a beginner (no account is needed). | Both are hidden during downloads only. |
| 7 | The health check counted `HF_HUB_DISABLE_TELEMETRY=True` (huggingface_hub rewrites "1" to that) as telemetry being on. | The check compares meanings, not text. |

## Limitations that remain

- **Recognition quality** with `small`: many English terms come out in Arabic letters or misheard. `large-v3-turbo` is better but only borderline real-time on this CPU. Phase 10 addresses this.
- Google Chrome was not tested (not installed); Brave was.
- No GPU was tested (no NVIDIA driver).
- The interface opens in the web browser, not in its own window. Closing the tab doesn't quit the app: use ⏻ Quit.
- When started from the menu with a problem, `run.sh` shows a dialog for failed checks. If the app itself fails later in start-up (rare), the reason is only in `logs/run.log`.
- `install.sh` needs the internet for the libraries (about 650 MB) and, if chosen, a model. Everything after that is offline.
