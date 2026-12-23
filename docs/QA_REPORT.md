# Phase 8: QA report (testing, reliability, privacy, performance)

Date: 2026-12-23.

**Machine and conditions**
- Ryzen 7 4800H (8 cores / 16 threads), 7.1 GB RAM, Ubuntu 24.04, PipeWire 1.0.5, CPU only. The NVIDIA GPU has no proprietary driver.
- Background load throughout: a local Kubernetes cluster (kube-apiserver, etcd), a load average of about 7, and 1.2 GB of swap in use.
- 2.7–4.2 GB of RAM was available during the tests.

**Rule followed:** only tests that were actually run are reported as passed. Anything not run is listed as not tested, with the reason.

**How playback tests were done:** media played into a temporary PipeWire null sink ("LTS QA test sink"). That is a silent virtual output, so nothing was audible and none of your own audio was recorded. The app captured from that device's monitor.

## 1. Test results

### Automated suites (run in this phase)

| Suite | Result | Covers |
|---|---|---|
| Unit (mocked devices and model) | **248 passed**, twice in a row, with deprecation warnings treated as errors. Was 226; 22 new tests. | Device discovery and classification, recorder, buffering, chunking, queue spill to disk, merging, engine logic, editor, TXT export, history and database, autosave drafts, recovery, UI handlers, and the new Phase 8 tests (`test_reliability.py`, Quick Start device). |
| PipeWire (real audio server) | **9 passed** | Real device discovery; capture from the output monitor, proven linked only to an `Audio/Sink`; pause/resume; device released after stop; **system + microphone tracks (real microphone)**; unplugging a temporary output device. These play short, quiet tones through the speakers. |
| Real Whisper inference (`tiny`, `small`) | **8 passed** | English terms kept; Arabic mode never translates English; Arabic script output; UTF-8 JSON; model loaded once; long recording in blocks loses nothing; capture → transcribe end to end; live session end to end. |
| Players (tone through VLC/Brave to the speakers) | **Not run in Phase 8** (last passed in Phase 2) | Replaced by the silent real-lecture tests below, which need no sound and no visible browser window. |

### Functional areas

| Area | How it was tested in Phase 8 | Result |
|---|---|---|
| Audio device discovery | PipeWire suite; `lts devices`, also inside a no-network sandbox | Pass |
| System audio capture | PipeWire suite; 10 min of VLC and 2 min of Brave, real lectures | Pass, sample-exact (§3) |
| Microphone capture | PipeWire suite, `test_system_plus_microphone_tracks` (real microphone) | Pass |
| Recording controls | Unit tests; GUI Quick Start / Stop & save in the browser; SIGTERM | Pass after fixes 10 and 11 |
| Continuous buffering | 10-minute run with the transcription backlog peaking at 4 parts; capture aligned with the source | Pass, no sample lost |
| Chunk processing | 47 parts (10-minute run), 0 failed; silent parts skipped | Pass |
| Arabic (Egyptian) transcription | Real ITI Kubernetes lectures (§2) | Works; accuracy limits in §4 |
| English transcription | Model suite (synthetic English); English terms inside the lectures | Pass. **No real English-only recording was tested** (none available) |
| Mixed-language transcription | Real code-switched lectures | Works; terms partly transliterated (§4) |
| Transcript editing, TXT export, autosave | Unit suites (`test_export.py`, `test_ui_app.py`, `test_app_services.py`) | Pass. The browser walk-through from Phase 7 was not repeated |
| History | Unit suites (`test_storage.py`, 34 tests); History listed the imported sessions on GUI start | Pass |
| Session recovery | Unit tests (this phase). The real `kill -9` crash test was run in Phase 6 (STORAGE.md) and **not repeated** in Phase 8 | Pass (unit) |

### Failure tests (all run for real unless marked "simulated")

| Failure | Test | Result |
|---|---|---|
| Disconnecting an audio device | PipeWire suite: a temporary output device removed mid-recording | Detected; the audio before the unplug was kept |
| Insufficient disk space | **A real full filesystem**: a 1 MB tmpfs in a user mount namespace, recording a clip | Before the fix: traceback and `[Errno 28]`. **After:** stopped by itself at 25 s, "The disk is almost full… saved", WAV valid (24.6 s), room left for the transcript; a new recording was refused with an explanation. Also unit-tested (simulated) |
| Missing FFmpeg | No `ffmpeg` binary is installed; a lecture `.ts` (AAC) and a generated `.m4a` decode with PATH stripped | Pass: PyAV bundles FFmpeg's libraries, so no system FFmpeg is needed. If PyAV itself is missing (simulated), the error says what to install |
| Missing Whisper model | `lts transcribe --model small` with an empty models folder | "The 'small' model is not downloaded yet (about 485 MB). Download it once while online with: lts models download small"; nothing is downloaded automatically |
| Invalid audio source | Device: an unknown id, a microphone given as system audio, an unplugged saved device. Files: empty, text, header-only, random bytes, truncated `.ts`, damage in the middle | Clear messages. A truncated lecture keeps its 56 s; damage in the middle loses only the damaged packets (fix 7) |
| Interrupted transcription | Unit tests: chunk failure retried, then skipped; model-load failure keeps recording; cancel | Pass |
| Shutdown during recording | SIGTERM to the GUI mid-recording; `kill -9` | **Bug found (fix 10):** the first SIGTERM could be ignored. After the fix, one SIGTERM stops, transcribes the last part and exits in 0.8–4.6 s, status `completed`. `kill -9` recovery: Phase 6 test, not repeated |
| Database errors | Unit tests: damaged file set aside and rebuilt, newer schema refused untouched, failed migration rolled back, a write failure never stops a recording | Pass |
| Two copies of the app | A second `lts gui` while the first records | **Bug found (fix 4)**, now refused with a message |

## Bugs found and fixed

| # | Severity | Bug | Fix |
|---|---|---|---|
| 1 | **Privacy, high** | ONNX Runtime 1.32, which faster-whisper uses for voice-activity detection, sent usage telemetry over HTTPS to `mobile.events.data.microsoft.com` within a minute of transcribing. Seen with `strace -e connect` during a GUI recording, and reproduced with the VAD alone: 5 HTTPS + 10 DNS connections in 75 s. | `privacy.py`, applied from the package `__init__` before any library is imported, forces `ORT_DISABLE_TELEMETRY=1`, plus Gradio analytics off, `HF_HUB_DISABLE_TELEMETRY`, `HF_HUB_DISABLE_IMPLICIT_TOKEN` and `DO_NOT_TRACK`. `onnxruntime.disable_telemetry_events()` is also called when a model loads. Re-test: **0 connections**. |
| 2 | Privacy, medium | Exported transcripts were copied for the download link into the shared `/tmp/gradio`, readable by other users and never deleted. | Gradio's temp folder is now `$XDG_RUNTIME_DIR/local-transcription-studio/tmp` (your own 0700 tmpfs, emptied at logout). Copies expire after 1 h (`delete_cache`), and the folder is removed when the app exits. |
| 3 | Privacy, medium | Recordings, transcripts, drafts and the database were created `rw-rw-r--` (0664), readable by other local users. | The app runs with umask 077 (files 0600, folders 0700). Existing app folders are restricted to 0700 on start. |
| 4 | Reliability, high | Starting a second copy of the GUI while one was recording made the second copy "recover" the first copy's **live** session and mark it `interrupted`. It then failed on the port, but the damage was done. | `instance.py`: an `flock` single-instance lock in the data folder, released by the kernel when the process dies (no stale locks). A second copy says where the first one runs and opens it. `lts live` takes the same lock. |
| 5 | Reliability, high | A full disk ended a recording with a raw `[Errno 28]` traceback, and the WAV header update failed at that moment. There was no warning beforehand. | The recorder refuses to start with < 100 MB free, checks free space every 2 s, and below 30 MB stops and saves cleanly: drain, valid WAV, message. A write that still fails gets a clear message, and the WAV header is repaired in place. Tested on a real full filesystem (below). |
| 6 | Reliability, medium | `lts live` ignored SIGTERM/SIGHUP (only Ctrl+C), so a `kill` or logout left an interrupted session. | It now stops and saves on SIGINT, SIGTERM and SIGHUP, as the GUI already did. |
| 7 | Reliability, medium | Importing a media file: one damaged packet (common in `.ts` recordings) ended decoding there, and everything after it was lost. A damaged container gave a raw FFmpeg traceback. | The decoder skips damaged packets as media players do, stops only after 200 consecutive bad packets, and reports clear errors (not a file, empty, damaged, no audio track, PyAV missing). |
| 8 | Performance | Imported non-WAV files were decoded fully into float32: about 230 MB per hour of audio, plus a copy while assembling. | Kept as int16 and converted per block: about 115 MB per hour. |
| 9 | Usability | `lts transcribe` loaded the model (1–5 s, up to 1.7 GB) before noticing the file didn't exist. Unreadable files ended in a traceback. | The file is checked first. Errors print one line (traceback with `-v`). |
| 10 | Reliability, high | **SIGTERM could be ignored while recording** (logout, `kill`): the app kept recording, and only a second signal worked. CPython runs signal handlers in the main thread. A signal delivered to one of the many worker threads only sets a flag, and the main thread slept in an untimed `Event.wait()`. | The main thread wakes every 0.25 s, so one SIGTERM is always handled: measured exit in 0.8–4.6 s, everything saved. |
| 11 | Functional, high | The Dashboard's **Quick Start recorded from the default output**, not the device chosen on the Record screen and saved in Settings. It also overwrote the saved choice with "default". | `StudioController.start()` uses the saved device. If that device is unplugged, it records from the default with a visible note and keeps your choice for next time. 2 new tests; verified in the GUI (`--target lts-qa-sink`). |

## Code quality

- **Duplicated code:** an offline AST check (no linter is installed and none was downloaded) found no duplicated function bodies. Same-named functions are thin controller wrappers that delegate to a service. One dead duplicate was removed: `storage.manager.safe_filename`, superseded by `app/export.py` in Phase 7.
- **Imports and dependencies:** one unused import was removed. No unused dependencies: numpy, faster-whisper, av and gradio are all used. ONNX Runtime comes in through faster-whisper.
- **Type hints:** added to every public function outside the Gradio callbacks (controller, library, pipeline protocol, render helpers, CLI, launcher). The 52 Gradio callback closures inside `ui/app.py` are typed by the components they're wired to; I left them unannotated.
- **Comments on broad `except`:** all nine broad `except Exception` blocks are intentional (undo-and-re-raise, or "a failing listener must never stop the recording"), and each now says so in a comment.
- **Structured logging:** `logsetup.py` writes JSON lines to `<data>/logs/app.log`, rotated at 2 MB with 3 old files kept, at INFO level. INFO messages contain no transcript text. Each session folder also keeps its `session.log`.
- **Blocking calls:** UI callbacks only call non-blocking controller methods. Stop returns at once and the remaining audio is transcribed in the background. The 0.5 s timer only reads a snapshot.

## 2. Real-world tests (real lectures, played by real players)

Source material: your own ITI Kubernetes course recordings (`.ts`, AAC 44.1 kHz stereo). These are real Egyptian Arabic technical lectures with English terms. Every run used `--language ar`, recorded system audio from the silent test device, The 10-minute VLC, volume, pause and turbo runs used `lts live` inside a **no-network sandbox** (`unshare -rn`). The Brave and GUI runs used the normal network.

| Test | Player | Length | Model | Result |
|---|---|---|---|---|
| Long technical lecture (16. Deployments) | VLC 3 (snap) | 10 min | small | 47/47 parts transcribed, 0 failed, 1 silent; 95 segments, 1,299 words; RTF 0.70; **0 network attempts**; capture sample-exact (below) |
| Lecture (23. Rollout Strategies) | Brave (snap, Chromium-based; Chrome is not installed) | 2 min 15 s | small | 18 segments, RTF 0.36, correct routing |
| Same speech at three volumes (−22, −42, −57 dBFS) | pw-play | 70 s each | small | Nearly identical transcripts. At −57 dBFS one word was mixed up ("نamespace") |
| Pauses: 30 s speech, 30 s silence, 20 s hiss at −60 dB, 30 s speech | pw-play | 110 s | small | **No invented text** during the silence or hiss; 2 parts skipped as silent |
| Lecture (1. Pod Concepts) | VLC | 3 min | large-v3-turbo | 15/15 parts, 27 segments, RTF 0.87, backlog at most 1 part |
| GUI Quick Start → SIGTERM (8. NameSpaces) | pw-play | 50 s | small | Correct device, 7 segments, status `completed` |

**Transcript quality (Egyptian Arabic, mixed).**
- `small`: keeps the Egyptian phrasing ("بمعنى ايه", "دلوقتي", "اقدر اعمل"), not converted to MSA. Many English terms come out in Arabic letters ("الكوبرنيتس", "كونتينر", "الدبلويمين" for Deployment). Some are garbled ("LSBEC" for spec, "lbi version" for apiVersion, "Coin" for kind). About 13% of the words are in Latin script.
- `large-v3-turbo`: clearly better. More terms in Latin script (kubectl, request, API, create), and fewer garbled words.
- Neither model translated or summarised. Checking against what was actually said was done by listening to excerpts; no reference transcript exists, so **no word error rate is claimed**.

**Audio continuity: "capture does not stop while Whisper is processing".** The captured WAV was aligned against the original media in 10-second windows by cross-correlation.
- In the 10-minute VLC run, every window from 30 s to 560 s matches at a lag of **exactly 0 samples** (correlation about 0.995). This held while the transcription backlog reached 4 parts and CPU was at 770%.
- The turbo run gave the same result from 30 s on.
- The first 10–20 s show a small offset (46–60 ms). A baseline recorded with `pw-record` alone, without the app running, shows the same offset (−1000 → −136 → 0 samples). It is VLC's own start-up, not capture loss.

## 3. Performance (measured)

Machine as above; CPU only, int8. Each figure is from one run unless stated.

| Measurement | tiny | small | large-v3-turbo |
|---|---|---|---|
| Model load time (3 runs, warm disk cache) | 0.40–0.43 s | 1.11–1.13 s | 3.8–4.9 s |
| Memory after loading only | 230 MB | 620 MB | 1.68 GB |
| Model size on disk | 75 MB | 464 MB | 1.6 GB |
| 120 s Egyptian lecture, file mode: time / RTF | — | 60.4 s / **0.50** | 130.2 s / **1.09** |
| Peak memory, file mode | — | 1.20 GB | 1.70 GB |
| CPU, file mode | — | 765% of 1600% | 741% |
| Live, real lecture: RTF / peak RSS / CPU median | — | 0.70 / 1.29 GB / 770% (10 min) | 0.87 / 1.58 GB / 703% (3 min) |
| Live: text behind the audio (median / max) | — | 19 s / 76 s | 21 s / 28 s |
| Live: backlog peak | — | 4 parts (recovered) | 1 part |

- **RTF** is the real-time factor: processing time ÷ audio time. Below 1 keeps up.
- File mode passes the whole file to Whisper. Live mode processes 15 s parts, where silent parts and Whisper's own VAD reduce the work. That is why turbo kept up live (RTF 0.87) but not in file mode (1.09). On this busy machine turbo is **borderline**: a longer or denser lecture can build a backlog. The pipeline then spills parts to disk and catches up after Stop; it was not observed to spill in these runs.
- The 10-minute `small` run's backlog of 4 parts happened while I was running other CPU-heavy tests at the same time; it recovered on its own.
- **GPU:** not measured. No NVIDIA driver is installed, and the app correctly falls back to CPU.
- **Disk:** measured on the 10-minute session.
  - Audio is 19.2 MB per 10 min, so **115 MB per hour per track** (16 kHz mono 16-bit); recording with the microphone too doubles it.
  - Transcript files and metadata come to about 2.3 MB per hour.
  - The models folder takes 2.1 GB (three models).
  - The `transcripts_only` retention setting deletes the audio after transcription and keeps only the text.
- **Memory headroom:** the lowest MemAvailable seen was 2.7 GB (turbo live).

## 4. Privacy and security

| Requirement | How it was checked | Result |
|---|---|---|
| No paid API, no cloud | Code review: no HTTP client, no API keys anywhere; transcription is local CTranslate2 | Pass |
| No telemetry | `strace` of every `connect()` during GUI and CLI recordings | **Failed at first** (ONNX Runtime, bug 1); after the fix, 0 outbound connections in every traced run |
| No automatic uploads or downloads | Code review; models only from `lts models download` (explicit) | Pass |
| No unnecessary network connections | Server binds `127.0.0.1` only, `share=False` (unit test). The browser loaded **496 requests, all to 127.0.0.1:7861**: no fonts, scripts or images from the internet | Pass |
| Works fully offline | Run in a sandbox with **no network at all** (`unshare -rn`), every `connect()` traced: `lts devices`, `lts transcribe` (30 s Egyptian clip, 84 words), and live transcription of the 10-minute and 3-minute lectures. All worked, with 0 internet connection attempts. The GUI was traced on the normal network: 0 outbound | Pass |
| Local database and model storage | `~/.local/share/local-transcription-studio/{sessions.db, models}` | Pass |
| Secure temporary files | Private 0700 folder in `$XDG_RUNTIME_DIR`, removed on exit (bug 2); all app files 0600, folders 0700 (bug 3) | Pass after fixes |

## 5. Known limitations

- **Egyptian Arabic accuracy is good but not perfect.** `small` writes many English technical terms in Arabic letters and garbles some (examples in §2). `large-v3-turbo` is better but needs about 1.7 GB of RAM and is close to real time on this CPU. Neither is claimed to recognise Egyptian dialect perfectly.
- **No word error rate was measured**, because no reference transcripts exist for these lectures.
- **No real English-only recording was tested**; English was covered by the model test suite and the English terms inside the lectures.
- **Google Chrome was not tested**: it isn't installed. Brave (Chromium-based) and VLC were.
- **The `players` test suite was not rerun** in Phase 8, since it plays audible tones and opens a browser window. It passed in Phase 2.
- The transcript runs 20–75 s behind the audio with `small` on this machine. That is the 15 s part length plus processing time.
- If the app is stopped while a large backlog is still waiting, the shutdown waits only a limited time. The shutdown waits up to 120 s. Any audio left untranscribed stays in the saved WAV and can be transcribed with `lts transcribe <session>/system.wav`; there is no button for this in the GUI yet.
- GPU acceleration was not tested (no driver).
- Code style was checked with a small offline script, not with ruff or mypy, which are not installed and were not downloaded.

## 6. Remaining issues

- Gradio callback closures in `ui/app.py` (52) have no type annotations. Low risk, since each is wired to fixed components.
- `_now()` exists in both `storage/db.py` and `storage/store.py`. It was kept on purpose, so the two modules stay independent; two lines.
- An upstream ONNX Runtime upgrade could add new telemetry paths. The environment switch and the API call both stay in place, and `tests/unit/test_reliability.py` checks that they are applied before any library import.
