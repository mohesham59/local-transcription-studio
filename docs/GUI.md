# Phase 5: Application GUI

## Starting it

```bash
.venv/bin/lts gui
```

This opens the app in your browser at http://127.0.0.1:7860.
- It listens on this computer only and is never reachable from the network.
- It is fully offline: no fonts, scripts or analytics are loaded from the internet (checked: no outside requests from the page or the server).
- Ctrl+C, closing the terminal or logging out stops the app cleanly. A recording in progress is stopped, transcribed and saved first.

Options: `--port N`, and `--no-browser` (don't open a browser tab).

## Screens

| Screen | What it does |
|---|---|
| **Dashboard** | App name and current status (live while recording). **Quick Start Recording** uses the last audio source, or the default output, and switches to the Record screen. Also shows the total of saved sessions and the 10 most recent: date, length, status, number of lines, first words. Click a session to open it in the editor. |
| **Record** | Audio source: *System audio only* (default; the microphone is not recorded) or *System audio + Microphone*, with device pickers, device details and the speaker-echo warning. Start, Pause, Resume, Stop & save and Cancel. A large duration clock, a level meter per source, and the live transcript. |
| **Edit** | Choose a session and edit its text: fix words and punctuation, delete lines, find & replace a misheard term everywhere. Save edits, show the generated transcript, or replace the generated transcript (asks first). |
| **Settings** | Whisper model, with download status and a **Download** button (never automatic). Language: auto-detect, Arabic mode or English mode. Custom vocabulary, with *restore default*. Chunk duration (8–25 s). Compute type. Output folder (checked when saved). Defaults: `small`, auto-detect, 15 s, automatic compute type, `~/.local/share/local-transcription-studio/sessions`. |

### Buttons only work when they can do something

| State | Start | Pause | Resume | Stop | Cancel | Source pickers |
|---|---|---|---|---|---|---|
| Ready / Saved / Cancelled | ✓ | – | – | – | – | ✓ |
| Recording | – | ✓ | – | ✓ | ✓ | – |
| Paused | – | – | ✓ | ✓ | ✓ | – |
| Finishing (transcribing the rest) | – | – | – | – | ✓ | – |

**Cancel** opens a confirmation with three choices:
- **Cancel, keep audio**: stop now and keep everything. Audio not yet transcribed gets no text.
- **Discard recording**: delete it. The panel says how many minutes and lines will be lost.
- **Continue recording**: nothing changes.

Nothing is deleted without this explicit choice.

### Live transcript
- Text appears **one part at a time** (about every 15 s), not word by word. The panel says so, and only finished parts are shown. Below it, a separate indicator shows:
  - what is still being listened to;
  - how many parts are queued;
  - how far behind the text is;
  - any errors.
- **Arabic, English and mixed text.** Each line chooses its own direction:
  - A line reads right to left when at least 30% of its words are Arabic, otherwise left to right.
  - So "Docker images بتتخزن في الـ registry" displays as the Arabic sentence it is, even though it starts with English. The browser's own rule (first letter only) would get this wrong.
  - English terms inside an Arabic line keep their order.
  - The timestamp sits in its own column, so digits never get mixed into the text.
  - Arabic is shown in Noto Naskh Arabic.
  - Lines with low recognition confidence have a dotted underline, so you can check them.
- **Auto-scroll** follows the newest line. Turn it off to read back without being pulled down.
- **Copy transcript** copies every line with its timestamp.
- After recording: **Edit this transcript** and **Open session folder** (file manager).

### Editing never overwrites the original by itself

| Action | Files |
|---|---|
| Save edits | Writes `transcript_edited.txt`, `transcript_edited_timestamps.txt` and `transcript_edited.json`. The generated `transcript.*` and `segments.jsonl` are not touched. |
| Replace generated transcript… | Asks for confirmation. Copies the generated files to `original/` (only the first time, so the very first version always survives), then writes your text into `transcript.*`. |
| Opening another session with unsaved edits | Asks *Open anyway / Keep editing* |

**Editor format:** one line per segment, `[hh:mm:ss] text`.
- A line without a timestamp joins the line above.
- Deleting a line deletes that segment.
- Arabic lines get an invisible direction mark after the timestamp so they display right to left. It is removed again when you save.

## Architecture

```
ui/app.py      Gradio layout + wiring only: callbacks call the controller or the editor service
ui/render.py   pure functions: snapshot → HTML (tested without Gradio)
ui/style.css   dark theme, typography, responsive rules (system fonts, offline)
app/controller.py  StudioController: devices, recorder, ONE engine (model stays loaded), session,
                   settings, model downloads, crash recovery on start
app/library.py     saved sessions for the dashboard
app/editor.py      load / parse / save edits / replace original / find & replace
```

- **Nothing slow runs in a UI callback.** Start returns immediately (the model loads on the pipeline's worker thread). Stop returns immediately and shows *Finishing* while the rest is transcribed. Model downloads run on their own thread.
- **Live updates:** a 0.5 s timer polls `controller.snapshot()`, which does no file or device I/O. The timer runs one poll at a time, so an older snapshot can never overwrite a newer one. The transcript is re-rendered only when it changes, which keeps your scroll position.

## New behaviour this phase added below the UI

- **Waiting for memory.** If there isn't enough free memory to load the model, the session no longer gives up:
  - Recording continues and parts stay queued in order (moved to disk beyond 5 min).
  - The model load is retried every 20 s.
  - When memory frees up, everything is transcribed with no gaps.
  - On Stop it tries once more; if memory is still short, it saves the audio and says so.
  - This happened for real during testing: the model loaded after about 30 s and the transcript was complete.
- **Device scans are retried** if PipeWire prints a half-written device list (seen once while a stream was closing).
- **The out-of-memory message** now suggests models smaller than the selected one.

## Tests

| Command | Covers | Result |
|---|---|---|
| `.venv/bin/pytest` | 162 tests. Phase 5 adds: controller (full cycle, invalid order, cancel/discard confirmation, mic mode without a mic, settings validation and lock while recording, background download and its failure, crash recovery on start, shutdown saves, open folder); library; editor (round trip with the original untouched, deleting lines, replace with backup, find & replace safe for timestamps, direction marks never saved); rendering (per-line direction, escaping, indicators); UI wiring (**every button is connected to an action**, timer output count, transcript re-rendered only on change, Start/Pause/Resume/Stop/Quick Start/Cancel handlers, errors shown as warnings). | 162 passed (3 consecutive runs) |
| Manual in the browser pane (1024 px, tablet 768 px, phone 375 px) | Real system audio from the speakers: Start, level meter, progressive text, Pause/Resume (clock frozen while paused), Copy, Stop → Finishing → Saved, Cancel → continue, keep or discard (folder deleted), Quick Start, mic mode and echo warning, auto-scroll on and off, opening a session from the dashboard, typed Arabic/English edits, unsaved-edits guard, find & replace, save (original unchanged), replace original (No, then Yes with backup), settings validation and saving, waiting-for-memory, no outside network requests | All passed after the fixes listed below |

Bugs found by clicking through, all fixed:
- The transcript overflowed its panel.
- An older poll could overwrite the button states.
- Dates showed in UTC.
- The sessions table pushed the page wider than the window.
- A session row didn't open (Gradio ignores script-generated input events).
- A false "unsaved edits" warning appeared.
- Settings didn't save (`terms` called as a method), and the error was hidden.
- Popups were see-through.
- Tabs overflowed on phones.
- The page width changed between tabs, which moved the tab bar.

## Known limitations

- It runs in a browser tab rather than its own window. A desktop launcher and an app-style window are packaging work.
- The **Copy** button was confirmed in the page (the browser accepted the text), but reading the system clipboard back wasn't possible from the test environment.
- **Open session folder** was tested with a stub, not by opening a real file manager window.
- Real Egyptian Arabic audio still hasn't been recorded through the GUI (no recordings available yet). The Arabic display was checked with typed and rendered mixed text.
- The direction rule (30% Arabic words) is a heuristic: a mostly-English sentence with several Arabic words can still flip to right to left.
