# Local Transcription Studio

Record what your computer plays, such as a lecture in VLC, a video in your browser or a meeting, and turn it into text **on your own computer**. It works in Egyptian Arabic, Modern Standard Arabic and English, including English technical words inside Arabic speech. Nothing is sent to the internet.

- **Offline:** after the one-time set-up, it works with no internet connection.
- **Private:** no account, no cloud service, no paid API, no telemetry. Your recordings stay in your home folder, readable only by you.
- **Live:** text appears while the audio plays, about every 15 seconds.
- **Made for Ubuntu 24.04.** No Docker, and no `sudo` once it is installed.

---

## Contents

1. [Features](#features)
2. [System requirements](#system-requirements)
3. [Installation](#installation)
4. [First-time model download](#first-time-model-download)
5. [Starting the app](#starting-the-app)
6. [Audio device configuration](#audio-device-configuration)
7. [Recording: start, pause, resume, stop](#recording)
8. [Editing transcripts](#editing-transcripts)
9. [Transcript refinement: Raw and Refined views](#transcript-refinement)
10. [Exporting TXT](#exporting-txt)
11. [Managing history](#managing-history)
12. [Settings](#settings)
13. [Offline operation and privacy](#offline-operation-and-privacy)
14. [Troubleshooting](#troubleshooting)
15. [Uninstalling](#uninstalling)
16. [Architecture](#architecture)
17. [Command-line use](#command-line-use)
18. [Known limitations](#known-limitations)

---

## Features

| | |
|---|---|
| **System audio recording** | Records the sound your computer plays (its *output*), not your microphone. Works with any app: VLC, Chrome, Firefox, Brave, Zoom, and so on. |
| **Optional microphone** | Choose "System audio + Microphone" to record your voice as well, mixed in and also saved as its own track. Off by default. |
| **Live transcription** | Audio is cut into short parts at pauses, and each part is transcribed while recording continues. Recording never waits for the transcription. |
| **Arabic and English** | Auto-detect, Arabic mode (Egyptian or MSA; English terms are kept as spoken, never translated) or English mode. |
| **Technical vocabulary** | An editable word list by category (Kubernetes, Docker, Linux, Networking, Java, Cloud, Telecom, General IT) helps the model spell technical terms. Each term can list how it sounds in Arabic ("Kube-Proxy = كيوب بروكسي"). |
| **Transcript refinement** | A second, **Refined** view of the same speech: readable paragraphs, each starting with its real time (`[0:23]`), and technical terms written in English ("الكيوب بروكسي" → "الـ Kube-Proxy"). Egyptian Arabic stays as spoken; nothing is summarised, translated or invented. Optionally uses a local language model (Ollama), whose every change is checked. The **Raw** transcript is always kept. |
| **Pause / resume / stop / cancel** | Stop saves everything and finishes transcribing the rest in the background. Cancel asks whether to keep the audio. |
| **Editor** | Fix words, find and replace a misheard term everywhere, and see a preview with correct right-to-left / left-to-right direction per line. Unsaved changes are autosaved as a draft. The generated transcript is never overwritten without asking. |
| **Export** | Lecture format (`Speaker's audio:` then `[0:23] "…"` paragraphs), plain text or text with timestamps (`.txt`), or JSON. Copy all the text with one click. |
| **History** | Every session is listed with search, sort, rename, open, export again, and delete (to the Trash). |
| **Crash recovery** | If the computer or the app stops unexpectedly, the audio and the text so far are kept and repaired on the next start. |
| **Disk protection** | Refuses to start with too little free space, and stops and saves cleanly before the disk fills. |

---

## System requirements

| | Minimum | Recommended |
|---|---|---|
| System | Ubuntu 24.04 (other recent Ubuntu or Debian versions will probably work) | Ubuntu 24.04 |
| Desktop sound | PipeWire (Ubuntu's default) or PulseAudio | PipeWire |
| Python | 3.11 or newer (Ubuntu 24.04 has 3.12) | 3.12 |
| Processor | 4 cores, 64-bit | 8 cores or more |
| Memory (RAM) | 4 GB | 8 GB |
| Disk | about 650 MB for the app, 75–3100 MB per model, and about 115 MB per hour of recording | 3 GB free |
| Internet | only once, to install and download a model | — |
| Graphics card | not needed. An NVIDIA card with CUDA would be used automatically (not tested) | — |

FFmpeg does **not** need to be installed: the app includes the parts of FFmpeg it needs.

---

## Installation

You need the folder that contains this README (for example `~/Desktop/STT`). Installing and starting are **one command**.

To get the folder from GitHub (the repository is private: you need access, and `git` asks you to sign in, or use `gh repo clone`):

```bash
sudo apt install git
git clone https://github.com/mohesham59/local-transcription-studio.git ~/Desktop/STT
```

Your recordings, transcripts, settings and downloaded models are **not** in the repository: each computer keeps its own.

1. **Open a terminal:** press <kbd>Ctrl</kbd>+<kbd>Alt</kbd>+<kbd>T</kbd>.
2. **Go to the app's folder.** Change the path if you put it somewhere else:

   ```bash
   cd ~/Desktop/STT
   ```

3. **Start it** as your normal user, **without** `sudo`:

   ```bash
   ./start.sh
   ```

The first time, `start.sh` sees that nothing is installed yet and runs the installer (`install.sh`) for you. That needs internet once and takes a few minutes, mostly to download about 650 MB of libraries into the private `.venv` folder. Your system Python is not changed. Then it starts the app. Every later `./start.sh` skips the installation (it takes a few seconds and works offline). It only installs again when the app's list of libraries has changed, for example after an update.

The installer works through these 10 steps:

1. Checks that the system is Ubuntu.
2. Checks Python.
3. Checks free disk space.
4. Checks FFmpeg (which is optional).
5. Checks that the sound system (PipeWire or PulseAudio) is running.
6. Creates a private Python environment in the `.venv` folder.
7. Installs the libraries, about 650 MB. Your system Python is not changed.
8. Creates the history database.
9. Creates the app's folders.
10. Checks the whole installation.

It also adds **Local Transcription Studio** to your applications menu. When started by hand (`./install.sh`), it asks whether to download the recommended speech model; `start.sh` never downloads a model, it only tells you how.

**If something is missing,** the message says exactly what to do. The only two cases that need `sudo`, once, are systems missing standard Ubuntu parts. The installer shows the command and, in a terminal, asks whether to run it for you (it asks for your password):

```bash
sudo apt install python3-venv
```

```bash
sudo apt install pipewire-bin
```

You can run `./install.sh` yourself at any time, for example to repair the installation. It never deletes your recordings.

**Installer options**

```bash
./install.sh --model small
```

downloads the "small" model without asking.

```bash
./install.sh --model none
```

skips the model download.

```bash
./install.sh --no-desktop
```

doesn't add the app to the applications menu.

---

## First-time model download

The app turns speech into text with a **Whisper speech model**, a file that is downloaded **once** (the only time the app needs internet) and is then used offline. Nothing is downloaded without your permission.

The installer offers to download `small`. You can also download a model at any time from **⚙ Settings → Whisper model → ⭳ Download selected model**, or in a terminal:

```bash
cd ~/Desktop/STT
```

```bash
.venv/bin/lts models download small
```

To see all models and which one is recommended for your computer:

```bash
.venv/bin/lts models
```

| Model | Download | Memory | Arabic quality | Speed on an 8-core laptop |
|---|---|---|---|---|
| tiny | 75 MB | 350 MB | poor | very fast; for testing only |
| base | 145 MB | 500 MB | poor | fast |
| **small** (recommended) | 485 MB | 1.1 GB | fair | **twice as fast as real time**: comfortable for live use |
| medium | 1.5 GB | 1.5 GB | good | slower |
| large-v3-turbo | 1.6 GB | 1.7 GB | good, clearly better than small | close to real time: live use is borderline on 8 cores |
| large-v3 | 3.1 GB | 2.8 GB | best | too slow for live use without a graphics card |

Models are stored in `~/.local/share/local-transcription-studio/models`. To use another disk, set `LTS_MODELS_DIR` in `.env` (see [Settings](#settings)).

`./start.sh` checks that the model chosen in Settings is downloaded. If it isn't, it shows the exact download command and its size. It never downloads one by itself. To remove a model you no longer use:

```bash
.venv/bin/lts models delete tiny
```

**Ollama (optional, for transcript refinement).** The app works fully without Ollama. It is only used if you choose **Terms + local language model** in Settings → Transcript refinement. In that case `start.sh` checks that Ollama is running and that the chosen model is installed, and tells you what to do if not. It never starts a second Ollama or downloads a model. To see your Ollama models and add one (your own decision; several GB):

```bash
ollama list
```

```bash
ollama pull granite4.1:8b
```

If Ollama is installed as a system service but stopped:

```bash
sudo systemctl start ollama
```

---

## Starting the app

From a terminal, in the app's folder:

```bash
./start.sh
```

Or from the applications menu: press the <kbd>Super</kbd> (Windows) key, type **Transcription**, and click **Local Transcription Studio**.

The app opens in your web browser at **http://127.0.0.1:7860**. This address works only on your computer; nobody on your network can open it. The terminal prints it too, so you can open it yourself if the browser doesn't open. The app keeps running in this terminal.

Before each start, `start.sh`:

- checks Linux, Python, the project folder and the audio recording tool;
- installs the libraries if they are missing or out of date (into `.venv` only);
- if the app is already running, opens it again instead of starting a second copy;
- creates missing folders, settings and the database (existing ones are never overwritten or deleted);
- checks the sound system and audio devices, the speech model chosen in Settings, Ollama (only if refinement uses it), the disk space and the port;
- explains every problem in plain words, and logs it in `~/.local/share/local-transcription-studio/logs/start.log`.

If recording is not possible (for example no audio server), it says why and starts anyway: you can still open, edit and export transcripts. Problems that make the app unusable (for example the port is taken) stop the start with a message.

**Options**

| Command | What it does |
|---|---|
| `./start.sh --no-browser` | start without opening a browser tab |
| `./start.sh --port 7870` | use another address (or set `LTS_PORT` in `.env`) |
| `./start.sh --check` | only run all the checks; does not start the app |

`./run.sh` still works too: it now just runs `./start.sh`.

### Stopping the app

Any of these stops it. If a recording is running, it is stopped and saved first, and the remaining audio is transcribed before the app closes.

- Press <kbd>Ctrl</kbd>+<kbd>C</kbd> in the terminal where `./start.sh` runs.
- Click **⏻ Quit** (top right) in the app and confirm.
- From another terminal, in the app's folder:

  ```bash
  ./stop.sh
  ```

  `stop.sh` stops only this app's own process (found through its lock file), never anything else, and never deletes data.

Closing only the browser tab does *not* quit the app. Open the address again to return to it.

---

## Audio device configuration

### Selecting the system audio monitor

Linux calls the recording of what your computer plays an output **monitor**. The app lists only these, labelled **"System audio: …"**, with your microphone shown separately, so they can't be confused.

1. Open the **● Record** tab.
2. Under **Audio source**, keep **System audio only (recommended)**.
3. In **System audio (what you hear)**, choose:
   - **"Follow current output"** (recommended, and the default for a new set-up): records whichever output Ubuntu plays to, also when you switch between speakers and headphones during a recording. It shows the output in use now, e.g. "(now: … · Headphones (built-in))".
   - or one specific output (built-in, **USB**, **Bluetooth**, **HDMI**: the type and the active port are shown). Then only that output is recorded.
4. The box below shows **Sound plays on** (the output Ubuntu uses now) and **Recording** (what will be recorded), and confirms that your microphone is **not** recorded. If they don't match, it warns you before you start.

**Listening with headphones.** You can wear headphones and listen normally: the app records the sound going *to* the headphones (the output's monitor), never the microphone, and you don't need to enable any microphone.

- **Wired headphones** in the laptop's jack are the same output as the speakers (only the port changes to "Headphones"), so either choice records them.
- **Bluetooth and USB headphones** are separate outputs. With **Follow current output** the recording moves to them when Ubuntu switches to them (PipeWire does this by itself). With a specific output chosen, the app does not switch: while recording, it shows "Sound plays on: …" under the level meter and warns if you hear one output but another is recorded, or if the recorded output disappears.

The app remembers your choice, and **Quick Start** on the Dashboard uses it. If that device is unplugged later, the app records from the default output instead and tells you; your choice is kept for when the device is back.

If you plug in headphones or change the output in Ubuntu's **Settings → Sound**, click **⟳ Refresh devices**.

Tested on this machine (Ubuntu 24.04, PipeWire 1.0.5, WirePlumber 0.4.17): see [docs/HEADPHONES.md](docs/HEADPHONES.md) for exactly which devices were tested and how.

To see the devices in a terminal:

```bash
~/Desktop/STT/.venv/bin/lts devices
```

To check the whole audio set-up without starting the app (sound server, a system-audio monitor to record from, the microphone):

```bash
./start.sh --check
```

The app never changes your audio configuration: it only reads the output's monitor. If no monitor is found, `start.sh` says so. The usual fixes: log in to the desktop (the sound server runs per desktop session), make sure an output is enabled in **Settings → Sound**, then run `./start.sh --check` again.

### Recording your microphone too

Choose **System audio + Microphone** and pick the microphone. Use headphones: with speakers, the microphone also picks up the computer's sound, and the app warns you about this.

---

## Recording

1. **Play** your lecture or video in VLC, Chrome or any other app. The volume does not matter much: quiet audio works too.
2. **Start:**
   - **⌂ Dashboard → ● Quick Start Recording** uses your saved device, or
   - **● Record → ● Start** after choosing the device.

   The first start of the day takes a few seconds while the model loads. Recording begins at once and nothing is missed.
3. **Watch the live transcript.** Text appears about every 15 seconds, after each part is transcribed. The level meter shows that sound is arriving. If it stays flat, see [Troubleshooting](#troubleshooting).
4. **❚❚ Pause** stops recording without ending the session (for example during a break in the video), and **▶ Resume** continues it. The transcript continues with the correct times.
5. **■ Stop & save** ends the recording. Everything is saved at once. If some parts are still waiting to be transcribed, they finish in the background, and you can already start reading.
6. **✕ Cancel** asks whether to **keep the audio** or **discard the recording**. Nothing is thrown away without asking.

Afterwards, use **✎ Edit this transcript** or **📂 Open session folder**.

### Is everything transcribed?

The recording is cut into parts ("chunks") of about 15 seconds, at pauses where possible. Each chunk gets a unique id and its real start and end time in the recording. While you record and after Stop, the **● Record** tab shows:

```
Audio duration        00:10:35
Captured chunks       43
Transcribed chunks    43/43
Still processing      0
Failed chunks         0
Final audio buffer    processed ✓
Status                Completed
```

- **Transcribed chunks 43/43** means every part of the audio was given to the speech engine, and nothing was lost between parts. It does **not** guarantee that every word was recognised correctly.
- **Still processing** counts chunks waiting in line. Audio keeps being recorded while earlier chunks are transcribed (the line is saved to disk if it grows long), so slow transcription delays the text but never drops audio.
- **Final audio buffer** is the audio after the last cut. It is transcribed after you press Stop, before the status becomes **Completed**.
- **Completed with errors** means a chunk could not be transcribed (its audio is saved) or the final check of the chunks found a problem. The recording is never shown as simply "Completed" in that case.
- **Sound with no text at 00:04:10** lists places where there is sound but the speech engine wrote no words. Listen there: it may be skipped words, or just music or noise. No text is invented for them.
- Text the app kept **out** of the transcript is never thrown away silently. It is listed, with the reason, in `removed.jsonl` in the session folder:
  - words heard twice where two chunks overlap;
  - a known invented line such as "اشتركوا في القناة" on music or silence;
  - the model repeating its own previous sentence over a quiet moment.

  A sentence the speaker really says twice is kept, because there is speech under it.

Tips for good results:

- Choose the language in **⚙ Settings → Language**. **Arabic mode** is best for Egyptian lectures with English terms; **Auto-detect** works when you don't know the language.
- Add the technical words of your course to **⚙ Settings → Custom vocabulary**.
- Silence and pauses are skipped, and no text is invented for them. Speech played very quietly is still transcribed.
- Repeated words ("يعني يعني") and short connecting words are kept as spoken; nothing is summarised or shortened.

---

## Editing transcripts

Open the **✎ Edit** tab, choose a **Session** and click **Open**. You can also click a session on the Dashboard, or use **✎ Open in editor** in History.

- The text box has one line per segment: `[00:01:05] text`. Correct words and punctuation freely.
- **Find / Replace all** fixes a misheard term everywhere at once (whole words only). For example, replace "الكوبرنيتس" with "Kubernetes".
- The **preview** shows each line in its own direction: Arabic right to left, English left to right.
- **💾 Save changes** saves your edited version. The original generated transcript stays unchanged. Use **↺ Show generated transcript** to see it, and **Replace generated transcript…** (which asks first and keeps a backup) to replace it.
- Unsaved changes are **autosaved as a draft**. If you leave or the app closes, you are offered **Restore my unsaved changes** next time.
- With refinement on, a session opens in the **Refined transcript** view. Switch to **Raw transcript** above the text box to see and edit exactly what the speech recognition produced. Each view has its own saved edits and drafts.

---

## Transcript refinement

The speech engine's output (the **raw transcript**) is accurate to what it heard, but hard to read: short lines, and English terms often written in Arabic letters. The **Refined transcript** is the same speech made readable:

```
Mohamed H.Elsayed's audio:

[0:04] "احنا في الفيديو ده هنبدأ نشرح مفهوم جديد في الـ Kubernetes واللي هو اسمه Labels and Selectors. …"

[0:37] "طب احنا دلوقتي لو حابين ان احنا نجمع مجموعة معينة هنعمل ايه؟ …"
```

What it does, in order:

1. **Paragraphs.** Lines are grouped into paragraphs at pauses and where a new explanation starts ("طب"، "تعالوا نشوف"، "يعني مثلاً"…). Each paragraph starts with the real time of its first words, taken from the speech engine; two paragraphs never show the same time.
2. **Technical terms in English** (instant). "الكيوب بروكسي مسؤول عن الكومينيكيشن بين البودز" becomes "الـ Kube-Proxy مسؤول عن الـ Communication بين الـ Pods". The context is checked: a subject's terms are only written in English when that subject really occurs in the session (at least two different terms of it). Everyday Egyptian words are never changed.
3. **Commands in exact syntax** (instant). A spoken `kubectl` command is written as typed: "كيوب كتل جت بودز داش داش شو ليبلز" and "kubectl getpods-show-labels" both become `kubectl get pods --show-labels`; "kubectl apply-f" becomes `kubectl apply -f`; "dash dash overwrite" becomes `--overwrite`. Only what was said is written: a command starts at a spoken `kubectl`, a flag gets its dashes only if a dash was said, and names and values (`bud yaml`, `engineX`, `DolphinAid-1`) are kept exactly as recognised, never "corrected" into what might have been typed.
4. **Selector operators** IN, NOTIN, EXISTS are written that way only where the speaker names or lists them as operators ("حاجه اسمها N و Note N و Existence" → "حاجه اسمها IN و NOTIN و EXISTS"). The English word "in" and the Arabic "ان" are never touched, and inside an expression (`app in (frontend)`) kubectl's lower case is kept.
5. **Optional: a local language model** (Ollama, on this computer only) for spelling and punctuation. It never gets the last word: every change it proposes is compared word by word with the raw text, and it is refused if it would drop words that were said, add words that were not, translate, or turn Egyptian Arabic into MSA. Refused changes keep the raw words, and the paragraph is marked for review. This step is slow: see [docs/REFINEMENT.md](docs/REFINEMENT.md).

Passages the speech engine itself was unsure about are **marked for review** (listed above the text) instead of being guessed. A word that only *sounds like* a term (it is not one of the term's listed spellings) is written as the term only if the speech engine was at least 50 % sure of it; otherwise it stays as recognised and the note names it. The raw transcript is never changed by refinement; it stays in the Raw view and in the session folder.

**Refinement never removes spoken words.** Every refined paragraph is compared word by word with the raw one. If any step would leave a spoken word out (even a repeated "يعني"), the paragraph is kept exactly as recognised and marked for review. The line above the text says so: "Every one of the 401 recognised words is kept".

**Refine again** runs the refinement again, for example after you correct the raw transcript or add terms to the vocabulary. If you had edited the refined text, it asks first.

To teach the app a new term, add it in **⚙ Settings → Custom vocabulary**, optionally with how it sounds:

```
[Kafka]
Kafka = كافكا | كافكه
Topic = توبيك
```

The section `[Selector Operators]` is special: its words (IN, NOTIN, EXISTS and how they were heard, e.g. `NOTIN = not in | note n | نوت ان`) are changed only where operators are being named, and are not sent to the speech engine as hints. The kubectl command words (verbs, resources, flags) are built in (`refine/commands.py`).

If your vocabulary file was never edited, the app uses the current built-in list (which now includes the labels-and-selectors terms). An edited file is never replaced: to get the new terms, add them yourself or delete the file to regenerate it.

---

## Exporting TXT

In the **✎ Edit** tab, under Export:

1. Choose **Lecture transcript** (`Speaker's audio:` heading, then one `[0:23] "…"` paragraph per block; the speaker name is set in Settings), **Plain transcript** (text only) or **Timestamped transcript** (`[00:01:05]` before each line). Export uses the view on screen: the Refined view when refinement is on, else the raw transcript.
2. Choose the **Output folder** (default: `~/Documents/Transcripts`) and a **File name** (the session title by default).
3. Click **⭳ Export TXT**. The file is saved in UTF-8 (Arabic displays correctly in any editor), and a download link appears. An existing file is never overwritten: a number is added to the new name.

**⧉ Copy all text** copies the same text to the clipboard. Both use what is on screen, saved or not.

You can also export again from **☰ History**, in plain text, text with timestamps or JSON.

---

## Managing history

The **☰ History** tab lists every session, newest first.

- **Search by title**, and **Sort** by date, title or length.
- Click a session to see its details: date, length, device, model, language, status and files.
- **Rename**, **✎ Open in editor**, **⭳ Export**, **📂 Open folder**.
- **Delete audio only…** keeps the transcript but frees the disk space. **Delete session…** moves the session to the Trash, so you can restore it from Files. Both ask first and show the size.
- Only the app's own recordings are ever deleted, never the video or audio file you were playing.

Sessions are stored in `~/.local/share/local-transcription-studio/sessions/`. Each session is one folder with `system.wav` (the audio), `transcript.txt`, `transcript_timestamps.txt`, `transcript.json` and `session.json`. Refinement adds `transcript_refined.json` / `.txt` (and `transcript_refined_edited.*` for your edits of it) next to them.

---

## Settings

**In the app (⚙ Settings):**
- Whisper model and download
- Language
- Chunk duration
- Compute type
- Custom vocabulary (terms by category, with optional Arabic spoken forms)
- **Transcript refinement**: **Enable Transcript Refinement** (off = raw transcript only, in the editor and in exports), technical terms only or terms + local language model, which installed Ollama model, and the **speaker name** for the lecture export heading
- Output folder
- What happens to the audio: **Keep audio recordings**, **Keep transcripts only** (the audio is deleted after transcription) or **Delete the audio after the transcript is exported**
- **🧹 Clean up temporary files**: removes leftovers of interrupted sessions

**For the launcher (`.env` file):** copy the example once, then edit it with any text editor:

```bash
cd ~/Desktop/STT
```

```bash
cp .env.example .env
```

```bash
gedit .env
```

| Setting | Default | Meaning |
|---|---|---|
| `LTS_PORT` | `7860` | the local address becomes `http://127.0.0.1:PORT`; change it if another program uses 7860 |
| `LTS_OPEN_BROWSER` | `1` | `0` = don't open a browser tab on start |
| `LTS_MODELS_DIR` | `~/.local/share/local-transcription-studio/models` | where speech models are kept |
| `LTS_AUDIO_BACKEND` | `auto` | `pipewire` or `pulse` to force one; leave it on `auto` |

**Where everything is**

| What | Where |
|---|---|
| Settings and vocabulary | `~/.config/local-transcription-studio/` |
| Database, recordings, logs, models | `~/.local/share/local-transcription-studio/` |
| Exported TXT files | `~/Documents/Transcripts/` (you can change this) |
| Program | this folder (`.venv` holds the libraries) |

---

## Offline operation and privacy

- After installation and one model download, **no internet is needed**. This was tested by running recording and transcription with the network completely switched off.
- The app makes **no internet connections at all**: no updates, no telemetry, no analytics, no fonts or scripts from the web.
  - Telemetry built into the libraries (ONNX Runtime, Gradio, Hugging Face) is switched off when the app starts.
  - This was checked by tracing every network connection the app made during recordings: there were none.
- The app's web page is served only on `127.0.0.1`, so other computers on your network cannot reach it.
- Your files are created readable only by you. Temporary download copies are kept in a private folder that is emptied when the app closes.
- Models are downloaded only when you ask, with `lts models download` or the Download button.

---

## Troubleshooting

To check everything at once:

```bash
~/Desktop/STT/.venv/bin/lts check
```

Each line says OK, WARN or FAIL, with what to do.

| Problem | Solution |
|---|---|
| **The transcript stays empty and the level meter is flat** | You are recording a different output than the one playing. In **● Record**, choose the output marked **(default)**, or the one you hear sound from, and click **⟳ Refresh devices**. Check that the video isn't muted in the player. |
| **"No system audio output was found"** | Enable an output in **Settings → Sound** (speakers, headphones or HDMI), then click **⟳ Refresh devices**. |
| **"The 'small' model is not downloaded yet"** | Connect to the internet once and run `.venv/bin/lts models download small`, or use **⚙ Settings → ⭳ Download selected model**. |
| **"Local Transcription Studio is already running"** | It is open in another tab or window: `start.sh` opens it for you. To restart it, run `./stop.sh` (or click **⏻ Quit**), then `./start.sh`. |
| **"port 7860 is used by another program"** | Set another port in `.env` (`LTS_PORT=7870`) or run `./start.sh --port 7870`. |
| **"Audio server: … " warning, and recording does not work** | Run `./start.sh` from a terminal *in your desktop session* (not over SSH or as another user). Check that sound works, then `systemctl --user status pipewire pipewire-pulse`. If `pw-record` is missing: `sudo apt install pipewire-bin`. |
| **"the model chosen in Settings … is not downloaded"** | Run the command shown (for example `.venv/bin/lts models download small`), or choose a model you have in ⚙ Settings. |
| **"Refinement: … Ollama is not running"** | Only matters if you chose the local language model for refinement. Start Ollama (`sudo systemctl start ollama`) or choose **Technical terms only**. The app works either way. |
| **The first `./start.sh` stops while installing** | It needs internet the first time. Read the last message: it names the problem (for example a missing `python3-venv`). Fix it and run `./start.sh` again; what was already installed is kept. |
| **`start.sh stopped: line … failed`** | An unexpected error. The line and command are shown and written to `~/.local/share/local-transcription-studio/logs/start.log`; include that file when asking for help. |
| **"Not enough free disk space to record"** | Free some space. In **☰ History**, **Delete audio only…** frees about 115 MB per hour of recording while keeping the text. |
| **The text falls further and further behind** | The model is too slow for this computer. In **⚙ Settings**, choose `small` instead of `large-v3-turbo`, and close other heavy programs. Nothing is lost: after **Stop**, the rest is transcribed. |
| **English words come out in Arabic letters** | Common with the `small` model. Add the words to **Custom vocabulary**, use **Find / Replace all** in the editor, or try `large-v3-turbo` if your computer is fast enough. |
| **Nothing happens when clicking the menu icon** | Open a terminal and run `~/Desktop/STT/start.sh` to see the message. The launcher also writes `~/.local/share/local-transcription-studio/logs/run.log`. |
| **The installer says `python3-venv` or `pipewire-bin` is missing** | Run the `sudo apt install …` command it shows (once), then `./install.sh` again. |
| **Something else** | Look at `~/.local/share/local-transcription-studio/logs/app.log` (and each session's `session.log`). |

---

## Uninstalling

```bash
~/Desktop/STT/uninstall.sh
```

- **Always removed:** the libraries (`.venv`) and the menu entry.
- **Removed only if you answer yes (the default is no):**
  - the speech models;
  - your recordings and transcripts (asked twice);
  - the database and settings.
- **Never touched:** exported TXT files and this source folder.

---

## Architecture

```
 Media player (VLC, Chrome…) ──► PipeWire / PulseAudio output
                                        │ monitor of the output (not the microphone)
                                        ▼
 audio/        AudioDeviceManager (find devices) ─► AudioRecordingManager (pw-record / parec,
               16 kHz mono, WAV on disk, levels, pause/resume, disk-space guard)
                                        │ continuous audio blocks
                                        ▼
 pipeline/     Chunker (cuts at pauses, ~15 s) ─► queue (spills to disk if the model falls behind)
               ─► transcription worker ─► merger (removes overlap duplicates) ─► store (segments.jsonl)
                                        │
 transcription/ TranscriptionEngine: faster-whisper (CTranslate2, int8 on CPU), language mode,
               custom vocabulary, local models only
                                        │
 storage/      SQLite history (sessions.db), session folders, retention, recovery after crashes
 refine/       paragraphs (real timestamps) ─► technical terms ─► optional local LLM (Ollama,
               127.0.0.1) ─► fidelity guard (keeps only changes that cannot alter what was said)
 app/          StudioController (one place for all actions), editor, export
 ui/           Gradio web interface on 127.0.0.1 (layout and wiring only)
 cli.py        lts command: gui, live, transcribe, devices, models, setup, check
```

- Recording and transcription run on separate threads: the recorder never waits for the model. It was tested with 10 minutes of lecture audio, compared sample by sample with the original.
- More detail is in [docs/](docs/): `ARCHITECTURE.md`, `PIPELINE.md`, `GUI.md`, `STORAGE.md`, `EDITOR_EXPORT.md`, `REFINEMENT.md` (refinement, evaluation and benchmarks) and `QA_REPORT.md` (test results and measurements).

---

## Command-line use

Everything is also available as the `lts` command. Run `source .venv/bin/activate` first, or write `.venv/bin/lts`.

| Command | What it does |
|---|---|
| `lts gui` | start the app (what `start.sh` does after its checks) |
| `lts live --seconds 600` | record system audio and print the transcript live in the terminal |
| `lts transcribe lecture.mp4 --language ar` | transcribe an existing audio or video file |
| `lts devices` | list audio devices |
| `lts models`, `lts models download small`, `lts models delete tiny` | manage speech models |
| `lts check` | check the installation |
| `lts setup` | create the folders and database (the installer runs this) |
| `lts vocab` | show the custom vocabulary file |

**Running the tests (for developers):**

```bash
.venv/bin/pip install -r requirements-dev.txt
```

```bash
.venv/bin/pytest
```

---

## Known limitations

- **Egyptian Arabic is supported, not perfect.** The text is faithful to the Egyptian phrasing; it is not converted to MSA or translated. But with `small`:
  - many English terms are written in Arabic letters ("الكوبرنيتس" for Kubernetes);
  - some short terms are misheard.

  `large-v3-turbo` is clearly better but needs a fast computer.
- **The first sentence of a recording is occasionally written in MSA** ("نحن في هذا الفيديو سنكمل" for "احنا في الفيديو ده هنكمل"). With nothing said before it, Whisper sometimes drifts to MSA: measured on 1 chunk in 31. The vocabulary hotwords were kept on anyway, because they keep 73 % more English terms in English. Correct that line in the editor.
- **"Transcribed chunks 43/43" is not "every word correct".** It proves every part of the audio reached the speech engine. "Sound with no text" points to skipped stretches of 1.5 s or more; a single misheard or missing short word inside a sentence can only be found by listening.
- On a computer without a graphics card, the text appears 20–75 seconds after the speech.
- Tested with VLC and Brave, which is built on the same engine as Google Chrome. Chrome itself was not available on the test computer.
- The app is opened in a web browser; it has no window of its own.
- Not tested on a computer with an NVIDIA graphics card.

- **Commands and terms are only as good as what was heard.** Refinement writes a spoken `kubectl` command in exact syntax and the vocabulary's terms in English, but it never guesses: a command heard too garbled ("كيوبست الـ Label"), a misheard value (`env equal broad` for env=prod) or a command that was typed but not said stays as recognised. On the Kubernetes lectures, 13 of 37 typed commands came out exactly (none before refinement): see [docs/PHASE13_REPORT.md](docs/PHASE13_REPORT.md).
- **Refinement** writes terms in English only if they are in the vocabulary and their subject occurs in the session. It does not guess garbled Arabic words (it marks unsure passages for review instead). The optional local language model is slow on a computer without a graphics card and, in the measurements, did not improve on the terms step: see [docs/REFINEMENT.md](docs/REFINEMENT.md).

See [docs/QA_REPORT.md](docs/QA_REPORT.md), [docs/DELIVERY_REPORT.md](docs/DELIVERY_REPORT.md), [docs/PHASE10_REPORT.md](docs/PHASE10_REPORT.md) and [docs/PHASE12_REPORT.md](docs/PHASE12_REPORT.md) (completeness: chunks, quiet speech, VAD, model choice) for all test results and measurements.
