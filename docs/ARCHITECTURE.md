# Local Transcription Studio — Phase 1 Architecture

Status: **Draft for approval** · Date: 2026-12-22 · Scope: architecture only, no implementation

---

## 0. Hardware assessment of this machine (already run)

| Item | Detected | Consequence |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS, kernel 6.8 | Target platform confirmed |
| CPU | AMD Ryzen 7 4800H, 8 cores / 16 threads, AVX2 | Good CPU inference with CTranslate2 int8 |
| RAM | 7.1 GiB total, **~2.1 GiB free** at check time, 2 GiB swap | **Main constraint.** Keep model ≤ ~1 GB RAM for live mode; avoid loading two models at once |
| Disk | 18 GB free on `/` | Enough: models 0.5–1.6 GB each, audio ~115 MB/hour (16 kHz mono WAV) |
| GPU | NVIDIA GTX 1650 Ti Mobile (TU117, 4 GB, Turing) + AMD Vega 6 iGPU | CUDA-capable hardware… |
| NVIDIA driver | **`nouveau` loaded, no proprietary driver, no `nvidia-smi`** | …but **CUDA is not usable right now**. CPU is the default path |
| Audio server | PipeWire 1.0.5 + `pipewire-pulse` (PulseAudio compatibility) | Sink monitors available over the Pulse protocol |
| Audio devices | Sink: built-in analog stereo (default); Bluetooth sink present; Source: built-in mic | Capture from `<default sink>.monitor` |
| Audio tools | `pw-record`, `wpctl` present; **`pactl`/`parec` missing** (package `pulseaudio-utils`); **`ffmpeg` missing**; `libportaudio2` present | Phase 2 installs `pulseaudio-utils` (client tools only, does not replace PipeWire) |
| Python | 3.12.3 system, `python3.12-venv` and `pip` present | Use 3.12 in a venv, no need to install 3.11 |

### Recommended Whisper defaults for this machine

| Mode | Device | Model | compute_type | Other | Expected |
|---|---|---|---|---|---|
| **Live (default)** | CPU | `small` (multilingual) | `int8` | `cpu_threads=8`, `beam_size=1`, VAD on | Comfortably faster than real time, ~0.5–0.7 GB RAM |
| Live, low memory | CPU | `base` | `int8` | same | Very light, lower accuracy |
| Accurate re-pass after Stop (optional) | CPU | `large-v3-turbo` | `int8` | `beam_size=5` | Roughly real time or slower on this CPU, ~1.5 GB RAM; run only after live model is unloaded |
| If NVIDIA driver installed later | CUDA | `large-v3-turbo` | `int8_float16` | `beam_size=5` | Fits in 4 GB VRAM, well faster than real time |

If lectures are **English only**, `distil-large-v3` / `small.en` are faster at equal accuracy. See open questions at the end.

> Enabling CUDA requires installing the proprietary NVIDIA driver (`ubuntu-drivers` recommends `nvidia-driver-620-open`) and the pip wheels `nvidia-cublas-cu12` + `nvidia-cudnn-cu12`. No system CUDA toolkit is needed. This is a system change and is **optional**; the app must work fully without it.

### Diagnostic module plan (runs at first launch and from a “System check” tab)

`diagnostics.py` collects the following without extra dependencies, caches it as JSON and derives defaults:

| Check | Method |
|---|---|
| CPU model, cores, AVX2/AVX-512 | `/proc/cpuinfo`, `os.cpu_count()`, `os.sched_getaffinity` |
| RAM total / available | `/proc/meminfo` (`MemAvailable`) |
| Disk free at data dir | `shutil.disk_usage` |
| GPU presence | `/sys/bus/pci/devices/*/vendor` (0x10de), `lsmod` for `nvidia` vs `nouveau` |
| CUDA usable | `ctranslate2.get_cuda_device_count()` (authoritative: what the engine can actually use) |
| Audio server | `pactl info` → `Server Name` (expects “PulseAudio (on PipeWire …)”); fallback `pw-cli info 0` |
| Audio devices | `pactl -f json list sinks` / `list sources` |
| Required binaries | `shutil.which("parec", "pactl", "pw-record", "ffmpeg")` |
| Model cache | presence/size of downloaded models |

Default-selection rules (`HardwareProfile → TranscriptionSettings`):

```
if cuda_devices > 0 and vram >= 4 GB: large-v3-turbo / cuda / int8_float16
elif ram_available >= 4 GB and cores >= 8: small / cpu / int8   (offer turbo as accurate re-pass)
elif ram_available >= 1.5 GB: base / cpu / int8
else: tiny / cpu / int8, warn user
cpu_threads = physical cores (not hyperthreads), capped at 8
```

---

## 1. System architecture

Layered, single process, a few threads. Gradio serves the UI on `127.0.0.1` only; all capture and inference happen in Python on the backend (the browser's microphone component is **not** used).

```mermaid
flowchart TB
  subgraph UI["Presentation (Gradio, 127.0.0.1)"]
    APP[app_ui: Record / Editor / History / Settings / System check tabs]
  end
  subgraph SVC["Application services"]
    SM[SessionManager]
    TE[TranscriptEditor]
    EX[ExportManager]
  end
  subgraph CORE["Core pipeline"]
    ADM[AudioDeviceManager]
    REC[AudioRecordingManager]
    SYS[SystemAudioCapture]
    MIC[MicrophoneCapture]
    CHK[AudioChunkManager]
    PIPE[TranscriptionPipeline]
    ENG[TranscriptionEngine<br/>faster-whisper / CTranslate2]
  end
  subgraph INFRA["Infrastructure"]
    DB[(DatabaseManager<br/>SQLite)]
    FS[(Audio files<br/>XDG data dir)]
    CFG[Config]
    LOG[Logging & errors]
    DIAG[Diagnostics]
  end
  APP --> SM & TE & EX & ADM & DIAG
  SM --> REC & PIPE & DB
  REC --> SYS & MIC
  SYS & MIC -.uses.-> ADM
  REC --> FS
  REC --> CHK --> PIPE --> ENG
  PIPE --> SM
  TE --> DB
  EX --> DB
```

Design rules:
- Dependencies point downward only. Core never imports Gradio. The UI can be swapped later without touching capture or inference.
- Components talk through small interfaces (`AudioSource`, `Transcriber`, `SegmentSink`), which allows fakes in tests.
- One `TranscriptionEngine` instance per process. The model loads once and is reused across sessions.

## 2. Data flow

```mermaid
sequenceDiagram
  participant P as External app (VLC/Chrome)
  participant PW as PipeWire sink
  participant C as SystemAudioCapture (thread 1)
  participant R as RecordingManager
  participant K as ChunkManager
  participant Q as chunk queue
  participant T as Pipeline worker (thread 2)
  participant S as SessionManager
  participant U as Gradio UI (polls 1 s)

  P->>PW: plays audio
  PW-->>C: sink.monitor PCM (s16le, 16 kHz, mono) via parec stdout
  C->>R: 100 ms frames
  R->>R: append to session WAV (crash-safe)
  R->>K: frames
  K->>K: VAD, cut at silence (target 15–30 s)
  K->>Q: AudioChunk(start_ts, end_ts, samples)
  Q->>T: next chunk
  T->>T: engine.transcribe(chunk, prompt = previous text tail)
  T->>S: Segments (absolute timestamps)
  S->>S: INSERT segments (SQLite)
  U->>S: get_live_state()
  S-->>U: transcript text, lag, level meter, status
```

On **Stop**: capture ends → ChunkManager flushes the remaining partial chunk → worker drains the queue → session marked `completed` → editor opens with the full transcript. The UI shows “Finishing… N chunks left” while it drains.

## 3. Component responsibilities

| Module | Responsibility | Does not do |
|---|---|---|
| **AudioDeviceManager** | Lists sinks, sources and monitors via `pactl -f json`; resolves “follow default output” (`@DEFAULT_MONITOR@`); flags monitor vs mic; watches for device changes (re-query on demand) | Capture audio |
| **SystemAudioCapture** | Implements `AudioSource` for a monitor source: spawns `parec`, reads raw PCM from stdout in a thread, emits frames, detects process death | Write files, chunk |
| **MicrophoneCapture** | Same `AudioSource` interface for a real input source (same backend, different device). Optional in v1 | — |
| **AudioRecordingManager** | Owns the active `AudioSource`; start/stop/pause; fans frames out to the WAV writer, level meter (RMS/peak) and ChunkManager; enforces one recording at a time | Transcription |
| **AudioChunkManager** | Buffers frames; Silero VAD (bundled with faster-whisper) or energy fallback; cuts chunks at silence between min 10 s and max 30 s; hard cut at 30 s; tracks absolute offsets | Inference |
| **TranscriptionEngine** | Loads and unloads the faster-whisper model (device, compute_type, threads, download_root, `local_files_only`); `transcribe(samples, language, prompt) → [Segment]`; reports model load and memory errors clearly | Threading, persistence |
| **TranscriptionPipeline** | Worker thread consuming the chunk queue; maintains context prompt across chunks; maps chunk-relative to absolute timestamps; measures real-time factor and backlog; emits segments to a `SegmentSink` | UI |
| **TranscriptEditor** | Loads segments into editable text; keeps **raw** (machine) and **edited** text separately; autosave as versioned edits; find/replace; optional timestamps toggle | Export formats |
| **SessionManager** | Orchestrates a session lifecycle (`idle → recording → finishing → completed / failed`); creates DB rows; exposes live state for UI polling; crash recovery of `recording` sessions at startup | Low-level audio |
| **ExportManager** | TXT export (plain, or with `[hh:mm:ss]` timestamps); UTF-8; safe filenames; later SRT/VTT/Markdown | — |
| **DatabaseManager** | SQLite connection (WAL), schema migrations (`PRAGMA user_version`), repository functions; thread-safe (one connection per thread) | Business logic |
| **Application UI** | Gradio Blocks: tabs, buttons, device dropdown, live transcript, level meter, editor, history list, settings; `gr.Timer` polling | Any processing |
| **Logging & errors** | `logging` with rotating file handler; app exception hierarchy (`AudioDeviceError`, `CaptureError`, `ModelLoadError`, `ModelNotDownloadedError`, `StorageError`); user-friendly messages mapped in the UI | — |
| **Diagnostics / Config** | Hardware profile (section 0); TOML config with validated defaults; XDG paths | — |

## 4. Project folder structure

```
STT/
├── pyproject.toml            # deps, entry point `lts`, pytest config
├── README.md
├── docs/ARCHITECTURE.md
├── scripts/
│   ├── install_system_deps.sh    # apt: pulseaudio-utils, ffmpeg (optional)
│   ├── download_models.py        # one-time online step
│   └── diagnose.py               # prints hardware report (CLI)
├── src/local_transcription_studio/
│   ├── __main__.py               # `python -m local_transcription_studio`
│   ├── app.py                    # composition root: wires components
│   ├── config.py                 # settings dataclasses, TOML load/save
│   ├── paths.py                  # XDG dirs
│   ├── errors.py
│   ├── logging_setup.py
│   ├── diagnostics.py
│   ├── audio/
│   │   ├── devices.py            # AudioDeviceManager
│   │   ├── source.py             # AudioSource protocol, AudioFrame
│   │   ├── pulse_backend.py      # parec subprocess reader (shared)
│   │   ├── system_capture.py     # SystemAudioCapture
│   │   ├── mic_capture.py        # MicrophoneCapture
│   │   ├── recorder.py           # AudioRecordingManager + WAV writer
│   │   ├── chunker.py            # AudioChunkManager
│   │   └── vad.py
│   ├── transcription/
│   │   ├── engine.py             # TranscriptionEngine
│   │   ├── models.py             # model catalogue, download/cache checks
│   │   └── pipeline.py           # TranscriptionPipeline
│   ├── sessions/
│   │   ├── manager.py            # SessionManager
│   │   ├── editor.py             # TranscriptEditor
│   │   └── export.py             # ExportManager
│   ├── storage/
│   │   ├── database.py           # DatabaseManager
│   │   ├── schema.sql
│   │   └── repositories.py
│   └── ui/
│       ├── gradio_app.py         # Blocks layout
│       ├── handlers.py           # thin callbacks → services
│       └── theme.py              # system fonts (no Google Fonts fetch)
└── tests/
    ├── conftest.py
    ├── fixtures/                 # speech_en_10s.wav, tone/silence generators
    ├── unit/
    ├── integration/
    └── ui/
```

Runtime data (outside the repo, XDG):

```
~/.config/local-transcription-studio/config.toml
~/.local/share/local-transcription-studio/studio.db
~/.local/share/local-transcription-studio/recordings/<session_uuid>/audio.wav
~/.local/share/local-transcription-studio/models/          # faster-whisper download_root
~/.local/state/local-transcription-studio/logs/app.log
```

## 5. Dependency list

Exact versions are pinned in Phase 2 in a lock file, after installation succeeds on this machine. Minimums:

| Package | Min version | Purpose | Notes |
|---|---|---|---|
| Python | 3.12 (system) | Runtime | 3.11 also works; 3.12 avoids installing a second interpreter |
| `faster-whisper` | ≥ 1.1 | Transcription, bundled Silero VAD | Pulls `ctranslate2`, `tokenizers`, `huggingface_hub`, `av` (PyAV, bundles FFmpeg libs for file decoding) |
| `ctranslate2` | ≥ 4.5 | Inference backend (int8 CPU, CUDA 12 + cuDNN 9 GPU) | Installed by faster-whisper |
| `numpy` | ≥ 1.26 | PCM buffers | |
| `gradio` | ≥ 5.0 | UI | Run with `analytics_enabled=False`, `share=False`, bound to 127.0.0.1 |
| `pytest` (dev) | ≥ 8 | Tests | plus `pytest-timeout` |
| `ruff` (dev) | latest | Lint/format | Optional |
| `nvidia-cublas-cu12`, `nvidia-cudnn-cu12` | optional extra `[cuda]` | GPU | Only if the NVIDIA driver is installed |

System packages (apt):

| Package | Required? | Why |
|---|---|---|
| `pulseaudio-utils` | **Required** | `parec` and `pactl` clients talking to `pipewire-pulse`. Installs no PulseAudio server |
| `pipewire-bin` | Already present | `pw-record` fallback backend |
| `ffmpeg` | Optional | Importing audio/video files and compressing archived recordings (later phases) |

Evaluated and **not** selected:
- **PyAudio**: needs build headers, and PortAudio cannot address individual Pulse/PipeWire monitor sources by name.
- **sounddevice**: same PortAudio limitation (it sees “pulse”/“default”, not `xxx.monitor`). Kept as a possible microphone fallback only, not a dependency in v1.
- **pulsectl / pasimple**: workable, but add native-binding surface; the `parec` subprocess is simpler, isolated (a crash cannot take down the app) and easy to test.
- **SQLAlchemy / ORMs**: unnecessary for ~4 tables. Standard-library `sqlite3` is used.
- **soundfile**: standard-library `wave` is enough for 16-bit WAV.

## 6. Audio capture strategy: system audio without a microphone

**How it works.** In PipeWire (and PulseAudio), every output device (*sink*) has a **monitor**: a virtual input carrying exactly the mixed digital audio being sent to that output. Reading from `alsa_output.<card>.analog-stereo.monitor` gives VLC, Chrome and Firefox audio **as digital samples, before it reaches the speakers**. No microphone is opened, no room noise is recorded, and the speakers can be quiet or muted (under PipeWire defaults the monitor is not scaled by the sink volume; to verify in Phase 3).

**Primary backend: `parec` subprocess**

```
parec --device=<monitor_name> --format=s16le --rate=16000 --channels=1 \
      --latency-msec=100 --raw --client-name="Local Transcription Studio"
```

- PipeWire resamples and downmixes to Whisper's native 16 kHz mono, so the app never resamples.
- A reader thread pulls fixed 3200-byte blocks (100 ms) from stdout and converts them with `numpy.frombuffer(..., int16)`.
- `@DEFAULT_MONITOR@` gives a “Follow current output” option, so switching to the Bluetooth headset keeps working.
- Device list: `pactl -f json list sources`, where entries with `monitor_of_sink` set are presented as “System audio: <sink description>”, and the rest as “Microphone: …”. The UI defaults to the monitor of the default sink.

**Fallback backend: `pw-record`** (already installed) for systems without `pulseaudio-utils`:
`pw-record --target <sink-node> -P stream.capture.sink=true --format s16 --rate 16000 --channels 1 -`

**Robustness**
- If the subprocess exits unexpectedly (device removed, PipeWire restart), raise `CaptureError`, keep the audio already saved, and offer “Resume on another device”.
- Silence watchdog: if the level stays at digital zero for over 10 s, the UI warns “No audio detected — is the video playing on the selected output?”.
- Level meter (RMS dBFS) updated every second in the UI.

**Later enhancement**: per-application capture (record only VLC's stream, ignoring notification sounds) by targeting a stream node with `pw-record`.

## 7. Transcription strategy

**Pseudo-streaming with VAD-cut chunks** (Whisper is not a true streaming model; a 30 s window is its native unit).

1. **Chunking.** Frames accumulate. Silero VAD (faster-whisper's bundled ONNX model, CPU, cheap) finds pauses. A chunk is emitted at the first pause ≥ 500 ms after 10 s of audio, or forcibly at 30 s. Silence-only chunks are dropped. Chunks carry absolute start offsets.
2. **Inference.** A single worker thread calls `model.transcribe(chunk, language=..., beam_size=1 (live), vad_filter=False (already done), condition_on_previous_text=True, initial_prompt=<last ~200 chars of transcript>, word_timestamps=False)`. The prompt keeps terminology and casing consistent across chunk boundaries without overlapping audio, which would duplicate words.
3. **Latency.** Text appears ~10–30 s behind the audio (chunk length plus inference time). Acceptable for lectures, and it gives much better accuracy than 2–3 s micro-chunks.
4. **Back-pressure.** The chunk queue is unbounded in memory (chunks are small: 30 s ≈ 1 MB). The pipeline tracks the real-time factor; if the backlog exceeds 2 minutes the UI suggests a smaller model. Audio is always saved to disk regardless, so nothing is lost.
5. **Language.** Auto-detect on the first chunk, then lock it for the session (avoids per-chunk language flips). User can force a language in Settings.
6. **Accurate re-pass (optional, after Stop).** Re-transcribe the saved WAV with `large-v3-turbo` and `beam_size=5`, using faster-whisper's own VAD on the full file. It produces a new raw version without overwriting user edits.
7. **Offline.** Models download once via `scripts/download_models.py` into the app's models dir. At runtime `local_files_only=True` and `HF_HUB_OFFLINE=1` are set, so no network calls happen; a missing model gives a clear `ModelNotDownloadedError`.
8. **Memory safety.** Only one Whisper model loaded at a time (important with 7 GB RAM). Switching model unloads the previous one first.

## 8. Storage strategy

**SQLite** (`studio.db`, WAL mode, `foreign_keys=ON`, migrations via `PRAGMA user_version`):

```sql
sessions(id TEXT PK /*uuid*/, title, created_at, ended_at, status /*recording|finishing|completed|failed*/,
         source_device, model_name, compute_type, language, duration_s, audio_path, notes)
segments(id INTEGER PK, session_id FK, chunk_index, start_s REAL, end_s REAL, text,
         avg_logprob REAL, no_speech_prob REAL, pass /*live|accurate*/)
transcript_versions(id INTEGER PK, session_id FK, created_at, kind /*raw|edited*/, content TEXT)
settings(key TEXT PK, value TEXT)   -- UI-level persisted preferences
```

- Segments are inserted as they arrive, so a crash loses at most the chunk in flight. On startup, sessions left in `recording` are marked `failed` but stay recoverable: their WAV is repaired (header rewritten from file size) and can be re-transcribed.
- Edits are stored as versions (autosave every few seconds when changed; keep last N). The raw machine transcript is never overwritten.
- **Audio**: 16 kHz mono 16-bit WAV per session (~115 MB/hour). Retention setting: keep forever / delete after export / delete after N days. Optional FLAC/Opus compression via ffmpeg later.
- **Exports**: user picks a destination; default `~/Documents/Transcripts/<date>_<title>.txt`.

## 9. Testing strategy

| Layer | What | How |
|---|---|---|
| Unit | Chunker cut logic, VAD fallback, level meter, timestamp mapping, prompt-tail logic, export formatting, config validation, default-selection rules | Synthetic numpy signals (tone + silence patterns), fake clock; no audio hardware or model |
| Unit | Device parsing | Recorded `pactl -f json` outputs as fixtures (monitor/mic/Bluetooth cases) |
| Unit | DB / repositories / migrations / crash recovery | `tmp_path` SQLite |
| Component | RecordingManager + Pipeline + SessionManager end-to-end | `FakeAudioSource` (streams a fixture WAV in real or fast time) + `FakeTranscriber` (deterministic text) |
| Integration `@slow` | Real faster-whisper `tiny` on a 10 s English speech fixture: non-empty text, expected keywords, timestamps monotonic | Skipped if model not downloaded |
| Integration `@pipewire` | Real capture: play a 1 kHz tone into the default sink with `pw-play`, capture the monitor with `parec`, assert energy at 1 kHz, and assert the mic was not used | Skipped in headless/CI environments |
| UI smoke | Gradio Blocks builds; handlers call services correctly | Build `Blocks` without `launch()`; call handler functions directly |
| Manual acceptance | The 9-step workflow in the brief with a real VLC lecture, 30+ minutes | Checklist in `docs/` |

Target: core logic ≥ 85 % coverage; hardware/model tests opt-in via markers.

## 10. Implementation roadmap

| Phase | Deliverable | Done when |
|---|---|---|
| **2. Foundation** | `pyproject`, venv, system deps script, config, XDG paths, logging, errors, `diagnostics.py` + `scripts/diagnose.py`, model download script | `diagnose.py` prints the section-0 report; `tiny` and `small` downloaded; tests run |
| **3. Audio** | DeviceManager, `parec` backend, System/Mic capture, RecordingManager, WAV writer, level meter | CLI `lts record --seconds 30` records VLC audio to WAV with the mic untouched; pipewire test passes |
| **4. Transcription** | Engine, VAD chunker, Pipeline, backlog/RTF metrics | CLI `lts live` prints transcript of a playing lecture; RTF < 0.5 with `small` on this CPU |
| **5. Persistence** | DatabaseManager, schema, SessionManager, crash recovery | Sessions and segments persisted; kill -9 mid-recording recovers |
| **6. UI** | Gradio app: Record, Editor, History, Settings, System check; ExportManager (TXT) | Full 9-step workflow works offline in the browser |
| **7. Hardening** | Accurate re-pass, device-change handling, silence watchdog, error UX, `.desktop` launcher, README | 60-minute lecture test with no data loss, Wi-Fi off |
| 8. Optional | CUDA enablement guide, SRT/VTT export, per-app capture, file import via ffmpeg | — |

---

## Open questions before Phase 2

1. **Lecture language(s)?** English only enables faster English-only/distilled models; Arabic or mixed languages need multilingual models (`small` → `large-v3-turbo`).
2. **CUDA:** install the proprietary NVIDIA driver (system change; makes `large-v3-turbo` live possible), or stay CPU-only for now?
3. **Keep recordings** after export by default, or delete them to save disk?
4. **Python:** OK to use the system Python 3.12 in a venv instead of 3.11?
