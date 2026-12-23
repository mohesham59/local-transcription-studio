# Phase 6: Session management and SQLite storage

## Where things are

| What | Where |
|---|---|
| Session database | `~/.local/share/local-transcription-studio/sessions.db` (SQLite, WAL mode) |
| Session folders | the output folder (default `~/.local/share/local-transcription-studio/sessions/`), one folder per recording |
| Exports | Settings → Export folder (default `~/Documents/Transcripts/`, created on the first export) |
| Settings | `~/.config/local-transcription-studio/app.json` (now includes `retention`, `export_dir`) |

**Folders are the source of truth; the database is the catalogue.**
- Each session folder holds its audio, `segments.jsonl` (written and fsync'd after every transcribed part), `chunks.jsonl` (one line per chunk: unique id, start/end on the recording, new-audio start, cut reason, status, places with sound but no text), `removed.jsonl` (every recognised piece kept out of the transcript, with its reason), `session.json`, and the transcript files.
- The database indexes them for the History screen: search, sort, titles, paths and status.
- If the database is lost or damaged, it is rebuilt from the folders. Sessions recorded before Phase 6 were imported automatically on first start.

Code:
- `storage/db.py`: the database.
- `storage/manager.py`: export, retention, deletion, usage and cleanup.
- `app/controller.py`: connects both to recording.
- `ui/app.py`: the History screen and Settings → Storage.

## Database

### `sessions` table (schema version 2)

| Column | Meaning |
|---|---|
| `id` | Session ID: a 32-character random UUID, primary key. New sessions use the full UUID; sessions from before Phase 6 keep their 8-character id. |
| `title` | Session title. It can't be empty and is at most 200 characters. The default is "Recording YYYY-MM-DD HH:MM". |
| `recording_date` | Local date of the recording (YYYY-MM-DD). |
| `started_at`, `ended_at` | Start and end time, ISO-8601 with time zone. |
| `duration_s` | Recording duration in seconds (must be ≥ 0). |
| `audio_source`, `recording_mode` | The device(s) recorded, and system only or system + microphone. |
| `model`, `language` | The Whisper model and the language setting used. `detected_language` is what the session decided. |
| `status` | Transcription status: recording, paused, finishing, completed, completed_with_errors, cancelled, interrupted or failed. |
| `transcript_path` | Your edited transcript if there is one, else the generated one. |
| `audio_path` | The original recording. `NULL` when the audio was not kept. |
| `folder` | The session folder. Unique. |
| `segments` | Number of transcript lines. |
| `created_at`, `updated_at`, `exported_at` | Row bookkeeping and the last export time. |

There are indexes on `started_at` (sorting by date) and on `title COLLATE NOCASE` (search).

### Reliability

- **Transactions:** every write is a single `BEGIN IMMEDIATE … COMMIT`. Any error rolls back, so nothing is half-written.
- **Crash safety:** WAL journal with `synchronous=FULL`, so a crash or power cut never leaves a partial row.
- **Threads:** one connection behind a lock. The recording threads and the UI can write at the same time; a test runs 5 threads × 20 sessions.
- **Error handling:**
  - Database errors become a readable `DatabaseError`.
  - Bookkeeping during a recording never stops the recording. If the database can't be written, the folder is still saved and the screen says "Your files are safe". The row is brought up to date from the folder on the next start.
- **Initialisation:** the file and the table are created on first start.
- **Damaged file:** it is renamed to `sessions.db.damaged-<time>` (kept, not deleted). A new database is built from the session folders, and the dashboard says so.
- **Unique IDs:**
  - `id` and `folder` are both unique.
  - If a folder is copied, the copy gets a new id instead of overwriting the original's row.
  - Search terms are passed as parameters, so `%` and `_` are taken literally. Sort orders come from a fixed list.

### Migration strategy

- The schema version is stored in `PRAGMA user_version`. `MIGRATIONS` in `db.py` is an append-only list: entry *n* upgrades version *n-1* to *n*.
- **On start:**
  - If the version is older, a copy of the file is first saved as `sessions.db.v<old>.bak`. Then each step runs in its own transaction, together with the version bump. A failed step is rolled back completely, the database is left as it was, and the app reports the error.
  - If the database was written by a newer app version, it is refused and not touched. The version is checked before anything changes the file.
- **To change the schema later:** append a new SQL entry. Never edit a released one.

## History screen (☰ History)

- **View previous sessions:** newest first. Each row shows the title, first words, date, length, status, line count, and markers for "edited" and "no audio".
- **Search by title:** results update as you type (or press Enter). Case doesn't matter, and Arabic works.
- **Sort:** newest first, oldest first, title A–Z, or longest first.
- **Open a previous transcript:** click a session for its details (date, start → end time, duration, source, model, language, status, file paths), then **Open in editor**.
- **Rename:** saved in the database and in the folder's `session.json`, so the title survives a rebuild. This also works while the session is recording.
- **Export again:**
  - Formats: text, text with timestamps, or JSON with segments.
  - The export uses your edited version if you have one.
  - It never overwrites an earlier export (it adds " (2)" to the name).
  - The file is written to the export folder, and a download link also appears.
- **Delete audio only… / Delete session…:**
  - Both ask first, naming the session and the size.
  - A deleted session goes to the **Trash** (restore it from Files). Only if the system has no Trash is it deleted permanently, and the message says so.
- **Open folder** opens the session folder in the file manager.

## Autosave and recovery

- **During a recording:**
  - Each finished part's text is appended to `segments.jsonl` and fsync'd before it appears on screen (Phase 4).
  - The database row is updated as each part is transcribed and when the state changes (recording, paused, finishing).
  - Device, mode and model are saved in `session.json` at the start.
- **After an unexpected close** (crash, `kill -9`, power loss), the next start:
  - repairs the WAV header;
  - writes the transcript files from everything already transcribed;
  - marks the session *interrupted*, in the folder and in the database;
  - says so on the dashboard.

  Rows that were still marked "recording" when the app died are synced again from their folders.

## Audio storage (Settings → Storage)

| Setting | What happens |
|---|---|
| **Keep audio recordings** (default) | Nothing is ever deleted automatically. |
| **Keep transcripts only** | The audio of a new recording is deleted once it has been completely transcribed. |
| **Delete the audio after the transcript is exported** | The audio is deleted after a successful export from History. |

Safety rules, enforced in `storage/manager.py` rather than in the UI:
- **Choosing a deleting setting asks first** and explains it. Choosing "Keep" never asks. Existing recordings are never changed by the setting.
- **Audio is only deleted when the transcript is complete:**
  - status *completed*;
  - no failed or untranscribed parts;
  - no errors.
  
  Cancelled, interrupted or partial recordings always keep their audio, and the screen says why.
- **Only this app's own recordings are ever deleted:**
  - `system*.wav` and `microphone*.wav`, never symlinks;
  - inside a folder whose `session.json` matches the database row.
  
  The video or audio you were playing in VLC, Chrome or Firefox is only ever heard through PipeWire. Its file is never opened, and tests check that it survives.
- The session that is currently recording can't be deleted, exported or cleaned.

## Storage management

Settings → Storage shows:
- total app storage;
- number of saved sessions;
- audio;
- transcripts;
- downloaded models;
- temporary files;
- database, logs and edit backups.

**Clean up temporary files** removes only leftovers:
- audio parts spilled to disk during a long backlog;
- half-written `*.tmp` and `*.part` files from a crash.

It skips the running recording, and never touches audio, transcripts, logs or edit backups.

## Tests

| Command | Result |
|---|---|
| `.venv/bin/pytest` | **208 passed** (3 consecutive runs), up from 162 |

What the new tests cover:
- **`tests/unit/test_storage.py` (34 tests), every database operation:**
  - initialisation and WAL;
  - add / get / update / rename / delete, including all the error cases;
  - unique ids, and that duplicate inserts leave nothing behind;
  - field and status validation, and the CHECK constraint with rollback;
  - a failed transaction changes nothing;
  - concurrent writers;
  - search: case-insensitive, Arabic, literal `%` and `_`;
  - all sorts and paging, and an unsafe sort value is rejected;
  - migration v1 → v2 keeps data and makes a backup; a failed migration is rolled back completely; a newer-version file is refused byte-for-byte untouched; a damaged file is set aside and rebuilt;
  - folder sync and rebuild, copied folders, broken folders, pruning;
  - export formats, use of edits, never overwriting;
  - audio deletion: asks first, only our files, symlinks never followed, someone else's folder refused, the running session refused;
  - Trash and no-Trash deletion;
  - all retention policies, and partial recordings keep their audio;
  - usage and cleanup.
- **`tests/unit/test_app_services.py` (+10):**
  - a recording is catalogued live from start to finish;
  - a discard leaves no row;
  - crash recovery keeps the row and the transcript;
  - old folders are imported;
  - "transcripts only" after a real pipeline run;
  - retention needs confirmation;
  - rename, export and delete through the controller;
  - edits update the transcript path;
  - **a database failure never stops a recording**;
  - storage usage and cleanup.
- **`tests/unit/test_ui_app.py` (+2):** History handlers (list, search, select, rename, export, ask → confirm delete) and the retention dialog. The existing test that every button is connected to an action now also covers the 12 new buttons.

**In the browser** (real PipeWire audio, `small` model; mostly 1024 px, plus the History screen at phone width):
- The 3 sessions from earlier phases were imported.
- Search (English and Arabic), sorting by date, details, rename with a mixed Arabic/English title, and export (file and download link) all worked.
- Delete audio: No left the file in place; Yes deleted it and showed "no audio". Delete session moved it to the Trash.
- Open in editor, storage figures, and cleanup of planted temp files all worked.
- Retention: No restored the setting; Yes saved it, and a real recording then had its audio deleted with a note.
- **Crash test:** I killed the app with `kill -9` while it was recording. After the restart, the session was "Recovered after interruption" with all 6 transcribed segments, transcript files written, the database row updated, and an integrity check of `ok`.

Fixed while testing:
- A failed upgrade was being treated as a damaged file.
- Refusing a newer database changed its header before the check.
- Early pipeline events tried to update a row that didn't exist yet.
- Search-as-you-type never fired (Gradio 6 doesn't send `input` events here; it now uses `change` and Enter).
- Cramped history rows.
- Five tabs overflowed on phones.
- The export time showed in UTC.

## Known limitations

- The Trash is used through `gio trash` (GNOME / Ubuntu). Without it, deletion is permanent, and the dialog result says so.
- Search covers titles only, as specified, not the transcript text.
- Sessions in an output folder you used earlier stay in the History after you change the output folder (their rows keep their paths). New untracked folders are only imported from the current output folder.
- The integration tests that load the real model (`-m integration`) were not rerun for this phase. The pipeline change was limited to a lock around writing `session.json`.
