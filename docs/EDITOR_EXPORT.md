# Phase 7: Transcript editor and export manager

## The Edit screen (✎ Edit)

| Part | What it does |
|---|---|
| **Text box** | One line per segment: `[hh:mm:ss] text`. Fix words, punctuation and technical terms, or delete lines. Press Enter for a new line: a line without a timestamp continues the segment above, and it stays a separate line (blank lines inside a segment are kept too). |
| **Preview** | Shows how the text reads. Each line chooses its own direction: right to left when at least 30% of its words are Arabic, otherwise left to right. So "Docker images بتتخزن في الـ registry" reads as the Arabic sentence it is. Arabic uses Noto Naskh Arabic. The text box itself uses per-line `unicode-bidi: plaintext`, and Arabic lines it loads get an invisible right-to-left mark, which is removed again when saving. |
| **Find / Replace all** | Corrects a misheard term everywhere, as whole words only. Timestamps are never changed. |
| **Save changes** | Writes `transcript_edited.txt`, `_timestamps.txt` and `.json`. The generated transcript stays unchanged. *Replace generated transcript…* asks first and keeps a backup. |
| **Export** | Choose **Plain transcript** or **Timestamped transcript**, an **Output folder** and a **File name**, then **⭳ Export TXT** (the file is saved and a download link appears) or **⧉ Copy all text**. |

**Export and Copy use what is on screen**, saved or not. Copy puts on the clipboard exactly the text Export would write: the server renders both formats into the preview, using the same code as the export, so they can't differ.

## Formats

**Plain transcript** (only the spoken text):
```
وزي ما كنا قلنا قبل كده إن الـ Pod هي أصغر Component في Kubernetes.
The container is running inside the Pod.
```

**Timestamped transcript** (each segment with its start time):
```
[00:00:05] وزي ما كنا قلنا قبل كده إن الـ Pod هي أصغر Component في Kubernetes.
[00:00:12] The container is running inside the Pod.
```

## File names

| Case | Result |
|---|---|
| Default name | title, made safe, plus the recording date, e.g. `kubernetes_lecture_2026-12-22.txt`. The timestamped version adds `_timestamps`: `kubernetes_lecture_2026-12-22_timestamps.txt`. |
| Unsafe characters in the title | Lower case; spaces and symbols become `_`; Arabic letters are kept (`محاضرة_docker_2026-12-22.txt`). The name is limited to 100 characters, and a default title "Recording 2026-12-22 14:05" doesn't get the date twice. |
| A custom name you type | `/`, `\` and `..` are refused, since the folder is chosen separately. Characters other systems forbid become `_`, spaces become `_`, and `.txt` is added. A leading dot (hidden file) is removed, and reserved names (`CON`, `NUL`…) get `_transcript` added. |
| The file already exists | **It is never overwritten**: `_2`, `_3`… is added, and the message says so. A symlink with that name isn't followed either. |
| Output folder | It must be a full path. It is created if needed, and its write permission is checked. The folder you export to becomes the default (also shown in Settings). |

Files are written to a temporary file, flushed to disk, then hard-linked to the final name. A file therefore appears complete or not at all, and the link fails rather than replacing a file. On drives without hard links (FAT/exFAT USB sticks), the file is created with exclusive-create instead, which still never overwrites.

## Text integrity

- **UTF-8** with `\n` line endings and no byte-order mark (`file` reports "Unicode text, UTF-8 text"). Windows `\r\n` line endings typed or pasted in are converted to `\n`.
- **Arabic is never altered:**
  - no Unicode normalisation or letter "fixing";
  - diacritics (تَشْكِيل), tatweel (الـ), ، and ؟, Arabic-Indic digits (٣) and zero-width non-joiners all survive. Tests compare the output byte for byte.
  
  The only characters removed are the invisible direction marks the editor itself inserts for display (U+200E, U+200F, U+061C).
- **English terms stay as written**, mixed lines included.
- **Newlines are kept:** line breaks and blank lines inside a segment survive saving, loading and both export formats.
- **No translation and no summarising:** export is a pure text transformation of what is in the editor. It never calls the model, and tests check that the output equals the input text exactly.

## Autosave and unsaved changes

- **Draft autosave:** while you type, any change not yet saved is written to `transcript_draft.json` in the session folder, flushed to disk. The preview header shows "● Unsaved changes · autosaved as a draft at 14:02:31".
- **Leaving the page** (closing the tab or reloading) with unsaved changes triggers the browser's "Leave site?" question.
- **Opening another session** with unsaved changes asks first. Your changes stay in the draft either way.
- **Coming back:** opening a session that has a draft offers **Restore my unsaved changes** or **Discard them**. This covers a closed tab, a crash, or opening another session.
- **Save changes** removes the draft. The draft never replaces your saved edits on its own.

## Code

- `app/export.py`: formats, naming, writing without overwriting.
- `app/editor.py`: parsing that keeps newlines; drafts.
- `StudioController.export_text`, `default_export_name`, `save_draft`, `load_draft`, `discard_draft`.
- `ui/render.editor_preview_html`.
- The Edit screen in `ui/app.py`.

The History screen's export (Phase 6) now uses the same naming and writing code.

## Tests

| Command | Result |
|---|---|
| `.venv/bin/pytest` | **226 passed** (2 consecutive runs), up from 208 |

`tests/unit/test_export.py` (18 tests) covers:
- both formats against the example in the specification;
- exact byte-for-byte Arabic, diacritics, digits, ZWNJ and emoji;
- newlines and paragraphs, and `\r\n`;
- the editor round trip;
- display marks never saved;
- saved edit files are UTF-8 without a BOM;
- default and custom file names, including path traversal and reserved names;
- never overwriting (including symlinks), and no temporary files left behind;
- folder checks;
- drives without hard links;
- drafts.

It also runs the complete UI workflow:
1. open a session;
2. correct a word by hand and a term with find & replace;
3. autosave;
4. export plain, then timestamped;
5. export again, getting `_2`;
6. export with a custom name, and the folder is remembered;
7. check that Copy gives exactly the exported text;
8. save, which removes the draft while the original stays unchanged.

Other tests cover the unsaved-changes question and restoring or discarding a draft, explained export errors, and an export after a real pipeline recording under the "delete audio after export" setting.

**In the browser** (with real typing):
- Typed the specification's Arabic example, an Arabic continuation line and an English line. In both the box and the preview, the Arabic lines read right to left and the English line left to right.
- The draft was autosaved, and the leave-page guard fired.
- After a reload, the session offered the draft, and **Restore** brought back the exact text.
- **Plain export**: a UTF-8 file with no timestamps and the line break kept, identical to what **Copy all text** produced.
- **Switching to timestamped** changed the suggested name; the export was correct, and exporting again gave `_timestamps_2.txt` with the message "already exists, so it was not overwritten".
- **Custom name** `Kubernetes Lecture الجزء 1` in a new folder became `Kubernetes_Lecture_الجزء_1.txt`, the folder was created, and it is remembered.
- **Save changes**: "All changes saved", the draft was removed, the leave-page guard stopped, and the generated transcript is unchanged.

## Known limitations

- The browser's "Leave site?" dialog is the browser's own; its wording can't be changed. The in-app browser I tested with suppresses the dialog, so I checked that the guard fires rather than seeing the dialog.
- There is no native folder picker: a browser page can't open one for a local path, so the folder is typed. It is checked and created.
- The text box decides each line's direction from its first letter (a browser limit for text boxes). The preview next to it uses the majority of words, which is how the export will read in RTL-aware editors.
- Copy uses the preview's text, which updates a moment after each keystroke. Clicking Copy within a fraction of a second of typing could miss the very last keystroke; Export always uses the current text.
