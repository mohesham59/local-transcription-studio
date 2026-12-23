# Phase 13: technical terms, CLI commands and code-switching (December 2026)

Test material: the user's Egyptian-Arabic Kubernetes course, *Labels and Selectors Part 2*
(538 s) and *Hands-On Lab Part 1 / Part 2* (577 s, 608 s). Speech recognition: large-v3-turbo with
the user's own settings (Arabic, hotwords, VAD, beam 5), through the real live pipeline
(recorder → chunker → worker). Also evaluated read-only: the user's own two live sessions of
Part 2 and Lab 1 (23 Dec, 13:00 and 13:20). The lecture files and sessions were only read.

## What changed

All changes are in the refinement step and the vocabulary, plus one engine safeguard. Audio
capture, chunking, the Raw view and the architecture are unchanged.

| Area | Change |
|---|---|
| Dictionary (`transcription/vocabulary.py`) | Added Equality-Based Requirement, Set-Based Requirement, Environment, Production, Frontend, Backend, Resources, Container(s), with Arabic and Latin spellings as heard. Labels, Selectors, Pods, Nodes, Deployment, Namespace, Cluster were already there. New editable section `[Selector Operators]`: IN, NOTIN, EXISTS and their heard forms (`N`, `Note N`, `not in`, `Existence`, `نوت ان`…). Operators are not sent to Whisper as hints and are never changed as plain words. Whisper's prompt itself is unchanged (only the first 11 terms fit its budget; verified identical). |
| Vocabulary upgrade | A vocabulary file that an earlier version generated and that was never edited (checked by its SHA-256) now loads today's defaults. An edited file is used exactly as it is. The file on disk is not rewritten. |
| Commands (`refine/commands.py`, new) | Spoken `kubectl` commands written in exact syntax: `kubectl get pods --show-labels`, `kubectl apply -f`, `kubectl label pods … --overwrite`, `--selector`, `-l`, `--labels=`. Handles the forms actually seen: Arabic letters, glued words (`apply-f`, `getPoods`, `getpods-show-labels`, `get-boots-l`), spoken dashes (`dash dash show dash labels`, `داش داش`), Whisper's spellings of an Egyptian "pod"/"apply" (`bud`, `boots`, `Abloy`) right after `kubectl`. Commands are protected from the terms step (lower case kept). |
| Operators | IN / NOTIN / EXISTS written only where operators or selectors are being discussed (within two paragraphs) **and** the word is named (`اسمها`, `كلمة`, `الـ`) or listed with another operator. Inside an expression (`app in (…)`) kubectl's lower case is kept. Arabic `ان` is never IN. |
| Unsure words (`refine/terms.py`, `text.py`) | Whisper's word probabilities are mapped to the transcript's words by characters (119/119 segments line up). A spelling that matches a term only by sound is applied only if Whisper was ≥ 50 % sure; otherwise it stays raw, and the paragraph is marked for review with a note. |
| Word safety | The refined paragraph must keep every spoken word. New: an Arabic function word (على، في، من، ان، ده…) that disappears always counts as lost, so the raw paragraph is kept. Several spoken words merging into one written word is accepted only for a recorded *command* change (`dash dash labels equal` → `--labels=`). Function words can no longer be part of a sound match. |
| Engine (`transcription/engine.py`) | A segment containing letters of a script nobody speaks in an Arabic/English lecture (Cyrillic, CJK, Hangul, Greek, Hebrew, accented Latin…) is decoded again without context. The cleaner version is used if it is no more than 0.2 log-prob less confident. Otherwise the original is kept, flagged `needs_review` + `foreign_script`. |

## Results

### CLI commands (reference: the 37 commands typed on screen / shown on slides)

Scored per typed command: its fixed words (kubectl, verb, resource, flags; values ignored;
pod/pods/po counted as one), written **exactly** and in order near the time it was typed.

| Transcript | Command words exact, raw → refined | Whole commands exact, raw → refined |
|---|---|---|
| Part 2 (live run) | 10 → 24 / 29 | 0 → 4 / 8 |
| Lab 1 (live run) | 14 → 26 / 39 | 0 → 4 / 11 |
| Lab 2 (live run) | 14 → 35 / 72 | 0 → 5 / 18 |
| **All three** | **38 → 85 / 140** | **0 → 13 / 37** |
| User's sessions (Part 2 + Lab 1) | 19 → 42 / 68 | 0 → 6 / 19 |

Read these numbers with care:

* Many commands are **typed but never read aloud**, especially in Lab 2, where the lecturer
  describes them instead ("عايزك تعمل لي list للـ Pods اللي … status equal online"). No transcript
  can contain those, so 37/37 is not reachable.
* Of the 24 spoken `kubectl` mentions in the three raw transcripts, 12 were written as an exact
  `kubectl <verb>` before refinement and 19 after. The remaining ones were heard too garbled to
  recognise safely (`كيوبست الـ Label`, `كيوب ستا ال. جيت`), and are kept as recognised.
* No flag was written with its dashes in the raw transcripts (0). After refinement, 15 were.
* Argument values are never "corrected": `bud yaml` (pod.yaml), `engineX` (nginx),
  `env equal broad` (env=prod), `DolphinAid-1` (dolfined-1) stay as recognised.
* Flags are written as **said**: `--selectors` and `--show-label` (the lecturer said and typed
  these; kubectl rejects them on screen) are not corrected to `--selector` / `--show-labels`.
  `dash dash override` is left as heard (the lecturer also says "override" as a word; mapping it to
  `--overwrite` would be a guess).

### Technical terms (exact written form, all three live runs, raw → refined)

| Term | raw → refined | Term | raw → refined |
|---|---|---|---|
| Pod / Pods | 5 → 135 | Label / Labels | 15 → 108 |
| Selectors / Selector | 6 → 13 | Equality-Based Requirement | 0 → 7 |
| Set-Based Requirement | 0 → 5 | Environment | 9 → 21 |
| Production | 7 → 21 | Frontend / Backend | 4 → 35 |
| kubectl | 19 → 21 | IN / NOTIN / EXISTS (as operators) | 0 → 8 |

Most gains are Arabic-letter spellings (البود، اللابل، الكومند) or split spellings
(`front end`, `Equality Based Requirement`) written as the term. 128 of the 363 changes only change
case (`label` → `Label`). Every distinct change (52 kinds) was checked by hand. One was wrong:
`على الليبولز` → `Labels` lost the word على. That is fixed (see Word safety), and a test now
covers it. The 50 % "unsure" rule did not trigger on these lectures: every term change here came
from a listed spelling or from a word Whisper was at least 50 % sure of.

### Egyptian Arabic, missing and duplicated words

| | Part 2 | Lab 1 | Lab 2 |
|---|---|---|---|
| Recognised words (raw = refined) | 1256 | 1117 | 1268 |
| Words removed by refinement | 0 | 0 | 0 |
| Arabic words changed (other than terms) | 0 | 0 | 0 |
| MSA marker words (نحن، هذا، الذي…) | 0 | 0 | 0 |
| Egyptian marker words (احنا، ده، اللي، عايز…) | 193 | 179 | 213 |
| Foreign-script words | 0 | 0 | 0 |
| Chunks transcribed / failed | 42/42, 0 | 44/44, 0 | all, 0 |
| Repeated 3-word sequences (possible duplicates) | 0 | 1 | 0 |

The user's live Lab 1 session starts in MSA ("نحن بالفيديو ده"): the known first-sentence
limitation from Phase 12, which refinement does not change (it never rewrites Arabic). "Sound with
no text" was reported only for the first and last ~3.5 s of each run: intro and outro music.

### Raw vs refined: where refinement does *not* help

* It cannot fix words Whisper misheard as other words: `ABN` (app in), `cosine` / `كسين`
  (قوسين), `YAMI File` (YAML file), `env equal broad`, `Tear` (tier), `state-based requirement`.
  These stay as recognised.
* It does not touch passages Whisper marked as unsure. They are flagged for review instead.
* Case-only changes (128) make terms consistent but are not accuracy gains.

### The foreign-script safeguard

The first whole-file transcription of Part 2 (`lts transcribe`) turned 2:33–2:57, where the
lecturer explains `notin`, into fragments of five scripts ("éout Julie … jan't定 … wus 형ة …
بикаة"). The live pipeline (15 s chunks) did not produce this. A second whole-file run was clean at
2:33, but had smaller glitches at 3:03 ("developmentزاوي", "دهidad", Latin glued to Arabic, not a
foreign script). **The decoder is not deterministic here, so the safeguard could not be shown
working on real audio.** It is covered by unit tests built from the real garbled text.

## Tests

* `tests/unit/test_commands.py` (new, 39 tests): commands in exact syntax (13 real forms), nothing
  invented (7 cases), values never guessed, dashes only when spoken, operators named / listed /
  left alone (English "in", Arabic "ان", expressions), operator context, operators not in the
  prompt, requested terms present, word check, the "على" regression, flags as said, unsure
  sound-alike kept raw, confidence mapping across split word pieces, vocabulary upgrade.
* `tests/unit/test_transcription_engine.py`: three new tests for the foreign-script re-decode.
* Full suite: **417 passed**, 18 deselected (model and playback tests, not run).

## Limitations

* The vocabulary does not improve recognition itself (Whisper's prompt is unchanged). Only
  refinement uses it. A misheard word that is not a listed spelling stays misheard.
* Command recognition starts at a recognisable `kubectl`. Badly garbled forms are left as they are.
* Command accuracy is measured against what was typed. What was *said* can differ, and the
  difference cannot be measured without a human reference transcript.
* No claim of 100 % accuracy: the numbers above are what these three lectures produced.
