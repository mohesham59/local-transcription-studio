# Phase 12 report: complete, word-for-word transcription

Date: 2026-12-23. Computer: Ryzen 7 4800H, 7 GB RAM, CPU only, Ubuntu 24.04, PipeWire.
Test audio: a real Egyptian Arabic Kubernetes lecture with English terms (part 1 and part 2,
3 minutes each, 16 kHz) and the 56 s test recording made in the app today (large-v3-turbo).

The aim is every spoken word, once, in order, at its real time. "All chunks transcribed" can
be proven, and the app now proves it. "Every word recognised correctly" cannot be proven
without a person-checked reference, and the app does not claim it.

## How the pipeline was inspected

```
PipeWire monitor ─▶ recorder (unbounded queue, every block written to WAV and forwarded)
  ─▶ chunker (cuts in pauses; forced cut + 1 s overlap after 25 s of continuous speech)
  ─▶ ChunkQueue (FIFO; spills to disk past 5 min of backlog) ─▶ worker: Faster-Whisper
  ─▶ merger (overlap duplicates, prompt echo) ─▶ store (segments.jsonl, chunks.jsonl, fsync per chunk)
```

Checked and already sound before this phase: no queue drops audio, the recorder drains what was
captured before Stop, the chunker flushes the rest on Stop and on Pause, chunks are contiguous,
and failed chunks are retried twice and then reported. What was found and fixed is below.

## Problems found (all measured, then fixed)

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | **Quiet speech skipped completely.** A chunk whose loudest frame was under -50 dBFS was marked silent and never transcribed. | The lecture played 45 dB down (peak -57 dBFS): the model alone still recognises 61 of 63 words, but the app produced **0 words** (both chunks "silent"). | Silent only below -70 dBFS (an idle monitor gives about -120). Same clip now: 3/3 chunks, 52 words. |
| 2 | **Stop could hang, and the last audio was never transcribed.** `stop(wait=True)` while the session was already finishing (device unplugged, disk full, Quit during finishing) waited for the worker while holding the lock the worker needed. | Reproduced with the real model (session stuck, chunk 24.8–33 s never done) and in a unit test: with the old code, 4 of 6 chunks still unprocessed after 30 s. | Wait without holding the lock. Regression test passes. |
| 3 | **A sentence really said twice could be deleted.** The "prompt echo" filter removed any 5+ word segment repeating the recent text. | Built for one real case: Whisper repeating its context over a quiet 3.6 s tail. A lecturer repeating a sentence looks the same as text. | Removed only if the audio under it is mostly quiet (≤ 35 % sounding frames). A repeat over speech is kept. |
| 4 | **Uncertain real speech could be dropped as a "hallucination".** Rule: no-speech probability > 0.6 and log-probability < -0.7. | "فدلوقتي هنبدأ ناخد كل نوع" with those scores was dropped. | Dropped only if its audio is (relative to the clip) quiet. Over sound it is kept and marked for review. Known invented lines ("اشتركوا في القناة") are still dropped. |
| 5 | **Removed text vanished silently.** | Overlap duplicates, echoes and suspected hallucinations were only counted or logged at debug level. | Every removed piece is saved in `removed.jsonl` (time, chunk, text, reason) and counted on screen. |
| 6 | **"Completed" did not prove completeness.** | No check that chunks were contiguous and complete, no final-buffer flag. | At Stop: chunk numbers 1..n exactly once, each chunk's new audio starts where the last one ended, the last ends at the end of the recording, the final buffer was processed. Any problem gives "Completed with errors". |
| 7 | Latent bug in the session store: any third file would have been written into `chunks.jsonl`. | Code reading while adding `removed.jsonl`. | One handle per file. |

## Measurements on real audio

**Live pipeline vs whole file vs VAD off** (part 1, small model; the live run was fed 3× faster
than real time so a backlog built up):

| Run | Words | Chunks | Speech with no word over it |
|---|---|---|---|
| Live pipeline, VAD on (app default) | 415 | 14/14, all contiguous | 0.6 s of 130 s |
| Whole file, no live chunking | 414 | — | 0.7 s |
| Live pipeline, VAD off, no hallucination filter | 420 | 14/14 | 0.6 s |

Word-by-word alignment: the differences are spellings and word choices, not missing passages.
Turning VAD off adds about 1 % words and finds no lost sentence.

**Is VAD removing quiet speech, sentence beginnings or endings?** Silero VAD (500 ms minimum
silence, 300 ms padding) was run on part 1 at 0, -10, -20, -25, -30 and -35 dB. It covered
99.3 % of the speech frames at every level. The only frames outside it were the first 4 s:
a beeping intro sound, before the speaker starts. **VAD is not the cause of lost words, and its
settings were not changed.** The cause at low volume was the app's own silent-chunk rule (fixed above).

**large-v3-turbo vs small** (part 1, live pipeline):

| | small | large-v3-turbo |
|---|---|---|
| Words | 415 | 423 |
| English terms written in English | few ("اسمول", "كبتل", "الديج", "الليبول") | most ("small", "capital", "dash", "underscore", "dot", "characters", "label") |
| Garbled passages | several ("دمع نائه دمع نائه" for "ده معناه ايه؟ ده معناه") | fewer |
| Speed on this computer (other apps open) | 1.0–1.2× real time | 1.06× real time |

large-v3-turbo is the right model for Egyptian Arabic with English terms on this computer. It is
slightly slower than real time here, so during a long lecture the text falls behind. No audio is
lost: the backlog waits in order, on disk if needed, and is finished after Stop. large-v3 (3 GB)
would probably be more accurate but runs about 3–4× slower than real time without a graphics
card, and was not downloaded (no download without your approval).

**Your test recording (56.6 s, turbo):** 5/5 chunks, contiguous, 110 words, only 0.6 s of
speech without words. Nothing was skipped. One real problem: the first sentence came out in
MSA ("نحن في هذا الفيديو سنكمل") instead of Egyptian Arabic. See the next section.

## Egyptian Arabic turned into MSA: cause and test

Reproduced exactly: with your settings (large-v3-turbo, Arabic, vocabulary as **hotwords**), the
first chunk of your recording comes out as MSA in 3 of 3 runs. Isolating the cause:

| Vocabulary | DC offset removed (as the app does) | Not removed |
|---|---|---|
| hotwords | **نحن في هذا الفيديو سنكمل** (MSA) | احنا بالفيديو ده هنكمل (Egyptian) |
| off | احنا بالفيديو ده هنكمل | احنا بالفيديو ده هنكمل |

A DC offset of 0.00008 flips the result, but only with hotwords and only without earlier text as
context (the first chunk). The decoder is on a knife edge there.

**Is turning hotwords off better?** Tested on all 31 chunks of the three recordings, each
transcribed without previous text (the hardest case, as for a first chunk):

| | hotwords (current) | off |
|---|---|---|
| Chunks turned into MSA | 1 (your first chunk) | 0 |
| English terms written in English | **114** | 66 |
| Words | 885 | 870 |
| Egyptian markers (احنا، ده، اللي، عشان…) | 160 | 160 |

(Four "MSA" hits without hotwords were false alarms: "سيلكت" is "select" in Arabic letters.)

Hotwords keep 73 % more technical terms in English and lose no dialect elsewhere, even on first
chunks (part 2's first chunk: 3 English terms with hotwords, 0 without). **The setting was not
changed.** An Egyptian primer as context for the first chunk was also tested: it fixed nothing
and lost two words (an "بعد" and a sentence ending), so it was not adopted.

Residual risk, stated plainly: about 1 chunk in 31 without context (in practice, the first chunk
of a recording) may be rewritten as MSA. Fix it in the editor; the refinement step does not turn
MSA back into dialect, because that would mean inventing the speaker's words.

## The status display

Shown on the Record tab while recording, while finishing and after Stop, and printed by `lts live`:

```
Audio duration        00:10:35
Captured chunks       43
Transcribed chunks    43/43   (2 with no sound)
Still processing      0
Failed chunks         0
Final audio buffer    processed ✓
Status                Completed            (or: Completed with errors)
Sound with no text at 00:04:10: listen there; it may be skipped words, music or noise.
N recognised piece(s) were kept out of the transcript … listed in removed.jsonl
All chunks transcribed means every part of the audio was processed. It does not guarantee
that every spoken word was recognised correctly.
```

Checked in the real app (browser): recording, finishing (2/4, 2 still processing) and completed
(4/4, final buffer processed, Completed). "Sound with no text" was reported correctly at 0:00:
system sound was playing there and the tiny model wrote nothing.

Each chunk in `chunks.jsonl` now has a unique id (`<session>-00012`), its start and end on the
recording timeline, where its new audio starts after an overlap, the cut reason, its status and
any places with sound but no text.

## Refinement never removes spoken words

The fidelity guard already restored words the language model dropped. Two independent checks
were added in `refine/pipeline.py`:

* the paragraphs must contain exactly the words of the segments (else nothing is refined);
* every refined paragraph is aligned word by word with its raw text. A pure deletion of any
  spoken word (even one "يعني" of "يعني يعني") puts the raw paragraph back and marks it for review.

On the real lecture transcripts: turbo 401 raw words → 422 refined, small 432 → 433. No word was
removed; the extra words are detached articles ("الـ Kubernetes"). The Edit tab says "Every one
of the 401 recognised words is kept".

## Tests

New file `tests/unit/test_completeness.py` (tone-burst "speech" whose fake engine hears exactly
the words in each chunk, so a lost or doubled word changes the word list), plus tests in
`test_refine.py`, `test_transcription_engine.py` and `test_app_services.py`:

* continuous speech with forced cuts falling at 9 different places inside words: every word once;
* repeated words ("w5 w5 w5", like "يعني يعني يعني") across forced cuts at 4 offsets; outside
  the suite, 600 runs (100 offsets × 3 repeat patterns × 2 overlap sizes) gave 0 wrong;
* short pauses between sentences; timestamps within 50 ms of the real word positions;
* quiet speech at 0, -20, -40, -50 dB is not marked silent; digital silence and -80 dB hiss are;
* a sentence said twice over speech is kept; the same text over silence is removed and logged;
* overlap removals are logged with their exact words;
* threaded session with a slow engine (backlog): unique chunk ids, contiguous, final buffer
  processed, every word present, stats saved;
* a failed chunk gives "Completed with errors", never "Completed";
* Stop after the device vanished with chunks queued: completes, nothing lost (failed with the old code);
* sound with no text is reported for skipped words and not for silence;
* refinement: pure deletions detected; a leaking guard is caught and the raw paragraph kept;
  every raw word reaches the refined text on the real lecture transcripts;
* the ledger display (all rows, finishing, completed with errors).

Results (all run on 2026-12-23):

| Run | Result |
|---|---|
| Whole default suite (`.venv/bin/pytest`) | **375 passed** (344 before this phase; 31 new) |
| `test_completeness.py` | 25 passed |
| Repeated-word sweep outside the suite (600 cut positions) | 0 wrong |
| Real-model engine tests (`-m models tests/integration/test_engine_real.py`) | 6 passed, 1 failed: `test_capture_then_transcribe_end_to_end` records the system output, and VLC and Brave were playing your media, so it heard that instead of its test tone (same as in Phase 10; it passed alone then). |
| PipeWire playback tests | not run: they play sound through the speakers and would be disturbed by your media in the same way |
| Real app in the browser (isolated data, tiny model) | status display checked recording → finishing → completed |

## Limitations (honest)

* **No accuracy number for real speech yet.** The 3-minute reference in `benchmarks/data` is
  still an unchecked draft. Completeness was measured (chunks, coverage, alignment between runs);
  word error rate needs your corrected reference.
* Whisper can still mishear, misspell, or merge words, especially garbled Egyptian words and
  terms not in the vocabulary. "Sound with no text" finds skipped stretches of 1.5 s or more,
  not a single missing short word inside a sentence.
* "Sound with no text" cannot tell speech from music or noise.
* On this CPU, large-v3-turbo is about real time; with other heavy programs open the text falls
  further behind (never lost).
* The tone-burst tests check chunking, ordering, overlap and repetition logic exactly, but they
  are not real speech; the real-speech checks are the measurements above.
