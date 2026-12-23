# Phase 4: Progressive transcription pipeline

## What this is, and what it is not

This is **progressive chunk transcription**:
- Audio is cut into chunks of about 8–25 s, and each chunk is transcribed once it is complete.
- A spoken sentence appears on screen after its chunk has been captured *and* transcribed. On this laptop with `small` that is typically **5–20 s after it was spoken** (measured below).
- Only finished chunk results are shown; there is no provisional "typing" text that changes later.

It is **not true streaming recognition**: no word-by-word output, and no zero-latency claim. Whisper decodes whole windows of up to 30 s and isn't designed for word-by-word streaming.

## Architecture

```
recorder (Phase 2 threads)      stage 1  capture: PipeWire monitor → 16 kHz mono int16
   │ listener (never blocks)
   ▼
audio queue                     stage 2  buffering: unbounded FIFO of 100 ms blocks
   ▼
chunker thread                  stage 3  chunk creation (AudioChunker)
   ▼
ChunkQueue                      backlog; beyond 300 s of audio it spills chunks to disk
   ▼
worker thread                   stage 4  preprocessing: int16→float32, DC offset removed
                                stage 5  transcription (TranscriptionEngine, up to 2 retries)
                                stage 6  merging (SegmentMerger: order, overlap dedup)
                                stage 7  persistence (SessionStore: fsync'd JSONL)
                                stage 8  UI updates: events + status() snapshot
```

- Code: `src/local_transcription_studio/pipeline/` (`chunker.py`, `queue.py`, `merger.py`, `store.py`, `session.py`).
- Nothing runs on, or blocks, a GUI thread. `start`, `pause` and `resume` return immediately (a test checks this).
- `stop(wait=False)` processes the backlog on a background thread.
- The model loads on the worker thread while recording has already begun.

## Chunking strategy

| Rule | Why |
|---|---|
| A chunk is cut **in the middle of a pause** (≥ 0.3 s of quiet), choosing the pause nearest the 15 s target, never before 8 s | No word is split, so no overlap is needed and nothing is duplicated |
| If there is no pause by 25 s, cut at the quietest point and **re-send the last 1 s** at the start of the next chunk | A word split by the cut is heard whole by the next chunk |
| The merger removes the words heard twice: by time (a segment wholly inside the repeated second) and by text (leading words equal to the last committed words, after normalising case, punctuation, diacritics and alef forms; a single short word only counts when its timing confirms it) | No duplicate words |
| Chunks are contiguous on the timeline; an overlap only repeats audio | Nothing is missed between chunks |
| Chunks are transcribed by one worker, strictly in order; the merger rejects out-of-order chunks | Chronological transcript |
| Chunks with no sound (peak below −70 dBFS; −50 until Phase 12, which skipped quietly played speech) are not sent to Whisper | Saves time and avoids hallucinations on silence; an idle monitor delivers about −120 dBFS |
| On **pause**, the partial chunk is flushed and transcribed at once; on **stop**, the final partial chunk is transcribed before saving | Nothing is left untranscribed |

All values are configurable (`ChunkerConfig`, `lts live --chunk N`).

### Chunk length evaluation (measured)

Setup: `small` model, about 4 minutes of English with 30 distinct "Step N" sentences, replayed through the real chunker, engine and merger (`scripts/evaluate_chunking.py`). About 140 MB of RAM was free (a busy laptop).

| Target | Min / max | Chunks | Steps found | Duplicates | Processing per chunk | RTF | Avg / max delay |
|---|---|---|---|---|---|---|---|
| 5 s | 2 / 8 s | 51 (2 forced) | 30/30 | 0 | 2.8 s | 0.57 | 5.3 / 11.6 s |
| 10 s | 5 / 16 s | 30 | 30/30 | 0 | 2.9 s | 0.35 | 6.9 / 12.3 s |
| **15 s (default)** | 8 / 24 s | 20 | 30/30 | 0 | 3.3 s | **0.27** | 9.4 / 18.9 s |
| 20 s | 10 / 30 s | 15 | 30/30 | 0 | 4.2 s | 0.26 | 12.4 / 21.5 s |
| 25 s | 12 / 30 s | 10 | 30/30 | 0 | 5.1 s | 0.21 | 17.3 / 30.1 s |

Whisper pads every input to 30 s, so each chunk costs at least about 2.8 s however short it is. Shorter chunks lower the delay but multiply CPU use; 5 s chunks use 57 % of real time just to keep up.

**15 s is the default.** It runs about 3.7× faster than real time, leaving headroom for Arabic (more tokens per second), a busy machine, and word timestamps. Use `--chunk 10` for lower delay if the machine is otherwise idle. With `large-v3-turbo` on this CPU (RTF about 0.7–1.0 even for whole files), live transcription would fall behind; use turbo for re-transcribing after the recording instead.

## Timestamps

- Timestamps are **seconds from the start of the recording, counting recorded audio only**. Paused time is not on the timeline, so a timestamp always points to the same moment in the saved `system.wav`.
- Each pause is stored in `session.json` with its timeline position and wall-clock times.
- Word timestamps are now on by default:
  - **Without them**, a chunk starting mid-sentence (for example right after resuming) had its first segment's start set to the chunk start: 5.5 s early in the real test.
  - **With them**, the error was 0.1–1.3 s, for about 8 % more processing time.

## Controls

| Control | Behaviour |
|---|---|
| Start | Creates a session folder, starts capture immediately, loads the model in the background |
| Pause | Stops adding audio (the lecture keeps playing but isn't recorded), keeps everything so far, and transcribes the partial chunk |
| Resume | Same session, same files; the timeline continues from where it paused |
| Stop | Stops capture, transcribes everything still queued, writes `transcript.txt`, `transcript_timestamps.txt` and `transcript.json`. `stop(wait=False)` shows state `finishing` with the backlog until done |
| Cancel | Stops at once without transcribing the backlog. `cancel()` keeps the audio and the transcript so far (status `cancelled`). `cancel(discard=True)` deletes the session but raises `ConfirmationRequired` (with minutes of audio and segment count) unless `confirmed=True`; the UI will ask the user |

## Status for the UI

`status()` returns:
- state, and transcription state (`loading_model`, `ready`, `unavailable`);
- recording duration;
- chunks created, processed, failed and silent; chunks still in progress; whether the final buffer
  (audio after the last cut) was processed; the outcome (`completed` or `completed_with_errors`);
- the end-of-session chunk check (numbering, contiguity, coverage, final buffer) and places with
  sound but no transcribed words (Phase 12, `pipeline/coverage.py`);
- how many recognised pieces were kept out of the transcript (each listed in `removed.jsonl`);
- **backlog** (chunks and seconds) and **lag** (recorded audio not yet transcribed);
- segment count and the latest finished segments;
- detected language and real-time factor;
- the last 5 errors and the recorder's warnings (silence, device).

Events `state`, `segments`, `chunk` and `error` are pushed to subscribers from worker threads.

## Reliability

| Situation | Handling |
|---|---|
| Long recordings | Memory is bounded: the backlog spills to disk beyond 300 s of audio; the WAV splits at 4 GB (Phase 2) |
| Silence | Silent chunks are skipped; the recorder warns after 10 s of silence |
| Transcription slower than capture | Chunks queue (and spill to disk); the backlog and lag are shown; Stop drains them |
| Temporary transcription failure | 2 retries with backoff; then that chunk is marked `failed` (its audio stays in the WAV), an error is shown, and the next chunks continue |
| Model fails to load | Recording continues; transcription is marked `unavailable` with the reason; the audio can be transcribed later |
| Capture device unplugged | The session finishes itself: everything captured is transcribed, and the status is `completed_with_errors` |
| Sudden application closure | Every finished chunk's segments are already fsync'd to `segments.jsonl`, and `session.json` still says `recording`. On the next start, `find_interrupted()` + `recover()` repair the WAV header, rebuild the transcript files, mark the session `interrupted`, and report how far it was transcribed (the contiguous finished chunks) |
| Logging | Each session writes `session.log` (chunk cuts, language decision, retries, errors, final stats) |

## Tests

| Command | Covers | Result |
|---|---|---|
| `.venv/bin/pytest` | 31 pipeline tests with a fake device and a fake engine that "hears" tone-coded words: continuous capture, multiple chunks, cuts in pauses, forced cuts with overlap, **no lost or duplicated words**, chunk order, timestamp continuity across pause/resume, pause flush, final chunk on stop, backlog with disk spill, retry and permanent failure, model-load failure, silence, cancel with confirmation, device loss, crash recovery, non-blocking controls | 128 passed (whole unit suite, 5 consecutive runs) |
| `.venv/bin/pytest -m "pipewire and models" -s tests/integration/test_live_pipeline.py` | Real speakers → PipeWire → pipeline → `small`, with a 4 s pause | Passed: 72 s recorded, 5 chunks, first text after about 21 s, RTF 0.26–0.31, saved 4–5 s after Stop, the step spoken during the pause correctly absent, timestamps within 1.3 s of the saved audio |

## Known limitations

- The delay is real: 5–20 s with the default settings. Speech at the start of a chunk waits for the whole chunk.
- Duplicate removal after a forced cut relies on Whisper transcribing the repeated second the same way both times. If it hears it differently (more likely in Arabic), a word can occasionally repeat or be lost at a forced cut. Forced cuts only happen when there is no 0.3 s pause for 25 s.
- Live transcription with `large-v3-turbo` is not realistic on this CPU.
- Real Egyptian Arabic accuracy is still unvalidated (see `docs/TRANSCRIPTION_EVALUATION.md`).
