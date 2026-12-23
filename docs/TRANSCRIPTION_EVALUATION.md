# Phase 3: Transcription engine evaluation

Machine: Ryzen 7 4800H (8 cores), 7.1 GB RAM with about 1.3–1.8 GB free during the tests, CPU only (the NVIDIA GPU has no proprietary driver). faster-whisper 1.2.1, CTranslate2 4.9.4, int8.
Date: 2026-12-23.

> **Status: real Egyptian Arabic has NOT been validated yet.** No real Egyptian lecture recordings were available during this phase. Every Arabic number below comes from robotic `espeak-ng` speech, which Whisper does not even recognise as Arabic. Those numbers test the plumbing and language handling only; they say nothing about dialect accuracy. See "How to validate with real lectures" below.

## 1. Test material

`scripts/make_synthetic_samples.py` generates 7 clips (9–17 s), each with a reference text:

| Clip | Content |
|---|---|
| `en_kubernetes`, `en_telecom` | English technical sentences (espeak-ng US voice) |
| `ar_msa`, `ar_egyptian_words` | Arabic sentences (espeak-ng Arabic voice, MSA-like pronunciation even for Egyptian words) |
| `mixed_*` | Arabic voice for the Arabic words and English voice for the terms, alternating like a code-switching lecturer |

## 2. Speed and memory (measured)

RTF = processing time ÷ audio length. Below 1 is faster than real time; for live use, below about 0.5 leaves headroom.

| Model | Load | Model RAM | Peak process RAM | RTF, language fixed | RTF, auto on short clips* |
|---|---|---|---|---|---|
| tiny | 0.5 s | ~100 MB | 332 MB | 0.06–0.3 | – |
| small | 1.4–1.7 s | ~310 MB | ~1.1 GB | **0.23–0.29** | 0.48–0.52 |
| large-v3-turbo | 4.8 s | ~920 MB | 1.64 GB | **0.69–1.05** | 1.7–2.0 |
| medium, large-v3 | not downloaded (not tested) | | | | |

\* Auto detection runs the encoder one extra time per file. For short clips that doubles the time; for a long recording it is a one-off cost.

**Recommendation for this laptop**
- **Live transcription: `small`** (int8, 8 threads, about 3–4× faster than real time).
- **Best accuracy after recording: `large-v3-turbo`.** It runs at roughly real time, so a 1-hour lecture takes about an hour. It fits in memory only when other apps leave about 1.7 GB free.
- **`large-v3`**: needs about 2.8 GB free and would be about 2× slower than turbo. Not recommended without a GPU.
- **`medium`**: on CPU it is slower than turbo with similar or lower Arabic quality, so it isn't worth the download here.

## 3. Language behaviour (measured)

| Experiment | Result | Consequence |
|---|---|---|
| English speech decoded with `language=ar` | Correct English (WER 0.00–0.05, same as `en`) | Choosing Arabic for English speech is safe |
| Arabic speech decoded with `language=en` | Invented English "translation" or Latin transliteration (`small`: WER 1.8–2.1) | **Never force English on Arabic or mixed speech** |
| Auto detection on clear English | `en` with p ≈ 0.97 | Fine |
| Auto detection on robotic Arabic and mixed clips | Top guess `la` (Latin), `km`, or `en`; p(ar) only 0.003–0.09 | Auto mode now only chooses between Arabic and English, leaning to Arabic (below) |
| `language=ar`, no vocabulary, mixed clips | Terms written in Arabic letters: "ترمينل", "داكر كنتينر", "كيو بانيتس" | This is why vocabulary guidance exists |
| `language=ar` plus a **comma-separated English term list** as hotwords | The whole output switched to Latin script (0 % Arabic) | **Bug found and fixed:** terms are now embedded in an Egyptian-Arabic sentence |
| `language=ar` plus the sentence-style vocabulary | Mixed results on robotic audio: sometimes terms in Latin script, sometimes everything in Latin | **Needs real recordings to decide the default** |

**Auto-mode policy** (`language.choose_language`)
1. Only Arabic and English are candidates by default (`auto_languages`).
2. Arabic is chosen whenever p(ar) is at least 15 % of p(ar)+p(en) (`arabic_bias`). Mixing Arabic into English output is far less harmful than translating Arabic into English.
3. The language is decided once per recording, from up to the first 2 minutes, and then kept for the whole recording. Per-30-second switching would flip back and forth on code-switched speech.

**Is explicit Arabic mode better for Egyptian lectures?** On the evidence so far, choosing Arabic is never worse:
- English sentences stay English.
- Auto mode can wrongly settle on English, and then the Arabic gets translated.

So for Egyptian lectures, **`ar` mode is the safest choice**, and auto mode is built to fall back to it. Whether `ar` keeps English terms in Latin script, rather than transliterating them, depends on the vocabulary guidance and must be confirmed on real speech.

## 4. Accuracy on the synthetic clips (`small`, language fixed)

| Clip type | WER | Term recall (English terms kept in Latin script) |
|---|---|---|
| English technical | 0.00–0.05 | 0.94–1.00; vocabulary fixed "Cubectl" → "kubectl" |
| Arabic (robotic) | 0.81–0.94 | n/a |
| Mixed (robotic) | 0.65–1.1 | 0–1.0, depends on vocabulary mode |

`large-v3-turbo` reached WER 0.00 on the English clips. On the robotic Arabic it was no better, because the audio itself is unintelligible to Whisper.

## 5. Long recordings

Files are processed in blocks of about 10 minutes, cut at the quietest point near the block boundary. A unit test verifies the blocks are contiguous, so no audio is lost or duplicated at the cuts. The language is detected once per file. Progress is reported after each block, and cancelling works between segments.

Completeness test: about 4 minutes of **30 different sentences**, each with a unique "Step N" marker, decoded with language `en`:

| Model | Previous-text conditioning | 60 s blocks | 600 s blocks |
|---|---|---|---|
| small | on (default) | **30/30** (RTF 0.20) | **30/30** (RTF 0.20) |
| small | off | 30/30 (RTF 0.15) | 30/30 (RTF 0.15) |
| tiny | on | 30/30 | 20/30 |
| tiny | off | 28/30 | 30/30 |

`small`, the recommended model, lost nothing with either block size, so conditioning stays on by default.

An earlier test that repeated *one identical* sentence 30 times lost many copies with every setting, including faster-whisper's batched VAD mode. Three identical sentences in one window trip Whisper's "repetition loop" safeguard (compression ratio > 2.4), so that test measured the safeguard, not real-world completeness. It was replaced by the varied test (`tests/integration/test_engine_real.py::test_long_recording_in_blocks_loses_nothing`).

## 6. Known limitations (honest list)

- **Egyptian dialect is not "supported" in any guaranteed sense.** Whisper was trained mostly on MSA-like Arabic. Expect:
  - Egyptian words written MSA-style or misspelled (e.g. "النهارده" may come out as "النهاردة" or "انهارده").
  - Lower accuracy on fast or colloquial speech.
  - Occasional switches to MSA phrasing.
- **English terms inside Arabic speech** may come out transliterated into Arabic letters ("كوبرنيتس"), in Latin script, or slightly misspelled. The vocabulary improves this but cannot guarantee it.
- **Small model + Arabic:** usable for following a lecture live, but expect noticeably more errors than `large-v3-turbo`.
- **Hallucinations:** on silence or music, Whisper can invent text, typically Arabic subtitle credits ("ترجمة نانسي قنقر"), "اشتركوا في القناة", or echoes of the vocabulary. The engine drops known patterns and keeps them in `dropped_segments` so they can be reviewed. Unknown patterns can still appear.
- **Confidence** (`exp(avg_logprob)`) is a rough indicator, not a calibrated probability.
- **Per-segment language** is the decoding language of the recording, plus a `script` field (`ar`, `en`, `mixed`) based on the characters actually written.

## 7. How to validate with real lectures (next step, needs you)

1. Put 3–5 clips of 1–3 minutes in `recordings/eval/`: Egyptian technical lectures with English terms. You can record them with the Phase 2 tool while a video plays: `.venv/bin/lts record --seconds 120 --out recordings/eval/clip1`, then move `system.wav` to `recordings/eval/clip1.wav`. Any MP3/MP4 file also works.
2. Optional but valuable: for each clip, write a corrected transcript in `clip1.txt`, exactly as spoken (Egyptian wording, English terms in English).
3. Run:

```bash
.venv/bin/python scripts/evaluate_transcription.py recordings/eval --model small --languages auto ar --vocab off hotwords --report build/eval_real.jsonl
```

```bash
.venv/bin/python scripts/evaluate_transcription.py recordings/eval --model large-v3-turbo --languages ar --vocab off hotwords --report build/eval_real.jsonl
```

These results will settle three things: the vocabulary default (`hotwords` vs `off`), whether auto mode picks Arabic reliably on real speech, and `small` vs `turbo` accuracy for your lectures.

## 8. Commands

```bash
.venv/bin/lts models                          # list models, sizes, what is downloaded
.venv/bin/lts models download large-v3-turbo  # explicit download (only way models are fetched)
.venv/bin/lts vocab                           # show/create the editable vocabulary file
.venv/bin/lts transcribe lecture.mp4 --language ar --json out.json
.venv/bin/pytest                              # unit tests (fake model)
.venv/bin/pytest -m models -v                 # real inference tests (needs tiny + small)
```
