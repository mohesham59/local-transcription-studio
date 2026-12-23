# Phase 10 report: high-quality Egyptian Arabic technical transcription

Date: 2026-12-23. Computer: Ryzen 7 4800H, 7 GB RAM, CPU only, Ubuntu 24.04.
Design, rules and all measurements: [REFINEMENT.md](REFINEMENT.md).

## What was built

| Requirement | Done | Where |
|---|---|---|
| Stage A: faster-whisper keeps speech, timestamps, Egyptian Arabic and English terms; raw result always available | yes; plus a safeguard that re-decodes windows the model barely believes (seen once with large-v3-turbo) | `transcription/engine.py` |
| Stage B: optional local refinement, never cloud | yes: deterministic paragraphs + terms (default), optional Ollama on 127.0.0.1 | `refine/` |
| Never summarise, shorten, rewrite, translate, invent | enforced by the fidelity guard: dropped words are put back, added words removed, MSA / translation / meaning changes refused; paragraphs keep every word | `refine/guard.py`, tests |
| When uncertain keep the raw result / mark for review | yes: refused LLM changes and unsure recognition mark the paragraph for review; the UI lists their times | `refine/pipeline.py`, Edit tab |
| Works without refinement / without Ollama | yes: setting off = raw only; Ollama missing, stopped or short of memory = terms step only, with a message | tests |
| English terms from context, no blind glossary replacement | spoken forms per term, category active only with ≥ 2 different terms of it in the session, whole words, everyday Egyptian words protected | `refine/terms.py` |
| Paragraph timestamps from the engine; none invented, none repeated | yes (checked on real transcripts and in tests) | `refine/paragraphs.py` |
| Editable categorised vocabulary (Kubernetes, Docker, Linux, Networking, Java, Cloud, Telecom, General IT) | yes; `Term = spoken form \| spoken form` syntax; old default files are upgraded, edited ones kept | `transcription/vocabulary.py`, Settings |
| UI: Raw / Refined views, timestamps in both, editing | yes; separate saved edits and drafts per view; Refine again (asks before replacing edits), progress and Stop | Edit tab |
| "Enable Transcript Refinement": off = raw export, on = refined export | yes | Settings, Export |
| Export `Speaker's audio:` + `[0:23] "…"` paragraphs, UTF-8, speaker configurable | yes ("Lecture transcript") | `app/export.py`, Settings |
| Evaluation: WER, term accuracy, code-switching, timestamps, missing/duplicated words, raw vs refined | tool done and tested; real-audio numbers need a person-verified reference (see below) | `scripts/evaluate_refinement.py` |
| Benchmarks | controlled benchmark + real-lecture measurements | `scripts/benchmark_refinement.py`, `benchmarks/` |
| Recording pipeline not broken | full suite passes; see test results | |

## Results (details in REFINEMENT.md)

* **Terms-only refinement, real lecture (3 min, large-v3-turbo):** 7 paragraphs with real times,
  401 of 401 words kept, 35 term changes, all correct on review, 0.27 s.
* **Controlled benchmark (158 words, seeded with real error types):** WER 23.4 % → 1.9 %, term recall
  9.4 % → 96.9 %, term precision 100 %, English-word accuracy 17.9 % → 94.9 %, Arabic WER unchanged
  (0.8 %), no missing or added words. Traps left unchanged.
* **Local LLMs:** granite3.2:2b rewrote into MSA and changed meaning. The guard refused 111 changes
  and restored 31 dropped words, but also accepted 5 changes that were wrong on review. The guard was
  tightened, and these 5 are now regression tests. granite4.1:8b keeps Egyptian Arabic but is slow
  (about 2 tokens/s) and needs about 6.3 GB free, so it could not run on the excerpt with the other
  programs open. **Refinement did not get better with an LLM on this computer**, so the default is
  terms only.
* **Stage A:** small RTF 0.64 vs large-v3-turbo RTF 0.83 on the same 3 minutes. Turbo is clearly
  better Egyptian Arabic, but one run invented a 28 s window, which led to the new re-decoding
  safeguard. large-v3 was not tested: it is not downloaded (about 3 GB) and memory is tight.

## Not done / not verified

* **WER, timestamp accuracy and term accuracy on real audio:** these need a person-verified
  reference. A draft for the 3-minute excerpt is in `benchmarks/data/` (marked DRAFT; the tool
  refuses it until corrected). The numbers above are not a replacement for it.
* **large-v3:** not downloaded (needs your OK; about 3 GB).
* **granite4.1:8b on a full excerpt:** blocked by free memory (the guard and the memory check work;
  the model itself was measured on one paragraph only).
* **Re-decoding safeguard on real audio:** the garbled window could not be reproduced on demand
  (it came from Whisper's random fallback). It is tested with a controlled fake model.
* **Egyptian expressions in the Whisper prompt:** not changed, because without a reference it
  can't be shown to help.

## Tests

* New: `tests/unit/test_refine.py` (56 tests: vocabulary, sound matching, terms, guard with the real
  model answers, paragraphs, pipeline with a fake Ollama, files, export, local-only client),
  `tests/unit/test_evaluation.py` (4), engine re-decoding (3), Raw/Refined UI workflow (2).
* Full default suite: **336 passed** (18 hardware tests deselected by default).
* Real-model tests (`-m models`): 6 passed. 2 failed only while an Arabic story was playing on the
  computer: those two tests record the system output, and they transcribed the story instead of
  their test clip. Run alone with nothing else playing, both passed (test_capture_then_transcribe
  17.7 s, test_live_session_end_to_end 97.3 s).
* UI checked in the real app (isolated test data): the session opens in the Refined view with
  `[0:04]` paragraphs and English terms; the Raw view shows the unchanged Whisper text; the
  refinement settings save and list the installed Ollama models.

## Known limitations

* Whisper's vocabulary hint can itself put a term into an everyday sentence (seen in a test:
  "وجه Pod"). That is Stage A, not refinement; refinement does not remove words that were
  recognised.
* See also REFINEMENT.md → Known limitations.
