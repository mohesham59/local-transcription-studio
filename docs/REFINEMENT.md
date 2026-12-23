# Transcript refinement (Phase 10)

Goal: a near-verbatim, readable transcript of an Egyptian Arabic technical lecture: the same
speech, in paragraphs with real timestamps, English technical terms written in English. It is
not a summary and not a rewrite.

```
Mohamed H.Elsayed's audio:

[0:04] "احنا في الفيديو ده هنبدأ نشرح مفهوم جديد في الـ Kubernetes واللي هو اسمه Labels and Selectors. …"
```

## Two stages

| Stage | What | Where |
|---|---|---|
| A. Speech recognition | faster-whisper (multilingual model), word timestamps, no translation, no normalisation. The raw result is always kept. | `transcription/engine.py` |
| B. Refinement (optional) | paragraphs, English terms, punctuation; optional local LLM checked by a fidelity guard | `refine/` |

If refinement is off, or Ollama is missing, stopped, out of memory or fails, the app keeps
working: the raw transcript (or the terms-only refinement) is used.

## Stage A changes

* **Re-decoding of garbled windows** (`TranscriptionEngine._rescue`). Seen in this phase with
  `large-v3-turbo` on a real lecture: a 28-second window came out as invented mixed text
  ("thereof a unplugged… Bald say it's called Mad abre") with an average log-probability of
  −2.85 and 47 of 62 words below 30 % probability. A window like that (log-prob < −1.0 and at
  least half of its words below 30 %) is decoded once more **without** the previous text and the
  hotwords, at temperature 0. The new version is used only if the model is clearly more
  confident in it (+0.3 log-prob); otherwise the original stays and is flagged `needs_review`.
  The two are never mixed. Covered by unit tests with a controlled fake model. The real case
  could not be reproduced on demand: it depends on Whisper's random temperature fallback, and a
  second run of the same audio was clean.
* Word timestamps (already on) are used to split long Whisper segments at sentence ends, so a
  paragraph can start at the real time of its first sentence.
* The Whisper prompt was **not** changed (for example to add Egyptian expressions): without a
  verified reference there is no way to show that a new prompt is better, so the measured
  Phase 3 prompt stays.

## Stage B: the refinement pipeline (`refine/`)

```
raw segments ─► paragraphs.py ─► terms.py ─► text.tidy_punctuation ─► [ollama.py ─► guard.py] ─► pipeline.py (files)
```

### Paragraphs (`paragraphs.py`)

* A new paragraph starts at a pause of 2 s (once it has 20 words) or 4 s (always); where the
  speaker starts a new explanation ("طب"، "تعالوا نشوف"، "يعني مثلاً"، "أول حاجة"، "خلينا"…,
  once it has 20 words); after a finished sentence from 70 words; and always at 110 words.
* The timestamp is the start of the paragraph's first segment or sentence: a time from the
  speech engine, never computed or guessed. Two paragraphs never show the same `[m:ss]`.
* No word is added, removed or reordered (tested).

### Technical terms (`terms.py`)

* The vocabulary lists each term with optional spoken forms: `Kube-Proxy = كيوب بروكسي | كوب بروكسي`.
  The defaults cover Kubernetes, Docker, Linux, Networking, Java, Cloud Computing, Telecom and
  General IT. Users add their own in Settings.
* **Context is verified, not assumed.** A category's terms are written in English only when the
  session shows at least two different terms of that category. General IT terms (Request,
  Communication…) are always eligible. A lonely "نود" in an everyday sentence is left alone.
* Whole words only. The Arabic article stays, written as `الـ` before the English term:
  "السرفس" → "الـ Service", "للكيوب بروكسي" → "للـ Kube-Proxy", "وال نود" → "والـ Node".
* A spelling missing from the list is matched only if its consonant skeleton equals the term's
  exactly and has at least 4 consonants ("الكوبرنيتز" → Kubernetes). Short terms (Pod, Node)
  need a listed form. A list of everyday Egyptian words (دلوقتي، عايز، بيبقى، كده…) is never matched.
* English words already in Latin letters get their usual spelling ("kube proxy" → "Kube-Proxy").
* Every change is recorded with the original word.

* **Unsure words are not guessed (Phase 13).** Whisper's word probabilities are mapped onto the
  transcript's words by characters (its word pieces do not always split at spaces). A spelling that
  matches a term only by its sound is applied only if every word in it has probability ≥ 0.5;
  otherwise it stays as recognised, the paragraph is marked for review, and the note names it.
  Listed spellings are still written as the term: the dictionary, not a guess, says what they are.

### Commands and operators (`commands.py`, Phase 13)

Runs *before* the terms step; the commands it writes are protected from it (so `pods` in a
command stays lower case).

* A command starts only at a spoken/recognised `kubectl` (`كيوب كتل`, `kube ctl`, `cubectl`…).
  Then words are taken while each is a command word: verb right after `kubectl`, a resource right
  after the verb, flags anywhere. `bud`/`boots`/`poods` (how Whisper writes an Arabic speaker's
  "pod(s)") are listed resource spellings, accepted only in that position.
* Glued forms are split: `apply-f`, `getPoods`, `getpods-show-labels`, `get-boots-l`.
* Flags: written (`--show labels`, `-show-labels`) or spoken (`داش داش شو ليبلز`,
  `dash dash show dash labels`). Dashes only if a dash was said or written; outside a command a
  spoken flag needs both dashes. `--labels equal` → `--labels=`.
* The value after `-f`/`-l`, and other Latin arguments, are kept exactly as recognised. A
  command ends at the first Arabic word. Nothing is added.
* Operators: `[Selector Operators]` in the vocabulary. Changed only when operators/selectors are
  discussed within two paragraphs **and** the word is named (`اسمها`, `كلمة`, `الـ`) or listed
  next to another operator. Never inside `key in (…)`; never the Arabic `ان`.
* The word check (`dropped_words`) counts a word as replaced, not lost, only if a recorded
  change took it and that change's replacement is in the refined text.

### Optional local LLM (`ollama.py`)

* Ollama on `127.0.0.1` only (other hosts are refused; proxies are bypassed). Nothing is
  downloaded: only models the user installed are offered.
* Temperature 0, fixed seed, one paragraph at a time. The prompt asks for terms, spelling and
  punctuation only, and forbids MSA, translation, summarising and adding words.
* It runs only when the user asks (**Refine with local model**), never while recording (it needs
  the memory and the CPU), and only if there is enough free memory for the model plus 1.2 GB.
  The model is unloaded afterwards.

### Fidelity guard (`guard.py`)

The LLM's answer is never used as is. It is aligned word by word with the input
(`difflib.SequenceMatcher` on normalised words) and each difference is judged:

| Difference | Accepted only if |
|---|---|
| same word | always (punctuation, hamza, spelling of the same word) |
| word(s) replaced | the new word is a vocabulary term and the best-matching run of raw words it replaces is a listed spoken form or sounds like it (consonant skeleton ≥ 0.8); the words around that run are kept. Or a misspelled English word becomes a vocabulary term ("Kubernets" → "Kubernetes"). A correct term is never swapped for another ("Label" → "Labels"), and an Arabic word is never replaced by a different Arabic word (see the measurements below) |
| words removed | never: the raw words are put back |
| words added | only punctuation or the written article `الـ` |

If the answer is less than 50 % similar overall, it is discarded. Every refused change is
recorded and the paragraph is marked for review.

### Files

* `transcript_refined.json` (paragraphs, raw text, every change, refused changes, review marks)
  and `transcript_refined.txt` (lecture format), next to the raw files, which are never changed.
* `transcript_refined_edited.*`: the user's edits of the refined text. Refining again asks
  before replacing them.

## Evaluation tools

| Tool | Measures |
|---|---|
| `scripts/evaluate_refinement.py REFERENCE.txt TRANSCRIPT.json [--llm MODEL]` | raw vs refined against a **person-verified** reference: WER, Arabic WER, English (code-switching) word accuracy, term recall/precision, missing / added / duplicated words, timestamp error (reference lines with `[m:ss]`), and whether every paragraph time is a real engine time. `--draft-reference` writes a draft for a person to correct; a file still marked DRAFT is refused. |
| `scripts/benchmark_refinement.py [--llm MODEL]` | the controlled benchmark in `benchmarks/refinement_seeded.json`: known text, realistic recognition errors, traps. Lists every remaining difference, not only totals. |

## Measurements (Ryzen 7 4800H, 7 GB RAM, CPU only; December 2026)

Test audio: the user's ITI course, "Labels and Selectors – Part 1", 0:00–3:00 (Egyptian Arabic with
English terms). The raw transcripts are in `benchmarks/data/`.

### Stage A: speech recognition, same 3 minutes

| Model | Time | Real-time factor | Peak memory | Result |
|---|---|---|---|---|
| small | 118 s | 0.64 | 1.25 GB | 33 segments. Several Arabic words garbled ("دمع نائي", "اللبوز", "بوض"); "الكوبر نيتس"; English terms in Latin letters only where spoken clearly ("Labels and Selectors"). |
| large-v3-turbo, run 1 | 154 s | 0.83 | 1.70 GB | 7 segments; Egyptian phrasing clearly better ("ببدأ اقسم البود و بدي لكل بود علامة مميزة"). **One 28 s window was invented text** (avg log-prob −2.85, 47/62 words < 30 %): this led to the re-decoding safeguard above. |
| large-v3-turbo, run 2 | 183 s | 1.01 (other programs busy) | – | Same audio, clean this time (the bad window came from Whisper's random temperature fallback). |
| large-v3 | not run | – | – | Not downloaded (about 3 GB; downloads need the user's OK). With 7 GB RAM and the other programs open, the 1.7 GB turbo model already needed the local LLM to be unloaded first. |

**WER is not reported for Stage A**: there is no person-verified transcript of this audio yet.
A draft is in `benchmarks/data/labels_selectors_part1_0-180s.reference.txt` (made from the turbo output,
marked DRAFT). Once someone listens and corrects it, `evaluate_refinement.py` gives WER, term and
timestamp accuracy for raw and refined.

### Stage B: terms-only refinement on the real transcripts

| Input | Paragraphs | Times | Words kept | Term changes | Time |
|---|---|---|---|---|---|
| turbo (7 segments, 401 words) | 7 (23–95 words) | 0:04, 0:29, 0:37, 1:21, 1:41, 2:12, 2:22 | 401 / 401 | 35 | 0.27 s |
| small (33 segments, 432 words) | 7 (34–101 words) | 0:04, 0:32, 1:07, 1:27, 1:41, 2:18, 2:33 | 432 / 432 | 4 | 0.26 s |

All paragraph times are real segment or word starts from the engine; none repeats; they are in order.
On the turbo transcript, all 35 changes were checked by hand against the context: terms
("الكوبرنيتز" → "الـ Kubernetes", "اللابل" → "الـ Label", "البودز" → "الـ Pods", "للبود" → "للـ Pod") and
casing of English words ("selectors" → "Selectors"); none changed an Arabic word. The small
transcript has fewer changes because its errors are not term spellings but garbled words, which
refinement correctly does not guess.

### Stage B: controlled benchmark (`benchmarks/refinement_seeded.json`, 15 sentences, 158 words)

| Version | WER | Arabic WER | English word accuracy | Term recall | Term precision | Missing | Added |
|---|---|---|---|---|---|---|---|
| recognised (seeded errors) | 23.4 % | 0.8 % | 17.9 % | 9.4 % | 100 % | 0 | 4 |
| refined, terms only | **1.9 %** | 0.8 % | **94.9 %** | **96.9 %** | 100 % | 0 | 0 |

Left as they were (on purpose): "الترمينال" (only one Linux term in the text, so the Linux
category is not active), "مفون" (a recognition error that cannot be recovered without guessing) and
"الريسورسز" (not in the vocabulary). The trap sentence ("رحت البيت امبارح وكنت عايز أنام بدري") was
not changed. The errors here were seeded from real ones, so this measures refinement only, under
favourable conditions; it is not a speech-recognition result.

### Stage B: local language models (Ollama)

| Model | Speed | What it did | Verdict |
|---|---|---|---|
| granite3.2:2b (1.5 GB) | 373 s for the 3-minute excerpt (7 paragraphs): about 2× real time | Rewrote into MSA, dropped and added words, translated English. The guard refused 111 changes, put back 31 dropped words and refused 37 added ones. It accepted 5 one-word changes; on review all 5 were wrong ("وليكن" → "ولكن", "تانية" → "ثانية", "عملت" → "تعمل", "اسمها" → "اسم", "Label" → "Labels"). The guard was then tightened so these are refused (regression tests use exactly these pairs). | Not useful: after the guard, it adds only punctuation. |
| granite4.1:8b (5.3 GB) | 47 s warm / 76 s cold for one 45-word paragraph (2 tokens/s): about 20–30 min per 10 min of speech | Kept Egyptian Arabic and wrote the terms well, but dropped "وبعدين الـ" at the start; the guard puts it back (tested with the real answer). Left "تركوست" and "ركم" unchanged. | Usable but slow, and it needs about 6.3 GB free: it could not run on the whole excerpt here, because the browser and other programs left about 3 GB free. The memory check refused to start it (correctly). |

**Conclusion.** Refinement does not always improve a transcript, and on this computer the local
LLMs did not improve on the deterministic steps. The default is therefore **technical terms only**
(instant, and verified above). The LLM step stays optional; its every change goes through the
guard, and the raw transcript is always kept.

## Known limitations

* A term is written in English only if it is in the vocabulary and its category is present in the
  session. Missing terms can be added in Settings.
* Recognition errors that are not term spellings (garbled Arabic words) are left as they are, or
  marked for review. Refinement does not guess them.
* Timestamp accuracy against what was really said, and WER, need a person-verified reference
  (see above).
