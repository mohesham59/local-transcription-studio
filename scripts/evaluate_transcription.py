#!/usr/bin/env python3
"""Evaluate models / language modes / vocabulary modes on recordings.

Input: a folder of audio files. For each ``name.wav`` (or .mp3/.m4a/.mp4…)
an optional ``name.txt`` with a hand-corrected reference transcript enables
accuracy scores. Without references you still get speed, language decisions
and the transcripts to compare by eye.

Example (real lectures):
    .venv/bin/python scripts/evaluate_transcription.py recordings/eval \
        --model small --languages auto ar --vocab hotwords off

Metrics
  WER / CER  word / character error rate after light normalisation
             (diacritics, alef/yaa/taa-marbuta forms, punctuation, case).
  terms      share of English technical terms in the reference that appear
             in the output in Latin script (not transliterated or translated).
  ar_script  share of letters in the output that are Arabic script.
  RTF        processing time / audio duration (below 1.0 = faster than real time).

Run one model per process so memory figures are meaningful.
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_transcription_studio.transcription.engine import TranscriptionEngine  # noqa: E402
from local_transcription_studio.transcription.language import latin_terms  # noqa: E402
from local_transcription_studio.transcription.settings import TranscriptionSettings  # noqa: E402
from local_transcription_studio.transcription.vocabulary import Vocabulary  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".mp4", ".mkv", ".webm", ".ogg", ".flac", ".opus"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ـ": ""}))
    text = re.sub(r"\bال(?=\s)", "ال", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rates(ref: str, hyp: str) -> tuple[float, float]:
    r, h = normalize(ref), normalize(hyp)
    wer = edit_distance(r.split(), h.split()) / max(1, len(r.split()))
    cer = edit_distance(list(r.replace(" ", "")), list(h.replace(" ", ""))) / max(1, len(r.replace(" ", "")))
    return wer, cer


def term_recall(ref: str, hyp: str) -> float | None:
    terms = {t.lower() for t in latin_terms(ref)}
    if not terms:
        return None
    found = {t.lower() for t in latin_terms(hyp)}
    return sum(1 for t in terms if t in found) / len(terms)


def arabic_share(text: str) -> float:
    ar = len(re.findall(r"[\u0600-\u06FF]", text))
    la = len(re.findall(r"[A-Za-z]", text))
    return ar / (ar + la) if ar + la else 0.0


def rss_mb() -> int:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) // 1024
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default="small")
    ap.add_argument("--languages", nargs="+", default=["auto", "ar", "en"])
    ap.add_argument("--vocab", nargs="+", default=["hotwords"], choices=["off", "hotwords", "prompt", "both"])
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--compute-type", default="auto")
    ap.add_argument("--report", help="append JSON lines here")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in AUDIO_EXT)
    if not files:
        print("no audio files found", file=sys.stderr)
        return 1
    base_rss = rss_mb()
    engine = TranscriptionEngine(TranscriptionSettings(model=args.model, beam_size=args.beam_size,
                                                       compute_type=args.compute_type), Vocabulary())
    info = engine.load()
    load_rss = rss_mb() - base_rss
    print(f"# model={info.model} device={info.device}/{info.compute_type} threads={info.cpu_threads} "
          f"load={info.load_seconds:.1f}s RAM≈{load_rss} MB")
    print(f"{'file':22} {'lang':5} {'vocab':8} {'→':3} {'RTF':>5} {'WER':>5} {'CER':>5} {'terms':>5} {'ar%':>4}  text")
    rows = []
    for f in files:
        ref_path = f.with_suffix(".txt")
        ref = ref_path.read_text(encoding="utf-8").strip() if ref_path.exists() else None
        for lang in args.languages:
            for vocab in args.vocab:
                engine.update_settings(engine.settings.with_(language=lang, vocabulary=vocab))
                t0 = time.monotonic()
                res = engine.transcribe_file(f)
                elapsed = time.monotonic() - t0
                hyp = " ".join(s.text for s in res.segments)
                wer = cer = None
                if ref is not None:
                    wer, cer = error_rates(ref, hyp)
                terms = term_recall(ref, hyp) if ref else None
                row = dict(file=f.name, model=info.model, language_mode=lang, vocabulary=vocab,
                           decided=res.language, reason=res.language_reason, rtf=elapsed / res.duration,
                           wer=wer, cer=cer, term_recall=terms, arabic_share=arabic_share(hyp),
                           dropped=len(res.dropped_segments), text=hyp, reference=ref)
                rows.append(row)
                fmt = lambda v: "  -  " if v is None else f"{v:5.2f}"  # noqa: E731
                print(f"{f.stem[:22]:22} {lang:5} {vocab:8} {res.language:3} {row['rtf']:5.2f} {fmt(wer)} "
                      f"{fmt(cer)} {fmt(terms)} {row['arabic_share'] * 100:4.0f}  {hyp[:90]}", flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f"# peak RSS {peak} MB")
    if args.report:
        with open(args.report, "a", encoding="utf-8") as fh:
            for r in rows:
                r["peak_rss_mb"] = peak
                r["model_ram_mb"] = load_rss
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
