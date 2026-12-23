#!/usr/bin/env python3
"""Measure raw vs refined transcripts against a manually verified reference.

    .venv/bin/python scripts/evaluate_refinement.py REFERENCE.txt SESSION_OR_TRANSCRIPT.json \\
        [--llm granite4.1:8b] [--json results.json]

REFERENCE.txt is what was really said, checked by a person: plain text, or lines
starting with ``[m:ss]`` / ``[hh:mm:ss]`` (the time the line's first word is
spoken; used for timestamp accuracy). Write English technical terms in English,
as the transcript should have them ("الـ Pod", "Kube-Proxy").

To start a reference, ``--draft-reference OUT.txt`` writes the recognised text as
a draft. It is NOT a reference until a person has listened and corrected it.

Measures, for the raw transcript and for each refinement:

* WER: word error rate (substitutions + deletions + insertions) / reference words,
  after normalisation (diacritics, hamza/alef/ya forms, punctuation, case, and the
  written article "الـ" before an English word);
* Arabic WER and English (code-switching) word accuracy separately;
* technical-term accuracy: reference vocabulary terms found at the right place
  (recall) and English terms in the transcript that the reference has there (precision);
* missing words (deletions) and added words (insertions), with added words that
  repeat their neighbour counted as duplicated words;
* timestamp accuracy (reference with times): |reference line start - time of that
  word in the transcript|, and whether every paragraph time is a real segment start.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_transcription_studio.app.editor import TS_RE  # noqa: E402
from local_transcription_studio.refine.paragraphs import display_time  # noqa: E402
from local_transcription_studio.refine.pipeline import TERMS, TERMS_LLM, refine_segments  # noqa: E402
from local_transcription_studio.refine.text import is_latin  # noqa: E402
from local_transcription_studio.transcription.vocabulary import Vocabulary  # noqa: E402

_DIAC = re.compile(r"[\u064B-\u0652\u0640\u0670]")
_ARTICLE_ALONE = re.compile(r"^[وف]?(?:[بك]?ال|لل)$")


def normalise(word: str) -> str:
    w = _DIAC.sub("", word).translate(str.maketrans("أإآٱىة", "اااايه")).lower()
    return re.sub(r"[^\w\-]", "", w).strip("-_")


def words(text: str) -> list[str]:
    """Normalised words; a written article before an English word ("الـ Pod") is not a word of its own."""
    out = []
    for t in text.split():
        n = normalise(t)
        if n and not _ARTICLE_ALONE.match(n):
            out.append(n)
    return out


def read_reference(path: Path) -> tuple[list[str], list[tuple[float, int]]]:
    """Reference words and (time, index of the line's first word) for timed lines."""
    toks: list[str] = []
    marks: list[tuple[float, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = TS_RE.match(line)
        if m:
            h, mi, sec, body = m.groups()
            marks.append((int(h or 0) * 3600 + int(mi) * 60 + int(sec), len(toks)))
            line = body
        toks += words(line.strip().strip('"'))
    return toks, marks


def hyp_words_with_times(units: list[dict]) -> tuple[list[str], list[float]]:
    """Words of segments/paragraphs, each with a time: Whisper's word time when the words still match,
    else the unit's start (what a reader of the transcript sees)."""
    toks, times = [], []
    for u in units:
        ws = u.get("words") or []
        w_norm = [normalise(w["word"]) for w in ws]
        t_norm = words(u["text"])
        if ws and [w for w in w_norm if w] == t_norm:
            for w, n in zip(ws, w_norm):
                if n:
                    toks.append(n)
                    times.append(float(w["start"]))
        else:
            toks += t_norm
            times += [float(u["start"])] * len(t_norm)
    return toks, times


def _repeats(hyp: list[str], j: int) -> bool:
    return (j > 0 and hyp[j] == hyp[j - 1]) or (j + 1 < len(hyp) and hyp[j] == hyp[j + 1])


def score(ref: list[str], hyp: list[str], terms: set[str]) -> dict:
    sm = SequenceMatcher(None, ref, hyp, autojunk=False)
    sub = dele = ins = dup = 0
    ar_ref = ar_err = en_ref = en_ok = 0
    term_ref = term_ok = 0
    aligned: dict[int, int] = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                aligned[i1 + k] = j1 + k
        elif op == "replace":
            n, m = i2 - i1, j2 - j1
            sub += min(n, m)
            dele += max(0, n - m)
            ins += max(0, m - n)
            if m > n:  # the surplus words of a replacement can be duplicates too
                dup += min(m - n, sum(1 for j in range(j1, j2) if _repeats(hyp, j)))
        elif op == "delete":
            dele += i2 - i1
        elif op == "insert":
            ins += j2 - j1
            dup += sum(1 for j in range(j1, j2) if _repeats(hyp, j))
    for i, w in enumerate(ref):
        ok = i in aligned
        if is_latin(w):
            en_ref += 1
            en_ok += ok
        else:
            ar_ref += 1
            ar_err += not ok
        if w in terms:
            term_ref += 1
            term_ok += ok
    hyp_terms = [j for j, w in enumerate(hyp) if w in terms]
    hyp_terms_ok = sum(1 for j in hyp_terms if j in set(aligned.values()))
    n = max(1, len(ref))
    return {
        "reference_words": len(ref), "transcript_words": len(hyp),
        "wer": round((sub + dele + ins) / n, 4), "substitutions": sub, "missing_words": dele,
        "added_words": ins, "duplicated_words": dup,
        "arabic_wer": round(ar_err / max(1, ar_ref), 4) if ar_ref else None,
        "english_word_accuracy": round(en_ok / en_ref, 4) if en_ref else None,
        "term_recall": round(term_ok / term_ref, 4) if term_ref else None, "reference_terms": term_ref,
        "term_precision": round(hyp_terms_ok / len(hyp_terms), 4) if hyp_terms else None,
        "_aligned": aligned,
    }


def timestamp_report(marks, aligned, hyp_times, units, raw_starts) -> dict:
    errors = [abs(hyp_times[aligned[i]] - t) for t, i in marks if i in aligned]
    shown = [u["start"] for u in units]
    real = all(any(abs(s - r) < 0.01 for r in raw_starts) for s in shown)
    labels = [display_time(s) for s in shown]
    return {
        "lines_with_time": len(marks), "lines_matched": len(errors),
        "mean_abs_error_s": round(sum(errors) / len(errors), 2) if errors else None,
        "max_abs_error_s": round(max(errors), 2) if errors else None,
        "within_2s": round(sum(e <= 2 for e in errors) / len(errors), 3) if errors else None,
        "all_times_are_real_segment_or_word_starts": real,
        "duplicate_timestamps": len(labels) - len(set(labels)),
        "in_order": shown == sorted(shown),
    }


def load_segments(path: Path) -> list[dict]:
    if path.is_dir():
        path = path / "transcript.json"
    return json.loads(path.read_text(encoding="utf-8"))["segments"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", type=Path)
    ap.add_argument("transcript", type=Path, help="session folder or transcript JSON (segments)")
    ap.add_argument("--llm", metavar="MODEL", help="also refine with this installed Ollama model")
    ap.add_argument("--refined-json", type=Path, help="use this saved refinement instead of running the LLM")
    ap.add_argument("--json", type=Path, help="write the results here")
    ap.add_argument("--draft-reference", action="store_true",
                    help="write the recognised text to REFERENCE as a draft for a person to correct, then stop")
    args = ap.parse_args(argv)

    segs = load_segments(args.transcript)
    if args.draft_reference:
        if args.reference.exists():
            print(f"{args.reference} exists; not overwritten.", file=sys.stderr)
            return 1
        from local_transcription_studio.refine.pipeline import refine_segments as rs
        r = rs(segs, Vocabulary(), engine=TERMS)
        args.reference.write_text("# DRAFT from speech recognition: listen and correct every line before use.\n"
                                  + "\n".join(f"[{p.timestamp}] {p.text}" for p in r.paragraphs) + "\n",
                                  encoding="utf-8")
        print(f"Draft written to {args.reference}. It is not a reference until a person has corrected it.")
        return 0
    text = args.reference.read_text(encoding="utf-8")
    if text.startswith("# DRAFT"):
        print("This reference is still marked as a DRAFT. Correct it and remove the first line.", file=sys.stderr)
        return 1

    vocab = Vocabulary()
    terms = {normalise(t) for t in vocab.terms if " " not in t}
    ref, marks = read_reference(args.reference)
    raw_starts = [s["start"] for s in segs] + [w["start"] for s in segs for w in s.get("words") or []]
    versions = {"raw": [dict(s) for s in segs]}
    terms_res = refine_segments(segs, vocab, engine=TERMS)
    versions["refined_terms"] = [{"start": p.start, "text": p.text} for p in terms_res.paragraphs]
    if args.refined_json:
        data = json.loads(args.refined_json.read_text(encoding="utf-8"))
        versions["refined_llm"] = [{"start": p["start"], "text": p["text"]} for p in data["paragraphs"]]
    elif args.llm:
        llm_res = refine_segments(segs, vocab, engine=TERMS_LLM, llm_model=args.llm,
                                  progress=lambda d, t: print(f"  LLM paragraph {d}/{t}", file=sys.stderr))
        versions["refined_llm"] = [{"start": p.start, "text": p.text} for p in llm_res.paragraphs]

    results = {}
    for name, units in versions.items():
        # refined paragraphs reuse the raw word times (same words, same order) where they still match
        hyp, times = hyp_words_with_times(units if name == "raw" else units)
        r = score(ref, hyp, terms)
        aligned = r.pop("_aligned")
        if marks:
            r["timestamps"] = timestamp_report(marks, aligned, times, units, raw_starts)
        results[name] = r

    cols = ["wer", "arabic_wer", "english_word_accuracy", "term_recall", "term_precision", "missing_words",
            "added_words", "duplicated_words"]
    print(f"reference: {len(ref)} words, {len(marks)} timed lines")
    print(f"{'version':<15}" + "".join(f"{c:>22}" for c in cols))
    for name, r in results.items():
        print(f"{name:<15}" + "".join(f"{str(r[c]):>22}" for c in cols))
    for name, r in results.items():
        if "timestamps" in r:
            print(f"{name:<15} timestamps: {r['timestamps']}")
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
