#!/usr/bin/env python3
"""Controlled refinement benchmark: known text, realistic recognition errors (benchmarks/refinement_seeded.json).

    .venv/bin/python scripts/benchmark_refinement.py [--llm MODEL]

Reports WER, term recall/precision, English-word accuracy and missing/added words of the
recognised text before and after refinement, and lists every change refinement made, so
wrong changes are visible (not just the totals). This measures refinement only; speech
recognition accuracy needs real audio with a verified reference (scripts/evaluate_refinement.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_refinement import normalise, score, words  # noqa: E402

from local_transcription_studio.refine.pipeline import TERMS, TERMS_LLM, refine_segments  # noqa: E402
from local_transcription_studio.transcription.vocabulary import Vocabulary  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "benchmarks" / "refinement_seeded.json")
    ap.add_argument("--llm", metavar="MODEL")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    items = json.loads(args.data.read_text(encoding="utf-8"))["items"]
    vocab = Vocabulary()
    terms = {normalise(t) for t in vocab.terms if " " not in t}
    truth = [w for it in items for w in words(it["truth"])]
    # one segment per sentence, with long pauses between them, so each sentence is its own paragraph
    segs = [{"start": i * 10.0, "end": i * 10.0 + 5.0, "text": it["recognised"]} for i, it in enumerate(items)]

    versions = {"recognised": [it["recognised"] for it in items]}
    runs = {"refined_terms": refine_segments(segs, vocab, engine=TERMS)}
    if args.llm:
        runs["refined_llm"] = refine_segments(segs, vocab, engine=TERMS_LLM, llm_model=args.llm,
                                              progress=lambda d, t: print(f"  {d}/{t}", file=sys.stderr))
    for name, r in runs.items():
        versions[name] = [p.text for p in r.paragraphs]
        if r.warnings:
            print(f"{name}: {r.warnings}")

    results = {}
    for name, texts in versions.items():
        hyp = [w for t in texts for w in words(t)]
        res = score(truth, hyp, terms)
        res.pop("_aligned")
        results[name] = res
    cols = ["wer", "arabic_wer", "english_word_accuracy", "term_recall", "term_precision", "missing_words",
            "added_words"]
    print(f"truth: {len(truth)} words in {len(items)} sentences")
    print(f"{'version':<15}" + "".join(f"{c:>22}" for c in cols))
    for name, r in results.items():
        print(f"{name:<15}" + "".join(f"{str(r[c]):>22}" for c in cols))
    # per-sentence differences that remain, for review
    for name in runs:
        print(f"\nRemaining differences after {name}:")
        for it, text in zip(items, versions[name]):
            if words(text) != words(it["truth"]):
                print(f"  [{it['start']:.0f}s] got:  {text}\n         want: {it['truth']}")
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
