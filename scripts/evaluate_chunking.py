#!/usr/bin/env python3
"""Compare chunk durations for progressive transcription.

Replays a recording through the real pipeline stages (chunker → preprocess →
engine → merger) as if it were live, and reports per configuration:

  chunks, cuts (silence/forced), words recovered vs reference, duplicates
  removed, mean/max processing time per chunk, real-time factor, and the
  expected text delay: a word spoken at the start of a chunk appears after
  (chunk length + processing time); one spoken at the end after ~processing time.

    .venv/bin/python scripts/evaluate_chunking.py build/long_varied_en.wav --model small --language en
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from local_transcription_studio.pipeline import AudioChunker, ChunkerConfig, SegmentMerger, preprocess  # noqa: E402
from local_transcription_studio.transcription import TranscriptionEngine, TranscriptionSettings, Vocabulary  # noqa: E402
from local_transcription_studio.transcription.engine import AudioFileReader  # noqa: E402

NUMS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
        "twenty one", "twenty two", "twenty three", "twenty four", "twenty five", "twenty six",
        "twenty seven", "twenty eight", "twenty nine", "thirty"]


def steps_found(text: str) -> tuple[int, int]:
    t = text.lower().replace("-", " ")
    found = dup = 0
    for i, n in enumerate(NUMS):
        c = len(re.findall(rf"\bstep ({n}|{i + 1})\b", t))
        found += c > 0
        dup += max(0, c - 1)
    return found, dup


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="en")
    ap.add_argument("--targets", nargs="+", type=float, default=[5, 10, 15, 20, 25])
    args = ap.parse_args()

    audio = (AudioFileReader(args.audio).read_all() * 32767).astype(np.int16)
    eng = TranscriptionEngine(TranscriptionSettings(model=args.model, language=args.language), Vocabulary())
    eng.load()
    print(f"# {args.audio}: {audio.size / 16000:.0f}s, model {args.model}")
    print(f"{'target':>6} {'min':>4} {'max':>4} {'chunks':>6} {'forced':>6} {'steps':>6} {'dup':>4} "
          f"{'dupRm':>5} {'proc avg':>8} {'proc max':>8} {'RTF':>5} {'delay avg':>9} {'delay max':>9}")
    for target in args.targets:
        cfg = ChunkerConfig(target_s=target, min_s=max(2.0, target * 0.5), max_s=min(30.0, target * 1.6), overlap_s=1.0)
        chunker, merger = AudioChunker(cfg), SegmentMerger()
        chunks = []
        for i in range(0, audio.size, 1600):
            chunks += chunker.push(audio[i:i + 1600])
        chunks += chunker.flush()
        texts, procs = [], []
        for c in chunks:
            if c.is_silent:
                merger.skip(c)
                continue
            t0 = time.monotonic()
            r = eng.transcribe(preprocess(c), language=args.language, offset=c.start,
                               previous_text=merger.tail_text or None)
            procs.append(time.monotonic() - t0)
            texts += [s.text for s in merger.merge(c, r.segments)]
        found, dup = steps_found(" ".join(texts))
        durs = [c.duration for c in chunks if not c.is_silent]
        delays = [d + p for d, p in zip(durs, procs)]
        print(f"{target:6.0f} {cfg.min_s:4.0f} {cfg.max_s:4.0f} {len(chunks):6d} "
              f"{sum(c.cut_reason == 'forced' for c in chunks):6d} {found:4d}/30 {dup:4d} {merger.duplicates_removed:5d} "
              f"{np.mean(procs):7.2f}s {max(procs):7.2f}s {sum(procs) / (audio.size / 16000):5.2f} "
              f"{np.mean(delays) / 2 + np.mean(procs) / 2:8.1f}s {max(delays):8.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
