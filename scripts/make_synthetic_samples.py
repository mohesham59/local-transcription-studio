#!/usr/bin/env python3
"""Generate synthetic speech clips with espeak-ng for smoke-testing the engine.

These are robotic TTS voices: espeak-ng's Arabic voice pronounces text as
Modern-Standard-like Arabic even when the words are Egyptian. They test the
pipeline mechanics and language handling; they are NOT a measure of real
Egyptian lecture accuracy. Use real recordings for that (see
docs/TRANSCRIPTION_EVALUATION.md).

Output: <out>/<name>.wav (16 kHz mono) + <name>.txt (reference text).
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 16_000

# Each sample: list of (voice, text). Mixed samples alternate voices, like an
# Egyptian lecturer switching to English for technical terms.
SAMPLES: dict[str, list[tuple[str, str]]] = {
    "en_kubernetes": [("en-us", "Today we will deploy a Pod to the Kubernetes cluster using kubectl, "
                                "and then we expose it with a Service in the default Namespace.")],
    "en_telecom": [("en-us", "The mediation layer collects the CDR files, then the charging system "
                             "calculates the cost and sends it to billing.")],
    "ar_msa": [("ar", "مرحبا بكم في هذه المحاضرة. سوف نتحدث اليوم عن الشبكات وقواعد البيانات، "
                      "وكيف تتواصل الخوادم مع بعضها البعض.")],
    "ar_egyptian_words": [("ar", "أهلا بيكم يا جماعة، النهارده هنتكلم عن حاجة مهمة جدا، "
                                 "وعايزين نفهمها كويس قبل ما نكمل.")],
    "mixed_kubernetes": [
        ("ar", "النهارده هنعمل"), ("en-us", "deploy"), ("ar", "لل"), ("en-us", "Pod"),
        ("ar", "جوه ال"), ("en-us", "Kubernetes cluster"), ("ar", "وبعد كده هنعمل"),
        ("en-us", "Service"), ("ar", "في ال"), ("en-us", "Namespace"), ("ar", "بتاعتنا."),
    ],
    "mixed_docker_linux": [
        ("ar", "افتح ال"), ("en-us", "Terminal"), ("ar", "واكتب الأمر ده عشان تشغل ال"),
        ("en-us", "Docker container"), ("ar", "على"), ("en-us", "Linux"),
        ("ar", "وبعدين نتأكد إن ال"), ("en-us", "API"), ("ar", "شغالة ومتصلة بال"), ("en-us", "Database"),
    ],
    "mixed_telecom": [
        ("ar", "في ال"), ("en-us", "Telecom"), ("ar", "عندنا حاجة اسمها"), ("en-us", "Mediation"),
        ("ar", "وبعدها ال"), ("en-us", "Charging"), ("ar", "وفي الآخر ال"), ("en-us", "Billing"),
        ("ar", "اللي بيطلع الفاتورة للعميل."),
    ],
}


def say(voice: str, text: str) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run(["espeak-ng", "-v", voice, "-s", "150", "-w", tmp.name, text], check=True)
        with wave.open(tmp.name) as w:
            rate = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
    # resample (espeak: 22.05 kHz) to 16 kHz by linear interpolation
    n = int(x.size * SR / rate)
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x)


def build(parts: list[tuple[str, str]]) -> np.ndarray:
    gap = np.zeros(int(0.08 * SR))
    pieces = [np.zeros(int(0.5 * SR))]
    for voice, text in parts:
        pieces += [say(voice, text), gap]
    pieces.append(np.zeros(int(0.7 * SR)))
    return np.concatenate(pieces)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/synthetic")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, parts in SAMPLES.items():
        audio = build(parts)
        with wave.open(str(out / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(np.clip(audio, -32768, 32767).astype("<i2").tobytes())
        reference = " ".join(t for _, t in parts).replace("لل Pod", "للـ Pod").replace("ال ", "الـ ")
        (out / f"{name}.txt").write_text(reference + "\n", encoding="utf-8")
        print(f"{name}: {audio.size / SR:.1f}s")


if __name__ == "__main__":
    main()
