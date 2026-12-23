"""Language decisions and script analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class LanguageDecision:
    language: str
    reason: str
    probabilities: tuple[tuple[str, float], ...] = ()

    @property
    def probability(self) -> float:
        return dict(self.probabilities).get(self.language, 0.0)


def choose_language(
    probs: list[tuple[str, float]] | dict[str, float],
    arabic_bias: float,
    allowed: tuple[str, ...] = ("ar", "en"),
) -> LanguageDecision:
    """Pick the decoding language from Whisper's language probabilities.

    * Only ``allowed`` languages are considered (default Arabic/English):
      robotic or noisy Egyptian speech is sometimes scored as Latin, Persian
      or Urdu, which would garble the transcript.
    * Asymmetric on purpose: decoding Arabic speech as English makes Whisper
      translate it, while decoding English speech as Arabic still yields
      English words (measured). So Arabic wins as soon as it is reasonably
      likely relative to English.
    """
    p = dict(probs)
    ranked = tuple(sorted(p.items(), key=lambda kv: kv[1], reverse=True)[:5])
    candidates = {k: v for k, v in p.items() if not allowed or k in allowed}
    if not candidates:
        return LanguageDecision(allowed[0] if allowed else "ar", "no language probabilities", ranked)
    p_ar, p_en = p.get("ar", 0.0), p.get("en", 0.0)
    ar_allowed = not allowed or "ar" in allowed
    if ar_allowed and p_ar + p_en > 0 and p_ar / (p_ar + p_en) >= arabic_bias and p_ar >= 0.005:
        top = max(candidates, key=candidates.get)
        reason = "detected Arabic" if top == "ar" else f"Arabic likely enough ({p_ar:.3f} vs English {p_en:.3f})"
        return LanguageDecision("ar", reason, ranked)
    best = max(candidates, key=candidates.get)
    overall = ranked[0][0] if ranked else best
    note = "" if overall == best else f" (overall guess '{overall}' ignored)"
    return LanguageDecision(best, f"detected {best}{note}", ranked)


def script_language(text: str) -> str | None:
    """Classify a transcribed segment by script: 'ar', 'en', 'mixed' or None."""
    ar = len(_ARABIC.findall(text))
    la = len(_LATIN.findall(text))
    if ar == 0 and la == 0:
        return None
    if ar and la:
        share = min(ar, la) / (ar + la)
        if share >= 0.05:
            return "mixed"
    return "ar" if ar >= la else "en"


def latin_terms(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9+/#.\-]*", text)


ARABIC_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
RTL_WORD_SHARE = 0.3


def text_direction(text: str) -> str:
    """'rtl' for an Arabic sentence, 'ltr' for an English one, judged per line.

    The browser's dir="auto" looks only at the first letter, so "Docker images
    بتتخزن في الـ registry" (an Arabic sentence that starts with English terms)
    would read left-to-right. In code-switched lectures English words are mostly
    terms inside Arabic sentences, so a line is RTL once 30% of its words are
    Arabic. Word order inside the line is still handled by the Unicode bidi algorithm.
    """
    words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
    if not words:
        return "ltr"
    arabic = sum(1 for w in words if ARABIC_SCRIPT.search(w))
    return "rtl" if arabic / len(words) >= RTL_WORD_SHARE else "ltr"
