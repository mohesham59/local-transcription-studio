"""Fidelity guard: keep only the LLM changes that cannot have changed what was said.

The local language model returns a corrected paragraph. It is never trusted as a
whole: the candidate is aligned word by word with the raw text, and each
difference is judged on its own:

* same word (maybe new punctuation or a spelling of the same word): take the
  candidate's form, so punctuation and Arabic spelling fixes come through;
* a word replaced by another: accepted only if
  - it becomes a vocabulary term that sounds like what Whisper wrote
    ("السرفس" -> "الـ Service"), or
  - it is a misspelled English word becoming a vocabulary term ("Kubernets" -> "Kubernetes").
  Arabic words are only taken in the same spelling up to hamza / alef / ta marbuta /
  diacritics: a "corrected" Arabic word from the model was, in the Phase 10 measurements,
  usually a different word or MSA (see docs/REFINEMENT.md);
* words removed by the model: always restored (the model must not shorten);
* words added by the model: only punctuation and the written article "الـ";
  any other added word is dropped (it was not said).

A paragraph whose candidate is too different overall (``MIN_OVERALL``) is
rejected outright and the raw text is kept. Every rejected change is reported,
so the paragraph can be marked for manual review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .terms import PROTECTED
from .text import ARTICLE, is_arabic, is_article, is_latin, is_punctuation, norm, similarity, skeleton, tokens

MIN_OVERALL = 0.5        # word-level similarity below which the whole candidate is discarded
LATIN_FIX_MIN = 0.8
MAX_REPLACE_SPAN = 4     # a replacement of more raw words than this is never accepted


@dataclass
class GuardReport:
    accepted: list[tuple[str, str]] = field(default_factory=list)
    rejected: list[tuple[str, str, str]] = field(default_factory=list)  # raw, candidate, reason
    restored_words: int = 0   # raw words the model had dropped
    dropped_words: int = 0    # words the model had added
    whole_rejected: bool = False

    @property
    def needs_review(self) -> bool:
        return self.whole_rejected or bool(self.rejected)


class FidelityGuard:
    def __init__(self, terms: list[str], aliases: dict[str, list[str]] | None = None) -> None:
        self.terms = {t.lower(): t for t in terms}
        self.alias_of: dict[str, str] = {}
        for term, forms in (aliases or {}).items():
            for f in forms:
                self.alias_of[norm(f).replace(" ", "")] = term

    # ------------------------------------------------------------------ public
    def apply(self, raw: str, candidate: str) -> tuple[str, GuardReport]:
        report = GuardReport()
        a, b = tokens(raw), tokens(candidate)
        na, nb = [norm(t) for t in a], [norm(t) for t in b]
        sm = SequenceMatcher(None, na, nb, autojunk=False)
        if a and sm.ratio() < MIN_OVERALL and _content_ratio(na, nb) < MIN_OVERALL:
            report.whole_rejected = True
            report.rejected.append((raw, candidate, "too different from what was recognised"))
            return raw, report
        out: list[str] = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            ra, cb = a[i1:i2], b[j1:j2]
            if op == "equal":
                out.extend(cb)
            elif op == "delete":
                out.extend(ra)
                report.restored_words += len(ra)
                report.rejected.append((" ".join(ra), "", "the model dropped spoken words"))
            elif op == "insert":
                out.extend(self._inserted(cb, report))
            else:
                out.extend(self._replaced(ra, cb, report))
        return " ".join(out), report

    # ------------------------------------------------------------------ pieces
    def _inserted(self, cb: list[str], report: GuardReport) -> list[str]:
        kept = []
        for t in cb:
            if is_punctuation(t) or is_article(t):
                kept.append(t)
            else:
                report.dropped_words += 1
                report.rejected.append(("", t, "word not in the recognised speech"))
        return kept

    def _replaced(self, ra: list[str], cb: list[str], report: GuardReport) -> list[str]:
        # The candidate may write an article apart ("الـ Service" for "السرفس"): judge the words.
        core = [t for t in cb if not is_article(t) and not is_punctuation(t)]
        raw_text, cand_text = " ".join(ra), " ".join(cb)
        term = self.terms.get(" ".join(core).lower().strip(".,،؛:!?؟"))
        if term:
            placed = self._place_term(ra, term, cb)
            if placed is not None:
                kept_before, written, kept_after = placed
                report.accepted.append((raw_text, " ".join(kept_before + written + kept_after)))
                report.restored_words += len(kept_before) + len(kept_after)
                return kept_before + written + kept_after
        reason = self._why_not(ra, core)
        if reason is None:
            report.accepted.append((raw_text, cand_text))
            return cb
        # Partly acceptable: a 1:1 run where some pairs are fine (e.g. two separate spelling fixes)
        if len(ra) == len(core) and len(ra) > 1:
            merged = []
            for r, c in zip(ra, core):
                if self._why_not([r], [c]) is None:
                    report.accepted.append((r, c))
                    merged.append(c)
                else:
                    report.rejected.append((r, c, self._why_not([r], [c]) or ""))
                    merged.append(r)
            return merged
        report.rejected.append((raw_text, cand_text, reason))
        return ra

    def _place_term(self, ra: list[str], term: str, cb: list[str]):
        """The smallest run of raw words that is this term; the words around it are kept as they
        were (the model may not drop "وبعدين" while writing "Kube-Proxy")."""
        scored = []
        for size in range(1, len(ra) + 1):
            for s in range(0, len(ra) - size + 1):
                score = self._term_score(ra[s:s + size], term)
                if score:
                    scored.append((score, -size, s, s + size))
        if not scored:
            return None
        _, _, s, e = max(scored)  # best match; on a tie the shorter span
        first = ra[s]
        tail = re.search(r"[.,،؛:!?؟]+$", ra[e - 1])
        art = re.match(ARTICLE + r"(?=..)", first) if is_arabic(first) else None
        if art:
            written = [f"{art.group(0)}ـ", term]
        else:
            explicit = [t for t in cb if is_article(t)]
            written = ([explicit[0].rstrip("ـ") + "ـ"] if explicit else []) + [term]
        if tail:
            written[-1] += tail.group(0)
        return ra[:s], written, ra[e:]

    def _term_score(self, span: list[str], term: str) -> float:
        """0 if this run of raw words is not the term; higher is a surer match (2 = a listed form)."""
        raw = " ".join(span)
        if is_latin(raw):
            plain = re.sub(r"[^\w\s-]", "", raw).lower()
            if plain != term.lower() and plain in self.terms:
                return 0.0  # a correct term is never swapped for another ("Label" -> "Labels")
            sim = similarity(plain, term.lower())
            return 1 + sim if sim >= LATIN_FIX_MIN else 0.0
        if not all(is_arabic(t) for t in span) or any(norm(t) in PROTECTED for t in span):
            return 0.0
        key = norm(raw).replace(" ", "")
        if self.alias_of.get(key) == term or self.alias_of.get(_strip_article(key)) == term:
            return 2.0
        a, b = skeleton(raw), skeleton(term)
        sim = similarity(a, b) if a and b else 0.0
        return sim if sim >= 0.8 else 0.0

    def _why_not(self, ra: list[str], core: list[str]) -> str | None:
        """None if replacing ``ra`` by ``core`` is safe, else the reason it is not."""
        if not core:
            return "the model dropped spoken words"
        if len(ra) > MAX_REPLACE_SPAN:
            return "change too large to check"
        cand = " ".join(core)
        raw = " ".join(ra)
        # 1. a vocabulary term: only via _place_term (which keeps the words around it)
        term = self.terms.get(cand.lower().strip(".,،؛:!?؟"))
        if term:
            return f"'{term}' does not sound like what was recognised"
        # 2. Arabic words: only the same word (hamza, alef, ta marbuta, diacritics: already "equal"
        #    after normalisation). Measured in Phase 10: a "close" spelling from the model is usually
        #    another word (وليكن -> ولكن, عملت -> تعمل) or MSA (تانية -> ثانية), so none is accepted.
        if is_arabic(raw) and is_arabic(cand):
            if any(norm(t) in PROTECTED for t in ra):
                return "Egyptian wording is kept as spoken"
            return "a different word, not a spelling fix"
        # 3. a misspelled English word towards a vocabulary term ("Kubernets" -> "Kubernetes"),
        #    never one correct word for another ("Label" -> "Labels")
        if is_latin(raw) and is_latin(cand) and len(ra) == len(core) == 1:
            if (cand.lower().strip(".,") in self.terms and raw.lower().strip(".,") not in self.terms
                    and similarity(raw.lower(), cand.lower()) >= LATIN_FIX_MIN):
                return None
            return "a different English word"
        if is_latin(cand) and is_arabic(raw):
            return "English word that is not in the vocabulary"
        if is_arabic(cand) and is_latin(raw):
            return "English words are not translated"
        return "a different wording"


def _strip_article(word: str) -> str:
    for p in ("وبال", "فال", "وال", "بال", "كال", "ولل", "لل", "ال"):
        if word.startswith(p) and len(word) > len(p) + 1:
            return word[len(p):]
    return word


def _content_ratio(na: list[str], nb: list[str]) -> float:
    """Share of raw words the candidate kept (ignores added terms); a fallback for the overall check."""
    if not na:
        return 1.0
    sm = SequenceMatcher(None, na, nb, autojunk=False)
    kept = sum(i2 - i1 for op, i1, i2, _, _ in sm.get_opcodes() if op in ("equal", "replace"))
    return kept / len(na)
