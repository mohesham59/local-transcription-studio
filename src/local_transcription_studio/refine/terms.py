"""Step 1 of refinement: write recognisable technical terms in their English form.

Uses the spoken forms in the vocabulary (``Kube-Proxy = كيوب بروكسي | كوب بروكسي``)::

    الكيوب بروكسي مسؤول عن الكمينيكيشن بين البودز
    -> الـ Kube-Proxy مسؤول عن الـ Communication بين الـ Pods

Context is checked, not assumed: a term of a subject category (Kubernetes,
Docker, Java…) is only written in English when that subject is really present
in this transcript, i.e. at least ``MIN_EVIDENCE`` different terms of the
category occur in it (in English or in any spoken form). General IT words
(Request, Server…) are distinctive enough on their own. Only whole words are
matched, Arabic article forms are kept ("للبود" -> "للـ Pod"), and the
original word is recorded with every change.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ..transcription.vocabulary import OPERATOR_SECTION, Vocabulary
from .text import ARTICLE, arabic_share, norm, skeleton

ALWAYS_ON = {"General IT"}
MIN_EVIDENCE = 2  # different terms of a category that must occur before its spoken forms are trusted
MIN_SKELETON = 4  # a spelling not in the list is matched by sound only if it has this many consonants
# Everyday Egyptian words are never taken for a term, whatever they sound like
PROTECTED = {"دلوقتي", "عايز", "عايزين", "بيبدأ", "بنعمل", "هنعمل", "موجودة", "موجود", "بيبقى", "كده", "يعني",
             "مثلا", "تعالوا", "نشوف", "برضو", "بتاعها", "بتاعه", "بتاعنا", "حاجة", "حاجات", "اللي", "عشان",
             }
# Arabic function words: never part of a term's sound ("على الليبولز" is not "Labels"), and never
# removed by refinement (pipeline.dropped_words checks them)
FUNCTION_WORDS = {norm(w) for w in ("على", "في", "من", "عن", "مع", "الى", "إلى", "ان", "إن", "أن", "او", "أو", "لو",
                                    "دي", "ده", "دا", "هو", "هي", "هم", "انا", "احنا", "كل", "بس", "لما", "مش", "ما")}
PROTECTED |= FUNCTION_WORDS
_WORD = re.compile(r"[\u0621-\u064A\u0640]+")
_AR_BOUND_L = r"(?<!\w)"  # \w covers Arabic letters; Arabic punctuation (، ؛ ؟) is a boundary
_AR_BOUND_R = r"(?!\w)"


@dataclass(frozen=True)
class TermChange:
    original: str
    replacement: str
    term: str
    category: str


@dataclass
class _Entry:
    term: str
    category: str
    spoken: re.Pattern | None  # Arabic spoken forms, with an optional article
    latin: re.Pattern          # the term in Latin letters, any case / spacing / hyphen


def _spoken_pattern(forms: list[str]) -> re.Pattern | None:
    if not forms:
        return None
    alts = sorted((r"\s+".join(map(re.escape, f.split())) for f in forms), key=len, reverse=True)
    # the article may be attached ("السرفس") or written apart ("ال سرفس", "وال نود")
    return re.compile(_AR_BOUND_L + rf"(?:(?P<art>{ARTICLE})ـ?\s?)?(?P<form>{'|'.join(alts)})" + _AR_BOUND_R,
                      re.IGNORECASE)  # Latin spoken forms ("front end") in any case


def _latin_pattern(term: str) -> re.Pattern:
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", term) if p]
    return re.compile(r"(?<![\w-])" + r"[\s\-]?".join(parts) + r"(?![\w-])", re.IGNORECASE)


class TermLexicon:
    def __init__(self, vocabulary: Vocabulary) -> None:
        self.entries: list[_Entry] = []
        for category, terms in vocabulary.sections.items():
            if category == OPERATOR_SECTION:
                continue  # handled in context by commands.mark_operators
            for term in terms:
                self.entries.append(_Entry(term, category, _spoken_pattern(vocabulary.aliases.get(term, [])),
                                           _latin_pattern(term)))
        # longest terms first: "API Server" before "Server", "Kube-Proxy" before "Pod"
        self.entries.sort(key=lambda e: len(e.term), reverse=True)
        self.terms = {e.term.lower(): e.term for e in self.entries}

    def evidence(self, text: str) -> Counter:
        """Different terms of each category that occur in ``text``."""
        found: Counter = Counter()
        for e in self.entries:
            if e.latin.search(text) or (e.spoken and e.spoken.search(text)):
                found[e.category] += 1
        return found

    def active_categories(self, text: str) -> set[str]:
        ev = self.evidence(text)
        return {c for c, n in ev.items() if n >= MIN_EVIDENCE} | ALWAYS_ON

    def apply(self, text: str, active: set[str], unsure: frozenset[str] = frozenset(),
              kept: list[str] | None = None) -> tuple[str, list[TermChange]]:
        """``unsure``: words Whisper itself was unsure of. A listed spelling of a term is still
        written as the term (the dictionary says what it is), but a spelling that only sounds
        like a term is then left as recognised and reported in ``kept``."""
        changes: list[TermChange] = []
        arabic = arabic_share(text) >= 0.5
        for e in self.entries:
            if e.category not in active:
                continue
            if e.spoken is not None:
                def spoken(m: re.Match, e=e) -> str:
                    art = m.group("art")
                    new = f"{art}ـ {e.term}" if art else e.term
                    changes.append(TermChange(m.group(0), new, e.term, e.category))
                    return new
                text = e.spoken.sub(spoken, text)
            if arabic:  # in Arabic speech, an English term is written in its usual form ("kube proxy")
                def latin(m: re.Match, e=e) -> str:
                    if m.group(0) != e.term:
                        changes.append(TermChange(m.group(0), e.term, e.term, e.category))
                    return e.term
                text = _sub_outside(e.latin, latin, text, protect=[x.term for x in self.entries if x is not e])
        if arabic:
            text = self._by_sound(text, active, changes, unsure, kept)
        return text, changes

    def _by_sound(self, text: str, active: set[str], changes: list[TermChange],
                  unsure: frozenset[str] = frozenset(), kept: list[str] | None = None) -> str:
        """Arabic spellings missing from the list ("الكوبرنيتز") whose consonants are exactly those
        of a term. One or two words; short terms (Pod, Node) need a listed spoken form instead."""
        index: dict[str, _Entry] = {}
        for e in self.entries:
            sk = skeleton(e.term)
            if e.category in active and len(sk) >= MIN_SKELETON:
                index.setdefault(sk, e)
        if not index:
            return text
        words = list(_WORD.finditer(text))
        out, pos, i = [], 0, 0
        while i < len(words):
            hit = None
            for n in (2, 1):
                if i + n > len(words):
                    continue
                group = words[i:i + n]
                if n == 2 and text[group[0].end():group[1].start()].strip():
                    continue  # only words separated by spaces
                if any(norm(g.group(0)) in PROTECTED for g in group):
                    continue
                e = index.get(skeleton(" ".join(g.group(0) for g in group)))
                if e:
                    hit = (n, e)
                    break
            if not hit:
                i += 1
                continue
            n, e = hit
            first, last = words[i], words[i + n - 1]
            original = text[first.start():last.end()]
            if any(g.group(0) in unsure for g in words[i:i + n]):
                if kept is not None:
                    kept.append(original)  # sounds like the term, but recognition was unsure: no guess
                i += n
                continue
            art = re.match(ARTICLE + r"(?=..)", first.group(0))
            new = f"{art.group(0)}ـ {e.term}" if art else e.term
            out.append(text[pos:first.start()] + new)
            pos = last.end()
            changes.append(TermChange(original, new, e.term, e.category))
            i += n
        out.append(text[pos:])
        return "".join(out)


def _sub_outside(pattern: re.Pattern, fn, text: str, protect: list[str]) -> str:
    """Substitute, but not inside a longer term already written correctly ("API Server" keeps "Server")."""
    spans = []
    for t in protect:
        if len(t) > 3:
            spans += [m.span() for m in re.finditer(r"(?<![\w-])" + re.escape(t) + r"(?![\w-])", text)]

    def guarded(m: re.Match) -> str:
        if any(a <= m.start() and m.end() <= b and (b - a) > (m.end() - m.start()) for a, b in spans):
            return m.group(0)
        return fn(m)
    return pattern.sub(guarded, text)
