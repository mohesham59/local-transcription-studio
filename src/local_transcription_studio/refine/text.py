"""Small text tools shared by the refinement steps: tokens, normalisation, sound skeletons."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..pipeline.merger import norm_word

ARABIC_LETTER = re.compile(r"[\u0621-\u064A\u0660-\u0669\u066E-\u06D3\u06FA-\u06FF]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
# Arabic article forms written before a term: ال, وال, فال, بال, كال, لل, ولل, فلل, وبال
ARTICLE = r"(?:[وف]?(?:[بك]?ال|لل))"
ARTICLE_TOKEN = re.compile(r"^(?:[وف]?(?:[بك]?ال|لل))ـ?$")


def tokens(text: str) -> list[str]:
    return text.split()


def norm(token: str) -> str:
    return norm_word(token.replace("ـ", ""))


def is_latin(token: str) -> bool:
    return bool(LATIN_LETTER.search(token)) and not ARABIC_LETTER.search(token)


def is_arabic(token: str) -> bool:
    return bool(ARABIC_LETTER.search(token))


def is_punctuation(token: str) -> bool:
    return not norm(token)


def is_article(token: str) -> bool:
    """A written article on its own, as in "الـ Pod"."""
    return bool(ARTICLE_TOKEN.match(token.strip(".,،؛:!?؟\"'")))


def arabic_share(text: str) -> float:
    ar = len(ARABIC_LETTER.findall(text))
    la = len(LATIN_LETTER.findall(text))
    return ar / (ar + la) if ar + la else 0.0


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


# ---------------------------------------------------------------------- sound skeletons
# Consonants only: how a term sounds, comparable across Arabic and Latin spelling.
# Vowels, و/ي (mostly written vowels in transliteration), ا, ع, ه/h are dropped; close sounds share
# a class (p/b, v/f, j/g, sh/s, q/k, ث/س, ط/ت, ض/د, ظ/ز).
_AR = str.maketrans({
    "ب": "b", "پ": "b", "ت": "t", "ط": "t", "ث": "s", "ج": "g", "چ": "g", "ح": "", "خ": "k", "د": "d",
    "ض": "d", "ذ": "z", "ز": "z", "ظ": "z", "ر": "r", "س": "s", "ص": "s", "ش": "s", "ع": "", "غ": "g",
    "ف": "f", "ڤ": "f", "ق": "k", "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "", "ة": "", "و": "",
    "ي": "", "ى": "", "ا": "", "أ": "", "إ": "", "آ": "", "ء": "", "ئ": "", "ؤ": "",
})


def _latin_skeleton(word: str) -> str:
    w = word.lower()
    for a, b in (("sch", "s"), ("ch", "s"), ("sh", "s"), ("ph", "f"), ("th", "t"), ("ck", "k"), ("qu", "k"),
                 ("x", "ks"), ("tion", "sn"), ("sion", "sn")):
        w = w.replace(a, b)
    w = re.sub(r"c(?=[eiy])", "s", w)
    w = w.translate(str.maketrans({"c": "k", "q": "k", "v": "f", "p": "b", "j": "g", "w": "", "h": "", "y": ""}))
    w = re.sub(r"[aeiou\W\d_]", "", w)
    return w


def skeleton(text: str) -> str:
    """Consonant skeleton of a word or phrase, Arabic or Latin."""
    out = []
    for t in text.split():
        if is_latin(t):
            out.append(_latin_skeleton(t))
        else:
            core = re.sub(r"^" + ARTICLE + r"(?=..)", "", norm(t))  # the article is not part of the term
            out.append(core.translate(_AR))
    s = "".join(out)
    s = s.replace("z", "s")  # a plural s is often heard as z ("البودز" for Pods)
    return re.sub(r"(.)\1+", r"\1", s)  # doubled consonants count once


def sounds_like(spoken: str, term: str, threshold: float = 0.7) -> bool:
    a, b = skeleton(spoken), skeleton(term)
    if not a or not b:
        return False
    return similarity(a, b) >= threshold


_AR_LETTER = r"[\u0621-\u064A]"


def tidy_punctuation(text: str) -> str:
    """Arabic punctuation after Arabic words and the written article before English words.
    Changes no word: "ايه?" -> "ايه؟", "ده, و" -> "ده، و", "ال creation" -> "الـ creation"."""
    text = re.sub(rf"({_AR_LETTER})\s*\?", r"\1؟", text)
    text = re.sub(rf"({_AR_LETTER}),(?=\s*{_AR_LETTER})", r"\1،", text)
    text = re.sub(r"(?<!\S)([وف]?(?:[بك]?ال|لل))\s+(?=[A-Za-z])", r"\1ـ ", text)
    return re.sub(r"[ \t]{2,}", " ", text)


def token_confidence(segment: dict) -> list[float] | None:
    """Whisper's lowest word probability under each word of ``segment["text"]``.

    Whisper's word pieces do not always split where the text has spaces ("Selectors" can
    be two pieces), so they are matched by characters. None if they do not line up."""
    words = segment.get("words") or []
    toks = tokens(segment.get("text", ""))
    pieces = ["".join(str(w.get("word", "")).split()) for w in words]
    if not words or "".join(toks) != "".join(pieces):
        return None
    owner = [k for k, p in enumerate(pieces) for _ in p]
    out, pos = [], 0
    for t in toks:
        ks = set(owner[pos:pos + len(t)])
        pos += len(t)
        out.append(min(float(words[k].get("probability", 1.0)) for k in ks))
    return out
