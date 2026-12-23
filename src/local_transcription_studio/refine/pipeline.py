"""Transcript refinement: raw Whisper segments -> timestamped, readable lecture paragraphs.

    raw segments ──► paragraphs (real timestamps) ──► terms step ──► [local LLM ─► fidelity guard]

* The raw transcript is never changed: the result is stored next to it as
  ``transcript_refined.json`` / ``.txt``; the user's edits of the refined text go
  to ``transcript_refined_edited.*``.
* The terms step needs nothing but the vocabulary and takes milliseconds.
* The LLM step is optional (Ollama on 127.0.0.1, a model the user installed);
  if Ollama is missing, stopped or fails, the paragraph keeps the terms-step text
  and refinement still completes.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from ..errors import StudioError
from ..system_info import available_memory_mb
from ..transcription.vocabulary import Vocabulary
from .guard import FidelityGuard
from .ollama import PREFERRED_MODELS, OllamaClient, OllamaError  # noqa: F401 (PREFERRED_MODELS: UI)
from .commands import CommandChange, mark_operators, normalize_commands
from .paragraphs import build_paragraphs, display_time
from .terms import FUNCTION_WORDS, TermLexicon
from .text import norm, tidy_punctuation, token_confidence, tokens

log = logging.getLogger(__name__)

REFINED = ("transcript_refined.txt", "transcript_refined.json")
REFINED_EDITED = ("transcript_refined_edited.txt", "transcript_refined_edited.json")
LLM_MEMORY_MARGIN_MB = 1200  # free memory needed on top of the model's size
TERMS, TERMS_LLM = "terms", "terms_llm"
ENGINES = {TERMS: "Technical terms only (instant)", TERMS_LLM: "Terms + local language model (Ollama, slow)"}


class RefinementError(StudioError):
    pass


@dataclass
class RefinedParagraph:
    start: float
    end: float
    raw: str                       # the paragraph exactly as recognised
    text: str                      # the refined paragraph
    needs_review: bool = False
    notes: list[str] = field(default_factory=list)
    term_changes: list[list[str]] = field(default_factory=list)  # [original, replacement]
    llm_accepted: list[list[str]] = field(default_factory=list)
    llm_rejected: list[list[str]] = field(default_factory=list)  # [raw, candidate, reason]
    llm_candidate: str = ""  # the model's full answer, kept for checking (never shown as the transcript)

    @property
    def timestamp(self) -> str:
        return display_time(self.start)


@dataclass
class RefinementResult:
    paragraphs: list[RefinedParagraph]
    engine: str
    llm_model: str | None = None
    llm_used: bool = False
    llm_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    active_categories: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    raw_words: int = 0  # spoken words in the raw transcript (every one is in the refined text)

    @property
    def refined_words(self) -> int:
        return sum(1 for p in self.paragraphs for t in tokens(p.text) if norm(t))

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "RefinementResult":
        paras = [RefinedParagraph(**p) for p in data.get("paragraphs", [])]
        return cls(**{**data, "paragraphs": paras})


def dropped_words(raw: str, refined: str, replaced: list[list[str]] | None = None) -> list[str]:
    """Spoken words of ``raw`` that ``refined`` simply leaves out (a pure deletion in a word
    alignment). Replacements (a misrecognised term → the term, several spoken pieces → one term)
    are not deletions; punctuation is ignored.

    ``replaced``: the recorded [original, replacement] changes. A word that the alignment shows
    as deleted is accounted for only if a recorded change took it and that change's replacement
    is really in the refined text ("dash dash labels equal" -> "--labels="). Each recorded word
    excuses one deletion, no more."""
    a = [t for t in tokens(raw) if norm(t)]
    b = [t for t in tokens(refined) if norm(t)]
    sm = SequenceMatcher(None, [norm(t) for t in a], [norm(t) for t in b], autojunk=False)
    lost = [w for op, i1, i2, _j1, _j2 in sm.get_opcodes() if op == "delete" for w in a[i1:i2]]
    # Arabic function words are never part of a term or a command: one that is gone was lost, even
    # when an alignment calls it part of a replacement ("على الليبولز" -> "Labels")
    have = Counter(norm(t) for t in b)
    for t in a:
        k = norm(t)
        if k in FUNCTION_WORDS:
            if have[k] > 0:
                have[k] -= 1
            elif t not in lost:
                lost.append(t)
    if lost and replaced:
        budget = Counter(norm(t) for o, r in replaced if r and r in refined for t in tokens(o) if norm(t))
        kept = []
        for w in lost:
            if budget[norm(w)] > 0:
                budget[norm(w)] -= 1
            else:
                kept.append(w)
        lost = kept
    return lost


def refine_segments(
    segments: list[dict],
    vocabulary: Vocabulary,
    *,
    engine: str = TERMS,
    llm: OllamaClient | None = None,
    llm_model: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: threading.Event | None = None,
) -> RefinementResult:
    if engine not in ENGINES:
        raise RefinementError(f"Unknown refinement engine: {engine}")
    paragraphs = build_paragraphs(segments)
    lexicon = TermLexicon(vocabulary)
    full = " ".join(s.get("text", "") for s in segments)
    active = lexicon.active_categories(full)
    result = RefinementResult([], engine, active_categories=sorted(active))
    seg_words = [norm(t) for s in segments for t in tokens(s.get("text", "")) if norm(t)]
    para_words = [norm(t) for p in paragraphs for t in tokens(p.text) if norm(t)]
    if para_words != seg_words:  # paragraphing must only group the segments, never lose text
        raise RefinementError("Building paragraphs changed the words of the transcript; nothing was refined.")
    result.raw_words = len(seg_words)
    term_list = [t for cat, items in vocabulary.sections.items() if cat in active for t in items]

    if engine == TERMS_LLM:
        llm, llm_model = _prepare_llm(llm, llm_model, result)
    guard = FidelityGuard(vocabulary.terms, vocabulary.aliases) if llm else None
    flagged = {"low_confidence", "needs_review", "repetition"}

    for i, p in enumerate(paragraphs):
        if cancel is not None and cancel.is_set():
            raise RefinementError("Refinement was cancelled; the raw transcript is unchanged.")
        raw = p.text
        kept: list[str] = []
        text, changes = apply_terms_and_commands(lexicon, vocabulary, raw, active, _neighbours(paragraphs, i),
                                                 unsure=_unsure_words(p.segments), kept=kept)
        text = tidy_punctuation(text)
        rp = RefinedParagraph(p.start, p.end, raw, text, term_changes=[[c.original, c.replacement] for c in changes])
        if kept:
            rp.needs_review = True
            rp.notes.append("left as recognised, because speech recognition was unsure and they only sound like "
                            "a term: " + ", ".join(kept[:6]))
        seg_flags = {f for s in p.segments for f in s.get("flags", ())}
        if seg_flags & flagged:
            rp.needs_review = True
            rp.notes.append("speech recognition was unsure here: " + ", ".join(sorted(seg_flags & flagged)))
        if llm and guard and not (seg_flags & {"low_confidence", "needs_review"}):
            try:
                candidate, secs = llm.correct(llm_model, text, term_list, cancel)
                result.llm_seconds += secs
                result.llm_used = True
                rp.llm_candidate = candidate
                kept, report = guard.apply(text, candidate)
                rp.text = kept
                rp.llm_accepted = [list(x) for x in report.accepted]
                rp.llm_rejected = [list(x) for x in report.rejected]
                if report.whole_rejected:
                    rp.notes.append("the language model's version was too different and was not used")
                if report.restored_words:
                    rp.notes.append(f"{report.restored_words} word(s) the language model dropped were kept")
                if report.needs_review:
                    rp.needs_review = True
            except OllamaError as exc:
                if cancel is not None and cancel.is_set():
                    raise RefinementError("Refinement was cancelled; the raw transcript is unchanged.") from exc
                msg = f"local language model unavailable ({exc.message}); continued with the terms step only"
                log.warning(msg)
                result.warnings.append(msg)
                llm = None
        lost = dropped_words(raw, rp.text, _command_changes(changes) if not rp.llm_accepted else None)
        if lost:  # never remove spoken content silently: keep the paragraph as recognised
            log.warning("refinement would drop %d word(s) at %s: %s; kept the raw paragraph",
                        len(lost), rp.timestamp, " ".join(lost))
            rp.text = tidy_punctuation(raw)
            rp.term_changes, rp.llm_accepted = [], []
            rp.needs_review = True
            rp.notes.append(f"refinement would have removed {len(lost)} spoken word(s) "
                            f"({' '.join(lost[:6])}); the paragraph is kept as recognised")
        result.paragraphs.append(rp)
        if progress:
            progress(i + 1, len(paragraphs))
    return result


def _neighbours(paragraphs, i: int) -> str:
    """The paragraph with two before and two after: the context in which operators are discussed."""
    return " ".join(p.text for p in paragraphs[max(0, i - 2):i + 3])


UNSURE_P = 0.5  # below this word probability, a term is not guessed from its sound alone


def _unsure_words(segments: list[dict]) -> frozenset[str]:
    out = set()
    for s in segments:
        probs = token_confidence(s)
        if probs:
            out.update(t for t, pr in zip(tokens(s.get("text", "")), probs) if pr < UNSURE_P)
    return frozenset(out)


def apply_terms_and_commands(lexicon: TermLexicon, vocabulary: Vocabulary, raw: str, active: set[str],
                             context: str, unsure: frozenset[str] = frozenset(),
                             kept: list[str] | None = None) -> tuple[str, list]:
    """Commands first (their exact syntax is then protected from the terms step), then terms,
    then selector operators named in speech."""
    text, cmd_changes, spans = normalize_commands(raw)
    protected: dict[str, str] = {}
    for k, (a, b) in enumerate(reversed(spans)):  # from the end, so earlier spans keep their offsets
        key = f"\ue000{len(spans) - 1 - k}\ue001"
        protected[key] = text[a:b]
        text = text[:a] + key + text[b:]
    text, term_changes = lexicon.apply(text, active, unsure, kept)
    for key, command in protected.items():
        text = text.replace(key, command)
    text, op_changes = mark_operators(text, context, vocabulary.operators)
    return text, [*cmd_changes, *term_changes, *op_changes]


def _command_changes(changes: list) -> list[list[str]]:
    """Command changes only: the one kind where several spoken words become one written word
    ("dash dash labels equal" -> "--labels="). Term changes must pass the strict word check."""
    return [[c.original, c.replacement] for c in changes if isinstance(c, CommandChange)]


def _prepare_llm(llm: OllamaClient | None, model: str | None, result: RefinementResult):
    llm = llm or OllamaClient()
    try:
        installed = {m.name: m for m in llm.models()}
    except OllamaError as exc:
        result.warnings.append(f"Ollama is not available ({exc.message}); only the terms step was applied.")
        return None, None
    model = model or llm.default_model()
    if not model or model not in installed:
        result.warnings.append(f"The Ollama model '{model or '-'}' is not installed; only the terms step was applied. "
                               "(Nothing is downloaded automatically.)")
        return None, None
    need = installed[model].size_bytes // 2**20 + LLM_MEMORY_MARGIN_MB
    free = available_memory_mb()
    if free and free < need:
        result.warnings.append(f"Not enough free memory for '{model}' (needs about {need} MB, {free} MB free); "
                               "only the terms step was applied.")
        return None, None
    result.llm_model = model
    return llm, model


# ---------------------------------------------------------------------- files


def _atomic(path: Path, content: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def editor_text(paragraphs: list[RefinedParagraph] | list[dict]) -> str:
    """``[0:23] paragraph`` blocks separated by blank lines: editable in the same editor."""
    from ..app.editor import _mark

    out = []
    for p in paragraphs:
        start, text = (p.start, p.text) if isinstance(p, RefinedParagraph) else (p["start"], p["text"])
        out.append(f"[{display_time(start)}] {_mark(text.strip())}")
    return "\n\n".join(out)


def lecture_text(paragraphs: list[RefinedParagraph] | list[dict], speaker: str) -> str:
    """The lecture export: ``<speaker>'s audio:`` then ``[0:23] "..."`` paragraphs."""
    speaker = (speaker or "Speaker").strip()
    blocks = [f"{speaker}'s audio:"]
    for p in paragraphs:
        start, text = (p.start, p.text) if isinstance(p, RefinedParagraph) else (p["start"], p["text"])
        text = " ".join(text.split())
        if text:
            blocks.append(f'[{display_time(start)}] "{text}"')
    return "\n\n".join(blocks) + "\n"


def save_refined(folder: Path, result: RefinementResult) -> Path:
    folder = Path(folder)
    _atomic(folder / REFINED[1], json.dumps(result.to_json(), ensure_ascii=False, indent=2))
    _atomic(folder / REFINED[0], lecture_text(result.paragraphs, "Speaker"))
    return folder / REFINED[1]


def load_refined(folder: Path) -> RefinementResult | None:
    path = Path(folder) / REFINED[1]
    if not path.exists():
        return None
    try:
        return RefinementResult.from_json(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, TypeError, KeyError) as exc:
        log.warning("unreadable refined transcript %s: %s", path, exc)
        return None


def refined_paragraphs(folder: Path) -> tuple[list[dict], str] | None:
    """What the Refined view shows and a refined export contains: the user's saved edit if there
    is one, else the generated refinement. None when the session was not refined yet."""
    folder = Path(folder)
    edited = folder / REFINED_EDITED[1]
    if edited.exists():
        return json.loads(edited.read_text(encoding="utf-8"))["paragraphs"], "edited"
    res = load_refined(folder)
    if res is None:
        return None
    return [{"start": p.start, "end": p.end, "text": p.text, "needs_review": p.needs_review} for p in res.paragraphs], \
        "generated"


def save_refined_edits(folder: Path, text: str) -> Path:
    """Save the user's edit of the refined text (the generated refinement and the raw transcript stay)."""
    from ..app.editor import parse_text

    folder = Path(folder)
    paras = [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in parse_text(text)]
    _atomic(folder / REFINED_EDITED[1], json.dumps(
        {"edited_at": datetime.now().isoformat(timespec="seconds"), "paragraphs": paras}, ensure_ascii=False, indent=2))
    _atomic(folder / REFINED_EDITED[0], lecture_text(paras, "Speaker"))
    return folder / REFINED_EDITED[1]


class EditsWouldBeReplaced(RefinementError):
    """The refined text was edited by the user; refining again needs their confirmation."""


def refine_session(folder: Path, vocabulary: Vocabulary, *, replace_edits: bool = False, **kw) -> RefinementResult:
    """Refine a session's current raw transcript (the user's raw edits included) and save it."""
    from ..app.editor import current_segments

    folder = Path(folder)
    if (folder / REFINED_EDITED[1]).exists() and not replace_edits:
        raise EditsWouldBeReplaced("You edited the refined transcript of this session. Refining again replaces "
                                   "those edits (the raw transcript is not affected). Confirm to continue.")
    segments = current_segments(folder)
    if not any(s.get("text", "").strip() for s in segments):
        raise RefinementError("This session has no transcript to refine yet.")
    result = refine_segments(segments, vocabulary, **kw)
    save_refined(folder, result)
    (folder / REFINED_EDITED[1]).unlink(missing_ok=True)  # replaced only by an explicit new refinement
    (folder / REFINED_EDITED[0]).unlink(missing_ok=True)
    return result
