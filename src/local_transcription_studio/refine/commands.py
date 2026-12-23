"""Refinement step 0: write spoken CLI commands in their exact syntax.

Examples (all seen in real lecture transcripts)::

    كيوب كتل جت بودز داش داش شو ليبلز     ->  kubectl get pods --show-labels
    kubectl apply-f bud yaml                ->  kubectl apply -f bud yaml
    kubectl getpods-show-labels             ->  kubectl get pods --show-labels
    dash dash show dash labels              ->  --show-labels
    dash dash labels equal                  ->  --labels=

Only what was said is written; nothing is added:

* A command starts only at a spoken ``kubectl``. Without it, words such as "label" or
  "pods" are left to the terms step. The one exception is a flag whose two dashes were
  spoken ("dash dash show labels"): that is unmistakably a flag.
* After ``kubectl``, words are taken one by one while each is a known command word
  (verb, resource, flag, spoken dash, "equal" after a flag). Free-form arguments in
  Latin script (``pod.yaml``, ``dolfined-1``, ``tier=backend``) are kept exactly as
  recognised, and later flags still belong to the command. The command ends at the
  first other word. Argument values are never guessed ("bud yaml" stays, "engineX"
  stays; they are not turned into pod.yaml or nginx).
* A flag gets its dashes only if a dash was spoken or written. A long flag name
  written with one dash ("-show-labels") gets the two that its syntax has.
* Every recognised word becomes (part of) one command word. No spoken word is
  removed, so the refinement word check still holds.

Selector operators (IN, NOTIN, EXISTS) are handled by :func:`mark_operators`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import norm

PUNCT = ".,،؛:!?؟\"'()[]{}"

# canonical word -> spoken / recognised forms (Latin compared in lower case, Arabic normalised)
VERBS = {
    "apply": ["apply", "abloy", "ابلاي", "أبلاي", "ابلي"],  # "Abloy-f": Whisper's "apply -f"
    "run": ["run", "رن", "ران"],
    "get": ["get", "جت", "جيت"],
    "label": ["label", "ليبل", "لابل", "لايبل"],
    "describe": ["describe", "ديسكرايب", "دسكرايب"],
    "delete": ["delete", "ديليت", "دليت"],
    "create": ["create", "كريت", "كرييت"],
    "edit": ["edit"],
    "logs": ["logs"],
    "exec": ["exec"],
}
# "bud"/"boots"/"poods": how Whisper writes an Arabic speaker's "pod(s)" right after kubectl <verb>
RESOURCES = {
    "pods": ["pods", "poods", "buds", "boots", "bods", "بودز", "بودس"], "pod": ["pod", "bud", "boot", "بود"],
    "po": ["po"],
    "nodes": ["nodes", "نودز"], "node": ["node", "نود"],
    "deployments": ["deployments"], "deployment": ["deployment", "ديبلويمنت", "دبلويمنت"],
    "services": ["services"], "service": ["service", "سيرفس", "سرفس"], "svc": ["svc"],
    "namespaces": ["namespaces"], "namespace": ["namespace"], "ns": ["ns"],
}
# long flags: name -> its spoken pieces (each a list of forms); a spoken dash may sit between pieces
LONG_FLAGS = {
    "show-labels": [["show", "شو"], ["labels", "ليبلز", "لابلز", "ليبلس"]],
    "show-label": [["show", "شو"], ["label", "ليبل", "لابل"]],  # said (and typed, then corrected) in the lab
    "selector": [["selector", "سيليكتور", "سلكتور", "سليكتور"]],
    # said (and typed, then corrected by kubectl's error) in the lectures: written as said, not corrected
    "selectors": [["selectors", "سيليكتورز", "سلكتورز"]],
    "overwrite": [["overwrite", "اوفررايت", "أوفررايت"]],
    "labels": [["labels", "ليبلز", "لابلز", "ليبلس"]],
    "image": [["image", "ايميدج", "ايمدج"]],
}
VALUE_FLAGS = {"labels", "selector", "image"}  # "--labels equal" -> "--labels="
SHORT_FLAGS = {"f": ["f", "اف", "إف"], "l": ["l", "ال", "إل"]}
DASH = ["dash", "داش", "دش"]
EQUAL = ["equal", "equals", "=", "ايكوال", "إيكوال"]
ANCHOR = [["kubectl"], ["cubectl"], ["qctl"], ["kube", "ctl"], ["cube", "ctl"], ["kube", "control"],
          ["cube", "control"], ["كيوب", "كتل"], ["كوب", "كتل"], ["كيوبكتل"], ["كيوب", "كنترول"]]


def _key(token: str) -> str:
    t = token.strip(PUNCT)
    return t.lower() if re.fullmatch(r"[A-Za-z0-9\-=.]+", t) else norm(t)


def _forms(d: dict[str, list[str]]) -> dict[str, str]:
    return {_key(f): k for k, forms in d.items() for f in forms}


_VERB, _RES, _SHORT = _forms(VERBS), _forms(RESOURCES), _forms(SHORT_FLAGS)
_DASH, _EQUAL = {_key(d) for d in DASH}, {_key(e) for e in EQUAL}
_ANCHORS = sorted(([_key(w) for w in a] for a in ANCHOR), key=len, reverse=True)
_LATIN_VERB = "|".join(sorted((f for f in _VERB if f.isascii()), key=len, reverse=True))
_LATIN_RES = "|".join(sorted((f for f in _RES if f.isascii()), key=len, reverse=True))
# glued tokens: getpods, getPoods, apply-f, getpods-show-labels
_GLUED = re.compile(rf"(?P<verb>{_LATIN_VERB})(?:-?(?P<res>{_LATIN_RES}))?(?P<flag>-{{1,2}}[a-z][a-z-]*)?", re.IGNORECASE)
MAX_ARGS = 3  # arguments in a row that a command may hold between two command words
ARGUMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._=,:/\"'!-]*")


@dataclass(frozen=True)
class CommandChange:
    original: str
    replacement: str


class _Words:
    """The text's words with their lookup keys; glued command words can be split in place."""

    def __init__(self, text: str) -> None:
        self.raw = text.split(" ")
        self.keys = [_key(t) for t in self.raw]
        self.source = list(range(len(self.raw)))  # index of the original word each piece came from

    def __len__(self) -> int:
        return len(self.raw)

    def explode(self, i: int) -> bool:
        """Split a glued verb[+resource][+flag] word ("getpods-show-labels") into its pieces."""
        t = self.raw[i].strip(PUNCT)
        m = _GLUED.fullmatch(t)
        if not m or not (m.group("res") or m.group("flag")):
            return False
        pieces = [p for p in (m.group("verb"), m.group("res"), m.group("flag")) if p]
        pieces[-1] += self.raw[i][len(self.raw[i].rstrip(PUNCT)):]
        self.raw[i:i + 1] = pieces
        self.keys[i:i + 1] = [_key(p) for p in pieces]
        self.source[i:i + 1] = [self.source[i]] * len(pieces)
        return True


def _anchor_at(w: _Words, i: int) -> int:
    for seq in _ANCHORS:
        if w.keys[i:i + len(seq)] == seq:
            return len(seq)
    return 0


def _long_flag_at(keys: list[str], i: int) -> tuple[str, int] | None:
    """A long flag name (without its leading dashes) starting at key i: (name, keys used)."""
    for name, pieces in sorted(LONG_FLAGS.items(), key=lambda kv: -len(kv[1])):
        j, ok = i, True
        for n, forms in enumerate(pieces):
            if n and j < len(keys) and keys[j] in _DASH | {"-"}:
                j += 1  # "show dash labels"
            if j < len(keys) and keys[j] in {_key(f) for f in forms}:
                j += 1
            else:
                ok = False
                break
        if ok:
            return name, j - i
    return None


def _dashes_at(w: _Words, i: int) -> tuple[int, int]:
    """Dashes spoken or written from word i: (number of dashes, words used)."""
    n = used = 0
    while i + used < len(w) and n < 2:
        t = w.raw[i + used].strip(PUNCT)
        if re.fullmatch(r"-{1,2}", t):
            n += len(t)
        elif w.keys[i + used] in _DASH:
            n += 1
        else:
            break
        used += 1
    return n, used


def _flag_at(w: _Words, i: int, standalone: bool = False) -> tuple[str, int] | None:
    """A flag starting at word i, written ("--show-labels", "-f") or spoken ("داش داش شو ليبلز")."""
    t = w.raw[i].strip(PUNCT)
    m = re.fullmatch(r"(-{1,2})([A-Za-z][A-Za-z\-]*)", t)
    if m:
        dashes, name = m.group(1), m.group(2).lower()
        inside = [p for p in name.split("-") if p]
        whole = _long_flag_at(inside + w.keys[i + 1:i + 3], 0)
        if whole and whole[1] >= len(inside):  # "--show labels", "-show-labels", "--overwrite"
            if standalone and len(dashes) < 2:
                return None
            return f"--{whole[0]}", 1 + whole[1] - len(inside)
        if standalone:
            return None
        if len(dashes) == 1 and name in _SHORT:
            return f"-{name}", 1
        if len(dashes) == 2:
            return f"--{name}", 1
        return None
    dashes, used = _dashes_at(w, i)
    if not dashes or i + used >= len(w):
        return None
    lf = _long_flag_at(w.keys, i + used)
    if lf and (dashes == 2 or not standalone):
        return f"--{lf[0]}", used + lf[1]
    if dashes == 1 and not standalone and w.keys[i + used] in _SHORT:
        return f"-{_SHORT[w.keys[i + used]]}", used + 1
    return None


def _with_value(w: _Words, flag: str, j: int) -> tuple[str, int]:
    """"--labels" followed by a spoken "equal" -> "--labels=" (the value itself stays as recognised)."""
    if flag[2:] in VALUE_FLAGS and j < len(w) and w.keys[j] in _EQUAL:
        return flag + "=", 1
    return flag, 0


def _command_word(w: _Words, i: int, state: str) -> tuple[str, int] | None:
    """The command word at word i. ``state``: "verb" (a verb is next), "resource" (just after
    the verb) or "args" (anything after that: only flags are recognised)."""
    if not w.raw[i].strip(PUNCT).startswith("-"):
        w.explode(i)
    flag = _flag_at(w, i)
    if flag:
        return flag
    if state == "verb" and w.keys[i] in _VERB:
        return _VERB[w.keys[i]], 1
    if state == "resource" and w.keys[i] in _RES:
        return _RES[w.keys[i]], 1
    return None


def _more_command(w: _Words, j: int) -> bool:
    """Is there a flag within the next few Latin arguments?"""
    for k in range(j, min(len(w), j + MAX_ARGS + 1)):
        if _flag_at(w, k):
            return True
        if not ARGUMENT.fullmatch(w.raw[k]):
            return False
    return False


def normalize_commands(text: str) -> tuple[str, list[CommandChange], list[tuple[int, int]]]:
    """Write the commands of ``text`` in exact syntax.

    Returns the new text, the changes, and the character spans of the written commands
    (so that later steps leave them alone)."""
    w = _Words(text)
    original = text.split(" ")
    out: list[str] = []
    changes: list[CommandChange] = []
    spans: list[tuple[int, int]] = []
    pos = i = 0
    while i < len(w):
        n = _anchor_at(w, i) if w.keys[i] else 0
        if n:
            words, j, state, args = ["kubectl"], i + n, "verb", 0
            while j < len(w) and w.raw[j]:
                if state == "value":  # the value of -f / -l (a file name, a selector): kept as recognised
                    if not ARGUMENT.fullmatch(w.raw[j]):
                        break
                    words.append(w.raw[j])
                    state, j = "args", j + 1
                    continue
                cw = _command_word(w, j, state)
                if cw is None:
                    if state != "verb" and args < MAX_ARGS and ARGUMENT.fullmatch(w.raw[j]) \
                            and _more_command(w, j + 1):
                        words.append(w.raw[j])  # a free-form argument: kept exactly as recognised
                        args += 1
                        state, j = "args", j + 1
                        continue
                    break
                word, used = cw
                args = 0
                if word.startswith("--"):
                    word, extra = _with_value(w, word, j + used)
                    used += extra
                    state = "args" if state != "verb" else state
                elif word.startswith("-"):
                    state = "value" if state != "verb" else state
                else:
                    state = "resource" if state == "verb" else "args"
                words.append(word)
                j += used
        else:
            flag = _flag_at(w, i, standalone=True) if w.raw[i] else None
            if not flag:
                out.append(w.raw[i])
                pos += len(w.raw[i]) + 1
                i += 1
                continue
            word, extra = _with_value(w, flag[0], i + flag[1])
            words, j = [word], i + flag[1] + extra
        while j < len(w) and w.source[j] == w.source[j - 1]:
            words.append(w.raw[j])  # the rest of a split word stays with it, as recognised
            j += 1
        first, last = w.raw[i], w.raw[j - 1]
        lead = first[:len(first) - len(first.lstrip(PUNCT))]
        trail = last[len(last.rstrip(PUNCT)):]
        command = lead + " ".join(words) + trail
        before = " ".join(original[w.source[i]:w.source[j - 1] + 1])
        if command != before:
            changes.append(CommandChange(before, command))
        start = pos + len(lead)
        spans.append((start, start + len(" ".join(words))))
        out.append(command)
        pos += len(command) + 1
        i = j
    return " ".join(out), changes, spans


# ---------------------------------------------------------------------- selector operators
OPERATORS = {"IN": ["in"], "NOTIN": ["notin", "not in", "نوت ان", "نوتين"], "EXISTS": ["exists", "اكزيستس"]}
# words that say "the operators of a selector" are being discussed
OPERATOR_CONTEXT = re.compile(r"operator|اوبريتور|أوبريتور|اوبيريتور|set[\s-]*based|selector|سيليكتور|سلكتور",
                              re.IGNORECASE)
_NAMING = re.compile(r"(?:اسمها|اسمه|اسمهم|كلمة|كلمه|الـ|ال|وال|والـ)\s?ـ?\s*$")


def mark_operators(text: str, context: str,
                   operators: dict[str, list[str]] | None = None) -> tuple[str, list[CommandChange]]:
    """Write IN / NOTIN / EXISTS where they are named as selector operators in speech.

    ``context`` is the surrounding text (the paragraph and its neighbours); without a
    mention of operators or selectors nothing changes. Within that context an operator is
    changed only if it is named ("حاجة اسمها in", "والـ notin") or listed next to another
    operator ("in و notin و exists"). Used inside a selector expression ("app in (...)") it
    keeps kubectl's own lower-case syntax. The everyday English "in" is otherwise never
    touched, and the Arabic "ان" is never taken for IN.
    """
    if not OPERATOR_CONTEXT.search(context):
        return text, []
    ops = OPERATORS if operators is None else operators  # the vocabulary's [Selector Operators]
    forms = sorted(((f, op) for op, fs in ops.items() for f in fs if f.strip()), key=lambda x: -len(x[0]))
    if not forms:
        return text, []
    lookup = {f.lower(): op for f, op in forms}
    alt = "|".join(r"[\s-]+".join(map(re.escape, f.split())) for f, _ in forms)  # "note-in" too
    op_re = re.compile(rf"(?<![\w-])(?:{alt})(?![\w-])", re.IGNORECASE)

    def canonical(s: str) -> str:
        return lookup[re.sub(r"[\s-]+", " ", s).lower()]

    found = list(op_re.finditer(text))
    changes: list[CommandChange] = []
    out, pos = [], 0
    for k, m in enumerate(found):
        op, word = canonical(m.group(0)), m.group(0)
        if word == op:
            continue
        if text[m.end():m.end() + 3].lstrip().startswith("("):
            continue  # an expression: "app in (" keeps kubectl syntax
        named = bool(_NAMING.search(text[max(0, m.start() - 12):m.start()]))
        listed = any(abs(o.start() - m.start()) <= 45 and canonical(o.group(0)) != op
                     for o in found[max(0, k - 2):k + 3] if o is not m)
        if not (named or listed):
            continue
        out.append(text[pos:m.start()] + op)
        pos = m.end()
        changes.append(CommandChange(word, op))
    out.append(text[pos:])
    return "".join(out), changes
