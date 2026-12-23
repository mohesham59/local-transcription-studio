"""Editable technical vocabulary used to guide Whisper.

The vocabulary file is plain UTF-8 text, one term per line::

    [Kubernetes]
    Kubernetes
    Pod
    # comments are ignored

Whisper is guided in two ways:

* ``hotwords`` mode – a short sentence in the style of the expected speech
  (Egyptian Arabic with the English terms in Latin script), re-sent with
  every 30 s window so terms stay guided through a long lecture.
* ``prompt`` mode – the same sentence, for the first window only (later
  windows are conditioned on the previous transcript instead).

Whisper imitates the style of its prompt. A bare comma-separated English
term list was measured to push Arabic speech into Latin transliteration, so
the terms are always embedded in a sentence of the decoding language.

A prompt can only bias recognition; it cannot add words that were not spoken,
but on silence or noise Whisper occasionally echoes prompt words. The engine
uses VAD and hallucination checks to limit this.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

OPERATOR_SECTION = "Selector Operators"

# Each entry: "Term" or "Term = spoken form | spoken form". Spoken forms are how the term is
# usually heard and written in Arabic letters (without the article ال); the refinement step
# (refine/terms.py) uses them, Whisper's prompt uses only the terms.
DEFAULT_ENTRIES: dict[str, list[str]] = {
    "Kubernetes": [
        "Kubernetes = كوبرنيتس | كوبرنيتز | كوبرنيتيس | كبرنيتس | كبرنياتس | كوبرنتيس | كيوبرنيتس | كوبرناتيس",
        "kubectl = كيوب كتل | كوب كتل | كيوب كنترول",
        "Pod = بود | boot | bud", "Pods = بودز | بودس | boots | buds",
        "Node = نود", "Nodes = نودز | نودس",
        "Cluster = كلاستر | كلستر | كلوستر",
        "Deployment = ديبلويمنت | دبلويمنت | ديبلوي منت | دبلوي منت",
        "Service = سيرفس | سرفس | سيرفيس | سرفيس",
        "Namespace = نيم سبيس | نيمسبيس | نيم اسبيس",
        "ReplicaSet = ريبليكا سيت | ريبلكا سيت | ريبليكاسيت",
        "StatefulSet", "DaemonSet = ديمون سيت",
        "Ingress = انجريس | إنجرس",
        "ConfigMap = كونفيج ماب | كونفج ماب", "Secret = سيكريت", "Helm",
        "Kube-Proxy = كيوب بروكسي | كوب بروكسي | كيوبروكسي",
        "kubelet = كيوبليت | كوبليت | كيوب ليت",
        "Scheduler = سكيجولر | شيدولر | سكيدولر | سكجولر",
        "Control Plane = كنترول بلين", "Master Node = ماستر نود", "Worker Node = وركر نود",
        "API Server = اي بي اي سيرفر | ايه بي اي سيرفر",
        "etcd", "Load Balancer = لود بالانسر",
        "Labels = ليبلز | لابلز | ليبلس | لايبلز", "Label = ليبل | لابل | لايبل | لبل",
        "Selectors = سيليكتورز | سلكتورز | سيليكتورس | سلكتورس", "Selector = سيليكتور | سلكتور",
        "Manifest = مانيفست", "YAML = يامل",
        # Phase 13: labels & selectors lectures
        "Equality-Based Requirement = ايكواليتي بيسد ريكوايرمنت | اكواليتي بيسد ريكوايرمنت | ايكواليتي بيزد ريكوايرمنت",
        "Set-Based Requirement = سيت بيسد ريكوايرمنت | سيت بيزد ريكوايرمنت",
        "Environment = انفايرومنت | انفيرونمنت | انفايرمنت | انفيرومنت | انفايرونمنت | انفيرمنت",
        "Production = برودكشن | بروداكشن | برودوكشن",
        "Frontend = فرونت اند | فرونت إند | فرونتند | front end | front-end",
        "Backend = باك اند | باك إند | باكند | باك ايند | back end | back-end",
        "Resources = ريسورسز | ريسورسيز | ريسورسس | resourses",
        "Container = كونتينر | كنتينر | كونتاينر", "Containers = كونتينرز | كنتينرز | كونتاينرز",
    ],
    "Docker": [
        "Docker = دوكر | دوكير", "Container = كونتينر | كنتينر | كونتاينر",
        "Containers = كونتينرز | كنتينرز | كونتاينرز", "Image = ايميدج | ايمدج | إيميج",
        "Images = ايميدجز | ايمدجز", "Dockerfile = دوكر فايل", "Docker Compose", "Registry = ريجيستري | رجستري",
        "Volume = فوليوم",
    ],
    "Linux": ["Linux = لينكس", "Terminal = ترمينال", "Shell", "Bash", "Ubuntu = اوبونتو", "sudo",
              "Process = بروسيس", "Kernel = كيرنل", "systemd"],
    "Networking": ["Networking = نتوركينج", "Network = نتورك | نيتورك", "IP", "TCP", "UDP", "DNS", "HTTP",
                   "Port = بورت", "Router = راوتر", "Firewall = فايروول", "Subnet", "Gateway = جيتواي"],
    "Java": ["Java = جافا", "Spring Boot", "JVM", "Class", "Object", "Interface", "Exception", "Maven"],
    "Cloud Computing": ["Cloud = كلاود", "AWS", "Azure", "Virtual Machine", "Scaling = سكيلنج", "Microservices",
                        "DevOps = ديف اوبس", "CI/CD"],
    "Telecom": ["Telecom", "Charging", "Billing", "Mediation", "CDR", "OCS", "Diameter", "Subscriber",
                "Prepaid", "Postpaid", "5G", "LTE"],
    # Selector operators: written as IN / NOTIN / EXISTS only where they are named as operators
    # (refine/commands.py), never as a plain word, and not part of Whisper's prompt.
    OPERATOR_SECTION: ["IN = n", "NOTIN = not in | note in | note n | not n | نوت ان | نوت إن | نوتين | نوتن",
                       "EXISTS = exist | existence | اكزيستس | إكزيستس | اجزيستس"],
    "General IT": [
        "API", "REST", "Database = داتابيز | داتا بيز", "SQL",
        "Request = ريكوست | ركوست | ريكويست", "Response = ريسبونس",
        "Communication = كوميونيكيشن | كومينيكيشن | كمينيكيشن | كوميونكيشن | كومنيكيشن",
        "Server = سيرفر", "Client = كلاينت", "Application = ابليكيشن | أبليكيشن",
        "Event = ايفنت | إيفنت", "Command = كوماند | كومند", "Configuration = كونفيجريشن",
        "Authentication = اوثينتيكيشن | اوثنتكيشن", "Authorization = اوثورايزيشن | اوثرايزيشن",
        "Component = كومبوننت | كومبونانت", "Components = كومبوننتس | كومبونانتس",
    ],
}

# SHA-256 of vocabulary files exactly as earlier versions generated them (Phases 10-12). Such a
# file was never edited, so the current defaults are used instead; an edited file is kept as is.
GENERATED_FILES = {"528f93dd650b2114d4afa4618d1f914afb52a44e16dab72baa241281a681236e"}

# The term-only defaults of Phases 3-9: a file that still holds exactly these was generated, not
# edited, so it is upgraded to the entries above (an edited file is never replaced).
LEGACY_DEFAULTS: dict[str, list[str]] = {
    "Kubernetes": [
        "Kubernetes", "kubectl", "Pod", "Cluster", "Node", "Deployment", "Service", "Namespace",
        "ReplicaSet", "StatefulSet", "DaemonSet", "Ingress", "ConfigMap", "Secret", "Helm",
        "Control Plane", "etcd", "kubelet", "Load Balancer",
    ],
    "Docker": ["Docker", "Container", "Image", "Dockerfile", "Docker Compose", "Registry", "Volume"],
    "Linux": ["Linux", "Terminal", "Shell", "Bash", "Ubuntu", "sudo", "Process", "Kernel", "systemd"],
    "Cloud Computing": ["Cloud", "AWS", "Azure", "Virtual Machine", "Scaling", "Microservices", "DevOps", "CI/CD"],
    "Networking": ["Networking", "IP", "TCP", "UDP", "DNS", "HTTP", "Port", "Router", "Firewall", "Subnet", "Gateway"],
    "Java": ["Java", "Spring Boot", "JVM", "Class", "Object", "Interface", "Exception", "Maven", "API", "REST", "Database", "SQL"],
    "Telecom": ["Telecom", "Charging", "Billing", "Mediation", "CDR", "OCS", "Diameter", "Subscriber", "Prepaid", "Postpaid", "5G", "LTE"],
}


def _split_entry(line: str) -> tuple[str, list[str]]:
    term, _, spoken = line.partition("=")
    return term.strip(), [a.strip() for a in spoken.split("|") if a.strip()]


DEFAULT_VOCABULARY: dict[str, list[str]] = {
    cat: [_split_entry(e)[0] for e in entries] for cat, entries in DEFAULT_ENTRIES.items()
}
DEFAULT_ALIASES: dict[str, list[str]] = {
    t: a for entries in DEFAULT_ENTRIES.values() for t, a in map(_split_entry, entries) if a
}

ARABIC_STYLE_PROMPT = "المحاضرة دي عن {topics}، وهنشرح {terms} بالتفصيل."
ENGLISH_STYLE_PROMPT = "This lecture covers {topics}, including {terms}."

MAX_TERMS_IN_PROMPT = 12


@dataclass
class Vocabulary:
    sections: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_VOCABULARY.items()})
    aliases: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_ALIASES.items()})

    @property
    def terms(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for cat, items in self.sections.items():
            if cat == OPERATOR_SECTION:
                continue  # operators are words like "in": never a prompt term or a free-standing term
            for t in items:
                if t.lower() not in seen:
                    seen.add(t.lower())
                    out.append(t)
        return out

    @property
    def operators(self) -> dict[str, list[str]]:
        """Selector operators and their spoken forms ({"NOTIN": ["not in", "نوت ان"], ...})."""
        return {t: [t.lower()] + self.aliases.get(t, []) for t in self.sections.get(OPERATOR_SECTION, [])}

    # -- persistence -----------------------------------------------------
    @classmethod
    def parse(cls, text: str) -> "Vocabulary":
        sections: dict[str, list[str]] = {}
        aliases: dict[str, list[str]] = {}
        current = "General"
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                current = line[1:-1].strip() or "General"
                sections.setdefault(current, [])
                continue
            term, spoken = _split_entry(line)
            if not term:
                continue
            sections.setdefault(current, []).append(term)
            if spoken:
                aliases[term] = spoken
        sections = {k: v for k, v in sections.items() if v}
        if sections == LEGACY_DEFAULTS and not aliases:
            return cls()  # the untouched generated file of earlier versions: use today's defaults
        if hashlib.sha256(text.encode("utf-8")).hexdigest() in GENERATED_FILES:
            return cls()  # a file written by an earlier version and never edited: today's defaults
        return cls(sections, aliases)

    def dumps(self) -> str:
        parts = [
            "# Technical vocabulary for Local Transcription Studio.",
            "# One term per line, under a [Category]. Optionally add how the term is heard in Arabic",
            "# (without ال), separated by |, e.g.:   Kube-Proxy = كيوب بروكسي | كوب بروكسي",
            "# Whisper is guided by the terms; transcript refinement also uses the spoken forms.",
        ]
        for name, items in self.sections.items():
            parts.append(f"\n[{name}]")
            for t in items:
                spoken = self.aliases.get(t)
                parts.append(f"{t} = {' | '.join(spoken)}" if spoken else t)
        return "\n".join(parts) + "\n"

    def category_of(self, term: str) -> str | None:
        return next((cat for cat, items in self.sections.items() if term in items), None)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        if not path.exists():
            return cls()
        return cls.parse(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.dumps(), encoding="utf-8")

    # -- prompts ---------------------------------------------------------
    def style_prompt(self, language: str | None, max_terms: int = MAX_TERMS_IN_PROMPT) -> str:
        """A sentence in the expected speaking style with the terms embedded.

        A bare comma-separated English list makes Whisper answer in English /
        Latin script even for Arabic speech (measured), so the terms are
        wrapped in an Egyptian-Arabic sentence unless the language is English.
        """
        topics = [k for k in self.sections if k != OPERATOR_SECTION][:4]
        terms = [t for t in self.terms if t not in topics][:max_terms]
        if language == "en":
            return ENGLISH_STYLE_PROMPT.format(topics=", ".join(topics), terms=", ".join(terms))
        return ARABIC_STYLE_PROMPT.format(topics=" و ".join(topics), terms=" و ".join(terms))
