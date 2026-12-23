"""Optional local language model (Ollama), restricted to this computer.

Only http://127.0.0.1 (or localhost / ::1) is accepted, proxies are bypassed,
and nothing is downloaded: the model must already be installed in Ollama
(``ollama pull`` is the user's own decision). The model's answer is never used
as such: it goes through :mod:`.guard`.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

from ..errors import StudioError

log = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:11434"
PREFERRED_MODELS = ("granite4.1:8b",)  # measured in Phase 10 (docs/REFINEMENT.md); others can be chosen
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

SYSTEM_PROMPT = """You correct speech-recognition output of a technical lecture in Egyptian Arabic with English technical terms.
Return the SAME text with only these fixes:
1. Write English technical terms in English letters with their usual spelling (Kubernetes, Pod, Node, Service, Kube-Proxy ...). Keep the Arabic article as "الـ" before them: "السرفس" -> "الـ Service".
2. Fix obvious misspellings of the same word.
3. Add punctuation (، . ؟) where sentences end.
Rules:
- Keep Egyptian Arabic exactly as spoken (دلوقتي، عايز، بيبدأ، هنعمل، كده، برضو). Never convert to Modern Standard Arabic.
- Never translate. Never summarize, shorten, explain, or add words. Keep every word, including repetitions.
- If unsure about a word, leave it unchanged.
Output only the corrected text, nothing else."""


class OllamaError(StudioError):
    pass


@dataclass(frozen=True)
class OllamaModel:
    name: str
    size_bytes: int
    parameters: str = ""


def _check_local(url: str) -> str:
    host = urlparse(url).hostname or ""
    if host not in LOCAL_HOSTS:
        raise OllamaError(f"Only a local Ollama (127.0.0.1) is allowed, not '{host}'.")
    return url.rstrip("/")


class OllamaClient:
    def __init__(self, url: str = DEFAULT_URL, timeout: float = 600.0) -> None:
        self.url = _check_local(url)
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy

    def _call(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise OllamaError(f"Ollama answered {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise OllamaError(f"Ollama is not reachable at {self.url} ({exc}). Is it running?") from exc

    def available(self) -> bool:
        try:
            self._call("/api/version", timeout=2)
            return True
        except OllamaError:
            return False

    def models(self) -> list[OllamaModel]:
        data = self._call("/api/tags", timeout=5)
        return [OllamaModel(m["name"], int(m.get("size", 0)), m.get("details", {}).get("parameter_size", ""))
                for m in data.get("models", [])]

    def default_model(self) -> str | None:
        names = [m.name for m in self.models()]
        for p in PREFERRED_MODELS:
            if p in names:
                return p
        return names[0] if names else None

    def correct(self, model: str, text: str, terms: list[str], cancel: threading.Event | None = None) -> tuple[str, float]:
        """The model's corrected version of ``text`` and the seconds it took."""
        if cancel is not None and cancel.is_set():
            raise OllamaError("cancelled")
        hint = ("Technical terms that may occur: " + ", ".join(terms[:60]) + "\n\n") if terms else ""
        t0 = time.monotonic()
        data = self._call("/api/generate", {
            "model": model, "system": SYSTEM_PROMPT, "prompt": hint + "Text:\n" + text, "stream": False,
            "keep_alive": "5m",
            "options": {"temperature": 0, "top_k": 1, "seed": 1, "num_ctx": 4096,
                        "num_predict": max(64, int(len(text.split()) * 4))},
        })
        out = (data.get("response") or "").strip()
        if out.lower().startswith("text:"):
            out = out[5:].strip()
        return out, time.monotonic() - t0

    def unload(self, model: str) -> None:
        """Free the model's memory now (instead of after keep_alive)."""
        try:
            self._call("/api/generate", {"model": model, "keep_alive": 0}, timeout=10)
        except OllamaError as exc:
            log.debug("unload failed: %s", exc)
