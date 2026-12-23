"""Transcription Engine (Faster-Whisper / CTranslate2). UI-independent.

* The model is loaded once and reused; it is reloaded only when the model,
  device, compute type or thread count change.
* Models are never downloaded here (``local_files_only``): transcription is
  fully offline.
* Always ``task="transcribe"``: Whisper is never asked to translate.
* Text is returned exactly as recognised (only surrounding whitespace is
  removed); nothing is summarised, rewritten or normalised to MSA.
* Long files are processed in blocks of a few minutes, cut at quiet points,
  so memory stays bounded and progress/cancel work.
"""

from __future__ import annotations

import gc
import logging
import math
import re
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from ..errors import (
    InsufficientMemoryError,
    ModelLoadError,
    SettingsError,
    TranscriptionCancelled,
)
from ..system_info import available_memory_mb, cuda_device_count, physical_cores, swap_free_mb
from .language import LanguageDecision, choose_language, script_language
from .models import CATALOGUE, ModelManager
from .result import TranscribedSegment, TranscriptionResult, WordTiming
from .settings import LanguageMode, TranscriptionSettings, VocabularyMode
from .vocabulary import Vocabulary

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
HOTWORD_TOKEN_BUDGET = 64  # keeps room in Whisper's 448-token context for the output
PREVIOUS_TEXT_CHARS = 200
RESCUE_LOGPROB = -1.0  # below this (with most words unsure) a window is decoded again without context
RESCUE_MIN_GAIN = 0.3  # the second decoding must be clearly more confident to replace the first
# Letters of scripts nobody speaks in an Arabic/English lecture (Cyrillic, Greek, Hebrew, CJK, Kana,
# Hangul, Devanagari, Thai, accented Latin). Seen in Phase 13: a 24 s window of a lecture came out as
# "éout Julie … jan't定 Filad West … wus 형ة … بикаة" where the speaker explained `notin`.
FOREIGN_SCRIPT = re.compile(r"[\u00C0-\u024F\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u0900-\u097F"
                            r"\u0E00-\u0E7F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")
FOREIGN_MAX_LOSS = 0.2  # a re-decoding without the foreign letters may be this much less confident

ModelFactory = Callable[[str, str, str, int], Any]

VOICED_DB = -45.0  # a 30 ms frame this loud (dBFS) carries sound, not silence
NO_SPEECH_KEEP_VOICED = 0.4  # doubted segment over this share of sounding frames: keep it, mark it

KNOWN_HALLUCINATIONS = [
    "ترجمة نانسي قنقر",
    "اشتركوا في القناة",
    "اشترك في القناة",
    "لا تنسوا الاشتراك في القناة",
    "شكرا للمشاهدة",
    "شكرا على المشاهدة",
    "thanks for watching",
    "thank you for watching",
    "subtitles by the amara.org community",
    "please subscribe",
]


def _default_factory(path: str, device: str, compute_type: str, cpu_threads: int):
    from faster_whisper import WhisperModel

    from ..privacy import disable_onnxruntime_telemetry

    disable_onnxruntime_telemetry()  # faster-whisper's VAD runs on ONNX Runtime
    return WhisperModel(path, device=device, compute_type=compute_type, cpu_threads=cpu_threads,
                        local_files_only=True)


def _normalize(text: str) -> str:
    """Lower-case, strip Arabic diacritics/tatweel, unify alef forms, drop punctuation."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = text.translate(str.maketrans("أإآ", "ااا"))
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class LoadedModelInfo:
    model: str
    device: str
    compute_type: str
    cpu_threads: int
    load_seconds: float


class TranscriptionEngine:
    def __init__(
        self,
        settings: TranscriptionSettings | None = None,
        vocabulary: Vocabulary | None = None,
        *,
        model_manager: ModelManager | None = None,
        model_factory: ModelFactory | None = None,
        check_memory: bool = True,
    ) -> None:
        self.settings = settings or TranscriptionSettings()
        self.vocabulary = vocabulary if vocabulary is not None else Vocabulary()
        self.models = model_manager or ModelManager()
        self._factory = model_factory or _default_factory
        self._check_memory = check_memory
        self._model = None
        self._loaded: LoadedModelInfo | None = None
        self._lock = threading.RLock()
        self.load_count = 0

    # ------------------------------------------------------------------ settings
    def update_settings(self, settings: TranscriptionSettings) -> None:
        """Apply new settings; the model is reloaded lazily only if needed."""
        with self._lock:
            self.settings = settings
            if self._loaded and self._wanted_key() != self._loaded_key():
                self.unload()

    def _wanted_key(self) -> tuple:
        device, compute = self.resolve_device()
        return (self.settings.model, device, compute, self._threads())

    def _loaded_key(self) -> tuple | None:
        li = self._loaded
        return (li.model, li.device, li.compute_type, li.cpu_threads) if li else None

    def _threads(self) -> int:
        return self.settings.cpu_threads or min(8, physical_cores())

    def resolve_device(self) -> tuple[str, str]:
        s = self.settings
        cuda = cuda_device_count() if s.device in ("auto", "cuda") else 0
        if s.device == "cuda" and cuda == 0:
            raise ModelLoadError(
                "CUDA was selected, but no usable NVIDIA GPU was found. Install the NVIDIA driver "
                "and the CUDA 12 libraries (pip install nvidia-cublas-cu12 nvidia-cudnn-cu12), "
                "or choose the CPU in settings."
            )
        device = "cuda" if (s.device == "cuda" or (s.device == "auto" and cuda > 0)) else "cpu"
        compute = s.compute_type
        if compute == "auto":
            compute = "int8_float16" if device == "cuda" else "int8"
        if device == "cpu" and compute in ("float16", "int8_float16"):
            raise SettingsError(f"Compute type '{compute}' needs a GPU. Use 'int8' (recommended) or 'float32' on the CPU.")
        return device, compute

    # ------------------------------------------------------------------ loading
    @property
    def loaded(self) -> LoadedModelInfo | None:
        return self._loaded

    def load(self) -> LoadedModelInfo:
        with self._lock:
            if self._model is not None and self._wanted_key() == self._loaded_key():
                return self._loaded  # type: ignore[return-value]
            self.unload()
            name = self.settings.model
            path = self.models.require(name)
            device, compute = self.resolve_device()
            threads = self._threads()
            if device == "cpu" and self._check_memory:
                self._memory_guard(name)
            t0 = time.monotonic()
            try:
                model = self._factory(str(path), device, compute, threads)
            except MemoryError as exc:
                raise InsufficientMemoryError(self._oom_message(name), detail=str(exc)) from exc
            except Exception as exc:  # CTranslate2 raises RuntimeError/ValueError
                msg = str(exc)
                low = msg.lower()
                if "out of memory" in low or "bad_alloc" in low:
                    raise InsufficientMemoryError(self._oom_message(name), detail=msg) from exc
                if device == "cuda" and any(k in low for k in ("cuda", "cublas", "cudnn", "libcu")):
                    if self.settings.device == "auto":
                        log.warning("CUDA load failed (%s); falling back to CPU", msg)
                        self.settings = self.settings.with_(device="cpu", compute_type="auto")
                        return self.load()
                    raise ModelLoadError(
                        "The GPU could not be used (CUDA libraries missing or incompatible). "
                        "Choose the CPU in settings, or install the NVIDIA driver and CUDA 12 libraries.",
                        detail=msg,
                    ) from exc
                if "compute type" in low or "compute_type" in low:
                    raise SettingsError(f"Compute type '{compute}' is not supported on this {device}.", detail=msg) from exc
                raise ModelLoadError(
                    f"The '{name}' model could not be loaded; its files may be damaged. "
                    f"Delete it and download it again (lts models delete {name}; lts models download {name}).",
                    detail=msg,
                ) from exc
            self._model = model
            self._loaded = LoadedModelInfo(name, device, compute, threads, time.monotonic() - t0)
            self.load_count += 1
            log.info("loaded %s on %s/%s (%d threads) in %.1fs", name, device, compute, threads,
                     self._loaded.load_seconds)
            return self._loaded

    def _memory_guard(self, name: str) -> None:
        need = CATALOGUE[name].ram_mb
        avail = available_memory_mb()
        if avail and avail + swap_free_mb() // 2 < need:
            raise InsufficientMemoryError(self._oom_message(name, avail))
        if avail and avail < need:
            log.warning("only %d MB RAM free for %s (needs ~%d MB); the system may swap", avail, name, need)

    @staticmethod
    def _oom_message(name: str, avail: int | None = None) -> str:
        need = CATALOGUE[name].ram_mb
        free = f" but only about {avail} MB is free" if avail else ""
        smaller = [m for m, info in CATALOGUE.items() if info.ram_mb < need and m != "tiny"][-2:]
        hint = f" or choose a smaller model ({' or '.join(repr(m) for m in reversed(smaller))})" if smaller else ""
        return (f"Not enough memory for the '{name}' model (needs about {need} MB{free}). "
                f"Close other applications{hint}.")

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                log.info("unloading model %s", self._loaded.model if self._loaded else "?")
            self._model = None
            self._loaded = None
            gc.collect()

    # ------------------------------------------------------------------ language
    def detect_language(self, audio: np.ndarray) -> LanguageDecision:
        self.load()
        segments = max(1, min(4, math.ceil(audio.size / SAMPLE_RATE / 30)))
        with self._lock:
            try:
                _, _, probs = self._model.detect_language(
                    audio, vad_filter=self.settings.vad, language_detection_segments=segments
                )
            except Exception as exc:  # e.g. no speech left after VAD
                log.debug("language detection failed: %s", exc)
                return LanguageDecision("ar", "no speech detected for language identification")
        return choose_language(probs, self.settings.arabic_bias, self.settings.auto_languages)

    def decide_language(self, audio: np.ndarray, override: str | LanguageMode | None = None) -> LanguageDecision:
        mode = LanguageMode(override) if override is not None else self.settings.language
        if mode is LanguageMode.AUTO:
            return self.detect_language(audio)
        return LanguageDecision(mode.value, f"{mode.value} selected in settings")

    # ------------------------------------------------------------------ prompts
    def _vocabulary_sentence(self, language: str) -> str | None:
        """Style sentence with as many terms as fit in the token budget."""
        if not self.vocabulary.terms:
            return None
        tok = getattr(self._model, "hf_tokenizer", None)
        for n in range(min(len(self.vocabulary.terms), 40), 0, -1):
            text = self.vocabulary.style_prompt(language, max_terms=n)
            if tok is None or len(tok.encode(" " + text, add_special_tokens=False).ids) <= HOTWORD_TOKEN_BUDGET:
                return text
        return None

    def _prompts(self, language: str, previous_text: str | None) -> tuple[str | None, str | None]:
        mode = self.settings.vocabulary
        sentence = self._vocabulary_sentence(language) if mode is not VocabularyMode.OFF else None
        hotwords = sentence if mode in (VocabularyMode.HOTWORDS, VocabularyMode.BOTH) else None
        prompt = None
        if previous_text and self.settings.condition_on_previous_text:
            prompt = previous_text[-PREVIOUS_TEXT_CHARS:]
        elif mode in (VocabularyMode.PROMPT, VocabularyMode.BOTH):
            prompt = sentence
        return prompt, hotwords

    # ------------------------------------------------------------------ transcription
    def transcribe(
        self,
        audio: np.ndarray | str | Path,
        *,
        language: str | LanguageMode | None = None,
        offset: float = 0.0,
        previous_text: str | None = None,
        on_segment: Callable[[TranscribedSegment], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> TranscriptionResult:
        """Transcribe an in-memory clip (e.g. a live chunk) or a short file."""
        samples = to_float32(audio)
        info = self.load()
        decision = self.decide_language(samples, language)
        t0 = time.monotonic()
        result = TranscriptionResult(
            language=decision.language, language_probability=decision.probability,
            language_reason=decision.reason, duration=samples.size / SAMPLE_RATE,
            model=info.model, device=info.device, compute_type=info.compute_type,
        )
        for seg in self._run(samples, decision.language, offset, previous_text, cancel):
            self._accept(result, seg, on_segment)
        result.processing_time = time.monotonic() - t0
        return result

    def _run(self, samples: np.ndarray, language: str, offset: float, previous_text: str | None,
             cancel: threading.Event | None) -> Iterator[TranscribedSegment]:
        s = self.settings
        prompt, hotwords = self._prompts(language, previous_text)
        with self._lock:
            segments, _info = self._model.transcribe(
                samples,
                language=language,
                task="transcribe",
                beam_size=s.beam_size,
                vad_filter=s.vad,
                vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 300},
                word_timestamps=s.word_timestamps,
                condition_on_previous_text=s.condition_on_previous_text,
                initial_prompt=prompt,
                hotwords=hotwords,
            )
            for seg in segments:  # lazy generator: decoding happens here
                if cancel is not None and cancel.is_set():
                    raise TranscriptionCancelled("Transcription was cancelled.")
                converted = self._resolve_no_speech(self._convert(seg, language, offset), samples, offset)
                if self._needs_rescue(converted):
                    yield from self._rescue(samples, converted, language, offset)
                else:
                    yield converted

    # ------------------------------------------------------------------ rescue of garbled windows
    @staticmethod
    def _needs_rescue(seg: TranscribedSegment) -> bool:
        """A window the model itself barely believes: very low average log-probability and most
        words below 30 %. Typical cause: the previous text or a high-temperature fallback led the
        decoder astray, producing words nobody said (seen in Phase 10 with large-v3-turbo)."""
        if seg.language in ("ar", "en") and FOREIGN_SCRIPT.search(seg.text) and seg.end - seg.start >= 1.0:
            return True  # letters of a script the speaker does not use: the decoder went astray
        if seg.avg_logprob >= RESCUE_LOGPROB or seg.end - seg.start < 1.5 or not seg.words:
            return False
        low = sum(1 for w in seg.words if w.probability < 0.3)
        return low / len(seg.words) >= 0.5

    def _rescue(self, samples: np.ndarray, bad: TranscribedSegment, language: str,
                offset: float) -> list[TranscribedSegment]:
        """Decode the same audio once more without context or hotwords; keep the version the model
        is clearly more confident in. Never mixes the two; the loser is only logged."""
        a = max(0, int((bad.start - offset) * SAMPLE_RATE))
        b = min(len(samples), int((bad.end - offset) * SAMPLE_RATE))
        try:
            segs, _ = self._model.transcribe(
                samples[a:b], language=language, task="transcribe", beam_size=self.settings.beam_size,
                temperature=0.0, vad_filter=self.settings.vad,
                vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 300},
                word_timestamps=self.settings.word_timestamps, condition_on_previous_text=False,
            )
            retry = [self._resolve_no_speech(self._convert(x, language, offset + a / SAMPLE_RATE), samples, offset)
                     for x in segs]
        except Exception as exc:  # the rescue is an extra; its failure must not lose the original
            log.warning("re-decoding %.1f-%.1fs failed: %s", bad.start, bad.end, exc)
            retry = []
        retry = [x for x in retry if x.text]

        def score(group: list[TranscribedSegment]) -> float:
            total = sum(max(0.01, x.end - x.start) for x in group)
            return sum(x.avg_logprob * max(0.01, x.end - x.start) for x in group) / total

        foreign = bool(FOREIGN_SCRIPT.search(bad.text))
        clean = retry and not any(FOREIGN_SCRIPT.search(x.text) for x in retry)
        if retry and (score(retry) >= bad.avg_logprob + RESCUE_MIN_GAIN
                      or (foreign and clean and score(retry) >= bad.avg_logprob - FOREIGN_MAX_LOSS)):
            log.info("re-decoded %.1f-%.1fs without context: logprob %.2f -> %.2f; replaced %r",
                     bad.start, bad.end, bad.avg_logprob, score(retry), bad.text[:80])
            return [replace(x, flags=tuple(dict.fromkeys(x.flags + ("re_decoded",)))) for x in retry]
        log.info("re-decoding %.1f-%.1fs did not help; kept and marked for review", bad.start, bad.end)
        extra = ("needs_review", "foreign_script") if foreign else ("needs_review",)
        return [replace(bad, flags=tuple(dict.fromkeys(bad.flags + extra)))]

    def _convert(self, seg, language: str, offset: float) -> TranscribedSegment:
        text = (seg.text or "").strip()
        words = tuple(
            WordTiming(round(float(w.start) + offset, 3), round(float(w.end) + offset, 3), w.word,
                       round(float(w.probability), 4))
            for w in (seg.words or [])
        )
        flags = self._flags(text, seg.avg_logprob, seg.no_speech_prob, seg.compression_ratio)
        return TranscribedSegment(
            start=round(float(seg.start) + offset, 3), end=round(float(seg.end) + offset, 3), text=text,
            language=language, script=script_language(text), avg_logprob=float(seg.avg_logprob),
            no_speech_prob=float(seg.no_speech_prob), compression_ratio=float(seg.compression_ratio),
            words=words, flags=flags,
        )

    def _flags(self, text: str, avg_logprob: float, no_speech: float, compression: float) -> tuple[str, ...]:
        flags: list[str] = []
        norm = _normalize(text)
        if avg_logprob < -1.0:
            flags.append("low_confidence")
        if compression > 2.4 or re.search(r"(\b\S+\b)(\s+\1\b){3,}", norm):
            flags.append("repetition")
        hallucinated = any(p in norm and len(norm) <= len(p) + 15 for p in map(_normalize, KNOWN_HALLUCINATIONS))
        terms = {t.lower() for t in self.vocabulary.terms}
        words = [w for w in re.split(r"[,،\s]+", text.lower()) if w]
        if len(words) >= 3 and all(w in terms for w in words) and "," in text:
            hallucinated = True  # the hotword list echoed back on silence
        if hallucinated:
            flags.append("possible_hallucination")
        elif no_speech > 0.6 and avg_logprob < -0.7:
            # The model doubts there is speech, but quiet or unclear real speech looks the same.
            # _run checks the audio: on (mostly) quiet audio this becomes possible_hallucination,
            # over speech-level sound it is kept and marked for review (Phase 12).
            flags.append("no_speech_suspected")
        return tuple(flags)

    @staticmethod
    def _frame_db(x: np.ndarray) -> np.ndarray:
        frame = int(0.03 * SAMPLE_RATE)
        n = x.size // frame
        if n <= 0:
            return np.zeros(0)
        y = x[:n * frame].astype(np.float64).reshape(n, frame)
        return 20 * np.log10(np.maximum(np.sqrt((y * y).mean(axis=1)), 1e-6))

    def _voiced_fraction(self, samples: np.ndarray, start: float, end: float) -> float:
        """Share of 30 ms frames of [start, end) with sound, relative to how loud this clip's speech
        is (quietly played speech counts as sound too); digital silence never does."""
        whole = self._frame_db(samples)
        if whole.size == 0:
            return 0.0
        level = min(VOICED_DB, float(np.percentile(whole, 90)) - 20.0)
        level = max(level, -70.0)
        a, b = max(0, int(start * SAMPLE_RATE)), min(samples.size, int(end * SAMPLE_RATE))
        db = self._frame_db(samples[a:b])
        return float((db > level).mean()) if db.size else 0.0

    def _resolve_no_speech(self, seg: TranscribedSegment, samples: np.ndarray, offset: float) -> TranscribedSegment:
        if "no_speech_suspected" not in seg.flags:
            return seg
        voiced = self._voiced_fraction(samples, seg.start - offset, seg.end - offset)
        rest = tuple(f for f in seg.flags if f != "no_speech_suspected")
        if voiced >= NO_SPEECH_KEEP_VOICED:
            log.info("kept a segment the model doubted (speech-level sound in %.0f%% of it): %r", voiced * 100, seg.text)
            return replace(seg, flags=tuple(dict.fromkeys(rest + ("needs_review",))))
        return replace(seg, flags=rest + ("possible_hallucination",))

    def _accept(self, result: TranscriptionResult, seg: TranscribedSegment,
                on_segment: Callable[[TranscribedSegment], None] | None) -> None:
        if not seg.text:
            return
        if self.settings.drop_hallucinations and "possible_hallucination" in seg.flags:
            result.dropped_segments.append(seg)
            log.debug("dropped suspected hallucination: %r", seg.text)
            return
        result.segments.append(seg)
        if on_segment:
            on_segment(seg)

    # ------------------------------------------------------------------ long files
    def transcribe_file(
        self,
        path: str | Path,
        *,
        language: str | LanguageMode | None = None,
        block_seconds: float = 600.0,
        on_segment: Callable[[TranscribedSegment], None] | None = None,
        progress: Callable[[float, float], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> TranscriptionResult:
        """Transcribe a recording of any length with bounded memory."""
        reader = AudioFileReader(path)
        info = self.load()
        t0 = time.monotonic()
        result = TranscriptionResult(duration=reader.duration, model=info.model, device=info.device,
                                     compute_type=info.compute_type)
        decision: LanguageDecision | None = None
        previous = ""
        for start_sample, block in iter_blocks(reader, int(block_seconds * SAMPLE_RATE)):
            if cancel is not None and cancel.is_set():
                raise TranscriptionCancelled("Transcription was cancelled.")
            if decision is None:  # decide once, then keep it for the whole recording
                decision = self.decide_language(block, language)
                result.language, result.language_probability = decision.language, decision.probability
                result.language_reason = decision.reason
            offset = start_sample / SAMPLE_RATE
            for seg in self._run(block, decision.language, offset, previous or None, cancel):
                self._accept(result, seg, on_segment)
            if result.segments:
                previous = " ".join(s.text for s in result.segments[-5:])
            if progress:
                progress(min(reader.duration, offset + block.size / SAMPLE_RATE), reader.duration)
        result.processing_time = time.monotonic() - t0
        return result


# ---------------------------------------------------------------------- audio helpers


def to_float32(audio: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        return AudioFileReader(audio).read_all()
    a = np.asarray(audio)
    if a.dtype == np.int16:
        return (a.astype(np.float32) / 32768.0).ravel()
    return a.astype(np.float32, copy=False).ravel()


class AudioFileReader:
    """Reads 16 kHz mono WAV lazily; other formats are decoded with PyAV."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Audio file not found: {self.path}")
        self._wav = None
        self._decoded: np.ndarray | None = None
        try:
            w = wave.open(str(self.path))
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SAMPLE_RATE, 1, 2):
                self._wav = w
            else:
                w.close()
        except (wave.Error, EOFError):
            pass
        if self._wav is None:
            self._decoded = decode_with_av(self.path, as_int16=True)  # 115 MB per hour instead of 230
        self._pos = 0

    @property
    def duration(self) -> float:
        n = self._wav.getnframes() if self._wav is not None else self._decoded.size
        return n / SAMPLE_RATE

    def read(self, n: int) -> np.ndarray:
        if self._wav is not None:
            raw = self._wav.readframes(n)
            return np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
        out = self._decoded[self._pos:self._pos + n]
        self._pos += out.size
        return out.astype(np.float32) / 32768.0

    def read_all(self) -> np.ndarray:
        return self.read(1 << 62)


MAX_CONSECUTIVE_BAD_PACKETS = 200  # about 5 s of AAC: beyond that the rest is not audio


def decode_with_av(path: str | Path, *, as_int16: bool = False) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono with PyAV (float32, or int16 to halve the memory).

    PyAV bundles its own FFmpeg libraries, so no system ``ffmpeg`` is needed.
    Used instead of ``faster_whisper.decode_audio``, which passes an argument
    that PyAV 15+ no longer accepts.
    """
    try:
        import av
    except ImportError as exc:  # broken install: recordings (WAV) still work without it
        raise ValueError(f"Cannot read {Path(path).name}: reading audio/video files other than the app's own "
                         "WAV recordings needs the 'av' package (pip install av), which is missing.") from exc

    try:
        container = av.open(str(path))
    except (av.error.FFmpegError, UnicodeDecodeError) as exc:
        raise ValueError(f"Cannot read audio from {Path(path).name}: it is not a supported audio or video "
                         f"file, or it is damaged ({exc}).") from exc
    chunks: list[np.ndarray] = []
    with container:
        if not container.streams.audio:
            raise ValueError(f"{Path(path).name} contains no audio track.")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        stream = container.streams.audio[0]
        bad_packets = consecutive_bad = 0
        try:
            for packet in container.demux(stream):
                try:
                    frames = packet.decode()
                    consecutive_bad = 0
                except av.error.FFmpegError:
                    # a damaged packet (common in .ts recordings, or a seek into the middle of one):
                    # skip it like a media player does, unless nothing decodes any more
                    bad_packets += 1
                    consecutive_bad += 1
                    if consecutive_bad > MAX_CONSECUTIVE_BAD_PACKETS:
                        break
                    continue
                for frame in frames:
                    for out in resampler.resample(frame):
                        chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        except av.error.FFmpegError as exc:  # the container itself is broken from here on
            if not chunks:
                raise ValueError(f"Cannot decode the audio in {Path(path).name}: {exc}") from exc
            log.warning("%s is damaged after %.0f s; using the audio before that point",
                        path, sum(c.size for c in chunks) / SAMPLE_RATE)
        if bad_packets:
            log.warning("%s: skipped %d damaged audio packet(s)", path, bad_packets)
    if not chunks:  # FFmpeg opened it, but nothing in it is audio it can decode
        raise ValueError(f"No audio could be decoded from {Path(path).name}: it is damaged or not an audio file.")
    pcm = np.concatenate(chunks)
    del chunks
    return pcm if as_int16 else pcm.astype(np.float32) / 32768.0


def find_quiet_cut(samples: np.ndarray, lo: int = 0, hi: int | None = None, target: int | None = None,
                   window_s: float = 0.5) -> int:
    """Index in ``samples[lo:hi]`` at the centre of the quietest ``window_s`` stretch.

    Among equally quiet stretches (several pauses) the one nearest ``target``
    (default: the end of the range) wins, so blocks stay close to their length.
    """
    hi = samples.size if hi is None else min(hi, samples.size)
    region = samples[lo:hi]
    frame = int(0.025 * SAMPLE_RATE)
    frames = region.size // frame
    k = max(1, int(window_s / 0.025))
    if frames < k + 1:
        return hi
    energy = (region[: frames * frame].reshape(frames, frame) ** 2).mean(axis=1)
    smoothed = np.convolve(energy, np.ones(k) / k, mode="valid")
    quiet = np.flatnonzero(smoothed <= smoothed.min() * 1.5 + 1e-9)
    centres = lo + (quiet + k // 2) * frame
    goal = hi if target is None else target
    return int(centres[np.argmin(np.abs(centres - goal))])


def iter_blocks(reader: AudioFileReader, block_samples: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (start_sample, block) pieces of ~block_samples, cut at quiet points."""
    carry = np.zeros(0, np.float32)
    position = 0  # absolute index of carry[0]
    lookahead = 30 * SAMPLE_RATE
    while True:
        need = block_samples + lookahead - carry.size
        fresh = reader.read(max(0, need))
        buf = np.concatenate([carry, fresh]) if carry.size else fresh
        if buf.size == 0:
            return
        if fresh.size < need or buf.size <= block_samples:  # end of file
            yield position, buf
            return
        lo = max(block_samples // 2, block_samples - lookahead)
        cut = find_quiet_cut(buf, lo, block_samples + lookahead, target=block_samples)
        yield position, buf[:cut]
        carry = buf[cut:]
        position += cut
