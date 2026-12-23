"""Engine tests with a fake Whisper model (no model files, no inference)."""

from __future__ import annotations

import json
import threading
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from local_transcription_studio.errors import (
    InsufficientMemoryError,
    ModelLoadError,
    ModelNotDownloadedError,
    SettingsError,
    TranscriptionCancelled,
)
from local_transcription_studio.transcription import engine as engine_mod
from local_transcription_studio.transcription.engine import (
    AudioFileReader,
    TranscriptionEngine,
    find_quiet_cut,
    iter_blocks,
)
from local_transcription_studio.transcription.language import choose_language, script_language
from local_transcription_studio.transcription.models import ModelManager, canonical_name, recommend_model
from local_transcription_studio.transcription.result import format_timestamp
from local_transcription_studio.transcription.settings import (
    LanguageMode,
    TranscriptionSettings,
    VocabularyMode,
    load_settings,
    save_settings,
)
from local_transcription_studio.transcription.vocabulary import Vocabulary

SR = 16_000


def seg(start, end, text, logprob=-0.2, no_speech=0.01, compression=1.2):
    return SimpleNamespace(start=start, end=end, text=text, avg_logprob=logprob, no_speech_prob=no_speech,
                           compression_ratio=compression, words=None)


@dataclass
class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=text.split())


@dataclass
class FakeWhisper:
    segments: list = field(default_factory=lambda: [seg(0.0, 2.0, " أهلا بيكم النهارده هنتكلم عن Kubernetes ")])
    probs: list = field(default_factory=lambda: [("ar", 0.9), ("en", 0.08)])
    calls: list = field(default_factory=list)
    hf_tokenizer: FakeTokenizer = field(default_factory=FakeTokenizer)

    def detect_language(self, audio, **kw):
        return self.probs[0][0], self.probs[0][1], self.probs

    def transcribe(self, audio, **kw):
        self.calls.append(dict(kw, n=len(audio)))

        def gen():
            yield from self.segments
        return gen(), SimpleNamespace(language=kw.get("language"))


@pytest.fixture
def model_dir(tmp_path):
    mm = ModelManager(tmp_path / "models")
    for name in ("tiny", "small"):
        p = mm.path(name)
        p.mkdir(parents=True)
        (p / "model.bin").write_bytes(b"x")
        (p / "config.json").write_text("{}")
    return mm


def make_engine(model_dir, fake=None, **settings):
    fake = fake or FakeWhisper()
    created = []

    def factory(path, device, compute, threads):
        created.append((path, device, compute, threads))
        return fake

    eng = TranscriptionEngine(TranscriptionSettings(**settings), Vocabulary(), model_manager=model_dir,
                              model_factory=factory, check_memory=False)
    return eng, fake, created


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    monkeypatch.setattr(engine_mod, "cuda_device_count", lambda: 0)


AUDIO = np.zeros(SR * 5, np.float32)


# ------------------------------------------------------------------ settings & models


def test_settings_defaults_and_validation():
    s = TranscriptionSettings()
    assert s.model == "small" and s.language is LanguageMode.AUTO and s.vocabulary is VocabularyMode.HOTWORDS
    assert TranscriptionSettings(model="large").model == "large-v3"
    assert TranscriptionSettings(model="turbo").model == "large-v3-turbo"
    with pytest.raises(SettingsError):
        TranscriptionSettings(model="gigantic")
    with pytest.raises(SettingsError):
        TranscriptionSettings(compute_type="int4")
    with pytest.raises(SettingsError):
        TranscriptionSettings(beam_size=0)
    with pytest.raises(ValueError):
        TranscriptionSettings(language="fr")


def test_settings_roundtrip(tmp_path):
    s = TranscriptionSettings(model="medium", language="ar", vocabulary="both", beam_size=3)
    save_settings(s, tmp_path / "t.json")
    assert load_settings(tmp_path / "t.json") == s
    (tmp_path / "bad.json").write_text("{nope")
    with pytest.raises(SettingsError):
        load_settings(tmp_path / "bad.json")


def test_all_required_models_supported():
    for name in ("tiny", "base", "small", "medium", "large", "large-v3-turbo"):
        canonical_name(name)


def test_recommendation():
    assert recommend_model(1800, 0) == "small"
    assert recommend_model(600, 0) == "base"
    assert recommend_model(1800, 1) == "large-v3-turbo"


def test_missing_model_is_not_downloaded_implicitly(model_dir):
    eng, _, created = make_engine(model_dir, model="medium")
    with pytest.raises(ModelNotDownloadedError, match="lts models download medium"):
        eng.load()
    assert created == []


# ------------------------------------------------------------------ loading


def test_model_loaded_once_and_reused(model_dir):
    eng, fake, created = make_engine(model_dir)
    for _ in range(3):
        eng.transcribe(AUDIO)
    assert len(created) == 1 and eng.load_count == 1
    assert created[0][1:3] == ("cpu", "int8")


def test_settings_change_reloads_only_when_needed(model_dir):
    eng, _, created = make_engine(model_dir)
    eng.load()
    eng.update_settings(eng.settings.with_(beam_size=2, language="ar"))  # no reload needed
    eng.load()
    assert len(created) == 1
    eng.update_settings(eng.settings.with_(model="tiny"))
    eng.load()
    assert len(created) == 2 and created[1][0].endswith("tiny")


def test_cuda_requested_without_gpu_is_clear_error(model_dir):
    eng, _, _ = make_engine(model_dir, device="cuda")
    with pytest.raises(ModelLoadError, match="no usable NVIDIA GPU"):
        eng.load()


def test_auto_uses_cuda_when_available(model_dir, monkeypatch):
    monkeypatch.setattr(engine_mod, "cuda_device_count", lambda: 1)
    eng, _, created = make_engine(model_dir)
    eng.load()
    assert created[0][1:3] == ("cuda", "int8_float16")


def test_cuda_failure_falls_back_to_cpu_in_auto(model_dir, monkeypatch):
    monkeypatch.setattr(engine_mod, "cuda_device_count", lambda: 1)
    calls = []

    def factory(path, device, compute, threads):
        calls.append(device)
        if device == "cuda":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return FakeWhisper()

    eng = TranscriptionEngine(TranscriptionSettings(), model_manager=model_dir, model_factory=factory,
                              check_memory=False)
    assert eng.load().device == "cpu"
    assert calls == ["cuda", "cpu"]


def test_float16_on_cpu_rejected(model_dir):
    eng, _, _ = make_engine(model_dir, device="cpu", compute_type="float16")
    with pytest.raises(SettingsError, match="needs a GPU"):
        eng.load()


@pytest.mark.parametrize("exc, kind, text", [
    (RuntimeError("CUDA failed: out of memory"), InsufficientMemoryError, "Not enough memory"),
    (MemoryError(), InsufficientMemoryError, "smaller model"),
    (RuntimeError("Unable to open file 'model.bin'"), ModelLoadError, "damaged"),
])
def test_load_errors_are_explained(model_dir, exc, kind, text):
    def factory(*a):
        raise exc

    eng = TranscriptionEngine(TranscriptionSettings(), model_manager=model_dir, model_factory=factory,
                              check_memory=False)
    with pytest.raises(kind, match=text):
        eng.load()


def test_memory_guard(model_dir, monkeypatch):
    monkeypatch.setattr(engine_mod, "available_memory_mb", lambda: 300)
    monkeypatch.setattr(engine_mod, "swap_free_mb", lambda: 0)
    eng = TranscriptionEngine(TranscriptionSettings(), model_manager=model_dir,
                              model_factory=lambda *a: FakeWhisper())
    with pytest.raises(InsufficientMemoryError, match="only about 300 MB"):
        eng.load()


# ------------------------------------------------------------------ language policy


@pytest.mark.parametrize("probs, allowed, expected", [
    ([("ar", 0.95), ("en", 0.03)], ("ar", "en"), "ar"),
    ([("en", 0.7), ("ar", 0.25)], ("ar", "en"), "ar"),  # mixed Egyptian lecture often looks partly English
    ([("en", 0.97), ("ar", 0.01)], ("ar", "en"), "en"),
    ([("fa", 0.4), ("ar", 0.3), ("en", 0.1)], ("ar", "en"), "ar"),
    ([("la", 0.52), ("en", 0.26), ("ar", 0.014)], ("ar", "en"), "en"),  # measured on robotic TTS
    ([("fr", 0.9), ("en", 0.05)], ("ar", "en"), "en"),  # restricted to the lecture languages
    ([("fr", 0.9), ("en", 0.05)], (), "fr"),  # any language when unrestricted
])
def test_choose_language(probs, allowed, expected):
    assert choose_language(probs, 0.15, allowed).language == expected


def test_auto_mode_detects_and_never_translates(model_dir):
    eng, fake, _ = make_engine(model_dir)
    fake.probs = [("en", 0.6), ("ar", 0.35)]
    res = eng.transcribe(AUDIO)
    assert res.language == "ar" and "Arabic likely" in res.language_reason
    assert fake.calls[-1]["language"] == "ar"
    assert fake.calls[-1]["task"] == "transcribe"


def test_explicit_modes_skip_detection(model_dir):
    eng, fake, _ = make_engine(model_dir, language="en")
    fake.probs = []  # detection would crash if called
    assert eng.transcribe(AUDIO).language == "en"
    assert eng.transcribe(AUDIO, language="ar").language == "ar"


def test_script_language():
    assert script_language("أهلا بيكم") == "ar"
    assert script_language("Hello there") == "en"
    assert script_language("هنعمل deploy للـ Pod جوه الـ Cluster") == "mixed"
    assert script_language("123 ...") is None


# ------------------------------------------------------------------ output


def test_segments_structured_and_text_preserved(model_dir):
    eng, fake, _ = make_engine(model_dir)
    fake.segments = [seg(0.0, 2.5, "  أهلا بيكم، النهارده هنتكلم عن Docker  ", logprob=-0.3),
                     seg(2.5, 4.0, "Let's open the Terminal.", logprob=-0.1)]
    res = eng.transcribe(AUDIO, offset=100.0)
    a, b = res.segments
    assert (a.start, a.end) == (100.0, 102.5)
    assert a.text == "أهلا بيكم، النهارده هنتكلم عن Docker"  # untouched except outer spaces
    assert a.script == "mixed" and b.script == "en" and a.language == "ar"
    assert 0.7 < a.confidence < 0.8
    d = json.loads(json.dumps(res.to_dict(), ensure_ascii=False))
    assert d["segments"][0]["text"] == a.text and d["segments"][0]["start"] == 100.0
    assert "confidence" in d["segments"][0] and "no_speech_prob" in d["segments"][0]


@pytest.mark.parametrize("text, kw", [
    ("ترجمة نانسي قنقر", {}),
    ("اشتركوا في القناة", {}),
    ("Thanks for watching!", {}),
    ("Kubernetes, Docker, Linux, Pod", {}),  # hotword list echoed back
    ("كلام", {"no_speech": 0.9, "logprob": -1.2}),
])
def test_hallucinations_removed_but_kept_for_review(model_dir, text, kw):
    eng, fake, _ = make_engine(model_dir)
    fake.segments = [seg(0, 1, text, **kw), seg(1, 2, "ده الكلام الحقيقي")]
    res = eng.transcribe(AUDIO)
    assert [s.text for s in res.segments] == ["ده الكلام الحقيقي"]
    assert res.dropped_segments[0].text == text


def test_real_sentence_mentioning_subscribe_is_kept(model_dir):
    eng, fake, _ = make_engine(model_dir)
    fake.segments = [seg(0, 5, "لو عايز تعمل subscribe للـ topic في Kafka لازم تعمل consumer group الأول")]
    assert len(eng.transcribe(AUDIO).segments) == 1


def test_low_confidence_and_repetition_flagged_not_dropped(model_dir):
    eng, fake, _ = make_engine(model_dir)
    fake.segments = [seg(0, 1, "ممكن", logprob=-1.4), seg(1, 2, "yes yes yes yes yes", compression=3.0)]
    res = eng.transcribe(AUDIO)
    assert res.segments[0].flags == ("low_confidence",)
    assert "repetition" in res.segments[1].flags


def test_cancel(model_dir):
    eng, fake, _ = make_engine(model_dir)
    fake.segments = [seg(i, i + 1, f"جملة {i}") for i in range(5)]
    stop = threading.Event()
    stop.set()
    with pytest.raises(TranscriptionCancelled):
        eng.transcribe(AUDIO, cancel=stop)


def test_on_segment_streaming(model_dir):
    eng, fake, _ = make_engine(model_dir)
    fake.segments = [seg(i, i + 1, f"جملة {i}") for i in range(3)]
    got = []
    eng.transcribe(AUDIO, on_segment=got.append)
    assert [s.text for s in got] == ["جملة 0", "جملة 1", "جملة 2"]


# ------------------------------------------------------------------ vocabulary


def test_vocabulary_defaults_cover_required_domains():
    v = Vocabulary()
    for domain in ("Kubernetes", "Docker", "Linux", "Cloud Computing", "Networking", "Java", "Telecom"):
        assert domain in v.sections
    for term in ("Kubernetes", "Pod", "Namespace", "API", "Database", "Charging", "Billing", "Mediation"):
        assert term in v.terms


def test_vocabulary_file_roundtrip_and_editing(tmp_path):
    v = Vocabulary.parse("# mine\n[Kafka]\nKafka\nTopic\n\n[Telecom]\nCharging\n")
    assert v.sections == {"Kafka": ["Kafka", "Topic"], "Telecom": ["Charging"]}
    v.save(tmp_path / "v.txt")
    assert Vocabulary.load(tmp_path / "v.txt").sections == v.sections
    assert Vocabulary.load(tmp_path / "missing.txt").terms == Vocabulary().terms


def test_hotwords_are_a_sentence_in_the_decoding_language(model_dir):
    eng, fake, _ = make_engine(model_dir)
    eng.transcribe(AUDIO, language="ar")
    hot = fake.calls[-1]["hotwords"]
    assert hot.startswith("المحاضرة دي عن") and "kubectl" in hot and "Pod" in hot  # terms stay in Latin
    assert len(hot.split()) <= engine_mod.HOTWORD_TOKEN_BUDGET
    assert fake.calls[-1]["initial_prompt"] is None
    eng.transcribe(AUDIO, language="en")
    assert fake.calls[-1]["hotwords"].startswith("This lecture covers")


def test_vocabulary_modes(model_dir):
    eng, fake, _ = make_engine(model_dir, vocabulary="prompt")
    eng.transcribe(AUDIO, language="ar")
    assert fake.calls[-1]["hotwords"] is None
    assert "Kubernetes" in fake.calls[-1]["initial_prompt"] and "المحاضرة" in fake.calls[-1]["initial_prompt"]
    eng.update_settings(eng.settings.with_(vocabulary="off"))
    eng.transcribe(AUDIO)
    assert fake.calls[-1]["hotwords"] is None and fake.calls[-1]["initial_prompt"] is None


def test_previous_text_used_as_prompt(model_dir):
    eng, fake, _ = make_engine(model_dir)
    eng.transcribe(AUDIO, previous_text="x" * 500 + "آخر جملة")
    p = fake.calls[-1]["initial_prompt"]
    assert p.endswith("آخر جملة") and len(p) == engine_mod.PREVIOUS_TEXT_CHARS


# ------------------------------------------------------------------ long files


def write_wav(path: Path, samples: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((samples * 32767).astype("<i2").tobytes())
    return path


def speechlike(seconds: float, gaps_every: float = 7.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * 220 * t)
    x[(t % gaps_every) > gaps_every - 0.8] = 0.0  # pauses
    return x.astype(np.float32)


def test_find_quiet_cut_lands_in_pause():
    x = speechlike(40)
    cut = find_quiet_cut(x, 10 * SR)
    assert cut > 30 * SR  # latest pause preferred
    assert x[cut - 800:cut + 800].std() < 0.05


def test_iter_blocks_covers_file_exactly(tmp_path):
    x = speechlike(95)
    reader = AudioFileReader(write_wav(tmp_path / "a.wav", x))
    blocks = list(iter_blocks(reader, 20 * SR))
    assert len(blocks) > 3
    starts = [s for s, _ in blocks]
    assert starts[0] == 0
    for (s, b), (s2, _) in zip(blocks, blocks[1:]):
        assert s + b.size == s2  # contiguous, no overlap, no gap
    assert sum(b.size for _, b in blocks) == x.size


def test_transcribe_file_offsets_language_lock_and_progress(model_dir, tmp_path):
    eng, fake, _ = make_engine(model_dir)
    fake.segments = [seg(1.0, 3.0, "جملة")]
    path = write_wav(tmp_path / "lecture.wav", speechlike(95))
    prog = []
    res = eng.transcribe_file(path, block_seconds=20, progress=lambda d, t: prog.append(d))
    assert len(fake.calls) == len(res.segments) > 3
    starts = [s.start for s in res.segments]
    assert starts == sorted(starts) and starts[0] == 1.0 and starts[-1] > 60
    assert {c["language"] for c in fake.calls} == {"ar"}
    assert prog[-1] == pytest.approx(95.0)
    assert fake.calls[1]["initial_prompt"] == "جملة"  # context carried across blocks
    assert res.duration == pytest.approx(95.0)


def test_missing_file(model_dir):
    eng, _, _ = make_engine(model_dir)
    with pytest.raises(FileNotFoundError):
        eng.transcribe_file("/nonexistent/lecture.wav")


def test_format_timestamp():
    assert format_timestamp(3725.4) == "01:02:05"


# ---------------------------------------------------------------------- rescue of garbled windows (Phase 10)


def wseg(start, end, text, logprob, word_probs):
    words = [SimpleNamespace(start=start + i * 0.1, end=start + i * 0.1 + 0.1, word=w, probability=p)
             for i, (w, p) in enumerate(zip(text.split(), word_probs))]
    return SimpleNamespace(start=start, end=end, text=text, avg_logprob=logprob, no_speech_prob=0.0,
                           compression_ratio=1.5, words=words)


class TwoPassWhisper(FakeWhisper):
    """First pass returns a garbled window; a pass without context returns `second`."""

    def __init__(self, first, second):
        super().__init__(segments=first)
        self.second = second

    def transcribe(self, audio, **kw):
        self.calls.append(dict(kw, n=len(audio)))
        out = self.second if kw.get("condition_on_previous_text") is False and len(self.calls) > 1 else self.segments

        def gen():
            yield from out
        return gen(), SimpleNamespace(language=kw.get("language"))


GARBLED = "thereof a unplugged Bald say it's called Mad abre"


def test_garbled_window_is_decoded_again_and_replaced(model_dir):
    good = "ده معناه ان انا ببدأ اقسم البود"
    fake = TwoPassWhisper([wseg(0.0, 2.0, "طب احنا", -0.2, [0.9, 0.9]),
                           wseg(2.0, 8.0, GARBLED, -2.85, [0.1] * 9)],
                          [wseg(0.0, 6.0, good, -0.3, [0.8] * 6)])
    eng, _, _ = make_engine(model_dir, fake, language="ar")
    res = eng.transcribe(np.zeros(8 * SR, np.float32), language="ar", previous_text="قبل كده")
    assert [s.text for s in res.segments] == ["طب احنا", good]
    assert res.segments[1].start == 2.0 and "re_decoded" in res.segments[1].flags  # times of the window kept
    retry = fake.calls[-1]
    assert retry["condition_on_previous_text"] is False and retry.get("initial_prompt") is None
    assert retry["n"] == 6 * SR  # only the bad window is decoded again


def test_rescue_that_does_not_help_keeps_the_original_marked_for_review(model_dir):
    fake = TwoPassWhisper([wseg(0.0, 6.0, GARBLED, -2.85, [0.1] * 9)],
                          [wseg(0.0, 6.0, "something else", -2.7, [0.1, 0.1])])
    eng, _, _ = make_engine(model_dir, fake, language="ar")
    res = eng.transcribe(np.zeros(6 * SR, np.float32), language="ar")
    assert [s.text for s in res.segments] == [GARBLED]  # never silently swapped for a guess
    assert "needs_review" in res.segments[0].flags


def test_confident_segments_are_not_decoded_twice(model_dir):
    fake = TwoPassWhisper([wseg(0.0, 4.0, "احنا في الفيديو ده", -0.4, [0.9, 0.2, 0.9, 0.9])], [])
    eng, _, _ = make_engine(model_dir, fake, language="ar")
    eng.transcribe(np.zeros(4 * SR, np.float32), language="ar")
    assert len(fake.calls) == 1


FOREIGN = "اب هو ده éout Julie كده wus 형ة اعزك بикаة"  # Phase 13: a real garbled window (Part 2, 2:33)


def test_foreign_script_window_is_decoded_again_even_if_confident(model_dir):
    good = "طب تعالوا نشوف معنى كلمة note in"
    # the model was fairly sure of its garble, so the Phase 10 check alone would not catch it
    fake = TwoPassWhisper([wseg(0.0, 6.0, FOREIGN, -0.6, [0.6] * 9)], [wseg(0.0, 6.0, good, -0.7, [0.7] * 7)])
    eng, _, _ = make_engine(model_dir, fake, language="ar")
    res = eng.transcribe(np.zeros(6 * SR, np.float32), language="ar", previous_text="قبل كده")
    assert [s.text for s in res.segments] == [good]   # slightly less confident, but in the right scripts
    assert "re_decoded" in res.segments[0].flags


def test_foreign_script_kept_and_flagged_when_retry_is_no_better(model_dir):
    fake = TwoPassWhisper([wseg(0.0, 6.0, FOREIGN, -0.6, [0.6] * 9)],
                          [wseg(0.0, 6.0, "ثاني 定 محاولة", -0.7, [0.6] * 3)])
    eng, _, _ = make_engine(model_dir, fake, language="ar")
    res = eng.transcribe(np.zeros(6 * SR, np.float32), language="ar")
    assert [s.text for s in res.segments] == [FOREIGN]  # nothing is dropped or swapped for a guess
    assert {"needs_review", "foreign_script"} <= set(res.segments[0].flags)


def test_arabic_and_english_are_not_foreign(model_dir):
    fake = TwoPassWhisper([wseg(0.0, 4.0, "kubectl get pods --show-labels يا جماعة", -0.4, [0.9] * 6)], [])
    eng, _, _ = make_engine(model_dir, fake, language="ar")
    eng.transcribe(np.zeros(4 * SR, np.float32), language="ar")
    assert len(fake.calls) == 1


# ------------------------------------------------------------------ Phase 12: doubted speech is not dropped


@pytest.mark.parametrize("gain_db", [0, -40])
def test_doubted_segment_over_sound_is_kept_and_marked(gain_db):
    from local_transcription_studio.transcription.engine import TranscriptionEngine
    from local_transcription_studio.transcription.result import TranscribedSegment
    from local_transcription_studio.transcription.settings import TranscriptionSettings
    from local_transcription_studio.transcription.vocabulary import Vocabulary

    e = TranscriptionEngine(TranscriptionSettings(model="small"), Vocabulary())
    t = np.arange(16000 * 6) / 16000
    speechy = (0.2 * 10 ** (gain_db / 20) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    speechy[16000 * 4:] = 0  # last 2 s silent
    flags = e._flags("فدلوقتي هنبدأ ناخد كل نوع", -0.75, 0.65, 1.2)
    assert flags == ("no_speech_suspected",)
    seg = TranscribedSegment(start=10.5, end=13.5, text="فدلوقتي هنبدأ ناخد كل نوع", language="ar", script="ar",
                             avg_logprob=-0.75, no_speech_prob=0.65, compression_ratio=1.2, flags=flags)
    kept = e._resolve_no_speech(seg, speechy, offset=10.0)  # 0.5-3.5 s: sound
    assert "needs_review" in kept.flags and "possible_hallucination" not in kept.flags
    quiet = e._resolve_no_speech(replace(seg, start=14.2, end=15.9), speechy, offset=10.0)  # 4.2-5.9 s: silence
    assert "possible_hallucination" in quiet.flags
    # known subtitle credits are still treated as invented, whatever the audio
    assert "possible_hallucination" in e._flags("اشتركوا في القناة", -0.5, 0.0, 1.0)
