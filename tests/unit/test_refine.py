"""Phase 10: transcript refinement (paragraphs, terms, fidelity guard, pipeline, files, export)."""

from __future__ import annotations

import json
import threading

import pytest

from local_transcription_studio.refine.guard import FidelityGuard
from local_transcription_studio.refine.ollama import OllamaClient, OllamaError, OllamaModel
from local_transcription_studio.refine.paragraphs import build_paragraphs, display_time, split_sentences, starts_with_cue
from local_transcription_studio.refine.pipeline import (
    REFINED,
    REFINED_EDITED,
    TERMS,
    TERMS_LLM,
    EditsWouldBeReplaced,
    editor_text,
    lecture_text,
    refine_segments,
    refine_session,
    refined_paragraphs,
    save_refined_edits,
)
from local_transcription_studio.refine.terms import TermLexicon
from local_transcription_studio.refine.text import skeleton, sounds_like, tidy_punctuation
from local_transcription_studio.transcription.vocabulary import DEFAULT_VOCABULARY, LEGACY_DEFAULTS, Vocabulary

V = Vocabulary()

# Real Whisper output (large-v3-turbo, an ITI Kubernetes lecture) and the real answer of
# granite4.1:8b to the Phase 10 prompt: it wrote the terms well but dropped "وبعدين الـ".
RAW = ("وبعدين الكيوب بروكسي بيبدأ يبعى تركوست الحاجة اسمها السرفس و هنتعرف مع بعض على السرفس قدام شوية. "
       "وبعدين السرفس دي بتبدأ تبعى تركوست للكيوب بروكسي اللي موجود في نود ركم اتنين")
GRANITE = ("Kube-Proxy بيبدأ يبعى تركوست الحاجة اسمها Service و هنتعرف مع بعض على Service قدام شوية. "
           "وبعدين Service دي بتبدأ تبعى تركوست لل Kube-Proxy اللي موجود في Node ركم اتنين")
# Real answer of granite3.2:2b to the same prompt: Modern Standard Arabic, meaning changed.
GRANITE_2B = ("بعد إطلاق Kube-Proxy، يبدأ بتحليل الطلبات المتعلقة بالخدمة. سنعرف عن الخدمة لاحقاً. "
              "ثم تبدأ الخدمة في إرسال الطلبات إلى Kube-Proxy الموجود على نوى ركمين")


def seg(start, end, text, **kw):
    return dict(start=start, end=end, text=text, **kw)


# ---------------------------------------------------------------------- vocabulary


def test_vocabulary_reads_spoken_forms_and_keeps_plain_terms():
    v = Vocabulary.parse("[Kafka]\nKafka = كافكا | كافكه\nTopic\n")
    assert v.sections == {"Kafka": ["Kafka", "Topic"]}
    assert v.aliases == {"Kafka": ["كافكا", "كافكه"]}
    assert Vocabulary.parse(v.dumps()) == v
    assert v.style_prompt("en")  # Whisper's prompt still uses the terms only
    assert "كافكا" not in v.style_prompt("ar")


def test_default_vocabulary_has_the_phase_10_categories():
    for cat in ("Kubernetes", "Docker", "Linux", "Networking", "Java", "Cloud Computing", "Telecom", "General IT"):
        assert cat in DEFAULT_VOCABULARY
    assert "كيوب بروكسي" in V.aliases["Kube-Proxy"]


def test_untouched_old_default_file_is_upgraded_but_an_edited_one_is_kept():
    legacy = "\n".join(f"[{c}]\n" + "\n".join(t) for c, t in LEGACY_DEFAULTS.items())
    assert Vocabulary.parse(legacy) == Vocabulary()
    edited = legacy + "\nTerraform"
    assert "Terraform" in Vocabulary.parse(edited).terms
    assert Vocabulary.parse(edited).aliases == {}


# ---------------------------------------------------------------------- sound skeletons


@pytest.mark.parametrize("spoken,term", [
    ("السرفس", "Service"), ("الكيوب بروكسي", "Kube-Proxy"), ("الكمينيكيشن", "Communication"),
    ("البودز", "Pods"), ("الكبرنياتس", "Kubernetes"), ("الكلاستر", "Cluster"), ("السلكتورز", "Selectors"),
])
def test_spoken_arabic_sounds_like_the_term(spoken, term):
    assert sounds_like(spoken, term)


@pytest.mark.parametrize("word,term", [("دلوقتي", "Docker"), ("عايز", "Service"), ("بيبقى", "Pod"), ("ركم", "Kernel")])
def test_everyday_words_do_not_sound_like_terms(word, term):
    assert not sounds_like(word, term)


def test_skeleton_ignores_the_article():
    assert skeleton("السرفس") == skeleton("سرفس") == skeleton("Service")


# ---------------------------------------------------------------------- terms step


def test_brief_example_is_written_with_english_terms():
    lex = TermLexicon(V)
    text = "الكيوب بروكسي مسؤول عن الكومينيكيشن بين البودز وال نود"
    out, changes = lex.apply(text, lex.active_categories(text))
    assert out == "الـ Kube-Proxy مسؤول عن الـ Communication بين الـ Pods والـ Node"
    assert ("البودز", "الـ Pods") in {(c.original, c.replacement) for c in changes}


def test_prefixes_are_kept():
    lex = TermLexicon(V)
    text = "بعت للكيوب بروكسي وبالسرفس والبود"
    out, _ = lex.apply(text, lex.active_categories(text))
    assert out == "بعت للـ Kube-Proxy وبالـ Service والـ Pod"


def test_terms_are_not_forced_without_context():
    lex = TermLexicon(V)
    text = "انا عايز نود اروح البيت"  # one lonely Kubernetes-like word is not evidence
    assert "Kubernetes" not in lex.active_categories(text)
    assert lex.apply(text, lex.active_categories(text)) == (text, [])


def test_whole_words_only():
    lex = TermLexicon(V)
    text = "الكلاستر فيه بودات والبود ده جوه الكلاستر"
    out, _ = lex.apply(text, lex.active_categories(text))
    assert "بودات" in out  # not a listed form: left as spoken


def test_spelling_not_in_the_list_is_matched_by_sound_only_when_exact():
    lex = TermLexicon(V)
    text = "في الكوبرنيتز والبود والسرفس"
    out, changes = lex.apply(text, lex.active_categories(text))
    assert out.startswith("في الـ Kubernetes")
    out2, _ = lex.apply("دلوقتي عايز اعمل كده", {"Kubernetes", "Docker", "General IT"})
    assert out2 == "دلوقتي عايز اعمل كده"


def test_english_term_casing_in_arabic_speech():
    lex = TermLexicon(V)
    text = "الكلاستر فيه pods و kube proxy و البود"
    out, _ = lex.apply(text, lex.active_categories(text))
    assert "Pods" in out and "Kube-Proxy" in out


def test_tidy_punctuation_changes_no_word():
    assert tidy_punctuation("ده معناه ايه? وقت ال creation, و") == "ده معناه ايه؟ وقت الـ creation, و"


# ---------------------------------------------------------------------- fidelity guard


def test_guard_restores_words_the_model_dropped_and_keeps_good_term_fixes():
    out, rep = FidelityGuard(V.terms, V.aliases).apply(RAW, GRANITE)
    assert out.startswith("وبعدين الـ Kube-Proxy بيبدأ")  # "وبعدين" restored, article kept
    assert "اسمها الـ Service" in out and "للـ Kube-Proxy" in out and "في Node" in out
    assert rep.restored_words == 1
    assert len(out.split()) >= len(RAW.split())  # nothing spoken was lost


def test_guard_rejects_an_msa_rewrite():
    out, rep = FidelityGuard(V.terms, V.aliases).apply(RAW, GRANITE_2B)
    assert out == RAW
    assert rep.needs_review


@pytest.mark.parametrize("raw,cand", [
    ("انا عايز اعمل حاجة", "أنا أريد أن أفعل شيئاً"),          # MSA instead of Egyptian
    ("هنعمل deploy", "هنعمل Deployment جديد بسرعة"),          # invented words
    ("البود دي", "الـ Docker دي"),                             # term that was not said
    ("هنستخدم ال service", "هنستخدم الخدمة"),                  # translation of an English word
    ("هنعمل هنا هنا ده", "هنعمل هنا ده"),                       # meaningful repetition removed
])
def test_guard_keeps_raw_words_for_unsafe_changes(raw, cand):
    out, rep = FidelityGuard(V.terms, V.aliases).apply(raw, cand)
    assert out.split() == raw.split() or out.replace("أ", "ا").split() == raw.split()
    assert rep.needs_review


def test_guard_takes_punctuation_and_close_spelling():
    g = FidelityGuard(V.terms, V.aliases)
    out, rep = g.apply("طب اللابل ده بيبقى عبارة عن ايه", "طب الـ Label ده بيبقى عبارة عن إيه؟")
    assert out == "طب الـ Label ده بيبقى عبارة عن إيه؟" and not rep.needs_review
    out, _ = g.apply("ده Kubernets كويس", "ده Kubernetes كويس")
    assert out == "ده Kubernetes كويس"


# ---------------------------------------------------------------------- paragraphs


def test_paragraph_timestamps_are_real_segment_starts():
    segs = [seg(4.2, 9, "احنا في الفيديو ده هنبدأ نشرح " * 3), seg(9.5, 14, "مفهوم جديد " * 4),
            seg(17.0, 20, "تعالوا نشوف مثال " * 3), seg(20.5, 23, "طب ده معناه ايه " * 2)]
    ps = build_paragraphs(segs)
    assert [p.start for p in ps] == [4.2, 17.0]  # new paragraph after the 2.5 s pause
    assert [display_time(p.start) for p in ps] == ["0:04", "0:17"]
    assert " ".join(p.text for p in ps).split() == " ".join(s["text"] for s in segs).split()  # nothing lost


def test_cue_starts_a_new_paragraph_only_after_enough_words():
    short = [seg(0, 2, "اول حاجة"), seg(2.1, 4, "طب ده ايه")]
    assert len(build_paragraphs(short)) == 1
    long = [seg(0, 10, "كلام " * 25), seg(10.2, 12, "طب تعالوا نشوف المثال ده")]
    assert len(build_paragraphs(long)) == 2
    assert starts_with_cue("وطب ده ايه") and starts_with_cue("تعالوا نشوف") and not starts_with_cue("طبعا")


def test_paragraphs_are_kept_reasonably_sized():
    segs = [seg(i * 3.0, i * 3.0 + 2.9, "كلمة " * 12) for i in range(40)]
    ps = build_paragraphs(segs)
    assert max(p.words for p in ps) <= 110 + 12
    assert len({display_time(p.start) for p in ps}) == len(ps)  # no two share a timestamp


def test_long_segment_is_split_at_sentences_with_word_times():
    words = [dict(start=1.0 + i, end=1.5 + i, word=w) for i, w in enumerate("ده اول. وده تاني.".split())]
    out = split_sentences(seg(1.0, 5.0, "ده اول. وده تاني.", words=words))
    assert [(s["start"], s["text"]) for s in out] == [(1.0, "ده اول."), (3.0, "وده تاني.")]
    edited = seg(1.0, 5.0, "ده اول. وده تالت.", words=words)  # text changed: timings no longer apply
    assert split_sentences(edited) == [edited]


def test_display_time():
    assert display_time(23.9) == "0:23" and display_time(605) == "10:05" and display_time(3729) == "1:02:09"


# ---------------------------------------------------------------------- pipeline


class FakeOllama:
    def __init__(self, answer=None, fail=False, models=(OllamaModel("granite4.1:8b", 5 * 2**30),)):
        self.answer, self.fail, self._models, self.calls = answer, fail, list(models), []

    def models(self):
        return self._models

    def default_model(self):
        return self._models[0].name if self._models else None

    def correct(self, model, text, terms, cancel=None):
        self.calls.append(text)
        if self.fail:
            raise OllamaError("connection refused")
        return (self.answer(text) if callable(self.answer) else self.answer), 1.0


def test_pipeline_terms_only_without_any_llm():
    r = refine_segments([seg(0.0, 8.0, RAW)], V, engine=TERMS)
    assert r.llm_used is False and r.paragraphs[0].raw == RAW
    assert r.paragraphs[0].text.startswith("وبعدين الـ Kube-Proxy")


def test_pipeline_with_llm_goes_through_the_guard(monkeypatch):
    monkeypatch.setattr("local_transcription_studio.refine.pipeline.available_memory_mb", lambda: 16000)
    fake = FakeOllama(answer=lambda text: GRANITE_2B)
    r = refine_segments([seg(0.0, 8.0, RAW)], V, engine=TERMS_LLM, llm=fake)
    p = r.paragraphs[0]
    assert r.llm_used and fake.calls
    assert "بعد إطلاق" not in p.text and p.needs_review  # rewrite refused


def test_pipeline_keeps_working_when_ollama_fails(monkeypatch):
    monkeypatch.setattr("local_transcription_studio.refine.pipeline.available_memory_mb", lambda: 16000)
    r = refine_segments([seg(0.0, 8.0, RAW), seg(30.0, 38.0, "تعالوا نشوف الكلاستر")], V, engine=TERMS_LLM,
                        llm=FakeOllama(fail=True))
    assert len(r.paragraphs) == 2 and r.warnings and "terms step only" in r.warnings[0]


def test_pipeline_never_downloads_a_missing_model():
    r = refine_segments([seg(0.0, 8.0, RAW)], V, engine=TERMS_LLM, llm=FakeOllama(models=()))
    assert not r.llm_used and "not installed" in r.warnings[0] and "downloaded" in r.warnings[0]


def test_pipeline_checks_free_memory(monkeypatch):
    monkeypatch.setattr("local_transcription_studio.refine.pipeline.available_memory_mb", lambda: 2000)
    fake = FakeOllama(answer="x")
    r = refine_segments([seg(0.0, 8.0, RAW)], V, engine=TERMS_LLM, llm=fake)
    assert not fake.calls and "memory" in r.warnings[0]


def test_unsure_recognition_is_marked_for_review_and_not_sent_to_the_llm(monkeypatch):
    monkeypatch.setattr("local_transcription_studio.refine.pipeline.available_memory_mb", lambda: 16000)
    fake = FakeOllama(answer=lambda t: t)
    r = refine_segments([seg(0.0, 8.0, "thereof a unplugged", flags=["low_confidence", "needs_review"])], V,
                        engine=TERMS_LLM, llm=fake)
    assert r.paragraphs[0].needs_review and not fake.calls


def test_cancel_stops_refinement():
    ev = threading.Event()
    ev.set()
    with pytest.raises(Exception, match="cancelled"):
        refine_segments([seg(0.0, 8.0, RAW)], V, cancel=ev)


# ---------------------------------------------------------------------- files and export


def write_session(folder, segs):
    folder.mkdir()
    (folder / "transcript.json").write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")
    (folder / "transcript.txt").write_text("raw", encoding="utf-8")


def test_refine_session_never_touches_raw_files(tmp_path):
    folder = tmp_path / "s"
    write_session(folder, [seg(23.0, 30.0, RAW)])
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    refine_session(folder, V)
    assert all((folder / n).read_bytes() == b for n, b in before.items())
    assert (folder / REFINED[1]).exists() and (folder / REFINED[0]).exists()
    paras, source = refined_paragraphs(folder)
    assert source == "generated" and paras[0]["start"] == 23.0


def test_refined_edits_are_saved_apart_and_not_replaced_without_confirmation(tmp_path):
    folder = tmp_path / "s"
    write_session(folder, [seg(23.0, 30.0, RAW)])
    refine_session(folder, V)
    save_refined_edits(folder, "[0:23] نص معدل\n\n[0:58] فقرة تانية")
    paras, source = refined_paragraphs(folder)
    assert source == "edited" and [p["text"] for p in paras] == ["نص معدل", "فقرة تانية"]
    with pytest.raises(EditsWouldBeReplaced):
        refine_session(folder, V)
    refine_session(folder, V, replace_edits=True)
    assert refined_paragraphs(folder)[1] == "generated" and not (folder / REFINED_EDITED[1]).exists()


def test_lecture_export_format():
    paras = [dict(start=23.0, text="بدأنا نشرح مفهوم جديد في Kubernetes"), dict(start=58.4, text="سطر\nتاني")]
    out = lecture_text(paras, "Mohamed H.Elsayed")
    assert out == ('Mohamed H.Elsayed\'s audio:\n\n[0:23] "بدأنا نشرح مفهوم جديد في Kubernetes"\n\n'
                   '[0:58] "سطر تاني"\n')
    assert "\u200f" not in out


def test_editor_text_round_trips():
    from local_transcription_studio.app.editor import parse_text

    paras = [dict(start=23.0, text="الـ Pod ده"), dict(start=3725.0, text="Kubernetes كلاستر")]
    back = parse_text(editor_text(paras))
    assert [(p["start"], p["text"]) for p in back] == [(23.0, "الـ Pod ده"), (3725.0, "Kubernetes كلاستر")]


# ---------------------------------------------------------------------- local only


def test_ollama_client_refuses_remote_hosts():
    with pytest.raises(OllamaError, match="local"):
        OllamaClient("http://example.com:11434")
    OllamaClient("http://localhost:11434")
    OllamaClient("http://[::1]:11434")


def test_ollama_client_reports_a_stopped_server_clearly():
    c = OllamaClient("http://127.0.0.1:9")  # discard port: nothing listens
    assert c.available() is False
    with pytest.raises(OllamaError, match="not reachable"):
        c.models()


def test_arabic_punctuation_after_a_term_is_a_word_boundary():
    lex = TermLexicon(V)
    text = "عندي تلات نودز، والبود؟ والكلاستر؛"
    out, _ = lex.apply(text, {"Kubernetes", "General IT"})
    assert out == "عندي تلات Nodes، والـ Pod؟ والـ Cluster؛"


def test_guard_never_lets_a_term_swallow_neighbouring_words():
    g = FidelityGuard(V.terms, V.aliases)
    out, rep = g.apply("وبعدين الكيوب جه", "Kube-Proxy جه")  # "الكيوب" alone is not Kube-Proxy
    assert out == "وبعدين الكيوب جه" and rep.needs_review
    out, _ = g.apply("هنا وبعدين السرفس", "هنا الـ Service")  # the term is placed, "وبعدين" stays
    assert out == "هنا وبعدين الـ Service"


@pytest.mark.parametrize("raw,cand", [
    # the five changes granite3.2:2b proposed on a real lecture that a looser guard accepted (Phase 10)
    ("يعني مثلا وليكن ان", "يعني مثلا ولكن ان"),      # "let's say" -> "but": another meaning
    ("على مجموعة تانية", "على مجموعة ثانية"),          # Egyptian -> MSA
    ("حاجة اسمها بريسلت", "حاجة اسم بريسلت"),         # suffix dropped
    ("لو انا عملت لها", "لو انا تعمل لها"),           # tense changed
    ("الـ Label ده", "الـ Labels ده"),                 # number changed
])
def test_guard_refuses_one_word_changes_that_alter_meaning(raw, cand):
    out, rep = FidelityGuard(V.terms, V.aliases).apply(raw, cand)
    assert out == raw and rep.needs_review


def test_guard_still_takes_hamza_and_punctuation():
    out, rep = FidelityGuard(V.terms, V.aliases).apply("انا عايز اعرف ده ايه", "أنا عايز أعرف ده إيه؟")
    assert out == "أنا عايز أعرف ده إيه؟" and not rep.needs_review


# ------------------------------------------------------------------ Phase 12: never remove spoken words


def test_dropped_words_finds_pure_deletions_only():
    from local_transcription_studio.refine.pipeline import dropped_words

    assert dropped_words("يعني يعني احنا هنعمل deploy", "يعني احنا هنعمل deploy") == ["يعني"]
    assert dropped_words("الكوبر نيتس ده", "الـ Kubernetes ده") == []  # replacement, not deletion
    assert dropped_words("و بعدين ال pod ده", "وبعدين الـ Pod ده.") == []  # spacing/punctuation only
    assert dropped_words("احنا هنشوف ده", "احنا ده") == ["هنشوف"]


def test_refined_text_that_would_drop_words_is_replaced_by_the_raw_paragraph(monkeypatch):
    from local_transcription_studio.refine import guard as guard_mod

    monkeypatch.setattr("local_transcription_studio.refine.pipeline.available_memory_mb", lambda: 16000)
    raw = "يعني يعني احنا هنعمل deploy للـ Pod ده دلوقتي"

    # simulate a guard bug that lets a deletion through: the pipeline's own check must catch it
    monkeypatch.setattr(guard_mod.FidelityGuard, "apply", lambda self, t, c: (
        "يعني احنا هنعمل deploy للـ Pod ده",
        type("R", (), dict(accepted=[], rejected=[], whole_rejected=False, restored_words=0, needs_review=False))()))
    r = refine_segments([seg(0.0, 8.0, raw)], V, engine=TERMS_LLM, llm=FakeOllama(answer=lambda t: t))
    p = r.paragraphs[0]
    assert p.text.split() == raw.split() and p.needs_review
    assert any("would have removed 2 spoken word(s)" in n for n in p.notes)
    assert r.raw_words == len(raw.split()) and r.refined_words == len(raw.split())


def test_every_raw_word_reaches_the_refined_text_on_real_lecture_output():
    import json
    from pathlib import Path

    from local_transcription_studio.refine.pipeline import dropped_words

    data = Path(__file__).resolve().parents[2] / "benchmarks" / "data"
    for name in ("labels_selectors_part1_0-180s.large-v3-turbo.json", "labels_selectors_part1_0-180s.small.json"):
        d = json.loads((data / name).read_text(encoding="utf-8"))
        segs = d["segments"] if isinstance(d, dict) else d
        r = refine_segments(segs, V, engine=TERMS)
        assert r.raw_words == sum(len([t for t in s["text"].split() if any(ch.isalnum() for ch in t)]) for s in segs)
        assert all(dropped_words(p.raw, p.text) == [] for p in r.paragraphs)
        assert " ".join(p.raw for p in r.paragraphs).split() == " ".join(s["text"] for s in segs).split()
