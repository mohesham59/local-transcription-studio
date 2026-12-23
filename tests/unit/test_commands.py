"""Phase 13: CLI commands, selector operators and the "unsure -> keep raw" rule in refinement."""

import pytest

from local_transcription_studio.refine.commands import mark_operators, normalize_commands
from local_transcription_studio.refine.pipeline import dropped_words, refine_segments
from local_transcription_studio.refine.text import token_confidence
from local_transcription_studio.transcription.vocabulary import OPERATOR_SECTION, Vocabulary


def cmd(text: str) -> str:
    return normalize_commands(text)[0]


# ---------------------------------------------------------------- commands (forms seen in real lectures)
@pytest.mark.parametrize("raw, expected", [
    ("فبكتب كيوب كتل جت بودز داش داش شو ليبلز وهيظهر", "فبكتب kubectl get pods --show-labels وهيظهر"),
    ("هنكتب kubectl apply-f bud yaml هنضغط", "هنكتب kubectl apply -f bud yaml هنضغط"),
    ("هنكتب kubectl getPoods هنلاقي", "هنكتب kubectl get pods هنلاقي"),
    ("اسمه kubectl getpods-show-labels نضغط", "اسمه kubectl get pods --show-labels نضغط"),
    ("kubectl get-boots-l env", "kubectl get pods -l env"),
    ("kubectl get pods --show labels.", "kubectl get pods --show-labels."),
    ("kubectl label pods dolfined-1 tier=backend -- overwrite وكده",
     "kubectl label pods dolfined-1 tier=backend --overwrite وكده"),
    ("كيوب كتل ابلاي داش اف pod.yaml", "kubectl apply -f pod.yaml"),
    ("kubectl get pod داش ال env equal prod", "kubectl get pod -l env equal prod"),
    ("kubectl get pods --selector env=prod", "kubectl get pods --selector env=prod"),
    ("اسمها dash dash show dash labels هنضغط", "اسمها --show-labels هنضغط"),
    ("نكتب dash dash labels equal وبعدين", "نكتب --labels= وبعدين"),
    ("kubectl label bud DolphinAid-1", "kubectl label pod DolphinAid-1"),
])
def test_commands_written_in_exact_syntax(raw, expected):
    assert cmd(raw) == expected


@pytest.mark.parametrize("raw", [
    "الـ label ده مهم",                 # no kubectl: a term, not a command
    "عايزين نعمل get للبودز",            # no kubectl
    "show labels",                      # no spoken dashes: not made a flag
    "-show-labels",                     # one written dash alone: not enough outside a command
    "dash dash",                        # nothing after the dashes
    "a -- b",
    "kubectl get pods and then we",     # already exact; English after it is left alone
])
def test_nothing_is_invented(raw):
    assert cmd(raw) == raw


def test_arguments_are_never_guessed():
    # "bud yaml" (pod.yaml), "engineX" (nginx), "broad" (prod) stay exactly as recognised
    assert cmd("kubectl apply -f bud yaml") == "kubectl apply -f bud yaml"
    out = cmd("kubectl run DolphinAid-1 --image=engineX --labels=env=broad تمام")
    assert "engineX" in out and "broad" in out and "DolphinAid-1" in out


def test_dashes_only_when_spoken():
    assert cmd("kubectl get pods شو ليبلز") == "kubectl get pods شو ليبلز"
    assert cmd("kubectl get pods داش داش شو ليبلز") == "kubectl get pods --show-labels"


def test_command_spans_returned_for_protection():
    text, changes, spans = normalize_commands("نكتب كيوب كتل جت بودز تمام")
    a, b = spans[0]
    assert text[a:b] == "kubectl get pods"
    assert changes[0].original == "كيوب كتل جت بودز"


# ---------------------------------------------------------------- selector operators
CONTEXT = "والـ Operators اللي بقدر استخدمها في الـ Set-Based Requirement"


def test_operators_named_or_listed_are_written():
    text = "حاجه اسمها N و Note N و Existence اول حاجه"
    out, changes = mark_operators(text, CONTEXT + " " + text, Vocabulary().operators)
    assert out == "حاجه اسمها IN و NOTIN و EXISTS اول حاجه"
    assert len(changes) == 3


def test_operator_after_kalima():
    text = "طب تعالوا نشوف معناه كلمة NOTE IN دي"
    assert mark_operators(text, CONTEXT, Vocabulary().operators)[0] == "طب تعالوا نشوف معناه كلمة NOTIN دي"


@pytest.mark.parametrize("text", [
    "we are in the cluster now",            # the everyday English "in"
    "انا عايز ان اعمل كده",                   # the Arabic "ان" is never IN
    "لما باجي اكتب app in (frontend)",       # an expression keeps kubectl's lower-case syntax
])
def test_operators_left_alone(text):
    assert mark_operators(text, CONTEXT + " " + text, Vocabulary().operators)[0] == text


def test_no_operator_context_no_change():
    text = "حاجه اسمها in و notin"
    assert mark_operators(text, "كلام عن الـ Pods بس", Vocabulary().operators)[0] == text


def test_operators_are_not_terms_or_prompt_words():
    v = Vocabulary()
    assert OPERATOR_SECTION in v.sections
    assert not {"IN", "NOTIN", "EXISTS"} & set(v.terms)
    assert "NOTIN" not in v.style_prompt("ar", max_terms=200)
    # the user's own spellings are read back from the file
    v2 = Vocabulary.parse(f"[{OPERATOR_SECTION}]\nNOTIN = نوت إن\n")
    assert v2.operators == {"NOTIN": ["notin", "نوت إن"]}


def test_requested_terms_in_default_dictionary():
    terms = set(Vocabulary().terms)
    for t in ["Labels", "Selectors", "Equality-Based Requirement", "Set-Based Requirement", "Environment",
              "Production", "Frontend", "Backend", "Resources", "Pods", "Nodes", "Deployment", "Namespace",
              "Container", "Cluster"]:
        assert t in terms, t


# ---------------------------------------------------------------- whole refinement
def seg(start, text, probs=None, flags=()):
    words = text.split()
    probs = probs or [0.9] * len(words)
    return {"start": start, "end": start + 4, "text": text, "flags": list(flags),
            "words": [{"start": start, "end": start + 1, "word": " " + w, "probability": p}
                      for w, p in zip(words, probs)]}


KUBE = "احنا في الكلاس ده بنشرح Kubernetes والـ Pods والـ Labels والـ Selectors"


def test_refinement_writes_commands_and_terms_and_keeps_every_word():
    segs = [seg(0, KUBE), seg(5, "فهنكتب كيوب كتل جت بودز داش داش شو ليبلز وهنلاقي الليبلز ظهرت")]
    res = refine_segments(segs, Vocabulary())
    text = res.paragraphs[0].text
    assert "kubectl get pods --show-labels" in text      # the command, lower case, protected
    assert "الـ Labels ظهرت" in text                      # the term outside the command
    assert not any("removed" in n for n in res.paragraphs[0].notes)


def test_sound_alike_term_kept_when_recognition_unsure():
    # "الكوبرنتز" is not a listed spelling: it is matched only by its sound
    sure = refine_segments([seg(0, KUBE), seg(5, "الريسورسز اللي في الكوبرنتز بتاعي")], Vocabulary())
    assert "الـ Kubernetes" in sure.paragraphs[0].text
    unsure = refine_segments([seg(0, KUBE), seg(5, "الريسورسز اللي في الكوبرنتز بتاعي", [0.9, 0.9, 0.9, 0.2, 0.9])],
                             Vocabulary())
    p = unsure.paragraphs[0]
    assert "الكوبرنتز" in p.text and p.needs_review
    assert any("unsure" in n and "الكوبرنتز" in n for n in p.notes)
    assert "الـ Resources" in p.text   # a listed spelling is still written as the term


def test_token_confidence_matches_split_word_pieces():
    s = {"text": "الـ Selectors هنا", "words": [{"word": " الـ", "probability": 0.9},
                                              {"word": " Select", "probability": 0.8},
                                              {"word": "ors", "probability": 0.3},
                                              {"word": " هنا", "probability": 0.95}]}
    assert token_confidence(s) == [0.9, 0.3, 0.95]
    assert token_confidence({"text": "a b", "words": [{"word": " x", "probability": 1}]}) is None


def test_word_check_counts_recorded_replacements_only():
    raw, refined = "نكتب dash dash labels equal وبعدين", "نكتب --labels= وبعدين"
    assert dropped_words(raw, refined) != []                         # without the record: words look lost
    assert dropped_words(raw, refined, [["dash dash labels equal", "--labels="]]) == []
    # a record whose replacement is not in the text excuses nothing
    assert dropped_words(raw, "نكتب وبعدين", [["dash dash labels equal", "--labels="]]) != []


def test_unedited_generated_vocabulary_file_gets_todays_terms(tmp_path):
    from local_transcription_studio.transcription import vocabulary as voc
    import hashlib
    old = "# generated\n[Kubernetes]\nPods = بودز\n"
    voc.GENERATED_FILES.add(hashlib.sha256(old.encode()).hexdigest())
    try:
        assert "Set-Based Requirement" in Vocabulary.parse(old).terms           # never edited: upgraded
        assert Vocabulary.parse(old + "Helm\n").terms == ["Pods", "Helm"]      # edited: kept exactly
    finally:
        voc.GENERATED_FILES.discard(hashlib.sha256(old.encode()).hexdigest())


def test_arabic_function_word_is_never_eaten_by_a_sound_match():
    # real case (Lab 2): "على الليبولز" sounded like "Labels" as two words and "على" was lost
    res = refine_segments([seg(0, KUBE), seg(5, "بيعمل filter للبود بازد على الليبولز اللي انا اديتها")], Vocabulary())
    assert "على" in res.paragraphs[0].text


def test_term_changes_get_the_strict_word_check():
    # a recorded term change never excuses a lost word (only command changes may merge words)
    assert dropped_words("على الليبولز", "Labels", None) == ["على"]   # a function word gone = lost
    assert dropped_words("فرونت اند", "Frontend", None) == []         # a two-word spoken term is fine


def test_flag_written_as_said_not_corrected():
    assert cmd("كتبت dash dash show label غلط") == "كتبت --show-label غلط"
    assert cmd("kubectl get pods dash dash selectors env") == "kubectl get pods --selectors env"
