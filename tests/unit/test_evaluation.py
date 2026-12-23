"""Phase 10: the refinement evaluation tool measures what it claims."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_refinement as ev  # noqa: E402


def test_normalisation_treats_spelling_variants_and_the_written_article_alike():
    assert ev.words("الـ Pod إيه؟") == ev.words("ال pod ايه")
    assert ev.words("الـ Pod") == ["pod"]
    assert ev.words("البود") == ["البود"]  # an Arabic spelling of a term is not the term


def test_score_counts_errors_terms_and_duplicates():
    ref = ev.words("الـ Pod ده جوه الـ Cluster")
    hyp = ev.words("البود ده ده جوه الـ Cluster")
    r = ev.score(ref, hyp, {"pod", "cluster"})
    assert r["substitutions"] == 1 and r["added_words"] == 1 and r["duplicated_words"] == 1
    assert r["missing_words"] == 0 and r["wer"] == round(2 / 4, 4)
    assert r["term_recall"] == 0.5 and r["term_precision"] == 1.0
    assert r["english_word_accuracy"] == 0.5


def test_timestamps_use_word_times_and_check_they_are_real(tmp_path):
    ref = tmp_path / "ref.txt"
    ref.write_text("[0:04] احنا هنبدأ\n[0:10] طب ده ايه\n", encoding="utf-8")
    toks, marks = ev.read_reference(ref)
    assert marks == [(4, 0), (10, 2)]
    units = [{"start": 4.2, "text": "احنا هنبدأ طب ده ايه",
              "words": [{"start": t, "word": w} for t, w in zip((4.2, 4.6, 10.5, 10.8, 11.0),
                                                                  "احنا هنبدأ طب ده ايه".split())]}]
    hyp, times = ev.hyp_words_with_times(units)
    r = ev.score(toks, hyp, set())
    rep = ev.timestamp_report(marks, r["_aligned"], times, units, [4.2])
    assert rep["mean_abs_error_s"] == 0.35 and rep["within_2s"] == 1.0
    assert rep["all_times_are_real_segment_or_word_starts"] and rep["duplicate_timestamps"] == 0


def test_a_draft_reference_is_refused(tmp_path, capsys):
    seg_file = tmp_path / "t.json"
    seg_file.write_text(json.dumps({"segments": [{"start": 1.0, "end": 2.0, "text": "الكلاستر والبود"}]}),
                        encoding="utf-8")
    ref = tmp_path / "ref.txt"
    assert ev.main([str(ref), str(seg_file), "--draft-reference"]) == 0
    assert ev.main([str(ref), str(seg_file), "--draft-reference"]) == 1  # never overwritten
    assert ev.main([str(ref), str(seg_file)]) == 1  # still a draft
    ref.write_text("[0:01] الـ Cluster والـ Pod\n", encoding="utf-8")
    assert ev.main([str(ref), str(seg_file)]) == 0
    assert "refined_terms" in capsys.readouterr().out
