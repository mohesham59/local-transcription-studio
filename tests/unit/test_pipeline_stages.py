"""Chunker, preprocessing, backlog queue and merger."""

import numpy as np
import pytest
from pipeline_fakes import SR, FakeEngine, decode_words, seg, speech, words_of

from local_transcription_studio.pipeline.chunker import AudioChunker, Chunk, ChunkerConfig
from local_transcription_studio.pipeline.merger import SegmentMerger, overlap_length
from local_transcription_studio.pipeline.queue import ChunkQueue, preprocess


def feed(chunker, audio, block=1600):
    out = []
    for i in range(0, audio.size, block):
        out += chunker.push(audio[i:i + block])
    return out + chunker.flush()


# ------------------------------------------------------------------ chunker


def test_fake_speech_decodes():
    audio, truth = speech(10)
    assert [w for w, _, _ in decode_words(audio, 0.0)] == [w for w, _, _ in truth]


def test_chunks_are_contiguous_and_cover_everything():
    audio, _ = speech(80)
    chunks = feed(AudioChunker(ChunkerConfig(target_s=10, min_s=5, max_s=20)), audio)
    assert len(chunks) > 3
    assert [c.index for c in chunks] == list(range(len(chunks)))
    pos = 0
    for c in chunks:
        assert c.start_sample + c.overlap_samples == pos  # new audio starts where the last chunk ended
        pos = c.end_sample
    assert pos == audio.size


def test_cuts_land_in_pauses_and_respect_limits():
    audio, truth = speech(80)
    cfg = ChunkerConfig(target_s=10, min_s=5, max_s=20)
    chunks = feed(AudioChunker(cfg), audio)
    for c in chunks[:-1]:
        assert c.cut_reason == "silence" and c.overlap_samples == 0
        assert cfg.min_s <= c.duration <= cfg.max_s
        # no word straddles the cut
        assert not any(s < c.end < e for _, s, e in truth)


def test_continuous_speech_forces_cut_with_overlap():
    audio, _ = speech(80, sentence_every=0)  # no pauses at all
    cfg = ChunkerConfig(target_s=10, min_s=5, max_s=15, overlap_s=1.0)
    chunks = feed(AudioChunker(cfg), audio)
    forced = [c for c in chunks if c.cut_reason == "forced"]
    assert forced
    for c in chunks[1:]:
        assert c.overlap_samples == int(1.0 * SR)
        assert c.duration <= cfg.max_s + cfg.overlap_s


def test_silent_chunks_marked():
    chunks = feed(AudioChunker(ChunkerConfig(target_s=10, min_s=5, max_s=20)), np.zeros(SR * 30, np.int16))
    assert chunks and all(c.is_silent for c in chunks)


def test_flush_on_pause_emits_partial_chunk():
    ch = AudioChunker(ChunkerConfig(target_s=10, min_s=5, max_s=20))
    audio, _ = speech(5)
    assert ch.push(audio) == []
    out = ch.flush("pause")
    assert len(out) == 1 and out[0].cut_reason == "pause" and out[0].end_sample == audio.size
    assert ch.flush() == []


def test_invalid_config():
    with pytest.raises(ValueError):
        ChunkerConfig(target_s=40, max_s=40)
    with pytest.raises(ValueError):
        ChunkerConfig(min_s=20, target_s=10)


def test_preprocess_float_and_dc_removed():
    c = Chunk(0, 0, np.full(1600, 1000, np.int16), 0, "stop", False, -20)
    x = preprocess(c)
    assert x.dtype == np.float32 and abs(float(x.mean())) < 1e-6


# ------------------------------------------------------------------ queue


def chunk(i, seconds=10.0):
    return Chunk(i, int(i * seconds * SR), np.full(int(seconds * SR), i, np.int16), 0, "silence", False, -20)


def test_queue_order_and_spill_to_disk(tmp_path):
    q = ChunkQueue(tmp_path / "spill", memory_budget_s=25)
    for i in range(6):
        q.put(chunk(i))
    assert q.backlog() == (6, 60.0)
    assert q.spilled == 4 and len(list((tmp_path / "spill").glob("*.npy"))) == 4
    q.put(None)
    got = []
    while (c := q.get(timeout=1)) is not None:
        got.append(c)
    assert [c.index for c in got] == list(range(6))
    assert all(int(c.samples[0]) == c.index and c.samples.size == 10 * SR for c in got)
    assert not list((tmp_path / "spill").glob("*.npy"))  # cleaned up


def test_queue_timeout_and_clear(tmp_path):
    q = ChunkQueue(tmp_path, memory_budget_s=5)
    with pytest.raises(TimeoutError):
        q.get(timeout=0.05)
    q.put(chunk(0))
    q.put(chunk(1))
    q.clear()
    assert q.backlog() == (0, 0.0) and not list(tmp_path.glob("*.npy"))


# ------------------------------------------------------------------ merger


def test_overlap_length_rules():
    assert overlap_length(["we", "deploy", "the", "Pod"], ["the", "Pod", "now"]) == 2
    assert overlap_length(["check", "Kubernetes"], ["Kubernetes,", "then"]) == 1  # long word, punctuation
    assert overlap_length(["go", "to", "the"], ["the", "end"]) == 0  # short single word: not trusted
    assert overlap_length(["هنعمل", "deploy", "للـ", "Pod"], ["للـ", "pod", "جوه"]) == 2
    assert overlap_length(["أهلا", "بيكم"], ["اهلا", "بيكم", "يا"]) == 2  # alef forms normalised


def test_merger_removes_overlap_duplicates():
    m = SegmentMerger()
    c0 = Chunk(0, 0, np.zeros(15 * SR, np.int16), 0, "forced", False, -20)
    c1 = Chunk(1, 14 * SR, np.zeros(10 * SR, np.int16), SR, "stop", False, -20)
    a = m.merge(c0, [seg(0.0, 14.8, "w1 w2 w3 w4")])
    b = m.merge(c1, [seg(14.1, 14.9, "w4"), seg(14.3, 20.0, "w4 w5 w6")])
    assert [s.text for s in a + b] == ["w1 w2 w3 w4", "w5 w6"]
    assert m.duplicates_removed == 2
    assert b[0].start >= a[-1].end  # timestamps never go backwards


def test_merger_keeps_repeated_words_without_overlap():
    m = SegmentMerger()
    c0 = Chunk(0, 0, np.zeros(10 * SR, np.int16), 0, "silence", False, -20)
    c1 = Chunk(1, 10 * SR, np.zeros(10 * SR, np.int16), 0, "silence", False, -20)
    m.merge(c0, [seg(0, 9, "yes yes")])
    out = m.merge(c1, [seg(10.5, 12, "yes yes I agree")])
    assert out[0].text == "yes yes I agree"  # silence cut: no overlap, nothing removed


def test_merger_drops_prompt_echo_on_a_short_tail():
    """Phase 9, real case (Brave lecture test): a 3.6 s last part, one cut-off word then silence.
    Whisper returned the word, then repeated the sentence it had been given as context."""
    m = SegmentMerger()
    said = "و كمان بيبقى مسؤول عن عملية الكوميونكيشن بين اتنين بود في مكانين مختلفين زي ماحنا شوفنا دلوقتي."
    c0 = Chunk(0, 0, np.zeros(14 * SR, np.int16), 0, "silence", False, -20)
    c1 = Chunk(1, 14 * SR, np.zeros(4 * SR, np.int16), 0, "stop", False, -20)
    m.merge(c0, [seg(7.0, 13.5, said)])
    echo = "كمان بيبقى مسؤول عن عملية الكوميونكيشن بين اتنين بود في مكانين مختلفين زي ماحنا شوفنا دلوقتي."
    out = m.merge(c1, [seg(14.0, 14.4, "الكومبون"), seg(14.4, 17.9, echo)])
    assert [s.text for s in out] == ["الكومبون"]
    assert m.echoes_removed == 1


def test_merger_keeps_real_repetition_and_short_lines():
    m = SegmentMerger()
    c0 = Chunk(0, 0, np.zeros(10 * SR, np.int16), 0, "silence", False, -20)
    c1 = Chunk(1, 10 * SR, np.zeros(10 * SR, np.int16), 0, "silence", False, -20)
    m.merge(c0, [seg(0, 9, "we create the Pod with kubectl apply")])
    out = m.merge(c1, [seg(10, 11, "with kubectl apply"),  # 3 words: may be said again for real
                       seg(11, 15, "we create the Pod with kubectl apply and then a Service")])  # adds new words
    assert [s.text for s in out] == ["with kubectl apply", "we create the Pod with kubectl apply and then a Service"]
    assert m.echoes_removed == 0


def test_merger_rejects_out_of_order():
    m = SegmentMerger()
    with pytest.raises(ValueError, match="out of order"):
        m.merge(Chunk(1, 0, np.zeros(10, np.int16), 0, "silence", False, -20), [])


def test_end_to_end_stages_without_threads():
    """chunker → preprocess → fake engine → merger on continuous speech."""
    audio, truth = speech(120, sentence_every=0)
    chunks = feed(AudioChunker(ChunkerConfig(target_s=10, min_s=5, max_s=15, overlap_s=1.0)), audio)
    eng, m, out = FakeEngine(), SegmentMerger(), []
    for c in chunks:
        r = eng.transcribe(preprocess(c), offset=c.start)
        out += m.merge(c, r.segments)
    assert words_of(out) == [w for w, _, _ in truth]  # every word once, in order
    assert m.duplicates_removed > 0
