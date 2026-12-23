"""Phase 12: every spoken word, once, in order, at its real time, whatever the chunk boundaries.

The fake engine "hears" exactly the tone-burst words present in the audio it is given (see
pipeline_fakes), so a word lost or duplicated by chunking, overlap removal or the echo filter
shows up as a wrong word list.
"""

import json

import numpy as np
import pytest
from conftest import FakePcmStream, FakeStreamFactory, wait_for
from pipeline_fakes import SR, FakeEngine, seg, speech, speech_ids, words_of

from local_transcription_studio.audio.recorder import AudioRecordingManager
from local_transcription_studio.pipeline import ChunkerConfig, LiveTranscriptionSession, PipelineConfig, SessionStore
from local_transcription_studio.pipeline.chunker import AudioChunker, Chunk
from local_transcription_studio.pipeline.merger import SegmentMerger
from local_transcription_studio.pipeline.queue import preprocess

FORCED = ChunkerConfig(target_s=6, min_s=4, max_s=8, overlap_s=1.0)  # small chunks: many boundaries


def run_stages(audio, cfg=FORCED, block=1600):
    chunker, eng, m, out, chunks = AudioChunker(cfg), FakeEngine(), SegmentMerger(), [], []
    for i in range(0, audio.size, block):
        chunks += chunker.push(audio[i:i + block])
    chunks += chunker.flush()
    for c in chunks:
        out += m.merge(c, eng.transcribe(preprocess(c), offset=c.start).segments)
    return out, chunks, m


@pytest.mark.parametrize("lead", [0.0, 0.05, 0.1, 0.17, 0.23, 0.3, 0.37, 0.41, 0.5])
def test_no_word_lost_or_doubled_wherever_the_cut_falls(lead):
    """Continuous speech (no pause to cut in): forced cuts land at a different place inside a
    word for each lead-in; every word must still appear exactly once."""
    ids = list(range(70))
    audio, truth = speech_ids(ids, gaps=0.12, lead_s=lead)
    out, chunks, _ = run_stages(audio)
    assert sum(c.cut_reason == "forced" for c in chunks) >= 4
    assert words_of(out) == ids


@pytest.mark.parametrize("lead", [0.0, 0.13, 0.26, 0.39])
def test_repeated_words_are_kept_even_across_a_cut(lead):
    """A speaker repeating words ("the the", "يعني يعني يعني") right where a chunk is cut: the
    overlap removal must drop only the audio heard twice, never a real repetition."""
    ids = []
    for k in range(14):
        ids += [k, k, k + 20, k + 20, k + 20, k + 40]
    audio, truth = speech_ids(ids, gaps=0.12, lead_s=lead)
    out, chunks, _ = run_stages(audio)
    assert sum(c.cut_reason == "forced" for c in chunks) >= 4
    assert words_of(out) == ids


def test_short_pauses_between_sentences_lose_nothing():
    ids = list(range(80))
    gaps = [0.35 if (i + 1) % 4 == 0 else 0.12 for i in range(80)]  # brief sentence pauses
    audio, truth = speech_ids(ids, gaps=gaps)
    out, chunks, _ = run_stages(audio, ChunkerConfig(target_s=6, min_s=4, max_s=10, overlap_s=1.0))
    assert words_of(out) == ids
    # timestamps are the real positions in the audio (not chunk order estimates)
    starts = [w.start for s in out for w in s.words] or [s.start for s in out]
    first = {s.text.split()[0]: s.start for s in out}
    for s in out:
        n = int(s.text.split()[0][1:])
        assert abs(s.start - truth[n][1]) < 0.05


def _voiced(seconds):
    t = np.arange(int(seconds * SR)) / SR
    return (0.2 * 32767 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def test_sentence_really_said_twice_is_kept_but_echo_on_silence_is_removed_and_logged():
    said = "يعني احنا هنعمل deployment جديد للـ app ده"
    # chunk 1 has speech under the repeated sentence: the speaker said it again
    m = SegmentMerger()
    m.merge(Chunk(0, 0, _voiced(10), 0, "silence", False, -10), [seg(1, 5, said)])
    out = m.merge(Chunk(1, 10 * SR, _voiced(10), 0, "silence", False, -10), [seg(11, 15, said)])
    assert [s.text for s in out] == [said] and m.repeats_kept == 1 and m.echoes_removed == 0
    assert m.removed == []
    # the same text on a quiet chunk is Whisper repeating its context: removed, with the reason kept
    m2 = SegmentMerger()
    m2.merge(Chunk(0, 0, _voiced(10), 0, "silence", False, -10), [seg(1, 5, said)])
    out = m2.merge(Chunk(1, 10 * SR, np.zeros(4 * SR, np.int16), 0, "stop", False, -60), [seg(10.2, 13.8, said)])
    assert out == [] and m2.echoes_removed == 1
    assert m2.removed == [dict(chunk=1, start=10.2, end=13.8, text=said, reason="echo_of_previous_text")]


def test_overlap_removal_is_logged_with_its_text():
    ids = list(range(40))
    audio, _ = speech_ids(ids, gaps=0.12)
    out, chunks, m = run_stages(audio)
    assert words_of(out) == ids and m.duplicates_removed > 0
    assert m.removed and all(r["reason"] == "overlap_heard_twice" for r in m.removed)
    assert sum(len(r["text"].split()) for r in m.removed) == m.duplicates_removed


# ------------------------------------------------------------------ the threaded session


def _session(pw_manager, tmp_path, audio, engine=None, speed=40.0):
    signal = np.concatenate([audio, np.zeros(int(60 * SR), np.int16)])
    stream = FakePcmStream(signal, speed=speed)
    rec = AudioRecordingManager(pw_manager, stream_factory=FakeStreamFactory(system=stream), stall_timeout=0)
    cfg = PipelineConfig(chunker=FORCED, retry_backoff_s=0.05)
    return LiveTranscriptionSession(rec, engine or FakeEngine(), tmp_path / "sessions", cfg)


def test_session_ledger_every_chunk_once_and_final_buffer_processed(pw_manager, tmp_path):
    ids = list(range(90))
    audio, _ = speech_ids(ids, gaps=0.12)
    s = _session(pw_manager, tmp_path, audio, engine=FakeEngine(delay_s=0.15))  # slower than the feed
    s.start()
    assert wait_for(lambda: s.status().recording_s >= audio.size / SR + 0.5, 30)
    mid = s.status()
    assert mid.final_buffer == "not_yet" and mid.chunks_in_progress >= 1  # a backlog built up
    st = s.stop()
    assert st.state == "completed" and st.outcome == "completed"
    assert st.final_buffer == "processed" and st.chunks_in_progress == 0 and st.ledger_problems == ()
    assert st.chunks_transcribed == st.chunks_created == st.chunks_processed and st.chunks_failed == 0
    store = SessionStore.open(st.session_dir)
    assert words_of(store.segments()) == ids  # including the words in the last, partial chunk
    chunks = store.chunks()
    assert len({c["id"] for c in chunks}) == len(chunks) == st.chunks_created
    end = 0.0
    for c in chunks:
        assert c["new_start"] == pytest.approx(end, abs=0.002) and c["status"] in ("done", "silent")
        end = c["end"]
    assert end == pytest.approx(st.recording_s, abs=0.002)
    assert store.meta["stats"]["final_buffer_processed"] is True
    removed = [json.loads(x) for x in (st.session_dir / "removed.jsonl").read_text().splitlines()]
    assert removed and {r["reason"] for r in removed} == {"overlap_heard_twice"}
    assert st.removed_segments == len(removed)


def test_failed_chunk_means_completed_with_errors_not_completed(pw_manager, tmp_path):
    ids = list(range(40))
    audio, _ = speech_ids(ids, gaps=0.12)
    eng = FakeEngine(fail_chunks={0.0: 99})  # the first chunk always fails
    s = _session(pw_manager, tmp_path, audio, engine=eng)
    s.start()
    assert wait_for(lambda: s.status().recording_s >= audio.size / SR + 0.5, 30)
    st = s.stop()
    assert st.outcome == "completed_with_errors" and st.chunks_failed == 1
    assert st.chunks_transcribed == st.chunks_created - 1
    assert SessionStore.open(st.session_dir).meta["status"] == "completed_with_errors"


# ------------------------------------------------------------------ quiet speech is never skipped


@pytest.mark.parametrize("gain_db", [0, -20, -40, -50])
def test_quiet_speech_is_not_marked_silent(gain_db):
    """Speech played quietly (low player volume) must reach the model; only digital silence or
    near-silence is skipped."""
    audio, _ = speech(40)
    quiet = np.round(audio * 10 ** (gain_db / 20)).astype(np.int16)
    chunks = AudioChunker(ChunkerConfig(target_s=10, min_s=5, max_s=20)).push(quiet)
    assert chunks and not any(c.is_silent for c in chunks)


def test_digital_silence_and_faint_hiss_are_skipped():
    rng = np.random.default_rng(0)
    hiss = np.round(rng.normal(0, 3, SR * 30)).astype(np.int16)  # about -80 dBFS
    for audio in (np.zeros(SR * 30, np.int16), hiss):
        chunks = AudioChunker(ChunkerConfig(target_s=10, min_s=5, max_s=20)).push(audio)
        assert chunks and all(c.is_silent for c in chunks)


def test_stop_after_the_device_vanished_finishes_every_chunk(pw_manager, tmp_path):
    """The device ends (unplugged): the session starts finishing by itself while chunks are still
    queued. Pressing Stop (or quitting) then must not hang, and the last audio must be transcribed.
    Phase 12: stop(wait=True) used to wait while holding the lock the worker needed."""
    ids = list(range(60))
    audio, _ = speech_ids(ids, gaps=0.12)
    stream = FakePcmStream(audio, speed=40)  # no silent tail: the stream simply ends
    rec = AudioRecordingManager(pw_manager, stream_factory=FakeStreamFactory(system=stream), stall_timeout=0)
    s = LiveTranscriptionSession(rec, FakeEngine(delay_s=0.3), tmp_path / "sessions",
                                 PipelineConfig(chunker=FORCED, retry_backoff_s=0.05))
    s.start()
    assert wait_for(lambda: s.state == "finishing", 20)  # the watcher noticed the device was gone
    assert s.status().chunks_in_progress >= 1
    st = s.stop(wait=True, timeout=30)
    assert st.state == "completed", st
    assert st.final_buffer == "processed" and st.chunks_in_progress == 0
    assert words_of(SessionStore.open(st.session_dir).segments()) == ids


# ------------------------------------------------------------------ sound with no text


def test_sound_without_text_is_reported_not_filled():
    from local_transcription_studio.pipeline.coverage import untranscribed_sound
    from local_transcription_studio.transcription.result import WordTiming
    ids = list(range(30))
    audio, truth = speech_ids(ids, gaps=0.12)
    c = Chunk(0, 0, audio, 0, "stop", False, -10)
    full = FakeEngine().transcribe(preprocess(c), offset=0.0).segments
    assert untranscribed_sound(c, full) == []  # every sound has its words
    # the model "skipped" words 10..19 (about 5 s): that place is reported
    kept = [w for w in truth if not 10 <= w[0] <= 19]
    s = seg(kept[0][1], kept[-1][2], " ".join(f"w{w[0]}" for w in kept))
    s = s.__class__(**{**s.__dict__, "words": tuple(WordTiming(a, b, f"w{n}", 0.9) for n, a, b in kept)})
    gaps = untranscribed_sound(c, [s])
    assert len(gaps) == 1
    a, b = gaps[0]
    assert truth[10][1] < a + 1.0 and b > truth[19][2] - 1.0
    assert untranscribed_sound(Chunk(0, 0, np.zeros(SR * 5, np.int16), 0, "stop", True, -120), []) == []
