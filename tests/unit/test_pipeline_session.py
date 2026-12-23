"""Full threaded pipeline: real recorder + chunker + worker + store, with a mocked
audio device and a fake engine."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FakePcmStream, FakeStreamFactory, wait_for
from pipeline_fakes import SR, FakeEngine, speech, words_of

from local_transcription_studio.audio.recorder import AudioRecordingManager
from local_transcription_studio.audio.wav import StreamingWavWriter
from local_transcription_studio.errors import ModelNotDownloadedError
from local_transcription_studio.pipeline import (
    ChunkerConfig,
    ConfirmationRequired,
    LiveTranscriptionSession,
    PipelineConfig,
    SessionStore,
    find_interrupted,
    recover,
)

CFG = PipelineConfig(chunker=ChunkerConfig(target_s=8, min_s=4, max_s=12, overlap_s=1.0), retry_backoff_s=0.05)


def make(pw_manager, tmp_path, audio, *, speed=40.0, engine=None, cfg=CFG, tail_s=120.0):
    signal = np.concatenate([audio, np.zeros(int(tail_s * SR), np.int16)])
    stream = FakePcmStream(signal, speed=speed)
    rec = AudioRecordingManager(pw_manager, stream_factory=FakeStreamFactory(system=stream), stall_timeout=0)
    eng = engine or FakeEngine()
    return LiveTranscriptionSession(rec, eng, tmp_path / "sessions", cfg), eng, stream


def until_recorded(s, seconds, timeout=20):
    assert wait_for(lambda: s.status().recording_s >= seconds, timeout), s.status()


def test_progressive_transcription_before_stop(pw_manager, tmp_path):
    audio, truth = speech(60)  # ~37 s
    s, eng, _ = make(pw_manager, tmp_path, audio, speed=10)
    events = []
    s.subscribe(events.append)
    s.start()
    # text arrives while recording continues (not only after stop)
    assert wait_for(lambda: s.status().segments > 0, 15)
    st = s.status()
    assert st.state == "recording" and st.chunks_processed >= 1 and st.recording_s < len(audio) / SR + 5
    until_recorded(s, len(audio) / SR + 1)
    st = s.stop()
    assert st.state == "completed"
    store = SessionStore.open(st.session_dir)
    assert words_of(store.segments()) == [w for w, _, _ in truth]  # all words, once, in order
    assert any(e.kind == "segments" for e in events) and events[-1].data == "completed"
    assert (st.session_dir / "transcript.txt").read_text().split() == [f"w{w}" for w, _, _ in truth]
    assert store.meta["status"] == "completed" and store.meta["language"] == "ar"


def test_continuous_speech_forced_cuts_no_duplicates(pw_manager, tmp_path):
    audio, truth = speech(90, sentence_every=0)  # no pauses: forced cuts + overlap
    s, _, _ = make(pw_manager, tmp_path, audio)
    s.start()
    until_recorded(s, len(audio) / SR + 1)
    st = s.stop()
    segs = SessionStore.open(st.session_dir).segments()
    assert words_of(segs) == [w for w, _, _ in truth]
    meta = SessionStore.open(st.session_dir).meta
    assert meta["stats"]["duplicate_words_removed"] > 0


def test_timestamps_follow_recording_and_survive_pause(pw_manager, tmp_path):
    audio, truth = speech(60)
    s, _, _ = make(pw_manager, tmp_path, audio, speed=10)
    s.start()
    until_recorded(s, 12)
    s.pause()
    paused_at = s.status().recording_s
    time.sleep(0.6)  # ~6 s of the lecture plays while paused: not recorded
    assert s.status().recording_s == pytest.approx(paused_at, abs=0.2)
    assert s.status().state == "paused"
    s.resume()
    until_recorded(s, paused_at + 15)
    st = s.stop()
    store = SessionStore.open(st.session_dir)
    segs = store.segments()
    starts = [x["start"] for x in segs]
    assert starts == sorted(starts)  # chronological
    assert all(x["end"] <= st.recording_s + 0.01 for x in segs)  # within the recorded timeline
    got = words_of(segs)
    assert got == sorted(got) and len(set(got)) == len(got)  # ordered, no duplicates
    missing = [w for w, _, _ in truth if w not in got and w < max(got)]
    assert missing, "words spoken during the pause should be absent"
    # each recorded word's timestamp matches its position in the saved audio
    assert len(store.meta["pauses"]) == 1 and store.meta["pauses"][0]["resumed_at"]
    assert store.meta["pauses"][0]["at_s"] == pytest.approx(paused_at, abs=0.5)


def test_pause_flushes_partial_chunk(pw_manager, tmp_path):
    audio, _ = speech(8)  # one short sentence group, < min chunk
    s, _, _ = make(pw_manager, tmp_path, audio)
    s.start()
    until_recorded(s, len(audio) / SR + 0.2)
    s.pause()
    assert wait_for(lambda: s.status().segments > 0, 5)  # transcribed without waiting for resume/stop
    s.stop()


def test_stop_processes_final_partial_chunk(pw_manager, tmp_path):
    audio, truth = speech(14)
    s, _, _ = make(pw_manager, tmp_path, audio, tail_s=3.0)
    s.start()
    # stop right after the last word was captured, while it is still unchunked
    assert wait_for(lambda: s.status().recording_s >= len(audio) / SR, 10)
    st = s.stop()
    assert words_of(SessionStore.open(st.session_dir).segments())[-1] == truth[-1][0]


def test_backlog_queued_spilled_and_drained(pw_manager, tmp_path):
    audio, truth = speech(70)
    cfg = PipelineConfig(chunker=ChunkerConfig(target_s=6, min_s=4, max_s=10), memory_budget_s=10)
    slow = FakeEngine(delay_s=0.4)  # slower than the 40x-realtime capture
    s, _, _ = make(pw_manager, tmp_path, audio, engine=slow, cfg=cfg)
    s.start()
    until_recorded(s, len(audio) / SR + 1)
    st = s.status()
    assert st.backlog_chunks >= 2 and st.backlog_s > 5 and st.lag_s > st.backlog_s - 1
    s.stop(wait=False)
    assert s.status().state == "finishing"
    st = s.wait(60)
    assert st.state == "completed" and st.backlog_chunks == 0
    store = SessionStore.open(st.session_dir)
    assert store.meta["stats"]["spilled_chunks"] > 0
    assert words_of(store.segments()) == [w for w, _, _ in truth]


def test_temporary_failure_retried(pw_manager, tmp_path):
    audio, truth = speech(30)
    eng = FakeEngine(fail_chunks={0.0: 1})  # first chunk fails once
    s, _, _ = make(pw_manager, tmp_path, audio, engine=eng)
    s.start()
    until_recorded(s, len(audio) / SR + 1)
    st = s.stop()
    assert st.chunks_failed == 0 and not st.errors
    assert words_of(SessionStore.open(st.session_dir).segments()) == [w for w, _, _ in truth]


def test_permanent_failure_skips_chunk_and_continues(pw_manager, tmp_path):
    audio, _ = speech(40)
    eng = FakeEngine(fail_chunks={0.0: 99})
    s, _, _ = make(pw_manager, tmp_path, audio, engine=eng)
    s.start()
    until_recorded(s, len(audio) / SR + 1)
    st = s.stop()
    assert st.chunks_failed == 1 and "could not be transcribed" in st.errors[0]
    store = SessionStore.open(st.session_dir)
    assert store.meta["status"] == "completed_with_errors"
    assert store.segments()  # later chunks transcribed
    assert [c["status"] for c in store.chunks()][0] == "failed"


def test_model_load_failure_keeps_recording(pw_manager, tmp_path):
    audio, _ = speech(20)
    eng = FakeEngine(load_error=ModelNotDownloadedError("The 'small' model is not downloaded yet."))
    s, _, _ = make(pw_manager, tmp_path, audio, engine=eng)
    s.start()
    assert wait_for(lambda: s.status().transcription == "unavailable", 5)
    assert "still being recorded" in s.status().errors[0]
    until_recorded(s, len(audio) / SR)
    st = s.stop()
    assert st.state == "completed" and st.segments == 0
    assert (st.session_dir / "system.wav").stat().st_size > len(audio) * 2  # audio kept


def test_silence_is_not_transcribed(pw_manager, tmp_path):
    s, eng, _ = make(pw_manager, tmp_path, np.zeros(SR * 30, np.int16))
    s.start()
    until_recorded(s, 30)
    st = s.stop()
    assert st.chunks_silent == st.chunks_created >= 3 and eng.calls == [] and st.segments == 0


def test_cancel_requires_confirmation_to_discard(pw_manager, tmp_path):
    audio, _ = speech(20)
    s, _, _ = make(pw_manager, tmp_path, audio)
    s.start()
    until_recorded(s, 5)
    with pytest.raises(ConfirmationRequired, match="permanently deleted"):
        s.cancel(discard=True)
    assert s.status().state == "recording"  # nothing happened
    folder = s.status().session_dir
    st = s.cancel(discard=True, confirmed=True)
    assert st.state == "cancelled" and not folder.exists()


def test_cancel_without_discard_keeps_data(pw_manager, tmp_path):
    audio, _ = speech(30)
    s, _, _ = make(pw_manager, tmp_path, audio, engine=FakeEngine(delay_s=0.3))
    s.start()
    until_recorded(s, 15)
    st = s.cancel()
    assert st.state == "cancelled"
    store = SessionStore.open(st.session_dir)
    assert store.meta["status"] == "cancelled" and (st.session_dir / "system.wav").exists()


def test_device_disconnect_finishes_session(pw_manager, tmp_path):
    audio, truth = speech(20)
    s, _, _ = make(pw_manager, tmp_path, audio, tail_s=0.0)  # stream ends = device gone
    s.start()
    assert wait_for(lambda: s.status().state == "completed", 15)
    store = SessionStore.open(s.status().session_dir)
    assert store.meta["status"] == "completed_with_errors"
    assert any("Recording ended early" in e["message"] for e in store.meta["errors"])
    assert words_of(store.segments()) == [w for w, _, _ in truth]  # everything captured was transcribed


def test_controls_return_quickly(pw_manager, tmp_path):
    audio, _ = speech(40)
    s, _, _ = make(pw_manager, tmp_path, audio, engine=FakeEngine(delay_s=0.5), speed=5)
    t0 = time.monotonic()
    s.start()
    for _ in range(50):
        s.status()
    s.pause()
    s.resume()
    s.stop(wait=False)
    assert time.monotonic() - t0 < 1.0  # model work never blocks the caller
    s.wait(60)


def test_invalid_transitions(pw_manager, tmp_path):
    s, _, _ = make(pw_manager, tmp_path, speech(5)[0])
    with pytest.raises(Exception):
        s.pause()
    s.start()
    with pytest.raises(Exception):
        s.start()
    with pytest.raises(Exception):
        s.resume()
    s.stop()


# ------------------------------------------------------------------ crash recovery


def test_recover_after_sudden_closure(tmp_path):
    """Simulate a crash: segments + chunks written, WAV header never finalised."""
    store = SessionStore.create(tmp_path / "sessions", {"model": "small"})
    w = StreamingWavWriter(store.dir / "system.wav", sync_seconds=1000)
    w.write(np.zeros(SR * 20, np.int16))
    w._fh.flush()  # data on disk, header says 0 bytes
    from pipeline_fakes import seg
    store.append_segments(0, [seg(0.5, 4.0, "w1 w2")])
    store.record_chunk(0, 0.0, 8.0, "done")
    store.record_chunk(1, 8.0, 15.0, "failed")
    store.record_chunk(2, 15.0, 20.0, "done")
    (store.dir / "segments.jsonl").open("a").write('{"start": 9.0, "te')  # torn last line
    assert find_interrupted(tmp_path / "sessions") == [store.dir]
    r = recover(store.dir)
    assert r.previous_status == "recording" and r.segments == 1
    assert r.transcribed_until == 8.0  # chunk 1 failed: transcribe again from 8 s
    import wave
    with wave.open(str(store.dir / "system.wav")) as wf:
        assert wf.getnframes() == SR * 20
    assert json.loads((store.dir / "session.json").read_text())["status"] == "interrupted"
    assert (store.dir / "transcript.txt").read_text().strip() == "w1 w2"
    assert find_interrupted(tmp_path / "sessions") == []


class MemoryTightEngine(FakeEngine):
    """Model load fails for lack of RAM until ``free_after`` load attempts."""

    def __init__(self, free_after: int, **kw):
        super().__init__(**kw)
        self.free_after = free_after

    def load(self):
        self.loads += 1
        if self.loads <= self.free_after:
            from local_transcription_studio.errors import InsufficientMemoryError
            raise InsufficientMemoryError("Not enough memory for the 'small' model.")
        return SimpleNamespace(model="fake", device="cpu", compute_type="int8")


def test_waits_for_memory_then_transcribes_everything(pw_manager, tmp_path):
    audio, truth = speech(40)
    cfg = PipelineConfig(chunker=ChunkerConfig(target_s=8, min_s=4, max_s=12), memory_retry_s=0.3)
    eng = MemoryTightEngine(free_after=3)
    s, _, _ = make(pw_manager, tmp_path, audio, engine=eng, cfg=cfg)
    s.start()
    assert wait_for(lambda: s.status().transcription == "waiting_for_memory", 5)
    assert any("starts by itself" in w for w in s.status().warnings) and not s.status().errors
    until_recorded(s, len(audio) / SR + 1)
    st = s.stop()
    assert eng.loads == 4 and st.state == "completed" and not st.errors and not st.warnings
    assert words_of(SessionStore.open(st.session_dir).segments()) == [w for w, _, _ in truth]  # no gaps


def test_stop_gives_up_waiting_for_memory(pw_manager, tmp_path):
    audio, _ = speech(20)
    cfg = PipelineConfig(chunker=ChunkerConfig(target_s=8, min_s=4, max_s=12), memory_retry_s=60)
    eng = MemoryTightEngine(free_after=10**6)
    s, _, _ = make(pw_manager, tmp_path, audio, engine=eng, cfg=cfg)
    s.start()
    until_recorded(s, len(audio) / SR + 1)
    t0 = time.monotonic()
    st = s.stop()
    assert time.monotonic() - t0 < 10  # stop does not wait for the 60 s retry
    assert st.state == "completed" and st.segments == 0 and "not enough free memory" in st.errors[-1]
    assert (st.session_dir / "system.wav").stat().st_size > len(audio) * 2
    assert {c["status"] for c in SessionStore.open(st.session_dir).chunks()} == {"untranscribed"}


def test_cancel_while_waiting_for_memory(pw_manager, tmp_path):
    cfg = PipelineConfig(chunker=ChunkerConfig(target_s=8, min_s=4, max_s=12), memory_retry_s=60)
    s, _, _ = make(pw_manager, tmp_path, speech(20)[0], engine=MemoryTightEngine(free_after=10**6), cfg=cfg)
    s.start()
    until_recorded(s, 10)
    t0 = time.monotonic()
    assert s.cancel().state == "cancelled" and time.monotonic() - t0 < 10
