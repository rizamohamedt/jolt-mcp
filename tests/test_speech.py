"""Speech edge timing, abstentions and per-recording state."""

import io
import sys
import wave

import numpy as np
import pytest

from jolt import speech


def starts(prob, rapid=True, count=3):
    return speech._starts(np.array(prob, dtype=np.float32), count, rapid=rapid)


def test_no_fabricated_onset_for_silence_mid_line_or_clicks():
    for prob in ([], [1] * 10, [0] * 128, [1] * 128, [0] * 32 + [1, 1] + [0] * 32):
        assert starts(prob) == []
    # Do not promote a brief dip within a word.
    assert starts([1] * 50 + [0] * 3 + [1] * 32) == []


def test_rank_pause_then_voice_and_preserve_timing():
    prob = [0] * 40 + [0.75] * 40 + [0] * 40 + [1] * 40
    picks = starts(prob)
    assert [p["time"] for p in picks] == [3.84, 1.28]
    assert [p["score"] for p in picks] == [0.75, 0.73125]
    assert starts(prob, rapid=False) == starts(prob, count=1) == picks[:1]


def test_rapid_nms_and_deterministic_ties():
    # Two equal edges 32 frames apart are too close even in rapid mode.
    prob = ([0] * 16 + [1] * 16) * 3
    assert [p["time"] for p in starts(prob)] == [0.512, 2.56]


def test_recurrent_state_and_audio_history_reset_on_each_file(monkeypatch):
    class Session:
        def run(self, names, inputs):
            assert names is None and inputs["sr"] == 16000
            state = inputs["state"]
            audio = inputs["input"][0]
            assert state.shape == (2, 1, 128)
            assert audio.shape == (576,)
            if not state.any():
                assert not audio[:64].any()
                assert np.all(audio[64:] == 0.5)
            else:
                assert np.all(state == 1) and np.all(audio[:64] == 0.5)
                assert audio[64] == -1 and not audio[65:].any()
            return state[0, :, :1], state + 1

    session = Session()
    monkeypatch.setattr(speech, "_session", lambda: session)
    raw = np.array([16384] * 512 + [-32768], dtype="<i2").tobytes()
    for _ in range(2):
        assert list(speech._probabilities(io.BytesIO(raw))) == [0, 1]


def test_helpful_error_without_optional_dependency(monkeypatch):
    speech._session.cache_clear()
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError, match="--extra speech"):
        speech._session()


def test_bundled_model_on_silent_stereo(tmp_path):
    pytest.importorskip("onnxruntime")
    with wave.open(str(tmp_path / "silent.wav"), "wb") as audio:
        audio.setparams((2, 2, 44100, 0, "NONE", ""))
        audio.writeframes(bytes(2 * 2 * 44100))
    assert speech.scan(tmp_path, "silent.wav") == []
    assert speech._session().get_providers() == ["CPUExecutionProvider"]


def test_window_context_keeps_one_copy_of_each_frame(monkeypatch):
    calls = []

    class Segmenter:
        def run(self, names, inputs):
            wave = inputs["input_values"]
            calls.append(wave.shape[-1])
            # 0.25 probability of an empty speaker set throughout the file.
            return [np.full((1, 600, 7), np.log(0.25), dtype=np.float32)]

    monkeypatch.setattr(speech, "_session", lambda model: Segmenter())
    expected = np.arange(16000 * 17 + 3, dtype="<i2").tobytes()
    segments = []
    frames = list(speech._windows(io.BytesIO(expected), segments))
    assert b"".join(frames) == expected
    assert calls == [144000, 160000, 32003]
    assert len(np.concatenate(segments)) == len(frames)
    assert np.allclose(np.concatenate(segments), 0.75)


def test_alignment_compensates_only_for_causal_lag(monkeypatch):
    def windows(stream, segments):
        segments.append(np.r_[np.zeros(10), np.ones(20)])
        yield None

    def causal(frames):
        list(frames)
        yield from np.r_[np.zeros(13), np.ones(17)]

    monkeypatch.setattr(speech, "_windows", windows)
    monkeypatch.setattr(speech, "_silero", causal)
    trace = speech._activity(None)
    assert np.allclose(trace, np.r_[np.zeros(10), np.ones(20)])
    assert speech._starts(trace, 1, rapid=True)[0]["time"] == 0.32
