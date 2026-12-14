"""Validate preview audio and the boundary between library cues and user media."""

import base64
import io
import wave

import numpy as np
import pytest
from scipy.io import wavfile

from jolt import foley, reactions, score
from jolt.audition import _previews, audition
from jolt.model import DURATIONS, RATE


@pytest.fixture(autouse=True)
def fresh_cache():
    _previews.cache_clear()
    yield
    _previews.cache_clear()


def samples(result):
    assert set(result) == {"sound", "mimeType", "data", "duration"}
    assert result["mimeType"] == "audio/wav"
    raw = base64.b64decode(result["data"], validate=True)
    with wave.open(io.BytesIO(raw), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16_000
        assert result["duration"] == wav.getnframes() / 16000
        assert 0 < result["duration"] <= 3
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def test_reaction_preview_is_selective_and_cached(monkeypatch):
    calls = []
    generate = reactions.generate

    def track(folder, wanted):
        calls.append(wanted.copy())
        generate(folder, wanted)

    def unexpected(folder):
        pytest.fail("Should not render other sound families")

    monkeypatch.setattr(reactions, "generate", track)
    monkeypatch.setattr(foley, "generate", unexpected)
    monkeypatch.setattr(score, "generate", unexpected)
    preview = audition("boing")
    assert preview["sound"] == "boing"
    assert preview["duration"] == DURATIONS["boing"]
    pcm = samples(preview)
    assert np.std(pcm) > 200 and pcm[-1] == 0
    preview["data"] = "changed by caller"
    np.testing.assert_array_equal(samples(audition("boing")), pcm)
    assert calls == [{"boing"}]


def test_capped_music_downmix_fade_and_batch_cache(monkeypatch):
    calls = []

    def generate(folder):
        calls.append(folder)
        signal = np.zeros((4 * RATE, 2), np.int16)
        signal[:, 1] = 16000
        wavfile.write(folder / "loop.wav", RATE, signal)
        wavfile.write(folder / "rhythm.wav", RATE, -signal)

    monkeypatch.setattr(score, "generate", generate)
    pcm = samples(audition("loop"))
    assert len(pcm) == 48000
    assert pcm[100] == pytest.approx(8000, abs=2)
    assert pcm[-81] == pytest.approx(8000, abs=2)
    assert pcm[-41] == pytest.approx(8000 * 40 / 79, abs=2)
    assert pcm[-1] == 0
    assert samples(audition("rhythm"))[100] == pytest.approx(-8000, abs=2)
    assert len(calls) == 1
    assert not calls[0].exists()


def test_foley_family_only(monkeypatch):
    def unexpected(*args):
        pytest.fail("Should only render foley")

    monkeypatch.setattr(reactions, "generate", unexpected)
    monkeypatch.setattr(score, "generate", unexpected)
    assert len(samples(audition("cinema"))) == 48000
    assert len(samples(audition("dishoom"))) == round(16000 * DURATIONS["dishoom"])


@pytest.mark.parametrize(
    "name", ["../loop", "voice.wav", "score", "foley", "https://invalid.example/boom", "", None, []]
)
def test_library_names_only(name, monkeypatch):
    def unexpected(*args):
        pytest.fail("Invalid names must be rejected before synthesis")

    monkeypatch.setattr(reactions, "generate", unexpected)
    monkeypatch.setattr(score, "generate", unexpected)
    monkeypatch.setattr(foley, "generate", unexpected)
    with pytest.raises(ValueError, match="Unknown built-in sound"):
        audition(name)
