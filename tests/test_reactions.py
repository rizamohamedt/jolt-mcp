"""The published cue metadata and selectively rendered audio must agree."""

from hashlib import sha256

import numpy as np
import pytest
from scipy.io import wavfile

from jolt import engine, foley, reactions, score
from jolt.model import DURATIONS, RATE, Clip, Cue, Edit


def test_registered_stereo_cues_match_registry(tmp_path):
    requested = set(reactions.DURATIONS)
    assert len(requested) == 26
    assert reactions.HINTS.keys() == requested
    reactions.generate(tmp_path, requested)
    assert {p.name for p in tmp_path.iterdir()} == {f"{k}.wav" for k in requested}
    hashes = set()
    for name, duration in reactions.DURATIONS.items():
        assert reactions.HINTS[name].strip()
        assert DURATIONS[name] == duration
        assert Cue(sound=name, at=0, duration=duration).sound == name
        rate, pcm = wavfile.read(tmp_path / f"{name}.wav")
        assert rate == RATE == 48000
        assert pcm.dtype == np.int16
        assert pcm.shape == (round(duration * rate), 2)
        assert not pcm[0].any() and not pcm[-1].any()
        assert not np.array_equal(pcm[:, 0], pcm[:, 1])
        peak = np.abs(pcm.astype(float)).max() / 32768
        assert 20 * np.log10(peak) == pytest.approx(-1, abs=0.05), name
        assert np.std(pcm[: rate // 20]) > 100, name
        hashes.add(sha256(pcm.tobytes()).digest())
    assert len(hashes) == len(requested)


def test_selection_determinism_and_unrelated_files(tmp_path):
    subset = tmp_path / "subset"
    reactions.generate(subset, {"boing", "dialup", "laugh", "loop", "coin", "../unrelated"})
    names = {"boing.wav", "dialup.wav", "laugh.wav"}
    assert {p.name for p in subset.iterdir()} == names
    assert not (tmp_path / "unrelated.wav").exists()
    preserved = subset / "coin.wav"
    preserved.write_bytes(b"unchanged")
    reactions.generate(subset, {"coin", "unknown"})
    assert preserved.read_bytes() == b"unchanged"
    reactions.generate(tmp_path, set(reactions.DURATIONS))
    for name in names:
        assert (tmp_path / name).read_bytes() == (subset / name).read_bytes()


def test_only_selected_synthesizers_run(tmp_path, monkeypatch):
    def unexpected(_folder):
        pytest.fail("Rendered an unrequested sound family")

    monkeypatch.setattr(foley, "generate", unexpected)
    monkeypatch.setattr(score, "generate", unexpected)
    edit = Edit(
        output="output.mp4",
        clips=[Clip(file="frame.mp4", duration=2)],
        cues=[
            Cue(sound="scratch", at=0.5),
            Cue(sound="scratch", at=1.2, offset=0.1, duration=0.3),
        ],
    )
    layers = engine._cues(edit, tmp_path)
    assert len(layers) == 2
    assert layers[0][3] is layers[1][3]
    assert layers[1][:3] == (round(1.2 * RATE), round(0.3 * RATE), round(0.1 * RATE))
    assert [p.name for p in tmp_path.iterdir()] == ["scratch.wav"]
