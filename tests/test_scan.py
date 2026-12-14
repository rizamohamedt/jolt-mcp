"""Synthetic audio tests for the bounded highlight scanner."""

import io
import json
import shutil

import numpy as np
import pytest
from scipy.io import wavfile

from jolt import engine
from jolt.scan import _rank, scan

FFMPEG = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)


def tone(t, freq=260):
    return np.sin(2 * np.pi * freq * t)


def pcm(data):
    return (data * 32000).astype("<i2")


@FFMPEG
def test_repeated_bursts_outscore_single_peak_across_block_boundary(tmp_path):
    # The cluster crosses the 20-second decode boundary and the last event is
    # inside the final partial block. Include a louder isolated digital click.
    rate = 16000
    t = np.arange(rate * 42) / rate
    data = 0.02 * tone(t)
    data[rate] = 0.99
    data += 0.55 * tone(t, 600) * (t >= 6) * (t < 6.4)
    for when in (19.6, 20, 20.4):
        data += 0.28 * tone(t, 1100) * (t >= when) * (t < when + 0.2)
    data += 0.15 * tone(t, 1400) * (t >= 41.4) * (t < 41.8)
    wavfile.write(tmp_path / "test.wav", rate, pcm(data))

    picks = scan(tmp_path, "test.wav")
    assert len(picks) == 3
    assert 19.6 < picks[0]["time"] < 20.6
    assert "cluster" in picks[0]["reason"]
    assert 6 < picks[1]["time"] < 6.4
    assert 41.4 < picks[2]["time"] < 41.8
    assert picks[0]["rms_db"] < picks[1]["rms_db"]
    assert 1 >= picks[0]["score"] > picks[1]["score"] > picks[2]["score"] > 0
    assert scan(tmp_path, "test.wav", 2) == picks[:2]
    assert len(list(tmp_path.iterdir())) == 1
    json.dumps(picks, allow_nan=False)


def test_silence_noise_and_regular_beats_do_not_fill_the_quota():
    t = np.arange(8000 * 42) / 8000
    hum = 0.05 * tone(t)
    hum[20000] = 0.95
    for data in (
        t * 0,
        hum,
        0.04 * np.random.default_rng(9).normal(size=len(t)),
        hum + 0.3 * tone(t, 1200) * (t % 2 < 0.2),
    ):
        assert _rank(io.BytesIO(pcm(data).tobytes()), 10) == []


def test_frequency_shift_and_spacing():
    t = np.arange(8000 * 32) / 8000
    change = ((t > 4) & (t < 4.4)) | ((t > 6) & (t < 6.3)) | ((t > 15) & (t < 15.5))
    data = np.where(change, tone(t, 1450), tone(t)) * 0.07
    picks = _rank(io.BytesIO(pcm(data).tobytes()), 12)
    assert len(picks) == 2
    early, late = sorted(p["time"] for p in picks)
    assert 4 < early < 6.3 and 15 < late < 15.5
    assert all("frequency" in p["reason"] for p in picks)


def test_stream_reads_are_bounded_and_position_survives_many_blocks():
    class VirtualStream:
        """Generate 30 minutes on demand, without materialising a recording."""

        position = 0

        def read(self, size=-1):
            assert 0 < size <= 320000
            if self.position >= 1800 * 16000:
                return b""
            self.position += size
            if self.position == 1800 * 16000:
                last = pcm(tone(np.arange(4000) / 8000) * 0.45).tobytes()
                return bytes(size - len(last)) + last
            return bytes(size)

    picks = _rank(VirtualStream(), 1)
    assert len(picks) == 1 and 1799.5 < picks[0]["time"] < 1800


def test_input_limits_and_missing_audio(tmp_path, monkeypatch):
    (tmp_path / "clip.mp4").touch()
    info = {"has_audio": False, "duration": 1}
    monkeypatch.setattr(engine, "_inspect", lambda _: (info, 0))
    assert scan(tmp_path, "clip.mp4") == []
    with pytest.raises(ValueError, match="relative"):
        scan(tmp_path, "../clip.mp4")
    for bad in (0, True, 1.2, 101):
        with pytest.raises(ValueError, match="count"):
            scan(tmp_path, "clip.mp4", bad)
    info.update(has_audio=True, duration=12 * 3600 + 0.1)
    with pytest.raises(ValueError, match="twelve hours"):
        scan(tmp_path, "clip.mp4")
