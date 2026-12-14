"""Small synthetic fixtures exercise the full local render path."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from jolt import foley, score
from jolt.engine import moments, probe, render
from jolt.model import RATE, Clip, Cue, Edit

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-n", *args])


@pytest.fixture
def root(tmp_path):
    # The blue strip goes away with a centered 2x crop. The center changes
    # from red to green after one second, making off-by-one cuts observable.
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=red:size=320x160:r=30:d=2,drawbox=color=lime:t=fill:enable='gte(t,1)',"
        "drawbox=x=0:y=0:w=64:h=160:color=blue:t=fill",
        "-c:v",
        "libx264",
        tmp_path / "strip one.mp4",
    )
    ffmpeg(
        "-i",
        tmp_path / "strip one.mp4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:duration=2",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        tmp_path / "tone.mov",
    )
    return tmp_path


def sound(file):
    raw = ffmpeg("-i", file, "-map", "0:a:0", "-f", "f32le", "-")
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def test_frame_accurate_cuts_aspect_gain_and_silence(root):
    assert probe(root, "strip one.mp4") == {
        "width": 320,
        "height": 160,
        "duration": 2,
        "has_audio": False,
    }
    assert moments(root, "strip one.mp4") == []
    spec = Edit(
        output="movie.mp4",
        width=160,
        height=160,
        clips=[
            Clip(file="strip one.mp4", start=0.50, duration=0.50),
            Clip(file="tone.mov", start=1, duration=0.50, zoom=2),
            Clip(file="tone.mov", start=1.50, duration=0.50, gain_db=-6),
            Clip(file="tone.mov", start=0.50, duration=0.50, mute=True),
        ],
    )
    assert render(root, spec) == {"output": "movie.mp4", "width": 160, "height": 160, "duration": 2}
    assert probe(root, "movie.mp4")["has_audio"]
    movie = root / spec.output
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-of",
                "json",
                "-show_entries",
                "stream=codec_name,r_frame_rate,channels,sample_rate",
                movie,
            ]
        )
    )
    video, audio = info["streams"]
    assert (video["codec_name"], video["r_frame_rate"]) == ("h264", "30/1")
    assert (audio["codec_name"], audio["channels"], audio["sample_rate"]) == ("aac", 2, "48000")
    pixels = ffmpeg("-i", movie, "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    frames = np.frombuffer(pixels, np.uint8).reshape(-1, 160, 160, 3)
    assert len(frames) == 60
    assert frames[:, :36].max() < 8
    assert frames[14, 80, 80, 0] > 240
    assert frames[15, 80, 80, 1] > 240
    assert frames[14, 80, 10, 2] > 240
    assert frames[15, 80, 10, 1] > 240
    levels = [float(np.std(part[2400:-2400])) for part in np.split(sound(movie)[: RATE * 2], 4)]
    assert levels[0] < 0.0001 and levels[3] < 0.0001
    assert levels[1] > 0.02 and levels[2] / levels[1] == pytest.approx(0.50, abs=0.035)
    assert not list(root.glob(".jolt-*"))
    with pytest.raises(FileExistsError):
        render(root, spec)


def test_moments_spaced_and_silent(tmp_path):
    wav = tmp_path / "beeps.wav"
    x = np.zeros(RATE * 9, np.int16)
    wavfile.write(wav, RATE, x)
    assert moments(tmp_path, wav.name) == []
    for sec, level in [(1, 25000), (2, 20000), (6, 16000), (8, 7000)]:
        x[sec * RATE : sec * RATE + RATE // 5] = level
    wavfile.write(wav, RATE, x)
    result = moments(tmp_path, wav.name)
    assert [m["time"] for m in result] == [1.1, 6.1]
    assert result[0]["rms_db"] > result[1]["rms_db"]
    assert moments(tmp_path, wav.name, 1) == result[:1]
    with pytest.raises(ValueError):
        moments(tmp_path, wav.name, 0)


def test_cues_offset_duck_repeat_and_soundtrack(root, monkeypatch):
    # Isolate music on the right and the replacement voice on the left.
    track = np.zeros((RATE * 2, 2), np.int16)
    track[:, 0] = np.sin(np.arange(RATE * 2) * (2 * np.pi * 220 / RATE)) * 12000
    wavfile.write(root / "voice.wav", RATE, track)

    def generate(directory):
        tone = np.zeros((RATE // 4, 2), np.int16)
        tone[RATE // 8 :, 1] = np.sin(np.arange(RATE // 8) * (2 * np.pi * 550 / RATE)) * 16000
        wavfile.write(directory / "loop.wav", RATE, tone)

    monkeypatch.setattr(score, "generate", generate)
    monkeypatch.setattr(foley, "generate", lambda _dir: pytest.fail("unused foley generated"))
    edit = Edit(
        output="mix.mp4",
        width=160,
        height=160,
        soundtrack="voice.wav",
        clips=[Clip(file="tone.mov", duration=2)],
        cues=[
            Cue(sound="loop", at=0, gain_db=-6, offset=0.125, duration=1),
            Cue(sound="loop", at=1, gain_db=-6, offset=0.125, duration=1, duck=False),
        ],
    )
    render(root, edit)
    samples = sound(root / edit.output)
    assert 0.20 < samples[:RATE, 0].std() < 0.32
    right = samples[:, 1]
    assert np.std(right[7000:10000]) < 0.001
    assert np.std(right[1800:4600]) > 0.02
    assert np.std(right[26200:28400]) == pytest.approx(0.043, abs=0.01)
    assert np.std(right[RATE + 1800 : RATE + 4600]) == pytest.approx(0.17, abs=0.02)


def test_real_foley_on_silent_video(root):
    edit = Edit(
        output="ping.mp4",
        width=160,
        height=160,
        clips=[Clip(file="strip one.mp4", duration=1.5)],
        cues=[Cue(sound="coin", at=0.4)],
    )
    render(root, edit)
    samples = sound(root / edit.output)
    assert np.max(np.abs(samples[: RATE // 3])) < 0.0001
    assert np.max(np.abs(samples[RATE // 2 :])) > 0.001


def test_paths_and_out_of_bounds_cuts(root):
    (root / "fake.mp4").write_text("ffconcat version 1.0\nfile 'tone.mov'\n")
    for name in ("fake.mp4", "../tone.mov", "https://invalid.example/tone.mov"):
        with pytest.raises(ValueError):
            probe(root, name)
    with pytest.raises(ValueError):
        render(root, Edit(output="no.mp4", clips=[Clip(file="tone.mov", start=1.5, duration=1)]))
    assert not (root / "no.mp4").exists()


def test_fractional_cuts_preserve_frame_boundaries(root):
    edit = Edit(
        output="cuts.mp4",
        width=160,
        height=160,
        clips=[Clip(file="strip one.mp4", start=0.00001, duration=0.134) for _ in range(6)],
    )
    render(root, edit)
    assert probe(root, "cuts.mp4")["duration"] == pytest.approx(24 / 30, abs=0.00002)
