"""Verify visual-only candidates with generated footage and bounded scans."""

import shutil
import subprocess

import pytest

from jolt import engine
from jolt.scene import changes


@pytest.fixture
def video(tmp_path):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("FFmpeg required")

    def create(filters):
        file = tmp_path / "silent clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                filters,
                "-c:v",
                "libx264",
                "-an",
                str(file),
            ],
            check=True,
        )
        return file.name

    return create


def test_ranks_visual_changes_without_audio(tmp_path, video):
    name = video(
        "color=black:size=160x90:r=10:d=10,"
        "drawbox=color=blue:t=fill:enable='gte(t,1)',"
        "drawbox=color=white:t=fill:enable='gte(t,5)',"
        "drawbox=color=black:t=fill:enable='gte(t,6)',"
        "drawbox=color=yellow:t=fill:enable='gte(t,9)'"
    )
    assert not engine.probe(tmp_path, name)["has_audio"]
    found = changes(tmp_path, name)
    assert [p["time"] for p in found] == [6, 9, 1]
    assert 0 < found[1]["score"] < found[0]["score"] <= 1
    assert all(p["reason"] for p in found)
    assert changes(tmp_path, name, 1) == found[:1]
    assert list(tmp_path.iterdir()) == [tmp_path / name]


def test_small_area_change_and_sampling_time(tmp_path, video):
    name = video(
        "color=black:size=160x90:r=10:d=4,drawbox=w=40:h=22:color=white:t=fill:enable='gte(t,1.2)'"
    )
    [pick] = changes(tmp_path, name)
    assert pick["time"] == 1.5
    assert "Localized" in pick["reason"]
    assert 0 < pick["score"] < 0.4


@pytest.mark.parametrize("duration", [0.2, 3])
def test_static_and_single_frame_sample(tmp_path, video, duration):
    name = video(f"color=yellow:size=160x90:r=10:d={duration}")
    assert changes(tmp_path, name) == []


def test_limits_and_absent_video(tmp_path, monkeypatch):
    for count in (0, 101, 1.5, True):
        with pytest.raises(ValueError, match="count"):
            changes(tmp_path, "clip.mp4", count)
    with pytest.raises(ValueError, match="relative"):
        changes(tmp_path, "../clip.mp4")
    file = tmp_path / "clip.mp4"
    file.touch()
    info = {"width": 320, "duration": 43201}
    monkeypatch.setattr(engine, "_inspect", lambda path: (info, 0))
    monkeypatch.setattr(engine, "_run", lambda *_: pytest.fail("Unexpected decode"))
    with pytest.raises(ValueError, match="twelve hours"):
        changes(tmp_path, file.name)
    info.update(width=0, duration=20)
    assert changes(tmp_path, file.name) == []
