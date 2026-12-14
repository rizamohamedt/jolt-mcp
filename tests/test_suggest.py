"""Automatic rough cuts use audio only to nominate reviewable ranges."""

import json
import shutil
import subprocess

import pytest

from jolt import engine, planner
from jolt.model import FPS, Edit
from jolt.suggest import suggest


@pytest.fixture
def video(tmp_path, monkeypatch):
    (tmp_path / "source.mp4").touch()
    info = {"duration": 120.08, "width": 320, "has_audio": True}
    peaks = [
        {"time": t, "rms_db": -i - 5} for i, t in enumerate([15, 18, 21, 24, 2, 35, 78, 96, 120.08])
    ]
    monkeypatch.setattr(engine, "probe", lambda *_: info)
    monkeypatch.setattr(engine, "moments", lambda root, file, count: peaks[:count])
    monkeypatch.setattr(planner, "_quiet_move", lambda *_: 0)
    return tmp_path, info, peaks


def test_reviewable_chronological_plan_and_replan(video):
    root, _, _ = video
    result = suggest(root, "source.mp4")
    assert result == suggest(root, "source.mp4")
    assert result["requires_review"]
    assert "loudness" in result["note"].lower() and "approve" in result["note"]
    request = planner.Request.model_validate(json.loads(json.dumps(result["request"])))
    edit = Edit.model_validate(result["edit"])
    assert request.output == edit.output == "highlights.mp4"
    assert edit.cues
    assert [p["time"] for p in result["candidates"]] == [2, 15, 35, 78, 96]
    assert len(request.ranges) == len(result["anchors"]) == 5
    assert result["duration"] == 30
    for key, value in planner.plan(root, request).items():
        assert result[key] == value
    for anchor in result["anchors"]:
        index = anchor["range_index"]
        mark = request.ranges[index]
        assert mark.start <= result["candidates"][index]["time"] <= mark.end
        assert 0 <= anchor["start"] < anchor["end"] <= result["duration"]
    assert list(root.iterdir()) == [root / "source.mp4"]


def test_budget_changes_selection_and_context(video):
    root, _, _ = video
    short = suggest(root, "source.mp4", 1.12, "clean", "quiet.mp4")
    assert short["duration"] == 33 / FPS
    assert short["candidates"] == [{"time": 15, "rms_db": -5}]
    assert short["edit"]["output"] == "quiet.mp4"
    assert short["request"]["style"] == "clean"
    assert not short["edit"]["cues"]
    long = suggest(root, "source.mp4", 12, "troll")
    assert len(long["candidates"]) == 2
    assert long["request"]["setup"] > short["request"]["setup"]
    assert long["edit"]["cues"]


@pytest.mark.parametrize("duration,target", [(0.11, 0.1), (1.08, 0.19), (10.08, 600)])
def test_partial_frame_peak_at_end(video, duration, target):
    root, info, peaks = video
    info["duration"] = duration
    peaks[:] = [{"time": duration, "rms_db": -6}]
    result = suggest(root, "source.mp4", target)
    edit = Edit.model_validate(result["edit"])
    assert edit.frames / FPS <= min(target, duration)
    assert len(edit.clips) == 1
    clip = edit.clips[0]
    assert clip.start + clip.duration == pytest.approx(duration)


def test_long_recording_with_sparse_sound(video, monkeypatch):
    root, info, _ = video
    info["duration"] = 1800

    def scan(root, file, count):
        assert 1 <= count <= 100
        return [{"time": 500, "rms_db": -20}]

    monkeypatch.setattr(engine, "moments", scan)
    result = suggest(root, "source.mp4", 600)
    assert len(result["anchors"]) == 1
    assert result["duration"] < 15


def test_silence_audio_only_or_too_short(video):
    root, info, peaks = video
    peaks.clear()
    with pytest.raises(ValueError, match="No audible peaks"):
        suggest(root, "source.mp4")
    info["has_audio"] = False
    with pytest.raises(ValueError, match="no audio track"):
        suggest(root, "source.mp4")
    info["duration"] = 0.09
    with pytest.raises(ValueError, match="too short"):
        suggest(root, "source.mp4")
    info["width"] = 0
    with pytest.raises(ValueError, match="Choose a video"):
        suggest(root, "source.mp4")


@pytest.mark.parametrize(
    "invalid",
    [
        {"style": "quick"},
        {"target_seconds": 0.09},
        {"target_seconds": 601},
        {"target_seconds": float("nan")},
        {"output": "../oops.mp4"},
        {"output": "source.mp4"},
    ],
)
def test_bad_arguments_fail_before_scan(video, monkeypatch, invalid):
    root, _, _ = video
    monkeypatch.setattr(engine, "moments", lambda *a, **kw: pytest.fail("scanned audio"))
    with pytest.raises(ValueError, match="Choose"):
        suggest(root, "source.mp4", **invalid)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_real_scan_and_quiet_edges(tmp_path):
    video = tmp_path / "tone.mov"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=160x160:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=4",
            "-af",
            "volume=0:enable='lt(t,2)+gt(t,2.2)'",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(video),
        ],
        check=True,
    )
    result = suggest(tmp_path, video.name, 2)
    assert 2 <= result["candidates"][0]["time"] <= 2.2
    assert 1.5 <= result["duration"] <= 2
    assert list(tmp_path.iterdir()) == [video]
