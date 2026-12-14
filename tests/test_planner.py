"""Dialogue preservation, budget allocation and waveform-aware edit boundaries."""

import json
import shutil
import subprocess

import pytest
from pydantic import ValidationError

from jolt import engine
from jolt.model import FPS, Edit
from jolt.planner import Range, Request, plan


def mark(start, end, file="a.mp4"):
    return Range(file=file, start=start, end=end)


@pytest.fixture
def silent(tmp_path, monkeypatch):
    for name in ("a.mp4", "b.mov"):
        (tmp_path / name).touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"duration": 10.01, "width": 320, "has_audio": False}
    )
    return tmp_path


def test_fits_budget_with_setup_and_reactions(silent):
    request = Request(ranges=[mark(5, 6), mark(1, 2, "b.mov")], target_seconds=5.01)
    result = plan(silent, request)
    assert result == plan(silent, request)
    edit = Edit.model_validate(json.loads(json.dumps(result["edit"])))
    assert edit.output == "rough-cut.mp4"
    assert edit.frames == 150
    assert result["duration"] == 5
    assert result["slack_seconds"] == pytest.approx(0.01)
    assert any("slack" in s for s in result["diagnostics"])
    assert len(edit.cues) == 2
    for anchor, clip, cue, line in zip(
        result["anchors"], edit.clips, edit.cues, request.ranges, strict=True
    ):
        assert line.file == clip.file == anchor["file"]
        assert clip.start < line.start < line.end < clip.start + clip.duration
        assert anchor["end"] - anchor["start"] == pytest.approx(line.end - line.start)
        assert cue.at >= anchor["end"] + 0.0999
        for other in result["anchors"]:
            assert cue.at + cue.duration <= other["start"] or cue.at >= other["end"]
    assert not (silent / edit.output).exists()


def test_overlaps_aliases_and_reversed_order(silent):
    (silent / "alias.mp4").symlink_to(silent / "a.mp4")
    ranges = [mark(5, 6), mark(0.7, 2), mark(4.45, 5.01, "alias.mp4"), mark(5, 6), mark(3, 4)]
    result = plan(silent, Request(ranges=ranges, target_seconds=14, sounds=False))
    edit = Edit.model_validate(result["edit"])
    assert len(edit.clips) == 3
    assert not edit.cues
    third, first, second = edit.clips
    assert first.start + first.duration <= second.start + 1e-8
    assert second.start + second.duration <= third.start + 1e-8
    assert {a["range_index"] for a in result["anchors"]} == set(range(5))
    for anchor in result["anchors"]:
        mark_in = ranges[anchor["range_index"]]
        cursor = 0
        for clip in edit.clips:
            if cursor <= anchor["start"] < cursor + clip.duration:
                assert clip.start + anchor["start"] - cursor == pytest.approx(mark_in.start)
                assert clip.start + anchor["end"] - cursor == pytest.approx(mark_in.end)
                break
            cursor += clip.duration
        else:
            pytest.fail("Orphaned anchor")


def test_frame_rounding_and_no_room_for_sounds(silent):
    req = Request(ranges=[mark(1.001, 1.101)], target_seconds=0.134)
    result = plan(silent, req)
    assert result["duration"] == 4 / FPS
    assert result["edit"]["clips"][0]["start"] == 1
    assert result["anchors"][0]["start"] == 0.001
    assert result["anchors"][0]["end"] == 0.101
    assert not result["edit"]["cues"]
    with pytest.raises(ValueError, match="at least 4 frames"):
        plan(silent, Request(ranges=req.ranges, target_seconds=0.133))


def test_short_merged_marks_and_last_subframe(silent):
    result = plan(
        silent,
        Request(ranges=[mark(0, 0.04), mark(0.039, 0.05), mark(10, 10.01)], target_seconds=0.2),
    )
    edit = Edit.model_validate(result["edit"])
    assert edit.frames == 6
    assert edit.clips[-1].start + edit.clips[-1].duration == pytest.approx(10.01)
    assert result["anchors"][-1]["end"] == 0.2


def test_invalid_inputs(silent):
    with pytest.raises(ValidationError):
        mark(2, 2)
    with pytest.raises(ValidationError):
        Request(ranges=[], target_seconds=1)
    with pytest.raises(ValueError, match="beyond"):
        plan(silent, Request(ranges=[mark(1, 11)], target_seconds=20))
    with pytest.raises(ValueError, match="relative"):
        plan(silent, Request(ranges=[mark(1, 2, "../a.mp4")], target_seconds=2))
    with pytest.raises(ValueError, match="at least 90 frames"):
        plan(silent, Request(ranges=[mark(0, 2), mark(5, 6)], target_seconds=2))


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_snap_to_quiet_edges_in_real_media(tmp_path):
    # The unadjusted 0.5 and 2.5 second cuts land on a tone. Silence is
    # available exactly three frames inward from each side.
    path = tmp_path / "tone.mov"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=160x160:rate=30:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
            "-af",
            "volume=0:enable='between(t,0.56,0.62)+between(t,2.36,2.42)'",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    result = plan(
        tmp_path, Request(ranges=[mark(1, 2, path.name)], target_seconds=2, setup=0.5, reaction=0.5)
    )
    edit = Edit.model_validate(result["edit"])
    clip = edit.clips[0]
    assert 0.55 < clip.start <= 0.65
    assert 2.35 < clip.start + clip.duration <= 2.45
    assert result["anchors"][0]["start"] == pytest.approx(1 - clip.start)
    assert result["anchors"][0]["end"] == pytest.approx(2 - clip.start)
    assert engine.render(tmp_path, edit)["duration"] == result["duration"]


@pytest.mark.parametrize("style", ["clean", "playful", "troll", "cinema"])
def test_styles_never_cover_protected_lines(silent, style):
    result = plan(
        silent,
        Request(
            ranges=[mark(1.5, 2.0), mark(4.5, 5.0), mark(7.5, 8.0)], target_seconds=9, style=style
        ),
    )
    edit = Edit.model_validate(result["edit"])
    assert (not edit.cues) == (style == "clean")
    if style == "troll":
        assert len(edit.cues) > len(edit.clips)
    for c in edit.cues:
        for span in result["anchors"]:
            assert c.at + c.duration <= span["start"] or c.at >= span["end"]


def test_cue_catalogue():
    from typing import get_args

    from jolt.model import DURATIONS, Sound

    assert len(DURATIONS) == 44
    assert set(get_args(Sound)) == set(DURATIONS)
