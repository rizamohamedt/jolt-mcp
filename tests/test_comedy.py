"""Directable comic timing on top of the existing frame-accurate planner."""

import shutil
import subprocess

import pytest
from pydantic import ValidationError

from jolt import engine
from jolt.model import DURATIONS, FPS, Edit
from jolt.planner import Range, Request, plan


def line(file="one.mp4", start=2, end=3, **options):
    return Range(file=file, start=start, end=end, **options)


@pytest.fixture
def cut(tmp_path, monkeypatch):
    for file in ("one.mp4", "two.mov"):
        (tmp_path / file).touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"width": 160, "duration": 20, "has_audio": False}
    )

    def draft(*ranges, style="troll", target_seconds=15, **options):
        request = Request(ranges=ranges, style=style, target_seconds=target_seconds, **options)
        result = plan(tmp_path, request)
        assert result == plan(tmp_path, Request.model_validate_json(request.model_dump_json()))
        edit = Edit.model_validate(result["edit"])
        assert edit.frames <= target_seconds * FPS
        for cue in edit.cues:
            assert cue.duck and cue.at + cue.duration <= result["duration"]
            for span in result["anchors"]:
                assert (
                    cue.at + cue.duration <= span["start"] - 0.099 or cue.at >= span["end"] + 0.099
                )
        return edit, result

    return draft


def test_optional_fields_and_wire_format():
    assert line().model_dump() == {"file": "one.mp4", "start": 2, "end": 3}
    for mode in ("validation", "serialization"):
        schema = Range.model_json_schema(mode=mode)
        assert schema["required"] == ["file", "start", "end"]
        fields = schema["properties"]
        assert fields["beat"]["default"] == "auto"
        assert set(fields["accent"]["anyOf"][0]["enum"]) == {*DURATIONS, "none"}
        assert fields["zoom"]["default"] == 1
    for invalid in ({"beat": "skip"}, {"accent": "tada"}, {"zoom": 0.99}, {"zoom": 3.1}):
        with pytest.raises(ValidationError):
            line(**invalid)


def test_same_position_changes_with_delivery_and_pause(cut):
    quick, _ = cut(line(end=2.45))
    regular, _ = cut(line())
    awkward, result = cut(line(), reaction=2)
    assert [c.sound for c in quick.cues] == ["whoosh", "bonk"]
    assert [c.sound for c in regular.cues] == ["rimshot"]
    assert [c.sound for c in awkward.cues] == ["cricket"]
    assert awkward.cues[0].at >= result["anchors"][0]["end"] + 0.3


def test_directed_beats_keep_cross_recording_order_and_zooms(cut):
    edit, result = cut(
        line("two.mov", beat="setup"),
        line(beat="payoff", zoom=1.25),
        line("two.mov", 10, 10.5, beat="reaction", zoom=2.1),
        line("one.mp4", 8, 9, beat="callback"),
    )
    assert [c.file for c in edit.clips] == ["two.mov", "one.mp4", "two.mov", "one.mp4"]
    assert [c.zoom for c in edit.clips] == [1, 1.25, 2.1, 1]
    assert [c.sound for c in edit.cues] == ["drumroll", "rimshot", "boing", "rewind", "scratch"]
    assert edit.cues[0].at > result["anchors"][0]["end"]
    assert edit.cues[-2].at < result["anchors"][-1]["start"]


def test_deadpan_leaves_a_beat_or_stays_quiet(cut):
    edit, result = cut(line(beat="deadpan"))
    assert [c.sound for c in edit.cues] == ["bruh"]
    assert edit.cues[0].at >= result["anchors"][0]["end"] + 0.3
    tight, _ = cut(line(beat="deadpan"), reaction=0.6)
    assert not tight.cues


def test_explicit_accent_replaces_auto_and_respects_silence(cut):
    directed = line(beat="callback", accent="jackpot", zoom=1.4)
    for style in ("troll", "playful", "cinema"):
        edit, _ = cut(directed, style=style)
        assert [c.sound for c in edit.cues] == ["jackpot"]
        assert not cut(line(accent="none"), style=style)[0].cues
    for options in ({"style": "clean"}, {"sounds": False}):
        edit, _ = cut(directed, **options)
        assert not edit.cues and edit.clips[0].zoom == 1.4
    tight, result = cut(directed, reaction=0.2)
    assert not tight.cues
    assert any("jackpot" in note for note in result["diagnostics"])


def test_merged_lines_share_one_landing_and_respect_mute(cut):
    later = line(start=2.8, end=4, accent="boom", beat="payoff", zoom=1.1)
    earlier = line(beat="setup", zoom=1.6, accent="pop")
    edit, _ = cut(later, earlier, line(start=3.8, end=4.2))
    assert len(edit.clips) == 1 and edit.clips[0].zoom == 1.6
    assert [c.sound for c in edit.cues] == ["boom"]
    assert not cut(later, earlier, line(start=4, end=4.1, accent="none"))[0].cues
    merged, _ = cut(line(start=3, end=4, beat="payoff"), line(beat="setup"))
    assert merged.cues[-1].sound == "rimshot"


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_troll_waits_for_a_real_pause_and_skips_busy_audio(tmp_path):
    # The tone continues 200 ms past the marked line, then returns at 2.72 s.
    file = tmp_path / "room.mov"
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
            "aevalsrc='if(between(t,2.2,2.72),0,0.1*sin(2*PI*400*t))':s=48000:d=4",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(file),
        ],
        check=True,
        timeout=30,
    )
    request = Request(style="troll", target_seconds=4, ranges=[line(file.name, 1.5, 2)])
    edit = Edit.model_validate(plan(tmp_path, request)["edit"])
    [cue] = edit.cues
    assert cue.sound == "bonk"
    assert cue.at >= 2.2 and cue.at + cue.duration <= 2.72
    request.ranges = [line(file.name, 2.8, 3.3)]
    assert not plan(tmp_path, request)["edit"]["cues"]
