"""Intentional source reuse must survive merging, budget checks, and caption export."""

import pytest
from pydantic import ValidationError

from jolt import engine
from jolt.captions import retime
from jolt.model import Edit
from jolt.planner import Range, Request, plan


@pytest.fixture
def root(tmp_path, monkeypatch):
    for file in ("bit.mp4", "crowd.mov"):
        (tmp_path / file).touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"width": 320, "duration": 10.01, "has_audio": False}
    )
    return tmp_path


def bit(**options):
    return Range(file="bit.mp4", start=2, end=3, **options)


def test_repeat_after_reaction_has_independent_direction(root):
    request = Request(
        ranges=[
            bit(accent="none"),
            Range(file="crowd.mov", start=1, end=2, beat="setup"),
            bit(replay=True, beat="callback", zoom=1.5),
        ],
        target_seconds=9,
        setup=1,
        style="troll",
    )
    wire = request.model_dump(mode="json")
    assert "replay" not in wire["ranges"][0] and wire["ranges"][2]["replay"] is True
    result = plan(root, Request.model_validate(wire))
    edit = Edit.model_validate(result["edit"])
    assert [clip.file for clip in edit.clips] == ["bit.mp4", "crowd.mov", "bit.mp4"]
    assert [clip.zoom for clip in edit.clips] == [1, 1, 1.5]
    assert [a["range_index"] for a in result["anchors"]] == [0, 1, 2]
    assert [(a["start"], a["end"]) for a in result["anchors"]] == [(1, 2), (4, 5), (7, 8)]
    rewind, scratch = edit.cues
    assert rewind.sound == "rewind" and 6 <= rewind.at < rewind.at + rewind.duration <= 6.9
    assert scratch.sound == "scratch" and 8.1 <= scratch.at < scratch.at + scratch.duration <= 9
    (root / "bit.srt").write_text("1\n00:00:02,100 --> 00:00:02,900\nAgain.\n", encoding="utf-8")
    counts = retime(root, edit, {"bit.mp4": "bit.srt"}, "cut.srt")
    assert counts["written"] == 2 and counts["split"] == 1
    assert (root / "cut.srt").read_text(encoding="utf-8").splitlines() == [
        "1",
        "00:00:01,100 --> 00:00:01,900",
        "Again.",
        "",
        "2",
        "00:00:07,100 --> 00:00:07,900",
        "Again.",
        "",
    ]


def test_partial_replay_does_not_split_or_extend_primary_merge(root):
    request = Request(
        ranges=[
            bit(),
            Range(file="bit.mp4", start=2.4, end=4, replay=True, accent="pop"),
            Range(file="bit.mp4", start=2.7, end=3.5),
        ],
        target_seconds=3.1,
    )
    result = plan(root, request)
    edit = Edit.model_validate(result["edit"])
    assert [(c.start, c.duration) for c in edit.clips] == [(2, 1.5), (2.4, 1.6)]
    assert [a["range_index"] for a in result["anchors"]] == [0, 2, 1]
    assert [a["start"] for a in result["anchors"]] == [0, 0.7, 1.5]
    assert not edit.cues
    with pytest.raises(ValueError, match="at least 93 frames"):
        plan(root, request.model_copy(update={"target_seconds": 3.09}))


def test_all_replays_respect_frame_and_request_limits(root):
    tail = Range(file="bit.mp4", start=10, end=10.01, replay=True)
    result = plan(root, Request(ranges=[tail] * 120, target_seconds=12))
    edit = Edit.model_validate(result["edit"])
    assert len(edit.clips) == 120 and edit.frames == 360
    assert result["anchors"][-1]["end"] == 12
    for clip in edit.clips:
        assert clip.start + clip.duration == pytest.approx(10.01)
    with pytest.raises(ValidationError):
        Request(ranges=[tail] * 121, target_seconds=13)
    with pytest.raises(ValidationError):
        bit(replay="false")
    with pytest.raises(ValueError, match="beyond"):
        plan(root, Request(ranges=[tail.model_copy(update={"end": 11})], target_seconds=3))


def test_default_duplicates_merge_but_explicit_replays_cost_frames(root):
    assert len(plan(root, Request(ranges=[bit(), bit()], target_seconds=1))["edit"]["clips"]) == 1
    with pytest.raises(ValueError, match="at least 60 frames"):
        plan(root, Request(ranges=[bit(), bit(replay=True)], target_seconds=1))
