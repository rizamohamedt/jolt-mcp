"""A story always links the rendered frame clock back to each protected line."""

import json

import pytest

from jolt import engine
from jolt.audit import Span
from jolt.captions import _stamp
from jolt.story import Story, plan_story


@pytest.fixture
def clips(tmp_path, monkeypatch):
    for name in ["one", "two", "three"]:
        (tmp_path / f"{name}.mp4").touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"duration": 12, "width": 320, "has_audio": False}
    )
    return tmp_path


def mark(i, start=0, length=1, **kw):
    return {
        "file": ("one", "two", "three")[i] + ".mp4",
        "start": start,
        "end": start + length,
        **kw,
    }


def test_automatic_dialogue_and_callback(clips):
    for name, text in [("one", "Enjoy your free time, everyone."), ("two", "Ek sawaal please?")]:
        (clips / f"{name}.srt").write_text(f"1\n{_stamp(100)} --> {_stamp(1100)}\n{text}\n")
    story = Story(selection={"folder": "."}, target_seconds=5)
    result = plan_story(clips, story)
    assert result["sources"]["missing"] == ["three.mp4"]
    assert result["requires_review"] and not (clips / "story.mp4").exists()
    assert "sawaal" not in json.dumps(result).lower()
    assert plan_story(clips, Story.model_validate(result["story"]))["edit"] == result["edit"]
    script = result["story"]
    script["callback"] = {"group": 0, "continuation": [mark(2, length=0.5)]}
    returned = plan_story(clips, Story.model_validate(script))
    assert returned["duration"] <= 5
    assert [c["file"] for c in returned["edit"]["clips"]] == [
        "one.mp4",
        "two.mp4",
        "one.mp4",
        "two.mp4",
        "three.mp4",
    ]
    effects = returned["edit"]["overlays"]
    clocks = [v for v in effects if v["kind"] == "stopwatch"]
    assert len(clocks) == 2
    for layer, index in zip(clocks, [1, 3], strict=True):
        assert layer["at"] + layer["reveal"] == pytest.approx(returned["anchors"][index]["start"])
    assert len([v for v in effects if v["kind"] == "freeze"]) == 2


def test_dissent_and_replay_sync(clips):
    group = {"kind": "dissent", "moments": [mark(0, 3), mark(0, 5), mark(0, 4)]}
    story = Story(groups=[group], target_seconds=4)
    result = plan_story(clips, story)
    assert [c["start"] for c in result["edit"]["clips"]] == [3, 5, 4, 4]
    effects = {v["kind"]: v for v in result["edit"]["overlays"]}
    assert effects["vote"]["response"] == 1
    assert effects["vote"]["reveal"] == 2
    assert 2 < effects["interval"]["at"] < 3
    assert effects["evidence"]["at"] == 3
    assert result["edit"]["cues"]
    with pytest.raises(ValueError, match="Protected dialogue"):
        plan_story(clips, Story(groups=[group], target_seconds=3.99))
    group["replay_vote"] = False
    draft = plan_story(clips, Story(groups=[group], target_seconds=3, style="clean"))
    assert draft["duration"] == 3 and draft["edit"]["cues"] == []
    assert not any(v["kind"] == "evidence" for v in draft["edit"]["overlays"])


def test_count_speed_and_export_follow_their_dialogue(clips):
    groups = [
        {
            "kind": "inside_joke",
            "moments": [mark(0, count=2), mark(1, count=4)],
            "phrase": "cookie",
        },
        {
            "kind": "metaphor",
            "moments": [
                mark(0, 1, motif="speed", value=240, unit="km/h"),
                mark(0, 2, motif="deadline"),
            ],
        },
        {"kind": "hot_mic", "moments": [mark(2), mark(2, 1)]},
        {"kind": "reversal", "moments": [mark(2, 2), mark(2, 3)]},
    ]
    for sequence in (groups, groups[::-1]):
        result = plan_story(clips, Story(groups=sequence, style="clean"))
        layers = result["edit"]["overlays"]
        assert [v["value"] for v in layers if v["kind"] == "tally"] == [2, 4]
        assert {v["kind"] for v in layers} >= {"speedometer", "deadline", "recording", "freeze"}
        speed = next(v for v in layers if v["kind"] == "speedometer")
        assert speed["text"] == "km/h" and speed["value"] == 240
        assert speed["at"] == result["anchors"][sequence.index(groups[1]) * 2]["start"]
        assert result["edit"]["cues"] == []


@pytest.mark.parametrize("auto", [False, True])
def test_auditable_remix_and_caption_override(clips, auto):
    group = {"kind": "custom", "moments": [mark(0, line="Go!"), mark(1, line="Again!")]}
    kwargs = (
        {"finish": {"remix": 4}}
        if auto
        else {
            "outro": [
                {"range_index": 0, "stutter": True, "text": "GO"},
                {"range_index": 1, "beats": 2, "dry": True},
            ]
        }
    )
    req = Story(groups=[group], target_seconds=6, **kwargs)
    result = plan_story(clips, req)
    assert result["duration"] <= 6
    assert len(result["anchors"]) == len(result["edit"]["clips"]) == (10 if auto else 6)
    assert all(Span.model_validate(a) for a in result["anchors"])
    assert all(a["remix"] for a in result["anchors"][2:])
    assert len([v for v in result["edit"]["overlays"] if v["kind"] == "caption"]) == len(
        result["anchors"]
    )
    assert plan_story(clips, Story.model_validate(result["story"]))["edit"] == result["edit"]


def test_validate_script_before_rendering(clips):
    group = {"kind": "custom", "moments": [mark(0)]}
    for fields in [
        {},
        {"selection": {"folder": "."}, "groups": [group]},
        {"groups": [group], "callback": {"group": 1}},
        {"groups": [group], "finish": {"remix": 4}, "outro": [{"range_index": 0}]},
        {"groups": [{"kind": "dissent", "moments": [mark(0)]}]},
        {"groups": [{"kind": "reversal", "moments": [mark(0)]}]},
        {"groups": [group], "output": "../escape.mp4"},
    ]:
        with pytest.raises(ValueError):
            Story(**fields)
    with pytest.raises(ValueError, match="sample"):
        plan_story(clips, Story(groups=[{"kind": "custom", "moments": [mark(0, length=0.000001)]}]))
    with pytest.raises(ValueError, match="complete dialogue"):
        plan_story(clips, Story(selection={"folder": "."}))
    (clips / "story.mp4").touch()
    with pytest.raises(ValueError, match="new output"):
        plan_story(clips, Story(groups=[group]))


def test_quiet_dissent_changes_only_on_the_insert(clips):
    groups = [
        {"kind": "custom", "moments": [mark(2)]},
        {"kind": "dissent", "moments": [mark(0, 1), mark(0, 3), mark(0, 2)], "replay_gain_db": 6},
    ]
    result = plan_story(clips, Story(groups=groups, style="clean"))
    assert [c["gain_db"] for c in result["edit"]["clips"]] == [0, 0, 0, 0, 6]
    groups[-1]["replay_vote"] = False
    with pytest.raises(ValueError, match="Replay gain"):
        Story(groups=groups)


def test_no_flash_of_source_before_an_off_grid_replay(clips):
    moments = [mark(0), mark(0, 1), mark(0, 3.23, length=2.17)]
    story = Story(groups=[{"kind": "dissent", "moments": moments}])
    result = plan_story(clips, story)
    layers = {v["kind"]: v for v in result["edit"]["overlays"]}
    poster = layers["interval"]
    assert poster["at"] + poster["duration"] == pytest.approx(layers["evidence"]["at"])
    assert layers["evidence"]["at"] > result["anchors"][2]["end"]
