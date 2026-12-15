"""Bounded, permissioned inspection of the dialogue around a chosen source time."""

import json

import pytest

from jolt import captions, engine
from jolt.lines import read_dialogue
from jolt.planner import Range


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "take.mp4").touch()
    monkeypatch.setattr(engine, "probe", lambda *_: {"duration": 25, "width": 320})
    return tmp_path


def write(root, intervals):
    blocks = [
        f"{i}\n{captions._stamp(a)} --> {captions._stamp(b)}\n<i>Private &amp; {i}</i>\n"
        + "x" * 180
        for i, (a, b) in enumerate(intervals, 1)
    ]
    (root / "take.srt").write_text("\n\n".join(blocks), encoding="utf-8")


def test_window_in_gap_and_opted_in_excerpt_order(root):
    write(root, [(n * 1000, n * 1000 + 500) for n in range(25)])
    bare = read_dialogue(root, "take.mp4", at=4.5)
    assert "excerpts" not in bare and "Private" not in json.dumps(bare)
    assert bare["focus_index"] == 2
    assert [Range.model_validate(r).start for r in bare["ranges"]] == list(range(3, 10))
    assert bare["previous_at"] == 2 and bare["next_at"] == 10
    result = read_dialogue(root, "take.mp4", at=bare["next_at"], before=8, after=8, excerpts=True)
    assert len(result["excerpts"]) == len(result["ranges"]) == 17
    assert all(len(t) == 160 for t in result["excerpts"])
    assert result["excerpts"][result["focus_index"]].startswith("Private & 11 x")


def test_overlap_simultaneous_speakers_and_end_rounding(root):
    write(root, [(0, 4000), (1000, 1200), (1000, 1900), (23500, 25050), (25000, 25051)])
    result = read_dialogue(root, "take.mp4", at=1, before=0, after=0)
    assert result["ranges"] == [{"file": "take.mp4", "start": 1, "end": 1.9}]
    assert result["previous_at"] == 0 and result["next_at"] == 23.5
    result = read_dialogue(root, "take.mp4", at=2)
    assert result["focus_index"] == 0 and result["ranges"][-1]["end"] == 25
    assert any("Skipped 1" in note for note in result["notes"])


def test_after_last_cue_and_beyond_source(root):
    write(root, [(2000, 3000)])
    result = read_dialogue(root, "take.mp4", at=3)
    assert result["focus_index"] is None and result["ranges"][0]["end"] == 3
    assert result["notes"] and Range.model_validate(result["preview_range"]).start == 1
    result = read_dialogue(root, "take.mp4", at=30, before=0)
    assert not result["ranges"] and result["previous_at"] == 2
    assert "beyond" in result["notes"][0]
    assert result["preview_range"] == {"file": "take.mp4", "start": 20, "end": 25}


def test_missing_linked_invalid_or_over_limit_subtitles(root, monkeypatch):
    side = root / "take.srt"
    assert read_dialogue(root, "take.mp4")["notes"]
    write(root, [(0, 2000)])
    side.rename(root / "other.srt")
    side.symlink_to(root / "other.srt")
    hidden = read_dialogue(root, "take.mp4", excerpts=True)
    assert hidden["excerpts"] == hidden["ranges"] == []
    side.unlink()
    side.write_text("private malformed text", encoding="utf-8")
    bad = read_dialogue(root, "take.mp4", excerpts=True)
    assert bad["notes"] and "private" not in json.dumps(bad)
    write(root, [(0, 2000)])
    monkeypatch.setattr(captions, "_MAX_INPUT", 10)
    assert "16 MiB" in read_dialogue(root, "take.mp4")["notes"][0]


def test_limits_and_video_validation(root):
    for options in [
        {"excerpts": "true"},
        {"before": True},
        {"before": -1},
        {"after": 9},
        {"at": float("nan")},
        {"at": -1},
        {"at": True},
    ]:
        with pytest.raises(ValueError):
            read_dialogue(root, "take.mp4", **options)
    (root / "alias.mp4").symlink_to(root / "take.mp4")
    for name in ("../take.mp4", "alias.mp4", "take.srt"):
        with pytest.raises(ValueError):
            read_dialogue(root, name)
