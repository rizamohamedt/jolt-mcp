"""Read-only folder scans and the whole-group budget guard."""

import json

import pytest

from jolt import engine
from jolt.context import ContextQuery, Group, find_context, select_groups


def _track(root, name, text):
    (root / f"{name}.mp4").touch()
    (root / f"{name}.srt").write_text(
        f"1\n00:00:00,000 --> 00:00:01,000\n{text}\n", encoding="utf8"
    )


def test_scan_and_batch_privacy(tmp_path, monkeypatch):
    _track(tmp_path, "a", "Meeting khatam. See you tomorrow, Alice.")
    _track(tmp_path, "b", "Ek sawaal, Alice.")
    (tmp_path / "c.mov").touch()
    monkeypatch.setattr(engine, "probe", lambda *_: {"duration": 2, "width": 360})
    selection = ContextQuery(folder=".")
    report = find_context(tmp_path, selection)
    assert report["missing"] == ["c.mov"]
    assert report["scanned"] == 3 and report["cues"] == 2
    assert "alice" not in json.dumps(report).lower()
    groups = select_groups(report, 60, 2)
    assert [g.kind for g in groups] == ["interruption"]
    for frames, slots in ((59, 2), (60, 1)):
        with pytest.raises(ValueError, match="complete dialogue"):
            select_groups(report, frames, slots)
    selection = ContextQuery(files=["a.mp4", "b.mp4"], excerpts=True)
    group = Group.model_validate(find_context(tmp_path, selection)["groups"][0])
    assert "Alice" in group.moments[0].excerpt
    assert "excerpt" not in group.moments[0].cut().model_dump()


def test_selection_deduplicates_overlaps_and_counts_replays():
    moments = [{"file": "a.mp4", "start": i, "end": i + 1} for i in range(4)]
    report = {
        "durations": {"a.mp4": 5},
        "groups": [
            {"kind": "dissent", "moments": moments[:3]},
            {"kind": "exchange", "moments": moments[2:]},
        ],
    }
    assert [g.kind for g in select_groups(report, 120, 8)] == ["dissent"]
    assert [g.kind for g in select_groups(report, 119, 8)] == ["exchange"]
    assert [g.kind for g in select_groups(report, 240, 3)] == ["exchange"]


def test_bad_selection():
    for fields in (
        {},
        {"files": []},
        {"files": ["a"], "folder": "."},
        {"folder": ".", "excerpts": "true"},
    ):
        with pytest.raises(ValueError):
            ContextQuery(**fields)


def test_search_excludes_oversized_caption_tracks(tmp_path, monkeypatch):
    _track(tmp_path, "long", "The deadline " + "x" * 8192)
    _track(tmp_path, "short", "We missed the deadline.")
    monkeypatch.setattr(engine, "probe", lambda *_: {"duration": 2, "width": 360})
    results = find_context(tmp_path, ContextQuery(folder="."))
    assert results["skipped"][0]["file"] == "long.mp4"
    assert results["groups"][0]["moments"][0]["file"] == "short.mp4"
