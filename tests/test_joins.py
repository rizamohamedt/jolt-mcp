"""Dialogue joins preserve story order, even across touching source captions."""

import pytest

from jolt import engine
from jolt.planner import Range, Request, plan


def test_hard_join_and_reordering(tmp_path, monkeypatch):
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"duration": 8, "width": 640, "has_audio": False}
    )
    req = Request(
        ranges=[
            Range(file="a.mp4", start=3, end=4),
            Range(file="b.mp4", start=1, end=2),
            Range(file="a.mp4", start=2, end=3),
        ],
        target_seconds=8,
    )
    assert len(plan(tmp_path, req)["edit"]["clips"]) == 2
    story = plan(tmp_path, req, joins={0, 1})
    assert [a["range_index"] for a in story["anchors"]] == [0, 1, 2]
    assert [c["start"] for c in story["edit"]["clips"]] == [3, 1, 2]
    assert [c["duration"] for c in story["edit"]["clips"]] == [1, 1, 1]
    with pytest.raises(ValueError, match="following shot"):
        plan(tmp_path, req, joins={2})
    req.target_seconds = 2.99
    with pytest.raises(ValueError, match="Protected dialogue"):
        plan(tmp_path, req, joins=set())
