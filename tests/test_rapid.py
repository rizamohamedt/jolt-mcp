"""A close pair may need two picks but only one continuous shot."""

import shutil

import pytest
from pydantic import ValidationError

from jolt import engine, reel, scan, scene


def test_rapid_requires_explicit_boolean(tmp_path):
    assert reel.Brief(folder=".").rapid is False
    with pytest.raises(ValidationError, match="rapid"):
        reel.Brief(folder=".", rapid="false")
    for detect in (scan.scan, scene.changes):
        with pytest.raises(ValueError, match="rapid"):
            detect(tmp_path, "absent.mp4", rapid=1)


def test_rapid_spacing_applies_across_signals_in_one_source_only():
    hits = [
        {"file": "a.mp4", "signal": "audio", "time": 10.0, "score": 0.95},
        {"file": "a.mp4", "signal": "picture", "time": 10.5, "score": 0.9},
        {"file": "a.mp4", "signal": "audio", "time": 11.2, "score": 0.8},
        {"file": "b.mp4", "signal": "picture", "time": 10.0, "score": 0.7},
    ]
    normal = list(reel._ranked(hits, 6))
    assert [p["file"] for p in normal] == ["a.mp4", "b.mp4"]
    rapid = list(reel._ranked(hits, 6, rapid=True))
    assert sorted((p["file"], p["time"]) for p in rapid) == [
        ("a.mp4", 10.0),
        ("a.mp4", 11.2),
        ("b.mp4", 10.0),
    ]


def test_picture_change_at_end_of_quote_shares_frame_budget(tmp_path, monkeypatch):
    (tmp_path / "show.mp4").touch()
    (tmp_path / "show.srt").write_text(
        "1\n00:00:01,000 --> 00:00:05,000\nWait here.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"duration": 9, "width": 320, "has_audio": False}
    )
    monkeypatch.setattr(
        scene, "changes", lambda *_, **kwargs: [{"time": 5.0, "score": 0.7, "reason": "Flash"}]
    )
    brief = reel.Brief(folder=".", shots=2, target_seconds=4.5, query="wait", rapid=True)
    draft = reel.assemble(tmp_path, brief)
    assert len(draft["candidates"]) == len(draft["anchors"]) == 2
    assert len(draft["edit"]["clips"]) == 1
    assert draft["duration"] == 4.5
    assert draft["notes"] == []


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_real_close_pair_is_not_counted_twice_per_detector(tmp_path):
    name = "pair.mp4"
    engine._run(
        "ffmpeg",
        [
            "-f",
            "lavfi",
            "-i",
            "color=black:size=160x90:r=10:d=12,drawbox=color=white:t=fill:enable='between(t,3,4.9)'",
            "-f",
            "lavfi",
            "-i",
            "sine=f=680:d=12,volume=0:enable='not(between(t,3,3.35)+between(t,5,5.35))'",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(tmp_path / name),
        ],
    )
    for detect in (scan.scan, scene.changes):
        assert len(detect(tmp_path, name)) == 1
        times = sorted(p["time"] for p in detect(tmp_path, name, rapid=True))
        assert times == pytest.approx([3, 5], abs=0.4)
    options = {"files": [name], "visual": True, "shots": 2, "target_seconds": 12}
    normal = reel.assemble(tmp_path, reel.Brief(**options))
    assert len(normal["candidates"]) == 1
    rapid = reel.assemble(tmp_path, reel.Brief(**options, rapid=True))
    assert sorted(p["time"] for p in rapid["candidates"]) == pytest.approx([3, 5], abs=0.4)
    assert not rapid["alternatives"]
    assert len(rapid["edit"]["clips"]) == 1
    assert len(rapid["anchors"]) == 2
    assert reel.assemble(tmp_path, reel.Brief(**options, rapid=False)) == normal
