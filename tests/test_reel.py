"""End-to-end draft selection and boundaries on synthetic footage."""

import json
import os
import shutil
import subprocess

import pytest
from pydantic import ValidationError

from jolt import engine, planner, scan, scene
from jolt.model import Edit
from jolt.reel import Brief, assemble


def hit(time, score=0.8):
    return {"time": time, "score": score, "reason": "Audio change"}


@pytest.fixture
def rushes(tmp_path, monkeypatch):
    for file in ("one.mp4", "two.mov", "bad.m4v", ".ignore.mp4", "audio.wav"):
        (tmp_path / file).touch()
    (tmp_path / "takes").mkdir()
    (tmp_path / "takes" / "three.mp4").touch()

    def probe(_, file):
        if file == "bad.m4v":
            raise ValueError("Unreadable file")
        return {"duration": 42.013, "width": 160, "has_audio": True}

    monkeypatch.setattr(engine, "probe", probe)
    monkeypatch.setattr(planner, "_quiet_move", lambda *_: 0)
    monkeypatch.setattr(scene, "changes", lambda *_: [])

    def audio(_, file, count):
        if file == "one.mp4":
            return [hit(1, 0.93), hit(1.5, 0.92), hit(17, 0.91), hit(42, 0.9)]
        return [hit(4, 0.78), hit(17, 0.7)]

    monkeypatch.setattr(scan, "scan", audio)
    return tmp_path


def test_folder_diversity_review_and_ranges(rushes):
    os.link(rushes / "two.mov", rushes / "twocopy.mov")
    brief = Brief(folder=".", target_seconds=12, shots=2)
    out = assemble(rushes, brief)
    assert out == assemble(rushes, brief)
    assert out["requires_review"]
    assert out["sources"]["scanned"] == 2
    assert {s["file"] for s in out["sources"]["skipped"]} == {"bad.m4v", "twocopy.mov"}
    assert [row["file"] for row in out["candidates"]] == ["one.mp4", "two.mov"]
    assert len(out["alternatives"]) == 3
    for event in out["candidates"] + out["alternatives"]:
        assert 0 <= event["start"] <= event["time"] <= event["end"] <= 42.013
        assert "rank" not in event
    request = planner.Request.model_validate(out["request"])
    for span, event in zip(request.ranges, out["candidates"], strict=True):
        assert span.model_dump().items() <= event.items()
    assert planner.plan(rushes, request)["edit"] == out["edit"]
    assert Edit.model_validate(out["edit"]).frames <= 360
    assert not (rushes / brief.output).exists()


def test_caption_matches_opt_in_and_fallback(rushes):
    subtitle = rushes / "one.srt"
    subtitle.write_text("1\n00:00:16,123 --> 00:00:18,456\nA clever moment.\n", encoding="utf-8")
    brief = Brief(files=["./one.mp4", "two.mov"], target_seconds=6, query="clever")
    out = assemble(rushes, brief)
    assert "clever" not in json.dumps(out)
    assert out["sources"]["with_subtitles"] == 1
    assert out["candidates"][0]["signal"] == "captions"
    assert out["request"]["ranges"] == [{"file": "one.mp4", "start": 16.123, "end": 18.456}]
    brief.excerpts = True
    assert assemble(rushes, brief)["candidates"][0]["excerpt"] == "A clever moment."
    subtitle.write_bytes(b"\xff")
    assert "Caption search unavailable" in assemble(rushes, brief)["notes"][0]
    subtitle.unlink()
    assert "No matching SRT" in assemble(rushes, brief)["notes"][0]


def test_infeasible_long_subtitle_is_never_truncated(rushes, monkeypatch):
    (rushes / "one.srt").write_text(
        "1\n00:00:06,000 --> 00:00:14,000\nCatchphrase\n", encoding="utf-8"
    )
    brief = Brief(files=["one.mp4"], target_seconds=3, query="catchphrase")
    out = assemble(rushes, brief)
    assert out["candidates"][0]["signal"] == "audio"
    assert out["alternatives"][0]["start"] == 6 and out["alternatives"][0]["end"] == 14
    assert any("fit in full" in line for line in out["notes"])
    monkeypatch.setattr(scan, "scan", lambda *_: [])
    with pytest.raises(ValueError, match="No whole candidate"):
        assemble(rushes, brief)


def test_visual_fallback_and_empty(rushes, monkeypatch):
    brief = Brief(files=["one.mp4"])
    monkeypatch.setattr(scan, "scan", lambda *_: [])
    with pytest.raises(ValueError, match="No distinct moments"):
        assemble(rushes, brief)
    monkeypatch.setattr(scene, "changes", lambda *_: [hit(12), hit(32)])
    out = assemble(rushes, brief)
    assert {h["signal"] for h in out["candidates"]} == {"picture"}
    assert all(0 <= h["start"] < h["end"] for h in out["candidates"])


def test_brief_constraints_and_limits(rushes, monkeypatch):
    for options in [
        {},
        {"files": []},
        {"folder": ".", "files": ["one.mp4"]},
        {"folder": ".", "shots": 97},
        {"files": ["one.mp4"] * 65},
        {"folder": ".", "output": "../escaped.mp4"},
        {"folder": ".", "target_seconds": 601},
    ]:
        with pytest.raises(ValidationError):
            Brief(**options)
    for name in ("", "..", str(rushes), "absent"):
        with pytest.raises(ValueError):
            assemble(rushes, Brief(folder=name))
    with pytest.raises(ValueError, match="relative"):
        assemble(rushes, Brief(files=["../bad.mp4"]))
    with pytest.raises(ValueError, match="new output"):
        assemble(rushes, Brief(folder=".", output="one.mp4"))
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"width": 100, "duration": 35000, "has_audio": True}
    )
    with pytest.raises(ValueError, match="24 hours"):
        assemble(rushes, Brief(files=["one.mp4", "two.mov", "takes/three.mp4"]))
    for i in range(65):
        (rushes / "takes" / f"take{i}.mp4").touch()
    with pytest.raises(ValueError, match="64 source videos"):
        assemble(rushes, Brief(folder="takes"))


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_multisignal_reel(tmp_path):
    path = tmp_path / "episode.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=160x90:r=10:d=24,drawbox=color=white:t=fill:enable='gte(t,12)'",
            "-f",
            "lavfi",
            "-i",
            "sine=f=680:d=24,volume=0:enable='not(between(t,3,3.6))'",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            path,
        ],
        check=True,
        timeout=30,
    )
    path.with_suffix(".srt").write_text(
        "1\n00:00:19,200 --> 00:00:20,000\nThe last ticket.\n", encoding="utf-8"
    )
    brief = Brief(files=[path.name], visual=True, query="ticket", shots=3, target_seconds=13)
    result = assemble(tmp_path, brief)
    assert result["duration"] <= 13
    assert {c["signal"] for c in result["candidates"]} == {"picture", "captions", "audio"}
    assert result["candidates"][0]["signal"] == "captions"
    assert not (tmp_path / brief.output).exists()
