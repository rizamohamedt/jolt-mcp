"""Offline checks on the OCW caption proxy, frozen split and excerpt retrieval."""

import hashlib
import json
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from itertools import pairwise
from pathlib import Path

import pytest

spec = spec_from_file_location(
    "lectures", Path(__file__).resolve().parents[1] / "benchmarks/lectures.py"
)
lectures = module_from_spec(spec)
spec.loader.exec_module(lectures)


def test_speech_cues_preserve_math_and_merge_overlaps():
    text = b"""WEBVTT

00:00:01.000 --> 00:00:06.000
[writing] 1 2 3

00:00:02.000 --> 00:00:03.000
nested speech

00:00:06.999 --> 00:00:08.000
still talking

00:00:08.000 --> 00:00:09.000
[applause]

00:00:09.000 --> 00:00:12.345
4.

00:00:32.000 --> 00:00:34.999
--

00:00:35.000 --> 00:00:36.000
<i>yes</i>
"""
    intervals = lectures.cues(text.replace(b"\n", b"\r\n"))
    assert len(intervals) == 5
    assert lectures.select_windows("video", intervals) == [
        {"start_ms": 0, "onsets_ms": [1000, 9000, 35000], "pauses_ms": [1000, 1000, 22655]}
    ]
    with pytest.raises(ValueError, match="Invalid caption time"):
        lectures.cues(text.replace(b"00:00:09.000 -->", b"? -->"))


@pytest.mark.parametrize("left,right", [(999, 35000), (1000, 35001)])
def test_boundaries(left, right):
    assert not lectures.select_windows("video", [(left, 3000), (6000, 7000), (right, 36000)])


def test_hash_order_is_independent_of_caption_order():
    intervals = [(4000, 9000), (13000, 21000), (32000, 38000)]
    start = min(
        [0, 1000, 2000],
        key=lambda t: hashlib.sha256(f"jolt:lectures:v1:video:{t}".encode()).digest(),
    )
    assert lectures.select_windows("video", intervals[::-1]) == [
        {"start_ms": start, "onsets_ms": [4000, 13000, 32000], "pauses_ms": [4000, 4000, 11000]}
    ]


def test_pinned_sources_and_disjoint_windows():
    metadata = lectures.metadata()
    assert metadata["annotation_sha256"] == (
        "88159ded2680948de96e699593d935e5aed1192671b534e1faf513a7ed2d9434"
    )
    sources = json.loads(lectures.MANIFEST.read_bytes())["sources"]
    assert len(sources) == len({s["video_url"] for s in sources}) == 70
    assert len({s["vtt_sha256"] for s in sources}) == 70
    rows = lectures.rows()
    assert Counter(r["split"] for r in rows) == {"train": 19, "test": 84}
    assert {(r["group"], r["split"]) for r in rows} == {("18.01", "train"), ("18.06", "test")}
    assert len({r["file"] for r in rows if r["split"] == "test"}) == 31
    for source in sources:
        clips = [r for r in rows if r["file"] == source["file"]]
        assert len(clips) == len(source["windows"]) <= 3
        for first, second in pairwise(clips):
            assert second["start_ms"] - first["start_ms"] >= 36000
        for clip, window in zip(clips, source["windows"], strict=True):
            assert clip["start_ms"] % 1000 == 0
            a, b, c = clip["truth_ms"]
            assert 1000 <= a < b < c <= 35000
            assert [t + clip["start_ms"] for t in (a, b, c)] == window["onsets_ms"]
            assert len(clip["pauses_ms"]) == 3 and min(clip["pauses_ms"]) >= 1000


def test_seek_retries_and_cache(monkeypatch, tmp_path):
    row = lectures.rows()[0]
    calls = []

    def download(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            raise lectures.subprocess.TimeoutExpired(cmd, 1)
        Path(cmd[-1]).write_bytes(b"media")

    monkeypatch.setattr(lectures.subprocess, "run", download)
    monkeypatch.setattr(lectures.time, "sleep", lambda duration: None)
    monkeypatch.setattr(lectures, "_validate", lambda path, seconds: path.read_bytes())
    path = lectures.fetch(row, tmp_path)
    assert lectures.fetch(row, tmp_path) == path
    assert path.read_bytes() == b"media"
    assert len(calls) == 2
    cmd = calls[-1]
    assert cmd.index("-ss") < cmd.index("-i")
    assert int(cmd[cmd.index("-ss") + 1]) * 1000 == row["start_ms"]
    assert cmd[cmd.index("-i") + 1] == row["video_url"]
    assert cmd[cmd.index("-t") + 1] == "36"
    with pytest.raises(ValueError, match="Unexpected"):
        lectures.fetch({**row, "start_ms": -1000}, tmp_path)


def test_invalid_duration_rejected(monkeypatch, tmp_path):
    video = {"width": 320, "height": 180, "nb_frames": "359", "duration": "35.9", "start_time": "0"}
    audio = {
        "codec_name": "pcm_s16le",
        "channels": 1,
        "sample_rate": 16000,
        "nb_frames": "576000",
        "duration": "36",
        "start_time": "0",
    }
    monkeypatch.setattr(
        lectures.subprocess, "check_output", lambda *a, **k: json.dumps({"streams": [video, audio]})
    )
    with pytest.raises(ValueError, match="Incomplete"):
        lectures._validate(tmp_path / "clip.mov")
