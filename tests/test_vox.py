"""Offline coverage for the VoxConverse selector and PCM range reader."""

import hashlib
import wave
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

spec = spec_from_file_location("vox", Path(__file__).resolve().parents[1] / "benchmarks/vox.py")
vox = module_from_spec(spec)
spec.loader.exec_module(vox)


def labels(stem, intervals):
    return "".join(
        f"SPEAKER {stem} 1 {begin} {duration} <NA> <NA> spk{i} <NA> <NA>\n"
        for i, (begin, duration) in enumerate(intervals)
    )


def test_union_preserves_pauses_and_full_source_indices(tmp_path):
    stems = sorted(
        ["aaaaa", "bbbbb", "ccccc"],
        key=lambda s: hashlib.sha256(f"jolt:vox:split:{s}".encode()).hexdigest(),
    )
    # The first recording is ineligible. The other two have one valid 36 s window.
    # A nested segment does not move the end backwards. A switch at 6 s has no gap.
    turns = [(35, 1), (1, 5), (2, 1), (6, 1), (7.5, 1.5), (10, 3)]
    archive = tmp_path / "labels.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("repo/dev/ddddd.rttm", labels("ddddd", turns))
        for stem in reversed(stems):
            z.writestr(
                f"repo/test/{stem}.rttm",
                labels(stem, [(2, 34)] if stem == stems[0] else turns),
            )
    rows = vox.select_windows(archive)
    assert [(r["file"], r["index"], r["split"]) for r in rows] == [
        (stems[1] + ".wav", 1, "test"),
        (stems[2] + ".wav", 2, "train"),
    ]
    for row in rows:
        assert row["start_ms"] == 0 and row["gap_ms"] == 1000
        assert row["truth_ms"] == [1000, 10000, 35000]
        assert row["pauses_ms"] == [1000, 1000, 22000]
    assert vox.select_windows(archive, gap_ms=1) == []
    for bad in (True, 0, -1, 1.2):
        with pytest.raises(ValueError, match="gap_ms"):
            vox.select_windows(archive, gap_ms=bad)


def test_window_tie_break_and_no_speech_before_zero():
    turns = [(0, 0.5), (4, 5), (13, 2), (32, 6)]
    result = vox._window("aaaaa", labels("aaaaa", turns), 1)
    start = min(
        [0, 1000, 2000],
        key=lambda t: hashlib.sha256(f"jolt:vox:window:aaaaa:{t}".encode()).hexdigest(),
    )
    assert result["start_ms"] == start
    assert result["truth_ms"] == [4000 - start, 13000 - start, 32000 - start]
    assert result["pauses_ms"] == [3500, 4000, 17000]


def test_unexpected_annotations(tmp_path):
    (tmp_path / "rttm.zip").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="cached"):
        vox.annotation(tmp_path)
    with pytest.raises(ValueError, match="RTTM"):
        vox._window("aaaaa", labels("bbbbb", [(1, 2)]), 1)


def test_read_exact_window_after_ancillary_chunk(tmp_path, monkeypatch):
    # Insert a valid, unrelated chunk before the data chunk.
    source = BytesIO()
    pcm = bytes(32000) + bytes([27, 0]) * (36 * 16000)
    with wave.open(source, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(pcm)
    raw = source.getvalue()
    extra = b"JUNK\x04\0\0\0test"
    size = len(raw) - 8 + len(extra)
    raw = raw[:4] + size.to_bytes(4, "little") + raw[8:36] + extra + raw[36:]
    calls = []

    def read(request, timeout):
        assert request.full_url == vox.BASE + "/aaaaa.wav"
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        calls.append((start, end))
        result = BytesIO(raw[start : end + 1])
        result.status = 206
        result.headers = {"Content-Range": f"bytes {start}-{end}/{len(raw)}"}
        return result

    monkeypatch.setattr(vox, "urlopen", read)
    row = {"file": "aaaaa.wav", "start_ms": 1000}
    path = vox.fetch(tmp_path, row)
    assert vox.fetch(tmp_path, row) == path == vox.movie(tmp_path, row)
    assert calls == [(0, 1023), (44 + len(extra) + 32000, len(raw) - 1)]
    with wave.open(str(path), "rb") as clip:
        assert clip.readframes(36 * 16000) == pcm[32000:]
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        vox.fetch(tmp_path, row)


@pytest.mark.parametrize(
    "status,header,data",
    [(200, "", b"abcd"), (206, "bytes 1-4/12", b"abcd"), (206, "bytes 0-3/12", b"ab")],
)
def test_incomplete_or_wrong_range_rejected(monkeypatch, status, header, data):
    response = BytesIO(data)
    response.status = status
    response.headers = {"Content-Range": header}
    monkeypatch.setattr(vox, "urlopen", lambda *args, **kwargs: response)
    with pytest.raises(ValueError, match="byte range"):
        vox._range(vox.BASE + "/aaaaa.wav", 0, 4)
