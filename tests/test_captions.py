"""Synthetic SRT sidecars, using only source filenames and edit timings."""

import pytest

from jolt.captions import retime
from jolt.model import Clip, Edit

THREE = """1
00:00:00,200 --> 00:00:01,100
First line
<i>Café</i>

2
00:00:01,100 --> 00:00:02,900
Second

3
00:00:03,000 --> 00:00:04,000
Third
"""


@pytest.fixture
def root(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    for video in ("one.mp4", "two.mov", "silent.mkv"):
        (media / video).touch()
    (media / "sub").mkdir()
    (media / "sub" / "one.srt").write_bytes(THREE.replace("\n", "\r\n").encode("utf-8-sig"))
    (media / "two.srt").write_text("1\n00:00:30,000 --> 00:00:31,900\nHello", encoding="utf-8")
    return media


def edit(*clips):
    return Edit(
        output="movie.mp4",
        clips=[Clip(file=name, start=start, duration=length) for name, start, length in clips],
    )


def test_three_blocks_trim_both_edges_and_skip_unmapped_clip(root):
    timeline = edit(("silent.mkv", 0, 5), ("one.mp4", 0.8, 1.2), ("two.mov", 31.1, 1.0))
    result = retime(root, timeline, {"one.mp4": "sub/one.srt", "two.mov": "two.srt"}, "cut.srt")
    assert result == {"output": "cut.srt", "kept": 3, "split": 0, "dropped": 1, "written": 3}
    assert (
        (root / "cut.srt").read_text(encoding="utf-8")
        == """1
00:00:05,000 --> 00:00:05,300
First line
<i>Café</i>

2
00:00:05,300 --> 00:00:06,200
Second

3
00:00:06,200 --> 00:00:07,000
Hello

"""
    )
    assert not (root / "movie.mp4").exists()


def test_repeated_source_and_boundary_contacts(root):
    timeline = edit(("one.mp4", 1.1, 1), ("one.mp4", 2.1, 0.9), ("one.mp4", 1.1, 1))
    result = retime(root, timeline, {"one.mp4": "sub/one.srt"}, "repeat.srt")
    assert result == {"output": "repeat.srt", "kept": 1, "split": 1, "dropped": 2, "written": 3}
    assert (
        (root / "repeat.srt").read_text(encoding="utf-8")
        == """1
00:00:00,000 --> 00:00:01,000
Second

2
00:00:01,000 --> 00:00:01,800
Second

3
00:00:01,900 --> 00:00:02,900
Second

"""
    )


def test_round_at_output_frame_boundaries(root):
    # Each 0.134 s cut is exactly four frames, even when repeated.
    timeline = edit(*([("silent.mkv", 0, 0.134)] * 5), ("one.mp4", 3, 0.134))
    retime(root, timeline, {"one.mp4": "sub/one.srt"}, "frame.srt")
    assert "00:00:00,667 --> 00:00:00,800" in (root / "frame.srt").read_text(encoding="utf-8")


def test_never_overwrite_and_reject_aliases(root):
    tracks = {"one.mp4": "sub/one.srt"}
    timeline = edit(("one.mp4", 2, 1), ("one.mp4", 0, 1))
    existing = root / "two.srt"
    contents = existing.read_bytes()
    with pytest.raises(FileExistsError):
        retime(root, timeline, tracks, existing.name)
    assert existing.read_bytes() == contents
    (root / "dangling.srt").symlink_to(root / "missing.srt")
    with pytest.raises(FileExistsError):
        retime(root, timeline, tracks, "dangling.srt")
    for bad in ({}, {"two.mov": "two.srt"}, {**tracks, "./one.mp4": "two.srt"}):
        with pytest.raises(ValueError):
            retime(root, timeline, bad, "bad.srt")
    assert not (root / "bad.srt").exists()


def test_paths_stay_in_root(root):
    outside = root.parent / "other.srt"
    outside.write_text(THREE, encoding="utf-8")
    (root / "linked.srt").symlink_to(outside)
    (root / "wrong.srt").symlink_to(root / "one.mp4")
    tracks = {"one.mp4": "sub/one.srt"}
    timeline = edit(("one.mp4", 0, 4))
    for path in ("../other.srt", str(outside), "https://example.org/x.srt", "one.mp4", "bad\n.srt"):
        with pytest.raises(ValueError):
            retime(root, timeline, tracks, path)
        with pytest.raises(ValueError):
            retime(root, timeline, {"one.mp4": path}, "out.srt")
    for path in ("linked.srt", "wrong.srt", str((root / "two.srt").resolve())):
        with pytest.raises(ValueError):
            retime(root, timeline, {"one.mp4": path}, "out.srt")
    with pytest.raises(ValueError):
        retime(root, timeline, tracks, "sub/out.srt")
    with pytest.raises(ValueError):
        retime(root, edit(("../outside.mp4", 0, 1)), tracks, "out.srt")
    assert not (root / "out.srt").exists()


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"\x80",
        b"\0",
        b"1\ninvalid\nExample",
        b"1\n00:00:00,000 --> 00:00:00,100",
        b"1\n00:00:01,000 --> 00:00:00,900\nExample",
        b"1\n00:00:00,000 --> 00:00:00,000\nExample",
        b"1\n00:00:99,000 --> 00:02:00,100\nExample",
        THREE.replace("\n2\n", "\n1\n").encode(),
        THREE.replace("\n\n2\n", "\n2\n").encode(),
    ],
)
def test_reject_bad_srt_without_echoing_text(root, bad):
    (root / "bad.srt").write_bytes(bad)
    with pytest.raises(ValueError) as error:
        retime(root, edit(("one.mp4", 0, 4)), {"one.mp4": "bad.srt"}, "out.srt")
    assert "Example" not in str(error.value)
    assert "Café" not in str(error.value)
    assert not (root / "out.srt").exists()
