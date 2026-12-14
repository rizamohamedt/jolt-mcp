"""Inventory pages should include quiet clips without sampling footage or leaking speech."""

import json
import shutil
import subprocess
from io import BytesIO

import pytest
from PIL import Image

from jolt import captions, engine, scout
from jolt.planner import Range
from jolt.storyboard import storyboard


@pytest.fixture
def probed(tmp_path, monkeypatch):
    calls = []

    def inspect(root, name):
        calls.append(name)
        if name.endswith("bad.mp4"):
            raise ValueError("Unreadable media")
        return {"duration": 8.5, "width": 160, "height": 90, "has_audio": False}

    monkeypatch.setattr(engine, "probe", inspect)
    monkeypatch.setattr(engine, "_run", lambda *a, **kw: pytest.fail("Unexpected decode"))
    return calls


def test_large_folder_pages_are_stable_and_probe_only_this_page(tmp_path, probed):
    folder = tmp_path / "trip"
    folder.mkdir()
    for i in reversed(range(70)):
        (folder / f"take{i:02}.MOV").touch()
    (folder / ".hidden.mp4").touch()
    (folder / "link.mov").symlink_to(folder / "take00.MOV")
    (folder / "directory.mp4").mkdir()
    (folder / "poster.png").touch()

    first = scout.scout(tmp_path, "trip")
    assert first["total"] == 70 and first["next_offset"] == 8
    assert probed == [f"trip/take{i:02}.MOV" for i in range(8)]
    last = scout.scout(tmp_path, "trip", offset=64)
    assert last["next_offset"] is None
    assert len(probed) == 14 and len(last["ranges"]) == 6
    for i, (item, sample) in enumerate(zip(last["items"], last["ranges"], strict=True)):
        assert item["row"] == i + 1
        assert item["file"] == sample["file"] == f"trip/take{i + 64:02}.MOV"
        assert Range.model_validate(sample).end == item["duration"] == 8.5


def test_skips_advance_the_cursor_and_do_not_shift_row_numbers(tmp_path, probed):
    for name in ("bad.mp4", "Z.mov", "clip.webm"):
        (tmp_path / name).touch()
    page = scout.scout(tmp_path, ".", limit=1)
    assert page["total"] == 3 and page["next_offset"] == 1
    assert not page["items"] and not page["ranges"]
    assert page["skipped"][0]["file"] == "bad.mp4"
    second = scout.scout(tmp_path, ".", offset=page["next_offset"], limit=2)
    assert [i["row"] for i in second["items"]] == [1, 2]
    assert probed == ["bad.mp4", "clip.webm", "Z.mov"]
    assert second["next_offset"] is None


def test_subtitle_text_requires_opt_in(tmp_path, probed, monkeypatch):
    (tmp_path / "road.mp4").touch()
    side = tmp_path / "road.srt"
    side.write_text(
        "\n\n".join(
            f"{i}\n00:00:0{i},050 --> 00:00:0{i},900\n<i>shortcut {i}</i>\n" + "a" * 200
            for i in (1, 2, 3, 4, 5, 9)
        ),
        encoding="utf-8",
    )
    with monkeypatch.context() as patch:
        patch.setattr(captions, "_track", lambda *a: pytest.fail("Read SRT without opt-in"))
        result = scout.scout(tmp_path, ".")
        assert result["items"][0]["has_subtitles"]
        assert "shortcut" not in json.dumps(result)
    samples = scout.scout(tmp_path, ".", excerpts=True)["items"][0]["excerpts"]
    assert [s["start"] for s in samples] == [1.05, 3.05, 5.05]
    assert samples[-1]["end"] == 5.9
    assert all(len(s["text"]) == 160 and s["text"].startswith("shortcut") for s in samples)
    side.write_text("bad subtitles", encoding="utf-8")
    assert "caption_note" in scout.scout(tmp_path, ".", excerpts=True)["items"][0]
    side.unlink()
    side.symlink_to(tmp_path / "road.mp4")
    assert not scout.scout(tmp_path, ".", excerpts=True)["items"][0]["has_subtitles"]


def test_bad_inputs_and_file_cap(tmp_path, probed, monkeypatch):
    (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
    for name in ("", "..", str(tmp_path), "missing", "link", ".hidden"):
        with pytest.raises(ValueError):
            scout.scout(tmp_path, name)
    for args in (
        {"limit": 0},
        {"limit": 9},
        {"offset": -1},
        {"offset": True},
        {"excerpts": "false"},
    ):
        with pytest.raises(ValueError):
            scout.scout(tmp_path, ".", **args)
    assert scout.scout(tmp_path, ".") == {
        "total": 0,
        "next_offset": None,
        "items": [],
        "ranges": [],
        "skipped": [],
    }
    monkeypatch.setattr(scout, "_MAX_FILES", 1)
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="at most"):
        scout.scout(tmp_path, ".")
    assert not probed


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_static_silent_file_feeds_storyboard(tmp_path):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:size=160x90:r=10:d=1",
            "-c:v",
            "libx264",
            str(tmp_path / "quiet.mp4"),
        ],
        check=True,
    )
    page = scout.scout(tmp_path, ".")
    assert not page["items"][0]["has_audio"]
    assert page["ranges"] == [{"file": "quiet.mp4", "start": 0, "end": 1}]
    data = storyboard(tmp_path, [Range.model_validate(r) for r in page["ranges"]])
    Image.open(BytesIO(data)).verify()
