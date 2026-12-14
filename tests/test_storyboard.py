"""Source-ordered visual samples, including portrait and low-frame-rate footage."""

import shutil
import subprocess
from io import BytesIO

import pytest
from PIL import Image

from jolt import engine
from jolt.planner import Range
from jolt.storyboard import _label, _times, storyboard


def test_sample_times():
    times = _times(Range(file="take.mp4", start=2.4, end=4.4))
    assert times == [2600, 3400, 4200]
    assert _label(11_345_678) == "03:09:05.678"
    assert _times(Range(file="a.mp4", start=0, end=0.001)) == [0, 0, 0]


def test_preflight_rejects_invalid_ranges_before_decoding(tmp_path, monkeypatch):
    mark = Range(file="take.mp4", start=0, end=1)
    for ranges in ([], [mark] * 9):
        with pytest.raises(ValueError, match="1 to 8"):
            storyboard(tmp_path, ranges)
    with pytest.raises(ValueError, match="relative"):
        storyboard(tmp_path, [Range(file="../take.mp4", start=0, end=1)])
    (tmp_path / mark.file).touch()
    monkeypatch.setattr(engine, "_inspect", lambda path: ({"width": 320, "duration": 1}, 0))
    monkeypatch.setattr(engine, "_run", lambda *a, **kw: pytest.fail("Unexpected decode"))
    with pytest.raises(ValueError, match="Range 2"):
        storyboard(tmp_path, [mark, Range(file=mark.file, start=1, end=2)])


@pytest.fixture
def footage(tmp_path):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("FFmpeg required")

    def create(name, filters):
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                filters,
                "-an",
                "-c:v",
                "libx264",
                str(tmp_path / name),
            ],
            check=True,
        )
        return name

    return create


def test_source_order_and_displayed_frames(tmp_path, footage):
    wide = footage(
        "wide shot.mp4",
        "color=red:size=160x90:r=1:d=3,"
        "drawbox=color=lime:t=fill:enable='gte(t,1)',"
        "drawbox=color=blue:t=fill:enable='gte(t,2)'",
    )
    vertical = footage("vertical.mp4", "color=white:size=90x160:r=10:d=1")
    before = set(tmp_path.iterdir())
    ranges = [
        Range(file=vertical, start=0, end=1),
        Range(file=wide, start=0, end=3),
        Range(file=wide, start=2.9, end=3),
    ]
    result = storyboard(tmp_path, ranges)
    assert set(tmp_path.iterdir()) == before
    assert len(result) <= 700 * 1024
    with Image.open(BytesIO(result)) as sheet:
        assert sheet.format == "JPEG"
        assert "exif" not in sheet.info
        # Portrait frame stays centered and un-stretched, with black side bars.
        assert max(sheet.getpixel((110, 95))) < 10
        assert min(sheet.getpixel((222, 95))) > 245
        # Red, green, blue. The final sample must still be inside the 1 fps clip.
        for channel, x in enumerate((222, 552, 882)):
            rgb = sheet.getpixel((x, 320))
            assert rgb[channel] > 245 and sum(rgb) < 270
            assert sheet.getpixel((x, 540))[2] > 245


def test_eight_noisy_rows_stay_within_payload_limit(tmp_path, footage):
    name = footage("noise.mp4", "color=gray:size=320x180:r=10:d=1,noise=alls=100:allf=t")
    ranges = [Range(file=name, start=i / 10, end=(i + 1) / 10) for i in range(8)]
    result = storyboard(tmp_path, ranges)
    assert len(result) <= 700 * 1024
    Image.open(BytesIO(result)).verify()
