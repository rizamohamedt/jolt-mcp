"""Opt-in, in-memory contact sheets for visually reviewing source ranges."""

from io import BytesIO
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import engine, planner
from .model import source

_WIDTH, _HEIGHT = 320, 180
_MARGIN, _GAP, _GUTTER = 16, 10, 46
_ROW = _HEIGHT + 44
_MAX_BYTES = 700 * 1024  # Leave room for base64 and the MCP message envelope.


def _frame(path: Path, ms: int) -> Image.Image:
    # Keep frames from the preceding keyframe through the requested instant.
    # Rounding relative times up maps the frame *on display* at zero to tick 0,
    # even if the next frame is after the selected interval (or there is none).
    filters = (
        "fps=1:start_time=0:round=up,"
        f"scale=w='max(2,trunc(min({_WIDTH},{_HEIGHT}*dar)/2)*2)':"
        f"h='max(2,trunc(min({_HEIGHT},{_WIDTH}/dar)/2)*2)',"
        f"setsar=1,pad={_WIDTH}:{_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,format=rgb24"
    )
    raw = engine._run(
        "ffmpeg",
        [
            "-filter_threads",
            "1",
            "-threads",
            "2",
            "-ss",
            f"{ms / 1000:.3f}",
            "-noaccurate_seek",
            *engine._input(path),
            "-map",
            "0:V:0",
            "-vf",
            filters,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout=12,
    )
    if len(raw) != _WIDTH * _HEIGHT * 3:
        raise ValueError("Could not read a frame at the requested source time")
    return Image.frombytes("RGB", (_WIDTH, _HEIGHT), raw)


def _times(mark: planner.Range) -> list[int]:
    # Sample inside the shot, away from transitions and exclusive end points.
    first, stop = ceil(mark.start * 1000), ceil(mark.end * 1000)
    if first >= stop:
        raise ValueError("Select a range containing at least one millisecond")
    return [min(first + round((stop - first) * f), stop - 1) for f in (0.1, 0.5, 0.9)]


def _label(ms: int) -> str:
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{ms:03}"


def storyboard(root: Path, ranges: list[planner.Range]) -> bytes:
    """One numbered row per input range. Return only the JPEG, without source paths."""
    if not 1 <= len(ranges) <= 8:
        raise ValueError("Choose 1 to 8 ranges per storyboard")
    root = root.resolve(strict=True)
    paths = [source(root, mark.file) for mark in ranges]
    info = {path: engine._inspect(path)[0] for path in set(paths)}
    rows = []
    for number, (path, mark) in enumerate(zip(paths, ranges, strict=True), 1):
        if not info[path]["width"] or mark.end > info[path]["duration"]:
            raise ValueError(f"Range {number} is outside the source video")
        rows.append((path, _times(mark)))

    width = 2 * _MARGIN + _GUTTER + 3 * _WIDTH + 2 * _GAP
    sheet = Image.new("RGB", (width, _MARGIN + _ROW * len(rows)), "#f7f5ef")
    draw = ImageDraw.Draw(sheet)
    number_font = ImageFont.load_default(size=22)
    time_font = ImageFont.load_default(size=17)
    for i, (path, times) in enumerate(rows):
        y = _MARGIN + i * _ROW
        draw.text((_MARGIN, y), f"{i + 1:02}", fill="#ae2f1d", font=number_font, anchor="lt")
        draw.rectangle((_MARGIN, y + 28, _MARGIN + 24, y + 29), fill="#ae2f1d")
        for column, ms in enumerate(times):
            x = _MARGIN + _GUTTER + column * (_WIDTH + _GAP)
            sheet.paste(_frame(path, ms), (x, y))
            draw.text((x, y + _HEIGHT + 8), _label(ms), fill="#1c1b19", font=time_font, anchor="lt")

    # Highly textured footage can outweigh an entire text conversation.
    for quality in (86, 68, 48, 30):
        buffer = BytesIO()
        sheet.save(buffer, format="JPEG", quality=quality, optimize=True)
        if buffer.tell() <= _MAX_BYTES:
            return buffer.getvalue()
    raise ValueError("Storyboard is too large. Request fewer ranges.")
