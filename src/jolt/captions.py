"""Carry local UTF-8 SubRip captions through the same cuts as the picture."""

import math
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from .model import FPS, Edit, source

_STAMP = r"[0-9]{2,}:[0-5][0-9]:[0-5][0-9],[0-9]{3}"
_RANGE = re.compile(rf"({_STAMP})[ \t]*-->[ \t]*({_STAMP})")
_MAX_INPUT = 16 * 1024 * 1024
MAX_RENDER_CHARS = 8192
_MAX_OUTPUT = 64 * 1024 * 1024


@dataclass
class _Caption:
    start: int
    end: int
    text: str
    occurrences: int = 0


def _track(root: Path, name: str) -> Path:
    if not isinstance(name, str) or re.search(r"[:\x00-\x1f]", name):
        raise ValueError("Use a relative local subtitle path")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".srt":
        raise ValueError("Use a relative local SRT path")
    path = (root / path).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() != ".srt":
        raise ValueError("Subtitle unavailable under media root")
    return path


def _millis(text: str) -> int:
    h, m, s, ms = map(int, re.split("[:,]", text))
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def _stamp(ms: int) -> str:
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def _parse(data: bytes) -> list[_Caption]:
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        raise ValueError("Subtitles must be UTF-8") from None
    if not text.strip() or re.search(r"[\x00-\x08\x0b-\x1f]", text):
        raise ValueError("Expected non-empty SubRip text")
    captions = []
    seen = set()
    for i, block in enumerate(re.split(r"\n(?:[ \t]*\n)+", text.strip()), 1):
        lines = block.split("\n", 2)
        if len(lines) != 3 or not re.fullmatch(r"[0-9]+", lines[0].strip()):
            raise ValueError(f"Invalid subtitle block {i}")
        number, timing, body = lines
        match = _RANGE.fullmatch(timing.strip())
        if (
            not match
            or not body.strip()
            or any(_RANGE.fullmatch(line.strip()) for line in body.splitlines())
        ):
            raise ValueError(f"Invalid subtitle timing or text in block {i}")
        start, end = map(_millis, match.groups())
        if end <= start:
            raise ValueError(f"Non-positive subtitle duration in block {i}")
        index = number.strip().lstrip("0")
        if index in seen:
            raise ValueError(f"Duplicate subtitle index in block {i}")
        seen.add(index)
        captions.append(_Caption(start, end, body))
    return sorted(captions, key=lambda c: c.start)


def retime(root: Path, edit: Edit, tracks: dict[str, str], output: str) -> dict:
    """Clip, repeat and renumber SRT cues. Split counts source cues emitted more than once."""
    root = root.resolve(strict=True)
    if not isinstance(output, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_. -]{0,99}\.srt", output
    ):
        raise ValueError("Use a new SRT filename in the media root")
    dest = root / output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Output already exists")
    if not isinstance(tracks, dict) or not 1 <= len(tracks) <= len(edit.clips):
        raise ValueError("Provide a subtitle track for at least one clip in the edit")

    paths = [source(root, clip.file) for clip in edit.clips]
    by_file: dict[Path, list[_Caption]] = {}
    remaining = _MAX_INPUT
    for video, subtitle in tracks.items():
        if not isinstance(video, str) or not video:
            raise ValueError("Track keys must be video paths")
        path = source(root, video)
        if path not in paths or path in by_file:
            raise ValueError("Each subtitle track must refer to a distinct video in the edit")
        with _track(root, subtitle).open("rb") as stream:
            data = stream.read(remaining + 1)
        remaining -= len(data)
        if remaining < 0:
            raise ValueError("Combined subtitle inputs exceed 16 MiB")
        by_file[path] = _parse(data)

    written = 0
    frame = 0
    with TemporaryDirectory(dir=root, prefix=".jolt-") as folder:
        tmp = Path(folder) / "captions.srt"
        with tmp.open("xb") as stream:
            for clip, path in zip(edit.clips, paths, strict=True):
                # Keep fractional milliseconds until a final output boundary.
                # Every clip advances the clock, including those without text.
                at = Fraction(frame * 1000, FPS)
                start = Fraction(str(clip.start)) * 1000
                end = start + Fraction(clip.frames * 1000, FPS)
                frame += clip.frames
                first, last = math.floor(start), math.ceil(end)
                for caption in by_file.get(path, ()):
                    if caption.start >= last:
                        break
                    if caption.end <= first:
                        continue
                    a = round(at + (max(caption.start, start) - start))
                    b = round(at + (min(caption.end, end) - start))
                    if b <= a:
                        continue
                    written += 1
                    caption.occurrences += 1
                    block = f"{written}\n{_stamp(a)} --> {_stamp(b)}\n{caption.text}\n\n"
                    stream.write(block.encode("utf-8"))
                    if stream.tell() > _MAX_OUTPUT:
                        raise ValueError("Retimed subtitles exceed 64 MiB")
        # Linking, rather than replacing, also prevents a concurrent overwrite.
        os.link(tmp, dest)

    counts = [c.occurrences for track in by_file.values() for c in track]
    dropped = counts.count(0)
    return {
        "output": output,
        "kept": len(counts) - dropped,
        "split": sum(n > 1 for n in counts),
        "dropped": dropped,
        "written": written,
    }
