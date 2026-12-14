"""Page through camera-roll videos without decoding their contents."""

from pathlib import Path

from . import captions, engine, reel, semantic

_MAX_FILES = 4096
_MAX_PAGE = 8
_MAX_TRACK = captions._MAX_INPUT // _MAX_PAGE


def _files(root: Path, folder: str) -> list[Path]:
    relative = Path(folder)
    if not folder.strip() or relative.is_absolute() or "\x00" in folder:
        raise ValueError("Choose a relative folder under the media root")
    directory = root
    for part in relative.parts:
        directory /= part
        if part.startswith(".") or directory.is_symlink():
            raise ValueError("Choose a visible folder without symlinks or parent paths")
    if not directory.resolve().is_relative_to(root) or not directory.is_dir():
        raise ValueError("Folder unavailable under media root")

    videos = []
    for path in directory.iterdir():
        if (
            path.suffix.lower() in reel._VIDEO
            and not path.name.startswith(".")
            and not path.is_symlink()
            and path.is_file()
        ):
            videos.append(path)
            if len(videos) > _MAX_FILES:
                raise ValueError(f"Choose a folder with at most {_MAX_FILES} videos")
    return sorted(videos, key=lambda p: (p.name.casefold(), p.name))


def _excerpts(root: Path, side: Path, duration: float) -> list[dict]:
    path = captions._track(root, side.relative_to(root).as_posix())
    with path.open("rb") as stream:
        data = stream.read(_MAX_TRACK + 1)
    if len(data) > _MAX_TRACK:
        raise ValueError("Subtitle file exceeds the scout limit")
    cues = [cue for cue in captions._parse(data) if cue.end <= duration * 1000]
    if not cues:
        return []
    # The beginning, middle and end of the dialogue may be far from audio peaks.
    samples = []
    for index in sorted({0, len(cues) // 2, len(cues) - 1}):
        cue = cues[index]
        samples.append(
            {
                "start": cue.start / 1000,
                "end": cue.end / 1000,
                "text": semantic._visible(cue.text)[:160],
            }
        )
    return samples


def scout(root: Path, folder: str, offset: int = 0, limit: int = 8, excerpts: bool = False) -> dict:
    """Inspect only the requested page. Count unreadable videos in pagination, not rows."""
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if type(limit) is not int or not 1 <= limit <= _MAX_PAGE:
        raise ValueError(f"limit must be between 1 and {_MAX_PAGE}")
    if type(excerpts) is not bool:
        raise ValueError("excerpts must be a boolean")

    root = root.resolve(strict=True)
    try:
        videos = _files(root, folder)
    except OSError:
        raise ValueError("Folder unavailable under media root") from None
    items, skipped, ranges = [], [], []
    for path in videos[offset : offset + limit]:
        name = path.relative_to(root).as_posix()
        try:
            info = engine.probe(root, name)
        except (ValueError, RuntimeError, OSError):
            skipped.append({"file": name, "reason": "Could not inspect media"})
            continue
        if not info["width"] or not 0.1 <= info["duration"] <= 43200:
            skipped.append({"file": name, "reason": "No picture or duration outside 0.1 s to 12 h"})
            continue

        side = path.with_suffix(".srt")
        item = {
            "row": len(items) + 1,
            "file": name,
            **info,
            "has_subtitles": not side.is_symlink() and side.is_file(),
        }
        if excerpts and item["has_subtitles"]:
            try:
                item["excerpts"] = _excerpts(root, side, info["duration"])
            except (ValueError, OSError):
                item["caption_note"] = "Could not read subtitles. Use a UTF-8 SRT up to 2 MiB."
        items.append(item)
        ranges.append({"file": name, "start": 0, "end": info["duration"]})

    return {
        "total": len(videos),
        "next_offset": offset + limit if offset + limit < len(videos) else None,
        "items": items,
        "skipped": skipped,
        "ranges": ranges,
    }
