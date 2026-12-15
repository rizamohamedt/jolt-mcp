"""Read bounded dialogue context for one moment in a source recording."""

from pathlib import Path

from . import captions, engine, semantic, transcribe
from .model import source


def _load(root, video, duration, notes, raw=None):
    side = video.with_suffix(".srt")
    if raw is None and (side.is_symlink() or not side.is_file()):
        notes.append("No regular same-name SRT. Provide one or request local transcription.")
        return []
    try:
        if raw is None:
            path = captions._track(root, side.relative_to(root).as_posix())
            with path.open("rb") as stream:
                raw = stream.read(captions._MAX_INPUT + 1)
        if len(raw) > captions._MAX_INPUT or raw.count(b"-->") > 100_000:
            notes.append("Use a subtitle track up to 16 MiB and 100,000 cues.")
            return []
        cues = captions._parse(raw)
    except (OSError, ValueError):
        notes.append("Could not read this UTF-8 SRT. Check the subtitle format.")
        return []
    if any(len(cue.text) > captions.MAX_RENDER_CHARS for cue in cues):
        notes.append("Shorten each subtitle to 8192 characters or fewer.")
        return []
    # Match dialogue analysis. Allow a small timestamp rounding error at EOF.
    valid = [
        cue
        for cue in cues
        if cue.start / 1000 < duration and cue.end / 1000 <= duration + 0.05 + 1e-9
    ]
    if skipped := len(cues) - len(valid):
        notes.append(f"Skipped {skipped} subtitle cues outside the video.")
    return valid


def read_dialogue(
    root: Path,
    file: str,
    at: float = 0,
    before: int = 2,
    after: int = 4,
    excerpts: bool = False,
    listen: bool = True,
) -> dict:
    """Focus the latest active subtitle or the next one, with source times in seconds."""
    if type(at) not in (int, float) or not 0 <= at <= 43200:
        raise ValueError("at must be a source time from 0 to 43,200 seconds")
    if any(type(n) is not int or not 0 <= n <= 8 for n in (before, after)):
        raise ValueError("before and after must each be integers from 0 to 8")
    if type(excerpts) is not bool:
        raise ValueError("excerpts must be a boolean")
    if type(listen) is not bool:
        raise ValueError("listen must be a boolean")
    root = root.resolve(strict=True)
    video = source(root, file)
    if video != root / file:
        raise ValueError("Choose a video without symlinks")
    name = video.relative_to(root).as_posix()
    info = engine.probe(root, name)
    duration = info["duration"]
    if not info["width"] or not 0.1 <= duration <= 43200:
        raise ValueError("Choose a video between 0.1 seconds and 12 hours")

    skipped = []
    tracks = transcribe.listen(root, {name: info}, skipped) if listen else {}
    notes = [row["reason"] for row in skipped]
    cues = _load(root, video, duration, notes, tracks.get(name))
    focus = len(cues)
    for i, cue in enumerate(cues):
        if cue.start / 1000 > at:
            if focus == len(cues):
                focus = i
            break
        if at < min(cue.end / 1000, duration):
            focus = i
    left = max(0, focus - before)
    right = min(len(cues), focus + after + 1)
    window = cues[left:right]
    # A timestamp cannot distinguish simultaneous speakers. Never return
    # a cursor that would send the client straight back to the same cue.
    previous, following = left - 1, right
    if window:
        while previous >= 0 and cues[previous].start == window[0].start:
            previous -= 1
        while following < len(cues) and cues[following].start == window[-1].start:
            following += 1
        if previous != left - 1 or following != right:
            notes.append("More cues share a timestamp at this boundary. Try a wider window.")
    result = {
        "file": name,
        "duration": duration,
        "focus_index": focus - left if focus < len(cues) else None,
        "ranges": [
            {"file": name, "start": c.start / 1000, "end": min(c.end / 1000, duration)}
            for c in window
        ],
        "previous_at": cues[previous].start / 1000 if previous >= 0 else None,
        "next_at": cues[following].start / 1000 if following < len(cues) else None,
        "notes": notes,
    }
    if excerpts:
        result["excerpts"] = [semantic._visible(c.text)[:160] for c in window]
    if focus == len(cues):
        if at >= duration:
            notes.append("Requested time is at or beyond the end of the recording.")
        elif cues:
            notes.append("No dialogue at or after this time. Only earlier lines are shown.")
        # Keep an optional manual inspection range separate from any subtitle evidence.
        start = max(0, min(at - 2, duration - 5))
        result["preview_range"] = {"file": name, "start": start, "end": min(duration, start + 5)}
    return result
