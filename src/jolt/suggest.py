"""Propose an editable first pass from a local video's audio peaks."""

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from . import engine, planner
from .model import FPS, Edit

# Use the planner's limits and the renderer's filename rules before scanning audio.
_TARGET = TypeAdapter(planner.Request.model_fields["target_seconds"].rebuild_annotation())
_STYLE = TypeAdapter(planner.Request.model_fields["style"].rebuild_annotation())
_OUTPUT = TypeAdapter(Edit.model_fields["output"].rebuild_annotation())


def _select(peaks: list[dict], count: int, duration: float, spacing: float) -> list[dict]:
    """Prefer separated highlights, then fill gaps in descending loudness order."""
    ranked = sorted(peaks, key=lambda p: (-p["rms_db"], p["time"]))
    selected = []
    for gap in (max(spacing, duration / (2 * count)), spacing):
        for peak in ranked:
            if len(selected) == count:
                break
            if all(abs(peak["time"] - p["time"]) >= gap - 1e-9 for p in selected):
                selected.append(peak)
    return sorted(selected, key=lambda p: p["time"])


def _mark(file: str, time: float, duration: float, frames: int) -> planner.Range:
    """Protect the peak and a little extra lead-in, sliding inward at media edges."""
    first = max(0, round(time * FPS) - round(0.6 * frames))
    if (first + frames) / FPS > duration:
        # The final audio window may be shorter than a frame. Preserve that tail.
        start, end = max(0, duration - frames / FPS), duration
    else:
        start, end = first / FPS, (first + frames) / FPS
    return planner.Range(file=file, start=start, end=end)


def suggest(
    root: Path,
    file: str,
    target_seconds: float = 30,
    style: str = "playful",
    output: str = "highlights.mp4",
) -> dict:
    """Return a draft and its replannable source ranges without rendering or saving.

    Candidate times refer to the source. Each candidate maps to the same index
    in request.ranges and to the planner anchor with that range_index. Anchors
    refer to the finished timeline.
    """
    try:
        target_seconds = _TARGET.validate_python(target_seconds, strict=True)
    except ValidationError:
        raise ValueError("Choose a target between 0.1 and 600 seconds.") from None
    try:
        style = _STYLE.validate_python(style)
    except ValidationError:
        raise ValueError("Choose clean, playful, troll or cinema for the style.") from None
    try:
        output = _OUTPUT.validate_python(output)
    except ValidationError:
        raise ValueError("Choose a simple .mp4 output filename without folders.") from None
    if (root / output).exists() or (root / output).is_symlink():
        raise ValueError("That output already exists. Choose a new .mp4 filename.")

    info = engine.probe(root, file)
    duration = info["duration"]
    if not info["width"]:
        raise ValueError("Choose a video with an audio track to suggest highlights.")
    if duration < 0.1:
        raise ValueError("This video is too short. Choose a video at least 0.1 seconds long.")
    if not info["has_audio"]:
        raise ValueError("This video has no audio track. Mark the ranges to keep manually.")

    # Aim for roughly six seconds per shot and scan a wider pool so one
    # sustained loud passage is less likely to crowd out other scenes.
    budget = planner._frames(min(duration, target_seconds))
    count = max(1, round(budget / (6 * FPS)))
    peaks = engine.moments(root, file, count=min(100, max(12, 5 * count)))
    if not peaks:
        raise ValueError("No audible peaks found. Mark the ranges to keep manually.")
    candidates = _select(peaks, count, duration, budget / (count * FPS))

    # Keep sparse recordings concise. Extra handles let the planner redistribute
    # the budget when a peak is near a source boundary or another peak.
    per_shot = min(10 * FPS, budget // len(candidates))
    protected = max(3, min(round(1.5 * FPS), per_shot // 3))
    padding = per_shot - protected
    request = planner.Request(
        ranges=[_mark(file, p["time"], duration, protected) for p in candidates],
        target_seconds=target_seconds,
        output=output,
        style=style,
        setup=round(0.9 * padding) / FPS,
        reaction=round(0.6 * padding) / FPS,
    )
    return {
        **planner.plan(root, request),
        "request": request.model_dump(mode="json"),
        "candidates": candidates,
        "requires_review": True,
        "note": (
            "Loudness alone suggested these moments. Peaks can be noise, music or speech. "
            "Review each source range for context and approve the cut before rendering."
        ),
    }
