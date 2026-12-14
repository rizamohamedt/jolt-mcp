"""Compile creative decisions into ordinary, inspectable edit data."""

from dataclasses import dataclass

from .model import FPS, Clip, Cue
from .style import Look, Overlay


@dataclass(frozen=True)
class Pick:
    clip: Clip
    at: int
    offset: float
    silent: bool


def available(seconds, finish):
    """Reserve the closing loop before allocating the setup and reaction handles."""
    left = seconds - (finish.remix if finish else 0)
    if left < 0.1 - 1e-9:
        raise ValueError("Allow time for the source clips as well as the remix")
    return left


def _recap(picks, clips, layers, frames, seconds):
    """Take the opening of each protected line on an exact 120 BPM grid.

    Each half-second is an actual Clip. Audio, frames and retimed captions follow
    the same source in-point. Never select material outside the approved cut.
    """
    choices = [p for p in picks if p.clip.frames >= FPS // 2]
    if not choices:
        raise ValueError("A remix needs at least one selected shot lasting half a second")
    count = seconds * 2
    if len(clips) + count > 120:
        raise ValueError("Leave room for the remix inside the 120 clip limit")
    for i in range(count):
        # Sample across the full story, return to the opening for the last beat.
        index = i % len(choices) if len(choices) < count else i * len(choices) // count
        pick = choices[index if i != count - 1 else 0]
        source = pick.clip
        repeat = 0 if i == count - 1 else i // len(choices)
        offset = min(max(0, pick.offset) + repeat * 0.5, source.frames / FPS - 0.5)
        clips.append(
            source.model_copy(
                update={
                    "duration": 0.5,
                    "start": source.start + offset,
                    "zoom": min(3, source.zoom * (1.02 + 0.06 * (i % 3))),
                }
            )
        )
        layers.append(
            Overlay(
                kind="remix",
                at=frames / FPS + i / 2,
                duration=0.5,
                color=("gold", "mint", "paper", "red")[i % 4],
            )
        )


def compile_finish(request, shots, clips, cues):
    """Keep critical effects attached to their source marks when the user reorders them."""
    config = request.finish
    layers = []
    picks = []
    frame = 0
    can_score = request.sounds and request.style != "clean"
    for i, (shot, clip) in enumerate(zip(shots, clips, strict=True)):
        beat, accent, _ = shot.direction()
        offset = min(m.start for _, m in shot.marks) - clip.start
        picks.append(Pick(clip, frame, offset, beat == "setup" or accent == "none"))
        at = frame / FPS
        duration = clip.frames / FPS
        regions = [m.crop for _, m in shot.marks if m.crop]
        if regions:
            if any(c != regions[0] for c in regions):
                raise ValueError("Merged ranges need the same crop. Use replay for separate shots.")
            clip.crop = regions[0]
        for _, mark in shot.marks:
            start = max(0, mark.start - clip.start)
            span = min(mark.end - clip.start, duration) - start
            if mark.line:
                layers.append(Overlay(kind="caption", text=mark.line, at=at + start, duration=span))
            if mark.graphic or mark.label:
                layers.append(
                    Overlay(
                        kind=mark.graphic or "stamp",
                        text=mark.label,
                        at=at + start,
                        duration=span,
                        color="mint" if beat == "setup" else "gold",
                    )
                )
        if config and config.punch:
            replay = any(m.replay for _, m in shot.marks)
            if replay:
                layers.append(Overlay(kind="replay", at=at, duration=duration, color="red"))
            elif beat in ("payoff", "reaction", "callback") or (beat == "auto" and i % 3 == 1):
                hit = min(max(0, offset), duration - 0.1)
                layers.append(
                    Overlay(kind="punch", at=at + hit, duration=min(1.12, duration - hit))
                )
        frame += clip.frames

    if config and config.music and can_score:
        for j, p in enumerate(picks):
            if p.silent or p.clip.duration < 1.2 or j % 4 == 3:
                continue
            cues.append(
                Cue(
                    sound="loop" if j % 4 == 2 else "rhythm",
                    at=p.at / FPS,
                    offset=(j * 4) % 24,
                    duration=p.clip.frames / FPS - 0.18,
                    gain_db=-22,
                )
            )
    if config and config.remix:
        _recap(picks, clips, layers, frame, config.remix)
        if config.music and can_score:
            cues.extend(
                [
                    Cue(sound="loop", at=frame / FPS, duration=config.remix, offset=8, gain_db=-15),
                    Cue(sound="fill", at=frame / FPS + config.remix - 2, gain_db=-21),
                ]
            )
    look = (
        Look.model_validate(config.model_dump(include=set(Look.model_fields))) if config else None
    )
    return look, layers or None
