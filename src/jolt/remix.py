"""Append selected dialogue on a 120 BPM grid, preserving the original review cut."""

from pydantic import Field, model_validator

from .model import DURATIONS, FPS, Clip, Cue, Edit, Strict
from .style import Overlay

_BEAT = FPS // 2  # 15 frames. Triplets divide this evenly, eighth notes would drift.
_EPS = 1e-8  # Planner publishes timeline anchors to nine decimal places.


class RemixBeat(Strict):
    """Repeat part of one protected line, without borrowing neighbouring words."""

    range_index: int = Field(
        ge=0, lt=120, strict=True, description="Zero-based index in the original request.ranges"
    )
    offset: float = Field(0, ge=0, lt=600, description="Seconds from this protected line's start")
    beats: int = Field(1, ge=1, le=8, strict=True, description="Half-second beats per phrase")
    repeat: int = Field(1, ge=1, le=8, strict=True, description="Total plays of this phrase")
    stutter: bool = Field(
        False,
        strict=True,
        description="Repeat the first five frames and their audio three times in one beat",
    )
    text: str = Field("", max_length=32, description="Optional word to flash over the filmstrip")
    dry: bool = Field(
        False,
        strict=True,
        description="End on this callback once, without the score or remix effects",
    )

    @model_validator(mode="after")
    def check_pattern(self):
        if self.stutter and self.beats != 1:
            raise ValueError("A stutter takes one beat. Use repeat for more triplets.")
        if self.dry and (self.repeat != 1 or self.stutter or self.text):
            raise ValueError("A dry callback plays once without stutter or flash text")
        if self.text and (not self.text.strip() or not self.text.isprintable()):
            raise ValueError("Flash text must be one visible line")
        return self

    @property
    def cuts(self) -> int:
        return self.repeat * (3 if self.stutter else 1)

    @property
    def frames(self) -> int:
        return _BEAT // 3 if self.stutter else _BEAT * self.beats


def remix_seconds(beats: list[RemixBeat]) -> float:
    """Reserve the whole ending before allocating any optional dialogue handles."""
    if any(b.dry for b in beats[:-1]):
        raise ValueError("Only the last phrase may be a dry callback")
    if sum(b.cuts for b in beats) >= 120:
        raise ValueError("Leave space for the original cut within the 120 clip limit")
    return sum(b.frames * b.cuts for b in beats) / FPS


def _take(edit: Edit, anchor: dict, beat: RemixBeat) -> Clip:
    # An anchor is on the *final* clock. Merges, padding and replays mean the
    # source clip number need not match either the anchor or the range index.
    start, end = anchor["start"], anchor["end"]
    length = beat.frames / FPS
    if start + beat.offset + length > end + _EPS:
        raise ValueError(f"Remix phrase extends beyond protected range {beat.range_index}")
    at = 0
    for clip in edit.clips:
        left = at / FPS
        at += clip.frames
        if clip.file == anchor["file"] and left - _EPS <= start < end <= at / FPS + _EPS:
            offset = max(0.0, start - left + beat.offset)
            return clip.model_copy(update={"start": clip.start + offset, "duration": length})
    raise ValueError(f"Remix anchor {beat.range_index} must fit inside one matching clip")


def _captions(edit: Edit, start: float, duration: float, at: float):
    # Local SRTs follow clip.start in the renderer. Carry explicit caption
    # overrides too, clipped exactly to the selected excerpt on each play.
    for layer in edit.overlays or ():
        if layer.kind == "caption":
            a = max(layer.at, start)
            b = min(layer.at + layer.duration, start + duration)
            if b - a > _EPS:
                yield layer.model_copy(update={"at": at + (a - start), "duration": b - a})


def _score(edit: Edit, seconds: float) -> list[Cue]:
    # A cue reaching beyond the previous cut used to be trimmed at export.
    # Keep that boundary, including when the whole ending is dry.
    at = edit.frames / FPS
    cues = []
    for cue in edit.cues:
        length = cue.duration or (DURATIONS[cue.sound] - cue.offset)
        if cue.at + length > at:
            cue = cue.model_copy(update={"duration": at - cue.at})
        cues.append(cue)
    if seconds:
        cues.append(Cue(sound="loop", at=at, duration=seconds, offset=8, gain_db=-18))
        if seconds >= 2:
            cues.append(Cue(sound="button", at=at + seconds - 2, duration=2, gain_db=-21))
    return cues


def apply_remix(
    edit: Edit, anchors: list[dict], beats: list[RemixBeat], *, music: bool = True
) -> tuple[Edit, list[dict]]:
    """Resolve all references against the original plan and append audit spans per cut."""
    seconds = remix_seconds(beats)
    if not beats:
        return edit, anchors
    if edit.soundtrack is not None:
        raise ValueError("Remove the replacement soundtrack before remixing the original clips")
    if len(edit.clips) + sum(b.cuts for b in beats) > 120:
        raise ValueError("Original shots and remix exceed the 120 clip limit")
    if edit.frames / FPS + seconds > 600:
        raise ValueError("Remix exceeds the ten minute edit limit")
    by_range = {a["range_index"]: a for a in anchors}
    if len(anchors) != len(by_range):
        raise ValueError("Remix needs a unique original anchor for each range")
    clips = list(edit.clips)
    layers = list(edit.overlays or ())
    spans = list(anchors)
    frame = edit.frames
    for beat in beats:
        anchor = by_range.get(beat.range_index)
        if anchor is None:
            raise ValueError(f"No original anchor for remix range {beat.range_index}")
        take = _take(edit, anchor, beat)
        for i in range(beat.cuts):
            at = frame / FPS
            if not beat.dry:
                zoom = min(3, take.zoom * (1.04 + min(i, 4) * 0.09))
                color = ("gold", "mint", "paper", "red")[(len(clips) - len(edit.clips)) % 4]
                layers.append(Overlay(kind="remix", at=at, duration=take.duration, color=color))
                if beat.text:
                    layers.append(
                        Overlay(
                            kind="counter",
                            text=beat.text,
                            at=at,
                            duration=take.duration,
                            color=color,
                        )
                    )
                clips.append(take.model_copy(update={"zoom": zoom}))
            else:
                clips.append(take)
            layers.extend(_captions(edit, anchor["start"] + beat.offset, take.duration, at))
            frame += beat.frames
            spans.append(
                {
                    "range_index": beat.range_index,
                    "file": take.file,
                    "start": at,
                    "end": frame / FPS,
                    "remix": True,
                }
            )
    if beats[-1].dry:
        seconds -= beats[-1].frames / FPS
    cues = _score(edit, seconds if music else 0)
    return Edit.model_validate(
        {**edit.model_dump(), "clips": clips, "overlays": layers or None, "cues": cues}
    ), spans
