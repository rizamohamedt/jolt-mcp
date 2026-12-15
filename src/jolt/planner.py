"""Assemble a reviewable cut around protected lines without rendering media."""

from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_serializer, model_validator

from . import engine
from .finish import available, compile_finish
from .model import DURATIONS, FPS, Clip, Cue, Edit, Sound, Strict, source
from .style import Crop, Finish, Graphic

Beat = Literal["auto", "setup", "payoff", "reaction", "callback", "deadpan"]
Aspect = Annotated[
    Literal["16:9", "9:16", "1:1"],
    Field(
        description=(
            "Choose landscape 1280×720, portrait 720×1280 or square 1080×1080. "
            "Default cuts pad to fit. Finishing can crop for stage or fill."
        )
    ),
]
_FRAME_SIZES = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (1080, 1080)}


class Range(Strict):
    """One span of source dialogue to keep intact."""

    file: str = Field(description="Video path relative to the media root")
    start: float = Field(ge=0, description="First protected source second")
    end: float = Field(gt=0, description="End of the protected line, in source seconds")
    label: str = Field(
        "",
        max_length=75,
        description="Text for this moment. Poll format is question | first choice | punchline.",
    )
    graphic: Graphic | None = Field(None, description="Timed effect covering this source range")
    line: str = Field(
        "", max_length=140, description="Optional explicit caption for this line, overriding SRT"
    )
    crop: Crop | None = None
    beat: Beat = Field(
        "auto",
        description=(
            "Troll timing for this shot. Auto uses timing and available quiet space. "
            "Setup stays dry, payoff lands a sting, reaction gets a double take, "
            "callback leads with a rewind, deadpan waits before the response."
        ),
    )
    accent: Literal[Sound, "none"] | None = Field(
        None,
        description=(
            "Replace automatic cues with one named sound after the line if there is room. "
            "Use 'none' to keep this shot dry. Clean style and sounds=false always mute cues."
        ),
    )
    zoom: float = Field(
        1, ge=1, le=3, description="Centered punch-in for the whole shot. 1 keeps the full frame."
    )
    replay: bool = Field(
        False,
        strict=True,
        description=(
            "Keep this entry as its own shot in request order, even if it overlaps another. "
            "For a callback, list the original range again with replay=true and beat='callback'."
        ),
    )

    @model_serializer(mode="wrap")
    def _compact(self, handler):
        # Keep ordinary selects interchangeable with the original file/start/end triples.
        data = handler(self)
        for name in ("beat", "accent", "zoom", "replay", "label", "graphic", "line", "crop"):
            if data.get(name) == type(self).model_fields[name].default:
                data.pop(name, None)
        return data

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("A protected range must end after it starts")
        return self


class Request(Strict):
    """An ordered list of protected lines and an upper bound on the cut length."""

    ranges: list[Range] = Field(min_length=1, max_length=120)
    target_seconds: float = Field(ge=0.1, le=600)
    output: str = "rough-cut.mp4"
    finish: Finish | None = None
    aspect: Aspect = "16:9"
    setup: float = Field(1.5, ge=0, le=600, description="Desired seconds before each line")
    reaction: float = Field(1.0, ge=0, le=600, description="Desired seconds after each line")
    style: Literal["clean", "playful", "troll", "cinema"] = Field(
        "playful",
        description="Clean keeps source audio. Playful adds gentle accents. Troll adds comic setups and hits. Cinema uses swells and dramatic stings.",
    )
    sounds: bool = Field(True, description="Add short, ducked cues in available reaction time")


def _frames(seconds: float) -> int:
    # Correct round-off when e.g. 29 frames arrive as 0.9666666666666667.
    return floor(round(seconds * FPS, 9))


@dataclass
class _Shot:
    file: str
    first: int
    stop: int
    marks: list[tuple[int, Range]]
    shift: float = 0.0
    before: int = 0
    after: int = 0

    @property
    def order(self):
        return min(index for index, _ in self.marks)

    @property
    def minimum(self):
        return self.stop - self.first

    def time(self, frame: int) -> float:
        return self.shift + frame / FPS

    def direction(self):
        """Use the latest explicit choices. Mute wins, and the strongest crop applies once."""
        marks = sorted((mark for _, mark in self.marks), key=lambda m: m.end, reverse=True)
        beat = next((m.beat for m in marks if m.beat != "auto"), "auto")
        accent = next((m.accent for m in marks if m.accent is not None), None)
        if any(m.accent == "none" for m in marks):
            accent = "none"
        return beat, accent, max(m.zoom for m in marks)


def _shots(file, marks, duration, setup, reaction, *, separate=False):
    """Divide gaps among ordinary shots. Each replay gets its own source handles."""
    last = _frames(duration)
    if last < 3:
        raise ValueError(f"{file} is shorter than the minimum clip length")
    shots, replays = [], []
    for index, mark in sorted(marks, key=lambda m: m[1].start):
        if mark.end > duration:
            raise ValueError(f"Range {index + 1} ends beyond {file}")
        # An off-grid end of file needs a subframe source seek. Align the last
        # complete frame to the file end while retaining a whole-frame length.
        shift = max(0.0, duration - last / FPS) if mark.end > last / FPS else 0.0
        first = min(_frames(mark.start - shift), last - 3)
        stop = max(first + 3, ceil(round((mark.end - shift) * FPS, 9)))
        if not separate and not mark.replay and shots and first <= shots[-1].stop:
            prev = shots.pop()
            combined = prev.marks + [(index, mark)]
            shift = max(shift, prev.shift)
            first = min(first, _frames(combined[0][1].start - shift))
            stop = max(first + 3, ceil(round((max(m.end for _, m in combined) - shift) * FPS, 9)))
        else:
            combined = [(index, mark)]
        if first < 0:
            raise ValueError(f"No whole-frame cut of {file} can preserve both endpoints")
        shot = _Shot(file, first, stop, combined, shift)
        if mark.replay:
            shot.before = min(setup, first)
            shot.after = min(reaction, last - stop)
            replays.append(shot)
        else:
            shots.append(shot)

    if not shots:
        return replays
    shots[0].before = min(setup, shots[0].first)
    shots[-1].after = min(reaction, last - shots[-1].stop)
    for left, right in pairwise(shots):
        # Share this gap only once, even when these shots will play out of order.
        gap = max(0, right.first - left.stop)
        left.after, right.before = _apportion([reaction, setup], gap)
    return shots + replays


def _apportion(wants: list[int], available: int) -> list[int]:
    """Allocate whole frames proportionally, resolving equal remainders in order."""
    total = sum(wants)
    if total <= available:
        return wants
    shares = [n * available // total for n in wants]
    order = sorted(range(len(wants)), key=lambda i: -(wants[i] * available % total))
    for i in order[: available - sum(shares)]:
        shares[i] += 1
    return shares


_RATE = 12_000
_STRIDE = _RATE // FPS


def _audio(path, start, seconds):
    raw = engine._run(
        "ffmpeg",
        [
            "-ss",
            str(start),
            *engine._input(path),
            "-map",
            "0:a:0",
            "-t",
            str(seconds),
            "-ar",
            str(_RATE),
            "-ac",
            "2",
            "-f",
            "f32le",
            "pipe:1",
        ],
        timeout=30,
    )
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def _quiet_move(
    path: Path, edge: float, direction: int, padding: int, quiet: list[bool] | None = None
) -> int:
    """Snap an edge inwards and optionally measure quiet frames nearest the protected line."""
    steps = min(6, padding // 2)
    if not steps or (edge < 0.01 and quiet is None):
        return 0
    window = _RATE // 50
    start = edge - 0.01 - (steps / FPS if direction < 0 else 0)
    end = start + steps / FPS + 0.02
    # A single seek covers both the edge and the cue window on normal handles.
    # With exceptionally long handles, skip the middle instead of decoding minutes.
    count = min(padding, 2 * FPS)
    near = edge + ((padding - count) if direction > 0 else -padding) / FPS
    shared = quiet is not None and padding <= 6 * FPS
    left = max(0, min(start, near) if shared else start)
    right = max(end, near + count / FPS) if shared else end
    audio = _audio(path, left, right - left)
    if quiet is not None:
        offset = max(0, round((near - left) * _RATE))
        sample = audio[offset:] if shared else _audio(path, max(0, near), count / FPS)
        # Silence after an audio track ends is valid padding. Measure channels
        # together so opposite stereo phases cannot cancel and fake a pause.
        length = count * _STRIDE
        sample = np.pad(sample[:length], ((0, max(0, length - len(sample))), (0, 0)))
        power = (sample.reshape(count, -1) ** 2).mean(axis=1)
        if direction > 0:
            power = power[::-1]
        quiet.extend((power <= engine._ACTIVITY_RMS**2).tolist())

    if start < 0:
        return 0
    audio = audio[round((start - left) * _RATE) :]
    if len(audio) < steps * _STRIDE + window:
        return 0
    levels = []
    for i in range(steps + 1):
        at = i * _STRIDE
        levels.append(float(np.sqrt(np.mean(audio[at : at + window] ** 2))))
    if direction < 0:
        levels.reverse()
    # Avoid trading away useful context for tiny changes or differences in silence.
    if levels[0] < 0.001 or min(levels) > levels[0] * 0.5:
        return 0
    return next(i for i, rms in enumerate(levels) if rms <= max(0.001, 1.25 * min(levels)))


def plan(root: Path, request: Request, *, joins: set[int] | None = None) -> dict:
    """Ordinary plans merge touching lines. Stories preserve the given order.

    When joins is supplied every mark is a separate shot. A joined mark cuts
    straight into the next one, without padding either side of that cut.
    """
    if joins is not None and not joins.issubset(range(len(request.ranges) - 1)):
        raise ValueError("A join must have a following shot")
    root = root.resolve(strict=True)
    by_file = {}
    for index, mark in enumerate(request.ranges):
        file = source(root, mark.file).relative_to(root).as_posix()
        by_file.setdefault(file, []).append((index, mark))

    media = {file: engine.probe(root, file) for file in by_file}
    shots = []
    for file, marks in by_file.items():
        info = media[file]
        if not info["width"]:
            raise ValueError(f"{file} has no video stream")
        shots.extend(
            _shots(
                file,
                marks,
                info["duration"],
                _frames(request.setup),
                _frames(request.reaction),
                separate=joins is not None,
            )
        )
    shots.sort(key=lambda s: s.order)
    if joins:
        for index in joins:
            shots[index].after = shots[index + 1].before = 0
    required = sum(s.minimum for s in shots)
    budget = _frames(available(request.target_seconds, request.finish))
    if required > budget:
        raise ValueError(
            f"Protected dialogue needs at least {required} frames "
            f"({ceil(required * 1000 / FPS) / 1000:.3f} s). Budget allows {budget} frames."
        )

    wants = [n for shot in shots for n in (shot.before, shot.after)]
    padding = _apportion(wants, budget - required)
    clips, anchors, cues, skipped = [], [], [], []
    clock = snapped = 0
    for index, shot in enumerate(shots):
        before, after = padding[2 * index : 2 * index + 2]
        first, stop = shot.first - before, shot.stop + after
        beat, accent, zoom = shot.direction()
        enabled = request.sounds and request.style != "clean" and accent != "none"
        listen = enabled and request.style == "troll" and accent is None and beat != "setup"
        leading, trailing = [], []
        if media[shot.file]["has_audio"]:
            path = root / shot.file
            a = _quiet_move(path, shot.time(first), 1, before, leading if listen else None)
            b = _quiet_move(path, shot.time(stop), -1, after, trailing if listen else None)
            first += a
            stop -= b
            snapped += int(a > 0) + int(b > 0)

        clip = Clip(
            file=shot.file, start=shot.time(first), duration=(stop - first) / FPS, zoom=zoom
        )
        clips.append(clip)
        for original, mark in shot.marks:
            anchors.append(
                {
                    "range_index": original,
                    "file": clip.file,
                    "start": round(clock / FPS + (mark.start - clip.start), 9),
                    "end": round(clock / FPS + (mark.end - clip.start), 9),
                }
            )

        # All accents fit strictly within optional padding. Merged lines share
        # a single setup and reaction. The original speech timing is untouched.
        if enabled:
            line_in, line_out = shot.first - first, shot.stop - first
            if accent is not None:
                room = clip.frames - line_out - 5
                if room >= 3:
                    _add(cues, accent, clock + line_out + 3, room, -16)
                else:
                    skipped.append(f"Shot {index + 1} has no reaction space for {accent}.")
            elif request.style == "troll":
                _troll(cues, beat, clock, line_in, line_out, clip.frames, leading, trailing)
            else:
                _punctuate(cues, request.style, index, clock, line_in, line_out, clip.frames)
        clock += clip.frames

    width, height = _FRAME_SIZES[request.aspect]
    original_count = len(clips)
    look, layers = compile_finish(request, shots, clips, cues)
    edit = Edit(
        look=look,
        overlays=layers,
        clips=clips,
        cues=cues,
        output=request.output,
        width=width,
        height=height,
    )
    duration = edit.frames / FPS
    slack = round(request.target_seconds - duration, 9)
    diagnostics = [
        (
            f"Kept {len(anchors)} protected ranges in {original_count} shots. "
            f"Merged {len(anchors) - original_count} touching or overlapping ranges."
        ),
        f"Used {clock - required} padding frames. Moved {snapped} edges to quieter audio.",
        f"Placed {len(cues)} sound cues. Music ducks under foreground audio."
        if request.finish and request.finish.music and request.sounds and request.style != "clean"
        else f"Placed {len(cues)} sound cues outside protected dialogue.",
        *(
            [
                f"Reserved {request.finish.remix}s for {len(clips) - original_count} replay cuts at 120 BPM."
            ]
            if request.finish and request.finish.remix
            else []
        ),
        *skipped,
        f"Duration {duration:.3f} s. Budget slack {slack:.3f} s.",
    ]
    return {
        "edit": edit.model_dump(mode="json", exclude_none=True),
        "anchors": anchors,
        "diagnostics": diagnostics,
        "duration": duration,
        "slack_seconds": slack,
    }


def _add(cues, name, at, length, level):
    cues.append(
        Cue(
            sound=name,
            at=at / FPS,
            duration=min(length / FPS, DURATIONS[name]),
            gain_db=level,
        )
    )


def _gap(quiet: list[bool], padding: int, delay: int) -> tuple[int, int]:
    """First usable pause within 400 ms of a line, measured outwards on either side."""
    limit = min(padding - 2, 2 * FPS)
    if not quiet:
        return delay, max(0, limit - delay)
    start = delay
    for i in range(delay, min(len(quiet), limit)):
        if not quiet[i]:
            if i - start >= 5:
                return start, i - start
            start = i + 1
            if start > 12:
                return delay, 0
    return start, max(0, min(len(quiet), limit) - start)


def _troll(cues, beat, clock, first, stop, frames, leading, trailing):
    """Choose a gesture from the delivery length and nearby pauses, never a shot index."""
    if beat == "setup":
        return

    short = stop - first <= 18
    prior = cues[-1].sound if cues else None
    lead_gap, lead = _gap(leading, first, 3)
    delay, room = _gap(trailing, frames - stop, 10 if beat == "deadpan" else 3)

    # A callback announces a return. For quick interruptions, make space
    # before the line for a snap, without layering hits over one another.
    intro = None
    if beat == "callback" and lead >= 16:
        intro = "rewind"
    elif beat == "auto" and short and lead >= 12 and room >= 5:
        intro = "shutter" if prior == "bonk" else "whoosh"
    elif beat == "payoff" and lead >= 33 and room >= 18:
        intro = "drumroll"
    if intro:
        span = min(lead, ceil(DURATIONS[intro] * FPS))
        _add(cues, intro, clock + first - lead_gap - span, span, -21)

    if room < 5:
        return
    if beat == "deadpan":
        # A clipped groan sounds like a syllable, so keep the pause instead.
        if room < 16:
            return
        hit = "cricket" if room >= 32 else "bruh"
    elif beat == "callback":
        hit = "scratch" if room >= 12 else "pop"
    elif beat == "reaction":
        hit = "gasp" if room >= 18 and not short else "boing" if room >= 12 else "pop"
    elif beat == "payoff":
        # The cymbal enters 300 ms into the rimshot. Keep its decay audible.
        hit = "rimshot" if room >= 17 else "bonk" if room >= 9 else "pop"
    elif room < 9:
        hit = "pop"
    elif short:
        hit = "squeak" if prior == "bonk" and room >= 12 else "bonk"
    elif room >= 40:
        # Let a conspicuously long pause register before the first chirp.
        delay += 7
        room -= 7
        hit = "bruh" if prior == "cricket" else "cricket"
    elif room >= 18:
        hit = "wrong" if prior == "rimshot" else "rimshot"
    else:
        hit = "glitch" if prior == "scratch" else "scratch"
    _add(cues, hit, clock + stop + delay, room, -17 if hit in ("cricket", "bruh") else -14)


def _punctuate(cues, style, index, clock, first, stop, frames):
    def add(name, start, length, level):
        if length >= 3:
            _add(cues, name, clock + start, length, level)

    # Stop the setup at least 100 ms before a line. Leave a gap after the line
    # and stop the reaction before the next shot. No shared mutable random state.
    if style == "playful":
        if frames - stop >= 18 and (not cues or (clock + stop + 3) / FPS - cues[-1].at >= 2):
            add(
                ("coin", "chimes", "ping", "pop", "squeak")[len(cues) % 5],
                stop + 3,
                frames - stop - 6,
                -19,
            )
        return
    lead = first - 3
    room = frames - stop - 5
    if style == "cinema":
        if lead >= 16:
            span = min(lead, 48)
            add(("projector", "clock", "drumroll", "swoosh")[index % 4], lead - span, span, -21)
        if room >= 7:
            add(
                ("slam", "dishoom", "triple", "violin", "seeti", "wedding")[index % 6],
                stop + 3,
                room,
                -16,
            )
