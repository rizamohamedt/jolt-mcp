"""Assemble a reviewable cut around protected lines without rendering media."""

from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from . import engine
from .model import DURATIONS, FPS, Clip, Cue, Edit, Strict, source


class Range(Strict):
    """One span of source dialogue to keep intact."""

    file: str = Field(description="Video path relative to the media root")
    start: float = Field(ge=0, description="First protected source second")
    end: float = Field(gt=0, description="End of the protected line, in source seconds")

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


def _shots(file, marks, duration, setup, reaction):
    """Round outwards, merge duplicate dialogue, and divide shared source gaps."""
    last = _frames(duration)
    if last < 3:
        raise ValueError(f"{file} is shorter than the minimum clip length")
    shots = []
    for index, mark in sorted(marks, key=lambda m: m[1].start):
        if mark.end > duration:
            raise ValueError(f"Range {index + 1} ends beyond {file}")
        # An off-grid end of file needs a subframe source seek. Align the last
        # complete frame to the file end while retaining a whole-frame length.
        shift = max(0.0, duration - last / FPS) if mark.end > last / FPS else 0.0
        first = min(_frames(mark.start - shift), last - 3)
        stop = max(first + 3, ceil(round((mark.end - shift) * FPS, 9)))
        if shots and first <= shots[-1].stop:
            prev = shots.pop()
            combined = prev.marks + [(index, mark)]
            shift = max(shift, prev.shift)
            first = min(first, _frames(combined[0][1].start - shift))
            stop = max(first + 3, ceil(round((max(m.end for _, m in combined) - shift) * FPS, 9)))
        else:
            combined = [(index, mark)]
        if first < 0:
            raise ValueError(f"No whole-frame cut of {file} can preserve both endpoints")
        shots.append(_Shot(file, first, stop, combined, shift))

    shots[0].before = min(setup, shots[0].first)
    shots[-1].after = min(reaction, last - shots[-1].stop)
    for left, right in pairwise(shots):
        # Share this gap only once, even when these shots will play out of order.
        gap = right.first - left.stop
        left.after, right.before = _apportion([reaction, setup], gap)
    return shots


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


def _quiet_move(path: Path, edge: float, direction: int, padding: int) -> int:
    """Compare 20 ms stereo RMS windows, moving inward only in optional padding."""
    # Retain at least half of each handle and limit decoding to 220 ms per edge.
    steps = min(6, padding // 2)
    if not steps or edge < 0.01:
        return 0
    rate = 12_000
    stride, window = rate // FPS, rate // 50
    start = edge - 0.01 - (steps / FPS if direction < 0 else 0)
    raw = engine._run(
        "ffmpeg",
        [
            "-ss",
            str(start),
            *engine._input(path),
            "-map",
            "0:a:0",
            "-t",
            str(steps / FPS + 0.02),
            "-ar",
            str(rate),
            "-ac",
            "2",
            "-f",
            "f32le",
            "pipe:1",
        ],
        timeout=30,
    )
    audio = np.frombuffer(raw, "<f4").reshape(-1, 2)
    if len(audio) < steps * stride + window:
        return 0
    levels = []
    for i in range(steps + 1):
        at = i * stride
        levels.append(float(np.sqrt(np.mean(audio[at : at + window] ** 2))))
    if direction < 0:
        levels.reverse()
    # Avoid trading away useful context for tiny changes or differences in silence.
    if levels[0] < 0.001 or min(levels) > levels[0] * 0.5:
        return 0
    return next(i for i, rms in enumerate(levels) if rms <= max(0.001, 1.25 * min(levels)))


def plan(root: Path, request: Request) -> dict:
    """Plan cuts in request order. Overlapping marks share their earliest slot."""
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
            _shots(file, marks, info["duration"], _frames(request.setup), _frames(request.reaction))
        )
    shots.sort(key=lambda s: s.order)
    required = sum(s.minimum for s in shots)
    budget = _frames(request.target_seconds)
    if required > budget:
        raise ValueError(
            f"Protected dialogue needs at least {required} frames "
            f"({ceil(required * 1000 / FPS) / 1000:.3f} s). Budget allows {budget} frames."
        )

    wants = [n for shot in shots for n in (shot.before, shot.after)]
    padding = _apportion(wants, budget - required)
    clips, anchors, cues = [], [], []
    clock = snapped = 0
    for index, shot in enumerate(shots):
        before, after = padding[2 * index : 2 * index + 2]
        first, stop = shot.first - before, shot.stop + after
        if media[shot.file]["has_audio"]:
            path = root / shot.file
            a = _quiet_move(path, shot.time(first), 1, before)
            b = _quiet_move(path, shot.time(stop), -1, after)
            first += a
            stop -= b
            snapped += int(a > 0) + int(b > 0)

        clip = Clip(file=shot.file, start=shot.time(first), duration=(stop - first) / FPS)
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
        if request.sounds and request.style != "clean":
            _punctuate(
                cues,
                request.style,
                index,
                clock,
                shot.first - first,
                shot.stop - first,
                clip.frames,
            )
        clock += clip.frames

    edit = Edit(clips=clips, cues=cues, output=request.output)
    duration = edit.frames / FPS
    slack = round(request.target_seconds - duration, 9)
    diagnostics = [
        (
            f"Kept {len(anchors)} protected ranges in {len(clips)} shots. "
            f"Merged {len(anchors) - len(clips)} touching or overlapping ranges."
        ),
        f"Used {clock - required} padding frames. Moved {snapped} edges to quieter audio.",
        f"Placed {len(cues)} sound cues outside protected dialogue.",
        f"Duration {duration:.3f} s. Budget slack {slack:.3f} s.",
    ]
    return {
        "edit": edit.model_dump(mode="json", exclude_none=True),
        "anchors": anchors,
        "diagnostics": diagnostics,
        "duration": duration,
        "slack_seconds": slack,
    }


def _punctuate(cues, style, index, clock, first, stop, frames):
    def add(name, start, length, level):
        if length >= 3:
            cues.append(
                Cue(
                    sound=name,
                    at=(clock + start) / FPS,
                    duration=min(length / FPS, DURATIONS[name]),
                    gain_db=level,
                )
            )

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
    if style == "troll":
        if lead >= 11 and index % 3 != 1:
            effect = ("rewind", "keys", "shutter", "drumroll", "swoosh", "glitch")[index % 6]
            span = min(round(DURATIONS[effect] * FPS), lead)
            add(effect, lead - span, span, -21)
        if room >= 5:
            effect = (
                "scratch",
                "bonk",
                "wrong",
                "bruh",
                "boing",
                "rimshot",
                "glitch",
                "squeak",
                "gasp",
                "jackpot",
                "trombone",
                "airhorn",
            )[index % 12]
            add(effect, stop + 3, room, -14)
            if room >= 22 and index % 2 == 0:
                add(("boom", "tumble", "cricket", "laugh")[index // 2 % 4], stop + 9, room - 6, -20)
    elif style == "cinema":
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
