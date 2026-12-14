"""Typed edit decisions shared by the CLI and MCP server."""

import re
from pathlib import Path
from typing import Literal, get_args

from pydantic import Field, model_validator

from .reactions import DURATIONS as MORE_SOUNDS
from .style import Crop, Look, Overlay, Strict

BaseSound = Literal[
    "triple",
    "slam",
    "swoosh",
    "violin",
    "wedding",
    "chimes",
    "projector",
    "seeti",
    "cheering",
    "clock",
    "dishoom",
    "flute",
    "coin",
    "cinema",
    "loop",
    "rhythm",
    "fill",
    "button",
]
DURATIONS = dict(
    zip(
        get_args(BaseSound),
        [2.6, 1.8, 1.8, 2.6, 2.6, 1.8, 2.65, 1.34, 3, 3, 0.74, 1.05, 1.2, 3.5, 32, 32, 2, 2],
        strict=True,
    )
)


Sound = Literal[
    BaseSound,
    "boom",
    "scratch",
    "wrong",
    "cricket",
    "shutter",
    "whoosh",
    "ping",
    "glitch",
    "victory",
    "trombone",
    "pop",
    "bell",
    "keys",
    "boing",
    "rewind",
    "drumroll",
    "rimshot",
    "airhorn",
    "dialup",
    "laugh",
    "bonk",
    "gasp",
    "bruh",
    "tumble",
    "squeak",
    "jackpot",
]
DURATIONS.update(MORE_SOUNDS)
FPS = 30
RATE = 48_000


class Clip(Strict):
    file: str = Field(description="Relative video path under the media root")
    start: float = Field(0, ge=0, description="Source in-point in seconds")
    duration: float = Field(
        ge=0.1, le=600, description="Seconds to keep. Rounded to a 30 fps frame."
    )
    zoom: float = Field(1, ge=1, le=3, description="Centered punch-in. 1 keeps the full picture.")
    gain_db: float = Field(0, ge=-80, le=12)
    mute: bool = False
    crop: Crop | None = None

    @property
    def frames(self) -> int:
        return round(self.duration * FPS)


class Cue(Strict):
    sound: Sound
    at: float = Field(ge=0, description="Seconds on the final timeline, not the source clip.")
    gain_db: float = Field(-16, ge=-80, le=0)
    duration: float | None = Field(
        None, gt=0, le=600, description="Trim sound or loop a music bed."
    )
    offset: float = Field(0, ge=0, description="Start within the sound, in seconds.")
    duck: bool = Field(True, description="Lower the cue when foreground audio is loud.")

    @model_validator(mode="after")
    def check_audio(self):
        length = DURATIONS[self.sound]
        if self.offset >= length:
            raise ValueError("Cue offset must be inside the sound")
        if (
            self.sound not in ("loop", "rhythm")
            and (self.duration or 0) > length - self.offset + 1e-6
        ):
            raise ValueError("Only loop and rhythm can repeat beyond their length")
        return self


class Dip(Strict):
    """Lower all generated cues over a final-timeline interval, never the foreground."""

    start: float = Field(ge=0, le=600)
    end: float = Field(gt=0, le=600)
    depth_db: float = Field(gt=0, le=96)
    attack: float = Field(default=0.045, ge=0, le=5)
    release: float = Field(default=0.18, ge=0, le=5)

    @model_validator(mode="after")
    def validate_span(self):
        if round(self.end * RATE) <= round(self.start * RATE):
            raise ValueError("A dip must cover at least one sample")
        return self


class Edit(Strict):
    look: Look | None = None
    overlays: list[Overlay] | None = Field(None, max_length=800)
    dips: list[Dip] = Field(default_factory=list, max_length=800)
    clips: list[Clip] = Field(min_length=1, max_length=120)
    cues: list[Cue] = Field(default_factory=list, max_length=400)
    output: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,99}\.mp4$",
        description="New MP4 filename in the root directory",
    )
    width: int = Field(1280, ge=160, le=2160, multiple_of=2)
    height: int = Field(720, ge=160, le=2160, multiple_of=2)
    soundtrack: str | None = Field(
        None,
        description="Optional relative WAV to replace all clip audio, starting at zero. Cues are mixed over it.",
    )

    @property
    def frames(self):
        return sum(c.frames for c in self.clips)

    @model_validator(mode="after")
    def check_edit(self):
        if any(
            v.at >= self.frames / FPS or v.at + v.duration > self.frames / FPS + 0.00001
            for v in self.overlays or ()
        ):
            raise ValueError("Graphic outside the edit")
        if any(round(d.end * RATE) > self.frames * (RATE // FPS) for d in self.dips):
            raise ValueError("Dip extends beyond the edit")
        if self.frames > 600 * FPS:
            raise ValueError("Maximum edit length is ten minutes")
        if self.width * self.height > 2_100_000:
            raise ValueError("Maximum resolution is 2.1 megapixels")
        if any(c.at >= self.frames / FPS for c in self.cues):
            raise ValueError("Cue starts outside edit")
        if sum(c.duration or DURATIONS[c.sound] for c in self.cues) > 1800:
            raise ValueError("Too many overlapping audio layers")
        return self


def source(root: Path, name: str, audio=False) -> Path:
    """Accept only local, existing files below the configured working directory."""
    if Path(name).is_absolute() or ".." in Path(name).parts or re.search(r"[:\x00-\x1f]", name):
        raise ValueError("Use a relative local media path")
    p = (root / name).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError("File unavailable under media root")
    if p.suffix.lower() not in ((".wav",) if audio else (".mp4", ".mov", ".m4v", ".webm", ".mkv")):
        raise ValueError("Unsupported file extension")
    return p
