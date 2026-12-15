"""Portable finishing options. No paths, raw filter expressions or shell commands."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Graphic = Literal[
    "poll",
    "stamp",
    "timer",
    "card",
    "meter",
    "message",
    "counter",
    "caption",
    "replay",
    "remix",
    "freeze",
    "punch",
    "glitch",
    "stopwatch",
    "speedometer",
    "tally",
    "vote",
    "interval",
    "recording",
    "deadline",
    "evidence",
]

REVEALS = frozenset({"stopwatch", "speedometer", "vote", "interval", "recording", "deadline"})


class Crop(Strict):
    """Pixel coordinates in the displayed source. Use for a camera inset or to hide screen UI."""

    x: int = Field(ge=0, le=32768)
    y: int = Field(ge=0, le=32768)
    width: int = Field(ge=2, le=32768)
    height: int = Field(ge=2, le=32768)


class Look(Strict):
    """Optional compositing pass on render. Caption text stays in the local renderer."""

    title: str = Field(
        "", max_length=55, description="Short animated opening headline over the first shot"
    )
    watermark: str = Field(
        "", max_length=64, description="Persistent corner label. Blank disables it."
    )
    captions: bool = Field(
        True, description="Burn in same-name local UTF-8 SRT subtitles when present"
    )
    framing: Literal["fit", "fill", "stage"] = Field(
        "stage",
        description="Fit keeps the frame, fill crops to cover. Stage crops for a dedicated caption lane.",
    )
    crop: Crop | None = None


class Finish(Look):
    """Draft a finished cut from a folder or protected ranges."""

    punch: bool = Field(
        True, description="Use short camera pushes and replay labels on selected moments"
    )
    music: bool = Field(True, description="Add ducked 120 BPM accompaniment with breaks for speech")
    remix: Literal[0, 4, 8, 12] = Field(
        0,
        description="Seconds reserved inside the budget for half-second callbacks cut from selected source video and audio",
    )


class Overlay(Strict):
    """One effect in seconds on the finished timeline."""

    kind: Graphic
    text: str = Field("", max_length=140)
    at: float = Field(ge=0, lt=600)
    duration: float = Field(gt=0, le=600)
    color: Literal["gold", "mint", "red", "paper"] = "gold"
    reveal: float | None = Field(
        None,
        ge=0,
        lt=600,
        description=(
            "Seconds after this layer starts when the clock stops, speed peaks, vote flips, "
            "interval is cancelled, recording exports or deadline submission lands. "
            "Defaults to two thirds of the layer."
        ),
    )
    response: float | None = Field(
        None,
        ge=0,
        lt=600,
        description="Vote only. Seconds from the start of the layer to the majority reply, at or before the dissent.",
    )
    value: int | None = Field(
        None,
        strict=True,
        ge=1,
        le=999999,
        description=(
            "Speedometer maximum (default 1000, text sets units), or the number of times "
            "the phrase in text has been heard so far for a tally (default 1)."
        ),
    )

    @model_validator(mode="after")
    def visible(self):
        if self.reveal is not None and (self.kind not in REVEALS or self.reveal >= self.duration):
            raise ValueError("Set reveal inside a timed graphic, relative to its start")
        if self.response is not None and (self.kind != "vote" or self.response > self.reveal_at):
            raise ValueError("A vote response must arrive by the reveal")
        if self.value is not None and self.kind not in {"speedometer", "tally"}:
            raise ValueError("Only speedometer and tally accept a value")
        if self.kind == "poll" or (self.kind == "vote" and self.text.strip()):
            items = self.text.split("|")
            if len(items) != 3 or not all(part.strip() for part in items):
                raise ValueError(f"A {self.kind} needs a question | first choice | second choice")
        if (
            self.kind in {"stamp", "caption", "card", "message", "counter"}
            and not self.text.strip()
        ):
            raise ValueError("This graphic needs text")
        return self

    @property
    def reveal_at(self) -> float:
        """Time of the punchline on this layer's local clock."""
        return self.reveal if self.reveal is not None else self.duration * 2 / 3
