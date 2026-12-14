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
]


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

    @model_validator(mode="after")
    def visible(self):
        if self.kind == "poll":
            items = self.text.split("|")
            if len(items) != 3 or not all(part.strip() for part in items):
                raise ValueError("A poll needs a question | first choice | punchline")
        if (
            self.kind in {"stamp", "caption", "card", "message", "counter"}
            and not self.text.strip()
        ):
            raise ValueError("This graphic needs text")
        return self
