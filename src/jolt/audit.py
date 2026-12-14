"""Measure cue exposure on protected spans of a finished edit before encoding."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import engine
from .model import FPS, RATE, Edit

_WINDOW = RATE // 50
_THRESHOLD_DB = -12.0
_FLOOR_DB = -120.0


class Span(BaseModel):
    """A half-open interval in final timeline seconds. Extra annotations are ignored."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    start: float = Field(ge=0, le=600)
    end: float = Field(gt=0, le=600)
    label: str | None = None

    @model_validator(mode="after")
    def check_bounds(self):
        if round(self.end * RATE) <= round(self.start * RATE):
            raise ValueError("A protected span must contain at least one sample")
        return self


class _Meter:
    """Accumulate energy across arbitrary cut points without retaining decoded samples."""

    def __init__(self, span: Span):
        self.span = span
        self.start = round(span.start * RATE)
        self.end = round(span.end * RATE)
        count = (self.end - self.start + _WINDOW - 1) // _WINDOW
        self.energy = np.zeros((count, 2), dtype=np.float64)

    def add(self, clock: int, cumulative: np.ndarray) -> None:
        left = max(self.start, clock)
        right = min(self.end, clock + len(cumulative) - 1)
        if right <= left:
            return
        first = (left - self.start) // _WINDOW
        stop = (right - self.start + _WINDOW - 1) // _WINDOW
        boundaries = self.start + np.arange(first, stop + 1) * _WINDOW
        boundaries[0], boundaries[-1] = left, right
        self.energy[first:stop] += np.diff(cumulative[boundaries - clock], axis=0)

    def result(self) -> dict:
        sizes = np.full(len(self.energy), _WINDOW)
        sizes[-1] = self.end - self.start - (len(sizes) - 1) * _WINDOW
        fg, cues = self.energy.T
        active = np.flatnonzero(fg > sizes * engine._ACTIVITY_RMS**2)
        result = {
            **self.span.model_dump(),
            "windows": len(sizes),
            "active_windows": len(active),
            "max_ratio_db": None,
            "p95_ratio_db": None,
            "fraction_above_threshold": None,
            "peak_time": None,
            "suggestions": [],
        }
        if not len(active):
            result["suggestions"].append(
                "No active foreground detected. Check the span, clip mute and replacement audio."
            )
            return result

        # The window sizes cancel because both buses use the very same samples.
        # Keep silent cue windows in the denominator and return finite JSON.
        power_ratio = cues[active] / fg[active]
        db = 10 * np.log10(np.maximum(power_ratio, 10 ** (_FLOOR_DB / 10)))
        loud = db > _THRESHOLD_DB
        peak = int(np.argmax(power_ratio))
        when = (self.start + int(active[peak]) * _WINDOW) / RATE
        result.update(
            max_ratio_db=round(float(db[peak]), 4),
            p95_ratio_db=round(float(np.percentile(db, 95)), 4),
            fraction_above_threshold=float(np.mean(loud)),
            peak_time=when if power_ratio[peak] > 0 else None,
        )
        if loud[peak]:
            reduction = math.ceil(float(db[peak]) - _THRESHOLD_DB)
            result["suggestions"].append(
                f"Review the window starting at {when:.3f}s. Move overlapping cues outside "
                f"this span or lower them together by at least {reduction} dB. Recheck the mix."
            )
        return result


def audit(root: Path, edit: Edit, anchors: list[Span]) -> dict:
    """Measure summed, post-duck cue RMS relative to the original or replacement foreground.

    Each span starts its own grid of 20 ms stereo windows. The final window is
    clipped to the span. Ratios are measured before master limiting and AAC.
    The gate measures energy, so noise and music can also activate it. Regions
    with no active foreground have null metrics. Silent cues use a finite floor.
    No video is encoded and the edit's output path is never opened.
    """
    if not 1 <= len(anchors) <= 400:
        raise ValueError("Supply between 1 and 400 protected spans")
    if any(round(span.end * RATE) > edit.frames * (RATE // FPS) for span in anchors):
        raise ValueError("Protected span extends outside the edit")
    inputs = engine._inputs(root.resolve(strict=True), edit)
    meters = [_Meter(anchor) for anchor in anchors]
    with TemporaryDirectory(prefix=".jolt-audit-") as folder:
        temp = Path(folder)
        tracks = engine._tracks(edit, temp, *inputs)
        clock = 0
        for fg, cues in engine._audio_blocks(edit, temp, tracks, separate=True):
            # One prefix sum per stereo bus per block handles overlapping spans
            # and windows split across clips without resampling or downmixing.
            cumulative = np.zeros((len(fg) + 1, 2), dtype=np.float64)
            for i, bus in enumerate((fg, cues)):
                power = np.mean(np.square(bus, dtype=np.float64), axis=1)
                np.cumsum(power, out=cumulative[1:, i])
            if not np.isfinite(cumulative[-1]).all():
                raise ValueError("Audio contains non-finite samples")
            for meter in meters:
                meter.add(clock, cumulative)
            clock += len(fg)

    return {
        "window_ms": 20,
        "threshold_db": _THRESHOLD_DB,
        "ratio_floor_db": _FLOOR_DB,
        "foreground_gate_rms": engine._ACTIVITY_RMS,
        "regions": [meter.result() for meter in meters],
    }
