"""Find visual changes in local footage without inferring what the scene depicts."""

from math import ceil
from pathlib import Path

import numpy as np

from . import engine
from .scan import RAPID_SECONDS

_LIMIT = 12 * 3600
_HZ = 2
_GAP = 3 * _HZ


def changes(root: Path, file: str, count: int = 12, *, rapid: bool = False) -> list[dict]:
    """Space visual changes by three seconds, or 1.5 seconds on the rapid sampling grid.

    Each timestamp is the later frame of a half-second comparison. The score
    measures pixel differences on a 0–1 scale. Camera movement, flashes and
    cuts can all score highly. Static or audio-only sources return no picks.
    """
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError("count must be between 1 and 100")
    if type(rapid) is not bool:
        raise ValueError("Set rapid to true or false")
    gap = ceil(RAPID_SECONDS * _HZ) if rapid else _GAP
    path = engine._media(root, file)
    info, _ = engine._inspect(path)
    if info["duration"] > _LIMIT:
        raise ValueError("Scan a source of at most twelve hours")
    if not info["width"]:
        return []

    # Average *after* absolute differences so motion inside a tile cannot
    # cancel out. Only 8 x 4 x 3 bytes per comparison cross the pipe, at
    # most 8.3 MB for twelve hours. No decoded footage is written to disk.
    raw = engine._run(
        "ffmpeg",
        [
            "-filter_threads",
            "1",
            *engine._input(path),
            "-map",
            "0:V:0",
            "-t",
            str(_LIMIT),
            "-frames:v",
            str(_LIMIT * _HZ),
            "-vf",
            (
                f"setpts=PTS-STARTPTS,fps={_HZ}:round=up,"
                "scale=64:36:flags=bilinear,format=gbrp,tblend=all_mode=difference,"
                "scale=8:4:flags=area,format=gbrp"
            ),
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "gbrp",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
    )
    if not raw:
        return []

    # Give local motion some weight even in a mostly static shot. Ignore
    # very small variations from noise and encoding in stationary footage.
    rgb = np.frombuffer(raw, np.uint8).reshape(-1, 3, 32)
    tiles = rgb.mean(axis=1, dtype=np.float32)
    overall = tiles.mean(axis=1)
    tiles.partition(-4, axis=1)
    local = tiles[:, -4:].mean(axis=1)
    scores = (0.7 * overall + 0.3 * local) / 255
    scores[int(info["duration"] * _HZ) :] = 0
    peaks = []
    for _ in range(count):
        i = int(scores.argmax())
        if scores[i] < 0.01:
            break
        peaks.append(
            {
                "time": (i + 1) / _HZ,
                "score": round(float(scores[i]), 4),
                "reason": "Localized visual change"
                if local[i] > 3 * overall[i]
                else "Visual change across the frame",
            }
        )
        scores[max(0, i - gap + 1) : i + gap] = 0
    return peaks
