"""Best-effort, on-device recovery of burned-in subtitles in short videos."""

import json
import math
import re
import subprocess
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from . import engine
from .captions import _Caption

_HELPER = Path(__file__).with_suffix(".swift")
_HZ = 5
_STEP = 1000 // _HZ
_FILTER = (
    f"fps={_HZ}:start_time=0,crop=iw:ih/3:0:ih-oh,"
    "scale=768:192:force_original_aspect_ratio=decrease,"
    "pad=768:192:(ow-iw)/2:(oh-ih)/2,format=gray"
)


def _sample(path: Path, duration: float) -> dict[int, list[str]]:
    pixels = engine._run(
        "ffmpeg",
        [
            *engine._input(path),
            "-map",
            "0:v:0",
            "-vf",
            _FILTER,
            "-frames:v",
            str(math.ceil(duration * _HZ)),
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout=20,
    )
    frames = np.frombuffer(pixels, np.uint8).reshape(-1, 192, 768)
    if len(frames) < 2:
        return {}

    # OCR both ends of each visually stable span instead of reading the same
    # subtitle five times per second. Keep the original sample numbers for timing.
    bright = frames[:, 32:-32, 96:-96] >= 180
    changes = np.count_nonzero(bright[1:] ^ bright[:-1], axis=(1, 2))
    edges = np.flatnonzero(changes > bright[0].size * 0.002)
    if not len(edges):
        return {}
    indices = np.unique(np.r_[0, edges, edges + 1, len(frames) - 1])
    result = subprocess.run(
        ["/usr/bin/swift", str(_HELPER)],
        input=frames[indices].tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=30,
    )
    return dict(zip(indices.tolist(), json.loads(result.stdout), strict=True))


def _key(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def _track(samples: dict[int, list[str]], end_ms: int) -> list[_Caption]:
    # Ignore persistent labels even if their punctuation flickers between frames.
    labels = Counter(key for lines in samples.values() for key in {_key(s) for s in lines})
    frames = []
    for index, lines in samples.items():
        visible = [
            " ".join(s.split())
            for s in lines
            if labels[_key(s)] < len(samples) * 0.9 and any(c.isalpha() for c in s)
        ]
        frames.append((index, " ".join(visible) if len(visible) <= 2 else ""))

    cues = []
    for words, rows in groupby(frames, key=lambda pair: _key(pair[1])):
        run = list(rows)
        if not words or len(run) < 2:
            continue
        start = run[0][0] * _STEP
        end = min(end_ms, (run[-1][0] + 1) * _STEP)
        text = Counter(line for _, line in run).most_common(1)[0][0]
        # A progressively revealed caption is one utterance. A blank interval
        # between identical captions is evidence of a separate repetition.
        if cues and start == cues[-1].end:
            previous = _key(cues[-1].text)
            if words[: len(previous)] == previous and not cues[-1].text.endswith((".", "!", "?")):
                start = cues.pop().start
        if start < end:
            cues.append(_Caption(start, end, text))
    return cues


def recover(path: Path, duration: float) -> list[_Caption]:
    """Return approximate cues in milliseconds, or none if OCR is unavailable."""
    if sys.platform != "darwin" or not 0 < duration <= 60 or not _HELPER.is_file():
        return []
    try:
        # Avoid macOS prompting to install developer tools when Swift is absent.
        subprocess.run(
            ["/usr/bin/xcode-select", "-p"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=3,
        )
        return _track(_sample(path, duration), round(duration * 1000))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return []
