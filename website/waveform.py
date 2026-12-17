"""Extract a peak envelope from the short demo video at site build time."""

import subprocess
from itertools import pairwise
from pathlib import Path

import numpy as np


def peaks(video: Path, count: int = 220) -> list[float]:
    """Return one normalized, square-root-compressed stereo peak per time bin."""
    if count < 1:
        raise ValueError("count must be positive")
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video.resolve(strict=True)),
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-f",
            "f32le",
            "pipe:1",
        ],
        timeout=30,
    )
    # Measure both channels so out-of-phase samples cannot cancel in a mono downmix.
    samples = np.abs(np.frombuffer(pcm, dtype="<f4").reshape(-1, 2))
    edges = np.linspace(0, len(samples), count + 1, dtype=int)
    bars = np.array([samples[a:b].max(initial=0) for a, b in pairwise(edges)], dtype=float)
    if maximum := bars.max():
        bars = np.sqrt(bars / maximum)
    return bars.round(3).tolist()
