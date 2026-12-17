"""Compare the production detector to the frozen ranking rule from a088f9a."""

from hashlib import sha256

import numpy as np

from jolt import speech
from jolt.scan import RAPID_SECONDS, _decode
from jolt.speech import _HOP_MS, _probabilities


def _starts(prob, count, *, rapid):
    """Rank a sustained transition higher than a brief dip between syllables."""
    if len(prob) < 16:
        return []
    smooth = np.convolve(prob, [0.25, 0.5, 0.25], mode="same")
    edges = np.flatnonzero((smooth[1:] >= 0.5) & (smooth[:-1] < 0.5)) + 1
    # Require real evidence on both sides. A clip already mid-sentence has no onset.
    edges = edges[(edges >= 8) & (edges + 8 <= len(prob))]
    if not len(edges):
        return []
    sums = np.empty(len(prob) + 1)
    sums[0] = 0
    np.cumsum(prob, dtype=np.float64, out=sums[1:])

    def mean(offset):
        end = np.clip(edges + offset, 0, len(prob))
        return (sums[end] - sums[edges]) / (end - edges)

    before, after = mean(-8), mean(8)
    background = 0.25 * before + 0.75 * mean(-32)
    voice = 0.7 * after + 0.3 * mean(24)
    score = (1 - background) * voice
    valid = np.flatnonzero((before < 0.4) & (after >= 0.55) & (score >= 0.25))
    gap = round(1000 * RAPID_SECONDS) if rapid else 4000
    selected = []
    results = []
    for i in valid[np.argsort(-score[valid], kind="stable")]:
        # A causal classifier needs a few frames of voice to cross its threshold.
        time_ms = (int(edges[i]) - 3) * _HOP_MS
        if any(abs(time_ms - prev) < gap for prev in selected):
            continue
        selected.append(time_ms)
        results.append(
            {
                "time": time_ms / 1000,
                "score": round(float(score[i]), 6),
                "reason": f"Speech start after a pause (voice activity {before[i]:.0%} → {after[i]:.0%})",
            }
        )
        if len(results) == count:
            break
    return results


def _rank(stream, count, *, rapid):
    # Only retain one float per 32 ms (about 5.2 MiB at the twelve-hour limit).
    prob = np.fromiter(_probabilities(stream), dtype=np.float32)
    return _starts(prob, count, rapid=rapid)


def previous(path):
    picks = _decode(path.parent, path.name, 3, True, _rank, rate=16000, speed=8)
    return [round(p["time"] * 1000) for p in picks]


def audio_picks(path):
    found = speech.scan(path.parent, path.name, 9, rapid=True)
    ranked = [round(p["time"] * 1000) for p in found]
    return {"speech v1": previous(path), "jolt speech": ranked[:3]}, ranked


def model_info():
    return {
        "vad_sha256": sha256(speech.MODEL.read_bytes()).hexdigest(),
        "segmentation_sha256": sha256(speech.SEGMENTATION.read_bytes()).hexdigest(),
        "segmentation": "onnx-community/pyannote-segmentation-3.0",
        "speech_version": 2,
    }
