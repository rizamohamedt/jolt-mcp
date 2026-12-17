"""Find transitions into speech with a local, frozen Silero VAD and a temporal ranker."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .scan import RAPID_SECONDS, _decode

MODEL = Path(__file__).with_name("data") / "silero_vad_16k_op15.onnx"
MODEL_VERSION = "6.3"
_RATE = 16000
_FRAME = 512
_CONTEXT = 64
_HOP_MS = 1000 * _FRAME // _RATE


@lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            "Speech starts require the speech extra. Run uv sync --extra speech "
            "or install jolt-mcp[speech] in the server environment."
        ) from error
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def _probabilities(stream):
    """Share the CPU session, but keep recurrent state and waveform history per file."""
    session = _session()
    samples = np.zeros((1, _CONTEXT + _FRAME), dtype=np.float32)
    inputs = {
        "input": samples,
        "state": np.zeros((2, 1, 128), dtype=np.float32),
        "sr": np.array(_RATE, dtype=np.int64),
    }
    while raw := stream.read(2 * _FRAME):
        audio = np.frombuffer(raw, dtype="<i2")
        samples[0, :_CONTEXT] = samples[0, -_CONTEXT:]
        samples[0, _CONTEXT:] = 0
        np.multiply(audio, 1 / 32768, out=samples[0, _CONTEXT : _CONTEXT + len(audio)])
        prob, inputs["state"] = session.run(None, inputs)
        yield prob[0, 0]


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


def scan(root: Path, file: str, count: int = 12, *, rapid: bool = False) -> list[dict]:
    """Suggest likely speech starts, with no fallback for silence or music."""
    return _decode(root, file, count, rapid, _rank, rate=_RATE, speed=8)
