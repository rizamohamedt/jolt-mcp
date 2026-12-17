"""Find transitions into speech with two local voice models and a temporal ranker."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from .scan import RAPID_SECONDS, _decode

MODEL = Path(__file__).with_name("data") / "silero_vad_16k_op15.onnx"
SEGMENTATION = MODEL.with_name("segmentation-3.0.onnx")
MODEL_VERSION = "6.3"
_RATE = 16000
_FRAME = 512
_CONTEXT = 64
_HOP_MS = 1000 * _FRAME // _RATE


@lru_cache(maxsize=2)
def _session(model=MODEL):
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            "Speech starts require the speech extra. Run uv sync --extra speech "
            "or install jolt-mcp[speech] in the server environment."
        ) from error
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def _probabilities(stream):
    """Share the CPU session, but keep recurrent state and waveform history per file."""
    return _silero(iter(lambda: stream.read(2 * _FRAME), b""))


def _silero(frames):
    session = _session()
    samples = np.zeros((1, _CONTEXT + _FRAME), dtype=np.float32)
    inputs = {
        "input": samples,
        "state": np.zeros((2, 1, 128), dtype=np.float32),
        "sr": np.array(_RATE, dtype=np.int64),
    }
    for raw in frames:
        audio = np.frombuffer(raw, dtype="<i2")
        samples[0, :_CONTEXT] = samples[0, -_CONTEXT:]
        samples[0, _CONTEXT:] = 0
        np.multiply(audio, 1 / 32768, out=samples[0, _CONTEXT : _CONTEXT + len(audio)])
        prob, inputs["state"] = session.run(None, inputs)
        yield prob[0, 0]


def _windows(stream, segments):
    """Score 8 s cores with 1 s of real context on either side when available."""
    core, overlap = 8 * _RATE * 2, _RATE * 2
    previous = b""
    raw = stream.read(core)
    while raw:
        following = stream.read(core)
        wave = np.frombuffer(previous + raw + following[:overlap], "<i2").astype(np.float32)
        wave /= 32768
        if len(wave) < _RATE:
            wave = np.pad(wave, (0, _RATE - len(wave)))
        logs = _session(SEGMENTATION).run(None, {"input_values": wave[None, None]})[0]
        # Class zero is the empty speaker set. Interpolate the 270-sample stride
        # at the centers of the Silero frames, accounting for the receptive field.
        activity = -np.expm1(logs[0, :, 0])
        at = np.arange(0, len(raw), 2 * _FRAME) // 2 + _FRAME // 2 + len(previous) // 2
        segments.append(np.interp(at, np.arange(len(activity)) * 270 + 495, activity))
        for i in range(0, len(raw), 2 * _FRAME):
            yield raw[i : i + 2 * _FRAME]
        previous, raw = raw[-overlap:], following


def _traces(stream):
    segments = []
    voice = np.fromiter(_silero(_windows(stream, segments)), dtype=np.float32)
    if len(voice) < 4:
        return voice, voice
    # Align causal evidence to the centered segmentation trace before blending.
    return np.concatenate(segments), np.pad(voice[3:], (0, 3), mode="edge")


def _activity(stream):
    segmented, causal = _traces(stream)
    return 0.55 * segmented + 0.45 * causal


def _means(trace):
    """Window means adjacent to a boundary, using only real audio at either end."""
    sums = np.empty(len(trace) + 1)
    sums[0] = 0
    np.cumsum(trace, dtype=np.float64, out=sums[1:])

    def mean(edges, offset):
        end = np.clip(edges + offset, 0, len(trace))
        return np.maximum(0, (sums[end] - sums[edges]) / (end - edges))

    return mean


def _edges(mean, size):
    # Keep the narrow peaks for consonants. Wider windows can recover gradual
    # entries whose four-frame jump is too weak to survive on its own.
    at = np.arange(6, size - 5)
    peaks = np.zeros(len(at), dtype=bool)
    for width, neighborhood, minimum in ((4, 7, 0.045), (10, 13, 0.15), (18, 13, 0.15)):
        change = mean(at, width) - mean(at, -width)
        peaks |= (change > minimum) & (change == maximum_filter1d(change, neighborhood))
    return at[peaks]


def _pause_frames(prob, edges):
    """Count back to stable speech. Ignore a click or a single voiced frame in a gap."""
    votes = np.convolve((prob > 0.55).astype(np.int8), np.ones(12, dtype=np.int8), "same")
    last = np.maximum.accumulate(np.where(votes >= 8, np.arange(len(prob)), 0))
    # A centered vote examines five frames ahead. Exclude the new utterance.
    return edges - last[edges - 6]


def _rise(trace, edges):
    mean = _means(trace)
    return np.maximum(0, mean(edges, 15) - mean(edges, -15))


def _starts(prob, count, *, rapid, traces=None):
    """Rank candidates by the preceding break and independent evidence of a return."""
    if len(prob) < 12 or count <= 0:
        return []
    mean = _means(prob)
    edges = _edges(mean, len(prob))
    if not len(edges):
        return []

    before, after, background = mean(edges, -6), mean(edges, 6), mean(edges, -36)
    sustained = sum(prob[edges + offset] >= 0.2 for offset in range(6)) >= 3
    sharp = (after > 0.23) & (after - before > 0.08) & (background < 0.9)
    extended = mean(edges, 18)
    gradual = (
        (extended > 0.3)
        & (extended - mean(edges, -18) > 0.16)
        & (background < 0.88)
        & (after > before)
    )
    valid = np.flatnonzero((sharp | gradual) & sustained)

    # The old 36-frame mean saturates after 1.15 seconds of silence. Extend
    # the reward to 2.4 seconds, then stop so dead air cannot dominate.
    pause = _pause_frames(prob, edges)
    duration = 1 + 0.35 * np.clip((pause - 30) / 45, 0, 1)
    slope = mean(edges, 4) - mean(edges, -4)
    voice = np.minimum(0.75, 0.8 * after + 0.2 * mean(edges, 15))
    left, right = traces if traces is not None else (prob, prob)
    agreement = np.sqrt(_rise(left, edges) * _rise(right, edges))
    score = (1 - background) ** 2 * voice * (0.9 + 0.1 * slope)
    # Use the next two seconds as a tie-breaker, retaining short replies.
    carry = 1 + 0.25 * mean(edges, 64)
    score *= duration * (1 + 0.25 * agreement) * carry / 2

    gap = round(1000 * RAPID_SECONDS) if rapid else 4000
    selected = []
    results = []
    for i in valid[np.argsort(-score[valid], kind="stable")]:
        time_ms = int(edges[i]) * _HOP_MS
        if any(abs(time_ms - prev) < gap for prev in selected):
            continue
        selected.append(time_ms)
        results.append(
            {
                "time": time_ms / 1000,
                "score": round(float(score[i]), 6),
                "reason": f"Speech start after a pause (voice activity {before[i]:z.0%} → {after[i]:z.0%})",
            }
        )
        if len(results) == count:
            break
    return results


def _rank(stream, count, *, rapid):
    segmented, causal = _traces(stream)
    prob = 0.55 * segmented + 0.45 * causal
    return _starts(prob, count, rapid=rapid, traces=(segmented, causal))


def scan(root: Path, file: str, count: int = 12, *, rapid: bool = False) -> list[dict]:
    """Suggest likely speech starts, with no fallback for silence or music."""
    return _decode(root, file, count, rapid, _rank, rate=_RATE, speed=8)
