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


def _activity(stream):
    segments = []
    voice = np.fromiter(_silero(_windows(stream, segments)), dtype=np.float32)
    if len(voice) < 4:
        return voice
    # Align causal evidence to the centered segmentation trace before blending.
    aligned = np.pad(voice[3:], (0, 3), mode="edge")
    return 0.55 * np.concatenate(segments) + 0.45 * aligned


def _starts(prob, count, *, rapid):
    """Rank sharp rises after a pause, including quiet and gradual voice returns."""
    if len(prob) < 12:
        return []
    sums = np.empty(len(prob) + 1)
    sums[0] = 0
    np.cumsum(prob, dtype=np.float64, out=sums[1:])
    # Detect the strongest slope in a seven-frame neighborhood. Score only peaks.
    slope = (sums[8:] - 2 * sums[4:-4] + sums[:-8]) / 4
    edges = np.flatnonzero((slope == maximum_filter1d(slope, 7)) & (slope > 0.045)) + 4
    edges = edges[(edges >= 6) & (edges + 6 <= len(prob))]
    if not len(edges):
        return []

    def mean(offset):
        end = np.clip(edges + offset, 0, len(prob))
        return np.maximum(0, (sums[end] - sums[edges]) / (end - edges))

    before, after, background = mean(-6), mean(6), mean(-36)
    # Saturate voice evidence so a loud sustained line cannot overpower the pause.
    voice = np.minimum(0.75, 0.8 * after + 0.2 * mean(15))
    score = (1 - background) ** 2 * voice * (0.9 + 0.1 * slope[edges - 4])
    # Reject isolated impulses and brief dips within nearly continuous speech.
    sustained = sum(prob[edges + offset] >= 0.2 for offset in range(6)) >= 3
    valid = np.flatnonzero(
        (after > 0.23) & (after - before > 0.08) & (background < 0.9) & sustained
    )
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
                "reason": f"Speech start after a pause (voice activity {before[i]:.0%} → {after[i]:.0%})",
            }
        )
        if len(results) == count:
            break
    return results


def _rank(stream, count, *, rapid):
    return _starts(_activity(stream), count, rapid=rapid)


def scan(root: Path, file: str, count: int = 12, *, rapid: bool = False) -> list[dict]:
    """Suggest likely speech starts, with no fallback for silence or music."""
    return _decode(root, file, count, rapid, _rank, rate=_RATE, speed=8)
