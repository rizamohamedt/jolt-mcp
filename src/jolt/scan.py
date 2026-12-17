"""Suggest moments to review from changes in sound. No speech or event classifier."""

import subprocess
from heapq import heappush, heappushpop
from itertools import chain
from pathlib import Path
from threading import Event, Timer

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft

from . import engine

_RATE = 8000
_HZ = 10  # One observation every 100 ms.
_BLOCK = 20 * _HZ
_CONTEXT = 8 * _HZ
_GAP = 4 * _HZ
RAPID_SECONDS = 1.2
_LIMIT = 12 * 3600
_WINDOW = np.hanning(160).astype(np.float32)
_BANDS = [2, 5, 9, 14, 21, 30, 42, 56]  # FFT bins are 50 Hz apart.


def _blocks(stream):
    """Retain only robust levels and eight spectral bands from each PCM block."""
    size = _RATE // _HZ
    while raw := stream.read(2 * size * _BLOCK):
        n = len(raw) // (2 * size)
        if not n:
            return
        pcm = np.frombuffer(raw, "<i2", count=n * size).astype(np.float32) / 32768
        frames = pcm.reshape(n, 5, 160)
        # Discard the loudest 20 ms within each observation to suppress single clicks.
        power = (frames**2).mean(axis=2)
        level = 10 * np.log10(np.maximum(1e-9, np.sort(power)[:, :4].mean(axis=1)))
        frames[np.arange(n), power.argmax(axis=1)] = 0
        spectrum = np.abs(rfft(frames * _WINDOW, axis=2)).mean(axis=1)
        bands = np.add.reduceat(spectrum, _BANDS, axis=1)
        bands /= np.maximum(bands.sum(axis=1, keepdims=True), 1e-8)
        bands[level < -60] = 0
        yield np.column_stack((level, bands))


def _features(previous, block, following):
    """Evaluate the centre block, borrowing context across decode boundaries."""
    data = np.concatenate((previous[-_CONTEXT:], block, following[:_CONTEXT]))
    pad = (max(0, _CONTEXT - len(previous)), max(0, _CONTEXT - len(following)))
    data = np.pad(data, (pad, (0, 0)), mode="reflect")
    db, bands = data[:, 0], data[:, 1:]
    levels = sliding_window_view(db, 2 * _CONTEXT + 1)
    mid = _CONTEXT
    here = levels[:, mid]
    # Leave a guard interval so a burst does not define its own baseline.
    background = np.concatenate((levels[:, : mid - 8], levels[:, mid + 9 :]), axis=1)
    typical, loud = np.percentile(background, (70, 92), axis=1)
    contrast = here - np.maximum(typical, -54)
    rise = here - levels[:, mid - 5 : mid - 1].max(axis=1)
    if not len(previous):
        rise[:5] = 0  # No real history at the start of the file.

    # Compare normalised spectra, independent of gain. Ignore silent reference windows.
    context = sliding_window_view(bands, 2 * mid + 1, axis=0)
    reference = context[:, :, : mid - 8].sum(axis=2) + context[:, :, mid + 9 :].sum(axis=2)
    amount = reference.sum(axis=1)
    reference /= np.maximum(1, amount[:, None])
    change = np.abs(reference - block[:, 1:]).sum(axis=1) / 2
    change[amount < 6] = 0
    # Repeated beats can look novel against the average spectrum. Count nearby
    # observations with a similar dominant band at about the same level.
    dominant = sliding_window_view(bands.argmax(axis=1), 2 * mid + 1)
    familiar = (dominant == dominant[:, mid, None]) & (levels >= here[:, None] - 2)
    familiar[:, mid - 8 : mid + 9] = False
    repeats = familiar.sum(axis=1) >= 7
    change[repeats] = 0

    # Reward a short cluster of separate onsets over a single step in volume.
    neighbourhood = levels[:, mid - 8 : mid + 9]
    starts = neighbourhood[:, 2:] > np.maximum(neighbourhood[:, :-2], neighbourhood[:, 1:-1]) + 5
    if not len(previous):
        starts &= np.arange(len(block))[:, None] + np.arange(15) >= 8
    if len(following) < 8:
        starts &= np.arange(len(block))[:, None] + np.arange(15) < len(block) + len(following) + 6
    bursts = (starts & (neighbourhood[:, 2:] >= here[:, None] - 8)).sum(axis=1)
    # No candidate for a steady bed, a lone transient, or a routine repeating beat.
    sustained = (neighbourhood[:, 6:11] >= here[:, None] - 9).sum(axis=1) >= 2
    audible = (here > -50) & sustained
    standout = (contrast >= 4) & ((here >= loud + 1.5) | (change > 0.45))
    novel = (change > 0.68) & (contrast >= -1) & (here >= loud - 2)
    score = (
        0.42 * np.clip(contrast / 24, 0, 1)
        + 0.18 * np.clip((rise - 3) / 20, 0, 1)
        + 0.20 * np.clip((bursts - 1) / 2, 0, 1)
        + 0.20 * change
    )
    score *= 0.8 + 0.2 * np.clip((here + 50) / 40, 0, 1)
    valid = audible & (standout | novel) & ~repeats
    return np.where(valid, score, 0), here, contrast, rise, change, bursts


def _rank(stream, count, *, rapid=False):
    gap = round(RAPID_SECONDS * _HZ) if rapid else _GAP
    blocks = _blocks(stream)
    block = next(blocks, None)
    if block is None:
        return []
    offset = 0
    queue = []
    previous = block[:0]
    for following in chain(blocks, [block[:0]]):
        scores, levels, contrasts, rises, changes, bursts = _features(previous, block, following)
        for start in range(0, len(block), _HZ):
            i = start + int(np.argmax(scores[start : start + _HZ]))
            if scores[i] < 0.12:
                continue
            reasons = []
            if contrasts[i] >= 4:
                reasons.append(f"{contrasts[i]:.1f} dB above nearby audio")
            if rises[i] > 10:
                reasons.append("abrupt rise after a quieter stretch")
            if bursts[i] >= 2:
                reasons.append("cluster of bursts")
            if changes[i] > 0.45:
                reasons.append("unusual frequency balance")
            event = (float(scores[i]), -(offset + i), float(levels[i]), ", ".join(reasons))
            # One pick per second. Each chosen event can rule out at most nine
            # such buckets, so the heap stays bounded even for hours of audio.
            if len(queue) < count * (2 * _GAP // _HZ + 1):
                heappush(queue, event)
            else:
                heappushpop(queue, event)
        offset += len(block)
        previous, block = block, following

    selected = []
    results = []
    for score, negative_tick, level, reason in sorted(queue, reverse=True):
        tick = -negative_tick
        if any(abs(tick - other) < gap for other in selected):
            continue
        selected.append(tick)
        results.append(
            {
                "time": (tick + 0.5) / _HZ,
                "score": round(min(score, 1), 4),
                "rms_db": round(level, 2),
                "reason": reason,
            }
        )
        if len(results) == count:
            break
    return results


def scan(root: Path, file: str, count: int = 12, *, rapid: bool = False) -> list[dict]:
    """Space acoustic contrasts by four seconds, or 1.2 seconds for rapid exchanges."""
    return _decode(root, file, count, rapid, _rank, rate=_RATE, filters=",highpass=f=80")


def _decode(root, file, count, rapid, rank, *, rate, filters="", speed=32):
    """Stream mono PCM to a ranker, bounding both media duration and wall time."""
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError("count must be between 1 and 100")
    if type(rapid) is not bool:
        raise ValueError("Set rapid to true or false")
    path = engine._media(root, file)
    info = engine._inspect(path)[0]
    if not info["has_audio"]:
        return []
    if info["duration"] > _LIMIT:
        raise ValueError("Scan a source of at most twelve hours")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        *engine._input(path),
        "-map",
        "0:a:0",
        "-t",
        str(info["duration"]),
        "-af",
        f"aresample={rate}:async=1:first_pts=0{filters}",
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
    except FileNotFoundError:
        raise RuntimeError("ffmpeg is required on PATH") from None

    # A blocked pipe read needs its own watchdog, including on Windows.
    expired = Event()

    def stop():
        expired.set()
        process.kill()

    timer = Timer(60 + info["duration"] / speed, stop)
    with process:
        timer.start()
        try:
            results = rank(process.stdout, count, rapid=rapid)
            status = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
    if expired.is_set():
        raise RuntimeError("ffmpeg exceeded the scan time limit")
    if status:
        raise ValueError("ffmpeg could not process the media")
    return results
