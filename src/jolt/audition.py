"""Small in-memory previews of built-in sounds. No project media is accepted."""

from __future__ import annotations

import base64
import io
import wave
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import get_args

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from . import engine, foley, reactions, score
from .model import Sound

_LIBRARY = frozenset(get_args(Sound))
_PREVIEW_RATE = 16_000
_MAX_SECONDS = 3
_RENDER_LOCK = Lock()


def _encode(path: Path) -> tuple[str, float]:
    """Downmix at the source rate, anti-alias, then taper the final 5 ms."""
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        raw = wav.readframes(rate * _MAX_SECONDS)
    pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
    audio = resample_poly(pcm.mean(axis=1), _PREVIEW_RATE, rate)
    fade = min(len(audio), _PREVIEW_RATE // 200)
    audio[-fade:] *= np.linspace(1, 0, fade)
    # A filter can overshoot on sharp attacks. Keep the original gain otherwise.
    audio *= min(1.0, 32767 / max(1.0, np.max(np.abs(audio))))
    buf = io.BytesIO()
    wavfile.write(buf, _PREVIEW_RATE, np.rint(audio).astype(np.int16))
    return base64.b64encode(buf.getvalue()).decode("ascii"), len(audio) / _PREVIEW_RATE


@lru_cache(maxsize=32)
def _previews(group: str) -> dict[str, tuple[str, float]]:
    """Keep only short previews. A batch synthesizer runs once for the whole batch."""
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        if group == "score":
            score.generate(folder)
        elif group == "foley":
            foley.generate(folder)
        else:
            reactions.generate(folder, {group})
        return {path.stem: _encode(path) for path in folder.glob("*.wav")}


def audition(sound: Sound) -> dict:
    """Return a built-in cue as bare base64 WAV, mono PCM16, at most three seconds."""
    if not isinstance(sound, str) or sound not in _LIBRARY:
        raise ValueError("Unknown built-in sound")
    group = (
        sound if sound in reactions.DURATIONS else "score" if sound in engine._MUSIC else "foley"
    )
    # Avoid duplicate synthesis when several UI requests arrive on a cold cache.
    with _RENDER_LOCK:
        data, duration = _previews(group)[sound]
    return {"sound": sound, "mimeType": "audio/wav", "data": data, "duration": duration}
