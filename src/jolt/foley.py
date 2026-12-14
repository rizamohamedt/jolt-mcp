"""Synthesize Jolt's film sound effects locally from oscillators and filtered noise.

The signal path uses floating-point mono voices and stereo buses. Time is in
seconds, pitch curves use fractional MIDI notes or Hz, and pan spans -1 to +1.
The renderer clips tails to explicit cue lengths for predictable edit timing.
"""

from __future__ import annotations

from math import pi
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

_RATE = 48_000
_PEAK = 0.889  # Approximately -1 dBFS before PCM quantization.


def generate(directory: Path) -> None:
    """Write fourteen 48 kHz stereo PCM16 WAV files to a directory.

    Create parent directories as needed. Re-running replaces the named cues
    and leaves any other files alone. Both suites start from their own fixed
    random seed, so calls are independent of prior renders and global RNG state.
    """
    directory.mkdir(parents=True, exist_ok=True)
    orchestral = _Synth(directory, 568234)
    orchestral.impacts()
    orchestral.violin()
    orchestral.wedding()
    orchestral.chimes()
    orchestral.projector()

    foley = _Synth(directory, 75892)
    foley.seeti()
    foley.cheering()
    foley.clock()
    foley.dishoom()
    foley.flute()
    foley.coin()
    foley.cinema()


def _time(duration: float) -> np.ndarray:
    return np.arange(round(_RATE * duration)) / _RATE


def _bus(duration: float) -> np.ndarray:
    return np.zeros((round(_RATE * duration), 2))


def _envelope(t: np.ndarray, attack: float = 0.008, release: float = 0.04) -> np.ndarray:
    """Linear attack and release with unity gain between them."""
    return np.clip(np.minimum(t / attack, (t[-1] - t) / release), 0, 1)


def _phase(hz: np.ndarray) -> np.ndarray:
    """Integrate instantaneous frequency without discontinuities at pitch bends."""
    return np.cumsum(hz) * (2 * pi / _RATE)


def _sine(hz: np.ndarray) -> np.ndarray:
    return np.sin(_phase(hz))


def _hz(midi: float | np.ndarray) -> float | np.ndarray:
    return 440 * 2 ** ((midi - 69) / 12)


def _mix(
    bus: np.ndarray,
    voice: np.ndarray,
    start: float = 0,
    gain: float = 1,
    pan: float = 0,
) -> None:
    """Add a mono or stereo voice in place. Pan mono at constant power."""
    offset = round(_RATE * start)
    if offset >= len(bus):
        return
    if voice.ndim == 1:
        voice = voice[:, None] * np.sqrt([1 - pan, 1 + pan])
    bus[offset : offset + len(voice)] += voice[: len(bus) - offset] * gain


def _echo(
    bus: np.ndarray,
    gain: float = 0.14,
    taps: tuple[float, ...] = (0.176, 0.318, 0.502),
) -> np.ndarray:
    """Cross-feed a decaying series of reflections to the opposite channel."""
    result = bus.copy()
    for index, delay in enumerate(taps):
        _mix(result, bus[:, ::-1], delay, gain * 0.59**index)
    return result


class _Synth:
    """Keep random texture local to a single render suite."""

    def __init__(self, directory: Path, seed: int) -> None:
        self.directory = directory
        self.rng = np.random.default_rng(seed)

    def _band(self, t: np.ndarray, low: float, high: float, order: int = 2) -> np.ndarray:
        """Unit standard deviation bandpass noise for transients and ambience."""
        filt = signal.butter(order, [low, high], fs=_RATE, output="sos", btype="bandpass")
        filtered = signal.sosfilt(filt, self.rng.normal(size=t.size))
        return filtered / filtered.std()

    def _jitter(self, t: np.ndarray, rate: float) -> np.ndarray:
        """Interpolate random control points for slow pitch and gain changes."""
        grid = np.arange(0, t[-1] + 2 / rate, 1 / rate)
        return np.interp(t, grid, self.rng.standard_normal(len(grid)))

    def _hall(
        self,
        bus: np.ndarray,
        wet: float = 0.25,
        duration: float = 0.9,
        predelay: float = 0.017,
    ) -> np.ndarray:
        """Convolve each channel with early reflections and a diffuse tail."""
        result = bus.copy()
        t = _time(duration)
        reflections = (
            (0.013, 0.32),
            (0.027, 0.57),
            (0.046, 0.4),
            (0.076, 0.32),
            (0.12, 0.28),
            (0.17, 0.15),
        )
        for channel in range(2):
            impulse = (
                self._band(t, 230, 6200)
                * np.exp(-5 * t / duration)
                * np.clip((t - predelay) / 0.034, 0, 1)
            )
            impulse /= np.linalg.norm(impulse)
            for delay, gain in reflections:
                offset = int(_RATE * delay * (1 + self.rng.uniform(-0.2, 0.2)))
                if offset < len(impulse):
                    impulse[offset] += gain
            source = bus[:, channel] * 0.78 + bus[:, 1 - channel] * 0.22
            result[:, channel] += signal.fftconvolve(source, impulse)[: len(bus)] * wet
        return result

    def _write(
        self,
        name: str,
        bus: np.ndarray,
        drive: float = 1.18,
        *,
        release: float = 0.085,
    ) -> None:
        """Remove subsonic rumble, soft-clip, fade cut points and set peak level."""
        filt = signal.butter(2, 29, btype="highpass", output="sos", fs=_RATE)
        audio = signal.sosfilt(filt, bus, axis=0)
        fade = _envelope(_time(len(bus) / _RATE), 0.00038, release)
        audio = np.tanh(audio * drive) * fade[:, None]
        audio *= _PEAK / np.abs(audio).max()
        wavfile.write(self.directory / f"{name}.wav", _RATE, np.int16(audio * 32767))

    def _brass(self, t: np.ndarray, midi: float, detune: float) -> np.ndarray:
        """Brass voice with a sharp pitch attack, drift and a rolling harmonic cutoff."""
        hz = _hz(
            midi
            + detune
            + 1.48 * np.exp(-45 * t)
            - 0.2 * t
            + 0.05 * self._jitter(t, 12)
            + 0.1 * np.sin(2 * pi * 5.1 * t) * t
        )
        angle = _phase(hz) + self.rng.uniform(-3.14, 3.14)
        return sum(
            np.sin(harmonic * angle + self.rng.uniform(-0.4, 0.4))
            * np.exp(-harmonic * hz * 0.00022)
            * (harmonic ** (-0.61))
            for harmonic in range(1, 15)
        ) * (1 - 0.21 * t)

    def _stab(self, chord: list[int], duration: float, tail: bool) -> np.ndarray:
        """Layer detuned brass, a falling bass drum and an inharmonic gong."""
        t = _time(duration)
        bus = _bus(duration)
        for part, pitch in enumerate(chord):
            for voice in range(3):
                tone = self._brass(t, pitch, (voice - 1) * 0.108)
                _mix(
                    bus,
                    tone
                    * _envelope(t, self.rng.uniform(0.005, 0.023), min(duration / 2, 0.096))
                    * np.exp(-t * (2.95 if tail else 2.6)),
                    self.rng.uniform(0, 0.014),
                    [0.16, 0.15, 0.115, 0.094, 0.065][part],
                    self.rng.uniform(-0.60, 0.60),
                )
        # Keep the low drum in the centre and spread the metallic transients.
        bass_hz = 47 + 35 * np.exp(-11 * t) + 122 * np.exp(-58 * t) + 290 * np.exp(-182 * t)
        sub = (
            _sine(bass_hz)
            + 0.37 * _sine(bass_hz * 2)
            + 0.18 * _sine(bass_hz * 3.005)
            + 0.22 * _sine(bass_hz * 0.84)
        ) * np.exp(-6.02 * t)
        _mix(bus, sub, 0, 0.84)
        for side in (-1, 1):
            thud = self._band(t, 67, 294, 3) * np.exp(-16 * t)
            smack = (self._band(t, 520, 2100) * 0.38 + self._band(t, 1800, 9500) * 0.8) * np.exp(
                -53 * t
            )
            cymbal = self._band(t, 5860, 14500) * np.exp(-t * 7) * 0.184
            gong = sum(
                np.sin(2 * pi * freq * t + 0.7 * np.sin(19 * t))
                * np.exp(-t * (2.3 + freq / 960))
                * self.rng.uniform(0.65, 1)
                for freq in (295, 416, 728, 1105, 1700, 2503, 3824, 4489)
            ) * _envelope(t, 0.015, 0.08)
            _mix(bus, 0.15 * thud + 0.22 * smack + 0.36 * cymbal + 0.039 * gong, 0, 1, 0.78 * side)
        return bus * _envelope(t, 0.001, 0.061)[:, None]

    def impacts(self) -> None:
        """Render a triple hit at 0, 400 and 800 ms, a single hit and a 600 ms pickup."""
        hit = self._stab([38, 45, 50, 53, 62], 1.37, True)
        triple = _bus(2.6)
        _mix(triple, self._stab([38, 45, 50, 53, 62], 0.297, False))
        _mix(triple, self._stab([39, 46, 51, 55, 63], 0.306, False), 0.4, 1.02)
        _mix(triple, hit, 0.8, 1.2)
        for start in [0.26, 0.645]:
            sweep_t = _time(0.15)
            _mix(
                triple,
                self._band(sweep_t, 980, 7100)
                * np.exp(-31 * (sweep_t[-1] - sweep_t))
                * _envelope(sweep_t, 0.03, 0.014),
                start,
                0.22,
            )
        self._write(
            "triple", _echo(self._hall(triple, 0.33, 1.34), 0.205, (0.19, 0.38, 0.57)), 1.58
        )
        bus = _bus(1.8)
        _mix(bus, hit)
        self._write("slam", _echo(self._hall(bus, 0.36, 1.28), 0.21), 1.55)
        bus = _bus(1.8)
        t = _time(0.61)
        for side in (-1, 1):
            hz = 69 + 220 * np.exp(-8 * (t[-1] - t))
            swoop = (
                (
                    self._band(t, 280, 2500) * 0.32
                    + self._band(t, 1700, 10500) * 0.19
                    + 0.35 * _sine(hz)
                    + 0.14 * _sine(hz * 2.01)
                )
                * np.exp(-4.5 * (t[-1] - t))
                * _envelope(t, 0.13, 0.023)
            )
            _mix(bus, swoop, 0, 1, 0.85 * side)
        _mix(bus, hit, 0.60, 1.25)
        self._write("swoosh", self._hall(bus, 0.35, 1.15), 1.34)

    def violin(self) -> None:
        """Descending portamento with three bowed voices over a quiet sustained chord."""
        bus = _bus(2.6)
        t = _time(2.19)
        for voice, detune in enumerate([0, -0.073, 0.063]):
            melody = np.interp(
                t,
                [
                    0,
                    0.039,
                    0.21,
                    0.55,
                    0.62,
                    0.674,
                    0.94,
                    1.02,
                    1.084,
                    1.158,
                    1.27,
                    1.39,
                    1.65,
                    1.86,
                    2.19,
                ],
                [
                    73.8,
                    77,
                    77,
                    76.96,
                    75.3,
                    74,
                    73.93,
                    73.94,
                    73,
                    72.92,
                    70.9,
                    69,
                    68.84,
                    68.73,
                    67.91,
                ],
            )
            vibrato = (
                0.19
                * np.sin(2 * pi * (5.45 * t + 0.23 * t * t) + 1.4 * voice)
                * np.interp(
                    t,
                    [0, 0.12, 0.47, 0.62, 0.9, 1.25, 1.74, 2.19],
                    [0, 0.7, 1, 0.4, 0.93, 0.52, 1.18, 0.54],
                )
            )
            hz = _hz(melody + vibrato + detune + 0.032 * self._jitter(t, 53))
            angle = _phase(hz) + self.rng.uniform(-pi, pi)
            tone = np.zeros_like(t)
            for partial in range(1, 16):
                partial_hz = hz * partial
                amp = (
                    0.94
                    + 0.73 * np.exp(-(((partial_hz - 925) / 330) ** 2))
                    + 1.2 * np.exp(-(((partial_hz - 2760) / 840) ** 2))
                ) / (partial**1.1)
                tone += amp * np.sin(partial * angle + self.rng.uniform(-0.5, 0.5))
            gain = np.interp(
                t,
                [0, 0.055, 0.38, 0.55, 0.59, 0.68, 0.99, 1.03, 1.2, 1.33, 1.42, 1.79, 2.17],
                [0, 0.69, 0.86, 0.56, 0.39, 0.81, 0.39, 0.74, 0.83, 0.69, 0.94, 0.47, 0],
            )
            bow = (0.033 + 0.22 * np.exp(-t * 31)) * self._band(t, 1400, 7400)
            _mix(
                bus,
                (tone + bow) * gain * (1 + 0.073 * self._jitter(t, 12)) * _envelope(t, 0.002, 0.18),
                [0, 0.016, 0.031][voice],
                [0.64, 0.16, 0.115][voice],
                [0, -0.8, 0.8][voice],
            )
        chord_t = _time(2.25)
        for partial, pitch in enumerate((50, 57, 62)):
            chord_phase = _phase(
                _hz(pitch + 0.07 * np.sin(2 * pi * (5.4 + partial * 0.12) * chord_t))
            )
            _mix(
                bus,
                (np.sin(chord_phase) + 0.25 * np.sin(2 * chord_phase))
                * _envelope(chord_t, 0.21, 0.89),
                0,
                0.132,
                (partial - 1) * 0.59,
            )
        self._write("violin", self._hall(bus, 0.41, 1.5), 0.68)

    def wedding(self) -> None:
        """A double-reed flourish above alternating low and high drum strokes."""
        bus = _bus(2.6)
        t = _time(2.24)
        times = [
            0,
            0.035,
            0.11,
            0.138,
            0.186,
            0.234,
            0.249,
            0.30,
            0.341,
            0.406,
            0.49,
            0.56,
            0.61,
            0.637,
            0.675,
            0.696,
            0.768,
            0.796,
            0.825,
            0.868,
            0.955,
            0.984,
            1.095,
            1.125,
            1.19,
            1.216,
            1.25,
            1.294,
            1.31,
            1.33,
            1.58,
            1.61,
            1.64,
            1.68,
            2.24,
        ]
        melody = [
            66,
            69,
            69,
            70,
            69,
            69,
            72,
            72,
            74,
            74,
            74,
            75,
            74,
            74,
            75,
            74,
            74,
            72,
            70,
            69,
            69,
            67,
            66,
            67,
            67,
            69,
            69,
            70,
            69,
            69,
            69,
            72,
            74,
            74,
            74,
        ]
        for voice in range(2):
            pitch = (
                np.interp(t, times, melody)
                + 0.127 * np.sin(2 * pi * (6.4 * t + 0.46 * t * t) + voice)
                + 0.03 * self._jitter(t, 26)
            )
            hz = _hz(pitch + voice * 0.055)
            angle = _phase(hz)
            reed = np.zeros_like(t)
            for index in range(1, 17):
                partial_hz = index * hz
                formant = (
                    0.53
                    + 1.45 * np.exp(-(((partial_hz - 1320) / 475) ** 2))
                    + 0.76 * np.exp(-(((partial_hz - 2700) / 650) ** 2))
                )
                reed += (
                    np.sin(angle * index + (0.58 if index % 2 else -0.74))
                    * formant
                    * (1 if index % 2 else 0.72)
                    * index ** (-0.79)
                )
            gain = np.interp(
                t,
                [
                    0,
                    0.027,
                    0.18,
                    0.22,
                    0.29,
                    0.41,
                    0.63,
                    0.78,
                    0.86,
                    0.95,
                    1.01,
                    1.18,
                    1.29,
                    1.45,
                    1.54,
                    1.67,
                    1.91,
                    2.24,
                ],
                [
                    0,
                    0.6,
                    0.78,
                    0.52,
                    0.7,
                    1,
                    0.82,
                    0.58,
                    0.9,
                    0.38,
                    0.72,
                    0.57,
                    0.9,
                    0.5,
                    0.39,
                    0.95,
                    0.74,
                    0.0,
                ],
            )
            _mix(
                bus,
                (0.29 * reed + 0.58 * np.tanh(reed) + 0.034 * self._band(t, 2250, 7150)) * gain,
                [0.0, 0.022][voice],
                [0.82, 0.42][voice],
                [-0.28, 0.56][voice],
            )
        for index, start in enumerate(
            [0, 0.165, 0.33, 0.50, 0.66, 0.833, 1, 1.17, 1.33, 1.5, 1.66]
        ):
            t = _time(0.235)
            bass = index in (0, 2, 5, 6, 10)
            hz = (107 if bass else 294) + 134 * np.exp(-26 * t)
            drum = (
                (
                    _sine(hz)
                    + 0.48 * _sine(2.12 * hz)
                    + 0.53 * _sine(3.08 * hz)
                    + 0.54 * self._band(t, 800, 4600) * np.exp(-35 * t)
                )
                * _envelope(t, 0.001, 0.07)
                * np.exp(-17 * t)
            )
            _mix(bus, drum, start, 0.57 if bass else 0.31, (-1) ** index * 0.34)
        self._write("wedding", _echo(self._hall(bus, 0.36, 1.15), 0.17), 1.08)

    def chimes(self) -> None:
        """Arpeggiate bells with beating and inharmonic partials."""
        bus = _bus(1.8)
        for index, pitch in enumerate([74, 81, 89, 86, 93, 98, 86, 89, 93, 102, 98, 106]):
            t = _time(1.17)
            hz = _hz(pitch + self.rng.uniform(-0.19, 0.18))
            bell = sum(
                gain * np.sin(2 * pi * hz * ratio * t) * np.exp(-t * decay)
                for ratio, gain, decay in [
                    (1, 1, 6),
                    (2.42, 0.37, 11),
                    (1.009, 0.42, 9),
                    (3.89, 0.32, 20),
                ]
            )
            _mix(
                bus,
                bell * _envelope(t, 0.003, 0.075),
                index * 0.056,
                0.34,
                self.rng.uniform(-0.82, 0.82),
            )
        self._write("chimes", _echo(self._hall(bus, 0.53, 1.2), 0.26), 0.92)

    def projector(self) -> None:
        """A 24 fps film mechanism with motor slowdown and a latch closing at the end."""
        bus = _bus(2.65)
        t = _time(2.4)
        speed = np.clip((2.38 - t) / 0.38, 0.01, 1)
        angle = _phase(speed * 24)
        motor = (
            0.048 * self._band(t, 460, 10000)
            + 0.03 * self._band(t, 88, 480)
            + 0.076 * np.sin(4.1 * angle)
            + 0.03 * np.sin(8 * angle)
        ) * (0.66 + 0.32 * np.cos(angle))
        _mix(bus, motor * speed)
        for frame in np.where(np.diff((angle / pi // 2).astype(int)) > 0)[0].tolist() + [0]:
            click_t = _time(0.055)
            rate = speed[frame]
            click = (
                self._band(click_t, 950, 7500) * np.exp(-370 * click_t) * 0.37
                + self._band(click_t, 270, 1120) * np.exp(-204 * click_t) * 0.6
                + 0.32 * np.sin(2 * pi * click_t * 890 * rate) * np.exp(-151 * click_t)
            )
            _mix(
                bus,
                click * _envelope(click_t, 0.00045, 0.004),
                frame / _RATE,
                0.57 * rate * self.rng.uniform(0.64, 1.17),
                self.rng.uniform(-0.47, 0.47),
            )
            _mix(
                bus,
                click * _envelope(click_t, 0.00045, 0.004),
                frame / _RATE + 0.017,
                0.29 * rate,
            )
        for start, gain in [(2, 0.8), (2.351, 1.2), (2.384, 0.72)]:
            click_t = _time(0.18)
            latch = (
                self._band(click_t, 340, 2500) * np.exp(-70 * click_t)
                + 0.4 * self._band(click_t, 120, 340) * np.exp(-40 * click_t)
                + _sine(176 + 409 * np.exp(-82 * click_t)) * np.exp(-39 * click_t) * 0.63
            )
            _mix(bus, latch * _envelope(click_t, 0.001, 0.04), start, gain)
        self._write("projector", self._hall(bus, 0.21, 0.42), 1.94)

    def _whistle(self, duration: float, base: float = 2040, mode: int = 0) -> np.ndarray:
        """Mode zero uses two breath bursts. Mode one uses a continuous rising pitch."""
        t = _time(duration)
        progress = t / duration
        if mode == 0:
            slide = np.interp(
                progress,
                [0, 0.055, 0.1, 0.16, 0.29, 0.36, 0.42, 0.49, 0.55, 0.64, 0.83, 1],
                [0.64, 0.77, 0.98, 1, 1.02, 0.97, 0.77, 0.96, 1.04, 1.08, 1, 0.72],
            )
            amplitude = np.interp(
                progress,
                [0, 0.057, 0.12, 0.31, 0.386, 0.42, 0.45, 0.49, 0.54, 0.69, 0.81, 1],
                [0.02, 0.32, 0.95, 1, 0.34, 0, 0.17, 0.86, 1, 0.94, 0.84, 0.01],
            )
        else:
            slide = np.interp(
                progress,
                [0, 0.07, 0.14, 0.46, 0.71, 0.9, 1],
                [0.72, 0.96, 1.03, 1.055, 1.1, 1.05, 0.85],
            )
            amplitude = np.interp(
                progress, [0, 0.08, 0.16, 0.66, 0.86, 1], [0, 0.86, 1, 0.86, 0.8, 0]
            )
        hz = (
            base
            * slide
            * (
                1
                + 0.006 * self._jitter(t, 70)
                + 0.036 * np.sin(2 * pi * 19.45 * t) * np.clip((progress - 0.57) * 6, 0, 1)
            )
        )
        angle = _phase(hz)
        tone = (
            np.sin(angle)
            + 0.096 * np.sin(2.003 * angle)
            + 0.052 * np.sin(3 * angle)
            + 0.23 * np.sin(_phase(hz * (1.014 + 0.003 * self._jitter(t, 28))))
        )
        breath = self._band(t, 1450, 6400)
        return (
            (
                tone * (1 + 0.13 * self._jitter(t, 60))
                + 0.15 * breath
                + 0.19 * self._band(t, base * 0.87, base * 1.14)
            )
            * amplitude
            * _envelope(t, 0.012, 0.05)
        )

    def seeti(self) -> None:
        """A piercing two-note audience whistle."""
        bus = _bus(1.34)
        _mix(bus, self._whistle(1.086), 0, 0.74, 0.04)
        self._write("seeti", _echo(self._hall(bus, 0.34, 1.05), 0.1, (0.115, 0.2)), 0.78)

    def _voice(self, fundamental: float, t: np.ndarray) -> np.ndarray:
        """One crowd voice with a randomized pitch contour and vocal resonances."""
        progress = t / t[-1]
        head = self.rng.uniform(0.13, 0.42)
        release = self.rng.uniform(0.51, 0.8)
        hz = (
            fundamental
            * np.interp(progress, [0, 0.065, head, release, 1], [0.56, 0.76, 1.018, 1.0, 0.64])
            * (
                1
                + 0.015 * self._jitter(t, 55)
                + 0.025 * np.sin(2 * pi * self.rng.uniform(5, 8) * t)
                + 0.035 * self._jitter(t, 7)
            )
        )
        angle = _phase(hz)
        tone = np.zeros_like(t)
        for harmonic in range(1, 7):
            partial_hz = hz * harmonic
            formant = (
                0.35
                + 1.68 * np.exp(-(((partial_hz - 645) / 290) ** 2))
                + 0.83 * np.exp(-(((partial_hz - 1030) / 290) ** 2))
                + 0.75 * np.exp(-(((partial_hz - 2150) / 460) ** 2))
            )
            tone += np.sin(harmonic * angle + self.rng.uniform(-0.12, 0.12)) * formant / harmonic
        gain = np.interp(progress, [0, 0.15, 0.44, release, 1], [0, 0.83, 1, 0.77, 0])
        return (
            (np.tanh(tone) * (0.9 + 0.12 * self._jitter(t, 11)) + 0.28 * self._band(t, 470, 2760))
            * gain
            * _envelope(t, 0.025, 0.071)
        )

    def _clap(self, t: np.ndarray) -> np.ndarray:
        """Short, band-limited burst with variable hand resonance."""
        hz = self.rng.uniform(650, 1370)
        transient = (
            self._band(t, hz * 0.68, hz * 1.64, 4)
            + 0.51 * self._band(t, 1200, 11100, 1)
            + 0.25 * self._band(t, 280, 690)
        )
        return (
            transient
            * np.exp(-t * self.rng.uniform(75, 182))
            * _envelope(t, 0.0012, 0.01)
            * (1 + 0.26 * self._jitter(t, 480))
        )

    def cheering(self) -> None:
        """Scatter individual cheers, whistles and handclaps across the stereo field."""
        bus = _bus(3)
        for _ in range(89):
            _mix(
                bus,
                self._voice(self.rng.uniform(295, 790), _time(self.rng.uniform(0.42, 1.51))),
                self.rng.uniform(0.007, 2.16),
                self.rng.uniform(0.044, 0.096),
                self.rng.uniform(-0.95, 0.95),
            )
        for side in range(2):
            t = _time(3)
            murmur = (
                self._band(t, 280, 1420) * 0.165
                + self._band(t, 1200, 4250) * 0.073
                + self._band(t, 150, 380) * 0.074
            )
            _mix(bus, murmur * (1 + 0.09 * self._jitter(t, 12)), 0, 1, (-1) ** side * 0.9)
        for start, duration, hz, pan in [
            (0.12, 0.74, 422, -0.42),
            (0.38, 0.93, 614, 0.58),
            (1.14, 1.03, 495, 0.38),
            (1.72, 0.69, 766, -0.68),
        ]:
            _mix(bus, self._voice(hz, _time(duration)), start, 0.26, pan)
        for start, duration, hz, pan, mode in [
            (0.22, 0.57, 2225, 0.79, 1),
            (0.86, 1.12, 1750, -0.66, 0),
            (1.74, 0.76, 2470, 0.48, 1),
            (2.18, 0.6, 1650, -0.49, 1),
        ]:
            _mix(bus, self._whistle(duration, hz, mode), start, 0.26, pan)
        for _ in range(21):
            start = self.rng.uniform(0, 0.44)
            pan = self.rng.uniform(-0.95, 0.95)
            gain = self.rng.uniform(0.106, 0.496)
            interval = self.rng.uniform(0.19, 0.4)
            while start < 2.87:
                _mix(bus, self._clap(_time(0.07)), start, gain, pan)
                start += interval * self.rng.uniform(0.84, 1.16)
        time = _time(3)
        bus *= np.interp(
            time,
            [0, 0.15, 0.67, 1.16, 2, 2.45, 2.89, 3],
            [0.1, 0.52, 0.86, 1, 0.96, 0.84, 0.5, 0.05],
        )[:, None]
        self._write("cheering", self._hall(bus, 0.41, 1.1), 0.91)

    def clock(self) -> None:
        """Alternating ticks with decreasing intervals and a quieter mechanical rebound."""
        bus = _bus(3)
        times = [
            0,
            0.48,
            0.88,
            1.23,
            1.53,
            1.79,
            2.0,
            2.19,
            2.35,
            2.49,
            2.61,
            2.71,
            2.8,
            2.88,
            2.95,
        ]
        for index, start in enumerate(times):
            t = _time(0.162)
            hz = 1790 if index % 2 else 2240
            tick = (
                np.sin(2 * pi * hz * t)
                + 0.42 * np.sin(2 * pi * hz * 1.73 * t)
                + 1.32 * self._band(t, 1900, 10000)
            ) * np.exp(-139 * t)
            tick += 0.43 * np.sin(2 * pi * hz * 0.34 * t) * np.exp(-74 * t) + 0.33 * self._band(
                t, 380, 980
            ) * np.exp(-69 * t)
            _mix(
                bus,
                tick * _envelope(t, 0.00061, 0.028),
                start,
                0.68 + 0.016 * index,
                0.4 * (-1) ** index,
            )
            _mix(bus, tick, start + 0.009, 0.12)
        self._write("clock", self._hall(bus, 0.34, 0.346))

    def dishoom(self) -> None:
        """Stereo swing followed by a layered comic impact at 170 ms."""
        bus = _bus(0.74)
        t = _time(0.18)
        for side in (-1, 1):
            swing = (
                0.22 * _sine(145 + 329 * t / 0.18)
                + 0.4 * self._band(t, 340, 1850)
                + 0.14 * self._band(t, 1700, 6700)
            )
            _mix(
                bus,
                swing * _envelope(t, 0.124, 0.061),
                0.006 if side == 1 else 0,
                0.65,
                0.86 * side,
            )
        t = _time(0.54)
        smack = (
            self._band(t, 1540, 10400) * 0.66 * np.exp(-t * 77)
            + self._band(t, 650, 1600) * 0.5 * np.exp(-t * 42)
            + self._band(t, 250, 650) * 0.28 * np.exp(-t * 21)
        )
        punch = (
            _sine(61 + 201 * np.exp(-t * 59)) + 0.54 * _sine(130 + 303 * np.exp(-t * 64))
        ) * np.exp(-t * 12)
        impact = (smack + punch) * _envelope(t, 0.0009, 0.04)
        _mix(bus, impact, 0.17, 1)
        _mix(bus, self._clap(t), 0.182, 0.64, -0.28)
        _mix(bus, _sine(129 + 763 * np.exp(-24 * t)) * np.exp(-14 * t), 0.207, 0.37, 0.34)
        self._write("dishoom", _echo(self._hall(bus, 0.28, 0.41), 0.23, (0.096, 0.173)), 1.53)

    def flute(self) -> None:
        """A breathy sliding whistle with a brief pitch ornament."""
        bus = _bus(1.05)
        t = _time(0.815)
        hz = np.interp(
            t,
            [0, 0.05, 0.148, 0.192, 0.228, 0.291, 0.41, 0.5, 0.632, 0.698, 0.78, 0.815],
            [870, 1175, 1180, 1109, 1175, 1170, 862, 655, 414, 334, 295, 288],
        )
        angle = _phase(hz * (1 + 0.004 * self._jitter(t, 27) + 0.009 * np.sin(43 * t)))
        tone = (
            np.sin(angle)
            + 0.19 * np.sin(angle * 2)
            + 0.152 * np.sin(angle * 3)
            + 0.03 * np.sin(4 * angle)
            + 0.092 * self._band(t, 520, 3400)
        ) * _envelope(t, 0.037, 0.096)
        _mix(bus, tone, 0, 0.84)
        self._write("flute", self._hall(bus, 0.31, 0.8), 0.83)

    def coin(self) -> None:
        """A cash drawer with a bell at 268 ms and smaller trailing metallic rings."""
        bus = _bus(1.2)
        for start, gain in [
            (0, 0.57),
            (0.012, 0.37),
            (0.041, 0.43),
            (0.098, 0.32),
            (0.154, 0.66),
            (0.21, 0.57),
            (0.244, 0.61),
            (0.268, 0.79),
            (0.329, 0.39),
            (0.41, 0.29),
        ]:
            t = _time(0.115)
            tone = (self._band(t, 1170, 8490) + 0.38 * self._band(t, 220, 960)) * np.exp(
                -t * 90
            ) + 0.91 * _sine(225 + 196 * np.exp(-114 * t)) * np.exp(-68 * t)
            _mix(
                bus, tone * _envelope(t, 0.00045, 0.04), start, gain, self.rng.uniform(-0.48, 0.48)
            )
        drawer_t = _time(0.27)
        _mix(
            bus,
            self._band(drawer_t, 439, 2900)
            * (0.84 + 0.3 * np.sin(161 * drawer_t))
            * _envelope(drawer_t, 0.04, 0.093),
            0.01,
            0.25,
        )
        for start, hz, gain, pan in [
            (0.052, 2470, 0.28, -0.3),
            (0.268, 1549, 0.78, 0.3),
            (0.277, 1554, 0.4, -0.23),
            (0.37, 3050, 0.17, 0.51),
            (0.39, 3857, 0.15, 0.4),
            (0.463, 2710, 0.12, -0.57),
            (0.518, 3230, 0.1, 0.37),
        ]:
            t = _time(0.886)
            tone = (
                np.sin(2 * pi * hz * t)
                + 0.41 * np.sin(2 * pi * 2.514 * hz * t) * np.exp(-18 * t)
                + 0.31 * np.sin(2 * pi * 3.57 * hz * t) * np.exp(-20 * t)
            ) * np.exp(-t * (4.53 if hz < 1650 else 21.6))
            _mix(bus, tone * _envelope(t, 0.0008, 0.054), start, gain, pan)
        self._write("coin", self._hall(bus, 0.22, 0.46), 1.28)

    def cinema(self) -> None:
        """Accelerating two-part heartbeat beneath rising tremolo strings and a hard cut."""
        bus = _bus(3.5)
        time = _time(3.5)
        for when in (0.013, 0.86, 1.614, 2.233, 2.74, 3.175):
            for offset, duration, base, position, gain in [
                (0, 0.39, 56, -0.19, 1),
                (0.186, 0.28, 72, 0.20, 0.67),
            ]:
                t = _time(duration)
                hz = base + 74 * np.exp(-t * 32)
                tone = (
                    _sine(hz)
                    + 0.47 * _sine(hz * 2.008)
                    + 0.2 * self._band(t, 88, 231)
                    + 0.13 * self._band(t, 127, 771) * np.exp(-34 * t)
                )
                _mix(
                    bus,
                    tone * np.exp(-t * 16.8) * _envelope(t, 0.017, 0.08),
                    when + offset,
                    1.54 * gain,
                    position,
                )
        strings = _bus(3.5)
        for voice, (pitch, pan, swell, gain) in enumerate(
            [
                (26, -0.18, 0.42, 0.34),
                (33, 0.5, 0.4, 0.27),
                (38, -0.55, 0.68, 0.32),
                (50, 0.22, 0.85, 0.24),
                (57, -0.33, 1.15, 0.27),
                (65, 0.72, 1.71, 0.29),
                (74, -0.73, 2, 0.31),
                (77, 0.42, 2.7, 0.23),
                (75, -0.41, 3.3, 0.19),
                (81, 0.53, 3.7, 0.16),
            ]
        ):
            for side in (-1, 1):
                midi = (
                    pitch
                    + 0.092 * side
                    + 0.039 * self._jitter(time, 16)
                    + 0.072
                    * np.sin(2 * pi * self.rng.uniform(4.5, 6.2) * time + self.rng.uniform(-3, 3))
                )
                if voice >= 7:
                    midi += np.interp(time, [0, 1.3, 2, 3, 3.5], [-1, -1, 0, 0.08, 0.82])
                angle = _phase(_hz(midi)) + self.rng.uniform(-pi, pi)
                tone = sum(
                    np.sin(angle * harmonic + self.rng.uniform(-0.26, 0.26)) / (harmonic**0.91)
                    for harmonic in range(1, 13)
                )
                tremolo = (
                    0.82
                    + 0.18
                    * np.sin(2 * pi * (time * (3.7 + 0.77 * voice) + 1.67 * time * time) + voice)
                ) * (1 + 0.076 * self._jitter(time, 13))
                _mix(
                    strings,
                    tone
                    * tremolo
                    * (0.08 + 0.92 * time / 3.5) ** swell
                    * _envelope(time, 0.38, 0.004),
                    0,
                    gain,
                    pan + side * 0.173,
                )
        for side in (-1, 1):
            tone = self._band(time, 170, 640) * 0.26 + self._band(time, 1380, 8600) * 0.15
            tone += sum(
                _sine((74 + harmonic * 0.29) * 2 ** ((time - 1.31) * 0.95)) * 0.101
                for harmonic in (0, 7, 28)
            )
            _mix(strings, tone * (time / 3.5) ** 5, 0, 0.82, side * 0.81)
        _mix(bus, self._hall(strings, 0.44, 1.55), 0, 0.61)
        self._write("cinema", self._hall(bus, 0.20, 0.48), 0.86, release=0.003)
