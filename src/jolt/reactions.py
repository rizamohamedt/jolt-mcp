"""Original cartoon, comic and arcade effects for short cuts.

Each cue has a private seed and uses the film synthesizer's stereo mixing and
mastering path. All pitches, vocal gestures and rooms are generated locally.
"""

from __future__ import annotations

from math import pi
from pathlib import Path
from zlib import crc32

import numpy as np
from scipy import signal

from .foley import _RATE, _bus, _envelope, _mix, _phase, _sine, _Synth, _time

DURATIONS: dict[str, float] = {
    "boom": 1.27,
    "scratch": 0.55,
    "wrong": 0.67,
    "cricket": 1.52,
    "shutter": 0.33,
    "whoosh": 0.38,
    "ping": 0.94,
    "glitch": 0.35,
    "victory": 1.2,
    "trombone": 1.67,
    "pop": 0.14,
    "bell": 1.13,
    "keys": 0.83,
    "boing": 0.65,
    "rewind": 0.59,
    "drumroll": 1.09,
    "rimshot": 1.14,
    "airhorn": 1.48,
    "dialup": 2.08,
    "laugh": 1.75,
    "bonk": 0.42,
    "gasp": 0.8,
    "bruh": 0.83,
    "tumble": 1.4,
    "squeak": 0.46,
    "jackpot": 1.62,
}

HINTS: dict[str, str] = {
    "boom": "Bass impact with a metallic tail. Start on a sudden zoom.",
    "scratch": "Vinyl scratch and stop. Start on a freeze or interruption.",
    "wrong": "Game-show buzzer. Two blasts at 0 and 0.19 s after a wrong answer.",
    "cricket": "Awkward silence. Three chirp clusters at 0, 0.54 and 1.06 s.",
    "shutter": "Camera snap with a second clack at 0.11 s. Start on a still.",
    "whoosh": "Fast stereo transition. Start 0.12 s before the cut.",
    "ping": "Two-note notification. Second note lands at 0.115 s.",
    "glitch": "Digital dropouts. Start on a jump cut or signal break.",
    "victory": "Bright arcade arpeggio. Final chord lands at 0.57 s.",
    "trombone": "Four descending brass notes. The last droop starts at 0.95 s.",
    "pop": "Bubble pop. Start exactly as a label appears.",
    "bell": "Metal desk bell. Ring once on the correct answer.",
    "keys": "Fast typing. The final emphatic keystroke lands at 0.59 s.",
    "boing": "Cartoon spring. Start on a bounce or double take.",
    "rewind": "Chattering tape rewind. Start 0.59 s before the replay.",
    "drumroll": "Snare crescendo. Start 1 s before a reveal.",
    "rimshot": "Joke sting. Start after the punchline, cymbal at 0.30 s.",
    "airhorn": "Two short horn blasts and a long one at 0.48 s. Leave speech clear.",
    "dialup": "Modem handshake. Dial tones give way to static at 1.34 s.",
    "laugh": "Cartoon crowd chuckle. Let the line finish before starting.",
    "bonk": "Hollow wooden knock. Hit on the frame of a comic collision.",
    "gasp": "Collective intake of breath. Start on the reaction shot.",
    "bruh": "Low, synthetic deadpan groan. Leave a beat after the line.",
    "tumble": "Clattering fall. Last landing at 1.02 s.",
    "squeak": "Two rubber squeezes. Second squeal starts at 0.21 s.",
    "jackpot": "Slot reels click to a stop and a payout starts at 0.61 s.",
}


def generate(folder: Path, wanted: set[str]) -> None:
    """Write only requested, recognized cues as 48 kHz stereo PCM16 WAVs."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in sorted(wanted.intersection(DURATIONS)):
        synth = _Reaction(folder, crc32(name.encode("ascii")))
        bus = _bus(DURATIONS[name])
        # The closed registry above is the only source of method and file names.
        getattr(synth, name)(bus)
        synth._write(name, bus, drive=1.05, release=min(0.048, DURATIONS[name] * 0.07))


def _timebase(bus):
    return np.arange(len(bus)) / _RATE


def _resonate(x, peaks):
    """Parallel fixed resonances, suitable for vowel and body formants."""
    y = np.zeros_like(x)
    for center, bandwidth, gain in peaks:
        b, a = signal.iirpeak(center, center / bandwidth, fs=_RATE)
        y += gain * signal.lfilter(b, a, x)
    return y / max(1e-8, np.std(y))


class _Reaction(_Synth):
    """Each method fills one stereo bus. Event times are in seconds."""

    def boom(self, bus):
        t = _timebase(bus)
        f = 44 + 19 * np.exp(-5 * t) + 123 * np.exp(-40 * t) + 480 * np.exp(-150 * t)
        body = _sine(f) + 0.39 * _sine(2.01 * f) + 0.21 * _sine(3.01 * f)
        for side in (-1, 1):
            clank = sum(_sine(f * k * (1 + 0.008 * side)) for k in (4.3, 5.17, 9.6, 11.2, 17.4))
            crack = 0.33 * self._band(t, 340, 7800) * np.exp(-41 * t)
            tail = 0.24 * self._band(t, 120, 940) * np.exp(-6 * t)
            _mix(bus, crack + tail + 0.14 * clank * np.exp(-13 * t), gain=0.82, pan=side * 0.77)
        bus[:] = self._hall(bus, 0.19, 0.76)
        _mix(bus, np.tanh(1.33 * body) * np.exp(-3.6 * t), gain=1.15)

    def scratch(self, bus):
        t = _timebase(bus)
        # Speed goes through zero twice as a hand changes record direction.
        speed = np.interp(
            t,
            [0, 0.028, 0.088, 0.126, 0.193, 0.245, 0.281, 0.375, 0.513],
            [0.96, 1.41, 0.04, -0.89, -1.26, -0.04, 0.94, 0.31, 0],
        )
        phase = _phase(speed)
        tone = sum(
            g * np.sin(f * phase) for g, f in [(1, 424), (0.51, 969), (0.43, 1647), (0.15, 2524)]
        )
        envelope = np.interp(
            t,
            [0, 0.036, 0.09, 0.146, 0.226, 0.256, 0.325, 0.51],
            [0.8, 1, 0.1, 0.92, 0.88, 0.08, 0.76, 0],
        )
        _mix(bus, np.tanh(1.61 * tone) * envelope)
        for side in (-1, 1):
            _mix(bus, self._band(t, 1200, 7200) * envelope, gain=0.21, pan=side)

    def wrong(self, bus):
        t = _timebase(bus)
        shape = np.interp(t, [0, 0.14, 0.161, 0.187, 0.205, 0.51, 0.546], [1, 1, 0, 0, 1, 1, 0])
        for f, pan in [(130.81, -0.35), (138.59, 0.36), (98, 0)]:
            buzz = sum(
                (1 if i % 2 else 0.48) / i**0.78 * np.sin(2 * pi * i * f * t) for i in range(1, 22)
            )
            _mix(bus, buzz * shape, gain=0.56, pan=pan)
        bus[:] = self._hall(np.tanh(bus), 0.12, 0.27)

    def cricket(self, bus):
        for start, pan in [(0, -0.52), (0.54, 0.35), (1.055, -0.28)]:
            for j, amp in enumerate([0.6, 0.85, 1, 0.87, 0.67]):
                t = _time(0.032)
                angle = _phase(3850 + 100 * j + 1170 * np.sin(78 * t))
                pulse = (np.sin(angle) + 0.13 * np.sin(2.01 * angle)) * np.sin(
                    pi * t / 0.032
                ) ** 1.7
                _mix(bus, pulse, start + 0.052 * j, amp, pan)
        bus[:] = self._hall(bus, 0.19, 0.2)

    def shutter(self, bus):
        for start, gain in [
            (0, 1),
            (0.016, 0.56),
            (0.042, 0.28),
            (0.113, 0.82),
            (0.124, 0.72),
            (0.153, 0.38),
            (0.171, 0.27),
        ]:
            t = _time(0.13)
            clack = self._band(t, 1500, 11500) * np.exp(-225 * t)
            mirror = 0.75 * self._band(t, 500, 1800) * np.exp(-111 * t)
            shake = 0.64 * _sine(314 + 300 * np.exp(-120 * t)) * np.exp(-79 * t)
            _mix(
                bus,
                (clack + mirror + shake) * _envelope(t, 0.00035),
                start,
                gain,
                0.18 if start > 0.09 else -0.18,
            )
        bus[:] = self._hall(bus, 0.10, 0.17)

    def whoosh(self, bus):
        t = _timebase(bus)
        voice = (
            0.22 * _sine(800 * np.exp(-9 * t) + 76)
            + 0.31 * self._band(t, 450, 3500)
            + 0.86 * self._band(t, 130, 530)
        )
        pan = np.tanh((t - 0.12) * 19) * 0.95
        bus[:] = (voice * np.exp(-16 * np.abs(t - 0.123)))[:, None] * np.sqrt(
            np.column_stack((1 - pan, 1 + pan))
        )

    def ping(self, bus):
        for start, f, pan in [(0, 1318.51, -0.34), (0.115, 1975.53, 0.38)]:
            t = _time(0.818)
            tone = sum(
                a * np.sin(2 * pi * f * n * t) * np.exp(-t * r)
                for n, a, r in [
                    (1, 1, 5.5),
                    (2.001, 0.24, 10),
                    (3.025, 0.22, 11),
                    (4.354, 0.11, 16),
                    (6.6, 0.1, 20),
                ]
            )
            _mix(bus, tone * _envelope(t, 0.001), start, 0.72, pan)
        bus[:] = self._hall(bus, 0.14, 0.43)

    def glitch(self, bus):
        for start, d, f in [
            (0, 0.041, 1642),
            (0.047, 0.032, 710),
            (0.084, 0.017, 352),
            (0.112, 0.047, 2105),
            (0.17, 0.041, 393),
            (0.24, 0.054, 143),
        ]:
            t = _time(d)
            burst = 0.74 * np.tanh(3 * np.sin(2 * pi * f * t)) + 0.33 * self._band(t, 800, 7000)
            _mix(bus, burst * _envelope(t, 0.001, 0.002), start, 1, self.rng.uniform(-0.82, 0.82))

    def victory(self, bus):
        for start, f in [
            (0, 523.25),
            (0.114, 659.25),
            (0.228, 783.99),
            (0.343, 1046.5),
            (0.57, 1567.98),
            (0.57, 1046.5),
            (0.57, 659.25),
        ]:
            t = _time(0.48)
            phase = 2 * pi * f * t
            note = (
                np.sin(phase)
                + 0.30 * np.sin(2 * phase)
                + 0.23 * np.sin(3 * phase)
                + 0.26 * np.sin(phase / 2)
            )
            _mix(
                bus,
                note * _envelope(t, 0.003, 0.08) * np.exp(-8 * t),
                start,
                0.72 if start > 0.4 else 1,
                self.rng.uniform(-0.55, 0.55),
            )
        bus[:] = self._hall(bus, 0.2, 0.36)

    def trombone(self, bus):
        for start, d, p in [
            (0, 0.292, 246.94),
            (0.318, 0.292, 233.08),
            (0.633, 0.292, 220),
            (0.947, 0.72, 207.65),
        ]:
            t = _time(d)
            f = p * (1 - 0.048 * np.exp(-54 * t) - 0.06 * t + 0.018 * np.sin(38 * t))
            if start > 0.9:
                f *= 1 - 0.27 * t
            phase = _phase(f)
            voice = sum(
                np.sin(phase * k) * np.exp(-(((k - 3 + t * 4) / 3) ** 2)) * (0.88**k)
                for k in range(1, 12)
            )
            _mix(bus, np.tanh(voice) * _envelope(t, 0.021, 0.078) * np.exp(-1.28 * t), start)
        bus[:] = self._hall(bus, 0.14, 0.32)

    def pop(self, bus):
        t = _timebase(bus)
        phase = _phase(298 + 852 * (1 - np.exp(-53 * t)))
        _mix(bus, (np.sin(phase) + 0.16 * np.sin(2 * phase)) * np.exp(-37 * t))
        bus[:] = self._hall(bus, 0.13, 0.08)

    def bell(self, bus):
        t = _timebase(bus)
        for f, gain, pan in [
            (1141, 0.68, 0.32),
            (1136, 0.56, -0.32),
            (2701, 0.34, 0.3),
            (4522, 0.12, -0.3),
            (6975, 0.06, 0),
        ]:
            _mix(bus, np.sin(2 * pi * f * t) * np.exp(-4.8 * t), gain=gain, pan=pan)
        _mix(bus, self._band(t, 1100, 9900) * np.exp(-151 * t), gain=0.28)
        bus[:] = self._hall(bus, 0.16, 0.44)

    def keys(self, bus):
        for start in [0, 0.084, 0.162, 0.289, 0.365, 0.448, 0.586]:
            pan = self.rng.uniform(-0.46, 0.46)
            for j in range(2):
                t = _time(0.068)
                f = self.rng.uniform(320, 590) + j * 535
                phase = 2 * pi * f * t
                key = (
                    self._band(t, 900, 7300) * 0.93
                    + self._band(t, 380, 1060) * 0.73
                    + 0.53 * np.sin(phase)
                    + 0.24 * np.sin(2.48 * phase)
                    + 0.2 * np.sin(4.73 * phase)
                )
                gain = (0.52 if j else 1) * (1.38 if start > 0.58 else 1)
                _mix(
                    bus,
                    key * np.exp(-165 * t) * _envelope(t, 0.00035),
                    start + 0.028 * j,
                    gain,
                    pan,
                )
        bus[:] = self._hall(bus, 0.15, 0.2)

    def boing(self, bus):
        t = _timebase(bus)
        phase = _phase(372 + 238 * np.cos(63 * t) * np.exp(-4.55 * t) + 120 * np.exp(-12 * t))
        spring = np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.18 * np.sin(3 * phase)
        _mix(bus, spring * np.exp(-5.4 * t))
        bus[:] = self._hall(bus, 0.15, 0.24)

    def rewind(self, bus):
        t = _timebase(bus)
        phase = _phase(900 + 260 * np.sin(94 * t) + 810 * np.sin(pi * t / 0.59))
        shape = (0.58 + 0.42 * np.cos(107 * t)) * _envelope(t, 0.013, 0.07)
        for side in (-1, 1):
            tape = (
                0.73 * np.sin(phase) + 0.37 * np.sin(phase * 1.5) + self._band(t, 2500, 6000) * 0.17
            )
            _mix(bus, tape * shape, 0.002 if side > 0 else 0, 0.58, side * 0.72)

    def _snare(self, duration):
        t = _time(duration)
        snare = (
            _sine(175 + 146 * np.exp(-74 * t)) * 0.75
            + self._band(t, 880, 11000) * 0.68
            + self._band(t, 370, 1200) * 0.45
        )
        return snare * np.exp(-21 * t) * _envelope(t, 0.0007)

    def drumroll(self, bus):
        for i, start in enumerate(np.arange(0, 0.95, 0.042)):
            _mix(
                bus,
                self._snare(0.125),
                start,
                (0.14 + 0.87 * start) * self.rng.uniform(0.7, 1.1),
                (-1) ** i * 0.3,
            )
        bus[:] = self._hall(bus, 0.14, 0.23)

    def rimshot(self, bus):
        _mix(bus, self._snare(0.30))
        t = _time(0.23)
        _mix(bus, _sine(96 + 115 * np.exp(-55 * t)) * np.exp(-14 * t), 0.154, 1.05)
        t = _time(0.78)
        cymbal = self._band(t, 4800, 16400) + 0.31 * self._band(t, 1800, 6800)
        _mix(bus, cymbal * np.exp(-6 * t), 0.304, 0.68, 0.45)
        _mix(bus, self._snare(0.4), 0.304, 0.52, -0.26)
        bus[:] = self._hall(bus, 0.18, 0.32)

    def airhorn(self, bus):
        for start, d in [(0, 0.175), (0.238, 0.152), (0.48, 0.712)]:
            t = _time(d)
            for f, pan in [(370, -0.38), (493.9, 0.41), (554.4, 0.06)]:
                pressure = (
                    1
                    - 0.185 * np.exp(-117 * t)
                    - 0.046 * np.exp(-42 * (d - t))
                    + 0.002 * self._jitter(t, 110)
                )
                phase = _phase(f * pressure)
                horn = sum(np.sin(k * phase) * np.exp(-k / 6) / (k**0.34) for k in range(1, 18))
                _mix(bus, np.tanh(horn) * _envelope(t, 0.009, 0.057), start, 0.53, pan)
        bus[:] = self._hall(bus, 0.22, 0.63)

    def dialup(self, bus):
        for start, d, a, b in [
            (0, 0.125, 350, 440),
            (0.15, 0.083, 697, 1209),
            (0.26, 0.082, 941, 1477),
            (0.37, 0.087, 770, 1336),
            (0.523, 0.34, 2100, 2100),
            (0.895, 0.44, 1200, 2400),
        ]:
            t = _time(d)
            pulse = np.sin(2 * pi * a * t) + np.sin(2 * pi * b * t)
            if start > 0.8:
                pulse *= np.sign(np.sin(2 * pi * 58 * t))
            _mix(bus, pulse * _envelope(t, 0.003, 0.008), start, 0.29)
        t = _time(0.71)
        for side in (-1, 1):
            tone = _sine(1650 + 210 * np.sign(np.sin(2 * pi * t * 13)))
            hiss = self._band(t, 780, 3340) * 0.49
            _mix(bus, (hiss + 0.3 * tone) * _envelope(t, 0.012, 0.072), 1.34, 0.65, side * 0.85)
        bus[:] = self._hall(bus, 0.04, 0.16)

    def laugh(self, bus):
        # Offset each chuckle train. The breath pulse precedes each pitched
        # vowel, and pitch drops across the train as lung pressure decreases.
        for i in range(9):
            onset = 0 if i == 0 else self.rng.uniform(0.065, 0.39)
            scale = self.rng.uniform(0.84, 1.19)
            pitch = self.rng.uniform(205, 395)
            pan = self.rng.uniform(-0.89, 0.89)
            gap = self.rng.uniform(0.142, 0.198)
            t = _time(gap * 1.06)
            for n in range(int(self.rng.integers(4, 8))):
                depth = 0.96 - 0.074 * n
                f = pitch * depth * self.rng.uniform(0.9, 1.09)
                phase = _phase(
                    f * (1.14 + 0.24 * np.sin(1.56 * pi * t / gap) + 0.038 * self._jitter(t, 92))
                )
                buzz = signal.sawtooth(phase, 0.88) + 0.23 * self._band(t, 400, 7000)
                vowel = _resonate(
                    buzz,
                    [(scale * 748, 126, 1), (scale * 1260, 190, 0.72), (scale * 2800, 241, 0.47)],
                )
                breath = self._band(t, 620, 4700) * np.exp(-30 * t)
                shape = np.interp(
                    t / gap, [0, 0.106, 0.291, 0.50, 0.79, 1.06], [0, 0.04, 1, 0.63, 0.035, 0]
                )
                pulse = vowel * shape + 0.42 * breath * _envelope(t, 0.007)
                _mix(bus, pulse, onset, depth * 0.235, pan)
                onset += gap * self.rng.uniform(0.92, 1.20)
        # A brighter laugh near the center articulates the foreground "ha".
        for n, start in enumerate([0, 0.182, 0.338, 0.516, 0.694, 0.886, 1.116]):
            t = _time(0.18)
            f = [396, 446, 412, 372, 335, 285, 229][n]
            angle = _phase(f * (1.115 - 2.45 * t + 0.012 * self._jitter(t, 131)))
            glottal = signal.sawtooth(angle, 0.84) + 0.15 * self._band(t, 500, 5200)
            formants = [(832, 200, 1), (1466, 212, 0.74), (3355, 280, 0.61)]
            breath = _resonate(self._band(t, 320, 4250), formants)
            voice = _resonate(glottal, formants)
            shape = np.interp(t, [0, 0.025, 0.054, 0.089, 0.152, 0.18], [0, 0.15, 1, 0.6, 0.04, 0])
            _mix(
                bus,
                (voice * shape + 0.66 * breath * np.exp(-40 * t) * _envelope(t, 0.008)),
                start,
                0.66 - 0.048 * n,
                -0.18,
            )
        bus[:] = self._hall(bus, 0.31, 0.59)

    def bonk(self, bus):
        t = _timebase(bus)
        for f, decay, gain, pan in [
            (332, 17, 1, 0),
            (736, 22, 0.6, 0.27),
            (1291, 36, 0.53, -0.2),
            (2216, 53, 0.28, 0.47),
        ]:
            _mix(
                bus,
                _sine(f * (1 + 0.22 * np.exp(-216 * t))) * np.exp(-decay * t),
                gain=gain,
                pan=pan,
            )
        _mix(bus, self._band(t, 430, 7300) * np.exp(-186 * t), gain=0.41)
        bus[:] = self._hall(bus, 0.14, 0.17)

    def gasp(self, bus):
        for i in range(7):
            t = _time(self.rng.uniform(0.4, 0.61))
            f = self.rng.uniform(245, 430)
            shape = np.interp(
                t / t[-1], [0, 0.07, 0.23, 0.42, 0.71, 1], [0, 0.63, 1, 0.72, 0.18, 0]
            )
            pitch = f * (1.58 - 0.98 * np.exp(-12 * t) + 0.018 * self._jitter(t, 90))
            voice = signal.sawtooth(_phase(pitch), 0.84)
            throat = 0.48 * self._band(t, 240, 5200) + 1.68 * voice * _envelope(t, 0.06, 0.27)
            ratio = self.rng.uniform(0.88, 1.21)
            inhale = _resonate(
                throat,
                [(626 * ratio, 226, 1), (1285 * ratio, 281, 0.92), (2540 * ratio, 371, 0.47)],
            )
            _mix(
                bus,
                inhale * shape,
                0 if i == 0 else self.rng.uniform(0.03, 0.16),
                0.21,
                self.rng.uniform(-0.86, 0.86),
            )
        bus[:] = self._hall(bus, 0.24, 0.48)

    def bruh(self, bus):
        # Transition from a voiced lip closure through a rhotic to an open
        # vowel. A little instability towards the end gives vocal fry.
        t = _timebase(bus)
        pitch = np.interp(
            t, [0, 0.041, 0.105, 0.151, 0.31, 0.41, 0.62, 0.83], [85, 92, 119, 127, 94, 79, 57, 50]
        )
        phase = _phase(pitch * (1 + 0.018 * self._jitter(t, 170)))
        throat = signal.sawtooth(phase, 0.84) + 0.054 * self._band(t, 200, 4100)
        lip = _resonate(throat, [(216, 93, 1), (540, 160, 0.16)])
        rhotic = _resonate(throat, [(390, 108, 1), (1120, 152, 0.95), (1550, 141, 0.96)])
        vowel = _resonate(throat, [(628, 139, 1), (1196, 181, 0.68), (2419, 267, 0.54)])
        open_mouth = np.interp(t, [0.041, 0.089], [0, 1])
        release = np.interp(t, [0.081, 0.149], [0, 1])
        tone = (1 - open_mouth) * lip * 0.51 + open_mouth * (
            (1 - release) * rhotic + release * vowel
        )
        attack = self._band(t, 350, 2380) * np.exp(-(((t - 0.052) / 0.013) ** 2))
        shape = np.interp(
            t,
            [0, 0.023, 0.07, 0.134, 0.25, 0.41, 0.595, 0.66],
            [0, 0.47, 0.68, 1, 0.87, 0.67, 0.08, 0],
        )
        _mix(bus, (tone + 0.41 * attack) * shape, gain=0.69)
        bus[:] = self._hall(bus, 0.16, 0.53)

    def tumble(self, bus):
        for i, start in enumerate((0, 0.091, 0.205, 0.298, 0.454, 0.529, 0.689, 0.842, 1.02)):
            t = _time(0.318)
            f = self.rng.uniform(168, 380) if i < 8 else 104
            down = _sine(f * (1 + 0.83 * np.exp(-31 * t))) * np.exp(-15 * t)
            clang = sum(np.sin(2 * pi * f * k * t) for k in (3.48, 5.11, 8.7)) * np.exp(-22 * t)
            clatter = self._band(t, 570, 4700) * np.exp(-45 * t)
            _mix(
                bus,
                down + 0.18 * clang + 0.69 * clatter,
                start,
                0.68 if i < 8 else 1.3,
                -0.8 + 0.19 * i,
            )
        bus[:] = self._hall(bus, 0.26, 0.4)

    def squeak(self, bus):
        for start, d, pan in [(0, 0.18, -0.23), (0.21, 0.218, 0.25)]:
            t = _time(d)
            f = np.interp(t / d, [0, 0.11, 0.44, 0.7, 1], [950, 1710, 1400, 1510, 710])
            if start:
                f *= 0.72
            phase = _phase(f + 24 * self._jitter(t, 150))
            rubber = (
                np.sin(phase)
                + 0.55 * np.sin(2 * phase)
                + 0.15 * np.sin(4 * phase)
                + 0.12 * self._band(t, 800, 5700)
            )
            _mix(bus, rubber * _envelope(t, 0.025, 0.089), start, 0.8, pan)
        bus[:] = self._hall(bus, 0.09, 0.17)

    def jackpot(self, bus):
        for i, start in enumerate((0, 0.19, 0.38)):
            t = _time(0.18)
            tick = self._band(t, 290, 5700) * np.exp(-77 * t)
            chime = np.sin(2 * pi * (523, 659, 784)[i] * t) * np.exp(-13 * t)
            _mix(
                bus, (tick + 0.77 * chime) * _envelope(t, 0.001, 0.032), start, 0.85, (i - 1) * 0.53
            )
        for i in range(21):
            t = _time(0.36)
            start = 0.61 + i * 0.019 + 0.00079 * i * i
            f = self.rng.choice([1046.5, 1318.5, 1568, 2093]) * self.rng.uniform(0.994, 1.006)
            angle = 2 * pi * f * t
            ring = (
                np.sin(angle) + 0.47 * np.sin(angle * 2.45) + 0.32 * np.sin(angle * 3.67)
            ) * np.exp(-17 * t)
            clink = 0.68 * self._band(t, 2700, 8600) * np.exp(-140 * t)
            _mix(
                bus,
                (ring + clink) * _envelope(t, 0.00065),
                start,
                0.67,
                self.rng.uniform(-0.9, 0.9),
            )
        bus[:] = self._hall(bus, 0.17, 0.39)
