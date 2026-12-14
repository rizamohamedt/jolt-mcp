"""Render an original 120 BPM instrumental cue and matching transitions.

The arrangement uses a four-bar bass pattern, alternating drum strokes,
ornamented plucks and brass responses. Events are on a grid of 16 sixteenth
notes per bar. Pitches use MIDI note numbers. Every voice is synthesized
in memory at the output sample rate, without samples or external programs.
"""

from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

_SAMPLE_RATE = 48000
_TAU = np.pi * 2
_BAR = 2.0
_STEP = _BAR / 16
_PEAK = 0.8912  # About -1 dBFS.


def _frequency(note):
    return 440 * 2 ** ((note - 69) / 12)


def _seconds(duration):
    return np.arange(round(duration * _SAMPLE_RATE)) / _SAMPLE_RATE


def _bandpass(signal, low, high):
    sos = butter(2, (low, high), "band", fs=_SAMPLE_RATE, output="sos")
    return sosfilt(sos, signal)


def _envelope(t, decay, attack=0.0005):
    """Exponential attack and decay, with a short fade at the sample end."""
    return np.exp(-t / decay) * (-np.expm1(-t / attack)) * np.clip((t[-1] - t) / 0.021, 0, 1)


def _stereo(duration):
    return np.zeros((int(duration * _SAMPLE_RATE), 2))


def _mix(track, time, mono, gain=1, pan=0):
    """Pan a mono voice and wrap its tail to the start of a repeating cue."""
    start = round(time * _SAMPLE_RATE) % len(track)
    stereo = mono[:, None] * gain * np.sqrt(np.array([1 - pan, 1 + pan]))
    count = min(len(track) - start, len(stereo))
    track[start : start + count] += stereo[:count]
    if count < len(stereo):
        track[: len(stereo) - count] += stereo[count:]


def _onset(bar, step, swing=0.020):
    """Delay offbeat sixteenths by 20 ms by default."""
    return bar * _BAR + step * _STEP + (swing if step % 2 == 1 else 0)


def _save(path, audio):
    """Limit transients, smooth the loop seam and quantize to stereo PCM16."""
    saturated = np.tanh(audio * 0.95)
    peak = maximum_filter1d(abs(saturated).max(axis=1), 1500, mode="wrap")
    gain = uniform_filter1d(np.minimum(1, 0.839 / np.maximum(peak, 0.001)), 680, mode="wrap")
    mastered = saturated * gain[:, None]
    # Keep the intermediate PCM rounding identical for loops and stings.
    mastered = mastered / np.max(np.abs(mastered)) * _PEAK
    pcm = np.rint(mastered * 32767).astype(np.float64)
    if path.stem in {"loop", "rhythm"}:
        # Center a four-millisecond cosine window on the loop boundary.
        radius = 96
        idx = np.arange(-radius, radius)
        edge = pcm[idx]
        window = 0.5 + 0.5 * np.cos(np.pi * idx / radius)
        curvature = np.roll(edge, 1, 0) + np.roll(edge, -1, 0) - 2 * edge
        pcm[idx] += window[:, None] * curvature * 0.242
        delta = pcm[0] - pcm[-1]
        pcm[idx] += (np.where(idx < 0, 1.0, -1.0) * window * 0.45)[:, None] * delta
    pcm *= _PEAK * 32767 / np.max(abs(pcm))
    write(path, _SAMPLE_RATE, np.int16(np.rint(pcm)))


class _Ensemble:
    """One render owns its random stream, including every timing variation."""

    def __init__(self):
        self.rng = np.random.default_rng(8983)

    def _noise(self, t, low, high):
        filtered = _bandpass(self.rng.standard_normal(len(t)), low, high)
        return filtered / np.std(filtered)

    def _burst(self, t, low, high, decay):
        return self._noise(t, low, high) * _envelope(t, decay)

    def _dhol(self, stroke, transpose=0):
        """Four drum strokes using inharmonic modes and a stick transient."""
        t = _seconds([0.51, 0.32, 0.18, 0.41][stroke])
        base = (
            ([91, 233, 373, 143][stroke]) * 2 ** (transpose / 12) * self.rng.uniform(0.981, 1.019)
        )
        decay = [0.154, 0.087, 0.062, 0.156][stroke]
        phase = (
            _TAU
            * base
            * (
                t
                + self.rng.uniform(0.0043, 0.0076) * (1 - np.exp(-t / 0.026))
                + 0.0013 * (1 - np.exp(-t / 0.002))
            )
        )
        if not stroke:
            modes = [1, 1.55, 1.94, 2.14, 2.89, 3.56, 5.28, 6.63]
            gains = [0.81, 0.71, 0.24, 0.32, 0.13, 0.125, 0.06, 0.054]
        else:
            modes = [1, 1.44, 1.68, 2.21, 2.67, 3.53, 4.51, 8.1]
            gains = [0.6, 0.33, 0.68, 0.27, 0.30, 0.17, 0.135, 0.08]
        body = sum(
            mult * np.sin(r * phase + self.rng.uniform(-0.3, 1.2)) * _envelope(t, decay / (r**0.68))
            for mult, r in zip(gains, modes)
        )
        clack = (
            0.535 * self._burst(t, 350, 4300, 0.009)
            + 0.29 * self._burst(t, 1700, 9700, 0.003)
            + 0.51 * np.sin(_TAU * 823 * t) * _envelope(t, 0.006)
        )
        if stroke == 1:
            body += 0.325 * self._burst(t, 860, 7800, 0.04) + 0.107 * self._burst(
                t, 2500, 9750, 0.065
            )
        if stroke == 2:
            body += 0.23 * self._burst(t, 1000, 7000, 0.019)
        if stroke == 3:
            body += 0.24 * self._burst(t, 1300, 7300, 0.046)
        return np.tanh(body * 1.05 + clack * 0.85)

    def _kick(self):
        """A pitch sweep and a short click anchor each quarter note."""
        t = _seconds(0.405)
        phase = _TAU * (48 * t + 2.57 * (1 - np.exp(-t / 0.021)) + 0.26 * (1 - np.exp(-t / 0.002)))
        return np.tanh(
            2.18 * (np.sin(phase) + 0.18 * np.sin(2 * phase)) * _envelope(t, 0.095)
            + 0.24 * self._burst(t, 1300, 6200, 0.007)
        )

    def _chime(self, sustain):
        """Layer seven slightly staggered metallic partials over noise."""
        t = _seconds(0.35 if sustain else 0.143)
        partials = np.zeros(len(t))
        for _ in range(7):
            shift = self.rng.uniform(0.0, 0.009)
            t2 = np.clip(t - shift, 0, None)
            partials += np.sin(_TAU * self.rng.uniform(4800, 12400) * t2) * _envelope(
                t2, self.rng.uniform(0.06, 0.115) if sustain else self.rng.uniform(0.016, 0.037)
            )
        return (
            self._noise(t, 6200, 13800) * _envelope(t, 0.075 if sustain else 0.017)
            + partials * 0.36
        )

    def _clap(self):
        """Several quick bursts give a loose ensemble clap."""
        t = _seconds(0.31)
        v = np.zeros_like(t)
        for dt in [0.0, 0.005, 0.017, 0.025, 0.029, 0.045]:
            t2 = np.clip(t - dt * self.rng.uniform(0.93, 1.12), 0, None)
            v += self._noise(t2, 920, 3200) * _envelope(t2, 0.0074)
        return v + self._burst(t, 1000, 7300, 0.066) * 0.69

    def _bass(self, note, duration, slide=0):
        """Sub-bass with decaying harmonics and an optional upward slide."""
        t = _seconds(duration + 0.067)
        phase = _TAU * _frequency(note) * (t + 0.0024 * (1 - np.exp(-t / 0.009)))
        if slide:
            phase += (
                _TAU
                * _frequency(note)
                * (2 ** (slide / 12) - 1)
                * np.cumsum(np.clip((t - duration + 0.084) / 0.088, 0, 1))
                / _SAMPLE_RATE
            )
        gate = np.clip((duration + 0.06 - t) / 0.07, 0, 1) * _envelope(t, 0.57, 0.003)
        decay = np.exp(-t * 7)
        body = (
            np.sin(phase)
            + 0.38 * np.sin(2 * phase)
            + 0.23 * np.sin(3 * phase + 0.1)
            + 0.12 * np.sin(4 * phase) * decay
            + 0.081 * np.sin(6 * phase) * decay
            + 0.04 * np.sin(7 * phase) * decay
        )
        return gate * np.tanh(1.48 * body) + 0.145 * gate * np.sin(phase * 0.5)

    def _pluck(self, note, duration, bend=0):
        """A plucked string with a pitch scoop and inharmonic partials."""
        t = _seconds(duration + 0.22)
        f0 = _frequency(note) * self.rng.uniform(0.998, 1.002)
        pitch = np.ones(len(t))
        if bend:
            pitch += (2 ** (bend / 12) - 1) * np.clip(1 - t / 0.048, 0, 1) ** 1.43
        pitch += 0.045 * np.exp(-t / 0.014) + 0.007 * np.sin(_TAU * 6.1 * t) * np.clip(
            t / 0.15, 0, 1
        )
        phase = _TAU * f0 * np.cumsum(pitch) / _SAMPLE_RATE
        partials = min(22, int(13500 / f0))
        gate = np.clip((duration + 0.17 - t) / 0.17, 0, 1) ** 2
        tone = np.zeros_like(t)
        position = self.rng.uniform(0.15, 0.25)
        for i in range(1, partials + 1):
            gain = (0.42 + 0.58 * np.abs(np.sin(i * np.pi * position))) / i**0.72
            gain *= (
                1
                + 0.49 * np.exp(-(((f0 * i - 1550) / 1200) ** 2))
                + 0.32 * np.exp(-(((f0 * i - 3900) / 1300) ** 2))
            )
            partial_phase = phase * i * np.sqrt(1 + 0.00013 * (i * i - 1)) + self.rng.uniform(
                -0.47, 0.47
            )
            tone += (
                gain
                * _envelope(t, 0.185 / (i**0.51), 0.00053)
                * (np.sin(partial_phase) + 0.28 * np.sin(partial_phase * 1.003 + 0.32))
            )
        tone += 0.117 * self._burst(t, 2500, 11400, 0.016) + 0.179 * self._burst(
            t, 420, 2650, 0.024
        )
        tone += 0.17 * np.sin(_TAU * 283 * t) * _envelope(t, 0.05) + 0.18 * np.sin(
            _TAU * 755 * t
        ) * _envelope(t, 0.032)
        return (
            np.tanh(tone * 0.73)
            + 0.19 * np.sin(3.01 * phase + 1.2) * _envelope(t, 0.054)
            + 0.40 * _bandpass(tone, 1570, 5120)
            + 0.095 * self._burst(t, 800, 5100, 0.019)
        ) * gate

    def _voice(self, note, duration, kind="brass", vibrato_phase=0):
        """Shape brass and string timbres with separate spectral envelopes."""
        t = _seconds(duration + 0.16)
        f0 = _frequency(note) * self.rng.uniform(0.994, 1.006)
        is_brass = kind == "brass"
        scoop = self.rng.uniform(0.036, 0.069)
        pitch = (
            1
            - scoop * np.exp(-t / 0.028)
            + 0.003 * np.sin(_TAU * self.rng.uniform(4.8, 6.9) * t + vibrato_phase)
        )
        pitch -= np.clip((t - duration + 0.015) / 0.105, 0, 1) ** 2 * (0.046 if is_brass else 0.009)
        phase = _TAU * f0 * np.cumsum(pitch) / _SAMPLE_RATE
        gate = np.clip((duration + 0.12 - t) / 0.129, 0, 1) ** 1.8
        attack = (1 - np.exp(-t / (0.013 if is_brass else 0.023))) * gate
        tone = np.zeros(len(t))
        brightness = np.exp(-t / 0.085)
        for i in range(1, min(28, int(10500 / f0)) + 1):
            freq = i * f0
            if is_brass:
                gain = (
                    0.31
                    + 1.03 * np.exp(-(((freq - 1070) / 760) ** 2))
                    + 0.56 * np.exp(-(((freq - 1960) / 1280) ** 2))
                ) / i**0.86
                gain = gain * (1 + 0.43 * brightness) * (attack ** (0.068 * i))
            else:
                gain = (
                    (
                        0.63
                        + 0.3 * np.exp(-(((freq - 620) / 580) ** 2))
                        + 0.81 * np.exp(-(((freq - 3050) / 720) ** 2))
                    )
                    * self.rng.uniform(0.68, 1.4)
                    / i**1.01
                )
            tone += gain * np.sin(i * phase + self.rng.uniform(-2, 2))
        if not is_brass:
            tone += 0.065 * self._burst(t, 850, 6500, 0.1)
        tone += 0.017 * self._noise(t, 1500, 4600)
        return np.tanh(tone * 0.85) * attack * np.exp(-t / (0.52 if is_brass else 0.81))

    def _section(self, track, time, notes, duration, gain, kind="brass"):
        """Double brass and triple strings with small shifts in timing and pitch."""
        for note in notes:
            for player in range(2 if kind == "brass" else 3):
                _mix(
                    track,
                    time + self.rng.uniform(-0.008, 0.007),
                    self._voice(note, duration, kind, self.rng.random() * 6.28),
                    gain * (0.66 if player else 1),
                    self.rng.uniform(-0.72, 0.72),
                )

    def _roll(self, track, time, length, velocity=1):
        """A rising run of thirty-second notes."""
        for j in range(length):
            progress = j / length
            _mix(
                track,
                time + j * _STEP / 2,
                self._dhol((1, 2, 3, 2)[j % 4], progress * 4),
                (0.19 + 0.29 * progress) * velocity,
                (progress - 0.5) * 0.9,
            )

    def _crash(self, track, time, gain=0.12):
        """A cymbal accent on the downbeat."""
        t = _seconds(1.25)
        _mix(
            track,
            time,
            self._burst(t, 5200, 16300, 0.28) + 0.35 * self._burst(t, 1500, 6800, 0.14),
            gain,
            -0.16,
        )

    def _swell(self, track, time, duration, gain=0.12):
        """Build filtered noise into the next downbeat."""
        t = _seconds(duration)
        _mix(
            track,
            time - duration,
            self._noise(t, 1150, 10300) * np.clip(t / duration, 0, 1) ** 2.4,
            gain,
            0.15,
        )

    def _reverb(self, track, amount=0.18):
        """Convolve each channel with early reflections and wrap the reverb tail."""
        frames = len(track)
        for channel in range(2):
            t = _seconds(0.76)
            impulse = self._noise(t, 430, 6200) * _envelope(t, 0.142, 0.017)
            impulse[:920] = 0
            impulse = impulse / np.linalg.norm(impulse)
            for dt in [0.033, 0.067, 0.075, 0.109, 0.132]:
                impulse[int(_SAMPLE_RATE * dt * self.rng.uniform(0.93, 1.12))] += 0.41
            wet = fftconvolve(track[:, channel], impulse)
            wet[: len(wet) - frames] += wet[frames:]
            track[:, channel] += amount * wet[:frames]
        return track

    def _drum_bar(self, bar, drums, downbeats, kick_sample):
        def beat(step, sound, gain, pan=0, drift=0):
            _mix(
                drums,
                _onset(bar, step) + drift + self.rng.uniform(-0.003, 0.003),
                sound,
                gain * self.rng.uniform(0.934, 1.049),
                pan,
            )

        def percussion(step, stroke, gain, pan=-0.12):
            beat(step, self._dhol(stroke, self.rng.uniform(-1.4, 1.3)), gain, pan)

        for step in [0, 4, 8, 12] if bar != 7 else [0, 4, 8]:
            if bar in (0, 1, 14, 15) and step == 4:
                continue
            _mix(downbeats, _onset(bar, step), kick_sample, 0.7)
        for step in [0, 3, 6, 8, 11, 14] if bar % 2 == 0 else [0, 3, 6, 9, 10, 14]:
            percussion(step, 0, 0.56 if step in [0, 6, 8, 14] else 0.31)
        if bar in (5, 7, 11, 15):
            percussion(12, 0, 0.46)
        for step in [2, 4, 7, 10, 12, 15] if not bar % 2 else [1, 2, 4, 7, 9, 12, 13, 15]:
            percussion(
                step, 1, 0.403 if step in (4, 12) else 0.32 if step in (2, 10, 7) else 0.162, 0.19
            )
        for step in [1, 5, 9, 13] if bar % 2 else [1, 4, 5, 9, 13]:
            percussion(step, 2, 0.134, 0.37)
        for step in (4, 12):
            beat(step, self._clap(), 0.115, -0.1, 0.008)
        for step in range(0, 16, 2):
            beat(
                step,
                self._chime(step % 4 == 2 and bar not in (0, 1, 7)),
                0.045 if step % 4 == 0 else 0.061,
                0.35,
            )
        for step in (3, 7, 11, 15):
            beat(step, self._chime(False), 0.032, -0.45)

    def _rhythm(self, kick_sample):
        """Return the shared backing track and its ducking envelope."""
        downbeats, low_end, drums = (_stereo(32) for _ in range(3))
        for bar in range(16):
            pattern = bar % 4
            self._drum_bar(bar, drums, downbeats, kick_sample)
            for step, note, length in _BASS[pattern]:
                if bar in (7, 15) and step > 8:
                    continue
                _mix(
                    low_end,
                    _onset(bar, step) + 0.002,
                    self._bass(note, length * _STEP, 2 if step == 14 and pattern == 3 else 0),
                    0.464,
                )
            if pattern == 3:
                self._roll(drums, bar * _BAR + 1.5, 8, 0.84)
            if bar in (0, 4, 8, 12):
                self._crash(drums, bar * _BAR)
                self._swell(drums, bar * _BAR, 0.78, 0.079)
            if bar in (7, 15):
                self._swell(drums, bar * _BAR + 2, 1.78, 0.11)
                self._roll(drums, bar * _BAR + 1, 8, 0.69)

        # Let the kick transient through on every quarter note.
        duck = np.ones(len(low_end))
        for bar in range(16):
            for step in (0, 4, 8, 12):
                times = _seconds(0.21)
                duck[
                    (round(_onset(bar, step) * _SAMPLE_RATE) + np.arange(len(times))) % len(low_end)
                ] -= 0.695 * _envelope(times, 0.048, 0.0009)
        rhythm = downbeats + low_end * duck[:, None] + self._reverb(drums, 0.179)
        return rhythm, duck

    def _melody(self):
        """Play the hook, a brass response, the octave variation and the reprise."""
        lead, ensemble = _stereo(32), _stereo(32)
        for bar in range(16):
            pattern = bar % 4
            riff = (_HOOK if bar < 8 else _ANSWER)[pattern]
            if bar == 12:
                riff = _HOOK[0]
            if bar == 13:
                riff = _HOOK[1]
            for step, note, length, bend in riff:
                if bar in [4, 5, 6] and step < 7:
                    continue
                if bar in [3, 7, 11, 15] and step > 8:
                    continue
                if bar == 7 and step > 3:
                    continue
                _mix(
                    lead,
                    _onset(bar, step) + self.rng.uniform(-0.005, 0.005),
                    self._pluck(note, length * _STEP, bend),
                    self.rng.uniform(0.230, 0.263) * (0.79 if length < 1 else 1),
                    -0.12,
                )
                if step == 0 or length > 1.35:
                    _mix(
                        lead,
                        _onset(bar, step) + 0.009,
                        self._pluck(note - 12, length * 0.117, bend),
                        0.145,
                        0.32,
                    )
            if bar in (0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15):
                for step in [2, 6, 10, 14] if pattern != 3 else [2, 6, 10]:
                    notes = _CHORDS[pattern][1:] if pattern != 3 or step < 8 else [52, 57, 61]
                    self._section(
                        ensemble,
                        _onset(bar, step) - 0.013,
                        notes,
                        0.085,
                        0.069 if bar < 4 else 0.092,
                        "strings",
                    )
            if bar in (0, 8, 12):
                self._section(ensemble, _onset(bar, 0) - 0.01, _CHORDS[pattern], 0.32, 0.133)
            if bar in (1, 9, 13):
                self._section(ensemble, _onset(bar, 14) - 0.011, [45, 57, 61], 0.158, 0.10)
            if bar in (2, 10, 14):
                self._section(ensemble, _onset(bar, 0) - 0.004, _CHORDS[pattern], 0.246, 0.114)
            if bar in (3, 11, 15):
                self._section(ensemble, _onset(bar, 0) - 0.012, _CHORDS[pattern], 0.266, 0.13)
                self._section(ensemble, _onset(bar, 8) - 0.008, [45, 52, 57, 61], 0.255, 0.154)
            if bar in (4, 5, 6, 7):
                call = _BRASS[pattern]
                for step, note, length in call:
                    self._section(
                        ensemble,
                        _onset(bar, step) - 0.015,
                        [note - 12, note, note + 12],
                        length * _STEP,
                        0.145,
                    )
            if bar in (6, 7, 14, 15):
                self._section(
                    ensemble,
                    _onset(bar, 0),
                    [74, 81] if pattern == 2 else [77, 82],
                    0.71,
                    0.069,
                    "strings",
                )
            if bar == 7:
                for step, note in enumerate([69, 73, 76, 79, 81, 85]):
                    self._section(ensemble, _onset(bar, 10 + step), [note], 0.105, 0.121, "strings")
        lead = self._reverb(lead, 0.207)
        lead += (
            np.roll(lead[:, ::-1], round(_SAMPLE_RATE * 0.375), axis=0) * 0.173
            + np.roll(lead, round(_SAMPLE_RATE * 0.75), axis=0) * 0.068
        )
        ensemble = self._reverb(ensemble, 0.249)
        return lead + ensemble

    def _fill(self, kick_sample):
        fill = _stereo(2)
        for step in [0, 3, 6, 8, 10, 12, 14]:
            _mix(fill, step * _STEP, self._dhol(0), 0.63, -0.13)
        for step in [0, 4, 8, 12]:
            _mix(fill, step * _STEP, kick_sample, 0.44)
        for step, note in [(0, 38), (6, 36), (8, 33)]:
            _mix(fill, step * _STEP, self._bass(note, 0.225), 0.33)
        for step in [1, 2, 4, 5, 7]:
            _mix(fill, _onset(0, step), self._dhol(1), 0.295, 0.19)
        self._roll(fill, 1, 16, 1.15)
        self._swell(fill, 2, 1.87, 0.177)
        fill = self._reverb(fill, 0.124)
        fill *= np.minimum(
            np.clip(_seconds(2) / 0.004, 0, 1), np.clip((2 - _seconds(2)) / 0.031, 0, 1)
        )[:, None]
        return fill

    def _button(self, kick_sample):
        button = _stereo(2)
        _mix(button, 0, kick_sample, 0.88)
        _mix(button, 0, self._dhol(0), 0.75, -0.17)
        _mix(button, 0.007, self._dhol(1), 0.67, 0.29)
        _mix(button, 0.009, self._clap(), 0.195)
        _mix(button, 0.017, self._bass(38, 0.78), 0.51)
        self._section(button, 0, [50, 57, 62, 66, 69, 74], 0.56, 0.215)
        self._section(button, 0, [62, 69, 74, 78], 1.02, 0.092, "strings")
        for step, note in enumerate([74, 78, 81, 86]):
            _mix(button, step * 0.083, self._pluck(note, 0.36, -1), 0.396, -0.36 + 0.22 * step)
        self._crash(button, 0, 0.207)
        button = self._reverb(button, 0.36)
        button *= np.minimum(
            np.clip(_seconds(2) / 0.003, 0, 1), np.clip((2 - _seconds(2)) / 0.13, 0, 1)
        )[:, None]
        return button

    def render(self, directory: Path) -> None:
        kick_sample = self._kick()
        rhythm, duck = self._rhythm(kick_sample)
        _save(directory / "rhythm.wav", rhythm)
        loop = rhythm + self._melody() * (0.82 + 0.18 * duck[:, None])
        _save(directory / "loop.wav", loop)
        _save(directory / "fill.wav", self._fill(kick_sample))
        _save(directory / "button.wav", self._button(kick_sample))


# Bass and brass events use (step, MIDI note, duration in sixteenths).
_BASS = (
    ((0, 38, 2.55), (3, 38, 0.75), (6, 45, 1.46), (8, 38, 2.42), (11, 36, 0.8), (14, 38, 1.4)),
    ((0, 38, 3.55), (5, 33, 1.36), (7, 38, 1.04), (10, 38, 1.56), (13, 39, 0.8), (14, 38, 1.6)),
    ((0, 31, 2.6), (3, 43, 1.25), (6, 38, 1.45), (8, 31, 2.44), (11, 32, 0.89), (14, 33, 1.4)),
    ((0, 34, 3), (4, 34, 1.56), (6, 36, 1.44), (8, 33, 2.49), (11, 33, 1.4), (14, 36, 1.28)),
)
_BRASS = (
    ((0, 62, 1.7), (3, 63, 0.72), (4, 66, 1.64), (6, 67, 1.1)),
    ((0, 69, 1.2), (2, 67, 0.73), (3, 66, 1.35), (6, 62, 1.04)),
    ((0, 67, 2.01), (3, 69, 0.85), (4, 70, 1.13), (6, 67, 1.41)),
    ((0, 70, 2.15), (3, 69, 1.12), (6, 65, 1.6), (8, 64, 1.35), (10, 67, 0.82), (11, 69, 0.78)),
)
_CHORDS = ((50, 57, 62, 66), (50, 57, 62, 66), (43, 55, 58, 62), (46, 53, 58, 62))

# The last field in the pluck lines sets the starting bend in semitones.
_HOOK = (
    (
        (0, 74, 1.2, 0),
        (2, 74, 0.58, 0),
        (3, 75, 0.69, -1),
        (4, 78, 1.34, -3),
        (6, 79, 1.15, 0),
        (8, 81, 1.73, -2),
        (11, 79, 0.76, 2),
        (12, 78, 1.4, 1),
        (14, 75, 0.92, 0),
    ),
    (
        (0, 74, 2.33, 1),
        (3, 69, 0.94, 0),
        (5, 74, 0.7, 0),
        (6, 74, 1.7, -1),
        (9, 78, 1.1, -3),
        (11, 75, 0.76, 0),
        (12, 74, 1.8, 1),
    ),
    (
        (0, 79, 1.5, -1),
        (2, 81, 0.83, 0),
        (3, 82, 0.9, 0),
        (4, 81, 0.8, 0),
        (6, 79, 0.73, 2),
        (7, 78, 1, 1),
        (9, 79, 1.4, -1),
        (12, 74, 1.3, 0),
        (14, 79, 0.84, -1),
    ),
    (
        (0, 82, 1.38, -3),
        (2, 81, 0.9, 0),
        (3, 79, 0.72, 0),
        (4, 77, 1.24, 2),
        (6, 74, 1.18, 1),
        (8, 73, 1.81, -1),
        (10, 76, 0.82, 0),
        (11, 79, 0.75, 0),
        (12, 81, 0.88, -2),
    ),
)
_ANSWER = (
    (
        (0, 86, 1.8, -2),
        (2, 84, 0.74, 2),
        (3, 82, 0.72, 0),
        (4, 81, 1.86, 1),
        (6, 79, 0.72, 2),
        (7, 78, 0.73, 1),
        (8, 79, 0.92, -1),
        (10, 81, 1.66, 0),
        (13, 78, 0.78, -3),
        (14, 75, 1, 0),
    ),
    (
        (0, 74, 1.68, 1),
        (3, 81, 0.85, -2),
        (4, 81, 1.6, 0),
        (6, 79, 0.8, 0),
        (7, 78, 0.72, 0),
        (8, 75, 0.9, 0),
        (10, 74, 1.1, 1),
        (12, 69, 0.79, 0),
        (13, 74, 1, 1),
        (15, 75, 0.68, 0),
    ),
    (
        (0, 79, 1.88, -1),
        (2, 79, 0.72, 0),
        (3, 81, 0.7, -2),
        (4, 82, 0.81, 0),
        (6, 86, 1.7, -2),
        (8, 84, 0.78, 0),
        (9, 82, 0.97, 0),
        (11, 79, 0.75, 0),
        (12, 77, 1.72, 2),
        (14, 74, 0.78, 1),
    ),
    (
        (0, 70, 1.65, 0),
        (2, 74, 0.68, 0),
        (3, 77, 0.9, 0),
        (4, 82, 1.48, -3),
        (6, 79, 1.3, 0),
        (8, 81, 1.65, -2),
        (10, 79, 0.81, 0),
        (11, 76, 0.8, 0),
        (12, 73, 0.82, 0),
    ),
)


def generate(directory: Path) -> None:
    """Write four deterministic stereo 48 kHz, 16-bit WAVs into directory.

    The 32-second loop.wav and rhythm.wav share a sample-aligned groove.
    The two-second fill.wav builds to a downbeat and button.wav resolves it.
    Create missing parent directories and replace files with those four names.
    Each call starts a fresh ensemble and leaves the global random state alone.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _Ensemble().render(directory)
