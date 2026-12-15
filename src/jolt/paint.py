"""Frame-accurate open captions, motion, title cards and branding.

Decoding and encoding share one frame clock. Only the current frame and
a freeze frame need to be retained. Text is never interpolated into FFmpeg.
"""

import math
import subprocess
from bisect import bisect_right
from contextlib import ExitStack
from functools import lru_cache
from threading import Timer

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import captions
from .graphics import (
    INK,
    INSERTS,
    PALETTE,
    _badge,
    _card,
    _face,
    _lines,
    _smooth,
    _type,
    context_graphic,
)
from .model import FPS, RATE
from .semantic import _visible
from .style import Look

_TRANSPORT = frozenset({"recording", "evidence"})


class _Waveform:
    """Cache four stereo RMS levels per frame, up to 288 kB for a ten-minute cut."""

    hz = FPS * 4

    def __init__(self, frames):
        self.levels = np.zeros(frames * 4, dtype=np.float32)
        self._cache = {}

    def measure(self, sample, audio):
        # Decoded blocks are a whole number of video frames, including tails.
        hop = RATE // self.hz
        windows = audio.reshape(-1, hop * 2)
        start = sample // hop
        values = np.sqrt(np.mean(np.square(windows, dtype=np.float64), axis=1))
        self.levels[start : start + len(values)] = np.nan_to_num(values, posinf=1.0)

    def bars(self, v):
        """Take the peak window in each display column and scale to this insert."""
        key = v.at, v.duration
        if key not in self._cache:
            first = math.floor(v.at * self.hz)
            end = math.ceil((v.at + v.duration) * self.hz)
            section = self.levels[first : max(first + 1, end)]
            offsets = np.arange(84) * len(section) // 84
            peaks = np.maximum.reduceat(section, offsets)
            self._cache[key] = (peaks / max(1e-5, peaks.max())).tolist()
        return self._cache[key]


@lru_cache(8)
def _gradient(w, h):
    mask = Image.new("L", (1, h))
    mask.putdata([int(224 * _smooth(i / h)) for i in range(h)])
    return mask.resize((w, h))


def _sub(im, txt, stage, t):
    w, h = im.size
    u = min(w, h)
    rows = _lines(txt, 23)
    size = u * (0.081 if len(txt) < 16 else 0.069)
    y = h * (0.865 if stage else 0.823) + 0.015 * u * (1 - _smooth(t / 0.1))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(rows):
        hot = i == len(rows) - 1 and (len(rows) > 1 or len(txt) <= 15 or txt.endswith("!"))
        _type(
            d,
            w / 2,
            y + (i - (len(rows) - 1) / 2) * size * 1.04,
            line,
            size,
            0.91 * w,
            PALETTE["gold" if hot else "paper"],
            u * 0.004,
        )


def _poll(im, v, age):
    """A two-answer insert. Land the second option on the final third."""
    w, h = im.size
    u = min(w, h)
    question, left, right = (s.strip() for s in v.text.split("|"))
    im.paste(PALETTE["paper"], (0, 0, w, h))
    d = ImageDraw.Draw(im)
    for i in range(16):
        y = round((i + 0.45) * h / 16)
        d.line((0, y, w, y), fill="#e9dec6", width=max(1, u // 800))
    rows = _lines(question.upper(), 16)
    for i, line in enumerate(rows):
        _type(
            d,
            w * 0.5,
            h * 0.218 + (i - (len(rows) - 1) / 2) * u * 0.095,
            line,
            u * 0.105,
            w * 0.84,
            INK,
        )
    for i, (tag, answer) in enumerate([("A", left), ("B", right)]):
        selected = age >= v.duration * (0.64 if i else 0.21) and (i or age < v.duration * 0.64)
        y = (0.45 + 0.18 * i) * h
        r = 0.068 * h
        fill = PALETTE[("mint" if i else "gold")] if selected else "white"
        d.rounded_rectangle(
            (0.066 * w, y - r, 0.934 * w, y + r),
            0.022 * u,
            fill=fill,
            outline=INK,
            width=max(2, u // 180),
        )
        radius = 0.045 * u
        x = 0.142 * w
        d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=INK)
        _type(d, x, y, tag, u * 0.057, 0.073 * w, "white")
        _type(d, w * 0.55, y, answer, u * 0.071, w * 0.66, INK)
        if i and selected:
            x = 0.878 * w
            r = 0.044 * u * _smooth((age - 0.64 * v.duration) / 0.07)
            d.ellipse((x - r, y - r, x + r, y + r), fill=PALETTE["red"])
            d.line(
                [(x - 0.54 * r, y), (x - 0.1 * r, y + 0.4 * r), (x + 0.58 * r, y - 0.4 * r)],
                fill=INK,
                width=max(1, round(0.18 * r)),
            )


def _overlay(im, v, t, reserve_captions=False, waveform=None):
    age = t - v.at
    c = PALETTE[v.color]
    w, h = im.size
    u = min(w, h)
    d = ImageDraw.Draw(im)
    if v.kind == "poll":
        _poll(im, v, age)
    elif v.kind == "card":
        _card(im, v.text, age, c)
    elif v.kind == "stamp":
        _badge(im, v.text, w * 0.5, h * 0.62, u * 0.091, c, age, 4)
    elif v.kind == "message":
        _badge(
            im,
            v.text,
            w * 0.5,
            h * (0.19 - 0.035 * (1 - _smooth(age / 0.17))),
            u * 0.055,
            PALETTE["paper"],
            age,
        )
    elif v.kind == "timer":
        _badge(im, f"{v.text}   {age:05.2f}", w * 0.5, h * 0.15, u * 0.055, INK, age, fg=c)
    elif v.kind == "counter":
        _badge(im, v.text, w * 0.5, h * 0.58, u * 0.145, c, age, -4)
    elif v.kind == "meter":
        value = min(0.99, age / v.duration * 1.3)
        d.rounded_rectangle(
            (w * 0.14, h * 0.525, w * 0.86, h * 0.645), radius=int(u * 0.02), fill=INK
        )
        if value > 0.02:
            d.rounded_rectangle(
                (w * 0.18, h * 0.574, w * (0.18 + 0.48 * value), h * 0.596),
                radius=int(u * 0.01),
                fill=c,
            )
        _type(d, w * 0.756, h * 0.585, f"{int(value * 100)}%", u * 0.05, 0.13 * w, PALETTE["paper"])
    elif v.kind == "replay":
        _badge(im, v.text or "REPLAY", w * 0.17, h * 0.14, u * 0.044, c, age)
    elif v.kind in ("freeze", "glitch") and v.text:
        _badge(im, v.text, w * 0.5, h * 0.63, u * 0.073, c, age, -3)
    elif v.kind in INSERTS or v.kind in {"stopwatch", "speedometer", "tally"}:
        bars = waveform.bars(v) if waveform and v.kind in _TRANSPORT else None
        context_graphic(im, v, age, reserve_captions, bars)


def _motion(im, kind, age, color):
    w, h = im.size
    if kind == "punch":
        factor = 1 + 0.19 * _smooth(age / 0.125)
        dx, dy = w * (1 - 1 / factor) / 2, h * (1 - 1 / factor) / 2
        return im.resize((w, h), Image.Resampling.BILINEAR, box=(dx, dy, w - dx, h - dy))
    if kind == "glitch":
        im = im.copy()
        for j in range(6):
            y = round((0.1 + 0.72 * ((j * 0.174 + int(age * 15) * 0.35) % 1)) * h)
            im.paste(
                im.crop((0, y, w, y + round(h * 0.031))),
                (int(w * 0.047 * math.sin(j + age * 15)), y),
            )
    if kind == "remix":
        im = ImageOps.colorize(im.convert("L"), INK, color)
        d = ImageDraw.Draw(im)
        for y in [0.01, 0.94]:
            for j in range(15):
                x = ((j * 0.071 + age * 0.18) % 1) * w
                d.rectangle((x, y * h, x + 0.035 * w, y * h + 0.021 * h), fill=INK)
    return im


def _wrap_cue(text):
    # No word timestamps are inferred. Split long subtitles into readable pages.
    text = _visible(text)
    lines = []
    for word in text.split():
        for i in range(0, len(word), 36):
            part = word[i : i + 36]
            if not lines or len(lines[-1]) + len(part) > 39:
                lines.append(part)
            else:
                lines[-1] += " " + part
    return lines


class Renderer:
    def __init__(self, root, edit, paths):
        self.edit = edit
        self.look = edit.look or Look(framing="fit", captions=False)
        self.tracks = {}
        self.missing = []
        self.frame = 0
        self.held = None
        self.overlay = edit.overlays or []
        self.explicit_captions = any(v.kind == "caption" for v in self.overlay)
        self.waveform = (
            _Waveform(edit.frames) if any(v.kind in _TRANSPORT for v in self.overlay) else None
        )
        if not self.look.captions:
            return
        budget = 16 * 1024 * 1024
        for video in dict.fromkeys(paths):
            side = video.with_suffix(".srt")
            if not side.is_file() or side.is_symlink():
                self.missing.append(video.relative_to(root).as_posix())
                continue
            with captions._track(root, side.relative_to(root).as_posix()).open("rb") as f:
                raw = f.read(budget + 1)
            budget -= len(raw)
            if budget < 0:
                raise ValueError("Combined subtitle inputs exceed 16 MiB")
            cues = captions._parse(raw)
            if any(len(c.text) > captions.MAX_RENDER_CHARS for c in cues):
                raise ValueError("Shorten SRT cues to 8192 characters or fewer")
            self.tracks[video] = ([s.start for s in cues], cues)

    def subtitle(self, path, t):
        if path not in self.tracks:
            return "", 0
        starts, cues = self.tracks[path]
        i = bisect_right(starts, t * 1000) - 1
        if i < 0 or t * 1000 >= cues[i].end:
            return "", 0
        cue = cues[i]
        parts = _wrap_cue(cue.text)
        if not parts:
            return "", 0
        local = t * 1000 - cue.start
        length = (cue.end - cue.start) / len(parts)
        page = min(len(parts) - 1, int(local / length))
        return parts[page], (local - page * length) / 1000

    def compose(self, pic, path, source_time):
        w, h = self.edit.width, self.edit.height
        u = min(w, h)
        t = self.frame / FPS
        self.frame += 1
        layers = [v for v in self.overlay if v.at <= t + 1e-8 and t < v.at + v.duration - 1e-8]
        label, elapsed = self.subtitle(path, source_time)
        frozen = next((v for v in layers if v.kind == "freeze"), None)
        if frozen is None:
            self.held = None
        else:
            if self.held is None or self.held[0] != frozen.at:
                self.held = (frozen.at, ImageOps.colorize(pic.convert("L"), INK, PALETTE["paper"]))
            pic = self.held[1]
        for v in layers:
            if v.kind == "caption":
                label, elapsed = v.text, t - v.at
            if v.kind in ("punch", "glitch", "remix"):
                pic = _motion(pic, v.kind, max(0, t - v.at), PALETTE[v.color])
        stage = pic.height < h
        if stage:
            im = Image.new("RGB", (w, h), INK)
            im.paste(pic, (0, 0))
        else:
            im = pic.copy() if self.held else pic
            if label:
                sh = round(0.34 * h)
                im.paste(INK, (0, h - sh, w, h), _gradient(w, sh))
        # Preserve the insert's layout between spoken lines. Using the current
        # subtitle alone would cause the artwork to jump during every pause.
        reserve_captions = bool(self.tracks) or self.explicit_captions
        occupied = any(v.kind in INSERTS or v.kind == "stopwatch" for v in layers)
        for v in layers:
            if v.kind == "replay" and occupied and not v.text:
                continue
            _overlay(im, v, t, reserve_captions, self.waveform)
        if (
            self.look.title
            and t < 1.55
            and not occupied
            and not any(v.kind in {"card", "poll", "timer", "message"} for v in layers)
        ):
            _badge(im, self.look.title, w * 0.5, h * 0.135, u * 0.07, PALETTE["gold"], t, 3)
        if label:
            if any(v.kind == "poll" for v in layers):
                ImageDraw.Draw(im).rectangle((0, int(0.735 * h), w, h), fill=INK)
            _sub(im, label, stage, elapsed)
        if self.look.watermark:
            width = min(
                w * 0.66,
                max(u * 0.14, _face(round(u * 0.031)).getlength(self.look.watermark) + u * 0.055),
            )
            d = ImageDraw.Draw(im, "RGBA")
            x = w * 0.967 - width / 2
            y = h - 0.043 * u
            d.rounded_rectangle(
                (x - width / 2, y - 0.024 * u, x + width / 2, y + 0.024 * u),
                radius=round(u * 0.011),
                fill=(15, 12, 22, 182),
            )
            _type(d, x, y, self.look.watermark, u * 0.031, width - u * 0.022, (255, 249, 227, 223))
        return im

    def encode(self, path, clip, dest, source_args):
        w, h = self.edit.width, self.edit.height
        stage = self.look.framing == "stage" and (bool(self.tracks) or self.explicit_captions)
        ph = round(0.747 * h / 2) * 2 if stage else h
        crop = clip.crop or self.look.crop
        filters = [f"tpad=stop_mode=clone:stop_duration=1,fps={FPS}:start_time=0"]
        if crop:
            filters.append(f"crop={crop.width}:{crop.height}:{crop.x}:{crop.y}:exact=1")
        if clip.zoom != 1:
            filters.append(f"crop=iw/{clip.zoom}:ih/{clip.zoom}")
        fit = self.look.framing == "fit" or (self.look.framing == "stage" and not stage)
        if fit:
            filters.extend(
                [
                    f"scale=w='max(2,floor(min({w},{ph}*dar)/2)*2)':h='max(2,floor(min({ph},{w}/dar)/2)*2)'",
                    f"pad={w}:{ph}:(ow-iw)/2:(oh-ih)/2:black",
                ]
            )
        else:
            filters.extend(
                [
                    f"crop=w='min(iw,ih*{w}/{ph}/sar)':h='min(ih,iw*sar*{ph}/{w})':exact=1",
                    f"scale={w}:{ph}",
                ]
            )
        filters.extend(["setsar=1", "format=rgb24"])
        ff = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-filter_threads", "2"]
        decode = [
            *ff,
            "-ss",
            str(clip.start),
            *source_args,
            "-map",
            "0:V:0",
            "-an",
            "-vf",
            ",".join(filters),
            "-frames:v",
            str(clip.frames),
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        encode = [
            *ff,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-video_track_timescale",
            "90000",
            str(dest),
        ]
        with ExitStack() as stack:

            def launch(cmd, **kw):
                p = stack.enter_context(subprocess.Popen(cmd, stderr=subprocess.DEVNULL, **kw))
                stack.callback(lambda: p.kill() if p.poll() is None else None)
                timer = Timer(600, p.kill)
                timer.start()
                stack.callback(timer.cancel)
                return p

            src = launch(decode, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
            dst = launch(encode, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
            try:
                for i in range(clip.frames):
                    raw = src.stdout.read(3 * w * ph)
                    if len(raw) != 3 * w * ph:
                        raise ValueError("Short video decode. Check clip length and crop.")
                    im = self.compose(
                        Image.frombytes("RGB", (w, ph), raw), path, clip.start + i / FPS
                    )
                    dst.stdin.write(im.tobytes())
                dst.stdin.close()
            except BrokenPipeError as exc:
                raise ValueError("FFmpeg could not encode the finished clip") from exc
            if src.wait() or dst.wait():
                raise ValueError("Unable to finish this clip")
