"""Make a synchronized listening test with two six-second Jolt mixes.

Run from the checkout with
    uv run --frozen --with espeakng-loader==0.2.4 python examples/compare.py demo

The bundled eSpeak NG synthesizer runs locally.
"""

from __future__ import annotations

import argparse
import ctypes as c
import math
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import espeakng_loader
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy.signal import resample_poly

from jolt import engine
from jolt.audit import Span
from jolt.model import FPS, RATE, Clip, Cue, Edit
from jolt.repair import repair

W, H, SECONDS = 1280, 720, 6
LINES = [
    (0.31, "Mic check, one, two."),
    (2.15, "The secret code is"),
    (3.54, "Blueberry pancakes."),
]
INK, WHITE, SUBTLE = "#141320", "#fff8e5", "#b8b5cb"
MINT, RED, GOLD = "#61f6c5", "#ff795b", "#ffdc68"


def voice(path: Path, *, lines=LINES, seconds=SECONDS) -> list[Span]:
    """Render each phrase once. Use its sample count for the protected span."""
    lib = espeakng_loader.load_library()
    if lib is None:
        raise RuntimeError("Cannot load eSpeak NG")
    # AUDIO_OUTPUT_SYNCHRONOUS supplies 16-bit samples through this callback.
    rate = lib.espeak_Initialize(2, 0, str(espeakng_loader.get_data_path()).encode(), 0)
    if rate <= 0 or lib.espeak_SetVoiceByName(b"en-us"):
        raise RuntimeError("Cannot initialize the English synthesizer")
    chunks = []

    @c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
    def collect(ptr, count, events):
        if ptr and count:
            chunks.append(np.ctypeslib.as_array(ptr, (count,)).copy())
        return 0

    lib.espeak_SetSynthCallback(collect)
    speech = np.zeros(RATE * seconds)
    spans = []
    try:
        for start, line in lines:
            chunks.clear()
            text = line.encode()
            if lib.espeak_Synth(text, c.c_size_t(len(text) + 1), 0, 1, 0, 1, None, None):
                raise RuntimeError("Speech synthesis failed")
            word = resample_poly(np.concatenate(chunks).astype(float), RATE, rate)
            # Match the phrase levels before doing either edit.
            word = 0.54 * np.tanh(word / (5 * np.std(word)))
            i = round(start * RATE)
            speech[i : i + len(word)] = word
            spans.append(Span(start=start, end=(i + len(word)) / RATE))
    finally:
        lib.espeak_Terminate()
    wavfile.write(path, RATE, np.int16(32767 * np.column_stack([speech, speech])))
    return spans


def mixes(root: Path):
    """Render both passes with the same WAV, score, cues and timestamps."""
    spans = voice(root / "voice.wav")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "lavfi",
            "-i",
            f"color=black:s=160x160:r={FPS}:d={SECONDS}",
            "-c:v",
            "libx264",
            root / "plate.mp4",
        ],
        check=True,
    )
    edit = Edit(
        output="a.mp4",
        width=160,
        height=160,
        clips=[Clip(file="plate.mp4", duration=SECONDS)],
        soundtrack="voice.wav",
        cues=[
            Cue(sound="loop", at=0, offset=8, duration=SECONDS, gain_db=-8, duck=False),
            Cue(sound="coin", at=1.02, gain_db=-9, duck=False),
            Cue(sound="slam", at=2.46, gain_db=-9, duck=False),
            Cue(sound="cheering", at=3.38, duration=1.22, gain_db=-7, duck=False),
        ],
    )
    # Treat the whole line as dialogue to keep the music from surging between phrases.
    protected = Span(start=spans[0].start, end=spans[-1].end)
    result = repair(root, edit, [protected])
    fixed = Edit.model_validate(result["edit"])
    fixed.output = "b.mp4"
    engine.render(root, edit)
    engine.render(root, fixed)

    # Draw the real stem levels on a common scale. The repaired bus differs
    # only by Jolt's gain envelope, so we can apply it to the original bus.
    temp = root / "stems"
    temp.mkdir()
    tracks = engine._tracks(edit, temp, *engine._inputs(root, edit))
    blocks = engine._audio_blocks(edit, temp, tracks, separate=True)
    fg, music = (np.concatenate(stem) for stem in zip(*blocks, strict=True))
    lowered = music.copy()
    engine._protect(lowered, 0, fixed.dips)
    for key, cues in [("before", music), ("after", lowered)]:
        rows = result[key]["regions"]
        total = sum(r["active_windows"] for r in rows)
        hot = sum(r["fraction_above_threshold"] * r["active_windows"] for r in rows)
        print(f"{key}: {hot:.0f} of {total} active voice windows above the cue limit.")
        yield fg, cues, hot / total


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def text(d, x, y, words, size, color=WHITE, weight=0, center=False):
    face = font(size)
    left, top, right, bottom = d.textbbox((0, 0), words, font=face)
    start = x - (right + left) / 2 if center else x - left
    d.text(
        (round(start), round(y - (top + bottom) / 2)),
        words,
        font=face,
        fill=color,
        stroke_width=weight,
    )


def plate(fixed, fg, cues, fraction):
    """Static dashboard with two RMS traces and a measured exposure rate."""
    im = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(im)
    highlight = MINT if fixed else RED
    for i, h in enumerate([10, 22, 37, 23, 13]):
        x = 63 + i * 9
        d.rounded_rectangle((x, 57 - h // 2, x + 5, 57 + h // 2), 2, GOLD)
    text(d, 120, 57, "Jolt", 36, WHITE, 1)
    text(d, 210, 58, "DIALOGUE CHECK", 18, SUBTLE)
    for i, tag in enumerate(("A    BEFORE", "B    AFTER")):
        x = 879 + 171 * i
        active = i == fixed
        d.rounded_rectangle((x, 32, x + 161, 81), 24, highlight if active else "#29263a")
        text(d, x + 81, 56, tag, 20, INK if active else SUBTLE, 1, True)
    d.line((64, 105, 1215, 105), "#433e55", 2)
    for r in (163, 143, 123):
        d.ellipse((238 - r, 287 - r, 238 + r, 287 + r), outline="#2c293f", width=2)
    text(d, 460, 171, "REPAIRED MIX" if fixed else "ORIGINAL MIX", 22, highlight, 1)
    text(d, 458, 245, "Same voice." if fixed else "Can you hear", 77, WHITE, 3)
    text(d, 458, 326, "Quieter cues." if fixed else "the secret code?", 77, WHITE, 3)
    d.rounded_rectangle((64, 473, 1215, 631), 18, "#262436")
    for n in range(7):
        x = 252 + 155 * n
        d.line((x, 483, x, 621), "#39364e", 1)
    for y, stem, label, color in [(516, fg, "Voice", MINT), (588, cues, "Cues", GOLD)]:
        text(d, 92, y, label, 26, color, 1)
        rms = np.sqrt(np.mean(stem.reshape(240, -1) ** 2, axis=1))
        for i, r in enumerate(rms):
            x = round(252 + (i + 0.5) * 930 / 240)
            h = max(1, min(31, round(54 * math.sqrt(r))))
            d.line((x, y - h, x, y + h), color, 2)
    text(d, 66, 672, f"{fraction:.0%}", 29, highlight, 1)
    text(d, 154, 673, "of voice windows with cues above the limit", 21, SUBTLE)
    text(d, 780, 673, "20 ms windows    /    limit 12 dB below voice", 19, SUBTLE)
    return im


def speaker(im, t, level, fixed):
    """Animate a headphone-wearing radio using the foreground stem alone."""
    accent = MINT if fixed else RED
    sprite = Image.new("RGBA", (780, 640))
    d = ImageDraw.Draw(sprite)

    def rect(x, y, w, h, r, color):
        d.rounded_rectangle((x * 2, y * 2, (x + w) * 2, (y + h) * 2), r * 2, color)

    d.arc((147, 49, 631, 556), 180, 360, WHITE, 30)
    d.arc((146, 39, 632, 565), 209, 331, accent, 38)
    rect(77, 96, 236, 188, 52, "#090815")
    rect(77, 88, 236, 186, 52, "#c8baa8")
    rect(77, 88, 236, 168, 52, WHITE)
    rect(92, 104, 206, 138, 41, INK)
    for side in (-1, 1):
        x = 195 + side * 128
        rect(x - 18, 119, 36, 104, 17, INK)
        rect(x - 15, 124, 30, 94, 13, accent)
        rect(x - 20 + side * 12, 139, 40, 62, 16, accent)
        rect(x - 8 + side * 20, 146, 8, 33, 3, WHITE)
        openness = min(1, 0.1 + abs((t + 0.22) % 1.87 - 0.935) * 24)
        rect(195 + side * 43 - 11, 154 - 20 * openness, 22, 40 * openness, 11, MINT)
    for i in range(-4, 5):
        h = round(2 + level * (16 + 9 * math.sin(i * 4 + t * 37)))
        rect(192 + i * 9, 205 - h / 2, 6, h, 3, GOLD)
    tilt = 4 * math.sin(t * math.pi * 2) + 2 * math.sin(t * math.pi * 4)
    sprite = sprite.rotate(tilt, resample=Image.Resampling.BICUBIC).resize(
        (390, 320), Image.Resampling.LANCZOS
    )
    im.paste(sprite, (43, round(128 - 6 * math.cos(t * math.pi * 4))), sprite)


def frames(fixed, fg, cues, fraction):
    base = plate(fixed, fg, cues, fraction)
    levels = np.sqrt(np.mean(fg.reshape(SECONDS * FPS, -1) ** 2, axis=1))
    for i, level in enumerate(levels):
        t = i / FPS
        im = base.copy()
        d = ImageDraw.Draw(im)
        speaker(im, t, min(1, level * 9), fixed)
        if t < LINES[0][0]:
            caption = "Listen closely"
        elif t < LINES[1][0]:
            caption = LINES[0][1]
        elif t < LINES[2][0]:
            caption = "The secret code is..."
        elif t < 4.64:
            caption = "?  ?  ?"
        else:
            caption = LINES[2][1] if fixed else "One more listen?"
        text(d, 461, 414, caption, 37, GOLD, 1)
        x = round(252 + 930 * t / SECONDS)
        d.line((x, 478, x, 626), WHITE, 3)
        d.polygon([(x - 7, 477), (x + 7, 477), (x, 487)], WHITE)
        yield im.tobytes()


def compare(output: Path):
    """Apply the same headroom to both passes. Align the second pass at 6 s."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        takes = list(mixes(root))
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            root / "a.mp4",
            "-i",
            root / "b.mp4",
            "-filter_complex",
            f"[1:a]atrim=duration={SECONDS}[a];[2:a]atrim=duration={SECONDS}[b];[a][b]concat=n=2:v=0:a=1,volume=-2dB[s]",
            "-map",
            "0:v",
            "-map",
            "[s]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "224k",
            "-movflags",
            "+faststart",
            output,
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder, encoder.stdin as pipe:
            for fixed, take in enumerate(takes):
                for frame in frames(bool(fixed), *take):
                    pipe.write(frame)
        if encoder.returncode:
            raise RuntimeError("FFmpeg could not encode the comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("demo"))
    compare(parser.parse_args().directory / "compare.mp4")
