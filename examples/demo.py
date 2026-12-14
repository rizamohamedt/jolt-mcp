"""Render two silent animated shots for the Jolt demo. Requires Pillow and FFmpeg."""

import argparse
import math
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 960, 540, 30
S = 2  # Draw at twice the delivery resolution to smooth the line art.
INK, PAPER, RED = "#201932", "#fff7e8", "#ff584a"
GOLD, BLUE, MINT = "#ffcf45", "#6acdf5", "#84f7cd"


def px(*values):
    return tuple(round(S * v) for v in values)


def disk(draw, x, y, r, color, line=0):
    draw.ellipse(px(x - r, y - r, x + r, y + r), fill=color, outline=INK, width=S * line)


def stroke(draw, coords, color=INK, width=5):
    draw.line(px(*coords), fill=color, width=S * width, joint="curve")
    for x, y in (coords[:2], coords[-2:]):
        disk(draw, x, y, width / 2, color)


def box(draw, coords, color, r=12, line=5):
    draw.rounded_rectangle(px(*coords), radius=S * r, fill=color, outline=INK, width=S * line)


@lru_cache(maxsize=24)
def font(size):
    return ImageFont.load_default(size=size * S)


def label(draw, x, y, text, size, color=INK):
    face = font(size)
    border = S * max(1, round(size / 28))
    left, top, right, bottom = draw.textbbox((0, 0), text, font=face, stroke_width=border)
    draw.text(
        (x * S - (left + right) / 2, y * S - (top + bottom) / 2),
        text,
        font=face,
        stroke_width=border,
        stroke_fill=color,
        fill=color,
    )


def paste(image, sprite, x, y, angle=0, scale=1):
    if scale < 0.03:
        return
    if scale != 1:
        sprite = sprite.resize(
            (round(sprite.width * scale), round(sprite.height * scale)), Image.Resampling.BICUBIC
        )
    if angle:
        sprite = sprite.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    image.paste(sprite, (round(x * S - sprite.width / 2), round(y * S - sprite.height / 2)), sprite)


def spark(d, x, y, r, color):
    d.polygon(
        px(
            x,
            y - r,
            x + 0.23 * r,
            y - 0.24 * r,
            x + 0.8 * r,
            y,
            x + 0.23 * r,
            y + 0.24 * r,
            x,
            y + r,
            x - 0.23 * r,
            y + 0.24 * r,
            x - 0.8 * r,
            y,
            x - 0.23 * r,
            y - 0.24 * r,
        ),
        color,
    )


@lru_cache(maxsize=2)
def stage(first):
    image = Image.new("RGB", px(W, H), GOLD if first else BLUE)
    d = ImageDraw.Draw(image)
    tone = "#fabb39" if first else "#5abded"
    for x in range(-300, W + 300, 54):
        d.line(px(x, 0, x - 215, 420), fill=tone, width=3 * S)
    d.rectangle(px(0, 414, W, H), fill="#ffab44" if first else "#479dd8")
    stroke(d, (0, 414, W, 414), width=4)
    for x in range(-100, W + 100, 90):
        d.line(px(x, 417, x + (x - W / 2) * 0.55, H), fill=tone, width=3 * S)
    d.line(px(0, 480, W, 480), fill=tone, width=3 * S)
    for x, y, r in [(63, 300, 24), (898, 127, 22), (824, 68, 11), (122, 353, 11), (777, 250, 16)]:
        spark(d, x, y, r, PAPER)
    return image


def clock(t, awake, asleep):
    img = Image.new("RGBA", px(320, 320))
    d = ImageDraw.Draw(img)
    # Feet, bridge, and hammer
    for sign in [-1, 1]:
        x = 160 + sign * 55
        stroke(d, (x, 236, x + sign * 12, 269), width=14)
        stroke(d, (x + sign * 18, 269, x + sign * 4, 269), width=16)
    d.arc(px(93, 27, 227, 116), 180, 360, INK, width=S * 7)
    hammer = 160 + (14 * math.sin(42 * t) if awake else 0)
    stroke(d, (160, 87, hammer, 51), width=6)
    box(d, (hammer - 12, 43, hammer + 12, 58), PAPER, 5, 4)
    for sign in [-1, 1]:
        x = 160 + sign * 75
        y = 68 + (sign * 4 * math.sin(42 * t) if awake else 0)
        disk(d, x + sign * 20, y - 31, 9, INK)
        disk(d, x, y, 39, RED, 6)
        d.arc(px(x - 29, y - 29, x + 29, y + 29), 205, 255, PAPER, width=4 * S)
        stroke(d, (x - 32, y - sign * 21, x + 32, y + sign * 21), width=10)
    # Enamel case, inset dial and tick marks
    disk(d, 160, 161, 107, INK)
    disk(d, 160, 156, 107, RED, 6)
    disk(d, 160, 156, 89, PAPER, 5)
    for n in range(12):
        a = n * math.pi / 6
        v = 65 if n % 3 == 0 else 70
        stroke(
            d,
            (
                160 + 77 * math.cos(a),
                156 + 77 * math.sin(a),
                160 + v * math.cos(a),
                156 + v * math.sin(a),
            ),
            width=5 if n % 3 == 0 else 3,
        )
    # The hands double as eyebrows.
    a = 16 if asleep else 8 if awake else 13
    stroke(d, (121, 109 - a, 160, 113, 196, 106 - a), width=7)
    disk(d, 160, 113, 8, INK)
    disk(d, 160, 113, 4, RED)
    for x in (127, 193):
        disk(d, x + (x - 160) * 0.38, 172, 8, "#ffa092")
        if asleep or not awake:
            d.arc(px(x - 13, 135, x + 13, 155), 0, 180, INK, width=S * 5)
        else:
            d.ellipse(px(x - 10, 126, x + 10, 157), fill=INK)
            disk(d, x - 2, 134, 3, PAPER)
    if awake:
        box(d, (144, 164, 176, 190), INK, 13, 0)
        d.pieslice(px(150, 173, 170, 186), 180, 360, RED)
        stroke(d, (153, 169, 167, 169), PAPER, 4)
    else:
        d.arc(px(146, 155, 174, 175), 5, 175, INK, width=S * 4)
    return img


@lru_cache(maxsize=3)
def badge(text, color):
    im = Image.new("RGBA", px(340, 146))
    d = ImageDraw.Draw(im)
    box(d, (13, 17, 331, 139), INK, 26, 0)
    box(d, (6, 8, 324, 130), color, 26, 6)
    label(d, 165, 69, text, 80 if len(text) < 6 else 66)
    return im


def shadow(d, x, y, width):
    d.ellipse(px(x - width, y - 11, x + width, y + 11), fill=INK)


def first_shot(t):
    im = stage(True).copy()
    d = ImageDraw.Draw(im)
    alarm = t >= 0.3
    phase = (t - 0.27) % 0.60 / 0.60 if alarm else 0
    jump = 4 * phase * (1 - phase)
    exit_move = max(0, (t - 2.69) / 0.31)
    x = 590 + 41 * t + exit_move * 500 if alarm else 602
    y = 331 - 133 * jump - 195 * exit_move
    turn = 9 * math.sin(34 * t) if alarm else 5
    shadow(d, x, 444, 108 - 37 * jump)
    stamp = badge("7:00!" if alarm else "6:59", PAPER)
    paste(im, stamp, 208, 155, -6 if not alarm else 6, 1 + 0.12 * max(0, 1 - abs(t - 0.37) / 0.12))
    if alarm:
        for sign in [-1, 1]:
            for j in range(-1, 2):
                start = 131 + j * 3
                end = start + 20 + 18 * abs(math.sin(t * 23 + j))
                stroke(
                    d, (x + sign * start, y - 42 + j * 27, x + sign * end, y - 42 + j * 38), width=7
                )
    paste(im, clock(t, alarm, False), x, y, turn - 40 * exit_move)
    return im


def second_shot(t):
    im = stage(False).copy()
    d = ImageDraw.Draw(im)
    landed = t >= 1.33
    push = min(1, max(0, (t - 1.27) / 0.06))
    shadow(d, 632, 449, 243)
    box(d, (417, 386, 843, 447), INK, 26)
    box(d, (417, 378, 843, 436), PAPER, 26)
    top = 326 + push * 32
    box(d, (450, top + 12, 810, 423), "#be2d58", 24)
    box(d, (450, top, 810, top + 63), MINT if landed else RED, 24)
    label(d, 630, top + 31, "SNOOZE", 37)
    if t < 0.64:
        p = t / 0.64
        x = -120 + 394 * p
        y = 179 - 50 * math.sin(math.pi * p) + 152 * p * p
        angle = -20 * p
        shadow(d, x, 445, 70 + 42 * p)
    elif not landed:
        p = (t - 0.64) / 0.69
        x = 274 + 356 * p
        y = 331 - 91 * p - 116 * 4 * p * (1 - p)
        angle = -20 - 340 * p
        shadow(d, x, 445, 92 * (1 - p))
    else:
        elapsed = t - 1.33
        x, y = 630, 243 - 14 * abs(math.sin(elapsed * 19)) * math.exp(-6 * elapsed)
        angle = 4 * math.sin(elapsed * 7)
    paste(im, clock(t, not landed, landed), x, y, angle)
    if landed:
        for sign in [-1, 1]:
            for i in range(3):
                p = (t - 1.33) / 0.45
                if p < 1:
                    spark(
                        d,
                        630 + sign * (120 + 85 * p + i * 16),
                        340 - (i + 1) * 74 * p,
                        18 * (1 - p),
                        PAPER,
                    )
        p = (t - 1.39) / 0.27
        size = 1 if p >= 1 else max(0, 1 + (p - 1) ** 2 * (4 * (p - 1) + 3))
        paste(im, badge("+5 MIN", GOLD), 225, 200, 8, size)
        for i in range(3):
            age = t - 1.83 - i * 0.31
            if age > 0:
                label(d, 768 + 43 * i, 187 - 28 * i - 38 * age, "Z", 22 + i * 12)
    return im


def render(scene, path):
    args = [
        "ffmpeg",
        "-n",
        "-hide_banner",
        "-loglevel",
        "error",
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
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for frame in range(FPS * 3):
            image = scene(frame / FPS).resize((W, H), Image.Resampling.LANCZOS)
            process.stdin.write(image.tobytes())
        process.stdin.close()
        if process.wait():
            raise SystemExit(f"FFmpeg could not render {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / "shot1.mp4", folder / "shot2.mp4"]
    for path in paths:
        if path.exists() or path.is_symlink():
            parser.error(f"Refusing to overwrite {path}")
    for scene, path in zip((first_shot, second_shot), paths):
        render(scene, path)
        print(path)


if __name__ == "__main__":
    main()
