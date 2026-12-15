"""Pillow lettering, badges and dialogue-timed visual gags at the output resolution."""

import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .style import Overlay

INK = "#120e18"
PALETTE = {"paper": "#fff6e5", "gold": "#ffd34a", "mint": "#77f2cd", "red": "#ff624c"}
FONT = Path(__file__).parent / "fonts" / "BarlowCondensed-ExtraBold.ttf"


@lru_cache(100)
def _face(size):
    return ImageFont.truetype(str(FONT), max(1, size), layout_engine=ImageFont.Layout.BASIC)


def _smooth(t):
    v = min(1, max(0, t))
    return v * v * (3 - 2 * v)


def _type(d, x, y, text, size, width, color, stroke=0):
    text = " ".join(text.split())
    face = _face(max(1, round(size)))
    if face.getlength(text) > width:
        face = _face(max(1, math.floor(face.size * width / face.getlength(text))))
    l, t, r, b = face.getbbox(text)
    d.text(
        (round(x - (l + r) / 2), round(y - (b + t) / 2)),
        text,
        fill=color,
        font=face,
        stroke_width=round(stroke),
        stroke_fill=INK,
    )


def _lines(text, maxlen=22):
    words = text.split()
    if len(text) <= maxlen or len(words) < 2:
        return [text]
    k = min(
        range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:])))
    )
    return [" ".join(words[:k]), " ".join(words[k:])]


def _badge(im, s, x, y, size, color, t, tilt=0, fg=INK):
    if not s:
        return
    size = max(
        1, round(size * (0.85 + 0.15 * _smooth(t / 0.09) + 0.04 * math.sin(min(math.pi, t * 24))))
    )
    w = min(round(im.width * 0.86), round(_face(size).getlength(s) + size * 0.95))
    h = round(size * 1.37)
    panel = Image.new("RGBA", (w + 8, h + 8))
    d = ImageDraw.Draw(panel)
    d.rounded_rectangle((5, 5, w + 5, h + 5), radius=h // 7, fill=INK)
    d.rounded_rectangle((0, 0, w, h), radius=h // 7, fill=color, outline=INK, width=max(1, h // 30))
    _type(d, w / 2, h / 2, s, size, w * 0.88, fg)
    if tilt:
        panel = panel.rotate(tilt, expand=True, resample=Image.Resampling.BICUBIC)
    im.paste(panel, (round(x - panel.width / 2), round(y - panel.height / 2)), panel)


@lru_cache(6)
def _cardbg(w, h):
    im = Image.new("RGB", (w, h), "#721a19")
    d = ImageDraw.Draw(im)
    x, y = w / 2, h / 2
    for j in range(28):
        points = [(x, y)]
        for a in (j, j + 0.56):
            angle = a * math.pi / 14
            points.append((x + (w + h) * math.cos(angle), y + (w + h) * math.sin(angle)))
        d.polygon(points, fill="#9d2a15")
    u = min(w, h)
    inset = round(0.035 * u)
    d.rectangle((inset, inset, w - inset, h - inset), outline="#ffb646", width=max(1, inset // 10))
    for i in range(21):
        for px, py in [
            (inset + i * (w - 2 * inset) / 20, inset),
            (inset + i * (w - 2 * inset) / 20, h - inset),
            (inset, inset + i * (h - 2 * inset) / 20),
            (w - inset, inset + i * (h - 2 * inset) / 20),
        ]:
            r = u * 0.005
            d.ellipse((px - r, py - r, px + r, py + r), fill="#fff6cf")
    return im


def _card(im, text, t, color):
    w, h = im.size
    im.paste(_cardbg(w, h))
    d = ImageDraw.Draw(im)
    u = min(w, h)
    lines = _lines(text.upper(), 12)
    for i, line in enumerate(lines):
        y = h * 0.465 + (i - (len(lines) - 1) / 2) * u * 0.167 + u * 0.04 * (1 - _smooth(t / 0.14))
        size = u * (0.22 if len(lines) == 1 else 0.177)
        _type(d, w / 2, y + u * 0.009, line, size, w * 0.83, INK, u * 0.009)
        _type(d, w / 2, y, line, size, w * 0.83, color if i == 0 else PALETTE["paper"], u * 0.005)


# These replace the picture but leave the original audio and any caption lane intact.
INSERTS = frozenset({"interval", "vote", "recording", "deadline", "evidence"})


def _pill(im, width, y):
    """Draw a compact readout over footage. Coordinates stay within the picture on tall cuts."""
    u = min(im.size)
    x, y = im.width / 2, im.height * y
    r, half = 0.055 * u, width * u / 2
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((x - half, y - r, x + half, y + r), r, fill=INK)
    return d, x, y, u


def _stopwatch(im, text, age, reveal):
    d, x, y, u = _pill(im, 0.69, 0.12)
    done = age >= reveal
    elapsed = min(age, reveal)
    color = PALETTE["red" if done else "mint"]
    cx, r = x - 0.275 * u, 0.025 * u
    weight = max(1, round(u * 0.004))
    d.ellipse((cx - r, y - r, cx + r, y + r), outline=color, width=weight)
    angle = math.tau * (elapsed - 0.25)
    d.line(
        (cx, y, cx + 0.8 * r * math.cos(angle), y + 0.8 * r * math.sin(angle)),
        fill=color,
        width=weight,
    )
    _type(
        d, x - 0.10 * u, y, "CANCELLED" if done else text or "FREE TIME", 0.052 * u, 0.21 * u, color
    )
    minutes, rest = divmod(round(elapsed * 100), 6000)
    _type(
        d,
        x + 0.172 * u,
        y,
        f"{minutes:02}:{rest // 100:02}.{rest % 100:02}",
        u * 0.055,
        u * 0.25,
        PALETTE["paper"],
    )


def _speedometer(im, units, maximum, progress):
    d, x, y, u = _pill(im, 0.46, 0.615)
    cx, cy, r = x - 0.15 * u, y + 0.008 * u, 0.037 * u
    width = max(1, round(u * 0.005))
    for start, stop, color in [(150, 288, "mint"), (293, 348, "gold"), (353, 390, "red")]:
        d.arc((cx - r, cy - r, cx + r, cy + r), start, stop, fill=PALETTE[color], width=width)
    phase = math.radians(150 + 240 * progress)
    d.line(
        (cx, cy, cx + r * 0.83 * math.cos(phase), cy + r * 0.83 * math.sin(phase)),
        fill=PALETTE["paper"],
        width=width,
    )
    c = "mint" if progress < 0.6 else "gold" if progress < 0.85 else "red"
    _type(
        d,
        x + 0.04 * u,
        y,
        f"{round(progress * maximum):,} {units or 'mph'}",
        0.064 * u,
        0.25 * u,
        PALETTE[c],
    )


def _tally(im, text, count, age, color):
    d, x, y, u = _pill(im, 0.57, 0.615)
    text = text or "REPEAT"
    cx = x - 0.068 * u
    size = round(0.054 * u)
    _type(d, cx, y, text, size, 0.33 * u, color)
    width = min(_face(size).getlength(text), u * 0.33) + u * 0.021
    left = cx - width / 2
    d.line(
        (left, y + 0.005 * u, left + _smooth(age / 0.12) * width, y - 0.005 * u),
        fill=PALETTE["red"],
        width=max(1, round(0.006 * u)),
    )
    size = 0.057 * u * (1 + 0.26 * (1 - _smooth(age / 0.13)))
    _type(d, x + 0.169 * u, y, f"{count}×", size, 0.14 * u, PALETTE["paper"])


def _vote(im, text, age, reveal, response):
    question, first, second = (part.strip() for part in (text or "BREAK? | YES | NO").split("|"))
    d = ImageDraw.Draw(im)
    w, h = im.size
    u = min(w, h)
    # The majority initially appears unanimous. Keep the second choice visible
    # after the lone dissent so the revision is easy to read at a glance.
    majority = response if response is not None else reveal * 0.45
    reported, dissent = age + 1e-8 >= majority, age >= reveal
    answers = [
        (first, "1" if dissent else "0"),
        (second, "ALL BUT ONE" if dissent else "EVERYONE" if reported else "0"),
    ]
    rows = _lines(question.upper(), 20)
    for i, row in enumerate(rows):
        _type(
            d, w / 2, h * 0.24 + (i - (len(rows) - 1) / 2) * 0.122 * u, row, u * 0.137, 0.8 * w, INK
        )
    for i, (choice, count) in enumerate(answers):
        selected = reported and i == (0 if dissent else 1)
        fill = PALETTE["red" if i else "gold"] if selected else "#e0dcd1"
        cy = (0.54 + 0.23 * i) * h
        d.rounded_rectangle(
            (0.1 * w, cy - 0.096 * h, 0.9 * w, cy + 0.096 * h), radius=0.022 * u, fill=fill
        )
        _type(d, w * 0.30, cy, choice, u * 0.086, w * 0.34, INK)
        _type(d, w * 0.70, cy, count, u * 0.086, w * 0.34, INK)


def _deadline(im, text, age, reveal):
    d = ImageDraw.Draw(im)
    w, h = im.size
    u = min(w, h)
    submitted = age >= reveal
    _type(d, w / 2, h * 0.182, text or "ASSIGNMENT DUE", 0.086 * u, 0.82 * w, INK)
    d.line((0.09 * w, h * 0.29, 0.91 * w, h * 0.29), fill=INK, width=max(1, round(0.004 * u)))
    remaining = max(0, math.ceil(reveal - age - 1e-8))
    seconds = 24 * 3600 - 1 - remaining
    clock = f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
    _type(d, w / 2, h * 0.49, clock, 0.29 * u, 0.825 * w, PALETTE["red"] if submitted else INK)
    _badge(
        im,
        "SUBMITTED" if submitted else "SUBMIT",
        w / 2,
        h * 0.812,
        0.109 * u,
        PALETTE["mint" if submitted else "gold"],
        age - reveal if submitted else age,
        4 if submitted else 0,
    )


def _recording(im, text, age, v, bars):
    """A simulated transport with a real foreground level trace and linear playhead."""
    d = ImageDraw.Draw(im)
    w, h = im.size
    u = min(w, h)
    replay = v.kind == "evidence"
    reveal = v.reveal_at
    if replay:
        _badge(im, "INSTANT REPLAY", w / 2, 0.205 * h, 0.10 * u, PALETTE["red"], age, -4)
    else:
        _type(
            d, w * 0.54, h * 0.21, text or "STILL RECORDING", 0.105 * u, w * 0.67, PALETTE["paper"]
        )
        x, y, r = w * 0.14, h * 0.21, 0.028 * u
        d.ellipse(
            (x - r, y - r, x + r, y + r), fill=PALETTE["red"] if age % 1 < 0.75 else "#773b36"
        )
    for i, level in enumerate(bars):
        pos = (i + 0.5) / len(bars)
        x = w * (0.10 + 0.8 * pos)
        height = h * (0.006 + 0.148 * level)
        ink = PALETTE["gold" if replay else "mint"] if pos <= age / v.duration else "#675f70"
        d.line((x, h / 2 - height, x, h / 2 + height), fill=ink, width=max(1, round(0.005 * w)))
    if replay:
        _type(d, w / 2, 0.811 * h, text or "LISTEN AGAIN", 0.105 * u, w * 0.78, PALETTE["paper"])
    elif age < reveal:
        for i, action in enumerate(("DELETE", "EXPORT")):
            _badge(
                im,
                action,
                w * (0.3 + 0.4 * i),
                0.816 * h,
                0.079 * u,
                PALETTE["gold" if i else "paper"],
                age,
            )
        progress = _smooth(age / reveal)
        x, y = w * (0.47 + 0.26 * progress), h * (0.6 + 0.23 * progress)
        r = 0.075 * u
        d.polygon(
            [(x, y), (x + r, y + 0.48 * r), (x + 0.56 * r, y + 0.56 * r), (x + 0.42 * r, y + r)],
            fill="white",
            outline=INK,
            width=max(1, round(0.004 * u)),
        )
    else:
        _badge(im, "EXPORTED", w / 2, 0.745 * h, 0.156 * u, PALETTE["gold"], age - reveal, 6)


def context_graphic(im: Image.Image, v: Overlay, age: float, caption: bool, bars=None):
    """Each frame is a pure function of time, including a seek into the punchline."""
    reveal = v.reveal_at
    age = max(0.0, age)
    if abs(age - reveal) < 1e-8:
        age = reveal
    progress = _smooth(age / reveal) if reveal else 1
    text = " ".join(v.text.split())
    if v.kind == "stopwatch":
        _stopwatch(im, text, age, reveal)
    elif v.kind == "speedometer":
        _speedometer(im, text, v.value or 1000, progress)
    elif v.kind == "tally":
        _tally(im, text, v.value or 1, age, PALETTE[v.color])
    elif v.kind in INSERTS:
        w, h = im.size
        if caption:
            h = round(0.735 * h)
            im.paste(INK, (0, h, w, im.height))
        panel = Image.new(
            "RGB", (w, h), PALETTE["paper"] if v.kind in {"deadline", "vote"} else INK
        )
        if v.kind == "interval":
            _card(panel, text or "INTERVAL", age, PALETTE[v.color])
            if age >= reveal:
                u = min(w, h)
                ImageDraw.Draw(panel).line(
                    (w * 0.12, h * 0.565, w * 0.88, h * 0.37),
                    fill=PALETTE["red"],
                    width=max(1, round(u * 0.028)),
                )
                _badge(
                    panel,
                    "CANCELLED",
                    w / 2,
                    h * 0.685,
                    u * 0.146,
                    PALETTE["red"],
                    age - reveal,
                    -6,
                )
        elif v.kind == "vote":
            _vote(panel, text, age, reveal, v.response)
        elif v.kind == "deadline":
            _deadline(panel, text, age, reveal)
        else:
            _recording(panel, text, age, v, bars if bars is not None else [0.0] * 84)
        im.paste(panel)
