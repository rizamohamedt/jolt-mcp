"""Render and decode an equal-budget cut comparison using only synthetic media."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from jolt import engine
from jolt.model import FPS, Clip, Edit
from jolt.planner import Range, Request, plan

WIDTH, HEIGHT = 320, 180
SOURCE = "counter.mp4"
N_FRAMES = 24 * FPS
BITS = 10
STRIPE = WIDTH // BITS

# Each case specifies the budget in seconds and the source intervals in playback order.
CASES = [
    ("Even, spaced", 6, [(3, 4), (10, 11), (18, 19)]),
    ("Uneven, spaced", 9, [(2, 3), (7, 11), (19, 20)]),
    ("Even, adjacent", 5, [(6, 7), (7, 8), (8, 9)]),
    ("Uneven, adjacent pair", 6, [(3, 4), (4, 7), (17, 18)]),
    ("Overlap, reordered", 6, [(16, 17), (4, 6), (5, 7)]),
    ("Source boundaries", 6, [(0, 1), (9, 10), (21, 24)]),
]


def ffmpeg(*args, data=None):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-n", *args], input=data)


def make_counter(path: Path):
    """Give every source frame a distinct 10-bit ID using black and white bars."""
    bits = (np.arange(N_FRAMES)[:, None] >> np.arange(BITS)) & 1
    rows = np.repeat(bits.astype(np.uint8) * 255, STRIPE, axis=1)
    frames = np.broadcast_to(rows[:, None, :], (N_FRAMES, HEIGHT, WIDTH))
    ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        str(path),
        data=frames.tobytes(),
    )


def decode(path: Path) -> list[int]:
    """Read the middle of each stripe in presentation order, without duplicating frames."""
    raw = ffmpeg(
        "-i",
        str(path),
        "-an",
        "-vf",
        f"crop=iw:2:0:{HEIGHT // 2}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    )
    pixels = np.frombuffer(raw, np.uint8).reshape(-1, 2, WIDTH)[:, 0, STRIPE // 2 :: STRIPE]
    if np.any((pixels > 64) & (pixels < 192)):
        raise RuntimeError("Unclear frame ID")
    return ((pixels > 128) @ (1 << np.arange(BITS))).tolist()


def fixed(lines: list[range], budget: int) -> Edit:
    """Center one equally long window per mark. Shift it inward at file edges."""
    width, remainder = divmod(budget, len(lines))
    if remainder:
        raise ValueError("Fixed windows require an evenly divisible frame budget")
    clips = []
    for line in lines:
        start = max(0, min(N_FRAMES - width, (line.start + line.stop - width) // 2))
        clips.append(Clip(file=SOURCE, start=start / FPS, duration=width / FPS))
    return Edit(output="fixed.mp4", clips=clips)


def planned(root: Path, lines: list[range], budget: int) -> Edit:
    marks = [Range(file=SOURCE, start=r.start / FPS, end=r.stop / FPS) for r in lines]
    request = Request(ranges=marks, target_seconds=budget / FPS, sounds=False)
    return Edit.model_validate(plan(root, request)["edit"])


def metrics(lines: list[range], ids: list[int]):
    """Count missed and repeated source frames separately from line continuity."""
    marked = set().union(*lines)
    seen = set(ids)
    intact = 0
    for line in lines:
        seq = list(line)
        if any(frame == line.start and ids[i : i + len(seq)] == seq for i, frame in enumerate(ids)):
            intact += 1
    return (len(marked - seen), intact, len(ids) - len(seen))


def benchmark(root: Path):
    make_counter(root / SOURCE)
    if decode(root / SOURCE) != list(range(N_FRAMES)):
        raise RuntimeError("Synthetic counter did not round-trip")
    print(
        "| Case | Method | Used / budget (frames) | Length (s) | Lost (ms) | Intact | Repeated (ms) |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for index, (name, seconds, intervals) in enumerate(CASES):
        lines = [range(start * FPS, end * FPS) for start, end in intervals]
        budget = seconds * FPS
        for method, edit in (
            ("Fixed", fixed(lines, budget)),
            ("Jolt", planned(root, lines, budget)),
        ):
            edit.width, edit.height = WIDTH, HEIGHT
            edit.output = f"{index}-{method}.mp4"
            if edit.cues or edit.frames != budget:
                raise RuntimeError(f"Unmatched conditions for {name} ({method})")
            engine.render(root, edit)
            ids = decode(root / edit.output)
            if len(ids) != budget or max(ids) >= N_FRAMES:
                raise RuntimeError(f"Invalid render for {name} ({method})")
            lost, intact, repeated = metrics(lines, ids)
            print(
                f"| {name} | {method} | {len(ids)} / {budget} | {len(ids) / FPS:.2f} | "
                f"{lost * 1000 / FPS:.1f} | {intact}/{len(lines)} | {repeated * 1000 / FPS:.1f} |"
            )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        benchmark(Path(folder))
