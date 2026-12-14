"""Measure the cost and effectiveness of cue-only mix repair on synthetic voiced tones."""

import argparse
import json
import math
import platform
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy

from jolt.audit import Span
from jolt.model import DURATIONS, RATE, Clip, Cue, Edit
from jolt.repair import repair

LEVELS = (-30, -18)
SMOKE = ("bonk", "bruh", "rimshot")


def foreground(root, seconds):
    """Repeat one deterministic second with vibrato, harmonics and syllabic dips."""
    t = np.arange(RATE) / RATE
    phase = 2 * np.pi * 135 * t + 0.65 * np.sin(2 * np.pi * 5 * t)
    carrier = np.sin(phase) + 0.48 * np.sin(2 * phase) + 0.35 * np.sin(6 * phase)
    signal = carrier * (0.12 + 0.88 * np.cos(4 * np.pi * t) ** 2)
    signal /= np.sqrt(np.mean(signal**2))
    with wave.open(str(root / "voice.wav"), "wb") as stream:
        stream.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        for level in LEVELS:
            pcm = np.rint(signal * 10 ** (level / 20) * 32767).astype("<i2")
            stereo = np.repeat(pcm, 2).tobytes()
            for _ in range(seconds):
                stream.writeframesraw(stereo)


def measure(root, sounds):
    # Align every cue to the same foreground phase. Leave at least half a
    # second between protected spans so the gain ramps cannot overlap.
    block = 2 + sum(math.ceil(DURATIONS[s] + 0.5) for s in sounds)
    duration = len(LEVELS) * block
    foreground(root, block)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "lavfi",
            "-i",
            f"color=black:s=160x160:r=1:d={duration}",
            "-c:v",
            "libx264",
            str(root / "plate.mp4"),
        ],
        check=True,
        timeout=60,
    )
    cues, spans = [], []
    for i, level in enumerate(LEVELS):
        start = i * block + 1
        for sound in sounds:
            cues.append(Cue(sound=sound, at=start, gain_db=-16, duck=True))
            spans.append(Span(start=start, end=start + DURATIONS[sound], label=f"{level} {sound}"))
            start += math.ceil(DURATIONS[sound] + 0.5)
    edit = Edit(
        output="unused.mp4",
        clips=[Clip(file="plate.mp4", duration=duration)],
        soundtrack="voice.wav",
        cues=cues,
    )
    result = repair(root, edit, spans)
    before, after = result["before"], result["after"]
    if result["inactive_indices"] or before["threshold_db"] != -12:
        raise RuntimeError("Expected active foreground in each trial and a -12 dB threshold")
    dips = {d["start"]: d["depth_db"] for d in result["edit"]["dips"]}
    rows = []
    for a, b in zip(before["regions"], after["regions"], strict=True):
        level, sound = a["label"].split()
        active = a["active_windows"]
        depth = dips.get(a["start"], 0)
        if active != b["active_windows"] or a["label"] != b["label"]:
            raise RuntimeError("Active foreground windows or cue pairing changed")
        if abs(a["max_ratio_db"] - b["max_ratio_db"] - depth) > 0.001:
            raise RuntimeError(f"Measured peak change differs from applied dip on {sound}")
        rows.append(
            {
                "level_dbfs": int(level),
                "sound": sound,
                "windows": a["windows"],
                "active": active,
                "over_before": round(a["fraction_above_threshold"] * active),
                "over_after": round(b["fraction_above_threshold"] * active),
                "peak_before_db": a["max_ratio_db"],
                "peak_after_db": b["max_ratio_db"],
                "depth_db": depth,
            }
        )
    if [i for i, r in enumerate(rows) if r["over_after"]] != result["unresolved_indices"]:
        raise RuntimeError("Reported unresolved spans disagree with window counts")
    return rows


def report(rows):
    print("| RMS (dBFS) | Pass | Over limit / active | Affected spans | Worst ratio |")
    print("| ---: | --- | ---: | ---: | ---: |")
    for level in (*LEVELS, "All"):
        group = [r for r in rows if level == "All" or r["level_dbfs"] == level]
        active = sum(r["active"] for r in group)
        for step in ("before", "after"):
            over = sum(r[f"over_{step}"] for r in group)
            affected = sum(r[f"over_{step}"] > 0 for r in group)
            peak = max(r[f"peak_{step}_db"] for r in group)
            print(
                f"| {level} | {step} | {over:,} / {active:,} ({over / active:.2%}) "
                f"| {affected}/{len(group)} | {peak:+.2f} dB |"
            )
    depths = [r["depth_db"] for r in rows if r["depth_db"]]
    print(f"Total windows {sum(r['windows'] for r in rows):,}, dips {len(depths)}")
    if depths:
        print(f"Median dip {np.median(depths):.2f} dB, deepest {max(depths):.1f} dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use three short effects per level")
    parser.add_argument("--json", action="store_true", help="Print measurements for every cue")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="jolt-mix-") as folder:
        rows = measure(Path(folder), SMOKE if args.smoke else sorted(DURATIONS))
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).split()[2],
    }
    if args.json:
        print(json.dumps({"versions": versions, "rows": rows}, indent=2, allow_nan=False))
    else:
        print(versions)
        report(rows)
    if any(r["over_after"] for r in rows):
        raise SystemExit("Mix repair left one or more conflicts")
