"""Make an offline comedy cut from three synthetic, voiced recordings.

uv run --frozen --with espeakng-loader==0.2.4 python examples/contextual.py
"""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import voice

from demo import first_shot, render, second_shot
from jolt import engine
from jolt.audit import Span
from jolt.captions import _stamp
from jolt.model import Edit
from jolt.repair import repair
from jolt.story import Story, plan_story

# Each take has a separate clock. Leave a little silence after each phrase.
TAKES = [
    ("sleep", "blue", 3, [(1.15, 2.95, "We are done. Back to bed!")]),
    ("bell", "gold", 3, [(0.34, 1.05, "Wait!"), (1.32, 2.65, "I get paid by the ring.")]),
    (
        "vote",
        "blue",
        6,
        [
            (0.20, 1.75, "Who wants another alarm?"),
            (2.10, 2.95, "Nobody."),
            (3.23, 5.40, "I do. Just five more minutes."),
        ],
    ),
]


def recordings(root):
    render(first_shot, root / "gold.mp4")
    render(second_shot, root / "blue.mp4")
    folder = root / "takes"
    folder.mkdir()
    lines = []
    offset = 0
    for name, _, seconds, cues in TAKES:
        blocks = []
        for i, (start, end, text) in enumerate(cues, 1):
            lines.append((offset + start, text))
            a, b = _stamp(round(start * 1000)), _stamp(round(end * 1000))
            blocks.append(f"{i}\n{a} --> {b}\n{text}\n")
        (folder / f"{name}.srt").write_text("\n".join(blocks), encoding="utf-8")
        offset += seconds
    voice(root / "speech.wav", lines=lines, seconds=offset)
    offset = 0
    for name, plate, seconds, _ in TAKES:
        engine._run(
            "ffmpeg",
            [
                "-stream_loop",
                "-1",
                "-i",
                str(root / f"{plate}.mp4"),
                "-ss",
                str(offset),
                "-i",
                str(root / "speech.wav"),
                "-t",
                str(seconds),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                str(folder / f"{name}.mp4"),
            ],
        )
        offset += seconds


def contextual(root):
    recordings(root)
    # First discover linked lines across files, then direct the reviewed groups.
    auto = plan_story(root, Story(selection={"folder": "takes"}))
    groups = {g["kind"]: g for g in auto["story"]["groups"]}
    opening, poll = groups["interruption"], groups["dissent"]
    opening["title"] = "SLEEP"
    poll["title"] = "ANOTHER ALARM? | YES | NO"
    story = Story(
        groups=[opening, poll],
        finish={"framing": "fit", "punch": False},
        target_seconds=20,
        callback={
            "group": 0,
            "zoom": 1.05,
            "continuation": [
                {"file": "takes/bell.mp4", "start": 1.32, "end": 2.65, "beat": "payoff"}
            ],
        },
        # Indices refer to the ordered protected lines, starting at zero.
        outro=[
            {"range_index": 4, "stutter": True, "text": "I"},
            {"range_index": 4, "text": "I DO"},
            {"range_index": 3, "repeat": 2, "text": "NOBODY"},
            {"range_index": 1, "dry": True},
        ],
    )
    draft = plan_story(root, story)
    for group in draft["timeline"]:
        print(f"{group['at']:.2f} s  {group['kind']}")
    print(f"{draft['duration']:.2f} s  total")
    mixed = repair(root, Edit.model_validate(draft["edit"]), [Span(**a) for a in draft["anchors"]])
    return root / engine.render(root, Edit.model_validate(mixed["edit"]))["output"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("demo/contextual.mp4"))
    dest = parser.parse_args().output
    if dest.suffix.lower() != ".mp4" or dest.exists() or dest.is_symlink():
        parser.error("Choose a new .mp4 filename")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with (
        TemporaryDirectory() as tmp,
        contextual(Path(tmp).resolve()).open("rb") as src,
        dest.open("xb") as dst,
    ):
        shutil.copyfileobj(src, dst)
    print(dest)
