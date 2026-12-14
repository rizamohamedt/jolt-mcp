"""Reproduce the sound-on demo in an empty temporary directory, entirely offline."""

import argparse
import shutil
import tempfile
from pathlib import Path

from demo import first_shot, render, second_shot
from jolt import engine
from jolt.audit import Span
from jolt.model import Edit
from jolt.planner import Request, plan
from jolt.repair import repair


def showcase(folder):
    render(first_shot, folder / "ring.mp4")
    render(second_shot, folder / "jump.mp4")
    # The poll covers the picture. Give it its own timeline without subtitle cues.
    shutil.copyfile(folder / "ring.mp4", folder / "vote.mp4")
    for stem, text in [("ring", "I'm up. I'm up!"), ("jump", "The alarm has other plans.")]:
        (folder / f"{stem}.srt").write_text(
            f"1\n00:00:00,000 --> 00:00:02,980\n{text}\n", encoding="utf-8"
        )

    request = Request.model_validate_json(Path(__file__).with_suffix(".json").read_bytes())
    draft = plan(folder, request)
    edit = draft["edit"]
    cues = [
        ("keys", 0.05),
        ("pop", 0.53),
        ("coin", 1.6),
        ("clock", 2.55),
        ("whoosh", 5.12),
        ("slam", 6.83),
        ("chimes", 7.07),
        ("rewind", 8.32),
        ("bonk", 9.23),
        ("seeti", 9.81),
    ]
    edit["cues"].extend({"at": at, "sound": name, "gain_db": -13} for name, at in cues)
    mix = repair(folder, Edit.model_validate(edit), [Span(**a) for a in draft["anchors"]])
    result = engine.render(folder, Edit.model_validate(mix["edit"]))
    return folder / result["output"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("demo/showcase.mp4"))
    dest = parser.parse_args().output
    if dest.suffix.lower() != ".mp4" or dest.exists() or dest.is_symlink():
        parser.error("Choose a new .mp4 filename")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = showcase(Path(tmp))
        with source.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    print(dest)


if __name__ == "__main__":
    main()
