"""Score dialogue leads against hand-labelled, synthetic subtitle groups."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from jolt.captions import _stamp
from jolt.dialogue import analyze


class Scene(NamedTuple):
    name: str
    takes: tuple[str, ...]  # Each string is one track. Vertical bars split its cues.
    gold: tuple[str, ...] = ()  # Group type, then the ordered cue IDs.
    phrases: tuple[str, ...] = ()


SCENES = (
    Scene(
        "gate",
        ("The gate is open|You can go now", "Blue tickets", "Wait, my bag!"),
        ("interruption A2 C1",),
    ),
    Scene("meeting", ("Ek sawaal aur hai", "Meeting khatm, chalo ghar"), ("interruption B1 A1",)),
    Scene("bakery", ("I promise this loaf will rise", "The oven broke"), ("reversal A1 B1",)),
    Scene(
        "motor",
        ("Battery full|Pakka chalegi", "Horn baj raha hai|Engine nhi chala"),
        ("reversal A2 B2",),
    ),
    Scene(
        "open mic", ("Please bleep that out", "The microphone was still live"), ("hot_mic A1 B1",)
    ),
    Scene(
        "outtake", ("Yeh hissa kaat dena", "Camera two|Recording chal rahi hai"), ("hot_mic A1 B2",)
    ),
    Scene(
        "misdirection",
        ("This drone is easy to fly", "Wrong receipt", "It crashed"),
        ("reversal A1 C1",),
    ),
    Scene("understatement", ("Smooth landing ahead", "We landed in a tree"), ("reversal A1 B1",)),
    Scene(
        "carpool", ("Raise your hand for a lift|Nobody then|Count me in",), ("dissent A1 A2 A3",)
    ),
    Scene(
        "snacks",
        ("Kisko chai chahiye|Mujhey toh chai chahiye|Kisi ko nahi",),
        ("dissent A1 A3 A2",),
    ),
    Scene(
        "motto",
        ("Pack light|Three suitcases", "I said pack light", "Pack light again"),
        ("repetition A1 B1 C1",),
    ),
    Scene("echo", ("Bilkul, bilkul, bilkul",), ("repetition A1",)),
    Scene(
        "nickname",
        ("Ask Rocket", "Everyone is here|Rocket arrived"),
        ("inside_joke A1 B2",),
        ("rocket",),
    ),
    Scene("answer", ("Kaise aaye?|Ji, cycle se|[hansi]",), ("exchange A1 A2", "reaction A2 A3")),
    Scene(
        "running late",
        ("Due by sunrise|I type at two hundred miles per hour",),
        ("metaphor A1", "metaphor A2"),
    ),
    Scene(
        "racing",
        ("Dimaag 250 km/h pe hai|Aakhri minute mein bheja",),
        ("metaphor A1", "metaphor A2"),
    ),
    # Controls include near matches that a keyword-only detector could confuse.
    Scene("negated vote", ("Who wants coffee|No one|Mujhe nahi chahiye",)),
    Scene("separate subjects", ("You can go green with solar power", "Wait times are longer")),
    Scene("off duty", ("Off the record please", "The mic was never on")),
    Scene("single mention", ("Call Rocket", "Call the taxi"), phrases=("rocket",)),
    Scene("units", ("My library is a thousand miles from here", "Night shift")),
    Scene("unrelated failure", ("This umbrella is fine", "Two years ago the printer failed")),
)


def evaluate(root: Path, scene: Scene) -> dict:
    cues = {}
    files = []
    for k, take in enumerate(scene.takes):
        letter = chr(ord("A") + k)
        video = root / f"{letter}.mp4"
        video.touch()  # Path placeholder for Jolt. No decoder or media content.
        files.append(video.name)
        blocks = []
        for i, line in enumerate(take.split("|")):
            start = 2 * i
            cues[video.name, start, start + 1] = f"{letter}{i + 1}"
            blocks.append(
                f"{i + 1}\n{_stamp(1000 * start)} --> {_stamp(1000 * (start + 1))}\n{line}\n"
            )
        video.with_suffix(".srt").write_text("\n".join(blocks), encoding="utf-8")
    result = analyze(root, files, phrases=list(scene.phrases))
    if result["missing"] or result["skipped"] or result["cues"] != len(cues):
        raise ValueError(f"Incomplete fixture for {scene.name}")
    found = []
    for group in result["groups"]:
        ids = [cues[m["file"], m["start"], m["end"]] for m in group["moments"]]
        found.append(" ".join([group["kind"], *ids]))
    return {"scene": scene.name, "expected": list(scene.gold), "returned": found}


def score(rows):
    hits = returned = expected = 0
    for row in rows:
        truth, found = Counter(row["expected"]), Counter(row["returned"])
        hits += (truth & found).total()
        returned += found.total()
        expected += truth.total()
    return {
        "hits": hits,
        "returned": returned,
        "expected": expected,
        "precision": hits / returned if returned else None,
        "recall": hits / expected if expected else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        rows = [evaluate(Path(tmp), scene) for scene in SCENES]
    totals = score(rows)
    if args.json:
        print(json.dumps({"totals": totals, "trials": rows}, indent=2))
    else:
        for row in rows:
            gold, actual = map(Counter, [row["expected"], row["returned"]])
            if gold != actual:
                print(
                    row["scene"],
                    "missed",
                    list((gold - actual).elements()),
                    "extra",
                    list((actual - gold).elements()),
                )
        print("{hits} hits, {returned} suggestions, {expected} labelled groups".format(**totals))
        for metric in ("precision", "recall"):
            value = totals[metric]
            print(metric.capitalize(), f"{value:.1%}" if value is not None else "undefined")
