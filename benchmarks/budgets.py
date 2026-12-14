"""Exercise the planner against integer source-frame IDs, without decoding or rendering."""

import argparse
from math import ceil, isclose
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import NamedTuple
from unittest.mock import patch

from jolt import engine
from jolt.planner import Range, Request, plan

FPS = 30
SIZE = 60 * FPS
# One unused ID between sources prevents a cut across files from looking continuous.
STRIDE = SIZE + 1
FILES = ("first.mp4", "second.mp4", "third.mp4")
FAMILIES = (
    "Separated, equal length",
    "Separated, mixed lengths",
    "Touching",
    "Overlapping",
    "Edges",
    "Multi-file",
)
BUDGETS = ("Minimum", "One spare frame", "Half the context", "Full context")


def layout(rng, family):
    """Generate source-frame intervals. Every mark can stand alone as a valid clip."""
    n = rng.randint(3, 8)
    widths = [rng.randint(24, 120) for _ in range(n)]
    if family == "Separated, equal length":
        widths = [widths[0]] * n
    starts = [(2 * i + 1) * SIZE // (2 * n) - w // 2 for i, w in enumerate(widths)]
    if family == "Touching":
        starts[0] = rng.randint(45, SIZE - sum(widths) - 30)
        for i in range(1, n):
            starts[i] = starts[i - 1] + widths[i - 1]
    elif family == "Overlapping":
        for i in range(1, n, 2):
            starts[i] = starts[i - 1] + rng.randrange(widths[i - 1])
    elif family == "Edges":
        starts[0], starts[-1] = 0, SIZE - widths[-1]
    elif family == "Multi-file":
        # Identical timestamps in separate recordings must remain distinct.
        for i in range(n):
            starts[i] = starts[i // 3 * 3] + (i % 3) * STRIDE
    return [range(s, s + w) for s, w in zip(starts, widths, strict=True)]


def frame(seconds):
    count = round(seconds * FPS)
    if not isclose(seconds * FPS, count, rel_tol=0, abs_tol=1e-6):
        raise AssertionError(f"Off-grid timestamp {seconds}")
    return count


def oracle(lines, before=0, after=0):
    """The union of exact frame IDs, independent of the planner's merge and allocation."""
    ids = set()
    for line in lines:
        base = line.start // STRIDE * STRIDE
        assert base <= line.start < line.stop <= base + SIZE
        ids.update(range(max(base, line.start - before), min(base + SIZE, line.stop + after)))
    return ids


def fixed(lines, budget):
    """One centered window per mark. Remainder frames go to the first windows."""
    width, spare = divmod(budget, len(lines))
    ids = []
    for i, line in enumerate(lines):
        length = width + (i < spare)
        assert 3 <= length <= SIZE
        base = line.start // STRIDE * STRIDE
        left = (line.start + line.stop - length) // 2
        start = max(base, min(left, base + SIZE - length))
        ids.extend(range(start, start + length))
    return ids


def planned(root, lines, budget, feasible=True):
    ranges = []
    for line in lines:
        source, first = divmod(line.start, STRIDE)
        ranges.append(Range(file=FILES[source], start=first / FPS, end=(first + len(line)) / FPS))
    request = Request(
        ranges=ranges, target_seconds=budget / FPS, setup=1.5, reaction=1, sounds=False
    )
    if not feasible:
        try:
            plan(root, request)
        except ValueError as exc:
            if f"needs at least {budget + 1} frames " not in str(exc):
                raise
            return
        raise AssertionError("Accepted an impossible budget")
    result = plan(root, request)
    ids = []
    for clip in result["edit"]["clips"]:
        base = FILES.index(clip["file"]) * STRIDE
        start, length = frame(clip["start"]), frame(clip["duration"])
        assert 0 <= start and length >= 3 and start + length <= SIZE
        ids.extend(range(base + start, base + start + length))
    assert frame(result["duration"]) == len(ids) == budget
    assert result["slack_seconds"] == 0
    assert sorted(a["range_index"] for a in result["anchors"]) == list(range(len(lines)))
    for a in result["anchors"]:
        line = lines[a["range_index"]]
        assert a["file"] == FILES[line.start // STRIDE]
        assert ids[frame(a["start"]) : frame(a["end"])] == list(line)
    return ids


class Score(NamedTuple):
    family: str
    budget: str
    method: str
    frames: int
    marks: int
    intact: int
    lost: int
    repeats: int


def score(family, budget, method, ids, lines, required):
    # Count a complete mark even when it crosses a cut or appears in another window.
    seen = set(ids)
    intact = 0
    for line in lines:
        expected = list(line)
        if any(
            ids[i : i + len(line)] == expected for i, key in enumerate(ids) if key == line.start
        ):
            intact += 1
    return Score(
        family,
        budget,
        method,
        len(ids),
        len(lines),
        intact,
        len(required - seen),
        len(ids) - len(seen),
    )


def trial(root, family, lines):
    required = oracle(lines)
    expanded = oracle(lines, before=45, after=30)
    low, high = len(required), len(expanded)
    planned(root, lines, low - 1, feasible=False)
    rows = []
    for label, budget in zip(BUDGETS, (low, low + 1, (low + high) // 2, high), strict=True):
        jolt = planned(root, lines, budget)
        baseline = fixed(lines, budget)
        assert len(jolt) == len(baseline) == budget
        assert set(jolt) <= expanded
        measured = score(family, label, "Jolt", jolt, lines, required)
        assert measured.intact == len(lines) and measured.lost == measured.repeats == 0
        rows.append(measured)
        rows.append(score(family, label, "Fixed", baseline, lines, required))
    return rows


def run(root, seed, rounds):
    if not __debug__:
        raise RuntimeError("Run without -O so the frame checks are active")
    for file in FILES:
        (root / file).touch()
    info = {"duration": SIZE / FPS, "width": 320, "has_audio": False}
    rng = Random(seed)
    rows = []
    with patch.object(engine, "probe", new=lambda *_: info):
        for turn in range(rounds):
            for family in FAMILIES:
                lines = sorted(layout(rng, family), key=lambda x: x.start)
                mixed = lines.copy()
                while mixed == lines:
                    rng.shuffle(mixed)
                for order in (lines, mixed):
                    try:
                        rows.extend(trial(root, family, order))
                    except Exception as exc:
                        raise AssertionError(
                            f"seed={seed} round={turn + 1} family={family} lines={order}"
                        ) from exc
    return rows


def percentiles(values):
    ordered = sorted(values)
    return " / ".join(str(ordered[ceil(len(values) * q / 100) - 1]) for q in (50, 95, 99, 100))


def report(rows, seed, rounds):
    total = len(rows) // 2
    layouts = rounds * len(FAMILIES)
    print(f"""# Can a cut keep every marked frame within a hard time limit?

This **planning benchmark** checks which source frames the edit list keeps. The [six-case counter test](README.md) checks encoded MP4 frames separately.

## Results

The [script](budgets.py) generated {layouts:,} layouts, each in two orders at four feasible budgets. Both methods used exactly the assigned duration in all {total:,} paired comparisons. Jolt also rejected {2 * layouts:,} requests one frame below the minimum and reported the correct minimum every time.

| Method | Intact marks | Cuts with every mark intact | Output frames | Missing marked frames | Repeated frames |
| --- | ---: | ---: | ---: | ---: | ---: |""")
    for method in ("Jolt", "Fixed"):
        sample = [r for r in rows if r.method == method]
        intact = sum(r.intact for r in sample)
        marks = sum(r.marks for r in sample)
        print(
            f"| {method} | {intact:,} / {marks:,} ({intact / marks:.1%}) "
            f"| {sum(r.intact == r.marks for r in sample):,} / {total:,} "
            f"| {sum(r.frames for r in sample):,} | {sum(r.lost for r in sample):,} "
            f"| {sum(r.repeats for r in sample):,} |"
        )
    print("""
## Distribution per cut

Each cell with four values gives the median, 95th percentile, 99th percentile and maximum in frames, using nearest ranks. At 30 fps, 30 frames equal one second. Jolt had zero missing and repeated frames in every group.

| Group | Fixed cuts with every mark intact | Fixed missing frames | Fixed repeated frames |
| --- | ---: | ---: | ---: |""")
    for group in ("All", *FAMILIES, *BUDGETS):
        subset = [r for r in rows if r.method == "Fixed" and group in ("All", r.family, r.budget)]
        print(
            f"| {group} | {sum(r.intact == r.marks for r in subset):,} / {len(subset):,} "
            f"| {percentiles([r.lost for r in subset])} "
            f"| {percentiles([r.repeats for r in subset])} |"
        )
    print(f"""
Layout rows and budget rows group the same comparisons in two ways. The eight paired observations per layout share the same marks, so they are statistically dependent.

## Reproduce

From the repository root, run the full benchmark with seed `{seed}` and {rounds} rounds. For a quick check use `--rounds 2`. The script prints this Markdown report and stops on any failed check.

```sh
uv run --frozen python benchmarks/budgets.py --seed {seed} --rounds {rounds}
```

## Inputs and checks

- Each round draws one layout per family. Each layout has 3–8 marked ranges of 24–120 whole frames on synthetic 60-second sources. The cases cover equal and variable lengths, touching ranges, overlapping pairs, both file edges and matching timestamps on different files. Each runs in source order and in a shuffled order.
- Every source frame has a unique integer ID. The minimum is the number of distinct marked IDs. Each range already exceeds the three-frame clip minimum, so concatenating the disjoint runs achieves that lower bound. Full context expands each mark by up to 45 frames before and 30 after, clips at file boundaries and counts the union. The two intermediate budgets add one frame or half the available context, rounded down.
- Fixed divides the same budget evenly across marks in request order, giving any leftover frames to the earliest windows. Each window centers on its mark and shifts inward at a file boundary. Jolt can merge marks and move spare frames between shots. Both receive the same ordered marks and frame budget.
- A mark is intact if its entire sequence occurs consecutively anywhere in the output, even across cuts. Missing frames are distinct marked IDs absent from the whole cut. Repeats count every use of any source ID after its first, including optional footage. Intentional replays are disabled here and [tested separately](../tests/test_replay.py).
- The check reconstructs IDs directly from the planned clip starts and durations. It verifies clip bounds, exact output length and each marked sequence at its reported timeline anchor. The one-frame-short requests test rejection only and are excluded from paired results.

The planner receives synthetic metadata for silent clips and runs with sound effects disabled. This comparison measures frame allocation against equal windows. It cannot establish highlight quality, speech detection, audio timing, rendering accuracy or speed.""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--rounds", type=int, default=200)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    with TemporaryDirectory() as folder:
        report(run(Path(folder), args.seed, args.rounds), args.seed, args.rounds)
