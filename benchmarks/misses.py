"""Diagnose v2 film misses or inspect the ranks of missed v3 lecture starts."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import ava


def assignment(truth, picks, tolerance=500):
    """Maximize hits, then minimize timing error and total rank."""
    choices = [[None, *[i for i, p in enumerate(picks) if abs(p - t) <= tolerance]] for t in truth]
    feasible = (a for a in product(*choices) if len(set(a) - {None}) == len(a) - a.count(None))
    return min(
        feasible,
        key=lambda a: (
            a.count(None),
            sum(abs(t - picks[i]) for t, i in zip(truth, a, strict=True) if i is not None),
            sum(i for i in a if i is not None),
        ),
    )


def intervals(data):
    """Join contiguous speech, including transitions between noise classes."""
    result = defaultdict(list)
    for name, start, end, kind in csv.reader(data.splitlines()):
        if kind == "NO_SPEECH":
            continue
        a, b = round(float(start) * 1000), round(float(end) * 1000)
        runs = result[name]
        if runs and runs[-1][1] >= a:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    return result


def diagnose(rows, speech):
    counts = Counter()
    for row in rows:
        starts = row["truth_ms"]
        picks = row["picks_ms"]["jolt speech"]
        chosen = assignment(starts, picks)
        review = assignment(starts, row["review_ms"])
        runs = speech[Path(row["file"]).stem]
        offset = row["start_ms"]
        counts["hits_1000"] += len(starts) - assignment(starts, picks, 1000).count(None)
        for t, rank, extra in zip(starts, chosen, review, strict=True):
            index = next(j for j, (a, _) in enumerate(runs) if a == offset + t)
            short = index > 0 and offset + t - runs[index - 1][1] < 1000
            group = "short" if short else "other"
            counts[group] += 1
            if rank is not None:
                counts[group + "_hits"] += 1
            elif extra is None:
                counts["absent"] += 1
            else:
                counts["below_three"] += 1
                counts["fourth"] += int(extra == 3)
        for i, p in enumerate(picks):
            if i not in chosen:
                counts["false_picks"] += 1
                counts["inside_speech"] += int(any(a <= offset + p < b for a, b in runs))
    return counts


def lecture_misses(cache):
    """Replay only misses, verifying the original three before inspecting lower ranks."""
    import audible
    import footage
    import onsets

    data = json.loads(Path(__file__).with_name("audible.json").read_text())
    errors = []
    for row in data["test"]:
        truth = row["truth_ms"]
        picks = row["picks_ms"]["jolt speech"]
        chosen = assignment(truth, picks)
        if None not in chosen:
            continue
        path = audible.fetch(row, cache.resolve())
        selected, ranked = footage.speech_picks(path)
        if selected != picks or ranked[: len(selected)] != picks:
            raise ValueError(f"Could not reproduce the three picks for {path.name}")
        review = assignment(truth, ranked)
        for i, match in enumerate(chosen):
            if match is None:
                errors.append(
                    {
                        "file": row["file"],
                        "start_ms": row["start_ms"],
                        "clip_sha256": onsets._checksum(path),
                        "missed_ms": truth[i],
                        "rank": review[i] + 1 if review[i] is not None else None,
                        "ranked_ms": ranked,
                    }
                )
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--audible", action="store_true", help="audit v3 on the new lectures")
    args = parser.parse_args()
    if args.audible:
        print(json.dumps(lecture_misses(args.cache), indent=2))
        raise SystemExit
    args.cache.mkdir(exist_ok=True, parents=True)
    data = ava.annotation(args.cache, ava.LABELS)
    archive = json.loads(Path(__file__).with_name("fresh.json").read_text())
    print(json.dumps(diagnose(archive["test"], intervals(data)), indent=2))
