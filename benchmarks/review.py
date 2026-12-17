"""Replay the optional review list separately from the three-pick comparison."""

import argparse
import json
from pathlib import Path


def matches(truth, picks, radius=500):
    """Maximum one-to-one match count on a line for a fixed tolerance.

    Discard a prediction that cannot reach the earliest remaining target, or a
    target the earliest prediction has already passed. Otherwise they can pair.
    Sorting permits uncrossing any two assignments without sacrificing a hit.
    """
    labels = iter(sorted(truth))
    target = next(labels, None)
    hits = 0
    for pick in sorted(picks):
        while target is not None and target < pick - radius:
            target = next(labels, None)
        if target is None:
            break
        if abs(pick - target) <= radius:
            hits += 1
            target = next(labels, None)
    return hits


def evaluate(rows, budget):
    total = hits = picks = complete = 0
    for row in rows:
        truth, review = row["truth_ms"], row["review_ms"]
        if review[:3] != row["picks_ms"]["jolt speech"] or len(review) > 9:
            raise ValueError("Review list must extend the primary picks by at most six")
        chosen = review[:budget]
        n = matches(truth, chosen)
        hits += n
        total += len(truth)
        picks += len(chosen)
        complete += n == len(truth)
    return {
        "hits": hits,
        "labels": total,
        "picks": picks,
        "recall": hits / total,
        "precision": hits / picks if picks else None,
        "complete": complete,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    print("dataset      gain           cap    hits   picks   recall   precision   all three")
    for path in args.results:
        data = json.loads(path.read_text())
        for condition in ("test", "attenuated"):
            for limit in (3, 6, 9):
                row = evaluate(data[condition], limit)
                precision = "–" if row["precision"] is None else f"{row['precision']:.2%}"
                print(
                    f"{path.stem:12} {condition:12} {limit:5} {row['hits']:7} "
                    f"{row['picks']:7} {row['recall']:8.2%} {precision:>11} "
                    f"{row['complete']:11}"
                )


if __name__ == "__main__":
    main()
