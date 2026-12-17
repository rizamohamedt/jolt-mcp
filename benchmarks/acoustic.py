"""Rescore fixed three-pick predictions against independently marked audible starts."""

import argparse
import json
from pathlib import Path

from model_stats import K, PRIMARY_MS, summarize
from review import matches

ROOT = Path(__file__).parent


def eligible(times):
    """Apply the original three-event window rule without inspecting predictions."""
    return len(times) == K and times[0] >= 1000 and times[-1] <= 35000


def attach(rows, labels):
    if not rows or len(rows) != len(labels):
        raise ValueError("Require an independent listening pass on every excerpt")
    result = []
    for row, annotation in zip(rows, labels, strict=True):
        if any(row[key] != annotation[key] for key in ("file", "start_ms", "index")):
            raise ValueError("Mismatched recording or start time")
        times = annotation["onsets_ms"]
        if times != sorted(set(times)) or any(
            type(t) is not int or not 1000 <= t < 36000 for t in times
        ):
            raise ValueError("Expected distinct clip-relative onset times after a pause")
        if any(len(picks) > K for picks in row["picks_ms"].values()):
            raise ValueError("Exceeded pick budget")
        result.append({**row, "truth_ms": times})
    return result


def total(rows, name):
    """Count all audible returns even if no set of three picks can cover them."""
    hits = picks = labels = ceiling = 0
    for row in rows:
        truth = row["truth_ms"]
        times = row["picks_ms"][name]
        hits += matches(truth, times, PRIMARY_MS)
        picks += len(times)
        labels += len(truth)
        ceiling += min(K, len(truth))
    return {
        "hits": hits,
        "labels": labels,
        "ceiling_hits": ceiling,
        "picks": picks,
        "recall": hits / labels if labels else None,
        "precision": hits / picks if picks else None,
    }


def evaluate(data, labels):
    report = {}
    for condition in ("test", "attenuated"):
        rows = attach(data[condition], labels)
        exact = [row for row in rows if eligible(row["truth_ms"])]
        report[condition] = {
            "all": {name: total(rows, name) for name in rows[0]["picks_ms"]},
            "exact": summarize(exact, reference="jolt speech", cluster_key="file")
            if exact
            else None,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "onsets.json")
    parser.add_argument("--labels", type=Path, default=ROOT / "acoustic-labels.json")
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    annotations = json.loads(args.labels.read_text())
    if annotations["annotation_sha256"] != data["annotation_sha256"]:
        raise ValueError("Lecture manifests differ")
    print(json.dumps(evaluate(data, annotations["clips"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
