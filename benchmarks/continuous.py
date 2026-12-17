"""Coverage on every second of the two held-out courses' annotated excerpts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import acoustic
import audible
import lectures


def windows():
    """Partition each span regardless of the number of labels, including edge starts."""
    for source in audible.sources():
        for start in range(0, audible.LENGTH, lectures.LENGTH):
            yield {
                "file": source["file"],
                "video_url": source["video_url"],
                "start_ms": source["offset_ms"] + start,
                "truth_ms": [
                    t - start for t in source["onsets_ms"] if start <= t < start + lectures.LENGTH
                ],
                "split": "test",
            }


def coverage(rows):
    return {
        "clips_by_count": dict(sorted(Counter(str(len(r["truth_ms"])) for r in rows).items())),
        "models": {name: acoustic.total(rows, name) for name in ("jolt speech", "speech v2")},
    }


def run(cache, workers):
    import footage
    import onsets
    import speech_compare

    def score(row):
        path = audible.fetch(row, cache)
        return {
            **row,
            "clip_sha256": onsets._checksum(path),
            "picks_ms": {
                "jolt speech": footage.speech_picks(path)[0],
                "speech v2": speech_compare.v2(path),
            },
        }

    # Keep the three segments of one recording on the same worker so only
    # one fetch of its 108-second source is needed on an empty cache.
    def recording(batch):
        return [score(row) for row in batch]

    rows = list(windows())
    size = audible.LENGTH // lectures.LENGTH
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = (rows[i : i + size] for i in range(0, len(rows), size))
        test = [row for batch in pool.map(recording, batches) for row in batch]
    return {
        "annotation_sha256": audible.metadata()["annotation_sha256"],
        "k": acoustic.K,
        "tolerance_ms": acoustic.PRIMARY_MS,
        "test": test,
        **coverage(test),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 11), default=4)
    args = cli.parse_args()
    print(json.dumps(run(args.cache.resolve(), args.workers), indent=2, allow_nan=False))
