"""Blind listening marks for two courses, with fixed, disjoint three-start windows."""

import hashlib
import json
from pathlib import Path

import lectures

MANIFEST = Path(__file__).with_name("audible-labels.json")
COURSES = {"algo": ("algorithms", 24), "cs": ("python", 12)}
LENGTH = 108_000


def offset(key):
    digest = hashlib.sha256(f"jolt:audible:v1:{key}".encode()).hexdigest()
    return (180 + int(digest, 16) % 1800) * 1000


def sources():
    labels = json.loads(MANIFEST.read_bytes())["sources"]
    expected = [
        f"{course}-{number:02d}"
        for course, (_, count) in COURSES.items()
        for number in range(1, count + 1)
    ]
    if [row["file"] for row in labels] != expected:
        raise ValueError("Require all 36 source recordings in order")
    for row in labels:
        key = row["file"]
        times = row["onsets_ms"]
        if (
            row["offset_ms"] != offset(key)
            or times != sorted(set(times))
            or any(type(t) is not int or not 1000 <= t < LENGTH for t in times)
        ):
            raise ValueError(f"Invalid timing for {key}")
        number = key[-2:]
        suffix = (
            f"MIT6.006F11/MIT6_006F11_lec{number}_300k.mp4"
            if key.startswith("algo-")
            else f"MIT6.0001F16/MIT6_0001F16_Lecture_{number}_300k.mp4"
        )
        if row["video_url"] != "https://archive.org/download/" + suffix:
            raise ValueError(f"Unexpected source for {key}")
    return labels


def rows():
    """Keep the same calculus training set. Select by listening marks alone."""
    result = [r for r in lectures.rows() if r["split"] == "train"]
    for source in sources():
        key = source["file"]
        group, _ = COURSES[key.split("-")[0]]
        for window in lectures.windows(key, source["onsets_ms"], LENGTH):
            start = window["start_ms"]
            result.append(
                {
                    "file": key,
                    "group": group,
                    "split": "test",
                    "start_ms": source["offset_ms"] + start,
                    "truth_ms": [t - start for t in window["onsets_ms"]],
                    "gap_ms": 1000,
                    "video_url": source["video_url"],
                }
            )
    return result


def metadata():
    data = MANIFEST.read_bytes()
    info = json.loads(data)
    del info["sources"]
    info["annotation_sha256"] = hashlib.sha256(data).hexdigest()
    info["train_manifest_sha256"] = lectures.metadata()["annotation_sha256"]
    return info


def fetch(row, cache):
    if row["split"] == "train":
        return lectures.fetch(row, cache)
    key = row["file"]
    recording = lectures.extract(row["video_url"], offset(key), cache / f"{key}.mov", seconds=108)
    return lectures.extract(
        recording, row["start_ms"] - offset(key), cache / f"{key}_{row['start_ms']}.mov"
    )
