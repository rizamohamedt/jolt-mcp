"""Replay the fresh benchmarks offline and check their data boundaries."""

import hashlib
import json
import runpy
from itertools import pairwise
from pathlib import Path

import pytest

from jolt import speech

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
stats = runpy.run_path(str(BENCH / "model_stats.py"))
review = runpy.run_path(str(BENCH / "review.py"))


def load(name):
    return json.loads((BENCH / f"{name}.json").read_text())


@pytest.mark.parametrize(
    "name,train,test", [("fresh", 80, 80), ("pauses", 70, 68), ("broadcast", 105, 106)]
)
def test_replay(name, train, test):
    data = load(name)
    assert (len(data["train"]), len(data["test"])) == (train, test)
    assert data["k"] == 3 and data["speech_version"] == 2
    assert data["vad_sha256"] == hashlib.sha256(speech.MODEL.read_bytes()).hexdigest()
    assert (
        data["segmentation_sha256"] == hashlib.sha256(speech.SEGMENTATION.read_bytes()).hexdigest()
    )
    rows = data["train"] + data["test"]
    assert len({r["file"] for r in rows}) == len(rows) == len({r["clip_sha256"] for r in rows})
    assert all(r["index"] % 2 == 0 and r["split"] == "train" for r in data["train"])
    assert all(r["index"] % 2 == 1 and r["split"] == "test" for r in data["test"])
    for row in rows:
        a, b, c = row["truth_ms"]
        assert 1000 <= a < b < c <= 35000
    for normal, quiet in zip(data["test"], data["attenuated"], strict=True):
        for key in ("file", "start_ms", "truth_ms", "index", "clip_sha256", "group"):
            assert normal[key] == quiet[key]
        for row in (normal, quiet):
            assert "speech v1" in row["picks_ms"]
            times = row["review_ms"]
            assert times[:3] == row["picks_ms"]["jolt speech"]
            assert len(times) <= 9
            assert all(0 <= t < 36000 and t % 32 == 0 for t in times)
            assert all(b - a >= 1200 for a, b in pairwise(sorted(times)))
    assert stats["summarize"](data["test"], reference="jolt speech") == data["summary"]
    assert stats["curves"](data["attenuated"]) == data["quiet_models"]
    for split, models in (
        ("test", data["summary"]["models"]),
        ("attenuated", data["quiet_models"]),
    ):
        scores = [review["evaluate"](data[split], n) for n in (3, 6, 9)]
        assert scores[0]["hits"] == models["jolt speech"]["hits"]
        assert all(a["hits"] <= b["hits"] for a, b in pairwise(scores))
        assert all(s["labels"] == test * 3 for s in scores)
    if name == "fresh":
        assert stats["curves"](data["transfer"]) == data["transfer_models"]
        assert stats["curves"](data["transfer_attenuated"]) == data["transfer_quiet_models"]
    else:
        threshold = 1 if name == "broadcast" else 1000
        assert data["gap_ms"] == threshold
        assert all(min(r["pauses_ms"]) >= threshold for r in rows)


def test_no_reused_test_scenes():
    prev, current = load("footage"), load("fresh")
    for a, b in zip(prev["train"], current["train"], strict=True):
        assert (a["file"], a["start_ms"]) == (b["file"], b["start_ms"])
    for a, b in zip(prev["test"], current["test"], strict=True):
        assert a["file"] == b["file"] and abs(a["start_ms"] - b["start_ms"]) >= 36_000
        assert a["clip_sha256"] != b["clip_sha256"]


def test_vox_variants_never_move_a_recording_between_splits():
    train, test = set(), set()
    for name in ("broadcast", "pauses"):
        data = load(name)
        train.update(r["file"] for r in data["train"])
        test.update(r["file"] for r in data["test"])
    assert train.isdisjoint(test)


def test_review_matches_overlapping_windows_once():
    match = review["matches"]
    assert match([1000, 1650, 5000], [1300]) == 1
    assert match([1000, 1650, 5000], [5200, 1290, 500, 1310]) == 3
    assert match([1000, 1650, 5000], []) == 0


@pytest.mark.parametrize("name", ["fresh", "broadcast", "pauses"])
def test_readme_and_reports_follow_the_recorded_runs(name):
    results = load(name)
    models = results["summary"]["models"]
    readme = (BENCH.parent / "README.md").read_text().replace("**", "")
    summary = next(line for line in readme.splitlines() if f"](benchmarks/{name}.md) |" in line)
    report = (BENCH / f"{name}.md").read_text().replace("**", "")
    best = max(("logistic", "mlp", "extra trees"), key=lambda key: models[key]["hits"])
    for key, values in models.items():
        label = {
            "logistic": "logistic regression",
            "jolt default": "jolt standard",
            "rms": "rms peaks",
            "picture": "picture changes",
        }.get(key, key)
        count = f"{values['hits']} / {values['labels']}"
        recall = f"{values['recall']:.2%}"
        quiet = results["quiet_models"][key]["hits"]
        assert f"| {label} | {count} | {recall} | {quiet} |" in report
        if key in ("speech v1", "jolt speech", best):
            assert f"{count} ({recall})" in summary
    for k in (3, 6, 9):
        r = review["evaluate"](results["test"], k)
        row = f"| {k} | {r['hits']} | {r['picks']} | {r['recall']:.2%} | {r['precision']:.2%} |"
        assert row in report
