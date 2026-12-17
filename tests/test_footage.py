"""Offline checks for AVA-Speech selection, source separation and saved predictions."""

import hashlib
import json
import runpy
from itertools import pairwise
from pathlib import Path

import pytest

from jolt import speech

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
FITTED = {"logistic", "extra trees", "mlp"}
SYSTEMS = FITTED | {"uniform", "rms", "picture", "jolt default", "jolt rapid", "jolt speech"}


def test_window_selection_counts_only_speech_onsets_and_ignores_file_order():
    select = runpy.run_path(str(BENCHMARKS / "ava.py"))["select_windows"]
    # At 904 s the background changes mid-utterance. At 935 s a new
    # utterance begins exactly one second from the right edge.
    labels = """tt0t_a1EDCE,900,901,NO_SPEECH
tt0t_a1EDCE,901,904,CLEAN_SPEECH
tt0t_a1EDCE,904,907,SPEECH_WITH_NOISE
tt0t_a1EDCE,907,915.27,NO_SPEECH
tt0t_a1EDCE,915.27,920,CLEAN_SPEECH
tt0t_a1EDCE,920,935,NO_SPEECH
tt0t_a1EDCE,935,936,SPEECH_WITH_MUSIC
"""
    labels += labels.replace("tt0t_a1EDCE", "QMwT7DFA5O4").replace(
        "CLEAN_SPEECH", "SPEECH_WITH_NOISE"
    )
    a, b = "tt0t_a1EDCE.mkv", "QMwT7DFA5O4.mkv"
    rows = select(labels, f"{a}\n{b}\n")
    assert rows == select(labels, f"{b}\n{a}\n")
    assert [(r["file"], r["split"], r["group"]) for r in rows] == [
        (a, "train", "clean"),
        (b, "test", "music or noise"),
    ]
    for row in rows:
        assert row["start_ms"] == 900_000
        assert row["truth_ms"] == [1000, 15_270, 35_000]
    with pytest.raises(ValueError, match="Duplicate source"):
        select(labels, f"{a}\n{Path(a).stem}.mp4\n")
    with pytest.raises(ValueError, match="No eligible window"):
        select(labels.replace("935", "935.01"), a)


def test_footage_sources_are_disjoint_and_all_replays_use_the_same_targets():
    data = json.loads((BENCHMARKS / "footage.json").read_text())
    train, test = data["train"], data["test"]
    assert len(train) == len(test) == 80
    clips = train + test
    assert len({Path(c["file"]).stem for c in clips}) == len(clips)
    assert len({c["clip_sha256"] for c in clips}) == 160
    assert {c["index"] for c in clips} == set(range(len(clips)))
    assert all(c["split"] == "train" for c in train)
    assert all(c["split"] == "test" for c in test)
    for clip in clips:
        assert 900_000 <= clip["start_ms"] <= 1_764_000
        assert clip["start_ms"] % 1000 == 0
        first, middle, last = clip["truth_ms"]
        assert 1000 <= first < middle < last <= 35_000
        # The 500 ms scoring windows used for the analytic chance result are disjoint.
        assert min(middle - first, last - middle) > 1000
        kinds = clip["classes"]
        assert len(kinds) == 3
        assert set(kinds) <= {"CLEAN_SPEECH", "SPEECH_WITH_MUSIC", "SPEECH_WITH_NOISE"}
        assert clip["group"] == ("clean" if kinds.count("CLEAN_SPEECH") >= 2 else "music or noise")

    for condition in ("test", "attenuated", "transfer", "transfer_attenuated"):
        expected = FITTED if condition.startswith("transfer") else SYSTEMS
        for original, row in zip(test, data[condition], strict=True):
            for field in ("file", "index", "split", "group", "classes", "start_ms", "truth_ms"):
                assert row[field] == original[field]
            assert row["picks_ms"].keys() == expected
            if "jolt speech" in expected:
                speech_times = sorted(row["picks_ms"]["jolt speech"])
                assert all(t % 32 == 0 for t in speech_times)
                assert all(b - a >= 1200 for a, b in pairwise(speech_times))
            for picks in row["picks_ms"].values():
                assert len(picks) <= 3
                assert all(0 <= t < 36_000 for t in picks)


def test_published_footage_results_replay_from_predictions():
    stats = runpy.run_path(str(BENCHMARKS / "model_stats.py"))
    data = json.loads((BENCHMARKS / "footage.json").read_text())
    assert data["summary"]["reference"] == "jolt speech"
    assert data["versions"]["silero-vad"] == speech.MODEL_VERSION
    assert data["vad_sha256"] == hashlib.sha256(speech.MODEL.read_bytes()).hexdigest()
    assert stats["summarize"](data["test"], reference="jolt speech") == data["summary"]
    assert stats["curves"](data["attenuated"]) == data["quiet_models"]
    assert stats["curves"](data["transfer"]) == data["transfer_models"]
    assert stats["curves"](data["transfer_attenuated"]) == data["transfer_quiet_models"]


def test_archived_report_counts_match_both_gains():
    data = json.loads((BENCHMARKS / "footage.json").read_text())
    names = {
        "logistic": "logistic regression",
        "jolt default": "jolt standard",
        "rms": "rms peaks",
        "picture": "picture changes",
    }
    readme = (BENCHMARKS.parent / "README.md").read_text().replace("**", "")
    report = (BENCHMARKS / "footage.md").read_text().replace("**", "")
    for key, values in data["summary"]["models"].items():
        label = names.get(key, key)
        hits = values["hits"]
        quiet = data["quiet_models"][key]["hits"]
        prefix = f"| {label} | {hits} | {values['recall']:.2%} | {quiet} |"
        assert prefix in report
    assert "171 / 240" in readme and "benchmarks/footage.md" in readme
