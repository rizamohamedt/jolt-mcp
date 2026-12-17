"""Independent acoustic marks, matched budgets and coverage of the source manifests."""

import json
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def load(name):
    return json.loads((BENCH / f"{name}.json").read_text())


def test_acoustic_audit(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import acoustic

    data = load("onsets")
    labels = load("acoustic-labels")
    assert labels["annotation_sha256"] == data["annotation_sha256"]
    rows = labels["clips"]
    assert len(rows) == 84
    score = acoustic.evaluate(data, rows)
    assert score["test"]["exact"]["clips"] == 6
    assert score["test"]["exact"]["models"]["jolt speech"]["hits"] == 18
    for condition in ("test", "attenuated"):
        result = score[condition]["all"]["jolt speech"]
        assert result["hits"] == 249
        assert result["ceiling_hits"] == result["picks"] == 252
        assert result["labels"] == 436
    both = caption_only = acoustic_only = 0
    for trial, label in zip(data["test"], rows, strict=True):
        for t in trial["picks_ms"]["jolt speech"]:
            c = acoustic.matches(trial["truth_ms"], [t])
            a = acoustic.matches(label["onsets_ms"], [t])
            both += c and a
            caption_only += c and not a
            acoustic_only += a and not c
    assert (both, caption_only, acoustic_only) == (199, 3, 50)
    with pytest.raises(ValueError, match="every excerpt"):
        acoustic.attach(data["test"], rows[1:])
    with pytest.raises(ValueError, match="Mismatched"):
        acoustic.attach(data["test"], rows[::-1])


def test_same_budget_different_number_of_targets(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import acoustic

    times = [1050, 3120, 6000, 7450, 35500]
    assert not acoustic.eligible(times)
    assert acoustic.eligible(times[:3])
    assert not acoustic.eligible(times[-3:])
    rows = [{"truth_ms": times, "picks_ms": {"test": [1100, 1150, 6000]}}]
    result = acoustic.total(rows, "test")
    assert result["hits"] == 2 and result["ceiling_hits"] == 3
    assert result["precision"] == 2 / 3 and result["recall"] == 2 / 5


def test_film_error_attribution(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import misses

    row = {
        "file": "clip.mov",
        "start_ms": 1000,
        "truth_ms": [1000, 3000, 7000],
        "picks_ms": {"jolt speech": [1400, 5000, 10000]},
        "review_ms": [1400, 5000, 10000, 3010],
    }
    speech = misses.intervals(
        "clip,2,3.5,CLEAN_SPEECH\nclip,4,5,CLEAN_SPEECH\nclip,5,7,SPEECH_WITH_MUSIC\nclip,8,9,CLEAN_SPEECH"
    )
    report = misses.diagnose([row], speech)
    assert report["short"] == report["fourth"] == report["absent"] == 1
    assert report["other_hits"] == report["inside_speech"] == 1
    assert report["false_picks"] == 2
    assert misses.assignment([510, 1100], [490, 520]) == (1, None)
