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


def test_all_seconds_and_every_start_count_once(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import audible
    import continuous

    data = load("continuous")
    rows = data["test"]
    assert data["k"] == 3 and data["tolerance_ms"] == 500
    assert data["annotation_sha256"] == audible.metadata()["annotation_sha256"]
    assert len(rows) == 108
    for source in audible.sources():
        batch = [row for row in rows if row["file"] == source["file"]]
        offsets = [row["start_ms"] - source["offset_ms"] for row in batch]
        assert offsets == [0, 36000, 72000]
        assert [
            offset + t for offset, row in zip(offsets, batch, strict=True) for t in row["truth_ms"]
        ] == source["onsets_ms"]
    for row, expected in zip(rows, continuous.windows(), strict=True):
        assert all(row[k] == v for k, v in expected.items())
        assert len(bytes.fromhex(row["clip_sha256"])) == 32
        assert row["picks_ms"].keys() == {"jolt speech", "speech v2"}
        for picks in row["picks_ms"].values():
            assert len(picks) <= 3 and all(0 <= t < 36000 for t in picks)
    for key, result in continuous.coverage(rows).items():
        assert result == data[key]


def test_missed_lecture_starts_were_outside_the_three_picks(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import misses

    report = load("audible-misses")
    remaining = {(r["file"], r["start_ms"], r["missed_ms"]): r for r in report}
    assert len(remaining) == len(report) == 8
    for clip in load("audible")["test"]:
        truth = clip["truth_ms"]
        picks = clip["picks_ms"]["jolt speech"]
        for i, chosen in enumerate(misses.assignment(truth, picks)):
            if chosen is not None:
                continue
            error = remaining.pop((clip["file"], clip["start_ms"], truth[i]))
            ranked = error["ranked_ms"]
            assert ranked[:3] == picks
            assert error["clip_sha256"] == clip["clip_sha256"]
            assert misses.assignment(truth, ranked)[i] + 1 == error["rank"]
    assert not remaining
    assert sorted(row["rank"] for row in report) == [4, 4, 4, 4, 5, 5, 6, 6]
