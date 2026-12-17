"""Check recording-level inference and replay the three-pick lecture results offline."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

from jolt import speech

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
stats = runpy.run_path(str(BENCH / "model_stats.py"))
summarize = stats["summarize"]


def clip(group, file, index, hits, alt):
    truth = [2000, 5000, 10000]
    return {
        "group": group,
        "file": file,
        "index": index,
        "truth_ms": truth,
        "picks_ms": {"jolt rapid": truth[:hits], "alt": truth[:alt]},
    }


def test_recording_draws_share_weights_and_recompute_denominators():
    # In course A draw two recordings with replacement. XX contributes four
    # windows, YY contributes two. Course B always adds exactly one window.
    rows = [
        clip("A", "x", 0, 3, 0),
        clip("A", "y", 1, 2, 1),
        clip("B", "z", 0, 0, 0),
        clip("A", "x", 2, 3, 0),
    ]
    report = summarize(rows, cluster_key="file", draws=1000)
    assert report == summarize(rows[::-1], cluster_key="file", draws=1000)
    assert report["clips"] == 4 and report["clusters"] == 3 and report["labels"] == 12
    primary = report["models"]["jolt rapid"]
    assert primary["recall"] == 8 / 12
    assert primary["recall_ci95"] == [4 / 9, 12 / 15]
    pair = report["comparisons"]["alt"]
    assert pair["delta"] == 7 / 12
    assert pair["delta_ci95"] == [2 / 9, 12 / 15]
    assert [pair[k] for k in ("wins", "ties", "losses")] == [2, 1, 0]
    assert pair["p_exact"] == pair["p_holm"] == 0.5
    assert summarize(rows)["comparisons"]["alt"]["p_exact"] == 0.25


def test_recording_signs_cancel_within_recording():
    rows = [clip("A", "x", 0, 3, 0), clip("A", "x", 1, 0, 3)]
    pair = summarize(rows, cluster_key="file")["comparisons"]["alt"]
    assert pair["ties"] == 1 and pair["p_exact"] == 1
    assert pair["delta_ci95"] == [0, 0]
    with pytest.raises(ValueError, match="span groups"):
        summarize([*rows, clip("B", "x", 0, 3, 0)], cluster_key="file")
    with pytest.raises(ValueError, match="Missing cluster"):
        summarize(rows, cluster_key="unknown")


@pytest.mark.parametrize("name", ["onsets", "audible"])
def test_lecture_manifest_membership_hashes_and_replay(name, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import audible
    import lectures

    dataset = audible if name == "audible" else lectures
    data = json.loads((BENCH / f"{name}.json").read_text())
    for key, value in dataset.metadata().items():
        assert data[key] == value
    assert data["speech_version"] == data["k"] == 3
    assert data["vad_sha256"] == hashlib.sha256(speech.MODEL.read_bytes()).hexdigest()
    assert (
        data["segmentation_sha256"] == hashlib.sha256(speech.SEGMENTATION.read_bytes()).hexdigest()
    )
    train, test = data["train"], data["test"]
    assert data["train_clips"] == len(train)
    assert {r["file"] for r in train}.isdisjoint(r["file"] for r in test)
    clips = sorted(train + test, key=lambda row: row["index"])
    assert len({r["clip_sha256"] for r in clips}) == len(clips)
    for i, (row, expected) in enumerate(zip(clips, dataset.rows(), strict=True)):
        assert row["index"] == i
        assert {k: row[k] for k in expected} == expected
        assert len(bytes.fromhex(row["clip_sha256"])) == 32
    assert all(row["split"] == "train" and "picks_ms" not in row for row in train)

    methods = {
        "uniform",
        "rms",
        "picture",
        "jolt default",
        "jolt rapid",
        "speech v1",
        "speech v2",
        "jolt speech",
        "logistic",
        "extra trees",
        "mlp",
    }
    for normal, quiet in zip(test, data["attenuated"], strict=True):
        assert normal["split"] == "test"
        assert len(bytes.fromhex(quiet["attenuated_sha256"])) == 32
        assert quiet["attenuated_sha256"] != normal["clip_sha256"]
        for field in normal.keys() - {"picks_ms"}:
            assert normal[field] == quiet[field]
        for row in (normal, quiet):
            assert "review_ms" not in row
            assert row["picks_ms"].keys() == methods
            for picks in row["picks_ms"].values():
                assert len(picks) <= 3 and all(0 <= t < lectures.LENGTH for t in picks)
    assert data["summary"] == summarize(test, reference="jolt speech", cluster_key="file")
    assert data["quiet_models"] == stats["curves"](data["attenuated"])


def test_independent_recordings_and_selection(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import audible
    import lectures

    prior = json.loads((BENCH / "onsets.json").read_text())
    new = json.loads((BENCH / "audible.json").read_text())
    assert prior["train"] == new["train"]
    sources = audible.sources()
    assert len({r["video_url"] for r in sources}) == len(sources) == 36
    assert {r["video_url"] for r in sources}.isdisjoint(
        r["video_url"] for r in prior["test"] + prior["train"]
    )
    for src in sources:
        windows = [r for r in new["test"] if r["file"] == src["file"]]
        times = src["onsets_ms"]
        chosen = lectures.windows(src["file"], times, audible.LENGTH)
        assert len(windows) == len(chosen)
        end = 0
        for row, expected in zip(windows, chosen, strict=True):
            start = row["start_ms"] - src["offset_ms"]
            assert end <= start == expected["start_ms"] <= audible.LENGTH - lectures.LENGTH
            end = start + lectures.LENGTH
            assert [t - start for t in times if start <= t < end] == row["truth_ms"]
            a, b, c = row["truth_ms"]
            assert 1000 <= a < b < c <= 35000


def test_replayed_counts_in_the_guide():
    readme = (BENCH.parent / "README.md").read_text().replace("**", "")
    for name in ("onsets", "audible"):
        data = json.loads((BENCH / f"{name}.json").read_text())
        models = data["summary"]["models"]
        fitted = max(("logistic", "mlp", "extra trees"), key=lambda key: models[key]["hits"])
        line = next(s for s in readme.splitlines() if f"](benchmarks/{name}.md) |" in s)
        for key in ("jolt speech", "speech v2", "speech v1", fitted):
            metric = models[key]
            assert f"{metric['hits']} / {metric['labels']} ({metric['recall']:.2%})" in line
    replay = json.loads((BENCH / "regression.json").read_text())
    for name, entry in replay["corpora"].items():
        metric = entry["test"]["summary"]["models"]["v3"]
        line = next(s for s in readme.splitlines() if f"](benchmarks/{name}.md) |" in s)
        assert f"{metric['hits']} / {metric['labels']} ({metric['recall']:.2%})" in line
