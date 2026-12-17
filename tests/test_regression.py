"""Check paired replay without media downloads, ONNX inference or fitted models."""

import json
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.mark.parametrize("name,clips", [("fresh", 80), ("pauses", 68), ("broadcast", 106)])
def test_saved_pairs_replay_against_original_labels(name, clips):
    summarize = runpy.run_path(str(BENCH / "model_stats.py"))["summarize"]
    data = json.loads((BENCH / "regression.json").read_text())
    assert data["k"] == 3 and data["tolerance_ms"] == 500
    assert set(data["corpora"]) == {"fresh", "pauses", "broadcast"}
    replay = data["corpora"][name]
    assert replay["archive"] == f"{name}.json"
    raw = (BENCH / replay["archive"]).read_bytes()
    assert replay["archive_sha256"] == sha256(raw).hexdigest()
    archive = json.loads(raw)
    for key, gain in (("test", 0), ("attenuated", -12)):
        level = replay[key]
        assert level["gain_db"] == gain
        predictions = level["predictions"]
        assert len(predictions) == clips
        for row, old in zip(predictions, archive[key], strict=True):
            for field in ("index", "group", "truth_ms"):
                assert row[field] == old[field]
            assert set(row["picks_ms"]) == {"v2", "v3"}
            for times in row["picks_ms"].values():
                assert len(times) <= 3 and all(0 <= t < 36_000 for t in times)
        assert summarize(predictions, reference="v3") == level["summary"]


@pytest.mark.parametrize("suffix", [".wav", ".mov"])
def test_detector_paths_and_gain_pairing(tmp_path, monkeypatch, suffix):
    monkeypatch.syspath_prepend(str(BENCH))
    replay = runpy.run_path(str(BENCH / "regression.py"))
    source = replay["vox" if suffix == ".wav" else "ava"]
    row = {
        "file": "test" + suffix,
        "start_ms": 0,
        "index": 1,
        "group": "test",
        "split": "test",
        "truth_ms": [1000, 3000, 5000],
        "clip_sha256": sha256(b"original").hexdigest(),
        "picks_ms": {"jolt speech": [9999]},
    }
    archive = tmp_path / "data.json"
    archive.write_text(json.dumps({"k": 3, "test": [row], "attenuated": [row]}))

    def fetch(root, sample):
        source.movie(root, sample).write_bytes(b"original")

    def attenuate(original, dest):
        assert original.read_bytes() == b"original" and dest.suffix == suffix
        dest.write_bytes(b"quiet")
        return dest

    def scan(root, file, *, count, rapid):
        assert count == 3 and rapid and suffix == ".wav"
        return [{"time": 1.25}] if (root / file).read_bytes() == b"original" else []

    def movie(path):
        assert suffix == ".mov"
        return ([1250] if path.read_bytes() == b"original" else []), [1000, 3000, 5000]

    monkeypatch.setattr(source, "fetch", fetch)
    monkeypatch.setattr(
        replay["speech_compare"], "v2", lambda p: [3000] if p.stem == "quiet" else []
    )
    monkeypatch.setattr(replay["speech"], "scan", scan)
    monkeypatch.setitem(sys.modules, "footage", SimpleNamespace(speech_picks=movie))
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = replay["_replay"](tmp_path, pool, archive, source, attenuate)
        assert result == replay["_replay"](tmp_path, pool, archive, source, attenuate)
        original = result["test"]
        quiet = result["attenuated"]
        assert original["predictions"][0]["picks_ms"] == {"v2": [], "v3": [1250]}
        assert quiet["predictions"][0]["picks_ms"] == {"v2": [3000], "v3": []}
        assert original["summary"]["comparisons"]["v2"]["delta"] == 1 / 3
        assert quiet["summary"]["comparisons"]["v2"]["delta"] == -1 / 3

        mismatch = {**row, "start_ms": 1000}
        archive.write_text(json.dumps({"k": 3, "test": [row], "attenuated": [mismatch]}))
        with pytest.raises(ValueError, match="Unpaired"):
            replay["_replay"](tmp_path, pool, archive, source, attenuate)
