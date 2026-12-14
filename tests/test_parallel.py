"""Keep source order even when the first recording finishes last."""

import os
from threading import Event, Lock, get_ident

from jolt import engine, planner, reel, scan, scene


def test_parallel_probes_keep_duplicate_and_failure_order(tmp_path, monkeypatch):
    for name in ("a", "b", "d", "e", "f", "g", "h"):
        (tmp_path / f"{name}.mp4").touch()
    os.link(tmp_path / "b.mp4", tmp_path / "c.mp4")
    finished = Event()
    lock = Lock()
    calls = {}

    def probe(_, name):
        with lock:
            assert name not in calls
            calls[name] = get_ident()
        if name == "a.mp4":
            assert finished.wait(5)
            raise RuntimeError("Could not read source")
        if name == "h.mp4":
            finished.set()
        return {"duration": 16, "width": 0 if name == "d.mp4" else 640, "has_audio": True}

    monkeypatch.setattr(engine, "probe", probe)
    media, skipped = reel._inventory(tmp_path, reel.Brief(folder="."))
    assert 2 <= len(set(calls.values())) <= 3
    assert "c.mp4" not in calls
    assert list(media) == ["b.mp4", "e.mp4", "f.mp4", "g.mp4", "h.mp4"]
    assert skipped == [
        {"file": "a.mp4", "reason": "Could not inspect media"},
        {"file": "c.mp4", "reason": "Duplicate local file"},
        {"file": "d.mp4", "reason": "No picture or duration outside 0.1 s to 12 h"},
    ]


def test_slow_first_scan_keeps_ties_notes_and_visual_fallback(tmp_path, monkeypatch):
    files = ["z.mp4", "y.mp4", "x.mp4", "c.mp4", "b.mp4", "a.mp4"]
    for name in files:
        (tmp_path / name).touch()
    (tmp_path / "x.srt").touch()
    finished = Event()
    lock = Lock()
    workers = set()
    pictures = set()
    hit = {"time": 8.0, "score": 0.8, "reason": "Change"}

    def probe(_, name):
        return {"duration": 16, "width": 640, "has_audio": name != "x.mp4"}

    def audio(_, name, count):
        with lock:
            workers.add(get_ident())
        assert name != "x.mp4"
        if name == "z.mp4":
            assert finished.wait(5)
            raise ValueError("Bad audio")
        if name == "y.mp4":
            raise RuntimeError("No samples")
        if name == "a.mp4":
            finished.set()
        return [hit]

    def picture(_, name, count):
        with lock:
            pictures.add(name)
            workers.add(get_ident())
        if name == "y.mp4":
            raise RuntimeError("Missing picture")
        return [hit]

    monkeypatch.setattr(engine, "probe", probe)
    monkeypatch.setattr(planner, "_quiet_move", lambda *_: 0)
    monkeypatch.setattr(scan, "scan", audio)
    monkeypatch.setattr(scene, "changes", picture)
    brief = reel.Brief(files=files, shots=3)
    result = reel.assemble(tmp_path, brief)
    assert 2 <= len(workers) <= 3
    assert pictures == {"z.mp4", "y.mp4", "x.mp4"}
    assert result["sources"]["with_subtitles"] == 1
    assert [row["file"] for row in result["candidates"]] == ["z.mp4", "x.mp4", "c.mp4"]
    assert result["notes"] == [
        "Audio scan unavailable for z.mp4.",
        "Audio scan unavailable for y.mp4.",
        "Picture scan unavailable for y.mp4.",
    ]
    monkeypatch.setattr(reel, "_WORKERS", 1)
    assert reel.assemble(tmp_path, brief) == result
