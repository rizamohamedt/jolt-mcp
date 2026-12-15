"""Offline subtitle OCR with a stand-in for the optional macOS Vision helper."""

import json
import subprocess
from pathlib import Path

import pytest

from jolt import engine, onscreen
from jolt.captions import _Caption


def test_stable_lines_without_logos_or_transient_slide_text():
    samples = {
        0: ["Logo", "What a", "long day!"],
        4: ["LOGO.", "What a", "long day!"],
        5: ["Logo", "Agenda"],
        6: ["Logo", "123"],
        7: ["Logo", "123"],
        8: ["Logo", "Who says?"],
        9: ["Logo", "Who says?"],
    }
    assert onscreen._track(samples, 1910) == [
        _Caption(0, 1000, "What a long day!"),
        _Caption(1600, 1910, "Who says?"),
    ]


def test_progressive_updates_merge_but_repetitions_survive():
    samples = {
        0: ["I think"],
        1: ["I think"],
        2: ["I think so."],
        3: ["I think so."],
        4: [],
        5: ["I think so."],
        6: ["I think so."],
    }
    assert onscreen._track(samples, 1400) == [
        _Caption(0, 800, "I think so."),
        _Caption(1000, 1400, "I think so."),
    ]


def test_bounded_frame_sampling_uses_stdin_and_preserves_source_times(tmp_path, monkeypatch):
    path = tmp_path / "private.mp4"
    pixels = 768 * 192
    dark = bytes(pixels)
    light = b"\xff" * pixels

    def decode(tool, args, timeout):
        assert tool == "ffmpeg"
        assert args[:2] == ["-protocol_whitelist", "file,pipe"]
        assert args[args.index("-frames:v") + 1] == "8"
        assert 0 < timeout <= 30
        assert args[-1] == "pipe:1"
        return dark * 3 + light * 5

    def read(command, **kwargs):
        assert kwargs["check"] and 0 < kwargs["timeout"] <= 30
        assert str(path) not in command
        if command[0].endswith("xcode-select"):
            return
        assert command[-1].endswith(".swift")
        assert kwargs["input"] == dark * 2 + light * 2
        assert kwargs["stderr"] == subprocess.DEVNULL
        lines = [[], [], ["Good morning."], ["Good morning."]]
        return subprocess.CompletedProcess(command, 0, json.dumps(lines).encode())

    monkeypatch.setattr(onscreen.sys, "platform", "darwin")
    monkeypatch.setattr(engine, "_run", decode)
    monkeypatch.setattr(subprocess, "run", read)
    assert onscreen.recover(path, 1.51) == [_Caption(600, 1510, "Good morning.")]
    assert not list(tmp_path.iterdir())


def test_static_frames_skip_ocr(monkeypatch):
    monkeypatch.setattr(engine, "_run", lambda *a, **kw: bytes(768 * 192 * 5))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("invoked Swift"))
    assert onscreen._sample(Path("slide.mp4"), 1) == {}


def test_unsupported_platform_duration_or_unavailable_tools(monkeypatch):
    path = Path("sample.mp4")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("started subprocess"))
    monkeypatch.setattr(onscreen.sys, "platform", "linux")
    assert onscreen.recover(path, 2) == []
    monkeypatch.setattr(onscreen.sys, "platform", "darwin")
    for duration in (0, -1, float("nan"), 60.1):
        assert onscreen.recover(path, duration) == []

    def unavailable(*args, **kwargs):
        raise subprocess.TimeoutExpired("swift", 30)

    monkeypatch.setattr(subprocess, "run", unavailable)
    assert onscreen.recover(path, 2) == []
