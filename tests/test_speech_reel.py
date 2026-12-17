"""Speech starts are an explicit, exclusive source of reel candidates."""

import asyncio
import json
import sys
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from jolt import cli, engine, planner, reel, scan, scene, speech
from jolt.reel import Brief, ComedyBrief, NoSpeechStarts, assemble


@pytest.fixture
def detector(tmp_path, monkeypatch):
    for name in ("take.mp4", "silent.mov"):
        (tmp_path / name).touch()

    def probe(root, name):
        return {"duration": 30, "width": 160, "has_audio": name == "take.mp4"}

    def unexpected(*args, **kwargs):
        pytest.fail("Speech starts must not fall back to picture or audio changes")

    monkeypatch.setattr(engine, "probe", probe)
    monkeypatch.setattr(planner, "_quiet_move", lambda *_: 0)
    monkeypatch.setattr(scene, "changes", unexpected)
    monkeypatch.setattr(scan, "scan", unexpected)
    starts = Mock(
        return_value=[
            {"time": 4.25, "score": 0.9, "reason": "Speech start"},
            {"time": 18.5, "score": 0.7, "reason": "Speech start"},
        ]
    )
    monkeypatch.setattr(speech, "scan", starts)
    return starts


@pytest.fixture
def export(monkeypatch):
    def repair(root, edit, anchors):
        return {
            "edit": edit.model_dump(),
            "added_dips": [],
            "inactive_indices": [],
            "unresolved_indices": [],
        }

    monkeypatch.setattr(reel, "repair", repair)
    render = Mock(return_value={"output": "comedy.mp4"})
    monkeypatch.setattr(engine, "render", render)
    return render


@pytest.mark.parametrize("model", [Brief, ComedyBrief])
def test_speech_brief_is_strict_and_opt_in(model):
    assert model(folder=".").speech_starts is False
    with pytest.raises(ValidationError, match="speech_starts"):
        model(folder=".", speech_starts="false")
    with pytest.raises(ValidationError, match="query"):
        model(folder=".", speech_starts=True, query="hello")


def test_speech_only_with_visual_enabled(tmp_path, detector):
    brief = Brief(folder=".", speech_starts=True, visual=True, rapid=True, shots=1)
    result = assemble(tmp_path, brief)
    detector.assert_called_once_with(tmp_path.resolve(), "take.mp4", 9, rapid=True)
    picks = result["candidates"] + result["alternatives"]
    assert [p["time"] for p in picks] == [4.25, 18.5]
    assert all(p["signal"] == "speech" and p["start"] <= p["time"] <= p["end"] for p in picks)
    assert result["notes"] == ["No audio track in silent.mov."]


def test_no_voiced_candidates_or_missing_dependency(tmp_path, detector):
    brief = ComedyBrief(folder=".", speech_starts=True)
    detector.return_value = []
    with pytest.raises(NoSpeechStarts, match="No speech starts"):
        assemble(tmp_path, brief)
    detector.side_effect = RuntimeError("Install the speech detector")
    with pytest.raises(RuntimeError, match="Install the speech detector"):
        assemble(tmp_path, brief)


def test_mcp_reel_and_comedy(tmp_path, detector, export):
    app = cli.server(tmp_path)
    for tool, rapid in (("build_reel", False), ("render_comedy", True)):
        args = {"brief": {"files": ["take.mp4"], "speech_starts": True}}
        asyncio.run(app.call_tool(tool, args))
        assert detector.call_args.kwargs == {"rapid": rapid}
    export.assert_called_once()
    asyncio.run(app.call_tool("find_moments", {"file": "take.mp4", "speech_starts": True}))
    detector.assert_called_with(tmp_path.resolve(), "take.mp4", 6, rapid=False)


def test_cli_speech_starts(tmp_path, detector, export, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["jolt-mcp", "--root", str(tmp_path), *args])
        cli.main()
        return json.loads(capsys.readouterr().out)

    path = tmp_path / "brief.json"
    path.write_text('{"folder": ".", "speech_starts": true}')
    assert run("reel", str(path))["candidates"][0]["signal"] == "speech"
    path.write_text('{"folder": "."}')
    assert run("reel", str(path), "--speech-starts")["candidates"][0]["signal"] == "speech"
    assert run("moments", "take.mp4", "--speech-starts", "--count", "2") == detector.return_value
    detector.assert_called_with(tmp_path.resolve(), "take.mp4", 2, rapid=False)
    assert run("comedy", ".", "--speech-starts")["moments"] == 2
    with pytest.raises(SystemExit):
        run("comedy", ".", "--speech-starts", "--query", "hello")
    assert "query" in capsys.readouterr().err
    export.assert_called_once()
    detector.side_effect = RuntimeError("Install the speech detector")
    with pytest.raises(SystemExit):
        run("reel", str(path), "--speech-starts")
    assert "Install the speech detector" in capsys.readouterr().err
