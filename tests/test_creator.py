"""Check the creator-facing entry points without launching a browser or changing user settings."""

import json
import shutil

import pytest

from jolt.cli import _page
from jolt.engine import _cues
from jolt.model import DURATIONS, Clip, Cue, Edit


def test_studio_export(tmp_path):
    filename = _page(tmp_path, "studio.html", False)["output"]
    page = (tmp_path / filename).read_text(encoding="utf-8")
    assert "connect-src 'none'" in page
    assert "Copy prompt for Codex or Claude" in page
    assert "selects.json" in page
    with pytest.raises(ValueError):
        _page(tmp_path, filename, False)
    with pytest.raises(ValueError):
        _page(tmp_path, "../outside.html", False)


def test_sample_edit_parses():
    from pathlib import Path

    from jolt.planner import Request

    examples = Path(__file__).resolve().parents[1] / "examples"
    Edit.model_validate(json.loads((examples / "edit.json").read_bytes()))
    assert Request.model_validate_json((examples / "selects.json").read_bytes()).style == "troll"


def test_all_cues_roundtrip(tmp_path):
    edit = Edit(
        clips=[Clip(file="fixture.mp4", duration=60)],
        cues=[Cue(at=0, sound=name) for name in DURATIONS],
        output="all.mp4",
    )
    layers = _cues(edit, tmp_path)
    assert len(layers) == 44
    for (_, length, _, samples, _, _), name in zip(layers, DURATIONS, strict=True):
        assert abs(length - 48000 * DURATIONS[name]) <= 1, name
        assert samples.shape == (length, 2), name
        assert samples.dtype.name == "int16"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_selective_sound_effect(tmp_path):
    edit = Edit(
        clips=[Clip(file="fixture.mp4", duration=2)],
        cues=[Cue(sound="bruh", at=0.25)],
        output="one.mp4",
    )
    _cues(edit, tmp_path)
    assert {p.name for p in tmp_path.glob("*.wav")} == {"bruh.wav"}
