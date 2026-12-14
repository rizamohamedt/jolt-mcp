"""Frame presets survive review and keep the complete picture at normal zoom."""

import shutil

import numpy as np
import pytest
from pydantic import ValidationError

from jolt import engine, planner, reel, scene
from jolt.model import Edit


@pytest.mark.parametrize(
    "aspect, size",
    [(None, (1280, 720)), ("16:9", (1280, 720)), ("9:16", (720, 1280)), ("1:1", (1080, 1080))],
)
def test_reel_and_replan_keep_frame_size(tmp_path, monkeypatch, aspect, size):
    (tmp_path / "take.mp4").touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"duration": 10, "width": 320, "has_audio": False}
    )
    monkeypatch.setattr(
        scene, "changes", lambda *_: [{"time": 5.0, "score": 0.9, "reason": "Picture changed"}]
    )
    options = {"aspect": aspect} if aspect else {}
    draft = reel.assemble(tmp_path, reel.Brief(folder=".", shots=1, **options))
    assert draft["request"]["aspect"] == (aspect or "16:9")
    assert (draft["edit"]["width"], draft["edit"]["height"]) == size

    draft["request"]["style"] = "clean"
    revised = planner.plan(tmp_path, planner.Request.model_validate(draft["request"]))
    edit = Edit.model_validate(revised["edit"])
    assert (edit.width, edit.height) == size
    assert revised["anchors"] == draft["anchors"]
    assert not edit.cues


def test_preset_validation_and_old_selects():
    selects = {"ranges": [{"file": "take.mp4", "start": 0, "end": 1}], "target_seconds": 1}
    assert planner.Request(**selects).aspect == "16:9"
    with pytest.raises(ValidationError, match="aspect"):
        planner.Request(**selects, aspect="4:3")
    with pytest.raises(ValidationError, match="aspect"):
        reel.Brief(folder=".", aspect="portrait")


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_portrait_export_keeps_landscape_picture_centered(tmp_path):
    source = tmp_path / "wide.mp4"
    engine._run(
        "ffmpeg",
        [
            "-f",
            "lavfi",
            "-i",
            "color=white:size=320x180:r=30:d=0.5",
            "-c:v",
            "libx264",
            str(source),
        ],
    )
    request = planner.Request(
        ranges=[planner.Range(file=source.name, start=0, end=0.5)],
        target_seconds=0.5,
        aspect="9:16",
        output="portrait.mp4",
    )
    edit = Edit.model_validate(planner.plan(tmp_path, request)["edit"])
    engine.render(tmp_path, edit)
    info = engine.probe(tmp_path, edit.output)
    assert (info["width"], info["height"]) == (720, 1280)
    frame = engine._run(
        "ffmpeg",
        [
            *engine._input(tmp_path / edit.output),
            "-frames:v",
            "1",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout=30,
    )
    pixels = np.frombuffer(frame, dtype=np.uint8).reshape(1280, 720)
    # The source fills the width at its original aspect, rounded to even dimensions.
    rows = np.flatnonzero(pixels.mean(axis=1) > 128)
    assert len(rows) == pytest.approx(720 * 9 / 16, abs=2)
    assert rows.mean() == pytest.approx(640, abs=2)
    assert pixels[640].min() > 240
    assert pixels[[0, -1]].max() < 16
