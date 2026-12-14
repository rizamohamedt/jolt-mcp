"""Exercise the full finishing pass with local synthetic scenes."""

import json
import shutil
import subprocess

import pytest
from PIL import Image, ImageChops
from pydantic import ValidationError

from jolt import engine
from jolt.model import Clip, Edit
from jolt.paint import Renderer
from jolt.planner import Range, Request, plan
from jolt.style import Finish, Look, Overlay


@pytest.fixture
def rushes(tmp_path, monkeypatch):
    for name in ("intro.mp4", "reaction.mp4"):
        (tmp_path / name).touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"duration": 8, "has_audio": False, "width": 640}
    )
    return tmp_path


def test_remix_reserves_time_and_tracks_marks(rushes):
    intro = Range(file="intro.mp4", start=2, end=3.5, line="Ready?", beat="setup")
    reaction = Range(file="reaction.mp4", start=1, end=2.5, label="NOPE", beat="reaction")
    req = Request(ranges=[intro, reaction], target_seconds=7, finish=Finish(remix=4))
    for marks in [[intro, reaction], [reaction, intro]]:
        req.ranges = marks
        draft = plan(rushes, req)
        edit = Edit.model_validate(draft["edit"])
        assert draft["duration"] == 7 and len(edit.clips) == 10
        assert edit.clips[-1].file == marks[0].file
        assert [v.at for v in edit.overlays if v.kind == "remix"] == [3 + i / 2 for i in range(8)]
        for clip in edit.clips[2:]:
            mark = next(m for m in marks if m.file == clip.file)
            assert mark.start <= clip.start <= mark.end - 0.5
            assert clip.frames == 15
        assert len(draft["anchors"]) == 2
        times = {v.text: v.at for v in edit.overlays if v.text}
        for i, m in enumerate(marks):
            assert times[m.line or m.label] == draft["anchors"][i]["start"]
        assert any(c.sound == "loop" for c in edit.cues)
    req.target_seconds = 6
    with pytest.raises(ValueError, match="Protected dialogue"):
        plan(rushes, req)
    req.target_seconds = 4
    with pytest.raises(ValueError, match="Allow time"):
        plan(rushes, req)


def test_long_reel_and_muted_score(rushes):
    marks = [Range(file="intro.mp4", start=1, end=3, replay=True) for _ in range(96)]
    req = Request(ranges=marks, target_seconds=360, finish=Finish(remix=12), style="clean")
    draft = plan(rushes, req)
    assert len(draft["edit"]["clips"]) == 120 and not draft["edit"]["cues"]
    assert draft["duration"] <= 360
    req.ranges.append(marks[0])
    with pytest.raises(ValueError, match="120 clip limit"):
        plan(rushes, req)


def test_caption_sidecars_stay_local(tmp_path):
    source = tmp_path / "a.mp4"
    (tmp_path / "a.srt").write_text(
        "1\n00:00:01,100 --> 00:00:03,200\n<i>Secret line!</i>\n", encoding="utf8"
    )
    edit = Edit(
        output="reel.mp4",
        clips=[Clip(file="a.mp4", start=1, duration=3)],
        width=320,
        height=320,
        look=Look(),
    )
    renderer = Renderer(tmp_path, edit, [source])
    assert renderer.subtitle(source, 1) == ("", 0)
    assert renderer.subtitle(source, 1.1)[0] == "Secret line!"
    assert renderer.subtitle(source, 3.2) == ("", 0)
    assert "Secret" not in edit.model_dump_json()
    edit.look.captions = False
    assert not Renderer(tmp_path, edit, [source]).tracks


@pytest.mark.parametrize(
    "kind",
    [
        "stamp",
        "message",
        "caption",
        "poll",
        "timer",
        "card",
        "meter",
        "replay",
        "counter",
        "remix",
        "freeze",
        "punch",
        "glitch",
    ],
)
def test_graphic_only_during_its_range(tmp_path, kind):
    from PIL import ImageDraw

    source = tmp_path / "synthetic.mp4"
    overlay = Overlay(
        kind=kind, at=0.1, duration=0.5, text="Test | A | B" if kind == "poll" else "GO"
    )
    edit = Edit(
        output="out.mp4",
        clips=[Clip(file=source.name, duration=1)],
        width=320,
        height=180,
        overlays=[overlay],
    )
    renderer = Renderer(tmp_path, edit, [source])
    im = Image.new("RGB", (320, 180), "#504060")
    ImageDraw.Draw(im).line((0, 0, 300, 170), fill="#eeeeee", width=18)
    for i in [0, 15, 18]:
        renderer.frame = i
        diff = ImageChops.difference(im, renderer.compose(im.copy(), source, i / 30)).getbbox()
        assert bool(diff) == (i == 15)


def test_fail_closed_on_malformed_graphics():
    with pytest.raises(ValidationError, match="poll needs"):
        Overlay(kind="poll", text="No choices", at=0, duration=1)
    with pytest.raises(ValidationError, match="outside"):
        Edit(
            output="a.mp4",
            clips=[Clip(file="a.mp4", duration=1)],
            overlays=[Overlay(kind="glitch", at=0.7, duration=0.31)],
        )


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_streamed_render_with_and_without_subtitles(tmp_path):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x240:r=30:d=1",
            "-c:v",
            "libx264",
            tmp_path / "s.mp4",
        ],
        check=True,
        timeout=30,
    )
    (tmp_path / "s.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nMy line!\n", encoding="utf8")
    edit = Edit(
        output="cap.mp4",
        clips=[Clip(file="s.mp4", duration=1)],
        width=320,
        height=320,
        look=Look(watermark="DEMO"),
    )
    info = engine.render(tmp_path, edit)
    assert info["caption_tracks"] == 1 and "My line!" not in json.dumps(info)
    frame = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            "0.2",
            "-i",
            tmp_path / "cap.mp4",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        timeout=30,
    )
    pic = Image.frombytes("RGB", (320, 320), frame)
    assert pic.crop((0, 255, 320, 295)).getextrema()[1][1] > 150
    assert pic.crop((210, 298, 320, 320)).getextrema()[1][1] > 120
    edit.output = "no-caption.mp4"
    edit.look = Look(captions=False, framing="fill")
    assert "caption_tracks" not in engine.render(tmp_path, edit)
    edit.output = "bad.mp4"
    edit.look = Look(crop={"x": 310, "y": 0, "width": 110, "height": 100})
    with pytest.raises(ValueError, match="crop outside"):
        engine.render(tmp_path, edit)
    assert not (tmp_path / edit.output).exists()
