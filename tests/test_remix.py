"""Check authored dialogue loops against the review timeline and encoded output."""

import shutil
from itertools import pairwise

import numpy as np
import pytest

from jolt import engine
from jolt.audit import Span
from jolt.captions import retime
from jolt.model import RATE, Clip, Cue, Edit
from jolt.planner import Range, Request, plan
from jolt.remix import RemixBeat, apply_remix, remix_seconds
from jolt.style import Crop, Look, Overlay


def test_directed_reprise_resolves_each_range_after_merges_and_reorders(tmp_path, monkeypatch):
    (tmp_path / "a.mp4").touch()
    monkeypatch.setattr(
        engine, "probe", lambda *_: {"duration": 6, "width": 320, "has_audio": False}
    )
    # Out-of-order and overlapping marks. Anchor and clip indices both differ from request order.
    crop = Crop(x=10, y=4, width=200, height=120)
    request = Request(
        ranges=[
            Range(file="a.mp4", start=3, end=4, line="Again", crop=crop),
            Range(file="a.mp4", start=0.1, end=1.1, zoom=1.5, replay=True),
            Range(file="a.mp4", start=2.5, end=3.2),
        ],
        target_seconds=4.5,
        style="clean",
    )
    draft = plan(tmp_path, request)
    edit = Edit.model_validate(draft["edit"])
    anchors = draft["anchors"]
    assert len(edit.clips) == 2
    assert [a["range_index"] for a in anchors] == [2, 0, 1]
    beats = [
        RemixBeat(range_index=0, offset=0.5, repeat=2, text="AGAIN"),
        RemixBeat(range_index=2, offset=0.1, stutter=True),
        RemixBeat(range_index=1, beats=2, dry=True),
    ]
    result, spans = apply_remix(edit, anchors, beats, music=False)
    assert not result.cues
    assert len(edit.clips) == 2 and len(anchors) == 3
    assert remix_seconds(beats) == 2.5
    assert result.frames == edit.frames + 75
    assert [c.frames for c in result.clips[2:]] == [15, 15, 5, 5, 5, 30]
    assert [c.start for c in result.clips[2:]] == pytest.approx([3.5, 3.5, 2.6, 2.6, 2.6, 0.1])
    assert all(c.crop == crop for c in result.clips[2:-1])
    assert result.clips[-1].zoom == 1.5
    assert result.clips[2].zoom < result.clips[3].zoom
    assert all(layer.at < 6 for layer in result.overlays)
    assert [v.at for v in result.overlays if v.kind == "counter"] == [4.5, 5]
    assert [v.duration for v in result.overlays if v.kind == "caption"] == pytest.approx(
        [1, 0.5, 0.5]
    )
    assert spans[:3] == anchors
    assert [a["range_index"] for a in spans[3:]] == [0, 0, 2, 2, 2, 1]
    assert spans[3]["start"] == draft["duration"]
    assert spans[-1]["end"] == 7
    assert all(a["end"] == b["start"] for a, b in pairwise(spans[3:]))
    assert all(Span.model_validate(a) for a in spans)


@pytest.fixture
def source():
    edit = Edit(
        output="cut.mp4",
        clips=[Clip(file="c.mp4", start=7, duration=2, gain_db=-2)],
        cues=[Cue(sound="loop", at=1.25, duration=8)],
        overlays=[Overlay(kind="caption", at=0.65, duration=0.5, text="Hey")],
    )
    return edit, [{"range_index": 0, "file": "c.mp4", "start": 0.5, "end": 1.5}]


def test_score_cuts_out_before_the_final_line_and_captions_are_clipped(source):
    edit, anchors = source
    result, _ = apply_remix(
        edit, anchors, [RemixBeat(range_index=0, repeat=4), RemixBeat(range_index=0, dry=True)]
    )
    assert edit.cues[0].duration == 8
    assert [(c.sound, c.at, c.duration) for c in result.cues] == [
        ("loop", 1.25, 0.75),
        ("loop", 2, 2),
        ("button", 2, 2),
    ]
    assert all(c.duck for c in result.cues)
    assert all(c.gain_db == -2 for c in result.clips)
    last = result.overlays[-1]
    assert last.kind == "caption" and last.at == pytest.approx(4.15)
    assert last.duration == pytest.approx(0.35)


@pytest.mark.parametrize(
    "opts",
    [
        {"range_index": -1},
        {"beats": 0},
        {"repeat": 9},
        {"stutter": True, "beats": 2},
        {"offset": float("nan")},
        {"text": "\n"},
        {"dry": True, "repeat": 2},
        {"dry": True, "stutter": True},
        {"dry": True, "text": "oops"},
    ],
)
def test_bad_beat(opts):
    with pytest.raises(ValueError):
        RemixBeat.model_validate({"range_index": 0, **opts})


def test_rejects_out_of_range_audio_even_when_it_would_fit_in_the_shot(source):
    edit, anchors = source
    with pytest.raises(ValueError, match="protected range"):
        apply_remix(edit, anchors, [RemixBeat(range_index=0, offset=0.501)])
    with pytest.raises(ValueError, match="matching clip"):
        apply_remix(edit, [{**anchors[0], "end": 2.001}], [RemixBeat(range_index=0)])
    with pytest.raises(ValueError, match="No original anchor"):
        apply_remix(edit, anchors, [RemixBeat(range_index=1)])
    with pytest.raises(ValueError, match="replacement soundtrack"):
        edit.soundtrack = "external.wav"
        apply_remix(edit, anchors, [RemixBeat(range_index=0)])


def test_full_timeline_limits_and_empty_remix(source):
    edit, anchors = source
    dry = RemixBeat(range_index=0, dry=True)
    assert apply_remix(edit, anchors, []) == (edit, anchors)
    with pytest.raises(ValueError, match="last phrase"):
        remix_seconds([dry, dry])
    with pytest.raises(ValueError, match="120 clip"):
        remix_seconds([RemixBeat(range_index=0, stutter=True, repeat=8)] * 5)
    with pytest.raises(ValueError, match="120 clip"):
        edit.clips *= 120
        apply_remix(edit, anchors, [dry])
    with pytest.raises(ValueError, match="ten minute"):
        edit.clips = [Clip(file="c.mp4", duration=600)]
        apply_remix(edit, anchors, [dry])


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_triplets_and_dry_callback_retain_the_selected_audio_in_the_mp4(tmp_path):
    # Pair a white flash with a high tone. Every five-frame repeat must
    # contain the same three white frames and two dark ones, without drift.
    engine._run(
        "ffmpeg",
        [
            "-f",
            "lavfi",
            "-i",
            "color=black:s=240x180:r=30:d=1,drawbox=c=white:t=fill:enable='between(n,15,20)'",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=300:duration=0.5:sample_rate=48000",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=900:duration=0.5:sample_rate=48000",
            "-filter_complex",
            "[1:a][2:a]concat=n=2:v=0:a=1[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(tmp_path / "c.mp4"),
        ],
    )
    (tmp_path / "c.srt").write_text(
        "1\n00:00:00,000 --> 00:00:00,500\nLow\n\n2\n00:00:00,500 --> 00:00:01,000\nHigh\n",
        encoding="utf-8",
    )
    edit = Edit(
        clips=[Clip(file="c.mp4", duration=1)],
        width=240,
        height=180,
        output="cut.mp4",
        look=Look(captions=True),
    )
    ending, _ = apply_remix(
        edit,
        [{"range_index": 0, "file": "c.mp4", "start": 0, "end": 1}],
        [
            RemixBeat(range_index=0, offset=0.6, text="HIGH", stutter=True),
            RemixBeat(range_index=0, dry=True),
        ],
        music=False,
    )
    assert engine.render(tmp_path, ending)["caption_tracks"] == 1
    assert engine._inspect(tmp_path / "cut.mp4")[1] == 60
    patch = engine._run(
        "ffmpeg",
        [
            "-i",
            str(tmp_path / "cut.mp4"),
            "-map",
            "0:v",
            "-vf",
            "crop=16:16:20:20",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
    )
    light = np.frombuffer(patch, "u1").reshape(60, -1).mean(axis=1) > 120
    assert light[30:].tolist() == [True, True, True, False, False] * 3 + [False] * 15
    retime(tmp_path, ending, {"c.mp4": "c.srt"}, "cut.srt")
    srt = (tmp_path / "cut.srt").read_text(encoding="utf8")
    assert srt.count("High") == 4 and srt.count("Low") == 2
    audio = np.frombuffer(
        engine._run(
            "ffmpeg",
            [
                "-i",
                str(tmp_path / "cut.mp4"),
                "-map",
                "0:a",
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
        ),
        dtype="<f4",
    )
    hop = RATE // 6
    for i, hz in enumerate((900, 900, 900, 300, 300, 300)):
        start = RATE + i * hop
        wave = audio[start : start + hop]
        assert abs(np.fft.rfft(wave)).argmax() * 6 == hz
